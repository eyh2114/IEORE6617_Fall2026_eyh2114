"""Build the SFT dataset from a saved GA run, following LLOME's pair construction.

Reads the distinct sequences and scores of a GA run (by default the
paper-faithful baseline) and writes, to the output directory:

  candidates.jsonl           every candidate pair before the infeasible cap, as indices
                             into the GA run's sequences.jsonl, with whether it was kept
  train.jsonl, val.jsonl     the kept pairs: sequences, full-precision fitness, feasibility,
                             Hamming distance, improvement, and the formatted prompt/completion
  eval_prompts.jsonl         a fixed set of independently sampled feasible sequences, kept
                             apart from the training data, for judging generations
  eval_prompts_ledger.jsonl  the oracle ledger for scoring those prompts
  manifest.json              configuration, seeds, source identity, counts, statistics,
                             file hashes and differences from LLOME

Pairs are built only from sequences the GA already scored, so pair construction
makes no oracle queries. The only new queries are the evaluation prompts, which
go through their own TrackedOracle and are counted in the manifest.

    python scripts/build_sft_dataset.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from llome_es.benchmarks import load_instance  # noqa: E402
from llome_es.data import sample_initial_sequence  # noqa: E402
from llome_es.data.sft_pairs import (  # noqa: E402
    PairConfig,
    cap_infeasible_pairs,
    find_improvement_pairs,
    format_prompt,
    pair_record,
    serialize_jsonl,
    split_by_input,
)
from llome_es.oracle import TrackedOracle  # noqa: E402

GA_DIR = ROOT / "data" / "ga_init"
BASELINE = "f2_seed50494-n1000-g10-ga50494-init50494"
OUTPUT_FILES = ("candidates.jsonl", "train.jsonl", "val.jsonl", "eval_prompts.jsonl", "eval_prompts_ledger.jsonl", "manifest.json")

DIFFERENCES_FROM_LLOME = [
    "Neighbours: LLOME uses pynndescent (approximate search, random state unset). We use exact Hamming "
    "neighbours. On this dataset pynndescent's result is also an exact nearest set, so the rule is the same; "
    "only the arbitrary choice among equally near neighbours differs, and LLOME's choice is not reproducible.",
    "Neighbour count: n_neighbors=30 counts the sequence itself, as in LLOME, where the self-match has "
    "distance 0 and is dropped. Each sequence is therefore compared with its 29 nearest other sequences.",
    "Ties between equally near neighbours are broken by an independent seeded random order per sequence (tie_seed).",
    "Scores: LLOME compares scores rounded to 3 decimals (as written to plain_pairs.jsonl) in its negated "
    "convention. We compare full-precision fitness, higher is better. On this dataset the distinct values stay "
    "distinct after rounding, so the same pairs qualify.",
    "Infeasible cap: the same formula and the same sample-then-shuffle with seed 0, but from a local generator and "
    "applied to pairs in (input index, target index) order; LLOME applies it to pairs in the iteration order of a "
    "Python set, which is arbitrary.",
    "Train/validation split: LLOME splits pairs 95/5 at random and evaluates on at most 100. We assign whole "
    "inputs to validation so that no prompt is in both sets.",
    "Stored fields: LLOME stores scores as 3-decimal strings. We store full-precision fitness, feasibility, "
    "Hamming distance, improvement and the formatted text.",
    "Evaluation prompts: LLOME has no separate prompt set; its inner loop seeds from the training data. Ours is an "
    "independent, fixed set kept out of training.",
]


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ga-run", default=str(GA_DIR / BASELINE), help="GA run directory to build from")
    p.add_argument("--out-dir", help="default: data/sft/<GA run name>-v1")
    p.add_argument("--tie-seed", type=int, default=PairConfig.tie_seed)
    p.add_argument("--filter-seed", type=int, default=PairConfig.filter_seed)
    p.add_argument("--split-seed", type=int, default=PairConfig.split_seed)
    p.add_argument("--num-eval-prompts", type=int, default=200)
    p.add_argument("--eval-seed-start", type=int, default=1_000_000, help="first init seed used to sample evaluation prompts")
    return p.parse_args(argv)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_state() -> dict[str, object]:
    def git(*args: str) -> str | None:
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True, timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    status = git("status", "--porcelain")
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(status) if status is not None else None}


def value_counts(values) -> list[dict[str, object]]:
    counts = Counter(values)
    return [{"value": v, "count": c} for v, c in sorted(counts.items(), key=lambda t: (t[0] is None, t[0]))]


def pair_stats(records: list[dict], starting_fitness: float) -> dict[str, object]:
    improve = [r for r in records if r["kind"] == "improve"]
    repair = [r for r in records if r["kind"] == "repair"]
    beyond = [r for r in improve if r["target_fitness"] > starting_fitness]
    targets = Counter(r["target_index"] for r in records)
    target_info = {r["target_index"]: r for r in records}
    return {
        "pairs": len(records),
        "infeasible_to_feasible": len(repair),
        "feasible_to_feasible": len(improve),
        "fraction_infeasible_to_feasible": len(repair) / len(records) if records else None,
        "fraction_feasible_to_feasible": len(improve) / len(records) if records else None,
        "feasible_to_feasible_target_above_start": len(beyond),
        "feasible_to_feasible_target_not_above_start": len(improve) - len(beyond),
        "unique_inputs": len({r["input_index"] for r in records}),
        "unique_targets": len(targets),
        "unique_targets_above_start": len({r["target_index"] for r in records if r["target_fitness"] > starting_fitness}),
        "input_fitness": value_counts(r["input_fitness"] for r in records),
        "target_fitness": value_counts(r["target_fitness"] for r in records),
        "improvement_feasible_to_feasible": value_counts(r["improvement"] for r in improve),
        "improvement_infeasible_to_feasible": value_counts(r["improvement"] for r in repair),
        "hamming": value_counts(r["hamming"] for r in records),
        "mean_hamming": float(np.mean([r["hamming"] for r in records])) if records else None,
        "most_frequent_targets": [
            {
                "target_index": index,
                "count": count,
                "share": count / len(records),
                "target_fitness": target_info[index]["target_fitness"],
                "target": target_info[index]["target"],
            }
            for index, count in targets.most_common(10)
        ],
    }


def print_report(manifest: dict) -> None:
    c, s = manifest["counts"], manifest["stats"]["kept"]
    print(f"\nSFT dataset {manifest['name']}")
    src = manifest["source_ga"]
    print(f"source: {src['run']} (instance {src['instance']}, id {src['instance_id']}), {src['distinct_sequences']} distinct sequences, "
          f"starting fitness {src['starting_fitness']}")
    print("\npairs")
    print(f"  candidates before the cap: {c['candidates']}  (infeasible input {c['candidates_infeasible_input']}, feasible input {c['candidates_feasible_input']})")
    print(f"  cap on infeasible-input pairs: round({c['candidates_feasible_input']} x 0.1 / 0.9) = {c['infeasible_cap']}")
    print(f"  kept: {c['kept']}  (infeasible-to-feasible {s['infeasible_to_feasible']} = {100 * s['fraction_infeasible_to_feasible']:.1f}%, "
          f"feasible-to-feasible {s['feasible_to_feasible']} = {100 * s['fraction_feasible_to_feasible']:.1f}%)")
    print(f"  feasible-to-feasible with target above the start: {s['feasible_to_feasible_target_above_start']}; not above: {s['feasible_to_feasible_target_not_above_start']}")
    print(f"  unique inputs {s['unique_inputs']}, unique targets {s['unique_targets']} (above the start: {s['unique_targets_above_start']})")
    for title, key in (("input fitness", "input_fitness"), ("target fitness", "target_fitness"),
                       ("improvement, feasible-to-feasible", "improvement_feasible_to_feasible"),
                       ("improvement, infeasible-to-feasible (input counted as 0)", "improvement_infeasible_to_feasible"),
                       ("Hamming distance (positions of 32)", "hamming")):
        print(f"\n{title}")
        for row in s[key]:
            label = "infeasible" if row["value"] is None else f"{row['value']:.8g}"
            print(f"  {label:<12} {row['count']}")
    print(f"  mean Hamming distance: {s['mean_hamming']:.2f}")
    print("\nmost frequent targets")
    for t in s["most_frequent_targets"]:
        print(f"  {t['count']:>4} ({100 * t['share']:.1f}%)  fitness {t['target_fitness']:<9.8g} {t['target']}")
    sp = manifest["split"]
    print(f"\nsplit (grouped by input, seed {manifest['config']['split_seed']})")
    print(f"  train: {sp['train_pairs']} pairs, {sp['train_inputs']} inputs | val: {sp['val_pairs']} pairs, {sp['val_inputs']} inputs")
    print(f"  inputs in both: {sp['inputs_in_both']} | prompts in both: {sp['prompts_in_both']} | targets in both: {sp['targets_in_both']}")
    e = manifest["eval_prompts"]
    print(f"\nevaluation prompts: {e['count']} feasible sequences from init seeds {e['first_seed']}..{e['last_seed']}; "
          f"new oracle queries {e['oracle_counters']['oracle_calls_unique']}")
    print(f"  in the GA dataset: {e['in_ga_dataset']} | fitness median {e['fitness_median']:.6g}, mean {e['fitness_mean']:.6g}, "
          f"max {e['fitness_max']:.6g}, zero {e['fitness_zero']}")
    print("\nexamples (exact text; prompt ends with a newline, completion follows)")
    for name, ex in manifest["examples"].items():
        print(f"--- {name}: input fitness {ex['input_fitness']}, target fitness {ex['target_fitness']}, Hamming {ex['hamming']}")
        print(ex["text"])


def main(argv=None) -> int:
    args = parse_args(argv)
    run_dir = Path(args.ga_run)
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "data" / "sft" / f"{run_dir.name}-v1"
    existing = [name for name in OUTPUT_FILES if (out_dir / name).exists()]
    if existing:
        print(f"{out_dir} already holds a dataset ({', '.join(existing)}); choose another --out-dir")
        return 1

    # ---- source: the saved GA run, verified against the manifest of GA runs
    sequences_bytes = (run_dir / "sequences.jsonl").read_bytes()
    summary_bytes = (run_dir / "summary.json").read_bytes()
    summary = json.loads(summary_bytes)
    ga_manifest = {r["run"]: r for r in json.loads((GA_DIR / "comparison.json").read_text(encoding="utf-8"))}
    if run_dir.name in ga_manifest and ga_manifest[run_dir.name]["sequences_sha256"] != sha256(sequences_bytes):
        print(f"{run_dir / 'sequences.jsonl'} does not match the hash recorded in data/ga_init/comparison.json")
        return 1
    rows = [json.loads(line) for line in sequences_bytes.decode("utf-8").splitlines()]
    sequences = np.array([r["sequence"] for r in rows], dtype=np.int64)
    fitness = np.array([-np.inf if r["raw_score"] is None else r["raw_score"] for r in rows], dtype=np.float64)
    starting_fitness = summary["initial_fitness"]

    # ---- pairs: no oracle involved, only the scores the GA recorded
    config = PairConfig(tie_seed=args.tie_seed, filter_seed=args.filter_seed, split_seed=args.split_seed)
    candidates = find_improvement_pairs(sequences, fitness, config)
    kept = cap_infeasible_pairs(candidates, fitness, config.max_proportion_infeasible, config.filter_seed)
    validation_inputs = split_by_input(kept, config.validation_fraction, config.split_seed)
    pair_ids = {(p.input_index, p.target_index): k for k, p in enumerate(candidates)}
    records = [
        pair_record(p, pair_ids[(p.input_index, p.target_index)], sequences, fitness,
                    "val" if p.input_index in validation_inputs else "train", config.control_code)
        for p in kept
    ]
    train = [r for r in records if r["split"] == "train"]
    val = [r for r in records if r["split"] == "val"]
    kept_ids = {r["pair_id"] for r in records}
    candidate_records = [
        {"pair_id": k, "input_index": p.input_index, "target_index": p.target_index, "hamming": p.mismatches,
         "input_feasible": bool(np.isfinite(fitness[p.input_index])), "kept": k in kept_ids}
        for k, p in enumerate(candidates)
    ]
    feasible_candidates = sum(c["input_feasible"] for c in candidate_records)

    # ---- evaluation prompts: independent feasible sequences, the only new oracle queries
    oracle = load_instance(summary["instance"])
    if oracle.instance_id != summary["instance_id"]:
        print("the GA run was made on a different instance than the pinned one")
        return 1
    in_ga = {tuple(r["sequence"]) for r in rows}
    prompts, seeds, skipped, seed = [], [], [], args.eval_seed_start
    while len(prompts) < args.num_eval_prompts:
        candidate = tuple(int(s) for s in sample_initial_sequence(oracle, seed))
        if candidate in in_ga or candidate in set(prompts):
            skipped.append(seed)
        else:
            prompts.append(candidate)
            seeds.append(seed)
        seed += 1
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_experiment = f"eval-prompts-{summary['instance']}-seeds{args.eval_seed_start}-n{args.num_eval_prompts}"
    eval_config = {
        "purpose": "fixed evaluation prompts for generation quality",
        "instance": summary["instance"], "instance_id": oracle.instance_id,
        "first_seed": args.eval_seed_start, "count": args.num_eval_prompts, "infeasible_reward": -1.0,
    }
    tracked = TrackedOracle(
        oracle, budget=args.num_eval_prompts, ledger_path=out_dir / "eval_prompts_ledger.jsonl",
        experiment_id=eval_experiment, config=eval_config,
    )
    scored = tracked.score(np.array(prompts), context={"phase": "eval_prompts"})
    eval_records = [
        {"prompt_id": k, "init_seed": seeds[k], "sequence": list(prompts[k]), "fitness": float(scored.raw[k]),
         "feasible": bool(scored.feasible[k]), "prompt": format_prompt(prompts[k], config.control_code)}
        for k in range(len(prompts))
    ]
    train_sequences = {tuple(r["input"]) for r in records} | {tuple(r["target"]) for r in records}

    # ---- write
    files = {
        "candidates.jsonl": serialize_jsonl(candidate_records),
        "train.jsonl": serialize_jsonl(train),
        "val.jsonl": serialize_jsonl(val),
        "eval_prompts.jsonl": serialize_jsonl(eval_records),
    }
    for name, data in files.items():
        (out_dir / name).write_bytes(data)
    files["eval_prompts_ledger.jsonl"] = (out_dir / "eval_prompts_ledger.jsonl").read_bytes()

    def example(kind_filter):
        chosen = next(r for r in records if kind_filter(r))
        return {k: chosen[k] for k in ("pair_id", "kind", "input_fitness", "target_fitness", "hamming", "prompt", "completion", "text")}

    # An example of a kind of pair is recorded only when a pair of that kind exists. A GA run whose
    # starting fitness is 0 has no feasible pair with a target at or below the start: docs/EHRLICH_OOS.md.
    example_kinds = {
        "infeasible_to_feasible": lambda r: r["kind"] == "repair",
        "feasible_to_feasible_restoring": lambda r: r["kind"] == "improve" and r["target_fitness"] <= starting_fitness,
        "feasible_to_feasible_beyond_start": lambda r: r["kind"] == "improve" and r["target_fitness"] > starting_fitness,
    }
    examples = {name: example(kind) for name, kind in example_kinds.items() if any(kind(r) for r in records)}

    eval_fitness = scored.raw
    manifest = {
        "name": out_dir.name,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_ga": {
            "run": run_dir.name,
            "experiment_id": summary["experiment_id"],
            "config_fingerprint": summary["config_fingerprint"],
            "instance": summary["instance"],
            "instance_id": summary["instance_id"],
            "ga": summary["ga"],
            "sequences_sha256": sha256(sequences_bytes),
            "summary_sha256": sha256(summary_bytes),
            "distinct_sequences": len(rows),
            "feasible_sequences": int(np.isfinite(fitness).sum()),
            "starting_fitness": starting_fitness,
            "oracle_counters": summary["counters"],
        },
        "config": config.to_dict(),
        "procedure": [
            "1. Take the distinct sequences and scores of the GA run. Nothing is rescored.",
            "2. For each sequence find its nearest other sequences by exact Hamming distance (n_neighbors counts the "
            "sequence itself; ties broken at random with tie_seed).",
            "3. A candidate pair is a sequence and one of those neighbours at fractional Hamming distance <= "
            "max_distance with a different fitness. The lower-fitness one is the input, the higher-fitness one the "
            "target. Infeasible counts as lower than any feasible fitness.",
            "4. Order candidates by (input index, target index). Keep every pair whose input is feasible. From the "
            "pairs whose input is infeasible keep round(F * p / (1 - p)), where F is the number of feasible-input "
            "pairs and p = max_proportion_infeasible, sampled without replacement; then shuffle all kept pairs. Both "
            "use one generator seeded with filter_seed.",
            "5. Assign whole inputs to validation, in a random order seeded with split_seed, until validation holds "
            "at least validation_fraction of the pairs.",
            "6. Format each pair as control code, input list, newline, target list.",
        ],
        "counts": {
            "candidates": len(candidates),
            "candidates_feasible_input": feasible_candidates,
            "candidates_infeasible_input": len(candidates) - feasible_candidates,
            "infeasible_cap": int(np.round(feasible_candidates * config.max_proportion_infeasible / (1 - config.max_proportion_infeasible))),
            "kept": len(records),
        },
        "stats": {
            "candidates": {
                "pairs": len(candidates),
                "infeasible_to_feasible": len(candidates) - feasible_candidates,
                "feasible_to_feasible": feasible_candidates,
                "unique_inputs": len({p.input_index for p in candidates}),
                "unique_targets": len({p.target_index for p in candidates}),
            },
            "kept": pair_stats(records, starting_fitness),
            "train": pair_stats(train, starting_fitness),
            "val": pair_stats(val, starting_fitness),
        },
        "split": {
            "train_pairs": len(train),
            "val_pairs": len(val),
            "train_inputs": len({r["input_index"] for r in train}),
            "val_inputs": len({r["input_index"] for r in val}),
            "inputs_in_both": len({r["input_index"] for r in train} & {r["input_index"] for r in val}),
            "prompts_in_both": len({r["prompt"] for r in train} & {r["prompt"] for r in val}),
            "targets_in_both": len({r["target_index"] for r in train} & {r["target_index"] for r in val}),
            "val_targets_not_in_train": len({r["target_index"] for r in val} - {r["target_index"] for r in train}),
        },
        "eval_prompts": {
            "count": len(eval_records),
            "first_seed": seeds[0],
            "last_seed": seeds[-1],
            "seeds_skipped_as_duplicates_or_in_ga_dataset": skipped,
            "experiment_id": eval_experiment,
            "config_fingerprint": tracked.config_fingerprint,
            "oracle_counters": tracked.counters(),
            "all_feasible": bool(scored.feasible.all()),
            "in_ga_dataset": len(set(prompts) & in_ga),
            "in_training_pairs": len(set(prompts) & train_sequences),
            "fitness_median": float(np.median(eval_fitness)),
            "fitness_mean": float(eval_fitness.mean()),
            "fitness_max": float(eval_fitness.max()),
            "fitness_zero": int((eval_fitness == 0).sum()),
            "fitness": value_counts(float(f) for f in eval_fitness),
        },
        "oracle_queries": {
            "pair_construction": 0,
            "eval_prompts": tracked.counters()["oracle_calls_unique"],
            "note": "Pairs use only scores recorded by the GA run. The evaluation prompts are new queries, outside "
                    "the GA run's 10,001 submissions, and are recorded in eval_prompts_ledger.jsonl.",
        },
        "examples": examples,
        "files": {name: {"sha256": sha256(data), "bytes": len(data), "rows": data.count(b"\n")} for name, data in files.items()},
        "differences_from_llome": DIFFERENCES_FROM_LLOME,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "git": git_state(),
        },
    }
    (out_dir / "manifest.json").write_bytes((json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    print_report(manifest)
    print(f"\nwrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
