"""Score the candidates a finished iterative run generated and did not select. A diagnostic, on its own ledger.

Every round of an iterative MargE run generates a pool of distinct parseable
candidates and submits a uniform sample of it to the oracle
(``search.candidate_selection``). The rest of the pool is never scored. This
script scores that rest for chosen rounds of a finished run, after the fact,
to answer one question: did the pool hold sequences fitter than the ones the
run found, which the selection left out?

    python scripts/score_unselected_pools.py --config configs/diagnostics/NAME.json --check
    python scripts/score_unselected_pools.py --config configs/diagnostics/NAME.json --out-dir results/marge/NEW_FOLDER
    python scripts/score_unselected_pools.py --config configs/diagnostics/NAME.json --out-dir results/marge/FOLDER --report-only

What it is and is not:

- **No model and no GPU.** It reads the run's ``round_NN/occurrences.jsonl``
  (every generation attempt) and ``selected.jsonl``; the oracle is the numpy
  implementation of the committed instance.
- **The run is read, never written.** Its files are verified against the
  hashes the run recorded for them (``round_NN/progress.json``) before
  anything is scored, and the pool and the selection are rebuilt from the
  occurrences and compared with what the run recorded. The run's record and
  ledger are hashed before and after.
- **Its own ledger and experiment id** (``diagnostic_ledger.jsonl`` in the
  output folder, one ``TrackedOracle``, a hard cap equal to the number of
  unselected candidates). The cache starts empty: a sequence the run scored in
  another round is evaluated again here, so the ledger holds every label the
  diagnostic reports, and those repeats are compared with the run's labels.
- **The labels are diagnostic data.** They enter no optimization archive and
  no curve of the run, and a sequence found here is not a discovery of the
  run: the run never knew its fitness.
- It does not resume and does not overwrite: a new output folder per run of
  the diagnostic.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

GA_ROOT = ROOT / "data" / "ga_init"
LEDGER, ROWS, RECORD, REPORT = "diagnostic_ledger.jsonl", "unselected_scored.jsonl", "diagnostic.json", "report.md"
CONFIG_KEYS = {"name", "purpose", "approval", "source", "rounds", "expected", "oracle", "likelihood_bins"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def git_state() -> dict:
    def git(*args: str) -> "str | None":
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True, timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    status = git("status", "--porcelain")
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(status) if status is not None else None}


def level(value: "float | None") -> str:
    """A fitness as the key the run's own records use."""
    return "infeasible" if value is None else f"{value:.6g}"


def recorded(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


# ------------------------------------------------------------------ configuration and inputs


def load_config(path: Path) -> dict:
    config = read_json(path)
    if set(config) != CONFIG_KEYS:
        raise SystemExit(f"the configuration must have exactly the fields {sorted(CONFIG_KEYS)}")
    rounds = config["rounds"]
    if not isinstance(rounds, list) or not rounds or any(isinstance(t, bool) or not isinstance(t, int) or t < 1 for t in rounds) or sorted(set(rounds)) != rounds:
        raise SystemExit("rounds is an increasing list of round numbers")
    if not isinstance(config["approval"], dict) or not isinstance(config["approval"].get("approved"), bool):
        raise SystemExit("approval.approved must be true or false")
    if set(config["expected"]) != {str(t) for t in rounds}:
        raise SystemExit("expected gives the pool, selected and unselected counts of every round and of no other")
    bins = config["likelihood_bins"]
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 2:
        raise SystemExit("likelihood_bins is an integer of at least 2")
    return config


def source_paths(config: dict) -> dict:
    run_dir = (ROOT / config["source"]["run"]).resolve()
    return {"run": run_dir, "record": run_dir / "run.json", "ledger": run_dir / "oracle_ledger.jsonl"}


def load_source(config: dict) -> dict:
    """The finished run's record, the labels it held, and for every round asked for the pool, rebuilt and verified."""
    from llome_es.search.candidate_selection import select_candidates, selection_priority

    paths = source_paths(config)
    if not paths["record"].is_file() or not paths["ledger"].is_file():
        raise SystemExit(f"{recorded(paths['run'])} holds no run record and ledger on this machine")
    record = read_json(paths["record"])
    if record.get("finished") is not True:
        raise SystemExit("the source run is not finished")
    if record.get("config_name") != config["source"]["config_name"]:
        raise SystemExit(f"the source run was made with configuration {record.get('config_name')!r}, not {config['source']['config_name']!r}")
    if max(config["rounds"]) > record["completed_rounds"]:
        raise SystemExit("the source run has fewer rounds than the diagnostic asks for")
    if sha256(paths["ledger"]) != config["source"]["ledger_sha256"]:
        raise SystemExit("the source run's ledger is not the one the configuration pins")

    archive = record["initial_archive"]
    ga_file = GA_ROOT / archive["ga_run"] / "sequences.jsonl"
    if sha256(ga_file) != archive["sequences_sha256"]:
        raise SystemExit("the GA archive is not the one the source run started from")
    # What the run knew, and when: the GA archive's labels (round 0), then its own ledger in order.
    known: dict[tuple[int, ...], tuple["float | None", int]] = {}
    for row in read_jsonl(ga_file):
        known[tuple(row["sequence"])] = (row["raw_score"] if row["feasible"] else None, 0)
    instance = None
    for row in read_jsonl(paths["ledger"]):
        instance = row["instance_id"]
        known.setdefault(tuple(row["sequence"]), (row["raw_score"] if row["feasible"] else None, row["context"]["round"]))
    if instance != config["oracle"]["instance_id"]:
        raise SystemExit("the source run's ledger is of another oracle instance than the configuration names")

    by_round = {r["round"]: r for r in record["rounds"]}
    rounds = {}
    for t in config["rounds"]:
        folder = paths["run"] / f"round_{t:02d}"
        progress = read_json(folder / "progress.json")["stages"]
        files = {"occurrences.jsonl": progress["refinement"]["occurrences_sha256"], "seeds.json": progress["seeds"]["sha256"],
                 "scored.jsonl": progress["acquisition"]["sha256"]}
        for name, digest in files.items():
            if sha256(folder / name) != digest:
                raise SystemExit(f"round {t}: {name} is not the file the run recorded")
        info = progress["selection"]
        selection = select_candidates(read_jsonl(folder / "occurrences.jsonl"), info["requested"], info["seed"], likelihood_quantile=info["likelihood_quantile"],
                                      method=info["method"])
        selected = [tuple(r["sequence"]) for r in read_jsonl(folder / "selected.jsonl")]
        # The run records the selection as a digest of the list of sequences, not of the file.
        if hashlib.sha256(json.dumps([list(s) for s in selected]).encode()).hexdigest() != info["selected_sha256"]:
            raise SystemExit(f"round {t}: selected.jsonl is not the selection the run recorded")
        files["selected.jsonl (digest of the sequences)"] = info["selected_sha256"]
        rebuilt = selection.selected
        channels = info.get("channels")
        if channels is not None:
            # A run with acquisition channels (search.channels). With the model's channel alone the selected set is the same priority selection, listed in the
            # run's evaluation order. A run whose mutation channels acquired sequences has no "unselected rest of the pool" in this script's sense.
            if channels["single"]["selected"] or channels["double"]["selected"] or channels["llm"]["selected_as_backfill_for_the_mutation_channels"]:
                raise SystemExit(f"round {t}: the run acquired sequences through a mutation channel; this diagnostic handles the model's channel alone")
            rebuilt = sorted(rebuilt, key=lambda s: (selection_priority(s, channels["evaluation_order"]["seed"]), s))
        if rebuilt != selected or len(selection.pool) != info["distinct_pool"]:
            raise SystemExit(f"round {t}: the pool rebuilt from the occurrences does not give the selection the run recorded")
        scored = read_jsonl(folder / "scored.jsonl")
        if [tuple(r["sequence"]) for r in scored] != selected:
            raise SystemExit(f"round {t}: the scored dataset is not the selected candidates")
        counts = {"distinct_pool": len(selection.pool), "selected": len(selected), "unselected": len(selection.pool) - len(selected)}
        if counts != config["expected"][str(t)]:
            raise SystemExit(f"round {t}: found {counts}, the configuration expects {config['expected'][str(t)]}")
        seeds = read_json(folder / "seeds.json")
        rounds[t] = {"pool": selection.pool, "unselected": [e for e in selection.pool if not e["selected"]], "scored": scored,
                     "seed_fitness": seeds["info"]["fitness"], "incumbent_before": by_round[t]["optimization"]["incumbent_before"],
                     "generation_adapter": progress["refinement"]["generation_adapter"], "files": files, "counts": counts}
    return {"paths": paths, "record": record, "known": known, "rounds": rounds,
            "hashes": {"run_json_sha256": sha256(paths["record"]), "ledger_sha256": sha256(paths["ledger"])}}


def oracle_identity(config: dict) -> dict:
    """What the diagnostic ledger's fingerprint covers."""
    return {"kind": "unselected_pool_diagnostic", "name": config["name"], "instance_id": config["oracle"]["instance_id"],
            "infeasible_reward": config["oracle"]["infeasible_reward"], "source_run": config["source"]["run"],
            "source_config_name": config["source"]["config_name"], "source_ledger_sha256": config["source"]["ledger_sha256"], "rounds": config["rounds"],
            "initial_dataset": None, "labels_enter_an_optimization_archive": False}


def check(config: dict) -> dict:
    source = load_source(config)
    total = sum(r["counts"]["unselected"] for r in source["rounds"].values())
    if config["oracle"]["budget"] != total:
        raise SystemExit(f"the oracle cap must be the number of unselected candidates, {total}")
    return {"name": config["name"], "approved": config["approval"]["approved"], "source_run": config["source"]["run"], "rounds": config["rounds"],
            "counts": {str(t): r["counts"] for t, r in source["rounds"].items()}, "unselected_sequence_rounds": total,
            "distinct_unselected_sequences": len({tuple(e["sequence"]) for r in source["rounds"].values() for e in r["unselected"]}),
            "oracle_cap": config["oracle"]["budget"], "needs_a_gpu": False, "source_files_verified": True, "selection_reproduced": True}


# ------------------------------------------------------------------ scoring


def score(config: dict, out_dir: Path) -> int:
    from llome_es.oracle import TrackedOracle, load_f2

    if not config["approval"]["approved"]:
        raise SystemExit(f"configuration {config['name']} is not approved")
    summary = check(config)
    source = load_source(config)
    out_dir = out_dir.resolve()
    if out_dir == source["paths"]["run"] or source["paths"]["run"] in out_dir.parents or (out_dir.exists() and any(out_dir.iterdir())):
        raise SystemExit(f"{recorded(out_dir)} must be a new folder outside the source run")
    instance = load_f2()
    if instance.instance_id != config["oracle"]["instance_id"]:
        raise SystemExit("the committed oracle instance is not the one the configuration names")
    out_dir.mkdir(parents=True, exist_ok=True)
    oracle = TrackedOracle(instance, infeasible_reward=config["oracle"]["infeasible_reward"], budget=config["oracle"]["budget"], ledger_path=out_dir / LEDGER,
                           experiment_id=f"marge-diagnostic-{config['name']}", config=oracle_identity(config))

    rows = []
    for t, data in source["rounds"].items():
        sequences = [e["sequence"] for e in data["unselected"]]
        result = oracle.score(np.array(sequences, dtype=np.int64), context={"phase": "unselected_pool_diagnostic", "source_run": config["source"]["run"], "round": t})
        for entry, raw, feasible, hit in zip(data["unselected"], result.raw.tolist(), result.feasible.tolist(), result.cache_hit.tolist()):
            if feasible and not math.isfinite(raw):
                raise RuntimeError("the oracle marked a sequence feasible but returned a nonfinite fitness")
            before = source["known"].get(tuple(entry["sequence"]))
            rows.append({"round": t, "sequence": entry["sequence"], "raw_score": float(raw) if feasible else None, "feasible": bool(feasible),
                         "diagnostic_label": "diagnostic_cache" if hit else "new",
                         "run_label_round": None if before is None else before[1], "run_raw_score": None if before is None else before[0],
                         "normalized_logp": entry["normalized_logp"], "pool_occurrences": entry["occurrences"], "seed_indices": entry["seed_indices"],
                         "modes": entry["modes"], "min_depth": entry["min_depth"]})
    with (out_dir / ROWS).open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")

    after = {"run_json_sha256": sha256(source["paths"]["record"]), "ledger_sha256": sha256(source["paths"]["ledger"])}
    counters = oracle.counters()
    record = {
        "diagnostic": config["name"], "purpose": config["purpose"], "approval": config["approval"], "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_state(), "packages": {"numpy": importlib.metadata.version("numpy")}, "command": "python scripts/score_unselected_pools.py " + " ".join(
            recorded(Path(a)) if Path(a).is_absolute() else a for a in sys.argv[1:]),
        "device": "cpu", "model_loaded": False,
        "source": {"run": config["source"]["run"], "config_name": config["source"]["config_name"], "rounds": config["rounds"], **source["hashes"],
                   "unchanged_after_scoring": after == source["hashes"],
                   "round_files_sha256": {str(t): r["files"] for t, r in source["rounds"].items()},
                   "generation_adapters": {str(t): r["generation_adapter"] for t, r in source["rounds"].items()}},
        "oracle": {"instance_id": instance.instance_id, "experiment_id": oracle.experiment_id, "config_fingerprint": oracle.config_fingerprint, "ledger": LEDGER,
                   "budget": config["oracle"]["budget"], "infeasible_reward": config["oracle"]["infeasible_reward"], **counters,
                   "cache_started_empty": True, "labels_enter_an_optimization_archive": False},
        "check": summary,
    }
    if not record["source"]["unchanged_after_scoring"]:
        raise RuntimeError("the source run's record or ledger changed while the diagnostic ran")
    record["analysis"] = analyze(config, source, rows)
    (out_dir / RECORD).write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    (out_dir / REPORT).write_text(render(record) + "\n", encoding="utf-8", newline="\n")
    print(f"scored {counters['oracle_calls_total']:,} unselected candidates ({counters['oracle_calls_unique']:,} new evaluations); wrote {recorded(out_dir / REPORT)}")
    return 0


# ------------------------------------------------------------------ analysis


def describe(rows: list[dict], incumbent: float, seed_fitness: list[float]) -> dict:
    """Counts of one group of labelled candidates. Each row: raw_score (None if infeasible) and seed_indices."""
    fitness = [r["raw_score"] for r in rows if r["raw_score"] is not None]
    counts: dict[str, int] = {}
    for r in rows:
        counts[level(r["raw_score"])] = counts.get(level(r["raw_score"]), 0) + 1
    ordered = {k: counts[k] for k in sorted((k for k in counts if k != "infeasible"), key=float)}
    if "infeasible" in counts:
        ordered["infeasible"] = counts["infeasible"]
    return {"candidates": len(rows), "feasible": len(fitness), "feasible_rate": len(fitness) / len(rows) if rows else None,
            "mean_fitness_of_feasible": float(np.mean(fitness)) if fitness else None, "best_fitness": max(fitness) if fitness else None,
            "at_or_above_the_incumbent": sum(f >= incumbent for f in fitness), "above_the_incumbent": sum(f > incumbent for f in fitness),
            # An improvement is counted against the fittest seed a sequence was reached from, never the least fit.
            "fitter_than_every_seed_they_came_from": sum(r["raw_score"] is not None and r["raw_score"] > max(seed_fitness[i] for i in r["seed_indices"]) for r in rows),
            "fitness_counts": ordered}


def analyze(config: dict, source: dict, rows: list[dict]) -> dict:
    known = source["known"]
    mismatched = [r for r in rows if r["run_label_round"] is not None and r["run_raw_score"] != r["raw_score"]]
    by_round = {}
    for t, data in source["rounds"].items():
        incumbent, seed_fitness = data["incumbent_before"], data["seed_fitness"]
        unselected = [r for r in rows if r["round"] == t]
        selected = [{"sequence": r["sequence"], "raw_score": r["raw_score"], "seed_indices": r["seed_indices"], "normalized_logp": r["normalized_logp"],
                     "novel": r["label"] == "new"} for r in data["scored"]]
        for r in unselected:  # novel: the run held no label for it when the round began
            before = known.get(tuple(r["sequence"]))
            r["novel"] = before is None or before[1] >= t
        pool = selected + unselected
        edges = np.quantile([r["normalized_logp"] for r in pool], np.linspace(0, 1, config["likelihood_bins"] + 1))
        bins = []
        for b in range(config["likelihood_bins"]):
            last = b == config["likelihood_bins"] - 1
            members = [r for r in pool if edges[b] <= r["normalized_logp"] and (r["normalized_logp"] <= edges[b + 1] if last else r["normalized_logp"] < edges[b + 1])]
            d = describe(members, incumbent, seed_fitness)
            bins.append({"bin": b + 1, "normalized_logp_from": float(edges[b]), "normalized_logp_to": float(edges[b + 1]),
                         **{k: d[k] for k in ("candidates", "feasible", "feasible_rate", "mean_fitness_of_feasible", "best_fitness", "at_or_above_the_incumbent",
                                              "above_the_incumbent")}})
        by_round[str(t)] = {
            "incumbent_before": incumbent, "seed_fitness_counts": {level(f): seed_fitness.count(f) for f in sorted(set(seed_fitness))},
            "selected_by_the_run": describe(selected, incumbent, seed_fitness),
            "selected_by_the_run_novel": describe([r for r in selected if r["novel"]], incumbent, seed_fitness),
            "unselected": describe(unselected, incumbent, seed_fitness),
            "unselected_novel": describe([r for r in unselected if r["novel"]], incumbent, seed_fitness),
            "unselected_the_run_scored_in_an_earlier_round_or_the_ga": sum(not r["novel"] for r in unselected),
            "unselected_the_run_scored_in_a_later_round": sum(r["novel"] and r["run_label_round"] is not None for r in unselected),
            "whole_pool": describe(pool, incumbent, seed_fitness), "whole_pool_by_likelihood": bins,
        }
    distinct = {tuple(r["sequence"]): r for r in rows}
    never = [r for r in distinct.values() if r["run_label_round"] is None]
    best = max((r["raw_score"] for r in rows if r["raw_score"] is not None), default=None)
    run_best = source["record"]["totals"]["best_fitness"]
    return {
        "unselected_sequence_rounds": len(rows), "distinct_unselected_sequences": len(distinct),
        "distinct_the_run_never_scored": len(never), "distinct_the_run_scored_in_some_round": len(distinct) - len(never),
        "labels_compared_with_the_run": len(distinct) - len(never), "labels_that_differ_from_the_run": len({tuple(r["sequence"]) for r in mismatched}),
        "run_best_fitness": run_best, "best_fitness_among_unselected": best,
        "unselected_above_the_run_best": len({tuple(r["sequence"]) for r in rows if r["raw_score"] is not None and r["raw_score"] > run_best}),
        "distinct_feasible_never_scored_by_the_run": sum(r["raw_score"] is not None for r in never),
        "distinct_at_the_run_best_never_scored_by_the_run": sum(r["raw_score"] is not None and r["raw_score"] >= run_best for r in never),
        "rounds": by_round,
    }


# ------------------------------------------------------------------ report


def pct(x: "float | None") -> str:
    return "" if x is None else f"{100 * x:.1f}%"


def num(x: "float | None", digits: int = 3) -> str:
    return "" if x is None else f"{x:.{digits}f}"


def render(record: dict) -> str:
    a, o, s = record["analysis"], record["oracle"], record["source"]
    rounds = a["rounds"]
    lines = [
        f"# Unselected candidate pools of `{s['run']}`, scored after the fact", "",
        f"Diagnostic `{record['diagnostic']}`, {record['created_utc']}, commit `{(record['git']['commit'] or 'unknown')[:7]}`"
        f"{' (modified tree)' if record['git']['dirty'] else ''}. CPU only: no model was loaded and nothing was generated.", "",
        record["purpose"], "",
        "## What was scored", "",
        f"- Rounds {', '.join(str(t) for t in s['rounds'])} of the finished run `{s['run']}` (configuration `{s['config_name']}`). Each round's pool was rebuilt from "
        "its recorded generation attempts and reproduces the selection the run recorded; the run's files match the hashes the run wrote, and its record and ledger "
        "are unchanged after the diagnostic.",
        f"- **{a['unselected_sequence_rounds']:,} unselected candidates** (sequence-rounds), {a['distinct_unselected_sequences']:,} distinct sequences. "
        f"{a['distinct_the_run_never_scored']:,} of the distinct ones were never scored by the run; the other {a['distinct_the_run_scored_in_some_round']:,} were "
        "selected and scored by the run in another round.",
        f"- Ledger `{o['ledger']}`, experiment `{o['experiment_id']}`, fingerprint `{o['config_fingerprint']}`: {o['oracle_calls_total']:,} submissions, "
        f"**{o['oracle_calls_unique']:,} new oracle evaluations** (cap {o['budget']:,}), {o['cache_hits']:,} repeats of a sequence unselected in more than one round. "
        "The cache started empty.",
        f"- Agreement with the run: {a['labels_compared_with_the_run']:,} sequences have a label from the run as well; "
        f"{a['labels_that_differ_from_the_run']} differ.",
        "- These labels are diagnostic data. They enter no optimization archive and no curve of the run, and a sequence listed here is not a discovery of the run.", "",
        "## Result", "",
        f"- The run's best fitness: {a['run_best_fitness']:.6g}. Best fitness among the unselected candidates: "
        f"{'none feasible' if a['best_fitness_among_unselected'] is None else format(a['best_fitness_among_unselected'], '.6g')}.",
        f"- **Unselected sequences above the run's best: {a['unselected_above_the_run_best']}.**",
        f"- Of the {a['distinct_the_run_never_scored']:,} sequences the run never scored, {a['distinct_feasible_never_scored_by_the_run']:,} are feasible and "
        f"{a['distinct_at_the_run_best_never_scored_by_the_run']:,} are at the run's best fitness.", "",
        "## Selected and unselected candidates, by round", "",
        "The selection is a uniform sample of the pool, so the two groups should look alike. *Novel*: the run held no label for the sequence when the round began. "
        "*Fitter than its seeds*: fitter than every seed the sequence was reached from.", "",
        "| Round | Incumbent before | Group | Candidates | Feasible | Mean fitness of feasible | Best | At the incumbent or above | Above the incumbent | Fitter than its seeds | "
        "Novel | Novel feasible | Novel above the incumbent |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for t, r in rounds.items():
        for label, key in (("selected (the run)", "selected_by_the_run"), ("unselected (this diagnostic)", "unselected")):
            d, n = r[key], r[key + "_novel"]
            lines.append(f"| {t} | {r['incumbent_before']:.6g} | {label} | {d['candidates']:,} | {d['feasible']:,} ({pct(d['feasible_rate'])}) | "
                         f"{num(d['mean_fitness_of_feasible'])} | {'' if d['best_fitness'] is None else format(d['best_fitness'], '.6g')} | "
                         f"{d['at_or_above_the_incumbent']:,} | {d['above_the_incumbent']:,} | {d['fitter_than_every_seed_they_came_from']:,} | "
                         f"{n['candidates']:,} | {n['feasible']:,} | {n['above_the_incumbent']:,} |")
    lines += ["", "Seeds of each round by fitness: " + "; ".join(
        f"round {t}: " + ", ".join(f"{k}: {v}" for k, v in r["seed_fitness_counts"].items()) for t, r in rounds.items()) + ".", "",
        "## Fitness of the unselected candidates", ""]
    levels = sorted({k for r in rounds.values() for k in r["unselected"]["fitness_counts"] if k != "infeasible"}, key=float)
    lines += ["| Round | infeasible | " + " | ".join(levels) + " |", "|---|---|" + "---|" * len(levels)]
    for t, r in rounds.items():
        c = r["unselected"]["fitness_counts"]
        lines.append(f"| {t} | {c.get('infeasible', 0):,} | " + " | ".join(f"{c.get(k, 0):,}" for k in levels) + " |")
    lines += ["", "## The whole pool by likelihood", "",
              "Selected and unselected candidates together, now all labelled, in equal-count bins of the normalized log-likelihood the generating adapter gave them "
              "(bin 1 the least likely). This is what a likelihood filter on the acquisition would have kept or dropped.", "",
              "| Round | Bin | Normalized log-likelihood | Candidates | Feasible | Mean fitness of feasible | Best | At the incumbent or above | Above the incumbent |",
              "|---|---|---|---|---|---|---|---|---|"]
    for t, r in rounds.items():
        for b in r["whole_pool_by_likelihood"]:
            lines.append(f"| {t} | {b['bin']} | {b['normalized_logp_from']:.3f} to {b['normalized_logp_to']:.3f} | {b['candidates']:,} | "
                         f"{b['feasible']:,} ({pct(b['feasible_rate'])}) | {num(b['mean_fitness_of_feasible'])} | "
                         f"{'' if b['best_fitness'] is None else format(b['best_fitness'], '.6g')} | {b['at_or_above_the_incumbent']:,} | {b['above_the_incumbent']:,} |")
    lines += ["", "## Accounting", "",
              f"- New oracle evaluations of this diagnostic: {o['oracle_calls_unique']:,}, on its own ledger. They are calibration cost of the branch, reported apart "
              "from the run's evaluations and from the GA's.",
              f"- The source run's record (`{s['run_json_sha256'][:16]}`) and ledger (`{s['ledger_sha256'][:16]}`) have the same hashes after the diagnostic as before."]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--check", action="store_true", help="verify the configuration and the source run; score nothing, write nothing")
    parser.add_argument("--report-only", action="store_true", help="rewrite report.md from diagnostic.json")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.check:
        print(json.dumps(check(config), indent=2))
        print("inputs verified; nothing was scored")
        return 0
    if args.out_dir is None:
        raise SystemExit("--out-dir is required")
    if args.report_only:
        record = read_json(args.out_dir / RECORD)
        (args.out_dir / REPORT).write_text(render(record) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {recorded(args.out_dir / REPORT)}")
        return 0
    return score(config, args.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
