#!/usr/bin/env python
"""Decoding calibration of SFT checkpoints on prompts from the GA archive (one refinement step).

Phases B and C of the SFT capacity and exploration investigation. Two fixed
prompt cohorts from the initial GA archive (the 16 elite sequences of the B3
validation, and 16 feasible sequences drawn uniformly from the rest), eight
temperatures, 16 candidates per prompt and two decoding seeds: 8,192
generation attempts per checkpoint. Stages, each its own command:

``prompts``   build the cohorts and what is known about every prompt from
              existing data (CPU, no model, no oracle);
``generate``  the temperature sweep for one checkpoint (GPU): every attempt is
              stored with its parent; parseable outputs get their untempered
              length-normalized likelihood given the parent. No oracle object
              exists in this stage;
``report``    oracle-free diagnostics for every checkpoint generated so far,
              with prompt-level intervals, and the plots;
``figures``   redraw the plots from the saved ``oracle_free.json`` without
              rewriting the report;
``select``    the temperatures to score for each checkpoint, by a rule fixed in
              the configuration, from oracle-free counts only. Refuses to run
              once a ledger exists;
``score``     for every selected checkpoint, temperature and cohort: GA labels
              for the outputs the GA already scored, and the tracked oracle for
              a uniform sample of up to 128 of the others. One calibration
              ledger; the labels never enter an optimization archive;
``summary``   after ``score``: the primary table, comparisons with the reference
              checkpoint and the novel sequences above the GA incumbent (no model,
              no oracle call).

Reuses ``search.backend.ModelBackend`` (generation with top-p 1 and the
existing truncation and parsing; likelihoods through ``completion_logps``),
``search.acquire``, ``es.archive.SeededOracle`` and ``data.sft_pairs``.

    python scripts/archive_decoding.py prompts
    python scripts/archive_decoding.py generate --checkpoint 160m-lora-step98
    python scripts/archive_decoding.py report
    python scripts/archive_decoding.py select
    python scripts/archive_decoding.py score
    python scripts/archive_decoding.py summary
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

GA_ROOT = ROOT / "data" / "ga_init"
SFT_ROOT = ROOT / "data" / "sft"
DEFAULT_CONFIG = ROOT / "configs" / "exploration" / "archive_decoding_v1.json"
B3_RESULT = ROOT / "results" / "marge" / "b3-search-validation-160m-step98" / "search_validation.json"
COHORTS = ("elite", "uniform")
COHORT_TITLES = {"elite": "Elite prompts", "uniform": "Uniform archive prompts"}


# ---------------------------------------------------------------- small helpers


def key(sequence) -> tuple:
    return tuple(int(v) for v in sequence)


def hamming(a, b) -> int:
    return sum(x != y for x, y in zip(a, b))


def rel(path: Path) -> str:
    """The path relative to the repository, or as it is when it lies outside."""
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def provenance() -> dict:
    import importlib.metadata as md

    from train_sft import git_state

    from llome_es import env_info

    return {"git": git_state(), "packages": {name: md.version(name) for name in ("torch", "transformers", "peft", "numpy")}, "environment": env_info.collect(),
            "command": " ".join(sys.argv)}


def load_ga(config: dict) -> tuple[list[dict], dict]:
    """The GA archive's rows and its labels: sequence -> fitness, ``None`` if infeasible."""
    ga_dir = GA_ROOT / config["initial_archive"]["ga_run"]
    if sha256(ga_dir / "sequences.jsonl") != config["initial_archive"]["sequences_sha256"]:
        raise SystemExit("the GA archive is not the one named in the configuration")
    rows = read_jsonl(ga_dir / "sequences.jsonl")
    return rows, {key(r["sequence"]): (float(r["raw_score"]) if r["feasible"] else None) for r in rows}


def mean_ci(values, seed: int = 0) -> dict:
    """Mean of per-prompt values with a 95% bootstrap interval over the prompts."""
    from llome_es.sft.evaluation import bootstrap_mean_ci

    values = [float(v) for v in values]
    if not values:
        return {"mean": None, "low": None, "high": None, "n": 0}
    ci = bootstrap_mean_ci(values, seed=seed)
    return {"mean": ci["mean"], "low": ci["low"], "high": ci["high"], "n": ci["n"]}


# ---------------------------------------------------------------- prompts


def membership(dataset_dir: Path) -> dict[str, Counter]:
    """How often each sequence is the input and the target of a pair, in the training and the validation split."""
    out = {}
    for split in ("train", "val"):
        rows = read_jsonl(dataset_dir / f"{split}.jsonl")
        out[f"{split}_input"] = Counter(key(r["input"]) for r in rows)
        out[f"{split}_target"] = Counter(key(r["target"]) for r in rows)
    return out


def prompt_metadata(sequence, labels: dict, member: dict[str, Counter], radius: int) -> dict:
    """What existing data say about a prompt. No oracle call: ``labels`` are the GA's."""
    s = key(sequence)
    fitness = labels[s]
    if fitness is None:
        raise ValueError("a prompt must be a feasible GA sequence")
    feasible = {k: v for k, v in labels.items() if v is not None}
    best = max(feasible.values())
    best_distances = [hamming(s, k) for k, v in feasible.items() if v == best]
    higher = [(hamming(s, k), v) for k, v in feasible.items() if v > fitness]
    near = [v for d, v in higher if d <= radius]
    counts = {name: int(c[s]) for name, c in member.items()}
    in_train = counts["train_input"] + counts["train_target"] > 0
    in_val = counts["val_input"] + counts["val_target"] > 0
    return {
        "fitness": fitness, "pairs_as": counts,
        "sft_training_input": counts["train_input"] > 0, "sft_training_target": counts["train_target"] > 0,
        "validation_split_only": in_val and not in_train, "in_no_sft_pair": not in_train and not in_val,
        "hamming_to_nearest_best_ga_sequence": min(best_distances), "best_ga_fitness": best, "best_ga_sequences": len(best_distances),
        "higher_fitness_ga_sequences": len(higher), f"higher_fitness_neighbours_within_{radius}": len(near),
        f"max_improvement_among_neighbours_within_{radius}": (max(near) - fitness) if near else 0.0,
    }


def build_prompts(config: dict) -> dict:
    import numpy as np

    from llome_es.es.archive import SequenceArchive
    from llome_es.search import select_seeds

    rows, labels = load_ga(config)
    archive = SequenceArchive(rows)
    elite_cfg, uniform_cfg = config["cohorts"]["elite"], config["cohorts"]["uniform"]
    elite, elite_info = select_seeds(archive.pool_feasible(), archive.feasible(), elite_cfg["count"], elite_cfg["selection_seed"])
    same_as_b3 = None
    if B3_RESULT.exists():
        recorded = [key(s) for s in json.loads(B3_RESULT.read_text(encoding="utf-8"))["seeds"]["sequences"]]
        same_as_b3 = recorded == [key(s) for s in elite]
        if not same_as_b3:
            raise SystemExit("the elite cohort is not the seed set of the B3 validation")
    rest = sorted(k for k, v in labels.items() if v is not None and k not in set(elite))
    rng = np.random.default_rng(uniform_cfg["selection_seed"])
    uniform = [rest[i] for i in rng.choice(len(rest), size=uniform_cfg["count"], replace=False)]
    member = membership(SFT_ROOT / config["sft_dataset"])
    prompts = []
    for cohort, sequences in (("elite", elite), ("uniform", uniform)):
        for sequence in sequences:
            prompts.append({"prompt_index": len(prompts), "cohort": cohort, "sequence": list(sequence), **prompt_metadata(sequence, labels, member, config["neighbour_distance"])})
    return {"config": config["name"], "instance_id": config["instance_id"], "ga_run": config["initial_archive"]["ga_run"],
            "ga_sequences": len(labels), "ga_feasible": sum(v is not None for v in labels.values()),
            "elite": {**elite_cfg, "same_as_b3_validation_seeds": same_as_b3, "cutoff_fitness": elite_info.get("cutoff_fitness")},
            "uniform": {**uniform_cfg, "drawn_from": len(rest)}, "oracle_calls": 0, "prompts": prompts}


def render_prompts(p: dict, radius: int) -> str:
    lines = ["# Prompt cohorts", "",
             f"GA archive `{p['ga_run']}` ({p['ga_sequences']:,} distinct sequences, {p['ga_feasible']} feasible). Everything here is from existing labels and the SFT dataset; no oracle call.",
             f"Elite: the {p['elite']['count']} fittest feasible GA sequences (seed {p['elite']['selection_seed']}); the same as the B3 validation's seeds: {p['elite']['same_as_b3_validation_seeds']}. "
             f"Uniform: {p['uniform']['count']} drawn uniformly from the other {p['uniform']['drawn_from']} feasible GA sequences (seed {p['uniform']['selection_seed']}).", "",
             f"| # | Cohort | Fitness | Training pairs as input | as target | Validation pairs as input | as target | Distance to the nearest best GA sequence | Higher-fitness GA sequences within {radius} | Largest improvement among them |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for q in p["prompts"]:
        c = q["pairs_as"]
        lines.append(f"| {q['prompt_index']} | {q['cohort']} | {q['fitness']:.6g} | {c['train_input']} | {c['train_target']} | {c['val_input']} | {c['val_target']} | "
                     f"{q['hamming_to_nearest_best_ga_sequence']} | {q[f'higher_fitness_neighbours_within_{radius}']} | {q[f'max_improvement_among_neighbours_within_{radius}']:.6g} |")
    lines.append("")
    for cohort in COHORTS:
        qs = [q for q in p["prompts"] if q["cohort"] == cohort]
        lines.append(f"- **{cohort}**: fitness {min(q['fitness'] for q in qs):.6g} to {max(q['fitness'] for q in qs):.6g} (mean {statistics.fmean(q['fitness'] for q in qs):.4f}); "
                     f"{sum(q['sft_training_input'] for q in qs)} of {len(qs)} are a training input, {sum(q['sft_training_target'] for q in qs)} a training target, "
                     f"{sum(q['validation_split_only'] for q in qs)} appear in the validation split only, {sum(q['in_no_sft_pair'] for q in qs)} in no pair; "
                     f"{sum(q[f'higher_fitness_neighbours_within_{radius}'] > 0 for q in qs)} have a known fitter sequence within {radius} positions.")
    lines += ["", "Input membership, target membership and fitness are correlated in this archive; an association of any of them with copying is not causal evidence.", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- generation


def generate(config: dict, name: str, out_root: Path) -> int:
    import torch

    from llome_es.marge import numerics_settings
    from llome_es.search.backend import ModelBackend
    from llome_es.sft.evaluation import invalid_reason
    from llome_es.sft.modeling import default_device, load_tokenizer, load_trained
    from llome_es.sft.parsing import parse_generation
    from llome_es.sft.training import file_sha256, weights_file

    ck, gen = config["checkpoints"][name], config["generation"]
    out_dir = out_root / name
    if (out_dir / "generation.json").exists():
        raise SystemExit(f"{out_dir} already holds a sweep; nothing is overwritten")
    prompts_file = out_root / "prompts.json"
    if not prompts_file.exists():
        raise SystemExit("run the prompts stage first")
    prompts = json.loads(prompts_file.read_text(encoding="utf-8"))["prompts"]
    _, ga_labels = load_ga(config)
    parents = [key(q["sequence"]) for q in prompts]
    scheduled = len(parents) * len(gen["temperatures"]) * gen["candidates"] * len(gen["decoding_seeds"])
    if scheduled != gen["scheduled_generation_attempts"]:
        raise SystemExit("the generation attempts stated in the configuration are not the ones its settings give")

    started = time.perf_counter()
    weights_dir = (ROOT / "checkpoints" / "sft" / ck["run"] / ck["weights"]).resolve()
    weights_hash = file_sha256(weights_file(weights_dir))
    if weights_hash != ck["sha256"]:
        raise SystemExit(f"the weights of {name} are not the ones pinned in the configuration")
    cfg = json.loads((weights_dir.parent / "run.json").read_text())["config"]
    device = default_device()
    tokenizer = load_tokenizer(cfg["model_name"], cfg["revision"])
    model = load_trained(weights_dir, cfg).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    lora_parameters = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
    backend = ModelBackend(model, tokenizer, max_new_tokens=gen["max_new_tokens"], batch_prompts=gen["batch_prompts"], score_batch=gen["score_batch"])
    out_dir.mkdir(parents=True, exist_ok=True)

    occurrences, by_temperature = [], []
    for temperature in gen["temperatures"]:
        seconds, peak = 0.0, 0.0
        first = len(occurrences)
        for replicate, seed in enumerate(gen["decoding_seeds"]):
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            texts, elapsed = backend.generate(parents, temperature=temperature, samples=gen["candidates"], seed=seed)
            seconds += elapsed
            if device.type == "cuda":
                peak = max(peak, torch.cuda.max_memory_allocated(device) / 1024**2)
            for q, parent, group in zip(prompts, parents, texts):
                for c, text in enumerate(group):
                    sequence = parse_generation(text)
                    occurrences.append({
                        "checkpoint": name, "cohort": q["cohort"], "prompt_index": q["prompt_index"], "temperature": temperature, "replicate": replicate, "decoding_seed": seed,
                        "candidate": c, "parent": list(parent), "text": text, "parsed": sequence is not None, "sequence": sequence,
                        "invalid_reason": None if sequence is not None else invalid_reason(text),
                        "copy_of_parent": sequence is not None and key(sequence) == parent,
                        "hamming_to_parent": hamming(sequence, parent) if sequence is not None else None,
                        "in_ga_archive": sequence is not None and key(sequence) in ga_labels,
                        "logp": None, "completion_tokens": None, "normalized_logp": None,
                    })
        step = occurrences[first:]
        by_temperature.append({"temperature": temperature, "generation_attempts": len(step), "generation_seconds": seconds, "peak_gpu_memory_mib": round(peak, 1),
                               "parsed": sum(o["parsed"] for o in step)})
        print(f"  T {temperature}: parsed {by_temperature[-1]['parsed']}/{len(step)}, copies {sum(o['copy_of_parent'] for o in step)}, "
              f"distinct novel {len({key(o['sequence']) for o in step if o['parsed'] and not o['in_ga_archive']})}, {seconds:.1f} s", flush=True)
    if len(occurrences) != scheduled:
        raise SystemExit("the number of generation attempts is not the scheduled one")

    # Untempered likelihood of every distinct (parent, output) pair, and of the copy of every prompt whether or not it was generated.
    pairs = sorted({(o["prompt_index"], key(o["sequence"])) for o in occurrences if o["parsed"]} | {(q["prompt_index"], parents[q["prompt_index"]]) for q in prompts})
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    logps, lengths, rescoring_seconds = backend.score([parents[i] for i, _ in pairs], [s for _, s in pairs])
    rescoring_peak = torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else 0.0
    value = {pair: (float(lp), int(n)) for pair, lp, n in zip(pairs, logps, lengths)}
    for o in occurrences:
        if o["parsed"]:
            lp, n = value[(o["prompt_index"], key(o["sequence"]))]
            o["logp"], o["completion_tokens"], o["normalized_logp"] = lp, n, lp / n
    copy_logp = {q["prompt_index"]: value[(q["prompt_index"], parents[q["prompt_index"]])][0] / value[(q["prompt_index"], parents[q["prompt_index"]])][1] for q in prompts}

    write_jsonl(out_dir / "occurrences.jsonl", occurrences)
    summary = {
        "checkpoint": name, "config": config["name"], "run": ck["run"], "weights": ck["weights"], "step": ck["step"], "model_size": ck["model_size"],
        "base_model": cfg["model_name"], "revision": cfg["revision"], "full_finetune": bool(cfg.get("full_finetune")), "lora": None if cfg.get("full_finetune") else cfg["lora"],
        "trainable_parameters_in_sft": lora_parameters if not cfg.get("full_finetune") else sum(p.numel() for p in model.parameters()),
        "weights_sha256": weights_hash, "weights_unchanged_after_the_run": file_sha256(weights_file(weights_dir)) == weights_hash,
        "device": str(device), "numerics": numerics_settings(model), "generation": gen, "prompts": len(prompts), "generation_attempts": len(occurrences),
        "by_temperature": by_temperature, "generation_seconds": sum(t["generation_seconds"] for t in by_temperature),
        "peak_gpu_memory_mib_generation": max(t["peak_gpu_memory_mib"] for t in by_temperature),
        "rescoring": {"pairs": len(pairs), "seconds": rescoring_seconds, "peak_gpu_memory_mib": round(rescoring_peak, 1), "attention_kernel": "math (completion_logps)"},
        "copy_normalized_logp_by_prompt": copy_logp, "oracle": "none: no oracle object exists in this stage", "confirmatory_prompts_read": False,
        "occurrences_file": "occurrences.jsonl", "occurrences_sha256": sha256(out_dir / "occurrences.jsonl"), "wall_seconds": time.perf_counter() - started, **provenance(),
    }
    write_json(out_dir / "generation.json", summary)
    print(f"{name}: {len(occurrences)} attempts, generation {summary['generation_seconds']:.0f} s, rescoring {rescoring_seconds:.0f} s, peak {summary['peak_gpu_memory_mib_generation']:.0f} MiB")
    return 0


# ---------------------------------------------------------------- oracle-free diagnostics


def cell_metrics(records: list[dict], ga_labels: dict, copy_logp: "dict | None" = None) -> dict:
    """Oracle-free diagnostics of the attempts of one checkpoint, temperature and cohort. Nothing here knows fitness or feasibility of an output."""
    n = len(records)
    parsed = [r for r in records if r["parsed"]]
    copies = [r for r in parsed if r["copy_of_parent"]]
    noncopies = [r for r in parsed if not r["copy_of_parent"]]
    novel = [r for r in parsed if key(r["sequence"]) not in ga_labels]
    by_prompt: dict[int, list[dict]] = defaultdict(list)
    for r in records:
        by_prompt[r["prompt_index"]].append(r)
    per_prompt = {}
    for p, rs in sorted(by_prompt.items()):
        ps = [r for r in rs if r["parsed"]]
        nc = [r for r in ps if not r["copy_of_parent"]]
        nv = [r for r in ps if key(r["sequence"]) not in ga_labels]
        best_noncopy = max((r["normalized_logp"] for r in nc if r["normalized_logp"] is not None), default=None)
        per_prompt[p] = {
            "attempts": len(rs), "parse_rate": len(ps) / len(rs), "copy_rate": (len(ps) - len(nc)) / len(rs), "noncopy_rate": len(nc) / len(rs), "novel_rate": len(nv) / len(rs),
            "distinct_noncopies": len({key(r["sequence"]) for r in nc}), "distinct_novel": len({key(r["sequence"]) for r in nv}),
            "mean_hamming": statistics.fmean(r["hamming_to_parent"] for r in ps) if ps else None,
            "best_noncopy_normalized_logp": best_noncopy,
            "a_generated_noncopy_is_more_likely_than_the_copy": None if copy_logp is None or best_noncopy is None else best_noncopy > copy_logp[p],
        }
    prompts = len(per_prompt)
    distances = [r["hamming_to_parent"] for r in parsed]
    more_likely = [v["a_generated_noncopy_is_more_likely_than_the_copy"] for v in per_prompt.values()]
    return {
        "attempts": n, "prompts": prompts, "parsed": len(parsed), "parse_rate": len(parsed) / n, "unparseable_rate": 1 - len(parsed) / n,
        "invalid_reasons": dict(Counter(r["invalid_reason"] for r in records if not r["parsed"])),
        "copies": len(copies), "copy_rate": len(copies) / n, "copy_rate_of_parsed": len(copies) / len(parsed) if parsed else None,
        "noncopies": len(noncopies), "noncopy_rate": len(noncopies) / n, "noncopy_rate_of_parsed": len(noncopies) / len(parsed) if parsed else None,
        "novel_occurrences": len(novel), "novel_rate": len(novel) / n,
        "distinct_parseable": len({key(r["sequence"]) for r in parsed}), "distinct_noncopies": len({key(r["sequence"]) for r in noncopies}),
        "distinct_novel": len({key(r["sequence"]) for r in novel}),
        "mean_hamming": statistics.fmean(distances) if distances else None,
        "mean_hamming_of_noncopies": statistics.fmean(r["hamming_to_parent"] for r in noncopies) if noncopies else None,
        "max_hamming": max(distances, default=None), "hamming_histogram": {str(d): c for d, c in sorted(Counter(distances).items())},
        "prompts_with_a_noncopy": sum(v["distinct_noncopies"] > 0 for v in per_prompt.values()) / prompts,
        "prompts_with_a_novel_sequence": sum(v["distinct_novel"] > 0 for v in per_prompt.values()) / prompts,
        "mean_normalized_logp_of_copies": statistics.fmean(r["normalized_logp"] for r in copies) if copies else None,
        "mean_normalized_logp_of_noncopies": statistics.fmean(r["normalized_logp"] for r in noncopies) if noncopies else None,
        "mean_copy_normalized_logp_over_prompts": statistics.fmean(copy_logp[p] for p in per_prompt) if copy_logp is not None else None,
        "prompts_where_a_generated_noncopy_is_more_likely_than_the_copy": sum(bool(v) for v in more_likely), "prompts_with_a_scored_noncopy": sum(v is not None for v in more_likely),
        "intervals": {name: mean_ci([v[name] for v in per_prompt.values()]) for name in ("parse_rate", "copy_rate", "noncopy_rate", "novel_rate", "distinct_novel")},
        "per_prompt": per_prompt,
    }


def load_checkpoint(out_root: Path, name: str) -> "tuple[dict, list[dict]] | None":
    folder = out_root / name
    if not (folder / "generation.json").exists():
        return None
    summary = json.loads((folder / "generation.json").read_text(encoding="utf-8"))
    if sha256(folder / "occurrences.jsonl") != summary["occurrences_sha256"]:
        raise SystemExit(f"the occurrences of {name} are not the ones its summary describes")
    return summary, read_jsonl(folder / "occurrences.jsonl")


def oracle_free(config: dict, out_root: Path) -> dict:
    _, ga_labels = load_ga(config)
    temperatures = config["generation"]["temperatures"]
    out = {"config": config["name"], "temperatures": temperatures, "checkpoints": {}, "comparisons": {}}
    for name in config["checkpoints"]:
        loaded = load_checkpoint(out_root, name)
        if loaded is None:
            continue
        summary, occurrences = loaded
        copy_logp = {int(k): v for k, v in summary["copy_normalized_logp_by_prompt"].items()}
        cells = {}
        for cohort in COHORTS + ("both",):
            cells[cohort] = {}
            for t in temperatures:
                records = [o for o in occurrences if o["temperature"] == t and (cohort == "both" or o["cohort"] == cohort)]
                cells[cohort][str(t)] = cell_metrics(records, ga_labels, copy_logp)
        out["checkpoints"][name] = {"summary": {k: summary[k] for k in ("step", "model_size", "base_model", "trainable_parameters_in_sft", "weights_sha256", "generation_attempts",
                                                                        "by_temperature", "generation_seconds", "peak_gpu_memory_mib_generation", "rescoring", "git")},
                                    "cells": cells}
    reference = config["reference_checkpoint"]
    if reference in out["checkpoints"]:
        for name, data in out["checkpoints"].items():
            if name == reference:
                continue
            comparison = {}
            for cohort in COHORTS:
                comparison[cohort] = {}
                for t in temperatures:
                    a, b = data["cells"][cohort][str(t)]["per_prompt"], out["checkpoints"][reference]["cells"][cohort][str(t)]["per_prompt"]
                    comparison[cohort][str(t)] = {m: mean_ci([a[p][m] - b[p][m] for p in a]) for m in ("parse_rate", "copy_rate", "novel_rate", "distinct_novel")}
            out["comparisons"][name] = comparison
    return out


def pct(x, digits: int = 1) -> str:
    return "" if x is None else f"{100 * x:.{digits}f}"


def num(x, digits: int = 2) -> str:
    return "" if x is None else f"{x:.{digits}f}"


def render_oracle_free(r: dict, config: dict, figures: "list[str]") -> str:
    gen = config["generation"]
    lines = ["# Decoding on GA-archive prompts: oracle-free diagnostics", "",
             f"Configuration `{r['config']}`. Per checkpoint: 16 elite and 16 uniform archive prompts, temperatures {', '.join(str(t) for t in gen['temperatures'])}, {gen['candidates']} candidates per prompt, "
             f"decoding seeds {gen['decoding_seeds']} (the same at every temperature and for every checkpoint), top-p 1, {gen['max_new_tokens']} new tokens, one refinement step, no constrained decoding: "
             f"{gen['scheduled_generation_attempts']:,} attempts. Written by `scripts/archive_decoding.py report`.", "",
             "**No output was scored here.** \"Novel\" means not in the GA archive; it says nothing about feasibility. A copy is an output equal to its prompt. Rates are over all attempts unless a column says otherwise. "
             "With 512 attempts per cell and 16 prompts per cohort, intervals are 95% bootstrap intervals over prompts. One prompt sample per cohort and two decoding seeds: nothing is replicated beyond that.", ""]
    for name, data in r["checkpoints"].items():
        s = data["summary"]
        lines += [f"## {name}", "", f"{s['base_model']}, step {s['step']}, {s['trainable_parameters_in_sft']:,} trained parameters, weights `{s['weights_sha256'][:16]}`. "
                  f"Generation {s['generation_seconds']:.0f} s for {s['generation_attempts']:,} attempts ({s['generation_attempts'] / s['generation_seconds']:.0f} per second), peak {s['peak_gpu_memory_mib_generation']:,.0f} MiB; "
                  f"likelihoods of {s['rescoring']['pairs']:,} distinct (parent, output) pairs {s['rescoring']['seconds']:.0f} s, peak {s['rescoring']['peak_gpu_memory_mib']:,.0f} MiB.", ""]
        for cohort in COHORTS:
            lines += [f"### {COHORT_TITLES[cohort]}", "",
                      "| T | Parse % | Copies % | Non-copies % | Non-copies % of parsed | Distinct parseable | Distinct non-copies | Distinct novel | Mean Hamming to the parent: parsed | non-copies | largest | Prompts with a non-copy % | with a novel sequence % | Log-likelihood per token: copy (mean over prompts) | non-copies generated | Prompts where a generated non-copy is more likely than the copy |",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for t in r["temperatures"]:
                c = data["cells"][cohort][str(t)]
                ci = c["intervals"]
                lines.append(f"| {t} | {pct(c['parse_rate'])} [{pct(ci['parse_rate']['low'])}, {pct(ci['parse_rate']['high'])}] | {pct(c['copy_rate'])} [{pct(ci['copy_rate']['low'])}, {pct(ci['copy_rate']['high'])}] | "
                             f"{pct(c['noncopy_rate'])} | {pct(c['noncopy_rate_of_parsed'])} | {c['distinct_parseable']} | {c['distinct_noncopies']} | {c['distinct_novel']} | {num(c['mean_hamming'])} | "
                             f"{num(c['mean_hamming_of_noncopies'])} | {'' if c['max_hamming'] is None else c['max_hamming']} | {pct(c['prompts_with_a_noncopy'], 0)} | {pct(c['prompts_with_a_novel_sequence'], 0)} | "
                             f"{num(c['mean_copy_normalized_logp_over_prompts'], 3)} | {num(c['mean_normalized_logp_of_noncopies'], 3)} | {c['prompts_where_a_generated_noncopy_is_more_likely_than_the_copy']} of {c['prompts']} |")
            lines.append("")
        reasons = Counter()
        for t in r["temperatures"]:
            reasons.update(data["cells"]["both"][str(t)]["invalid_reasons"])
        lines += ["Unparseable outputs over all temperatures, by reason: " + (", ".join(f"{k} {v}" for k, v in reasons.most_common()) or "none") + ".", "",
                  "| T | Generation seconds (1,024 attempts) | Peak GPU MiB |", "|---|---|---|"]
        lines += [f"| {t['temperature']} | {t['generation_seconds']:.1f} | {t['peak_gpu_memory_mib']:,.0f} |" for t in s["by_temperature"]]
        lines.append("")
    if len(r["checkpoints"]) > 1:
        names = list(r["checkpoints"])
        lines += ["## Checkpoints side by side", ""]
        for cohort in COHORTS:
            for title, metric, fmt in (("Parse %", "parse_rate", pct), ("Copies %", "copy_rate", pct), ("Distinct novel outputs (of 512 attempts)", "distinct_novel", lambda v: str(v)),
                                       ("Distinct parseable non-copies", "distinct_noncopies", lambda v: str(v))):
                lines += [f"**{COHORT_TITLES[cohort]}: {title}**", "", "| T | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
                lines += [f"| {t} | " + " | ".join(fmt(r["checkpoints"][n]["cells"][cohort][str(t)][metric]) for n in names) + " |" for t in r["temperatures"]]
                lines.append("")
        if r["comparisons"]:
            lines += [f"### Differences from {config['reference_checkpoint']}, paired by prompt", "",
                      "Mean over the 16 prompts of the cohort of (checkpoint minus reference), with a 95% bootstrap interval over prompts; `*` marks an interval that excludes zero. Not corrected for the number of comparisons.", ""]
            for name, comparison in r["comparisons"].items():
                for cohort in COHORTS:
                    lines += [f"**{name}, {COHORT_TITLES[cohort].lower()}**", "", "| T | Parse rate, points | Copy rate, points | Novel outputs per attempt, points | Distinct novel outputs per prompt |", "|---|---|---|---|---|"]
                    for t in r["temperatures"]:
                        d = comparison[cohort][str(t)]

                        def cell(m, scale=100.0, digits=1):
                            v = d[m]
                            star = "*" if (v["low"] > 0 or v["high"] < 0) else ""
                            return f"{scale * v['mean']:+.{digits}f} [{scale * v['low']:+.{digits}f}, {scale * v['high']:+.{digits}f}]{star}"

                        lines.append(f"| {t} | {cell('parse_rate')} | {cell('copy_rate')} | {cell('novel_rate')} | {cell('distinct_novel', 1.0, 2)} |")
                    lines.append("")
    if figures:
        lines += ["## Plots", ""] + [f"- `{f}`" for f in figures] + [""]
    return "\n".join(lines)


# ---------------------------------------------------------------- plots

SERIES = [("#257de0", "o"), ("#f47230", "s"), ("#00b894", "^"), ("#f2a600", "D"), ("#ee7fac", "v")]  # fixed order: colour and marker follow the checkpoint
INK, SECONDARY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def make_plots(r: dict, config: dict, figures_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [n for n in config["checkpoints"] if n in r["checkpoints"]]
    style = {n: SERIES[list(config["checkpoints"]).index(n)] for n in names}
    temperatures = r["temperatures"]
    figures_dir.mkdir(parents=True, exist_ok=True)

    def panels(title: str, ylabel: str):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, facecolor="white")
        for ax, cohort in zip(axes, COHORTS):
            ax.set_title(COHORT_TITLES[cohort], fontsize=11, color=INK, loc="left")
            ax.grid(True, axis="y", color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(AXIS)
            ax.tick_params(colors=SECONDARY, length=0, labelsize=9)
        axes[0].set_ylabel(ylabel, color=SECONDARY, fontsize=10)
        fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=INK)
        return fig, axes

    def finish(fig, axes, path: Path, xlabel: str):
        for ax in axes:
            ax.set_xlabel(xlabel, color=SECONDARY, fontsize=10)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=9, labelcolor=INK)
        fig.tight_layout(rect=(0, 0.07, 1, 0.95))
        fig.savefig(path, dpi=150, facecolor="white")
        plt.close(fig)

    def versus_temperature(filename: str, title: str, ylabel: str, value, percent: bool = False, zero: bool = True) -> str:
        fig, axes = panels(title, ylabel)
        for ax, cohort in zip(axes, COHORTS):
            for n in names:
                colour, marker = style[n]
                ys = [value(r["checkpoints"][n]["cells"][cohort][str(t)]) for t in temperatures]
                ys = [None if y is None else (100 * y if percent else y) for y in ys]
                ax.plot(temperatures, ys, color=colour, marker=marker, markersize=7, linewidth=2, markeredgecolor="white", markeredgewidth=1, label=n)
            ax.set_xticks(temperatures)
            if percent:
                ax.set_ylim(0, 102)
            elif zero:
                ax.set_ylim(bottom=0)
        path = figures_dir / filename
        finish(fig, axes, path, "Sampling temperature")
        return rel(path)

    out = [
        versus_temperature("1_parse_rate.png", "Parse rate by temperature", "Parseable outputs, % of attempts", lambda c: c["parse_rate"], percent=True),
        versus_temperature("2_copy_rate.png", "Exact copies of the parent by temperature", "Copies of the parent, % of attempts", lambda c: c["copy_rate"], percent=True),
        versus_temperature("3_distinct_novel.png", "Distinct novel candidates by temperature (512 attempts per point; not scored)", "Distinct outputs not in the GA archive", lambda c: c["distinct_novel"]),
        versus_temperature("4_mean_hamming.png", "Distance of parseable outputs from the parent by temperature", "Mean Hamming distance to the parent", lambda c: c["mean_hamming"]),
        versus_temperature("5_exploration_coverage.png", "Exploration coverage by temperature", "Prompts with at least one novel output, %", lambda c: c["prompts_with_a_novel_sequence"], percent=True),
    ]
    fig, axes = panels("Parse rate against novel-output yield (one point per temperature; 0.8 to 1.2 labelled)", "Distinct outputs not in the GA archive")
    for ax, cohort in zip(axes, COHORTS):
        for n in names:
            colour, marker = style[n]
            cells = [r["checkpoints"][n]["cells"][cohort][str(t)] for t in temperatures]
            xs, ys = [100 * c["parse_rate"] for c in cells], [c["distinct_novel"] for c in cells]
            ax.plot(xs, ys, color=colour, marker=marker, markersize=7, linewidth=2, markeredgecolor="white", markeredgewidth=1, label=n)
            for t, x, y in zip(temperatures, xs, ys):
                if t in (0.8, 1.0, 1.2):
                    ax.annotate(f"{t}", (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8, color=SECONDARY)
        ax.set_xlim(0, 102)
        ax.set_ylim(bottom=0)
    path = figures_dir / "6_parse_vs_novel.png"
    finish(fig, axes, path, "Parseable outputs, % of attempts")
    out.append(rel(path))
    return out


# ---------------------------------------------------------------- selection of temperatures to score


def choose_temperatures(pooled: dict, scoring: dict) -> dict:
    """The temperatures to score for one checkpoint, from oracle-free counts over both cohorts. ``pooled`` maps a temperature (as a string) to its cell."""
    baselines = [t for t in scoring["baseline_temperatures"]]
    candidates = sorted(float(t) for t in pooled if float(t) not in baselines and float(t) > max(baselines))
    table = {t: {"parse_rate": pooled[str(t)]["parse_rate"], "distinct_novel": pooled[str(t)]["distinct_novel"]} for t in sorted(float(t) for t in pooled)}
    additional: list[float] = []
    if candidates and scoring["additional_temperatures"] >= 1:
        exploratory = max(candidates, key=lambda t: (table[t]["distinct_novel"], -t))
        additional.append(exploratory)
        if scoring["additional_temperatures"] >= 2:
            below = [t for t in candidates if t < exploratory]
            passing = [t for t in below if table[t]["parse_rate"] >= scoring["parse_rate_floor"]]
            if passing:
                additional.append(max(passing))
            elif below:
                additional.append(max(below))
    return {"baselines": baselines, "additional": sorted(additional), "selected": sorted(baselines + additional), "most_distinct_novel": additional[0] if additional else None,
            "table": {str(t): v for t, v in table.items()}}


def select(config: dict, out_root: Path) -> int:
    if (out_root / "calibration_ledger.jsonl").exists():
        raise SystemExit("a calibration ledger exists: the selection must be made before any oracle call")
    report = oracle_free(config, out_root)
    missing = [n for n in config["checkpoints"] if n not in report["checkpoints"]]
    if missing:
        raise SystemExit(f"no sweep yet for: {', '.join(missing)}")
    chosen = {name: choose_temperatures(data["cells"]["both"], config["scoring"]) for name, data in report["checkpoints"].items()}
    selection = {"config": config["name"], "rule": config["scoring"]["rule"], "decided_from": "oracle-free counts over both cohorts (parse rate and distinct outputs not in the GA archive)",
                 "oracle_calls_before_this_selection": 0, "checkpoints": chosen, **provenance()}
    write_json(out_root / "selection.json", selection)
    for name, c in chosen.items():
        print(f"{name}: score T = {c['selected']} (additional: {c['additional']})")
    return 0


# ---------------------------------------------------------------- tracked scoring


def priority(sequence, seed: int) -> int:
    """A seeded pseudo-random rank of a sequence: a function of the sequence and the seed alone."""
    return int.from_bytes(hashlib.sha256(f"{seed}:{json.dumps([int(v) for v in sequence])}".encode()).digest()[:8], "big")


def sample_unlabelled(unlabelled, n: int, seed: int) -> list[tuple]:
    """The ``n`` sequences of smallest priority: a uniform sample without replacement of any fixed set, and nested across sets."""
    return sorted((key(s) for s in unlabelled), key=lambda s: (priority(s, seed), s))[:n]


def scored_metrics(records: list[dict], labels: dict, ga_labels: dict, prompts: list[dict], sampled: list[tuple], pair_settings: dict) -> dict:
    """Diagnostics of one configuration from its labelled outputs.

    ``labels`` holds a fitness (``None`` if infeasible) for every GA-labelled
    output and every sampled one; outputs that were not sampled have no label
    and are counted only as unscored. A sequence generated from several
    prompts keeps all of them: it "improves" if it is fitter than at least one
    prompt that generated it, and the count of those fitter than every such
    prompt is given too.
    """
    import numpy as np

    from llome_es.data.sft_pairs import PairConfig, cap_infeasible_pairs, find_improvement_pairs

    fitness_of_prompt = {q["prompt_index"]: q["fitness"] for q in prompts}
    incumbent = prompts[0]["best_ga_fitness"]
    parents: dict[tuple, set] = defaultdict(set)
    for r in records:
        if r["parsed"]:
            parents[key(r["sequence"])].add(r["prompt_index"])
    distinct = set(parents)
    known = {s for s in distinct if s in ga_labels}
    unlabelled = distinct - known
    sampled_set = set(sampled)
    if not sampled_set <= unlabelled:
        raise ValueError("a sampled sequence is not an unlabelled output of this configuration")
    novel_feasible = {s for s in sampled_set if labels[s] is not None}

    def gains(s):
        return [labels[s] - fitness_of_prompt[p] for p in parents[s]]

    improving_any = {s for s in novel_feasible if any(g > 0 for g in gains(s))}
    improving_all = {s for s in novel_feasible if all(g > 0 for g in gains(s))}
    known_feasible = {s for s in known if ga_labels[s] is not None}
    known_improving = {s for s in known_feasible if any(ga_labels[s] - fitness_of_prompt[p] > 0 for p in parents[s])}
    improving_pairs = [(p, s, labels[s] - fitness_of_prompt[p]) for s in novel_feasible for p in parents[s] if labels[s] > fitness_of_prompt[p]]
    per_prompt = {q["prompt_index"]: {"novel_feasible": 0, "novel_improving": 0} for q in prompts}
    for s in novel_feasible:
        for p in parents[s]:
            per_prompt[p]["novel_feasible"] += 1
            per_prompt[p]["novel_improving"] += labels[s] > fitness_of_prompt[p]
    scale = len(unlabelled) / len(sampled_set) if sampled_set else None

    # Potential PropEn pairs among the labelled outputs of this configuration, together with its prompts (which are labelled GA sequences).
    members = sorted(known | sampled_set | {key(q["sequence"]) for q in prompts})
    values = np.array([(-math.inf if labels.get(s, ga_labels.get(s)) is None else labels.get(s, ga_labels.get(s))) for s in members], dtype=float)
    pair_config = PairConfig(max_distance=pair_settings["max_distance"], n_neighbors=max(2, min(pair_settings["n_neighbors"], len(members))), tie_seed=pair_settings["tie_seed"])
    candidates = find_improvement_pairs(np.array(members, dtype=np.int64), values, pair_config) if len(members) >= 2 else []
    kept = cap_infeasible_pairs(candidates, values, pair_settings["max_proportion_infeasible"], pair_settings["filter_seed"]) if candidates else []
    with_novel = [p for p in kept if members[p.input_index] in sampled_set or members[p.target_index] in sampled_set]
    rewards = [values[p.target_index] - max(values[p.input_index], 0.0) for p in kept]

    attempts = len(records)
    return {
        "generation_attempts": attempts, "distinct_parseable_outputs": len(distinct), "labelled_by_the_ga": len(known), "ga_labelled_feasible": len(known_feasible),
        "ga_labelled_improving_on_a_generating_prompt": len(known_improving), "unlabelled_outputs": len(unlabelled), "newly_scored": len(sampled_set),
        "share_of_unlabelled_scored": len(sampled_set) / len(unlabelled) if unlabelled else None, "unscored_outputs": len(unlabelled) - len(sampled_set),
        "observed": {
            "novel_feasible": len(novel_feasible), "feasible_rate_of_newly_scored": len(novel_feasible) / len(sampled_set) if sampled_set else None,
            "novel_improving_on_a_generating_prompt": len(improving_any), "novel_improving_on_every_generating_prompt": len(improving_all),
            "improving_prompt_output_pairs": len(improving_pairs), "largest_improvement_over_a_generating_prompt": max((g for _, _, g in improving_pairs), default=0.0),
            "novel_above_the_ga_incumbent": sum(labels[s] > incumbent for s in novel_feasible),
            "best_novel_fitness": max((labels[s] for s in novel_feasible), default=None),
            "best_fitness_among_labelled_outputs": max([labels[s] for s in novel_feasible] + [ga_labels[s] for s in known_feasible], default=None),
            "fitness_of_newly_scored": {**{f"{v:.6g}": c for v, c in sorted(Counter(labels[s] for s in novel_feasible).items())}, "infeasible": len(sampled_set) - len(novel_feasible)},
            "novel_feasible_per_new_oracle_evaluation": len(novel_feasible) / len(sampled_set) if sampled_set else None,
            "novel_feasible_per_generation_attempt": len(novel_feasible) / attempts,
            "novel_feasible_per_prompt": mean_ci([v["novel_feasible"] for v in per_prompt.values()]),
            "novel_improving_per_prompt": mean_ci([v["novel_improving"] for v in per_prompt.values()]),
        },
        "estimated_for_all_unlabelled_outputs": None if scale is None else {
            "note": "sample count times (unlabelled outputs / scored); an estimate, equal to the observed count when every unlabelled output was scored",
            "novel_feasible": len(novel_feasible) * scale, "novel_improving_on_a_generating_prompt": len(improving_any) * scale,
            "novel_feasible_per_generation_attempt": len(novel_feasible) * scale / attempts},
        "standalone_new_oracle_evaluations": len(sampled_set),
        "propen_pairs": {
            "sequences": len(members), "candidate_pairs": len(candidates), "pairs_after_the_infeasible_cap": len(kept), "pairs_with_a_novel_sequence": len(with_novel),
            "distinct_inputs": len({p.input_index for p in kept}), "distinct_targets": len({p.target_index for p in kept}),
            "distinct_novel_inputs": len({p.input_index for p in kept if members[p.input_index] in sampled_set}),
            "distinct_novel_targets": len({p.target_index for p in kept if members[p.target_index] in sampled_set}),
            "reward_mean": statistics.fmean(rewards) if rewards else None, "reward_max": max(rewards, default=None),
            "rewards": {f"{v:.6g}": c for v, c in sorted(Counter(float(x) for x in rewards).items())},
        },
        "per_prompt": per_prompt,
    }


def score(config: dict, out_root: Path) -> int:
    import numpy as np

    from llome_es.es.archive import SeededOracle
    from llome_es.oracle import TrackedOracle, load_f2
    from llome_es.search import acquire

    selection_path, ledger_path = out_root / "selection.json", out_root / "calibration_ledger.jsonl"
    if not selection_path.exists():
        raise SystemExit("run the select stage first")
    if ledger_path.exists() or (out_root / "scoring.json").exists():
        raise SystemExit(f"{out_root} already holds a scoring; nothing is overwritten")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    sc = config["scoring"]
    _, ga_labels = load_ga(config)
    prompts = json.loads((out_root / "prompts.json").read_text(encoding="utf-8"))["prompts"]
    instance = load_f2()
    if instance.instance_id != config["instance_id"]:
        raise SystemExit("the configuration names another Ehrlich instance than the benchmark")
    plan = [(name, t, cohort) for name in selection["checkpoints"] for t in selection["checkpoints"][name]["selected"] for cohort in COHORTS]
    budget = len(plan) * sc["budget_per_configuration"]
    oracle_config = {"purpose": "exploration_archive_decoding_calibration", "name": config["name"], "instance_id": config["instance_id"],
                     "checkpoint": {n: {k: config["checkpoints"][n][k] for k in ("run", "weights", "sha256", "step")} for n in selection["checkpoints"]},
                     "algorithm": {"generation": config["generation"], "selected_temperatures": {n: c["selected"] for n, c in selection["checkpoints"].items()},
                                   "sample": sc["sample"], "selection_rule": sc["rule"]},
                     "seeds": {"cohorts": {c: config["cohorts"][c]["selection_seed"] for c in COHORTS}, "decoding": config["generation"]["decoding_seeds"], "priority": sc["priority_seed"]},
                     "reward": {"transform": "none: raw scores of the sampled outputs", "infeasible_reward": sc["infeasible_reward"]}, "initial_dataset": config["initial_archive"]}
    tracked = TrackedOracle(instance, infeasible_reward=sc["infeasible_reward"], budget=budget, ledger_path=ledger_path, experiment_id=f"exploration-{config['name']}", config=oracle_config)
    oracle = SeededOracle(tracked, ga_labels)

    labels: dict[tuple, "float | None"] = {}
    configurations, label_rows = [], []
    occurrences = {name: load_checkpoint(out_root, name)[1] for name in selection["checkpoints"]}
    for name, t, cohort in plan:
        records = [o for o in occurrences[name] if o["temperature"] == t and o["cohort"] == cohort]
        distinct = {key(o["sequence"]) for o in records if o["parsed"]}
        known = sorted(s for s in distinct if s in ga_labels)
        sampled = sample_unlabelled([s for s in distinct if s not in ga_labels], sc["sample"], sc["priority_seed"])
        rows, accounting = acquire(oracle, known + sampled, context={"phase": "archive_decoding_calibration", "checkpoint": name, "temperature": t, "cohort": cohort})
        for row in rows:
            labels[key(row["sequence"])] = row["raw_score"]
            label_rows.append({"checkpoint": name, "temperature": t, "cohort": cohort, **row})
        if accounting["cache_hits_from_initial_archive"] != len(known):
            raise SystemExit("an output the GA labelled was not answered from the GA labels")
        metrics = scored_metrics(records, labels, ga_labels, [q for q in prompts if q["cohort"] == cohort], sampled, sc["pairs"])
        metrics["shared_ledger"] = {"new_oracle_evaluations": accounting["new_oracle_evaluations"], "answered_from_earlier_configurations": accounting["cache_hits_from_this_run"],
                                    "answered_from_ga_labels": accounting["cache_hits_from_initial_archive"]}
        configurations.append({"checkpoint": name, "temperature": t, "cohort": cohort, **metrics})
        print(f"{name} T {t} {cohort}: {metrics['newly_scored']} scored of {metrics['unlabelled_outputs']} unlabelled, novel feasible {metrics['observed']['novel_feasible']}, "
              f"improving {metrics['observed']['novel_improving_on_a_generating_prompt']}, new evaluations {accounting['new_oracle_evaluations']}", flush=True)
    counters = oracle.counters()
    write_jsonl(out_root / "scored_labels.jsonl", label_rows)
    result = {"config": config["name"], "experiment_id": tracked.experiment_id, "config_fingerprint": tracked.config_fingerprint, "ledger": ledger_path.name,
              "selection": {n: c["selected"] for n, c in selection["checkpoints"].items()}, "selection_commit": selection["git"],
              "sample_per_configuration": sc["sample"], "budget": budget, "counters": counters,
              "standalone_new_evaluations_total": sum(c["standalone_new_oracle_evaluations"] for c in configurations),
              "shared_ledger_new_evaluations_total": sum(c["shared_ledger"]["new_oracle_evaluations"] for c in configurations),
              "ga_incumbent_fitness": prompts[0]["best_ga_fitness"], "labels_enter_an_optimization_archive": False, "confirmatory_prompts_read": False,
              "configurations": configurations, **provenance()}
    if result["shared_ledger_new_evaluations_total"] != counters["oracle_calls_unique"]:
        raise SystemExit("the oracle's unique-call counter does not equal the new evaluations of the configurations")
    write_json(out_root / "scoring.json", result)
    (out_root / "scoring.md").write_text(render_scoring(result, config, out_root), encoding="utf-8")
    print(f"new oracle evaluations: {counters['oracle_calls_unique']} (standalone total {result['standalone_new_evaluations_total']}), cap {budget}")
    return 0


def render_scoring(r: dict, config: dict, out_root: Path) -> str:
    free = oracle_free(config, out_root)
    lines = ["# Decoding on GA-archive prompts: tracked oracle scoring of selected configurations", "",
             f"Configuration `{r['config']}`, oracle experiment `{r['experiment_id']}` (fingerprint `{r['config_fingerprint']}`), ledger `{r['ledger']}`. Written by `scripts/archive_decoding.py score`.", "",
             "For every selected checkpoint, temperature and cohort: the distinct parseable outputs the GA already labelled take their GA label; of the others, the "
             f"{r['sample_per_configuration']} of smallest seeded priority were scored (all of them when there are fewer). "
             f"**{r['counters']['oracle_calls_unique']} new oracle evaluations** on the shared ledger; scored on their own, the configurations would have needed {r['standalone_new_evaluations_total']} "
             f"(cap {r['budget']}). These labels are calibration data and enter no optimization archive.", "",
             "**Observed and estimated are kept apart.** \"Observed\" counts are of the scored sample. Where fewer than all unlabelled outputs were scored, the unscored ones are unknown, "
             "not infeasible; the column \"estimated for all\" scales the sample count by (unlabelled / scored).", "",
             f"A novel sequence improves if it is fitter than at least one of the prompts that generated it (the count fitter than every generating prompt is in `scoring.json`). GA incumbent: {r['ga_incumbent_fitness']:.6g}. "
             "PropEn pairs are those the SFT pair construction finds among the labelled outputs of the configuration together with its 16 prompts, after the cap on infeasible inputs; "
             "\"with a novel sequence\" counts the pairs that contain a newly scored sequence.", ""]
    for name, temperatures in r["selection"].items():
        s = free["checkpoints"][name]["summary"]
        seconds = {str(t["temperature"]): t["generation_seconds"] for t in s["by_temperature"]}
        lines += [f"## {name}", "", f"{s['base_model']}, step {s['step']}, {s['trainable_parameters_in_sft']:,} trained parameters. Scored temperatures: {', '.join(str(t) for t in temperatures)}.", "",
                  "| Cohort | T | Attempts | Parse % | Copies % | Distinct parseable non-copies | Distinct novel | GA-labelled outputs (improving on a prompt) | Newly scored | of unlabelled % | New evaluations: alone | on the shared ledger | "
                  "Novel feasible (observed) | Feasible % of scored | estimated for all | Novel improving (observed) | above the incumbent | Best novel fitness | Best fitness among labelled outputs | "
                  "Novel feasible per evaluation | per attempt (observed) | PropEn pairs | with a novel sequence | GPU seconds (both cohorts) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in r["configurations"]:
            if c["checkpoint"] != name:
                continue
            f, o, e = free["checkpoints"][name]["cells"][c["cohort"]][str(c["temperature"])], c["observed"], c["estimated_for_all_unlabelled_outputs"]
            lines.append(f"| {c['cohort']} | {c['temperature']} | {c['generation_attempts']} | {pct(f['parse_rate'])} | {pct(f['copy_rate'])} | {f['distinct_noncopies']} | {f['distinct_novel']} | "
                         f"{c['labelled_by_the_ga']} ({c['ga_labelled_improving_on_a_generating_prompt']}) | {c['newly_scored']} | {pct(c['share_of_unlabelled_scored'], 0)} | {c['standalone_new_oracle_evaluations']} | "
                         f"{c['shared_ledger']['new_oracle_evaluations']} | {o['novel_feasible']} | {pct(o['feasible_rate_of_newly_scored'])} | {'' if e is None else num(e['novel_feasible'], 0)} | "
                         f"{o['novel_improving_on_a_generating_prompt']} | {o['novel_above_the_ga_incumbent']} | {'' if o['best_novel_fitness'] is None else format(o['best_novel_fitness'], '.6g')} | "
                         f"{'' if o['best_fitness_among_labelled_outputs'] is None else format(o['best_fitness_among_labelled_outputs'], '.6g')} | {num(o['novel_feasible_per_new_oracle_evaluation'], 3)} | "
                         f"{num(o['novel_feasible_per_generation_attempt'], 4)} | {c['propen_pairs']['pairs_after_the_infeasible_cap']} | {c['propen_pairs']['pairs_with_a_novel_sequence']} | {seconds[str(c['temperature'])]:.1f} |")
        lines += ["", "Per prompt (mean over the 16 prompts of the cohort, 95% bootstrap interval over prompts) and the fitness of the newly scored outputs:", "",
                  "| Cohort | T | Novel feasible per prompt | Novel improving per prompt | Largest improvement over a generating prompt | Fitness of newly scored: value x count |", "|---|---|---|---|---|---|"]
        for c in r["configurations"]:
            if c["checkpoint"] != name:
                continue
            o = c["observed"]

            def ci(v):
                return f"{v['mean']:.2f} [{v['low']:.2f}, {v['high']:.2f}]"

            lines.append(f"| {c['cohort']} | {c['temperature']} | {ci(o['novel_feasible_per_prompt'])} | {ci(o['novel_improving_per_prompt'])} | {o['largest_improvement_over_a_generating_prompt']:.6g} | "
                         + ", ".join(f"{k} x {v}" for k, v in o["fitness_of_newly_scored"].items()) + " |")
        lines.append("")
    lines += [f"Commit `{r['git']['commit'][:7]}`{' (uncommitted changes)' if r['git']['dirty'] else ''}; the selection was written at commit `{r['selection_commit']['commit'][:7]}`.", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- summary of the scored configurations


def wilson(k: int, n: int, z: float = 1.959964) -> "tuple[float, float] | None":
    """95% Wilson interval of a proportion; ``None`` without observations."""
    if n == 0:
        return None
    p, d = k / n, 1 + z * z / n
    centre, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def summarize(config: dict, out_root: Path) -> dict:
    """The primary table (one row per scored checkpoint, cohort and temperature), comparisons with the reference checkpoint, and the novel sequences above the GA incumbent."""
    scoring = json.loads((out_root / "scoring.json").read_text(encoding="utf-8"))
    free = oracle_free(config, out_root)
    prompts = {q["prompt_index"]: q for q in json.loads((out_root / "prompts.json").read_text(encoding="utf-8"))["prompts"]}
    incumbent = scoring["ga_incumbent_fitness"]
    rows, by_key = [], {}
    for c in scoring["configurations"]:
        name, t, cohort = c["checkpoint"], c["temperature"], c["cohort"]
        f, s = free["checkpoints"][name]["cells"][cohort][str(t)], free["checkpoints"][name]["summary"]
        o, e = c["observed"], c["estimated_for_all_unlabelled_outputs"]
        interval = wilson(o["novel_feasible"], c["newly_scored"])
        row = {
            "checkpoint": name, "model_size": config["checkpoints"][name]["model_size"], "trainable_parameters": s["trainable_parameters_in_sft"], "sft_step": s["step"],
            "cohort": cohort, "temperature": t, "generation_attempts": c["generation_attempts"], "parse_rate": f["parse_rate"], "copy_rate": f["copy_rate"],
            "distinct_parseable_noncopies": f["distinct_noncopies"], "distinct_novel": f["distinct_novel"], "newly_scored": c["newly_scored"],
            "new_oracle_evaluations_alone": c["standalone_new_oracle_evaluations"], "new_oracle_evaluations_shared_ledger": c["shared_ledger"]["new_oracle_evaluations"],
            "novel_feasible_observed": o["novel_feasible"], "feasible_rate_of_scored": o["feasible_rate_of_newly_scored"], "feasible_rate_interval": interval,
            "novel_feasible_estimated": None if e is None else e["novel_feasible"], "novel_improving_observed": o["novel_improving_on_a_generating_prompt"],
            "novel_improving_estimated": None if e is None else e["novel_improving_on_a_generating_prompt"], "novel_above_the_incumbent": o["novel_above_the_ga_incumbent"],
            "best_novel_fitness": o["best_novel_fitness"], "best_feasible_fitness_among_labelled_outputs": o["best_fitness_among_labelled_outputs"],
            "propen_pairs": c["propen_pairs"]["pairs_after_the_infeasible_cap"], "propen_pairs_with_a_novel_sequence": c["propen_pairs"]["pairs_with_a_novel_sequence"],
            "gpu_seconds_both_cohorts": next(x["generation_seconds"] for x in s["by_temperature"] if x["temperature"] == t),
        }
        rows.append(row)
        by_key[(name, t, cohort)] = c
    reference = config["reference_checkpoint"]
    comparisons = []
    for name in scoring["selection"]:
        if name == reference:
            continue
        for t in sorted(set(scoring["selection"][name]) & set(scoring["selection"][reference])):
            for cohort in COHORTS:
                a, b = by_key[(name, t, cohort)], by_key[(reference, t, cohort)]
                pa, pb = a["per_prompt"], b["per_prompt"]
                comparisons.append({"checkpoint": name, "reference": reference, "temperature": t, "cohort": cohort,
                                    "novel_feasible_per_prompt": mean_ci([pa[k]["novel_feasible"] - pb[k]["novel_feasible"] for k in pa]),
                                    "novel_improving_per_prompt": mean_ci([pa[k]["novel_improving"] - pb[k]["novel_improving"] for k in pa]),
                                    "scored": [a["newly_scored"], b["newly_scored"]], "unlabelled": [a["unlabelled_outputs"], b["unlabelled_outputs"]]})
    # Novel sequences fitter than the GA incumbent, with every configuration and prompt they came from.
    found: dict[tuple, dict] = {}
    labels = read_jsonl(out_root / "scored_labels.jsonl")
    above = {key(r["sequence"]): r["raw_score"] for r in labels if r["label"] != "initial_archive" and r["feasible"] and r["raw_score"] > incumbent}
    in_sample = {(r["checkpoint"], r["temperature"], r["cohort"], key(r["sequence"])) for r in labels}
    for name in scoring["selection"]:
        for o in load_checkpoint(out_root, name)[1]:
            if o["parsed"] and key(o["sequence"]) in above and o["temperature"] in scoring["selection"][name]:
                entry = found.setdefault(key(o["sequence"]), {"sequence": o["sequence"], "fitness": above[key(o["sequence"])], "occurrences": []})
                entry["occurrences"].append({"checkpoint": name, "temperature": o["temperature"], "cohort": o["cohort"], "prompt_index": o["prompt_index"],
                                             "prompt_fitness": prompts[o["prompt_index"]]["fitness"], "hamming_to_prompt": o["hamming_to_parent"],
                                             "in_the_scored_sample_of_this_configuration": (name, o["temperature"], o["cohort"], key(o["sequence"])) in in_sample})
    discoveries = sorted(found.values(), key=lambda d: -d["fitness"])
    return {"config": config["name"], "ga_incumbent_fitness": incumbent, "oracle_counters": scoring["counters"], "rows": rows, "comparisons": comparisons,
            "novel_sequences_above_the_ga_incumbent": discoveries}


def render_summary(r: dict) -> str:
    lines = ["# Decoding on GA-archive prompts: summary of the scored configurations", "",
             f"Configuration `{r['config']}`; written by `scripts/archive_decoding.py summary` from `oracle_free.json` and `scoring.json` (no model, no oracle call). "
             f"New oracle evaluations in all: {r['oracle_counters']['oracle_calls_unique']}. GA incumbent: {r['ga_incumbent_fitness']:.6g}.", "",
             "Observed counts are of the scored sample (up to 128 unlabelled outputs per row). \"Estimated\" scales a sample count to all unlabelled outputs of the row and is an estimate; "
             "it equals the observed count where everything was scored. Feasible % is of the newly scored outputs, with a 95% Wilson interval. "
             "GPU seconds are for the 1,024 attempts of the temperature over both cohorts.", "",
             "| Checkpoint | Model | Trained parameters | SFT step | Cohort | T | Attempts | Parse % | Copies % | Distinct parseable non-copies | Distinct novel | New oracle evaluations (alone / shared ledger) | "
             "Novel feasible: observed | estimated | Feasible % of scored | Novel improving: observed | estimated | Above the incumbent | Best novel fitness | Best feasible fitness among labelled outputs | "
             "PropEn pairs (with a novel sequence) | GPU seconds |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for w in r["rows"]:
        ci = w["feasible_rate_interval"]
        feasible = "" if ci is None else f"{pct(w['feasible_rate_of_scored'])} [{pct(ci[0])}, {pct(ci[1])}]"
        g = lambda v: "" if v is None else format(v, ".6g")  # noqa: E731
        lines.append(f"| {w['checkpoint']} | {w['model_size']} | {w['trainable_parameters']:,} | {w['sft_step']} | {w['cohort']} | {w['temperature']} | {w['generation_attempts']} | {pct(w['parse_rate'])} | {pct(w['copy_rate'])} | "
                     f"{w['distinct_parseable_noncopies']} | {w['distinct_novel']} | {w['new_oracle_evaluations_alone']} / {w['new_oracle_evaluations_shared_ledger']} | {w['novel_feasible_observed']} | "
                     f"{num(w['novel_feasible_estimated'], 0)} | {feasible} | {w['novel_improving_observed']} | {num(w['novel_improving_estimated'], 1)} | {w['novel_above_the_incumbent']} | {g(w['best_novel_fitness'])} | "
                     f"{g(w['best_feasible_fitness_among_labelled_outputs'])} | {w['propen_pairs']} ({w['propen_pairs_with_a_novel_sequence']}) | {w['gpu_seconds_both_cohorts']:.1f} |")
    lines += ["", "## Against the reference checkpoint, paired by prompt", "",
              "Mean over the 16 prompts of (checkpoint minus reference) of the observed counts per prompt, 95% bootstrap interval over prompts; `*` marks an interval that excludes zero. "
              "Where the two rows scored different shares of their unlabelled outputs the counts are not per attempt: the last column gives scored / unlabelled for both. "
              "The interval treats the scored sample as fixed. Not corrected for the number of comparisons.", "",
              "| Checkpoint | T | Cohort | Novel feasible per prompt | Novel improving per prompt | Scored / unlabelled: checkpoint, reference |", "|---|---|---|---|---|---|"]
    for c in r["comparisons"]:
        def cell(v):
            star = "*" if (v["low"] > 0 or v["high"] < 0) else ""
            return f"{v['mean']:+.2f} [{v['low']:+.2f}, {v['high']:+.2f}]{star}"

        lines.append(f"| {c['checkpoint']} | {c['temperature']} | {c['cohort']} | {cell(c['novel_feasible_per_prompt'])} | {cell(c['novel_improving_per_prompt'])} | "
                     f"{c['scored'][0]} / {c['unlabelled'][0]}, {c['scored'][1]} / {c['unlabelled'][1]} |")
    lines += ["", "## Novel sequences fitter than the GA incumbent", ""]
    if not r["novel_sequences_above_the_ga_incumbent"]:
        lines.append("None among the scored outputs.")
    else:
        lines += ["Every scored output above the incumbent, with each selected configuration and prompt that generated it (a sequence can be listed for several). "
                  "`+` marks a configuration that generated the sequence without having it in its own scored sample: there it is among the unscored outputs and is not in that row's counts.", "",
                  "| Fitness | Generated by (checkpoint, T, cohort, prompt: its fitness, Hamming distance to it; times) |", "|---|---|"]
        for d in r["novel_sequences_above_the_ga_incumbent"]:
            where = Counter((o["checkpoint"], o["temperature"], o["cohort"], o["prompt_index"], o["prompt_fitness"], o["hamming_to_prompt"], o["in_the_scored_sample_of_this_configuration"])
                            for o in d["occurrences"])
            lines.append(f"| {d['fitness']:.6g} | " + "; ".join(f"{n} T {t} {c} prompt {p}: {pf:.6g}, {h}; x{k}{'' if sampled else ' +'}" for (n, t, c, p, pf, h, sampled), k in sorted(where.items())) + " |")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------- command line


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("prompts", "generate", "report", "figures", "select", "score", "summary"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out-root", type=Path, default=None, help="default: results/exploration/<configuration name>")
    parser.add_argument("--checkpoint", default=None, help="for generate: a checkpoint named in the configuration")
    parser.add_argument("--figures-dir", type=Path, default=None, help="for report and figures: default docs/figures/<configuration name>")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    out_root = args.out_root or ROOT / "results" / "exploration" / config["name"]
    out_root.mkdir(parents=True, exist_ok=True)

    if args.stage == "prompts":
        if (out_root / "prompts.json").exists():
            raise SystemExit("the cohorts are already built; nothing is overwritten")
        prompts = build_prompts(config)
        write_json(out_root / "prompts.json", {**prompts, **provenance()})
        (out_root / "prompts.md").write_text(render_prompts(prompts, config["neighbour_distance"]), encoding="utf-8")
        print(f"wrote {len(prompts['prompts'])} prompts to {out_root}")
        return 0
    if args.stage == "generate":
        if args.checkpoint not in config["checkpoints"]:
            raise SystemExit(f"--checkpoint must be one of {', '.join(config['checkpoints'])}")
        return generate(config, args.checkpoint, out_root)
    if args.stage == "report":
        report = oracle_free(config, out_root)
        if not report["checkpoints"]:
            raise SystemExit("no sweep has been generated yet")
        figures = make_plots(report, config, args.figures_dir or ROOT / "docs" / "figures" / config["name"])
        write_json(out_root / "oracle_free.json", {**report, "figures": figures, **provenance()})
        (out_root / "oracle_free.md").write_text(render_oracle_free(report, config, figures), encoding="utf-8")
        print(f"report over {', '.join(report['checkpoints'])}; {len(figures)} plots")
        return 0
    if args.stage == "figures":
        if not (out_root / "oracle_free.json").exists():
            raise SystemExit("no oracle-free report yet; run the report stage first")
        report = json.loads((out_root / "oracle_free.json").read_text(encoding="utf-8"))
        figures = make_plots(report, config, args.figures_dir or ROOT / "docs" / "figures" / config["name"])
        print(f"redrew {len(figures)} plots from {rel(out_root / 'oracle_free.json')}; the report itself is not rewritten")
        return 0
    if args.stage == "select":
        return select(config, out_root)
    if args.stage == "summary":
        result = summarize(config, out_root)
        write_json(out_root / "summary.json", {**result, **provenance()})
        (out_root / "summary.md").write_text(render_summary(result), encoding="utf-8")
        print(f"summary of {len(result['rows'])} scored configurations; {len(result['novel_sequences_above_the_ga_incumbent'])} novel sequences above the GA incumbent")
        return 0
    return score(config, out_root)


if __name__ == "__main__":
    raise SystemExit(main())
