#!/usr/bin/env python
"""Out-of-sample Ehrlich benchmarks: verification of the instances and the central registry.

docs/LLOME_EHRLICH_OOS_INSTRUCTIONS.md and docs/EHRLICH_OOS.md. Five instances with the structure of the
development benchmark (Ehr(32,32)-4-4-4) and seeds fixed before any was generated. The serialized file of
an instance is the benchmark; this script never generates one (``scripts/make_ehrlich_instance.py`` did, once).

    python scripts/ehrlich_oos.py verify-instances --out-dir results/oos/instances
    python scripts/ehrlich_oos.py registry --write      # (re)build configs/benchmarks/ehrlich_oos_v1.json from the files on disk
    python scripts/ehrlich_oos.py registry --check      # every artifact the registry names against its recorded hash
    python scripts/ehrlich_oos.py archive-panel --benchmark OOS-01   # the benchmark's archive-based evaluation panel (once; no oracle call)

``verify-instances`` (CPU; needs pytorch-holo) records, per instance: file, id, hash, structure, the software that
generated it, and parity: the numpy implementation against the original code and against a plain-Python reading of
the paper's formula on a sample across the score range, and regeneration by the original code. It prints and stores
no motif, spacing, transition or optimal sequence.

``registry --write`` records what exists: an artifact that is not built yet is recorded as such. An entry that is
recorded is immutable: a rewrite that would change a recorded hash is refused.

``archive-panel`` (the Stage B instruction, 2026-12-08) writes a benchmark's second evaluation panel: the exact
seeds the configured seed policy gives round 1 of the benchmark's optimization runs, in the selector's order, with
the GA archive's labels. It calls the runner's own selection with the run's own seed, so the panel is the first
round's seed set by construction; the runs are later checked against it. It is an in-distribution diagnostic and is
not held out: its sequences are GA-archive sequences and may be SFT training inputs or targets.

No model and no optimization oracle call. The only oracle scoring here is the parity sample of
``verify-instances``, which is not on any ledger: it is a check of the implementation, not of sequences of a run.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llome_es.benchmarks import INSTANCES, load_instance  # noqa: E402

REGISTRY = ROOT / "configs" / "benchmarks" / "ehrlich_oos_v1.json"
SEED_SCHEDULE = ROOT / "configs" / "benchmarks" / "ehrlich_oos_v1_seed_schedule.json"
SFT_CONFIG = ROOT / "configs" / "sft" / "oos-r16-lr1e-4-seed0.json"
REFERENCE_RUNS = ("configs/marge/d1a_diverse_marge_v1_ext15.json", "configs/marge/d1b_diverse_frozen_v1_ext15.json")
DEVELOPMENT = "f2_seed50494"

#: The table of benchmarks (2026-12-08). Oracle, initialization and GA seeds are separate fields although they coincide.
BENCHMARKS = {
    "OOS-01": {"oracle": 66984, "initialization": 66984, "ga": 66984, "stage": "pilot"},
    "OOS-02": {"oracle": 21911, "initialization": 21911, "ga": 21911, "stage": "pilot"},
    "OOS-03": {"oracle": 88226, "initialization": 88226, "ga": 88226, "stage": "confirmation"},
    "OOS-04": {"oracle": 4128, "initialization": 4128, "ga": 4128, "stage": "confirmation"},
    "OOS-05": {"oracle": 70217, "initialization": 70217, "ga": 70217, "stage": "confirmation"},
}
SEED_EXPRESSION = "random.Random(20261208).sample(range(2, 100000), 5)"
STRUCTURE = {"sequence_length": 32, "alphabet_size": 32, "motifs": 4, "motif_length": 4, "quantization": 4, "optimal_fitness": 1.0}
GA = {"num_particles": 1000, "num_generations": 10, "mutation_prob": 0.005, "recombine_prob": 0.0882, "survival_quantile": 0.1}
SFT_SEED, MASTER_SEED = 0, 0
EVALUATION = {"prompt_seed_base": 4_000_000, "prompts": 256, "temperatures": [0.8, 1.0], "samples": 16, "decoding_seeds": [0, 1, 2], "greedy": False, "refinement": "none",
              "max_new_tokens": 80, "batch_prompts": 64, "infeasible_reward": -1.0, "min_prompts_per_stratum": 16, "bootstrap": {"resamples": 10_000, "seed": 0}}
#: The optimization runs of a benchmark (Stage B): the reference diverse arms, by mode.
RUN_SUFFIX = {"marge": "diverse-marge-v1", "frozen": "diverse-frozen-v1"}
ARCHIVE_PANELS = ROOT / "data" / "eval_panels"
#: The spawn-key prefix of the evaluation's decoding seeds: outside the indices of the runner's streams (marge.runner.SEED_STREAMS + SEARCH_STREAMS), never changed.
PANEL_STREAM = 1000


def instance_name(benchmark: str) -> str:
    return f"f2_seed{BENCHMARKS[benchmark]['oracle']}"


def ga_run_name(benchmark: str) -> str:
    b = BENCHMARKS[benchmark]
    return f"{instance_name(benchmark)}-n{GA['num_particles']}-g{GA['num_generations']}-ga{b['ga']}-init{b['initialization']}"


def sft_run_name(benchmark: str) -> str:
    return f"oos{benchmark[-2:]}-f2_seed{BENCHMARKS[benchmark]['oracle']}-r16-lr1e-4-seed{SFT_SEED}"


def run_name(benchmark: str, mode: str) -> str:
    return f"oos{benchmark[-2:]}-{RUN_SUFFIX[mode]}"


def run_config(benchmark: str, mode: str) -> Path:
    return ROOT / "configs" / "marge" / f"{run_name(benchmark, mode).replace('-', '_')}.json"


def panel_decoding_seed(decoding_seed: int, temperature_index: int) -> int:
    """The torch seed of one generation call of the panel evaluation: a function of the decoding seed and the temperature's slot only.

    The slot is the runner's convention (0: greedy, 1 + i: the i-th temperature). Every checkpoint of every benchmark
    is evaluated with the same seeds, so two checkpoints are compared on common random numbers.
    """
    return int(np.random.SeedSequence(entropy=decoding_seed, spawn_key=(PANEL_STREAM, 1 + temperature_index)).generate_state(1)[0])


def derived_panel_seeds() -> dict:
    return {str(k): {f"T{t:g}": panel_decoding_seed(k, i) for i, t in enumerate(EVALUATION["temperatures"])} for k in EVALUATION["decoding_seeds"]}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in ("numpy", "torch", "botorch", "pytorch-holo"):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


# ---------------------------------------------------------------- instances


def parity_sample(instance, seed: int) -> np.ndarray:
    """Feasible sequences across the score range and uniformly random (mostly infeasible) ones: the sample of tests/test_benchmarks.py."""
    import oracle_samples

    rng = np.random.default_rng(seed)
    feasible = oracle_samples.feasible_sample(instance.transition_matrix, instance.motifs, instance.optimal_solution(), instance.initial_solution(300), rng, n_optimum=600, n_zero=300)
    return np.vstack([feasible, rng.integers(instance.config.num_states, size=(300, instance.config.dim))])


def verify_instance(benchmark: str) -> dict:
    sys.path.insert(0, str(ROOT / "tests"))  # the sample builder and the plain-Python scorer of the test suite
    from test_canonical_benchmark import brute_force_score

    from llome_es.oracle import EhrlichConfig, EhrlichOracle, HoloEhrlich

    name = instance_name(benchmark)
    pinned = INSTANCES[name]
    instance = load_instance(name)  # numpy only; raises if the file is not the pinned instance
    c = instance.config
    structure = {"sequence_length": c.dim, "alphabet_size": c.num_states, "motifs": c.num_motifs, "motif_length": c.motif_length, "quantization": c.quantization,
                 "optimal_fitness": float(instance.score(instance.optimal_solution())[0])}
    X = parity_sample(instance, seed=0)
    ours = instance.score(X)
    original = HoloEhrlich.from_instance(instance).score(X)
    raw_file = read_json(pinned.path)
    formula = [brute_force_score(raw_file, seq) for seq in X.tolist()]
    finite = ours[np.isfinite(ours)]
    regenerated = HoloEhrlich(EhrlichConfig(random_seed=pinned.seed)).to_numpy_oracle()  # what the original code draws from the seed on this machine
    ported = EhrlichOracle.generate(EhrlichConfig(random_seed=pinned.seed))
    X2 = parity_sample(instance, seed=2)
    return {
        "benchmark": benchmark, "instance": name, "oracle_seed": pinned.seed, "role": pinned.role, "path": rel(pinned.path), "instance_id": instance.instance_id,
        "file_sha256": sha256(pinned.path), "structure": structure, "structure_is_the_benchmark_structure": structure == STRUCTURE,
        "allowed_transitions": int((instance.transition_matrix > 0).sum()), "transitions": int(instance.transition_matrix.size),
        "parity": {
            "sample": {"sequences": int(len(X)), "infeasible": int((ours == -np.inf).sum()), "zero": int((finite == 0).sum()),
                       "partial": int(((finite > 0) & (finite < 1)).sum()), "optimal": int((finite == 1).sum()), "distinct_fitness_values": int(len(np.unique(finite)))},
            "numpy_equals_original_code_bit_for_bit": bool(np.array_equal(ours, original)),
            "numpy_equals_plain_python_formula": [None if s == -np.inf else float(s) for s in ours] == formula,
            "regeneration_by_the_original_code": {"differences_from_the_file": regenerated.differences_from(instance), "same_instance_id": regenerated.instance_id == instance.instance_id,
                                                  "scores_equal_on_a_second_sample": bool(np.array_equal(regenerated.score(X2), instance.score(X2)))},
            "regeneration_by_the_numpy_port": {"differences_from_the_file": ported.differences_from(instance), "same_instance_id": ported.instance_id == instance.instance_id},
        },
    }


def verify_instances(out_dir: Path) -> int:
    out = out_dir / "verification.json"
    if out.exists():
        raise SystemExit(f"{out} exists; a verification is not repeated into a folder that holds one")
    if [BENCHMARKS[b]["oracle"] for b in BENCHMARKS] != random.Random(20261208).sample(range(2, 100000), 5):
        raise SystemExit("the registered seeds are not the ones the seed expression gives")
    rows = [verify_instance(b) for b in BENCHMARKS]
    everything = [load_instance(n) for n in INSTANCES]
    ids = [i.instance_id for i in everything]
    distinct = {"instances_compared": list(INSTANCES), "instance_ids_all_different": len(set(ids)) == len(ids),
                "file_hashes_all_different": len({sha256(p.path) for p in INSTANCES.values()}) == len(INSTANCES),
                "transition_matrices_all_different": len({i.transition_matrix_sha256 for i in everything}) == len(everything),
                "motif_sets_all_different": len({json.dumps(i.motifs.tolist()) for i in everything}) == len(everything)}
    ok = all(r["structure_is_the_benchmark_structure"] and r["parity"]["numpy_equals_original_code_bit_for_bit"] and r["parity"]["numpy_equals_plain_python_formula"]
             and not r["parity"]["regeneration_by_the_original_code"]["differences_from_the_file"] and r["parity"]["regeneration_by_the_original_code"]["scores_equal_on_a_second_sample"]
             for r in rows) and all(v for k, v in distinct.items() if k != "instances_compared")
    write_json(out, {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seed_expression": SEED_EXPRESSION, "seeds_match_the_expression": True,
                     "software": versions(), "generated_by": "scripts/make_ehrlich_instance.py (the original pytorch-holo code), on this machine with this software",
                     "instances": rows, "distinctness": distinct, "all_checks_pass": ok,
                     "note": "No motif, spacing, transition or optimal sequence is recorded here. The parity sample is scored outside any ledger: it checks the implementation."})
    for r in rows:
        p = r["parity"]
        print(f"{r['benchmark']} {r['instance']} id {r['instance_id']}: {p['sample']['sequences']} sequences (infeasible {p['sample']['infeasible']}, zero {p['sample']['zero']}, "
              f"partial {p['sample']['partial']}, optimal {p['sample']['optimal']}); original code {'equal' if p['numpy_equals_original_code_bit_for_bit'] else 'DIFFERENT'}, "
              f"formula {'equal' if p['numpy_equals_plain_python_formula'] else 'DIFFERENT'}, regeneration {'same' if not p['regeneration_by_the_original_code']['differences_from_the_file'] else 'DIFFERENT'}")
    print(("ALL CHECKS PASS" if ok else "A CHECK FAILED") + f"; wrote {rel(out)}")
    return 0 if ok else 1


# ---------------------------------------------------------------- registry


def ga_entry(benchmark: str, recorded: "dict | None" = None) -> dict:
    folder = ROOT / "data" / "ga_init" / ga_run_name(benchmark)
    if not (folder / "summary.json").exists():
        return {"status": "not generated", "path": rel(folder)}
    s = read_json(folder / "summary.json")
    b = BENCHMARKS[benchmark]
    if s["ga"]["ga_seed"] != b["ga"] or s["ga"]["init_seed"] != b["initialization"] or s["instance"] != instance_name(benchmark) or \
            any(s["ga"][k] != v for k, v in GA.items()):
        raise SystemExit(f"{rel(folder)} was not generated with the registered seeds and GA settings")
    d, r = s["fitness_distinct"], s["relative_to_start"]
    ledger = folder / "ledger.jsonl"
    return {
        "status": "generated", "path": rel(folder), "experiment_id": s["experiment_id"], "config_fingerprint": s["config_fingerprint"], "configuration": s["ga"],
        "sequences_sha256": sha256(folder / "sequences.jsonl"), "summary_sha256": sha256(folder / "summary.json"),
        # the ledger is not in git: a machine without it keeps the hash that is recorded
        "ledger_sha256": sha256(ledger) if ledger.exists() else (recorded or {}).get("ledger_sha256"), "ledger_in_git": False,
        "starting_sequence": s["initial_sequence"], "starting_fitness": s["initial_fitness"], "best_fitness": s["best_ever"]["fitness"],
        "distinct_sequences": d["count"], "feasible_distinct_sequences": d["feasible"], "sequences_above_the_start": r["feasible_above_start"],
        "sequences_at_the_best_fitness": s["best_ever"]["distinct_sequences_with_it"], "fitness_of_distinct_sequences": d["by_value"],
        "historical_oracle": s["counters"], "environment": s["environment"], "created_utc": s["created_utc"],
    }


def dataset_entry(benchmark: str) -> tuple[dict, dict]:
    """The SFT dataset and the evaluation panel (its ``eval_prompts.jsonl``, drawn by the dataset builder from the registered seed base)."""
    folder = ROOT / "data" / "sft" / f"{ga_run_name(benchmark)}-v1"
    if not (folder / "manifest.json").exists():
        missing = {"status": "not built", "path": rel(folder)}
        return missing, {"status": "not built", "path": rel(folder / "eval_prompts.jsonl")}
    m = read_json(folder / "manifest.json")
    for name, info in m["files"].items():
        if sha256(folder / name) != info["sha256"]:
            raise SystemExit(f"{rel(folder / name)} does not match the hash in its manifest")
    k, e = m["stats"]["kept"], m["eval_prompts"]
    if e["first_seed"] < EVALUATION["prompt_seed_base"] or e["count"] != EVALUATION["prompts"] or not e["all_feasible"] or e["in_ga_dataset"] or e["in_training_pairs"]:
        raise SystemExit(f"the evaluation prompts of {rel(folder)} are not the registered panel")
    dataset = {
        "status": "built", "path": rel(folder), "manifest_sha256": sha256(folder / "manifest.json"),
        "files": {name: m["files"][name]["sha256"] for name in ("candidates.jsonl", "train.jsonl", "val.jsonl")},
        "construction": m["config"], "source_ga_sequences_sha256": m["source_ga"]["sequences_sha256"], "counts": m["counts"],
        "pairs": k["pairs"], "infeasible_to_feasible": k["infeasible_to_feasible"], "feasible_to_feasible": k["feasible_to_feasible"],
        "feasible_to_feasible_target_above_start": k["feasible_to_feasible_target_above_start"], "unique_inputs": k["unique_inputs"], "unique_targets": k["unique_targets"],
        "unique_targets_above_start": k["unique_targets_above_start"], "input_fitness": k["input_fitness"], "target_fitness": k["target_fitness"],
        "improvement_feasible_to_feasible": k["improvement_feasible_to_feasible"], "improvement_infeasible_to_feasible": k["improvement_infeasible_to_feasible"],
        "mean_hamming": k["mean_hamming"], "split": m["split"], "oracle_queries_for_the_pairs": m["oracle_queries"]["pair_construction"], "environment": m["environment"],
    }
    panel = {
        "status": "built", "path": rel(folder / "eval_prompts.jsonl"), "sha256": m["files"]["eval_prompts.jsonl"]["sha256"], "prompts": e["count"],
        "ledger": rel(folder / "eval_prompts_ledger.jsonl"), "ledger_sha256": m["files"]["eval_prompts_ledger.jsonl"]["sha256"],
        "sampling": "llome_es.data.sample_initial_sequence(oracle, seed), one feasible sequence per seed from the registered seed base upward; a draw that is a sequence of the GA "
                    "archive (which holds every SFT input and target) or an earlier prompt is skipped (scripts/build_sft_dataset.py)",
        "first_seed": e["first_seed"], "last_seed": e["last_seed"], "seeds_skipped": e["seeds_skipped_as_duplicates_or_in_ga_dataset"],
        "experiment_id": e["experiment_id"], "config_fingerprint": e["config_fingerprint"], "oracle": e["oracle_counters"],
        "in_ga_archive": e["in_ga_dataset"], "in_training_pairs": e["in_training_pairs"],
        "fitness": {"mean": e["fitness_mean"], "median": e["fitness_median"], "max": e["fitness_max"], "zero": e["fitness_zero"], "by_value": e["fitness"]},
    }
    return dataset, panel


def checkpoint_entry(benchmark: str, dataset: dict, recorded: "dict | None" = None, run: "str | None" = None, sft_config: "Path | None" = None) -> dict:
    """The SFT adapter of a benchmark. ``run`` and ``sft_config`` name another architecture's adapter (scripts/ehrlich_oos_1b.py); the defaults are the 160M registry's."""
    from llome_es.sft.training import weights_file

    run = run or sft_run_name(benchmark)
    folder = ROOT / "checkpoints" / "sft" / run
    base = {"run": run, "path": f"checkpoints/sft/{run}/adapter_final", "configuration": rel(sft_config or SFT_CONFIG), "checkpoint": "adapter_final: the adapter after the one epoch",
            "training_round": 0, "optimization_oracle_evaluations": 0, "in_git": False}
    record_path = ROOT / "results" / "sft" / run / "train_run.json"
    if not (folder / "adapter_final").exists():
        if recorded and recorded.get("status") == "trained":  # the weights are not in git: a machine without them keeps the recorded entry, if its record is the committed one
            if not record_path.exists() or sha256(record_path) != recorded["record_sha256"]:
                raise SystemExit(f"{rel(record_path)} is not the training record the registry names")
            return recorded
        return {**base, "status": "not trained"}
    r = read_json(folder / "run.json")
    if r["dataset"]["sha256"]["train.jsonl"] != dataset["files"]["train.jsonl"] or r["config"]["seed"] != SFT_SEED:
        raise SystemExit(f"checkpoints/sft/{run} was not trained on the registered dataset with the registered seed")
    if not record_path.exists():
        write_json(record_path, r)  # the committed copy of the run's record (results/sft/<run>/train_run.json, as for every SFT run)
    return {**base, "status": "trained", "weights_sha256": sha256(weights_file(folder / "adapter_final")), "run_json_sha256": sha256(folder / "run.json"),
            "record": rel(record_path), "record_sha256": sha256(record_path), "base_model": r["config"]["model_name"], "revision": r["config"]["revision"],
            "lora": r["config"]["lora"], "trainable_parameters": r["trainable_parameters"], "train_examples": r["train_examples"], "val_examples": r["val_examples"],
            "steps": r["steps"], "initial_val_loss": r["initial_val_loss"], "final_val_loss": r["final_val_loss"], "final_train_loss": r["final_train_loss"],
            "gpu_seconds": r["gpu_seconds"], "device": r["device"], "packages": r["packages"], "git": r["git"]}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def panel_source(benchmark: str) -> tuple[str, Path, Path]:
    """Instance name, GA archive folder and the optimization configuration whose first round defines a benchmark's archive panel."""
    if benchmark == "development":
        return DEVELOPMENT, ROOT / "data" / "ga_init" / "f2_seed50494-n1000-g10-ga50494-init50494", ROOT / "configs" / "marge" / "d1a_diverse_marge_v1.json"
    return instance_name(benchmark), ROOT / "data" / "ga_init" / ga_run_name(benchmark), run_config(benchmark, "marge")


def archive_panel_folder(benchmark: str) -> Path:
    return ARCHIVE_PANELS / f"{panel_source(benchmark)[0]}-archive-round1-seeds-v1"


def round_one_seeds(benchmark: str, config: "dict | None" = None) -> tuple[list[tuple[int, ...]], dict, dict]:
    """The seeds of round 1 of a benchmark's optimization runs, exactly as ``marge.runner.run_round`` selects them: ``(seeds, selection record, context)``. No oracle.

    ``config`` is another optimization configuration on the same benchmark (another architecture's); the default is the configuration that defines the archive panel.
    """
    from llome_es.marge.archive import ScoredArchive
    from llome_es.marge.runner import MargeRunSettings
    from llome_es.search import choose_seeds

    instance, ga_dir, config_path = panel_source(benchmark)
    config = read_json(config_path) if config is None else config
    if sha256(ga_dir / "sequences.jsonl") != config["initial_archive"]["sequences_sha256"] or config["initial_archive"]["ga_run"] != ga_dir.name:
        raise SystemExit(f"{rel(ga_dir)} is not the archive {rel(config_path)} starts from")
    settings = MargeRunSettings.from_config(config)
    if settings.seed_policy == "latest_fitness":
        raise SystemExit("the archive panel is defined for a cumulative seed policy")
    archive = ScoredArchive(read_jsonl(ga_dir / "sequences.jsonl"))
    seed = settings.seed_selection_seed(1)
    seeds, info = choose_seeds(settings.seed_policy, archive.pool_feasible(), archive.feasible(), settings.seeds, seed)
    context = {"instance": instance, "ga_dir": ga_dir, "config_path": config_path, "config": config, "settings": settings, "archive_sequences": len(archive),
               "archive_feasible": len(archive.feasible()), "seed": seed}
    return seeds, info, context


def seeds_file_sha256(seeds, info) -> str:
    """The SHA-256 of the ``round_01/seeds.json`` a run writes for these seeds on a machine with LF line endings (the pod): ``marge.runner.write_json`` of the same value."""
    text = json.dumps({"round": 1, "seeds": [list(s) for s in seeds], "info": info}, indent=2, allow_nan=False) + "\n"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_archive_panel(benchmark: str, folder: "Path | None" = None) -> dict:
    """Write a benchmark's archive-based evaluation panel into ``folder`` (default: its place under ``data/eval_panels``). Refuses a folder that holds one."""
    from train_sft import git_state

    folder = folder or archive_panel_folder(benchmark)
    if (folder / "manifest.json").exists() or (folder / "prompts.jsonl").exists():
        raise SystemExit(f"{folder} holds a panel; a panel is never rebuilt in place")
    seeds, info, ctx = round_one_seeds(benchmark)
    fitness = info["fitness"]
    sft = ROOT / "data" / "sft" / f"{ctx['ga_dir'].name}-v1"
    pairs = {split: read_jsonl(sft / f"{split}.jsonl") for split in ("train", "val")}
    sets = {f"{split}_{side}s": {tuple(r[side]) for r in rows} for split, rows in pairs.items() for side in ("input", "target")}
    independent = {tuple(r["sequence"]) for r in read_jsonl(ROOT / "data" / "es" / "f2_seed50494-evaluation-panel-seeds4000000-n256-v1" / "prompts.jsonl" if benchmark == "development"
                                                           else sft / "eval_prompts.jsonl")}
    rows = [{"prompt_id": i, "sequence": list(s), "fitness": f, "feasible": True, "source": "ga_archive", "sft_train_input": s in sets["train_inputs"],
             "sft_train_target": s in sets["train_targets"], "sft_val_input": s in sets["val_inputs"], "sft_val_target": s in sets["val_targets"]} for i, (s, f) in enumerate(zip(seeds, fitness))]
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "prompts.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
    by_value: dict = {}
    for f in fitness:
        by_value[f] = by_value.get(f, 0) + 1
    s = ctx["settings"]
    manifest = {
        "name": folder.name, "benchmark": benchmark, "instance": ctx["instance"], "instance_id": INSTANCES[ctx["instance"]].instance_id,
        "purpose": "The archive-based evaluation panel of a benchmark (the Stage B instruction of 2026-12-08, docs/LLOME_EHRLICH_OOS_STAGE_B_INSTRUCTIONS.md): the exact seeds "
                   "the configured seed policy selects for round 1 of the benchmark's optimization runs, in the selector's order. An in-distribution diagnostic beside the "
                   "independent panel: these are sequences of the GA archive, and they are not held out from the SFT training data. Evaluation outputs generated from them, and "
                   "those outputs' labels, are evaluation data: they guide no optimization run and enter no archive or training dataset.",
        "prompts": len(rows), "files": {"prompts.jsonl": {"sha256": sha256(folder / "prompts.jsonl")}},
        "ordered_sequences_sha256": hashlib.sha256(json.dumps([list(x) for x in seeds]).encode()).hexdigest(),
        "ordered_sequences_digest": "sha256 of json.dumps of the list of sequences, in order (the runner's digest of an ordered selection)",
        "labels": {"source": "the GA archive's raw scores (known labels); no oracle call was made for this panel", "new_oracle_evaluations": 0,
                   "fitness": {"mean": sum(fitness) / len(fitness), "min": min(fitness), "max": max(fitness), "by_value": [{"value": v, "count": c} for v, c in sorted(by_value.items())]}},
        "source_archive": {"path": rel(ctx["ga_dir"]), "sequences_sha256": sha256(ctx["ga_dir"] / "sequences.jsonl"), "sequences": ctx["archive_sequences"],
                           "feasible": ctx["archive_feasible"]},
        "selector": {"policy": s.seed_policy, "version": info.get("version"), "seeds": s.seeds, "round": 1, "master_seed": s.master_seed,
                     "stream": "diverse_seed_selection" if s.seed_policy == "cumulative_diverse" else "seed_selection", "seed": ctx["seed"],
                     "derivation": "marge.runner.derive_seed(master seed, stream, round 1)", "configuration": rel(ctx["config_path"]),
                     "configuration_sha256": sha256(ctx["config_path"]), "function": "llome_es.search.choose_seeds on the GA archive's feasible sequences, as marge.runner.run_round calls it",
                     "eligible": info.get("eligible"), "tiers": info.get("tiers")},
        "round_one_seeds_file_sha256": seeds_file_sha256(seeds, info),
        "round_one_seeds_file": "the sha256 of round_01/seeds.json as a run on this benchmark writes it on Linux; each optimization run is checked against it",
        "overlap": {"sft_train_inputs": sum(r["sft_train_input"] for r in rows), "sft_train_targets": sum(r["sft_train_target"] for r in rows),
                    "sft_val_inputs": sum(r["sft_val_input"] for r in rows), "sft_val_targets": sum(r["sft_val_target"] for r in rows),
                    "in_any_sft_pair": sum(r["sft_train_input"] or r["sft_train_target"] or r["sft_val_input"] or r["sft_val_target"] for r in rows),
                    "independent_panel": sum(tuple(r["sequence"]) in independent for r in rows), "sft_dataset": rel(sft)},
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": importlib.metadata.version("numpy"), "git": git_state()},
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    write_json(folder / "manifest.json", manifest)
    return manifest


def archive_panel_entry(benchmark: str) -> dict:
    folder = archive_panel_folder(benchmark)
    if not (folder / "manifest.json").exists():
        return {"status": "not built", "path": rel(folder / "prompts.jsonl")}
    m = read_json(folder / "manifest.json")
    if sha256(folder / "prompts.jsonl") != m["files"]["prompts.jsonl"]["sha256"]:
        raise SystemExit(f"{rel(folder / 'prompts.jsonl')} does not match the hash in its manifest")
    return {"status": "built", "path": rel(folder / "prompts.jsonl"), "sha256": m["files"]["prompts.jsonl"]["sha256"], "prompts": m["prompts"],
            "manifest": rel(folder / "manifest.json"), "manifest_sha256": sha256(folder / "manifest.json"), "ordered_sequences_sha256": m["ordered_sequences_sha256"],
            "source_ga_sequences_sha256": m["source_archive"]["sequences_sha256"], "selector": {k: m["selector"][k] for k in ("policy", "version", "seeds", "round", "master_seed", "stream", "seed")},
            "selector_configuration": m["selector"]["configuration"], "selector_configuration_sha256": m["selector"]["configuration_sha256"],
            "round_one_seeds_file_sha256": m["round_one_seeds_file_sha256"], "new_oracle_evaluations": 0, "fitness": m["labels"]["fitness"], "overlap": m["overlap"],
            "role": "in-distribution diagnostic: the seeds of round 1; GA-archive sequences, not held out from the SFT training data"}


def run_entries(benchmark: str, recorded: "dict | None" = None, runs: "dict | None" = None) -> dict:
    """The optimization runs of a benchmark: their configurations and, once a run has finished, its pinned final state.

    ``runs`` names another architecture's runs by mode, ``{mode: (configuration file, run name)}``; the default is the 160M registry's two arms.
    """
    out = {}
    for mode, (config_path, name) in (runs or {m: (run_config(benchmark, m), run_name(benchmark, m)) for m in RUN_SUFFIX}).items():
        if not config_path.exists():
            continue
        entry = {"configuration": rel(config_path), "configuration_sha256": sha256(config_path), "mode": mode, "out_dir": f"results/marge/{name}",
                 "adapters": f"checkpoints/marge/{name}" if mode == "marge" else None, "status": "configured"}
        record = ROOT / "results" / "marge" / name / "run.json"
        if record.exists():
            state = read_json(record)
            if state["config_name"] != name or state.get("benchmark", {}).get("id") != benchmark:
                raise SystemExit(f"{rel(record)} is not a run of {name} on {benchmark}")
            if state["finished"]:
                ledger = record.parent / state["oracle"]["ledger"]
                old = (recorded or {}).get(name, {})
                entry.update(status="finished", run_json_sha256=sha256(record), ledger_sha256=sha256(ledger) if ledger.exists() else old.get("ledger_sha256"), ledger_in_git=False,
                             completed_rounds=state["completed_rounds"], new_oracle_evaluations=state["totals"]["new_oracle_evaluations"], best_fitness=state["totals"]["best_fitness"],
                             generation_attempts=state["totals"]["generation_attempts"], experiment_id=state["oracle"]["experiment_id"],
                             config_fingerprint=state["oracle"]["config_fingerprint"], initial_adapter=state["initial_adapter"],
                             final_adapter=state["rounds"][-1]["adapter"]["after"] if state["rounds"] else state["initial_adapter"],
                             adapters_saved=[r["adapter"]["saved_to"] for r in state["rounds"] if r["adapter"]["saved_to"]])
            else:
                entry["status"] = f"started: {state['completed_rounds']} of {state['settings']['rounds']} rounds complete"
        out[name] = entry
    return out


def seed_schedule(reference: str = REFERENCE_RUNS[0]) -> dict:
    """Every derived seed of an optimization run with the registered master seed and the reference search: the same numbers for every benchmark and arm."""
    from llome_es.marge.runner import MargeRunSettings

    settings = MargeRunSettings.from_config(read_json(ROOT / reference))
    schedule: dict = {}
    for (stream, round, index), seed in sorted(settings.seed_schedule().items()):
        schedule.setdefault(stream, {}).setdefault(str(round), {})[str(index)] = seed
    return {"master_seed": settings.master_seed, "rounds": settings.rounds, "derivation": "marge.runner.derive_seed: numpy.random.SeedSequence(entropy=master_seed, "
            "spawn_key=(position of the stream, round, index)); the decoding index is 100 * slot + refinement depth (slot 0 greedy, 1 + i the i-th temperature)",
            "reference_configuration": reference, "streams": schedule}


def build_registry() -> dict:
    reference = read_json(ROOT / REFERENCE_RUNS[0])
    recorded = read_json(REGISTRY)["benchmarks"] if REGISTRY.exists() else {}
    benchmarks = {}
    for name, b in BENCHMARKS.items():
        pinned = INSTANCES[instance_name(name)]
        load_instance(pinned.name)
        dataset, panel = dataset_entry(name)
        benchmarks[name] = {
            "stage": b["stage"],
            "seeds": {"oracle": b["oracle"], "initialization": b["initialization"], "ga": b["ga"], "sft_training": SFT_SEED, "optimization_master": MASTER_SEED,
                      "sft_dataset": {"tie": 0, "filter": 0, "split": 0}, "evaluation_prompt_base": EVALUATION["prompt_seed_base"], "evaluation_decoding": EVALUATION["decoding_seeds"]},
            "instance": {"name": pinned.name, "path": rel(pinned.path), "instance_id": pinned.instance_id, "file_sha256": sha256(pinned.path)},
            "ga_initialization": ga_entry(name, recorded.get(name, {}).get("ga_initialization")), "sft_dataset": dataset, "evaluation_panel": panel,
            "archive_panel": archive_panel_entry(name),
            "sft_checkpoint": checkpoint_entry(name, dataset, recorded.get(name, {}).get("sft_checkpoint")) if dataset["status"] == "built"
            else {"status": "not trained", "run": sft_run_name(name)},
            "optimization_runs": run_entries(name, recorded.get(name, {}).get("optimization_runs")),
        }
    return {
        "name": "ehrlich-oos-v1",
        "purpose": "The central registry of the out-of-sample Ehrlich benchmarks (docs/EHRLICH_OOS.md; the instruction of 2026-12-08, docs/LLOME_EHRLICH_OOS_INSTRUCTIONS.md). "
                   "Every method compared on a benchmark (frozen SFT, MargE, isotropic ES, adaptive Gaussian ES) starts from the artifacts named here: it references this registry "
                   "and reconstructs nothing. Written by scripts/ehrlich_oos.py registry --write from the files on disk; a recorded entry is immutable.",
        "development_benchmark": {"instance": DEVELOPMENT, "instance_id": INSTANCES[DEVELOPMENT].instance_id,
                                  "note": "seed 50494 stays the development benchmark; the instances below are not used for hyperparameter calibration"},
        "seed_selection": {"expression": SEED_EXPRESSION, "fixed_by": "fixed on 2026-12-08, before any instance was generated", "excluded_as_already_used": [0, 1, 50494]},
        "structure": STRUCTURE, "ga": GA,
        "sft": {"configuration": rel(SFT_CONFIG), "configuration_sha256": sha256(SFT_CONFIG), "training_seed": SFT_SEED,
                "checkpoint_rule": "the final one-epoch checkpoint (adapter_final); no learning-rate sweep and no selection of a checkpoint"},
        "evaluation": {**EVALUATION, "derived_decoding_seeds": derived_panel_seeds(),
                       "derivation": f"numpy.random.SeedSequence(entropy=decoding seed, spawn_key=({PANEL_STREAM}, 1 + index of the temperature)); the same for every checkpoint and benchmark",
                       "script": "scripts/panel_evaluation.py", "note": "direct generation from each prompt, no sequential refinement, no perturbation; labels on a diagnostic ledger per instance",
                       "panels": {"independent": "the benchmark's evaluation_panel: 256 independently sampled feasible sequences, held out from the GA archive and the SFT pairs",
                                  "archive": "the benchmark's archive_panel: the 64 seeds the configured seed policy selects for round 1, from the GA archive; an "
                                             "in-distribution diagnostic, reported separately, not held out from the SFT training data; its own diagnostic ledger"},
                       "checkpoint_schedule": "the initial SFT adapter and the final adapter of a trained run with decoding seeds 0, 1 and 2; the adapters after rounds 5 and 10 with "
                                              "decoding seed 0; on both panels. A frozen run's adapter is the initial one in every round and is not evaluated again."},
        "optimization": {"master_seed": MASTER_SEED, "reference_configurations": list(REFERENCE_RUNS), "seed_schedule": rel(SEED_SCHEDULE), "seed_schedule_sha256": sha256(SEED_SCHEDULE),
                         "status": "Stage B (MargE and frozen SFT on OOS-01 and OOS-02) was run after the review of Stage A (2026-12-08) and accepted; "
                                   "Stage C (the same two arms on OOS-03 to 05 with every setting unchanged) followed that acceptance "
                                   "(docs/LLOME_EHRLICH_OOS_STAGE_C_INSTRUCTIONS.md). The state of each run is in its benchmark's optimization_runs."},
        "environment": {"manifest": reference["manifest"], "numerics": reference["numerics"],
                        "note": "the machine, packages and numerical settings of the reference runs; a GPU job on a benchmark runs on this machine or says that it did not"},
        "benchmarks": benchmarks,
    }


def recorded_leaves(value, prefix=""):
    if isinstance(value, dict):
        for k, v in value.items():
            yield from recorded_leaves(v, f"{prefix}/{k}")
    else:
        yield prefix, value


def registry(write: bool) -> int:
    if write:
        if not SEED_SCHEDULE.exists():
            write_json(SEED_SCHEDULE, seed_schedule())
        elif read_json(SEED_SCHEDULE) != seed_schedule():
            raise SystemExit(f"{rel(SEED_SCHEDULE)} is not the schedule the code derives")
        new = build_registry()
        if REGISTRY.exists():
            old = dict(recorded_leaves(read_json(REGISTRY)["benchmarks"]))
            now = dict(recorded_leaves(new["benchmarks"]))
            changed = [k for k, v in old.items() if k.endswith(("sha256", "instance_id")) and v is not None and now.get(k) != v]
            if changed:
                raise SystemExit("a recorded artifact would change; nothing is written:\n  " + "\n  ".join(changed))
        write_json(REGISTRY, new)
        print(f"wrote {rel(REGISTRY)}")
    current = read_json(REGISTRY)
    if current != build_registry():
        print("the registry is not what the files on disk give")
        return 1
    for name, b in current["benchmarks"].items():
        print(f"{name} ({b['stage']}): instance {b['instance']['instance_id']} | GA {b['ga_initialization']['status']} | SFT dataset {b['sft_dataset']['status']} | "
              f"panel {b['evaluation_panel']['status']} | archive panel {b['archive_panel']['status']} | SFT checkpoint {b['sft_checkpoint']['status']} | runs "
              + (", ".join(f"{n}: {r['status']}" for n, r in b["optimization_runs"].items()) or "none"))
    print("the registry matches the files on disk")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    v = sub.add_parser("verify-instances")
    v.add_argument("--out-dir", type=Path, required=True)
    r = sub.add_parser("registry")
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    a = sub.add_parser("archive-panel")
    a.add_argument("--benchmark", required=True, choices=[*BENCHMARKS, "development"])
    args = p.parse_args(argv)
    if args.command == "verify-instances":
        return verify_instances(args.out_dir)
    if args.command == "archive-panel":
        sys.path.insert(0, str(ROOT / "scripts"))
        m = build_archive_panel(args.benchmark)
        print(f"wrote {rel(archive_panel_folder(args.benchmark))}: {m['prompts']} prompts, fitness {m['labels']['fitness']['by_value']}, overlap {m['overlap']}")
        return 0
    return registry(args.write)


if __name__ == "__main__":
    raise SystemExit(main())
