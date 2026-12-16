#!/usr/bin/env python
"""Out-of-sample evaluation of isotropic ES: the audit of the registered benchmarks, the frozen configurations and the checks between arms.

docs/EHRLICH_OOS_ES.md (state, readings, rules) and docs/LLOME_EHRLICH_OOS_ES_INSTRUCTIONS.md (the instruction, 2026-12-13). Three isotropic ES
configurations of the development experiments (ES-Reference: arm A of M4D-V6; ES-LargeStep: arm H of M4D-V7; ES-Greedy: arm B of M4D-V6) on the five
registered out-of-sample benchmarks of ``configs/benchmarks/ehrlich_oos_v1.json``, beside the finished Pythia-160M MargE and frozen-SFT runs. The runs are
made by ``scripts/iterative_es_v5.py`` (a configuration with a ``benchmark`` block), their means are evaluated by ``scripts/panel_evaluation.py`` (checkpoint
source ``es_run``). This script writes nothing of a run and loads no base model.

    python scripts/ehrlich_oos_es.py audit [--checkpoint-root DIR] [--out FILE]   # every registered artifact against its recorded hash (the adapters where they are)
    python scripts/ehrlich_oos_es.py exclusions [--check]                         # the (empty) list of held-back sequences the runs pin; written once
    python scripts/ehrlich_oos_es.py run-configs [--check]                        # the fifteen run configurations and the reduced integration one; each written once
    python scripts/ehrlich_oos_es.py eval-configs [--check]                       # the checkpoint-evaluation configurations of the two stages and of the integration test
    python scripts/ehrlich_oos_es.py differences                                  # every configuration against its development source, key by key
    python scripts/ehrlich_oos_es.py geometry --checkpoint-root DIR [--out FILE]  # effective-weight size of the perturbation and of the two steps, per benchmark adapter
    python scripts/ehrlich_oos_es.py workload                                     # generation attempts of the runs and of the checkpoint evaluation, by stage
    python scripts/ehrlich_oos_es.py first-round DIR DIR [--out FILE]             # two arms of one benchmark: what of round 1 must be identical (exit code 1 if not)

**The configurations.** A run configuration is its development source with the benchmark put in place: the ``benchmark`` block, that benchmark's SFT
adapter, instance and GA archive, the registry's master seed 0, an empty list of held-back sequences (the MargE and frozen-SFT runs held nothing back, and the
development validation panels are sequences of another instance), the stopping fitness 1.0 of the registered runs, and descriptive text. Every scientific
block (parameterization, rounds, perturbation, update, training, mean evaluation, refinement, acquisition, generation, seed derivation and streams,
numerics, the oracle cap, the scheduled attempts, the manifest) is the source's, byte for byte in its JSON value: ``differences`` and the tests compare them.
No setting is calibrated on an out-of-sample benchmark. A configuration is written once and never rewritten.

**Staging** ("do a pilot first"). All fifteen configurations are frozen together; the pilot runs OOS-01 and OOS-02 (the registry's
pilot benchmarks), the other three follow a review of it.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ehrlich_oos import read_json, rel, sha256, write_json  # noqa: E402

NAME = "ehrlich-oos-es-v1"
REGISTRY = "configs/benchmarks/ehrlich_oos_v1.json"
INSTRUCTION = "docs/LLOME_EHRLICH_OOS_ES_INSTRUCTIONS.md"
STATE = "docs/EHRLICH_OOS_ES.md"
INSTRUCTED_ON = "2026-12-13"
#: The three configurations: the name the instruction gives each, its development source (pinned), and the label that source carries (it enters no seed).
ARMS = {
    "reference": {"title": "ES-Reference", "source": "configs/es/m4d_v6_arm_a.json", "source_sha256": "2725437e7b717ce1d222701d6bc72ce63c23157274501f1f06187c932d29f8b2", "label": "A",
                  "what": "the canonical isotropic ES baseline: 32 antithetic directions, 64 training prompts, two decoding replicates at 0.6 under pairwise common random numbers, "
                          "mean update of coordinate RMS 0.05"},
    "largestep": {"title": "ES-LargeStep", "source": "configs/es/m4d_v7_arm_h.json", "source_sha256": "2bce28ccdf3951f54f3cbe7c4da9ea1af27ff2a37bb238ab55bcb6192e1012ec", "label": "H",
                  "what": "ES-Reference with a mean update of coordinate RMS 0.10 (sigma 0.1566 unchanged; no decay, clipping, positivity constraint, momentum or acceptance test)"},
    "greedy": {"title": "ES-Greedy", "source": "configs/es/m4d_v6_arm_b.json", "source_sha256": "1824d1470ff0b477e6aae0441555e966e632991af14e74f6858f73babd5f6ca0", "label": "B",
               "what": "128 training prompts and one greedy generation per prompt and perturbed model (no temperature, no random numbers) in the population phase; the mean's "
                       "evaluations and the refinement keep their sampled decoding; mean update of coordinate RMS 0.05"},
}
STAGES = {"pilot": ("OOS-01", "OOS-02"), "confirmation": ("OOS-03", "OOS-04", "OOS-05")}
EXCLUSIONS = "data/es/oos-es-v1/exclusions.json"
EVAL_ROOT = "results/oos/eval-es"
INTEGRATION = {"benchmark": "OOS-01", "source": "configs/es/m4d_v5_integration_a.json", "source_sha256": "d484a2f91f71e491dda5ec1dbf9b4079c36458c1081529b942fe56c6e50f1862", "config": "configs/es/oos_es_integration.json", "name": "oos-es-integration",
               "out_dirs": ("results/es/oos-es-integration", "results/es/oos-es-integration-resumed"), "eval_root": "results/oos/eval-es-integration"}
#: What a run configuration may differ in from its development source (top-level keys, and the one nested value).
ALLOWED_DIFFERENCES = ("name", "status", "purpose", "approval", "benchmark", "checkpoint", "instance_id", "initial_archive", "validation_exclusions", "seed.master", "stopping",
                       "oracle.note", "run_with", "derived_from")
#: The round's checkpoints of the registered evaluation schedule: rounds 5 and 10 with decoding seed 0, the final mean with seeds 0, 1 and 2.
SCHEDULE = ((5, "round05", [0]), (10, "round10", [0]), ("final", "final", [0, 1, 2]))
PANELS = ["independent", "archive"]


def number(benchmark: str) -> str:
    return benchmark.split("-")[1]


def stage_of(benchmark: str) -> str:
    return next(stage for stage, members in STAGES.items() if benchmark in members)


def run_name(benchmark: str, arm: str) -> str:
    return f"oos{number(benchmark)}-es-{arm}-v1"


def run_config(benchmark: str, arm: str) -> Path:
    return ROOT / "configs" / "es" / f"oos{number(benchmark)}_es_{arm}_v1.json"


def run_dir(benchmark: str, arm: str) -> str:
    return f"results/es/{run_name(benchmark, arm)}"


def registry() -> dict:
    return read_json(ROOT / REGISTRY)


# ---------------------------------------------------------------- audit


def audit(checkpoint_root: "Path | None" = None) -> dict:
    """Every artifact the registry records for the five benchmarks, against its recorded hash. An adapter is hashed where ``checkpoint_root`` holds it."""
    from llome_es.benchmarks import load_instance

    reg, rows, ok = registry(), {}, True
    for name, b in reg["benchmarks"].items():
        ga, data, sft = b["ga_initialization"], b["sft_dataset"], b["sft_checkpoint"]
        instance = load_instance(b["instance"]["name"])  # refuses a file that is not the pinned one
        checks = {
            "instance_file": sha256(ROOT / b["instance"]["path"]) == b["instance"]["file_sha256"],
            "instance_id": instance.instance_id == b["instance"]["instance_id"],
            "ga_sequences": sha256(ROOT / ga["path"] / "sequences.jsonl") == ga["sequences_sha256"],
            "ga_summary": sha256(ROOT / ga["path"] / "summary.json") == ga["summary_sha256"],
            "ga_scored_on_this_instance": read_json(ROOT / ga["path"] / "summary.json")["instance_id"] == instance.instance_id,
            "sft_dataset_files": all(sha256(ROOT / data["path"] / f) == h for f, h in data["files"].items()),
            "sft_dataset_built_from_the_ga_archive": data["source_ga_sequences_sha256"] == ga["sequences_sha256"],
            "independent_panel": sha256(ROOT / b["evaluation_panel"]["path"]) == b["evaluation_panel"]["sha256"],
            "archive_panel": sha256(ROOT / b["archive_panel"]["path"]) == b["archive_panel"]["sha256"],
            "sft_training_record": sha256(ROOT / sft["record"]) == sft["record_sha256"],
            "sft_adapter_trained_on_the_dataset": read_json(ROOT / sft["record"])["dataset"]["sha256"]["train.jsonl"] == data["files"]["train.jsonl"],
            "master_seed_is_zero": b["seeds"]["optimization_master"] == reg["optimization"]["master_seed"] == 0,
        }
        adapter = (checkpoint_root or ROOT) / sft["path"] / "adapter_model.safetensors"
        checks["sft_adapter_file"] = (sha256(adapter) == sft["weights_sha256"]) if adapter.exists() else None  # None: not on this machine (not in git)
        runs = {run: {"best_fitness": r["best_fitness"], "new_oracle_evaluations": r["new_oracle_evaluations"], "generation_attempts": r["generation_attempts"],
                      "completed_rounds": r["completed_rounds"], "status": r["status"]} for run, r in b["optimization_runs"].items()}
        ok &= all(v is not False for v in checks.values())
        rows[name] = {"stage": b["stage"], "instance": b["instance"]["name"], "instance_id": b["instance"]["instance_id"],
                      "ga": {"distinct": ga["distinct_sequences"], "feasible": ga["feasible_distinct_sequences"], "best_fitness": ga["best_fitness"]},
                      "sft_adapter": {"run": sft["run"], "weights_sha256": sft["weights_sha256"], "on_this_machine": adapter.exists()}, "checks": checks, "reference_runs": runs}
    return {"study": NAME, "registry": REGISTRY, "registry_sha256": sha256(ROOT / REGISTRY), "checkpoint_root": Path(checkpoint_root).as_posix() if checkpoint_root else None,
            "benchmarks": rows, "every_recorded_hash_matches": bool(ok),
            "every_adapter_verified": all(r["checks"]["sft_adapter_file"] is True for r in rows.values())}


# ---------------------------------------------------------------- the held-back list


def exclusions_document() -> dict:
    return {"what": "the held-back sequences of the out-of-sample ES runs: none. The MargE and frozen-SFT runs on these benchmarks held nothing back, and the fixed validation "
                    "panels of the development ES experiments are sequences of another Ehrlich instance. The benchmarks' evaluation panels are not optimization inputs and are "
                    "never read by a run; a sequence of the archive panel is a GA-archive sequence and stays available to the optimizer, as it was in the MargE runs.",
            "sequences": []}


def exclusions(check: bool) -> int:
    path = ROOT / EXCLUSIONS
    if path.exists():
        same = read_json(path) == exclusions_document()
        print(f"{EXCLUSIONS}: exists, {'equal to what the code gives' if same else 'DIFFERENT from what the code gives'} (sha256 {sha256(path)[:16]})")
        return int(not same)
    if check:
        print(f"{EXCLUSIONS}: not written yet")
        return 0
    write_json(path, exclusions_document())
    print(f"wrote {EXCLUSIONS} (sha256 {sha256(path)[:16]})")
    return 0


# ---------------------------------------------------------------- run configurations


def benchmark_blocks(benchmark: str, b: dict) -> dict:
    """The blocks of a run configuration that put a registered benchmark in place."""
    ga, sft = b["ga_initialization"], b["sft_checkpoint"]
    if not (ROOT / EXCLUSIONS).exists():
        raise SystemExit(f"{EXCLUSIONS} does not exist; write it first (python scripts/ehrlich_oos_es.py exclusions)")
    return {
        "benchmark": {"registry": REGISTRY, "id": benchmark, "instance": b["instance"]["name"],
                      "note": "the run is made on this registered benchmark: scripts/iterative_es_v5.py loads the instance by its pinned name and refuses to run unless the GA "
                              "archive, the SFT adapter (by its file hash and the dataset it was trained on), the master seed, the numerical settings and the manifest are the ones "
                              "this registry entry names. Nothing of the development benchmark (instance 50494) is read."},
        "checkpoint": {"base_model": sft["base_model"], "revision": sft["revision"], "run": sft["run"], "weights": Path(sft["path"]).name, "sha256": sft["weights_sha256"],
                       "selected_in": f"{REGISTRY} ({benchmark}, sft_checkpoint): the final one-epoch checkpoint of the benchmark's own SFT adapter, the starting point of the "
                                      "benchmark's MargE and frozen-SFT runs; no selection of a checkpoint"},
        "instance_id": b["instance"]["instance_id"],
        "initial_archive": {
            "ga_run": Path(ga["path"]).name, "sequences_sha256": ga["sequences_sha256"], "distinct_sequences": ga["distinct_sequences"],
            "feasible_sequences": ga["feasible_distinct_sequences"], "historical_oracle": ga["historical_oracle"],
            "use": f"read-only: the cumulative archive at the start, the prompt pool of round 1 and the labels the oracle cache knows without a new evaluation. Best fitness "
                   f"{ga['best_fitness']:g}, starting fitness {ga['starting_fitness']:g}. The initial archive of the benchmark's MargE and frozen-SFT runs.",
            "excluded": ["the benchmark's evaluation panels (the independent prompts and the archive panel's file), their outputs and their labels (results/oos/eval, "
                         "results/oos/eval-1b, results/oos/eval-es)",
                         "every sequence, label, adapter and result of the MargE and frozen-SFT runs on this benchmark and of their analyses",
                         "every file of another benchmark and of the development benchmark (instance 50494): its GA archive, SFT data, adapters, prompt sets, validation panels "
                         "and every run and diagnostic made on it",
                         "every output, label and mean of the other ES runs of this study"]},
        "validation_exclusions": {"file": EXCLUSIONS, "sha256": sha256(ROOT / EXCLUSIONS), "sequences": 0,
                                  "note": "an empty list: nothing is held back from these runs, as nothing was held back from the benchmark's MargE and frozen-SFT runs. The "
                                          "loop's held-back mechanism is unchanged and has nothing to act on."},
    }


def run_configuration(benchmark: str, arm: str) -> dict:
    """The development source of ``arm`` on a registered benchmark. Every scientific block is the source's value."""
    spec, b = ARMS[arm], registry()["benchmarks"][benchmark]
    source_path = ROOT / spec["source"]
    source = read_json(source_path)
    if source["arm"] != spec["label"] or sha256(source_path) != spec["source_sha256"]:
        raise SystemExit(f"{spec['source']} is not the pinned configuration of arm {spec['label']}")
    blocks = benchmark_blocks(benchmark, b)
    others = [run_dir(x, a) for x in (m for members in STAGES.values() for m in members) for a in ARMS if (x, a) != (benchmark, arm)]
    replaced = {
        "name": run_name(benchmark, arm),
        "status": f"{spec['title']} on benchmark {benchmark} (Ehrlich instance {b['instance']['name']}; stage: {stage_of(benchmark)}) of the out-of-sample evaluation of isotropic "
                  f"ES ({STATE}, {INSTRUCTION}). One trajectory; never rewritten once written; the run is not extended, repeated or tuned on another run's results.",
        "purpose": f"Does an isotropic ES configuration established on the development benchmark (instance 50494) generalize to an Ehrlich function it was never tuned on? "
                   f"{spec['title']}: {spec['what']}. The configuration {spec['source']} with the benchmark put in place: its own instance, GA archive and SFT adapter, the "
                   f"registry's master seed 0 (shared by the three ES configurations of a benchmark: the label enters no seed, so they share the round-1 panel, the direction bank "
                   f"and the decoding seeds of the mean), nothing held back, and the stopping fitness 1.0 of the registered runs. Fifteen rounds from z = 0 and the GA archive; own "
                   f"archive and ledger. No setting was calibrated on this benchmark and none is to be. Compared, within the benchmark, with the other two ES configurations and "
                   f"with the finished Pythia-160M MargE and frozen-SFT runs (results/marge/oos{number(benchmark)}-diverse-{{marge,frozen}}-v1) at common realized oracle budgets "
                   f"and against generation attempts; its saved means are evaluated by scripts/panel_evaluation.py on the benchmark's two fixed panels, which the run never reads.",
        "approval": {"approved": True, "date": INSTRUCTED_ON,
                     "note": f"fixed on {INSTRUCTED_ON} ({INSTRUCTION}: three isotropic ES configurations on the five registered out-of-sample benchmarks, "
                             "hyperparameters frozen before execution; 'do a pilot first': OOS-01 and OOS-02 run first, OOS-03 to OOS-05 after a review of them). The "
                             "experiment is instructed; every pod session needs a recorded authorization (configs/gpu/authorizations). Covers this configuration and its "
                             "output folder only: no extension, replication, further ES variant or tuning on an out-of-sample outcome."},
        **blocks,
        "stopping": {"fitness": 1.0,
                     "note": "the stopping rule of the registered runs: the run ends after the round in which the best known fitness reaches the benchmark's maximum, 1.0; that "
                             "round is completed whole and no later round is run"},
        "run_with": others + [EVAL_ROOT],
        "derived_from": {"config": spec["source"], "sha256": sha256(source_path), "differences": list(ALLOWED_DIFFERENCES),
                         "note": "every scientific setting (model family and LoRA shape, parameterization, sigma, directions, decoding of the population, update rule and size, "
                                 "reward, panel rule, mean evaluation, refinement, acquisition, generation, seed derivation and streams, numerics, the oracle cap, the manifest) is "
                                 "the development configuration's, unchanged; tests/test_ehrlich_oos_es.py compares the two files key by key."},
    }
    out = {}
    for key, value in source.items():  # the source's order; a new block goes where its neighbour in meaning is
        if key == "checkpoint":
            out["benchmark"] = replaced["benchmark"]
        out[key] = copy.deepcopy(replaced.get(key, value))
        if key == "seed":
            out["seed"]["master"] = b["seeds"]["optimization_master"]
            out["stopping"] = replaced["stopping"]
    out["oracle"]["note"] = (f"not a budget the run is steered by ('Remove the oracle evaluation cap so ES can use more evaluations if needed'; the "
                             "instruction: 'the existing nonbinding ES oracle cap of 168,240'): the most new evaluations the schedule can make, 15 x (512 + 8192 + 512 + 2000), so "
                             "that no evaluation is refused or truncated. The MargE and frozen-SFT runs were capped at their schedule's maximum too (15 x 2,000). Own ledger, which "
                             "starts with the GA labels and nothing else.")
    if set(out) - set(source) != {"benchmark", "stopping"}:
        raise SystemExit("a run configuration adds the benchmark and the stopping block to its source and nothing else")
    return out


def integration_configuration() -> dict:
    """The reduced configuration of the integration test of the benchmark path: the development integration configuration of arm A on OOS-01. A functional test."""
    spec = INTEGRATION
    b = registry()["benchmarks"][spec["benchmark"]]
    source_path = ROOT / spec["source"]
    source = read_json(source_path)
    if sha256(source_path) != spec["source_sha256"]:
        raise SystemExit(f"{spec['source']} is not the pinned integration configuration")
    blocks = benchmark_blocks(spec["benchmark"], b)
    out = {}
    for key, value in source.items():
        if key == "checkpoint":
            out["benchmark"] = blocks["benchmark"]
        out[key] = copy.deepcopy(blocks.get(key, value))
        if key == "seed":
            out["seed"]["master"] = b["seeds"]["optimization_master"]
            out["stopping"] = {"fitness": 1.0, "note": "the stopping rule of the registered runs"}
    out.update(
        name=spec["name"],
        status=f"Integration test of the registered-benchmark path of scripts/iterative_es_v5.py on {spec['benchmark']} ({STATE}). A functional test: its numbers are not "
               "interpreted, its labels, sequences and means initialize nothing and enter no other archive.",
        purpose=f"The reduced integration configuration of arm A of M4D-V5 ({spec['source']}) with benchmark {spec['benchmark']} put in place, run uninterrupted and interrupted "
                "and resumed, and compared: does a run on a registered benchmark load that benchmark's instance, adapter and archive, keep its own ledger, and resume to the same "
                "files? Its saved means are then read by scripts/panel_evaluation.py (checkpoint source es_run).",
        approval={"approved": True, "date": INSTRUCTED_ON, "note": f"part of the work package fixed on {INSTRUCTED_ON} ({INSTRUCTION}, section 10: 'integration "
                                                                   "testing'); the pod session needs a recorded authorization"},
        run_with=list(spec["out_dirs"]) + [spec["eval_root"]],
        derived_from={"config": spec["source"], "sha256": sha256(source_path), "differences": list(ALLOWED_DIFFERENCES),
                      "note": "the reduced schedule of the development integration test, unchanged; only the benchmark is put in place"})
    return out


def run_configurations() -> dict[Path, dict]:
    out = {run_config(b, arm): run_configuration(b, arm) for members in STAGES.values() for b in members for arm in ARMS}
    out[ROOT / INTEGRATION["config"]] = integration_configuration()
    return out


def differences(config: dict, source: dict) -> list[str]:
    """Where a configuration differs from its source: top-level keys, and for ``seed`` and ``oracle`` the keys inside."""
    out = []
    for key in sorted(set(config) | set(source)):
        a, b = config.get(key), source.get(key)
        if a == b:
            continue
        if key in ("seed", "oracle") and isinstance(a, dict) and isinstance(b, dict):
            out += [f"{key}.{k}" for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
        else:
            out.append(key)
    return out


def report_differences() -> int:
    status = 0
    for path, _ in run_configurations().items():
        if not path.exists():
            print(f"{rel(path)}: not written yet")
            continue
        config = read_json(path)
        source = read_json(ROOT / config["derived_from"]["config"])
        found = differences(config, source)
        pinned = sha256(ROOT / config["derived_from"]["config"]) == config["derived_from"]["sha256"]
        extra = sorted(set(found) - set(ALLOWED_DIFFERENCES))
        status |= bool(extra) or not pinned
        print(f"{rel(path)} against {config['derived_from']['config']}: differs in {found}" + (f"; NOT ALLOWED: {extra}" if extra else "; only the allowed differences")
              + ("" if pinned else "; THE SOURCE IS NOT THE PINNED FILE"))
    arms = {arm: read_json(run_config("OOS-01", arm)) for arm in ARMS if run_config("OOS-01", arm).exists()}
    if len(arms) == len(ARMS):
        for other in ("largestep", "greedy"):
            print(f"ES-Reference against {ARMS[other]['title']} (OOS-01), outside descriptive text: "
                  f"{scientific_differences(arms['reference'], arms[other])}")
    return int(status)


def leaves(value, prefix: str = "") -> dict:
    """The leaves of a JSON value by their dotted path, without descriptive text (notes, purposes, statuses and what a configuration says about its relatives)."""
    text = ("note", "status", "purpose", "name", "approval", "run_with", "derived_from", "estimator", "stream_use", "rule_text")
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if k not in text:
                out.update(leaves(v, f"{prefix}.{k}" if prefix else k))
        return out
    return {prefix: value}


def scientific_differences(a: dict, b: dict) -> dict:
    """The settings two configurations differ in, by path: ``[value in a, value in b]``."""
    x, y = leaves(a), leaves(b)
    return {k: [x.get(k), y.get(k)] for k in sorted(set(x) | set(y)) if x.get(k) != y.get(k)}


# ---------------------------------------------------------------- evaluation configurations


def checkpoint_entries(benchmark: str, folder_of=run_dir, arms=tuple(ARMS), schedule=SCHEDULE) -> list[dict]:
    n = number(benchmark)
    return [{"id": f"oos{n}-es-{arm}-{tag}", "benchmark": benchmark, "method": f"es_{arm}", "source": "es_run", "run": folder_of(benchmark, arm), "round": r,
             "panels": list(PANELS), "decoding_seeds": list(seeds)} for arm in arms for r, tag, seeds in schedule]


def eval_configuration(stage: str) -> dict:
    members = STAGES[stage]
    entries = [e for b in members for e in checkpoint_entries(b)]
    comparisons = []
    for b in members:
        n = number(b)
        for suffix in ("", "@archive"):
            for tag in ("final", "round05", "round10"):
                comparisons += [[f"oos{n}-es-largestep-{tag}{suffix}", f"oos{n}-es-reference-{tag}{suffix}"], [f"oos{n}-es-greedy-{tag}{suffix}", f"oos{n}-es-reference-{tag}{suffix}"]]
            for arm in ARMS:
                comparisons += [[f"oos{n}-es-{arm}-final{suffix}", f"oos{n}-es-{arm}-round05{suffix}"], [f"oos{n}-es-{arm}-final{suffix}", f"oos{n}-es-{arm}-round10{suffix}"]]
    return {
        "name": f"oos-es-{stage}-v1",
        "purpose": f"Out-of-sample evaluation of isotropic ES ({INSTRUCTION}, section 8; {STATE}), stage {stage} ({', '.join(members)}): the conditional evaluation of the means "
                   "the three ES configurations committed after rounds 5 and 10 (decoding seed 0) and after their last round (decoding seeds 0, 1 and 2) on both fixed panels of "
                   "each benchmark, with the registered protocol, panels and decoding seeds of the MargE and SFT checkpoints (temperatures 0.8 and 1.0, 16 samples per prompt, "
                   "direct generation, no refinement), so that an ES mean is compared with them prompt by prompt on common random numbers. Each mean is built from the benchmark's "
                   "SFT adapter by rank scaling (source es_run) and never saved. The SFT and MargE checkpoints are not generated again: their stored records "
                   "(results/oos/eval, never appended to) are read by the analysis. Own evaluation ledgers under results/oos/eval-es; a measurement, never a selection; no "
                   "output or label of it reaches an optimizer or an archive.",
        "approval": {"approved": True, "date": INSTRUCTED_ON,
                     "note": f"fixed on {INSTRUCTED_ON} ({INSTRUCTION}, section 8); the generation needs a GPU session with a recorded authorization and the "
                             "finished runs"},
        "registry": REGISTRY, "out_root": EVAL_ROOT, "checkpoints": entries, "comparisons": comparisons,
        "oracle": {"budget_per_instance": 200000,
                   "note": "a hard cap on the distinct sequences of one evaluation ledger (one per instance and panel), over every checkpoint evaluated on it; the most this "
                           "configuration can score on one ledger is 3 x 5 x 8,192 = 122,880"},
    }


def integration_eval_configuration() -> dict:
    spec = INTEGRATION
    entries = checkpoint_entries(spec["benchmark"], folder_of=lambda b, arm: spec["out_dirs"][0], arms=("integration",), schedule=((1, "round01", [0]), ("final", "final", [0])))
    return {
        "name": "oos-es-integration",
        "purpose": f"Integration test of the checkpoint source es_run of scripts/panel_evaluation.py ({STATE}): the means the reduced integration run on "
                   f"{spec['benchmark']} committed after its first and its last round, on both panels with decoding seed 0. A functional test: its numbers are not interpreted and "
                   "its labels stay on a ledger of its own folder.",
        "approval": {"approved": True, "date": INSTRUCTED_ON, "note": f"part of the work package fixed on {INSTRUCTED_ON}; the generation needs a GPU session with a "
                                                                      "recorded authorization"},
        "registry": REGISTRY, "out_root": spec["eval_root"], "checkpoints": entries,
        "comparisons": [[entries[1]["id"], entries[0]["id"]], [entries[1]["id"] + "@archive", entries[0]["id"] + "@archive"]],
        "oracle": {"budget_per_instance": 50000, "note": "a hard cap on the distinct sequences of one evaluation ledger of the integration test"},
    }


def eval_configurations() -> dict[Path, dict]:
    out = {ROOT / "configs" / "eval" / f"oos_es_{stage}_v1.json": eval_configuration(stage) for stage in STAGES}
    out[ROOT / "configs" / "eval" / "oos_es_integration.json"] = integration_eval_configuration()
    return out


def write_once(files: dict[Path, dict], check: bool) -> int:
    """Write the configurations that do not exist; compare those that do. A configuration is never rewritten."""
    status = 0
    for path, config in files.items():
        if path.exists():
            same = read_json(path) == config
            print(f"{rel(path)}: exists, {'equal to what the code gives' if same else 'DIFFERENT from what the code gives'} (sha256 {sha256(path)[:16]})")
            status |= not same
        elif check:
            print(f"{rel(path)}: not written yet")
        else:
            write_json(path, config)
            print(f"wrote {rel(path)} (sha256 {sha256(path)[:16]})")
    return int(status)


# ---------------------------------------------------------------- workload


def workload() -> dict:
    """Generation attempts of the study: the runs from their own schedule, the checkpoint evaluation from the registry's protocol and the panels' sizes."""
    reg = registry()
    p = reg["evaluation"]
    out = {"runs": {}, "evaluation": {}, "integration": {}}
    for stage, members in STAGES.items():
        runs = [read_json(run_config(b, arm)) for b in members for arm in ARMS]
        per_seed = {b: sum(reg["benchmarks"][b][block]["prompts"] for block in ("evaluation_panel", "archive_panel")) * p["samples"] * len(p["temperatures"]) for b in members}
        seeds = sum(len(s) for _, _, s in SCHEDULE)
        out["runs"][stage] = {"trajectories": len(runs), "attempts_per_trajectory": runs[0]["scheduled_generation_attempts"]["run"],
                              "attempts": sum(r["scheduled_generation_attempts"]["run"] for r in runs), "oracle_cap_per_trajectory": runs[0]["oracle"]["budget"]}
        out["evaluation"][stage] = {"checkpoints": len(members) * len(ARMS) * len(SCHEDULE), "decoding_seed_evaluations": len(members) * len(ARMS) * seeds,
                                    "attempts_per_decoding_seed_both_panels": per_seed, "attempts": sum(per_seed[b] * len(ARMS) * seeds for b in members)}
    integration = read_json(ROOT / INTEGRATION["config"])
    per_seed = sum(reg["benchmarks"][INTEGRATION["benchmark"]][block]["prompts"] for block in ("evaluation_panel", "archive_panel")) * p["samples"] * len(p["temperatures"])
    out["integration"] = {"run_attempts": integration["scheduled_generation_attempts"]["run"], "runs": "uninterrupted, and interrupted and resumed (replays generate nothing new but "
                          "the interrupted units)", "attempts_of_two_runs": 2 * integration["scheduled_generation_attempts"]["run"], "evaluation_attempts": 2 * per_seed}
    out["totals"] = {"run_attempts": sum(s["attempts"] for s in out["runs"].values()), "evaluation_attempts": sum(s["attempts"] for s in out["evaluation"].values()),
                     "integration_attempts": out["integration"]["attempts_of_two_runs"] + out["integration"]["evaluation_attempts"]}
    return out


# ---------------------------------------------------------------- geometry


def adapter_geometry(adapter_dir: Path):
    """The Frobenius geometry of the rank-scaling directions of a saved LoRA adapter (``RankGeometry``), from its file alone: no base model is loaded."""
    from safetensors.torch import load_file

    from llome_es.es.product_svd import RankGeometry

    tensors = load_file(str(adapter_dir / "adapter_model.safetensors"))
    config = read_json(adapter_dir / "adapter_config.json")
    a_names = sorted(k for k in tensors if "lora_A" in k)
    pairs = [(a, a.replace("lora_A", "lora_B")) for a in a_names]
    if not pairs or any(b not in tensors for _, b in pairs):
        raise SystemExit(f"{adapter_dir} is not a LoRA adapter with paired lora_A and lora_B tensors")
    scaling = config["lora_alpha"] / config["r"]
    return RankGeometry(tensors, pairs, [scaling] * len(pairs)), {"layers": len(pairs), "rank": config["r"], "alpha": config["lora_alpha"], "scaling": scaling}


def geometry(checkpoint_root: Path, development_root: "Path | None" = None) -> dict:
    """Per benchmark adapter: the expected relative change of the pooled effective update ``B A`` under ``z ~ N(0, sigma^2 I)`` and under an isotropic step of the two
    update sizes, with the per-layer spread of the rank-component norms. The same sigma and step sizes on every benchmark; nothing is rescaled."""
    reg = registry()
    sigma = read_json(run_config("OOS-01", "reference"))["perturbation"]["sigma"]
    steps = {arm: read_json(run_config("OOS-01", arm))["update"]["rms"] for arm in ARMS}
    rows = {}
    adapters = {name: checkpoint_root / b["sft_checkpoint"]["path"] for name, b in reg["benchmarks"].items()}
    if development_root is not None:
        adapters["development"] = development_root / "checkpoints" / "sft" / "pilot-r16-lr1e-4-seed0" / "adapter_final"
    for name, folder in adapters.items():
        if name in reg["benchmarks"] and sha256(folder / "adapter_model.safetensors") != reg["benchmarks"][name]["sft_checkpoint"]["weights_sha256"]:
            raise SystemExit(f"{folder} is not the registered SFT adapter of {name}")
        g, shape = adapter_geometry(folder)
        unit = g.sigma_for(1.0)  # the sigma (and the coordinate RMS of an isotropic step) that changes the pooled update by a relative RMS of 1
        norms = [math.sqrt(n) for n in g.update_norms_squared]
        rows[name] = {**shape, "dimension": g.dimension, "sigma_per_unit_relative_change": unit,
                      "relative_change_of_the_perturbation": {"sigma": sigma, "expected_rms": sigma / unit},
                      "relative_change_of_an_isotropic_step": {arm: {"coordinate_rms": rms, "expected_rms": rms / unit} for arm, rms in steps.items()},
                      "update_norm_by_layer": {"min": min(norms), "max": max(norms), "pooled": math.sqrt(sum(g.update_norms_squared))},
                      "note": "expected root-mean-square values over isotropic directions (trace of the Gram matrix); the size a particular direction or step realized is "
                              "computed from the run's own seeds and means by the analysis"}
    return {"study": NAME, "what": "effective-weight size of the ES perturbation and of the mean's steps per SFT anchor: the relative change of the pooled LoRA update B A; sigma "
                                   "and the update sizes are the same on every benchmark and are not rescaled", "adapters": rows}


# ---------------------------------------------------------------- checks between two arms


def first_round_check(a: Path, b: Path) -> dict:
    """Two ES runs of one benchmark under one master seed: what of round 1 must be identical.

    Always: the master seed, the ordered round-1 panel, the direction bank and the evaluation of the mean before the update (the SFT adapter on the whole
    panel under the same decoding seeds). For two arms with the same population settings (ES-Reference and ES-LargeStep) also every population row, the
    rewards, the replicate gradients and the gradient estimate, and the means after the first step in the ratio of the two update sizes.
    """
    import numpy as np

    from product_svd_magnitude_checks import BEFORE_THE_UPDATE, first_round

    x, y = first_round(a), first_round(b)
    sx, sy = x["settings"], y["settings"]
    population = ("directions", "replicates", "train_prompts", "greedy", "train_temperature", "sigma")
    same_population = all(sx[k] == sy[k] for k in population)
    rows = lambda r, phase: [q for q in r["rows"] if q["phase"] == phase]  # noqa: E731
    px, py = json.loads(x["panel"]), json.loads(y["panel"])
    checks = {
        "same_master_seed": sx["master_seed"] == sy["master_seed"],
        "same_benchmark": read_json(a / "run.json").get("benchmark") == read_json(b / "run.json").get("benchmark"),
        "same_sft_adapter_and_initial_archive": all(read_json(a / "run.json")[k] == read_json(b / "run.json")[k] for k in ("checkpoint", "initial_archive")),
        # the ordered panel of 128 prompts, its seed and its policy; arms with the same population settings write the same file, byte for byte
        "round_one_panel_identical": (x["panel"] == y["panel"]) if same_population else all(px[k] == py[k] for k in ("sequences", "ids", "fitness", "policy", "seed", "prompts_sha256")),
        "gradient_prompts_are_a_prefix_of_the_shared_panel": all(p["gradient_prompt_ids"] == p["ids"][: len(p["gradient_prompt_ids"])] for p in (px, py)),
        "direction_bank_identical": x["training"]["direction_seeds"] == y["training"]["direction_seeds"],
        "mean_before_rows_identical": rows(x, "A") == rows(y, "A") and len(rows(x, "A")) > 0,
        "mean_before_summary_identical": x["summary"]["mean_before"] == y["summary"]["mean_before"],
    }
    compared = {"same_population_settings": same_population, "panel_prompts": len(px["ids"]), "gradient_prompts": [len(px["gradient_prompt_ids"]), len(py["gradient_prompt_ids"])],
                "mean_before_rows": len(rows(x, "A")), "population_rows": [len(rows(x, "B")), len(rows(y, "B"))]}
    if same_population:
        differing = sorted(k for k in set(sx) | set(sy) if sx.get(k) != sy.get(k))
        zx, zy = np.asarray(x["summary"]["z"], dtype=np.float64), np.asarray(y["summary"]["z"], dtype=np.float64)
        ratio = sy["update_rms"] / sx["update_rms"]
        exact = ratio > 0 and float(np.log2(ratio)).is_integer()  # a power of two scales the float64 coordinates exactly
        moved = bool(x["summary"]["update"]["applied"]) and bool(y["summary"]["update"]["applied"])
        checks.update({
            "settings_differ_in_the_label_and_the_update_size_only": set(differing) <= {"label", "update_rms"},
            "population_rows_identical": rows(x, "B") == rows(y, "B") and len(rows(x, "B")) > 0,
            "seeds_rewards_and_gradients_of_the_training_record_identical": all(x["training"][k] == y["training"][k] for k in BEFORE_THE_UPDATE),
            "gradient_estimate_identical": x["summary"]["gradient"]["vector"] == y["summary"]["gradient"]["vector"],
            "gradient_diagnostics_identical": x["summary"]["gradient"] == y["summary"]["gradient"],
            "population_summary_identical": x["summary"]["population"] == y["summary"]["population"],
            "means_after_the_first_step_are_in_the_ratio_of_the_update_sizes": bool(np.array_equal(zx * ratio, zy)) if exact else bool(np.allclose(zx * ratio, zy, rtol=1e-12, atol=0.0)),
            "the_first_steps_differ_as_configured": ((sx["update_rms"] == sy["update_rms"]) == bool(np.array_equal(zx, zy))) if moved else True,
        })
        compared.update(ratio_of_the_update_sizes=ratio, ratio_is_a_power_of_two_so_the_scaling_is_exact=bool(exact), both_first_steps_were_made=moved,
                        largest_gap_of_the_scaled_mean=float(np.max(np.abs(zx * ratio - zy))) if zx.size else 0.0, settings_that_differ=differing)
    else:
        compared["note"] = ("the two arms decode their populations differently (prompt count, replicates or greedy decoding): their population rows, rewards and gradient "
                            "estimates are different observations and are not compared")
    return {"what": "round 1 of two ES arms of one benchmark under one master seed", "arms": {"first": {"folder": x["folder"], "label": sx["label"], "update_rms": sx["update_rms"]},
                                                                                             "second": {"folder": y["folder"], "label": sy["label"], "update_rms": sy["update_rms"]}},
            "compared": compared, "checks": checks, "identical": all(checks.values())}


# ---------------------------------------------------------------- command line


def emit(record: dict, out: "Path | None") -> None:
    text = json.dumps(record, indent=2) + "\n"
    if out is not None:
        out = out if out.is_absolute() else ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8", newline="\n")
    print(text, end="")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("audit")
    a.add_argument("--checkpoint-root", type=Path, help="the repository checkout that holds checkpoints/sft (the adapters are not in git)")
    a.add_argument("--out", type=Path)
    for name in ("exclusions", "run-configs", "eval-configs"):
        sub.add_parser(name).add_argument("--check", action="store_true", help="compare the files that exist with what the code gives; write nothing")
    sub.add_parser("differences")
    sub.add_parser("workload")
    g = sub.add_parser("geometry")
    g.add_argument("--checkpoint-root", type=Path, required=True)
    g.add_argument("--development-root", type=Path, help="the checkout that holds the development SFT adapter, to list it beside the five")
    g.add_argument("--out", type=Path)
    f = sub.add_parser("first-round")
    f.add_argument("runs", nargs=2, type=Path, metavar="DIR")
    f.add_argument("--out", type=Path, help="write the comparison to this file (not into a run's folder)")
    args = p.parse_args(argv)
    if args.command == "audit":
        record = audit(args.checkpoint_root)
        emit(record, args.out)
        return 0 if record["every_recorded_hash_matches"] else 1
    if args.command == "exclusions":
        return exclusions(args.check)
    if args.command == "run-configs":
        return write_once(run_configurations(), args.check)
    if args.command == "eval-configs":
        return write_once(eval_configurations(), args.check)
    if args.command == "differences":
        return report_differences()
    if args.command == "workload":
        emit(workload(), None)
        return 0
    if args.command == "geometry":
        emit(geometry(args.checkpoint_root, args.development_root), args.out)
        return 0
    x, y = (r if r.is_absolute() else ROOT / r for r in args.runs)
    if args.out is not None and (args.out if args.out.is_absolute() else ROOT / args.out).resolve().parent in (x.resolve(), y.resolve()):
        raise SystemExit("the comparison is not written into a run's folder")
    record = first_round_check(x, y)
    emit(record, args.out)
    print("round 1 is shared as it must be" if record["identical"] else "ROUND 1 DIFFERS: " + ", ".join(k for k, v in record["checks"].items() if not v))
    return 0 if record["identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
