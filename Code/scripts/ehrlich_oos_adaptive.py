#!/usr/bin/env python
"""Out-of-sample evaluation of adaptive diagonal Gaussian ES: the frozen configurations and the checks.

docs/EHRLICH_OOS_ADAPTIVE.md (state, readings, rules) and docs/LLOME_EHRLICH_OOS_ADAPTIVE_INSTRUCTIONS.md (the instruction, 2026-12-14). One further
method beside those the five registered out-of-sample benchmarks already have (docs/EHRLICH_OOS_ES.md, docs/EHRLICH_OOS_SVD.md): the adaptive diagonal Gaussian
ES of M5 with the matched-center covariance baseline of M6 (ES-Adaptive), one trajectory per benchmark. The runs are made by ``scripts/iterative_es_v5.py`` (a
configuration with a ``benchmark`` block and a ``reward_evaluation`` block), their means are evaluated by ``scripts/panel_evaluation.py`` (checkpoint source
``es_run``; a mean of this arm is a rank-scaling coordinate vector like an isotropic arm's). This script writes nothing of a run and loads no base model.

    python scripts/ehrlich_oos_adaptive.py run-configs [--check]                # the five run configurations and the reduced integration one; each written once
    python scripts/ehrlich_oos_adaptive.py eval-configs [--check]               # the checkpoint-evaluation configuration and that of the integration test
    python scripts/ehrlich_oos_adaptive.py differences                          # every configuration against its development source, key by key
    python scripts/ehrlich_oos_adaptive.py workload                             # generation attempts of the runs and of the checkpoint evaluation
    python scripts/ehrlich_oos_adaptive.py first-round DIR DIR [--out FILE]     # an isotropic ES arm and ES-Adaptive of one benchmark: what of round 1 must be identical

**The configuration.** The development configuration of the matched-center arm of M6 (``configs/es/m6_covariance_arm_c.json``: rank scaling, 192 coordinates,
``N(mu, sigma^2 diag(exp(2 l)))`` with ``l = 0`` at the start, sigma 0.1566, mean update RMS 0.05, covariance learning rate 100, no trace normalization, 32
antithetic directions, 64 training prompts, two decoding replicates at 0.6 under pairwise common random numbers, the committed mean evaluated under each pair's
seed and ``K_i = M_i - J_i0`` in the covariance estimate) with the benchmark put in place exactly as the out-of-sample ES configurations put it in place
(``ehrlich_oos_es.benchmark_blocks``: instance, GA archive, SFT adapter, master seed 0, nothing held back, the stopping fitness 1.0), and with one setting that
was set for these benchmarks (2026-12-14): **fifteen rounds** in place of the development ten (the horizon of every other ES run on these benchmarks), with the two numbers that
follow from it (the nonbinding oracle cap and the scheduled attempts). The label ``C`` is the source's; no other ES run of a benchmark carries it.

Every other scientific block is the source's value: ``differences`` and the tests compare them. No setting is calibrated on an out-of-sample benchmark.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import ehrlich_oos_es as oos  # noqa: E402
from ehrlich_oos import read_json, rel, sha256  # noqa: E402

NAME = "ehrlich-oos-adaptive-v1"
REGISTRY = oos.REGISTRY
INSTRUCTION = "docs/LLOME_EHRLICH_OOS_ADAPTIVE_INSTRUCTIONS.md"
STATE = "docs/EHRLICH_OOS_ADAPTIVE.md"
INSTRUCTED_ON = "2026-12-14"
#: The method: its name in file names, its title in reports, its label (the source's; unique among the ES runs of a benchmark; it enters no seed).
ARM, TITLE, LABEL = "adaptive", "ES-Adaptive", "C"
#: The development configuration the runs are derived from (pinned), and the horizon set in place of its ten rounds.
SOURCE = {"config": "configs/es/m6_covariance_arm_c.json", "sha256": "f0ab79752d43ac3d36fff377c7ebdadea71330a4f83457ca6ed4d4e33942d76b", "label": "C"}
ROUNDS = 15
DEVELOPMENT = {"rounds": 10}
BENCHMARKS = tuple(b for members in oos.STAGES.values() for b in members)  # all five, one trajectory each
EVAL_ROOT = "results/oos/eval-adaptive"
INTEGRATION = {"benchmark": "OOS-01", "source": "configs/es/m6_covariance_integration_c.json",
               "source_sha256": "cba340999631a919aea4b95bb9b9d03cf0616a859e2db9867794b9e6189c71aa", "config": "configs/es/oos_es_adaptive_integration.json",
               "name": "oos-es-adaptive-integration", "out_dirs": ("results/es/oos-es-adaptive-integration", "results/es/oos-es-adaptive-integration-resumed"),
               "eval_root": "results/oos/eval-adaptive-integration"}
#: What a run configuration may differ in from its development source: top-level keys, and the named values inside three blocks.
ALLOWED_DIFFERENCES = ("name", "status", "purpose", "approval", "benchmark", "checkpoint", "instance_id", "initial_archive", "validation_exclusions", "rounds", "seed.master",
                       "stopping", "oracle.budget", "oracle.note", "scheduled_generation_attempts.run", "run_with", "derived_from")
#: The integration configuration keeps the reduced schedule of its source: its horizon and the numbers that follow from it are not replaced.
INTEGRATION_DIFFERENCES = tuple(k for k in ALLOWED_DIFFERENCES if k not in ("rounds", "oracle.budget", "oracle.note", "scheduled_generation_attempts.run"))
NESTED = ("seed", "oracle", "scheduled_generation_attempts")
SCHEDULE = oos.SCHEDULE
#: The settings an isotropic arm must share with ES-Adaptive for their first populations to be the same observations.
POPULATION = ("directions", "replicates", "train_prompts", "greedy", "train_temperature", "sigma")


def number(benchmark: str) -> str:
    return oos.number(benchmark)


def run_name(benchmark: str) -> str:
    return oos.run_name(benchmark, ARM)  # oosNN-es-adaptive-v1


def run_config(benchmark: str) -> Path:
    return oos.run_config(benchmark, ARM)  # configs/es/oosNN_es_adaptive_v1.json


def run_dir(benchmark: str) -> str:
    return oos.run_dir(benchmark, ARM)  # results/es/oosNN-es-adaptive-v1


def registry() -> dict:
    return oos.registry()


# ---------------------------------------------------------------- run configurations


def benchmark_blocks(benchmark: str, b: dict) -> dict:
    """The blocks that put a registered benchmark in place (those of the out-of-sample ES configurations), with what this study's runs do not read."""
    blocks = oos.benchmark_blocks(benchmark, b)
    n = number(benchmark)
    blocks["initial_archive"]["excluded"] = blocks["initial_archive"]["excluded"][:3] + [
        f"every output, label and mean of the other ES runs of this benchmark (results/es/oos{n}-es-{{reference,largestep,greedy,svd}}-v1) and of the other benchmarks, and of "
        "their checkpoint evaluations",
        f"every output, label and mean of the other ES-Adaptive runs of this study and of its checkpoint evaluation ({EVAL_ROOT})",
        "every sequence, label, mean, log-scale and result of the adaptive ES experiments on the development benchmark (results/es/m5-adaptive-*, m6-covariance-*, m6-sigma-*)",
        "the outputs of the run's own matched-center evaluations (phase K): scored on the run's ledger and counted, never staged in the archive, a collection, a seed set or a "
        "panel"]
    return blocks


def per_round(source: dict) -> tuple[int, int]:
    """Generation attempts and the most new oracle evaluations of one round of the source's schedule (every attempt but a refinement one is scored; of the refinement the
    acquisition's candidates)."""
    phases = source["scheduled_generation_attempts"]["per_round"]
    if sum(phases.values()) != source["scheduled_generation_attempts"]["per_round_total"]:
        raise SystemExit("the source's schedule does not add up")
    return sum(phases.values()), sum(v for k, v in phases.items() if k != "refinement") + source["acquisition"]["candidates"]


def run_configuration(benchmark: str) -> dict:
    """The development configuration of the matched-center arm on a registered benchmark, fifteen rounds. Every other scientific block is the source's value."""
    b = registry()["benchmarks"][benchmark]
    source_path = ROOT / SOURCE["config"]
    source = read_json(source_path)
    if source["arm"] != SOURCE["label"] or sha256(source_path) != SOURCE["sha256"] or source.get("reward_evaluation", {}).get("covariance_baseline") != "matched_center":
        raise SystemExit(f"{SOURCE['config']} is not the pinned development configuration of the matched-center arm")
    attempts, evaluations = per_round(source)
    if source["rounds"] != DEVELOPMENT["rounds"] or source["oracle"]["budget"] != source["rounds"] * evaluations or source["scheduled_generation_attempts"]["run"] != source["rounds"] * attempts:
        raise SystemExit("the source's horizon, cap and scheduled attempts are not what this script derives the fifteen-round values from")
    blocks = benchmark_blocks(benchmark, b)
    n = number(benchmark)
    replaced = {
        "name": run_name(benchmark),
        "status": f"{TITLE} (adaptive diagonal Gaussian ES with the matched-center covariance baseline) on benchmark {benchmark} (Ehrlich instance {b['instance']['name']}) of the "
                  f"out-of-sample evaluation of adaptive ES ({STATE}, {INSTRUCTION}). One trajectory of {ROUNDS} rounds; never rewritten once written; the run is not extended, "
                  "repeated or tuned on another run's results.",
        "purpose": "How does the adaptive diagonal Gaussian ES of the development benchmark (instance 50494) stand on an Ehrlich function it was never tuned on, beside isotropic ES "
                   f"with the same population? The configuration {SOURCE['config']} (rank scaling, 192 coordinates for the mean and 192 log-scales; N(mu, sigma^2 diag(exp(2 l))) from "
                   "l = 0; sigma 0.1566; mean update RMS 0.05; covariance learning rate 100; no trace normalization; 32 antithetic directions, 64 training prompts, two decoding "
                   "replicates at 0.6 under pairwise common random numbers; the committed mean evaluated once per direction and decoding replicate under the pair's seed, and the "
                   "covariance estimate from K_i = M_i - J_i0) with the benchmark put in place: its own instance, GA archive and SFT adapter, the registry's master seed 0 (the seed "
                   "of the benchmark's other ES runs: the label enters no seed, so the round-1 panel, the direction bank and the decoding seeds are shared with them, and round 1's "
                   "population and mean step are those of ES-Reference), nothing held back, and the stopping fitness 1.0 of the registered runs. "
                   f"{ROUNDS} rounds (the horizon of the other ES runs on these benchmarks) in place of the development {DEVELOPMENT['rounds']}. Own archive "
                   "and ledger. Compared, within the benchmark, with the isotropic ES configurations and ES-SVD "
                   f"(results/es/oos{n}-es-{{reference,largestep,greedy,svd}}-v1) and with the finished Pythia-160M MargE and frozen-SFT runs "
                   f"(results/marge/oos{n}-diverse-{{marge,frozen}}-v1) at common realized oracle budgets and against generation attempts (the matched center adds 4,096 attempts a "
                   "round); its saved means are evaluated by scripts/panel_evaluation.py on the benchmark's two fixed panels, which the run never reads.",
        "approval": {"approved": True, "date": INSTRUCTED_ON,
                     "note": f"fixed on {INSTRUCTED_ON} ({INSTRUCTION}: 'prepare the adaptive ES arm on the OOS benchmarks with just one run with these parameters', "
                             "with the table of settings this configuration carries; read as one trajectory per benchmark). The experiment is instructed; every pod session needs a "
                             "recorded authorization (configs/gpu/authorizations). Covers this configuration and its output folder only: no extension, replication, further "
                             "variant or tuning on an out-of-sample outcome."},
        **blocks,
        "rounds": ROUNDS,
        "stopping": {"fitness": 1.0,
                     "note": "the stopping rule of the registered runs: the run ends after the round in which the best known fitness reaches the benchmark's maximum, 1.0; that "
                             "round is completed whole and no later round is run"},
        "run_with": [run_dir(x) for x in BENCHMARKS if x != benchmark] + [EVAL_ROOT],
        "derived_from": {"config": SOURCE["config"], "sha256": sha256(source_path), "differences": list(ALLOWED_DIFFERENCES),
                         "note": "every other scientific setting (model family and LoRA shape, rank scaling and its 192 coordinates, the diagonal Gaussian and its zero initial "
                                 "log-scales, sigma, directions, decoding of the population, the mean estimator and its step, the covariance estimator with the matched center and its "
                                 "rate, reward, panel rule, mean evaluation, refinement, acquisition, generation, seed derivation and streams, numerics, the manifest) is the development "
                                 "configuration's, unchanged; the horizon is fifteen rounds in place of ten, and the oracle cap and the scheduled attempts are the same per-round numbers "
                                 "times fifteen; tests/test_ehrlich_oos_adaptive.py compares the two files key by key."},
    }
    out = {}
    for key, value in source.items():  # the source's order; a new block goes where its neighbour in meaning is (as in the other out-of-sample ES configurations)
        if key == "checkpoint":
            out["benchmark"] = replaced["benchmark"]
        out[key] = copy.deepcopy(replaced.get(key, value))
        if key == "seed":
            out["seed"]["master"] = b["seeds"]["optimization_master"]
            out["stopping"] = replaced["stopping"]
    out["oracle"]["budget"] = ROUNDS * evaluations
    out["oracle"]["note"] = (f"not a budget the run is steered by: the most new evaluations the schedule can make, {ROUNDS} x (512 + 8192 + 4096 + 512 + 2000), the third term the "
                             "matched center's attempts, so that no evaluation is refused or truncated (for ES on these benchmarks: 'Remove the oracle "
                             "evaluation cap so ES can use more evaluations if needed'). Own ledger, which starts with the GA labels and nothing else.")
    out["scheduled_generation_attempts"]["run"] = ROUNDS * attempts
    if set(out) - set(source) != {"benchmark", "stopping"}:
        raise SystemExit("a run configuration adds the benchmark and the stopping block to its source and nothing else")
    return out


def integration_configuration() -> dict:
    """The reduced configuration of the integration test: the development integration configuration of the matched-center arm on OOS-01. A functional test."""
    spec = INTEGRATION
    b = registry()["benchmarks"][spec["benchmark"]]
    source_path = ROOT / spec["source"]
    source = read_json(source_path)
    if sha256(source_path) != spec["source_sha256"] or source.get("reward_evaluation", {}).get("covariance_baseline") != "matched_center":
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
        status=f"Integration test of the adaptive diagonal Gaussian ES with the matched-center baseline on a registered benchmark ({spec['benchmark']}; {STATE}). A functional test: "
               "its numbers are not interpreted, its labels, sequences, means and log-scales initialize nothing and enter no other archive.",
        purpose=f"The reduced integration configuration of the matched-center arm of M6 ({spec['source']}) with benchmark {spec['benchmark']} put in place, run uninterrupted and "
                "interrupted and resumed, and compared: does a run of the M6 loop on a registered benchmark load that benchmark's instance, adapter and archive, keep its own "
                "ledger, and resume to the same files? Its saved means are then read by scripts/panel_evaluation.py (checkpoint source es_run).",
        approval={"approved": True, "date": INSTRUCTED_ON, "note": f"part of the work package fixed on {INSTRUCTED_ON} ({INSTRUCTION}); the pod session needs a "
                                                                   "recorded authorization"},
        run_with=list(spec["out_dirs"]) + [spec["eval_root"]],
        derived_from={"config": spec["source"], "sha256": sha256(source_path), "differences": list(INTEGRATION_DIFFERENCES),
                      "note": "the reduced schedule of the development integration test, unchanged; the benchmark is put in place"})
    return out


def run_configurations() -> dict[Path, dict]:
    out = {run_config(b): run_configuration(b) for b in BENCHMARKS}
    out[ROOT / INTEGRATION["config"]] = integration_configuration()
    return out


def differences(config: dict, source: dict) -> list[str]:
    """Where a configuration differs from its source: top-level keys, and for the blocks of ``NESTED`` the keys inside."""
    out = []
    for key in sorted(set(config) | set(source)):
        a, b = config.get(key), source.get(key)
        if a == b:
            continue
        if key in NESTED and isinstance(a, dict) and isinstance(b, dict):
            out += [f"{key}.{k}" for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
        else:
            out.append(key)
    return out


def report_differences() -> int:
    status = 0
    for path in run_configurations():
        if not path.exists():
            print(f"{rel(path)}: not written yet")
            continue
        config = read_json(path)
        source = read_json(ROOT / config["derived_from"]["config"])
        found = differences(config, source)
        pinned = sha256(ROOT / config["derived_from"]["config"]) == config["derived_from"]["sha256"]
        extra = sorted(set(found) - set(config["derived_from"]["differences"]))
        status |= bool(extra) or not pinned
        print(f"{rel(path)} against {config['derived_from']['config']}: differs in {found}" + (f"; NOT ALLOWED: {extra}" if extra else "; only the allowed differences")
              + ("" if pinned else "; THE SOURCE IS NOT THE PINNED FILE"))
    first = run_config(BENCHMARKS[0])
    reference = oos.run_config(BENCHMARKS[0], "reference")
    if first.exists() and reference.exists():
        print(f"ES-Reference against {TITLE} ({BENCHMARKS[0]}), outside descriptive text: {oos.scientific_differences(read_json(reference), read_json(first))}")
    return int(status)


# ---------------------------------------------------------------- evaluation configurations


def eval_configuration() -> dict:
    entries = [e for b in BENCHMARKS for e in oos.checkpoint_entries(b, folder_of=lambda x, arm: run_dir(x), arms=(ARM,))]
    comparisons = []
    for b in BENCHMARKS:
        n = number(b)
        for suffix in ("", "@archive"):
            comparisons += [[f"oos{n}-es-{ARM}-final{suffix}", f"oos{n}-es-{ARM}-round05{suffix}"], [f"oos{n}-es-{ARM}-final{suffix}", f"oos{n}-es-{ARM}-round10{suffix}"]]
    return {
        "name": "oos-adaptive-v1",
        "purpose": f"Out-of-sample evaluation of adaptive diagonal Gaussian ES ({INSTRUCTION}; {STATE}), the five benchmarks: the conditional evaluation of the means {TITLE} "
                   "committed after rounds 5 and 10 (decoding seed 0) and after its last round (decoding seeds 0, 1 and 2) on both fixed panels of each benchmark, with the "
                   "registered protocol, panels and decoding seeds of the MargE, SFT, isotropic ES and ES-SVD checkpoints (temperatures 0.8 and 1.0, 16 samples per prompt, direct "
                   "generation, no refinement), so that a mean is compared with them prompt by prompt on common random numbers. Each mean is built from the benchmark's SFT adapter "
                   "by rank scaling (source es_run) and never saved; the learned log-scales shape the run's populations only and are not part of a checkpoint. No other checkpoint "
                   "is generated again: the stored records of the SFT and MargE checkpoints (results/oos/eval), of the isotropic ES means (results/oos/eval-es) and of the ES-SVD "
                   f"means (results/oos/eval-svd) are read by the analysis and never appended to. Own evaluation ledgers under {EVAL_ROOT}; a measurement, never a selection; no "
                   "output or label of it reaches an optimizer or an archive.",
        "approval": {"approved": True, "date": INSTRUCTED_ON,
                     "note": f"part of the work package fixed on {INSTRUCTED_ON} ({INSTRUCTION}); the generation needs a GPU session with a recorded authorization "
                             "and the finished runs"},
        "registry": REGISTRY, "out_root": EVAL_ROOT, "checkpoints": entries, "comparisons": comparisons,
        "oracle": {"budget_per_instance": 200000,
                   "note": "a hard cap on the distinct sequences of one evaluation ledger (one per instance and panel), over every checkpoint evaluated on it; the most this "
                           "configuration can score on one ledger is 5 x 8,192 = 40,960"},
    }


def integration_eval_configuration() -> dict:
    spec = INTEGRATION
    entries = oos.checkpoint_entries(spec["benchmark"], folder_of=lambda b, arm: spec["out_dirs"][0], arms=("adaptive-integration",), schedule=((1, "round01", [0]), ("final", "final", [0])))
    return {
        "name": "oos-adaptive-integration",
        "purpose": f"Integration test of the checkpoint source es_run of scripts/panel_evaluation.py for a run of the M6 loop ({STATE}): the means the reduced integration run on "
                   f"{spec['benchmark']} committed after its first and its last round, on both panels with decoding seed 0. A functional test: its numbers are not interpreted and "
                   "its labels stay on a ledger of its own folder.",
        "approval": {"approved": True, "date": INSTRUCTED_ON, "note": f"part of the work package fixed on {INSTRUCTED_ON}; the generation needs a GPU session with a "
                                                                      "recorded authorization"},
        "registry": REGISTRY, "out_root": spec["eval_root"], "checkpoints": entries,
        "comparisons": [[entries[1]["id"], entries[0]["id"]], [entries[1]["id"] + "@archive", entries[0]["id"] + "@archive"]],
        "oracle": {"budget_per_instance": 50000, "note": "a hard cap on the distinct sequences of one evaluation ledger of the integration test"},
    }


def eval_configurations() -> dict[Path, dict]:
    return {ROOT / "configs" / "eval" / "oos_adaptive_v1.json": eval_configuration(), ROOT / "configs" / "eval" / "oos_adaptive_integration.json": integration_eval_configuration()}


# ---------------------------------------------------------------- workload


def workload() -> dict:
    """Generation attempts of the study: the runs from their own schedule, the checkpoint evaluation from the registry's protocol and the panels' sizes."""
    reg = registry()
    p = reg["evaluation"]
    runs = [read_json(run_config(b)) for b in BENCHMARKS]
    per_seed = {b: sum(reg["benchmarks"][b][block]["prompts"] for block in ("evaluation_panel", "archive_panel")) * p["samples"] * len(p["temperatures"]) for b in BENCHMARKS}
    seeds = sum(len(s) for _, _, s in SCHEDULE)
    integration = read_json(ROOT / INTEGRATION["config"])
    reference = read_json(oos.run_config(BENCHMARKS[0], "reference"))["scheduled_generation_attempts"]
    out = {"runs": {"trajectories": len(runs), "attempts_per_round": runs[0]["scheduled_generation_attempts"]["per_round"],
                    "attempts_per_trajectory": runs[0]["scheduled_generation_attempts"]["run"], "attempts": sum(r["scheduled_generation_attempts"]["run"] for r in runs),
                    "oracle_cap_per_trajectory": runs[0]["oracle"]["budget"],
                    "attempts_per_trajectory_of_es_reference": reference["run"],
                    "matched_center_attempts_per_trajectory": runs[0]["rounds"] * runs[0]["scheduled_generation_attempts"]["per_round"]["center"]},
           "evaluation": {"checkpoints": len(BENCHMARKS) * len(SCHEDULE), "decoding_seed_evaluations": len(BENCHMARKS) * seeds, "attempts_per_decoding_seed_both_panels": per_seed,
                          "attempts": sum(per_seed[b] * seeds for b in BENCHMARKS)},
           "integration": {"run_attempts": integration["scheduled_generation_attempts"]["run"], "attempts_of_two_runs": 2 * integration["scheduled_generation_attempts"]["run"],
                           "evaluation_attempts": 2 * per_seed[INTEGRATION["benchmark"]]}}
    out["totals"] = {"run_attempts": out["runs"]["attempts"], "evaluation_attempts": out["evaluation"]["attempts"],
                     "integration_attempts": out["integration"]["attempts_of_two_runs"] + out["integration"]["evaluation_attempts"]}
    return out


# ---------------------------------------------------------------- round 1 of ES-Adaptive beside another ES arm of the benchmark


def first_round_check(a: Path, b: Path) -> dict:
    """An ES run of a benchmark (``a``) and its ES-Adaptive run (``b``) under one master seed: what of round 1 must be identical.

    Always: the master seed, the benchmark, the SFT adapter and the GA archive, the ordered round-1 panel, the direction bank and the evaluation of the mean
    before the update. For an isotropic rank-scaling arm with the same population settings (ES-Reference, ES-LargeStep) also the population itself: at zero
    log-scales the adaptive loop draws the isotropic population, so the decoding seeds, the prompt-level rewards, the replicate gradients and the mean
    gradient are the same numbers, and the means after the first step are in the ratio of the two update sizes (equal for ES-Reference). From round 2 on the
    covariance has moved and the two runs are different trajectories. The adaptive run's own first round: zero log-scales before the update, and the matched
    center decoded under the pairs' seeds.
    """
    import numpy as np

    from product_svd_magnitude_checks import BEFORE_THE_UPDATE, first_round

    x, y = first_round(a), first_round(b)
    sx, sy = x["settings"], y["settings"]
    rows = lambda r, phase: [q for q in r["rows"] if q["phase"] == phase]  # noqa: E731
    px, py = json.loads(x["panel"]), json.loads(y["panel"])
    ra, rb = read_json(a / "run.json"), read_json(b / "run.json")
    tx, ty = x["training"], y["training"]
    same_population = sx.get("space", "rank_scaling") == "rank_scaling" and all(sx[k] == sy[k] for k in POPULATION)
    checks = {
        "same_master_seed": sx["master_seed"] == sy["master_seed"],
        "same_benchmark": ra.get("benchmark") == rb.get("benchmark"),
        "same_sft_adapter_and_initial_archive": all(ra[k] == rb[k] for k in ("checkpoint", "initial_archive")),
        "round_one_panel_identical": all(px[k] == py[k] for k in ("sequences", "ids", "fitness", "policy", "seed", "prompts_sha256")),
        "gradient_prompts_are_a_prefix_of_the_shared_panel": all(p["gradient_prompt_ids"] == p["ids"][: len(p["gradient_prompt_ids"])] for p in (px, py)),
        "direction_bank_identical": tx["direction_seeds"] == ty["direction_seeds"],
        "mean_before_rows_identical": rows(x, "A") == rows(y, "A") and len(rows(x, "A")) > 0,
        "mean_before_summary_identical": x["summary"]["mean_before"] == y["summary"]["mean_before"],
        "the_adaptive_run_starts_from_zero_log_scales": not any(y["summary"]["distribution"]["log_scale_before"]),
        "the_matched_center_has_the_seeds_of_the_pairs": ty.get("center_seeds") is not None
        and sorted(np.ravel(ty["center_seeds"]).tolist()) == sorted(np.ravel(ty["population_seeds"]).tolist()),
    }
    compared = {"same_population_settings": same_population, "panel_prompts": len(px["ids"]), "gradient_prompts": [len(px["gradient_prompt_ids"]), len(py["gradient_prompt_ids"])],
                "mean_before_rows": len(rows(x, "A")), "population_rows": [len(rows(x, "B")), len(rows(y, "B"))]}
    if same_population:
        zx, zy = np.asarray(x["summary"]["z"], dtype=np.float64), np.asarray(y["summary"]["z"], dtype=np.float64)
        ratio = sy["update_rms"] / sx["update_rms"]
        exact = ratio > 0 and float(np.log2(ratio)).is_integer()  # a power of two scales the float64 coordinates exactly
        moved = bool(x["summary"]["update"]["applied"]) and bool(y["summary"]["update"]["applied"])
        shared = [k for k in BEFORE_THE_UPDATE if k in tx and k in ty]
        checks.update({
            "population_rows_identical": rows(x, "B") == rows(y, "B") and len(rows(x, "B")) > 0,
            "seeds_rewards_and_gradients_of_the_training_record_identical": all(tx[k] == ty[k] for k in shared) and {"population_seeds", "prompt_plus", "prompt_minus", "gradient"} <= set(shared),
            "mean_gradient_identical": x["summary"]["gradient"]["vector"] == y["summary"]["gradient"]["vector"],
            "population_summary_identical": x["summary"]["population"] == y["summary"]["population"],
            "means_after_the_first_step_are_in_the_ratio_of_the_update_sizes": bool(np.array_equal(zx * ratio, zy)) if exact else bool(np.allclose(zx * ratio, zy, rtol=1e-12, atol=0.0)),
        })
        compared.update(ratio_of_the_update_sizes=ratio, both_first_steps_were_made=moved, training_keys_compared=shared,
                        largest_gap_of_the_scaled_mean=float(np.max(np.abs(zx * ratio - zy))) if zx.size else 0.0)
    else:
        compared["note"] = ("the two runs decode their populations differently or search different spaces: their population rows, rewards and gradient estimates are different "
                            "observations and are not compared")
    return {"what": "round 1 of an ES run of one benchmark and of its ES-Adaptive run, under one master seed",
            "arms": {"first": {"folder": x["folder"], "label": sx["label"], "space": sx.get("space", "rank_scaling"), "update_rms": sx.get("update_rms")},
                     "second": {"folder": y["folder"], "label": sy["label"], "update_rms": sy["update_rms"], "covariance_baseline": sy.get("baseline"),
                                "covariance_learning_rate": sy.get("covariance_learning_rate")}},
            "compared": compared, "checks": checks, "identical": all(checks.values())}


# ---------------------------------------------------------------- command line


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("run-configs", "eval-configs"):
        sub.add_parser(name).add_argument("--check", action="store_true", help="compare the files that exist with what the code gives; write nothing")
    sub.add_parser("differences")
    sub.add_parser("workload")
    f = sub.add_parser("first-round")
    f.add_argument("runs", nargs=2, type=Path, metavar="DIR", help="an ES run of the benchmark, then its ES-Adaptive run")
    f.add_argument("--out", type=Path, help="write the comparison to this file (not into a run's folder)")
    args = p.parse_args(argv)
    if args.command == "run-configs":
        return oos.write_once(run_configurations(), args.check)
    if args.command == "eval-configs":
        return oos.write_once(eval_configurations(), args.check)
    if args.command == "differences":
        return report_differences()
    if args.command == "workload":
        oos.emit(workload(), None)
        return 0
    x, y = (r if r.is_absolute() else ROOT / r for r in args.runs)
    if args.out is not None and (args.out if args.out.is_absolute() else ROOT / args.out).resolve().parent in (x.resolve(), y.resolve()):
        raise SystemExit("the comparison is not written into a run's folder")
    record = first_round_check(x, y)
    oos.emit(record, args.out)
    print("round 1 is shared as it must be" if record["identical"] else "ROUND 1 DIFFERS: " + ", ".join(k for k, v in record["checks"].items() if not v))
    return 0 if record["identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
