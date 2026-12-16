#!/usr/bin/env python
"""Out-of-sample evaluation of multiplicative ProductSVD ES: the stored bases of the benchmarks' SFT adapters, the frozen configurations and the checks.

docs/EHRLICH_OOS_SVD.md (state, readings, rules) and docs/LLOME_EHRLICH_OOS_SVD_INSTRUCTIONS.md (the instruction, 2026-12-13). One further method beside
the five of the out-of-sample ES study (docs/EHRLICH_OOS_ES.md): isotropic ES in the multiplicative SVD space of the SFT adapter's ``B A`` (ES-SVD), on the five
registered out-of-sample benchmarks of ``configs/benchmarks/ehrlich_oos_v1.json``, all five at once. The runs are made by ``scripts/iterative_es_v5.py`` (a
configuration with a ``benchmark`` block and the effective-weight step), their means are evaluated by ``scripts/panel_evaluation.py`` (checkpoint source
``es_run``). This script writes nothing of a run and loads no base model.

    python scripts/ehrlich_oos_svd.py bases --checkpoint-root DIR [--out FILE]    # the spectral basis of each benchmark's SFT adapter: written once, verified afterwards
    python scripts/ehrlich_oos_svd.py run-configs [--check]                       # the five run configurations and the reduced integration one; each written once
    python scripts/ehrlich_oos_svd.py eval-configs [--check]                      # the checkpoint-evaluation configuration and that of the integration test
    python scripts/ehrlich_oos_svd.py differences                                 # every configuration against its development source, key by key
    python scripts/ehrlich_oos_svd.py sizes [--out FILE]                          # the effective-weight sizes of ES-SVD beside those of the isotropic ES arms, per benchmark
    python scripts/ehrlich_oos_svd.py workload                                    # generation attempts of the runs and of the checkpoint evaluation
    python scripts/ehrlich_oos_svd.py first-round DIR DIR [--out FILE]            # ES-SVD and an isotropic ES arm of one benchmark: what of round 1 must be identical

**The configuration.** The development configuration of multiplicative ProductSVD (``configs/es/product_svd_magnitude_arm_a.json``: 32 antithetic directions,
64 training prompts, two decoding replicates at 0.6, fifteen rounds, a step of a fixed effective-weight displacement) with the benchmark put in place exactly
as the out-of-sample ES configurations put it in place (``ehrlich_oos_es.benchmark_blocks``: instance, GA archive, SFT adapter, master seed 0, nothing held
back, the stopping fitness 1.0), and with three things that are this study's:

- the stored spectral basis is that of the benchmark's own SFT adapter (the development basis belongs to the development adapter; the map is the same);
- the perturbation scale and the step are those of the isotropic ES arms in effective weights: ``sigma`` 0.152 and a displacement of
  0.0485 in place of the development 0.15 and 0.05. In multiplicative ProductSVD ``sigma`` is the expected relative RMS change of the pooled effective update,
  and the step rule fixes every step's relative displacement, so the two numbers are the sizes themselves; the same two numbers on every benchmark;
- the arm's label ``S`` (it enters no seed).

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
from ehrlich_oos import read_json, rel, sha256, write_json  # noqa: E402

NAME = "ehrlich-oos-svd-v1"
REGISTRY = oos.REGISTRY
INSTRUCTION = "docs/LLOME_EHRLICH_OOS_SVD_INSTRUCTIONS.md"
STATE = "docs/EHRLICH_OOS_SVD.md"
INSTRUCTED_ON = "2026-12-13"
#: The method: its name in file names, its title in reports, its label (unique among the ES runs of a benchmark; it enters no seed).
ARM, TITLE, LABEL = "svd", "ES-SVD", "S"
SPACE = "product_svd_multiplicative"
#: The development configuration the runs are derived from (pinned).
SOURCE = {"config": "configs/es/product_svd_magnitude_arm_a.json", "sha256": "18ec06ec4f7ce4e2ec2996d20769a9326906c0cf228d5fca6fc514d61af73566", "label": "A"}
#: The sizes of the isotropic ES arms in effective weights (ES-Reference and ES-Greedy: sigma 0.1566 and a coordinate RMS of 0.05 in rank scaling), which were set
#: for ES-SVD on 2026-12-13, and the development values they replace.
SIGMA, DISPLACEMENT = 0.152, 0.0485
DEVELOPMENT = {"sigma": 0.15, "displacement": 0.05}
BENCHMARKS = tuple(b for members in oos.STAGES.values() for b in members)  # all five, in one stage ("all five benchmarks at once")
BASIS_ROOT = "data/es/product-svd-basis-oos-v1"
EVAL_ROOT = "results/oos/eval-svd"
ES_GEOMETRY = "results/oos/es-preparation-v1/geometry.json"
INTEGRATION = {"benchmark": "OOS-01", "source": "configs/es/product_svd_iterative_integration_b.json",
               "source_sha256": "0a2d462267a233d56fb0b3469d91de4a54771e87df4ab6bf9fe907ea7b9aa380", "config": "configs/es/oos_es_svd_integration.json", "name": "oos-es-svd-integration",
               "out_dirs": ("results/es/oos-es-svd-integration", "results/es/oos-es-svd-integration-resumed"), "eval_root": "results/oos/eval-svd-integration"}
#: What a run configuration may differ in from its development source: top-level keys, and the named values inside five blocks.
ALLOWED_DIFFERENCES = ("name", "status", "purpose", "approval", "arm", "benchmark", "checkpoint", "instance_id", "initial_archive", "validation_exclusions", "parameterization.basis",
                       "perturbation.sigma", "perturbation.effective_q", "perturbation.note", "update.displacement", "seed.master", "stopping", "oracle.note", "run_with", "derived_from")
NESTED = ("seed", "oracle", "parameterization", "perturbation", "update")
SCHEDULE = oos.SCHEDULE


def number(benchmark: str) -> str:
    return oos.number(benchmark)


def run_name(benchmark: str) -> str:
    return oos.run_name(benchmark, ARM)  # oosNN-es-svd-v1


def run_config(benchmark: str) -> Path:
    return oos.run_config(benchmark, ARM)  # configs/es/oosNN_es_svd_v1.json


def run_dir(benchmark: str) -> str:
    return oos.run_dir(benchmark, ARM)  # results/es/oosNN-es-svd-v1


def basis_file(benchmark: str) -> str:
    return f"{BASIS_ROOT}/oos{number(benchmark)}.json"


def registry() -> dict:
    return oos.registry()


# ---------------------------------------------------------------- the stored bases


def spectrum_summary(basis) -> dict:
    """What a stored basis says of its adapter, without the base model: ranks, conditioning and the concentration of the singular spectrum per layer."""
    import numpy as np

    cond = lambda key: [layer.conditioning[key] for layer in basis.layers]  # noqa: E731
    s = [np.asarray(layer.singular_values, dtype=np.float64) for layer in basis.layers]
    top = [float(x[0] ** 2 / (x ** 2).sum()) for x in s]
    ratio = [float(x[0] / x[-1]) for x in s]
    return {"dimension": basis.dimension, "layers": len(basis.layers), "ranks": sorted(set(basis.ranks)),
            "largest": {k: max(cond(k)) for k in ("reconstruction_relative_error", "u_orthonormality_error", "v_orthonormality_error", "lora_a_condition_number",
                                                  "lora_b_condition_number")},
            "share_of_the_first_singular_component_by_layer": {"min": min(top), "max": max(top)}, "first_over_last_singular_value_by_layer": {"min": min(ratio), "max": max(ratio)}}


def bases(checkpoint_root: "Path | None" = None) -> dict:
    """The spectral basis of every benchmark's SFT adapter (``SpectralBasis``: the compact SVD of ``B A`` per layer, float64, CPU; no base model).

    A basis that does not exist is computed from the registered adapter under ``checkpoint_root`` and written once. One that exists is never rewritten: it must
    name the registered adapter as its source, and where the adapter is on this machine the basis computed again must be the stored file.
    """
    from llome_es.es.product_svd import ProductSVD, SpectralBasis
    from product_svd_common import adapter_only_model

    reg, rows, ok = registry(), {}, True
    for name in BENCHMARKS:
        sft = reg["benchmarks"][name]["sft_checkpoint"]
        folder = (checkpoint_root or ROOT) / sft["path"]
        path = ROOT / basis_file(name)
        fresh = None
        if (folder / "adapter_model.safetensors").exists():
            if sha256(folder / "adapter_model.safetensors") != sft["weights_sha256"]:
                raise SystemExit(f"{folder} is not the registered SFT adapter of {name}")
            cfg = read_json(folder / "adapter_config.json")
            if cfg.get("peft_type") != "LORA" or cfg.get("use_dora") or cfg.get("use_rslora") or cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
                raise SystemExit("a plain LoRA adapter with one rank and one alpha is required")
            fresh = ProductSVD(adapter_only_model(folder, cfg["lora_alpha"] / cfg["r"]), "additive", source_sha256=sft["weights_sha256"]).basis
        written = False
        if not path.exists():
            if fresh is None:
                raise SystemExit(f"{basis_file(name)} does not exist and the adapter of {name} is not on this machine (--checkpoint-root)")
            fresh.save(path)
            written = True
        stored = SpectralBasis.load(path)
        checks = {"file_is_its_own_text": sha256(path) == stored.sha256(), "source_is_the_registered_adapter": stored.source_sha256 == sft["weights_sha256"],
                  "computed_again_it_is_the_stored_file": None if fresh is None else fresh.sha256() == stored.sha256()}
        ok &= all(v is not False for v in checks.values())
        rows[name] = {"file": basis_file(name), "sha256": sha256(path), "source_sha256": stored.source_sha256, "written_now": written, "checks": checks, **spectrum_summary(stored)}
    return {"study": NAME, "what": "the stored spectral bases of the benchmarks' SFT adapters (the compact SVD of the effective LoRA update B A per layer, computed once in float64 on "
                                   "the CPU); a stored basis is never rewritten, and the runner verifies it against the adapter in the model before it is used",
            "checkpoint_root": Path(checkpoint_root).as_posix() if checkpoint_root else None, "benchmarks": rows, "every_check_passes": bool(ok)}


# ---------------------------------------------------------------- run configurations


def basis_block(benchmark: str) -> dict:
    path = ROOT / basis_file(benchmark)
    if not path.exists():
        raise SystemExit(f"{basis_file(benchmark)} does not exist; write it first (python scripts/ehrlich_oos_svd.py bases --checkpoint-root DIR)")
    return {"file": basis_file(benchmark), "sha256": sha256(path),
            "note": f"the stored basis of the SFT adapter of benchmark {benchmark} (the compact SVD of its B A per layer, computed once in float64; "
                    f"scripts/ehrlich_oos_svd.py bases); verified against the adapter in the model before it is used"}


def benchmark_blocks(benchmark: str, b: dict) -> dict:
    """The blocks that put a registered benchmark in place: those of the out-of-sample ES configurations, with this study's entries in the list of what a run never reads."""
    blocks = copy.deepcopy(oos.benchmark_blocks(benchmark, b))
    n = number(benchmark)
    blocks["initial_archive"]["excluded"] = blocks["initial_archive"]["excluded"][:3] + [
        f"every output, label and mean of the isotropic ES runs of this benchmark (results/es/oos{n}-es-{{reference,largestep,greedy}}-v1) and of the other benchmarks, and of "
        "their checkpoint evaluation",
        f"every output, label and mean of the other ES-SVD runs of this study and of its checkpoint evaluation ({EVAL_ROOT})",
        "every sequence, label, mean and result of the ProductSVD experiments on the development benchmark (results/es/product-svd-*)"]
    return blocks


def apply_method(out: dict, benchmark: str) -> dict:
    """This study's three settings on a configuration that already carries the benchmark: the benchmark's basis, the sizes of the isotropic ES arms, the label."""
    out["arm"] = LABEL
    out["parameterization"]["basis"] = basis_block(benchmark)
    out["perturbation"].update(
        sigma=SIGMA, effective_q=SIGMA,
        note="fresh directions every round from the shared bank (substream direction), never rescaled, never orthogonalized. The two signs of a direction share the decoding seed of "
             "their replicate and block (substream v5_population; neither the sign nor the arm is in its derivation) and no other evaluation has that seed. sigma is fixed for the "
             "whole run: in multiplicative ProductSVD z ~ N(0, sigma^2 I) changes the pooled effective update by a relative root-mean-square q = sigma. It is 0.152, the "
             "effective-weight size of the perturbation of the isotropic ES arms on these adapters (sigma 0.1566 in rank scaling: 0.1512 to 0.1523 by benchmark, "
             f"{ES_GEOMETRY}), in place of the development 0.15; the same value on every benchmark. The direction vectors are those of the benchmark's "
             "isotropic ES arms (one master seed); each arm scales them by its sigma in its own space.")
    out["update"]["displacement"] = DISPLACEMENT
    return out


def run_configuration(benchmark: str) -> dict:
    """The development configuration of multiplicative ProductSVD on a registered benchmark. Every scientific block but the three named settings is the source's value."""
    b = registry()["benchmarks"][benchmark]
    source_path = ROOT / SOURCE["config"]
    source = read_json(source_path)
    if source["arm"] != SOURCE["label"] or sha256(source_path) != SOURCE["sha256"] or source["parameterization"]["name"] != SPACE:
        raise SystemExit(f"{SOURCE['config']} is not the pinned development configuration of multiplicative ProductSVD")
    blocks = benchmark_blocks(benchmark, b)
    n = number(benchmark)
    replaced = {
        "name": run_name(benchmark),
        "status": f"{TITLE} (isotropic ES in the multiplicative SVD space of the SFT adapter's B A) on benchmark {benchmark} (Ehrlich instance {b['instance']['name']}) of the "
                  f"out-of-sample evaluation of multiplicative ProductSVD ES ({STATE}, {INSTRUCTION}). One trajectory; never rewritten once written; the run is not extended, "
                  "repeated or tuned on another run's results.",
        "purpose": "Does isotropic ES in the multiplicative SVD space, established on the development benchmark (instance 50494), generalize to an Ehrlich function it was never "
                   f"tuned on, and how does it stand beside isotropic ES in rank scaling there? The configuration {SOURCE['config']} (32 antithetic directions, 64 training prompts, "
                   "two decoding replicates at 0.6 under pairwise common random numbers, a step of a fixed relative effective-weight displacement, fifteen rounds) with the "
                   "benchmark put in place: its own instance, GA archive and SFT adapter, the stored spectral basis of that adapter, the registry's master seed 0 (the seed of the "
                   "benchmark's isotropic ES arms: the label enters no seed, so the round-1 panel, the direction bank and the decoding seeds of the mean are shared with them), "
                   f"nothing held back, and the stopping fitness 1.0 of the registered runs. The perturbation scale ({SIGMA:g}) and the step ({DISPLACEMENT:g}) are the "
                   f"effective-weight sizes of ES-Reference on these adapters, in place of the development {DEVELOPMENT['sigma']:g} and {DEVELOPMENT['displacement']:g}: "
                   f"a setting fixed from the adapters' geometry before any ES-SVD run existed, not from an out-of-sample outcome. Own archive and ledger. Compared, "
                   f"within the benchmark, with the isotropic ES configurations (results/es/oos{n}-es-{{reference,largestep,greedy}}-v1) and with the finished Pythia-160M MargE and "
                   f"frozen-SFT runs (results/marge/oos{n}-diverse-{{marge,frozen}}-v1) at common realized oracle budgets and against generation attempts; its saved means are "
                   "evaluated by scripts/panel_evaluation.py on the benchmark's two fixed panels, which the run never reads.",
        "approval": {"approved": True, "date": INSTRUCTED_ON,
                     "note": f"fixed on {INSTRUCTED_ON} ({INSTRUCTION}: the multiplicative SVD configuration on the five registered out-of-sample benchmarks, 'all five "
                             "benchmarks at once', with the perturbation and the step matched to the isotropic ES arms in effective weights). The experiment is instructed; every pod "
                             "session needs a recorded authorization (configs/gpu/authorizations). Covers this configuration and its output folder only: no extension, "
                             "replication, further variant or tuning on an out-of-sample outcome."},
        **blocks,
        "stopping": {"fitness": 1.0,
                     "note": "the stopping rule of the registered runs: the run ends after the round in which the best known fitness reaches the benchmark's maximum, 1.0; that "
                             "round is completed whole and no later round is run"},
        "run_with": [run_dir(x) for x in BENCHMARKS if x != benchmark] + [EVAL_ROOT],
        "derived_from": {"config": SOURCE["config"], "sha256": sha256(source_path), "differences": list(ALLOWED_DIFFERENCES),
                         "note": "every other scientific setting (model family and LoRA shape, the multiplicative map and its 192 signed coordinates, directions, decoding of the "
                                 "population, the estimator, the step rule and its measure, reward, panel rule, mean evaluation, refinement, acquisition, generation, seed derivation and "
                                 "streams, numerics, the oracle cap, the spectral bands, the manifest) is the development configuration's, unchanged; tests/test_ehrlich_oos_svd.py "
                                 "compares the two files key by key."},
    }
    out = {}
    for key, value in source.items():  # the source's order; a new block goes where its neighbour in meaning is (as in the out-of-sample ES configurations)
        if key == "checkpoint":
            out["benchmark"] = replaced["benchmark"]
        out[key] = copy.deepcopy(replaced.get(key, value))
        if key == "seed":
            out["seed"]["master"] = b["seeds"]["optimization_master"]
            out["stopping"] = replaced["stopping"]
    apply_method(out, benchmark)
    out["oracle"]["note"] = ("not a budget the run is steered by: the most new evaluations the schedule can make, 15 x (512 + 8192 + 512 + 2000), the nonbinding cap of the "
                             "benchmark's isotropic ES runs ('Remove the oracle evaluation cap so ES can use more evaluations if needed'), so that no evaluation is "
                             "refused or truncated. Own ledger, which starts with the GA labels and nothing else.")
    if set(out) - set(source) != {"benchmark", "stopping"}:
        raise SystemExit("a run configuration adds the benchmark and the stopping block to its source and nothing else")
    return out


def integration_configuration() -> dict:
    """The reduced configuration of the integration test: the development integration configuration of the multiplicative arm on OOS-01, with this study's settings. A functional test."""
    spec = INTEGRATION
    b = registry()["benchmarks"][spec["benchmark"]]
    source_path = ROOT / spec["source"]
    source = read_json(source_path)
    if sha256(source_path) != spec["source_sha256"] or source["parameterization"]["name"] != SPACE:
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
    apply_method(out, spec["benchmark"])
    out.update(
        name=spec["name"],
        status=f"Integration test of the multiplicative ProductSVD space on a registered benchmark ({spec['benchmark']}; {STATE}). A functional test: its numbers are not "
               "interpreted, its labels, sequences and means initialize nothing and enter no other archive.",
        purpose=f"The reduced integration configuration of the multiplicative arm of the iterative ProductSVD experiment ({spec['source']}) with benchmark {spec['benchmark']}, its "
                "adapter's stored basis and this study's sizes put in place, run uninterrupted and interrupted and resumed, and compared: does a ProductSVD run on a registered "
                "benchmark load that benchmark's instance, adapter, basis and archive, keep its own ledger, and resume to the same files? Its saved means are then read by "
                "scripts/panel_evaluation.py (checkpoint source es_run, put in place by the run's own space).",
        approval={"approved": True, "date": INSTRUCTED_ON, "note": f"part of the work package fixed on {INSTRUCTED_ON} ({INSTRUCTION}); the pod session needs a "
                                                                   "recorded authorization"},
        run_with=list(spec["out_dirs"]) + [spec["eval_root"]],
        derived_from={"config": spec["source"], "sha256": sha256(source_path), "differences": list(ALLOWED_DIFFERENCES),
                      "note": "the reduced schedule of the development integration test, unchanged; the benchmark, its basis, this study's sizes and label are put in place"})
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
        extra = sorted(set(found) - set(ALLOWED_DIFFERENCES))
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
        "name": "oos-svd-v1",
        "purpose": f"Out-of-sample evaluation of multiplicative ProductSVD ES ({INSTRUCTION}; {STATE}), the five benchmarks: the conditional evaluation of the means {TITLE} committed "
                   "after rounds 5 and 10 (decoding seed 0) and after its last round (decoding seeds 0, 1 and 2) on both fixed panels of each benchmark, with the registered protocol, "
                   "panels and decoding seeds of the MargE, SFT and isotropic ES checkpoints (temperatures 0.8 and 1.0, 16 samples per prompt, direct generation, no refinement), so "
                   "that a mean is compared with them prompt by prompt on common random numbers. Each mean is built from the benchmark's SFT adapter by the run's own search space "
                   "(multiplicative ProductSVD on the adapter's stored basis; source es_run) and never saved. No other checkpoint is generated again: the stored records of the SFT "
                   "and MargE checkpoints (results/oos/eval) and of the isotropic ES means (results/oos/eval-es) are read by the analysis and never appended to. Own evaluation "
                   f"ledgers under {EVAL_ROOT}; a measurement, never a selection; no output or label of it reaches an optimizer or an archive.",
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
    entries = oos.checkpoint_entries(spec["benchmark"], folder_of=lambda b, arm: spec["out_dirs"][0], arms=("svd-integration",), schedule=((1, "round01", [0]), ("final", "final", [0])))
    return {
        "name": "oos-svd-integration",
        "purpose": f"Integration test of the checkpoint source es_run of scripts/panel_evaluation.py for a ProductSVD run ({STATE}): the means the reduced integration run on "
                   f"{spec['benchmark']} committed after its first and its last round, put in place by multiplicative ProductSVD on the adapter's stored basis, on both panels with "
                   "decoding seed 0. A functional test: its numbers are not interpreted and its labels stay on a ledger of its own folder.",
        "approval": {"approved": True, "date": INSTRUCTED_ON, "note": f"part of the work package fixed on {INSTRUCTED_ON}; the generation needs a GPU session with a "
                                                                      "recorded authorization"},
        "registry": REGISTRY, "out_root": spec["eval_root"], "checkpoints": entries,
        "comparisons": [[entries[1]["id"], entries[0]["id"]], [entries[1]["id"] + "@archive", entries[0]["id"] + "@archive"]],
        "oracle": {"budget_per_instance": 50000, "note": "a hard cap on the distinct sequences of one evaluation ledger of the integration test"},
    }


def eval_configurations() -> dict[Path, dict]:
    return {ROOT / "configs" / "eval" / "oos_svd_v1.json": eval_configuration(), ROOT / "configs" / "eval" / "oos_svd_integration.json": integration_eval_configuration()}


# ---------------------------------------------------------------- workload and sizes


def workload() -> dict:
    """Generation attempts of the study: the runs from their own schedule, the checkpoint evaluation from the registry's protocol and the panels' sizes."""
    reg = registry()
    p = reg["evaluation"]
    runs = [read_json(run_config(b)) for b in BENCHMARKS]
    per_seed = {b: sum(reg["benchmarks"][b][block]["prompts"] for block in ("evaluation_panel", "archive_panel")) * p["samples"] * len(p["temperatures"]) for b in BENCHMARKS}
    seeds = sum(len(s) for _, _, s in SCHEDULE)
    integration = read_json(ROOT / INTEGRATION["config"])
    out = {"runs": {"trajectories": len(runs), "attempts_per_trajectory": runs[0]["scheduled_generation_attempts"]["run"],
                    "attempts": sum(r["scheduled_generation_attempts"]["run"] for r in runs), "oracle_cap_per_trajectory": runs[0]["oracle"]["budget"]},
           "evaluation": {"checkpoints": len(BENCHMARKS) * len(SCHEDULE), "decoding_seed_evaluations": len(BENCHMARKS) * seeds, "attempts_per_decoding_seed_both_panels": per_seed,
                          "attempts": sum(per_seed[b] * seeds for b in BENCHMARKS)},
           "integration": {"run_attempts": integration["scheduled_generation_attempts"]["run"], "attempts_of_two_runs": 2 * integration["scheduled_generation_attempts"]["run"],
                           "evaluation_attempts": 2 * per_seed[INTEGRATION["benchmark"]]}}
    out["totals"] = {"run_attempts": out["runs"]["attempts"], "evaluation_attempts": out["evaluation"]["attempts"],
                     "integration_attempts": out["integration"]["attempts_of_two_runs"] + out["integration"]["evaluation_attempts"]}
    return out


def sizes() -> dict:
    """The effective-weight sizes of ES-SVD beside those the out-of-sample ES study recorded for its arms on each benchmark's adapter (``ES_GEOMETRY``, read and never written)."""
    recorded = read_json(ROOT / ES_GEOMETRY)["adapters"]
    rows = {}
    for b in BENCHMARKS:
        g = recorded[b]
        perturbation = g["relative_change_of_the_perturbation"]["expected_rms"]
        steps = {arm: v["expected_rms"] for arm, v in g["relative_change_of_an_isotropic_step"].items()}
        rows[b] = {"isotropic_es": {"perturbation_expected_rms": perturbation, "step_expected_rms": steps},
                   "es_svd": {"perturbation_expected_rms": SIGMA, "step": DISPLACEMENT},
                   "es_svd_over_es_reference": {"perturbation": SIGMA / perturbation, "step": DISPLACEMENT / steps["reference"]}}
    return {"study": NAME, "what": "relative change of the pooled effective LoRA update B A against the benchmark's SFT adapter. Isotropic ES (rank scaling, sigma 0.1566, coordinate RMS "
                                   "0.05 or 0.10): expected root-mean-square values over isotropic directions, from the adapter's geometry; a normalized gradient step has the coordinate "
                                   "RMS exactly and the effective size of its own direction, which the analysis computes from the runs. ES-SVD (multiplicative ProductSVD): sigma is the "
                                   "expected relative RMS change, and the step rule gives every step the displacement exactly.",
            "set_by": f"set on {INSTRUCTED_ON}: the perturbation 0.152 and the step 0.0485 of the isotropic ES arms in effective weights, one value for all five benchmarks",
            "development_values_replaced": DEVELOPMENT, "source": ES_GEOMETRY, "source_sha256": sha256(ROOT / ES_GEOMETRY), "benchmarks": rows}


# ---------------------------------------------------------------- round 1 of ES-SVD beside an isotropic ES arm


def first_round_check(a: Path, b: Path) -> dict:
    """Two ES runs of one benchmark under one master seed that search different spaces (an isotropic ES arm in rank scaling and ES-SVD): what of round 1 must be identical.

    The master seed, the benchmark, the SFT adapter and the GA archive, the ordered round-1 panel, the direction bank, and the evaluation of the mean before the
    update (both means are the SFT adapter, on the same panel under the same decoding seeds). The populations are different models and are not compared.
    """
    from product_svd_magnitude_checks import first_round

    x, y = first_round(a), first_round(b)
    sx, sy = x["settings"], y["settings"]
    rows = lambda r, phase: [q for q in r["rows"] if q["phase"] == phase]  # noqa: E731
    px, py = json.loads(x["panel"]), json.loads(y["panel"])
    ra, rb = read_json(a / "run.json"), read_json(b / "run.json")
    checks = {
        "same_master_seed": sx["master_seed"] == sy["master_seed"],
        "same_benchmark": ra.get("benchmark") == rb.get("benchmark"),
        "same_sft_adapter_and_initial_archive": all(ra[k] == rb[k] for k in ("checkpoint", "initial_archive")),
        "round_one_panel_identical": all(px[k] == py[k] for k in ("sequences", "ids", "fitness", "policy", "seed", "prompts_sha256")),
        "gradient_prompts_are_a_prefix_of_the_shared_panel": all(p["gradient_prompt_ids"] == p["ids"][: len(p["gradient_prompt_ids"])] for p in (px, py)),
        "direction_bank_identical": x["training"]["direction_seeds"] == y["training"]["direction_seeds"],
        "mean_before_rows_identical": rows(x, "A") == rows(y, "A") and len(rows(x, "A")) > 0,
        "mean_before_summary_identical": x["summary"]["mean_before"] == y["summary"]["mean_before"],
    }
    describe = lambda s: {"label": s["label"], "space": s.get("space", "rank_scaling"), "sigma": s["sigma"],  # noqa: E731
                          "step": s.get("update_displacement", s.get("update_rms")), "step_is": "effective-weight displacement" if "update_displacement" in s else "coordinate RMS"}
    return {"what": "round 1 of two ES runs of one benchmark under one master seed, in different search spaces",
            "arms": {"first": {"folder": x["folder"], **describe(sx)}, "second": {"folder": y["folder"], **describe(sy)}},
            "compared": {"panel_prompts": len(px["ids"]), "gradient_prompts": [len(px["gradient_prompt_ids"]), len(py["gradient_prompt_ids"])], "mean_before_rows": len(rows(x, "A")),
                         "population_rows": [len(rows(x, "B")), len(rows(y, "B"))],
                         "note": "the populations are perturbed models of different search spaces: their rows, rewards and gradient estimates are different observations and are not "
                                 "compared"},
            "checks": checks, "identical": all(checks.values())}


# ---------------------------------------------------------------- command line


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("bases")
    a.add_argument("--checkpoint-root", type=Path, help="the repository checkout that holds checkpoints/sft (the adapters are not in git)")
    a.add_argument("--out", type=Path)
    for name in ("run-configs", "eval-configs"):
        sub.add_parser(name).add_argument("--check", action="store_true", help="compare the files that exist with what the code gives; write nothing")
    sub.add_parser("differences")
    sub.add_parser("workload")
    sub.add_parser("sizes").add_argument("--out", type=Path)
    f = sub.add_parser("first-round")
    f.add_argument("runs", nargs=2, type=Path, metavar="DIR")
    f.add_argument("--out", type=Path, help="write the comparison to this file (not into a run's folder)")
    args = p.parse_args(argv)
    if args.command == "bases":
        record = bases(args.checkpoint_root)
        oos.emit(record, args.out)
        return 0 if record["every_check_passes"] else 1
    if args.command == "run-configs":
        return oos.write_once(run_configurations(), args.check)
    if args.command == "eval-configs":
        return oos.write_once(eval_configurations(), args.check)
    if args.command == "differences":
        return report_differences()
    if args.command == "workload":
        oos.emit(workload(), None)
        return 0
    if args.command == "sizes":
        oos.emit(sizes(), args.out)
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
