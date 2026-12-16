#!/usr/bin/env python
"""Experiment 3B: crossed model-prompt generation at the plateau. Two adapters, two seed panels, nested generation budgets.

Part C of the second bottleneck instruction (docs/BOTTLENECK.md). The frozen
SFT adapter and the MargE adapter trained at the end of round 10 each generate
from both fixed seed panels (``plateau_seed_panels.py``: the 64 seeds each arm
would have started round 11 from), with the search of the primary runs.

* An *arm* is one run of ``search.refine`` from a panel: ``greedy`` (the
  deterministic trajectory, 256 attempts) or ``blockNN`` (the two temperatures,
  8,192 attempts, its own decoding seeds). Block ``k`` uses the same decoding
  seeds in every model-prompt combination (matched).
* A *pool* is the greedy arm with some blocks: one block is the primary runs'
  round (8,448 attempts), four are 33,024, fifteen are 123,136. The pools of a
  replication are nested, as in ``refinement_study.py`` (Phase E).

Stages, each its own command:

``check``     verify the configuration against the files it names. No model, no oracle.
``generate``  run the arms that are not generated yet (GPU). Every attempt is
              stored with its parent and its untempered length-normalized
              likelihood. No oracle object exists in this stage. A finished arm
              is never generated again.
``score``     every distinct parseable candidate of every arm, through one
              ``TrackedOracle`` on this diagnostic's own ledger (CPU). Once.
``summary``   per pool: best fitness, sequences above the incumbent,
              feasibility, Hamming distances, likelihood, and what 2,000
              selected candidates would have held (CPU).

    python scripts/crossed_generation.py --config configs/diagnostics/NAME.json check
    python scripts/crossed_generation.py --config configs/diagnostics/NAME.json --out-dir results/marge/FOLDER generate
    python scripts/crossed_generation.py --config configs/diagnostics/NAME.json --out-dir results/marge/FOLDER score
    python scripts/crossed_generation.py --config configs/diagnostics/NAME.json --out-dir results/marge/FOLDER summary [--report-only]

**Offline.** The labels are on this diagnostic's ledger; they enter no
optimization archive and choose no seed, prompt or training example. No motif
information is read here. This is not an iterative run: no adapter is trained.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from plateau_seed_panels import load_panels  # noqa: E402
from score_unselected_pools import level, read_json, read_jsonl, recorded, sha256  # noqa: E402

STAGES = ("check", "generate", "score", "summary")
GENERATION, OCCURRENCES, TRAJECTORIES = "generation.json", "occurrences.jsonl", "trajectories.json"
LEDGER, LABELS, SCORING, SUMMARY, REPORT = "crossed_ledger.jsonl", "labels.jsonl", "scoring.json", "summary.json", "report.md"
CONFIG_KEYS = {"name", "purpose", "approval", "instance_id", "panels", "arms", "incumbent_fitness", "base", "models", "combinations", "search", "decoding", "budgets", "acquisition",
               "likelihood_quantiles", "numerics", "manifest", "oracle"}
OPTIONAL_KEYS = {"seed_fitness"}  # "at_the_incumbent" (the default) or "at_most_the_incumbent" (Experiment 3C: panels with seeds of lower fitness)
SEARCH_KEYS = ("seeds", "depth", "samples", "temperatures", "greedy", "continuation", "max_new_tokens", "batch_prompts", "score_batch")
POLICIES = ("uniform", "upper_backfill", "mixed")
HAMMING_BINS = ((0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 8), (9, 32))
ARM_TITLES = {"marge": "MargE", "frozen": "Frozen SFT"}
ALL = "all"  # the pool of every arm generated for a combination


# ---------------------------------------------------------------- configuration


def load_config(path: Path) -> dict:
    config = read_json(path)
    if not CONFIG_KEYS <= set(config) <= CONFIG_KEYS | OPTIONAL_KEYS:
        raise SystemExit(f"the configuration must have the fields {sorted(CONFIG_KEYS)} and may have {sorted(OPTIONAL_KEYS)}")
    if config.get("seed_fitness", "at_the_incumbent") not in ("at_the_incumbent", "at_most_the_incumbent"):
        raise SystemExit("seed_fitness is 'at_the_incumbent' or 'at_most_the_incumbent'")
    return config


def arm_of(config: dict, combination: str) -> str:
    """The primary run a combination's seeds come from: the panel's name unless the combination names it (``arm``)."""
    c = config["combinations"][combination]
    return c.get("arm", c["panel"])


def block_name(k: int) -> str:
    return f"block{k:02d}"


def arms_of(config: dict, combination: str) -> list[str]:
    return ["greedy"] + [block_name(k) for k in range(1, config["combinations"][combination]["blocks"] + 1)]


def attempts_of(config: dict, arm: str) -> int:
    s = config["search"]
    return s["seeds"] * s["depth"] * (1 if arm == "greedy" else s["samples"] * len(s["temperatures"]))


def decoding_base(config: dict, arm: str) -> int:
    d = config["decoding"]
    return d["greedy_base"] if arm == "greedy" else d["block_base"] + d["block_step"] * (int(arm[5:]) - 1)


def arm_settings(config: dict, arm: str):
    """The refinement settings of an arm and its decoding seeds: ``base + 100 * slot + depth``, slot 0 for greedy and 1 + i for the i-th temperature."""
    from llome_es.search import DecodingMode, RefinementSettings

    s = config["search"]
    if arm == "greedy":
        modes, slots = (DecodingMode("greedy", None, 1),), (0,)
    else:
        modes, slots = tuple(DecodingMode(f"T{t:g}", float(t), s["samples"]) for t in s["temperatures"]), tuple(1 + i for i in range(len(s["temperatures"])))
    base = decoding_base(config, arm)
    return RefinementSettings(depth=s["depth"], modes=modes, continuation=s["continuation"], keep_text="unparsed"), (lambda mode_index, depth: base + 100 * slots[mode_index] + depth)


def pools_of(config: dict, combination: str) -> list[dict]:
    """The pools of a combination: every budget's replications, then the pool of everything generated for it."""
    out = []
    for budget, spec in config["budgets"].items():
        if "combinations" in spec and combination not in spec["combinations"]:
            continue
        for r, blocks in enumerate(spec["blocks"]):
            out.append({"budget": budget, "replication": r + 1, "arms": ["greedy"] + [block_name(k) for k in blocks]})
    arms = arms_of(config, combination)
    if not any(p["arms"] == arms for p in out):
        out.append({"budget": ALL, "replication": 1, "arms": arms})
    return out


def verify(config: dict) -> dict:
    """Check the configuration against the artifacts it names; raises ``SystemExit`` on a mismatch. No model, no oracle call."""
    from llome_es.oracle import load_f2
    from llome_es.search import CONTINUATIONS

    if load_f2().instance_id != config["instance_id"]:
        raise SystemExit("the configuration names another Ehrlich instance than the benchmark")
    panels = load_panels(config["panels"]["folder"], config["panels"]["sha256"])
    below = config.get("seed_fitness", "at_the_incumbent") == "at_most_the_incumbent"
    if any(len(p["seeds"]) != config["search"]["seeds"] or max(p["fitness"]) != config["incumbent_fitness"] or (not below and min(p["fitness"]) != config["incumbent_fitness"])
           for p in panels.values()):
        raise SystemExit("a panel is not the configured number of seeds at the incumbent's fitness (or at most at it, where the configuration allows that)")
    s = config["search"]
    if s["continuation"] not in CONTINUATIONS or not s["greedy"]:
        raise SystemExit("the search is the primary runs': greedy and the stochastic modes, a known continuation rule")
    runs = {}
    for name, spec in config["arms"].items():
        record = read_json(ROOT / spec["run"] / "run.json")
        if record.get("finished") is not True or record.get("config_name") != spec["config_name"]:
            raise SystemExit(f"{spec['run']} is not the finished run of configuration {spec['config_name']}")
        if any(record["settings"][k] != s[k] for k in SEARCH_KEYS):
            raise SystemExit(f"the search settings are not those of {spec['run']}")
        primary = record["config"]
        if primary.get("numerics", {}).get("deterministic_algorithms") != config["numerics"]["deterministic_algorithms"] or \
                primary.get("numerics", {}).get("disable_tf32") != config["numerics"]["disable_tf32"] or primary.get("manifest") != config["manifest"]:
            raise SystemExit(f"the numerical settings or the manifest are not those of {spec['run']}")
        if primary["checkpoint"]["run"] != config["base"]["sft_run"] or primary["checkpoint"]["sha256"] != config["base"]["file_sha256"]:
            raise SystemExit(f"the base adapter is not the SFT checkpoint of {spec['run']}")
        if record["initial_adapter"] != config["base"]["adapter_digest"]:
            raise SystemExit("the digest pinned for the SFT adapter is not the one the runs started from")
        runs[name] = record
    files = {}
    for name, model in config["models"].items():
        folder = model_folder(config, name)
        present = (folder / "adapter_model.safetensors").exists()
        if present and sha256(folder / "adapter_model.safetensors") != model["file_sha256"]:
            raise SystemExit(f"the adapter file of model {name} is not the one the configuration pins")
        files[name] = present
        if "trained_by" in model:
            last = runs[model["trained_by"]]["rounds"][-1]
            if last["round"] != model["after_round"] or last["adapter"]["after"] != model["adapter_digest"] or not model["folder"].endswith(last["adapter"]["saved_to"]):
                raise SystemExit(f"model {name} is not the adapter the {model['trained_by']} run saved after its last round")
        elif model["adapter_digest"] != config["base"]["adapter_digest"] or model["file_sha256"] != config["base"]["file_sha256"]:
            raise SystemExit(f"model {name} is not the base SFT adapter")
    for name, c in config["combinations"].items():
        if c["model"] not in config["models"] or c["panel"] not in panels or not 1 <= c["blocks"] <= config["decoding"]["blocks"]:
            raise SystemExit(f"combination {name}: unknown model or panel, or more blocks than the decoding schedule has")
        if arm_of(config, name) not in config["arms"] or panels[c["panel"]]["run"] != config["arms"][arm_of(config, name)]["run"]:
            raise SystemExit(f"combination {name}: its panel was not built from the run of the arm it names")
    for budget, spec in config["budgets"].items():
        for name in spec.get("combinations", config["combinations"]):
            for blocks in spec["blocks"]:
                if sum(attempts_of(config, a) for a in ["greedy"] + [block_name(k) for k in blocks]) != int(budget):
                    raise SystemExit(f"budget {budget}: its blocks do not give that many attempts")
                if len(set(blocks)) != len(blocks) or max(blocks) > config["combinations"][name]["blocks"]:
                    raise SystemExit(f"budget {budget}: combination {name} has no such block")
    total = sum(attempts_of(config, a) for name in config["combinations"] for a in arms_of(config, name))
    if config["oracle"]["budget"] != total:
        raise SystemExit(f"the oracle cap must be the number of generation attempts, {total}: no more distinct candidates can exist")
    return {"name": config["name"], "approved": config["approval"]["approved"], "instance_id": config["instance_id"],
            "panels": {name: p["sha256"] for name, p in panels.items()}, "adapter_files_present": files,
            "combinations": {name: {"model": c["model"], "panel": c["panel"], "arms": len(arms_of(config, name)), "attempts": sum(attempts_of(config, a) for a in arms_of(config, name)),
                                    "pools": [f"{p['budget']}/{p['replication']}" for p in pools_of(config, name)]} for name, c in config["combinations"].items()},
            "generation_attempts": total, "oracle_cap": config["oracle"]["budget"], "needs_a_gpu": "the generate stage only", "confirmatory_prompts_read": False}


def model_folder(config: dict, name: str) -> Path:
    model = config["models"][name]
    return (ROOT / model["folder"]).resolve() if "folder" in model else (ROOT / "checkpoints" / "sft" / config["base"]["sft_run"] / config["base"]["weights"]).resolve()


def code_state() -> dict:
    """The commit and whether a tracked file differs from it. Untracked files (this study's own outputs among them) are not code."""
    import subprocess

    def git(*args: str) -> "str | None":
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True, timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    status = git("status", "--porcelain", "--untracked-files=no")
    return {"commit": git("rev-parse", "HEAD"), "tracked_files_modified": bool(status) if status is not None else None}


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


# ---------------------------------------------------------------- generation


def build_handle(config: dict, name: str, device):
    """The base model with the SFT adapter, and for a trained model its saved adapter loaded on top, as a resumed run loads it. Digests are verified."""
    from llome_es.marge.runner import LoraModel
    from llome_es.sft.training import file_sha256, weights_file

    base, model, s = config["base"], config["models"][name], config["search"]
    sft_dir = (ROOT / "checkpoints" / "sft" / base["sft_run"] / base["weights"]).resolve()
    if file_sha256(weights_file(sft_dir)) != base["file_sha256"]:
        raise SystemExit("the SFT adapter file is not the selected checkpoint")
    cfg = read_json(sft_dir.parent / "run.json")["config"]
    handle = LoraModel.from_adapter(sft_dir, cfg, device, max_new_tokens=s["max_new_tokens"], batch_prompts=s["batch_prompts"], score_batch=s["score_batch"],
                                    identity={"base_model": cfg["model_name"], "revision": cfg["revision"], "sft_adapter_sha256": base["file_sha256"], "study": config["name"]})
    if handle.digest() != base["adapter_digest"]:
        raise SystemExit("the SFT adapter in memory is not the one the primary runs started from")
    if "folder" in model:
        folder = model_folder(config, name)
        if file_sha256(weights_file(folder)) != model["file_sha256"]:
            raise SystemExit(f"the adapter file of model {name} is not the one the configuration pins")
        handle.load(folder)
    if handle.digest() != model["adapter_digest"]:
        raise SystemExit(f"the adapter of model {name} in memory is not the one the configuration pins")
    handle.freeze()
    return handle, {"base_model": cfg["model_name"], "revision": cfg["revision"]}


def machine(config: dict, handle, device) -> dict:
    """This machine against the configuration's manifest (the primary runs')."""
    import torch
    from run_marge import manifest_mismatches

    from llome_es.marge import numerics_settings

    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    packages = {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft", "numpy")}
    numerics = {**numerics_settings(handle.model), "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
    mismatches = manifest_mismatches(config["manifest"], {"device": gpu, "packages": packages, "numerics": numerics})
    return {"device": gpu, "packages": packages, "numerics": numerics, "manifest_matches": not mismatches, "manifest_mismatches": mismatches}


def generate(config: dict, out_root: Path, *, smoke: bool = False, only: "list[str] | None" = None, arms: "list[str] | None" = None) -> int:
    """Generate every arm that has no ``generation.json`` yet. ``smoke`` allows a machine that is not the manifest's; such arms are marked and never scored."""
    if not config["approval"]["approved"]:
        raise SystemExit(f"configuration {config['name']} is not approved")
    if config["numerics"]["deterministic_algorithms"]:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # read by cuBLAS when its handle is made: before the first GPU operation
    import torch

    from llome_es.search import refine
    from llome_es.sft.modeling import default_device

    if config["numerics"]["deterministic_algorithms"]:
        torch.use_deterministic_algorithms(True)
    if config["numerics"]["disable_tf32"]:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    verify(config)
    panels = load_panels(config["panels"]["folder"], config["panels"]["sha256"])
    device = default_device()
    out_root = out_root.resolve()
    todo: dict[str, list[tuple[str, str]]] = {}
    for name, c in config["combinations"].items():
        if only and name not in only:
            continue
        for arm in arms_of(config, name):
            if (arms is None or arm in arms) and not (out_root / name / arm / GENERATION).exists():
                todo.setdefault(c["model"], []).append((arm, name))
    if not todo:
        print("every arm is generated; nothing to do")
        return 0
    for model_name in config["models"]:
        if model_name not in todo:
            continue
        handle, identity = build_handle(config, model_name, device)
        found = machine(config, handle, device)
        if not found["manifest_matches"] and not smoke:
            raise SystemExit("this machine is not the one the configuration's manifest describes; nothing was generated:\n  " + "\n  ".join(found["manifest_mismatches"]))
        full = handle.full_digest()
        for arm, name in sorted(todo[model_name], key=lambda job: (job[0] != "greedy", job)):  # greedy, then block by block over the model's combinations: the last blocks are the least needed
            panel = panels[config["combinations"][name]["panel"]]
            settings, decoding_seed = arm_settings(config, arm)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            started = time.perf_counter()
            result = refine(panel["seeds"], settings, handle.backend, decoding_seed)
            wall = time.perf_counter() - started
            if result.attempts != attempts_of(config, arm):
                raise SystemExit(f"{name}/{arm}: the number of generation attempts is not the scheduled one")
            if handle.digest() != config["models"][model_name]["adapter_digest"] or handle.full_digest() != full:
                raise SystemExit(f"{name}/{arm}: generation changed the model")
            rows = [{k: v for k, v in o.items() if k != "seed_sequence"} for o in result.occurrences]  # the seed is the panel's seed_index-th sequence
            if any("fitness" in o or "feasible" in o or "raw_score" in o for o in rows):
                raise SystemExit("an occurrence record carries an oracle field")
            folder = out_root / name / arm
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / OCCURRENCES).open("w", encoding="utf-8", newline="\n") as f:
                for row in rows:
                    f.write(json.dumps(row, allow_nan=False) + "\n")
            write_json(folder / TRAJECTORIES, {"combination": name, "arm": arm, "trajectories": result.trajectories})
            parsed = result.parsed()
            write_json(folder / GENERATION, {
                "study": config["name"], "combination": name, "model": model_name, "panel": config["combinations"][name]["panel"], "arm": arm, "smoke": bool(smoke),
                "settings": settings.to_dict(), "decoding_seed_base": decoding_base(config, arm),
                "adapter": {**identity, "digest": config["models"][model_name]["adapter_digest"], "file_sha256": config["models"][model_name]["file_sha256"],
                            "unchanged_after_the_arm": True},
                "panel_sha256": panel["sha256"], "seeds": len(panel["seeds"]), "generation_attempts": result.attempts, "parsed": len(parsed),
                "distinct": len({tuple(o["sequence"]) for o in parsed}), "steps": result.steps, "generation_seconds": result.generation_seconds,
                "rescoring_seconds": result.rescoring_seconds, "wall_seconds": wall,
                "peak_gpu_memory_mib": round(torch.cuda.max_memory_allocated(device) / 1024**2, 1) if device.type == "cuda" else None,
                **found, "oracle": "none: no oracle object exists in this stage", "confirmatory_prompts_read": False, "git": code_state(),
                "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "occurrences_file": OCCURRENCES, "occurrences_sha256": sha256(folder / OCCURRENCES),
            })
            print(f"{name}/{arm}: {result.attempts} attempts, parsed {len(parsed)}, generation {result.generation_seconds:.1f} s, rescoring {result.rescoring_seconds:.1f} s", flush=True)
        del handle
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return 0


# ---------------------------------------------------------------- reading what was generated


def load_arm(config: dict, out_root: Path, combination: str, arm: str) -> "tuple[dict, list[dict]] | None":
    folder = out_root / combination / arm
    if not (folder / GENERATION).exists():
        return None
    record = read_json(folder / GENERATION)
    if sha256(folder / OCCURRENCES) != record["occurrences_sha256"]:
        raise SystemExit(f"the occurrences of {combination}/{arm} are not the ones its record describes")
    c = config["combinations"][combination]
    if record["smoke"] or not record["manifest_matches"]:
        raise SystemExit(f"{combination}/{arm} was generated on another machine than the manifest's (a smoke run): it is not part of the study")
    if record["adapter"]["digest"] != config["models"][c["model"]]["adapter_digest"] or record["panel_sha256"] != config["panels"]["sha256"][c["panel"]] or \
            record["decoding_seed_base"] != decoding_base(config, arm) or record["generation_attempts"] != attempts_of(config, arm):
        raise SystemExit(f"{combination}/{arm} was not generated with this configuration")
    occurrences = read_jsonl(folder / OCCURRENCES)
    for o in occurrences:
        o["arm"] = arm
    return record, occurrences


def load_combination(config: dict, out_root: Path, combination: str) -> dict:
    """Every arm of a combination: ``records`` and ``occurrences`` by arm. All of them must be generated."""
    records, occurrences = {}, {}
    for arm in arms_of(config, combination):
        loaded = load_arm(config, out_root, combination, arm)
        if loaded is None:
            raise SystemExit(f"{combination}/{arm} is not generated yet")
        records[arm], occurrences[arm] = loaded
    return {"records": records, "occurrences": occurrences}


# ---------------------------------------------------------------- scoring


def score(config: dict, out_root: Path) -> int:
    from llome_es.oracle import TrackedOracle, load_f2
    from llome_es.search import distinct_pool

    out_root = out_root.resolve()
    if (out_root / SCORING).exists() or (out_root / LEDGER).exists():
        raise SystemExit(f"{recorded(out_root)} already holds the scores; nothing is scored twice")
    verify(config)
    instance = load_f2()
    identity = {"kind": "crossed_generation", "name": config["name"], "instance_id": instance.instance_id, "infeasible_reward": config["oracle"]["infeasible_reward"],
                "panels": config["panels"]["sha256"], "models": {n: m["adapter_digest"] for n, m in config["models"].items()}, "search": config["search"],
                "decoding": config["decoding"], "initial_dataset": None, "labels_enter_an_optimization_archive": False}
    pools = {}
    for name in config["combinations"]:
        loaded = load_combination(config, out_root, name)
        pools[name] = [tuple(e["sequence"]) for e in distinct_pool([o for arm in arms_of(config, name) for o in loaded["occurrences"][arm]])]
    oracle = TrackedOracle(instance, infeasible_reward=config["oracle"]["infeasible_reward"], budget=config["oracle"]["budget"], ledger_path=out_root / LEDGER,
                           experiment_id=f"marge-diagnostic-{config['name']}", config=identity)
    labels: dict[tuple, "float | None"] = {}
    per_combination = {}
    for name, sequences in pools.items():
        before = oracle.oracle_calls_unique
        result = oracle.score(np.array(sequences, dtype=np.int64), context={"phase": "crossed_generation", "combination": name})
        for s, ok, raw in zip(sequences, np.asarray(result.feasible, dtype=bool).tolist(), np.asarray(result.raw, dtype=np.float64).tolist()):
            labels[s] = raw if ok else None
        per_combination[name] = {"distinct_candidates": len(sequences), "new_evaluations": oracle.oracle_calls_unique - before}
        print(f"{name}: {len(sequences):,} distinct candidates, {per_combination[name]['new_evaluations']:,} new evaluations", flush=True)
    with (out_root / LABELS).open("w", encoding="utf-8", newline="\n") as f:
        for s in sorted(labels):
            f.write(json.dumps({"sequence": list(s), "feasible": labels[s] is not None, "raw_score": labels[s]}, allow_nan=False) + "\n")
    write_json(out_root / SCORING, {
        "study": config["name"], "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git": code_state(), "device": "cpu", "model_loaded": False,
        "oracle": {"instance_id": instance.instance_id, "experiment_id": oracle.experiment_id, "config_fingerprint": oracle.config_fingerprint, "ledger": LEDGER,
                   "budget": config["oracle"]["budget"], "infeasible_reward": config["oracle"]["infeasible_reward"], **oracle.counters(), "cache_started_empty": True,
                   "labels_enter_an_optimization_archive": False},
        "combinations": per_combination, "distinct_candidates_over_all_combinations": len(labels), "labels_file": LABELS, "labels_sha256": sha256(out_root / LABELS)})
    print(f"{len(labels):,} distinct candidates scored; wrote {recorded(out_root / SCORING)}")
    return 0


# ---------------------------------------------------------------- summary


def known_labels(config: dict) -> dict:
    """Per arm, the sequences the primary run holds a label for (the GA archive and its own ledger): what was not new to it."""
    from diagnostics_common import load_arm as load_run

    return {name: set(load_run(spec, rounds=[])["known"]) for name, spec in config["arms"].items()}


def stat(values) -> "dict | None":
    values = [float(v) for v in values]
    if not values:
        return None
    return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0, "min": min(values), "max": max(values)}


def pool_metrics(occurrences: list[dict], seeds: list[tuple], labels: dict, known: set, incumbent: float, config: dict, rng_key: list[int]) -> dict:
    """What a candidate pool holds. ``occurrences`` are the attempts of its arms; ``labels`` maps a sequence to its fitness (``None``: infeasible)."""
    from llome_es.search import distinct_pool, select_candidates

    pool = distinct_pool(occurrences)
    n = len(pool)
    parsed = [o for o in occurrences if o["parsed"]]
    seed_array = np.array(seeds, dtype=np.int16)
    x = np.array([e["sequence"] for e in pool], dtype=np.int16)
    sequences = [tuple(e["sequence"]) for e in pool]
    hamming = np.array([(seed_array[e["seed_indices"]] != x[i]).sum(axis=1).min() for i, e in enumerate(pool)], dtype=np.int64)
    feasible = np.array([labels[s] is not None for s in sequences], dtype=bool)
    fitness = np.array([labels[s] if labels[s] is not None else np.nan for s in sequences], dtype=np.float64)
    novel = np.array([s not in known for s in sequences], dtype=bool)
    logp = np.array([e["normalized_logp"] for e in pool])
    rank = np.empty(n, dtype=np.int64)
    rank[np.argsort(logp, kind="stable")] = np.arange(n)  # 0 is the least likely
    with np.errstate(invalid="ignore"):
        above, at = feasible & (fitness > incumbent), feasible & (fitness == incumbent)
    rate = lambda count, total: count / total if total else None  # noqa: E731

    def group(mask: np.ndarray) -> dict:
        m = int(mask.sum())
        return {"pool": m, "feasible": int((mask & feasible).sum()), "feasible_rate": rate(int((mask & feasible).sum()), m), "novel": int((mask & novel).sum()),
                "at_the_incumbent": int((mask & at).sum()), "above_the_incumbent": int((mask & above).sum()),
                "mean_fitness_of_feasible": float(fitness[mask & feasible].mean()) if (mask & feasible).any() else None,
                "mean_hamming_to_seed": float(hamming[mask].mean()) if m else None, "mean_normalized_logp": float(logp[mask].mean()) if m else None}

    quantiles = config["likelihood_quantiles"]
    cells = rank * quantiles // max(n, 1)
    acq = config["acquisition"]
    upper = rank >= n - int(np.ceil(acq["upper_fraction"] * n))  # the most likely candidates
    selection = select_candidates(occurrences, acq["candidates"], acq["priority_seed"], method="priority")
    index = {s: i for i, s in enumerate(sequences)}
    chosen = np.array([index[s] for s in selection.selected], dtype=np.int64)

    def yields(picked: np.ndarray) -> dict:
        mask = np.zeros(n, dtype=bool)
        mask[picked] = True
        return {"selected": int(len(picked)), "new_to_the_arm": int((mask & novel).sum()), "feasible": int((mask & feasible).sum()), "at_the_incumbent": int((mask & at).sum()),
                "above_the_incumbent": int((mask & above).sum()), "best_fitness": float(np.nanmax(fitness[mask & feasible])) if (mask & feasible).any() else None,
                "from_the_upper_fraction": int((mask & upper).sum())}

    policies = {}
    for p, policy in enumerate(POLICIES):
        rows = [yields(draw(policy, np.random.default_rng([acq["seed"], *rng_key, p, r]), n, upper, acq["candidates"], acq["mixed_upper_share"])) for r in range(acq["repetitions"])]
        policies[policy] = {"repetitions": len(rows), **{k: stat([r[k] for r in rows]) for k in ("feasible", "at_the_incumbent", "above_the_incumbent", "new_to_the_arm")},
                            "repetitions_with_a_sequence_above_the_incumbent": sum(r["above_the_incumbent"] > 0 for r in rows),
                            "best_fitness": {level(v): c for v, c in sorted(Counter(r["best_fitness"] for r in rows if r["best_fitness"] is not None).items())}}
    m, k = min(acq["candidates"], n), int(above.sum())
    none = float(np.prod([(n - k - i) / (n - i) for i in range(m)])) if k and n - k >= m else (1.0 if not k else 0.0)
    discoveries = [{"sequence": list(sequences[i]), "fitness": float(fitness[i]), "hamming_to_seed": int(hamming[i]), "normalized_logp": float(logp[i]),
                    "likelihood_percentile": float((rank[i] + 0.5) / n), "modes": pool[i]["modes"], "min_depth": pool[i]["min_depth"], "seed_indices": pool[i]["seed_indices"],
                    "occurrences": pool[i]["occurrences"], "new_to_the_arm": bool(novel[i]), "arms": sorted({o["arm"] for o in parsed if tuple(o["sequence"]) == sequences[i]})}
                   for i in np.flatnonzero(above)]
    modes = {}
    for mode in dict.fromkeys(o["mode"] for o in occurrences):
        mine = [o for o in occurrences if o["mode"] == mode]
        reached = np.array([mode in e["modes"] for e in pool], dtype=bool)
        modes[mode] = {"attempts": len(mine), "parsed": sum(o["parsed"] for o in mine), "copies_of_the_parent": sum(o["copy_of_parent"] for o in mine), **group(reached)}
    return {
        "generation_attempts": len(occurrences), "parsed": len(parsed), "parse_rate": rate(len(parsed), len(occurrences)),
        "copies_of_the_seed": sum(o["hamming_to_seed"] == 0 for o in parsed), "copies_of_the_parent": sum(o["copy_of_parent"] for o in parsed),
        "distinct": n, "new_to_the_arm": int(novel.sum()), "feasible": int(feasible.sum()), "feasible_rate": rate(int(feasible.sum()), n),
        "feasible_rate_of_those_new_to_the_arm": rate(int((feasible & novel).sum()), int(novel.sum())),
        "best_fitness": float(np.nanmax(fitness[feasible])) if feasible.any() else None, "at_the_incumbent": int(at.sum()), "at_the_incumbent_and_new_to_the_arm": int((at & novel).sum()),
        "above_the_incumbent": k, "above_the_incumbent_by_fitness": {level(v): c for v, c in sorted(Counter(fitness[above].tolist()).items())},
        "seeds_with_a_candidate_above_the_incumbent": len({j for d in discoveries for j in d["seed_indices"]}),
        "fitness_counts": {level(v): c for v, c in sorted(Counter(fitness[feasible].tolist()).items())},
        "hamming": {"mean": float(hamming.mean()) if n else None, "median": float(np.median(hamming)) if n else None, "max": int(hamming.max()) if n else None,
                    "mean_of_those_above_the_incumbent": float(hamming[above].mean()) if k else None,
                    "bins": [{"from": lo, "to": hi, **group((hamming >= lo) & (hamming <= hi))} for lo, hi in HAMMING_BINS]},
        "likelihood": {"mean": float(logp.mean()) if n else None, "quantiles": {str(q): float(np.quantile(logp, q)) for q in (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)} if n else None,
                       "by_quantile": [{"quantile": q + 1, **group(cells == q)} for q in range(quantiles)],
                       "above_the_incumbent_in_the_upper_fraction": int((above & upper).sum()), "upper_fraction": acq["upper_fraction"]},
        "by_mode": modes,
        "acquisition": {"allowance": acq["candidates"], "the_runner_s_priority_selection": {"seed": acq["priority_seed"], **yields(chosen)}, "policies": policies,
                        "uniform_exact": {"expected_above_the_incumbent": m * k / n if n else None, "probability_of_at_least_one_above_the_incumbent": 1.0 - none}},
        "discoveries": discoveries,
    }


def draw(policy: str, rng: np.random.Generator, n: int, upper: np.ndarray, allowance: int, share: float) -> np.ndarray:
    """The indices one acquisition policy would submit (the policies of ``likelihood_acquisition_study.py``)."""
    allowance = min(allowance, n)
    if policy == "uniform":
        return rng.permutation(n)[:allowance]
    inside, outside = np.flatnonzero(upper), np.flatnonzero(~upper)
    if policy == "upper_backfill":
        first = rng.permutation(inside)[:allowance]
        return np.concatenate([first, rng.permutation(outside)[:allowance - len(first)]])
    if policy == "mixed":
        first = rng.permutation(inside)[:min(int(round(share * allowance)), len(inside))]
        rest = np.setdiff1d(np.arange(n), first)
        return np.concatenate([first, rng.permutation(rest)[:allowance - len(first)]])
    raise ValueError(policy)


def summarize(config: dict, out_root: Path) -> dict:
    out_root = out_root.resolve()
    scoring = read_json(out_root / SCORING)
    if sha256(out_root / LABELS) != scoring["labels_sha256"]:
        raise SystemExit("the labels are not the ones the scoring recorded")
    labels = {tuple(r["sequence"]): r["raw_score"] for r in read_jsonl(out_root / LABELS)}
    panels = load_panels(config["panels"]["folder"], config["panels"]["sha256"])
    known = known_labels(config)
    incumbent = config["incumbent_fitness"]
    combinations = {}
    for c_index, (name, c) in enumerate(config["combinations"].items()):
        loaded = load_combination(config, out_root, name)
        panel = panels[c["panel"]]
        pools = []
        for p_index, spec in enumerate(pools_of(config, name)):
            occurrences = [o for arm in spec["arms"] for o in loaded["occurrences"][arm]]
            pools.append({**spec, **pool_metrics(occurrences, panel["seeds"], labels, known[arm_of(config, name)], incumbent, config, [c_index, p_index])})
        records = loaded["records"].values()
        combinations[name] = {
            "model": c["model"], "panel": c["panel"], "arm": arm_of(config, name), "panel_title": c.get("panel_title"), "native": bool(c.get("native", False)),
            "seed_fitness_counts": {level(f): n for f, n in sorted(Counter(panel["fitness"]).items(), reverse=True)}, "arms": len(loaded["records"]),
            "generation_attempts": sum(r["generation_attempts"] for r in records), "generation_seconds": sum(r["generation_seconds"] for r in records),
            "rescoring_seconds": sum(r["rescoring_seconds"] for r in records), "devices": sorted({r["device"] for r in records}),
            "commits": sorted({r["git"]["commit"] for r in records}), "pools": pools,
        }
    first = next(iter(loaded["records"].values()))
    return {"study": config["name"], "purpose": config["purpose"], "approval": config["approval"], "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git": code_state(), "incumbent_fitness": incumbent, "search": config["search"], "decoding": config["decoding"], "acquisition": config["acquisition"],
            "likelihood_quantiles": config["likelihood_quantiles"], "panels": config["panels"],
            "models": {n: {"title": m["title"], "adapter_digest": m["adapter_digest"]} for n, m in config["models"].items()},
            "numerics": first["numerics"], "packages": first["packages"], "oracle": scoring["oracle"], "scored": scoring["combinations"],
            "distinct_candidates_over_all_combinations": scoring["distinct_candidates_over_all_combinations"], "combinations": combinations}


# ---------------------------------------------------------------- report


def pct(x, digits: int = 1) -> str:
    return "" if x is None else f"{100 * x:.{digits}f}%"


def num(x, digits: int = 3) -> str:
    return "" if x is None else f"{x:.{digits}f}"


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]


def render(r: dict) -> str:
    inc = r["incumbent_fitness"]
    label = lambda name, c: f"{r['models'][c['model']]['title']} on the {c.get('panel_title') or ARM_TITLES.get(c['panel'], c['panel'])} seeds{' (native)' if c['native'] else ''}"  # noqa: E731
    budget = lambda p: "all generated" if p["budget"] == ALL else f"{int(p['budget']):,}"  # noqa: E731
    o = r["oracle"]
    adapters = "; ".join(f"{m['title']} `{m['adapter_digest'][:12]}`" for m in r["models"].values())
    lines = [
        f"# Crossed model-prompt generation at the plateau: `{r['study']}`", "",
        f"{r['created_utc']}, commit `{(r['git']['commit'] or 'unknown')[:7]}`. Generation on {', '.join(sorted({d for c in r['combinations'].values() for d in c['devices']}))}; "
        "scoring and this summary on a CPU. An offline diagnostic: no adapter was trained, and the labels are on this study's own ledger and enter no archive.", "",
        r["purpose"], "",
        f"**Reading the tables.** The incumbent is {inc:.6g}, the best fitness of both primary runs and the fitness of the fittest seeds of every panel. *Above the incumbent* counts distinct candidates fitter than it: the "
        "frontier discoveries. *New to the arm*: the primary run the seeds come from holds no label for the sequence. *Hamming distance* is to the nearest seed the candidate "
        "was reached from. A pool is the greedy trajectory with one, four or fifteen stochastic blocks; the pools of a replication are nested, and block k uses the same "
        "decoding seeds in every combination. Feasibility and fitness are over the distinct candidates of a pool, every one of which was scored.", "",
        "## 1. What was generated", "",
    ]
    lines += table(["Combination", "Arms", "Attempts", "Generation s", "Rescoring s", "Distinct candidates", "New evaluations when scored"],
                   [[label(n, c), c["arms"], f"{c['generation_attempts']:,}", f"{c['generation_seconds']:.0f}", f"{c['rescoring_seconds']:.0f}",
                     f"{r['scored'][n]['distinct_candidates']:,}", f"{r['scored'][n]['new_evaluations']:,}"] for n, c in r["combinations"].items()]) + [""]
    lines += ["## 2. Full pools: best fitness, frontier discoveries, feasibility", ""]
    rows = []
    for n, c in r["combinations"].items():
        for p in c["pools"]:
            rows.append([label(n, c), budget(p), p["replication"], pct(p["parse_rate"]), f"{p['distinct']:,}", f"{p['new_to_the_arm']:,}", pct(p["feasible_rate"]),
                         f"{p['at_the_incumbent']:,} ({p['at_the_incumbent_and_new_to_the_arm']:,} new)", p["above_the_incumbent"],
                         "; ".join(f"{k}: {v}" for k, v in p["above_the_incumbent_by_fitness"].items()) or "none", "" if p["best_fitness"] is None else f"{p['best_fitness']:.6g}"])
    lines += table(["Combination", "Attempts", "Replication", "Parsed", "Distinct", "New to the arm", "Feasible", "At the incumbent", "Above the incumbent", "By fitness", "Best fitness"],
                   rows) + [""]
    lines += ["## 3. The candidates above the incumbent", ""]
    rows = []
    for n, c in r["combinations"].items():
        largest = c["pools"][-1] if c["pools"][-1]["budget"] == ALL else max(c["pools"], key=lambda p: p["generation_attempts"])
        for d in sorted(largest["discoveries"], key=lambda d: (-d["fitness"], d["hamming_to_seed"])):
            rows.append([label(n, c), f"{d['fitness']:.6g}", d["hamming_to_seed"], num(d["normalized_logp"]), pct(d["likelihood_percentile"]), ", ".join(d["modes"]), d["min_depth"],
                         d["occurrences"], ", ".join(d["arms"]), "yes" if d["new_to_the_arm"] else "no"])
    lines += (table(["Combination", "Fitness", "Hamming to the seed", "Normalized log-likelihood", "Likelihood percentile in the pool", "Modes", "First depth", "Times generated",
                     "Arms", "New to the arm"], rows) if rows else ["No combination generated a candidate above the incumbent."]) + [""]
    lines += ["Each combination's largest pool (everything generated for it). The likelihood percentile is the candidate's rank among the pool's distinct candidates (100% is the "
              "most likely).", "", "## 4. Hamming distance to the seed", "", "Each combination's largest pool.", ""]
    rows = []
    for n, c in r["combinations"].items():
        p = c["pools"][-1]
        for b in p["hamming"]["bins"]:
            rows.append([label(n, c), f"{b['from']}" if b["from"] == b["to"] else f"{b['from']} to {b['to']}", f"{b['pool']:,}", pct(b["pool"] / p["distinct"] if p["distinct"] else None),
                         pct(b["feasible_rate"]), f"{b['at_the_incumbent']:,}", b["above_the_incumbent"], num(b["mean_normalized_logp"])])
    lines += table(["Combination", "Hamming distance", "Distinct candidates", "Share of the pool", "Feasible", "At the incumbent", "Above the incumbent", "Mean log-likelihood"], rows) + [""]
    lines += table(["Combination", "Mean distance", "Median", "Largest", "Mean distance of those above the incumbent", "Copies of the seed among parsed attempts"],
                   [[label(n, c), num(c["pools"][-1]["hamming"]["mean"], 2), num(c["pools"][-1]["hamming"]["median"], 1), c["pools"][-1]["hamming"]["max"],
                     num(c["pools"][-1]["hamming"]["mean_of_those_above_the_incumbent"], 2), pct(c["pools"][-1]["copies_of_the_seed"] / c["pools"][-1]["parsed"])]
                    for n, c in r["combinations"].items()]) + [""]
    lines += ["## 5. Likelihood", "", f"Each combination's largest pool, in {r['likelihood_quantiles']} groups of equal size by the candidate's length-normalized log-likelihood "
              "under the model that generated it (group 1 is the least likely).", ""]
    rows = []
    for n, c in r["combinations"].items():
        for q in c["pools"][-1]["likelihood"]["by_quantile"]:
            rows.append([label(n, c), q["quantile"], f"{q['pool']:,}", num(q["mean_normalized_logp"]), num(q["mean_hamming_to_seed"], 2), pct(q["feasible_rate"]),
                         f"{q['at_the_incumbent']:,}", q["above_the_incumbent"]])
    lines += table(["Combination", "Group", "Distinct candidates", "Mean log-likelihood", "Mean Hamming distance", "Feasible", "At the incumbent", "Above the incumbent"], rows) + [""]
    lines += table(["Combination", "Least likely", "5%", "25%", "Median", "75%", "95%", "Most likely", f"Above the incumbent in the most likely {pct(r['acquisition']['upper_fraction'], 0)}"],
                   [[label(n, c)] + [num(c["pools"][-1]["likelihood"]["quantiles"][q]) for q in ("0.0", "0.05", "0.25", "0.5", "0.75", "0.95", "1.0")]
                    + [f"{c['pools'][-1]['likelihood']['above_the_incumbent_in_the_upper_fraction']} of {c['pools'][-1]['above_the_incumbent']}"] for n, c in r["combinations"].items()]) + [""]
    lines += ["By decoding mode (a candidate reached in several modes is counted in each):", ""]
    rows = []
    for n, c in r["combinations"].items():
        for mode, m in c["pools"][-1]["by_mode"].items():
            rows.append([label(n, c), mode, f"{m['attempts']:,}", pct(m["parsed"] / m["attempts"]), pct(m["copies_of_the_parent"] / m["attempts"]), f"{m['pool']:,}", pct(m["feasible_rate"]),
                         f"{m['at_the_incumbent']:,}", m["above_the_incumbent"]])
    lines += table(["Combination", "Mode", "Attempts", "Parsed", "Copies of the parent", "Distinct candidates", "Feasible", "At the incumbent", "Above the incumbent"], rows) + [""]
    a = r["acquisition"]
    lines += [f"## 6. Acquisition at a logical budget of {a['candidates']:,} selected candidates", "",
              f"What a round that scores {a['candidates']:,} distinct candidates of the pool would have held. *The runner's selection* is the seeded priority selection of the "
              f"primary runs with the seed their round 11 would have used. The three policies are simulated {a['repetitions']} times each on the fully labelled pool: uniform; "
              f"the most likely {pct(a['upper_fraction'], 0)} first, backfilled; and {pct(a['mixed_upper_share'], 0)} of the allowance from the most likely "
              f"{pct(a['upper_fraction'], 0)} with the rest uniform. *P(at least one above)* for the uniform policy is exact (hypergeometric).", ""]
    rows = []
    for n, c in r["combinations"].items():
        for p in c["pools"]:
            q, own = p["acquisition"], p["acquisition"]["the_runner_s_priority_selection"]
            cells = [f"{q['policies'][k]['above_the_incumbent']['mean']:.2f} ({q['policies'][k]['repetitions_with_a_sequence_above_the_incumbent']}/{q['policies'][k]['repetitions']})"
                     for k in POLICIES]
            rows.append([label(n, c), budget(p), p["replication"], f"{p['distinct']:,}", p["above_the_incumbent"], f"{own['feasible']:,}", own["above_the_incumbent"],
                         "" if own["best_fitness"] is None else f"{own['best_fitness']:.6g}", pct(q["uniform_exact"]["probability_of_at_least_one_above_the_incumbent"]), *cells,
                         f"{q['policies']['uniform']['feasible']['mean']:.0f} / {q['policies']['upper_backfill']['feasible']['mean']:.0f} / {q['policies']['mixed']['feasible']['mean']:.0f}"])
    lines += table(["Combination", "Attempts", "Replication", "Distinct in the pool", "Above the incumbent in the pool", "Runner's selection: feasible", "Runner's selection: above",
                    "Runner's selection: best", "Uniform: P(at least one above)", "Uniform: mean above (repetitions with one)", "Most likely first: mean above (repetitions with one)",
                    "Mixed: mean above (repetitions with one)", "Feasible, uniform / most likely first / mixed"], rows) + [""]
    lines += ["## Accounting", "",
              f"- Generation attempts: {sum(c['generation_attempts'] for c in r['combinations'].values()):,}. Distinct candidates over all combinations: "
              f"{r['distinct_candidates_over_all_combinations']:,}, every one scored once on this study's ledger `{o['ledger']}` (experiment `{o['experiment_id']}`, cache empty at "
              f"the start): {o['oracle_calls_total']:,} submissions, {o['oracle_calls_unique']:,} new evaluations, {o['cache_hits']:,} repeats (a candidate of more than one "
              "combination).",
              "- Calibration cost of the branch; in no archive, curve or table of the iterative runs. A sequence found here is not a discovery of a run.",
              f"- Adapters: {adapters}. Numerics as in the primary runs: likelihood attention kernel "
              f"`{r['numerics']['likelihood_attention_kernel']}`, deterministic algorithms {'on' if r['numerics'].get('deterministic_algorithms') else 'off'}."]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--smoke", action="store_true", help="generate: allow a machine that is not the manifest's; the arms are marked and are never scored")
    parser.add_argument("--combinations", nargs="*", help="generate: only these combinations")
    parser.add_argument("--arms", nargs="*", help="generate: only these arms")
    parser.add_argument("--report-only", action="store_true", help=f"summary: rewrite {REPORT} from {SUMMARY}")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.stage == "check":
        print(json.dumps(verify(config), indent=1))
        return 0
    if args.out_dir is None:
        parser.error("--out-dir is required")
    if args.stage == "generate":
        return generate(config, args.out_dir, smoke=args.smoke, only=args.combinations, arms=args.arms)
    if args.stage == "score":
        return score(config, args.out_dir)
    if args.report_only:
        record = read_json(args.out_dir / SUMMARY)
    else:
        if (args.out_dir / SUMMARY).exists():
            raise SystemExit(f"{recorded(args.out_dir.resolve() / SUMMARY)} exists; use --report-only to rewrite the report")
        record = summarize(config, args.out_dir)
        write_json(args.out_dir.resolve() / SUMMARY, record)
    (args.out_dir / REPORT).write_text(render(record) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {recorded((args.out_dir / REPORT).resolve())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
