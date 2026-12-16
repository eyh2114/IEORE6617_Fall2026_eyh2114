#!/usr/bin/env python
"""M4D-V7, part A: the displacement an ES run learned, extrapolated along its own direction and beside matched random displacements. A fixed-policy diagnostic.

    python scripts/es_v7_extrapolation.py --rule configs/es/m4d_v7_extrapolation_candidates.json freeze             # CPU, once: writes the candidate manifest
    python scripts/es_v7_extrapolation.py --rule configs/es/m4d_v7_extrapolation_candidates.json check-candidates   # CPU: the manifest against its rule (and its source, where this machine has it)
    python scripts/es_v7_extrapolation.py --config configs/es/m4d_v7_extrapolation.json check                       # CPU: configuration, manifest, panels, schedule, seeds
    python scripts/es_v7_extrapolation.py --config CONFIG parameters                                               # CPU, loads the model: every candidate adapter measured, nothing written
    python scripts/es_v7_extrapolation.py --config CONFIG evaluate --out-dir results/es/<folder> [--resume] [--stop-after-units N] [--soft-deadline EPOCH | --time-limit-minutes M]   # GPU
    python scripts/es_v7_extrapolation.py --config CONFIG summary --out-dir results/es/<folder>                    # CPU: extrapolation.json and report.md from the stored observations
    python scripts/es_v7_extrapolation.py compare results/es/<run> results/es/<the same run, interrupted and resumed>

**The candidates.** ``z*`` is the mean one finished ES arm committed after its
last round (its rank-scaling coordinates, read from ``checkpoint/rounds.json``
and verified by their recorded hash). The learned candidates are ``c z*`` for
the multipliers of the rule; the random candidates are ``c v_j`` for four
standard normal directions of a seed stream of this study, each scaled to the
coordinate RMS of ``z*`` (``v_j = rms(z*) u_j / rms(u_j)``), the same four at
every multiplier. Every candidate is a vector of coordinates: the adapter it
stands for is ``lora_B = lora_B_SFT * (1 + z)``, built from the immutable SFT
adapter by the search space's ``candidate(z)`` and gone when the block ends. A
candidate is never built from another candidate, no coefficient is clipped,
and nothing here scales a whole adapter. ``freeze`` writes the manifest once;
no reward, label or generation enters it.

**The evaluation.** Every candidate on the two frozen validation panels of
M4D-V5, at every temperature of the configuration, in decoding replicates
under two seed streams of this study (decoded apart, reported apart and
together). The decoding seed of a unit is a function of the stream, the
panel, the temperature, the replicate and the block: every candidate is
decoded under the same random numbers. Every evaluation goes through
``llome_es.es.evaluator.evaluate_model`` on a ledger of its own
(``<folder>/ledger.jsonl``). The units, the observation log, the sessions, the
soft time limit (exit code 75) and the reconciliation are those of the
validation evaluator (``scripts/es_v5_validation.py``), whose functions this
script calls.

Nothing here is an input of an optimization run: no arm can open this
folder, no label of it enters an archive, and no candidate adapter is saved
or used as an initialization. The confirmatory prompts are not read.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import es_v5_validation as val  # noqa: E402
from es_v5_validation import PANELS, SEED_RULE, read_json, seed_of, write_json  # noqa: E402
from evaluate_sft_checkpoints import git_state, read_jsonl, sha256  # noqa: E402
from iterative_es import SELECTED, verify_checkpoint  # noqa: E402
from run_marge import deterministic, InputAudit, manifest_mismatches, same_configuration, session_git  # noqa: E402
from validate_marge_loss import recorded_command, recorded_path  # noqa: E402

from llome_es.es.iterative_v2 import Stopped  # noqa: E402
from llome_es.es.session_journal import JOURNAL, ResourceSampler, SessionJournal, SoftStop, aborted_record, left_behind, read_units, reconcile  # noqa: E402

STAGES = ("freeze", "check-candidates", "check", "parameters", "evaluate", "summary", "compare")
STREAMS = ("random_direction", "stream_1", "stream_2", "analysis")
EVALUATION_STREAMS = ("stream_1", "stream_2")
MANIFEST_FILE = "candidates.json"
RESULT, LEDGER, EVALS = "extrapolation.json", "ledger.jsonl", "evals.jsonl"
REBUILD_TOLERANCE = 1e-9  # relative: far above floating-point rounding between machines (1e-15), far below any change of a candidate that could matter
NAME = "m4d-v7-extrapolation"
SOFT_STOP_EXIT = 75
MANIFEST_VERSION = 1
SCOPES = EVALUATION_STREAMS + ("both",)
#: How far a measured displacement may be from the one recorded or implied (float32 sums on another device).
TOLERANCE = 1e-5


def rms(x) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))


def vector_hash(z: Sequence[float]) -> str:
    import torch

    from llome_es.es.iterative_v2 import vector_sha256

    return vector_sha256(torch.tensor([float(v) for v in z], dtype=torch.float64))


# ---------------------------------------------------------------- the candidate manifest


def scaled(c: float, direction: np.ndarray) -> np.ndarray:
    """``c * direction``, with exact zeros for ``c = 0`` (no negative zero: the SFT adapter's coordinates are the zero vector the evaluator knows)."""
    return np.zeros_like(direction) if c == 0 else float(c) * direction


def coordinate_diagnostics(z: np.ndarray) -> dict[str, Any]:
    """What a candidate's coordinates say without a model: its size, the rank coefficients ``1 + z`` and its part along a uniform change of the adapter's strength."""
    ones = np.ones(len(z))
    norm = float(np.linalg.norm(z))
    return {"rms_of_z": rms(z), "norm_of_z": norm, "min_coefficient": float((1.0 + z).min()), "max_coefficient": float((1.0 + z).max()),
            "negative_coefficients": int(((1.0 + z) < 0).sum()), "mean_of_z": float(z.mean()),
            "uniform_strength_cosine": float(z @ ones / (norm * math.sqrt(len(z)))) if norm > 0 else None,
            "uniform_strength_fraction_of_squared_norm": float((z @ ones) ** 2 / (len(z) * norm**2)) if norm > 0 else None}


def source_mean(rule: Mapping[str, Any], root: Path = ROOT) -> tuple[np.ndarray, dict[str, Any]]:
    """``z*``: the coordinates the source arm committed after the rule's round, exactly as stored, with what the run recorded about them. Read-only, verified by hash."""
    src = rule["source"]
    folder = root / src["folder"]
    for name, key in (("run.json", None), ("checkpoint/rounds.json", "rounds_json_sha256"), (src["result"], "result_sha256")):
        if not (folder / name).exists():
            raise SystemExit(f"{src['folder']}/{name} is missing (an arm's large files are not in git)")
        if key and sha256(folder / name) != src[key]:
            raise SystemExit(f"{src['folder']}/{name} is not the file the rule pins")
    state = read_json(folder / "run.json")
    if state["config_sha256"] != src["config_sha256"] or state["label"] != src["arm"] or sha256(root / src["config"]) != src["config_sha256"]:
        raise SystemExit(f"{src['folder']} is not arm {src['arm']} made with the configuration the rule pins")
    saved = {r["round"]: r for r in read_json(folder / "checkpoint" / "rounds.json")}
    if src["round"] != max(saved) or src["round"] not in saved:
        raise SystemExit(f"the rule names round {src['round']}: the last committed mean of a finished arm")
    z = [float(v) for v in saved[src["round"]]["z"]]
    if len(z) != rule["parameterization"]["dim"] or vector_hash(z) != saved[src["round"]]["z_sha256"] or saved[src["round"]]["z_sha256"] != src["z_sha256"]:
        raise SystemExit("the saved mean does not have the hash the run recorded and the rule pins")
    rounds = {r["round"]: r for r in read_json(folder / src["result"])["rounds"]}
    displacement = {k: v for k, v in rounds[src["round"]]["displacement"].items() if k != "definitions"}
    return np.asarray(z, dtype=np.float64), displacement


def build_manifest(rule: Mapping[str, Any], z_star: np.ndarray, recorded: Mapping[str, Any]) -> dict[str, Any]:
    """The candidates: a function of the rule, of ``z*`` and of the rule's seeds only (no clock, no machine, no reward)."""
    from llome_es.es.parameterization import sample_z

    seed, dim = rule["seed"], rule["parameterization"]["dim"]
    if seed["streams"] != list(STREAMS) or seed["rule"] != SEED_RULE:
        raise SystemExit(f"the seeds are derived by {SEED_RULE!r} over the streams {STREAMS}")
    target = rms(z_star)
    policies, directions = [], []

    def add(policy: str, family: str, direction: "int | None", c: float, z: np.ndarray) -> None:
        if not np.isfinite(z).all():
            raise SystemExit(f"candidate {policy} has nonfinite coordinates")
        policies.append({"policy": policy, "family": family, "direction": direction, "multiplier": float(c), "z": [float(v) for v in z], "z_sha256": vector_hash(z),
                         **coordinate_diagnostics(z)})

    for name, c in rule["learned"]["policies"].items():
        add(name, "learned", None, c, scaled(c, z_star))
    for j in range(rule["random"]["directions"]):
        direction_seed = seed_of(seed, "random_direction", j)
        u = sample_z(dim, direction_seed).numpy()
        v = target * u / rms(u)
        directions.append({"direction": j + 1, "seed": direction_seed, "rms_of_u": rms(u), "rms_of_v": rms(v), "v_sha256": vector_hash(v),
                           "cosine_with_the_learned_displacement": float(v @ z_star / (np.linalg.norm(v) * np.linalg.norm(z_star)))})
        for c in rule["random"]["multipliers"]:
            add(f"R{j + 1}-{c:g}", "random", j + 1, c, scaled(c, v))
    names = [p["policy"] for p in policies]
    if len(set(names)) != len(names) or len({p["z_sha256"] for p in policies}) != len(policies):
        raise SystemExit("two candidates have one name or one set of coordinates")
    return {"study": rule["name"], "version": MANIFEST_VERSION, "parameterization": rule["parameterization"],
            "source": {**rule["source"], "rms_of_z": target, "recorded_displacement": dict(recorded)},
            "seed": {"master": seed["master"], "streams": seed["streams"], "rule": SEED_RULE}, "rule": rule["rule"],
            "random_directions": directions, "policies": policies,
            "note": "coordinates only: the adapter of a candidate is lora_B = lora_B_SFT * (1 + z), built from the immutable SFT adapter when it is evaluated and never saved. "
                    "The random candidates match the learned displacement in coordinate RMS, not in the size of the effective weight change (measured at the evaluation). "
                    "Nothing here is an input of an optimization run."}


def manifest_folder(rule: Mapping[str, Any], root: Path = ROOT) -> Path:
    return root / rule["folder"]


def freeze(rule: Mapping[str, Any], root: Path = ROOT) -> int:
    folder = manifest_folder(rule, root)
    if folder.exists() and any(folder.iterdir()):
        raise SystemExit(f"{rule['folder']} exists; the candidates are written once")
    document = build_manifest(rule, *source_mean(rule, root))
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / MANIFEST_FILE, document)
    print(f"wrote {rule['folder']}/{MANIFEST_FILE}: sha256 {sha256(folder / MANIFEST_FILE)}")
    return 0


def source_available(rule: Mapping[str, Any], root: Path = ROOT) -> bool:
    src = rule["source"]
    return all((root / src["folder"] / name).exists() for name in ("run.json", "checkpoint/rounds.json", src["result"]))


def rebuild_agreement(rebuilt: Mapping[str, Any], document: Mapping[str, Any], tolerance: float = REBUILD_TOLERANCE) -> dict[str, Any]:
    """How the manifest rebuilt on this machine compares with the frozen one.

    The frozen file is what is evaluated, on every machine. Rebuilding it from the rule and the source audits that it is that function of them. Floating-point
    arithmetic is not bit-reproducible between machines (the BLAS kernel behind a norm or a dot product depends on the processor; a library's normal sampler on its
    build), so the audit is: everything that is not a floating-point number is equal (names, families, multipliers, seeds, counts, the rule's text), the learned
    candidates' coordinates are equal bit for bit (they are products of stored numbers), and every other number agrees within ``tolerance`` (relative). The hash of a
    vector is compared through the vector (a hash that differs beside equal numbers is refused). Whether the rebuild was identical here, and its largest difference, are recorded.
    """
    rebuilt = json.loads(json.dumps(rebuilt))  # as a file stores it
    found = {"numbers": 0, "largest": 0.0, "other": 0, "hashes": 0}

    def walk(a: Any, b: Any) -> None:
        if isinstance(a, dict) and isinstance(b, dict) and list(a) == list(b):
            for key in a:
                if key.endswith("_sha256") and isinstance(a[key], str) and isinstance(b[key], str):
                    found["hashes"] += a[key] != b[key]
                else:
                    walk(a[key], b[key])
        elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            for x, y in zip(a, b):
                walk(x, y)
        elif isinstance(a, float) and isinstance(b, float):
            if a != b:
                found["numbers"] += 1
                found["largest"] = max(found["largest"], abs(a - b) / max(abs(a), abs(b)) if math.isfinite(a) and math.isfinite(b) else math.inf)
        elif type(a) is not type(b) or a != b:
            found["other"] += 1

    walk(rebuilt, dict(document))
    mine, theirs = ({q["policy"]: q for q in d.get("policies", [])} for d in (rebuilt, document))
    learned = [name for name, q in theirs.items() if q.get("family") == "learned"]
    learned_identical = all(name in mine and mine[name]["z"] == theirs[name]["z"] and mine[name]["z_sha256"] == theirs[name]["z_sha256"] for name in learned) and bool(learned)
    coordinates_identical = list(mine) == list(theirs) and all(mine[name]["z"] == q["z"] for name, q in theirs.items())
    return {"identical": found["other"] == 0 and found["numbers"] == 0 and found["hashes"] == 0, "everything_but_floating_point_numbers_identical": found["other"] == 0, "learned_coordinates_identical": learned_identical,
            "all_coordinates_identical": coordinates_identical, "differing_numbers": found["numbers"], "differing_vector_hashes": found["hashes"],
            "largest_relative_difference": found["largest"], "tolerance": tolerance,
            "agrees": bool(found["other"] == 0 and learned_identical and found["largest"] <= tolerance and (found["hashes"] == 0 or found["numbers"] > 0))}


def check_candidates(rule: Mapping[str, Any], root: Path = ROOT) -> dict[str, Any]:
    """The frozen manifest against its rule: names, sizes, the multiples of one direction, the controls' coordinate RMS; rebuilt from the source where this machine has it."""
    document = read_json(manifest_folder(rule, root) / MANIFEST_FILE)
    by_name = {p["policy"]: p for p in document["policies"]}
    z = {name: np.asarray(p["z"], dtype=np.float64) for name, p in by_name.items()}
    target = document["source"]["rms_of_z"]
    learned = rule["learned"]["policies"]
    original = next(name for name, c in learned.items() if c == 1.0)
    out = {"candidates_sha256": sha256(manifest_folder(rule, root) / MANIFEST_FILE), "policies": len(by_name),
           "learned_and_random_policies_are_the_rules": list(by_name) == list(learned) + [f"R{j + 1}-{c:g}" for j in range(rule["random"]["directions"])
                                                                                          for c in rule["random"]["multipliers"]],
           "every_stored_vector_has_its_hash": all(vector_hash(p["z"]) == p["z_sha256"] for p in by_name.values()),
           "the_original_is_the_source_mean_exactly": by_name[original]["z_sha256"] == rule["source"]["z_sha256"],
           "the_zero_multiplier_is_the_zero_vector": all(not z[name].any() and not np.signbit(z[name]).any() for name, c in learned.items() if c == 0),
           "learned_candidates_are_multiples_of_the_source_mean": all(np.array_equal(z[name], scaled(c, z[original])) for name, c in learned.items()),
           "random_candidates_are_multiples_of_their_direction": all(
               np.array_equal(z[f"R{j + 1}-{c:g}"], scaled(c, z[f"R{j + 1}-1"])) for j in range(rule["random"]["directions"]) for c in rule["random"]["multipliers"]),
           "random_directions_have_the_learned_coordinate_rms": all(abs(rms(z[f"R{j + 1}-1"]) - target) <= 1e-12 for j in range(rule["random"]["directions"])),
           "every_candidate_is_finite": all(np.isfinite(v).all() for v in z.values()),
           "coefficients": {name: [p["min_coefficient"], p["max_coefficient"], p["negative_coefficients"]] for name, p in by_name.items()},
           "source_on_this_machine": source_available(rule, root)}
    if out["source_on_this_machine"]:
        out["rebuilt_from_the_source"] = rebuild_agreement(build_manifest(rule, *source_mean(rule, root)), document)
        out["rebuilt_from_the_source_agrees"] = out["rebuilt_from_the_source"]["agrees"]
    return out


def load_candidates(config: Mapping[str, Any], root: Path = ROOT) -> tuple[list[dict], dict]:
    """The policies of the frozen manifest, in its order, verified by hash."""
    spec = config["candidates"]
    if sha256(root / spec["file"]) != spec["sha256"] or sha256(root / spec["rule"]) != spec["rule_sha256"]:
        raise SystemExit("the candidate manifest or its rule is not the file the configuration pins")
    document = read_json(root / spec["file"])
    policies = document["policies"]
    if len(policies) != spec["policies"] or any(len(p["z"]) != config["parameterization"]["dim"] or vector_hash(p["z"]) != p["z_sha256"] for p in policies):
        raise SystemExit("the manifest does not hold the stated candidates with their recorded hashes")
    return [{**p, "arm": p["family"], "round": 0} for p in policies], document


# ---------------------------------------------------------------- the schedule


def decoding_seed(config: Mapping[str, Any], stream: str, panel: int, temperature: int, replicate: int, chunk: int) -> int:
    """The decoding seed of one unit. The candidate does not enter: every policy is decoded under the same random numbers."""
    return seed_of(config["seed"], stream, panel, temperature, replicate, chunk)


def seed_schedule(config: Mapping[str, Any]) -> dict[tuple, int]:
    ev = config["evaluation"]
    chunks = config["panels"]["prompts_per_panel"] // ev["chunk"]
    return {(stream, p, k, r, c): decoding_seed(config, stream, p, k, r, c) for stream in ev["seed_streams"] for p in range(len(PANELS)) for k in range(len(ev["temperatures"]))
            for r in range(ev["replicates"]) for c in range(chunks)}


def scheduled_attempts(config: Mapping[str, Any], policies: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    ev = config["evaluation"]
    per_stream = len(PANELS) * config["panels"]["prompts_per_panel"] * len(ev["temperatures"]) * ev["replicates"] * ev["candidates_per_prompt"]
    per_policy = per_stream * len(ev["seed_streams"])
    learned = sum(p["family"] == "learned" for p in policies)
    return {"per_policy_per_stream": per_stream, "per_policy": per_policy, "policies": len(policies), "learned": learned * per_policy,
            "random": (len(policies) - learned) * per_policy, "total": len(policies) * per_policy}


def unit_plan(config: Mapping[str, Any], policies: Sequence[Mapping[str, Any]]) -> list[dict]:
    """Every unit of work in order: the first seed stream for every candidate, then the second. The fields are those of the validation evaluator's plan."""
    ev = config["evaluation"]
    chunks = config["panels"]["prompts_per_panel"] // ev["chunk"]
    plan = []
    for stream in ev["seed_streams"]:
        for policy in policies:
            for p, panel in enumerate(PANELS):
                for k, temperature in enumerate(ev["temperatures"]):
                    for r in range(ev["replicates"]):
                        for c in range(chunks):
                            plan.append({"unit": f"{stream}-{policy['z_sha256']}-p{p}-t{k}-r{r}-c{c}", "stage": stream, "z_sha256": policy["z_sha256"], "policies": [policy["policy"]],
                                         "panel": panel, "panel_index": p, "temperature": temperature, "temperature_index": k, "replicate": r, "chunk": c,
                                         "decoding_seed": decoding_seed(config, stream, p, k, r, c), "attempts": ev["chunk"] * ev["candidates_per_prompt"]})
    return plan


# ---------------------------------------------------------------- verification


def other_seeds(config: Mapping[str, Any], root: Path = ROOT) -> tuple[set[int], set[int]]:
    """Every seed and master seed of the optimization runs and evaluations this study's streams must be independent of: the configurations ``independent_of`` pins."""
    from llome_es.es.iterative_v5 import V5Settings

    seeds: set[int] = set()
    masters: set[int] = set()
    for kind, reader in (("arms", lambda c: V5Settings.from_config(c).seed_schedule()), ("evaluations", val.seed_schedule)):
        for entry in config["independent_of"][kind]:
            if sha256(root / entry["config"]) != entry["sha256"]:
                raise SystemExit(f"{entry['config']} is not the configuration this study pins")
            other = read_json(root / entry["config"])
            seeds |= set(reader(other).values())
            masters.add(other["seed"]["master"])
            if kind == "evaluations":  # the fresh endpoint seeds of every stream an evaluation has had, whatever stream its endpoint draws from now
                for stream in other["seed"]["streams"]:
                    if stream.startswith("endpoint"):
                        seeds |= {seed_of(other["seed"], stream, *k[1:]) for k in val.seed_schedule(other) if k[0] == "endpoint"}
    return seeds, masters


def verify(config: Mapping[str, Any], root: Path = ROOT) -> dict[str, Any]:
    """Check the configuration against the frozen manifest, the frozen panels and the schedule. No model, no oracle call."""
    from llome_es.es.evaluator import DecodingConfig
    from llome_es.oracle import load_f2

    ev, g, seed = config["evaluation"], config["generation"], config["seed"]
    if seed["streams"] != list(STREAMS) or seed["rule"] != SEED_RULE or ev["seed_streams"] != list(EVALUATION_STREAMS):
        raise SystemExit(f"the seeds are derived by {SEED_RULE!r} over the streams {STREAMS}; the evaluation decodes under {EVALUATION_STREAMS}")
    if config["panels"]["names"] != list(PANELS) or config["panels"]["prompts_per_panel"] % ev["chunk"]:
        raise SystemExit(f"the panels are {PANELS}, in whole blocks")
    for temperature in ev["temperatures"]:
        DecodingConfig(num_candidates=ev["candidates_per_prompt"], temperature=temperature, max_new_tokens=g["max_new_tokens"], batch_prompts=g["batch_prompts"], top_p=g["top_p"],
                       top_k=g["top_k"], precision=g["precision"])
    if load_f2().instance_id != config["instance_id"]:
        raise SystemExit("the configuration names another Ehrlich instance than the benchmark")
    verify_checkpoint(config["checkpoint"])
    panels = val.load_panels(config, root)
    policies, document = load_candidates(config, root)
    rule = read_json(root / config["candidates"]["rule"])
    if document["seed"] != {k: seed[k] for k in ("master", "streams", "rule")} or rule["seed"] != document["seed"] or rule["folder"] != str(Path(config["candidates"]["file"]).parent.as_posix()):
        raise SystemExit("the manifest, its rule and the configuration must share one seed block and one folder")
    candidates = check_candidates(rule, root)
    failed = [k for k, v in candidates.items() if v is False and k != "source_on_this_machine"]
    if failed:
        raise SystemExit(f"the candidate manifest fails its rule: {failed}")
    scheduled = scheduled_attempts(config, policies)
    if config["scheduled_generation_attempts"] != scheduled or config["oracle"]["budget"] != scheduled["total"]:
        raise SystemExit(f"the generation attempts or the oracle cap stated in the configuration are not the ones its settings give: {scheduled}")
    if not isinstance(config.get("approval", {}).get("approved"), bool):
        raise SystemExit("the configuration must say whether it is approved (approval.approved: true or false)")
    seeds = seed_schedule(config)
    direction_seeds = {d["seed"] for d in document["random_directions"]}
    others, masters = other_seeds(config, root)
    by_stream = {stream: {v for k, v in seeds.items() if k[0] == stream} for stream in ev["seed_streams"]}
    if (len(set(seeds.values())) != len(seeds) or set.intersection(*by_stream.values()) or (set(seeds.values()) | direction_seeds) & others or seed["master"] in masters
            or direction_seeds & set(seeds.values())):
        raise SystemExit("the seeds of this study must be distinct, the two streams disjoint, and none of them a seed of an optimization run or of an earlier evaluation")
    return {"config": config["name"], "kind": config["kind"], "approved": config["approval"]["approved"], "policies": [p["policy"] for p in policies],
            "learned_policies": sum(p["family"] == "learned" for p in policies), "random_policies": sum(p["family"] == "random" for p in policies),
            "candidates": candidates, "panels_match_their_hashes": True, "panel_prompts": {name: len(v) for name, v in panels.items()},
            "temperatures": ev["temperatures"], "replicates": ev["replicates"], "candidates_per_prompt": ev["candidates_per_prompt"], "seed_streams": ev["seed_streams"],
            "scheduled_generation_attempts": scheduled, "oracle_cap": config["oracle"]["budget"], "evaluation_seeds": len(seeds), "evaluation_seeds_distinct": True,
            "the_two_streams_share_no_seed": True, "no_seed_is_a_seed_of_an_optimization_run_or_an_earlier_evaluation": True,
            "seeds_compared_with": {"configurations": len(config["independent_of"]["arms"]) + len(config["independent_of"]["evaluations"]), "seeds": len(others)},
            "master_seed": seed["master"], "other_master_seeds": sorted(masters), "deterministic_algorithms": deterministic(config)}


# ---------------------------------------------------------------- the candidate adapters, measured with the model


def measure(model, space, policies: Sequence[Mapping[str, Any]], document: Mapping[str, Any]) -> dict[str, Any]:
    """Every candidate adapter in the model once: how far it is from the SFT adapter, its digest, and the checks of its construction. Generates nothing."""
    import torch

    from llome_es.es.sampling import base_weights_digest

    base = base_weights_digest(model)
    anchor = val.adapter_digest(model)
    rows: dict[str, Any] = {}
    for p in policies:
        z = torch.tensor(p["z"], dtype=torch.float64)
        with space.candidate(z):
            change = space.relative_change(by_layer=True)
            gains = (1.0 + z)
            rows[p["policy"]] = {
                "family": p["family"], "direction": p["direction"], "multiplier": p["multiplier"], "rms_of_z": p["rms_of_z"],
                "relative_effective_update_change": change["update"], "relative_parameter_change_whole_adapter": change["parameters"],
                "relative_parameter_change_lora_B": change["parameters_lora_B"], "relative_parameter_change_lora_A": change["parameters_lora_A"],
                "min_coefficient": float(gains.min()), "max_coefficient": float(gains.max()), "negative_coefficients": int((gains < 0).sum()),
                "uniform_strength_cosine": p["uniform_strength_cosine"], "adapter_digest": val.adapter_digest(model),
                "adapter_is_finite": all(bool(torch.isfinite(t).all()) for t in space.params.values()),
                "lora_A_unchanged": all(torch.equal(t.detach(), space.reference[name]) for name, t in space.params.items() if "lora_A" in name),
                "base_weights_unchanged": base_weights_digest(model) == base}
        rows[p["policy"]]["sft_adapter_back_after_the_block"] = bool(space.is_restored())
    by_family: dict[tuple, dict[float, dict]] = {}
    for row in rows.values():
        by_family.setdefault((row["family"], row["direction"]), {})[row["multiplier"]] = row
    linear = [abs(row["relative_effective_update_change"] - c * curve[1.0]["relative_effective_update_change"]) for curve in by_family.values() for c, row in curve.items()]
    recorded = document["source"]["recorded_displacement"]
    original = by_family[("learned", None)][1.0]
    zero = by_family[("learned", None)].get(0.0)
    checks = {
        "every_candidate_adapter_is_finite": all(r["adapter_is_finite"] for r in rows.values()),
        "lora_A_and_the_base_weights_unchanged_under_every_candidate": all(r["lora_A_unchanged"] and r["base_weights_unchanged"] for r in rows.values()),
        "sft_adapter_back_after_every_candidate": all(r["sft_adapter_back_after_the_block"] for r in rows.values()),
        "the_zero_multiplier_is_the_sft_adapter_bit_for_bit": zero is None or zero["adapter_digest"] == anchor,
        "the_original_has_the_displacement_its_run_recorded": all(abs(original[mine] - recorded[theirs]) <= TOLERANCE for mine, theirs in (
            ("relative_effective_update_change", "relative_effective_update_change"), ("relative_parameter_change_whole_adapter", "relative_parameter_change_whole_adapter"),
            ("relative_parameter_change_lora_B", "relative_parameter_change_lora_B"))),
        "effective_weight_change_is_linear_in_the_multiplier": max(linear) <= TOLERANCE, "largest_deviation_from_linearity": max(linear),
        "candidate_adapters_are_distinct": len({r["adapter_digest"] for r in rows.values()}) == len(rows),
    }
    return {"policies": rows, "checks": checks, "sft_adapter_digest": anchor, "base_weights_digest": base,
            "definitions": {"relative_effective_update_change": "norm of the change of B @ A over the norm of the SFT adapter's B @ A, all layers (the effective weight displacement)",
                            "relative_parameter_change_whole_adapter": "norm of the change of all adapter tensors over the norm of all SFT adapter tensors (lora_A and lora_B)",
                            "min_coefficient / max_coefficient": "extremes of the rank coefficients 1 + z; a negative one flips a rank component",
                            "uniform_strength_cosine": "cosine of z with the all-ones vector: the part of the displacement that rescales the whole adapter"}}


def load_model(config: Mapping[str, Any]):
    """The SFT model as the evaluation loads it, with its search space. Returns what a session records about the machine."""
    import torch

    from llome_es.es.parameterization import RankScaling
    from llome_es.marge import numerics_settings
    from llome_es.sft.modeling import default_device, load_tokenizer, load_trained
    from llome_es.sft.training import file_sha256, weights_file

    ck = config["checkpoint"]
    adapter_dir = (ROOT / "checkpoints" / "sft" / ck["run"] / ck["weights"]).resolve()
    adapter_hash = file_sha256(weights_file(adapter_dir))
    if adapter_hash != ck["sha256"]:
        raise SystemExit("the adapter file is not the selected SFT checkpoint")
    cfg = read_json(adapter_dir.parent / "run.json")["config"]
    device = default_device()
    tokenizer = load_tokenizer(cfg["model_name"], cfg["revision"])
    model = load_trained(adapter_dir, cfg).to(device).eval()
    space = RankScaling(model)
    if space.dimension != config["parameterization"]["dim"]:
        raise SystemExit(f"the adapter has {space.dimension} rank components, not {config['parameterization']['dim']}")
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    packages = {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft", "numpy")}
    numerics = {**numerics_settings(model), "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
    return {"model": model, "tokenizer": tokenizer, "space": space, "device": device, "gpu": gpu, "packages": packages, "numerics": numerics, "adapter_dir": adapter_dir,
            "adapter_hash": adapter_hash}


def parameters(config: Mapping[str, Any]) -> dict[str, Any]:
    """The candidate adapters measured on this machine (the CPU will do): nothing is generated and nothing is written."""
    verify(config)
    policies, document = load_candidates(config)
    loaded = load_model(config)
    out = measure(loaded["model"], loaded["space"], policies, document)
    out["device"] = loaded["gpu"]
    return out


# ---------------------------------------------------------------- observations and metrics


def stacked(cells: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The observations of several seed streams side by side: the replicates of one after those of the other."""
    out = {name: np.concatenate([c[name] for c in cells], axis=1) for name in ("reward", "parsed", "feasible", "copy", "hamming")}
    out["improving"] = set().union(*(c["improving"] for c in cells))
    return out


def tier_metrics(c: Mapping[str, Any], prompts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The reward by the starting fitness of the prompt."""
    fitness = np.asarray([p["fitness"] for p in prompts])
    out = {}
    for tier in sorted(set(fitness.tolist())):
        reward = c["reward"][fitness == tier]
        positive = reward > 0
        out[f"{tier:g}"] = {"prompts": int((fitness == tier).sum()), "mean_positive_improvement": float(reward.mean()), "improving_candidate_rate": float(positive.mean()),
                            "prompts_with_an_improvement": float(positive.any(axis=(1, 2)).mean()), "copy_rate": float(c["copy"][fitness == tier].mean()),
                            "feasible_rate": float(c["feasible"][fitness == tier].mean())}
    return out


def aggregate(per_panel: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The equally weighted aggregate of the panels (the evaluator's), with the two quantities this study adds: the mean improvement of an improving attempt and the mean
    Hamming distance, as ratios of the panels' equally weighted numerators and denominators."""
    out = val.aggregate(per_panel)
    rate = out["improving_candidate_rate"]
    out["mean_improvement_given_an_improvement"] = out["mean_positive_improvement"] / rate if rate > 0 else None
    parse = out["parse_rate"]
    known = [p for p in PANELS if per_panel[p]["mean_hamming_from_the_prompt"] is not None]
    out["mean_hamming_from_the_prompt"] = (float(np.mean([per_panel[p]["mean_hamming_from_the_prompt"] * per_panel[p]["parse_rate"] if p in known else 0.0 for p in PANELS]) / parse)
                                           if parse > 0 else None)
    return out


def all_metrics(config: Mapping[str, Any], rows: Mapping[str, Mapping], plan: Sequence[Mapping], policies: Sequence[Mapping], panels: Mapping[str, list[dict]]) -> dict[str, Any]:
    """Per candidate, scope (each seed stream and both together) and temperature: the metrics by panel and their aggregate, with the change against the original and the
    SFT adapter. A candidate appears in a scope when every unit of it is made."""
    ev = config["evaluation"]
    reference = {"original": next(p["policy"] for p in policies if p["family"] == "learned" and p["multiplier"] == 1.0),
                 "sft": next((p["policy"] for p in policies if p["family"] == "learned" and p["multiplier"] == 0.0), None)}
    out: dict[str, Any] = {scope: {} for scope in SCOPES}
    for p in policies:
        for scope in SCOPES:
            streams = ev["seed_streams"] if scope == "both" else [scope]
            per_temperature = {}
            for k, temperature in enumerate(ev["temperatures"]):
                cells = {panel: [val.cell(rows, plan, panels, stream, p["z_sha256"], panel, k) for stream in streams] for panel in PANELS}
                if any(c is None for group in cells.values() for c in group):
                    continue
                merged = {panel: stacked(group) for panel, group in cells.items()}
                per_panel = {panel: {**val.metrics_of(c), "by_starting_fitness": tier_metrics(c, panels[panel])} for panel, c in merged.items()}
                per_temperature[f"{temperature:g}"] = {**per_panel, "aggregate": aggregate(per_panel)}
            if len(per_temperature) == len(ev["temperatures"]):
                out[scope][p["policy"]] = {"family": p["family"], "direction": p["direction"], "multiplier": p["multiplier"], "z_sha256": p["z_sha256"], "temperatures": per_temperature}
    for table in out.values():
        for entry in table.values():
            for t, scopes in entry["temperatures"].items():
                for scope, m in scopes.items():
                    for label, name in reference.items():
                        base = table.get(name, {}).get("temperatures", {}).get(t, {}).get(scope) if name else None
                        m[f"change_from_the_{label}"] = m["mean_positive_improvement"] - base["mean_positive_improvement"] if base else None
    return out


# ---------------------------------------------------------------- outputs


def write_outputs(out_dir: Path, root: Path = ROOT) -> dict:
    """``extrapolation.json`` and ``report.md`` from ``run.json``, the stored observations, the journal and the ledger. No model, no oracle call."""
    out_dir = Path(out_dir)
    state = read_json(out_dir / "run.json")
    config = state["config"]
    panels = val.load_panels(config, root)
    policies = state["policies"]
    plan, rows = unit_plan(config, policies), val.read_rows(out_dir)
    scheduled = scheduled_attempts(config, policies)
    done = [u for u in plan if u["unit"] in rows]
    by_stream = {stream: {"units": sum(u["stage"] == stream for u in plan), "units_done": sum(u["stage"] == stream for u in done),
                          "attempts": sum(u["attempts"] for u in plan if u["stage"] == stream), "attempts_done": sum(u["attempts"] for u in done if u["stage"] == stream),
                          "generation_seconds": round(sum(rows[u["unit"]]["seconds"] for u in done if u["stage"] == stream), 1),
                          "scoring_seconds": round(sum(rows[u["unit"]]["scoring_seconds"] for u in done if u["stage"] == stream), 1)} for stream in config["evaluation"]["seed_streams"]}
    sessions = state["sessions"]
    closed = [s for s in sessions if "ended_utc" in s]
    result = {
        "run": state["run"], "config_name": config["name"], "kind": config["kind"], "config_file": state["config_file"], "config_sha256": state["config_sha256"], "config": config,
        "panels": state["panels"], "candidates": state["candidates"], "source": state["source"], "random_directions": state["random_directions"],
        "policies": [{k: p[k] for k in ("policy", "family", "direction", "multiplier", "z_sha256", "rms_of_z")} for p in policies], "parameters": state["parameters"],
        "schedule": {"nominal": scheduled, "physical": {"total": sum(u["attempts"] for u in plan)},
                     "note": "no two candidates share coordinates: the nominal and the physical attempts are the same"},
        "finished": len(done) == len(plan), "by_stream": by_stream,
        "accounting": {"generation_attempts": sum(u["attempts"] for u in done), "oracle": val.ledger_counters(out_dir / LEDGER),
                       "generation_seconds": round(sum(v["generation_seconds"] for v in by_stream.values()), 1),
                       "note": "the diagnostic's own ledger: no label of it enters an optimization archive"},
        "metrics": all_metrics(config, rows, plan, policies, panels),
        "oracle": state["oracle"], "sessions": sessions, "device": state["device"], "packages": state["packages"], "numerics": state["numerics"], "git": state["git"],
        "created_utc": state["created_utc"],
        "checks": {**state["parameters"]["checks"], **(closed[-1].get("checks", {}) if closed else {}), "every_session_closed": len(closed) == len(sessions),
                   "sessions_that_ended_without_their_integrity_checks": len(sessions) - len(closed)},
    }
    if (out_dir / JOURNAL).exists():
        ledger = read_jsonl(out_dir / LEDGER) if (out_dir / LEDGER).exists() else []
        result["reconciliation"] = reconcile(read_units(out_dir / JOURNAL), ledger, val.logical_units(out_dir), scheduled_attempts=sum(u["attempts"] for u in plan))
        result["checks"].update({f"reconciliation_{k}": v for k, v in result["reconciliation"]["checks"].items()})
    write_json(out_dir / RESULT, result)
    with (out_dir / "report.md").open("w", encoding="utf-8", newline="\n") as f:
        f.write(render_report(result))
    return result


def x1000(value: "float | None", signed: bool = False) -> str:
    return "n/a" if value is None else format(1000 * value, "+.3f" if signed else ".3f")


def render_report(result: dict) -> str:
    config, ev = result["config"], result["config"]["evaluation"]
    temps = [f"{t:g}" for t in ev["temperatures"]]
    first, source, s = temps[0], result["source"], result["schedule"]
    lines = [f"# M4D-V7, part A: the learned displacement extrapolated, `{result['run']}` ({'integration test' if result['kind'] == 'integration_test' else 'diagnostic'})", "",
             f"Configuration `{result['config_file']}` (SHA-256 `{result['config_sha256'][:16]}`). Written by `scripts/es_v7_extrapolation.py`. Candidates `{config['candidates']['file']}`"
             f" (SHA-256 `{config['candidates']['sha256'][:16]}`): multiples of the mean arm {source['arm']} of `{source['folder']}` committed after round {source['round']}"
             f" (coordinate RMS {source['rms_of_z']:.4f}) and of {len(result['random_directions'])} random directions of the same coordinate RMS, each built from the SFT adapter."
             " **A fixed-policy diagnostic of one trajectory's direction: nothing is trained and no candidate is an input of a run.**", "",
             f"- Panels `{config['panels']['file']}`: V-E and V-M of M4D-V5, {config['panels']['prompts_per_panel']} prompts each; development-monitoring panels that M4D-V5 and V6 already"
             " used, not a new confirmatory set.",
             f"- {ev['replicates']} decoding replicates of {ev['candidates_per_prompt']} candidates per prompt at T = {', '.join(temps)} under each of two seed streams"
             f" ({', '.join(ev['seed_streams'])}); every candidate is decoded under the same random numbers.",
             "- Reward: mean positive improvement, `max(0, f(y) - f(x))`, 0 for unparseable or infeasible outputs, over all scheduled attempts. The aggregate is the equally weighted"
             " mean of the two panels. The random candidates match the learned ones in coordinate RMS, not in effective weight change (both are in the table).",
             f"- Scheduled attempts: {s['nominal']['learned']:,} (learned) + {s['nominal']['random']:,} (random) = {s['nominal']['total']:,}.", "",
             "**Complete.**" if result["finished"] else "**INCOMPLETE:** not every unit is made yet; the tables hold the candidates that are complete.", "",
             "Intervals, contrasts and figures are the analysis's (`scripts/es_v7_analysis.py`); this report holds the point values.", ""]
    parameters = result["parameters"]["policies"]
    for scope, title in (("both", "Both seed streams"), *((stream, f"Seed stream `{stream}`") for stream in ev["seed_streams"])):
        table = result["metrics"].get(scope, {})
        lines += [f"## {title}", "", "Reward columns are mean positive improvement x1000; the change is against the original (multiplier 1) at T = " + first + ".", "",
                  "| Policy | Multiplier | Coordinate RMS | Effective weight change % | " + " | ".join(f"Reward, T = {t}" for t in temps) + f" | Change vs original | V-E, T = {first} | "
                  f"V-M, T = {first} | Improving attempts % | Improvement given success | Copies % | Feasible % | Parse % | Hamming | Distinct improving |",
                  "|" + "---|" * (13 + len(temps))]
        for name, entry in table.items():
            t0 = entry["temperatures"][first]
            a, p = t0["aggregate"], parameters[name]
            distance = a["mean_hamming_from_the_prompt"]
            lines.append(f"| {name} | {entry['multiplier']:g} | {p['rms_of_z']:.4f} | {100 * p['relative_effective_update_change']:.1f} | "
                         + " | ".join(x1000(entry["temperatures"][t]["aggregate"]["mean_positive_improvement"]) for t in temps)
                         + f" | {x1000(a['change_from_the_original'], True)} | {x1000(t0['V-E']['mean_positive_improvement'])} | {x1000(t0['V-M']['mean_positive_improvement'])} | "
                           f"{100 * a['improving_candidate_rate']:.2f} | {x1000(a['mean_improvement_given_an_improvement'])} | {100 * a['copy_rate']:.1f} | {100 * a['feasible_rate']:.1f} | "
                           f"{100 * a['parse_rate']:.1f} | {'n/a' if distance is None else format(distance, '.3f')} | {a['distinct_improving_sequences']} |")
        lines.append("")
    lines += ["## The candidate adapters", "", "| Policy | Coordinate RMS | Effective weight change % | Whole-adapter parameter change % | Smallest coefficient | Largest coefficient | "
              "Negative coefficients | Uniform-strength cosine | Adapter digest |", "|---|---|---|---|---|---|---|---|---|"]
    for name, p in parameters.items():
        cosine = p["uniform_strength_cosine"]
        lines.append(f"| {name} | {p['rms_of_z']:.4f} | {100 * p['relative_effective_update_change']:.2f} | {100 * p['relative_parameter_change_whole_adapter']:.2f} | "
                     f"{p['min_coefficient']:.3f} | {p['max_coefficient']:.3f} | {p['negative_coefficients']} | {'n/a' if cosine is None else format(cosine, '+.3f')} | "
                     f"`{p['adapter_digest'][:12]}` |")
    acc = result["accounting"]
    o = acc["oracle"] or {"oracle_calls_total": 0, "oracle_calls_unique": 0, "cache_hits": 0}
    lines += ["", "## Accounting (the diagnostic's own ledger)", "",
              f"- Generation attempts made: {acc['generation_attempts']:,}; generation seconds {acc['generation_seconds']:.0f}.",
              f"- Oracle: {o['oracle_calls_total']:,} submissions, {o['oracle_calls_unique']:,} unique evaluations, {o['cache_hits']:,} cache hits (`{result['oracle']['experiment_id']}`,"
              f" cap {result['oracle']['budget']:,}). {acc['note']}.",
              f"- {len(result['sessions'])} session(s); commit `{(result['git'].get('commit') or 'unknown')[:10]}`, tree dirty: {result['git'].get('dirty')}."]
    lines += [f"- {name.replace('_', ' ')}: {value}" for name, value in result["checks"].items() if not isinstance(value, (dict, list))]
    return "\n".join(lines) + "\n"


def compare(a_dir: Path, b_dir: Path) -> dict:
    """Are two evaluations of one configuration the same: the stored observations without their timings, the ledgers without session ids, and the measured adapters."""
    out = val.compare(a_dir, b_dir)
    a, b = (read_json(d / "run.json") for d in (a_dir, b_dir))
    out["same_candidate_adapters"] = ({k: v["adapter_digest"] for k, v in a["parameters"]["policies"].items()} == {k: v["adapter_digest"] for k, v in b["parameters"]["policies"].items()})
    out["identical"] = bool(out["identical"] and out["same_candidate_adapters"])
    return out


# ---------------------------------------------------------------- evaluation


def allowed_inputs(config: Mapping[str, Any], adapter_dir: Path, out_dir: Path, root: Path = ROOT) -> list[Path]:
    """Everything the evaluation may open under ``data/``, ``results/`` and ``checkpoints/``: the frozen panels, the candidate manifest, the SFT checkpoint and its own
    folder; of the source arm, the three files the manifest was built from (to verify them where they exist). No archive, ledger or evaluation log of any run."""
    rule = read_json(root / config["candidates"]["rule"])["source"]
    return ([root / config["panels"]["file"], root / config["panels"]["exclusions_file"], root / config["candidates"]["file"], adapter_dir.parent, SELECTED, out_dir]
            + [root / rule["folder"] / name for name in ("run.json", "checkpoint/rounds.json", rule["result"])])


def ledger_identity(config: Mapping[str, Any], adapter_hash: str) -> dict[str, Any]:
    ck = config["checkpoint"]
    return {"purpose": "es_v7_extrapolation", "name": config["name"], "kind": config["kind"], "instance_id": config["instance_id"],
            "checkpoint": {**{k: ck[k] for k in ("base_model", "revision", "run", "weights")}, "sha256": adapter_hash},
            "panels": {k: config["panels"][k] for k in ("sha256", "exclusions_sha256")}, "candidates": {k: config["candidates"][k] for k in ("sha256", "rule_sha256")},
            "evaluation": config["evaluation"], "generation": config["generation"], "seeds": config["seed"],
            "reward": {"name": "mean_positive_improvement", "infeasible_reward": config["oracle"]["infeasible_reward"]}}


def evaluate(config: dict, args: argparse.Namespace) -> int:
    checks = verify(config)
    if not checks["approved"]:
        raise SystemExit(f"configuration {config['name']} is not approved; nothing was run")
    if args.out_dir is None:
        raise SystemExit("--out-dir is required")
    out_dir = args.out_dir.resolve()
    run_path = out_dir / "run.json"
    deadline = val.soft_deadline(args, time.time())
    if args.resume:
        if not run_path.exists():
            raise SystemExit(f"{recorded_path(out_dir)} holds no evaluation to resume")
        state = read_json(run_path)
        if not same_configuration(state["config"], config):
            raise SystemExit("the folder was started with another configuration; an evaluation is resumed with its own")
    elif out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{recorded_path(out_dir)} already holds files; use a new folder, or --resume")
    if deterministic(config):
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    audit = InputAudit().install()

    import torch

    from llome_es.es.sampling import base_weights_digest, generate_parsed
    from llome_es.oracle import TrackedOracle, fingerprint_config, load_f2
    from llome_es.sft.training import file_sha256, weights_file

    if deterministic(config):
        torch.use_deterministic_algorithms(True)
    if config.get("numerics", {}).get("disable_tf32", False):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    started = time.perf_counter()
    ck = config["checkpoint"]
    adapter_dir = (ROOT / "checkpoints" / "sft" / ck["run"] / ck["weights"]).resolve()
    audit.allow(*allowed_inputs(config, adapter_dir, out_dir))
    panels = val.load_panels(config)
    policies, document = load_candidates(config)
    source = read_json(ROOT / config["candidates"]["rule"])["source"]
    source_file = ROOT / source["folder"] / "checkpoint" / "rounds.json"
    source_hash = sha256(source_file) if source_file.exists() else None
    if source_hash is not None and source_hash != source["rounds_json_sha256"]:
        raise SystemExit(f"{source['folder']}/checkpoint/rounds.json is not the file the candidates were built from")
    loaded = load_model(config)
    model, tokenizer, space, device, gpu, adapter_hash = (loaded[k] for k in ("model", "tokenizer", "space", "device", "gpu", "adapter_hash"))
    if config.get("manifest") is not None:
        mismatches = manifest_mismatches(config["manifest"], {"device": gpu, "packages": loaded["packages"], "numerics": loaded["numerics"]})
        if mismatches:
            raise SystemExit("this machine is not the one the configuration's manifest describes; nothing was run:\n  " + "\n  ".join(mismatches))
    base_digest = base_weights_digest(model)
    measured = measure(model, space, policies, document)
    failed = [name for name, value in measured["checks"].items() if value is False]
    if failed:
        raise SystemExit(f"the candidate adapters fail their checks; nothing was generated: {failed}")
    ledger_config = ledger_identity(config, adapter_hash)
    experiment = out_dir.name if out_dir.name.startswith(NAME) else f"{NAME}-{out_dir.name}"
    oracle_block = {"experiment_id": experiment, "config_fingerprint": fingerprint_config(ledger_config), "ledger": LEDGER, "budget": config["oracle"]["budget"],
                    "infeasible_reward": config["oracle"]["infeasible_reward"]}
    session = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "resumed": bool(args.resume), "command": recorded_command(sys.argv),
               "git": session_git(out_dir, run_with=[]), "device": gpu, "process_id": os.getpid(), "soft_deadline_epoch": deadline, "stop_after_units": args.stop_after_units,
               "candidate_adapter_digests": {name: row["adapter_digest"] for name, row in measured["policies"].items()}}
    if args.resume:
        if (state["oracle"] != oracle_block or [p["z_sha256"] for p in state["policies"]] != [p["z_sha256"] for p in policies]
                or {k: v["adapter_digest"] for k, v in state["parameters"]["policies"].items()} != session["candidate_adapter_digests"]):
            raise SystemExit("the folder's record names another ledger identity or other candidates than this session would use; nothing was run")
        heartbeat = left_behind(out_dir)
        for i, s in enumerate(state["sessions"]):
            if "ended_utc" not in s and not s.get("aborted"):
                s["aborted"] = aborted_record(heartbeat if heartbeat is not None and heartbeat.get("session") == i else {})
        state["sessions"].append(session)
    else:
        state = {"run": out_dir.name, "config_name": config["name"], "kind": config["kind"], "config": config, "config_file": recorded_path(args.config),
                 "config_sha256": sha256(args.config), "panels": {k: config["panels"][k] for k in ("file", "sha256", "exclusions_file", "exclusions_sha256")},
                 "candidates": dict(config["candidates"]), "source": document["source"], "random_directions": document["random_directions"], "policies": policies,
                 "parameters": measured, "oracle": oracle_block, "device": {"type": device.type, "name": gpu}, "packages": loaded["packages"], "numerics": loaded["numerics"],
                 "git": session["git"], "created_utc": session["started_utc"], "sessions": [session]}
    out_dir.mkdir(parents=True, exist_ok=True)
    tracked = TrackedOracle(load_f2(), infeasible_reward=config["oracle"]["infeasible_reward"], budget=config["oracle"]["budget"], ledger_path=out_dir / LEDGER,
                            resume=args.resume, experiment_id=experiment, config=ledger_config)
    session["oracle_session"] = tracked.session_id
    write_json(run_path, state)
    journal = SessionJournal(out_dir, session=len(state["sessions"]) - 1, oracle_session=tracked.session_id, deadline=deadline)
    sampler = ResourceSampler().start()
    warm = [p["prompt"] for p in panels[PANELS[0]][:4]]
    generate_parsed(model, tokenizer, warm, k=2, temperature=1.0, seed=0, batch_prompts=4, max_new_tokens=8)  # warm-up; the decoding seed is set before every unit
    audit.guard()

    plan = unit_plan(config, policies)
    stopped, soft, work = None, False, {}
    try:
        work = val.run_units(config, panels, policies, out_dir, model, tokenizer, space, tracked, journal=journal, stop_after_units=args.stop_after_units,
                             log=lambda message: print(message, flush=True), plan=plan)
    except SoftStop as reason:
        stopped, soft = str(reason), True
    except Stopped as reason:
        stopped = str(reason)
    rows = val.read_rows(out_dir)
    seeds_by_key: dict[tuple, set] = {}
    for row in rows.values():
        seeds_by_key.setdefault((row["stage"], row["panel"], row["temperature_index"], row["replicate"], row["chunk"]), set()).add(row["decoding_seed"])
    closing = {"sft_adapter_in_the_model_bit_for_bit_at_the_end": bool(space.is_restored()), "base_weights_unchanged": base_weights_digest(model) == base_digest,
               "adapter_file_unchanged": file_sha256(weights_file(adapter_dir)) == adapter_hash,
               "candidate_manifest_unchanged": sha256(ROOT / config["candidates"]["file"]) == config["candidates"]["sha256"],
               "source_checkpoint_unchanged": None if source_hash is None else sha256(source_file) == source_hash,
               "every_candidate_decoded_under_the_same_seeds": all(len(v) == 1 for v in seeds_by_key.values()),
               "seeds_are_the_scheduled_ones": all(row["decoding_seed"] == decoding_seed(config, row["stage"], PANELS.index(row["panel"]), row["temperature_index"], row["replicate"],
                                                                                           row["chunk"]) for row in rows.values()),
               "no_file_outside_the_evaluations_inputs": not audit.violations()}
    journal.close("soft_stopped" if soft else "closed", closing)
    session.update(ended_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), stopped=stopped, soft_stop=soft, work=work, wall_seconds=round(time.perf_counter() - started, 1),
                   tracked_oracle=tracked.counters(), checks=closing, resources=sampler.stop())
    write_json(run_path, state)
    result = write_outputs(out_dir)
    audit.guard()
    if stopped:
        print(f"{stopped}; continue with --resume")
        return SOFT_STOP_EXIT if soft else 0
    bad = [name for name, value in result["checks"].items() if value is False]
    print(f"finished: {len(rows)} units, {tracked.counters()['oracle_calls_unique']:,} unique oracle evaluations; wrote {recorded_path(out_dir / RESULT)} and report.md"
          f" (finished: {result['finished']})" + (f"; FAILED CHECKS: {bad}" if bad else ""))
    return 1 if bad else 0  # a failed integrity check ends the job with an error: nothing that depends on this diagnostic's integrity follows it in a session


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("folders", nargs="*", type=Path, help="compare: the two result folders")
    p.add_argument("--config", type=Path, help="the evaluation's configuration (check, parameters, evaluate)")
    p.add_argument("--rule", type=Path, help="the rule of the candidates (freeze, check-candidates)")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-after-units", type=int, metavar="N", help="stop on purpose after this process has made N units (to test resumption)")
    p.add_argument("--soft-deadline", type=float, metavar="EPOCH", help=f"end the session between two units before this time (default: ${val.ENV_DEADLINE})")
    p.add_argument("--time-limit-minutes", type=float, metavar="M")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.stage in ("freeze", "check-candidates"):
        if args.rule is None:
            raise SystemExit("--rule is required")
        rule = read_json(args.rule)
        if args.stage == "freeze":
            return freeze(rule)
        out = check_candidates(rule)
        print(json.dumps(out, indent=2))
        return 0 if all(v for v in out.values() if isinstance(v, bool)) else 1
    if args.stage == "compare":
        if len(args.folders) != 2:
            raise SystemExit("compare takes two result folders")
        out = compare(*(f.resolve() for f in args.folders))
        out.update(git=git_state(), command=recorded_command(sys.argv))
        write_json(args.folders[1].resolve() / "resume_check.json", out)
        print(json.dumps(out, indent=2))
        return 0 if out["identical"] else 1
    if args.stage == "summary":
        if args.out_dir is None:
            raise SystemExit("--out-dir is required")
        result = write_outputs(args.out_dir.resolve())
        print(f"wrote {recorded_path(args.out_dir.resolve() / RESULT)} and report.md (finished: {result['finished']})")
        return 0
    if args.config is None:
        raise SystemExit("--config is required")
    config = read_json(args.config)
    if args.stage == "check":
        out = verify(config)
        print(json.dumps(out, indent=2))
        print("configuration verified; nothing was run" + ("" if out["approved"] else "; this configuration is NOT approved and cannot be run"))
        return 0
    if args.stage == "parameters":
        out = parameters(config)
        print(json.dumps(out, indent=2))
        return 0 if all(v for v in out["checks"].values() if isinstance(v, bool)) else 1
    return evaluate(config, args)


if __name__ == "__main__":
    raise SystemExit(main())
