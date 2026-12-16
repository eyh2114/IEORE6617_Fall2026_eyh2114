#!/usr/bin/env python
"""M5: the learned exploration distributions of the adaptive diagonal Gaussian ES arms on the fixed validation panels.

    python scripts/es_adaptive_distribution.py --config configs/es/m5_adaptive_distribution.json check                       # CPU: configuration, panels, schedule, seeds; the arms' states where they exist
    python scripts/es_adaptive_distribution.py --config CONFIG evaluate --out-dir results/es/<folder> [--resume] [--stop-after-units N] [--soft-deadline EPOCH | --time-limit-minutes M]   # GPU
    python scripts/es_adaptive_distribution.py summary --out-dir results/es/<folder>                                         # CPU: distribution.json and report.md from the stored observations
    python scripts/es_adaptive_distribution.py compare results/es/<run> results/es/<the same run, interrupted and resumed>

**What is measured.** The adaptive loop optimizes ``F(mu, l) = E_eps[J(mu +
sigma exp(l) eps)]``; the validation evaluator (``scripts/es_v5_validation.py``)
measures ``J(mu)``. This evaluator estimates ``F`` on the two frozen validation
panels of M4D-V5 for a fixed list of cells, each a saved mean of one arm with
one diagonal covariance:

    isotropic       s = 1                    the original sigma
    learned         s = exp(l)               the scales the arm committed after that round
    matched_trace   s = RMS(exp(l)) * 1      isotropic with the trace of the learned covariance (sigma_eff = sigma RMS(s))

at the checkpoints of the configuration (a round and a number of directions
each). Every cell is evaluated with the same standardized Gaussian directions
``eps_i`` (a seed stream of this study, independent of every direction an arm
drew; the directions of a checkpoint with fewer are the first of the one with
more), both signs of each, one candidate per prompt, and the decoding seed of
a unit is a function of the direction, the panel, the temperature and the
block only: the two signs of a pair and all cells are decoded under the same
random numbers. A candidate is a vector of coordinates ``mu +- sigma (s *
eps)``, computed as the loop computes its population; the adapter it stands
for is built from the immutable SFT adapter by the search space's
``candidate(z)`` and gone when the block ends.

**Uncertainty.** A contrast of two cells is the mean of ``D[i, p]``, the
difference of the two cells' rewards of direction ``i`` (the mean of its two
signs) on prompt ``p``. Reported: the direction-level contrasts ``d_i``; a
bootstrap that resamples whole antithetic pairs (the two signs stay
together); a bootstrap over prompts, stratified by panel, conditional on the
directions; a bootstrap that resamples both; and the variance components of
the two-way layout. None of them covers the variability between optimization
trajectories: every arm is one trajectory.

Every evaluation goes through ``llome_es.es.evaluator.evaluate_model`` on a
ledger of its own. The units, the observation log, the sessions, the soft
time limit (exit code 75) and the reconciliation are those of the validation
evaluator, whose functions this script calls. Nothing here is an input of an
optimization run: no arm can open this folder, no label of it enters an
archive, no candidate adapter is saved. The confirmatory prompts are not read.
"""

from __future__ import annotations

import argparse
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
import es_v7_extrapolation as ext  # noqa: E402
from es_v5_validation import PANELS, SEED_RULE, read_json, seed_of, write_json  # noqa: E402
from evaluate_sft_checkpoints import git_state, read_jsonl, sha256  # noqa: E402
from iterative_es import SELECTED, verify_checkpoint  # noqa: E402
from run_marge import deterministic, InputAudit, manifest_mismatches, same_configuration, session_git  # noqa: E402
from validate_marge_loss import recorded_command, recorded_path  # noqa: E402

from llome_es.es.iterative_v2 import Stopped  # noqa: E402
from llome_es.es.session_journal import JOURNAL, ResourceSampler, SessionJournal, SoftStop, aborted_record, left_behind, read_units, reconcile  # noqa: E402

STAGES = ("check", "evaluate", "summary", "compare")
STREAMS = ("direction", "decoding", "analysis")
SCALES = ("isotropic", "learned", "matched_trace")
STAGE = "distribution"  # the stage name of every unit (the validation evaluator's field)
RESULT, LEDGER, EVALS, CANDIDATES = "distribution.json", "ledger.jsonl", "evals.jsonl", "candidates.jsonl"
NAME = "m5-adaptive-distribution"
SOFT_STOP_EXIT = 75
EVALUATOR_VERSION = 1
#: How far a recomputed candidate may be from the stored one (a resume on another machine: ``exp`` is not bit-reproducible between machines; rounding is 1e-16).
REBUILD_TOLERANCE = 1e-12
#: How far a trace may be from the one it is constructed to have.
TRACE_TOLERANCE = 1e-12
INTERVAL = (2.5, 97.5)


# ---------------------------------------------------------------- the schedule


def direction_seed(config: Mapping[str, Any], i: int) -> int:
    """The seed of standardized direction ``i``. Neither the checkpoint nor the cell enters: every cell at every checkpoint sees the same directions."""
    return seed_of(config["seed"], "direction", i)


def decoding_seed(config: Mapping[str, Any], i: int, panel: int, temperature: int, chunk: int) -> int:
    """The decoding seed of one unit: the direction, the panel, the temperature and the block. Neither the sign, the cell nor the checkpoint enters."""
    return seed_of(config["seed"], "decoding", i, panel, temperature, chunk)


def checkpoints(config: Mapping[str, Any]) -> list[dict]:
    return sorted(({"round": int(c["round"]), "directions": int(c["directions"])} for c in config["checkpoints"]), key=lambda c: c["round"])


def scheduled_attempts(config: Mapping[str, Any]) -> dict[str, Any]:
    ev = config["evaluation"]
    per_model = len(PANELS) * config["panels"]["prompts_per_panel"] * len(ev["temperatures"]) * ev["candidates_per_prompt"]
    by_round = {str(c["round"]): len(config["cells"]) * 2 * c["directions"] * per_model for c in checkpoints(config)}
    return {"per_perturbed_model": per_model, "cells": len(config["cells"]), "by_checkpoint": by_round, "total": sum(by_round.values())}


def policy_name(round_: int, cell: str, i: int, sign: int) -> str:
    return f"r{round_}/{cell}/d{i:03d}{'+' if sign > 0 else '-'}"


def unit_plan(config: Mapping[str, Any], candidates: Sequence[Mapping[str, Any]]) -> list[dict]:
    """Every unit of work in order (checkpoint, direction, cell, sign, panel, temperature, block). Two candidates with the same coordinates on the same direction are one
    unit (cells whose scales coincide, a state that did not move between two checkpoints): they would be decoded under the same seed and give the same outputs."""
    ev = config["evaluation"]
    chunks = config["panels"]["prompts_per_panel"] // ev["chunk"]
    distinct: dict[tuple, list[str]] = {}
    for c in candidates:
        distinct.setdefault((c["direction"], c["z_sha256"]), []).append(c["policy"])
    plan = []
    for (i, digest), names in distinct.items():
        for p, panel in enumerate(PANELS):
            for k, temperature in enumerate(ev["temperatures"]):
                for c in range(chunks):
                    plan.append({"unit": f"d{i:03d}-{digest}-p{p}-t{k}-c{c}", "stage": STAGE, "z_sha256": digest, "policies": names, "panel": panel, "panel_index": p,
                                 "temperature": temperature, "temperature_index": k, "replicate": 0, "chunk": c, "direction": i,
                                 "decoding_seed": decoding_seed(config, i, p, k, c), "attempts": ev["chunk"] * ev["candidates_per_prompt"]})
    return plan


def seed_schedule(config: Mapping[str, Any]) -> dict[tuple, int]:
    ev = config["evaluation"]
    chunks = config["panels"]["prompts_per_panel"] // ev["chunk"]
    m = max(c["directions"] for c in checkpoints(config))
    out = {("direction", i): direction_seed(config, i) for i in range(m)}
    out.update({("decoding", i, p, k, c): decoding_seed(config, i, p, k, c) for i in range(m) for p in range(len(PANELS)) for k in range(len(ev["temperatures"])) for c in range(chunks)})
    return out


# ---------------------------------------------------------------- the arms' saved states


def arm_settings(config: Mapping[str, Any], root: Path = ROOT) -> dict[str, Any]:
    """The settings of every arm, from the configuration this evaluation pins."""
    from llome_es.es.iterative_adaptive import DISTRIBUTION
    from llome_es.es.iterative_m6 import settings_class

    out = {}
    last = max(c["round"] for c in checkpoints(config))
    for label, arm in config["arms"].items():
        if sha256(root / arm["config"]) != arm["config_sha256"]:
            raise SystemExit(f"{arm['config']} is not the configuration this evaluation pins")
        arm_config = read_json(root / arm["config"])
        if arm_config.get("perturbation", {}).get("distribution") != DISTRIBUTION:
            raise SystemExit(f"{arm['config']} is not an arm of the diagonal Gaussian loop")
        settings = settings_class(arm_config).from_config(arm_config)  # the adaptive loop's settings, or those of M6 for an arm with a reward_evaluation block
        if (settings.label != label or settings.rounds < last or settings.sigma != config["sigma"] or arm_config["parameterization"]["dim"] != config["parameterization"]["dim"]
                or arm_config["validation_exclusions"]["sha256"] != config["panels"]["exclusions_sha256"]):
            raise SystemExit(f"{arm['config']} is not arm {label} with sigma {config['sigma']} and at least {last} rounds that holds back these panels")
        out[label] = (arm_config, settings)
    return out


def states_available(config: Mapping[str, Any], root: Path = ROOT) -> bool:
    return all((root / arm["folder"] / name).exists() for arm in config["arms"].values() for name in ("run.json", "checkpoint/rounds.json"))


def load_states(config: Mapping[str, Any], root: Path = ROOT) -> tuple[dict[str, dict[int, dict]], dict[str, str]]:
    """Per arm and checkpoint round: the mean and the log-scales the arm committed after that round, from ``checkpoint/rounds.json`` (verified by the mean's recorded
    hash). Returns the states and the hashes of the files read. Read-only."""
    import torch

    from llome_es.es.iterative_v2 import vector_sha256

    dimension = config["parameterization"]["dim"]
    wanted = [c["round"] for c in checkpoints(config)]
    states: dict[str, dict[int, dict]] = {}
    files: dict[str, str] = {}
    for label, arm in config["arms"].items():
        folder = root / arm["folder"]
        for name in ("run.json", "checkpoint/rounds.json"):
            if not (folder / name).exists():
                raise SystemExit(f"{arm['folder']}/{name} does not exist: the distributions are evaluated after the arms have committed round {max(wanted)}")
            files[f"{arm['folder']}/{name}"] = sha256(folder / name)
        state = read_json(folder / "run.json")
        if state["config_sha256"] != arm["config_sha256"] or state["label"] != label:
            raise SystemExit(f"{arm['folder']} is not arm {label} made with the configuration this evaluation pins")
        saved = {r["round"]: r for r in read_json(folder / "checkpoint" / "rounds.json")}
        states[label] = {}
        for t in wanted:
            if t not in saved:
                raise SystemExit(f"{arm['folder']} has not committed round {t}")
            z = [float(v) for v in saved[t]["z"]]
            l = [float(v) for v in saved[t]["distribution"]["log_scale_after"]]
            if len(z) != dimension or len(l) != dimension or vector_sha256(torch.tensor(z, dtype=torch.float64)) != saved[t]["z_sha256"]:
                raise SystemExit(f"{arm['folder']}: the state saved after round {t} does not have its recorded hash or dimension")
            if not all(math.isfinite(v) for v in z + l):
                raise SystemExit(f"{arm['folder']}: the state saved after round {t} is not finite")
            states[label][t] = {"z": z, "z_sha256": saved[t]["z_sha256"], "log_scale": l, "log_scale_sha256": vector_sha256(torch.tensor(l, dtype=torch.float64))}
    return states, files


def cell_scale(kind: str, log_scale: Sequence[float]):
    """The relative standard deviations of a cell (float64 tensor): ones, ``exp(l)`` as the loop computes it, or the constant ``RMS(exp(l))``."""
    import torch

    l = torch.tensor([float(v) for v in log_scale], dtype=torch.float64)
    if kind == "isotropic":
        return torch.ones_like(l)
    s = torch.exp(l)
    if kind == "learned":
        return s
    if kind == "matched_trace":
        return torch.full_like(l, float(torch.sqrt(torch.mean(s * s))))
    raise SystemExit(f"a cell's scales are one of {SCALES}, not {kind!r}")


def build_candidates(config: Mapping[str, Any], states: Mapping[str, Mapping[int, Mapping]]) -> tuple[list[dict], dict[str, dict]]:
    """Every candidate ``mu +- sigma (s * eps_i)`` in the plan's order, and what each cell is. The arithmetic is the loop's (``mean + sign * distribution.offset(eps)``)."""
    import torch

    from llome_es.es.iterative_v2 import vector_sha256
    from llome_es.es.parameterization import sample_z

    sigma, dimension = float(config["sigma"]), config["parameterization"]["dim"]
    m = max(c["directions"] for c in checkpoints(config))
    eps = [sample_z(dimension, direction_seed(config, i)) for i in range(m)]
    candidates: list[dict] = []
    cells: dict[str, dict] = {}
    for ck in checkpoints(config):
        t = ck["round"]
        cells[str(t)] = {}
        scales = {}
        for cell in config["cells"]:
            state = states[cell["arm"]][t]
            s = cell_scale(cell["scales"], state["log_scale"])
            scales[cell["cell"]] = s
            learned = torch.exp(torch.tensor(state["log_scale"], dtype=torch.float64))
            cells[str(t)][cell["cell"]] = {
                "arm": cell["arm"], "scales": cell["scales"], "round": t, "directions": ck["directions"], "mean_z_sha256": state["z_sha256"], "log_scale_sha256": state["log_scale_sha256"],
                "mean_rms": float(torch.sqrt(torch.mean(torch.tensor(state["z"], dtype=torch.float64) ** 2))), "scale": [float(v) for v in s],
                "scale_min": float(s.min()), "scale_median": float(s.median()), "scale_max": float(s.max()), "scale_rms": float(torch.sqrt(torch.mean(s * s))),
                "sigma_eff": sigma * float(torch.sqrt(torch.mean(s * s))), "trace_over_isotropic": float(torch.mean(s * s)),
                "condition_number": float((s.max() / s.min()) ** 2), "log_scale_rms_of_the_arm": float(torch.sqrt(torch.mean(torch.log(learned) ** 2))),
                "trace_over_isotropic_of_the_arms_learned_scales": float(torch.mean(learned * learned))}
        for i in range(ck["directions"]):
            for cell in config["cells"]:
                mean = torch.tensor(states[cell["arm"]][t]["z"], dtype=torch.float64)
                offset = sigma * (scales[cell["cell"]] * eps[i])
                for sign in (1, -1):
                    z = mean + sign * offset
                    candidates.append({"policy": policy_name(t, cell["cell"], i, sign), "round": t, "cell": cell["cell"], "arm": cell["arm"], "direction": i, "sign": sign,
                                       "z": [float(v) for v in z], "z_sha256": vector_sha256(z)})
    return candidates, cells


def candidate_checks(config: Mapping[str, Any], candidates: Sequence[Mapping], cells: Mapping[str, Mapping], states: Mapping[str, Mapping[int, Mapping]],
                     settings: Mapping[str, tuple]) -> dict[str, Any]:
    """What the candidates must satisfy by construction. No model."""
    z = {c["policy"]: np.asarray(c["z"], dtype=np.float64) for c in candidates}
    symmetric, largest = True, 0.0
    for c in candidates:
        if c["sign"] > 0:
            mean = np.asarray(states[c["arm"]][c["round"]]["z"])
            gap = float(np.abs((z[c["policy"]] + z[policy_name(c["round"], c["cell"], c["direction"], -1)]) / 2 - mean).max())
            largest = max(largest, gap)
            symmetric &= gap <= 1e-12
    by_kind = {kind: [v for per_round in cells.values() for v in per_round.values() if v["scales"] == kind] for kind in SCALES}
    held = [label for label, (_, s) in settings.items() if s.normalize_covariance_trace]
    fixed = [label for label, (_, s) in settings.items() if not s.learn_covariance]
    nominal = scheduled_attempts(config)
    return {
        "every_candidate_is_finite": all(np.isfinite(v).all() for v in z.values()),
        "the_two_signs_of_a_pair_are_symmetric_about_the_arms_mean": symmetric, "largest_asymmetry": largest,
        "isotropic_cells_have_the_original_sigma": all(v["scale_min"] == 1.0 and v["scale_max"] == 1.0 for v in by_kind["isotropic"]),
        "matched_trace_cells_have_the_trace_of_the_learned_scales": all(abs(v["trace_over_isotropic"] - v["trace_over_isotropic_of_the_arms_learned_scales"])
                                                                       <= TRACE_TOLERANCE * v["trace_over_isotropic_of_the_arms_learned_scales"] for v in by_kind["matched_trace"]),
        "matched_trace_cells_are_isotropic": all(v["scale_min"] == v["scale_max"] for v in by_kind["matched_trace"]),
        "the_normalized_arms_learned_scales_have_the_isotropic_trace": all(abs(v["trace_over_isotropic"] - 1.0) <= 1e-9 for per_round in cells.values() for v in per_round.values()
                                                                          if v["arm"] in held and v["scales"] == "learned"),
        "an_arm_without_covariance_learning_has_zero_log_scales": all(not any(states[label][t]["log_scale"]) for label in fixed for t in states[label]),
        "candidates_are_those_of_the_schedule": len(candidates) == sum(len(config["cells"]) * 2 * c["directions"] for c in checkpoints(config)),
        "distinct_candidates": len({(c["direction"], c["z_sha256"]) for c in candidates}), "candidates": len(candidates),
        "nominal_attempts_are_the_configurations": nominal == config["scheduled_generation_attempts"],
    }


def without_z(candidates: Sequence[Mapping]) -> list[dict]:
    return [{k: v for k, v in c.items() if k != "z"} for c in candidates]


def write_candidates(path: Path, candidates: Sequence[Mapping]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for c in candidates:
            f.write(json.dumps(c, allow_nan=False) + "\n")


def read_candidates(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_bytes().split(b"\n") if line]


# ---------------------------------------------------------------- verification


def other_seeds(config: Mapping[str, Any], root: Path = ROOT) -> tuple[set[int], set[int]]:
    """Every seed and master seed this study's streams must be independent of: the arms it evaluates, the earlier arms, and the fixed-panel evaluations."""
    from llome_es.es.iterative_m6 import settings_class
    from llome_es.es.iterative_v5 import V5Settings

    seeds: set[int] = set()
    masters: set[int] = set()
    for kind in ("arms", "evaluations"):
        for entry in config["independent_of"][kind]:
            if sha256(root / entry["config"]) != entry["sha256"]:
                raise SystemExit(f"{entry['config']} is not the configuration this study pins")
            other = read_json(root / entry["config"])
            if kind == "arms":
                seeds |= set((settings_class(other) or V5Settings).from_config(other).seed_schedule().values())
            else:
                schedule = val.seed_schedule(other)
                seeds |= set(schedule.values())
                for stream in other["seed"]["streams"]:
                    if stream.startswith("endpoint"):
                        seeds |= {seed_of(other["seed"], stream, *k[1:]) for k in schedule if k[0] == "endpoint"}
            masters.add(other["seed"]["master"])
    return seeds, masters


def verify(config: Mapping[str, Any], root: Path = ROOT) -> dict[str, Any]:
    """Check the configuration against the frozen panels, the arms' configurations and the schedule. No model, no oracle call; the arms' states only where they exist."""
    from llome_es.es.evaluator import DecodingConfig
    from llome_es.oracle import load_f2

    ev, g, seed = config["evaluation"], config["generation"], config["seed"]
    if seed["streams"] != list(STREAMS) or seed["rule"] != SEED_RULE:
        raise SystemExit(f"the seeds are derived by {SEED_RULE!r} over the streams {STREAMS}")
    if config["panels"]["names"] != list(PANELS) or config["panels"]["prompts_per_panel"] % ev["chunk"]:
        raise SystemExit(f"the panels are {PANELS}, in whole blocks")
    if ev["candidates_per_prompt"] != 1:
        raise SystemExit("a perturbed model writes one candidate per prompt: its reward is the reward of the model, as in the arms' populations")
    for temperature in ev["temperatures"]:
        DecodingConfig(num_candidates=ev["candidates_per_prompt"], temperature=temperature, max_new_tokens=g["max_new_tokens"], batch_prompts=g["batch_prompts"], top_p=g["top_p"],
                       top_k=g["top_k"], precision=g["precision"])
    if load_f2().instance_id != config["instance_id"]:
        raise SystemExit("the configuration names another Ehrlich instance than the benchmark")
    verify_checkpoint(config["checkpoint"])
    panels = val.load_panels(config, root)
    settings = arm_settings(config, root)
    names = [c["cell"] for c in config["cells"]]
    if len(set(names)) != len(names) or any(c["arm"] not in config["arms"] or c["scales"] not in SCALES for c in config["cells"]):
        raise SystemExit(f"every cell has its own name, an arm of this evaluation and scales of {SCALES}")
    for c in config["cells"]:
        if c["scales"] != "isotropic" and not settings[c["arm"]][1].learn_covariance:
            raise SystemExit(f"cell {c['cell']}: arm {c['arm']} learns no covariance; its only distribution is the isotropic one")
    if any(x not in names or y not in names or x == y for x, y in (c["cells"] for c in config["contrasts"])):
        raise SystemExit("a contrast names two different cells of this evaluation")
    cks = checkpoints(config)
    if len({c["round"] for c in cks}) != len(cks) or any(c["round"] < 1 or c["directions"] < 2 for c in cks):
        raise SystemExit("every checkpoint is its own round with at least two directions")
    boot = config["analysis"]["bootstrap"]
    if boot["resamples"] < 100 or boot["interval"] != list(INTERVAL):
        raise SystemExit(f"the bootstrap has at least 100 resamples and the percentile interval {INTERVAL}")
    scheduled = scheduled_attempts(config)
    if config["scheduled_generation_attempts"] != scheduled or config["oracle"]["budget"] != scheduled["total"]:
        raise SystemExit(f"the generation attempts or the oracle cap stated in the configuration are not the ones its settings give: {scheduled}")
    if not isinstance(config.get("approval", {}).get("approved"), bool):
        raise SystemExit("the configuration must say whether it is approved (approval.approved: true or false)")
    seeds = seed_schedule(config)
    others, masters = other_seeds(config, root)
    if len(set(seeds.values())) != len(seeds) or set(seeds.values()) & others or seed["master"] in masters:
        raise SystemExit("the seeds of this study must be distinct and none of them a seed of an optimization run or of a fixed-panel evaluation")
    out = {"config": config["name"], "kind": config["kind"], "approved": config["approval"]["approved"], "arms": {label: arm["config"] for label, arm in config["arms"].items()},
           "cells": names, "contrasts": [c["name"] for c in config["contrasts"]], "checkpoints": cks, "panels_match_their_hashes": True,
           "panel_prompts": {name: len(v) for name, v in panels.items()}, "temperatures": ev["temperatures"], "scheduled_generation_attempts": scheduled,
           "oracle_cap": config["oracle"]["budget"], "seeds": len(seeds), "seeds_distinct": True, "no_seed_is_a_seed_of_an_optimization_run_or_a_fixed_panel_evaluation": True,
           "seeds_compared_with": {"configurations": len(config["independent_of"]["arms"]) + len(config["independent_of"]["evaluations"]), "seeds": len(others)},
           "master_seed": seed["master"], "other_master_seeds": sorted(masters), "deterministic_algorithms": deterministic(config),
           "the_arms_states_are_on_this_machine": states_available(config, root)}
    if out["the_arms_states_are_on_this_machine"]:
        try:
            states, _ = load_states(config, root)
        except SystemExit as reason:  # arms that have not reached the last checkpoint yet: said, not an error of the configuration
            out["the_arms_states"] = str(reason)
        else:
            candidates, cells = build_candidates(config, states)
            out["candidate_checks"] = candidate_checks(config, candidates, cells, states, settings)
            out["physical_generation_attempts"] = sum(u["attempts"] for u in unit_plan(config, candidates))
    return out


# ---------------------------------------------------------------- observations and statistics


def observations(config: Mapping[str, Any], rows: Mapping[str, Mapping], plan: Sequence[Mapping], candidates: Sequence[Mapping], panels: Mapping[str, list[dict]],
                 temperature_index: int) -> "dict[tuple, dict[str, np.ndarray]] | None":
    """Per checkpoint round and cell: arrays over (direction, sign, prompt), the prompts of the panels one after the other; sign 0 is ``+``. ``None`` until every unit of
    that temperature is made."""
    per_candidate: dict[str, dict[str, np.ndarray]] = {}
    cache: dict[tuple, Any] = {}
    units_of: dict[tuple, list] = {}
    for u in plan:
        units_of.setdefault((u["direction"], u["z_sha256"]), []).append(u)
    for c in candidates:
        parts = []
        for panel in PANELS:
            key = (c["direction"], c["z_sha256"], panel)
            if key not in cache:
                cache[key] = val.cell(rows, units_of[(c["direction"], c["z_sha256"])], panels, STAGE, c["z_sha256"], panel, temperature_index)
            if cache[key] is None:
                return None
            parts.append(cache[key])
        per_candidate[c["policy"]] = {name: np.concatenate([p[name][:, 0, 0] for p in parts]) for name in ("reward", "parsed", "feasible", "copy", "hamming")}
        per_candidate[c["policy"]]["improving"] = set().union(*(p["improving"] for p in parts))
    out: dict[tuple, dict[str, np.ndarray]] = {}
    for ck in checkpoints(config):
        for cell in config["cells"]:
            block = {name: np.stack([np.stack([per_candidate[policy_name(ck["round"], cell["cell"], i, sign)][name] for sign in (1, -1)]) for i in range(ck["directions"])])
                     for name in ("reward", "parsed", "feasible", "copy", "hamming")}
            block["improving"] = set().union(*(per_candidate[policy_name(ck["round"], cell["cell"], i, sign)]["improving"] for i in range(ck["directions"]) for sign in (1, -1)))
            out[(ck["round"], cell["cell"])] = block
    return out


def strata(config: Mapping[str, Any]) -> list[np.ndarray]:
    n = config["panels"]["prompts_per_panel"]
    return [np.arange(p * n, (p + 1) * n) for p in range(len(PANELS))]


def two_way(d: np.ndarray, config: Mapping[str, Any], seed: int) -> dict[str, Any]:
    """A mean over directions (rows) and prompts (columns) with its uncertainty: per-direction values, three bootstraps (directions; prompts within their panels,
    conditional on the directions; both) and the variance components of the two-way layout. ``d`` holds one value per direction and prompt (the two signs averaged)."""
    m, n = d.shape
    resamples = config["analysis"]["bootstrap"]["resamples"]
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, m, size=(resamples, m))
    row_counts = np.zeros((resamples, m))
    np.add.at(row_counts, (np.arange(resamples)[:, None], rows), 1.0)
    column_counts = np.zeros((resamples, n))
    for block in strata(config):
        drawn = block[rng.integers(0, len(block), size=(resamples, len(block)))]
        np.add.at(column_counts, (np.arange(resamples)[:, None], drawn), 1.0)
    by_direction, by_prompt, grand = d.mean(axis=1), d.mean(axis=0), float(d.mean())
    over_directions = row_counts @ by_direction / m
    over_prompts = column_counts @ by_prompt / n
    both = ((row_counts @ d) * column_counts).sum(axis=1) / (m * n)

    def interval(values: np.ndarray) -> list[float]:
        return [float(v) for v in np.percentile(values, INTERVAL)]

    ms_direction = n * float(((by_direction - grand) ** 2).sum()) / (m - 1)
    ms_prompt = m * float(((by_prompt - grand) ** 2).sum()) / (n - 1)
    residual = d - by_direction[:, None] - by_prompt[None, :] + grand
    ms_residual = float((residual**2).sum()) / ((m - 1) * (n - 1))
    return {"estimate": grand, "directions": m, "prompts": n, "by_direction": [float(v) for v in by_direction],
            "directions_above_zero": int((by_direction > 0).sum()), "directions_below_zero": int((by_direction < 0).sum()),
            "sd_over_directions": float(by_direction.std(ddof=1)), "standard_error_directions": float(by_direction.std(ddof=1) / math.sqrt(m)),
            "standard_error_prompts": math.sqrt(ms_prompt / (m * n)), "standard_error_joint": math.sqrt(max(0.0, ms_direction + ms_prompt - ms_residual) / (m * n)),
            "interval_directions": interval(over_directions), "interval_prompts": interval(over_prompts), "interval_joint": interval(both),
            "variance_components": {"direction": max(0.0, (ms_direction - ms_residual) / n), "prompt": max(0.0, (ms_prompt - ms_residual) / m), "residual": ms_residual,
                                    "mean_square_direction": ms_direction, "mean_square_prompt": ms_prompt},
            "by_panel": {name: float(d[:, block].mean()) for name, block in zip(PANELS, strata(config))}}


def cell_metrics(block: Mapping[str, np.ndarray], config: Mapping[str, Any], seed: int) -> dict[str, Any]:
    reward = block["reward"]  # direction, sign, prompt
    positive = reward > 0
    pair_mean = reward.mean(axis=1)  # direction, prompt
    difference = reward[:, 0, :].mean(axis=1) - reward[:, 1, :].mean(axis=1)
    out = two_way(pair_mean, config, seed)
    out.update({"attempts": int(reward.size), "mean_positive_improvement": out["estimate"], "improving_candidate_rate": float(positive.mean()),
                "mean_improvement_given_an_improvement": float(reward[positive].mean()) if positive.any() else None,
                "parse_rate": float(block["parsed"].mean()), "feasible_rate": float(block["feasible"].mean()), "copy_rate": float(block["copy"].mean()),
                "mean_hamming_from_the_prompt": float(np.nanmean(block["hamming"])) if block["parsed"].any() else None,
                "distinct_improving_sequences": len(block["improving"]),
                "sd_of_the_antithetic_differences": float(difference.std(ddof=1)), "sd_of_the_pair_averages": float(pair_mean.mean(axis=1).std(ddof=1))})
    return out


def all_metrics(config: Mapping[str, Any], rows: Mapping[str, Mapping], plan: Sequence[Mapping], candidates: Sequence[Mapping], panels: Mapping[str, list[dict]]) -> dict[str, Any]:
    """Per temperature: every cell at every checkpoint, every contrast at every checkpoint, and every cell's change between checkpoints on their common directions."""
    cks = checkpoints(config)
    out: dict[str, Any] = {}
    for k, temperature in enumerate(config["evaluation"]["temperatures"]):
        obs = observations(config, rows, plan, candidates, panels, k)
        if obs is None:
            continue
        index = 0

        def seed() -> int:
            nonlocal index
            index += 1
            return seed_of(config["seed"], "analysis", k, index)

        cells = {str(ck["round"]): {c["cell"]: cell_metrics(obs[(ck["round"], c["cell"])], config, seed()) for c in config["cells"]} for ck in cks}
        contrasts = {str(ck["round"]): {} for ck in cks}
        for ck in cks:
            for c in config["contrasts"]:
                x, y = (obs[(ck["round"], name)]["reward"].mean(axis=1) for name in c["cells"])
                contrasts[str(ck["round"])][c["name"]] = {"cells": c["cells"], "measures": c["measures"], **two_way(x - y, config, seed())}
        changes = {}
        for a, b in zip(cks, cks[1:]):
            common = min(a["directions"], b["directions"])
            changes[f"{a['round']}->{b['round']}"] = {
                c["cell"]: {"common_directions": common, **two_way(obs[(b["round"], c["cell"])]["reward"][:common].mean(axis=1) - obs[(a["round"], c["cell"])]["reward"][:common].mean(axis=1),
                                                                 config, seed())} for c in config["cells"]}
        out[f"{temperature:g}"] = {"cells": cells, "contrasts": contrasts, "changes_between_checkpoints": changes}
    return out


# ---------------------------------------------------------------- outputs


def write_outputs(out_dir: Path, root: Path = ROOT) -> dict:
    """``distribution.json`` and ``report.md`` from ``run.json``, the stored observations, the journal and the ledger. No model, no oracle call."""
    out_dir = Path(out_dir)
    state = read_json(out_dir / "run.json")
    config = state["config"]
    panels = val.load_panels(config, root)
    candidates = state["policies"]
    plan, rows = unit_plan(config, candidates), val.read_rows(out_dir)
    scheduled = scheduled_attempts(config)
    done = [u for u in plan if u["unit"] in rows]
    sessions = state["sessions"]
    closed = [s for s in sessions if "ended_utc" in s]
    result = {
        "run": state["run"], "config_name": config["name"], "kind": config["kind"], "config_file": state["config_file"], "config_sha256": state["config_sha256"], "config": config,
        "evaluator_version": EVALUATOR_VERSION, "panels": state["panels"], "arms": state["arms"], "arm_files": state["arm_files"], "cells": state["cells"],
        "schedule": {"nominal": scheduled, "physical": {"total": sum(u["attempts"] for u in plan), "units": len(plan)},
                     "note": "nominal: every cell's candidates; physical: candidates with the same coordinates on the same direction are generated once"},
        "finished": len(done) == len(plan),
        "accounting": {"generation_attempts": sum(u["attempts"] for u in done), "units_done": len(done), "oracle": val.ledger_counters(out_dir / LEDGER),
                       "generation_seconds": round(sum(rows[u["unit"]]["seconds"] for u in done), 1), "scoring_seconds": round(sum(rows[u["unit"]]["scoring_seconds"] for u in done), 1),
                       "note": "the evaluation's own ledger: no label of it enters an optimization archive"},
        "metrics": all_metrics(config, rows, plan, candidates, panels),
        "oracle": state["oracle"], "sessions": sessions, "device": state["device"], "packages": state["packages"], "numerics": state["numerics"], "git": state["git"],
        "created_utc": state["created_utc"],
        "checks": {**{k: v for k, v in state["candidate_checks"].items() if isinstance(v, bool)}, **(closed[-1].get("checks", {}) if closed else {}),
                   "every_session_closed": len(closed) == len(sessions), "sessions_that_ended_without_their_integrity_checks": len(sessions) - len(closed)},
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
    return "n/a" if value is None else f"{1000 * value:+.3f}" if signed else f"{1000 * value:.3f}"


def span(pair: Sequence[float]) -> str:
    return f"[{1000 * pair[0]:+.3f}, {1000 * pair[1]:+.3f}]"


def table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header), *("| " + " | ".join(str(v) for v in row) + " |" for row in rows), ""]


def render_report(result: dict) -> str:
    config = result["config"]
    lines = [f"# {result['run']}: the exploration distributions of the adaptive ES arms on the fixed validation panels", "",
             f"Configuration `{result['config_file']}` (SHA-256 `{result['config_sha256'][:12]}`). " + ("Finished." if result["finished"] else "**Not finished: the tables hold what is made.**"),
             "", "`F(mu, s) = E_eps[J(mu + sigma s eps)]`: the mean positive-improvement reward of models drawn from a diagonal Gaussian around a saved mean, on the two frozen "
             "validation panels of M4D-V5 (equally weighted), one candidate per prompt. Every cell is evaluated with the same standardized directions, both signs of each, and "
             "the same decoding seeds. Rewards are x1000. One trajectory per arm: no interval here covers the variability between optimization runs.", "",
             "## Schedule and accounting", ""]
    nominal, physical, acc = result["schedule"]["nominal"], result["schedule"]["physical"], result["accounting"]
    oracle = acc["oracle"] or {}
    lines += table(["", "value"], [
        ["generation attempts, nominal (by checkpoint)", f"{nominal['total']:,} (" + ", ".join(f"round {r}: {n:,}" for r, n in nominal["by_checkpoint"].items()) + ")"],
        ["generation attempts, physical / made", f"{physical['total']:,} / {acc['generation_attempts']:,}"],
        ["units / made", f"{physical['units']:,} / {acc['units_done']:,}"],
        ["oracle submissions / new evaluations / cache hits", f"{oracle.get('oracle_calls_total', 0):,} / {oracle.get('oracle_calls_unique', 0):,} / {oracle.get('cache_hits', 0):,}"],
        ["generation seconds / scoring seconds", f"{acc['generation_seconds']:,} / {acc['scoring_seconds']:,}"]])
    lines += ["## The cells", ""]
    rows = []
    for t, per_round in result["cells"].items():
        for name, c in per_round.items():
            rows.append([t, name, c["arm"], c["scales"], c["directions"], f"{c['mean_rms']:.4f}", f"{c['sigma_eff']:.4f}", f"{c['scale_min']:.3f} / {c['scale_median']:.3f} / {c['scale_max']:.3f}",
                         f"{c['trace_over_isotropic']:.4f}", f"{c['condition_number']:.3f}", f"{c['log_scale_rms_of_the_arm']:.4f}"])
    lines += table(["round", "cell", "mean of arm", "scales", "directions", "RMS of the mean", "sigma_eff", "s min / median / max", "trace / isotropic", "condition number",
                    "RMS of the arm's log-scales"], rows)
    for t, m in result["metrics"].items():
        lines += [f"## Temperature {t}", "", "### Expected reward under each distribution", "",
                  "Intervals: 95% percentile bootstrap over whole antithetic direction pairs; over prompts within their panels, conditional on the directions; over both.", ""]
        rows = []
        for r, per_round in m["cells"].items():
            for name, c in per_round.items():
                rows.append([r, name, x1000(c["estimate"]), span(c["interval_directions"]), span(c["interval_prompts"]), span(c["interval_joint"]),
                             " / ".join(x1000(c["by_panel"][p]) for p in PANELS), f"{100 * c['improving_candidate_rate']:.2f}", f"{100 * c['parse_rate']:.1f}", f"{100 * c['feasible_rate']:.1f}",
                             f"{100 * c['copy_rate']:.1f}", "n/a" if c["mean_hamming_from_the_prompt"] is None else f"{c['mean_hamming_from_the_prompt']:.2f}", c["distinct_improving_sequences"]])
        lines += table(["round", "cell", "F x1000", "directions", "prompts", "both", " / ".join(PANELS), "improving %", "parsed %", "feasible %", "copies %", "Hamming", "distinct improving"], rows)
        lines += ["### Contrasts", "", "A contrast is paired on the direction, its sign, the prompt and the decoding seed. `s.e.` are x1000: over directions, over prompts, and from the "
                  "variance components of both.", ""]
        rows = []
        for r, per_round in m["contrasts"].items():
            for name, c in per_round.items():
                rows.append([r, name, c["measures"], x1000(c["estimate"], True), span(c["interval_directions"]), span(c["interval_prompts"]), span(c["interval_joint"]),
                             f"{c['directions_above_zero']} / {c['directions_below_zero']} of {c['directions']}",
                             f"{1000 * c['standard_error_directions']:.3f} / {1000 * c['standard_error_prompts']:.3f} / {1000 * c['standard_error_joint']:.3f}"])
        lines += table(["round", "contrast", "what it measures", "difference x1000", "directions", "prompts", "both", "directions above / below zero", "s.e."], rows)
        if m["changes_between_checkpoints"]:
            lines += ["### Change between checkpoints, on their common directions", ""]
            rows = [[key, name, c["common_directions"], x1000(c["estimate"], True), span(c["interval_directions"]), span(c["interval_prompts"]), span(c["interval_joint"])]
                    for key, per_cell in m["changes_between_checkpoints"].items() for name, c in per_cell.items()]
            lines += table(["rounds", "cell", "directions", "change x1000", "directions", "prompts", "both"], rows)
    lines += ["## Checks", ""] + [f"- {name.replace('_', ' ')}: {value}" for name, value in result["checks"].items()]
    lines += ["", "## Reading", "",
              "- The panels are the development-monitoring panels of M4D-V5, which the analyses of M4D-V5 to V7 already used: not a new confirmatory set.",
              "- An interval over directions says how well the Gaussian expectation is estimated for these prompts; one over prompts how well the prompt population is "
              "represented for these directions; the joint one both. None of them says how another optimization trajectory would have ended.",
              "- The labels are diagnostic information: they reach no optimizer and no archive.", ""]
    return "\n".join(lines) + "\n"


def compare(a_dir: Path, b_dir: Path) -> dict:
    """Are two evaluations of one configuration the same: the stored observations without their timings, the ledgers without session ids, and the candidates."""
    out = val.compare(a_dir, b_dir)
    out["same_candidates"] = sha256(a_dir / CANDIDATES) == sha256(b_dir / CANDIDATES)
    out["identical"] = bool(out["identical"] and out["same_candidates"])
    return out


# ---------------------------------------------------------------- evaluation


def allowed_inputs(config: Mapping[str, Any], adapter_dir: Path, out_dir: Path, root: Path = ROOT) -> list[Path]:
    """Everything the evaluation may open under ``data/``, ``results/`` and ``checkpoints/``: the frozen panels, the SFT checkpoint, its own folder, and of each arm
    the run record and the saved states. No archive, ledger, evaluation log or round folder of an arm."""
    return ([root / config["panels"]["file"], root / config["panels"]["exclusions_file"], adapter_dir.parent, SELECTED, out_dir]
            + [root / arm["folder"] / name for arm in config["arms"].values() for name in ("run.json", "checkpoint/rounds.json")])


def ledger_identity(config: Mapping[str, Any], adapter_hash: str) -> dict[str, Any]:
    ck = config["checkpoint"]
    return {"purpose": "es_adaptive_distribution", "name": config["name"], "kind": config["kind"], "instance_id": config["instance_id"],
            "checkpoint": {**{k: ck[k] for k in ("base_model", "revision", "run", "weights")}, "sha256": adapter_hash},
            "panels": {k: config["panels"][k] for k in ("sha256", "exclusions_sha256")}, "arms": {label: arm["config_sha256"] for label, arm in config["arms"].items()},
            "sigma": config["sigma"], "cells": config["cells"], "checkpoints": checkpoints(config), "evaluation": config["evaluation"], "generation": config["generation"],
            "seeds": config["seed"], "evaluator_version": EVALUATOR_VERSION,
            "reward": {"name": "mean_positive_improvement", "infeasible_reward": config["oracle"]["infeasible_reward"]}}


def adapter_image(space, z) -> str:
    """What the adapter can hold of a coordinate vector: the rank-scaling gains ``1 + z`` in the adapter's precision (``RankScaling.tensors`` writes
    ``lora_B_SFT * gain``). Two coordinate vectors with one image give one adapter, whatever their float64 bytes: the means of two arms that agree to rounding
    (arm C is arm B with the trace renormalized, and a uniform factor on the scales cancels in the normalized mean update when the two arms' reward differences
    coincide) are distinct coordinates and the same adapter."""
    import hashlib

    import torch

    precision = next(iter(space.params.values())).dtype
    gain = (1.0 + torch.as_tensor(z, dtype=torch.float64)).to(dtype=precision)
    return hashlib.sha256(gain.detach().cpu().numpy().tobytes()).hexdigest()


def measure(model, space, candidates: Sequence[Mapping]) -> dict[str, Any]:
    """The first antithetic pair of every cell at every checkpoint in the model once: the adapter is finite, ``lora_A`` and the base weights are untouched, the SFT
    adapter is back afterwards, and the adapters are as distinct as the coordinates are in the adapter's precision (equal images give equal adapters, different
    images different ones). Generates nothing."""
    import torch

    from llome_es.es.sampling import base_weights_digest

    if space.describe()["name"] != "rank_scaling":
        raise SystemExit("the candidate adapters are measured for the rank-scaling parameterization only; nothing was generated")
    base = base_weights_digest(model)
    finite = untouched = restored = True
    by_image: dict[str, set] = {}
    probes = [c for c in candidates if c["direction"] == 0]
    for c in probes:
        z = torch.tensor(c["z"], dtype=torch.float64)
        with space.candidate(z):
            finite &= all(bool(torch.isfinite(t).all()) for t in space.params.values())
            untouched &= all(torch.equal(t.detach(), space.reference[name]) for name, t in space.params.items() if "lora_A" in name) and base_weights_digest(model) == base
            by_image.setdefault(adapter_image(space, z), set()).add(val.adapter_digest(model))
        restored &= bool(space.is_restored())
    digests = set().union(*by_image.values()) if by_image else set()
    coordinates = len({c["z_sha256"] for c in probes})
    return {"probed_candidates": len(probes), "probed_adapters_are_finite": finite, "lora_A_and_the_base_weights_unchanged_under_the_probed_candidates": untouched,
            "sft_adapter_back_after_every_probed_candidate": restored,
            "probed_coordinate_vectors": coordinates, "probed_coordinate_vectors_distinct_in_the_adapters_precision": len(by_image),
            "probed_coordinate_vectors_that_differ_only_below_the_adapters_precision": coordinates - len(by_image),
            "probed_candidates_equal_in_the_adapters_precision_give_one_adapter": all(len(v) == 1 for v in by_image.values()),
            "probed_adapters_are_as_distinct_as_their_coordinates_in_the_adapters_precision": len(digests) == len(by_image)}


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
    settings = arm_settings(config)
    states, arm_files = load_states(config)
    rebuilt, cells = build_candidates(config, states)
    built = candidate_checks(config, rebuilt, cells, states, settings)
    if args.resume:
        # The candidates of the first session are the evaluation's: a resume reads them and never replaces them (exp() is not bit-reproducible between machines).
        candidates = read_candidates(out_dir / CANDIDATES)
        deviation = max((float(np.abs(np.asarray(a["z"]) - np.asarray(b["z"])).max()) for a, b in zip(candidates, rebuilt)), default=math.inf)
        if ([c["policy"] for c in candidates] != [c["policy"] for c in rebuilt] or without_z(candidates) != state["policies"] or sha256(out_dir / CANDIDATES) != state["candidates_sha256"]
                or state["arm_files"] != arm_files or deviation > REBUILD_TOLERANCE):
            raise SystemExit("the stored candidates are not those of this folder's record, or the arms' saved states have changed; nothing was run")
        built = {**candidate_checks(config, candidates, state["cells"], states, settings), "largest_deviation_of_the_stored_candidates_from_a_recomputation": deviation}
        cells = state["cells"]
    else:
        candidates = rebuilt
    failed = [name for name, value in built.items() if value is False]
    if failed:
        raise SystemExit(f"the candidates fail their checks; nothing was generated: {failed}")
    loaded = ext.load_model(config)
    model, tokenizer, space, device, gpu, adapter_hash = (loaded[k] for k in ("model", "tokenizer", "space", "device", "gpu", "adapter_hash"))
    if config.get("manifest") is not None:
        mismatches = manifest_mismatches(config["manifest"], {"device": gpu, "packages": loaded["packages"], "numerics": loaded["numerics"]})
        if mismatches:
            raise SystemExit("this machine is not the one the configuration's manifest describes; nothing was run:\n  " + "\n  ".join(mismatches))
    base_digest = base_weights_digest(model)
    measured = measure(model, space, candidates)
    failed = [name for name, value in measured.items() if value is False]
    if failed:
        raise SystemExit(f"the candidate adapters fail their checks; nothing was generated: {failed}")
    built.update(measured)
    ledger_config = ledger_identity(config, adapter_hash)
    experiment = out_dir.name if out_dir.name.startswith(NAME) else f"{NAME}-{out_dir.name}"
    oracle_block = {"experiment_id": experiment, "config_fingerprint": fingerprint_config(ledger_config), "ledger": LEDGER, "budget": config["oracle"]["budget"],
                    "infeasible_reward": config["oracle"]["infeasible_reward"]}
    session = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "resumed": bool(args.resume), "command": recorded_command(sys.argv),
               "git": session_git(out_dir, run_with=[]), "device": gpu, "process_id": os.getpid(), "soft_deadline_epoch": deadline, "stop_after_units": args.stop_after_units}
    if args.resume:
        if state["oracle"] != oracle_block:
            raise SystemExit("the folder's record names another ledger identity than this session would use; nothing was run")
        heartbeat = left_behind(out_dir)
        for i, s in enumerate(state["sessions"]):
            if "ended_utc" not in s and not s.get("aborted"):
                s["aborted"] = aborted_record(heartbeat if heartbeat is not None and heartbeat.get("session") == i else {})
        state["sessions"].append(session)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        write_candidates(out_dir / CANDIDATES, candidates)
        state = {"run": out_dir.name, "config_name": config["name"], "kind": config["kind"], "config": config, "config_file": recorded_path(args.config),
                 "config_sha256": sha256(args.config), "panels": {k: config["panels"][k] for k in ("file", "sha256", "exclusions_file", "exclusions_sha256")},
                 "arms": {label: {**arm, "states": {str(t): {k: v for k, v in s.items() if k.endswith("sha256")} for t, s in states[label].items()}} for label, arm in config["arms"].items()},
                 "arm_files": arm_files, "cells": cells, "policies": without_z(candidates), "candidates_sha256": sha256(out_dir / CANDIDATES), "candidate_checks": built,
                 "oracle": oracle_block, "device": {"type": device.type, "name": gpu}, "packages": loaded["packages"], "numerics": loaded["numerics"],
                 "git": session["git"], "created_utc": session["started_utc"], "sessions": [session]}
    tracked = TrackedOracle(load_f2(), infeasible_reward=config["oracle"]["infeasible_reward"], budget=config["oracle"]["budget"], ledger_path=out_dir / LEDGER,
                            resume=args.resume, experiment_id=experiment, config=ledger_config)
    session["oracle_session"] = tracked.session_id
    write_json(run_path, state)
    journal = SessionJournal(out_dir, session=len(state["sessions"]) - 1, oracle_session=tracked.session_id, deadline=deadline)
    sampler = ResourceSampler().start()
    warm = [p["prompt"] for p in panels[PANELS[0]][:4]]
    generate_parsed(model, tokenizer, warm, k=2, temperature=1.0, seed=0, batch_prompts=4, max_new_tokens=8)  # warm-up; the decoding seed is set before every unit
    audit.guard()

    plan = unit_plan(config, candidates)
    stopped, soft, work = None, False, {}
    try:
        work = val.run_units(config, panels, candidates, out_dir, model, tokenizer, space, tracked, journal=journal, stop_after_units=args.stop_after_units,
                             log=lambda message: print(message, flush=True), plan=plan)
    except SoftStop as reason:
        stopped, soft = str(reason), True
    except Stopped as reason:
        stopped = str(reason)
    rows = val.read_rows(out_dir)
    direction_of = {u["unit"]: u["direction"] for u in plan}
    seeds_by_key: dict[tuple, set] = {}
    for unit, row in rows.items():
        seeds_by_key.setdefault((direction_of[unit], row["panel"], row["temperature_index"], row["chunk"]), set()).add(row["decoding_seed"])
    closing = {"sft_adapter_in_the_model_bit_for_bit_at_the_end": bool(space.is_restored()), "base_weights_unchanged": base_weights_digest(model) == base_digest,
               "adapter_file_unchanged": file_sha256(weights_file(adapter_dir)) == adapter_hash,
               "the_arms_saved_states_unchanged": all(sha256(ROOT / name) == digest for name, digest in arm_files.items()),
               "stored_candidates_unchanged": sha256(out_dir / CANDIDATES) == state["candidates_sha256"],
               "every_cell_and_both_signs_decoded_under_the_same_seeds": all(len(v) == 1 for v in seeds_by_key.values()),
               "seeds_are_the_scheduled_ones": all(row["decoding_seed"] == decoding_seed(config, direction_of[unit], PANELS.index(row["panel"]), row["temperature_index"], row["chunk"])
                                                   for unit, row in rows.items()),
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
    return 1 if bad else 0


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("folders", nargs="*", type=Path, help="compare: the two result folders")
    p.add_argument("--config", type=Path, help="the evaluation's configuration (check, evaluate)")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-after-units", type=int, metavar="N", help="stop on purpose after this process has made N units (to test resumption)")
    p.add_argument("--soft-deadline", type=float, metavar="EPOCH", help=f"end the session between two units before this time (default: ${val.ENV_DEADLINE})")
    p.add_argument("--time-limit-minutes", type=float, metavar="M")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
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
    return evaluate(config, args)


if __name__ == "__main__":
    raise SystemExit(main())
