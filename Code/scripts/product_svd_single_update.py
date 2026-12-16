#!/usr/bin/env python
"""ProductSVD, Phase 6B to 6D: single-update learning validation on held-out prompts (docs/ES_PRODUCT_SVD.md).

    python scripts/product_svd_single_update.py --config configs/diagnostics/product_svd_single_update_v1.json check [--checkpoint-root DIR]
    python scripts/product_svd_single_update.py --config CONFIG freeze [--checkpoint-root DIR]          # CPU, once: writes the frozen inputs from the stored Phase 5 units
    python scripts/product_svd_single_update.py --config CONFIG generate [--parts kl,primary,secondary] [--limit UNITS] [--smoke --out-dir DIR] [--checkpoint-root DIR]   # GPU; resumes by itself
    python scripts/product_svd_single_update.py --config CONFIG summary [--out-dir DIR] [--figures docs/figures/<name>] [--allow-missing] [--checkpoint-root DIR]          # CPU, no base model, no oracle call

Does a step along the gradient estimate of the reward-signal calibration
(Phase 5) improve the unperturbed policy on prompts it was not estimated on,
and more than a step of the same size that owes nothing to the rewards? One
model and one anchor (the SFT adapter, ``z = 0``). No archive evolves, no
policy receives more than one update, nothing is trained, and no perturbation
population is generated: the gradients are those of the stored Phase 5
observations.

Policies (frozen before any held-out reward exists; ``freeze``). For each
carried-forward condition (a search space at the perturbation size its
gradient was estimated with): the combined estimate of all its directions,
both prompt blocks and both decoding replicates, reconstructed from the stored
units with the unchanged estimator and checked against the calibration's
summary; a step along it (*guided*) and against it (*reversed*); steps along
the estimates the same differences give when they are attached to the
directions in another order (*permuted*; recorded seeds). For each search
space: steps along standard normal coordinate vectors (*ambient*; recorded
seeds; shared by the two perturbation sizes of a space). Every step has the
same relative effective-weight displacement (``update.effective_displacement``):
``dz = delta v / change(v)``. The perturbation ``sigma`` of a gradient is not
the step size.

Held-out panel. Feasible GA-archive prompts that are in no frozen panel of
another package and in neither prompt block of Phase 5, allocated to
starting-fitness strata in proportion to that pool and drawn uniformly within
each (a function of the GA archive, the exclusions and the seed). What is left
of the pool is recorded and not used.

Evaluation. Every policy and the unchanged SFT model generate from the whole
panel under the same decoding seeds: one seed per (temperature, decoding
replicate), shared by every policy (common random numbers). One evaluation is
one call of ``llome_es.es.evaluator.evaluate_model`` on the panel in panel
order. One ``TrackedOracle`` ledger per part, behind the GA labels, with a hard
cap. The labels and sequences are diagnostic: they reach no optimizer and no
archive.

Behaviour matching (part ``kl``, before any reward). The teacher-forced KL of
every policy on fixed prefixes (the Phase 5 prompts followed by the SFT
model's answers), with no oracle call. If the typical KL of two search spaces'
steps differ by more than ``behaviour_matching.ratio``, the policies of the
spaces in such a pair are rescaled, each along its fixed direction, to one KL
target (the mean KL of the rank-scaling ambient steps), within a cap on the
displacement; the rescaled coordinates are written before any held-out reward
exists and evaluated as the part ``secondary``. The primary comparison is not
changed by it.

A unit is (part, policy): one file with every temperature and decoding
replicate; the stage resumes by itself.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import product_svd_calibration as cal  # noqa: E402
import product_svd_reward_signal as rs  # noqa: E402
import product_svd_update_math as um  # noqa: E402
from es_v2_followup_common import code_state, derived_seed, read_json, read_jsonl, recorded, set_numerics_environment, sha256, utc_now, vector_sha256, write_json  # noqa: E402
from product_svd_common import (ARM_TITLES, ARMS, CHECKPOINT_KEYS, adapter_only_model, analytic_change, build_arms, checkpoint_roots, dump, effective_cosine, load_model,  # noqa: E402
                                locate_checkpoint, verify_adapter_config)

VERSION = 1
STAGES = ("check", "freeze", "generate", "summary")
STREAMS = ("panel", "ambient", "permutation", "decoding")
SEED_RULE = "numpy.random.SeedSequence(master, spawn_key=(stream, *key)).generate_state(1)[0], stream the position in seed.streams"
CONFIG_KEYS = {"name", "kind", "version", "purpose", "approval", "instance_id", "checkpoint", "ga", "source", "exclusions", "audit", "panel", "inputs", "seed", "conditions", "update",
               "temperatures", "primary_temperature", "replicates", "responses", "generation", "rewards", "oracle", "behaviour_matching", "analysis", "numerics", "manifest",
               "scheduled_generation_attempts", "out_dir"}
PARTS = ("kl", "primary", "secondary")
EVALUATED = ("primary", "secondary")
KINDS = ("sft", "guided", "reversed", "ambient", "permuted")
RUN, SUMMARY, REPORT, LEDGER, KL = "run.json", "summary.json", "report.md", "ledger.jsonl", "kl.json"
PRIMARY = um.PRIMARY
COMPARED = (PRIMARY, "best_of_k_improvement", "success_at_k", "feasibility_rate", "improvement_given_feasible")
EVALUATOR_REWARDS = ("mean_positive_improvement", "best_of_k", "feasible_rate", "improving_candidates")
TOLERANCE = 1e-12
DIRECTION_TOLERANCE = 1e-12


# ---------------------------------------------------------------- configuration, seeds, schedule


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, help="default: the configuration's out_dir")
    p.add_argument("--checkpoint-root", type=Path, action="append", default=[], help="another folder under which checkpoints/sft/<run>/<weights> is looked up (repeatable)")
    p.add_argument("--parts", default=",".join(PARTS), help="generate: the parts to run, in the order kl, primary, secondary (default: all)")
    p.add_argument("--limit", type=int, help="generate: stop after this many new evaluation units in this session (the next session resumes)")
    p.add_argument("--smoke", action="store_true", help="generate: a functional check on another machine than the manifest's; outputs are marked and not interpreted")
    p.add_argument("--figures", type=Path, help="summary: also write the figures into this folder")
    p.add_argument("--allow-missing", action="store_true", help="summary: of a generation that is not finished (marked as partial)")
    return p.parse_args(argv)


def condition_id(condition: dict) -> str:
    return rs.condition_id(condition)


def load_config(path: Path) -> dict:
    config = read_json(path)
    missing, extra = CONFIG_KEYS - set(config), set(config) - CONFIG_KEYS
    if missing or extra:
        raise SystemExit(f"{path}: missing keys {sorted(missing)}, unknown keys {sorted(extra)}")
    if config["version"] != VERSION or config["seed"]["streams"] != list(STREAMS) or config["seed"]["rule"] != SEED_RULE:
        raise SystemExit(f"{path}: version {VERSION} and the seed rule and streams of this script are required")
    ids = [condition_id(c) for c in config["conditions"]]
    if len(set(ids)) != len(ids) or any(c["arm"] not in ARMS or not 0 < c["q"] < 1 for c in config["conditions"]):
        raise SystemExit(f"a condition is one of the arms {ARMS} at the perturbation size of its gradient, each once")
    if set(config["checkpoint"]) != CHECKPOINT_KEYS | {"basis", "selected_in"}:
        raise SystemExit(f"checkpoint: keys {sorted(CHECKPOINT_KEYS | {'basis', 'selected_in'})} are required")
    g = config["generation"]
    if (g["top_p"], g["top_k"], g["precision"]) != (1.0, 0, "float32"):
        raise SystemExit("generation samples from the full distribution in float32, as every ES evaluation")
    if config["rewards"]["primary"] != PRIMARY:
        raise SystemExit(f"the reward is {PRIMARY}, the reward of the ES runs")
    if config["primary_temperature"] not in config["temperatures"] or len(set(config["temperatures"])) != len(config["temperatures"]):
        raise SystemExit("the primary temperature is one of the temperatures, each once")
    u, b = config["update"], config["behaviour_matching"]
    if not 0 < u["effective_displacement"] <= b["max_effective_displacement"] or b["ratio"] <= 1 or not 0 < b["tolerance"] < 1:
        raise SystemExit("the displacement is positive and not above the cap of the behaviour matching; the ratio is above 1")
    if config["panel"]["source"] not in ("held_out", "used"):
        raise SystemExit("panel.source is held_out (the screening) or used (a functional test on prompts of Phase 5)")
    scheduled = scheduled_attempts(config)
    if scheduled != config["scheduled_generation_attempts"]:
        raise SystemExit(f"the configuration schedules {scheduled} generation attempts, not what it states")
    if (config["oracle"]["budget_primary"], config["oracle"]["budget_secondary"]) != (scheduled["primary"], scheduled["secondary_at_most"]):
        raise SystemExit("the cap of a ledger is its scheduled generation attempts: the most new evaluations it can make")
    return config


def seed_of(config: dict, stream: str, *key: int) -> int:
    return derived_seed(config["seed"]["master"], STREAMS.index(stream), *key)


def arms_of(config: dict) -> list[str]:
    return [a for a in ARMS if any(c["arm"] == a for c in config["conditions"])]


def policy_plan(config: dict) -> list[dict]:
    """Every policy in the order it is evaluated: the SFT model, each condition's guided and reversed step, each space's ambient steps, each condition's permuted steps."""
    u = config["update"]
    plan: list[dict] = [{"id": "sft", "kind": "sft", "arm": None, "condition": None, "index": None}]
    for c in config["conditions"]:
        cid = condition_id(c)
        plan += [{"id": f"{kind}-{cid}", "kind": kind, "arm": c["arm"], "condition": cid, "index": None} for kind in ("guided", "reversed")]
    for arm in arms_of(config):
        plan += [{"id": f"ambient-{arm}-{k}", "kind": "ambient", "arm": arm, "condition": None, "index": k} for k in range(u["ambient_per_arm"])]
    for c in config["conditions"]:
        cid = condition_id(c)
        plan += [{"id": f"permuted-{cid}-{k}", "kind": "permuted", "arm": c["arm"], "condition": cid, "index": k} for k in range(u["permuted_per_condition"])]
    return plan


def per_policy_attempts(config: dict) -> int:
    return config["panel"]["prompts"] * len(config["temperatures"]) * config["responses"] * config["replicates"]


def scheduled_attempts(config: dict) -> dict[str, int]:
    plan = policy_plan(config)
    return {"policies": len(plan), "per_policy": per_policy_attempts(config), "primary": len(plan) * per_policy_attempts(config), "secondary_at_most": (len(plan) - 1) * per_policy_attempts(config)}


def seed_schedule(config: dict) -> dict[tuple, int]:
    keys: list[tuple] = [("panel", 0, s) for s in range(len(config["panel"]["strata"]) + 1)] + [("panel", 1)]
    keys += [("ambient", ARMS.index(arm), k) for arm in arms_of(config) for k in range(config["update"]["ambient_per_arm"])]
    keys += [("permutation", x, k) for x in range(len(config["conditions"])) for k in range(config["update"]["permuted_per_condition"])]
    keys += [("decoding", t, r) for t in range(len(config["temperatures"])) for r in range(config["replicates"])]
    return {key: seed_of(config, *key) for key in keys}


def unit_file(out_root: Path, part: str, policy: str) -> Path:
    return out_root / part / f"{policy}.json"


# ---------------------------------------------------------------- the source: the stored reward-signal calibration


def load_source(config: dict, verified_inputs: "dict | None" = None) -> dict:
    """The calibration whose observations give the gradients: its configuration and folder by their pinned hashes; read, never written."""
    s = config["source"]
    path, folder = ROOT / s["config"], ROOT / s["folder"]
    if sha256(path) != s["config_sha256"]:
        raise SystemExit(f"{s['config']} is not the configuration this experiment pins")
    source = rs.load_config(path)
    return {"config": source, "folder": folder, "inputs": verified_inputs if verified_inputs is not None else rs.load_inputs(source)}


def source_units_present(config: dict, source: dict) -> bool:
    folder = source["folder"]
    return (folder / rs.RUN).exists() and sha256(folder / rs.RUN) == config["source"]["run_sha256"] and all(rs.unit_file(folder, *u).exists() for u in rs.unit_names(source["config"]))


def directions_of(source_config: dict, dimension: int) -> np.ndarray:
    """The direction vectors of the calibration, from its seeds (one per pair, shared by every condition)."""
    from llome_es.es.optimizer import IsotropicGaussian

    return np.stack([IsotropicGaussian(1.0).direction(dimension, rs.seed_of(source_config, "direction", i)).numpy() for i in range(source_config["pairs"])])


def estimate(eps: np.ndarray, differences, sigma: float) -> np.ndarray:
    """The unchanged antithetic estimator of the ES runs."""
    from llome_es.es.optimizer import IsotropicGaussian

    return IsotropicGaussian(sigma).gradient(eps, np.asarray(differences, dtype=np.float64)).numpy()


def stored_directions(source: dict, units: dict, dimension: int) -> np.ndarray:
    """The direction vectors the calibration's perturbed models were built from: the stored ones, the same in every condition, and those of its seeds.

    ``sample_z`` is a function of the seed, but its last bit differs between
    machines (4e-16 between the pod that generated the units and the laptop):
    the stored vectors are the ones used, and the seeds are checked to give
    them within ``DIRECTION_TOLERANCE``.
    """
    sc = source["config"]
    from_seeds = directions_of(sc, dimension)
    eps = np.zeros_like(from_seeds)
    for name, rows in units.items():
        if name == rs.REFERENCE:
            continue
        for u in rows:
            i, stored = u["pair"], np.asarray(u["eps"], dtype=np.float64)
            if u["direction_seed"] != rs.seed_of(sc, "direction", i) or np.max(np.abs(stored - from_seeds[i])) > DIRECTION_TOLERANCE:
                raise SystemExit(f"{name} pair {i}: the stored direction is not the one its seed gives")
            if eps[i].any() and not np.array_equal(eps[i], stored):
                raise SystemExit(f"pair {i}: two conditions stored different directions")
            eps[i] = stored
    return eps


def reconstruct(config: dict, source: dict, arms) -> tuple[dict[str, dict], np.ndarray]:
    """Per carried-forward condition: the combined differences of all directions, blocks and replicates and the gradient estimate, from the stored units; and the directions.

    The reward of an evaluation is the evaluator's stored reward (checked
    against the stored fitness); the directions are the stored vectors
    (checked against the seeds); the result is checked against the
    calibration's summary where it is there.
    """
    sc, folder = source["config"], source["folder"]
    if not source_units_present(config, source):
        raise SystemExit(f"{config['source']['folder']} does not hold the pinned run with every unit: the gradients are reconstructed from its stored units")
    units, _, _ = rs.load_units(sc, folder, allow_missing=False)
    sigmas = rs.exact_sigmas(sc, arms)
    panel, k, P, B, R = rs.blocks(sc, source["inputs"]), sc["responses"], sc["pairs"], rs.n_blocks(sc), sc["replicates"]
    prompt_fitness = [[p["fitness"] for p in block] for block in panel]
    eps = stored_directions(source, units, arms.dimension)
    stored = read_json(folder / rs.SUMMARY) if (folder / rs.SUMMARY).exists() else None
    saved = {c["condition"]: c for c in stored["conditions"]} if stored else {}
    known = {condition_id(c) for c in sc["conditions"]}
    out = {}
    for c in config["conditions"]:
        name = condition_id(c)
        if name not in known:
            raise SystemExit(f"{name} is not a condition of the calibration")
        by_pair = {u["pair"]: u for u in units[name]}
        D = np.zeros((P, B, R))
        for i in range(P):
            u = by_pair[i]
            if not np.array_equal(np.asarray(u["eps"], dtype=np.float64), eps[i]):
                raise SystemExit(f"{name} pair {i}: the stored direction is not the one the other conditions hold")
            if abs(u["sigma"] - sigmas[name]) > TOLERANCE:
                raise SystemExit(f"{name} pair {i} was generated with another sigma than the geometry gives")
            for r, b in rs.cells(sc):
                sides = [rs.cell_of(u["signs"][sign]["cells"], r, b) for sign in ("plus", "minus")]
                for row in sides:
                    if abs(float(rs.response_gain(row["fitness"], prompt_fitness[b], k).mean()) - row["rewards"][PRIMARY]) > TOLERANCE:
                        raise SystemExit(f"{name} pair {i}: a stored reward is not the mean positive improvement of its stored responses")
                D[i, b, r] = sides[0]["rewards"][PRIMARY] - sides[1]["rewards"][PRIMARY]
        combined = D.mean(axis=(1, 2))
        gradient = estimate(eps, combined, sigmas[name])
        checks: dict[str, Any] = {"summary_present": name in saved}
        if name in saved:
            gap = float(np.max(np.abs(np.asarray(saved[name]["differences"]["by_pair_block_replicate"]) - D)))
            relative = abs(float(np.linalg.norm(gradient)) - saved[name]["proposed_update"]["gradient_norm"]) / saved[name]["proposed_update"]["gradient_norm"]
            if gap > TOLERANCE or relative > 1e-9:
                raise SystemExit(f"{name}: the reconstructed differences or gradient are not those of the calibration's summary")
            checks.update(largest_difference_from_the_summary=gap, relative_gradient_norm_difference_from_the_summary=relative)
        out[name] = {"arm": c["arm"], "target": c["q"], "sigma": sigmas[name], "directions": P, "blocks": B, "replicates": R,
                     "direction_seeds": [rs.seed_of(sc, "direction", i) for i in range(P)], "differences": [float(v) for v in combined],
                     "gradient": [float(v) for v in gradient], "gradient_norm": float(np.linalg.norm(gradient)), "gradient_sha256": vector_sha256(gradient), "checks": checks}
    return out, eps


# ---------------------------------------------------------------- the frozen inputs: policies, panel, prefixes


def build_policies(config: dict, gradients: dict, arms, eps: np.ndarray) -> list[dict]:
    """Every policy's coordinates: a function of the gradients' frozen block, the calibration's directions ``eps``, the checkpoint's geometry and the seeds."""
    from llome_es.es.optimizer import IsotropicGaussian

    delta, d = config["update"]["effective_displacement"], arms.dimension
    change = lambda arm: (lambda v: analytic_change(arms, arm, v)["global"])  # noqa: E731
    guided: dict[str, np.ndarray] = {}
    index_of = {condition_id(c): x for x, c in enumerate(config["conditions"])}
    policies = []
    for p in policy_plan(config):
        entry = dict(p)
        if p["kind"] == "sft":
            policies.append({**entry, "seed": None, "z": None, "z_sha256": None, "coordinate_rms": 0.0, "effective_displacement": 0.0})
            continue
        arm = p["arm"]
        if p["kind"] in ("guided", "reversed"):
            g = gradients[p["condition"]]
            z = um.scaled_to(g["gradient"], change(arm), delta)
            guided[p["condition"]] = z
            if p["kind"] == "reversed":
                z = -z
            entry["seed"] = None
        elif p["kind"] == "ambient":
            entry["seed"] = seed_of(config, "ambient", ARMS.index(arm), p["index"])
            z = um.scaled_to(IsotropicGaussian(1.0).direction(d, entry["seed"]).numpy(), change(arm), delta)
            entry["effective_cosine_with_the_guided_steps"] = {cid: effective_cosine(arms, arm, z, gz) for cid, gz in guided.items() if gradients[cid]["arm"] == arm}
        else:
            g = gradients[p["condition"]]
            entry["seed"] = seed_of(config, "permutation", index_of[p["condition"]], p["index"])
            shuffled, permutation = um.permuted_differences(g["differences"], entry["seed"])
            z = um.scaled_to(estimate(eps, shuffled, g["sigma"]), change(arm), delta)
            entry.update(permutation=permutation, fixed_points=sum(i == j for i, j in enumerate(permutation)),
                         effective_cosine_with_the_guided_step=effective_cosine(arms, arm, z, guided[p["condition"]]))
        policies.append({**entry, "z": [float(v) for v in z], "z_sha256": vector_sha256(z), "coordinate_rms": float(np.sqrt(np.mean(z**2))),
                         "effective_displacement": analytic_change(arms, arm, z)["global"]})
    return policies


def pointed(node: Any, pointer: Sequence) -> Any:
    for key in pointer:
        node = node[key]
    return node


def audit_sources(config: dict) -> list[tuple[str, set]]:
    """The sequence sets the panel is compared with: frozen panels of other experiments and the SFT dataset. Read at freeze and check time only."""
    out = []
    for item in config["audit"]:
        path = ROOT / item["file"]
        if "jsonl_field" in item:
            found = {tuple(int(v) for v in row[item["jsonl_field"]]) for row in read_jsonl(path)}
        else:
            node = read_json(path)
            found = {tuple(int(v) for v in s) for pointer in item["sequences_at"] for s in pointed(node, pointer)}
        out.append((item["name"], found))
    return out


def build_panel(config: dict, source: dict, *, audit: bool = True) -> dict:
    """The held-out panel (or, for a functional test, prompts of Phase 5): a function of the GA archive, the exclusions, the strata and the seed.

    With ``audit`` the panel and the reserved prompts are also compared with
    the frozen panels of other experiments and with the SFT dataset (the
    ``overlap`` entries); without it those files are not opened.
    """
    from llome_es.es.eligibility import improvement_potential

    labels = cal.ga_labels(config)
    feasible = {s: f for s, f in labels.items() if f is not None}
    spec = config["panel"]
    boundaries = [float(b) for b in spec["strata"]]
    by_fitness = lambda values: {f"{f:g}": list(values).count(f) for f in sorted(set(values))}  # noqa: E731
    if spec["source"] == "held_out":
        excluded, exclusion_record = cal.excluded_sequences(config)
        pool = {s: f for s, f in feasible.items() if s not in excluded}
        if len(pool) < spec["prompts"]:
            raise SystemExit(f"{len(pool)} eligible prompts are available and {spec['prompts']} are asked for: use a smaller common panel; the exclusion rules are not relaxed")
        drawn = um.stratified_panel(pool, boundaries, spec["prompts"], lambda *key: seed_of(config, "panel", *key))
        chosen, rest = drawn["panel"], drawn["rest"]
        potential = improvement_potential(pool, [int(r) for r in spec["radii"]])
        pool_record = {"feasible_ga_sequences": len(feasible), "held_back_or_used": len(feasible) - len(pool), "eligible": len(pool), "eligible_by_fitness": by_fitness(list(pool.values())),
                       "eligible_by_stratum": drawn["available_by_stratum"], "chosen_by_stratum": drawn["chosen_by_stratum"], "excluded": exclusion_record,
                       "with_a_fitter_ga_neighbour": {f"r{r}": {"eligible_pool": sum(potential[s].eligible(int(r)) for s in pool), "panel": sum(potential[s].eligible(int(r)) for s in chosen)}
                                                      for r in spec["radii"]}}
    else:
        used = rs.blocks(source["config"], source["inputs"])[0][: spec["prompts"]]
        if len(used) != spec["prompts"]:
            raise SystemExit("the first block of the calibration's panel has fewer prompts than the functional test asks for")
        chosen, rest = [tuple(p["sequence"]) for p in used], []
        pool = {s: feasible[s] for s in chosen}
        pool_record = {"note": "a functional test: the first prompts of block 0 of the calibration's panel, which Phase 5 trained on; not a held-out panel"}
    fitness = [pool[s] for s in chosen]
    text = "".join(f"<inc> {json.dumps(list(s))}\n" for s in chosen)
    sources = audit_sources(config) if audit else []
    return {
        "source": spec["source"], "prompts": len(chosen), "strata_boundaries": boundaries, "sequences": [list(s) for s in chosen], "fitness": fitness,
        "stratum": [um.stratum_of(f, boundaries) for f in fitness], "fitness_distribution": by_fitness(fitness), "pool": pool_record,
        "prompts_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "overlap": [{"with": name, "sequences": len(found), "panel_prompts_in_it": len(set(chosen) & found)} for name, found in sources],
        "reserved": {"what": "the eligible prompts this panel did not take: not generated from, not scored and not used by this experiment",
                     "sequences": [list(s) for s in rest], "fitness": [pool[s] for s in rest], "by_stratum": [sum(um.stratum_of(pool[s], boundaries) == k for s in rest) for k in range(len(boundaries) + 1)],
                     "overlap": [{"with": name, "reserved_prompts_in_it": len(set(rest) & found)} for name, found in sources]},
    }


def build_prefixes(config: dict, source: dict) -> dict:
    """The fixed prefixes of the KL diagnostic: prompts of the calibration's panel, each followed by the answer the SFT model wrote for it there (pair 0, replicate 0, first response)."""
    sc = source["config"]
    panel, n = rs.blocks(sc, source["inputs"]), config["behaviour_matching"]["prefixes"]
    reference = read_json(rs.unit_file(source["folder"], rs.REFERENCE, 0))
    first = {row["block"]: row for row in reference["cells"] if row["replicate"] == 0}
    prompts = [p["prompt"] for block in panel for p in block]
    answers = [cal.answer_of(first[b]["text"][j * sc["responses"]]) for b in range(len(panel)) for j in range(len(panel[b]))]
    if n > len(prompts):
        raise SystemExit(f"the calibration's panel has {len(prompts)} prompts and {n} prefixes are asked for")
    prompts, answers = prompts[:n], answers[:n]
    return {"what": "the first prompts of the calibration's panel (block 0, then block 1), each followed by the unperturbed SFT model's answer under the calibration's first decoding seeds",
            "prompts": prompts, "answers": answers, "sha256": hashlib.sha256("".join(p + a + "\x00" for p, a in zip(prompts, answers)).encode()).hexdigest()}


def build_inputs(config: dict, source: dict, arms) -> dict:
    gradients, eps = reconstruct(config, source, arms)
    policies = build_policies(config, gradients, arms, eps)
    same_arm = [(a, b) for x, a in enumerate(gradients) for b in list(gradients)[x + 1:] if gradients[a]["arm"] == gradients[b]["arm"]]
    return {
        "name": config["name"], "version": VERSION,
        "what": "the frozen inputs of the ProductSVD single-update screening: the gradients reconstructed from the stored reward-signal calibration, every policy's coordinates, "
                "the evaluation panel and the prefixes of the KL diagnostic; written once, before any held-out reward exists",
        "source": {**config["source"], "units_read": len(rs.unit_names(source["config"]))},
        "directions": {"what": "the direction vectors of the calibration's perturbed models (one per antithetic pair, shared by every condition), as its units store them",
                       "seeds": [rs.seed_of(source["config"], "direction", i) for i in range(len(eps))], "eps": [[float(v) for v in row] for row in eps],
                       "sha256": vector_sha256(eps.reshape(-1))},
        "gradients": gradients,
        "gradient_agreement_within_a_space": [{"conditions": [a, b], "effective_weight_cosine": effective_cosine(arms, gradients[a]["arm"], gradients[a]["gradient"], gradients[b]["gradient"])}
                                              for a, b in same_arm],
        "policies": policies, "panel": build_panel(config, source), "kl_prefixes": build_prefixes(config, source),
        "note": "the policies were fixed from the gradients and the seeds alone; no control was chosen by its result, and nothing here was evaluated on the panel",
    }


def load_inputs(config: dict) -> dict:
    path = ROOT / config["inputs"]["file"]
    if not path.exists():
        raise SystemExit(f"{config['inputs']['file']} is missing; the freeze stage writes it")
    if sha256(path) != config["inputs"]["sha256"]:
        raise SystemExit(f"{config['inputs']['file']} is not the frozen file this configuration pins")
    return read_json(path)


def prompts_of(inputs: dict) -> list[dict]:
    """The panel as records for ``evaluate_model``, in panel order (``prompt_id``: the position in the panel)."""
    panel = inputs["panel"]
    return [{"prompt_id": j, "sequence": [int(v) for v in s], "fitness": float(f), "prompt": f"<inc> {json.dumps([int(v) for v in s])}\n"}
            for j, (s, f) in enumerate(zip(panel["sequences"], panel["fitness"]))]


def frozen_directions(inputs: dict) -> np.ndarray:
    eps = np.asarray(inputs["directions"]["eps"], dtype=np.float64)
    if vector_sha256(eps.reshape(-1)) != inputs["directions"]["sha256"]:
        raise SystemExit("the frozen directions are not those of their hash")
    return eps


def check_policies(config: dict, inputs: dict, arms) -> dict:
    """The frozen policies are what the frozen gradients, the geometry and the seeds give, and each has the configured displacement."""
    plan, stored = policy_plan(config), inputs["policies"]
    if [(p["id"], p["kind"], p["arm"], p["condition"], p["index"]) for p in stored] != [(p["id"], p["kind"], p["arm"], p["condition"], p["index"]) for p in plan]:
        raise SystemExit("the frozen policies are not those of the configuration")
    rebuilt = build_policies(config, inputs["gradients"], arms, frozen_directions(inputs))
    delta, largest = config["update"]["effective_displacement"], 0.0
    for old, new in zip(stored, rebuilt):
        if old["kind"] == "sft":
            if old["z"] is not None:
                raise SystemExit("the SFT policy has coordinates")
            continue
        a, b = np.asarray(old["z"], dtype=np.float64), np.asarray(new["z"], dtype=np.float64)
        if old["seed"] != new["seed"] or not np.allclose(a, b, rtol=1e-9, atol=1e-13) or vector_sha256(a) != old["z_sha256"]:
            raise SystemExit(f"policy {old['id']} is not what its gradient, the geometry and its seed give")
        size = analytic_change(arms, old["arm"], a)["global"]
        largest = max(largest, abs(size / delta - 1.0))
        if abs(size / delta - 1.0) > 1e-9:
            raise SystemExit(f"policy {old['id']} has the effective displacement {size}, not {delta}")
    for cid in inputs["gradients"]:
        g, r = (np.asarray(next(p["z"] for p in stored if p["id"] == f"{kind}-{cid}")) for kind in ("guided", "reversed"))
        if not np.array_equal(g, -r):
            raise SystemExit(f"the reversed step of {cid} is not the negative of its guided step")
    kinds = {kind: sum(p["kind"] == kind for p in stored) for kind in KINDS}
    return {"policies": len(stored), "by_kind": kinds, "largest_relative_deviation_from_the_displacement": largest}


def check_gradients(config: dict, inputs: dict, source: dict, arms) -> dict:
    """The frozen gradients against the calibration: its summary (differences and gradient norm) where it is there, its stored units where they are there."""
    folder, sc = source["folder"], source["config"]
    out = {"against_the_summary": False, "against_the_units": False}
    eps = frozen_directions(inputs)
    from_seeds = directions_of(sc, arms.dimension)
    out["largest_difference_of_the_directions_from_their_seeds"] = float(np.max(np.abs(eps - from_seeds)))
    if inputs["directions"]["seeds"] != [rs.seed_of(sc, "direction", i) for i in range(sc["pairs"])] or out["largest_difference_of_the_directions_from_their_seeds"] > DIRECTION_TOLERANCE:
        raise SystemExit("the frozen directions are not those of the calibration's seeds")
    for name, g in inputs["gradients"].items():
        if not np.allclose(estimate(eps, g["differences"], g["sigma"]), g["gradient"], rtol=1e-12, atol=0):
            raise SystemExit(f"{name}: the frozen gradient is not the estimate of its frozen differences and directions")
    if (folder / rs.SUMMARY).exists():
        saved = {c["condition"]: c for c in read_json(folder / rs.SUMMARY)["conditions"]}
        for name, g in inputs["gradients"].items():
            combined = np.asarray(saved[name]["differences"]["by_pair_block_replicate"]).mean(axis=(1, 2))
            gradient = estimate(eps, combined, g["sigma"])
            if not np.allclose(combined, g["differences"], rtol=0, atol=TOLERANCE) or not np.allclose(gradient, g["gradient"], rtol=1e-9, atol=1e-15) \
                    or abs(saved[name]["proposed_update"]["gradient_norm"] / g["gradient_norm"] - 1.0) > 1e-9:
                raise SystemExit(f"{name}: the frozen gradient is not the estimate the calibration's summary gives")
        out["against_the_summary"] = True
    if source_units_present(config, source):
        again, stored = reconstruct(config, source, arms)
        if not np.array_equal(stored, eps):
            raise SystemExit("the frozen directions are not those the calibration's units store")
        for name, g in inputs["gradients"].items():
            if not np.allclose(again[name]["gradient"], g["gradient"], rtol=1e-9, atol=1e-15) or again[name]["direction_seeds"] != g["direction_seeds"]:
                raise SystemExit(f"{name}: the frozen gradient is not the estimate the calibration's stored units give")
        out["against_the_units"] = True
    return out


def freeze(config: dict, args) -> int:
    path = ROOT / config["inputs"]["file"]
    if path.exists():
        raise SystemExit(f"{config['inputs']['file']} exists; frozen inputs are never rewritten")
    home = ROOT / config["out_dir"]
    if home.exists() and any(home.iterdir()):
        raise SystemExit(f"{config['out_dir']} holds files: the inputs are frozen before anything is evaluated")
    entry = config["checkpoint"]
    folder = locate_checkpoint(entry, checkpoint_roots(args.checkpoint_root))
    adapter = verify_adapter_config(entry, folder)
    arms = build_arms(adapter_only_model(folder, adapter["multiplier"]), cal.stored_basis(config))
    write_json(path, build_inputs(config, load_source(config), arms))
    print(f"wrote {config['inputs']['file']}, SHA-256 {sha256(path)}")
    return 0


# ---------------------------------------------------------------- verification


def verify(config: dict, roots, *, audit: bool = False) -> dict:
    """Everything that can be checked without the base model: checkpoint, basis, GA archive, frozen inputs, policies, panel, seeds.

    The overlap audit of the panel is recomputed only with ``audit`` (the check
    stage): a generating process opens none of the files it compares with.
    """
    entry = config["checkpoint"]
    folder = locate_checkpoint(entry, roots)
    adapter = verify_adapter_config(entry, folder)
    basis = cal.stored_basis(config)
    labels = cal.ga_labels(config)
    inputs = load_inputs(config)
    source = load_source(config)
    arms = build_arms(adapter_only_model(folder, adapter["multiplier"]), basis)
    checks = {"policies": check_policies(config, inputs, arms), "gradients": check_gradients(config, inputs, source, arms)}
    panel = inputs["panel"]
    sequences = [tuple(s) for s in panel["sequences"]]
    if len(sequences) != config["panel"]["prompts"] or len(set(sequences)) != len(sequences) or any(labels.get(s) != f for s, f in zip(sequences, panel["fitness"])):
        raise SystemExit("the panel is not distinct feasible sequences of the GA archive with their GA labels")
    rebuilt = build_panel(config, source, audit=audit)
    plain = lambda node: {k: ({x: y for x, y in v.items() if x != "overlap"} if k == "reserved" else v) for k, v in node.items() if k != "overlap" or audit}  # noqa: E731
    if (rebuilt if audit else plain(rebuilt)) != (panel if audit else plain(panel)):
        raise SystemExit("the frozen panel is not what the GA archive, the exclusions, the strata and the seed give")
    if config["panel"]["source"] == "held_out":
        excluded, _ = cal.excluded_sequences(config)
        calibration = {tuple(p["sequence"]) for block in rs.blocks(source["config"], source["inputs"]) for p in block}
        if set(sequences) & excluded or set(sequences) & calibration or {tuple(s) for s in panel["reserved"]["sequences"]} & (set(sequences) | excluded):
            raise SystemExit("the panel holds a held-back sequence or a prompt of the calibration, or the reserved prompts are not apart from it")
    if len(inputs["kl_prefixes"]["prompts"]) != config["behaviour_matching"]["prefixes"]:
        raise SystemExit("the frozen prefixes are not those of the configuration")
    seeds = list(seed_schedule(config).values())
    if len(set(seeds)) != len(seeds):
        raise SystemExit("two seeds of the schedule coincide")
    from llome_es.oracle import load_f2

    if load_f2().instance_id != config["instance_id"]:
        raise SystemExit("the configuration names another benchmark instance")
    return {"inputs": inputs, "folder": folder, "basis": basis, "labels": labels, "adapter": adapter, "checks": checks, "arms": arms}


# ---------------------------------------------------------------- oracles: one ledger per evaluated part


def oracle_identity(config: dict, part: str) -> dict:
    return {"kind": "product_svd_single_update", "ledger": part, "name": config["name"], "instance_id": config["instance_id"], "infeasible_reward": config["oracle"]["infeasible_reward"],
            "checkpoint": config["checkpoint"]["sha256"], "basis": config["checkpoint"]["basis"]["sha256"], "inputs_sha256": config["inputs"]["sha256"],
            "parameterizations": arms_of(config), "conditions": [condition_id(c) for c in config["conditions"]],
            "algorithm": "none: a fixed-state diagnostic; each policy is one step from the SFT adapter along a fixed direction (the antithetic estimate of the stored calibration, "
                         "its reverse, or a reward-independent control), evaluated once; no perturbation population, no archive",
            "effective_displacement": config["update"]["effective_displacement"], "temperatures": config["temperatures"], "replicates": config["replicates"], "responses": config["responses"],
            "reward": config["rewards"]["primary"], "seed": config["seed"]["master"], "initial_dataset": f"labels of the GA archive {config['ga']['run']} (answered without a query)",
            "labels_enter_an_optimization_archive": False}


class OracleBank:
    """One tracked oracle per evaluated part: own ledger, own cache, own hard cap; the GA labels in front of each."""

    def __init__(self, config: dict, out_root: Path, labels: dict, guard: "Callable[[], None] | None" = None) -> None:
        from llome_es.oracle import load_f2

        self.config, self.out_root, self.labels, self.guard = config, out_root, labels, guard
        self.instance = load_f2()
        self.open: dict[str, Any] = {}
        self.before: dict[str, dict] = {}

    def budget(self, part: str) -> int:
        return self.config["oracle"][f"budget_{part}"]

    def get(self, part: str):
        if part not in self.open:
            from llome_es.es.archive import SeededOracle
            from llome_es.oracle import TrackedOracle

            folder = self.out_root / part
            folder.mkdir(parents=True, exist_ok=True)
            tracked = TrackedOracle(self.instance, infeasible_reward=self.config["oracle"]["infeasible_reward"], budget=self.budget(part), ledger_path=folder / LEDGER, resume=True,
                                    experiment_id=f"es-diagnostic-{self.out_root.name}-{part}", config=oracle_identity(self.config, part))
            self.before[part] = tracked.counters()
            self.open[part] = rs.Guarded(SeededOracle(tracked, self.labels), self.guard)
        return self.open[part]

    def record(self) -> dict[str, dict]:
        out = {}
        for part, oracle in self.open.items():
            tracked = oracle.seeded.tracked
            out[part] = {"experiment_id": tracked.experiment_id, "config_fingerprint": tracked.config_fingerprint, "budget": tracked.budget, "ledger_before": self.before[part],
                         "ledger_after": tracked.counters(), "answered_from_ga_labels_in_this_session": oracle.seeded.initial_hits}
        return out


# ---------------------------------------------------------------- the generate stage


def space_of(arms, policy: dict):
    return arms.spaces[policy["arm"]]


@contextlib.contextmanager
def in_place(arms, policy: dict, z: "Sequence[float] | None"):
    """The policy in the model for the duration of the block: a candidate of its search space, or the untouched SFT adapter."""
    import torch

    if policy["kind"] == "sft":
        yield None
        return
    space = space_of(arms, policy)
    with space.candidate(torch.tensor(np.asarray(z, dtype=np.float64), dtype=torch.float64)):
        yield space
    if not space.is_restored():
        raise RuntimeError("the SFT adapter was not restored after a policy")


def new_diagnostic(config: dict, inputs: dict, handle):
    """The KL diagnostic on the frozen prefixes, with the SFT model's distributions stored; the SFT model against itself must give exactly zero."""
    prefixes = inputs["kl_prefixes"]
    diagnostic = cal.LogitDiagnostic(handle, prefixes["prompts"], prefixes["answers"], config["behaviour_matching"]["chunk_prompts"])
    diagnostic.reference()
    floor = diagnostic.measure()
    if max(floor["kl_mean_by_prompt"]) != 0.0 or min(floor["top1_agreement_by_prompt"]) != 1.0:
        raise RuntimeError("the logit diagnostic of the unperturbed model against itself is not zero")
    return diagnostic


def behaviour_of(diagnostic, arms, policy: dict, z) -> dict[str, float]:
    """Teacher-forced KL and realized displacement of the policy with coordinates ``z``; the adapter is restored afterwards."""
    from llome_es.es.product_svd import realized_change

    with in_place(arms, policy, z) as space:
        logit = diagnostic.measure()
        realized = realized_change(space.params, space.reference, arms.pairs, arms.multipliers)["global"]
    return {"kl_mean": float(np.mean(logit["kl_mean_by_prompt"])), "kl_max": float(max(logit["kl_max_by_prompt"])), "top1_agreement": float(np.mean(logit["top1_agreement_by_prompt"])),
            "nll_change": float(np.mean(logit["nll_change_by_prompt"])), "realized_displacement": float(realized), "analytic_displacement": analytic_change(arms, policy["arm"], z)["global"]}


def run_kl(config: dict, inputs: dict, out_root: Path, handle, arms, *, log=print) -> dict:
    """Part ``kl``: every policy's KL at the primary size, the decision on a secondary comparison and, if it is made, the rescaled coordinates. No oracle, no reward."""
    path = out_root / KL
    if path.exists():
        return read_json(path)
    if any((out_root / part).exists() and any((out_root / part).glob("*.json")) for part in EVALUATED):
        raise SystemExit("held-out evaluations exist without the KL measurements: the behaviour matching is fixed before any reward")
    b, delta = config["behaviour_matching"], config["update"]["effective_displacement"]
    started = time.perf_counter()
    diagnostic = new_diagnostic(config, inputs, handle)
    policies = [p for p in inputs["policies"] if p["kind"] != "sft"]
    primary = {p["id"]: behaviour_of(diagnostic, arms, p, p["z"]) for p in policies}
    spaces = arms_of(config)
    typical = {arm: float(np.median([primary[p["id"]]["kl_mean"] for p in policies if p["arm"] == arm])) for arm in spaces}
    ambient = [primary[p["id"]]["kl_mean"] for p in policies if p["kind"] == "ambient" and p["arm"] == "rank_scaling"]
    if not ambient or min(typical.values()) <= 0:
        raise SystemExit("the KL target needs rank-scaling ambient steps, and every space a measurable typical KL")
    target, affected = float(np.mean(ambient)), um.affected_arms(typical, b["ratio"])
    matched = []
    for p in policies:
        if p["arm"] not in affected:
            continue
        z = np.asarray(p["z"], dtype=np.float64)
        start = primary[p["id"]]["kl_mean"]
        if start > 0:
            fit = um.match_scale(lambda s, p=p, z=z: behaviour_of(diagnostic, arms, p, s * z)["kl_mean"], target, start, max_scale=b["max_effective_displacement"] / delta,
                                 tolerance=b["tolerance"], max_steps=b["max_steps"])
        else:
            fit = {"scale": 1.0, "kl": start, "reached": False, "capped": False, "measurements": 0, "history": [[1.0, start]], "note": "no measurable KL at the primary size"}
        scaled = fit["scale"] * z
        matched.append({"id": p["id"], "kind": p["kind"], "arm": p["arm"], "condition": p["condition"], "index": p["index"], **fit, "z": [float(v) for v in scaled], "z_sha256": vector_sha256(scaled),
                        "coordinate_rms": float(np.sqrt(np.mean(scaled**2))), "behaviour": behaviour_of(diagnostic, arms, p, scaled)})
        log(f"kl {p['id']}: scale {fit['scale']:.4f}, KL {fit['kl']:.3e} (target {target:.3e}), {'reached' if fit['reached'] else 'NOT reached'}")
    for space in arms.spaces.values():
        if not space.is_restored():
            raise RuntimeError("a search space is not at the SFT anchor after the KL measurements")
    record = {
        "name": config["name"], "inputs_sha256": config["inputs"]["sha256"], "prefixes": len(inputs["kl_prefixes"]["prompts"]), "positions": diagnostic.positions,
        "primary": primary, "typical_kl_by_space": typical, "typical": "the median over the space's policies at the primary displacement", "ratios": um.typical_ratio(typical),
        "ratio_allowed": b["ratio"], "spaces_in_a_pair_beyond_the_ratio": affected, "secondary_comparison": bool(affected),
        "target": {"kl": target, "from": "the mean KL of the rank-scaling ambient steps at the primary displacement", "values": ambient},
        "max_scale": b["max_effective_displacement"] / delta, "tolerance": b["tolerance"],
        "secondary": {"policies": matched, "not_reached": [m["id"] for m in matched if not m["reached"]], "capped": [m["id"] for m in matched if m["capped"]]},
        "oracle_calls": 0, "generation_attempts": 0,
        "record": {"seconds": round(time.perf_counter() - started, 2), "finished": utc_now(), "smoke": handle.machine["smoke"], "device": handle.machine["device"]},
    }
    record["secondary"]["sha256"] = hashlib.sha256(json.dumps([[m["id"], m["z_sha256"]] for m in matched]).encode()).hexdigest()
    out_root.mkdir(parents=True, exist_ok=True)
    write_json(path, record)
    return record


def policies_of(inputs: dict, kl: dict, part: str) -> list[dict]:
    """The policies a part evaluates, with the coordinates it uses: the frozen ones (primary) or the rescaled ones of the KL part (secondary; the SFT model is not repeated)."""
    if part == "primary":
        return [{**p, "scale": 1.0 if p["kind"] != "sft" else None} for p in inputs["policies"]]
    return [dict(m) for m in kl["secondary"]["policies"]]


def evaluate_cell(handle, prompts: Sequence[dict], config: dict, temperature: float, seed: int, oracle, context: dict, generate: "Callable | None") -> dict[str, Any]:
    """One call of the ES evaluator on the panel under one decoding seed, as the row a unit stores."""
    from llome_es.es.evaluator import DecodingConfig, evaluate_model

    g = config["generation"]
    decoding = DecodingConfig(num_candidates=config["responses"], temperature=temperature, max_new_tokens=g["max_new_tokens"], batch_prompts=g["batch_prompts"],
                              top_p=g["top_p"], top_k=g["top_k"], precision=g["precision"])
    result = evaluate_model(handle.model, handle.tokenizer, prompts, decoding, seed, oracle, context, **({"generate": generate} if generate is not None else {}))
    row = result.to_row("unparsed")
    row.update(decoding_seed=seed, rewards={name: result.reward(name) for name in EVALUATOR_REWARDS},
               accounting={**{name: int(result.accounting[name]) for name in rs.ACCOUNTING}, "scoring_seconds": round(result.accounting["scoring_seconds"], 4)})
    return row


def run_part(config: dict, inputs: dict, out_root: Path, handle, arms, bank: OracleBank, part: str, kl: dict, session: dict, *, generate: "Callable | None" = None,
             limit: "int | None" = None, log=print) -> None:
    """Evaluate every policy of a part that has no unit yet: every temperature and decoding replicate on the whole panel."""
    from llome_es.es.evaluator import evaluation_context
    from llome_es.es.product_svd import realized_change

    policies = policies_of(inputs, kl, part)
    if all(unit_file(out_root, part, p["id"]).exists() for p in policies):
        return
    prompts = prompts_of(inputs)
    diagnostic = new_diagnostic(config, inputs, handle)
    oracle = bank.get(part)
    known = {**{p: v for p, v in kl["primary"].items()}} if part == "primary" else {m["id"]: m["behaviour"] for m in kl["secondary"]["policies"]}
    for p in policies:
        path = unit_file(out_root, part, p["id"])
        if path.exists():
            continue
        if limit is not None and session["units"] >= limit:
            session["stopped_at_limit"] = True
            return
        started = time.perf_counter()
        rows, behaviour = [], None
        with in_place(arms, p, p["z"]) as space:
            if space is not None:
                logit = diagnostic.measure()
                behaviour = {"kl_mean": float(np.mean(logit["kl_mean_by_prompt"])), "realized_displacement": float(realized_change(space.params, space.reference, arms.pairs, arms.multipliers)["global"]),
                             "analytic_displacement": analytic_change(arms, p["arm"], p["z"])["global"]}
                expected = known[p["id"]]["kl_mean"]
                if abs(behaviour["kl_mean"] - expected) > 1e-4 * max(expected, 1e-12):
                    raise RuntimeError(f"policy {p['id']}: the KL in place ({behaviour['kl_mean']}) is not the one the KL part measured ({expected})")
            for t, temperature in enumerate(config["temperatures"]):
                for r in range(config["replicates"]):
                    context = evaluation_context("sft" if p["kind"] == "sft" else "candidate", ledger=part, policy=p["id"], policy_kind=p["kind"], arm=p["arm"], condition=p["condition"],
                                                 temperature=temperature, replicate=r)
                    row = evaluate_cell(handle, prompts, config, temperature, seed_of(config, "decoding", t, r), oracle, context, generate)
                    rows.append({"temperature": temperature, "replicate": r, **row})
                    rs.add_accounting(session["by_ledger"].setdefault(part, {}), row)
        write_json(path, {"part": part, "policy": p["id"], "kind": p["kind"], "arm": p["arm"], "condition": p["condition"], "index": p["index"], "scale": p.get("scale"),
                          "z_sha256": p["z_sha256"], "behaviour": behaviour, "cells": rows,
                          "record": {"seconds": round(time.perf_counter() - started, 3), "finished": utc_now(), "smoke": handle.machine["smoke"]}})
        session["units"] += 1
        reward = {temperature: float(np.mean([row["rewards"][PRIMARY] for row in rows if row["temperature"] == temperature])) for temperature in config["temperatures"]}
        log(f"{part} {p['id']}: reward " + ", ".join(f"{v:.6f} at {t:g}" for t, v in reward.items()) + f"; ledger {oracle.counters()['oracle_calls_unique']} new evaluations")


def run_generate(config: dict, inputs: dict, out_root: Path, handle, arms, bank: OracleBank, *, parts: Sequence[str] = PARTS, generate: "Callable | None" = None,
                 limit: "int | None" = None, log=print) -> dict:
    """The parts in their order: the KL measurements (no oracle), then the held-out evaluations. Returns the session's record. ``generate`` replaces the generation call in tests."""
    import torch

    session: dict[str, Any] = {"started": utc_now(), "parts": list(parts), "units": 0, "stopped_at_limit": False, "by_ledger": {}}
    for space in arms.spaces.values():
        if not space.is_restored():
            raise RuntimeError("a search space is not at the SFT anchor")
    kl = None
    if "kl" in parts:
        kl = run_kl(config, inputs, out_root, handle, arms, log=log)
    for part in EVALUATED:
        if part not in parts or session["stopped_at_limit"]:
            continue
        if kl is None:
            if not (out_root / KL).exists():
                raise SystemExit("the KL part runs before any held-out evaluation")
            kl = read_json(out_root / KL)
        if kl["inputs_sha256"] != config["inputs"]["sha256"]:
            raise SystemExit("the KL measurements were made with other frozen inputs")
        run_part(config, inputs, out_root, handle, arms, bank, part, kl, session, generate=generate, limit=limit, log=log)
    for space in arms.spaces.values():
        space.restore_anchor()
    for totals in session["by_ledger"].values():
        totals["generation_seconds"], totals["scoring_seconds"] = round(totals["generation_seconds"], 2), round(totals["scoring_seconds"], 2)
    session.update(finished=utc_now(), generation_attempts=sum(t["generation_attempts"] for t in session["by_ledger"].values()),
                   generation_seconds=round(sum(t["generation_seconds"] for t in session["by_ledger"].values()), 2),
                   scoring_seconds=round(sum(t["scoring_seconds"] for t in session["by_ledger"].values()), 2), oracle=bank.record(),
                   secondary_comparison=None if kl is None else kl["secondary_comparison"],
                   peak_gpu_memory_mib=round(torch.cuda.max_memory_allocated(handle.device) / 2**20, 1) if handle.device.type == "cuda" else None)
    return session


def units_state(config: dict, inputs: dict, out_root: Path) -> dict[str, Any]:
    """What is done: the KL part, and per evaluated part the units that exist of those it schedules."""
    kl = read_json(out_root / KL) if (out_root / KL).exists() else None
    out: dict[str, Any] = {"kl": kl is not None, "secondary_comparison": None if kl is None else kl["secondary_comparison"]}
    for part in EVALUATED:
        policies = policies_of(inputs, kl, part) if (part == "primary" or kl is not None) else []
        out[part] = {"scheduled": len(policies) if (part == "primary" or kl is not None) else None, "done": sum(unit_file(out_root, part, p["id"]).exists() for p in policies)}
    out["complete"] = bool(kl is not None and all(out[part]["done"] == out[part]["scheduled"] for part in EVALUATED))
    return out


def generate(config: dict, args, verified: dict) -> int:
    import torch

    from run_marge import InputAudit

    if not config["approval"]["approved"]:
        raise SystemExit(f"configuration {config['name']} is not approved")
    parts = [p for p in PARTS if p in args.parts.split(",")]
    if set(args.parts.split(",")) - set(PARTS) or not parts:
        raise SystemExit(f"--parts names parts of {PARTS}")
    home = (ROOT / config["out_dir"]).resolve()
    out_root = (args.out_dir or home).resolve()
    if args.smoke and out_root == home:
        raise SystemExit("a smoke run needs --out-dir outside the experiment's folder")
    if not args.smoke and out_root != home:
        raise SystemExit(f"the experiment's folder is {config['out_dir']}; another folder is for --smoke")
    out_root.mkdir(parents=True, exist_ok=True)
    state_path = out_root / RUN
    config_hash = sha256(args.config)
    state = read_json(state_path) if state_path.exists() else {"name": config["name"], "config": {"file": recorded(args.config), "sha256": config_hash},
                                                                "inputs_sha256": config["inputs"]["sha256"], "sessions": []}
    if state["config"]["sha256"] != config_hash:
        raise SystemExit(f"{out_root} was started with another configuration")
    if (out_root / SUMMARY).exists() and units_state(config, verified["inputs"], out_root)["complete"]:
        raise SystemExit(f"{out_root} holds a finished result; it is not repeated into")
    audit = InputAudit().install()
    allowed = [ROOT / "data" / "ga_init" / config["ga"]["run"], ROOT / config["checkpoint"]["basis"]["file"], out_root, verified["folder"].parent]
    audit.allow(*[p for p in allowed if p.resolve().is_relative_to(ROOT)])
    started = time.perf_counter()
    handle = load_model(config["checkpoint"], checkpoint_roots(args.checkpoint_root), numerics=config["numerics"], manifest=config["manifest"], smoke=args.smoke)
    if handle.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(handle.device)
    arms = build_arms(handle.model, verified["basis"])
    policy_check = check_policies(config, verified["inputs"], arms)  # on the model that generates, not only on the adapter's tensors
    bank = OracleBank(config, out_root, verified["labels"], audit.guard)
    session = run_generate(config, verified["inputs"], out_root, handle, arms, bank, parts=parts, limit=args.limit, log=lambda message: print(message, flush=True))
    integrity = {"sft_adapter_restored_bit_for_bit": all(space.is_restored() for space in arms.spaces.values()),
                 "base_weights_unchanged": handle.base_weights_digest() == handle.base_digest, "adapter_file_unchanged": handle.adapter_file_sha256() == config["checkpoint"]["sha256"]}
    own = (recorded(out_root),) if out_root.is_relative_to(ROOT) else ()
    session.update(wall_seconds=round(time.perf_counter() - started, 1), machine=handle.machine, code=code_state(), command=" ".join(sys.argv), integrity=integrity,
                   policy_check=policy_check, inputs_audit=audit.summary(own), packages={n: importlib.metadata.version(n) for n in ("torch", "transformers", "peft", "numpy")})
    state["sessions"].append(session)
    state["units"] = units_state(config, verified["inputs"], out_root)
    write_json(state_path, state)
    audit.guard()
    new = sum(o["ledger_after"]["oracle_calls_unique"] - o["ledger_before"]["oracle_calls_unique"] for o in session["oracle"].values())
    print(f"units {json.dumps(state['units'])}; this session: {session['units']} evaluation units, {session['generation_attempts']} generation attempts, "
          f"{session['generation_seconds']} s of generation, {new} new oracle evaluations on {len(session['oracle'])} ledgers; integrity {integrity}")
    return 0 if all(integrity.values()) else 1


# ---------------------------------------------------------------- the summary stage (CPU, no base model, no oracle call)


def tables_of(config: dict, inputs: dict, out_root: Path, part: str, policies: Sequence[dict], archive: set) -> tuple[dict, dict, list]:
    """Per policy that has a unit: its unit and, per temperature, the per-prompt table of its evaluations."""
    panel = inputs["panel"]
    units, tables, missing = {}, {}, []
    for p in policies:
        path = unit_file(out_root, part, p["id"])
        if not path.exists():
            missing.append([part, p["id"]])
            continue
        unit = read_json(path)
        if unit["z_sha256"] != p["z_sha256"]:
            raise SystemExit(f"{part} {p['id']}: the unit was generated with other coordinates than the frozen ones")
        per_temperature = []
        for t, temperature in enumerate(config["temperatures"]):
            rows = sorted((row for row in unit["cells"] if row["temperature"] == temperature), key=lambda row: row["replicate"])
            if [row["replicate"] for row in rows] != list(range(config["replicates"])) or any(row["decoding_seed"] != seed_of(config, "decoding", t, row["replicate"]) for row in rows):
                raise SystemExit(f"{part} {p['id']}: an evaluation did not use the scheduled decoding seed")
            table = um.prompt_table(rows, panel["fitness"], panel["sequences"], config["responses"], archive)
            for r, row in enumerate(rows):  # the analysis reads the evaluator's rewards, it does not replace them
                if abs(float(table["by_replicate"][PRIMARY][r]) - row["rewards"][PRIMARY]) > TOLERANCE:
                    raise SystemExit(f"{part} {p['id']}: the reward recomputed from the stored fitness differs from the evaluator's")
            per_temperature.append(table)
        units[p["id"]], tables[p["id"]] = unit, per_temperature
    return units, tables, missing


def collect_part(config: dict, inputs: dict, part: str, policies: Sequence[dict], units: dict, tables: dict, reference: list, kl: dict, reference_unit: dict) -> dict:
    """The tables of one evaluated part: every policy against the SFT model, every guided step against its reversed step and its controls."""
    a, panel = config["analysis"], inputs["panel"]
    n, temperatures = panel["prompts"], config["temperatures"]
    index = um.bootstrap_index(n, a["bootstrap_resamples"], a["seed"])
    strata = [np.array([j for j, s in enumerate(panel["stratum"]) if s == k], dtype=int) for k in range(len(panel["strata_boundaries"]) + 1)]
    strata_index = [um.bootstrap_index(len(members), a["bootstrap_resamples"], a["seed"] + 1 + k) if len(members) else None for k, members in enumerate(strata)]
    known = kl["primary"] if part == "primary" else {m["id"]: m["behaviour"] for m in kl["secondary"]["policies"]}
    attempts = per_policy_attempts(config) // len(temperatures)

    def by_stratum(first, second, metric):
        return [{"stratum": k, "prompts": int(len(members)), **(um.paired(first, second, metric, strata_index[k], members) if len(members) else {"difference": None, "interval_95": None})}
                for k, members in enumerate(strata)]

    out_policies = []
    for p in policies:
        if p["id"] not in tables:
            continue
        unit = units[p["id"]]
        rows = []
        for t, temperature in enumerate(temperatures):
            table, ref = tables[p["id"]][t], reference[t]
            cells = sorted((row for row in unit["cells"] if row["temperature"] == temperature), key=lambda row: row["replicate"])
            sft_cells = sorted((row for row in reference_unit["cells"] if row["temperature"] == temperature), key=lambda row: row["replicate"])
            rows.append({
                "temperature": temperature, "metrics": {m: um.value(table, m) for m in um.METRICS},
                "responses_identical_to_sft": um.identical_share(cells, sft_cells) if p["kind"] != "sft" else None,
                "change_from_sft": {m: um.paired(table, ref, m, index) for m in um.METRICS} if p["kind"] != "sft" else None,
                "prompts_against_sft": um.prompt_changes(table, ref) if p["kind"] != "sft" else None,
                "by_stratum": [{"stratum": k, "prompts": int(len(members)), "value": um.value(table, PRIMARY, members) if len(members) else None} for k, members in enumerate(strata)],
                "by_replicate": {m: [float(v) for v in values] for m, values in table["by_replicate"].items()},
                "distinct_improving_sequences": len(table["distinct_improving"]), "distinct_novel_improving_sequences": len(table["distinct_novel_improving"]),
                "distinct_improving_per_1000_attempts": 1000 * len(table["distinct_improving"]) / attempts, "generation_attempts": attempts,
                "accounting": {name: sum(row["accounting"][name] for row in cells) for name in rs.ACCOUNTING},
                "generation_seconds": sum(row["seconds"] for row in cells), "scoring_seconds": sum(row["accounting"]["scoring_seconds"] for row in cells)})
        behaviour = None
        if p["kind"] != "sft":
            behaviour = {**known[p["id"]], "coordinate_rms": p["coordinate_rms"], "scale": p.get("scale", 1.0), "kl_in_place_at_evaluation": unit["behaviour"]["kl_mean"]}
            if part == "secondary":
                behaviour.update(reached=p["reached"], capped=p["capped"])
        out_policies.append({"id": p["id"], "kind": p["kind"], "arm": p["arm"], "condition": p["condition"], "index": p["index"], "behaviour": behaviour, "by_temperature": rows})

    def table_of(policy_id, t):
        return tables[policy_id][t] if policy_id in tables else None

    out_conditions = []
    for c in config["conditions"]:
        cid, arm = condition_id(c), c["arm"]
        if f"guided-{cid}" not in tables:
            continue
        rows = []
        for t, temperature in enumerate(temperatures):
            guided, reversed_, ref = table_of(f"guided-{cid}", t), table_of(f"reversed-{cid}", t), reference[t]
            ambient = [tables[p["id"]][t] for p in policies if p["kind"] == "ambient" and p["arm"] == arm and p["id"] in tables]
            permuted = [tables[p["id"]][t] for p in policies if p["kind"] == "permuted" and p["condition"] == cid and p["id"] in tables]
            comparisons = {}
            for m in COMPARED:
                comparisons[m] = {"sft_value": um.value(ref, m), "guided_value": um.value(guided, m), "guided_minus_sft": um.paired(guided, ref, m, index),
                                  "reversed_minus_sft": um.paired(reversed_, ref, m, index) if reversed_ is not None else None,
                                  "guided_minus_reversed": um.paired(guided, reversed_, m, index) if reversed_ is not None else None,
                                  "ambient": um.against_controls(guided, ambient, ref, m, index), "permuted": um.against_controls(guided, permuted, ref, m, index)}
            rows.append({"temperature": temperature, "comparisons": comparisons, "prompts_against_sft": um.prompt_changes(guided, ref),
                         "prompts_against_reversed": um.prompt_changes(guided, reversed_) if reversed_ is not None else None,
                         "by_stratum": {m: {"guided_minus_sft": by_stratum(guided, ref, m), "guided_minus_reversed": by_stratum(guided, reversed_, m) if reversed_ is not None else None,
                                            "guided_minus_mean_ambient": by_stratum(guided, ambient, m) if ambient else None,
                                            "guided_minus_mean_permuted": by_stratum(guided, permuted, m) if permuted else None} for m in (PRIMARY, "best_of_k_improvement")}})
        out_conditions.append({"condition": cid, "arm": arm, "target": c["q"], "by_temperature": rows})

    scales = []
    for arm in arms_of(config):
        members = sorted((c for c in config["conditions"] if c["arm"] == arm), key=lambda c: c["q"])
        for x, low in enumerate(members):
            for high in members[x + 1:]:
                ids = [f"guided-{condition_id(low)}", f"guided-{condition_id(high)}"]
                if all(i in tables for i in ids):
                    scales.append({"arm": arm, "smaller": condition_id(low), "larger": condition_id(high),
                                   "by_temperature": [{"temperature": temperature, "larger_minus_smaller": {m: um.paired(tables[ids[1]][t], tables[ids[0]][t], m, index) for m in COMPARED}}
                                                      for t, temperature in enumerate(temperatures)]})
    sft = [{"temperature": temperature, "metrics": {m: um.value(reference[t], m) for m in um.METRICS}, "distinct_improving_sequences": len(reference[t]["distinct_improving"]),
            "distinct_novel_improving_sequences": len(reference[t]["distinct_novel_improving"]),
            "by_stratum": [{"stratum": k, "prompts": int(len(members)), "value": um.value(reference[t], PRIMARY, members) if len(members) else None} for k, members in enumerate(strata)]}
           for t, temperature in enumerate(temperatures)]
    return {"sft": sft, "policies": out_policies, "conditions": out_conditions, "perturbation_scales": scales}


def collect(config: dict, inputs: dict, out_root: Path, labels: dict, *, allow_missing: bool = False) -> dict:
    """Every table of the screening, from the stored units."""
    if not (out_root / KL).exists():
        raise SystemExit("the KL part is not there: nothing to summarize")
    kl, archive = read_json(out_root / KL), set(labels)
    if kl["inputs_sha256"] != config["inputs"]["sha256"]:
        raise SystemExit("the KL measurements were made with other frozen inputs")
    out: dict[str, Any] = {"missing_units": []}
    reference = reference_unit = None
    for part in EVALUATED:
        policies = policies_of(inputs, kl, part)
        if not policies:
            out[part] = None
            continue
        units, tables, missing = tables_of(config, inputs, out_root, part, policies, archive)
        out["missing_units"] += missing
        if part == "primary":
            if "sft" not in tables:
                raise SystemExit("the unchanged SFT model has no unit: nothing to compare with")
            reference, reference_unit = tables["sft"], units["sft"]
        if missing and not allow_missing:
            raise SystemExit(f"{len(missing)} units are missing, the first {missing[0]}; the generate stage is not finished")
        out[part] = collect_part(config, inputs, part, policies, units, tables, reference, kl, reference_unit) if tables else None
    spaces = arms_of(config)
    out["behaviour"] = {"typical_kl_by_space": kl["typical_kl_by_space"], "ratios": kl["ratios"], "ratio_allowed": kl["ratio_allowed"], "secondary_comparison": kl["secondary_comparison"],
                        "spaces_in_a_pair_beyond_the_ratio": kl["spaces_in_a_pair_beyond_the_ratio"], "target": kl["target"], "max_scale": kl["max_scale"], "tolerance": kl["tolerance"],
                        "not_reached": kl["secondary"]["not_reached"], "capped": kl["secondary"]["capped"], "prefixes": kl["prefixes"], "positions": kl["positions"],
                        "kl_by_space_and_kind": {arm: {kind: [kl["primary"][p["id"]]["kl_mean"] for p in inputs["policies"] if p["arm"] == arm and p["kind"] == kind] for kind in KINDS[1:]} for arm in spaces},
                        "matched_kl_by_space_and_kind": {arm: {kind: [m["kl"] for m in kl["secondary"]["policies"] if m["arm"] == arm and m["kind"] == kind] for kind in KINDS[1:]} for arm in spaces},
                        "largest_relative_deviation_of_realized_from_analytic": max(abs(v["realized_displacement"] / v["analytic_displacement"] - 1.0) for v in kl["primary"].values())}
    return out


def summarize(config: dict, args, verified: dict) -> int:
    from product_svd_update_report import report

    out_root = (args.out_dir or ROOT / config["out_dir"]).resolve()
    state = read_json(out_root / RUN)
    if state["config"]["sha256"] != sha256(args.config):
        raise SystemExit(f"{out_root} was generated with another configuration")
    inputs = verified["inputs"]
    tables = collect(config, inputs, out_root, verified["labels"], allow_missing=args.allow_missing)
    sessions = state["sessions"]
    by_ledger: dict[str, dict] = {}
    for part in EVALUATED:
        if tables[part] is None:
            continue
        rows = [row for p in tables[part]["policies"] for row in p["by_temperature"]]
        ledgers = [s["oracle"][part] for s in sessions if part in s.get("oracle", {})]
        by_ledger[part] = {**{name: sum(row["accounting"][name] for row in rows) for name in rs.ACCOUNTING}, "budget": config["oracle"][f"budget_{part}"],
                           "policies": len(tables[part]["policies"]), "generation_seconds": sum(row["generation_seconds"] for row in rows), "scoring_seconds": sum(row["scoring_seconds"] for row in rows),
                           "ledger_new_evaluations": ledgers[-1]["ledger_after"]["oracle_calls_unique"] if ledgers else None, "experiment_id": ledgers[-1]["experiment_id"] if ledgers else None}
    scheduled = scheduled_attempts(config)
    if not tables["missing_units"] and by_ledger["primary"]["generation_attempts"] != scheduled["primary"]:
        raise SystemExit("the stored units do not hold the scheduled generation attempts")
    if any(row["oracle_calls_unique"] > row["budget"] for row in by_ledger.values()):
        raise SystemExit("a ledger holds more new evaluations than its cap")
    panel = inputs["panel"]
    summary = {
        "name": config["name"], "kind": config["kind"], "version": VERSION, "config": {"file": recorded(args.config), "sha256": sha256(args.config)}, "smoke": any(s["machine"]["smoke"] for s in sessions),
        "partial": bool(tables["missing_units"]),
        "setup": {"checkpoint": config["checkpoint"]["label"], "basis": config["checkpoint"]["basis"], "source": config["source"], "conditions": [{"condition": condition_id(c), **c} for c in config["conditions"]],
                  "update": config["update"], "temperatures": config["temperatures"], "primary_temperature": config["primary_temperature"], "replicates": config["replicates"],
                  "responses": config["responses"], "metrics": um.METRIC_NOTES, "behaviour_matching": config["behaviour_matching"], "analysis": config["analysis"],
                  "panel": {key: panel[key] for key in ("source", "prompts", "strata_boundaries", "fitness_distribution", "pool", "overlap", "prompts_sha256")},
                  "panel_by_stratum": [panel["stratum"].count(k) for k in range(len(panel["strata_boundaries"]) + 1)],
                  "reserved": {"prompts": len(panel["reserved"]["sequences"]), "by_stratum": panel["reserved"]["by_stratum"], "overlap": panel["reserved"]["overlap"]},
                  "gradients": {name: {key: g[key] for key in ("arm", "target", "sigma", "directions", "blocks", "replicates", "gradient_norm", "gradient_sha256", "checks")} for name, g in inputs["gradients"].items()},
                  "gradient_agreement_within_a_space": inputs["gradient_agreement_within_a_space"],
                  "policies": [{key: p.get(key) for key in ("id", "kind", "arm", "condition", "index", "seed", "z_sha256", "coordinate_rms", "effective_displacement", "fixed_points",
                                                             "effective_cosine_with_the_guided_step", "effective_cosine_with_the_guided_steps")} for p in inputs["policies"]],
                  "seeds": {" ".join(str(x) for x in key): value for key, value in seed_schedule(config).items()}, "checks": verified["checks"]},
        **tables,
        "accounting": {"sessions": len(sessions), "by_ledger": by_ledger, "scheduled": scheduled,
                       "generation_attempts": sum(row["generation_attempts"] for row in by_ledger.values()),
                       **{key: sum(row[key] for row in by_ledger.values()) for key in ("oracle_calls_unique", "oracle_calls_total", "cache_hits")},
                       "generation_seconds": sum(row["generation_seconds"] for row in by_ledger.values()), "scoring_seconds": sum(row["scoring_seconds"] for row in by_ledger.values()),
                       "wall_seconds": sum(s["wall_seconds"] for s in sessions), "device": sessions[-1]["machine"]["device"],
                       "peak_gpu_memory_mib": max((s["peak_gpu_memory_mib"] for s in sessions if s["peak_gpu_memory_mib"] is not None), default=None),
                       "units": state.get("units"),
                       "ledgers_agree_with_the_units": all(row["ledger_new_evaluations"] in (None, row["oracle_calls_unique"]) for row in by_ledger.values()),
                       "integrity": {key: all(s["integrity"][key] for s in sessions) for key in sessions[-1]["integrity"]}},
        "record": {"finished": utc_now(), "code": code_state(), "command": " ".join(sys.argv)},
    }
    (out_root / SUMMARY).write_text(dump(summary), encoding="utf-8", newline="\n")
    (out_root / REPORT).write_text(report(summary), encoding="utf-8", newline="\n")
    print(f"wrote {recorded(out_root / SUMMARY)} and {recorded(out_root / REPORT)}")
    if args.figures:
        from product_svd_update_figures import figures

        for path in figures(summary, args.figures):
            print(f"wrote {recorded(path)}")
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    config = load_config(args.config)
    if args.stage == "freeze":
        return freeze(config, args)
    if args.stage == "generate":
        set_numerics_environment(config)
    verified = verify(config, checkpoint_roots(args.checkpoint_root), audit=args.stage == "check")
    if args.stage == "check":
        inputs = verified["inputs"]
        print(json.dumps({"policies": verified["checks"]["policies"], "gradients": verified["checks"]["gradients"], "panel": {"prompts": inputs["panel"]["prompts"],
                          "by_stratum": [inputs["panel"]["stratum"].count(k) for k in range(len(inputs["panel"]["strata_boundaries"]) + 1)], "reserved": len(inputs["panel"]["reserved"]["sequences"])},
                          "kl_prefixes": len(inputs["kl_prefixes"]["prompts"]), "scheduled_generation_attempts": scheduled_attempts(config),
                          "oracle_caps": {"primary": config["oracle"]["budget_primary"], "secondary": config["oracle"]["budget_secondary"]}}, indent=2))
        print("check passed; nothing was generated and no oracle was called" + ("" if config["approval"]["approved"] else "; this configuration is NOT approved"))
        return 0
    return generate(config, args, verified) if args.stage == "generate" else summarize(config, args, verified)


if __name__ == "__main__":
    sys.exit(main())
