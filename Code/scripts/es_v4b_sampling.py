#!/usr/bin/env python
"""ES sampling and computational allocation study (M4D-V4B): which decoding, estimator and split of one generation budget gives the most useful ES step?

    python scripts/es_v4b_sampling.py --config configs/diagnostics/es_v4b_sampling_v1.json check
    python scripts/es_v4b_sampling.py --config CONFIG freeze                                   # CPU; writes the frozen inputs once, never again
    python scripts/es_v4b_sampling.py --config CONFIG [--out-dir results/es/<folder>] generate [--states E,M] [--parts PART,...] [--stop-after STATE:PART[:UNITS]]   # GPU
    python scripts/es_v4b_sampling.py --config CONFIG compare DIR DIR                          # CPU; an uninterrupted run against an interrupted and resumed one
    python scripts/es_v4b_analysis.py --config CONFIG [--out-dir results/es/<folder>] [--figures docs/figures/<name>]   # CPU; the reports

The instruction of 2026-12-10 (docs/LLOME_ES_V4B_INSTRUCTIONS.md; state,
readings and departures in docs/ES_V4B.md). A diagnostic at two fixed states,
not an optimization run: state ``E`` is the SFT adapter (``z = 0``) with
prompts of the initial GA archive, state ``M`` the mean arm A of M4D-V3 held at
the beginning of its round 3 with prompts of the archive it had then. No
archive evolves and every candidate adapter is one step from its state's mean.
Model, reward, rank-scaling parameterization, sigma, update size and the
stochastic training temperature are those of M4D-V3 and M4D-V4A, through the
same modules (``llome_es.es.evaluator.evaluate_model`` for every reward).

**Parts of ``generate``**, per state, in this order; each skips what a record
says is done, so an interrupted session is continued by running the stage again.

``gradient``  The nested observation collection. One bank of independent
    standard normal directions per state; four estimator families (greedy or
    stochastic decoding by antithetic or forward finite differences), each
    collected once on canonical chunks of the training panel, and one further
    decoding replicate for the historical reference. Every evaluation is one
    chunk of prompts under one seed, so a chunk always has the same prompt
    order and batch layout. Stochastic antithetic pairs share a decoding seed
    that depends on (direction, replicate, chunk) and not on the sign;
    stochastic forward candidates share the seed of their block's baseline,
    which depends on (block, chunk) and not on the direction. Greedy decoding
    is ``do_sample=False``. At the end ``gradient.json`` holds every
    observation; an unscheduled one is ``null``.
``policies``  Every estimator of the matrix is reconstructed from its family's
    observations and gives one candidate, a normalized step from the state's
    mean; ambient random steps and, per estimator, one random step in the span
    of its sampled directions, of the same coordinate root mean square. A
    function of ``gradient.json`` and the controls' seeds only; written once.
``evaluate``  Every policy on the state's held-out screening panel at two
    temperatures (decoding replicates whose seeds do not depend on the
    policy) and once greedily. A candidate whose gradient was exactly zero is
    the unchanged mean: its evaluation refers to the mean's and nothing is
    generated for it.

**Inputs.** ``freeze`` derives the two states' means, archives' identities and
panels from the pinned files of the GA archive and of arm A of M4D-V3 and
writes them to one file, pinned by hash in the configuration. ``generate``
reads that file, the SFT checkpoint and its own folder, and nothing else under
``data/``, ``results/`` or ``checkpoints/``.

**What the labels are.** Diagnostic information on the study's own ledgers (one
per state, both empty at the start): they enter no archive and choose no seed,
prompt, decoding setting or training data of any run.

``--smoke`` runs ``generate`` on a machine that is not the manifest's, into
another folder: a functional check whose outputs are marked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import es_v4a_fixed_state as v4a  # noqa: E402
import es_v4a_math as vm  # noqa: E402
import es_v4b_math as vb  # noqa: E402
from es_v2_followup_common import (GA_ROOT, SELECTED, code_state, derived_seed, integrity, load_model, put_mean, read_json, read_jsonl, recorded,  # noqa: E402
                                   set_numerics_environment, sha256, utc_now, vector_sha256, warm_up, write_json, write_jsonl)
from es_v4a_fixed_state import Stopped, check_limit, content_digest, finish_unit, timing, unit_done, unit_files  # noqa: E402

STAGES = ("check", "freeze", "generate", "compare")
PARTS = ("gradient", "policies", "evaluate")
STATES = ("E", "M")
PANELS = ("training", "screening", "confirmation")
COHORTS = ("R", "E", "H")
CONFIG_KEYS = {"name", "kind", "purpose", "approval", "checkpoint", "instance_id", "parameterization", "sources", "inputs", "seed", "states", "panels", "gradient", "policies",
               "evaluation", "generation", "oracle", "analysis", "numerics", "manifest", "scheduled_generation_attempts", "out_dir"}
#: The substreams of the study's master seed. The position is part of the derivation: never reorder, only append.
STREAMS = ("direction", "panel", "antithetic_decoding", "forward_decoding", "ambient_control", "in_span_control", "evaluation_decoding", "analysis")
SEED_RULE = "numpy.random.SeedSequence(master, spawn_key=(stream, *key)).generate_state(1)[0], stream the position in seed.streams"
SHARED_BLOCKS = ("checkpoint", "instance_id", "numerics", "manifest")
RUN, LEDGER, GRADIENT, POLICIES, EVALUATION = "run.json", "ledger.jsonl", "gradient.json", "policies.json", "evaluation.json"
#: Greedy decoding draws nothing. The evaluator still takes a seed; this one is passed and recorded as not used.
GREEDY_SEED = 0


# ---------------------------------------------------------------- configuration, seeds, schedule


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, help="default: the configuration's out_dir")
    p.add_argument("stage", choices=STAGES)
    p.add_argument("folders", nargs="*", type=Path, help="compare: the uninterrupted folder and the interrupted and resumed one")
    p.add_argument("--states", help=f"generate: a comma-separated subset of {', '.join(STATES)} (default: both, in that order)")
    p.add_argument("--parts", help=f"generate: a comma-separated subset of {', '.join(PARTS)} (default: all, in that order)")
    p.add_argument("--stop-after", help="generate: STATE:PART, or STATE:PART:UNITS to stop after that many new units of that part in this session")
    p.add_argument("--smoke", action="store_true", help="a functional check on another machine than the manifest's; outputs are marked")
    return p.parse_args(argv)


def load_config(path: Path) -> dict:
    config = read_json(path)
    missing, extra = CONFIG_KEYS - set(config), set(config) - CONFIG_KEYS
    if missing or extra:
        raise SystemExit(f"{path}: missing keys {sorted(missing)}, unknown keys {sorted(extra)}")
    if config["seed"]["streams"] != list(STREAMS) or config["seed"]["rule"] != SEED_RULE:
        raise SystemExit(f"every seed is {SEED_RULE} over the streams {STREAMS}")
    if list(config["states"]) != list(STATES):
        raise SystemExit(f"the states are {STATES}, in that order")
    return config


def seed_of(config: dict, stream: str, *key: int) -> int:
    return derived_seed(config["seed"]["master"], STREAMS.index(stream), *key)


def estimators(config: dict) -> list[dict]:
    return config["gradient"]["estimators"]


def estimator_ids(config: dict) -> list[str]:
    return [e["id"] for e in estimators(config)]


def policy_names(config: dict) -> list[str]:
    return vb.policy_names(estimator_ids(config), config["policies"]["ambient_controls"])


def chunks_of(config: dict, prompts: int) -> int:
    chunk = config["panels"]["chunk"]
    if prompts % chunk:
        raise SystemExit(f"{prompts} prompts are not whole chunks of {chunk}")
    return prompts // chunk


def condition_names(config: dict) -> list[str]:
    ev = config["evaluation"]
    return [f"{t:g}" for t in ev["temperatures"]] + (["greedy"] if ev["greedy"] else [])


def unit_plan(config: dict) -> list[dict]:
    """The units of the gradient collection of one state, in their fixed order: greedy and stochastic antithetic, greedy and stochastic forward (baselines first), the reference's further replicates."""
    g, n, size = config["gradient"], config["panels"]["training"], config["gradient"]["unit_directions"]
    plan: list[dict] = []

    def groups(count):
        return [list(range(a, min(a + size, count))) for a in range(0, count, size)]

    for family in ("g_at", "s_at"):
        plan += [{"name": f"{family}_d{d[0]:03d}", "family": family, "kind": "antithetic", "directions": d, "replicate": 0} for d in groups(vb.family_schedule(g, family, n)["directions"])]
    for family in ("g_fd", "s_fd"):
        s = vb.family_schedule(g, family, n)
        plan.append({"name": f"{family}_base", "family": family, "kind": "baseline", "blocks": list(range(s["blocks"]))})
        plan += [{"name": f"{family}_d{d[0]:03d}", "family": family, "kind": "forward", "directions": d} for d in groups(s["directions"])]
    ref = g["reference"]
    for r in range(1, ref["replicates"]):
        plan += [{"name": f"ref{r}_d{d[0]:03d}", "family": "s_at", "kind": "reference", "directions": d, "replicate": r} for d in groups(ref["directions"])]
    return plan


def seed_schedule(config: dict) -> dict[tuple, int]:
    """Every seed the study derives from its master seed."""
    g, po, ev, n = config["gradient"], config["policies"], config["evaluation"], config["panels"]["training"]
    all_chunks = chunks_of(config, n)
    at, fd, ref = vb.family_schedule(g, "s_at", n), vb.family_schedule(g, "s_fd", n), g["reference"]
    keys: list[tuple] = []
    for s in range(len(STATES)):
        keys += [("direction", s, i) for i in range(g["directions"])]
        keys += [("antithetic_decoding", s, i, 0, c) for i in range(at["directions"]) for c in range(chunks_of(config, at["prompts"][i]))]
        keys += [("antithetic_decoding", s, i, r, c) for r in range(1, ref["replicates"]) for i in range(ref["directions"]) for c in range(chunks_of(config, ref["prompts"]))]
        keys += [("forward_decoding", s, b, c) for b in range(fd["blocks"]) for c in range(all_chunks)]
        keys += [("ambient_control", s, i) for i in range(po["ambient_controls"])] + [("in_span_control", s, e) for e in range(len(estimators(config)))]
        keys += [("evaluation_decoding", s, t, r) for t in range(len(ev["temperatures"])) for r in range(ev["replicates"])]
    keys += [("analysis", i) for i in range(8)]
    return {key: seed_of(config, *key) for key in keys}


def earlier_seeds(root: Path = ROOT) -> set[int]:
    """Every seed of M4D-V2, M4D-V3, their diagnostics and M4D-V4A (both configurations, with the direction seeds it took from M4D-V3)."""
    out = v4a.earlier_seeds(root)
    for name in ("es_v4a_fixed_state_v1.json", "es_v4a_fixed_state_integration.json"):
        config = read_json(root / "configs" / "diagnostics" / name)
        out |= set(v4a.seed_schedule(config).values()) | set(read_json(root / config["inputs"]["file"])["bank_a"]["direction_seeds"])
    return out


def scheduled_attempts(config: dict) -> dict[str, Any]:
    g, ev, panel = config["gradient"], config["evaluation"], config["panels"]
    physical = vb.physical_attempts(g, panel["training"])
    policies = len(policy_names(config))
    stochastic = policies * panel["screening"] * len(ev["temperatures"]) * ev["replicates"] * ev["candidates_per_prompt"]
    greedy = policies * panel["screening"] if ev["greedy"] else 0
    per_state = {"gradient": physical["total"], "evaluation_stochastic": stochastic, "evaluation_greedy": greedy, "total": physical["total"] + stochastic + greedy}
    return {"gradient_by_family": physical, "per_state": per_state, "states": len(STATES), "gradient": len(STATES) * physical["total"], "evaluation_stochastic": len(STATES) * stochastic,
            "evaluation_greedy": len(STATES) * greedy, "total": len(STATES) * per_state["total"]}


# ---------------------------------------------------------------- the pinned sources and the frozen inputs


def source_folder(config: dict, root: Path = ROOT) -> Path:
    return (root / config["sources"]["v3_arm_a"]["folder"]).resolve()


def ga_file(config: dict) -> Path:
    return GA_ROOT / config["sources"]["ga_run"] / "sequences.jsonl"


def sources_available(config: dict, root: Path = ROOT) -> bool:
    folder = source_folder(config, root)
    return ga_file(config).exists() and all((folder / name).exists() for name in config["sources"]["v3_arm_a"]["files"])


def load_sources(config: dict, root: Path = ROOT) -> dict:
    """The pinned files of the GA archive, of arm A of M4D-V3 and the frozen inputs of M4D-V4A (its prompts only), verified by hash. Read-only."""
    spec, folder = config["sources"]["v3_arm_a"], source_folder(config, root)
    state = read_json(folder / "run.json")
    if state["config_sha256"] != spec["config_sha256"] or state["arm"] != "es":
        raise SystemExit(f"{spec['folder']} is not the ES arm made with the configuration this study pins")
    for name, digest in spec["files"].items():
        if not (folder / name).exists():
            raise SystemExit(f"{spec['folder']}/{name} is missing (the run's large files are not in git: they are on the machine the run was made on and on the laptop)")
        if sha256(folder / name) != digest:
            raise SystemExit(f"{spec['folder']}/{name} is not the file this study pins")
    if sha256(ga_file(config)) != config["sources"]["ga_sequences_sha256"]:
        raise SystemExit("the GA archive is not the fixed baseline")
    earlier = config["sources"]["v4a_inputs"]
    if sha256(root / earlier["file"]) != earlier["sha256"]:
        raise SystemExit("the frozen inputs of M4D-V4A are not the file this study pins")
    m = config["states"]["M"]
    before = m["archive"]["before_round"]
    rounds = lambda number, name: read_json(folder / "rounds" / f"round_{number:02d}" / name)  # noqa: E731
    return {"run": state, "ga": read_jsonl(ga_file(config)), "archive": read_jsonl(folder / "archive.jsonl"), "rounds": read_json(folder / "checkpoint" / "rounds.json"),
            "collections": rounds(before - 1, "collections.json"), "panel": rounds(before, "panel.json"), "v4a": read_json(root / earlier["file"])}


def _key(s) -> tuple:
    return tuple(int(v) for v in s)


def _panel_block(sequences, fitness, meta, cells, seeds, subsets: "dict[str, int] | None" = None) -> dict:
    from llome_es.es.iterative import prompt_records, prompts_digest

    block = {"sequences": [list(s) for s in sequences], "fitness": fitness, "prompts_sha256": prompts_digest(prompt_records(sequences, dict(zip(sequences, fitness)))),
             "meta": meta, "cells": cells, "seeds": seeds, "fitness_distribution": {"all": vb.fitness_distribution(fitness)}}
    for name, size in (subsets or {}).items():
        block["fitness_distribution"][name] = vb.fitness_distribution(fitness[:size])
    return block


def build_state(config: dict, state: str, feasible: dict, describe, cells_of, avoid: set, archive_ids: list[str], mean: dict, eligibility: dict) -> dict:
    """The three frozen panels of one state. ``cells_of(excluded)`` gives the cells of a panel that must not hold the excluded sequences."""
    from llome_es.es.provenance import sequence_id

    spec, s = config["panels"], STATES.index(state)
    chunks = chunks_of(config, spec["training"])
    subsets = {f"P{spec['chunk'] * (c + 1)}": spec["chunk"] * (c + 1) for c in range(chunks)}
    out: dict[str, Any] = {"mean": mean, "archive": {**eligibility, "ids": archive_ids}}
    taken: set[tuple] = set()
    for p, name in enumerate(PANELS):
        seeds: dict[str, int] = {}

        def seed(i, p=p, seeds=seeds):
            seeds[str(i)] = seed_of(config, "panel", s, p, i)
            return seeds[str(i)]

        excluded = set() if name == "training" else taken | avoid  # the training panel is drawn from the whole eligible archive
        scale = spec[name] / spec["training"]
        cells = cells_of(excluded, scale)
        panel, meta, records = vb.nested_panel(cells, chunks if name == "training" else 1, seed)
        if len(panel) != spec[name] or len(set(panel)) != len(panel) or set(panel) & excluded:
            raise SystemExit(f"state {state}: the {name} panel is not {spec[name]} distinct prompts outside the excluded ones")
        for row, sequence in zip(meta, panel):
            row.update(id=sequence_id(sequence), fitness=feasible[sequence], tier=feasible[sequence], **describe(sequence), used_by_m4d_v4a=sequence in avoid)
            if name == "training":
                row["subsets"] = [label for label, size in subsets.items() if row["position"] < size]
        out[name] = _panel_block(panel, [feasible[x] for x in panel], meta, records, seeds, subsets if name == "training" else None)
        out[name]["shares_prompts_with_m4d_v4a_panels"] = sum(x in avoid for x in panel)
        taken |= set(panel)
    return out


def build_inputs(config: dict, src: dict) -> dict:
    """The frozen inputs, from the pinned sources: a function of the configuration and of those files only (no clock, no machine)."""
    from llome_es.es.eligibility import improvement_potential
    from llome_es.es.provenance import sequence_id

    v4a_prompts = {name: {_key(x) for x in src["v4a"][name]["sequences"]} for name in ("training", "panel_g", "panel_l", "elite")}
    avoid = set().union(*v4a_prompts.values())
    states: dict[str, Any] = {}

    # ---- state E: the SFT adapter and the initial GA archive
    ga = {_key(r["sequence"]): r for r in src["ga"]}
    ga_feasible = {x: float(r["raw_score"]) for x, r in ga.items() if r["feasible"]}

    def cells_e(excluded, scale):
        n = config["panels"]["training"] * scale
        if n != int(n):
            raise SystemExit("a held-out panel's size is not a whole multiple of the training panel's cells")
        return [{"label": "ga", "members": {x: f for x, f in ga_feasible.items() if x not in excluded}, "n": int(n), "reference": ga_feasible}]

    def describe_e(x):
        return {"origin": "initial_ga", "first_round": 0, "first_source": "initial_ga", "first_generation": ga[x]["first_generation"], "cohort": None, "slot": None,
                "in_the_eligible_archive": True}

    dimension = config["parameterization"]["dim"]
    zero = [0.0] * dimension
    states["E"] = build_state(config, "E", ga_feasible, describe_e, cells_e, avoid, sorted(sequence_id(x) for x in ga),
                              {"z": zero, "z_sha256": vector_sha256(zero), "source": "the SFT adapter: the anchor of the rank-scaling coordinates"},
                              {"description": "the fixed GA baseline archive", "sequences": len(ga), "feasible": len(ga_feasible),
                               "feasible_by_fitness": vb.fitness_distribution(list(ga_feasible.values()))["tiers"]})

    # ---- state M: the mean and the archive of arm A of M4D-V3 at the beginning of a round
    spec = config["states"]["M"]
    before, radii = spec["archive"]["before_round"], spec["radii"]
    stored = src["rounds"][spec["mean"]["after_round"] - 1]
    if stored["round"] != spec["mean"]["after_round"] or before != spec["mean"]["after_round"] + 1 or stored["arm"] != "es":
        raise SystemExit("the intermediate state is the mean after a round of the ES arm and the archive before the next round")
    if vector_sha256(stored["z"]) != stored["z_sha256"] or stored["z_sha256"] != spec["mean"]["z_sha256"] or len(stored["z"]) != dimension:
        raise SystemExit("the stored mean of the intermediate state does not have its recorded hash")
    snapshot = [r for r in src["archive"] if r["first_round"] < before]
    rows = {_key(r["sequence"]): r for r in snapshot}
    labels = {x: (float(r["fitness"]) if r["feasible"] else None) for x, r in rows.items()}
    feasible = {x: f for x, f in labels.items() if f is not None}
    if any(feasible.get(x) != f for x, f in ga_feasible.items()) or len(snapshot) != src["collections"]["sizes"]["cumulative_archive"]:
        raise SystemExit("the archive snapshot is not the archive the run held before the round, or does not hold the GA archive with its labels")
    by_id = {r["id"]: _key(r["sequence"]) for r in snapshot}
    collections = src["collections"]["collections"]
    refinement = {by_id[i] for i in collections["refinement"]}
    other = set().union(*({by_id[i] for i in collections[name]} for name in collections if name not in ("refinement", "first_discovered")))
    cohorts = {"R": {x for x in refinement if x in feasible}, "E": {x for x in other - refinement if x in feasible}}
    cohorts["H"] = set(feasible) - refinement - other
    potential = improvement_potential(labels, radii)
    known = {r: {x for x, p in potential.items() if p.eligible(r)} for r in radii}
    if {c: len(cohorts[c]) for c in COHORTS} != src["panel"]["eligible"] or src["panel"]["radii"] != radii or any(
            src["panel"]["improvement_eligible"][c] != {f"r{r}": len(cohorts[c] & known[r]) for r in radii} for c in COHORTS):
        raise SystemExit("the cohorts or the improvement-eligible prompts rebuilt from the archive are not those the run's own panel of that round records")
    cohort_of = {x: c for c in COHORTS for x in cohorts[c]}
    quotas = spec["quotas"]

    def cells_m(excluded, scale):
        cells = []
        for c in COHORTS:
            n_eligible, n_free = quotas[c]["eligible"] * scale, quotas[c]["unrestricted"] * scale
            if n_eligible != int(n_eligible) or n_free != int(n_free):
                raise SystemExit("a held-out panel's size is not a whole multiple of the training panel's cells")
            pool = {x: feasible[x] for x in cohorts[c] if x not in excluded}
            first = {x: f for x, f in pool.items() if x in known[radii[0]]}
            if len(first) < n_eligible:
                raise SystemExit(f"cohort {c} has {len(first)} improvement-eligible prompts at radius {radii[0]} for {int(n_eligible)} slots: the archive cannot support the panel")
            cells.append({"label": f"{c}:eligible_r{radii[0]}", "members": first, "n": int(n_eligible), "reference": {x: feasible[x] for x in cohorts[c] & known[radii[0]]}})
            cells.append({"label": f"{c}:unrestricted", "members": lambda chosen, pool=pool: {x: f for x, f in pool.items() if x not in chosen}, "n": int(n_free),
                          "reference": {x: feasible[x] for x in cohorts[c]}})
        return [cell for cell in cells if cell["n"]]

    def describe_m(x):
        r, p = rows[x], potential[x]
        return {"origin": r["origin"], "first_round": r["first_round"], "first_source": r["first_source"], "first_phase": r["first_phase"], "cohort": cohort_of[x],
                "in_the_eligible_archive": True, **{f"fitter_neighbours_r{k}": p.neighbours[k] for k in radii}, f"max_improvement_r{radii[0]}": p.max_improvement[radii[0]]}

    states["M"] = build_state(config, "M", feasible, describe_m, cells_m, avoid, sorted(r["id"] for r in snapshot),
                              {"z": [float(v) for v in stored["z"]], "z_sha256": stored["z_sha256"], "after_round": stored["round"],
                               "source": f"checkpoint/rounds.json of arm A of M4D-V3: the mean committed after round {stored['round']}, which round {before} started from"},
                              {"description": f"the archive arm A of M4D-V3 held before round {before} (rows first seen in rounds 0 to {before - 1})", "before_round": before,
                               "sequences": len(snapshot), "feasible": len(feasible), "cohorts": {c: len(cohorts[c]) for c in COHORTS},
                               "improvement_eligible": {c: {f"r{r}": len(cohorts[c] & known[r]) for r in radii} for c in COHORTS},
                               "feasible_by_fitness": vb.fitness_distribution(list(feasible.values()))["tiers"],
                               "prompts_of_the_runs_own_round_panel": [list(x) for x in map(_key, src["panel"]["sequences"])]})
    for row in states["M"]["training"]["meta"] + states["M"]["screening"]["meta"] + states["M"]["confirmation"]["meta"]:
        row["slot"] = row["cell"].split(":")[1]
    own = {_key(x) for x in src["panel"]["sequences"]}
    for name in PANELS:
        states["M"][name]["shares_prompts_with_the_runs_own_round_panel"] = sum(_key(x) in own for x in states["M"][name]["sequences"])
    v3 = config["sources"]["v3_arm_a"]
    return {"study": config["name"],
            "sources": {"v3_arm_a": {"folder": v3["folder"], "config_sha256": v3["config_sha256"], "files": v3["files"]}, "ga_run": config["sources"]["ga_run"],
                        "ga_sequences_sha256": config["sources"]["ga_sequences_sha256"], "v4a_inputs": config["sources"]["v4a_inputs"]["sha256"]},
            "avoided_for_the_held_out_panels": {"what": "every prompt of the panels T, G and L and of the elite seeds of M4D-V4A", "sequences": len(avoid),
                                                 **{f"m4d_v4a_{name}": len(v) for name, v in v4a_prompts.items()}},
            "states": states}


def load_inputs(config: dict, root: Path = ROOT) -> dict:
    path = root / config["inputs"]["file"]
    if not path.exists():
        raise SystemExit(f"{config['inputs']['file']} does not exist; run the freeze stage")
    if sha256(path) != config["inputs"]["sha256"]:
        raise SystemExit("the frozen inputs are not the file the configuration pins")
    return read_json(path)


def panel_records(inputs: dict, state: str, panel: str) -> list[dict]:
    """The prompt records of one frozen panel, in its frozen order."""
    from llome_es.es.iterative import prompt_records

    block = inputs["states"][state][panel]
    sequences = [tuple(x) for x in block["sequences"]]
    return prompt_records(sequences, dict(zip(sequences, block["fitness"])))


def freeze(config: dict, args) -> int:
    path = ROOT / config["inputs"]["file"]
    if path.exists():
        raise SystemExit(f"{config['inputs']['file']} exists; frozen inputs are written once")
    write_json(path, build_inputs(config, load_sources(config)))
    print(f"wrote {config['inputs']['file']}: sha256 {sha256(path)}")
    return 0


# ---------------------------------------------------------------- verification


def verify(config: dict, root: Path = ROOT) -> dict:
    """Check the configuration against the frozen inputs, the pinned sources where this machine has them, the settings of M4D-V3 and the earlier experiments' seeds. No model, no oracle call."""
    from llome_es.oracle import load_f2

    if load_f2().instance_id != config["instance_id"]:
        raise SystemExit("the configuration names another instance than the committed benchmark")
    inputs = load_inputs(config, root)
    v3 = read_json(source_folder(config, root) / "run.json")
    if v3["config_sha256"] != config["sources"]["v3_arm_a"]["config_sha256"]:
        raise SystemExit("the run the intermediate state comes from was made with another configuration than the one pinned")
    source = v3["config"]

    def plain(block):
        return {k: v for k, v in block.items() if k not in ("note", "selected_in")} if isinstance(block, dict) else block

    mismatches = [key for key in SHARED_BLOCKS if plain(config[key]) != plain(source[key])]
    if mismatches:
        raise SystemExit(f"the study is not on the model, instance, numerics or machine of M4D-V3: {mismatches}")
    g, po, ev, gen, spec = config["gradient"], config["policies"], config["evaluation"], config["generation"], config["panels"]
    same = [(g["sigma"], source["perturbation"]["sigma"]), (g["temperature"], source["training"]["temperature"]), (g["reward"], source["training"]["reward"]),
            (g["candidates_per_prompt"], source["training"]["candidates_per_prompt"]), (po["update_rms"], source["update"]["rms"]),
            (ev["temperatures"], [source["training"]["temperature"], source["transfer_evaluation"]["temperature"]]), (ev["candidates_per_prompt"], source["mean_evaluation"]["candidates_per_prompt"]),
            (config["parameterization"]["dim"], source["parameterization"]["dim"]), ([gen[k] for k in ("max_new_tokens", "top_p", "top_k", "precision")],
                                                                                    [source["generation"][k] for k in ("max_new_tokens", "top_p", "top_k", "precision")])]
    if any(a != b for a, b in same):
        raise SystemExit("sigma, the temperatures, the reward, the update size, the candidates per prompt or the generation settings are not those of M4D-V3")
    if g["candidates_per_prompt"] != 1 or ev["primary_temperature"] not in ev["temperatures"] or config["kind"] not in ("diagnostic", "integration"):
        raise SystemExit("one candidate per prompt in the collection; the primary temperature is one of the evaluation's; kind is 'diagnostic' or 'integration'")
    n = spec["training"]
    chunks_of(config, n)
    if g["directions"] != max(vb.family_schedule(g, family, n)["directions"] for family in vb.FAMILIES):
        raise SystemExit("the direction bank holds exactly the directions the largest family uses")
    if g["fd_blocks"] < 2 or g["reference"]["replicates"] < 2:
        raise SystemExit("the stochastic forward family has at least two decoding blocks and the reference at least two decoding replicates")
    ids = estimator_ids(config)
    if len(set(ids)) != len(ids) or any(not set(e) >= {"id", "decoding", "estimator", "prompts", "directions", "baselines"} for e in estimators(config)):
        raise SystemExit("every estimator has an id of its own, a decoding, an estimator, prompts, directions and baselines")
    for e in estimators(config):
        try:
            vb.check_estimator(e, g, n)
        except (ValueError, KeyError) as error:
            raise SystemExit(str(error)) from None
        chunks_of(config, e["prompts"])
    m = config["states"]["M"]
    if config["kind"] == "diagnostic":  # the full study is at the instruction's sizes; the reduced test is not
        quotas = {c: [source["training"]["panel"]["quotas"][c][k] * n // source["training"]["prompts"] for k in ("eligible", "unrestricted")] for c in COHORTS}
        full = [(n, 128), (spec["chunk"], 32), (g["nominal_attempts"], source["perturbation"]["directions"] * 2 * source["training"]["prompts"] * source["perturbation"]["decoding_replicates"]),
                ({c: [m["quotas"][c]["eligible"], m["quotas"][c]["unrestricted"]] for c in COHORTS}, quotas), (m["radii"], source["training"]["panel"]["radii"]),
                ([g["reference"][k] for k in ("directions", "prompts", "replicates")], [source["perturbation"]["directions"], source["training"]["prompts"], source["perturbation"]["decoding_replicates"]])]
        if any(a != b for a, b in full):
            raise SystemExit("the full study uses 128 training prompts in chunks of 32, the generation allowance of a round of M4D-V3, its cohort quotas scaled to the panel and its allocation as the reference")
    if sum(sum(q.values()) for q in m["quotas"].values()) != n:
        raise SystemExit("the cohort quotas of the intermediate state add up to the training panel")

    # ---- the frozen inputs
    if inputs["study"] != config["name"] or list(inputs["states"]) != list(STATES):
        raise SystemExit("the frozen inputs were made for another configuration")
    overlaps = {}
    for state in STATES:
        block = inputs["states"][state]
        sets = {name: {tuple(x) for x in block[name]["sequences"]} for name in PANELS}
        if any(len(block[name]["sequences"]) != spec[name] or len(sets[name]) != spec[name] for name in PANELS):
            raise SystemExit(f"state {state}: a frozen panel does not have its configured size, or repeats a sequence")
        if sets["training"] & sets["screening"] or sets["training"] & sets["confirmation"] or sets["screening"] & sets["confirmation"]:
            raise SystemExit(f"state {state}: the panels are not disjoint")
        if len(block["mean"]["z"]) != config["parameterization"]["dim"] or vector_sha256(block["mean"]["z"]) != block["mean"]["z_sha256"]:
            raise SystemExit(f"state {state}: the frozen mean does not have its recorded hash")
        overlaps[state] = {name: block[name]["shares_prompts_with_m4d_v4a_panels"] for name in PANELS}
    if any(inputs["states"]["E"]["mean"]["z"]) or inputs["states"]["M"]["mean"]["z_sha256"] != m["mean"]["z_sha256"]:
        raise SystemExit("state E is the SFT adapter (z = 0) and state M the pinned mean of arm A of M4D-V3")
    rebuilt = None
    if sources_available(config, root):
        rebuilt = build_inputs(config, load_sources(config, root)) == inputs
        if not rebuilt:
            raise SystemExit("the frozen inputs are not what the pinned sources give")

    # ---- seeds: distinct, and none is a seed of an earlier experiment
    mine = list(seed_schedule(config).values())
    if len(set(mine)) != len(mine):
        raise SystemExit("two seeds of the study are equal; use another master seed")
    clash = set(mine) & earlier_seeds(root)
    if clash:
        raise SystemExit(f"{len(clash)} seeds of the study are seeds of M4D-V2, M4D-V3, M4D-V4A or their diagnostics; use another master seed")

    scheduled = scheduled_attempts(config)
    if config["scheduled_generation_attempts"] != scheduled:
        raise SystemExit(f"the configuration's scheduled attempts are not the schedule's: {scheduled}")
    if config["oracle"]["budget_per_state"] != scheduled["per_state"]["total"]:
        raise SystemExit("the oracle cap of a state's ledger is its scheduled generation attempts")
    if Path(config["out_dir"]).name != config["name"]:
        raise SystemExit("the output folder carries the configuration's name")
    return {
        "name": config["name"], "approved": bool(config["approval"]["approved"]), "instance_id": config["instance_id"], "inputs_sha256": config["inputs"]["sha256"],
        "frozen_inputs_rebuilt_from_the_pinned_sources": rebuilt if rebuilt is not None else "the pinned sources are not on this machine: verified by hash only",
        "states": {state: {"mean_z_sha256": inputs["states"][state]["mean"]["z_sha256"], "feasible_archive": inputs["states"][state]["archive"]["feasible"]} for state in STATES},
        "panels": {name: spec[name] for name in PANELS}, "chunk": spec["chunk"], "panels_disjoint": True, "held_out_prompts_shared_with_m4d_v4a": overlaps,
        "estimators": {e["id"]: {"directions": e["directions"], "prompts": e["prompts"], "baselines": e["baselines"], "attempts": vb.nominal_attempts(e)} for e in estimators(config)},
        "policies_per_state": len(policy_names(config)), "gradient_units_per_state": len(unit_plan(config)), "direction_bank": g["directions"],
        "seeds": len(mine), "seeds_distinct": True, "seeds_fresh_against_v2_v3_v4a_and_their_diagnostics": True, "master_seed": config["seed"]["master"],
        "settings_equal_those_of_m4d_v3": True, "scheduled_generation_attempts": scheduled, "oracle_cap_per_state_ledger": config["oracle"]["budget_per_state"],
    }


# ---------------------------------------------------------------- part 1: the gradient observations


def add_counts(*tables) -> dict:
    """The sum of accounting tables, keeping the entries that are zero."""
    out: dict[str, int] = {}
    for table in tables:
        for name, value in table.items():
            out[name] = out.get(name, 0) + value
    return out


def state_folder(out_root: Path, state: str) -> Path:
    return out_root / state


def state_mean(inputs: dict, state: str):
    block = inputs["states"][state]["mean"]
    return np.asarray(block["z"], dtype=np.float64), block["z_sha256"]


def direction_seeds(config: dict, state: str) -> list[int]:
    return [seed_of(config, "direction", STATES.index(state), i) for i in range(config["gradient"]["directions"])]


def decoding_seed(config: dict, state: str, family: str, *, direction=None, replicate=0, block=None, chunk: int) -> int:
    """The decoding seed of one chunk evaluation. The sign is in no key; a forward candidate's key has its block and not its direction."""
    if family.startswith("g_"):
        return GREEDY_SEED
    s = STATES.index(state)
    if family == "s_at":
        return seed_of(config, "antithetic_decoding", s, direction, replicate, chunk)
    return seed_of(config, "forward_decoding", s, block, chunk)


def run_gradient(config: dict, inputs: dict, state: str, folder: Path, handle, oracle, *, generate=None, limit: "int | None" = None, log=print) -> dict:
    import torch

    from llome_es.es.evaluator import evaluation_context
    from llome_es.es.optimizer import IsotropicGaussian

    g, spec = config["gradient"], config["panels"]
    chunk, prompts = spec["chunk"], panel_records(inputs, state, "training")
    generation = {**config["generation"], "batch_prompts": chunk}  # one evaluation is one canonical chunk: the same prompt order and batch layout whenever it is observed
    distribution = IsotropicGaussian(g["sigma"])
    z0, z_sha = state_mean(inputs, state)
    put_mean(handle, z0, z_sha)
    mean, seeds = torch.tensor(z0), direction_seeds(config, state)
    schedules = {family: vb.family_schedule(g, family, spec["training"]) for family in vb.FAMILIES}
    new = 0

    def one(family, kind, *, direction=None, sign=None, block=None, replicate=0, c):
        seed = decoding_seed(config, state, family, direction=direction, replicate=replicate, block=block, chunk=c)
        greedy = family.startswith("g_")
        context = evaluation_context("mean" if kind == "baseline" else "candidate", direction=direction if sign is not None else None, sign=sign, phase="gradient", state=state,
                                     family=family, kind=kind, block=block, replicate=replicate, chunk=c, decoding_seed=None if greedy else seed, study=config["name"],
                                     **({"forward_direction": direction} if sign is None and direction is not None else {}))
        row = v4a.evaluate(handle, oracle, prompts[c * chunk : (c + 1) * chunk], k=1, temperature=None if greedy else g["temperature"], seed=seed, context=context,
                           generation=generation, generate=generate)
        return {"part": "gradient", "state": state, "family": family, "kind": kind, "direction": direction, "sign": sign, "block": block, "replicate": replicate, "chunk": c,
                "decoding": "greedy" if greedy else "stochastic", "decoding_seed_used": not greedy, **row}

    for unit in unit_plan(config):
        if unit_done(folder, "gradient", unit["name"]):
            continue
        check_limit(new, limit, f"{state}:gradient")
        rows, started, family, kind = [], time.perf_counter(), unit["family"], unit["kind"]
        if kind == "baseline":
            for block in unit["blocks"]:
                for c in range(chunks_of(config, spec["training"])):
                    rows.append(one(family, kind, block=block, c=c))  # the model is at the committed mean
        else:
            n_of = (lambda i: g["reference"]["prompts"]) if kind == "reference" else (lambda i: schedules[family]["prompts"][i])
            for i in unit["directions"]:
                eps = distribution.direction(handle.space.dimension, seeds[i])
                for sign in ((1, -1) if kind != "forward" else (1,)):
                    with handle.space.candidate(mean + sign * distribution.offset(eps)):
                        for c in range(chunks_of(config, n_of(i))):
                            rows.append(one(family, kind, direction=i, sign=sign if kind != "forward" else None, replicate=unit.get("replicate", 0),
                                            block=vb.block_of(i, schedules[family]["blocks"]) if kind == "forward" else None, c=c))
                    if not handle.space.is_at_committed():
                        raise SystemExit(f"{unit['name']}: the committed mean was not restored after a perturbed evaluation")
        data = {k: unit[k] for k in ("family", "kind", "directions", "blocks", "replicate") if k in unit}
        finish_unit(folder, "gradient", unit["name"], rows, {"state": state, **data, "direction_seeds": [seeds[i] for i in unit.get("directions", [])], "mean_z_sha256": z_sha}, started, handle)
        new += 1
        log(f"{state} gradient {unit['name']}: {len(rows)} evaluations, {time.perf_counter() - started:.1f} s")
    handle.space.restore_anchor()
    collect_gradient(config, inputs, state, folder, handle.space.dimension)
    return {"new_units": new}


def _nullable(array: np.ndarray) -> list:
    return np.where(np.isnan(array), None, array.astype(object)).tolist()


def collect_gradient(config: dict, inputs: dict, state: str, folder: Path, dimension: int) -> dict:
    """``gradient.json`` of one state: every observation of the collection, ``null`` where nothing was scheduled. Rebuilt from the units; its content without ``record`` is a function of them."""
    from llome_es.es.optimizer import IsotropicGaussian

    g, spec = config["gradient"], config["panels"]
    n, chunk, ref = spec["training"], spec["chunk"], g["reference"]
    schedules = {family: vb.family_schedule(g, family, n) for family in vb.FAMILIES}
    seeds = direction_seeds(config, state)
    arrays: dict[str, dict[str, np.ndarray]] = {}

    def blank(shape):
        return {"reward": np.full(shape, np.nan), "fitness": np.full(shape, np.nan), "sequence_id": np.full(shape, None, dtype=object),
                "seconds": np.full(shape[:-1] + (shape[-1] // chunk,), np.nan), "decoding_seed": np.full(shape[:-1] + (shape[-1] // chunk,), None, dtype=object)}

    for family, s in schedules.items():
        arrays[family] = blank((s["directions"], 2, n) if s["estimator"] == "antithetic" else (s["directions"], n))
        if s["blocks"]:
            arrays[f"{family}:baseline"] = blank((s["blocks"], n))
    arrays["s_at:reference"] = blank((ref["directions"], ref["replicates"] - 1, 2, ref["prompts"]))
    records, accounting = [], {}
    for unit in unit_plan(config):
        record_path, evals_path = unit_files(folder, "gradient", unit["name"])
        record = read_json(record_path)
        if record["direction_seeds"] != [seeds[i] for i in unit.get("directions", [])] or record["mean_z_sha256"] != inputs["states"][state]["mean"]["z_sha256"]:
            raise SystemExit(f"{recorded(record_path)} was not made with this configuration")
        records.append(record)
        key = "reference" if unit["kind"] == "reference" else f"{unit['family']}:baseline" if unit["kind"] == "baseline" else unit["family"]
        accounting[key] = add_counts(accounting.get(key, {}), record["accounting"])
        for row in read_jsonl(evals_path):
            c, family, kind = row["chunk"], row["family"], row["kind"]
            expected = decoding_seed(config, state, family, direction=row["direction"], replicate=row["replicate"], block=row["block"], chunk=c)
            if row["seed"] != expected or row["candidates_per_prompt"] != 1 or len(row["reward"]) != chunk:
                raise SystemExit(f"{recorded(evals_path)} was not made with this configuration")
            where = slice(c * chunk, (c + 1) * chunk)
            if kind == "baseline":
                target, index = arrays[f"{family}:baseline"], (row["block"],)
            elif kind == "reference":
                target, index = arrays["s_at:reference"], (row["direction"], row["replicate"] - 1, 0 if row["sign"] == 1 else 1)
            elif kind == "antithetic":
                target, index = arrays[family], (row["direction"], 0 if row["sign"] == 1 else 1)
            else:
                target, index = arrays[family], (row["direction"],)
            if not np.isnan(target["reward"][index + (where,)]).all():
                raise SystemExit(f"{recorded(evals_path)}: an observation is stored twice")
            target["reward"][index + (where,)] = row["reward"]
            target["fitness"][index + (where,)] = [np.nan if f is None else f for f in row["fitness"]]
            target["sequence_id"][index + (where,)] = row["sequence_id"]
            target["seconds"][index + (c,)] = row["record"]["generation_seconds"]
            target["decoding_seed"][index + (c,)] = row["seed"] if row["decoding_seed_used"] else None
    # ---- every scheduled observation is there, and nothing else
    for family, s in schedules.items():
        held = ~np.isnan(arrays[family]["reward"])
        scheduled = np.zeros_like(held)
        for i, p in enumerate(s["prompts"]):
            scheduled[i, ..., :p] = True
        if not (held == scheduled).all() or (s["blocks"] and np.isnan(arrays[f"{family}:baseline"]["reward"]).any()):
            raise SystemExit(f"state {state}: the stored observations of {family} are not the collection schedule")
    if np.isnan(arrays["s_at:reference"]["reward"]).any():
        raise SystemExit(f"state {state}: the reference's further replicates are not complete")
    # ---- greedy decoding is deterministic: a direction's plus side of the antithetic collection and its forward candidate are the same evaluation, made twice
    at, fd = arrays["g_at"], arrays["g_fd"]
    common = min(schedules["g_at"]["directions"], schedules["g_fd"]["directions"])
    both = ~np.isnan(at["reward"][:common, 0]) & ~np.isnan(fd["reward"][:common])
    twin = {"what": "greedy outputs of z + sigma eps on the same prompts, once in the antithetic collection and once in the forward collection", "pairs": int(both.sum()),
            "identical_outputs": int((at["sequence_id"][:common, 0][both] == fd["sequence_id"][:common][both]).sum()),
            "identical_rewards": int((at["reward"][:common, 0][both] == fd["reward"][:common][both]).sum())}
    twin["reproducible"] = twin["pairs"] == twin["identical_outputs"] == twin["identical_rewards"]
    distribution = IsotropicGaussian(g["sigma"])

    def family_block(name):
        a = arrays[name]
        return {"reward": _nullable(a["reward"]), "fitness": _nullable(a["fitness"]), "sequence_id": a["sequence_id"].tolist(), "decoding_seeds": a["decoding_seed"].tolist()}

    families = {}
    for family, s in schedules.items():
        families[family] = {"estimator": s["estimator"], "decoding": s["decoding"], "directions": s["directions"], "prompts_per_direction": s["prompts"], "blocks": s["blocks"],
                            "axes": ["direction", "sign (0: plus, 1: minus)", "prompt"] if s["estimator"] == "antithetic" else ["direction", "prompt"], **family_block(family)}
        if s["blocks"]:
            families[family]["baseline"] = {"axes": ["block", "prompt"], **family_block(f"{family}:baseline")}
    families["s_at"]["reference"] = {"axes": ["direction", "further replicate", "sign (0: plus, 1: minus)", "prompt"], **family_block("s_at:reference")}
    out = {"study": config["name"], "state": state, "prompts_sha256": inputs["states"][state]["training"]["prompts_sha256"], "mean_z_sha256": inputs["states"][state]["mean"]["z_sha256"],
           "sigma": g["sigma"], "temperature": g["temperature"], "chunk": chunk, "direction_seeds": seeds,
           "directions": [distribution.direction(dimension, s).tolist() for s in seeds], "families": families, "accounting": accounting, "greedy_reproducibility": twin,
           "record": {**timing(records), "seconds_per_chunk_evaluation": {name: _nullable(a["seconds"]) for name, a in arrays.items()}, "git": code_state(), "created_utc": utc_now()}}
    write_json(folder / GRADIENT, out)
    return out


def observations(gradient: dict) -> dict[str, dict[str, np.ndarray]]:
    """The stored rewards of ``gradient.json`` as the arrays ``es_v4b_math.reconstruct`` takes (``nan`` where nothing was scheduled)."""
    out = {}
    for family, block in gradient["families"].items():
        out[family] = {"reward": np.array(block["reward"], dtype=np.float64)}
        if "baseline" in block:
            out[family]["baseline"] = np.array(block["baseline"]["reward"], dtype=np.float64)
        if "reference" in block:
            out[family]["reference"] = np.array(block["reference"]["reward"], dtype=np.float64)
    return out


# ---------------------------------------------------------------- part 2: the candidate policies


def compute_policies(config: dict, inputs: dict, state: str, gradient: dict) -> dict:
    """The candidate coordinates of one state from its gradient observations and the controls' seeds: nothing of any evaluation of a policy enters."""
    from llome_es.es.parameterization import sample_z

    po, s = config["policies"], STATES.index(state)
    eps, obs = np.asarray(gradient["directions"], dtype=np.float64), observations(gradient)
    z0, _ = state_mean(inputs, state)
    recs = {e["id"]: vb.reconstruct(e, obs, eps, gradient["sigma"]) for e in estimators(config)}
    ambient_seeds = [seed_of(config, "ambient_control", s, i) for i in range(po["ambient_controls"])]
    span_seeds = {e["id"]: seed_of(config, "in_span_control", s, index) for index, e in enumerate(estimators(config))}
    built = vb.build_policies(z0, {k: r["g"] for k, r in recs.items()}, eps, {k: r["directions"] for k, r in recs.items()}, eta=po["update_rms"],
                              ambient=[sample_z(eps.shape[1], seed).numpy() for seed in ambient_seeds],
                              coefficients={k: sample_z(recs[k]["directions"], seed).numpy() for k, seed in span_seeds.items()})
    for i, seed in enumerate(ambient_seeds):
        built[f"ambient_{i + 1}"]["seed"] = seed
    for k, seed in span_seeds.items():
        built[vb.span_name(k)]["seed"] = seed
    return {"policies": built, "estimates": recs}


def run_policies(config: dict, inputs: dict, state: str, folder: Path, handle, *, log=print) -> dict:
    """Construct the state's candidate adapters, measure them and freeze them. Never rewritten."""
    import torch

    if not (folder / GRADIENT).exists():
        raise SystemExit(f"state {state}: the gradient observations are not complete; run the gradient part first")
    gradient = read_json(folder / GRADIENT)
    computed = compute_policies(config, inputs, state, gradient)
    built, recs = computed["policies"], computed["estimates"]
    path = folder / POLICIES
    if path.exists():
        stored = read_json(path)["policies"]
        if set(stored) != set(built) or any(not np.allclose(stored[name]["z"], p["z"], rtol=1e-12, atol=1e-15) for name, p in built.items()):
            raise SystemExit(f"state {state}: the frozen policies are not what the gradient observations give")
        return {"new_units": 0}
    if (folder / "evaluate").exists():
        raise SystemExit(f"state {state}: evaluation outputs exist without frozen policies")
    eps, space = np.asarray(gradient["directions"], dtype=np.float64), handle.space
    z0, z_sha = state_mean(inputs, state)

    def displacement(vector):
        space.set_coordinates(torch.tensor(vector))
        explicit = space.relative_change(by_layer=True)
        a_unchanged = all(torch.equal(q.detach(), space.reference[n]) for n, q in space.params.items() if "lora_A" in n)
        if not a_unchanged or explicit["parameters_lora_A"] != 0.0:
            raise SystemExit("lora_A changed")
        return explicit

    at_mean = displacement(z0)
    out = {}
    for name in policy_names(config):
        p = built[name]
        z, step = p.pop("z"), p.pop("step")
        by_step, from_sft = displacement(step), displacement(z)
        m = recs[p["estimator"]]["directions"] if "estimator" in p else None
        own = recs[p["estimator"]]["g"] if "estimator" in p else None
        out[name] = {**p, "z": z.tolist(), "z_sha256": vector_sha256(z), "z_sha256_full": hashlib.sha256(z.tobytes()).hexdigest(), "step_rms": vm.rms(step),
                     "step_norm": float(np.linalg.norm(step)), "coordinate_rms_from_sft": vm.rms(z),
                     "relative_effective_update_change_of_the_step": by_step["update"], "relative_parameter_change_lora_B_of_the_step": by_step["parameters_lora_B"],
                     "relative_effective_update_change_from_sft": from_sft["update"], "strength_of_the_step": vm.strength_component(step),
                     "cosine_of_the_step_with_its_estimators_gradient": vm.cosine(step, own) if own is not None else None,
                     "relative_part_of_the_step_outside_its_estimators_span": vm.span_residual(eps[:m], step) if m is not None else None, "lora_A_unchanged": True}
    space.restore_anchor()
    if not space.is_restored():
        raise SystemExit("the SFT adapter was not restored after the policies were measured")
    summary = {}
    for k, r in recs.items():
        g = r["g"]
        summary[k] = {"directions": r["directions"], "prompts": r["prompts"], "replicates": r["replicates"], "attempts": r["attempts"], "norm": float(np.linalg.norm(g)), "rms": vm.rms(g),
                      "zero": not g.any(), "strength": vm.strength_component(g), "rank_of_the_sampled_directions": int(np.linalg.matrix_rank(eps[: r["directions"]])), "vector": g.tolist()}
    write_json(path, {"study": config["name"], "state": state, "gradient_sha256_without_record": content_digest(gradient), "update_rms": config["policies"]["update_rms"],
                      "mean": {"z_sha256": z_sha, "coordinate_rms_from_sft": vm.rms(z0), "relative_effective_update_change_from_sft": at_mean["update"]},
                      "definitions": {"step": "the policy's coordinates minus the state's mean; every nonzero step has the same coordinate root mean square, what the controls are matched on",
                                      "relative_effective_update_change_of_the_step": "norm of the change of B @ A between the state's mean and the policy over the norm of the SFT adapter's "
                                                                                      "B @ A, all layers, B @ A formed explicitly (rank scaling is linear in z, so the step alone gives the change)",
                                      "relative_effective_update_change_from_sft": "the same between the SFT adapter and the policy",
                                      "in_span": "a combination of the estimator's sampled directions with standard normal coefficients: what the estimator returns for pure-noise differences"},
                      "estimators": summary, "policies": out, "record": {"machine": handle.machine, "git": code_state(), "created_utc": utc_now()}})
    log(f"{state} policies: {len(out)} candidate adapters frozen; no-ops: {[n for n, p in out.items() if p['no_op']]}")
    return {"new_units": 1}


def load_policies(folder: Path) -> dict:
    if not (folder / POLICIES).exists():
        raise SystemExit("the candidate policies are not frozen yet; run the policies part first")
    policies = read_json(folder / POLICIES)["policies"]
    for name, p in policies.items():
        if vector_sha256(p["z"]) != p["z_sha256"]:
            raise SystemExit(f"policy {name}: the stored coordinates do not have their recorded hash")
    return policies


# ---------------------------------------------------------------- part 3: the policies on the held-out screening panel


def evaluation_schedule(config: dict, state: str) -> list[dict]:
    """The evaluations of one policy: every temperature in every decoding replicate, then one greedy pass. The policy is in no seed."""
    ev, s = config["evaluation"], STATES.index(state)
    out = [{"condition": f"{temperature:g}", "temperature": temperature, "replicate": r, "k": ev["candidates_per_prompt"], "seed": seed_of(config, "evaluation_decoding", s, t, r)}
           for t, temperature in enumerate(ev["temperatures"]) for r in range(ev["replicates"])]
    if ev["greedy"]:
        out.append({"condition": "greedy", "temperature": None, "replicate": 0, "k": 1, "seed": GREEDY_SEED})
    return out


def run_evaluate(config: dict, inputs: dict, state: str, folder: Path, handle, oracle, *, generate=None, limit: "int | None" = None, log=print) -> dict:
    from llome_es.es.evaluator import evaluation_context

    policies, prompts, schedule = load_policies(folder), panel_records(inputs, state, "screening"), evaluation_schedule(config, state)
    scheduled = sum(len(prompts) * e["k"] for e in schedule)
    new = 0
    for name in policy_names(config):
        if unit_done(folder, "evaluate", name):
            continue
        check_limit(new, limit, f"{state}:evaluate")
        p, started, rows = policies[name], time.perf_counter(), []
        data = {"state": state, "policy": name, "z_sha256": p["z_sha256"], "scheduled_generation_attempts": scheduled, "references": None}
        if p["no_op"]:  # a gradient that was exactly zero: the candidate is the unchanged mean, and its evaluation is the mean's
            if p["z_sha256"] != policies["mean"]["z_sha256"]:
                raise SystemExit(f"policy {name} is marked as a no-op but is not the state's mean")
            record_path, evals_path = unit_files(folder, "evaluate", name)
            record_path.parent.mkdir(parents=True, exist_ok=True)
            write_jsonl(evals_path, [])
            write_json(record_path, {"part": "evaluate", "unit": name, **data, "references": "mean", "evaluations": 0,
                                     "accounting": {k: 0 for k in ("generation_attempts", "valid_parses", "feasible_sequences", "oracle_calls_total", "oracle_calls_unique", "cache_hits")},
                                     "record": {"wall_seconds": 0.0, "generation_seconds": 0.0, "scoring_seconds": 0.0, "evals_sha256": sha256(evals_path), "machine": handle.machine,
                                                "git": code_state(), "created_utc": utc_now()}})
        else:
            put_mean(handle, p["z"], p["z_sha256"])
            for e in schedule:
                greedy = e["temperature"] is None
                context = evaluation_context("policy", phase="evaluate", state=state, policy=name, condition=e["condition"], replicate=e["replicate"],
                                             decoding_seed=None if greedy else e["seed"], study=config["name"])
                row = v4a.evaluate(handle, oracle, prompts, k=e["k"], temperature=e["temperature"], seed=e["seed"], context=context, generation=config["generation"], generate=generate)
                rows.append({"part": "evaluate", "state": state, "policy": name, "condition": e["condition"], "replicate": e["replicate"], "decoding_seed_used": not greedy, **row})
            if not handle.space.is_at_committed():
                raise SystemExit(f"{name}: the model is not at the policy's coordinates after its evaluations")
            finish_unit(folder, "evaluate", name, rows, data, started, handle)
        new += 1
        log(f"{state} evaluate {name}: {len(rows)} evaluations, {time.perf_counter() - started:.1f} s")
    handle.space.restore_anchor()
    collect_evaluation(config, inputs, state, folder)
    return {"new_units": new}


def evaluation_metrics(rows: list[dict], n: int) -> dict:
    """What one policy did in one decoding condition, over all its replicates and candidates (unconditional denominators)."""
    attempts = sum(len(r["reward"]) for r in rows)
    parsed = [x for r in rows for x in r["sequence_id"] if x is not None]
    fitness = [f for r in rows for f in r["fitness"] if f is not None]
    improving = {x for r in rows for x, reward in zip(r["sequence_id"], r["reward"]) if reward > 0}
    hamming = [h for r in rows for h in r["hamming"] if h is not None]
    gains = np.concatenate([np.asarray(r["reward"]).reshape(n, r["candidates_per_prompt"]) for r in rows], axis=1)
    return {"generation_attempts": attempts, "parse_rate": len(parsed) / attempts, "feasible_rate": len(fitness) / attempts, "copy_rate": sum(sum(r["copy"]) for r in rows) / attempts,
            "distinct_outputs": len(set(parsed)), "distinct_improving_sequences": len(improving), "improving_attempts": int((gains > 0).sum()),
            "prompts_with_an_improvement": int((gains > 0).any(axis=1).sum()), "mean_hamming_distance_of_parsed_outputs": float(np.mean(hamming)) if hamming else None,
            "mean_raw_fitness_of_feasible_outputs": float(np.mean(fitness)) if fitness else None, "mean_reward": float(gains.mean()),
            "new_oracle_evaluations_in_this_order": sum(r["accounting"]["oracle_calls_unique"] for r in rows), "cache_hits": sum(r["accounting"]["cache_hits"] for r in rows),
            "record": {"generation_seconds": round(sum(r["record"]["generation_seconds"] for r in rows), 3)}}


def collect_evaluation(config: dict, inputs: dict, state: str, folder: Path) -> dict:
    """``evaluation.json`` of one state: per policy and decoding condition, every prompt's mean and best reward in every replicate, and what the policy generated."""
    ev, schedule, n = config["evaluation"], evaluation_schedule(config, state), config["panels"]["screening"]
    seeds = {(e["condition"], e["replicate"]): e["seed"] for e in schedule}
    reward, best, metrics, references, units = {}, {}, {}, {}, []
    for name in policy_names(config):
        record_path, evals_path = unit_files(folder, "evaluate", name)
        record = read_json(record_path)
        units.append(record)
        if record["references"] is not None:
            references[name] = record["references"]
            continue
        rows = read_jsonl(evals_path)
        if sorted((r["condition"], r["replicate"]) for r in rows) != sorted(seeds) or any(r["seed"] != seeds[(r["condition"], r["replicate"])] for r in rows):
            raise SystemExit(f"{recorded(evals_path)} was not made with this configuration")
        reward[name], best[name], metrics[name] = {}, {}, {}
        for condition in condition_names(config):
            mine = sorted((r for r in rows if r["condition"] == condition), key=lambda r: r["replicate"])
            gains = [np.asarray(r["reward"]).reshape(n, r["candidates_per_prompt"]) for r in mine]
            reward[name][condition] = np.stack([x.mean(axis=1) for x in gains], axis=1).tolist()
            best[name][condition] = np.stack([x.max(axis=1) for x in gains], axis=1).tolist()
            metrics[name][condition] = evaluation_metrics(mine, n)
    for name, target in references.items():
        reward[name], best[name], metrics[name] = reward[target], best[target], metrics[target]
    actual = sum(u["accounting"]["generation_attempts"] for u in units)
    out = {"study": config["name"], "state": state, "panel": {"name": "screening", "prompts": n, "prompts_sha256": inputs["states"][state]["screening"]["prompts_sha256"]},
           "temperatures": ev["temperatures"], "primary_temperature": ev["primary_temperature"], "replicates": ev["replicates"], "candidates_per_prompt": ev["candidates_per_prompt"],
           "conditions": condition_names(config), "axes": ["prompt", "replicate"], "policies": policy_names(config), "references": references, "reward": reward, "best_of_candidates": best,
           "metrics": metrics, "generation_attempts": {"scheduled": sum(u["scheduled_generation_attempts"] for u in units), "actual": actual,
                                                       "not_generated_because_the_candidate_is_the_unchanged_mean": sum(u["scheduled_generation_attempts"] for u in units if u["references"])},
           "accounting": add_counts(*(u["accounting"] for u in units)), "record": {**timing(units), "git": code_state(), "created_utc": utc_now()}}
    write_json(folder / EVALUATION, out)
    return out


# ---------------------------------------------------------------- the generate stage


def oracle_identity(config: dict, state: str) -> dict:
    return {"kind": "es_v4b_sampling", "ledger": f"state {state}", "name": config["name"], "instance_id": config["instance_id"], "infeasible_reward": config["oracle"]["infeasible_reward"],
            "checkpoint": config["checkpoint"]["sha256"], "parameterization": config["parameterization"]["name"], "inputs_sha256": config["inputs"]["sha256"],
            "algorithm": "none: a fixed-state diagnostic; isotropic Gaussian perturbations of a fixed mean (antithetic and forward finite differences, greedy and sampled decoding) "
                         "and single candidate updates, no iterative optimization",
            "sigma": config["gradient"]["sigma"], "update_rms": config["policies"]["update_rms"], "reward": config["gradient"]["reward"], "seed": config["seed"]["master"],
            "initial_dataset": None, "labels_enter_an_optimization_archive": False}


def parse_stop(text: "str | None") -> "tuple[str, str, int | None] | None":
    if text is None:
        return None
    pieces = text.split(":")
    if len(pieces) not in (2, 3) or pieces[0] not in STATES or pieces[1] not in PARTS or (len(pieces) == 3 and (not pieces[2].isdigit() or int(pieces[2]) < 1)):
        raise SystemExit(f"--stop-after takes STATE:PART or STATE:PART:UNITS with STATE one of {STATES} and PART one of {PARTS}")
    return pieces[0], pieces[1], int(pieces[2]) if len(pieces) == 3 else None


def run_state(config: dict, inputs: dict, state: str, out_root: Path, handle, oracle, *, parts=PARTS, stop=None, generate=None, log=print) -> dict:
    """The parts of one state in their fixed order. Returns what was done and whether the session stopped on purpose."""
    folder = state_folder(out_root, state)
    done: dict[str, Any] = {"parts": {}, "stopped": None}
    try:
        for part in PARTS:
            if part not in parts:
                continue
            here = stop is not None and stop[:2] == (state, part)
            limit = stop[2] if here else None
            if part == "gradient":
                done["parts"][part] = run_gradient(config, inputs, state, folder, handle, oracle, generate=generate, limit=limit, log=log)
            elif part == "policies":
                before = oracle.counters()
                done["parts"][part] = run_policies(config, inputs, state, folder, handle, log=log)
                done["parts"][part]["oracle_untouched"] = oracle.counters() == before
            else:
                done["parts"][part] = run_evaluate(config, inputs, state, folder, handle, oracle, generate=generate, limit=limit, log=log)
            if here:
                done["stopped"] = f"stopped on purpose after {state}:{part}"
                break
    except Stopped as stopped:
        done["stopped"] = str(stopped)
        handle.space.restore_anchor()  # a stop falls between two units: the model may hold a state's mean or a policy's coordinates
    return done


def generate(config: dict, out_root: Path, args) -> int:
    from llome_es.oracle import TrackedOracle, load_f2

    if not config["approval"]["approved"]:
        raise SystemExit(f"configuration {config['name']} is not approved")
    parts = tuple(args.parts.split(",")) if args.parts else PARTS
    states = tuple(args.states.split(",")) if args.states else STATES
    if not set(parts) <= set(PARTS) or not set(states) <= set(STATES):
        raise SystemExit(f"--parts takes a subset of {PARTS} and --states a subset of {STATES}")
    stop = parse_stop(args.stop_after)
    verify(config)
    set_numerics_environment(config)
    from es_v2_gradient_replicates import GuardedOracle
    from run_marge import InputAudit

    audit = InputAudit().install()
    inputs = load_inputs(config)
    started, now = time.perf_counter(), utc_now()
    config_sha = sha256(args.config)
    out_root.mkdir(parents=True, exist_ok=True)
    state_record = read_json(out_root / RUN) if (out_root / RUN).exists() else {"study": config["name"], "config_file": recorded(args.config), "config_sha256": config_sha,
                                                                                "inputs_sha256": config["inputs"]["sha256"], "sessions": []}
    if state_record["config_sha256"] != config_sha:
        raise SystemExit(f"{recorded(out_root)} was started with another configuration")
    handle = load_model(config, smoke=args.smoke)
    audit.allow(handle.adapter_dir.parent, SELECTED, out_root)
    warm_up(handle, inputs["states"]["E"]["training"]["sequences"])
    done, oracles = {}, {}
    for state in STATES:
        if state not in states:
            continue
        state_folder(out_root, state).mkdir(parents=True, exist_ok=True)
        tracked = TrackedOracle(load_f2(), infeasible_reward=config["oracle"]["infeasible_reward"], budget=config["oracle"]["budget_per_state"],
                                ledger_path=state_folder(out_root, state) / LEDGER, resume=True, experiment_id=f"es-diagnostic-{out_root.name}-{state}", config=oracle_identity(config, state))
        before = tracked.counters()
        done[state] = run_state(config, inputs, state, out_root, handle, GuardedOracle(tracked, audit.guard), parts=parts, stop=stop,
                                log=lambda message: print(message, flush=True))
        oracles[state] = {"experiment_id": tracked.experiment_id, "config_fingerprint": tracked.config_fingerprint, "before": before, "after": tracked.counters()}
        if done[state]["stopped"]:
            break
    checks = integrity(handle)
    own = (recorded(out_root),) if out_root.is_relative_to(ROOT) else ()
    state_record["sessions"].append({"started_utc": now, "ended_utc": utc_now(), "command": [Path(sys.argv[0]).name, *sys.argv[1:]], "git": code_state(), "machine": handle.machine,
                                     "smoke": bool(args.smoke), "states": done, "stopped": next((d["stopped"] for d in done.values() if d["stopped"]), None),
                                     "wall_seconds": round(time.perf_counter() - started, 1), "checks": checks, "oracle": oracles, "inputs_audit": audit.summary(own)})
    write_json(out_root / RUN, state_record)
    audit.guard()
    stopped = state_record["sessions"][-1]["stopped"]
    print(f"states: { {s: d['parts'] for s, d in done.items()} }; {stopped or 'finished the requested parts'}; checks {checks}")
    return 0 if all(checks.values()) else 1


def main(argv=None) -> int:
    args = parse_args(argv)
    config = load_config(args.config)
    if args.stage == "compare":
        if len(args.folders) != 2:
            raise SystemExit("compare takes two folders")
        result = v4a.compare(args.folders[0].resolve(), args.folders[1].resolve())
        print(json.dumps({k: v for k, v in result.items() if k != "compared"}, indent=2))
        return 0 if result["identical"] else 1
    out_root = (args.out_dir if args.out_dir is not None else ROOT / config["out_dir"]).resolve()
    if args.stage == "freeze":
        return freeze(config, args)
    if args.stage == "check":
        print(json.dumps(verify(config), indent=2))
        print("inputs verified; nothing was run" + ("" if config["approval"]["approved"] else "; this configuration is NOT approved"))
        return 0
    home = (ROOT / config["out_dir"]).resolve()
    if args.smoke and out_root == home:
        raise SystemExit("a smoke run needs --out-dir outside the study's folder")
    if not args.smoke and out_root != home and config["kind"] != "integration":
        raise SystemExit(f"the study's folder is {config['out_dir']}; another folder is for --smoke or for the reduced integration test")
    return generate(config, out_root, args)


if __name__ == "__main__":
    raise SystemExit(main())
