#!/usr/bin/env python
"""M6-sigma: does a larger perturbation make the matched-centre covariance gradient of M6 more detectable? A fixed-state diagnostic (docs/ES_M6_SIGMA.md).

    python scripts/es_m6_sigma.py --config configs/diagnostics/es_m6_sigma_v1.json check
    python scripts/es_m6_sigma.py --config CONFIG freeze                                  # CPU; writes the frozen inputs once, never again
    python scripts/es_m6_sigma.py --config CONFIG generate [--states E,M] [--stop-after STATE[:UNITS]]   # GPU, only within a recorded authorization; resumes by itself
    python scripts/es_m6_sigma.py --config CONFIG generate --require-identical DIR DIR    # the same, started only if the two folders of the reduced test are complete and identical
    python scripts/es_m6_sigma.py --config CONFIG compare DIR DIR                         # an uninterrupted folder against an interrupted and resumed one
    python scripts/es_m6_sigma_analysis.py --config CONFIG [--out-dir DIR]                # CPU, no model, no oracle call: the report

**What it is.** Not an optimization run: no mean, covariance, archive or prompt panel changes, and no update is applied. At two fixed states (``E``: the SFT
adapter, ``z = 0``; ``M``: the mean arm A of M5 committed after round 5) the population of the M6 matched-centre arm is observed at three perturbation scales
on one pinned panel of 64 prompts per state:

    for every direction of two banks of 32 and every one of four decoding replicates, under ONE decoding seed, the same prompts in the same order and one batch:
        the centre (the state's mean, unperturbed)                 J_i0[r]
        mean + sigma eps and mean - sigma eps for every sigma      J_i+[r], J_i-[r]

seven evaluations where three separate experiments would make nine: the centre does not depend on sigma and is generated and scored once. The standardized
direction ``eps`` and the decoding seed are the same at every sigma; the exploration scales are one in every coordinate (``sigma eps`` is the isotropic offset).
From these, ``K_i = (J_i+ + J_i-) / 2 - J_i0`` and the covariance estimate ``sum_i (K_i - mean K) (eps_i^2 - 1) / (m - 1)`` are computed offline for every
sigma, bank and number of decoding replicates (``scripts/es_m6_sigma_analysis.py``).

**Units.** One unit is one direction of one bank at one state: its replicates times seven evaluations. A unit's record is written after its evaluations; a
unit with a record is never generated again, so an interrupted session resumes where it stopped and a resumed folder equals an uninterrupted one (``compare``).

**Inputs.** ``freeze`` takes the two means, the two panels and the identities of the archives the states held from the pinned files of the GA archive and of
arm A of M5 and writes them to one file, pinned by hash in the configuration. ``generate`` reads that file, the SFT checkpoint and its own folder, and nothing
else under ``data/``, ``results/`` or ``checkpoints/``.

**What the labels are.** Diagnostic information on the study's own ledgers (one per state, both empty at the start), through ``evaluate_model`` only: they enter
no archive and choose no seed, prompt, decoding setting or training data of any run.

``--smoke`` runs ``generate`` on a machine that is not the manifest's, into another folder: a functional check whose outputs are marked.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import es_v4a_fixed_state as v4a  # noqa: E402
from es_v2_followup_common import (GA_ROOT, SELECTED, code_state, derived_seed, integrity, load_model, put_mean, read_json, read_jsonl, recorded,  # noqa: E402
                                   set_numerics_environment, sha256, utc_now, vector_sha256, warm_up, write_json)
from es_v4a_fixed_state import Stopped, check_limit, finish_unit, unit_done, unit_files  # noqa: E402

STAGES = ("check", "freeze", "generate", "compare")
STATES = ("E", "M")
PART = "population"
CENTER = "center"
CONFIG_KEYS = {"name", "kind", "purpose", "approval", "checkpoint", "instance_id", "parameterization", "sources", "independent_of", "inputs", "seed", "states", "design",
               "generation", "oracle", "analysis", "numerics", "manifest", "scheduled_generation_attempts", "out_dir"}
#: The substreams of the study's master seed. The position is part of the derivation: never reorder, only append.
STREAMS = ("direction", "decoding", "analysis")
SEED_RULE = "numpy.random.SeedSequence(master, spawn_key=(stream, *key)).generate_state(1)[0], stream the position in seed.streams"
SHARED_BLOCKS = ("checkpoint", "instance_id", "numerics", "manifest")
RUN, LEDGER, OBSERVATIONS = "run.json", "ledger.jsonl", "observations.json"
ESTIMATOR = "K_i = (J_i+ + J_i-) / 2 - J_i0; g_l = sum_i (K_i - mean(K)) (eps_i^2 - 1) / (m - 1)"
#: What an evaluation contributes to observations.json, per (bank, direction, replicate).
COUNTS = ("J", "parsed", "feasible", "copies", "improving", "hamming")


# ---------------------------------------------------------------- configuration, seeds, schedule


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, help="default: the configuration's out_dir")
    p.add_argument("stage", choices=STAGES)
    p.add_argument("folders", nargs="*", type=Path, help="compare: the uninterrupted folder and the interrupted and resumed one")
    p.add_argument("--states", help=f"generate: a comma-separated subset of {', '.join(STATES)} (default: both, in that order)")
    p.add_argument("--stop-after", help="generate: STATE, or STATE:UNITS to stop after that many new units of that state in this session")
    p.add_argument("--smoke", action="store_true", help="a functional check on another machine than the manifest's; outputs are marked")
    p.add_argument("--require-identical", nargs=2, type=Path, metavar="DIR", help="generate: start only if these two folders (the reduced integration test, uninterrupted, and "
                   "interrupted and resumed) are complete and identical; otherwise exit before the model is loaded")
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


def conditions(config: dict) -> list[tuple[str, float]]:
    """The perturbation scales with their labels, in the configured order."""
    d = config["design"]
    return list(zip(d["labels"], d["sigmas"]))


def unit_plan(config: dict) -> list[dict]:
    """The units of one state in their fixed order: the directions of bank 0, then of bank 1."""
    d = config["design"]
    return [{"name": f"b{b}_d{i:02d}", "bank": b, "index": i} for b in range(d["banks"]) for i in range(d["directions_per_bank"])]


def direction_seed(config: dict, state: str, bank: int, index: int) -> int:
    return seed_of(config, "direction", STATES.index(state), bank, index)


def decoding_seed(config: dict, state: str, bank: int, index: int, replicate: int) -> int:
    """The decoding seed of one direction and replicate: the centre and both signs at every sigma. Neither the sign nor sigma is in the key."""
    return seed_of(config, "decoding", STATES.index(state), bank, index, replicate)


def seed_schedule(config: dict) -> dict[tuple, int]:
    """Every seed the study derives from its master seed."""
    d = config["design"]
    keys: list[tuple] = []
    for s in range(len(STATES)):
        for u in unit_plan(config):
            keys.append(("direction", s, u["bank"], u["index"]))
            keys += [("decoding", s, u["bank"], u["index"], r) for r in range(d["replicates"])]
    keys += [("analysis", i) for i in range(4)]
    return {key: seed_of(config, *key) for key in keys}


def evaluations_per_replicate(config: dict) -> int:
    return 1 + 2 * len(config["design"]["sigmas"])


def scheduled_attempts(config: dict) -> dict[str, Any]:
    d = config["design"]
    per_evaluation = d["prompts"] * d["candidates_per_prompt"]
    units = d["banks"] * d["directions_per_bank"]
    center = units * d["replicates"] * per_evaluation
    perturbed = center * 2 * len(d["sigmas"])
    return {"per_evaluation": per_evaluation, "evaluations_per_direction_and_replicate": evaluations_per_replicate(config), "units_per_state": units,
            "per_unit": d["replicates"] * evaluations_per_replicate(config) * per_evaluation,
            "per_state": {"center": center, "perturbed": perturbed, "total": center + perturbed}, "states": len(STATES), "total": len(STATES) * (center + perturbed),
            "three_separate_experiments_would_take": len(STATES) * center * 3 * len(d["sigmas"])}


# ---------------------------------------------------------------- the pinned sources and the frozen inputs


def source_folder(config: dict, root: Path = ROOT) -> Path:
    return (root / config["sources"]["m5_arm_a"]["folder"]).resolve()


def ga_file(config: dict) -> Path:
    return GA_ROOT / config["sources"]["ga_run"] / "sequences.jsonl"


def panel_file(round: int) -> str:
    return f"rounds/round_{round:02d}/panel.json"


def sources_available(config: dict, root: Path = ROOT) -> bool:
    folder = source_folder(config, root)
    return ga_file(config).exists() and all((folder / name).exists() for name in config["sources"]["m5_arm_a"]["files"])


def load_sources(config: dict, root: Path = ROOT) -> dict:
    """The pinned files of the GA archive and of arm A of M5, verified by hash. Read-only."""
    spec, folder = config["sources"]["m5_arm_a"], source_folder(config, root)
    state = read_json(folder / "run.json")
    if state["config_sha256"] != spec["config_sha256"] or state["arm"] != "es":
        raise SystemExit(f"{spec['folder']} is not the isotropic arm made with the configuration this study pins")
    for name, digest in spec["files"].items():
        if not (folder / name).exists():
            raise SystemExit(f"{spec['folder']}/{name} is missing (the run's large files are not in git: they are on the machine the run was made on and on the laptop)")
        if sha256(folder / name) != digest:
            raise SystemExit(f"{spec['folder']}/{name} is not the file this study pins")
    if sha256(ga_file(config)) != config["sources"]["ga_sequences_sha256"]:
        raise SystemExit("the GA archive is not the fixed baseline")
    rounds = {config["states"][s]["panel"]["round"] for s in STATES}
    return {"run": state, "ga": read_jsonl(ga_file(config)), "archive": read_jsonl(folder / "archive.jsonl"), "rounds": read_json(folder / "checkpoint" / "rounds.json"),
            "panels": {t: read_json(folder / panel_file(t)) for t in rounds}}


def _key(s) -> tuple:
    return tuple(int(v) for v in s)


def build_inputs(config: dict, src: dict) -> dict:
    """The frozen inputs, from the pinned sources: a function of the configuration and of those files only (no clock, no machine)."""
    from llome_es.es.iterative import prompt_records, prompts_digest
    from llome_es.es.provenance import sequence_id

    dimension, n = config["parameterization"]["dim"], config["design"]["prompts"]
    ga = {_key(r["sequence"]): r for r in src["ga"]}
    ga_labels = {x: (float(r["raw_score"]) if r["feasible"] else None) for x, r in ga.items()}
    states: dict[str, Any] = {}
    for state in STATES:
        spec = config["states"][state]
        after, before = spec["mean"]["after_round"], spec["panel"]["round"]
        if before != after + 1:
            raise SystemExit(f"state {state}: the panel is the one the run drew for the round that starts from the state's mean")
        if after == 0:
            z = [0.0] * dimension
            mean = {"z": z, "z_sha256": vector_sha256(z), "after_round": 0, "source": "the SFT adapter: the anchor of the rank-scaling coordinates"}
        else:
            stored = src["rounds"][after - 1]
            if stored["round"] != after or stored["arm"] != "es" or len(stored["z"]) != dimension:
                raise SystemExit(f"state {state}: the stored mean is not that of round {after} of the isotropic arm")
            if vector_sha256(stored["z"]) != stored["z_sha256"] or stored["z_sha256"] != spec["mean"]["z_sha256"]:
                raise SystemExit(f"state {state}: the stored mean does not have its recorded hash")
            mean = {"z": [float(v) for v in stored["z"]], "z_sha256": stored["z_sha256"], "after_round": after,
                    "source": f"checkpoint/rounds.json of arm A of M5: the mean committed after round {after}, which round {before} started from"}
        # the archive the run held when it drew the panel: the labels a prompt's fitness comes from, and what a novel sequence is measured against
        snapshot = [r for r in src["archive"] if r["first_round"] < before]
        labels = {_key(r["sequence"]): (float(r["fitness"]) if r["feasible"] else None) for r in snapshot}
        if any(labels.get(x, "absent") != f for x, f in ga_labels.items()) or (after == 0 and set(labels) != set(ga_labels)):
            raise SystemExit(f"state {state}: the archive snapshot does not hold the GA archive with its labels")
        panel = src["panels"][before]
        if panel["round"] != before or panel["prompts_sha256"] != spec["panel"]["prompts_sha256"] or panel["block_prompts"] < n:
            raise SystemExit(f"state {state}: the run's panel of round {before} is not the one the configuration pins")
        block = [j for j, b in enumerate(panel["block"]) if b == spec["panel"]["block"]]
        if len(block) != panel["block_prompts"] or block != list(range(block[0], block[0] + len(block))):
            raise SystemExit(f"state {state}: block {spec['panel']['block']} of the run's panel is not {panel['block_prompts']} consecutive prompts")
        chosen = block[:n]  # the whole block in the study; its first prompts in the reduced integration test
        sequences = [_key(panel["sequences"][j]) for j in chosen]
        fitness = [float(panel["fitness"][j]) for j in chosen]
        ids = [sequence_id(x) for x in sequences]
        if len(set(sequences)) != n or ids != [panel["ids"][j] for j in chosen] or any(labels.get(x) != f for x, f in zip(sequences, fitness)):
            raise SystemExit(f"state {state}: the panel's prompts are not {n} distinct feasible sequences of the archive with their labels")
        if ids != panel["gradient_prompt_ids"][:n]:
            raise SystemExit(f"state {state}: the block is not the prompts the run's perturbed models were evaluated on in round {before}")
        tiers: dict[str, int] = {}
        for f in fitness:
            tiers[repr(f)] = tiers.get(repr(f), 0) + 1
        states[state] = {
            "mean": mean,
            "panel": {"sequences": [list(x) for x in sequences], "fitness": fitness, "ids": ids, "cohort": [panel["cohort"][j] for j in chosen],
                      "prompts_sha256": prompts_digest(prompt_records(sequences, dict(zip(sequences, fitness)))),
                      "source": {"file": panel_file(before), "round": before, "block": spec["panel"]["block"], "policy": panel["policy"],
                                 "prompts_sha256_of_the_runs_panel": panel["prompts_sha256"],
                                 "what": f"the first {n} of the {panel['block_prompts']} prompts the perturbed models of arm A of M5 were evaluated on in round {before}, in the run's order"},
                      "fitness_distribution": {"min": min(fitness), "max": max(fitness), "mean": math.fsum(fitness) / n, "tiers": dict(sorted(tiers.items(), key=lambda kv: float(kv[0])))}},
            "archive": {"description": "the fixed GA baseline archive" if after == 0 else f"the archive arm A of M5 held before round {before} (rows first seen in rounds 0 to {after})",
                        "before_round": before, "sequences": len(snapshot), "feasible": sum(f is not None for f in labels.values()),
                        "best_fitness": max(f for f in labels.values() if f is not None), "ids": sorted(r["id"] for r in snapshot)}}
        if any(sequence_id(_key(r["sequence"])) != r["id"] for r in snapshot[:64]):
            raise SystemExit(f"state {state}: the archive's identifiers are not the canonical sequence identifiers")
    m5 = config["sources"]["m5_arm_a"]
    return {"study": config["name"], "sources": {"m5_arm_a": {"folder": m5["folder"], "config_sha256": m5["config_sha256"], "files": m5["files"]},
                                                 "ga_run": config["sources"]["ga_run"], "ga_sequences_sha256": config["sources"]["ga_sequences_sha256"]},
            "states": states}


def load_inputs(config: dict, root: Path = ROOT) -> dict:
    path = root / config["inputs"]["file"]
    if not path.exists():
        raise SystemExit(f"{config['inputs']['file']} does not exist; run the freeze stage")
    if sha256(path) != config["inputs"]["sha256"]:
        raise SystemExit("the frozen inputs are not the file the configuration pins")
    return read_json(path)


def panel_records(inputs: dict, state: str) -> list[dict]:
    """The prompt records of a state's frozen panel, in its frozen order."""
    from llome_es.es.iterative import prompt_records

    block = inputs["states"][state]["panel"]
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


def other_seeds(config: dict, root: Path = ROOT) -> tuple[set[int], set[int]]:
    """Every seed and master seed of the experiments this study must be independent of: the arms of M5 and M6 and their distribution evaluations."""
    import es_adaptive_distribution as dist
    from llome_es.es.iterative_m6 import settings_class
    from llome_es.es.iterative_v5 import V5Settings

    seeds: set[int] = set()
    masters: set[int] = set()
    for kind in ("arms", "distributions"):
        for entry in config["independent_of"][kind]:
            if sha256(root / entry["config"]) != entry["sha256"]:
                raise SystemExit(f"{entry['config']} is not the configuration this study pins")
            other = read_json(root / entry["config"])
            if kind == "arms":
                seeds |= set((settings_class(other) or V5Settings).from_config(other).seed_schedule().values())
            else:
                seeds |= set(dist.seed_schedule(other).values())
            masters.add(other["seed"]["master"])
    return seeds, masters


def verify(config: dict, root: Path = ROOT) -> dict:
    """Check the configuration against the frozen inputs, the pinned sources where this machine has them, the settings of M5's arm A and the other experiments' seeds.
    No model, no oracle call."""
    from llome_es.oracle import load_f2

    if load_f2().instance_id != config["instance_id"]:
        raise SystemExit("the configuration names another instance than the committed benchmark")
    inputs = load_inputs(config, root)
    m5 = read_json(source_folder(config, root) / "run.json")
    if m5["config_sha256"] != config["sources"]["m5_arm_a"]["config_sha256"]:
        raise SystemExit("the run the intermediate state comes from was made with another configuration than the one pinned")
    source = m5["config"]
    if source["perturbation"].get("learn_covariance", False) or source["perturbation"]["distribution"] != "diagonal_gaussian":
        raise SystemExit("the intermediate state comes from the isotropic arm of M5 (unit scales, no covariance learning)")

    def plain(block):
        return {k: v for k, v in block.items() if k not in ("note", "selected_in")} if isinstance(block, dict) else block

    mismatches = [key for key in SHARED_BLOCKS if plain(config[key]) != plain(source[key])]
    if mismatches:
        raise SystemExit(f"the study is not on the model, instance, numerics or machine of M5: {mismatches}")
    d, gen, an = config["design"], config["generation"], config["analysis"]
    same = [(d["reference_sigma"], source["perturbation"]["sigma"]), (d["temperature"], source["training"]["temperature"]), (d["reward"], source["training"]["reward"]),
            (d["candidates_per_prompt"], source["training"]["candidates_per_prompt"]), (config["parameterization"]["name"], source["parameterization"]["name"]),
            (config["parameterization"]["dim"], source["parameterization"]["dim"]), (config["oracle"]["infeasible_reward"], source["oracle"]["infeasible_reward"]),
            ([gen[k] for k in ("max_new_tokens", "top_p", "top_k", "precision")], [source["generation"][k] for k in ("max_new_tokens", "top_p", "top_k", "precision")])]
    if any(a != b for a, b in same):
        raise SystemExit("the reference sigma, the temperature, the reward, the candidates per prompt, the parameterization or the generation settings are not those of M5 and M6")
    sigmas = d["sigmas"]
    if sigmas != sorted(set(sigmas)) or d["reference_sigma"] != sigmas[0] or len(d["labels"]) != len(sigmas) or len(set(d["labels"])) != len(sigmas) or CENTER in d["labels"]:
        raise SystemExit("the perturbation scales are distinct, ascending and labelled, and the reference is the smallest")
    if d["candidates_per_prompt"] != 1 or d["banks"] < 2 or d["replicates"] < 2 or d["directions_per_bank"] < 2 or d["estimator"] != ESTIMATOR:
        raise SystemExit("one candidate per prompt, at least two direction banks, two directions per bank and two decoding replicates, and the matched-centre estimator of M6")
    if gen["batch_prompts"] != d["prompts"]:
        raise SystemExit("an evaluation is the whole panel in one batch: the prompt order and the batch layout are the same in the centre and in every perturbed evaluation")
    counts = an["replicate_counts"]
    if counts != sorted(set(counts)) or counts[0] < 1 or counts[-1] != d["replicates"] or config["kind"] not in ("diagnostic", "integration"):
        raise SystemExit("the analysis' replicate counts are ascending and end with all the replicates; kind is 'diagnostic' or 'integration'")
    if config["kind"] == "diagnostic":  # the full study is at the instruction's sizes; the reduced test is not
        full = [(sigmas, [0.1566, 0.2, 0.3]), (d["labels"], ["A", "B", "C"]), (d["banks"], 2), (d["directions_per_bank"], 32), (d["prompts"], 64), (d["replicates"], 4),
                (d["temperature"], 0.6), (config["parameterization"]["dim"], 192), (counts, [1, 2, 4]), (d["hypothetical_covariance_learning_rate"], 100),
                (d["directions_per_bank"], source["perturbation"]["directions"]), (d["prompts"], source["training"]["prompts"]),
                (config["states"]["M"]["mean"]["after_round"], 5)]
        if any(a != b for a, b in full):
            raise SystemExit("the full study is the instruction's: sigma 0.1566, 0.20 and 0.30, two banks of 32 directions, 64 prompts, four decoding replicates at 0.6, "
                             "192 coordinates, the mean of M5's arm A after round 5")

    # ---- the frozen inputs
    if inputs["study"] != config["name"] or list(inputs["states"]) != list(STATES):
        raise SystemExit("the frozen inputs were made for another configuration")
    for state in STATES:
        block, spec = inputs["states"][state], config["states"][state]
        panel = block["panel"]
        if len(panel["sequences"]) != d["prompts"] or len({tuple(x) for x in panel["sequences"]}) != d["prompts"] or len(panel["fitness"]) != d["prompts"]:
            raise SystemExit(f"state {state}: the frozen panel does not have its configured size, or repeats a sequence")
        if len(block["mean"]["z"]) != config["parameterization"]["dim"] or vector_sha256(block["mean"]["z"]) != block["mean"]["z_sha256"]:
            raise SystemExit(f"state {state}: the frozen mean does not have its recorded hash")
        if block["mean"]["after_round"] != spec["mean"]["after_round"] or (spec["mean"]["after_round"] and block["mean"]["z_sha256"] != spec["mean"]["z_sha256"]):
            raise SystemExit(f"state {state}: the frozen mean is not the one the configuration names")
    if any(inputs["states"]["E"]["mean"]["z"]) or config["states"]["E"]["mean"]["after_round"] != 0:
        raise SystemExit("state E is the SFT adapter (z = 0)")
    rebuilt = None
    if sources_available(config, root):
        rebuilt = build_inputs(config, load_sources(config, root)) == inputs
        if not rebuilt:
            raise SystemExit("the frozen inputs are not what the pinned sources give")

    # ---- seeds: distinct, and none is a seed of M5 or M6
    mine = list(seed_schedule(config).values())
    if len(set(mine)) != len(mine):
        raise SystemExit("two seeds of the study are equal; use another master seed")
    seeds, masters = other_seeds(config, root)
    if config["seed"]["master"] in masters or set(mine) & seeds:
        raise SystemExit("the study shares a master seed or a derived seed with an arm or a distribution evaluation of M5 or M6; use another master seed")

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
        "states": {state: {"mean_z_sha256": inputs["states"][state]["mean"]["z_sha256"], "mean_after_round": inputs["states"][state]["mean"]["after_round"],
                           "panel_prompts_sha256": inputs["states"][state]["panel"]["prompts_sha256"], "panel_fitness": inputs["states"][state]["panel"]["fitness_distribution"],
                           "archive_sequences": inputs["states"][state]["archive"]["sequences"]} for state in STATES},
        "sigmas": dict(conditions(config)), "banks": d["banks"], "directions_per_bank": d["directions_per_bank"], "prompts": d["prompts"], "replicates": d["replicates"],
        "evaluations_per_direction_and_replicate": evaluations_per_replicate(config), "units_per_state": len(unit_plan(config)),
        "seeds": len(mine), "seeds_distinct": True, "seeds_fresh_against_m5_and_m6": True, "master_seed": config["seed"]["master"],
        "settings_equal_those_of_m5_arm_a": True, "scheduled_generation_attempts": scheduled, "oracle_cap_per_state_ledger": config["oracle"]["budget_per_state"],
    }


# ---------------------------------------------------------------- the observations


def state_folder(out_root: Path, state: str) -> Path:
    return out_root / state


def state_mean(inputs: dict, state: str):
    block = inputs["states"][state]["mean"]
    return np.asarray(block["z"], dtype=np.float64), block["z_sha256"]


def relative_weight_change(space, offsets) -> "list[float] | None":
    """Per coordinate displacement: the Frobenius norm of the change of the effective LoRA weights over that of the SFT adapter's effective update. The map from the
    coordinates to the weights is linear, so this does not depend on the state's mean."""
    import torch

    from llome_es.es.diagonal import component_grams, weight_perturbation

    if not hasattr(space, "b_names"):
        return None
    grams = component_grams(space.reference, space.b_names)
    whole = float(weight_perturbation(grams, torch.ones(space.dimension, dtype=torch.float64))[0])
    return [float(v) for v in torch.sqrt(weight_perturbation(grams, torch.stack(list(offsets))) / whole)]


def evaluation_counts(row: dict) -> dict[str, Any]:
    """What observations.json keeps of one evaluation."""
    parsed = [s is not None for s in row["parsed"]]
    return {"J": row["J"], "parsed": int(sum(parsed)), "feasible": int(sum(f is not None for f in row["fitness"])), "copies": int(sum(row["copy"])),
            "improving": int(sum(r > 0 for r in row["reward"])), "hamming": int(sum(h for h in row["hamming"] if h is not None))}


def run_population(config: dict, inputs: dict, state: str, folder: Path, handle, oracle, *, generate=None, limit: "int | None" = None, log=print) -> dict:
    import torch

    from llome_es.es.evaluator import evaluation_context
    from llome_es.es.optimizer import IsotropicGaussian

    d, prompts = config["design"], panel_records(inputs, state)
    generation = dict(config["generation"])
    scales = [(label, IsotropicGaussian(sigma)) for label, sigma in conditions(config)]  # unit scales: the offset is sigma eps
    z0, z_sha = state_mean(inputs, state)
    put_mean(handle, z0, z_sha)
    mean = torch.tensor(z0)
    new = 0

    def one(unit, replicate, seed, condition, sigma, sign):
        context = evaluation_context("mean" if condition == CENTER else "candidate", direction=None if condition == CENTER else unit["bank"] * d["directions_per_bank"] + unit["index"],
                                     sign=sign, phase=PART, state=state, bank=unit["bank"], bank_index=unit["index"], replicate=replicate, condition=condition, sigma=sigma,
                                     decoding_seed=seed, study=config["name"])
        row = v4a.evaluate(handle, oracle, prompts, k=d["candidates_per_prompt"], temperature=d["temperature"], seed=seed, context=context, generation=generation, generate=generate)
        return {"part": PART, "state": state, "bank": unit["bank"], "direction": unit["index"], "replicate": replicate, "condition": condition, "sigma": sigma, "sign": sign, **row}

    for unit in unit_plan(config):
        if unit_done(folder, PART, unit["name"]):
            continue
        check_limit(new, limit, state)
        rows, started = [], time.perf_counter()
        direction = direction_seed(config, state, unit["bank"], unit["index"])
        eps = scales[0][1].direction(handle.space.dimension, direction)
        seeds = [decoding_seed(config, state, unit["bank"], unit["index"], r) for r in range(d["replicates"])]
        for r, seed in enumerate(seeds):
            if not handle.space.is_at_committed():
                raise SystemExit(f"{unit['name']}: the model is not at the state's mean before the centre evaluation")
            rows.append(one(unit, r, seed, CENTER, None, None))  # the centre: generated and scored once, used at every sigma
            for label, distribution in scales:
                for sign in (1, -1):
                    with handle.space.candidate(mean + sign * distribution.offset(eps)):
                        rows.append(one(unit, r, seed, label, distribution.sigma, sign))
                    if not handle.space.is_at_committed():
                        raise SystemExit(f"{unit['name']}: the state's mean was not restored after a perturbed evaluation")
        finish_unit(folder, PART, unit["name"], rows, {
            "state": state, "bank": unit["bank"], "index": unit["index"], "direction_seed": direction, "direction_sha256": vector_sha256(eps.numpy()), "decoding_seeds": seeds,
            "mean_z_sha256": z_sha, "sigmas": dict(conditions(config)),
            "relative_weight_change": dict(zip(d["labels"], relative_weight_change(handle.space, [dist.offset(eps) for _, dist in scales]) or [None] * len(scales)))}, started, handle)
        new += 1
        log(f"{state} {unit['name']}: {len(rows)} evaluations, {time.perf_counter() - started:.1f} s")
    handle.space.restore_anchor()
    collect(config, inputs, state, folder, handle.space.dimension)
    return {"new_units": new}


def collect(config: dict, inputs: dict, state: str, folder: Path, dimension: int) -> dict:
    """``observations.json`` of one state: every reward and count of the collection, ``null`` where a unit is not done. Rebuilt from the units; its content without
    ``record`` is a function of them."""
    d = config["design"]
    shape = (d["banks"], d["directions_per_bank"], d["replicates"])
    labels = d["labels"]

    def blank():
        return {name: np.full(shape, None, dtype=object) for name in COUNTS}

    center, perturbed = blank(), {label: {"plus": blank(), "minus": blank()} for label in labels}
    direction_seeds = np.full(shape[:2], None, dtype=object)
    decoding_seeds = np.full(shape, None, dtype=object)
    weight = {label: np.full(shape[:2], None, dtype=object) for label in labels}
    accounting: dict[str, int] = {}
    seconds, done = 0.0, 0
    for unit in unit_plan(config):
        record_path, evals_path = unit_files(folder, PART, unit["name"])
        if not record_path.exists():
            continue
        record, b, i = read_json(record_path), unit["bank"], unit["index"]
        done += 1
        direction_seeds[b, i] = record["direction_seed"]
        decoding_seeds[b, i] = record["decoding_seeds"]
        seconds += record["record"]["generation_seconds"]
        for name, value in record["accounting"].items():
            accounting[name] = accounting.get(name, 0) + value
        for label in labels:
            weight[label][b, i] = record["relative_weight_change"][label]
        for row in read_jsonl(evals_path):
            target = center if row["condition"] == CENTER else perturbed[row["condition"]]["plus" if row["sign"] == 1 else "minus"]
            for name, value in evaluation_counts(row).items():
                target[name][b, i, row["replicate"]] = value
    out = {"study": config["name"], "state": state, "dimension": dimension, "mean_z_sha256": inputs["states"][state]["mean"]["z_sha256"],
           "prompts_sha256": inputs["states"][state]["panel"]["prompts_sha256"], "sigmas": dict(conditions(config)), "banks": d["banks"],
           "directions_per_bank": d["directions_per_bank"], "replicates": d["replicates"], "prompts": d["prompts"], "candidates_per_prompt": d["candidates_per_prompt"],
           "units": len(unit_plan(config)), "units_done": done, "complete": done == len(unit_plan(config)),
           "direction_seeds": direction_seeds.tolist(), "decoding_seeds": decoding_seeds.tolist(), "relative_weight_change": {label: weight[label].tolist() for label in labels},
           "center": {name: center[name].tolist() for name in COUNTS},
           "perturbed": {label: {side: {name: perturbed[label][side][name].tolist() for name in COUNTS} for side in ("plus", "minus")} for label in labels},
           "accounting": accounting, "layout": "every array is [bank][direction][replicate]; J is the mean positive-improvement reward of the evaluation's attempts",
           "record": {"generation_seconds": round(seconds, 1), "created_utc": utc_now()}}
    write_json(folder / OBSERVATIONS, out)
    return out


# ---------------------------------------------------------------- the generate stage


def oracle_identity(config: dict, state: str) -> dict:
    return {"kind": "es_m6_sigma", "ledger": f"state {state}", "name": config["name"], "instance_id": config["instance_id"], "infeasible_reward": config["oracle"]["infeasible_reward"],
            "checkpoint": config["checkpoint"]["sha256"], "parameterization": config["parameterization"]["name"], "inputs_sha256": config["inputs"]["sha256"],
            "algorithm": "none: a fixed-state diagnostic; antithetic isotropic Gaussian perturbations of a fixed mean at several scales with a matched centre evaluation, "
                         "no update of a mean or a covariance, no iterative optimization",
            "sigmas": config["design"]["sigmas"], "reward": config["design"]["reward"], "seed": config["seed"]["master"], "initial_dataset": None,
            "labels_enter_an_optimization_archive": False}


def parse_stop(text: "str | None") -> "tuple[str, int | None] | None":
    if text is None:
        return None
    state, _, units = text.partition(":")
    if state not in STATES or (units and (not units.isdigit() or int(units) < 1)):
        raise SystemExit(f"--stop-after takes STATE or STATE:UNITS with STATE one of {STATES}")
    return state, int(units) if units else None


def run_state(config: dict, inputs: dict, state: str, out_root: Path, handle, oracle, *, stop=None, generate=None, log=print) -> dict:
    """The units of one state in their fixed order. Returns what was done and whether the session stopped on purpose."""
    here = stop is not None and stop[0] == state
    done: dict[str, Any] = {"parts": {}, "stopped": None}
    try:
        done["parts"][PART] = run_population(config, inputs, state, state_folder(out_root, state), handle, oracle, generate=generate, limit=stop[1] if here else None, log=log)
        if here:
            done["stopped"] = f"stopped on purpose after state {state}"
    except Stopped as stopped:
        done["stopped"] = str(stopped)
        handle.space.restore_anchor()  # a stop falls between two units: the model holds the state's mean
    return done


def gate(a: Path, b: Path) -> dict:
    """The condition under which a session may go on from the reduced integration test to the study: both folders hold every state complete, and the interrupted and
    resumed one equals the uninterrupted one. Raises ``SystemExit`` otherwise; returns what is recorded with the session."""
    for folder in (a, b):
        for state in STATES:
            path = state_folder(folder, state) / OBSERVATIONS
            if not path.exists() or not read_json(path)["complete"]:
                raise SystemExit(f"--require-identical: state {state} of {recorded(folder)} is not complete; nothing was started")
    result = v4a.compare(a, b)
    if not result["identical"]:
        raise SystemExit(f"--require-identical: {recorded(a)} and {recorded(b)} differ ({len(result['differing'])} files differ, {len(result['only_in_a'])} and "
                         f"{len(result['only_in_b'])} are in one folder only); nothing was started")
    return {"a": result["a"], "b": result["b"], "files_compared": result["files_compared"], "identical": True}


def generate(config: dict, out_root: Path, args) -> int:
    from llome_es.oracle import TrackedOracle, load_f2

    if not config["approval"]["approved"]:
        raise SystemExit(f"configuration {config['name']} is not approved")
    states = tuple(args.states.split(",")) if args.states else STATES
    if not set(states) <= set(STATES):
        raise SystemExit(f"--states takes a subset of {STATES}")
    stop = parse_stop(args.stop_after)
    required = gate(*(folder.resolve() for folder in args.require_identical)) if args.require_identical else None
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
    warm_up(handle, inputs["states"]["E"]["panel"]["sequences"])
    done, oracles = {}, {}
    for state in STATES:
        if state not in states:
            continue
        state_folder(out_root, state).mkdir(parents=True, exist_ok=True)
        tracked = TrackedOracle(load_f2(), infeasible_reward=config["oracle"]["infeasible_reward"], budget=config["oracle"]["budget_per_state"],
                                ledger_path=state_folder(out_root, state) / LEDGER, resume=True, experiment_id=f"es-diagnostic-{out_root.name}-{state}", config=oracle_identity(config, state))
        before = tracked.counters()
        done[state] = run_state(config, inputs, state, out_root, handle, GuardedOracle(tracked, audit.guard), stop=stop, log=lambda message: print(message, flush=True))
        oracles[state] = {"experiment_id": tracked.experiment_id, "config_fingerprint": tracked.config_fingerprint, "before": before, "after": tracked.counters()}
        if done[state]["stopped"]:
            break
    checks = integrity(handle)
    own = (recorded(out_root),) if out_root.is_relative_to(ROOT) else ()
    state_record["sessions"].append({"started_utc": now, "ended_utc": utc_now(), "command": [Path(sys.argv[0]).name, *sys.argv[1:]], "git": code_state(), "machine": handle.machine,
                                     "smoke": bool(args.smoke), "required_identical": required, "states": done, "stopped": next((x["stopped"] for x in done.values() if x["stopped"]), None),
                                     "wall_seconds": round(time.perf_counter() - started, 1), "checks": checks, "oracle": oracles, "inputs_audit": audit.summary(own)})
    write_json(out_root / RUN, state_record)
    audit.guard()
    stopped = state_record["sessions"][-1]["stopped"]
    print(f"states: { {s: x['parts'] for s, x in done.items()} }; {stopped or 'finished the requested states'}; checks {checks}")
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
