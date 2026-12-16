#!/usr/bin/env python
"""Fixed-state ES learning validation (M4D-V4A): can one reward-guided isotropic ES step improve the SFT policy?

    python scripts/es_v4a_fixed_state.py --config configs/diagnostics/es_v4a_fixed_state_v1.json check
    python scripts/es_v4a_fixed_state.py --config CONFIG freeze                                  # CPU; writes the frozen inputs once, never again
    python scripts/es_v4a_fixed_state.py --config CONFIG [--out-dir results/es/<folder>] generate [--parts PART,...] [--stop-after PART[:UNITS]]   # GPU
    python scripts/es_v4a_fixed_state.py --config CONFIG [--out-dir results/es/<folder>] score   # CPU; the refinement pools on their own ledger, once
    python scripts/es_v4a_fixed_state.py --config CONFIG compare DIR DIR                         # CPU; an uninterrupted run against an interrupted and resumed one
    python scripts/es_v4a_analysis.py --config CONFIG [--out-dir results/es/<folder>]            # CPU; the reports

The instruction of 2026-12-08 (docs/LLOME_ES_V4A_INSTRUCTIONS.md; state
and departures in docs/ES_V4A.md). This is a diagnostic at one fixed state, not
an optimization run: the mean is the SFT adapter (``z = 0``), the prompts are
the 64 GA prompts of round 1 of M4D-V3, no archive evolves and no candidate
adapter receives more than one update. Reward, model, rank-scaling
parameterization, perturbation distribution, pairwise common random numbers
and the refinement are those of M4D-V3, through the same modules.

**Parts of ``generate``**, in this order; each skips what a record says is
done, so an interrupted session is continued by running the stage again.

``gradient``  Experiment 1. Bank A (the directions of round 1 of M4D-V3, by
    their stored seeds) and Bank B (a new stream), both signs, every direction
    in ``replicates`` decoding replicates of one candidate per prompt. The
    decoding seed is a function of (master, direction, replicate): the two
    signs share it, nothing else has it, and the sign is not in it. Rewards go
    through ``llome_es.es.evaluator.evaluate_model`` only. One unit of work is
    a direction. At the end ``gradient.json`` holds
    ``rewards[direction, replicate, sign, prompt]``.
``policies``  Experiment 2. The candidate coordinates, every one from
    ``z = 0``: low- and high-sample ES steps, the negative step, ambient and
    in-span random steps of the same root-mean-square size, a smaller and a
    larger high-sample step. A function of ``gradient.json`` and of the
    controls' seeds only; ``policies.json`` is written once and never again.
``evaluate``  Experiment 3. Every policy on the panels T (the training
    prompts), G (other GA prompts) and L (later-stage prompts of arm A of
    M4D-V3) at two temperatures, under decoding seeds that depend on the
    panel, the temperature and the replicate and not on the policy. One unit
    is a policy and a replicate.
``smoothed``  The Gaussian-smoothed objective at three centers, on fresh
    directions, with the same directions and decoding seeds at every center.
    One unit is a center and a direction.
``refine``  Experiment 4. Oracle-free refinement of the round-5 elite seeds of
    arm A of M4D-V3 by eight of the policies, in decoding replicates whose
    seed schedule is the same for every policy; the acquisition subset of each
    pool is chosen there, before any label exists. One unit is a policy and a
    replicate.

``score`` labels every distinct parseable refinement candidate on a second
ledger. Both ledgers start empty and belong to this diagnostic.

**Inputs.** ``freeze`` derives the training prompts, Bank A's direction seeds,
the panels and the elite seeds from the pinned files of the GA archive and of
arm A of M4D-V3 and writes them to one file, pinned by hash in the
configuration. ``generate`` reads that file, the SFT checkpoint and its own
folder, and nothing else under ``data/``, ``results/`` or ``checkpoints/``.

**What the labels are.** Diagnostic information: they enter no archive and
choose no seed, prompt, decoding setting or training data of any run.

``--smoke`` runs ``generate`` on a machine that is not the manifest's, into
another folder: a functional check whose outputs are marked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import es_v4a_math as vm  # noqa: E402
from es_v2_followup_common import (GA_ROOT, SELECTED, code_state, derived_seed, integrity, load_model, put_mean, read_json, read_jsonl, recorded,  # noqa: E402
                                   set_numerics_environment, sha256, utc_now, vector_sha256, warm_up, write_json, write_jsonl)

STAGES = ("check", "freeze", "generate", "score", "compare")
PARTS = ("gradient", "policies", "evaluate", "smoothed", "refine")
PANELS = ("T", "G", "L")
CONFIG_KEYS = {"name", "kind", "purpose", "approval", "checkpoint", "instance_id", "parameterization", "sources", "inputs", "seed", "state", "gradient", "policies", "panels",
               "evaluation", "smoothed", "refinement", "generation", "oracle", "analysis", "numerics", "manifest", "scheduled_generation_attempts", "out_dir"}
#: The substreams of the diagnostic's master seed. The position is part of the derivation: never reorder, only append.
STREAMS = ("bank_b_direction", "gradient_decoding", "panel_g", "panel_l", "ambient_control", "in_span_control", "evaluation_decoding", "smoothed_direction", "smoothed_decoding",
           "refinement_decoding", "acquisition", "analysis")
SEED_RULE = "numpy.random.SeedSequence(master, spawn_key=(stream, *key)).generate_state(1)[0], stream the position in seed.streams"
#: Blocks that must equal those of the run the diagnostic's state comes from.
SHARED_BLOCKS = ("checkpoint", "instance_id", "numerics", "manifest", "generation")
OCCURRENCE_FIELDS = ("mode", "seed_index", "depth", "candidate", "parsed", "sequence", "text", "logp", "completion_tokens", "normalized_logp", "copy_of_parent",
                     "hamming_to_parent", "hamming_to_seed", "selected_as_parent")
RUN, LEDGER, GRADIENT, POLICIES, EVALUATION, SMOOTHED, REFINEMENT, SCORING = ("run.json", "ledger.jsonl", "gradient.json", "policies.json", "evaluation.json", "smoothed.json",
                                                                              "refinement.json", "scoring.json")
CELL, OCCURRENCES, TRAJECTORIES, SELECTION, LABELS, RESUME_CHECK = "cell.json", "occurrences.jsonl", "trajectories.json", "selection.json", "labels.jsonl", "resume_check.json"
REFINE_LEDGER = Path("refine") / "ledger.jsonl"


class Stopped(Exception):
    """A deliberate stop (``--stop-after``)."""


# ---------------------------------------------------------------- configuration, seeds


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, help="default: the configuration's out_dir")
    p.add_argument("stage", choices=STAGES)
    p.add_argument("folders", nargs="*", type=Path, help="compare: the uninterrupted folder and the interrupted and resumed one")
    p.add_argument("--parts", help=f"generate: a comma-separated subset of {', '.join(PARTS)} (default: all, in that order)")
    p.add_argument("--stop-after", help="generate: PART, or PART:UNITS to stop after that many new units of the part in this session")
    p.add_argument("--smoke", action="store_true", help="a functional check on another machine than the manifest's; outputs are marked")
    return p.parse_args(argv)


def load_config(path: Path) -> dict:
    config = read_json(path)
    missing, extra = CONFIG_KEYS - set(config), set(config) - CONFIG_KEYS
    if missing or extra:
        raise SystemExit(f"{path}: missing keys {sorted(missing)}, unknown keys {sorted(extra)}")
    if config["seed"]["streams"] != list(STREAMS) or config["seed"]["rule"] != SEED_RULE:
        raise SystemExit(f"every seed is {SEED_RULE} over the streams {STREAMS}")
    return config


def seed_of(config: dict, stream: str, *key: int) -> int:
    return derived_seed(config["seed"]["master"], STREAMS.index(stream), *key)


def slots(config: dict) -> tuple[int, ...]:
    """The seed slot of each refinement decoding mode, as the pilots number them: 0 greedy, 1 + i the i-th temperature."""
    rf = config["refinement"]
    return ((0,) if rf["greedy"] else ()) + tuple(1 + i for i in range(len(rf["temperatures"])))


def policy_names(config: dict) -> list[str]:
    return vm.policy_names(config["policies"]["ambient_controls"], config["policies"]["in_span_controls"])


def seed_schedule(config: dict) -> dict[tuple, int]:
    """Every seed the diagnostic derives from its master seed (Bank A's direction seeds are those of M4D-V3 and are in the frozen inputs)."""
    g, po, ev, sm, rf = config["gradient"], config["policies"], config["evaluation"], config["smoothed"], config["refinement"]
    keys: list[tuple] = [("bank_b_direction", i) for i in range(g["bank_b_directions"])]
    keys += [("gradient_decoding", i, r) for i in range(g["bank_a_directions"] + g["bank_b_directions"]) for r in range(g["replicates"])]
    keys += [("panel_g", 0)] + [("panel_l", i) for i in range(len(config["panels"]["L"]["tiers"]))]
    keys += [("ambient_control", i) for i in range(po["ambient_controls"])] + [("in_span_control", i) for i in range(po["in_span_controls"])]
    keys += [("evaluation_decoding", p, t, r) for p in range(len(PANELS)) for t in range(len(ev["temperatures"])) for r in range(ev["replicates"])]
    keys += [("smoothed_direction", i) for i in range(sm["directions"])] + [("smoothed_decoding", i, r) for i in range(sm["directions"]) for r in range(sm["replicates"])]
    keys += [("refinement_decoding", r, s, d) for r in range(rf["replicates"]) for s in slots(config) for d in range(1, rf["depth"] + 1)]
    keys += [("acquisition", r) for r in range(rf["replicates"])] + [("analysis", i) for i in range(8)]
    return {key: seed_of(config, *key) for key in keys}


def earlier_seeds(root: Path = ROOT) -> set[int]:
    """Every seed of M4D-V2 and M4D-V3 (pilots and integration tests) and of the follow-up diagnostics of M4D-V2, from their configurations."""
    from llome_es.es.iterative_v2 import V2Settings
    from llome_es.es.iterative_v3 import V3Settings

    out: set[int] = set()
    for pattern, settings in (("m4d_v2_*.json", V2Settings), ("m4d_v3_*.json", V3Settings)):
        for path in sorted((root / "configs" / "es").glob(pattern)):
            config = read_json(path)
            if "arm" in config:
                out |= set(settings.from_config(config).seed_schedule().values())
    replicates = read_json(root / "configs" / "diagnostics" / "es_v2_gradient_replicates_v1.json")
    out |= {derived_seed(replicates["replicates"]["seed"]["master"], k, r) for k in range(len(replicates["states"])) for r in range(1, replicates["replicates"]["fresh"] + 1)}
    crossed = read_json(root / "configs" / "diagnostics" / "es_v2_crossed_refinement_v1.json")
    out |= {derived_seed(crossed["replicates"]["seed"]["master"], r, s, d) for r in range(1, crossed["replicates"]["fresh"] + 1)
            for s in range(1 + len(crossed["refinement"]["temperatures"])) for d in range(1, crossed["refinement"]["depth"] + 1)}
    return out


def scheduled_attempts(config: dict) -> dict[str, int]:
    from llome_es.search.refinement import RefinementSettings

    g, ev, sm, rf, n = config["gradient"], config["evaluation"], config["smoothed"], config["refinement"], config["state"]["prompts"]
    panel_prompts = n + config["panels"]["G"]["size"] + config["panels"]["L"]["size"]
    settings: RefinementSettings = refinement_settings(config)
    out = {"gradient": (g["bank_a_directions"] + g["bank_b_directions"]) * 2 * g["replicates"] * n * g["candidates_per_prompt"],
           "evaluation": len(policy_names(config)) * panel_prompts * len(ev["temperatures"]) * ev["replicates"] * ev["candidates_per_prompt"],
           "smoothed": len(sm["centers"]) * sm["directions"] * 2 * sm["replicates"] * n * sm["candidates_per_prompt"],
           "refinement": len(rf["policies"]) * rf["replicates"] * settings.attempts(rf["seeds"])["total"]}
    out["total"] = sum(out.values())
    return out


def refinement_settings(config: dict):
    from llome_es.search.refinement import DecodingMode, RefinementSettings

    rf = config["refinement"]
    modes = ((DecodingMode("greedy", None, 1),) if rf["greedy"] else ()) + tuple(DecodingMode(f"T{t:g}", t, rf["samples"]) for t in rf["temperatures"])
    return RefinementSettings(depth=rf["depth"], modes=modes, continuation=rf["continuation"])


def refinement_seed(config: dict, replicate: int) -> Callable[[int, int], int]:
    """The decoding seed of one refinement call of a replicate: the same for every policy."""
    order = slots(config)
    return lambda mode_index, depth: seed_of(config, "refinement_decoding", replicate, order[mode_index], depth)


def seeds_digest(seeds) -> str:
    return hashlib.sha256(json.dumps([list(s) for s in seeds], separators=(",", ":")).encode()).hexdigest()


# ---------------------------------------------------------------- the pinned sources and the frozen inputs


def source_folder(config: dict, root: Path = ROOT) -> Path:
    return (root / config["sources"]["v3_arm_a"]["folder"]).resolve()


def ga_file(config: dict) -> Path:
    return GA_ROOT / config["sources"]["ga_run"] / "sequences.jsonl"


def sources_available(config: dict, root: Path = ROOT) -> bool:
    folder = source_folder(config, root)
    return ga_file(config).exists() and all((folder / name).exists() for name in config["sources"]["v3_arm_a"]["files"])


def load_sources(config: dict, root: Path = ROOT) -> dict:
    """The pinned files of the GA archive and of arm A of M4D-V3, verified by hash. Read-only."""
    spec, folder = config["sources"]["v3_arm_a"], source_folder(config, root)
    state = read_json(folder / "run.json")
    if state["config_sha256"] != spec["config_sha256"]:
        raise SystemExit(f"{spec['folder']} was made with another configuration than the one this diagnostic pins")
    for name, digest in spec["files"].items():
        if not (folder / name).exists():
            raise SystemExit(f"{spec['folder']}/{name} is missing (the run's large files are not in git: they are on the machine the run was made on and on the laptop)")
        if sha256(folder / name) != digest:
            raise SystemExit(f"{spec['folder']}/{name} is not the file this diagnostic pins")
    if sha256(ga_file(config)) != config["sources"]["ga_sequences_sha256"]:
        raise SystemExit("the GA archive is not the fixed baseline")
    t, before = config["state"]["round"], config["panels"]["L"]["snapshot_before_round"]
    rounds = lambda number, name: read_json(folder / "rounds" / f"round_{number:02d}" / name)  # noqa: E731
    return {"run": state, "ga": read_jsonl(ga_file(config)), "panel": rounds(t, "panel.json"), "training": rounds(t, "training.json"), "archive": read_jsonl(folder / "archive.jsonl"),
            "later_panel": rounds(before, "panel.json"), "elite": rounds(config["refinement"]["round"], "elite_seeds.json"),
            "refinement_meta": rounds(config["refinement"]["round"], "refinement_meta.json")}


def build_inputs(config: dict, src: dict) -> dict:
    """The frozen inputs, from the pinned sources: a function of the configuration and of those files only (no clock, no machine)."""
    from llome_es.es.iterative import prompt_records, prompts_digest
    from llome_es.es.iterative_v3 import V3Settings

    def key(s):
        return tuple(int(v) for v in s)

    def digest(sequences, fitness):
        return prompts_digest(prompt_records(sequences, dict(zip(sequences, fitness))))

    t, n = config["state"]["round"], config["state"]["prompts"]
    ga = {key(r["sequence"]): (float(r["raw_score"]) if r["feasible"] else None) for r in src["ga"]}
    ga_feasible = {s: f for s, f in ga.items() if f is not None}
    v3 = V3Settings.from_config(src["run"]["config"])

    # ---- the training prompts: the panel of the pinned round, in its order
    panel = [key(s) for s in src["panel"]["sequences"]]
    panel_fitness = [float(f) for f in src["panel"]["fitness"]]
    if digest(panel, panel_fitness) != src["panel"]["prompts_sha256"] or len(set(panel)) != len(panel):
        raise SystemExit("the stored panel is not the one its hash describes")
    if any(ga_feasible.get(s) != f for s, f in zip(panel, panel_fitness)):
        raise SystemExit("a training prompt is not a feasible sequence of the GA archive with the archive's label")
    if n > len(panel):
        raise SystemExit("the configuration asks for more training prompts than the round had")
    training = panel[:n]

    # ---- Bank A: the directions of that round, by the seeds the run stored and its seed schedule gives
    stored = [int(s) for s in src["training"]["direction_seeds"]]
    if stored != [v3.seed("direction", t, i) for i in range(v3.directions)]:
        raise SystemExit("the stored direction seeds are not those of the run's seed schedule")
    if config["gradient"]["bank_a_directions"] > len(stored) or src["run"]["arm"] != "es":
        raise SystemExit("Bank A is a prefix of the directions of the ES arm's round")

    # ---- Panel G: other feasible GA sequences
    spec_g = config["panels"]["G"]
    others = [s for s in ga_feasible if s not in set(panel)]
    panel_g = vm.uniform_draw(others, spec_g["size"], seed_of(config, "panel_g", 0))

    # ---- Panel L: the arm's archive as it was before a later round
    spec_l = config["panels"]["L"]
    before = spec_l["snapshot_before_round"]
    snapshot = [r for r in src["archive"] if r["first_round"] < before]
    feasible = {key(r["sequence"]): float(r["fitness"]) for r in snapshot if r["feasible"]}
    if len(feasible) != sum(src["later_panel"]["eligible"].values()):
        raise SystemExit("the archive rows first seen before the round are not the feasible archive the round's panel was drawn from")
    if any(feasible.get(s) != f for s, f in ga_feasible.items()):
        raise SystemExit("the archive snapshot does not hold the GA archive with its labels")
    panel_l, allocation = vm.tiered_panel(feasible, spec_l["tiers"], spec_l["per_tier"], set(panel) | set(panel_g), lambda i: seed_of(config, "panel_l", i))
    if len(panel_l) != spec_l["size"]:
        raise SystemExit(f"Panel L has {len(panel_l)} prompts, not {spec_l['size']}: the tiers cannot fill it")

    # ---- the elite seeds of the refinement round, exactly as the run refined them
    labels = {key(r["sequence"]): (float(r["fitness"]) if r["feasible"] else None) for r in src["archive"]}
    elite = [key(s) for s in src["elite"]["sequences"]]
    elite_fitness = [float(f) for f in src["elite"]["fitness"]]
    if seeds_digest(elite) != src["refinement_meta"]["seeds_sha256"] or any(labels.get(s) != f for s, f in zip(elite, elite_fitness)):
        raise SystemExit("the elite seeds are not the ones the run refined, or a score is not the archive's")
    m = config["refinement"]["seeds"]
    if m > len(elite):
        raise SystemExit("the configuration asks for more elite seeds than the run refined")
    elite, elite_fitness = elite[:m], elite_fitness[:m]

    def block(sequences, fitness, **extra):
        return {"sequences": [list(s) for s in sequences], "fitness": fitness, "prompts_sha256": digest(sequences, fitness), **extra}

    spec = config["sources"]["v3_arm_a"]
    return {
        "study": config["name"],
        "sources": {"v3_arm_a": {"folder": spec["folder"], "config_sha256": spec["config_sha256"], "files": spec["files"]},
                    "ga_run": config["sources"]["ga_run"], "ga_sequences_sha256": config["sources"]["ga_sequences_sha256"]},
        "training": block(training, [ga_feasible[s] for s in training], round=t, of_the_rounds_prompts=len(panel), v3_prompts_sha256=src["panel"]["prompts_sha256"],
                          is_the_whole_v3_panel=n == len(panel)),
        "bank_a": {"direction_seeds": stored[: config["gradient"]["bank_a_directions"]], "round": t, "of_the_rounds_directions": len(stored),
                   "note": "the seeds of the 'direction' stream of round 1 of arm A of M4D-V3, as stored in its training.json and as its seed schedule gives them"},
        "panel_g": block(panel_g, [ga_feasible[s] for s in panel_g], seed=seed_of(config, "panel_g", 0), eligible=len(others),
                         excluded="every prompt of the round's training panel"),
        "panel_l": block(panel_l, [feasible[s] for s in panel_l], allocation=allocation, seeds=[seed_of(config, "panel_l", i) for i in range(len(spec_l["tiers"]))],
                         snapshot={"before_round": before, "sequences": len(snapshot), "feasible": len(feasible)}, excluded="the training panel and Panel G"),
        "elite": {"sequences": [list(s) for s in elite], "fitness": elite_fitness, "round": config["refinement"]["round"], "seeds_sha256": seeds_digest(elite),
                  "v3_seeds_sha256": src["refinement_meta"]["seeds_sha256"], "is_the_whole_v3_panel": m == len(src["elite"]["sequences"]), "incumbent": max(elite_fitness),
                  "in_panel_l": len(set(elite) & set(panel_l)), "in_the_training_panel": len(set(elite) & set(training)), "in_panel_g": len(set(elite) & set(panel_g)),
                  "in_the_snapshot": sum(s in feasible for s in elite)},
    }


def load_inputs(config: dict, root: Path = ROOT) -> dict:
    path = root / config["inputs"]["file"]
    if not path.exists():
        raise SystemExit(f"{config['inputs']['file']} does not exist; run the freeze stage")
    if sha256(path) != config["inputs"]["sha256"]:
        raise SystemExit("the frozen inputs are not the file the configuration pins")
    return read_json(path)


def panels(inputs: dict) -> dict[str, list[dict]]:
    """The prompt records of the three evaluation panels, in their frozen order."""
    from llome_es.es.iterative import prompt_records

    def records(block):
        sequences = [tuple(s) for s in block["sequences"]]
        return prompt_records(sequences, dict(zip(sequences, block["fitness"])))

    return {"T": records(inputs["training"]), "G": records(inputs["panel_g"]), "L": records(inputs["panel_l"])}


def freeze(config: dict, args) -> int:
    path = ROOT / config["inputs"]["file"]
    if path.exists():
        raise SystemExit(f"{config['inputs']['file']} exists; frozen inputs are written once")
    write_json(path, build_inputs(config, load_sources(config)))
    print(f"wrote {config['inputs']['file']}: sha256 {sha256(path)}")
    return 0


# ---------------------------------------------------------------- verification


def verify(config: dict, root: Path = ROOT) -> dict:
    """Check the configuration against the frozen inputs, the pinned sources where this machine has them, and the earlier experiments' seeds. No model, no oracle call."""
    from llome_es.oracle import load_f2

    if load_f2().instance_id != config["instance_id"]:
        raise SystemExit("the configuration names another instance than the committed benchmark")
    inputs = load_inputs(config, root)
    v3 = read_json(source_folder(config, root) / "run.json")
    if v3["config_sha256"] != config["sources"]["v3_arm_a"]["config_sha256"]:
        raise SystemExit("the run the state comes from was made with another configuration than the one pinned")
    source = v3["config"]

    def plain(block):
        return {k: v for k, v in block.items() if k not in ("note", "selected_in")} if isinstance(block, dict) else block

    mismatches = [key for key in SHARED_BLOCKS if plain(config[key]) != plain(source[key])]
    if mismatches:
        raise SystemExit(f"the diagnostic is not on the model, instance, numerics, machine or generation settings of M4D-V3: {mismatches}")
    g, po, ev, sm, rf, st = config["gradient"], config["policies"], config["evaluation"], config["smoothed"], config["refinement"], config["state"]
    same = [(g["sigma"], source["perturbation"]["sigma"]), (g["temperature"], source["training"]["temperature"]), (g["reward"], source["training"]["reward"]),
            (g["candidates_per_prompt"], source["training"]["candidates_per_prompt"]), (po["update_rms"], source["update"]["rms"]), (sm["temperature"], source["training"]["temperature"]),
            (ev["temperatures"], [source["training"]["temperature"], source["transfer_evaluation"]["temperature"]]), (ev["candidates_per_prompt"], source["mean_evaluation"]["candidates_per_prompt"]),
            (config["parameterization"]["dim"], source["parameterization"]["dim"]), (rf["acquisition"]["method"], source["acquisition"]["method"]),
            ([rf[k] for k in ("temperatures", "greedy", "continuation", "score_batch")], [source["refinement"][k] for k in ("temperatures", "greedy", "continuation", "score_batch")])]
    if any(a != b for a, b in same):
        raise SystemExit("sigma, the temperatures, the reward, the update size, the candidates per prompt or the refinement rule are not those of M4D-V3")
    if sm["candidates_per_prompt"] != 1 or g["candidates_per_prompt"] != 1 or st["mean"] != "zero":
        raise SystemExit("the gradient and the smoothed objective use one candidate per prompt around z = 0")
    names = policy_names(config)
    if not set(rf["policies"]) <= set(names) or not set(sm["centers"]) <= set(names) or len(set(rf["policies"])) != len(rf["policies"]):
        raise SystemExit("a refinement policy or a center of the smoothed objective is not one of the candidate policies")
    low = po["low"]
    if low["bank"] != "a" or low["directions"] > g["bank_a_directions"] or low["replicates"] > g["replicates"]:
        raise SystemExit("the low-sample gradient is a prefix of Bank A's directions and of the replicates")
    if config["kind"] not in ("diagnostic", "integration"):
        raise SystemExit("kind is 'diagnostic' (the full package) or 'integration' (the reduced test)")
    if config["kind"] == "diagnostic":  # the full package is at the size of the pilot's round; the reduced test is not
        full = [(st["prompts"], source["training"]["prompts"]), (g["bank_a_directions"], source["perturbation"]["directions"]), (low["directions"], source["perturbation"]["directions"]),
                (low["replicates"], source["perturbation"]["decoding_replicates"]), (rf["acquisition"]["candidates"], source["acquisition"]["candidates"]),
                ([rf[k] for k in ("seeds", "depth", "samples")], [source["refinement"][k] for k in ("seeds", "depth", "samples")])]
        if any(a != b for a, b in full):
            raise SystemExit("the full diagnostic uses the pilot's panel, directions, replicates of the low-sample estimate, refinement and acquisition sizes")

    # ---- the frozen inputs
    n = st["prompts"]
    T, G, L, E = (set(map(tuple, inputs[k]["sequences"])) for k in ("training", "panel_g", "panel_l", "elite"))
    sizes = (len(inputs["training"]["sequences"]), len(inputs["panel_g"]["sequences"]), len(inputs["panel_l"]["sequences"]), len(inputs["elite"]["sequences"]))
    if sizes != (n, config["panels"]["G"]["size"], config["panels"]["L"]["size"], rf["seeds"]) or (len(T), len(G), len(L), len(E)) != sizes:
        raise SystemExit("a frozen panel does not have its configured size, or repeats a sequence")
    if T & G or L & (T | G):
        raise SystemExit("the evaluation panels are not disjoint")
    if len(inputs["bank_a"]["direction_seeds"]) != g["bank_a_directions"] or inputs["study"] != config["name"]:
        raise SystemExit("the frozen inputs were made for another configuration")
    rebuilt = None
    if sources_available(config, root):
        rebuilt = build_inputs(config, load_sources(config, root)) == inputs
        if not rebuilt:
            raise SystemExit("the frozen inputs are not what the pinned sources give")

    # ---- seeds: distinct, and none is a seed of an earlier experiment
    schedule = seed_schedule(config)
    mine = list(schedule.values())
    bank_a = set(inputs["bank_a"]["direction_seeds"])
    if len(set(mine)) != len(mine) or set(mine) & bank_a:
        raise SystemExit("two seeds of the diagnostic are equal; use another master seed")
    clash = set(mine) & earlier_seeds(root)
    if clash:
        raise SystemExit(f"{len(clash)} seeds of the diagnostic are seeds of M4D-V2, M4D-V3 or their diagnostics; use another master seed")

    scheduled = scheduled_attempts(config)
    if config["scheduled_generation_attempts"] != scheduled:
        raise SystemExit(f"the configuration's scheduled attempts are not the schedule's: {scheduled}")
    if config["oracle"]["reward_budget"] != scheduled["gradient"] + scheduled["evaluation"] + scheduled["smoothed"] or config["oracle"]["refinement_budget"] != scheduled["refinement"]:
        raise SystemExit("the oracle caps are the scheduled generation attempts of the stages that score on each ledger")
    if Path(config["out_dir"]).name != config["name"]:
        raise SystemExit("the output folder carries the configuration's name")
    allocation = inputs["panel_l"]["allocation"]
    return {
        "name": config["name"], "approved": bool(config["approval"]["approved"]), "instance_id": config["instance_id"], "inputs_sha256": config["inputs"]["sha256"],
        "frozen_inputs_rebuilt_from_the_pinned_sources": rebuilt if rebuilt is not None else "the pinned sources are not on this machine: verified by hash only",
        "training_prompts": n, "bank_a_directions": g["bank_a_directions"], "bank_b_directions": g["bank_b_directions"], "decoding_replicates": g["replicates"],
        "policies": names, "panels": {"T": n, "G": sizes[1], "L": sizes[2]}, "panels_disjoint": True,
        "panel_l_tiers": dict(zip(map(str, allocation["tiers"]), allocation["realized"])), "panel_l_shortage": dict(zip(map(str, allocation["tiers"]), allocation["shortage"])),
        "elite_seeds": sizes[3], "elite_seeds_in_panel_l": inputs["elite"]["in_panel_l"], "elite_incumbent": inputs["elite"]["incumbent"],
        "seeds": len(mine), "seeds_distinct": True, "seeds_fresh_against_v2_v3_and_their_diagnostics": True, "master_seed": config["seed"]["master"],
        "settings_equal_those_of_m4d_v3": True, "scheduled_generation_attempts": scheduled,
        "oracle_caps": {"reward_ledger": config["oracle"]["reward_budget"], "refinement_ledger": config["oracle"]["refinement_budget"]},
    }


# ---------------------------------------------------------------- one evaluation


def attempt_fields(parsed, fitness, prompts, k: int) -> dict[str, list]:
    """Per attempt: the sequence's identity, whether it copies its prompt, its Hamming distance from it and its positive-improvement reward."""
    from llome_es.es.provenance import sequence_id
    from llome_es.es.rewards import positive_improvement

    ids, copies, distances, rewards = [], [], [], []
    for i, (sequence, f) in enumerate(zip(parsed, fitness)):
        prompt = prompts[i // k]
        ids.append(sequence_id(sequence) if sequence is not None else None)
        copies.append(sequence is not None and list(sequence) == prompt["sequence"])
        distances.append(sum(a != b for a, b in zip(sequence, prompt["sequence"])) if sequence is not None else None)
        rewards.append(float(positive_improvement(prompt["fitness"], f)))
    return {"sequence_id": ids, "copy": copies, "hamming": distances, "reward": rewards}


def evaluate(handle, oracle, prompts, *, k: int, temperature: float, seed: int, context: dict, generation: dict, generate=None) -> dict:
    """One reward evaluation of the model as it stands, through ``evaluate_model``. Timings are under ``record``; everything else is a function of the model and the seed."""
    from llome_es.es.evaluator import DecodingConfig, evaluate_model

    decoding = DecodingConfig(num_candidates=k, temperature=temperature, max_new_tokens=generation["max_new_tokens"], batch_prompts=generation["batch_prompts"],
                              top_p=generation["top_p"], top_k=generation["top_k"], precision=generation["precision"])
    result = evaluate_model(handle.model, handle.tokenizer, prompts, decoding, seed, oracle, context, **({"generate": generate} if generate is not None else {}))
    row = result.to_row()
    seconds = row.pop("seconds")
    a = result.accounting
    row.update(seed=int(seed), candidates_per_prompt=k, temperature=temperature, cache_hit=[c.cache_hit for c in result.candidates],
               **attempt_fields(row["parsed"], row["fitness"], prompts, k))
    row["J"] = float(np.sum(row["reward"]) / len(row["reward"]))
    row["accounting"] = {name: a[name] for name in ("generation_attempts", "valid_parses", "feasible_sequences", "oracle_calls_total", "oracle_calls_unique", "cache_hits")}
    row["record"] = {"generation_seconds": seconds, "scoring_seconds": round(a["scoring_seconds"], 4), "total_seconds": round(a["total_seconds"], 4), "device": a["device"]}
    return row


def per_prompt(row: dict, n: int) -> np.ndarray:
    """The mean reward of a prompt's candidates in one evaluation."""
    return np.asarray(row["reward"], dtype=np.float64).reshape(n, row["candidates_per_prompt"]).mean(axis=1)


def add_accounting(rows: list[dict]) -> dict:
    return {name: int(sum(r["accounting"][name] for r in rows)) for name in rows[0]["accounting"]}


def unit_files(out_root: Path, part: str, name: str) -> tuple[Path, Path]:
    base = out_root / part / "units"
    return base / f"{name}.json", base / f"{name}.evals.jsonl"


def finish_unit(out_root: Path, part: str, name: str, rows: list[dict], data: dict, started: float, handle) -> None:
    """Write a unit's evaluations, then its record: the record's presence marks the unit as done."""
    record_path, evals_path = unit_files(out_root, part, name)
    record_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(evals_path, rows)
    write_json(record_path, {"part": part, "unit": name, **data, "evaluations": len(rows), "accounting": add_accounting(rows),
                             "record": {"wall_seconds": round(time.perf_counter() - started, 3), "generation_seconds": round(sum(r["record"]["generation_seconds"] for r in rows), 3),
                                        "scoring_seconds": round(sum(r["record"]["scoring_seconds"] for r in rows), 3), "evals_sha256": sha256(evals_path),
                                        "machine": handle.machine, "git": code_state(), "created_utc": utc_now()}})


def unit_done(out_root: Path, part: str, name: str) -> bool:
    return unit_files(out_root, part, name)[0].exists()


def check_limit(new: int, limit: "int | None", part: str) -> None:
    if limit is not None and new >= limit:
        raise Stopped(f"stopped on purpose after {new} new units of {part}")


def timing(records: list[dict]) -> dict:
    return {"wall_seconds": round(sum(r["record"]["wall_seconds"] for r in records), 1), "generation_seconds": round(sum(r["record"]["generation_seconds"] for r in records), 1),
            "scoring_seconds": round(sum(r["record"].get("scoring_seconds", 0.0) for r in records), 1), "units": len(records)}


# ---------------------------------------------------------------- part 1: the gradient observations


def direction_table(config: dict, inputs: dict) -> list[dict]:
    """Every direction of the collection in its stored order: Bank A, then Bank B."""
    g = config["gradient"]
    a = [{"bank": "a", "bank_index": i, "seed": int(s)} for i, s in enumerate(inputs["bank_a"]["direction_seeds"])]
    b = [{"bank": "b", "bank_index": i, "seed": seed_of(config, "bank_b_direction", i)} for i in range(g["bank_b_directions"])]
    return [{"index": index, **d} for index, d in enumerate(a + b)]


def run_gradient(config: dict, inputs: dict, out_root: Path, handle, oracle, *, generate=None, limit: "int | None" = None, log=print) -> dict:
    from llome_es.es.evaluator import evaluation_context
    from llome_es.es.optimizer import IsotropicGaussian

    g, prompts = config["gradient"], panels(inputs)["T"]
    distribution = IsotropicGaussian(g["sigma"])
    handle.space.restore_anchor()
    new = 0
    for d in direction_table(config, inputs):
        name = f"d{d['index']:02d}"
        if unit_done(out_root, "gradient", name):
            continue
        check_limit(new, limit, "gradient")
        eps = distribution.direction(handle.space.dimension, d["seed"])
        rows, started, seeds = [], time.perf_counter(), []
        for r in range(g["replicates"]):
            seed = seed_of(config, "gradient_decoding", d["index"], r)  # one seed for the two signs of this direction and replicate, and for nothing else
            seeds.append(seed)
            for sign in (1, -1):
                context = evaluation_context("candidate", direction=d["index"], sign=sign, phase="gradient", bank=d["bank"], replicate=r, decoding_seed=seed, study=config["name"])
                with handle.space.candidate(sign * distribution.offset(eps)):
                    row = evaluate(handle, oracle, prompts, k=g["candidates_per_prompt"], temperature=g["temperature"], seed=seed, context=context,
                                   generation=config["generation"], generate=generate)
                if not handle.space.is_restored():
                    raise SystemExit(f"{name}: the SFT adapter was not restored after a perturbed evaluation")
                rows.append({"part": "gradient", "direction": d["index"], "bank": d["bank"], "bank_index": d["bank_index"], "replicate": r, "sign": sign, **row})
        finish_unit(out_root, "gradient", name, rows, {"direction": d["index"], "bank": d["bank"], "bank_index": d["bank_index"], "direction_seed": d["seed"],
                                                        "direction_sha256": vector_sha256(eps.numpy()), "decoding_seeds": seeds,
                                                        "J": [[rows[2 * r + j]["J"] for j in range(2)] for r in range(g["replicates"])]}, started, handle)
        new += 1
        log(f"gradient {name} (bank {d['bank']}): {len(rows)} evaluations, {time.perf_counter() - started:.1f} s")
    collect_gradient(config, inputs, out_root, handle.space.dimension)
    return {"new_units": new}


def collect_gradient(config: dict, inputs: dict, out_root: Path, dimension: int) -> dict:
    """``gradient.json``: the observations of the whole collection in one structure. Rebuilt from the units; its content without ``record`` is a function of them."""
    from llome_es.es.optimizer import IsotropicGaussian

    g, n, table = config["gradient"], config["state"]["prompts"], direction_table(config, inputs)
    distribution = IsotropicGaussian(g["sigma"])
    rewards = np.zeros((len(table), g["replicates"], 2, n))
    seconds = np.zeros((len(table), g["replicates"], 2))
    records, decoding, accounting = [], [], Counter()
    for d in table:
        record_path, evals_path = unit_files(out_root, "gradient", f"d{d['index']:02d}")
        record = read_json(record_path)
        if record["direction_seed"] != d["seed"] or record["decoding_seeds"] != [seed_of(config, "gradient_decoding", d["index"], r) for r in range(g["replicates"])]:
            raise SystemExit(f"{recorded(record_path)} was not made with this configuration")
        for row in read_jsonl(evals_path):
            j = 0 if row["sign"] == 1 else 1
            rewards[d["index"], row["replicate"], j] = per_prompt(row, n)
            seconds[d["index"], row["replicate"], j] = row["record"]["generation_seconds"]
        records.append(record)
        decoding.append(record["decoding_seeds"])
        accounting.update(record["accounting"])
    directions = [distribution.direction(dimension, d["seed"]).tolist() for d in table]
    out = {"study": config["name"], "prompts_sha256": inputs["training"]["prompts_sha256"], "sigma": g["sigma"], "temperature": g["temperature"],
           "shape": list(rewards.shape), "axes": ["direction", "replicate", "sign (0: plus, 1: minus)", "prompt"], "bank": [d["bank"] for d in table],
           "direction_seeds": [d["seed"] for d in table], "decoding_seeds": decoding, "directions": directions, "rewards": rewards.tolist(),
           "D": vm.antithetic_differences(rewards).tolist(), "accounting": dict(accounting),
           "record": {**timing(records), "generation_seconds": seconds.tolist(), "git": code_state(), "created_utc": utc_now()}}
    write_json(out_root / GRADIENT, out)
    return out


# ---------------------------------------------------------------- part 2: the candidate policies


def compute_policies(config: dict, gradient: dict) -> dict:
    """The candidate coordinates from the gradient observations and the controls' seeds: nothing of any evaluation of a policy enters."""
    from llome_es.es.parameterization import sample_z

    po, D, eps = config["policies"], np.asarray(gradient["D"]), np.asarray(gradient["directions"])
    dimension, directions = eps.shape[1], eps.shape[0]
    ambient_seeds = [seed_of(config, "ambient_control", i) for i in range(po["ambient_controls"])]
    span_seeds = [seed_of(config, "in_span_control", i) for i in range(po["in_span_controls"])]
    built = vm.build_policies(D, eps, gradient["sigma"], eta=po["update_rms"], low_directions=range(po["low"]["directions"]), low_replicates=range(po["low"]["replicates"]),
                              small=po["steps"]["small"], large=po["steps"]["large"], ambient=[sample_z(dimension, s).numpy() for s in ambient_seeds],
                              coefficients=[sample_z(directions, s).numpy() for s in span_seeds])
    for i, s in enumerate(ambient_seeds):
        built["policies"][f"ambient_{i + 1}"]["seed"] = s
    for i, s in enumerate(span_seeds):
        built["policies"][f"in_span_{i + 1}"]["seed"] = s
    return built


def run_policies(config: dict, inputs: dict, out_root: Path, handle, *, log=print) -> dict:
    """Construct the candidate adapters, measure how far each is from the SFT adapter, and freeze them. Never rewritten."""
    import torch

    if not (out_root / GRADIENT).exists():
        raise SystemExit("the gradient observations are not complete; run the gradient part first")
    gradient = read_json(out_root / GRADIENT)
    built = compute_policies(config, gradient)
    path = out_root / POLICIES
    if path.exists():
        stored = read_json(path)
        if set(stored["policies"]) != set(built["policies"]) or any(not np.allclose(stored["policies"][name]["z"], p["z"], rtol=1e-12, atol=1e-15)
                                                                    for name, p in built["policies"].items()):
            raise SystemExit("the frozen policies are not what the gradient observations give")
        return {"new_units": 0}
    for part in ("evaluate", "smoothed", "refine"):
        if (out_root / part).exists():
            raise SystemExit(f"{part} outputs exist without frozen policies")
    eps, g_high, space = np.asarray(gradient["directions"]), built["g_high"], handle.space
    out = {}
    for name in policy_names(config):
        p = built["policies"][name]
        z = p.pop("z")
        space.set_coordinates(torch.tensor(z))
        explicit, fast = space.relative_change(by_layer=True), space.relative_weight_change()
        a_unchanged = all(torch.equal(q.detach(), space.reference[n]) for n, q in space.params.items() if "lora_A" in n)
        tensors = hashlib.sha256()
        for n, q in space.params.items():
            tensors.update(q.detach().cpu().numpy().tobytes())
        if not a_unchanged or explicit["parameters_lora_A"] != 0.0:
            raise SystemExit(f"policy {name}: lora_A changed")
        out[name] = {**p, "z": z.tolist(), "z_sha256": vector_sha256(z), "z_sha256_full": hashlib.sha256(z.tobytes()).hexdigest(),
                     "coordinate_rms": vm.rms(z), "coordinate_norm": float(np.linalg.norm(z)),
                     "relative_parameter_change_whole_adapter": explicit["parameters"], "relative_parameter_change_lora_B": explicit["parameters_lora_B"],
                     "relative_parameter_change_lora_A": explicit["parameters_lora_A"], "relative_effective_update_change": explicit["update"],
                     "relative_effective_update_change_without_forming_BA": fast["update"], "strength": vm.strength_component(z), "cosine_with_g_high": vm.cosine(z, g_high),
                     "cosine_with_g_low": vm.cosine(z, built["g_low"]), "relative_part_outside_the_span_of_the_directions": vm.span_residual(eps, z),
                     "lora_A_unchanged": bool(a_unchanged), "record": {"adapter_tensors_sha256": tensors.hexdigest()}}
    space.restore_anchor()
    if not space.is_restored():
        raise SystemExit("the SFT adapter was not restored after the policies were measured")
    summary = {name: {"norm": float(np.linalg.norm(v)), "rms": vm.rms(v), "zero": not v.any(), "strength": vm.strength_component(v), "vector": v.tolist()}
               for name, v in (("g_low", built["g_low"]), ("g_high", built["g_high"]))}
    summary["cosine_of_g_low_and_g_high"] = vm.cosine(built["g_low"], built["g_high"])
    write_json(path, {"study": config["name"], "gradient_sha256_without_record": content_digest(gradient), "update_rms": config["policies"]["update_rms"],
                      "definitions": {"coordinate_rms": "root mean square of the rank-scaling coordinates: what the controls are matched on",
                                      "relative_parameter_change_whole_adapter": "norm of the change of all adapter tensors over the norm of all SFT adapter tensors",
                                      "relative_parameter_change_lora_B": "the same over the lora_B tensors, the only ones rank scaling changes",
                                      "relative_effective_update_change": "norm of the change of B @ A over the norm of the SFT adapter's B @ A, all layers, B @ A formed explicitly",
                                      "in_span": "a combination of the collection's directions with standard normal coefficients: what the estimator returns for pure-noise differences"},
                      "gradients": summary, "policies": out, "record": {"machine": handle.machine, "git": code_state(), "created_utc": utc_now()}})
    log(f"policies: {len(out)} candidate adapters frozen; no-ops: {[n for n, p in out.items() if p['no_op']]}")
    return {"new_units": 1}


def load_policies(out_root: Path) -> dict:
    if not (out_root / POLICIES).exists():
        raise SystemExit("the candidate policies are not frozen yet; run the policies part first")
    policies = read_json(out_root / POLICIES)["policies"]
    for name, p in policies.items():
        if vector_sha256(p["z"]) != p["z_sha256"]:
            raise SystemExit(f"policy {name}: the stored coordinates do not have their recorded hash")
    return policies


# ---------------------------------------------------------------- part 3: the policies on the three panels


def run_evaluate(config: dict, inputs: dict, out_root: Path, handle, oracle, *, generate=None, limit: "int | None" = None, log=print) -> dict:
    from llome_es.es.evaluator import evaluation_context

    ev, policies, records = config["evaluation"], load_policies(out_root), panels(inputs)
    new = 0
    for name in policy_names(config):
        for replicate in range(ev["replicates"]):
            unit = f"{name}_r{replicate}"
            if unit_done(out_root, "evaluate", unit):
                continue
            check_limit(new, limit, "evaluate")
            put_mean(handle, policies[name]["z"], policies[name]["z_sha256"])
            rows, started, seeds = [], time.perf_counter(), {}
            for p, panel in enumerate(PANELS):
                for t, temperature in enumerate(ev["temperatures"]):
                    seed = seed_of(config, "evaluation_decoding", p, t, replicate)  # the policy is not in it: every policy gets the same seed
                    seeds[f"{panel}:{temperature:g}"] = seed
                    context = evaluation_context("policy", phase="evaluate", policy=name, panel=panel, temperature=temperature, replicate=replicate, decoding_seed=seed,
                                                 study=config["name"])
                    row = evaluate(handle, oracle, records[panel], k=ev["candidates_per_prompt"], temperature=temperature, seed=seed, context=context,
                                   generation=config["generation"], generate=generate)
                    rows.append({"part": "evaluate", "policy": name, "panel": panel, "replicate": replicate, **row})
            if not handle.space.is_at_committed():
                raise SystemExit(f"{unit}: the model is not at the policy's coordinates after its evaluations")
            finish_unit(out_root, "evaluate", unit, rows, {"policy": name, "replicate": replicate, "z_sha256": policies[name]["z_sha256"], "decoding_seeds": seeds}, started, handle)
            new += 1
            log(f"evaluate {unit}: {len(rows)} evaluations, {time.perf_counter() - started:.1f} s")
    handle.space.restore_anchor()
    collect_evaluation(config, inputs, out_root)
    return {"new_units": new}


def collect_evaluation(config: dict, inputs: dict, out_root: Path) -> dict:
    """``evaluation.json``: per policy, panel and temperature, every prompt's mean and best reward in every replicate."""
    ev, records = config["evaluation"], panels(inputs)
    reward: dict = {}
    best: dict = {}
    units = []
    for name in policy_names(config):
        reward[name] = {p: {f"{t:g}": np.zeros((len(records[p]), ev["replicates"])) for t in ev["temperatures"]} for p in PANELS}
        best[name] = {p: {f"{t:g}": np.zeros((len(records[p]), ev["replicates"])) for t in ev["temperatures"]} for p in PANELS}
        for replicate in range(ev["replicates"]):
            record_path, evals_path = unit_files(out_root, "evaluate", f"{name}_r{replicate}")
            units.append(read_json(record_path))
            for row in read_jsonl(evals_path):
                n, key = len(records[row["panel"]]), f"{row['temperature']:g}"
                if row["seed"] != seed_of(config, "evaluation_decoding", PANELS.index(row["panel"]), ev["temperatures"].index(row["temperature"]), replicate):
                    raise SystemExit(f"{recorded(evals_path)} was not made with this configuration")
                gains = np.asarray(row["reward"]).reshape(n, row["candidates_per_prompt"])
                reward[name][row["panel"]][key][:, replicate] = gains.mean(axis=1)
                best[name][row["panel"]][key][:, replicate] = gains.max(axis=1)

    def lists(table):
        return {a: {p: {t: v.tolist() for t, v in by.items()} for p, by in panels_.items()} for a, panels_ in table.items()}

    out = {"study": config["name"], "panels": {p: {"prompts": len(records[p]), "prompts_sha256": inputs[k]["prompts_sha256"]} for p, k in zip(PANELS, ("training", "panel_g", "panel_l"))},
           "temperatures": ev["temperatures"], "replicates": ev["replicates"], "candidates_per_prompt": ev["candidates_per_prompt"], "axes": ["prompt", "replicate"],
           "reward": lists(reward), "best_of_candidates": lists(best), "accounting": dict(sum((Counter(u["accounting"]) for u in units), Counter())),
           "record": {**timing(units), "git": code_state(), "created_utc": utc_now()}}
    write_json(out_root / EVALUATION, out)
    return out


# ---------------------------------------------------------------- part 4: the Gaussian-smoothed objective


def run_smoothed(config: dict, inputs: dict, out_root: Path, handle, oracle, *, generate=None, limit: "int | None" = None, log=print) -> dict:
    import torch

    from llome_es.es.evaluator import evaluation_context
    from llome_es.es.optimizer import IsotropicGaussian

    sm, policies, prompts = config["smoothed"], load_policies(out_root), panels(inputs)["T"]
    distribution = IsotropicGaussian(config["gradient"]["sigma"])
    handle.space.restore_anchor()
    new = 0
    for center in sm["centers"]:
        z = torch.tensor(np.asarray(policies[center]["z"], dtype=np.float64))
        for i in range(sm["directions"]):
            unit = f"{center}_d{i:02d}"
            if unit_done(out_root, "smoothed", unit):
                continue
            check_limit(new, limit, "smoothed")
            direction_seed = seed_of(config, "smoothed_direction", i)  # the center is in neither seed: every center gets the same directions and decoding seeds
            eps = distribution.direction(handle.space.dimension, direction_seed)
            rows, started, seeds = [], time.perf_counter(), []
            for r in range(sm["replicates"]):
                seed = seed_of(config, "smoothed_decoding", i, r)
                seeds.append(seed)
                for sign in (1, -1):
                    context = evaluation_context("candidate", direction=i, sign=sign, phase="smoothed", center=center, replicate=r, decoding_seed=seed, study=config["name"])
                    with handle.space.candidate(z + sign * distribution.offset(eps)):
                        row = evaluate(handle, oracle, prompts, k=sm["candidates_per_prompt"], temperature=sm["temperature"], seed=seed, context=context,
                                       generation=config["generation"], generate=generate)
                    if not handle.space.is_restored():
                        raise SystemExit(f"{unit}: the SFT adapter was not restored after a perturbed evaluation")
                    rows.append({"part": "smoothed", "center": center, "direction": i, "replicate": r, "sign": sign, **row})
            finish_unit(out_root, "smoothed", unit, rows, {"center": center, "direction": i, "center_z_sha256": policies[center]["z_sha256"], "direction_seed": direction_seed,
                                                           "direction_sha256": vector_sha256(eps.numpy()), "decoding_seeds": seeds}, started, handle)
            new += 1
            log(f"smoothed {unit}: {len(rows)} evaluations, {time.perf_counter() - started:.1f} s")
    collect_smoothed(config, inputs, out_root)
    return {"new_units": new}


def collect_smoothed(config: dict, inputs: dict, out_root: Path) -> dict:
    sm, n = config["smoothed"], config["state"]["prompts"]
    rewards = np.zeros((len(sm["centers"]), sm["directions"], sm["replicates"], 2, n))
    units = []
    for c, center in enumerate(sm["centers"]):
        for i in range(sm["directions"]):
            record_path, evals_path = unit_files(out_root, "smoothed", f"{center}_d{i:02d}")
            record = read_json(record_path)
            if record["direction_seed"] != seed_of(config, "smoothed_direction", i) or record["decoding_seeds"] != [seed_of(config, "smoothed_decoding", i, r) for r in range(sm["replicates"])]:
                raise SystemExit(f"{recorded(record_path)} was not made with this configuration")
            units.append(record)
            for row in read_jsonl(evals_path):
                rewards[c, i, row["replicate"], 0 if row["sign"] == 1 else 1] = per_prompt(row, n)
    out = {"study": config["name"], "centers": sm["centers"], "sigma": config["gradient"]["sigma"], "temperature": sm["temperature"], "shape": list(rewards.shape),
           "axes": ["center", "direction", "replicate", "sign (0: plus, 1: minus)", "prompt"], "direction_seeds": [seed_of(config, "smoothed_direction", i) for i in range(sm["directions"])],
           "decoding_seeds": [[seed_of(config, "smoothed_decoding", i, r) for r in range(sm["replicates"])] for i in range(sm["directions"])], "rewards": rewards.tolist(),
           "accounting": dict(sum((Counter(u["accounting"]) for u in units), Counter())), "record": {**timing(units), "git": code_state(), "created_utc": utc_now()}}
    write_json(out_root / SMOOTHED, out)
    return out


# ---------------------------------------------------------------- part 5: crossed refinement (no oracle)


def cell_folder(out_root: Path, policy: str, replicate: int) -> Path:
    return out_root / "refine" / "cells" / policy / f"r{replicate}"


def seed_table(config: dict, replicate: int) -> dict[str, int]:
    settings, fn = refinement_settings(config), refinement_seed(config, replicate)
    return {f"{m.name}:{d}": fn(i, d) for i, m in enumerate(settings.modes) for d in range(1, settings.depth + 1)}


def run_refine(config: dict, inputs: dict, out_root: Path, handle, backend, *, limit: "int | None" = None, log=print) -> dict:
    """Every policy refines the same elite seeds under the replicate's seed schedule. No oracle object reaches this function."""
    from llome_es.search.candidate_selection import select_candidates
    from llome_es.search.refinement import refine

    rf, policies, settings = config["refinement"], load_policies(out_root), refinement_settings(config)
    seeds = [tuple(s) for s in inputs["elite"]["sequences"]]
    scheduled = settings.attempts(len(seeds))["total"]
    new = 0
    for replicate in range(rf["replicates"]):
        for name in rf["policies"]:
            folder = cell_folder(out_root, name, replicate)
            if (folder / CELL).exists():
                continue
            check_limit(new, limit, "refine")
            put_mean(handle, policies[name]["z"], policies[name]["z_sha256"])
            started = time.perf_counter()
            result = refine(seeds, settings, backend, refinement_seed(config, replicate))
            wall = time.perf_counter() - started
            if result.attempts != scheduled or not handle.space.is_at_committed():
                raise SystemExit(f"{name}/r{replicate}: the attempts are not the scheduled ones, or the model left the policy's coordinates")
            folder.mkdir(parents=True, exist_ok=True)
            write_jsonl(folder / OCCURRENCES, [{k: o[k] for k in OCCURRENCE_FIELDS} for o in result.occurrences])
            write_json(folder / TRAJECTORIES, {"policy": name, "replicate": replicate, "trajectories": result.trajectories})
            acquisition_seed = seed_of(config, "acquisition", replicate)  # labels do not exist yet: the subset cannot depend on them
            selection = select_candidates(result.occurrences, rf["acquisition"]["candidates"], acquisition_seed, method=rf["acquisition"]["method"])
            write_json(folder / SELECTION, {"policy": name, "replicate": replicate, **selection.info, "sequences": [list(s) for s in selection.selected]})
            parsed = result.parsed()
            write_json(folder / CELL, {  # written last: its presence marks the cell as done
                "study": config["name"], "policy": name, "replicate": replicate, "z_sha256": policies[name]["z_sha256"], "seeds": len(seeds), "seeds_sha256": inputs["elite"]["seeds_sha256"],
                "settings": settings.to_dict(), "decoding_seeds": seed_table(config, replicate), "generation_attempts": result.attempts, "parsed": len(parsed),
                "distinct": selection.info["distinct_pool"], "selected_for_acquisition": selection.info["selected"], "acquisition_seed": acquisition_seed, "steps": result.steps,
                "occurrences_sha256": sha256(folder / OCCURRENCES), "selection_sha256": sha256(folder / SELECTION), "oracle": "none: this part has no oracle object",
                "record": {"wall_seconds": round(wall, 3), "generation_seconds": round(result.generation_seconds, 3), "rescoring_seconds": round(result.rescoring_seconds, 3),
                           "machine": handle.machine, "git": code_state(), "created_utc": utc_now()}})
            new += 1
            log(f"refine {name} r{replicate}: {result.attempts} attempts, parsed {len(parsed)}, distinct {selection.info['distinct_pool']}, {wall:.1f} s")
    handle.space.restore_anchor()
    cells = load_cells(config, inputs, out_root)
    write_json(out_root / REFINEMENT, {"study": config["name"], "policies": rf["policies"], "replicates": rf["replicates"], "seeds_sha256": inputs["elite"]["seeds_sha256"],
                                       "cells": {f"{p}/r{r}": {k: v for k, v in cell.items() if k not in ("steps", "record")} for (p, r), cell in cells.items()},
                                       "record": {"wall_seconds": round(sum(c["record"]["wall_seconds"] for c in cells.values()), 1),
                                                  "generation_seconds": round(sum(c["record"]["generation_seconds"] for c in cells.values()), 1),
                                                  "rescoring_seconds": round(sum(c["record"]["rescoring_seconds"] for c in cells.values()), 1), "git": code_state(), "created_utc": utc_now()}})
    return {"new_units": new}


def load_cells(config: dict, inputs: dict, out_root: Path, *, smoke: bool = True) -> dict:
    """Every refinement cell's record, verified against the configuration; all of them must exist."""
    rf, settings = config["refinement"], json.loads(json.dumps(refinement_settings(config).to_dict()))
    cells = {}
    for replicate in range(rf["replicates"]):
        for name in rf["policies"]:
            folder = cell_folder(out_root, name, replicate)
            if not (folder / CELL).exists():
                raise SystemExit(f"{recorded(folder)} is not generated yet")
            cell = read_json(folder / CELL)
            if sha256(folder / OCCURRENCES) != cell["occurrences_sha256"] or sha256(folder / SELECTION) != cell["selection_sha256"]:
                raise SystemExit(f"{recorded(folder)}: the occurrences or the selection are not the ones the cell's record describes")
            if cell["decoding_seeds"] != seed_table(config, replicate) or cell["settings"] != settings or cell["seeds_sha256"] != inputs["elite"]["seeds_sha256"]:
                raise SystemExit(f"{recorded(folder)} was not generated with this configuration")
            if cell["record"]["machine"]["smoke"] and not smoke:
                raise SystemExit(f"{recorded(folder)} was generated on another machine than the manifest's (a smoke run)")
            cells[(name, replicate)] = cell
    return cells


# ---------------------------------------------------------------- the generate stage


def oracle_identity(config: dict, ledger: str) -> dict:
    return {"kind": "es_v4a_fixed_state", "ledger": ledger, "name": config["name"], "instance_id": config["instance_id"], "infeasible_reward": config["oracle"]["infeasible_reward"],
            "checkpoint": config["checkpoint"]["sha256"], "parameterization": config["parameterization"]["name"], "inputs_sha256": config["inputs"]["sha256"],
            "algorithm": "none: a fixed-state diagnostic; isotropic Gaussian perturbations of z = 0 and single candidate updates, no iterative optimization",
            "sigma": config["gradient"]["sigma"], "update_rms": config["policies"]["update_rms"], "reward": config["gradient"]["reward"], "seed": config["seed"]["master"],
            "initial_dataset": None, "labels_enter_an_optimization_archive": False}


def parse_stop(text: "str | None") -> "tuple[str, int | None] | None":
    if text is None:
        return None
    part, _, units = text.partition(":")
    if part not in PARTS or (units and (not units.isdigit() or int(units) < 1)):
        raise SystemExit(f"--stop-after takes PART or PART:UNITS with PART one of {PARTS}")
    return part, int(units) if units else None


def run_parts(config: dict, inputs: dict, out_root: Path, handle, oracle, backend, *, parts=PARTS, stop=None, generate=None, log=print) -> dict:
    """The parts in their fixed order. Returns what was done and whether the session stopped on purpose."""
    done: dict[str, Any] = {"parts": {}, "stopped": None}
    try:
        for part in PARTS:
            if part not in parts:
                continue
            limit = stop[1] if stop is not None and stop[0] == part else None
            if part == "gradient":
                done["parts"][part] = run_gradient(config, inputs, out_root, handle, oracle, generate=generate, limit=limit, log=log)
            elif part == "policies":
                done["parts"][part] = run_policies(config, inputs, out_root, handle, log=log)
            elif part == "evaluate":
                done["parts"][part] = run_evaluate(config, inputs, out_root, handle, oracle, generate=generate, limit=limit, log=log)
            elif part == "smoothed":
                done["parts"][part] = run_smoothed(config, inputs, out_root, handle, oracle, generate=generate, limit=limit, log=log)
            else:
                before = oracle.counters()
                done["parts"][part] = run_refine(config, inputs, out_root, handle, backend, limit=limit, log=log)
                done["parts"][part]["oracle_untouched"] = oracle.counters() == before
            if stop is not None and stop[0] == part:
                done["stopped"] = f"stopped on purpose after {part}"
                break
    except Stopped as stopped:
        done["stopped"] = str(stopped)
        handle.space.restore_anchor()  # a stop falls between two units: the model may hold a policy's coordinates
    return done


def generate(config: dict, out_root: Path, args) -> int:
    from llome_es.oracle import TrackedOracle, load_f2

    if not config["approval"]["approved"]:
        raise SystemExit(f"configuration {config['name']} is not approved")
    parts = tuple(args.parts.split(",")) if args.parts else PARTS
    if not set(parts) <= set(PARTS):
        raise SystemExit(f"--parts takes a comma-separated subset of {PARTS}")
    stop = parse_stop(args.stop_after)
    verify(config)
    set_numerics_environment(config)
    from es_v2_gradient_replicates import GuardedOracle
    from run_marge import InputAudit

    audit = InputAudit().install()
    from llome_es.search.backend import ModelBackend

    inputs = load_inputs(config)
    started, now = time.perf_counter(), utc_now()
    config_sha = sha256(args.config)
    out_root.mkdir(parents=True, exist_ok=True)
    state = read_json(out_root / RUN) if (out_root / RUN).exists() else {"study": config["name"], "config_file": recorded(args.config), "config_sha256": config_sha,
                                                                         "inputs_sha256": config["inputs"]["sha256"], "sessions": []}
    if state["config_sha256"] != config_sha:
        raise SystemExit(f"{recorded(out_root)} was started with another configuration")
    handle = load_model(config, smoke=args.smoke)
    audit.allow(handle.adapter_dir.parent, SELECTED, out_root)
    tracked = TrackedOracle(load_f2(), infeasible_reward=config["oracle"]["infeasible_reward"], budget=config["oracle"]["reward_budget"], ledger_path=out_root / LEDGER,
                            resume=True, experiment_id=f"es-diagnostic-{out_root.name}", config=oracle_identity(config, "reward"))
    oracle = GuardedOracle(tracked, audit.guard)
    g = config["generation"]
    backend = ModelBackend(handle.model, handle.tokenizer, max_new_tokens=g["max_new_tokens"], batch_prompts=g["batch_prompts"], score_batch=config["refinement"]["score_batch"])
    warm_up(handle, inputs["training"]["sequences"])
    before = tracked.counters()
    done = run_parts(config, inputs, out_root, handle, oracle, backend, parts=parts, stop=stop, log=lambda message: print(message, flush=True))
    checks = integrity(handle)
    own = (recorded(out_root),) if out_root.is_relative_to(ROOT) else ()
    state["sessions"].append({"started_utc": now, "ended_utc": utc_now(), "command": [Path(sys.argv[0]).name, *sys.argv[1:]], "git": code_state(), "machine": handle.machine,
                              "smoke": bool(args.smoke), **done, "wall_seconds": round(time.perf_counter() - started, 1), "checks": checks,
                              "oracle": {"experiment_id": tracked.experiment_id, "config_fingerprint": tracked.config_fingerprint, "before": before, "after": tracked.counters()},
                              "inputs_audit": audit.summary(own)})
    write_json(out_root / RUN, state)
    audit.guard()
    print(f"parts: {done['parts']}; {done['stopped'] or 'finished the requested parts'}; checks {checks}")
    return 0 if all(checks.values()) else 1


# ---------------------------------------------------------------- scoring the refinement pools


def score(config: dict, out_root: Path, args) -> int:
    from llome_es.oracle import TrackedOracle, load_f2

    if (out_root / SCORING).exists() or (out_root / REFINE_LEDGER).exists():
        raise SystemExit(f"{recorded(out_root)} already holds the scores; nothing is scored twice")
    verify(config)
    inputs = load_inputs(config)
    cells = load_cells(config, inputs, out_root, smoke=args.smoke)
    instance = load_f2()
    oracle = TrackedOracle(instance, infeasible_reward=config["oracle"]["infeasible_reward"], budget=config["oracle"]["refinement_budget"], ledger_path=out_root / REFINE_LEDGER,
                           experiment_id=f"es-diagnostic-{out_root.name}-refinement", config=oracle_identity(config, "refinement"))
    labels: dict[tuple, "float | None"] = {}
    groups = {}
    for (policy, replicate), cell in cells.items():  # the order of generation: replicate, then policy
        folder = cell_folder(out_root, policy, replicate)
        sequences = sorted({tuple(o["sequence"]) for o in read_jsonl(folder / OCCURRENCES) if o["parsed"]})
        before = oracle.counters()
        if sequences:
            result = oracle.score(np.array(sequences, dtype=np.int64), context={"phase": "refinement_scoring", "policy": policy, "replicate": replicate})
            for s, ok, raw in zip(sequences, np.asarray(result.feasible, dtype=bool).tolist(), np.asarray(result.raw, dtype=np.float64).tolist()):
                labels[s] = raw if ok else None
        new = oracle.oracle_calls_unique - before["oracle_calls_unique"]
        groups[f"{policy}/r{replicate}"] = {"generation_attempts": cell["generation_attempts"], "parsed_occurrences": cell["parsed"], "distinct_candidates_scored": len(sequences),
                                            "new_evaluations_in_this_order": new, "shared_label_cache_hits": len(sequences) - new,
                                            "selected_for_acquisition": cell["selected_for_acquisition"]}
        print(f"{policy} r{replicate}: {len(sequences):,} distinct candidates, {new:,} new evaluations", flush=True)
    elite = [tuple(s) for s in inputs["elite"]["sequences"]]
    seed_checks = [labels[s] == f for s, f in zip(elite, inputs["elite"]["fitness"]) if s in labels]
    with (out_root / "refine" / LABELS).open("w", encoding="utf-8", newline="\n") as f:
        for s in sorted(labels):
            f.write(json.dumps({"sequence": list(s), "feasible": labels[s] is not None, "raw_score": labels[s]}, allow_nan=False) + "\n")
    write_json(out_root / SCORING, {
        "study": config["name"], "smoke": bool(args.smoke), "groups": groups, "distinct_candidates": len(labels), "seeds_scored_again": len(seed_checks),
        "seed_labels_equal_the_runs": all(seed_checks), "labels_file": (Path("refine") / LABELS).as_posix(), "labels_sha256": sha256(out_root / "refine" / LABELS),
        "oracle": {"instance_id": instance.instance_id, "experiment_id": oracle.experiment_id, "config_fingerprint": oracle.config_fingerprint, "ledger": REFINE_LEDGER.as_posix(),
                   "budget": config["oracle"]["refinement_budget"], "infeasible_reward": config["oracle"]["infeasible_reward"], **oracle.counters(), "cache_started_empty": True,
                   "labels_enter_an_optimization_archive": False,
                   "note": "the order of scoring (replicate, then policy) decides which cell a shared sequence is new in: new_evaluations_in_this_order is an accounting of the "
                           "ledger, not a property of a policy; distinct_candidates_scored is each cell's standalone number"},
        "record": {"git": code_state(), "created_utc": utc_now(), "device": "cpu", "model_loaded": False}})
    print(f"{len(labels):,} distinct candidates scored; wrote {recorded(out_root / SCORING)}")
    return 0


# ---------------------------------------------------------------- comparing an uninterrupted run with a resumed one


def strip(value: Any) -> Any:
    """A value without what legitimately differs between two executions: everything under a ``record`` key, and the experiment identifier (it follows the folder's name)."""
    if isinstance(value, dict):
        return {k: strip(v) for k, v in value.items() if k not in ("record", "experiment_id")}
    if isinstance(value, list):
        return [strip(v) for v in value]
    return value


def content_digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(strip(value), sort_keys=True, allow_nan=False).encode()).hexdigest()


def comparable(out_root: Path) -> dict[str, str]:
    """Every output of a folder as a digest of its content without timings, machine and commit. Ledger rows keep everything but the session that wrote them."""
    out = {}
    for path in sorted(out_root.rglob("*")):
        if not path.is_file() or path.name in (RUN, RESUME_CHECK) or path.name.startswith(("summary", "report")) or path.name.endswith(".tmp") or path.parent.name == "figures":
            continue
        name = path.relative_to(out_root).as_posix()
        if path.name == "ledger.jsonl":
            out[name] = content_digest([{k: v for k, v in r.items() if k != "session_id"} for r in read_jsonl(path)])
        elif path.suffix == ".jsonl":
            out[name] = content_digest(read_jsonl(path))
        elif path.suffix == ".json":
            out[name] = content_digest(read_json(path))
        else:
            out[name] = sha256(path)
    return out


def compare(a: Path, b: Path) -> dict:
    x, y = comparable(a), comparable(b)
    differing = sorted(name for name in set(x) & set(y) if x[name] != y[name])
    sessions = {recorded(folder): len(read_json(folder / RUN)["sessions"]) if (folder / RUN).exists() else 0 for folder in (a, b)}
    result = {"a": recorded(a), "b": recorded(b), "files_compared": len(set(x) & set(y)), "only_in_a": sorted(set(x) - set(y)), "only_in_b": sorted(set(y) - set(x)),
              "differing": differing, "identical": not differing and set(x) == set(y) and bool(x), "sessions": sessions,
              "compared": "every output file without its 'record' entries (timings, machine, commit, time) and without the experiment identifier, which follows the folder's name; "
                          "ledger rows also without the session identifier",
              "created_utc": utc_now()}
    write_json(b / RESUME_CHECK, result)
    return result


def main(argv=None) -> int:
    args = parse_args(argv)
    config = load_config(args.config)
    if args.stage == "compare":
        if len(args.folders) != 2:
            raise SystemExit("compare takes two folders")
        result = compare(args.folders[0].resolve(), args.folders[1].resolve())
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
        raise SystemExit("a smoke run needs --out-dir outside the diagnostic's folder")
    if not args.smoke and out_root != home and config["kind"] != "integration":
        raise SystemExit(f"the diagnostic's folder is {config['out_dir']}; another folder is for --smoke or for the reduced integration test")
    if args.stage == "generate":
        return generate(config, out_root, args)
    return score(config, out_root, args)


if __name__ == "__main__":
    raise SystemExit(main())
