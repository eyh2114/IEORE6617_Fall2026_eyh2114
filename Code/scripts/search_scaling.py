#!/usr/bin/env python
"""Search-scaling diagnostics: more seeds and deeper refinement from fixed checkpoints, generated without the oracle.

docs/SEARCH_SCALING.md (the instruction of 2026-12-05, docs/LLOME_SEARCH_SCALING_INSTRUCTIONS.md). A fixed
adapter generates from a fixed seed panel (``search_scaling_panels.py``) with the search of the primary runs
(``search.refine``, maximum-likelihood continuation), at larger refinement depths and with more seeds. Nothing is
trained and no oracle object exists while generating.

* A *combination* is one adapter on one seed panel at one state of a finished run.
* A *unit* is one run of ``search.refine`` over one *chunk* of a panel (seeds 1-64, 65-128, 129-192, 193-200:
  the sampler draws a batch of 64 prompts from one generator, so a chunk is the smallest piece with its own random
  stream). Its family is ``greedy`` (one deterministic trajectory per seed), ``calibrated`` (the primary runs'
  temperatures and samples) or ``paper`` (six temperatures, ten samples). A stochastic unit belongs to a decoding
  replication and a block; an independent shallow block is its own unit, which starts from the original seeds
  again, while a deep unit keeps its selected parents through every step.
* Decoding seeds are a function of (family, replication, chunk, block, temperature, depth) and nothing else, the
  same in every combination (matched). So the first steps of a deep unit are the unit a smaller depth would have
  run, and a panel's first chunks are the units a smaller panel would have run: a *pool* of fewer seeds or less
  depth is a prefix of what was generated, not another sample.
* A *pool* is the set of attempts an experiment compares: the greedy units and the stochastic units of some
  chunks and blocks, up to a depth. Pools are defined in the configuration before anything is scored.

Stages, each its own command:

``check``     verify the configuration against the files it names; print units, attempts and pools. No model, no oracle.
``generate``  run the units of the given tiers that are not generated yet (GPU). Every attempt is stored with its
              parent, its depth, its likelihood and whether it became the next parent. A finished unit is never
              generated again, so an interrupted session is continued by the same command.
``score``     every distinct parseable candidate of a tier's units, once, through one ``TrackedOracle`` on this
              study's own ledger (CPU). A later tier continues the same ledger.

    python scripts/search_scaling.py --config configs/diagnostics/NAME.json check
    python scripts/search_scaling.py --config configs/diagnostics/NAME.json --out-dir results/marge/FOLDER generate --tiers core
    python scripts/search_scaling.py --config configs/diagnostics/NAME.json --out-dir results/marge/FOLDER score --tier core

The analysis is ``search_scaling_analysis.py``.

**Offline.** The labels are on this study's ledger; they enter no optimization archive and choose no seed, prompt
or training example of any run. No motif information is read here. This is not an iterative run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from crossed_generation import build_handle, code_state, machine, write_json  # noqa: E402
from plateau_seed_panels import panel_digest  # noqa: E402
from score_unselected_pools import read_json, read_jsonl, recorded, sha256  # noqa: E402
from search_scaling_panels import load_panels  # noqa: E402

STAGES = ("check", "generate", "score")
GENERATION, OCCURRENCES, TRAJECTORIES = "generation.json", "occurrences.jsonl", "trajectories.json"
LEDGER = "search_scaling_ledger.jsonl"
CONFIG_KEYS = {"name", "purpose", "approval", "instance_id", "panels", "runs", "base", "models", "combinations", "search", "families", "decoding", "tiers", "pools", "acquisition",
               "numerics", "manifest", "oracle"}
GREEDY = "greedy"
RUN_KEYS = ("continuation", "max_new_tokens", "batch_prompts", "score_batch")  # of the search, as in the primary runs


def labels_file(tier: str) -> str:
    return f"labels-{tier}.jsonl"


def scoring_file(tier: str) -> str:
    return f"scoring-{tier}.json"


# ---------------------------------------------------------------- configuration


def load_config(path: Path) -> dict:
    config = read_json(path)
    if set(config) != CONFIG_KEYS:
        raise SystemExit(f"the configuration must have exactly the fields {sorted(CONFIG_KEYS)}")
    return config


def unit_name(family: str, chunk: int, replication: int = 0, block: int = 0, check_depth: "int | None" = None) -> str:
    if family == GREEDY:
        return f"c{chunk}-greedy"
    name = f"c{chunk}-r{replication}-{'b' if family == 'calibrated' else 'p'}{block:02d}"
    return name if check_depth is None else f"{name}-prefix{check_depth:02d}"


def units_of(config: dict, combination: str) -> list[dict]:
    """Every unit of a combination, from its ``units`` specifications. Names are unique: one unit, one depth."""
    out: dict[str, dict] = {}
    for spec in config["combinations"][combination]["units"]:
        family = spec["family"]
        if family != GREEDY and family not in config["families"]:
            raise SystemExit(f"{combination}: unknown family {family!r}")
        if spec["tier"] not in config["tiers"]:
            raise SystemExit(f"{combination}: unknown tier {spec['tier']!r}")
        check = bool(spec.get("prefix_check", False))
        for chunk in spec["chunks"]:
            for replication in ([0] if family == GREEDY else spec["replications"]):
                for block in ([0] if family == GREEDY else spec["blocks"]):
                    name = unit_name(family, chunk, replication, block, spec["depth"] if check else None)
                    if name in out:
                        raise SystemExit(f"{combination}: unit {name} is specified twice")
                    out[name] = {"name": name, "combination": combination, "family": family, "chunk": chunk, "replication": replication, "block": block, "depth": spec["depth"],
                                 "tier": spec["tier"], "prefix_check_of": unit_name(family, chunk, replication, block) if check else None}
    for u in out.values():
        target = u["prefix_check_of"]
        if target is not None and (target not in out or out[target]["depth"] <= u["depth"] or out[target]["tier"] != u["tier"]):
            raise SystemExit(f"{combination}: {u['name']} checks a prefix of a unit that is missing, not deeper, or of another tier")
    return list(out.values())


def chunk_seeds(config: dict, seeds: list[tuple], chunk: int) -> list[tuple]:
    size = config["search"]["chunk"]
    return list(seeds[chunk * size: (chunk + 1) * size])


def family_modes(config: dict, family: str):
    from llome_es.search import DecodingMode

    if family == GREEDY:
        return (DecodingMode("greedy", None, 1),)
    f = config["families"][family]
    return tuple(DecodingMode(f"T{t:g}", float(t), f["samples"]) for t in f["temperatures"])


def decoding_seed_of(config: dict, family: str, replication: int, chunk: int, block: int, temperature: "float | None", depth: int) -> int:
    """The seed of one generation call: a function of these six values and the study's master seed (``numpy.random.SeedSequence`` with a spawn key)."""
    key = (0 if family == GREEDY else config["families"][family]["key"], replication, chunk, block, 0 if temperature is None else int(round(1000 * temperature)), depth)
    return int(np.random.SeedSequence(entropy=config["decoding"]["master_seed"], spawn_key=key).generate_state(1)[0])


def unit_settings(config: dict, unit: dict):
    """The refinement settings of a unit and its decoding seeds. A prefix check has the seeds of the unit it checks."""
    from llome_es.search import RefinementSettings

    modes = family_modes(config, unit["family"])
    settings = RefinementSettings(depth=unit["depth"], modes=modes, continuation=config["search"]["continuation"], keep_text="unparsed")
    return settings, (lambda mode_index, depth: decoding_seed_of(config, unit["family"], unit["replication"], unit["chunk"], unit["block"], modes[mode_index].temperature, depth))


def seed_table(config: dict, unit: dict) -> list[list[int]]:
    settings, seed = unit_settings(config, unit)
    return [[seed(m, d) for d in range(1, unit["depth"] + 1)] for m in range(len(settings.modes))]


def unit_attempts(config: dict, unit: dict, seeds: int) -> int:
    per_step = 1 if unit["family"] == GREEDY else config["families"][unit["family"]]["samples"] * len(config["families"][unit["family"]]["temperatures"])
    return seeds * unit["depth"] * per_step


def pool_parts(config: dict, combination: str, pool: str, replication: int, panel_seeds: int) -> "list[tuple[dict, int]] | None":
    """The units of a pool with the depth each is read to, or ``None`` if the combination did not generate them. Greedy units first."""
    spec = config["pools"][pool]
    size = config["search"]["chunk"]
    if spec["seeds"] > panel_seeds or (spec["seeds"] % size and spec["seeds"] != panel_seeds):
        return None
    units = {u["name"]: u for u in units_of(config, combination)}
    chunks = range(-(-spec["seeds"] // size))
    names = [unit_name(GREEDY, c) for c in chunks] + [unit_name(spec["family"], c, replication, b) for c in chunks for b in spec["blocks"]]
    if any(n not in units or units[n]["depth"] < spec["depth"] for n in names):
        return None
    return [(units[n], spec["depth"]) for n in names]


def pool_replications(config: dict, combination: str, pool: str, panel_seeds: int) -> list[int]:
    replications = sorted({u["replication"] for u in units_of(config, combination) if u["family"] == config["pools"][pool]["family"] and u["prefix_check_of"] is None})
    return [r for r in replications if pool_parts(config, combination, pool, r, panel_seeds) is not None]


def part_attempts(config: dict, unit: dict, depth: int, seeds: int) -> int:
    return unit_attempts(config, {**unit, "depth": depth}, seeds)


def specification_digest(config: dict) -> str:
    """The identity of what is fixed before scoring: the pool definitions and the acquisition simulation."""
    return hashlib.sha256(json.dumps({"pools": config["pools"], "acquisition": config["acquisition"]}, sort_keys=True).encode()).hexdigest()


def model_folder(config: dict, name: str) -> Path:
    model = config["models"][name]
    return (ROOT / model["folder"]).resolve() if "folder" in model else (ROOT / "checkpoints" / "sft" / config["base"]["sft_run"] / config["base"]["weights"]).resolve()


def verify(config: dict) -> dict:
    """Check the configuration against the artifacts it names; raises ``SystemExit`` on a mismatch. No model, no oracle call."""
    from llome_es.marge.runner import derive_seed
    from llome_es.oracle import load_f2
    from llome_es.search import CONTINUATIONS

    if load_f2().instance_id != config["instance_id"]:
        raise SystemExit("the configuration names another Ehrlich instance than the benchmark")
    panels = load_panels(config["panels"]["folder"], config["panels"]["sha256"])
    s = config["search"]
    if s["continuation"] != "max_likelihood" or s["continuation"] not in CONTINUATIONS:
        raise SystemExit("the continuation rule of the diagnostics is the primary runs': max_likelihood")
    if s["chunk"] != s["batch_prompts"]:
        raise SystemExit("a chunk is one batch of prompts: that is what makes a smaller panel's units a prefix of a larger panel's")
    runs = {}
    for name, spec in config["runs"].items():
        record = read_json(ROOT / spec["run"] / "run.json")
        if record.get("finished") is not True or record.get("config_name") != spec["config_name"]:
            raise SystemExit(f"{spec['run']} is not the finished run of configuration {spec['config_name']}")
        settings = record["settings"]
        if any(settings[k] != s[k] for k in RUN_KEYS) or settings["seeds"] != s["chunk"] or not settings["greedy"]:
            raise SystemExit(f"the search settings are not those of {spec['run']}")
        calibrated = config["families"]["calibrated"]
        if list(settings["temperatures"]) != calibrated["temperatures"] or settings["samples"] != calibrated["samples"]:
            raise SystemExit(f"the calibrated family is not the temperatures and samples of {spec['run']}")
        primary = record["config"]
        if primary.get("numerics", {}).get("deterministic_algorithms") != config["numerics"]["deterministic_algorithms"] or \
                primary.get("numerics", {}).get("disable_tf32") != config["numerics"]["disable_tf32"] or primary.get("manifest") != config["manifest"]:
            raise SystemExit(f"the numerical settings or the manifest are not those of {spec['run']}")
        if primary["checkpoint"]["run"] != config["base"]["sft_run"] or primary["checkpoint"]["sha256"] != config["base"]["file_sha256"]:
            raise SystemExit(f"the base adapter is not the SFT checkpoint of {spec['run']}")
        if record["initial_adapter"] != config["base"]["adapter_digest"]:
            raise SystemExit("the digest pinned for the SFT adapter is not the one the runs started from")
        runs[name] = record
    if len({f["key"] for f in config["families"].values()}) != len(config["families"]) or any(f["key"] < 1 for f in config["families"].values()):
        raise SystemExit("every family needs its own positive key (0 is the greedy family)")
    files = {}
    for name, model in config["models"].items():
        folder = model_folder(config, name)
        present = (folder / "adapter_model.safetensors").exists()
        if present and sha256(folder / "adapter_model.safetensors") != model["file_sha256"]:
            raise SystemExit(f"the adapter file of model {name} is not the one the configuration pins")
        files[name] = present
        if "trained_by" in model:
            row = runs[model["trained_by"]]["rounds"][model["after_round"] - 1]
            if row["round"] != model["after_round"] or row["adapter"]["after"] != model["adapter_digest"] or not model["folder"].endswith(row["adapter"]["saved_to"]):
                raise SystemExit(f"model {name} is not the adapter the {model['trained_by']} run saved after round {model['after_round']}")
        elif model["adapter_digest"] != config["base"]["adapter_digest"] or model["file_sha256"] != config["base"]["file_sha256"]:
            raise SystemExit(f"model {name} is not the base SFT adapter")
    for state, expected in config["acquisition"]["priority_seeds"].items():
        rounds = {p["for_round"] for p in panels.values() if p["state"] == state}
        if len(rounds) != 1 or derive_seed(0, "candidate_selection", next(iter(rounds))) != expected:
            raise SystemExit(f"the priority seed of state {state} is not the one the runner derives for the round after it")
    out = {}
    total, by_tier, seen_seeds = 0, {t: 0 for t in config["tiers"]}, {}
    for name, c in config["combinations"].items():
        if c["model"] not in config["models"] or c["panel"] not in panels:
            raise SystemExit(f"combination {name}: unknown model or panel")
        panel, model = panels[c["panel"]], config["models"][c["model"]]
        if panel["state"] != c["state"] or c["state"] not in config["acquisition"]["priority_seeds"]:
            raise SystemExit(f"combination {name}: its panel is not of the state it names")
        run = config["runs"][model["trained_by"]]["run"] if "trained_by" in model else panel["run"]
        if panel["run"] != run or model.get("after_round", panel["after_round"]) != panel["after_round"]:
            raise SystemExit(f"combination {name}: the adapter is not the one of its panel's state")
        if "trained_by" not in model and any(r["adapter"]["generation"] != config["base"]["adapter_digest"] for r in read_json(ROOT / panel["run"] / "run.json")["rounds"]):
            raise SystemExit(f"combination {name}: the run of its panel did not generate with the SFT adapter")
        units = units_of(config, name)
        attempts = {t: 0 for t in config["tiers"]}
        for u in units:
            seeds = chunk_seeds(config, panel["seeds"], u["chunk"])
            if not seeds:
                raise SystemExit(f"combination {name}: the panel has no chunk {u['chunk']}")
            attempts[u["tier"]] += unit_attempts(config, u, len(seeds))
            if u["prefix_check_of"] is None:
                total += unit_attempts(config, u, len(seeds))
                if u["family"] != GREEDY:
                    for m, row in enumerate(seed_table(config, u)):
                        for d, value in enumerate(row):
                            key = (u["family"], u["replication"], u["chunk"], u["block"], m, d)
                            if seen_seeds.setdefault(value, key) != key:
                                raise SystemExit(f"two generation calls share the decoding seed {value}: choose another master seed")
        pools = {}
        for pool, spec in config["pools"].items():
            replications = pool_replications(config, name, pool, len(panel["seeds"]))
            if not replications:
                continue
            for r in replications:
                parts = pool_parts(config, name, pool, r, len(panel["seeds"]))
                made = sum(part_attempts(config, u, d, len(chunk_seeds(config, panel["seeds"], u["chunk"]))) for u, d in parts)
                stochastic = sum(part_attempts(config, u, d, len(chunk_seeds(config, panel["seeds"], u["chunk"]))) for u, d in parts if u["family"] != GREEDY)
                if made != spec["attempts"] or stochastic != spec["stochastic_attempts"]:
                    raise SystemExit(f"pool {pool} of {name}: {made} attempts ({stochastic} stochastic), the configuration says {spec['attempts']} ({spec['stochastic_attempts']})")
            pools[pool] = replications
        for t in attempts:
            by_tier[t] += attempts[t]
        out[name] = {"model": c["model"], "panel": c["panel"], "state": c["state"], "panel_seeds": len(panel["seeds"]), "units": len(units), "attempts_by_tier": attempts,
                     "pools": {p: r for p, r in pools.items()}}
    if config["oracle"]["budget"] != total:
        raise SystemExit(f"the oracle cap must be the number of generation attempts that can be scored, {total}: no more distinct candidates can exist")
    return {"name": config["name"], "approved": config["approval"]["approved"], "instance_id": config["instance_id"], "panels": {n: p["sha256"] for n, p in panels.items()},
            "adapter_files_present": files, "combinations": out, "generation_attempts_by_tier": by_tier, "generation_attempts": sum(by_tier.values()),
            "attempts_that_can_be_scored": total, "oracle_cap": config["oracle"]["budget"], "specification_sha256": specification_digest(config),
            "needs_a_gpu": "the generate stage only", "confirmatory_prompts_read": False}


# ---------------------------------------------------------------- generation


class ModelSession:
    """One adapter in memory for the units of its combinations. Tests use a stand-in with the same attributes."""

    def __init__(self, config: dict, name: str, device, smoke: bool) -> None:
        self.config, self.name, self.device = config, name, device
        self.handle, self.identity = build_handle(config, name, device)
        self.found = machine(config, self.handle, device)
        if not self.found["manifest_matches"] and not smoke:
            raise SystemExit("this machine is not the one the configuration's manifest describes; nothing was generated:\n  " + "\n  ".join(self.found["manifest_mismatches"]))
        self.full = self.handle.full_digest()
        self.backend = self.handle.backend

    def unchanged(self) -> bool:
        return self.handle.digest() == self.config["models"][self.name]["adapter_digest"] and self.handle.full_digest() == self.full

    def start_unit(self) -> None:
        import torch

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def peak_memory_mib(self) -> "float | None":
        import torch

        return round(torch.cuda.max_memory_allocated(self.device) / 1024**2, 1) if self.device.type == "cuda" else None

    def close(self) -> None:
        import torch

        del self.handle, self.backend
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def stored(o: dict) -> dict:
    """An occurrence as it is stored: without the seed (the ``seed_index``-th sequence of the unit's chunk)."""
    return {k: v for k, v in o.items() if k != "seed_sequence"}


def same_prefix(check: list[dict], target: list[dict], depth: int) -> dict:
    """Whether the attempts of a shallow unit are the first ``depth`` steps of a deep unit with the same decoding seeds."""
    prefix = [o for o in target if o["depth"] <= depth]
    keys = ("trajectory", "mode", "seed_index", "depth", "candidate", "decoding_seed", "parent", "parsed", "sequence", "text", "selected_as_parent")
    differing = sum(any(a[k] != b[k] for k in keys) for a, b in zip(check, prefix)) + abs(len(check) - len(prefix))
    gaps = [abs(a["normalized_logp"] - b["normalized_logp"]) for a, b in zip(check, prefix) if a["parsed"] and b["parsed"]]
    return {"depth": depth, "attempts_compared": len(check), "attempts_that_differ": differing, "identical_attempts": differing == 0,
            "identical_likelihoods": differing == 0 and all(g == 0.0 for g in gaps), "largest_likelihood_difference": max(gaps) if gaps else None}


def run_units(config: dict, out_root: Path, open_model, *, tiers: list[str], smoke: bool = False, only: "list[str] | None" = None, names: "list[str] | None" = None) -> int:
    """Generate every unit of ``tiers`` that has no ``generation.json`` yet. ``open_model(name)`` gives the session of a model."""
    from llome_es.search import refine

    if not config["approval"]["approved"]:
        raise SystemExit(f"configuration {config['name']} is not approved")
    if any(t not in config["tiers"] for t in tiers):
        raise SystemExit(f"tiers are {sorted(config['tiers'])}")
    verify(config)
    panels = load_panels(config["panels"]["folder"], config["panels"]["sha256"])
    out_root = out_root.resolve()
    order = list(config["combinations"])
    todo: dict[str, list[dict]] = {}
    for name, c in config["combinations"].items():
        if only and name not in only:
            continue
        for u in units_of(config, name):
            if u["tier"] in tiers and (names is None or u["name"] in names) and not (out_root / name / u["name"] / GENERATION).exists():
                todo.setdefault(c["model"], []).append(u)
    if not todo:
        print("every unit is generated; nothing to do")
        return 0
    for model_name in config["models"]:
        if model_name not in todo:
            continue
        session = open_model(model_name)
        # greedy first, then replication by replication (a replication is complete before the next begins); a prefix check after the unit it checks
        jobs = sorted(todo[model_name], key=lambda u: (u["family"] != GREEDY, u["replication"], u["prefix_check_of"] is not None, u["block"], order.index(u["combination"]), u["chunk"]))
        for u in jobs:
            name = u["combination"]
            panel = panels[config["combinations"][name]["panel"]]
            seeds = chunk_seeds(config, panel["seeds"], u["chunk"])
            settings, decoding_seed = unit_settings(config, u)
            session.start_unit()
            started = time.perf_counter()
            result = refine(seeds, settings, session.backend, decoding_seed)
            wall = time.perf_counter() - started
            if result.attempts != unit_attempts(config, u, len(seeds)):
                raise SystemExit(f"{name}/{u['name']}: the number of generation attempts is not the scheduled one")
            if not session.unchanged():
                raise SystemExit(f"{name}/{u['name']}: generation changed the model")
            rows = [stored(o) for o in result.occurrences]
            if any("fitness" in o or "feasible" in o or "raw_score" in o for o in rows):
                raise SystemExit("an occurrence record carries an oracle field")
            check = None
            if u["prefix_check_of"] is not None:
                target = out_root / name / u["prefix_check_of"]
                if not (target / GENERATION).exists():
                    raise SystemExit(f"{name}/{u['name']}: the unit it checks is not generated")
                check = {"of": u["prefix_check_of"], **same_prefix(rows, read_jsonl(target / OCCURRENCES), u["depth"])}
            folder = out_root / name / u["name"]
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / OCCURRENCES).open("w", encoding="utf-8", newline="\n") as f:
                for row in rows:
                    f.write(json.dumps(row, allow_nan=False) + "\n")
            write_json(folder / TRAJECTORIES, {"combination": name, "unit": u["name"], "chunk": u["chunk"], "trajectories": result.trajectories})
            parsed = result.parsed()
            write_json(folder / GENERATION, {  # written last: a unit with this file is finished
                "study": config["name"], "combination": name, "model": config["combinations"][name]["model"], "panel": config["combinations"][name]["panel"],
                "state": config["combinations"][name]["state"], "unit": u, "smoke": bool(smoke), "settings": settings.to_dict(), "decoding_seeds": seed_table(config, u),
                "decoding_master_seed": config["decoding"]["master_seed"], "adapter": {**session.identity, "digest": config["models"][model_name]["adapter_digest"],
                                                                                    "file_sha256": config["models"][model_name]["file_sha256"], "unchanged_after_the_unit": True},
                "panel_sha256": panel["sha256"], "chunk_sha256": panel_digest(seeds), "seeds": len(seeds), "first_seed_index": u["chunk"] * config["search"]["chunk"],
                "generation_attempts": result.attempts, "parsed": len(parsed), "distinct": len({tuple(o["sequence"]) for o in parsed}), "steps": result.steps,
                "prefix_check": check, "generation_seconds": result.generation_seconds, "rescoring_seconds": result.rescoring_seconds, "wall_seconds": wall,
                "peak_gpu_memory_mib": session.peak_memory_mib(), **session.found, "oracle": "none: no oracle object exists in this stage", "confirmatory_prompts_read": False,
                "git": code_state(), "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "occurrences_file": OCCURRENCES,
                "occurrences_sha256": sha256(folder / OCCURRENCES),
            })
            note = "" if check is None else f"; prefix of {check['of']}: {'identical' if check['identical_likelihoods'] else 'identical attempts, other likelihoods' if check['identical_attempts'] else 'DIFFERENT'}"
            print(f"{name}/{u['name']}: {result.attempts} attempts, parsed {len(parsed)}, generation {result.generation_seconds:.1f} s, rescoring {result.rescoring_seconds:.1f} s{note}", flush=True)
        session.close()
    return 0


def generate(config: dict, out_root: Path, *, tiers: list[str], smoke: bool = False, only: "list[str] | None" = None, names: "list[str] | None" = None) -> int:
    """``run_units`` with the real model, under the numerical settings of the primary runs."""
    if config["numerics"]["deterministic_algorithms"]:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # read by cuBLAS when its handle is made: before the first GPU operation
    import torch

    from llome_es.sft.modeling import default_device

    if config["numerics"]["deterministic_algorithms"]:
        torch.use_deterministic_algorithms(True)
    if config["numerics"]["disable_tf32"]:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    device = default_device()
    return run_units(config, out_root, lambda name: ModelSession(config, name, device, smoke), tiers=tiers, smoke=smoke, only=only, names=names)


# ---------------------------------------------------------------- reading what was generated


def load_unit(config: dict, out_root: Path, panels: dict, unit: dict, *, occurrences: bool = True) -> "tuple[dict, list[dict]] | None":
    """A generated unit: its record and its attempts, each with the seed's index in the whole panel and the unit's identity. ``None`` if it is not generated."""
    name = unit["combination"]
    folder = out_root / name / unit["name"]
    if not (folder / GENERATION).exists():
        return None
    record = read_json(folder / GENERATION)
    c = config["combinations"][name]
    panel = panels[c["panel"]]
    if record["smoke"] or not record["manifest_matches"]:
        raise SystemExit(f"{name}/{unit['name']} was generated on another machine than the manifest's (a smoke run): it is not part of the study")
    if record["adapter"]["digest"] != config["models"][c["model"]]["adapter_digest"] or record["panel_sha256"] != panel["sha256"] or record["unit"] != unit or \
            record["chunk_sha256"] != panel_digest(chunk_seeds(config, panel["seeds"], unit["chunk"])) or record["decoding_seeds"] != seed_table(config, unit) or \
            record["generation_attempts"] != unit_attempts(config, unit, record["seeds"]):
        raise SystemExit(f"{name}/{unit['name']} was not generated with this configuration")
    if not occurrences:
        return record, []
    if sha256(folder / OCCURRENCES) != record["occurrences_sha256"]:
        raise SystemExit(f"the occurrences of {name}/{unit['name']} are not the ones its record describes")
    first = record["first_seed_index"]
    rows = []
    with (folder / OCCURRENCES).open(encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            o.pop("text", None)
            o["seed_index"] += first
            o["unit"], o["chunk"], o["family"], o["replication"], o["block"] = unit["name"], unit["chunk"], unit["family"], unit["replication"], unit["block"]
            o["parent"] = tuple(o["parent"])
            if o["parsed"]:
                o["sequence"] = tuple(o["sequence"])
            rows.append(o)
    return record, rows


def unit_candidates(folder: Path) -> set[tuple]:
    """The distinct parseable sequences of a generated unit."""
    out = set()
    with (folder / OCCURRENCES).open(encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            if o["parsed"]:
                out.add(tuple(o["sequence"]))
    return out


# ---------------------------------------------------------------- scoring


def score(config: dict, out_root: Path, tier: str) -> int:
    """Score every distinct parseable candidate of the tier's units, once, on the study's ledger."""
    from llome_es.oracle import TrackedOracle, load_f2

    out_root = out_root.resolve()
    if tier not in config["tiers"]:
        raise SystemExit(f"tiers are {sorted(config['tiers'])}")
    if (out_root / scoring_file(tier)).exists():
        raise SystemExit(f"{recorded(out_root / scoring_file(tier))} exists: the tier is scored; nothing is scored twice")
    verify(config)
    panels = load_panels(config["panels"]["folder"], config["panels"]["sha256"])
    digest = specification_digest(config)
    for other in config["tiers"]:
        if (out_root / scoring_file(other)).exists() and read_json(out_root / scoring_file(other))["specification_sha256"] != digest:
            raise SystemExit("the pool definitions or the acquisition simulation changed after a tier was scored")
    instance = load_f2()
    identity = {"kind": "search_scaling", "name": config["name"], "instance_id": instance.instance_id, "infeasible_reward": config["oracle"]["infeasible_reward"],
                "panels": config["panels"]["sha256"], "models": {n: m["adapter_digest"] for n, m in config["models"].items()}, "search": config["search"],
                "families": config["families"], "decoding": config["decoding"], "combinations": config["combinations"], "initial_dataset": None,
                "labels_enter_an_optimization_archive": False}
    candidates: dict[str, set[tuple]] = {}
    units_scored = {}
    for name in config["combinations"]:
        mine = [u for u in units_of(config, name) if u["tier"] == tier and u["prefix_check_of"] is None]
        if not mine:
            continue
        candidates[name] = set()
        for u in mine:
            if load_unit(config, out_root, panels, u, occurrences=False) is None:
                raise SystemExit(f"{name}/{u['name']} is not generated yet")
            if sha256(out_root / name / u["name"] / OCCURRENCES) != read_json(out_root / name / u["name"] / GENERATION)["occurrences_sha256"]:
                raise SystemExit(f"the occurrences of {name}/{u['name']} are not the ones its record describes")
            candidates[name] |= unit_candidates(out_root / name / u["name"])
        units_scored[name] = [u["name"] for u in mine]
    oracle = TrackedOracle(instance, infeasible_reward=config["oracle"]["infeasible_reward"], budget=config["oracle"]["budget"], ledger_path=out_root / LEDGER,
                           resume=(out_root / LEDGER).exists(), experiment_id=f"marge-diagnostic-{config['name']}", config=identity)
    before_all = {"oracle_calls_unique": oracle.oracle_calls_unique, **oracle.counters()}
    labels: dict[tuple, "float | None"] = {}
    per_combination = {}
    for name, found in candidates.items():
        sequences = sorted(found)
        before = oracle.oracle_calls_unique
        if sequences:
            result = oracle.score(np.array(sequences, dtype=np.int64), context={"phase": "search_scaling", "tier": tier, "combination": name})
            for s, ok, raw in zip(sequences, np.asarray(result.feasible, dtype=bool).tolist(), np.asarray(result.raw, dtype=np.float64).tolist()):
                labels[s] = raw if ok else None
        per_combination[name] = {"units": len(units_scored[name]), "distinct_candidates": len(sequences), "new_evaluations": oracle.oracle_calls_unique - before}
        print(f"{name}: {len(sequences):,} distinct candidates, {per_combination[name]['new_evaluations']:,} new evaluations", flush=True)
    with (out_root / labels_file(tier)).open("w", encoding="utf-8", newline="\n") as f:
        for s in sorted(labels):
            f.write(json.dumps({"sequence": list(s), "feasible": labels[s] is not None, "raw_score": labels[s]}, allow_nan=False) + "\n")
    write_json(out_root / scoring_file(tier), {
        "study": config["name"], "tier": tier, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git": code_state(), "device": "cpu", "model_loaded": False,
        "specification_sha256": digest, "specification": "the pool definitions and the acquisition simulation of the configuration, fixed before this scoring",
        "oracle": {"instance_id": instance.instance_id, "experiment_id": oracle.experiment_id, "config_fingerprint": oracle.config_fingerprint, "ledger": LEDGER,
                   "budget": config["oracle"]["budget"], "infeasible_reward": config["oracle"]["infeasible_reward"], **oracle.counters(), "before_this_tier": before_all,
                   "labels_enter_an_optimization_archive": False},
        "combinations": per_combination, "units": units_scored, "distinct_candidates_of_the_tier": len(labels), "labels_file": labels_file(tier),
        "labels_sha256": sha256(out_root / labels_file(tier))})
    print(f"{len(labels):,} distinct candidates of tier {tier} scored; wrote {recorded(out_root / scoring_file(tier))}")
    return 0


def load_labels(config: dict, out_root: Path) -> tuple[dict, dict]:
    """Every label of the tiers scored so far (sequence -> fitness, ``None``: infeasible) and the scoring records by tier."""
    labels, records = {}, {}
    for tier in config["tiers"]:
        if not (out_root / scoring_file(tier)).exists():
            continue
        record = read_json(out_root / scoring_file(tier))
        if sha256(out_root / labels_file(tier)) != record["labels_sha256"]:
            raise SystemExit(f"the labels of tier {tier} are not the ones its scoring recorded")
        if record["specification_sha256"] != specification_digest(config):
            raise SystemExit("the pool definitions or the acquisition simulation are not the ones fixed before scoring")
        with (out_root / labels_file(tier)).open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                labels[tuple(row["sequence"])] = row["raw_score"]
        records[tier] = record
    return labels, records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--tiers", nargs="+", help="generate: the tiers to generate")
    parser.add_argument("--tier", help="score: the tier to score")
    parser.add_argument("--smoke", action="store_true", help="generate: allow a machine that is not the manifest's; the units are marked and are never scored")
    parser.add_argument("--combinations", nargs="*", help="generate: only these combinations")
    parser.add_argument("--units", nargs="*", help="generate: only units of these names")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.stage == "check":
        print(json.dumps(verify(config), indent=1))
        return 0
    if args.out_dir is None:
        parser.error("--out-dir is required")
    if args.stage == "generate":
        if not args.tiers:
            parser.error("--tiers is required")
        return generate(config, args.out_dir, tiers=args.tiers, smoke=args.smoke, only=args.combinations, names=args.units)
    if not args.tier:
        parser.error("--tier is required")
    return score(config, args.out_dir, args.tier)


if __name__ == "__main__":
    raise SystemExit(main())
