#!/usr/bin/env python
"""ProductSVD, Phase 5: reward-signal calibration of three parameterizations at one fixed state (docs/ES_PRODUCT_SVD.md).

    python scripts/product_svd_reward_signal.py --config configs/diagnostics/product_svd_reward_signal_v1.json check [--checkpoint-root DIR]
    python scripts/product_svd_reward_signal.py --config CONFIG generate [--out-dir DIR] [--limit UNITS] [--smoke] [--checkpoint-root DIR]   # GPU; resumes by itself
    python scripts/product_svd_reward_signal.py --config CONFIG summary [--out-dir DIR] [--figures docs/figures/<name>] [--allow-missing] [--checkpoint-root DIR]   # CPU, no base model, no oracle call

Does the unchanged isotropic antithetic estimator of the ES runs see a reward
signal in each search space? One model and one anchor (the SFT adapter,
``z = 0``); a *condition* is a search space (the existing rank scaling,
additive ProductSVD, multiplicative ProductSVD) at a target relative change
``q`` of the pooled effective update, with the ``sigma`` that gives it
(``q`` in both ProductSVD modes, ``q sqrt(sum ||B A||^2 / sum tr G)`` for rank
scaling, computed from the checkpoint). Nothing is trained, no mean moves and
no update is applied.

Schedule. Every condition evaluates the same ``pairs`` antithetic pairs
``z = +/- sigma eps_i`` (``eps_i`` standard normal, never rescaled) on two
disjoint frozen blocks of GA-archive prompts under ``replicates`` decoding
replicates, ``responses`` responses per prompt.

Seeds and batches. ``eps_i`` comes from the seed of stream ``direction`` with
key ``(i)``: one coordinate vector for every condition, block and replicate.
A decoding seed comes from stream ``decoding`` with key ``(i, replicate,
block)``: it is shared by the two signs of the pair, by every condition and by
the unperturbed SFT reference, and by nothing else (pairwise common random
numbers, as in M4D-V3). The two streams are separate spawn keys of one master
seed, so a decoding seed is no function of a direction. One evaluation is one
call of ``evaluate_model`` on one block (its prompts in panel order, one batch
of ``batch_prompts`` prompts times ``responses``), with the decoding seed set
immediately before generation.

Rewards and accounting. Every evaluation goes through
``llome_es.es.evaluator.evaluate_model`` (generation, parsing, scoring,
rewards). Every condition has its own ``TrackedOracle`` with its own ledger,
cache and hard cap, behind a ``SeededOracle`` that answers the labels of the
GA archive without a query; the unperturbed reference has a ledger of its own.
A label found in one condition is not known to another. The labels are
diagnostic: they reach no optimizer and no archive.

A unit is (condition, pair): one file with both signs, both blocks and both
replicates; the stage resumes by itself. The summary stage reads the stored
units and writes the tables (analyses A to E of the instruction).
"""

from __future__ import annotations

import argparse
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
import product_svd_reward_math as rm  # noqa: E402
from es_v2_followup_common import code_state, derived_seed, read_json, recorded, set_numerics_environment, sha256, utc_now, vector_sha256, write_json  # noqa: E402
from product_svd_common import (ARM_TITLES, ARMS, CHECKPOINT_KEYS, adapter_only_model, analytic_change, build_arms, checkpoint_roots, dump, load_model, locate_checkpoint,  # noqa: E402
                                sigma_for, spectral_step, verify_adapter_config)

VERSION = 1
STAGES = ("check", "generate", "summary")
STREAMS = ("direction", "decoding")
SEED_RULE = "numpy.random.SeedSequence(master, spawn_key=(stream, *key)).generate_state(1)[0], stream the position in seed.streams"
CONFIG_KEYS = {"name", "kind", "version", "purpose", "approval", "instance_id", "checkpoint", "ga", "inputs", "seed", "conditions", "pairs", "replicates", "responses", "temperature",
               "generation", "rewards", "oracle", "logit_diagnostic", "bands", "comparisons", "analysis", "numerics", "manifest", "scheduled_generation_attempts", "out_dir"}
RUN, SUMMARY, REPORT, LEDGER, REFERENCE = "run.json", "summary.json", "report.md", "ledger.jsonl", "reference"
EVALUATOR_REWARDS = {"mean_positive_improvement": "mean_positive_improvement", "best_of_two_improvement": "best_of_k", "feasibility_rate": "feasible_rate",
                     "improvement_probability": "improving_candidates"}  # this script's objective -> the evaluator's per-prompt reward it must equal
ACCOUNTING = ("generation_attempts", "valid_parses", "feasible_sequences", "oracle_calls_total", "oracle_calls_unique", "cache_hits")


# ---------------------------------------------------------------- configuration, seeds, schedule


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, help="default: the configuration's out_dir")
    p.add_argument("--checkpoint-root", type=Path, action="append", default=[], help="another folder under which checkpoints/sft/<run>/<weights> is looked up (repeatable)")
    p.add_argument("--limit", type=int, help="generate: stop after this many new units in this session (the next session resumes)")
    p.add_argument("--smoke", action="store_true", help="generate: a functional check on another machine than the manifest's; outputs are marked and not interpreted")
    p.add_argument("--figures", type=Path, help="summary: also write the figures into this folder")
    p.add_argument("--allow-missing", action="store_true", help="summary: of a generation that is not finished (marked as partial)")
    return p.parse_args(argv)


def condition_id(condition: dict) -> str:
    return f"{condition['arm']}-q{condition['q']:g}"


def condition_title(condition: dict) -> str:
    return f"{ARM_TITLES[condition['arm']]}, q {condition['q']:g}"


def load_config(path: Path) -> dict:
    config = read_json(path)
    missing, extra = CONFIG_KEYS - set(config), set(config) - CONFIG_KEYS
    if missing or extra:
        raise SystemExit(f"{path}: missing keys {sorted(missing)}, unknown keys {sorted(extra)}")
    if config["version"] != VERSION or config["seed"]["streams"] != list(STREAMS) or config["seed"]["rule"] != SEED_RULE:
        raise SystemExit(f"{path}: version {VERSION} and the seed rule and streams of this script are required")
    ids = [condition_id(c) for c in config["conditions"]]
    if len(set(ids)) != len(ids) or any(c["arm"] not in ARMS or not 0 < c["q"] < 1 for c in config["conditions"]):
        raise SystemExit(f"a condition is one of the arms {ARMS} at a target q, each once")
    if set(config["checkpoint"]) != CHECKPOINT_KEYS | {"basis", "selected_in"}:
        raise SystemExit(f"checkpoint: keys {sorted(CHECKPOINT_KEYS | {'basis', 'selected_in'})} are required")
    g = config["generation"]
    if (g["top_p"], g["top_k"], g["precision"]) != (1.0, 0, "float32"):
        raise SystemExit("generation samples from the full distribution in float32, as every ES evaluation")
    if g["batch_prompts"] != config["inputs"]["prompts_per_block"]:
        raise SystemExit("one evaluation is one batch: batch_prompts is the number of prompts of a block")
    if config["responses"] != 2:
        raise SystemExit("the secondary objective is best-of-two: two responses per prompt")
    if config["rewards"]["primary"] != rm.PRIMARY or config["rewards"]["objectives"] != list(rm.OBJECTIVES):
        raise SystemExit(f"the primary objective is {rm.PRIMARY} and the objectives are {rm.OBJECTIVES}")
    scheduled = scheduled_attempts(config)
    if scheduled != config["scheduled_generation_attempts"]:
        raise SystemExit(f"the configuration schedules {scheduled} generation attempts, not what it states")
    if (config["oracle"]["budget_per_condition"], config["oracle"]["budget_reference"]) != (scheduled["perturbed_per_condition"], scheduled["reference"]):
        raise SystemExit("the cap of a ledger is its scheduled generation attempts: the most new evaluations it can make")
    known = set(ids)
    for comparison in config["comparisons"]:
        if comparison["kind"] not in ("weight_matched", "behaviour_matched") or not set(comparison["conditions"]) <= known or len(comparison["conditions"]) < 2:
            raise SystemExit(f"comparison {comparison.get('name')}: kind weight_matched or behaviour_matched, at least two conditions of this configuration")
    return config


def seed_of(config: dict, stream: str, *key: int) -> int:
    return derived_seed(config["seed"]["master"], STREAMS.index(stream), *key)


def n_blocks(config: dict) -> int:
    return len(config["inputs"]["blocks"])


def cells(config: dict) -> list[tuple[int, int]]:
    """The evaluations of one model, in the order they are run: (replicate, position of the block)."""
    return [(r, b) for r in range(config["replicates"]) for b in range(n_blocks(config))]


def scheduled_attempts(config: dict) -> dict[str, int]:
    per_model = n_blocks(config) * config["inputs"]["prompts_per_block"] * config["responses"] * config["replicates"]
    out = {"perturbed_per_condition": config["pairs"] * 2 * per_model, "reference": config["pairs"] * per_model}
    out["perturbed"] = len(config["conditions"]) * out["perturbed_per_condition"]
    out["total"] = out["perturbed"] + out["reference"]
    return out


def seed_schedule(config: dict) -> dict[tuple, int]:
    keys = [("direction", i) for i in range(config["pairs"])] + [("decoding", i, r, b) for i in range(config["pairs"]) for r, b in cells(config)]
    return {key: seed_of(config, *key) for key in keys}


def unit_names(config: dict) -> list[tuple[str, int]]:
    """Every unit in the order it is generated: pair by pair, the conditions of a pair together."""
    return [(condition_id(c), i) for i in range(config["pairs"]) for c in config["conditions"]]


def ledger_folder(out_root: Path, name: str) -> Path:
    return out_root / REFERENCE if name == REFERENCE else out_root / "conditions" / name


def unit_file(out_root: Path, name: str, pair: int) -> Path:
    return ledger_folder(out_root, name) / f"pair_{pair:02d}.json"


# ---------------------------------------------------------------- inputs


def load_inputs(config: dict) -> dict:
    path = ROOT / config["inputs"]["file"]
    if not path.exists() or sha256(path) != config["inputs"]["sha256"]:
        raise SystemExit(f"{config['inputs']['file']} is missing or is not the frozen panel this configuration pins")
    return read_json(path)


def blocks(config: dict, inputs: dict) -> list[list[dict]]:
    """The prompts of each block, in panel order: records for ``evaluate_model`` (``prompt_id`` is the position in the frozen panel)."""
    panel, n = inputs["panel"], config["inputs"]["prompts_per_block"]
    out = []
    for block in config["inputs"]["blocks"]:
        members = [j for j, b in enumerate(panel["block"]) if b == block][:n]
        if len(members) != n:
            raise SystemExit(f"block {block} of the frozen panel has fewer than {n} prompts")
        out.append([{"prompt_id": j, "sequence": [int(v) for v in panel["sequences"][j]], "fitness": float(panel["fitness"][j]),
                     "prompt": f"<inc> {json.dumps([int(v) for v in panel['sequences'][j]])}\n"} for j in members])
    if len({tuple(p["sequence"]) for block in out for p in block}) != len(out) * n:
        raise SystemExit("the blocks are not disjoint")
    return out


def stored_basis(config: dict):
    return cal.stored_basis(config)


def verify(config: dict, roots) -> dict:
    """Everything that can be checked without the base model: the checkpoint, the stored basis, the GA archive, the frozen panel, the seeds."""
    entry = config["checkpoint"]
    folder = locate_checkpoint(entry, roots)
    adapter = verify_adapter_config(entry, folder)
    basis = stored_basis(config)
    labels = cal.ga_labels(config)
    inputs = load_inputs(config)
    for block in blocks(config, inputs):
        for p in block:
            if labels.get(tuple(p["sequence"])) != p["fitness"]:
                raise SystemExit("a prompt of the panel is not a feasible sequence of the GA archive with its GA label")
    seeds = list(seed_schedule(config).values())
    if len(set(seeds)) != len(seeds):
        raise SystemExit("two seeds of the schedule coincide")
    from llome_es.oracle import load_f2

    if load_f2().instance_id != config["instance_id"]:
        raise SystemExit("the configuration names another benchmark instance")
    return {"inputs": inputs, "folder": folder, "basis": basis, "labels": labels, "adapter": adapter}


def exact_sigmas(config: dict, arms) -> dict[str, float]:
    """The ``sigma`` of every condition from the checkpoint's geometry, checked against the rounded value the configuration states."""
    out = {}
    for c in config["conditions"]:
        sigma = sigma_for(arms, c["arm"], c["q"])
        if abs(sigma - c["sigma_rounded"]) > 5e-5:
            raise SystemExit(f"{condition_id(c)}: the geometry gives sigma {sigma:.6f}, the configuration states {c['sigma_rounded']}")
        out[condition_id(c)] = sigma
    return out


# ---------------------------------------------------------------- oracles: one ledger per condition, one for the reference


class Guarded:
    """A seeded oracle; before every call the files the process has opened are checked against the experiment's inputs."""

    def __init__(self, seeded, guard: "Callable[[], None] | None") -> None:
        self.seeded, self._guard = seeded, guard
        self.oracle = seeded.oracle  # the instance: sequence validation and sizes only

    def counters(self) -> dict:
        return self.seeded.counters()

    def score(self, X, context=None):
        if self._guard is not None:
            self._guard()
        return self.seeded.score(X, context=context)


def oracle_identity(config: dict, name: str) -> dict:
    condition = next((c for c in config["conditions"] if condition_id(c) == name), None)
    return {"kind": "product_svd_reward_signal", "ledger": name, "name": config["name"], "instance_id": config["instance_id"], "infeasible_reward": config["oracle"]["infeasible_reward"],
            "checkpoint": config["checkpoint"]["sha256"], "basis": config["checkpoint"]["basis"]["sha256"], "inputs_sha256": config["inputs"]["sha256"],
            "parameterization": condition["arm"] if condition else "none: the unperturbed SFT adapter", "target_q": condition["q"] if condition else None,
            "algorithm": "none: a fixed-state diagnostic; isotropic Gaussian antithetic perturbations of the SFT adapter, no update is applied",
            "pairs": config["pairs"], "replicates": config["replicates"], "responses": config["responses"], "temperature": config["temperature"],
            "reward": config["rewards"]["primary"], "seed": config["seed"]["master"], "initial_dataset": f"labels of the GA archive {config['ga']['run']} (answered without a query)",
            "labels_enter_an_optimization_archive": False}


class OracleBank:
    """One tracked oracle per condition and one for the reference: own ledger, own cache, own cap; the GA labels in front of each."""

    def __init__(self, config: dict, out_root: Path, labels: dict, guard: "Callable[[], None] | None" = None) -> None:
        from llome_es.oracle import load_f2

        self.config, self.out_root, self.labels, self.guard = config, out_root, labels, guard
        self.instance = load_f2()
        self.open: dict[str, Any] = {}
        self.before: dict[str, dict] = {}

    def budget(self, name: str) -> int:
        return self.config["oracle"]["budget_reference" if name == REFERENCE else "budget_per_condition"]

    def get(self, name: str):
        if name not in self.open:
            from llome_es.es.archive import SeededOracle
            from llome_es.oracle import TrackedOracle

            folder = ledger_folder(self.out_root, name)
            folder.mkdir(parents=True, exist_ok=True)
            tracked = TrackedOracle(self.instance, infeasible_reward=self.config["oracle"]["infeasible_reward"], budget=self.budget(name), ledger_path=folder / LEDGER, resume=True,
                                    experiment_id=f"es-diagnostic-{self.out_root.name}-{name}", config=oracle_identity(self.config, name))
            self.before[name] = tracked.counters()
            self.open[name] = Guarded(SeededOracle(tracked, self.labels), self.guard)
        return self.open[name]

    def record(self) -> dict[str, dict]:
        """Per ledger opened in this session: its identity, cap and the tracked oracle's counters before and after (new evaluations and submissions that reached it)."""
        out = {}
        for name, oracle in self.open.items():
            tracked = oracle.seeded.tracked
            out[name] = {"experiment_id": tracked.experiment_id, "config_fingerprint": tracked.config_fingerprint, "budget": tracked.budget, "ledger_before": self.before[name],
                         "ledger_after": tracked.counters(), "answered_from_ga_labels_in_this_session": oracle.seeded.initial_hits}
        return out


# ---------------------------------------------------------------- one evaluation


def evaluate_cell(handle, prompts: Sequence[dict], config: dict, seed: int, oracle, context: dict, generate: "Callable | None", texts: str) -> dict[str, Any]:
    """One call of the ES evaluator on one block under one decoding seed, as the row a unit stores."""
    from llome_es.es.evaluator import DecodingConfig, evaluate_model

    g = config["generation"]
    decoding = DecodingConfig(num_candidates=config["responses"], temperature=config["temperature"], max_new_tokens=g["max_new_tokens"], batch_prompts=g["batch_prompts"],
                              top_p=g["top_p"], top_k=g["top_k"], precision=g["precision"])
    result = evaluate_model(handle.model, handle.tokenizer, prompts, decoding, seed, oracle, context, **({"generate": generate} if generate is not None else {}))
    row = result.to_row(texts)
    row.update(decoding_seed=seed, rewards={name: result.reward(name) for name in EVALUATOR_REWARDS.values()},
               accounting={**{name: int(result.accounting[name]) for name in ACCOUNTING}, "scoring_seconds": round(result.accounting["scoring_seconds"], 4)})
    return row


def add_accounting(total: dict, row: dict) -> None:
    for name in ACCOUNTING:
        total[name] = total.get(name, 0) + row["accounting"][name]
    total["generation_seconds"] = total.get("generation_seconds", 0.0) + row["seconds"]
    total["scoring_seconds"] = total.get("scoring_seconds", 0.0) + row["accounting"]["scoring_seconds"]


# ---------------------------------------------------------------- the generate stage


def run_generate(config: dict, inputs: dict, out_root: Path, handle, arms, bank: OracleBank, *, generate: "Callable | None" = None, limit: "int | None" = None, log=print) -> dict:
    """Generate and score every unit that is not there yet. Returns the session's record. ``generate`` replaces the generation call in tests."""
    import torch

    from llome_es.es.evaluator import evaluation_context
    from llome_es.es.optimizer import IsotropicGaussian
    from llome_es.es.product_svd import realized_change

    panel = blocks(config, inputs)
    d = arms.dimension
    sigmas = exact_sigmas(config, arms)
    session: dict[str, Any] = {"started": utc_now(), "units": 0, "reference_units": 0, "stopped_at_limit": False, "by_ledger": {}}
    for space in arms.spaces.values():
        if not space.is_restored():
            raise RuntimeError("a search space is not at the SFT anchor")

    # the unperturbed SFT reference under every decoding seed of the schedule, on its own ledger
    for i in range(config["pairs"]):
        path = unit_file(out_root, REFERENCE, i)
        if path.exists():
            continue
        oracle, rows = bank.get(REFERENCE), []
        started = time.perf_counter()
        for r, b in cells(config):
            context = evaluation_context("sft", ledger=REFERENCE, pair=i, block=config["inputs"]["blocks"][b], replicate=r)
            row = evaluate_cell(handle, panel[b], config, seed_of(config, "decoding", i, r, b), oracle, context, generate, "all")
            rows.append({"replicate": r, "block": b, **row})
            add_accounting(session["by_ledger"].setdefault(REFERENCE, {}), row)
        write_json(path, {"pair": i, "cells": rows, "record": {"seconds": round(time.perf_counter() - started, 3), "finished": utc_now(), "smoke": handle.machine["smoke"]}})
        session["reference_units"] += 1

    # the logit diagnostic: every prompt followed by the answer the SFT model wrote for it under the first pair's decoding seeds (replicate 0, first response)
    first = {row["block"]: row for row in read_json(unit_file(out_root, REFERENCE, 0))["cells"] if row["replicate"] == 0}
    texts = [p["prompt"] for block in panel for p in block]
    answers = [cal.answer_of(first[b]["text"][j * config["responses"]]) for b in range(len(panel)) for j in range(len(panel[b]))]
    diagnostic = cal.LogitDiagnostic(handle, texts, answers, config["logit_diagnostic"]["chunk_prompts"])
    diagnostic.reference()
    floor = diagnostic.measure()  # the SFT model against itself: exactly zero
    if max(floor["kl_mean_by_prompt"]) != 0.0 or min(floor["top1_agreement_by_prompt"]) != 1.0:
        raise RuntimeError("the logit diagnostic of the unperturbed model against itself is not zero")

    conditions = {condition_id(c): c for c in config["conditions"]}
    for name, i in unit_names(config):
        path = unit_file(out_root, name, i)
        if path.exists():
            continue
        if limit is not None and session["units"] >= limit:
            session["stopped_at_limit"] = True
            break
        started = time.perf_counter()
        condition = conditions[name]
        arm, q = condition["arm"], condition["q"]
        space, sigma, oracle = arms.spaces[arm], sigmas[name], bank.get(name)
        distribution = IsotropicGaussian(sigma)
        eps = distribution.direction(d, seed_of(config, "direction", i))
        signs = {}
        for sign in (1, -1):
            z = sign * distribution.offset(eps)
            rows = []
            with space.candidate(z):
                realized = realized_change(space.params, space.reference, arms.pairs, arms.multipliers)
                logit = diagnostic.measure()
                for r, b in cells(config):
                    context = evaluation_context("candidate", direction=i, sign=sign, ledger=name, arm=arm, target_q=q, block=config["inputs"]["blocks"][b], replicate=r)
                    row = evaluate_cell(handle, panel[b], config, seed_of(config, "decoding", i, r, b), oracle, context, generate, "unparsed")
                    rows.append({"replicate": r, "block": b, **row})
                    add_accounting(session["by_ledger"].setdefault(name, {}), row)
            if not space.is_restored():
                raise RuntimeError("the SFT adapter was not restored after a candidate")
            signs["plus" if sign == 1 else "minus"] = {
                "z_sha256": vector_sha256(z.numpy()), "realized": realized, "analytic": analytic_change(arms, arm, z.numpy()),
                "logit": {"kl_mean_by_prompt": logit["kl_mean_by_prompt"], "kl_max": max(logit["kl_max_by_prompt"]),
                          "top1_agreement": float(np.mean(logit["top1_agreement_by_prompt"])), "nll_change": float(np.mean(logit["nll_change_by_prompt"]))},
                "cells": rows}
        write_json(path, {"condition": name, "arm": arm, "target": q, "sigma": sigma, "pair": i, "direction_seed": seed_of(config, "direction", i),
                          "eps": [float(v) for v in eps.numpy()], "eps_sha256": vector_sha256(eps.numpy()), "signs": signs,
                          "record": {"seconds": round(time.perf_counter() - started, 3), "finished": utc_now(), "smoke": handle.machine["smoke"]}})
        session["units"] += 1
        plus = [row["rewards"][rm.PRIMARY] for row in signs["plus"]["cells"]]
        minus = [row["rewards"][rm.PRIMARY] for row in signs["minus"]["cells"]]
        log(f"{name} pair {i}: realized q {signs['plus']['realized']['global']:.4f}, reward difference {float(np.mean(plus) - np.mean(minus)):+.6f}, "
            f"ledger {oracle.counters()['oracle_calls_unique']} new evaluations")
    for space in arms.spaces.values():
        space.restore_anchor()
    for totals in session["by_ledger"].values():
        totals["generation_seconds"], totals["scoring_seconds"] = round(totals["generation_seconds"], 2), round(totals["scoring_seconds"], 2)
    session.update(finished=utc_now(), generation_attempts=sum(t["generation_attempts"] for t in session["by_ledger"].values()),
                   generation_seconds=round(sum(t["generation_seconds"] for t in session["by_ledger"].values()), 2),
                   scoring_seconds=round(sum(t["scoring_seconds"] for t in session["by_ledger"].values()), 2), logit_positions=diagnostic.positions, oracle=bank.record(),
                   peak_gpu_memory_mib=round(torch.cuda.max_memory_allocated(handle.device) / 2**20, 1) if handle.device.type == "cuda" else None)
    return session


def generate(config: dict, args, verified: dict) -> int:
    import torch

    from run_marge import InputAudit

    if not config["approval"]["approved"]:
        raise SystemExit(f"configuration {config['name']} is not approved")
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
    if (out_root / SUMMARY).exists() and all(unit_file(out_root, *u).exists() for u in unit_names(config)):
        raise SystemExit(f"{out_root} holds a finished result; it is not repeated into")
    audit = InputAudit().install()
    allowed = [ROOT / "data" / "ga_init" / config["ga"]["run"], ROOT / config["checkpoint"]["basis"]["file"], out_root, verified["folder"].parent]
    audit.allow(*[p for p in allowed if p.resolve().is_relative_to(ROOT)])
    started = time.perf_counter()
    handle = load_model(config["checkpoint"], checkpoint_roots(args.checkpoint_root), numerics=config["numerics"], manifest=config["manifest"], smoke=args.smoke)
    if handle.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(handle.device)
    arms = build_arms(handle.model, verified["basis"])
    bank = OracleBank(config, out_root, verified["labels"], audit.guard)
    session = run_generate(config, verified["inputs"], out_root, handle, arms, bank, limit=args.limit, log=lambda message: print(message, flush=True))
    integrity = {"sft_adapter_restored_bit_for_bit": all(space.is_restored() for space in arms.spaces.values()),
                 "base_weights_unchanged": handle.base_weights_digest() == handle.base_digest, "adapter_file_unchanged": handle.adapter_file_sha256() == config["checkpoint"]["sha256"]}
    own = (recorded(out_root),) if out_root.is_relative_to(ROOT) else ()
    session.update(wall_seconds=round(time.perf_counter() - started, 1), machine=handle.machine, code=code_state(), command=" ".join(sys.argv), integrity=integrity,
                   sigmas=exact_sigmas(config, arms), inputs_audit=audit.summary(own), packages={n: importlib.metadata.version(n) for n in ("torch", "transformers", "peft", "numpy")})
    state["sessions"].append(session)
    done = sum(unit_file(out_root, *u).exists() for u in unit_names(config))
    state["units_done"], state["units_scheduled"] = done, len(unit_names(config))
    write_json(state_path, state)
    audit.guard()
    new = sum(o["ledger_after"]["oracle_calls_unique"] - o["ledger_before"]["oracle_calls_unique"] for o in session["oracle"].values())
    print(f"{done} of {len(unit_names(config))} units done; this session: {session['units']} units, {session['generation_attempts']} generation attempts, "
          f"{session['generation_seconds']} s of generation, {new} new oracle evaluations on {len(session['oracle'])} ledgers; integrity {integrity}")
    return 0 if all(integrity.values()) else 1


# ---------------------------------------------------------------- the summary stage (CPU, no base model, no oracle call)


def response_gain(fitness: Sequence, prompt_fitness: Sequence[float], k: int) -> np.ndarray:
    return np.array([0.0 if f is None else max(0.0, f - prompt_fitness[j // k]) for j, f in enumerate(fitness)])


def mean_interval(values, resamples: int, seed: int) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    index = np.random.default_rng(seed).integers(0, len(values), size=(resamples, len(values)))
    low, high = np.quantile(values[index].mean(axis=1), [0.025, 0.975])
    return {"mean": float(values.mean()), "interval_95": [float(low), float(high)]}


def proposed_update_geometry(arms, arm: str, g: np.ndarray, bands) -> dict[str, float]:
    """Where the update proposed by a gradient estimate ``g`` (a step along ``g``) lies: shares of squared sizes, scale-free.

    ``coordinate <band>``: of the squared coordinate gradient (ProductSVD only:
    a coordinate is a singular component). ``displacement <band>`` and
    ``displacement outside the singular span``: of the squared effective-weight
    displacement, which weights a coordinate with ``w`` (the constant ``c`` in
    the additive mode, the singular value in the multiplicative mode); for
    rank scaling the displacement is projected on the singular directions.
    ``strength``: the share of the squared displacement along the per-layer
    adapter-strength directions (a layer's own update ``B A``, one direction
    per layer; a rescaling of the layer's adapter).
    """
    basis = arms.basis
    s, m = basis.singular_values(), basis.multipliers()
    slices = basis.slices()
    rank_index = np.concatenate([np.arange(sl.stop - sl.start) for sl in slices])
    out: dict[str, float] = {}
    if arm == "rank_scaling":
        inside = np.concatenate(spectral_step(arms, arm, g))
        energy = arms.geometry.span_energy(g)["total"]
        total = float(sum(mm * mm * t for mm, t in zip(arms.multipliers, energy)))
        inner = [float(g[sl] @ gram.sum(axis=1)) for sl, gram in zip(arms.geometry.slices(), arms.geometry.gram)]
        strength = sum(mm * mm * x * x / n for mm, x, n in zip(arms.multipliers, inner, arms.geometry.update_norms_squared))
        squares = (m * inside) ** 2
        out.update({f"displacement {band}": float(squares[(rank_index >= low - 1) & (rank_index < high)].sum()) / total for band, (low, high) in zip([f"{a}-{b}" for a, b in bands], bands)})
        out["displacement outside the singular span"] = max(0.0, 1.0 - float(squares.sum()) / total)
    else:
        step = arms.spaces[arm].weights.numpy() * g
        squares = (m * step) ** 2
        total = float(squares.sum())
        out.update({f"coordinate {band}": share for band, share in rm.band_shares(g**2, rank_index, bands).items()})
        out.update({f"displacement {band}": share for band, share in rm.band_shares(squares, rank_index, bands).items()})
        out["displacement outside the singular span"] = 0.0
        layer_m = [float(m[sl][0]) for sl in slices]
        strength = sum(mm * mm * float(step[sl] @ s[sl]) ** 2 / float(s[sl] @ s[sl]) for mm, sl in zip(layer_m, slices))
    out["strength"] = float(strength / total) if total > 0 else float("nan")
    return out


def load_units(config: dict, out_root: Path, allow_missing: bool) -> tuple[dict, list, list]:
    reference = [read_json(unit_file(out_root, REFERENCE, i)) if unit_file(out_root, REFERENCE, i).exists() else None for i in range(config["pairs"])]
    units, missing = {}, []
    for c in config["conditions"]:
        name = condition_id(c)
        units[name] = []
        for i in range(config["pairs"]):
            path = unit_file(out_root, name, i)
            if path.exists():
                units[name].append(read_json(path))
            else:
                missing.append([name, i])
    missing += [[REFERENCE, i] for i, r in enumerate(reference) if r is None]
    if missing and not allow_missing:
        raise SystemExit(f"{len(missing)} units are missing, the first {missing[0]}; the generate stage is not finished")
    return units, reference, missing


def cell_of(rows: Sequence[dict], r: int, b: int) -> dict:
    return next(row for row in rows if row["replicate"] == r and row["block"] == b)


def collect(config: dict, inputs: dict, out_root: Path, arms, labels: dict, *, allow_missing: bool = False) -> dict:
    """Every table of the calibration, from the stored units."""
    from llome_es.es.estimator_diagnostics import pair_classes
    from llome_es.es.optimizer import IsotropicGaussian

    panel, k, R, B = blocks(config, inputs), config["responses"], config["replicates"], n_blocks(config)
    n = config["inputs"]["prompts_per_block"]
    prompt_fitness = [[p["fitness"] for p in block] for block in panel]
    prompt_sequences = [[tuple(p["sequence"]) for p in block] for block in panel]
    archive = set(labels)
    a = config["analysis"]
    units, reference, missing = load_units(config, out_root, allow_missing)
    pairs_done = [i for i in range(config["pairs"]) if reference[i] is not None and all(any(u["pair"] == i for u in units[condition_id(c)]) for c in config["conditions"])]
    if len(pairs_done) < 3:
        raise SystemExit("fewer than three pairs are complete in every condition: nothing to summarize")
    P = len(pairs_done)
    sigmas = exact_sigmas(config, arms)

    def evaluation(row: dict, b: int) -> dict:
        novel = [s is not None and tuple(s) not in archive for s in row["parsed"]]
        values = rm.evaluation_values(row["fitness"], prompt_fitness[b], novel, k)
        for mine, theirs in EVALUATOR_REWARDS.items():  # the analysis reads the evaluator's rewards, it does not replace them
            if abs(values["J"][mine] - row["rewards"][theirs]) > 1e-12:
                raise SystemExit(f"{mine} recomputed from the stored fitness differs from the evaluator's {theirs}")
        return values

    def tally(rows_by_block: Sequence[tuple[dict, int]]) -> dict[str, Any]:
        """What a set of evaluations produced, over all its responses."""
        attempts = parsed = feasible = improving = 0
        distinct, distinct_new, improving_distinct, improving_new, best = set(), set(), set(), set(), None
        for row, b in rows_by_block:
            gain = response_gain(row["fitness"], prompt_fitness[b], k)
            for j, (s, f) in enumerate(zip(row["parsed"], row["fitness"])):
                attempts += 1
                if s is None:
                    continue
                parsed += 1
                key = tuple(s)
                distinct.add(key)
                if key not in archive:
                    distinct_new.add(key)
                if f is not None:
                    feasible += 1
                    best = f if best is None else max(best, f)
                    if gain[j] > 0:
                        improving += 1
                        improving_distinct.add(key)
                        if key not in archive:
                            improving_new.add(key)
        return {"generation_attempts": attempts, "parsed": parsed, "feasible": feasible, "improving_responses": improving, "distinct_parsed_sequences": len(distinct),
                "distinct_sequences_outside_the_ga_archive": len(distinct_new), "distinct_improving_sequences": len(improving_distinct),
                "distinct_novel_improving_sequences": len(improving_new), "best_fitness_generated": best}

    # ---- the unperturbed reference
    ref_J = {o: np.full((P, B, R), np.nan) for o in rm.OBJECTIVES}
    ref_rows = []
    for x, i in enumerate(pairs_done):
        for r, b in cells(config):
            row = cell_of(reference[i]["cells"], r, b)
            ref_rows.append((row, b))
            for o, v in evaluation(row, b)["J"].items():
                ref_J[o][x, b, r] = np.nan if v is None else v
    ref_other = []  # the SFT model against itself under another decoding seed (the next pair's), per evaluation
    for x in range(P - 1):
        for r, b in cells(config):
            one, two = cell_of(reference[pairs_done[x]]["cells"], r, b), cell_of(reference[pairs_done[x + 1]]["cells"], r, b)
            ref_other.append(np.mean([cal.same_output(p, q, s, t) for p, q, s, t in zip(one["parsed"], two["parsed"], one["text"], two["text"])]))
    reference_summary = {"pairs": P, "objectives": {o: mean_interval(np.nanmean(ref_J[o], axis=(1, 2)), a["bootstrap_resamples"], a["seed"]) for o in rm.OBJECTIVES},
                         "yield": tally(ref_rows), "agreement_with_itself_under_another_decoding_seed": float(np.mean(ref_other)) if ref_other else None,
                         "accounting": {name: sum(row["accounting"][name] for row, _ in ref_rows) for name in ACCOUNTING},
                         "generation_seconds": sum(row["seconds"] for row, _ in ref_rows), "scoring_seconds": sum(row["accounting"]["scoring_seconds"] for row, _ in ref_rows)}

    # ---- the conditions
    eps_of: dict[int, np.ndarray] = {}
    out_conditions, data = [], {}
    for c in config["conditions"]:
        name, arm, sigma = condition_id(c), c["arm"], sigmas[condition_id(c)]
        by_pair = {u["pair"]: u for u in units[name]}
        J = {o: np.full((P, 2, B, R), np.nan) for o in rm.OBJECTIVES}
        PP = {o: np.zeros((P, 2, B, R, n)) for o in rm.PROMPT_MEAN_OBJECTIVES}
        rows_all, models, classes = [], [], {key: 0 for key in ("pairs", "identical_output", "different_outputs_equal_positive_reward", "different_outputs_equal_fitness_zero_reward",
                                                              "different_outputs_both_zero_reward_otherwise", "nonzero_difference")}
        behaviourally_different = different_reward = 0
        plus_minus = []
        for x, i in enumerate(pairs_done):
            u = by_pair[i]
            if abs(u["sigma"] - sigma) > 1e-12:
                raise SystemExit(f"{name} pair {i} was generated with another sigma than the geometry gives")
            eps = np.asarray(u["eps"], dtype=np.float64)
            if i in eps_of and not np.array_equal(eps_of[i], eps):
                raise SystemExit(f"pair {i}: the conditions did not use one direction vector")
            eps_of.setdefault(i, eps)
            agree_pm = []
            for s_index, sign in enumerate(("plus", "minus")):
                side = u["signs"][sign]
                agree, parsed, copies, feasible = [], 0, 0, 0
                for r, b in cells(config):
                    row, ref = cell_of(side["cells"], r, b), cell_of(reference[i]["cells"], r, b)
                    if row["decoding_seed"] != ref["decoding_seed"] or row["decoding_seed"] != seed_of(config, "decoding", i, r, b):
                        raise SystemExit(f"{name} pair {i}: an evaluation did not use the scheduled decoding seed")
                    values = evaluation(row, b)
                    rows_all.append((row, b))
                    for o, v in values["J"].items():
                        J[o][x, s_index, b, r] = np.nan if v is None else v
                    for o, v in values["by_prompt"].items():
                        PP[o][x, s_index, b, r] = v
                    agree += [cal.same_output(p, q, t or "", t2) for p, q, t, t2 in zip(row["parsed"], ref["parsed"], row["text"], ref["text"])]
                    parsed += sum(p is not None for p in row["parsed"])
                    copies += sum(p is not None and tuple(p) == prompt_sequences[b][j // k] for j, p in enumerate(row["parsed"]))
                    feasible += sum(f is not None for f in row["fitness"])
                responses = len(agree)
                models.append({"pair": i, "sign": sign, "realized_q": side["realized"]["global"], "analytic_q": side["analytic"]["global"],
                               "kl_mean": float(np.mean(side["logit"]["kl_mean_by_prompt"])), "top1_agreement": side["logit"]["top1_agreement"],
                               "agreement_with_sft": sum(agree) / responses, "parse_rate": parsed / responses, "copy_rate": copies / responses, "feasibility_rate": feasible / responses})
            for r, b in cells(config):
                plus, minus = cell_of(u["signs"]["plus"]["cells"], r, b), cell_of(u["signs"]["minus"]["cells"], r, b)
                same = [cal.same_output(p, q, t or "", t2 or "") for p, q, t, t2 in zip(plus["parsed"], minus["parsed"], plus["text"], minus["text"])]
                gp, gm = response_gain(plus["fitness"], prompt_fitness[b], k), response_gain(minus["fitness"], prompt_fitness[b], k)
                if any(sm and x1 != x2 for sm, x1, x2 in zip(same, gp, gm)):
                    raise SystemExit("two identical responses have different rewards")
                agree_pm += same
                behaviourally_different += sum(not sm for sm in same)
                different_reward += int((gp != gm).sum())
                identity = lambda parsed: [None if p is None else " ".join(str(v) for v in p) for p in parsed]  # noqa: E731  (one scalar per response: tuples would become an array's rows)
                counted = pair_classes(identity(plus["parsed"]), identity(minus["parsed"]), plus["fitness"], minus["fitness"], gp, gm)
                for key in classes:
                    classes[key] += counted[key]
            plus_minus.append(sum(agree_pm) / len(agree_pm))

        eps = np.stack([eps_of[i] for i in pairs_done])
        gram = eps @ eps.T
        distribution = IsotropicGaussian(sigma)
        D = {o: rm.differences(J[o]) for o in rm.OBJECTIVES}
        pp = {o: PP[o][:, 0] - PP[o][:, 1] for o in rm.PROMPT_MEAN_OBJECTIVES}
        for o in rm.PROMPT_MEAN_OBJECTIVES:
            if not np.allclose(pp[o].mean(axis=3), D[o], atol=1e-12):
                raise SystemExit(f"{o}: the per-prompt differences do not average to the model's difference")
        data[name] = {"D": D, "J": J, "eps": eps, "sigma": sigma}
        boot = {"resamples": a["bootstrap_resamples"], "permutations": a["permutations"], "seed": a["seed"]}

        objectives = {}
        for o in rm.OBJECTIVES:
            d = D[o]
            by_replicate, by_block, combined = d.mean(axis=1), d.mean(axis=2), d.mean(axis=(1, 2))
            entry: dict[str, Any] = {
                "note": rm.OBJECTIVE_NOTES[o],
                "population": mean_interval(np.nanmean(J[o], axis=(1, 2, 3)), a["bootstrap_resamples"], a["seed"]),
                "population_minus_reference": mean_interval(np.nanmean(J[o], axis=(1, 2, 3)) - np.nanmean(ref_J[o], axis=(1, 2)), a["bootstrap_resamples"], a["seed"]),
                "differences_combined": rm.distribution(combined), "differences_of_single_evaluations": rm.distribution(d),
                "across_replicates": rm.repeat_variance(by_replicate[:, 0], by_replicate[:, 1], gram, **boot) if R == 2 else None,
                "across_replicates_by_block": [rm.repeat_variance(d[:, b, 0], d[:, b, 1], gram, **boot) for b in range(B)] if R == 2 else None,
                "across_blocks": rm.repeat_variance(by_block[:, 0], by_block[:, 1], gram, **boot) if B == 2 else None,
            }
            if np.isfinite(d).all():
                entry["cells"] = rm.cell_agreement(d, eps, permutations=a["permutations"], resamples=a["bootstrap_resamples"], seed=a["seed"])
                estimates = {f"block {b} replicate {r}": distribution.gradient(eps, d[:, b, r]).numpy() for b in range(B) for r in range(R)}
                estimates["combined"] = distribution.gradient(eps, combined).numpy()
                entry["gradient_norms"] = {key: float(np.linalg.norm(g)) for key, g in estimates.items()}
                entry["zero_gradients"] = [key for key, g in estimates.items() if not g.any()]
            if o in rm.PROMPT_MEAN_OBJECTIVES:
                mean_pp = pp[o].mean(axis=2)  # (directions, blocks, prompts): averaged over the decoding replicates
                both = mean_pp.reshape(P, B * n)
                entry["prompts"] = {"by_block": [rm.concentration(mean_pp[:, b]) for b in range(B)], "both_blocks": rm.concentration(both),
                                    "gradient_contributions": rm.gradient_contributions(both, eps, sigma)}
                entry["without_the_most_influential_prompts"] = []
                for drop in a["leave_out"]:
                    if drop >= n:
                        continue
                    kept = rm.leave_out(pp[o], drop)
                    row = {"dropped_per_block": drop}
                    for key, (first, second) in {"across_replicates": (kept.mean(axis=1)[:, 0], kept.mean(axis=1)[:, 1]), "across_blocks": (kept.mean(axis=2)[:, 0], kept.mean(axis=2)[:, 1])}.items():
                        full = rm.repeat_variance(first, second, gram, **boot)
                        row[key] = {field: full[field] for field in ("signal_variance", "noise_variance", "signal_to_noise", "correlation", "gradient_cosine", "gradient_cosine_null")}
                    entry["without_the_most_influential_prompts"].append(row)
            objectives[o] = entry

        # where the update proposed by the primary objective's combined estimate lies
        combined = D[rm.PRIMARY].mean(axis=(1, 2))
        g = distribution.gradient(eps, combined).numpy()
        stat = lambda v, arm=arm: proposed_update_geometry(arms, arm, v, config["bands"])  # noqa: E731
        geometry = {"defined": bool(g.any()), "gradient_norm": float(np.linalg.norm(g)), "gradient_rms": float(np.sqrt(np.mean(g**2)))}
        if g.any():
            geometry.update(measured=stat(g), permuted_differences=rm.permutation_null(stat, combined, eps, sigma, a["permutations"], a["seed"]))

        realized = np.array([m["realized_q"] for m in models])
        behaviour = {key: float(np.mean([m[key] for m in models])) for key in ("kl_mean", "top1_agreement", "agreement_with_sft", "parse_rate", "copy_rate", "feasibility_rate")}
        behaviour.update(plus_minus_agreement=float(np.mean(plus_minus)), realized_q_rms=float(np.sqrt(np.mean(realized**2))),
                         largest_relative_deviation_of_realized_from_analytic=float(max(abs(m["realized_q"] - m["analytic_q"]) / m["analytic_q"] for m in models)),
                         kl_mean_range_over_models=[float(min(m["kl_mean"] for m in models)), float(max(m["kl_mean"] for m in models))])
        response_pairs = {"response_pairs": classes["pairs"], "behaviourally_different": behaviourally_different, "different_rewards": different_reward,
                          "share_with_different_rewards": different_reward / classes["pairs"], "share_behaviourally_different": behaviourally_different / classes["pairs"],
                          "share_of_the_behaviourally_different_with_different_rewards": different_reward / behaviourally_different if behaviourally_different else None,
                          "classes": classes, "note": "behaviourally different: the two signs' responses do not parse to the same sequence (two unparsed responses with the same answer text count "
                                                      "as the same); in `classes` two unparsed responses count as different outputs"}
        accounting = {name_: sum(row["accounting"][name_] for row, _ in rows_all) for name_ in ACCOUNTING}
        produced = tally(rows_all)
        unique = accounting["oracle_calls_unique"]
        produced.update({"per_generation_attempt": {key: produced[key] / produced["generation_attempts"] for key in ("improving_responses", "distinct_improving_sequences", "distinct_novel_improving_sequences")},
                         "per_unique_oracle_evaluation": {key: (produced[key] / unique if unique else None) for key in ("improving_responses", "distinct_improving_sequences", "distinct_novel_improving_sequences")},
                         "summed_improvement_per_unique_oracle_evaluation": (float(sum(response_gain(row["fitness"], prompt_fitness[b], k).sum() for row, b in rows_all)) / unique) if unique else None})
        out_conditions.append({"condition": name, "arm": arm, "target": c["q"], "sigma": sigma, "pairs": P, "models": len(models), "behaviour": behaviour, "response_pairs": response_pairs,
                               "objectives": objectives, "proposed_update": geometry, "yield": produced, "accounting": accounting,
                               "generation_seconds": sum(row["seconds"] for row, _ in rows_all), "scoring_seconds": sum(row["accounting"]["scoring_seconds"] for row, _ in rows_all),
                               "new_evaluations_equal_the_distinct_sequences_outside_the_ga_archive": unique == produced["distinct_sequences_outside_the_ga_archive"],
                               "by_model": [{key: m[key] for key in ("pair", "sign", "realized_q", "kl_mean", "agreement_with_sft")} for m in models],
                               "differences": {"by_pair_block_replicate": D[rm.PRIMARY].tolist(), "pairs": pairs_done}})

    # ---- comparisons of conditions on the shared directions and decoding seeds
    comparisons = []
    for comparison in config["comparisons"]:
        rows = []
        members = comparison["conditions"]
        for x, first in enumerate(members):
            for second in members[x + 1:]:
                row: dict[str, Any] = {"first": first, "second": second}
                for o in (rm.PRIMARY, "best_of_two_improvement", "feasibility_rate"):
                    d1, d2 = data[first]["D"][o], data[second]["D"][o]
                    rep = lambda d: (d.mean(axis=1)[:, 0], d.mean(axis=1)[:, 1])  # noqa: E731
                    blk = lambda d: (d.mean(axis=2)[:, 0], d.mean(axis=2)[:, 1])  # noqa: E731
                    kw = {"resamples": a["bootstrap_resamples"], "seed": a["seed"]}
                    row[o] = {"signal_variance_across_replicates": rm.paired_difference(rm.signal_variance, rep(d1), rep(d2), **kw),
                              "noise_variance_across_replicates": rm.paired_difference(rm.noise_variance, rep(d1), rep(d2), **kw),
                              "signal_variance_across_blocks": rm.paired_difference(rm.signal_variance, blk(d1), blk(d2), **kw),
                              "population_mean": mean_interval(np.nanmean(data[first]["J"][o], axis=(1, 2, 3)) - np.nanmean(data[second]["J"][o], axis=(1, 2, 3)), a["bootstrap_resamples"], a["seed"])}
                rows.append(row)
        comparisons.append({"name": comparison["name"], "kind": comparison["kind"], "conditions": members, "pairs_of_conditions": rows})
    return {"reference": reference_summary, "conditions": out_conditions, "comparisons": comparisons, "missing_units": missing, "pairs_summarized": pairs_done}


# ---------------------------------------------------------------- the report


def pct(x: "float | None", digits: int = 1) -> str:
    return "n/a" if x is None else f"{100 * x:.{digits}f}%"


def num(x: "float | None", spec: str = ".3f") -> str:
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else format(x, spec)


def rng(pair: "Sequence[float] | None", spec: str = ".3f") -> str:
    return "n/a" if pair is None else f"{format(pair[0], spec)} to {format(pair[1], spec)}"


def corr(c: "dict | None") -> str:
    return "n/a (a measurement is constant)" if c is None else f"{c['value']:+.3f} ({c['low']:+.3f} to {c['high']:+.3f})"


def cos(value: "float | None", null: "dict | None") -> str:
    if value is None:
        return "n/a (a zero estimate)"
    return f"{value:+.3f}" + (f" (null {null['low']:+.3f} to {null['high']:+.3f}, p {null['p_value']:.3f})" if null else "")


def snr(v: dict) -> str:
    if not v or not v.get("defined"):
        return "undefined"
    if v["signal_to_noise"] is None:
        return "undefined (zero noise variance)"
    interval = v["interval_95"]["signal_to_noise"]
    return f"{v['signal_to_noise']:+.3f} ({rng(interval, '+.3f')})" + ("" if v["signal_variance_is_positive"] else " †")


def report(summary: dict) -> str:
    s, ref, conditions = summary["setup"], summary["reference"], summary["conditions"]
    title = {c["condition"]: f"{ARM_TITLES[c['arm']]}, q {c['target']:g}" for c in conditions}
    acc = summary["accounting"]
    P = len(summary["pairs_summarized"])
    lines = [
        "# ProductSVD, Phase 5: reward-signal calibration", "",
        f"Configuration `{summary['config']['file']}` (SHA-256 `{summary['config']['sha256'][:16]}`), written by `scripts/product_svd_reward_signal.py summary`."
        + (" **A functional check: its numbers are not interpreted.**" if summary["smoke"] or summary["kind"] != "diagnostic" else "")
        + (f" **Partial: {len(summary['missing_units'])} units are missing.**" if summary["missing_units"] else ""), "",
        f"Checkpoint `{s['checkpoint']}` at the SFT anchor (`z = 0`). {len(conditions)} conditions, each {P} antithetic pairs x 2 signs x {s['blocks']} blocks of {s['prompts_per_block']} GA-archive prompts x "
        f"{s['replicates']} decoding replicates x {s['responses']} responses at temperature {s['temperature']:g}. One coordinate vector per pair in every condition; a decoding seed per (pair, replicate, block),",
        "shared by the two signs, the conditions and the unperturbed SFT reference. Rewards through `evaluate_model`; one oracle ledger per condition and one for the reference. No update is applied.", "",
        "One checkpoint, one prompt panel, one direction panel, one set of decoding seeds: a calibration of the signal, not a comparison of optimizers. Intervals are 95% and resample the directions;",
        "they are conditional on the prompts and say nothing about other prompt panels.", "",
        "## 1. Accounting", "",
        "| Ledger | Generation attempts | Parsed | Feasible | Submissions (parsed responses) | New oracle evaluations | Cache hits | of the cap | Generation s | Scoring s |", "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, row in acc["by_ledger"].items():
        lines.append(f"| {title.get(name, 'Unperturbed SFT reference')} | {row['generation_attempts']:,} | {pct(row['valid_parses'] / row['generation_attempts'])} | {pct(row['feasible_sequences'] / row['generation_attempts'])} | "
                     f"{row['oracle_calls_total']:,} | {row['oracle_calls_unique']:,} | {row['cache_hits']:,} | {pct(row['oracle_calls_unique'] / row['budget'])} of {row['budget']:,} | "
                     f"{row['generation_seconds']:.0f} | {row['scoring_seconds']:.0f} |")
    lines += ["", f"Totals: {acc['generation_attempts']:,} generation attempts ({acc['perturbed_attempts']:,} perturbed, {acc['reference_attempts']:,} reference), {acc['oracle_calls_unique']:,} new oracle evaluations, "
              f"{acc['oracle_calls_total']:,} submissions, {acc['cache_hits']:,} cache hits (answers from the GA labels and from the ledger's own earlier evaluations). {acc['sessions']} session(s): generation "
              f"{acc['generation_seconds']:.0f} s, wall {acc['wall_seconds']:.0f} s on {acc['device']}, peak GPU memory {acc['peak_gpu_memory_mib'] if acc['peak_gpu_memory_mib'] is not None else 'n/a'} MiB.",
              f"A ledger's new evaluations equal the distinct parsed sequences outside the GA archive its condition generated: {acc['new_evaluations_equal_distinct_new_sequences']}. "
              f"Integrity (adapter restored bit for bit, base weights and adapter file unchanged): {all(acc['integrity'].values())}.", "",
              "## 2. Behaviour and population reward", "",
              "Behaviour is recomputed on this panel. \"Same as SFT\": the response is the SFT reference's under the same decoding seed. \"Plus = minus\": the two signs of a pair give the same response.",
              "KL: teacher-forced `KL(SFT || perturbed)` per answer position, mean over prompts and models. Population reward: mean positive improvement, mean over the perturbed models; its difference",
              "from the SFT reference under the same seeds.", "",
              "| Condition | sigma | Realized q (RMS) | Mean KL | Same as SFT | Plus = minus | Parse rate | Feasible | Copies | Population reward | minus SFT (95%) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in conditions:
        b, o = c["behaviour"], c["objectives"][rm.PRIMARY]
        lines.append(f"| {title[c['condition']]} | {c['sigma']:.4f} | {b['realized_q_rms']:.4f} | {b['kl_mean']:.5f} | {pct(b['agreement_with_sft'])} | {pct(b['plus_minus_agreement'])} | {pct(b['parse_rate'])} | "
                     f"{pct(b['feasibility_rate'])} | {pct(b['copy_rate'])} | {o['population']['mean']:.6f} | {o['population_minus_reference']['mean']:+.6f} ({rng(o['population_minus_reference']['interval_95'], '+.6f')}) |")
    r0 = ref["objectives"][rm.PRIMARY]
    lines += ["", f"Unperturbed SFT reference: mean positive improvement {r0['mean']:.6f} ({rng(r0['interval_95'], '.6f')}); feasibility {pct(ref['objectives']['feasibility_rate']['mean'])}; improvement probability "
              f"{pct(ref['objectives']['improvement_probability']['mean'], 2)}; under another decoding seed it agrees with itself in {pct(ref['agreement_with_itself_under_another_decoding_seed'])} of the responses.", "",
              "## 3. A. Directional reward signal (primary objective: mean positive improvement)", "",
              "`D_i` is the antithetic reward difference of direction `i`. \"RMS\" and \"nonzero\" are of the differences averaged over the blocks and replicates. Response pairs: the two signs' responses to one prompt",
              "under one decoding seed. The repeat-variance decomposition compares the two decoding replicates (blocks averaged): signal variance `mean(D_i0 D_i1)`, noise variance `mean((D_i0 - D_i1)^2) / 2`,",
              "SNR their ratio (of one replicate). A signal variance is an unbiased estimate and may be negative; † marks an SNR whose signal variance is not positive (no reproducible part detected).", "",
              "| Condition | RMS of D | Nonzero directions | Response pairs with different rewards | of the behaviourally different | Replicate correlation (95%) | Signal variance (95%) | Noise variance | SNR (95%) | Signs: same / opposite / a zero |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for c in conditions:
        o, rp = c["objectives"][rm.PRIMARY], c["response_pairs"]
        v, dist = o["across_replicates"], o["differences_combined"]
        sg = v["signs"]
        lines.append(f"| {title[c['condition']]} | {dist['rms_difference']:.2e} | {dist['nonzero']} of {dist['directions']} | {pct(rp['share_with_different_rewards'], 2)} | "
                     f"{pct(rp['share_of_the_behaviourally_different_with_different_rewards'])} of {pct(rp['share_behaviourally_different'])} | {corr(v['correlation'])} | "
                     f"{v['signal_variance']:.2e} ({rng(v['interval_95']['signal_variance'], '.2e')}) | {v['noise_variance']:.2e} | {snr(v)} | "
                     f"{sg['same_sign']} / {sg['opposite_sign']} / {sg['directions'] - sg['both_nonzero']} |")
    lines += ["", "### Secondary objectives and controls", "",
              "Replicate correlation of the antithetic differences (`r`; n/a when a replicate's differences are constant) and SNR (as above), per objective. Mean feasible-output fitness divides by the feasible responses of an evaluation, every other objective by all scheduled responses.", "",
              "| Condition | " + " | ".join(o.replace("_", " ") for o in rm.OBJECTIVES[1:]) + " |", "|---|" + "---|" * (len(rm.OBJECTIVES) - 1)]
    for c in conditions:
        parts = []
        for o in rm.OBJECTIVES[1:]:
            v = c["objectives"][o]["across_replicates"]
            if not v or not v.get("defined"):
                parts.append("undefined")
            elif v["signal_to_noise"] is None:
                parts.append(f"r {num(v['correlation']['value'] if v['correlation'] else None, '+.2f')}, SNR undefined (zero noise variance)")
            else:
                parts.append(f"r {num(v['correlation']['value'] if v['correlation'] else None, '+.2f')}, SNR {num(v['signal_to_noise'], '+.2f')}" + ("" if v["signal_variance_is_positive"] else " †"))
        lines.append(f"| {title[c['condition']]} | " + " | ".join(parts) + " |")
    lines += ["", "## 4. B. Prompt generalization (primary objective)", "",
              "Gradient estimates from the four (block, replicate) cells on the shared directions; cosines between them, with the range of the cosine when one cell's differences are permuted over the directions.",
              "Another block never shares a decoding seed. **All of this is conditional on the sampled direction panel: it is not agreement between independently estimated full-dimensional gradients.**", "",
              "| Condition | Cosine: same block, other replicate (2 pairs) | Cosine: other block (4 pairs) | Blocks, replicates averaged: correlation of D (95%) | cosine | Estimate norms: cells / combined |", "|---|---|---|---|---|---|"]
    for c in conditions:
        o = c["objectives"][rm.PRIMARY]
        rows = o["cells"]["pairs"]
        same = ", ".join(num(r["gradient_cosine"], "+.3f") for r in rows if r["kind"] == "same_block_other_replicate")
        other = ", ".join(num(r["gradient_cosine"], "+.3f") for r in rows if r["kind"] != "same_block_other_replicate")
        ab, norms = o["across_blocks"], o["gradient_norms"]
        lines.append(f"| {title[c['condition']]} | {same} | {other} | {corr(ab['correlation'])} | {cos(ab['gradient_cosine'], ab['gradient_cosine_null'])} | "
                     f"{rng([min(v for key, v in norms.items() if key != 'combined'), max(v for key, v in norms.items() if key != 'combined')], '.2e')} / {norms['combined']:.2e} |")
    lines += ["", "### Concentration across prompts", "",
              "A prompt's amount is the sum over the directions of its absolute reward difference (replicates averaged). \"Effective\" is the participation ratio of the amounts. \"Share of the squared estimate\":",
              "the largest shares `g_j . g / |g|^2` of single prompts in the combined estimate; the shares of all prompts sum to 100% and can be negative, so the largest can exceed 100%.", "",
              "| Condition | Informative prompts: block 0 / block 1 (of " + str(s["prompts_per_block"]) + ") | Effective prompts: block 0 / block 1 / both | Top 5 share of the amounts (both) | Share of the squared estimate: top 1 / top 5 | Smallest cosine without one prompt |",
              "|---|---|---|---|---|---|"]
    for c in conditions:
        pr = c["objectives"][rm.PRIMARY]["prompts"]
        b0, b1, both, gc = pr["by_block"][0], pr["by_block"][-1], pr["both_blocks"], pr["gradient_contributions"]
        lines.append(f"| {title[c['condition']]} | {b0['informative_prompts']} / {b1['informative_prompts']} | {num(b0['effective_prompts'], '.1f')} / {num(b1['effective_prompts'], '.1f')} / {num(both['effective_prompts'], '.1f')} | "
                     f"{pct(both['top5_share'])} | " + (f"{pct(gc['top1_share'])} / {pct(gc['top5_share'])} | {num(gc['smallest_cosine_with_the_estimate_without_one_prompt'], '.3f')} |" if gc["defined"] else "n/a | n/a |"))
    drops = [row["dropped_per_block"] for row in conditions[0]["objectives"][rm.PRIMARY]["without_the_most_influential_prompts"]] if conditions else []
    lines += ["", "### Without the most influential prompts", "",
              "The agreement measures recomputed after the most influential prompts of every block are dropped (ranked by the amount above). Each cell: correlation of the differences across the decoding replicates /",
              "across the prompt blocks.", "",
              "| Condition | " + " | ".join(f"{d} dropped per block" for d in drops) + " |", "|---|" + "---|" * len(drops)]
    for c in conditions:
        rows = c["objectives"][rm.PRIMARY]["without_the_most_influential_prompts"]
        val = lambda v: num(v["correlation"]["value"] if v["correlation"] else None, "+.3f")  # noqa: E731
        lines.append(f"| {title[c['condition']]} | " + " | ".join(f"{val(row['across_replicates'])} / {val(row['across_blocks'])}" for row in rows) + " |")

    def comparison_table(kind: str, heading: str, intro: Sequence[str]) -> None:
        chosen = [x for x in summary["comparisons"] if x["kind"] == kind]
        if not chosen:
            return
        lines.extend(["", heading, "", *intro, ""])
        by = {c["condition"]: c for c in conditions}
        for x in chosen:
            lines.extend([f"### {x['name']}", "",
                          "| Condition | Mean KL | Same as SFT | Plus = minus | Signal variance across replicates (95%) | Replicate correlation | Signal variance across blocks | Block correlation | Improving responses | Distinct improving / novel | "
                          "Improving responses per new oracle evaluation | Summed improvement per new evaluation |", "|---|---|---|---|---|---|---|---|---|---|---|---|"])
            for name in x["conditions"]:
                c = by[name]
                o, y, b = c["objectives"][rm.PRIMARY], c["yield"], c["behaviour"]
                ar, ab = o["across_replicates"], o["across_blocks"]
                lines.append(f"| {title[name]} | {b['kl_mean']:.5f} | {pct(b['agreement_with_sft'])} | {pct(b['plus_minus_agreement'])} | {ar['signal_variance']:.2e} ({rng(ar['interval_95']['signal_variance'], '.2e')}) | "
                             f"{num(ar['correlation']['value'] if ar['correlation'] else None, '+.3f')} | {ab['signal_variance']:.2e} ({rng(ab['interval_95']['signal_variance'], '.2e')}) | "
                             f"{num(ab['correlation']['value'] if ab['correlation'] else None, '+.3f')} | {y['improving_responses']:,} ({pct(y['improving_responses'] / y['generation_attempts'], 2)}) | "
                             f"{y['distinct_improving_sequences']:,} / {y['distinct_novel_improving_sequences']:,} | {num(y['per_unique_oracle_evaluation']['improving_responses'], '.4f')} | "
                             f"{num(y['summed_improvement_per_unique_oracle_evaluation'], '.2e')} |")
            lines.extend(["", "Differences between two conditions, first minus second, with intervals from resampling the shared directions jointly (primary objective):", "",
                          "| First | Second | Signal variance across replicates | Noise variance across replicates | Signal variance across blocks | Population reward |", "|---|---|---|---|---|---|"])
            for row in x["pairs_of_conditions"]:
                v = row[rm.PRIMARY]
                cell = lambda d: f"{d['difference']:+.2e} ({rng(d['interval_95'], '+.2e')})"  # noqa: E731
                lines.append(f"| {title[row['first']]} | {title[row['second']]} | {cell(v['signal_variance_across_replicates'])} | {cell(v['noise_variance_across_replicates'])} | "
                             f"{cell(v['signal_variance_across_blocks'])} | {v['population_mean']['mean']:+.2e} ({rng(v['population_mean']['interval_95'], '+.2e')}) |")
            lines.append("")

    comparison_table("weight_matched", "## 5. C. Weight-matched comparisons",
                     ["The three search spaces at one relative change `q` of the effective update. A larger behavioural response (KL, changed responses) is not by itself a larger reproducible reward signal:",
                      "the signal variance is the part of the differences that repeats under another decoding seed, or on the other prompt block."])
    comparison_table("behaviour_matched", "## 6. D. Behaviour-matched comparison",
                     ["Conditions whose induced policy change is of similar size on this panel (the behaviour columns are measured here, not taken from Phase 4), to separate the usefulness of the search directions",
                      "from the magnitude of the policy change they induce."])
    bands = [f"{a}-{b}" for a, b in s["bands"]]
    lines += ["## 7. E. Where the proposed update lies (retrospective; primary objective, combined estimate)", "",
              "The update proposed by an estimate is a step along it. Shares of squared sizes, by singular rank within a layer. \"Coordinate\": of the squared coordinate gradient (ProductSVD only). \"Displacement\":",
              "of the squared effective-weight change, which weights a coordinate with the constant `c` (additive) or its singular value (multiplicative); for rank scaling the displacement is projected on the singular",
              "directions. \"Strength\": the share along the per-layer adapter-strength directions (a layer's own `B A`; shared by all three spaces). In brackets: the mean and the central 95% range when the measured",
              "differences are permuted over the directions. Coordinate-space quantities are not comparable between rank scaling and the ProductSVD arms.", "",
              "| Condition | " + " | ".join(f"Coordinate {b}" for b in bands) + " | " + " | ".join(f"Displacement {b}" for b in bands) + " | Outside the singular span | Strength |", "|---|" + "---|" * (2 * len(bands) + 2)]
    for c in conditions:
        geo = c["proposed_update"]
        if not geo["defined"]:
            lines.append(f"| {title[c['condition']]} | " + " | ".join(["zero estimate"] * (2 * len(bands) + 2)) + " |")
            continue
        m, null = geo["measured"], geo["permuted_differences"]
        cell = lambda key: (f"{pct(m[key])} ({pct(null[key]['mean'])}; {pct(null[key]['low'])} to {pct(null[key]['high'])})" if key in m else "n/a")  # noqa: E731
        lines.append(f"| {title[c['condition']]} | " + " | ".join(cell(f"coordinate {b}") for b in bands) + " | " + " | ".join(cell(f"displacement {b}") for b in bands)
                     + f" | {pct(m['displacement outside the singular span'])} | {cell('strength')} |")
    lines += ["", "## 8. Yield", "",
              "Over every response of a condition. \"Improving\": a positive improvement over its prompt. \"Novel\": the sequence is not in the GA archive. Distinct counts are of sequences. The labels are diagnostic:",
              "none of these sequences enters an archive, and a fitness reached here is not a result of an optimization run.", "",
              "| Condition | Generation attempts | New oracle evaluations | Improving responses | per attempt | per new evaluation | Distinct improving sequences | Distinct novel improving | per attempt | per new evaluation | Best fitness generated |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for label, y, unique in [(title[c["condition"]], c["yield"], c["accounting"]["oracle_calls_unique"]) for c in conditions] + [("Unperturbed SFT reference", ref["yield"], ref["accounting"]["oracle_calls_unique"])]:
        per = lambda key: (y[key] / unique if unique else None)  # noqa: E731
        lines.append(f"| {label} | {y['generation_attempts']:,} | {unique:,} | {y['improving_responses']:,} | {pct(y['improving_responses'] / y['generation_attempts'], 2)} | {num(per('improving_responses'), '.4f')} | "
                     f"{y['distinct_improving_sequences']:,} | {y['distinct_novel_improving_sequences']:,} | {pct(y['distinct_novel_improving_sequences'] / y['generation_attempts'], 3)} | "
                     f"{num(per('distinct_novel_improving_sequences'), '.4f')} | {num(y['best_fitness_generated'], '.6f')} |")
    lines += ["", f"The reference has {ref['yield']['generation_attempts']:,} attempts against {conditions[0]['yield']['generation_attempts']:,} of a condition: counts of distinct sequences are not comparable between them, rates per attempt are." if conditions else "",
              "", "## Reading rules", "",
              "- Agreement of gradient estimates on shared directions is conditional on that direction panel: it does not show agreement between independently estimated full-dimensional gradients.",
              "- Coordinate-space gradient cosines and sizes are not compared between rank scaling and the ProductSVD arms.",
              "- The two prompt blocks are disjoint and come from one GA archive: transfer within the archive distribution, not to unrelated sequence neighbourhoods.",
              "- A population reward or an SNR does not choose a parameterization: that needs a reward-guided update against unchanged-model, random-update and permuted-reward controls on independent prompts.", ""]
    return "\n".join(lines)


def summarize(config: dict, args, verified: dict, arms=None) -> int:
    out_root = (args.out_dir or ROOT / config["out_dir"]).resolve()
    state = read_json(out_root / RUN)
    if state["config"]["sha256"] != sha256(args.config):
        raise SystemExit(f"{out_root} was generated with another configuration")
    if arms is None:
        arms = build_arms(adapter_only_model(verified["folder"], verified["adapter"]["multiplier"]), verified["basis"])
    tables = collect(config, verified["inputs"], out_root, arms, verified["labels"], allow_missing=args.allow_missing)
    sessions = state["sessions"]
    by_ledger: dict[str, dict] = {}
    for item in [*tables["conditions"], {"condition": REFERENCE, **tables["reference"]}]:
        name = item["condition"]
        budget = config["oracle"]["budget_reference" if name == REFERENCE else "budget_per_condition"]
        ledgers = [s["oracle"][name] for s in sessions if name in s.get("oracle", {})]
        by_ledger[name] = {**item["accounting"], "budget": budget, "generation_seconds": item["generation_seconds"], "scoring_seconds": item.get("scoring_seconds", 0.0),
                           "ledger_new_evaluations": ledgers[-1]["ledger_after"]["oracle_calls_unique"] if ledgers else None,
                           "experiment_id": ledgers[-1]["experiment_id"] if ledgers else None}
    perturbed = sum(c["accounting"]["generation_attempts"] for c in tables["conditions"])
    scheduled = scheduled_attempts(config)
    if not tables["missing_units"] and (perturbed, tables["reference"]["accounting"]["generation_attempts"]) != (scheduled["perturbed"], scheduled["reference"]):
        raise SystemExit("the stored units do not hold the scheduled generation attempts")
    if any(row["oracle_calls_unique"] > row["budget"] for row in by_ledger.values()):
        raise SystemExit("a ledger holds more new evaluations than its cap")
    panel = blocks(config, verified["inputs"])
    fitness = [[p["fitness"] for p in block] for block in panel]
    summary = {
        "name": config["name"], "kind": config["kind"], "version": VERSION, "config": {"file": recorded(args.config), "sha256": sha256(args.config)}, "smoke": any(s["machine"]["smoke"] for s in sessions),
        "setup": {"checkpoint": config["checkpoint"]["label"], "basis": config["checkpoint"]["basis"], "blocks": n_blocks(config), "prompts_per_block": config["inputs"]["prompts_per_block"],
                  "replicates": config["replicates"], "responses": config["responses"], "temperature": config["temperature"], "pairs": config["pairs"], "bands": config["bands"],
                  "conditions": [{"condition": condition_id(c), **c} for c in config["conditions"]], "objectives": rm.OBJECTIVE_NOTES,
                  "panel_fitness_by_block": [{f"{f:g}": values.count(f) for f in sorted(set(values))} for values in fitness],
                  "seeds": {" ".join(str(x) for x in key): value for key, value in seed_schedule(config).items()}},
        **tables,
        "accounting": {"sessions": len(sessions), "by_ledger": by_ledger, "perturbed_attempts": perturbed, "reference_attempts": tables["reference"]["accounting"]["generation_attempts"],
                       "generation_attempts": perturbed + tables["reference"]["accounting"]["generation_attempts"],
                       **{key: sum(row[key] for row in by_ledger.values()) for key in ("oracle_calls_unique", "oracle_calls_total", "cache_hits")},
                       "generation_seconds": sum(row["generation_seconds"] for row in by_ledger.values()), "scoring_seconds": sum(row["scoring_seconds"] for row in by_ledger.values()),
                       "wall_seconds": sum(s["wall_seconds"] for s in sessions), "device": sessions[-1]["machine"]["device"],
                       "peak_gpu_memory_mib": max((s["peak_gpu_memory_mib"] for s in sessions if s["peak_gpu_memory_mib"] is not None), default=None),
                       "units_done": state["units_done"], "units_scheduled": state["units_scheduled"],
                       "new_evaluations_equal_distinct_new_sequences": all(c["new_evaluations_equal_the_distinct_sequences_outside_the_ga_archive"] for c in tables["conditions"]),
                       "ledgers_agree_with_the_units": all(row["ledger_new_evaluations"] in (None, row["oracle_calls_unique"]) for row in by_ledger.values()),
                       "integrity": {key: all(s["integrity"][key] for s in sessions) for key in sessions[-1]["integrity"]}},
        "record": {"finished": utc_now(), "code": code_state(), "command": " ".join(sys.argv)},
    }
    (out_root / SUMMARY).write_text(dump(summary), encoding="utf-8", newline="\n")
    (out_root / REPORT).write_text(report(summary), encoding="utf-8", newline="\n")
    print(f"wrote {recorded(out_root / SUMMARY)} and {recorded(out_root / REPORT)}")
    if args.figures:
        from product_svd_reward_figures import figures

        for path in figures(summary, args.figures):
            print(f"wrote {recorded(path)}")
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    config = load_config(args.config)
    if args.stage == "generate":
        set_numerics_environment(config)
    verified = verify(config, checkpoint_roots(args.checkpoint_root))
    if args.stage == "check":
        arms = build_arms(adapter_only_model(verified["folder"], verified["adapter"]["multiplier"]), verified["basis"])
        scheduled, sigmas = scheduled_attempts(config), exact_sigmas(config, arms)
        print(json.dumps({"conditions": {name: round(sigma, 6) for name, sigma in sigmas.items()}, "units": len(unit_names(config)), "scheduled_generation_attempts": scheduled,
                          "oracle_caps": {"per_condition": config["oracle"]["budget_per_condition"], "reference": config["oracle"]["budget_reference"],
                                          "all_ledgers": len(config["conditions"]) * config["oracle"]["budget_per_condition"] + config["oracle"]["budget_reference"]}}, indent=2))
        print("check passed; nothing was generated and no oracle was called" + ("" if config["approval"]["approved"] else "; this configuration is NOT approved"))
        return 0
    return generate(config, args, verified) if args.stage == "generate" else summarize(config, args, verified)


if __name__ == "__main__":
    sys.exit(main())
