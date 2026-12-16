#!/usr/bin/env python
"""Is the ES gradient estimate of the M4D-V2 pilot reproducible? The same directions under independent decoding replicates.

    python scripts/es_v2_gradient_replicates.py --config configs/diagnostics/es_v2_gradient_replicates_v1.json check
    python scripts/es_v2_gradient_replicates.py --config CONFIG [--out-dir results/es/<folder>] generate    # GPU; scores on the diagnostic's own ledger
    python scripts/es_v2_gradient_replicates.py --config CONFIG [--out-dir results/es/<folder>] summary     # CPU; no model, no oracle call

The decision of 2026-12-07 on proposal 1 of docs/ES_V2_REPORT.md
("proceed, using the same directions across independent decoding replicates").
A *state* is one population phase of a finished pilot run: the mean the run
held before a round, that round's training panel and its perturbation
directions. For every state the population is evaluated again, with the same
mean, panel, directions, perturbation scale, candidates and temperature:

- replicate 0 under the run's own decoding seed (a replay: on the run's
  machine the per-prompt rewards must equal the recorded ones);
- ``replicates.fresh`` replicates under new decoding seeds, each one common to
  both signs and all directions of the replicate, as in the pilot.

Each replicate gives the antithetic differences ``D_i`` and a gradient
estimate. If the estimate carries a signal of the mean and the panel, the
replicates agree; if it is decoding noise, they are unrelated. No mean is
moved and nothing is trained.

Rewards are computed only through ``llome_es.es.evaluator.evaluate_model``. The
oracle is one ``TrackedOracle`` on the diagnostic's own ledger, whose cache
starts empty; the fitness of a prompt is the label its run holds
(``panel.json``). The labels are diagnostic information: they enter no archive
and choose nothing in any run.

``generate`` writes one folder per (state, replicate) and skips those that are
done, so an interrupted session is continued by running the stage again.
``--smoke`` is a functional check on another machine at reduced size; its
outputs are marked and are not the diagnostic's.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from es_v2_followup_common import (SELECTED, code_state, derived_seed, integrity, load_model, load_run, mean_after, put_mean, read_json, read_jsonl, recorded,  # noqa: E402
                                   round_file, set_numerics_environment, sha256, shared_block_mismatches, utc_now, vector_sha256, warm_up, write_json, write_jsonl)

STAGES = ("check", "generate", "summary")
CONFIG_KEYS = {"name", "kind", "purpose", "approval", "checkpoint", "instance_id", "parameterization", "runs", "states", "population", "generation", "replicates", "oracle",
               "analysis", "numerics", "manifest", "scheduled_generation_attempts", "out_dir"}
REPLICATE, EVALS, STATE, GENERATION, LEDGER, SUMMARY, REPORT = "replicate.json", "evals.jsonl", "state.json", "generation.json", "ledger.jsonl", "summary.json", "report.md"


class GuardedOracle:
    """The diagnostic's tracked oracle; before every call the files the process has opened are checked against the diagnostic's inputs."""

    def __init__(self, tracked, guard) -> None:
        self.tracked, self._guard = tracked, guard
        self.oracle = tracked.oracle  # the instance: sequence validation and sizes only

    def counters(self) -> dict:
        return self.tracked.counters()

    def score(self, X, context=None):
        self._guard()
        return self.tracked.score(X, context=context)


# ---------------------------------------------------------------- configuration


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, help="default: the configuration's out_dir")
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--partial", action="store_true", help="summary: accept states with fewer replicates than scheduled (an interrupted generation)")
    p.add_argument("--smoke", action="store_true", help="a functional check on another machine than the manifest's; outputs are marked")
    p.add_argument("--smoke-states", type=int, default=2)
    p.add_argument("--smoke-directions", type=int, default=2)
    p.add_argument("--smoke-prompts", type=int, default=4)
    p.add_argument("--smoke-replicates", type=int, default=1, help="with --smoke: fresh replicates per state")
    return p.parse_args()


def load_config(path: Path) -> dict:
    config = read_json(path)
    missing, extra = CONFIG_KEYS - set(config), set(config) - CONFIG_KEYS
    if missing or extra:
        raise SystemExit(f"{path}: missing keys {sorted(missing)}, unknown keys {sorted(extra)}")
    return config


def load_runs(config: dict, root: Path = ROOT) -> dict:
    return {name: load_run(spec, root) for name, spec in config["runs"].items()}


def load_states(config: dict, runs: dict, *, directions: "int | None" = None, prompts: "int | None" = None, states: "int | None" = None) -> list[dict]:
    """Every state with what its run stored: the mean before the round, the panel, the direction seeds, the recorded per-prompt rewards and gradient."""
    from llome_es.es.iterative import prompt_records, prompts_digest

    out = []
    for index, spec in enumerate(config["states"][:states]):
        run, t = runs[spec["run"]], spec["round"]
        if run["arm"] == "frozen":
            raise SystemExit(f"state {spec['name']}: the frozen arm has no perturbed population")
        panel, training = read_json(round_file(run, t, "panel.json")), read_json(round_file(run, t, "training.json"))
        z = mean_after(run, t - 1)
        if vector_sha256(z) != spec["z_sha256"]:
            raise SystemExit(f"state {spec['name']}: the mean before round {t} is not the one the configuration pins")
        sequences = [tuple(int(v) for v in s) for s in panel["sequences"]]
        records = prompt_records(sequences, dict(zip(sequences, panel["fitness"])))
        if prompts_digest(records) != panel["prompts_sha256"]:
            raise SystemExit(f"state {spec['name']}: the panel is not the one its hash describes")
        seeds = list(training["direction_seeds"])
        s = run["settings"]
        if seeds != [s.seed("direction", t, i) for i in range(s.directions)]:
            raise SystemExit(f"state {spec['name']}: the stored direction seeds are not those of the run's seed schedule")
        truncated = directions is not None or prompts is not None
        out.append({"name": spec["name"], "index": index, "run": spec["run"], "arm": run["arm"], "round": t, "z": z, "z_sha256": spec["z_sha256"],
                    "prompts": records[:prompts], "prompts_sha256": prompts_digest(records[:prompts]), "cohort": panel["cohort"][:prompts], "direction_seeds": seeds[:directions],
                    "run_decoding_seed": s.seed("population", t), "settings": s, "truncated": truncated,
                    "recorded": {"prompt_plus": training["prompt_plus"], "prompt_minus": training["prompt_minus"], "gradient": training["gradient"]}})
    return out


def replicate_seed(config: dict, state: dict, replicate: int) -> int:
    """Replicate 0 is the run's own decoding seed; a fresh replicate has its own, common to every model of the replicate."""
    return state["run_decoding_seed"] if replicate == 0 else derived_seed(config["replicates"]["seed"]["master"], state["index"], replicate)


def replicate_numbers(config: dict, fresh: "int | None" = None) -> list[int]:
    fresh = config["replicates"]["fresh"] if fresh is None else fresh
    return ([0] if config["replicates"]["replay"] else []) + list(range(1, fresh + 1))


def verify(config: dict, root: Path = ROOT) -> dict:
    """Check the configuration against the runs it reads. No model, no oracle call."""
    from llome_es.es.iterative import REWARD
    from llome_es.oracle import load_f2

    runs = load_runs(config, root)
    mismatches = shared_block_mismatches(config, runs)
    if mismatches:
        raise SystemExit("the diagnostic is not on the model, instance, numerics or machine of the runs it reads: " + "; ".join(mismatches))
    if load_f2().instance_id != config["instance_id"]:
        raise SystemExit("the configuration names another instance than the committed benchmark")
    states = load_states(config, runs)
    if len({s["name"] for s in states}) != len(states):
        raise SystemExit("two states have the same name")
    pop, g = config["population"], config["generation"]
    for state in states:
        s = state["settings"]
        if (pop["directions"], pop["sigma"], pop["prompts"], pop["candidates_per_prompt"], pop["temperature"], pop["reward"]) != (
                s.directions, s.sigma, s.train_prompts, s.train_candidates, s.train_temperature, REWARD) or (g["max_new_tokens"], g["batch_prompts"]) != (s.max_new_tokens, s.batch_prompts):
            raise SystemExit(f"state {state['name']}: the configuration's population is not the run's")
    numbers = replicate_numbers(config)
    seeds = [replicate_seed(config, state, r) for state in states for r in numbers if r > 0]
    if len(set(seeds)) != len(seeds) or set(seeds) & {state["run_decoding_seed"] for state in states}:
        raise SystemExit("two decoding seeds of the fresh replicates are equal, or one is a seed of the runs; use another master seed")
    per_replicate = 2 * pop["directions"] * pop["prompts"] * pop["candidates_per_prompt"]
    scheduled = {"per_replicate": per_replicate, "replicates": len(states) * len(numbers), "total": len(states) * len(numbers) * per_replicate}
    if config["scheduled_generation_attempts"] != scheduled:
        raise SystemExit(f"the configuration's scheduled attempts are not the schedule's: {scheduled}")
    if config["oracle"]["budget"] != scheduled["total"]:
        raise SystemExit("the oracle cap is the number of scheduled generation attempts")
    if Path(config["out_dir"]).name != config["name"]:
        raise SystemExit("the output folder carries the configuration's name")
    return {
        "name": config["name"], "approved": bool(config["approval"]["approved"]), "instance_id": config["instance_id"],
        "runs": {name: {"folder": run["name"], "arm": run["arm"], "pinned_files": len(config["runs"][name]["files"])} for name, run in runs.items()},
        "states": [{"name": s["name"], "run": s["run"], "arm": s["arm"], "round": s["round"], "z_sha256": s["z_sha256"],
                    "rms_distance_from_sft": float(np.sqrt(np.mean(np.square(s["z"])))), "prompts": len(s["prompts"]), "directions": len(s["direction_seeds"]),
                    "recorded_gradient_norm": float(np.linalg.norm(s["recorded"]["gradient"]))} for s in states],
        "replicates_per_state": numbers, "population_equals_the_runs": True, "fresh_decoding_seeds_distinct_from_the_runs": True,
        "scheduled_generation_attempts": scheduled, "oracle_budget": config["oracle"]["budget"],
    }


# ---------------------------------------------------------------- generation


def replicate_folder(out_root: Path, state: str, replicate: int) -> Path:
    return out_root / "states" / state / f"r{replicate:02d}"


def generate_replicates(config: dict, out_root: Path, states: list[dict], handle, oracle, *, numbers: list[int], generate=None, smoke: bool = False, log=print) -> dict:
    """Every (state, replicate) that is not done yet. ``handle`` holds the model and its search space; ``generate`` replaces the generation function in tests."""
    import torch

    from llome_es.es.evaluator import DecodingConfig, evaluate_model, evaluation_context
    from llome_es.es.iterative import mean_positive_improvement
    from llome_es.es.iterative_v2 import prompt_table
    from llome_es.es.optimizer import IsotropicGaussian
    from llome_es.es.sampling import generate_texts

    generate = generate if generate is not None else generate_texts
    pop, g = config["population"], config["generation"]
    decoding = DecodingConfig(num_candidates=pop["candidates_per_prompt"], temperature=pop["temperature"], max_new_tokens=g["max_new_tokens"], batch_prompts=g["batch_prompts"])
    distribution = IsotropicGaussian(pop["sigma"])
    done = {"replicates": 0, "replays_identical": {}}
    for state in states:
        todo = [r for r in numbers if not (replicate_folder(out_root, state["name"], r) / REPLICATE).exists()]
        for r in numbers:
            if r == 0 and r not in todo:
                done["replays_identical"][state["name"]] = read_json(replicate_folder(out_root, state["name"], 0) / REPLICATE)["replay"]["identical"]
        if not todo:
            continue
        put_mean(handle, state["z"], state["z_sha256"])
        mean = handle.space.get_coordinates()
        prompts = state["prompts"]
        directions = [distribution.direction(handle.space.dimension, seed) for seed in state["direction_seeds"]]
        eps = torch.stack(directions)
        folder = out_root / "states" / state["name"]
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder / STATE).exists():
            write_json(folder / STATE, {"state": state["name"], "run": state["run"], "arm": state["arm"], "round": state["round"], "z_sha256": state["z_sha256"],
                                        "prompts_sha256": state["prompts_sha256"], "cohort": state["cohort"], "direction_seeds": state["direction_seeds"], "sigma": pop["sigma"],
                                        "directions": eps.tolist(), "truncated": state["truncated"]})
        for r in todo:
            seed, started = replicate_seed(config, state, r), time.perf_counter()
            rows, plus, minus, prompt_plus, prompt_minus = [], [], [], [], []
            acc = {"generation_attempts": 0, "valid_parses": 0, "feasible_sequences": 0, "oracle_calls_total": 0, "oracle_calls_unique": 0, "cache_hits": 0,
                   "generation_seconds": 0.0, "scoring_seconds": 0.0}
            for i, direction in enumerate(directions):
                for sign, total, per_prompt in ((1, plus, prompt_plus), (-1, minus, prompt_minus)):
                    context = evaluation_context("es_plus" if sign > 0 else "es_minus", iteration=state["round"], direction=i, sign=sign, phase="B", decoding_seed=seed,
                                                 arm=state["arm"], index=2 * i + int(sign < 0), state=state["name"], replicate=r, diagnostic=config["name"])
                    with handle.space.candidate(mean + sign * distribution.offset(direction)):  # the mean is put back even if generation or scoring raises
                        result = evaluate_model(handle.model, handle.tokenizer, prompts, decoding, seed, oracle, context, generate=generate)
                    row = {"state": state["name"], "replicate": r, "index": 2 * i + int(sign < 0), "direction": i, "sign": sign, "decoding_seed": seed,
                           "candidates_per_prompt": decoding.num_candidates, **result.to_row(), "cache_hit": [c.cache_hit for c in result.candidates]}
                    rows.append(row)
                    table = prompt_table(row, prompts)
                    total.append(mean_positive_improvement(row, prompts))
                    per_prompt.append((table["reward_sum"] / table["attempts"]).tolist())
                    for key in acc:
                        acc[key] += result.accounting[key]
            if not handle.space.is_at_committed():
                raise SystemExit(f"{state['name']}/r{r}: the model is not at the state's mean after the replicate")
            differences = [p - m for p, m in zip(plus, minus)]
            gradient = distribution.gradient(eps, differences)
            if not torch.isfinite(gradient).all():
                raise SystemExit(f"{state['name']}/r{r}: the gradient estimate has NaN or infinite entries")
            record = {"study": config["name"], "state": state["name"], "run": state["run"], "arm": state["arm"], "round": state["round"], "replicate": r,
                      "kind": "replay" if r == 0 else "fresh", "decoding_seed": seed, "z_sha256": state["z_sha256"], "prompts_sha256": state["prompts_sha256"],
                      "direction_seeds": state["direction_seeds"], "smoke": bool(smoke), "truncated": state["truncated"],
                      "reward_plus": plus, "reward_minus": minus, "differences": differences, "prompt_plus": prompt_plus, "prompt_minus": prompt_minus,
                      "gradient": gradient.tolist(), "gradient_norm": float(gradient.norm()), **acc, "wall_seconds": time.perf_counter() - started, "machine": handle.machine,
                      "git": code_state(), "created_utc": utc_now()}
            if r == 0:
                rec = state["recorded"]
                comparable = not state["truncated"]
                record["replay"] = {"compared": comparable,
                                    "identical": bool(comparable and prompt_plus == rec["prompt_plus"] and prompt_minus == rec["prompt_minus"]),
                                    "max_abs_gradient_deviation": float(np.max(np.abs(np.asarray(record["gradient"]) - np.asarray(rec["gradient"])))) if comparable else None}
                done["replays_identical"][state["name"]] = record["replay"]["identical"]
            target = replicate_folder(out_root, state["name"], r)
            target.mkdir(parents=True, exist_ok=True)
            write_jsonl(target / EVALS, rows)
            record.update(evals_file=EVALS, evals_sha256=sha256(target / EVALS))
            write_json(target / REPLICATE, record)  # written last: its presence marks the replicate as done
            done["replicates"] += 1
            log(f"{state['name']} r{r:02d} ({record['kind']}): gradient norm {record['gradient_norm']:.5f}, {sum(d != 0 for d in differences)} nonzero differences, "
                f"{acc['oracle_calls_unique']} new evaluations, {record['wall_seconds']:.1f} s"
                + ((f"; replay identical: {record['replay']['identical']}" if record["replay"]["compared"] else "; replay not compared (reduced size)") if r == 0 else ""))
    return done


def oracle_identity(config: dict, states: list[dict], instance_id: str) -> dict:
    """What the ledger's fingerprint covers: instance, checkpoint and parameterization, the population's settings, seeds, reward, states; no initial dataset."""
    return {"kind": "es_v2_gradient_replicates", "name": config["name"], "instance_id": instance_id, "infeasible_reward": config["oracle"]["infeasible_reward"],
            "checkpoint": config["checkpoint"]["sha256"], "parameterization": config["parameterization"], "algorithm": "isotropic antithetic population, no update",
            "population": config["population"], "generation": config["generation"], "replicates": config["replicates"],
            "states": [{"name": s["name"], "z_sha256": s["z_sha256"], "prompts_sha256": s["prompts_sha256"], "direction_seeds": s["direction_seeds"]} for s in states],
            "initial_dataset": None, "labels_enter_an_optimization_archive": False}


def generate(config: dict, out_root: Path, args) -> int:
    if not config["approval"]["approved"]:
        raise SystemExit(f"configuration {config['name']} is not approved")
    verify(config)
    set_numerics_environment(config)
    from run_marge import InputAudit

    audit = InputAudit().install()
    from llome_es.oracle import TrackedOracle, load_f2

    runs = load_runs(config)
    limits = {"directions": args.smoke_directions, "prompts": args.smoke_prompts, "states": args.smoke_states} if args.smoke else {}
    states = load_states(config, runs, **limits)
    numbers = replicate_numbers(config, args.smoke_replicates if args.smoke else None)
    started, now = time.perf_counter(), utc_now()
    handle = load_model(config, smoke=args.smoke)
    audit.allow(handle.adapter_dir.parent, SELECTED, out_root, *[run["folder"] for run in runs.values()])
    out_root.mkdir(parents=True, exist_ok=True)
    instance = load_f2()
    tracked = TrackedOracle(instance, infeasible_reward=config["oracle"]["infeasible_reward"], budget=config["oracle"]["budget"], ledger_path=out_root / LEDGER,
                            resume=(out_root / LEDGER).exists(), experiment_id=f"es-diagnostic-{config['name']}", config=oracle_identity(config, states, instance.instance_id))
    before = tracked.counters()
    warm_up(handle, [p["sequence"] for p in states[0]["prompts"]])
    done = generate_replicates(config, out_root, states, handle, GuardedOracle(tracked, audit.guard), numbers=numbers, smoke=args.smoke,
                               log=lambda message: print(message, flush=True))
    checks = integrity(handle)
    own = (recorded(out_root),) if out_root.is_relative_to(ROOT) else ()
    sessions = read_json(out_root / GENERATION)["sessions"] if (out_root / GENERATION).exists() else []
    sessions.append({"started_utc": now, "ended_utc": utc_now(), "command": [Path(sys.argv[0]).name, *sys.argv[1:]], "git": code_state(), "machine": handle.machine,
                     "smoke": bool(args.smoke), **done, "wall_seconds": round(time.perf_counter() - started, 1), "checks": checks, "inputs_audit": audit.summary(own),
                     "oracle_before": before, "oracle_after": tracked.counters()})
    write_json(out_root / GENERATION, {
        "study": config["name"], "config_sha256": sha256(args.config), "sessions": sessions,
        "oracle": {"instance_id": instance.instance_id, "experiment_id": tracked.experiment_id, "config_fingerprint": tracked.config_fingerprint, "ledger": LEDGER,
                   "budget": config["oracle"]["budget"], "infeasible_reward": config["oracle"]["infeasible_reward"], **tracked.counters(), "cache_started_empty": True,
                   "labels_enter_an_optimization_archive": False}})
    audit.guard()
    print(f"generated {done['replicates']} replicates; replays identical to the runs: {done['replays_identical']}; checks {checks}")
    return 0 if all(checks.values()) else 1


# ---------------------------------------------------------------- summary


def cosine(a, b) -> "float | None":
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / norm) if norm > 0 else None


def mean_pairwise_cosine(d: np.ndarray, gram: np.ndarray) -> "float | None":
    """Mean over pairs of replicates of the cosine between their gradient estimates (pairs with a zero estimate are left out)."""
    from llome_es.es.agreement import gram_cosine

    values = [gram_cosine(d[a], d[b], gram) for a, b in itertools.combinations(range(len(d)), 2)]
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def state_summary(state: dict, records: list[dict], analysis: dict) -> dict:
    """Agreement between the replicates of one state. ``records`` are its replicate records in replicate order."""
    from llome_es.es.agreement import gram_cosine, gram_matrix

    stored = read_json(state["folder"] / STATE)
    eps = np.asarray(stored["directions"], dtype=float)
    gram = gram_matrix(eps)
    d = np.asarray([r["differences"] for r in records], dtype=float)  # (replicates, directions)
    n_rep, n_dir = d.shape
    recorded_gradient = np.asarray(state["recorded"]["gradient"], dtype=float)
    plus, minus = np.asarray([r["prompt_plus"] for r in records], dtype=float), np.asarray([r["prompt_minus"] for r in records], dtype=float)  # (replicates, directions, prompts)
    contribution = plus - minus
    nonzero_prompts = [set(np.flatnonzero(np.any(c != 0, axis=0)).tolist()) for c in contribution]
    rows = []
    for r, rec in enumerate(records):
        mass = np.sort(np.abs(contribution[r]).sum(axis=0))[::-1]
        rows.append({"replicate": rec["replicate"], "kind": rec["kind"], "decoding_seed": rec["decoding_seed"], "gradient_norm": rec["gradient_norm"],
                     "nonzero_differences": int(np.count_nonzero(d[r])), "prompts_with_a_nonzero_difference": len(nonzero_prompts[r]),
                     "mean_reward_of_the_population": float(np.mean(rec["reward_plus"] + rec["reward_minus"])), "rms_difference": float(np.sqrt(np.mean(d[r] ** 2))),
                     "share_of_the_five_largest_prompts": float(mass[:5].sum() / mass.sum()) if mass.sum() > 0 else None,
                     "cosine_with_the_recorded_gradient": cosine(rec["gradient"], recorded_gradient),
                     "replay_identical": rec["replay"]["identical"] if rec["kind"] == "replay" and rec["replay"].get("compared", True) else None,
                     "new_evaluations": rec["oracle_calls_unique"], "parse_rate": rec["valid_parses"] / rec["generation_attempts"],
                     "feasible_rate": rec["feasible_sequences"] / rec["generation_attempts"]})
    def clipped(value):  # a cosine a rounding error outside [-1, 1] is put back
        return None if value is None else max(-1.0, min(1.0, value))

    matrix = [[clipped(gram_cosine(d[a], d[b], gram)) if a != b else (1.0 if np.any(d[a]) else None) for b in range(n_rep)] for a in range(n_rep)]
    pairs = [matrix[a][b] for a, b in itertools.combinations(range(n_rep), 2) if matrix[a][b] is not None]
    observed = float(np.mean(pairs)) if pairs else None
    rng = np.random.default_rng([analysis["seed"], state["index"]])
    null = []
    for _ in range(analysis["permutations"]):  # every replicate's differences permuted over the directions on its own: the same values, no shared direction
        value = mean_pairwise_cosine(np.array([row[rng.permutation(n_dir)] for row in d]), gram)
        if value is not None:
            null.append(value)
    null = np.asarray(null)
    # Variance of D over directions that repeats between replicates (signal) and that does not (noise), for one replicate.
    noise = float(np.mean(np.var(d, axis=0, ddof=1))) if n_rep > 1 else None
    signal = float(np.mean(d.mean(axis=0) ** 2) - noise / n_rep) if noise is not None else None
    mean_d = d.mean(axis=0)
    norm_of_mean = float(np.sqrt(mean_d @ gram @ mean_d))
    norms = [float(np.sqrt(row @ gram @ row)) for row in d]
    jaccard = [len(a & b) / len(a | b) for a, b in itertools.combinations(nonzero_prompts, 2) if a | b]
    counts = np.zeros(contribution.shape[2], dtype=int)
    for s in nonzero_prompts:
        counts[list(s)] += 1
    # Per prompt and direction: does the sign of the reward difference repeat between replicates where both are nonzero?
    same = total = 0
    for a, b in itertools.combinations(range(n_rep), 2):
        both = (contribution[a] != 0) & (contribution[b] != 0)
        total += int(both.sum())
        same += int((np.sign(contribution[a][both]) == np.sign(contribution[b][both])).sum())
    scale = 2 * state["sigma"] * n_dir
    averaged_gradient = (mean_d @ eps) / scale
    return {
        "state": state["name"], "run": state["run"], "arm": state["arm"], "round": state["round"], "z_sha256": state["z_sha256"],
        "rms_distance_from_sft": float(np.sqrt(np.mean(np.square(state["z"])))), "replicates": n_rep, "directions": n_dir, "prompts": int(contribution.shape[2]),
        "recorded_gradient_norm": float(np.linalg.norm(recorded_gradient)), "replicate_rows": rows, "cosine_matrix": matrix,
        "pairwise_cosine": {"pairs": len(pairs), "mean": observed, "min": min(pairs) if pairs else None, "max": max(pairs) if pairs else None,
                            "null_low": float(np.quantile(null, 0.025)) if len(null) else None, "null_high": float(np.quantile(null, 0.975)) if len(null) else None,
                            "p_value_one_sided": float((1 + np.sum(null >= observed)) / (1 + len(null))) if observed is not None and len(null) else None,
                            "permutations": int(len(null))},
        "difference_variance": {"noise": noise, "signal": signal, "signal_to_noise": signal / noise if noise is not None and noise > 1e-24 else None,
                                "note": "over directions, for one replicate: noise is the variance between replicates of a direction's difference, signal the mean square of "
                                        "the replicate-averaged difference less noise / replicates (an unbiased estimate; it can be negative)"},
        "averaging": {"mean_norm_of_one_replicate_scaled": float(np.mean(norms)) / scale, "norm_of_the_averaged_estimate": norm_of_mean / scale,
                      "ratio": norm_of_mean / float(np.mean(norms)) if np.mean(norms) > 0 else None, "ratio_if_unrelated": 1 / float(np.sqrt(n_rep))},
        "nonzero_prompts": {"with_a_nonzero_difference_in_any_replicate": int((counts > 0).sum()), "in_every_replicate": int((counts == n_rep).sum()),
                    "in_exactly_one_replicate": int((counts == 1).sum()), "mean_pairwise_jaccard": float(np.mean(jaccard)) if jaccard else None,
                    "sign_agreement_where_both_nonzero": same / total if total else None, "entries_compared": total},
        "averaged_gradient": averaged_gradient.tolist(),
    }


def summarize(config: dict, out_root: Path, args) -> dict:
    verify(config)
    runs = load_runs(config)
    limits = {"directions": args.smoke_directions, "prompts": args.smoke_prompts, "states": args.smoke_states} if args.smoke else {}
    states = load_states(config, runs, **limits)
    numbers = replicate_numbers(config, args.smoke_replicates if args.smoke else None)
    summaries, records_all = [], []
    for state in states:
        state["folder"], state["sigma"] = out_root / "states" / state["name"], config["population"]["sigma"]
        records = []
        for r in numbers:
            folder = replicate_folder(out_root, state["name"], r)
            if not (folder / REPLICATE).exists():
                continue
            rec = read_json(folder / REPLICATE)
            if sha256(folder / EVALS) != rec["evals_sha256"]:
                raise SystemExit(f"{recorded(folder)}: the evaluations are not the ones the replicate's record describes")
            if (rec["smoke"] or not rec["machine"]["manifest_matches"]) and not args.smoke:
                raise SystemExit(f"{recorded(folder)} was generated on another machine than the manifest's (a smoke run): it is not part of the diagnostic")
            if (rec["z_sha256"], rec["prompts_sha256"], rec["direction_seeds"], rec["decoding_seed"]) != (state["z_sha256"], state["prompts_sha256"], state["direction_seeds"],
                                                                                                         replicate_seed(config, state, r)):
                raise SystemExit(f"{recorded(folder)} was not generated with this configuration")
            records.append(rec)
        if len(records) < len(numbers) and not args.partial:
            raise SystemExit(f"state {state['name']}: {len(records)} of {len(numbers)} replicates are generated; generate the rest, or pass --partial")
        if len(records) >= 2:
            summaries.append(state_summary(state, records, config["analysis"]))
            records_all += records
    if not summaries:
        raise SystemExit("no state has two replicates yet")
    names = [s["state"] for s in summaries]
    between = [[cosine(a["averaged_gradient"], b["averaged_gradient"]) for b in summaries] for a in summaries]
    generation = read_json(out_root / GENERATION) if (out_root / GENERATION).exists() else None
    result = {
        "study": config["name"], "created_utc": utc_now(), "git": code_state(), "smoke": bool(args.smoke), "config_sha256": sha256(args.config),
        "population": config["population"], "replicates_scheduled_per_state": numbers, "states": [{k: v for k, v in s.items() if k != "averaged_gradient"} for s in summaries],
        "between_states": {"states": names, "cosine_of_the_replicate_averaged_gradients": between,
                           "note": "States of one run at the same mean (the fixed-center arm) differ in panel and directions; states of the ES arm also in the mean."},
        "generation": {"attempts": sum(r["generation_attempts"] for r in records_all), "replicates": len(records_all),
                       "generation_seconds": sum(r["generation_seconds"] for r in records_all), "scoring_seconds": sum(r["scoring_seconds"] for r in records_all),
                       "devices": sorted({r["machine"]["device"] for r in records_all}),
                       "session_checks": [s["checks"] for s in generation["sessions"]] if generation else None,
                       "files_outside_the_inputs": sorted({f for s in generation["sessions"] for f in s["inputs_audit"]["files_outside_the_runs_inputs"]}) if generation else None},
        "oracle": generation["oracle"] if generation else None, "labels_enter_an_optimization_archive": False,
    }
    write_json(out_root / SUMMARY, result)
    (out_root / REPORT).write_text(render(result), encoding="utf-8", newline="\n")
    return result


def num(x, digits: int = 3) -> str:
    return "-" if x is None else f"{x:.{digits}g}"


def signed(x, digits: int = 3) -> str:
    return "-" if x is None else f"{x:+.{digits}f}"


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|", *["| " + " | ".join(str(c) for c in row) + " |" for row in rows], ""]


def render(r: dict) -> str:
    pop = r["population"]
    out = [f"# Reproducibility of the ES gradient estimate across decoding replicates ({r['study']})", ""]
    if r["smoke"]:
        out += ["**A smoke run on another machine than the manifest's, at reduced size: a functional check, not the diagnostic.**", ""]
    oracle = r["oracle"] or {}
    out += [f"Written by `scripts/es_v2_gradient_replicates.py summary` ({r['created_utc']}, commit {(r['git']['commit'] or '')[:7]}). {len(r['states'])} states, "
            f"{r['generation']['replicates']} replicates, {r['generation']['attempts']:,} generation attempts on {', '.join(r['generation']['devices'])}; "
            f"{oracle.get('oracle_calls_unique', 0):,} evaluations on the diagnostic's own ledger (experiment `{oracle.get('experiment_id')}`). The labels enter no archive.", "",
            f"A state is the population phase of one round of a pilot run: its mean before the round, its panel of {pop['prompts']} prompts and its {pop['directions']} "
            f"directions (both signs, sigma {pop['sigma']}, {pop['candidates_per_prompt']} candidates per prompt at T {pop['temperature']}). Replicate 0 repeats the run's own "
            "decoding seed; the others use new seeds, each common to all models of the replicate. The cosine between two replicates is that between their gradient estimates.", "",
            "## Agreement between replicates, by state", ""]
    rows = []
    for s in r["states"]:
        c, v, a, p = s["pairwise_cosine"], s["difference_variance"], s["averaging"], s["nonzero_prompts"]
        rows.append([s["state"], s["arm"], s["round"], num(s["rms_distance_from_sft"]), s["replicates"], signed(c["mean"]), f"{signed(c['min'])} to {signed(c['max'])}",
                     f"{signed(c['null_low'])} to {signed(c['null_high'])}", num(c["p_value_one_sided"]), num(v["signal_to_noise"]), f"{num(a['ratio'])} ({num(a['ratio_if_unrelated'])})",
                     f"{p['in_every_replicate']} / {p['with_a_nonzero_difference_in_any_replicate']}", num(p["mean_pairwise_jaccard"])])
    out += table(["State", "Arm", "Round", "RMS distance from SFT", "Replicates", "Mean pairwise cosine", "Range", "Null (95%)", "p (one-sided)", "Signal / noise of D",
                  "Norm of the average over mean norm (if unrelated)", "Prompts nonzero in every replicate / in any", "Mean Jaccard of the nonzero prompts"], rows)
    out += ["The null permutes every replicate's differences over the directions. \"Signal / noise\" is the variance over directions of the part of `D` that repeats between "
            "replicates over the part that does not (one replicate; it can be negative). If the replicates were unrelated, the norm of their average would be about "
            "1 / sqrt(replicates) of one replicate's norm.", "", "## Replicates", ""]
    for s in r["states"]:
        out += [f"### {s['state']} (arm {s['arm']}, round {s['round']}; recorded gradient norm {num(s['recorded_gradient_norm'], 4)})", ""]
        out += table(["Replicate", "Kind", "Gradient norm", "Nonzero differences", "Prompts with a nonzero difference", "Share of the five largest prompts", "Mean reward x 1000",
                      "Cosine with the recorded gradient", "Replay identical", "Feasible", "New evaluations"],
                     [[x["replicate"], x["kind"], num(x["gradient_norm"], 4), f"{x['nonzero_differences']} / {s['directions']}", f"{x['prompts_with_a_nonzero_difference']} / {s['prompts']}",
                       num(x["share_of_the_five_largest_prompts"]), num(1000 * x["mean_reward_of_the_population"]), signed(x["cosine_with_the_recorded_gradient"]),
                       {None: "-", True: "yes", False: "NO"}[x["replay_identical"]], f"{100 * x['feasible_rate']:.1f}%", x["new_evaluations"]] for x in s["replicate_rows"]])
        out += ["Cosines between the replicates' gradient estimates:", "",
                *table(["", *[f"r{x['replicate']}" for x in s["replicate_rows"]]],
                       [[f"r{x['replicate']}", *[signed(v, 2) for v in row]] for x, row in zip(s["replicate_rows"], s["cosine_matrix"])])]
    b = r["between_states"]
    out += ["## Between states: cosines of the replicate-averaged gradient estimates", "", b["note"], "",
            *table(["", *b["states"]], [[name, *[signed(v, 2) for v in row]] for name, row in zip(b["states"], b["cosine_of_the_replicate_averaged_gradients"])])]
    checks = r["generation"]["session_checks"]
    out += ["## Integrity", "",
            f"- Generation sessions: {len(checks) if checks else 0}; every check true: {all(all(c.values()) for c in checks) if checks else '-'}; files opened outside the inputs: "
            f"{r['generation']['files_outside_the_inputs']}.",
            "- Rewards were computed through `llome_es.es.evaluator.evaluate_model` only; no mean was moved; the labels enter no archive.", ""]
    return "\n".join(out)


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    out_root = (args.out_dir if args.out_dir is not None else ROOT / config["out_dir"]).resolve()
    if args.stage == "check":
        print(json.dumps(verify(config), indent=2))
        print("inputs verified; nothing was run" + ("" if config["approval"]["approved"] else "; this configuration is NOT approved"))
        return 0
    if not args.smoke and out_root != (ROOT / config["out_dir"]).resolve():
        raise SystemExit(f"the diagnostic's folder is {config['out_dir']}; another folder is for --smoke only")
    if args.smoke and out_root == (ROOT / config["out_dir"]).resolve():
        raise SystemExit("a smoke run needs --out-dir outside the diagnostic's folder")
    if args.stage == "generate":
        return generate(config, out_root, args)
    result = summarize(config, out_root, args)
    print(f"wrote {recorded(out_root / SUMMARY)} and {REPORT}: {len(result['states'])} states")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
