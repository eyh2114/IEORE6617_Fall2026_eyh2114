"""Iterative ES with a dynamic sequence archive: the round loop.

The LLM's adapter (through a search space ``z``) and the distribution of
prompts evolve together. A round, with ``z`` the current mean:

A. **Mean before.** Draw the round's training prompts from the feasible
   sequences of the latest-round pool (``archive.select_training_prompts``) and
   evaluate the mean model on them.
B. **Population.** For each of ``m`` fresh Gaussian directions, evaluate
   ``z + sigma eps`` and ``z - sigma eps`` on the same prompts, in the same
   order, under the same decoding seed (common random numbers for the pair and
   across directions). ``J`` of a model is its mean positive improvement over
   *all* scheduled generation attempts: unparseable, infeasible, copied,
   non-improving and repeated outputs are all in the denominator.
C. **Update.** ``g = sum_i (J_i+ - J_i-) eps_i / (2 m sigma)``; the mean moves by
   ``update_rms * g / rms(g)``, one scalar over all coordinates. A zero gradient
   is a recorded no-op; a nonfinite one is an error.
D. **Mean after.** Evaluate the new mean on the same prompts under the same
   decoding seed as A: a paired, in-batch diagnostic (the prompts were used for
   the gradient), never used to accept or reject the update.
E. **Elite exploitation.** With the new mean, generate once from the fittest
   feasible sequences known so far (the archive plus this round's outputs of A,
   B and D), ties broken by a seeded order.

Every scored output of the round, from good and bad perturbations alike, is
staged in the archive and committed when the round ends; the committed round's
distinct outputs become the pool the next round's prompts are drawn from.

No momentum, no Adam, no reward shaping, no adaptive sigma or covariance, no
acceptance test, no multi-step refinement, and no query-based stopping: every
scheduled evaluation of every round is carried out.

Checkpoint and resume. Every evaluation is appended to ``evals.jsonl`` when it
is done. Everything else (prompt selection, directions, rewards, the gradient,
the update, the archive) is a deterministic function of the settings and those
rows, so a run is resumed by *replaying* it: rows already in the log are used
instead of generating, and the first evaluation that is not in the log is
where generation continues. Replay recomputes the mean of every completed
round and compares it with the saved one.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from ..data.sft_pairs import format_prompt
from .archive import SequenceArchive, select_elites, select_training_prompts
from .evaluator import DecodingConfig, evaluate_model, evaluation_context
from .optimizer import IsotropicGaussian, SearchOptimizer, UpdateSettings, commit_update
from .rewards import positive_improvement
from .sampling import generate_texts

REWARD = "mean_positive_improvement"
PHASES = {"A": "mean model before the update", "B": "ES population", "D": "mean model after the update", "E": "elite exploitation"}
#: Substreams of the master seed. The position in this tuple is part of the derivation: never reorder, only append.
SEED_STREAMS = ("selection", "elite_selection", "mean", "population", "elite", "direction")
SEED_DERIVATION = "seed_sequence_spawn_key"


def derive_seed(master_seed: int, stream: str, round: int, index: int = 0, streams: Sequence[str] = SEED_STREAMS) -> int:
    """The seed of one substream of the master seed: a function of ``(master_seed, stream, round, index)`` only.

    ``numpy.random.SeedSequence(master_seed, spawn_key=(s, round, index))``, with
    ``s`` the position of ``stream`` in ``streams`` (``SEED_STREAMS`` unless a
    later loop passes its own tuple, which must begin with these six so that a
    shared stream gives the same seed), is NumPy's construction
    for statistically independent streams from one seed; the seed returned is
    the first 32-bit word of its state. Nothing is drawn in sequence, so a seed
    does not depend on which seeds were derived before it: a resumed run and an
    uninterrupted one derive the same seeds.
    """
    sequence = np.random.SeedSequence(entropy=master_seed, spawn_key=(tuple(streams).index(stream), round, index))
    return int(sequence.generate_state(1)[0])


@dataclass(frozen=True)
class IterativeSettings:
    """The fixed hyperparameters of a run.

    All randomness comes from ``master_seed`` through independent substreams
    (``derive_seed``), one per source and round:

    - ``selection``, ``elite_selection``: the round's training prompts and the tie-breaking among equally fit elites;
    - ``mean``: decoding of the mean model, the same seed before and after the update (a matched pair), separate from the population's;
    - ``population``: decoding of the perturbed models, one seed for both signs and all directions of a round (common random numbers), fresh every round;
    - ``elite``: decoding of the elite step;
    - ``direction``: one per perturbation direction and round.
    """

    rounds: int
    directions: int  # antithetic directions per round; twice as many perturbed models
    sigma: float
    update_rms: float
    train_prompts: int
    train_candidates: int  # per training prompt, per perturbed model
    mean_candidates: int  # per training prompt, for the mean model before and after the update
    elite_prompts: int
    elite_candidates: int
    temperature: float
    max_new_tokens: int
    batch_prompts: int
    master_seed: int

    def __post_init__(self) -> None:
        for name in ("rounds", "directions", "train_prompts", "train_candidates", "mean_candidates", "elite_prompts", "elite_candidates", "max_new_tokens", "batch_prompts"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if isinstance(self.master_seed, bool) or not isinstance(self.master_seed, int) or self.master_seed < 0:
            raise ValueError(f"master_seed must be a non-negative integer, got {self.master_seed!r}")
        for name in ("sigma", "update_rms", "temperature"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite, got {value!r}")
        seeds = list(self.seed_schedule().values())
        if len(set(seeds)) != len(seeds):  # 32-bit seeds: practically never, but two sources must not share their random numbers
            raise ValueError(f"two substreams of master seed {self.master_seed} have the same seed; use another master seed")

    def seed(self, kind: str, round: int) -> int:
        """The seed of ``kind`` in round ``round``: ``selection``, ``elite_selection``, ``mean``, ``population`` or ``elite`` (the last three are decoding seeds)."""
        if kind not in SEED_STREAMS or kind == "direction":
            raise ValueError(f"unknown seed stream {kind!r}")
        return derive_seed(self.master_seed, kind, round)

    def direction_seed_of(self, round: int, direction: int) -> int:
        return derive_seed(self.master_seed, "direction", round, direction)

    def seed_schedule(self) -> dict[tuple, int]:
        """Every seed the run uses, by ``(stream, round, index)``."""
        out = {(kind, t, 0): self.seed(kind, t) for t in range(1, self.rounds + 1) for kind in SEED_STREAMS if kind != "direction"}
        out.update({("direction", t, i): self.direction_seed_of(t, i) for t in range(1, self.rounds + 1) for i in range(self.directions)})
        return out

    def attempts_per_round(self) -> dict[str, int]:
        """Scheduled generation attempts of one round, by phase."""
        mean = self.train_prompts * self.mean_candidates
        return {"A": mean, "B": 2 * self.directions * self.train_prompts * self.train_candidates, "D": mean, "E": self.elite_prompts * self.elite_candidates}

    def total_attempts(self) -> int:
        """Scheduled generation attempts of the whole run: an upper bound on its new oracle evaluations."""
        return self.rounds * sum(self.attempts_per_round().values())

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "IterativeSettings":
        """From a run configuration (``configs/es/iterative_*.json``). Refuses anything this loop does not implement."""
        p, u, tr, g = config["perturbation"], config["update"], config["training"], config["generation"]
        if p["distribution"] != "isotropic_gaussian" or not p["antithetic"]:
            raise ValueError("only antithetic isotropic Gaussian perturbations are implemented")
        if u["rule"] != "normalized_gradient_ascent":
            raise ValueError("only normalized gradient ascent is implemented")
        if tr["reward"] != REWARD:
            raise ValueError(f"the training reward is {REWARD}")
        if tr["decoding_replications"] != 1:
            raise ValueError("one decoding replication per perturbed model is implemented")
        if config.get("multi_step_refinement"):
            raise ValueError("multi-step refinement is not implemented")
        if config["seed"]["derivation"] != SEED_DERIVATION:
            raise ValueError(f"the only seed derivation is {SEED_DERIVATION!r}")
        stray = [f"{section}.{name}" for section, name in (("perturbation", "direction_seed"), ("training", "selection_seed"), ("elite", "selection_seed"),
                                                           ("generation", "decoding_seeds")) if name in config[section]]
        if stray:
            raise ValueError(f"every seed is derived from seed.master; remove {', '.join(stray)}")
        settings = cls(
            rounds=config["rounds"], directions=p["directions"], sigma=p["sigma"], update_rms=u["rms"],
            train_prompts=tr["prompts"], train_candidates=tr["candidates_per_prompt"], mean_candidates=config["mean_evaluation"]["candidates_per_prompt"],
            elite_prompts=config["elite"]["prompts"], elite_candidates=config["elite"]["candidates_per_prompt"],
            temperature=g["temperature"], max_new_tokens=g["max_new_tokens"], batch_prompts=g["batch_prompts"],
            master_seed=config["seed"]["master"],
        )
        DecodingConfig(num_candidates=1, temperature=g["temperature"], max_new_tokens=g["max_new_tokens"], batch_prompts=g["batch_prompts"],
                       top_p=g["top_p"], top_k=g["top_k"], precision=g["precision"])  # refuses an unsupported sampling scheme
        return settings


# ---------------------------------------------------------------- prompts and metrics


def prompt_records(sequences: Sequence[Sequence[int]], fitness: Mapping[tuple, float]) -> list[dict[str, Any]]:
    """Prompt records for the evaluator, in the given order; ``prompt_id`` is the position in the batch."""
    return [{"prompt_id": j, "prompt": format_prompt(s), "sequence": [int(v) for v in s], "fitness": float(fitness[tuple(s)])} for j, s in enumerate(sequences)]


def prompts_digest(prompts: Sequence[Mapping[str, Any]]) -> str:
    """SHA-256 of a prompt batch (sequences in order), to tie a logged evaluation to the prompts it used."""
    return hashlib.sha256(json.dumps([p["sequence"] for p in prompts], separators=(",", ":")).encode()).hexdigest()


def gains(row: Mapping[str, Any], prompts: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """``max(0, f(y) - f(x))`` for every scheduled attempt, 0 if unparseable or infeasible: shape (prompts, candidates)."""
    k = row["candidates_per_prompt"]
    values = [positive_improvement(prompts[i // k]["fitness"], f) for i, f in enumerate(row["fitness"])]
    return np.asarray(values, dtype=float).reshape(len(prompts), k)


def mean_positive_improvement(row: Mapping[str, Any], prompts: Sequence[Mapping[str, Any]]) -> float:
    """``J``: the sum of the candidate rewards over the number of scheduled attempts."""
    g = gains(row, prompts)
    return float(g.sum() / g.size)


def policy_metrics(row: Mapping[str, Any], prompts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Metrics of one evaluation. Every rate is over all scheduled generation attempts."""
    g = gains(row, prompts)
    k, n = row["candidates_per_prompt"], g.size
    parsed, fitness = row["parsed"], row["fitness"]
    feasible = [f for f in fitness if f is not None]
    return {
        "generation_attempts": n,
        "mean_positive_improvement": float(g.sum() / n),
        "best_of_k_improvement": float(g.max(axis=1).mean()),
        "candidates_per_prompt": k,
        "feasible_rate": len(feasible) / n,
        "parse_rate": sum(s is not None for s in parsed) / n,
        "copy_rate": sum(s is not None and s == prompts[i // k]["sequence"] for i, s in enumerate(parsed)) / n,
        "prompts_with_an_improvement": float((g.max(axis=1) > 0).mean()),
        "improving_candidates": int((g > 0).sum()),
        "distinct_sequences": len({tuple(s) for s in parsed if s is not None}),
        "distinct_feasible_sequences": len({tuple(s) for s, f in zip(parsed, fitness) if f is not None}),
        "new_oracle_evaluations": sum(h is False for h in row["cache_hit"]),
        "mean_raw_fitness_of_feasible": float(np.mean(feasible)) if feasible else None,
        "best_raw_fitness": max(feasible) if feasible else None,
    }


def paired_change(before: Mapping[str, Any], after: Mapping[str, Any], prompts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """After minus before, for two evaluations of the same prompts under the same decoding seed."""
    mb, ma = policy_metrics(before, prompts), policy_metrics(after, prompts)
    gb, ga = gains(before, prompts), gains(after, prompts)
    out = {name: ma[name] - mb[name] for name in ("mean_positive_improvement", "best_of_k_improvement", "feasible_rate", "parse_rate", "copy_rate", "prompts_with_an_improvement")}
    for label, b, a in (("mean_positive_improvement", gb.mean(axis=1), ga.mean(axis=1)), ("best_of_k_improvement", gb.max(axis=1), ga.max(axis=1))):
        out[f"prompts_improved_{label}"] = int((a > b).sum())
        out[f"prompts_worsened_{label}"] = int((a < b).sum())
        out[f"prompts_unchanged_{label}"] = int((a == b).sum())
    return out


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def read_log(path: Path) -> list[dict[str, Any]]:
    """The rows of ``evals.jsonl``. A final line cut short by an interrupted write is dropped, and removed from the file."""
    if not path.exists():
        return []
    data = path.read_bytes()
    lines = data.split(b"\n")
    rows, kept = [], 0
    for i, line in enumerate(lines):
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            if any(lines[i + 1:]):
                raise ValueError(f"{path}: line {i + 1} is not valid JSON and is not the last line; the log is corrupt") from None
            break
        kept += len(line) + 1
    if kept < len(data):
        os.truncate(path, kept)
    return rows


# ---------------------------------------------------------------- the loop


class IterativeES:
    """Runs the rounds. One object per run; see the module docstring.

    ``space`` must be at the SFT anchor and ``archive`` at round 0 (the initial
    archive). ``oracle`` is the run's ``SeededOracle``, holding the archive's
    initial labels. ``out_dir`` receives ``evals.jsonl`` (every evaluation; what
    a resumed run replays), ``checkpoint/rounds.json`` (one summary per
    completed round), ``checkpoint/state.json`` (the optimizer after the latest
    round), ``archive.jsonl`` (the cumulative archive) and
    ``occurrences/round_NN.jsonl`` (one record per scored candidate of that
    round).

    ``generate`` is the generation function of the evaluator (tests replace
    it). ``diagnostic``, if given, is called with the model after every update
    and its result stored with the round (for example a validation loss).
    """

    def __init__(self, model, tokenizer, space, oracle, archive: SequenceArchive, settings: IterativeSettings, out_dir: Path, *,
                 generate: Callable = generate_texts, diagnostic: "Callable[[Any], dict] | None" = None, log: Callable[[str], None] = print) -> None:
        if archive.pool_round != 0 or archive.staged():
            raise ValueError("the archive must be the initial one: no round committed and nothing staged")
        if bool(space.get_coordinates().any()):
            raise ValueError("the search space must be at the SFT anchor (zero coordinates)")
        self.model, self.tokenizer, self.space, self.oracle, self.archive, self.settings = model, tokenizer, space, oracle, archive, settings
        self.out_dir = Path(out_dir)
        self.generate, self.diagnostic, self.log = generate, diagnostic, log
        self.distribution = IsotropicGaussian(settings.sigma)
        self.optimizer = SearchOptimizer(space.dimension, UpdateSettings(step_size=settings.update_rms, normalize=True))
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "occurrences").mkdir(exist_ok=True)
        self.log_path = self.out_dir / "evals.jsonl"
        self._logged = {self._key(r): r for r in read_log(self.log_path)}
        (self.out_dir / "checkpoint").mkdir(exist_ok=True)
        rounds_path = self.out_dir / "checkpoint" / "rounds.json"
        self._saved = {r["round"]: r for r in json.loads(rounds_path.read_text())} if rounds_path.exists() else {}
        self.summaries: list[dict[str, Any]] = []
        self.live_evaluations = 0  # evaluations generated by this process (the rest were replayed from the log)

    @staticmethod
    def _key(row: Mapping[str, Any]) -> tuple:
        return (row["round"], row["phase"], row["direction"], row["sign"])

    def _decoding(self, k: int) -> DecodingConfig:
        s = self.settings
        return DecodingConfig(num_candidates=k, temperature=s.temperature, max_new_tokens=s.max_new_tokens, batch_prompts=s.batch_prompts)

    def _evaluate(self, t: int, phase: str, source: str, prompts: list[dict], k: int, seed: int, *, direction: "int | None" = None,
                  sign: "int | None" = None, z: "torch.Tensor | None" = None) -> dict[str, Any]:
        """One evaluation: from the log if it is there, otherwise generated, scored and logged. ``z`` is a temporary candidate; ``None`` is the committed mean."""
        key, digest = (t, phase, direction, sign), prompts_digest(prompts)
        row = self._logged.get(key)
        if row is not None:
            if (row["prompts_sha256"], row["decoding_seed"], row["candidates_per_prompt"], row["source"]) != (digest, seed, k, source):
                raise RuntimeError(f"the logged evaluation {key} was made with other prompts or settings; the log does not belong to this run")
            return row
        context = evaluation_context(source, iteration=t, direction=direction, sign=sign, phase=phase, decoding_seed=seed)
        if z is None:
            result = evaluate_model(self.model, self.tokenizer, prompts, self._decoding(k), seed, self.oracle, context, generate=self.generate)
        else:
            with self.space.candidate(z):  # the committed mean is put back even if generation or scoring raises
                result = evaluate_model(self.model, self.tokenizer, prompts, self._decoding(k), seed, self.oracle, context, generate=self.generate)
        row = {"round": t, "phase": phase, "source": source, "direction": direction, "sign": sign, "decoding_seed": seed, "candidates_per_prompt": k,
               "prompts_sha256": digest, **result.to_row(), "cache_hit": [c.cache_hit for c in result.candidates]}
        with self.log_path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self._logged[key] = row
        self.live_evaluations += 1
        return row

    def _stage(self, row: Mapping[str, Any], prompts: list[dict], accounting: dict, provenance: dict) -> None:
        """Put the scored outputs of one evaluation into the round's staging area and add to the phase's accounting."""
        k = row["candidates_per_prompt"]
        accounting["generation_seconds"] += row["seconds"]
        for i, (sequence, fitness, hit) in enumerate(zip(row["parsed"], row["fitness"], row["cache_hit"])):
            accounting["generation_attempts"] += 1
            if sequence is None:  # never reaches the oracle, the archive or the pool; stays in the attempts and in every reward denominator
                accounting["parse_failures"] += 1
                continue
            prompt = prompts[i // k]
            record = self.archive.stage(round=row["round"], source=row["source"], sequence=sequence, fitness=fitness, new_evaluation=hit is False,
                                        parent=prompt["sequence"], parent_fitness=prompt["fitness"], prompt_index=i // k, sample=i % k,
                                        direction=row["direction"], sign=row["sign"], decoding_seed=row["decoding_seed"])
            accounting["parsed_candidate_occurrences"] += 1
            accounting["oracle_submissions"] += 1  # every parsed occurrence is submitted; nothing is deduplicated beforehand
            accounting[{"new": "new_oracle_evaluations", "run_cache": "cache_hits_from_this_run", "initial_archive": "cache_hits_from_initial_archive"}[record["label"]]] += 1
            accounting["_distinct"].add(tuple(sequence))
            if fitness is not None:
                accounting["feasible_occurrences"] += 1
                accounting["_distinct_feasible"].add(tuple(sequence))
            gain = positive_improvement(prompt["fitness"], fitness)
            side = "known_before_round" if record["known_before_round"] else "first_discovered_this_round"
            provenance[side]["reward_sum"] += gain
            if gain > 0:
                provenance[side]["improving_occurrences"] += 1
                provenance[side]["_improving"].add(tuple(sequence))

    # ---------------------------------------------------------------- one round

    def run_round(self, t: int) -> dict[str, Any]:
        s, archive, started = self.settings, self.archive, time.perf_counter()
        if t != archive.pool_round + 1 or t != len(self.summaries) + 1:
            raise ValueError(f"round {t} is not the next round")
        live_before = self.live_evaluations
        size_before, feasible_before = len(archive), len(archive.feasible())
        mean_before = self.optimizer.mean.clone()
        accounting = {p: {"generation_attempts": 0, "parse_failures": 0, "parsed_candidate_occurrences": 0, "oracle_submissions": 0, "new_oracle_evaluations": 0,
                          "cache_hits_from_this_run": 0, "cache_hits_from_initial_archive": 0, "feasible_occurrences": 0, "generation_seconds": 0.0,
                          "_distinct": set(), "_distinct_feasible": set()} for p in PHASES}
        provenance = {p: {side: {"reward_sum": 0.0, "improving_occurrences": 0, "_improving": set()} for side in ("known_before_round", "first_discovered_this_round")}
                      for p in PHASES}

        # ---- the round's training prompts: fixed until the round is over
        chosen, selection = select_training_prompts(archive.pool_feasible(), archive.feasible(), s.train_prompts, s.seed("selection", t))
        prompts = prompt_records(chosen, archive.feasible())
        selection.update(pool_round=archive.pool_round, pool_size=len(archive.pool), prompts_sha256=prompts_digest(prompts),
                         sequences=[p["sequence"] for p in prompts], fitness=[p["fitness"] for p in prompts])

        # ---- A: the mean model before the update
        row_a = self._evaluate(t, "A", "mean_before", prompts, s.mean_candidates, s.seed("mean", t))
        self._stage(row_a, prompts, accounting["A"], provenance["A"])

        # ---- B: the population, every direction, both signs, the same prompts and decoding seed
        directions, plus, minus = [], [], []
        for i in range(s.directions):
            eps = self.distribution.direction(self.space.dimension, s.direction_seed_of(t, i))
            directions.append(eps)
            for sign, source, rewards in ((1, "es_plus", plus), (-1, "es_minus", minus)):
                row = self._evaluate(t, "B", source, prompts, s.train_candidates, s.seed("population", t), direction=i, sign=sign,
                                     z=mean_before + sign * self.distribution.offset(eps))
                self._stage(row, prompts, accounting["B"], provenance["B"])
                rewards.append(mean_positive_improvement(row, prompts))

        # ---- C: gradient estimate and update of the mean
        differences = [p - m for p, m in zip(plus, minus)]
        gradient = self.distribution.gradient(torch.stack(directions), differences)
        update = commit_update(self.space, self.optimizer, gradient)  # raises on a nonfinite gradient; a zero gradient is a recorded no-op
        diagnostic = self.diagnostic(self.model) if self.diagnostic is not None else None

        # ---- D: the updated mean on the same prompts, same decoding seed as A
        row_d = self._evaluate(t, "D", "mean_after", prompts, s.mean_candidates, s.seed("mean", t))
        self._stage(row_d, prompts, accounting["D"], provenance["D"])

        # ---- E: one generation step from the fittest known sequences, with the updated mean
        known = archive.feasible(provisional=True)  # the archive and this round's outputs of A, B and D
        elites, elite_selection = select_elites(known, s.elite_prompts, s.seed("elite_selection", t))
        elite_prompts = prompt_records(elites, known)
        elite_selection.update(prompts_sha256=prompts_digest(elite_prompts), sequences=[p["sequence"] for p in elite_prompts], fitness=[p["fitness"] for p in elite_prompts],
                               from_this_round=sum(tuple(p["sequence"]) not in archive for p in elite_prompts))
        row_e = self._evaluate(t, "E", "elite", elite_prompts, s.elite_candidates, s.seed("elite", t))
        self._stage(row_e, elite_prompts, accounting["E"], provenance["E"])

        # ---- the round is complete: commit, pool, incumbent
        if not self.space.is_at_committed() or not torch.equal(self.space.get_coordinates(), self.optimizer.mean):
            raise RuntimeError("the model is not at the committed mean at the end of the round")
        occurrences = archive.commit_round(t)
        best = archive.best()
        for p in PHASES:
            a = accounting[p]
            a["distinct_scored_outputs"], a["distinct_feasible_outputs"] = len(a.pop("_distinct")), len(a.pop("_distinct_feasible"))
            a["cache_hits"] = a["cache_hits_from_this_run"] + a["cache_hits_from_initial_archive"]
            for side in provenance[p].values():
                side["distinct_improving_sequences"] = len(side.pop("_improving"))
        scheduled = s.attempts_per_round()
        if any(accounting[p]["generation_attempts"] != scheduled[p] for p in PHASES):
            raise RuntimeError("a phase did not make its scheduled number of generation attempts")
        total = {name: sum(accounting[p][name] for p in PHASES) for name in accounting["A"] if name not in ("distinct_scored_outputs", "distinct_feasible_outputs")}
        total["distinct_scored_outputs"] = len(archive.pool)
        total["distinct_feasible_outputs"] = len(archive.pool_feasible())
        d = np.asarray(differences)
        summary = {
            "round": t,
            "prompt_selection": selection,
            "mean_before": policy_metrics(row_a, prompts),
            "population": {
                "directions": s.directions, "direction_seeds": [s.direction_seed_of(t, i) for i in range(s.directions)], "decoding_seed": s.seed("population", t),
                "reward_plus": plus, "reward_minus": minus, "differences": differences, "mean_reward": float(np.mean(plus + minus)),
                "rms_difference": float(np.sqrt(np.mean(d**2))), "nonzero_differences": int((d != 0).sum()),
                "feasible_rate": accounting["B"]["feasible_occurrences"] / accounting["B"]["generation_attempts"],
                "parse_rate": accounting["B"]["parsed_candidate_occurrences"] / accounting["B"]["generation_attempts"],
            },
            "update": update,
            "z": self.optimizer.mean.tolist(),
            "diagnostic_after_update": diagnostic,
            "mean_after": policy_metrics(row_d, prompts),
            "change_after_minus_before": paired_change(row_a, row_d, prompts),
            "mean_decoding_seed": s.seed("mean", t),
            "elite": {"selection": elite_selection, "decoding_seed": s.seed("elite", t), **policy_metrics(row_e, elite_prompts)},
            "accounting": {**accounting, "round": total},
            "reward_provenance": provenance,
            "archive": {
                "size_before_round": size_before, "feasible_before_round": feasible_before, "size": len(archive), "feasible": len(archive.feasible()),
                "new_sequences": len(archive) - size_before, "new_feasible_sequences": len(archive.feasible()) - feasible_before,
                "latest_pool_size": len(archive.pool), "latest_pool_feasible": len(archive.pool_feasible()),
                "best_fitness": best.fitness, "best_sequence": list(best.sequence), "best_first_round": best.first_round, "best_first_source": best.first_source,
            },
            "evaluations": {"total": 3 + 2 * s.directions, "generated_now": self.live_evaluations - live_before},
            "wall_seconds_this_process": round(time.perf_counter() - started, 2),
        }
        saved = self._saved.get(t)
        if saved is not None and not np.allclose(saved["z"], summary["z"], rtol=0.0, atol=1e-12):
            raise RuntimeError(f"replaying the log did not reproduce the saved mean of round {t}")
        self.summaries.append(summary)
        _write_atomic(self.out_dir / "occurrences" / f"round_{t:02d}.jsonl", "".join(json.dumps(r) + "\n" for r in occurrences))
        _write_atomic(self.out_dir / "archive.jsonl", "".join(json.dumps(r) + "\n" for r in archive.rows()))
        _write_atomic(self.out_dir / "checkpoint" / "state.json", json.dumps({"round": t, "optimizer": self.optimizer.state_dict()}, allow_nan=False) + "\n")
        _write_atomic(self.out_dir / "checkpoint" / "rounds.json", json.dumps(self.summaries, indent=1, allow_nan=False) + "\n")
        a, c = summary["mean_before"], summary["change_after_minus_before"]
        self.log(f"round {t}/{s.rounds}: best {best.fitness:.6g}; mean positive improvement {a['mean_positive_improvement']:.3g} -> "
                 f"{summary['mean_after']['mean_positive_improvement']:.3g} ({c['mean_positive_improvement']:+.3g}); new oracle evaluations {total['new_oracle_evaluations']:,}; "
                 f"pool {len(archive.pool):,} ({len(archive.pool_feasible()):,} feasible); archive {len(archive):,}")
        return summary

    def run(self) -> list[dict[str, Any]]:
        """Every round that is not done yet, in order. Returns the summaries of all rounds."""
        for t in range(len(self.summaries) + 1, self.settings.rounds + 1):
            self.run_round(t)
        return self.summaries


def totals(summaries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Accounting summed over rounds, by phase and overall."""
    names = ("generation_attempts", "parse_failures", "parsed_candidate_occurrences", "oracle_submissions", "cache_hits", "cache_hits_from_this_run",
             "cache_hits_from_initial_archive", "new_oracle_evaluations", "feasible_occurrences", "generation_seconds")
    return {scope: {name: sum(r["accounting"][scope][name] for r in summaries) for name in names} for scope in (*PHASES, "round")}


def settings_dict(settings: IterativeSettings) -> dict[str, Any]:
    return asdict(settings)
