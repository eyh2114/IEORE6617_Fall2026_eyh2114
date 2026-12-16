"""Iterative ES with sequence provenance and matched controls (M4D-V2): the round loop of three arms.

One loop, three arms (``V2Settings.arm``), with the same scheduled generation
workload and the same archive loop:

``es``            iterative isotropic ES: the mean moves by the normalized antithetic gradient every round;
``fixed_center``  the same Gaussian population (directions, scale, prompts, decoding seeds) around ``z = 0``;
                  the gradient is computed and recorded and never applied;
``frozen``        no perturbation at all: the population phase is the same number of evaluations of the SFT
                  model, each with its own decoding seed (one common seed would repeat one sample 64 times).

A round, with ``z`` the committed mean (``z = 0`` throughout in the two control arms):

panel  The training prompts, fixed for the round. Round 1: uniformly from the feasible initial archive, the
       same in every arm. Later rounds: the mixed cohort panel (``panels.select_cohort_panel``) over the
       collections of the round before.
A      The mean on the panel (training temperature, ``mean`` seed).
B      The population on the same panel, in the same order: both signs of every direction under one common
       decoding seed, or the frozen arm's equal-volume sampling. ``J`` of a model is its mean positive
       improvement over all scheduled attempts.
C      ``g = sum_i (J_i+ - J_i-) eps_i / (2 m sigma)``. Arm ``es`` moves the mean by ``update_rms * g / rms(g)``;
       a zero gradient is a recorded no-op, a nonfinite one stops the run. The cohort decomposition of ``g``
       (``cohorts.gradient_diagnostics``) is recorded for the two Gaussian arms.
D      The committed mean on the panel under A's decoding seed: a paired, in-batch diagnostic.
T      The committed mean on the panel at the search temperature (after the update only): does the change
       carry over to the temperature the refinement samples at.
F      Elite seeds: ``search.seeds`` ``cumulative_diverse`` over the archive and this round's scored outputs
       of A, B, D and T (staged; the archive itself is committed once, at the end of the round).
G      Oracle-free refinement from the seeds with the committed mean (``search.refinement.refine``): greedy and
       sampled trajectories, the next parent chosen by the model's own likelihood. No oracle call is made.
H      Acquisition: up to ``acquisition_candidates`` distinct parseable candidates, chosen by seeded priority
       (``search.candidate_selection``), scored in one call (``search.acquisition``). Unselected candidates get
       no label and enter no archive.
I      Commit: the round's collections, the archive with provenance, the state.

Reward evaluations (A, B, D, T) go through ``evaluator.evaluate_model`` and nothing else; refinement and
acquisition go through the search modules the MargE runs use.

Files in ``out_dir``: ``evals.jsonl`` (every reward evaluation, appended), ``archive.jsonl`` (the cumulative
archive with provenance), ``checkpoint/rounds.json`` and ``checkpoint/state.json``, and per round
``rounds/round_NN/``: ``panel.json``, ``training.json`` (per-prompt rewards and gradients), ``elite_seeds.json``,
``refinement.jsonl`` (every refinement attempt; no fitness), ``refinement_meta.json``, ``refinement_pool.jsonl``
(the distinct candidates and which were selected), ``refinement_scores.jsonl`` (the labels of the selected),
``occurrences.jsonl`` (every scored occurrence), ``collections.json`` (the round's collections by sequence id)
and ``timing.json``.

Resume. Reward evaluations are replayed from ``evals.jsonl``; a finished refinement and a finished acquisition
are read back from their files; everything else is a deterministic function of the settings and those. A resumed
run recomputes every completed round and compares the mean and the hashes of the round's files with the saved
ones. ``stop_after=(round, phase)`` ends the run on purpose after a phase (``Stopped``), to test this.

Resume on another machine. The updates are float64 arithmetic on the CPU, and a sum or a norm can round
differently on another machine (another vector width, another library version): a replayed mean then differs
from the saved one in the last bits. The checkpoint is the state of the run. Where a replayed round differs
from its saved record by rounding only (``RESTORE_TOLERANCE``), the saved mean is put in place of the
recomputed one, the round's training record stays on disk as it was written, and the saved summary keeps its
numbers; a larger difference stops the run as before. On the machine that wrote the rounds the replay
reproduces them bit for bit and none of this is done. ``restored`` names the rounds it was done for.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, ClassVar, Mapping, Sequence

import numpy as np
import torch

from ..search.acquisition import acquire
from ..search.candidate_selection import select_candidates
from ..search.refinement import DecodingMode, RefinementSettings, hamming, refine
from ..search.seeds import DIVERSE_SELECTOR_VERSION, choose_seeds
from . import cohorts as cohort_math
from .archive import select_training_prompts
from .evaluator import DecodingConfig, evaluate_model, evaluation_context
from .iterative import REWARD, SEED_DERIVATION, SEED_STREAMS, _write_atomic, derive_seed, gains, mean_positive_improvement, paired_change, policy_metrics, prompt_records, prompts_digest, read_log
from .optimizer import IsotropicGaussian, SearchOptimizer, UpdateSettings, commit_update
from .panels import COHORTS, PANEL_VERSION, select_cohort_panel
from .provenance import ProvenanceArchive, sequence_id
from .rewards import positive_improvement
from .sampling import generate_texts

ARMS = ("es", "fixed_center", "frozen")
#: Substreams of the master seed. The first six are those of ``iterative.SEED_STREAMS`` (a shared stream gives the same seed); never reorder, only append.
V2_SEED_STREAMS = SEED_STREAMS + ("cohort_selection", "frozen_population", "transfer", "diverse_seed_selection", "refinement_decoding", "candidate_selection")
PHASES = {"A": "mean before the update", "B": "population", "D": "mean after the update", "T": "mean at the search temperature", "G": "refinement (no oracle)",
          "H": "refinement acquisition"}
REWARD_PHASES = ("A", "B", "D", "T")
#: Where a run can be stopped on purpose: after a phase, or after the round's commit (I).
STOP_POINTS = ("A", "B", "D", "T", "G", "H", "I")
SEED_POLICY = "cumulative_diverse"
SELECTION_METHOD = "priority"
CONTINUATION = "max_likelihood"
#: Per-round files whose hashes are recorded with the round and compared when it is replayed.
ROUND_FILES = ("panel.json", "training.json", "elite_seeds.json", "refinement.jsonl", "refinement_meta.json", "refinement_pool.jsonl", "refinement_scores.jsonl",
               "occurrences.jsonl", "collections.json")
ADDITIVE = ("generation_attempts", "parse_failures", "parsed_candidate_occurrences", "oracle_submissions", "new_oracle_evaluations", "cache_hits",
            "cache_hits_from_this_run", "cache_hits_from_initial_archive", "feasible_occurrences", "generation_seconds", "rescoring_seconds", "scoring_seconds")


class Stopped(Exception):
    """The run was stopped on purpose after a phase (``stop_after``)."""


@dataclass(frozen=True)
class V2Settings:
    """The fixed hyperparameters of one arm. Every seed is a substream of ``master_seed`` (``V2_SEED_STREAMS``)."""

    arm: str
    rounds: int
    population_evaluations: int  # perturbed models per round (two per direction), or the frozen arm's samples
    sigma: "float | None"  # None in the frozen arm
    update_rms: "float | None"  # None in the frozen arm; recorded and not applied in the fixed-center arm
    train_prompts: int
    quotas: tuple[int, int, int]  # of the R, E and H cohorts, from round 2 on
    train_candidates: int  # per prompt, per population evaluation
    mean_candidates: int  # per prompt, phases A and D
    transfer_candidates: int  # per prompt, phase T
    train_temperature: float  # phases A, B and D
    transfer_temperature: float  # phase T
    elite_seeds: int
    refinement_depth: int
    refinement_samples: int  # per step and sampled trajectory
    refinement_temperatures: tuple[float, ...]
    refinement_greedy: bool
    acquisition_candidates: int  # distinct refinement candidates scored per round, at most
    max_new_tokens: int
    batch_prompts: int
    score_batch: int
    master_seed: int

    #: The substreams of the master seed, in their fixed order (a later loop appends its own).
    STREAMS: ClassVar[tuple[str, ...]] = V2_SEED_STREAMS

    def __post_init__(self) -> None:
        if self.arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {self.arm!r}")
        for name in ("rounds", "population_evaluations", "train_prompts", "train_candidates", "mean_candidates", "transfer_candidates", "elite_seeds", "refinement_depth",
                     "refinement_samples", "acquisition_candidates", "max_new_tokens", "batch_prompts", "score_batch"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if self.population_evaluations % 2:
            raise ValueError("the population is an even number of evaluations: two per direction")
        if isinstance(self.master_seed, bool) or not isinstance(self.master_seed, int) or self.master_seed < 0:
            raise ValueError(f"master_seed must be a non-negative integer, got {self.master_seed!r}")
        if len(self.quotas) != 3 or any(isinstance(q, bool) or not isinstance(q, int) or q < 0 for q in self.quotas) or sum(self.quotas) != self.train_prompts:
            raise ValueError("the quotas of the R, E and H cohorts are three non-negative integers that add up to the number of training prompts")
        positive = ["train_temperature", "transfer_temperature"] + (["sigma", "update_rms"] if self.arm != "frozen" else [])
        for name in positive:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite, got {value!r}")
        if self.arm == "frozen" and (self.sigma is not None or self.update_rms is not None):
            raise ValueError("the frozen arm has no perturbation scale and no update")
        if not isinstance(self.refinement_greedy, bool) or (not self.refinement_greedy and not self.refinement_temperatures):
            raise ValueError("refinement needs greedy decoding or at least one temperature")
        self.refinement()  # validates temperatures and depth
        seeds = list(self.seed_schedule().values())
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"two substreams of master seed {self.master_seed} have the same seed; use another master seed")

    # ---- seeds

    @property
    def directions(self) -> int:
        return self.population_evaluations // 2

    def seed(self, kind: str, round: int, index: int = 0) -> int:
        if kind not in self.STREAMS:
            raise ValueError(f"unknown seed stream {kind!r}")
        return derive_seed(self.master_seed, kind, round, index, self.STREAMS)

    def refinement_seed(self, round: int) -> Callable[[int, int], int]:
        """The decoding seed of one refinement call: slot 0 is greedy, 1 + i the i-th temperature, whether or not greedy is on."""
        slots = ((0,) if self.refinement_greedy else ()) + tuple(1 + i for i in range(len(self.refinement_temperatures)))
        return lambda mode_index, depth: self.seed("refinement_decoding", round, 100 * slots[mode_index] + depth)

    def seed_schedule(self) -> dict[tuple, int]:
        """Every seed the run can use, by ``(stream, round, index)``."""
        out: dict[tuple, int] = {}
        for t in range(1, self.rounds + 1):
            for kind in ("mean", "transfer", "diverse_seed_selection", "candidate_selection"):
                out[(kind, t, 0)] = self.seed(kind, t)
            if t == 1:
                out[("selection", 1, 0)] = self.seed("selection", 1)
            else:
                out.update({("cohort_selection", t, i): self.seed("cohort_selection", t, i) for i in range(5)})
            if self.arm == "frozen":
                out.update({("frozen_population", t, i): self.seed("frozen_population", t, i) for i in range(self.population_evaluations)})
            else:
                out[("population", t, 0)] = self.seed("population", t)
                out.update({("direction", t, i): self.seed("direction", t, i) for i in range(self.directions)})
            fn = self.refinement_seed(t)
            for m in range(len(self.modes())):
                for depth in range(1, self.refinement_depth + 1):
                    out[("refinement_decoding", t, m, depth)] = fn(m, depth)
        return out

    # ---- refinement

    def modes(self) -> tuple[DecodingMode, ...]:
        greedy = (DecodingMode("greedy", None, 1),) if self.refinement_greedy else ()
        return greedy + tuple(DecodingMode(f"T{t:g}", t, self.refinement_samples) for t in self.refinement_temperatures)

    def refinement(self) -> RefinementSettings:
        return RefinementSettings(depth=self.refinement_depth, modes=self.modes(), continuation=CONTINUATION)

    # ---- schedule

    def attempts_per_round(self) -> dict[str, int]:
        """Scheduled generation attempts of one round, by phase."""
        return {"A": self.train_prompts * self.mean_candidates, "B": self.population_evaluations * self.train_prompts * self.train_candidates,
                "D": self.train_prompts * self.mean_candidates, "T": self.train_prompts * self.transfer_candidates,
                "G": self.refinement().attempts(self.elite_seeds)["total"]}

    def total_attempts(self) -> int:
        return self.rounds * sum(self.attempts_per_round().values())

    def oracle_upper_bound(self) -> int:
        """The most new evaluations the run can make: every attempt of A, B, D and T, and the acquisition allowance, in every round."""
        a = self.attempts_per_round()
        return self.rounds * (a["A"] + a["B"] + a["D"] + a["T"] + self.acquisition_candidates)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "quotas": list(self.quotas), "refinement_temperatures": list(self.refinement_temperatures)}

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "V2Settings":
        """From a run configuration (``configs/es/m4d_v2_*.json``). Refuses anything this loop does not implement."""
        arm = config["arm"]
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}")
        p, u, tr, g = config["perturbation"], config["update"], config["training"], config["generation"]
        me, te, rf, aq = config["mean_evaluation"], config["transfer_evaluation"], config["refinement"], config["acquisition"]
        if arm == "frozen":
            if p != {**p, "distribution": "none"} or set(p) - {"distribution", "evaluations", "note"} or u != {**u, "rule": "none"} or set(u) - {"rule", "note"}:
                raise ValueError("the frozen arm has perturbation.distribution 'none' with a number of evaluations, and update.rule 'none'")
            evaluations, sigma, rms = p["evaluations"], None, None
        else:
            if p["distribution"] != "isotropic_gaussian" or p["antithetic"] is not True:
                raise ValueError("only antithetic isotropic Gaussian perturbations are implemented")
            if u["rule"] != "normalized_gradient_ascent" or u["applied"] is not (arm == "es"):
                raise ValueError("the update is normalized gradient ascent, applied in arm 'es' and recorded without being applied in arm 'fixed_center'")
            evaluations, sigma, rms = 2 * p["directions"], p["sigma"], u["rms"]
        if tr["reward"] != REWARD:
            raise ValueError(f"the training reward is {REWARD}")
        panel = tr["panel"]
        if panel["policy"] != "cohort_mixed" or panel["round_one"] != "uniform_initial_archive" or set(panel["quotas"]) != set(COHORTS):
            raise ValueError("the training panel is the mixed cohort panel with quotas for R, E and H, and a uniform draw from the initial archive in round 1")
        if te["when"] != "after_update":
            raise ValueError("the transfer evaluation is made after the update only")
        if (rf["seed_policy"], rf["continuation"], aq["method"]) != (SEED_POLICY, CONTINUATION, SELECTION_METHOD):
            raise ValueError(f"refinement uses the seed policy {SEED_POLICY!r}, the continuation {CONTINUATION!r} and the selection method {SELECTION_METHOD!r}")
        if config["seed"]["derivation"] != SEED_DERIVATION or config["seed"]["streams"] != list(V2_SEED_STREAMS):
            raise ValueError(f"every seed is derived from seed.master by {SEED_DERIVATION!r} over the streams {V2_SEED_STREAMS}")
        if me["temperature"] != tr["temperature"]:
            raise ValueError("the mean evaluations before and after the update use the training temperature")
        for temperature in {tr["temperature"], te["temperature"]}:
            DecodingConfig(num_candidates=1, temperature=temperature, max_new_tokens=g["max_new_tokens"], batch_prompts=g["batch_prompts"], top_p=g["top_p"], top_k=g["top_k"],
                           precision=g["precision"])  # refuses an unsupported sampling scheme
        return cls(arm=arm, rounds=config["rounds"], population_evaluations=evaluations, sigma=sigma, update_rms=rms, train_prompts=tr["prompts"],
                   quotas=tuple(panel["quotas"][c] for c in COHORTS), train_candidates=tr["candidates_per_prompt"], mean_candidates=me["candidates_per_prompt"],
                   transfer_candidates=te["candidates_per_prompt"], train_temperature=tr["temperature"], transfer_temperature=te["temperature"], elite_seeds=rf["seeds"],
                   refinement_depth=rf["depth"], refinement_samples=rf["samples"], refinement_temperatures=tuple(rf["temperatures"]), refinement_greedy=rf["greedy"],
                   acquisition_candidates=aq["candidates"], max_new_tokens=g["max_new_tokens"], batch_prompts=g["batch_prompts"], score_batch=rf["score_batch"],
                   master_seed=config["seed"]["master"])


# ---------------------------------------------------------------- helpers


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def vector_sha256(z: torch.Tensor) -> str:
    """16 hex digits identifying a coordinate vector (float64 bytes)."""
    return hashlib.sha256(z.detach().cpu().to(torch.float64).numpy().tobytes()).hexdigest()[:16]


def write_json(path: Path, value: Any) -> None:
    _write_atomic(path, json.dumps(value, indent=1, allow_nan=False) + "\n")


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    _write_atomic(path, "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def prompt_table(row: Mapping[str, Any], prompts: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    """Per-prompt counts of one evaluation: attempts, summed reward, best reward, positive rewards, parsed, feasible and copied candidates."""
    k, n = row["candidates_per_prompt"], len(prompts)
    g = gains(row, prompts)
    parsed = np.array([s is not None for s in row["parsed"]], dtype=np.int64).reshape(n, k)
    feasible = np.array([f is not None for f in row["fitness"]], dtype=np.int64).reshape(n, k)
    copies = np.array([s is not None and s == prompts[i // k]["sequence"] for i, s in enumerate(row["parsed"])], dtype=np.int64).reshape(n, k)
    return {"evaluations": np.ones(n, dtype=np.int64), "attempts": np.full(n, k, dtype=np.int64), "reward_sum": g.sum(axis=1), "best_sum": g.max(axis=1),
            "positive": (g > 0).sum(axis=1), "parsed": parsed.sum(axis=1), "feasible": feasible.sum(axis=1), "copies": copies.sum(axis=1)}


def add_tables(tables: Sequence[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {name: np.sum([t[name] for t in tables], axis=0) for name in tables[0]}


def cohort_rewards(table: Mapping[str, np.ndarray], cohorts: Sequence[str]) -> dict[str, Any]:
    """Reward and behaviour statistics of a (summed) prompt table, for all prompts and by cohort. Rates are over scheduled attempts."""
    labels = np.asarray(list(cohorts))
    out = {}
    for name in ("all", *COHORTS):
        index = np.arange(len(labels)) if name == "all" else np.flatnonzero(labels == name)
        if index.size == 0:
            out[name] = {"prompts": 0}
            continue
        attempts = int(table["attempts"][index].sum())
        out[name] = {
            "prompts": int(index.size), "attempts": attempts, "mean_positive_improvement": float(table["reward_sum"][index].sum() / attempts),
            "best_of_k_improvement": float(table["best_sum"][index].sum() / table["evaluations"][index].sum()),
            "positive_reward_frequency": float(table["positive"][index].sum() / attempts), "prompts_with_a_positive_reward": float((table["positive"][index] > 0).mean()),
            "parse_rate": float(table["parsed"][index].sum() / attempts), "feasible_rate": float(table["feasible"][index].sum() / attempts),
            "copy_rate": float(table["copies"][index].sum() / attempts),
        }
    return out


def describe_group(sequences: Sequence[Sequence[int]], fitness: Sequence[float]) -> dict[str, Any]:
    """Size, fitness distribution and Hamming diversity of a group of feasible sequences."""
    if not sequences:
        return {"count": 0}
    x = np.asarray(sequences, dtype=np.int64)
    f = np.asarray(fitness, dtype=np.float64)
    tiers: dict[str, int] = {}
    for value in sorted(set(f.tolist()), reverse=True):
        tiers[f"{value:g}"] = int((f == value).sum())
    out = {"count": len(sequences), "fitness_mean": float(f.mean()), "fitness_min": float(f.min()), "fitness_max": float(f.max()), "fitness_tiers": tiers,
           "mean_pairwise_hamming": None}
    count = len(sequences)
    if count > 1:  # pairs that differ at a position = (N^2 - sum of squared state counts) / 2: exact, without forming the pairs
        differing = sum(count**2 - int((np.bincount(x[:, j]) ** 2).sum()) for j in range(x.shape[1]))
        out["mean_pairwise_hamming"] = differing / (count * (count - 1))
    return out


def _new_accounting() -> dict[str, Any]:
    return {**{name: 0 for name in ADDITIVE if not name.endswith("seconds")}, "generation_seconds": 0.0, "rescoring_seconds": 0.0, "scoring_seconds": 0.0,
            "_parsed": set(), "_scored": set(), "_feasible": set(), "_novel_feasible": set()}


# ---------------------------------------------------------------- the loop


class IterativeESV2:
    """Runs the rounds of one arm. One object per run; see the module docstring.

    ``space`` must be at the SFT anchor and ``archive`` (a ``ProvenanceArchive``)
    at round 0. ``oracle`` is the arm's ``SeededOracle``. ``backend`` generates
    and scores for the refinement (``search.backend.ModelBackend`` on the same
    model object, so that it uses the committed mean); ``generate`` is the
    generation function of the reward evaluations. Tests replace both.
    ``diagnostic``, if given, is called with the model after phase C of every
    round and its result stored with the round.

    What a later loop (``iterative_v3``) replaces is kept apart: the class
    attributes below and the methods ``_choose_panel``, ``_before``,
    ``_population``, ``_update``, ``_after``, ``_extend`` and ``_state``.
    """

    PHASES = PHASES
    STOP_POINTS = STOP_POINTS
    #: Phases that score sequences, in the order their labels are acquired.
    FRONTIER_PHASES = ("A", "B", "D", "T", "H")
    #: The round's reward tables in the order they are written: the name, and the phase of the mean's evaluation (``None``: the population).
    TABLES = (("mean_before", "A"), ("population", None), ("mean_after", "D"), ("mean_transfer", "T"))
    ARCHIVE = ProvenanceArchive

    def __init__(self, model, tokenizer, space, oracle, archive: ProvenanceArchive, settings: V2Settings, out_dir: Path, *, backend,
                 generate: Callable = generate_texts, diagnostic: "Callable[[Any], dict] | None" = None, log: Callable[[str], None] = print,
                 stop_after: "tuple[int, str] | None" = None) -> None:
        if type(archive) is not self.ARCHIVE:
            raise ValueError(f"the archive must be a {self.ARCHIVE.__name__}")
        if archive.pool_round != 0 or archive.staged():
            raise ValueError("the archive must be the initial one: no round committed and nothing staged")
        if bool(space.get_coordinates().any()) or not space.is_restored():
            raise ValueError("the search space must be at the SFT anchor (zero coordinates)")
        if stop_after is not None and (not 1 <= stop_after[0] <= settings.rounds or stop_after[1] not in self.STOP_POINTS):
            raise ValueError(f"stop_after is (round, phase) with a phase of {self.STOP_POINTS}")
        self.model, self.tokenizer, self.space, self.oracle, self.archive, self.settings = model, tokenizer, space, oracle, archive, settings
        self.out_dir, self.backend = Path(out_dir), backend
        self.generate, self.diagnostic, self.log, self.stop_after = generate, diagnostic, log, stop_after
        self.arm = settings.arm
        self.distribution = IsotropicGaussian(settings.sigma) if self.arm != "frozen" else None
        self.optimizer = SearchOptimizer(space.dimension, UpdateSettings(step_size=settings.update_rms, normalize=True)) if self.arm != "frozen" else None
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "rounds").mkdir(exist_ok=True)
        (self.out_dir / "checkpoint").mkdir(exist_ok=True)
        self.log_path = self.out_dir / "evals.jsonl"
        self._logged = {self._key(r): r for r in read_log(self.log_path)}
        rounds_path = self.out_dir / "checkpoint" / "rounds.json"
        self._saved = {r["round"]: r for r in json.loads(rounds_path.read_text(encoding="utf-8"))} if rounds_path.exists() else {}
        self.summaries: list[dict[str, Any]] = []
        self.live = {"evaluations": 0, "refinements": 0, "acquisitions": 0}  # what this process generated or scored itself (the rest was replayed)
        self.restored: dict[int, dict[str, Any]] = {}  # replayed rounds whose saved state was kept where the recomputed one differed by rounding (another machine)

    @staticmethod
    def _key(row: Mapping[str, Any]) -> tuple:
        return (row["round"], row["phase"], row["index"])

    def mean(self) -> torch.Tensor:
        return self.optimizer.mean.clone() if self.optimizer is not None else self.space.initial_coordinates()

    def _folder(self, t: int) -> Path:
        folder = self.out_dir / "rounds" / f"round_{t:02d}"
        folder.mkdir(exist_ok=True)
        return folder

    def _done(self, t: int, phase: str) -> None:
        if self.stop_after == (t, phase):
            raise Stopped(f"stopped on purpose after round {t}, phase {phase}")

    # ---------------------------------------------------------------- reward evaluations

    def _evaluate(self, t: int, phase: str, source: str, prompts: list[dict], k: int, seed: int, temperature: float, *, index: int = 0,
                  direction: "int | None" = None, sign: "int | None" = None, z: "torch.Tensor | None" = None, extra: "Mapping[str, Any] | None" = None) -> dict[str, Any]:
        """One reward evaluation: from the log if it is there, otherwise generated, scored and logged. ``z`` is a temporary candidate; ``None`` is the committed mean.

        ``extra`` are further fields that identify the evaluation (a decoding replicate); they are stored with the row and in the oracle's context.
        """
        key, digest, extra = (t, phase, index), prompts_digest(prompts), dict(extra or {})
        row = self._logged.get(key)
        if row is not None:
            if (row["prompts_sha256"], row["decoding_seed"], row["candidates_per_prompt"], row["source"], row["temperature"], row["direction"], row["sign"]) != (
                    digest, seed, k, source, temperature, direction, sign) or any(row.get(name) != value for name, value in extra.items()):
                raise RuntimeError(f"the logged evaluation {key} was made with other prompts or settings; the log does not belong to this run")
            return row
        s = self.settings
        self._unit_starts("evaluation", t, phase, index, attempts=k * len(prompts))
        decoding = DecodingConfig(num_candidates=k, temperature=temperature, max_new_tokens=s.max_new_tokens, batch_prompts=s.batch_prompts)
        context = evaluation_context(source, iteration=t, direction=direction, sign=sign, phase=phase, decoding_seed=seed, arm=self.arm, index=index, **extra)
        if z is None:
            result = evaluate_model(self.model, self.tokenizer, prompts, decoding, seed, self.oracle, context, generate=self.generate)
        else:
            with self.space.candidate(z):  # the committed mean is put back even if generation or scoring raises
                result = evaluate_model(self.model, self.tokenizer, prompts, decoding, seed, self.oracle, context, generate=self.generate)
        row = {"round": t, "phase": phase, "source": source, "index": index, "direction": direction, "sign": sign, **extra, "decoding_seed": seed, "temperature": temperature,
               "candidates_per_prompt": k, "prompts_sha256": digest, "mean_z_sha256": vector_sha256(self.mean()), **result.to_row(),
               "scoring_seconds": round(result.accounting["scoring_seconds"], 4), "cache_hit": [c.cache_hit for c in result.candidates]}
        with self.log_path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self._logged[key] = row
        self.live["evaluations"] += 1
        self._unit_done("evaluation", t, phase, index)
        return row

    def _unit_starts(self, kind: str, t: int, phase: str, index: int, *, attempts: int = 0, submissions: int = 0) -> None:
        """Called before this process generates or scores a unit of work (an evaluation, a refinement, an acquisition). A later loop journals it and may stop here."""

    def _unit_done(self, kind: str, t: int, phase: str, index: int) -> None:
        """Called when a unit of work this process made is on disk."""

    def _selectable(self, sequences: Mapping[tuple[int, ...], Any]) -> Mapping[tuple[int, ...], Any]:
        """The sequences that may be chosen as a training prompt or an elite seed: all of them, unless a later loop holds some back."""
        return sequences

    def _gradient_prompts(self, chosen: Sequence[tuple[int, ...]]) -> Sequence[tuple[int, ...]]:
        """The prompts of the panel that are counted as training prompts: all of them, unless a later loop trains on a part of its panel."""
        return chosen

    def _decoding_record(self, t: int) -> dict[str, Any]:
        s = self.settings
        return {"mean_seed": s.seed("mean", t), "transfer_seed": s.seed("transfer", t), "train_temperature": s.train_temperature, "transfer_temperature": s.transfer_temperature}

    def _cohort_rewards(self, tables: Mapping[str, Mapping[str, np.ndarray]], cohorts: Sequence[str]) -> dict[str, Any]:
        return {name: cohort_rewards(tables[name], cohorts) for name, _ in self.TABLES}

    def _reward_evaluations(self) -> int:
        """The reward evaluations of one round: the mean's, and the population's."""
        return len(self.TABLES) - 1 + self.settings.population_evaluations

    def _stage(self, row: Mapping[str, Any], prompts: list[dict], cohorts: Sequence[str], acc: dict, offset: int = 0) -> None:
        """Stage the scored outputs of one reward evaluation and add to its phase's accounting. ``offset``: the panel position of the evaluation's first prompt (a chunk of a panel)."""
        k = row["candidates_per_prompt"]
        acc["generation_seconds"] += row["seconds"]
        acc["scoring_seconds"] += row["scoring_seconds"]
        for i, (sequence, fitness, hit) in enumerate(zip(row["parsed"], row["fitness"], row["cache_hit"])):
            acc["generation_attempts"] += 1
            if sequence is None:  # never reaches the oracle or the archive; stays in the attempts and in every reward denominator
                acc["parse_failures"] += 1
                continue
            prompt = prompts[i // k]
            record = self.archive.stage(round=row["round"], source=row["source"], sequence=sequence, fitness=fitness, new_evaluation=hit is False,
                                        parent=prompt["sequence"], parent_fitness=prompt["fitness"], prompt_index=offset + i // k, sample=i % k, direction=row["direction"],
                                        sign=row["sign"], decoding_seed=row["decoding_seed"], root_seed=prompt["sequence"],
                                        detail={"evaluation_index": row["index"], "temperature": row["temperature"], "prompt_cohort": cohorts[i // k],
                                                "root_fitness": prompt["fitness"], "reward": positive_improvement(prompt["fitness"], fitness),
                                                "hamming_to_root": hamming(sequence, prompt["sequence"]), **({"replicate": row["replicate"]} if "replicate" in row else {})})
            self._count(acc, record)

    @staticmethod
    def _count(acc: dict, record: Mapping[str, Any]) -> None:
        key = tuple(record["sequence"])
        if record["source"] != "refinement":  # a refinement record is a selected distinct candidate, not a generated occurrence
            acc["parsed_candidate_occurrences"] += 1
        acc["oracle_submissions"] += 1
        acc[{"new": "new_oracle_evaluations", "run_cache": "cache_hits_from_this_run", "initial_archive": "cache_hits_from_initial_archive"}[record["label"]]] += 1
        acc["_parsed"].add(key)
        acc["_scored"].add(key)
        if record["feasible"]:
            acc["feasible_occurrences"] += 1
            acc["_feasible"].add(key)
            if not record["known_before_round"]:
                acc["_novel_feasible"].add(key)

    # ---------------------------------------------------------------- one round

    def _choose_panel(self, t: int) -> tuple[list[tuple[int, ...]], dict[str, Any], dict[str, dict], dict[str, Any]]:
        """The round's training prompts: the sequences, the record of the draw, the cohorts they were drawn from, and further fields of the panel's record."""
        s, archive = self.settings, self.archive
        feasible = archive.feasible()
        if t == 1:
            chosen, info = select_training_prompts(feasible, feasible, s.train_prompts, s.seed("selection", 1))
            info = {"policy": "uniform_initial_archive", "version": PANEL_VERSION, "seed": info["seed"], "requested": {"H": s.train_prompts},
                    "eligible": {"R": 0, "E": 0, "H": len(feasible)}, "realized": {"R": 0, "E": 0, "H": s.train_prompts},
                    "drawn": {"R": 0, "E": 0, "H": s.train_prompts, "fallback_latest": 0, "fallback_history": 0}, "fallback_used": False,
                    "cohort": ["H"] * s.train_prompts, "drawn_as": ["H"] * s.train_prompts}
            eligible = {"R": {}, "E": {}, "H": feasible}
        else:
            eligible = archive.cohorts()
            chosen, info = select_cohort_panel(eligible, dict(zip(COHORTS, s.quotas)), lambda i: s.seed("cohort_selection", t, i))
        return chosen, info, eligible, {}

    def _panel(self, t: int) -> tuple[list[dict], dict[str, Any]]:
        archive = self.archive
        chosen, info, eligible, extra = self._choose_panel(t)
        prompts = prompt_records(chosen, archive.feasible())
        archive.note_training_prompts(self._gradient_prompts(chosen))
        panel = {
            "round": t, **info, "prompts_sha256": prompts_digest(prompts), "sequences": [p["sequence"] for p in prompts], "ids": [sequence_id(p["sequence"]) for p in prompts],
            "fitness": [p["fitness"] for p in prompts],
            "first_round": [archive.entries[c].first_round for c in chosen], "first_source": [archive.entries[c].first_source for c in chosen],
            "previous_round_memberships": [list(archive.meta[c]["memberships"].get(t - 1, [])) for c in chosen],
            "eligible_cohorts": {name: describe_group(sorted(eligible[name]), [eligible[name][k] for k in sorted(eligible[name])]) for name in COHORTS},
            "sampled_cohorts": {name: describe_group([p["sequence"] for p, c in zip(prompts, info["cohort"]) if c == name],
                                                     [p["fitness"] for p, c in zip(prompts, info["cohort"]) if c == name]) for name in COHORTS},
            **extra,
        }
        write_json(self._folder(t) / "panel.json", panel)
        return prompts, panel

    def _elite(self, t: int) -> tuple[list[tuple[int, ...]], dict[str, Any]]:
        s, archive = self.settings, self.archive
        known = self._selectable(archive.feasible(provisional=True))  # the archive and this round's scored outputs of A, B, D and T
        seeds, info = choose_seeds(SEED_POLICY, self._selectable(archive.pool_feasible()), known, s.elite_seeds, s.seed("diverse_seed_selection", t))
        staged = archive.staged_sources()
        classes = []
        for seed in seeds:
            if seed in archive:
                entry, meta = archive.entries[seed], archive.meta[seed]
                classes.append({"category": "initial_ga" if entry.first_round == 0 else "earlier_round", "first_round": entry.first_round, "first_source": entry.first_source,
                                "first_phase": meta["first_phase"], "age_rounds": t - entry.first_round, "cohort_before_round": archive.cohort_of(seed),
                                "previous_round_memberships": list(meta["memberships"].get(t - 1, [])), "current_round_memberships": staged.get(seed, [])})
            else:  # scored for the first time in this round's ES stage: a category of its own, never counted as an older sequence
                sources = staged[seed]
                classes.append({"category": "current_round_es_stage", "first_round": t, "first_source": sources[0], "first_phase": archive.phase_of[sources[0]], "age_rounds": 0,
                                "cohort_before_round": None, "previous_round_memberships": [], "current_round_memberships": sources})
        archive.note_elite_seeds(seeds)
        fitness = [known[seed] for seed in seeds]
        by_category = {c: sum(x["category"] == c for x in classes) for c in ("initial_ga", "earlier_round", "current_round_es_stage")}
        by_source: dict[str, int] = {}
        for x in classes:
            by_source[x["first_source"]] = by_source.get(x["first_source"], 0) + 1
        elite = {"round": t, "selection": {**info, "selector_version": DIVERSE_SELECTOR_VERSION}, "sequences": [list(seed) for seed in seeds],
                 "ids": [sequence_id(seed) for seed in seeds], "fitness": fitness, "classification": classes, "by_category": by_category, "by_first_source": by_source,
                 "group": describe_group([list(seed) for seed in seeds], fitness)}
        write_json(self._folder(t) / "elite_seeds.json", elite)
        return seeds, elite

    def _refine(self, t: int, seeds: Sequence[tuple[int, ...]]) -> tuple[list[dict], dict[str, Any], dict[str, float]]:
        """The round's refinement: read back if it is on disk, otherwise run (no oracle call) and written."""
        s, folder = self.settings, self._folder(t)
        identity = {"round": t, "arm": self.arm, "seeds_sha256": hashlib.sha256(json.dumps([list(x) for x in seeds], separators=(",", ":")).encode()).hexdigest(),
                    "mean_z_sha256": vector_sha256(self.mean()), "settings": s.refinement().to_dict()}
        meta_path, occ_path, timing_path = folder / "refinement_meta.json", folder / "refinement.jsonl", folder / "timing.json"
        if meta_path.exists() and occ_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if {k: meta[k] for k in identity} != json.loads(json.dumps(identity)):
                raise RuntimeError(f"the stored refinement of round {t} was made from other seeds, another mean or other settings; it does not belong to this run")
            timing = json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.exists() else {}
            return read_jsonl(occ_path), meta, {"refinement_generation_seconds": 0.0, "refinement_rescoring_seconds": 0.0, **timing}
        self._unit_starts("refinement", t, "G", 0, attempts=s.refinement().attempts(len(seeds))["total"])
        before = self.oracle.counters()
        result = refine(seeds, s.refinement(), self.backend, s.refinement_seed(t), context={"arm": self.arm, "round": t, "model": "mean", "mean_z_sha256": identity["mean_z_sha256"]})
        if self.oracle.counters() != before:
            raise RuntimeError("the refinement reached the oracle")
        if not self.space.is_at_committed():
            raise RuntimeError("the model is not at the committed mean after the refinement")
        meta = {**identity, "attempts": result.attempts, "parsed": len(result.parsed()), "decoding_seeds": {f"{m.name}:{d}": s.refinement_seed(t)(i, d)
                                                                                                         for i, m in enumerate(s.modes()) for d in range(1, s.refinement_depth + 1)},
                "steps": result.steps, "trajectories": result.trajectories}
        timing = {"refinement_generation_seconds": round(result.generation_seconds, 4), "refinement_rescoring_seconds": round(result.rescoring_seconds, 4)}
        write_json(timing_path, timing)
        write_json(meta_path, meta)
        write_jsonl(occ_path, result.occurrences)  # written last: its presence, with the record beside it, marks the refinement as done
        self.live["refinements"] += 1
        self._unit_done("refinement", t, "G", 0)
        return result.occurrences, json.loads(json.dumps(meta)), timing

    def _acquire(self, t: int, occurrences: list[dict], timing: dict[str, float]) -> tuple[Any, list[dict]]:
        """Select the candidates to score and score them; the labels are read back if they are on disk."""
        s, folder = self.settings, self._folder(t)
        selection = select_candidates(occurrences, s.acquisition_candidates, s.seed("candidate_selection", t), method=SELECTION_METHOD)
        write_jsonl(folder / "refinement_pool.jsonl", [{"id": sequence_id(e["sequence"]), **e} for e in selection.pool])
        path = folder / "refinement_scores.jsonl"
        if path.exists():  # written in one piece when the acquisition was done
            rows = read_jsonl(path)
            if [tuple(r["sequence"]) for r in rows] != selection.selected:
                raise RuntimeError(f"the stored labels of round {t} are not those of the selected candidates; they do not belong to this run")
            timing.setdefault("acquisition_scoring_seconds", 0.0)
            return selection, rows
        self._unit_starts("acquisition", t, "H", 0, submissions=len(selection.selected))
        started = time.perf_counter()
        rows, _ = acquire(self.oracle, selection.selected, context=self._acquisition_context(t))
        timing["acquisition_scoring_seconds"] = round(time.perf_counter() - started, 4)
        write_jsonl(path, rows)
        write_json(folder / "timing.json", timing)
        self.live["acquisitions"] += 1
        self._unit_done("acquisition", t, "H", 0)
        return selection, rows

    def _acquisition_context(self, t: int) -> dict[str, Any]:
        return {"model": "refinement", "iteration": t, "phase": "H", "arm": self.arm}

    def _mean_evaluation(self, t: int, phase: str, source: str, prompts: list[dict], cohorts: Sequence[str], acc: dict, seed_stream: str, temperature: float,
                         candidates: int) -> dict[str, Any]:
        """One reward evaluation of the committed mean on the panel: evaluated (or replayed), staged, and the phase closed."""
        row = self._evaluate(t, phase, source, prompts, candidates, self.settings.seed(seed_stream, t), temperature)
        self._stage(row, prompts, cohorts, acc[phase])
        self._done(t, phase)
        return row

    def _before(self, t: int, prompts: list[dict], cohorts: Sequence[str], acc: dict) -> dict[str, dict]:
        """The mean before the update, by phase. A: on the panel at the training temperature."""
        s = self.settings
        return {"A": self._mean_evaluation(t, "A", "mean_before", prompts, cohorts, acc, "mean", s.train_temperature, s.mean_candidates)}

    def _after(self, t: int, prompts: list[dict], cohorts: Sequence[str], acc: dict) -> dict[str, dict]:
        """The committed mean after the update, by phase. D: on the same prompts under A's decoding seed; T: at the search temperature."""
        s = self.settings
        return {"D": self._mean_evaluation(t, "D", "mean_after", prompts, cohorts, acc, "mean", s.train_temperature, s.mean_candidates),
                "T": self._mean_evaluation(t, "T", "mean_transfer", prompts, cohorts, acc, "transfer", s.transfer_temperature, s.transfer_candidates)}

    def _population(self, t: int, prompts: list[dict], cohorts: Sequence[str], acc: dict, mean_before: torch.Tensor) -> dict[str, Any]:
        """Phase B: the population (both signs of every direction under one decoding seed), or the frozen arm's equal-volume sampling."""
        s, arm = self.settings, self.arm
        tables, rewards = [], []
        directions, plus, minus, prompt_plus, prompt_minus = [], [], [], [], []
        if arm == "frozen":
            for i in range(s.population_evaluations):
                row = self._evaluate(t, "B", "frozen_sample", prompts, s.train_candidates, s.seed("frozen_population", t, i), s.train_temperature, index=i)
                self._stage(row, prompts, cohorts, acc["B"])
                tables.append(prompt_table(row, prompts))
                rewards.append(mean_positive_improvement(row, prompts))
            seeds = [s.seed("frozen_population", t, i) for i in range(s.population_evaluations)]
        else:
            for i in range(s.directions):
                eps = self.distribution.direction(self.space.dimension, s.seed("direction", t, i))
                directions.append(eps)
                for sign, source, total, per_prompt in ((1, "es_plus", plus, prompt_plus), (-1, "es_minus", minus, prompt_minus)):
                    row = self._evaluate(t, "B", source, prompts, s.train_candidates, s.seed("population", t), s.train_temperature, index=2 * i + int(sign < 0),
                                         direction=i, sign=sign, z=mean_before + sign * self.distribution.offset(eps))
                    self._stage(row, prompts, cohorts, acc["B"])
                    table = prompt_table(row, prompts)
                    tables.append(table)
                    total.append(mean_positive_improvement(row, prompts))
                    per_prompt.append((table["reward_sum"] / table["attempts"]).tolist())
            rewards = plus + minus
            seeds = [s.seed("population", t)]
        return {"tables": tables, "rewards": rewards, "decoding_seeds": seeds, "directions": directions, "plus": plus, "minus": minus, "prompt_plus": prompt_plus,
                "prompt_minus": prompt_minus}

    def _apply(self, gradient: torch.Tensor) -> dict[str, Any]:
        """Phase C for a Gaussian arm: arm ``es`` moves the mean along ``gradient``, arm ``fixed_center`` records what the update would have been."""
        s, arm = self.settings, self.arm
        if not torch.isfinite(gradient).all():
            raise ValueError("the gradient estimate has NaN or infinite entries; the run stops")
        norm = float(gradient.norm())
        ones = np.ones(self.space.dimension)
        if arm == "es":
            update = {"applied": True, **commit_update(self.space, self.optimizer, gradient)}
            update["applied"] = not update["skipped"]
        else:
            if bool(self.optimizer.mean.any()) or not self.space.is_restored():
                raise RuntimeError("the fixed-center arm has left z = 0")
            update = {"applied": False, "skipped": True, "skip_reason": "fixed-center arm: the gradient is recorded and never applied", "normalized": True,
                      "gradient_norm": norm, "gradient_rms": norm / math.sqrt(self.space.dimension), "proposed_update_rms": s.update_rms if norm > 0 else 0.0,
                      "update_norm": 0.0, "update_rms": 0.0, "distance_norm": 0.0, "distance_rms": 0.0, "relative_parameter_change": 0.0, "relative_update_change": 0.0}
        z_now = self.mean().numpy()
        update.update(zero_gradient=norm == 0.0, gradient_strength_cosine=cohort_math.cosine(gradient.numpy(), ones), z_strength_cosine=cohort_math.cosine(z_now, ones),
                      z_mean=float(z_now.mean()))
        return update

    def _update(self, t: int, pop: Mapping[str, Any], cohorts: Sequence[str], training: dict[str, Any]) -> tuple["dict | None", "dict | None"]:
        """Phase C: the gradient estimate; arm ``es`` updates the mean, arm ``fixed_center`` records it, the frozen arm has none. Adds the round's training record to ``training``."""
        s = self.settings
        if self.arm == "frozen":
            if not self.space.is_restored():
                raise RuntimeError("the frozen arm's adapter is not the SFT adapter")
            return None, None
        plus, minus, prompt_plus, prompt_minus = pop["plus"], pop["minus"], pop["prompt_plus"], pop["prompt_minus"]
        differences = [p - m for p, m in zip(plus, minus)]
        eps = torch.stack(pop["directions"])
        gradient = self.distribution.gradient(eps, differences)
        update = self._apply(gradient)
        diag = cohort_math.gradient_diagnostics(prompt_plus, prompt_minus, eps.numpy(), s.sigma, cohorts, reference=gradient.numpy())
        if diag["identity"]["max_abs_deviation"] > 1e-12 or diag["identity"]["max_abs_deviation_from_the_update_gradient"] > 1e-12:
            raise RuntimeError("the cohort gradients do not recombine to the gradient estimate")
        training.update(direction_seeds=[s.seed("direction", t, i) for i in range(s.directions)], prompt_plus=prompt_plus, prompt_minus=prompt_minus,
                        gradient=diag.pop("gradient"), cohort_gradients={name: diag["cohorts"][name].pop("gradient") for name in COHORTS})
        d = np.asarray(differences)
        return update, {"reward_plus": plus, "reward_minus": minus, "differences": differences, "rms_difference": float(np.sqrt(np.mean(d**2))),
                        "nonzero_differences": int((d != 0).sum()), "cohort_decomposition": diag}

    #: What is recorded of a staged output that is a new incumbent.
    INCUMBENT_FIELDS: tuple[str, ...] = ("sequence_id", "sequence", "fitness", "phase", "source", "label", "oracle_evaluation_index", "parent", "parent_fitness", "root_seed",
                                         "root_fitness", "hamming_to_root", "prompt_index", "prompt_cohort", "direction", "sign", "evaluation_index", "mode", "depth", "seed_index",
                                         "seed_category", "temperature")

    def _restore_saved(self, t: int) -> None:
        """On the replay of a saved round, after its update: the saved mean in place of the recomputed one where the two differ by rounding only.

        On the machine that wrote the round the two are equal and nothing is done. A difference above ``RESTORE_TOLERANCE`` is not rounding: the run stops.
        """
        saved = self._saved.get(t)
        if saved is None or self.optimizer is None:
            return
        target, now = torch.tensor(saved["z"], dtype=torch.float64), self.mean()
        if now.shape == target.shape and torch.equal(now, target):
            return
        gap = float((now - target).abs().max()) if now.shape == target.shape else math.inf
        if not gap <= RESTORE_TOLERANCE:
            raise RuntimeError(f"replaying the log did not reproduce the saved mean of round {t}")
        self.optimizer.mean = target.clone()
        self.space.set_coordinates(target)
        self.restored.setdefault(t, {})["mean_max_abs_deviation"] = gap

    def _write_training(self, t: int, folder: Path, training: Mapping[str, Any]) -> None:
        """The round's training record. On the replay of a saved round whose record is on disk as the round recorded it, a recomputed record that differs from it
        by rounding only leaves the file as it is; one that differs by more stops the run before anything is written."""
        path, saved = folder / "training.json", self._saved.get(t)
        if saved is not None and path.exists() and file_sha256(path) == saved["files"].get("training.json"):
            stored, now = json.loads(path.read_text(encoding="utf-8")), json.loads(json.dumps(training, allow_nan=False))
            if stored != now:
                beyond = beyond_rounding(stored, now)
                if beyond:
                    raise RuntimeError(f"replaying round {t} did not reproduce its training record: {beyond[:8]}")
                self.restored.setdefault(t, {})["training_record_kept_as_saved"] = True
                return
        write_json(path, training)

    def _as_saved(self, t: int, saved: Mapping[str, Any], summary: dict[str, Any]) -> dict[str, Any]:
        """The summary of a replayed round. Where it differs from the saved one by rounding only, the saved numbers are kept, with this process's timings; where
        it is the saved one (the machine that wrote it), it is returned as it is; a larger difference stops the run."""
        now = json.loads(json.dumps(summary, allow_nan=False))
        if comparable(now) == comparable(saved):
            return summary
        without = lambda value: {k: v for k, v in value.items() if k not in DEVICE_KEYS}  # noqa: E731
        beyond = beyond_rounding(without(saved), without(now))
        if beyond:
            raise RuntimeError(f"replaying round {t} did not reproduce its saved summary ({len(beyond)} entries): {beyond[:8]}")
        note = self.restored.setdefault(t, {})
        note["summary_numbers_kept_as_saved"] = True
        for k in DEVICE_KEYS:  # a forward pass of the model: not arithmetic of the loop; what this machine gives is recorded beside the round, the saved value is kept
            if now.get(k) != saved.get(k):
                note[f"{k}_on_this_machine"] = now.get(k)
        return with_saved_values(saved, now)

    def _extend(self, summary: dict[str, Any], context: Mapping[str, Any]) -> None:
        """What a later loop adds to the round's summary, before it is compared with a saved one. Nothing here."""

    def _state(self, t: int, summary: Mapping[str, Any]) -> dict[str, Any]:
        """The checkpoint's state after round ``t``: the mean and the optimizer. A later loop adds what its search distribution holds."""
        return {"round": t, "arm": self.arm, "z": summary["z"], "optimizer": self.optimizer.state_dict() if self.optimizer is not None else None}

    def run_round(self, t: int) -> dict[str, Any]:
        s, archive, arm, started = self.settings, self.archive, self.arm, time.perf_counter()
        if t != archive.pool_round + 1 or t != len(self.summaries) + 1:
            raise ValueError(f"round {t} is not the next round")
        live_before = dict(self.live)
        size_before, feasible_before, incumbent_before = len(archive), len(archive.feasible()), archive.best().fitness
        mean_before = self.mean()
        acc = {p: _new_accounting() for p in self.PHASES}
        folder = self._folder(t)

        prompts, panel = self._panel(t)
        cohorts = panel["cohort"]

        # ---- the mean before the update (A), the population (B), the gradient estimate and the update (C), the mean after it (D, T)
        rows = self._before(t, prompts, cohorts, acc)
        pop = self._population(t, prompts, cohorts, acc, mean_before)
        rewards = pop["rewards"]
        self._done(t, "B")
        training: dict[str, Any] = {"round": t, "arm": arm, "cohort": cohorts}
        update, gradient_block = self._update(t, pop, cohorts, training)
        self._restore_saved(t)  # a replay on another machine continues from the saved state; nothing is done where the replay reproduces it
        diagnostic = self.diagnostic(self.model) if self.diagnostic is not None else None
        rows.update(self._after(t, prompts, cohorts, acc))

        tables = {name: add_tables(pop["tables"]) if phase is None else prompt_table(rows[phase], prompts) for name, phase in self.TABLES}
        training.update({name: {k: v.tolist() for k, v in tables[name].items()} for name, _ in self.TABLES})
        self._write_training(t, folder, training)
        row_a, row_d, row_t = rows["A"], rows["D"], rows.get("T")  # a later loop may have no evaluation at the search temperature

        # ---- F, G, H: elite seeds, oracle-free refinement, acquisition
        seeds, elite = self._elite(t)
        occurrences, refinement_meta, timing = self._refine(t, seeds)
        g = acc["G"]
        g["generation_attempts"] = len(occurrences)
        g["parsed_candidate_occurrences"] = sum(o["parsed"] for o in occurrences)
        g["parse_failures"] = g["generation_attempts"] - g["parsed_candidate_occurrences"]
        g["_parsed"] = {tuple(o["sequence"]) for o in occurrences if o["parsed"]}
        g["generation_seconds"], g["rescoring_seconds"] = timing["refinement_generation_seconds"], timing["refinement_rescoring_seconds"]
        self._done(t, "G")

        selection, scores = self._acquire(t, occurrences, timing)
        h = acc["H"]
        h["scoring_seconds"] = timing["acquisition_scoring_seconds"]
        pool = {tuple(e["sequence"]): e for e in selection.pool}
        known = {**archive.labels(), **{tuple(r["sequence"]): r["raw_score"] for r in scores}}  # every label the run legitimately holds; None is a known infeasible sequence
        seed_fitness = elite["fitness"]
        for r in scores:
            key = tuple(r["sequence"])
            entry = pool[key]
            first = occurrences[entry["first_occurrence"]]
            parent, root = tuple(first["parent"]), tuple(first["seed_sequence"])
            record = archive.stage(round=t, source="refinement", sequence=key, fitness=r["raw_score"], new_evaluation=r["label"] == "new", parent=parent,
                                   parent_fitness=known.get(parent), decoding_seed=first["decoding_seed"], root_seed=root, count=entry["occurrences"],
                                   detail={"mode": first["mode"], "temperature": first["temperature"], "depth": first["depth"], "trajectory": first["trajectory"],
                                           "seed_index": first["seed_index"], "seed_indices": entry["seed_indices"], "modes": entry["modes"], "min_depth": entry["min_depth"],
                                           "parent_scored": parent in known, "root_fitness": seed_fitness[first["seed_index"]],
                                           "seed_category": elite["classification"][first["seed_index"]]["category"],
                                           "reward": positive_improvement(seed_fitness[first["seed_index"]], r["raw_score"]),
                                           "hamming_to_root": hamming(key, root), "normalized_logp": entry["normalized_logp"]})
            self._count(h, record)
        if h["oracle_submissions"] != len(selection.selected) or len(scores) != len(selection.selected):  # acquisition generates nothing; its submissions are the selected candidates
            raise RuntimeError("the acquisition did not label exactly the selected candidates")
        self._done(t, "H")

        # ---- I: the round is complete: incumbents, commit, collections, state
        if not self.space.is_at_committed() or not torch.equal(self.space.get_coordinates(), self.mean()):
            raise RuntimeError("the model is not at the committed mean at the end of the round")
        if arm != "es" and not self.space.is_restored():
            raise RuntimeError("a control arm's adapter is not the SFT adapter at the end of the round")
        staged = archive.staged()
        incumbents, best = [], incumbent_before
        frontier = {p: {"improving_occurrences": 0, "_improving": set(), "_above": set(), "incumbent_discoveries": 0, "best_fitness": None} for p in self.FRONTIER_PHASES}
        for r in staged:
            f, phase = r["fitness"], r["phase"]
            if f is None:
                continue
            block = frontier[phase]
            block["best_fitness"] = f if block["best_fitness"] is None else max(block["best_fitness"], f)
            if r["reward"] > 0:  # fitter than the scored sequence it started from (the prompt, or the trajectory's elite seed)
                block["improving_occurrences"] += 1
                block["_improving"].add(tuple(r["sequence"]))
            if f > incumbent_before:
                block["_above"].add(tuple(r["sequence"]))
            if f > best:  # in the order the labels were acquired: a new chronological incumbent, attributed to this phase alone
                block["incumbent_discoveries"] += 1
                incumbents.append({"previous_incumbent": best, **{k: r.get(k) for k in self.INCUMBENT_FIELDS}})
                best = f
        for block in frontier.values():
            block["distinct_improving_sequences"], block["distinct_above_round_start_incumbent"] = len(block.pop("_improving")), len(block.pop("_above"))
        occurrences_scored = archive.commit_round(t)
        write_jsonl(folder / "occurrences.jsonl", occurrences_scored)
        manifest = archive.manifest(t)
        write_json(folder / "collections.json", manifest)
        write_jsonl(self.out_dir / "archive.jsonl", archive.rows())

        for p in self.PHASES:
            a = acc[p]
            a["distinct_parsed_sequences"], a["distinct_scored_outputs"] = len(a.pop("_parsed")), len(a.pop("_scored"))
            a["distinct_feasible_outputs"], a["distinct_novel_feasible_outputs"] = len(a.pop("_feasible")), len(a.pop("_novel_feasible"))
            a["cache_hits"] = a["cache_hits_from_this_run"] + a["cache_hits_from_initial_archive"]
            a["generation_seconds"], a["rescoring_seconds"], a["scoring_seconds"] = (round(a[x], 4) for x in ("generation_seconds", "rescoring_seconds", "scoring_seconds"))
        scheduled = s.attempts_per_round()
        if any(acc[p]["generation_attempts"] != scheduled[p] for p in scheduled) or acc["H"]["generation_attempts"] != 0:
            raise RuntimeError("a phase did not make its scheduled number of generation attempts")
        total = {name: sum(acc[p][name] for p in self.PHASES) for name in ADDITIVE}
        total.update(distinct_scored_outputs=len(archive.pool), distinct_feasible_outputs=len(archive.pool_feasible()),
                     distinct_novel_feasible_outputs=manifest["feasible"]["first_discovered"])
        best_entry = archive.best()
        feasible_now = archive.feasible()
        tiers = {f"{f:g}": count for f, count in sorted(Counter(feasible_now.values()).items(), reverse=True)}
        scored_feasible = [r for r in scores if r["feasible"]]
        summary = {
            "round": t, "arm": arm,
            "panel": {k: panel[k] for k in ("policy", "requested", "eligible", "realized", "drawn", "fallback_used", "prompts_sha256", "eligible_cohorts", "sampled_cohorts")},
            "mean_before": policy_metrics(row_a, prompts),
            "population": {
                "kind": "frozen_sampling" if arm == "frozen" else "antithetic_gaussian", "evaluations": s.population_evaluations,
                "decoding_seeds": pop["decoding_seeds"],
                "mean_reward": float(np.mean(rewards)), "std_reward": float(np.std(rewards)), "max_reward": float(np.max(rewards)), "min_reward": float(np.min(rewards)),
                "feasible_rate": acc["B"]["feasible_occurrences"] / acc["B"]["generation_attempts"],
                "parse_rate": acc["B"]["parsed_candidate_occurrences"] / acc["B"]["generation_attempts"],
            },
            "gradient": gradient_block if gradient_block is not None else "not applicable: the frozen arm has no perturbation and no gradient",
            "update": update if update is not None else "not applicable: the frozen arm never updates",
            "z": self.mean().tolist(), "z_sha256": vector_sha256(self.mean()),
            "diagnostic_after_update": diagnostic,
            "mean_after": policy_metrics(row_d, prompts),
            "change_after_minus_before": paired_change(row_a, row_d, prompts),
            "after_identical_to_before": row_a["parsed"] == row_d["parsed"] and row_a["fitness"] == row_d["fitness"],
            "mean_transfer": policy_metrics(row_t, prompts) if row_t is not None else None,
            "decoding": self._decoding_record(t),
            "cohort_rewards": self._cohort_rewards(tables, cohorts),
            "elite": {k: elite[k] for k in ("selection", "by_category", "by_first_source", "group")},
            "refinement": {
                "attempts": refinement_meta["attempts"], "parsed": refinement_meta["parsed"], "steps": refinement_meta["steps"],
                "trajectories_that_left_their_seed": sum(x["changed_from_seed"] for x in refinement_meta["trajectories"]), "trajectories": len(refinement_meta["trajectories"]),
                "selection": selection.info, "selected": len(scores), "selected_feasible": len(scored_feasible),
                "selected_new_evaluations": acc["H"]["new_oracle_evaluations"], "best_fitness": max((r["raw_score"] for r in scored_feasible), default=None),
            },
            "frontier": {"round_start_incumbent": incumbent_before, "by_phase": frontier, "incumbents": incumbents},
            "accounting": {**acc, "round": total},
            "archive": {
                "size_before_round": size_before, "feasible_before_round": feasible_before, "size": len(archive), "feasible": len(feasible_now),
                "new_sequences": len(archive) - size_before, "new_feasible_sequences": len(feasible_now) - feasible_before,
                "best_fitness": best_entry.fitness, "best_sequence": list(best_entry.sequence), "best_first_round": best_entry.first_round,
                "best_first_source": best_entry.first_source, "best_first_phase": archive.meta[best_entry.sequence]["first_phase"],
                "fitness_tiers": tiers, "collections": manifest["sizes"], "collections_feasible": manifest["feasible"],
                "first_discovered_by_source": {src: sum(archive.entries[k].first_source == src for k in archive.first_discovered[t])
                                               for src in sorted({archive.entries[k].first_source for k in archive.first_discovered[t]})},
            },
            "files": {name: file_sha256(folder / name) for name in ROUND_FILES} | {"archive.jsonl": file_sha256(self.out_dir / "archive.jsonl")},
            "work": {"reward_evaluations": self._reward_evaluations(), **{f"{k}_made_by_this_process": self.live[k] - live_before[k] for k in self.live}},
            "wall_seconds_this_process": round(time.perf_counter() - started, 2),
        }
        self._extend(summary, {"round": t, "rows": rows, "prompts": prompts, "cohorts": cohorts, "population": pop, "panel": panel, "tables": tables, "mean_before": mean_before})
        saved = self._saved.get(t)
        if saved is not None:
            if not np.allclose(saved["z"], summary["z"], rtol=0.0, atol=1e-12):
                raise RuntimeError(f"replaying the log did not reproduce the saved mean of round {t}")
            if saved["files"] != summary["files"]:
                changed = sorted(k for k in summary["files"] if saved["files"].get(k) != summary["files"][k])
                raise RuntimeError(f"replaying round {t} did not reproduce its files: {changed}")
            summary = self._as_saved(t, saved, summary)
            if t in self.restored:
                self.log(f"[{arm}] round {t}: the replay differs from the saved round by rounding only (another machine); the saved state is kept: {self.restored[t]}")
        self.summaries.append(summary)
        write_json(self.out_dir / "checkpoint" / "state.json", self._state(t, summary))
        write_json(self.out_dir / "checkpoint" / "rounds.json", self.summaries)
        a, c = summary["mean_before"], summary["change_after_minus_before"]
        self.log(f"[{arm}] round {t}/{s.rounds}: best {best_entry.fitness:.6g}; mean positive improvement {a['mean_positive_improvement']:.3g} -> "
                 f"{summary['mean_after']['mean_positive_improvement']:.3g} ({c['mean_positive_improvement']:+.3g}); new oracle evaluations "
                 f"{total['new_oracle_evaluations']:,} (refinement {acc['H']['new_oracle_evaluations']:,}); latest pool {len(archive.pool):,}; archive {len(archive):,}")
        self._unit_done("round", t, "I", 0)
        self._done(t, "I")
        return summary

    def run(self) -> list[dict[str, Any]]:
        """Every round that is not done yet, in order. Returns the summaries of all rounds. Raises ``Stopped`` at ``stop_after``."""
        for t in range(len(self.summaries) + 1, self.settings.rounds + 1):
            self.run_round(t)
        return self.summaries


def totals(summaries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Accounting summed over rounds, by phase and overall."""
    scopes = list(summaries[0]["accounting"]) if summaries else [*PHASES, "round"]  # the phases of the loop that wrote the rounds, then "round"
    return {scope: {name: sum(r["accounting"][scope][name] for r in summaries) for name in ADDITIVE} for scope in scopes}


TIMING_KEYS = ("seconds", "scoring_seconds", "generation_seconds", "rescoring_seconds", "wall_seconds_this_process", "work")


def comparable(value: Any) -> Any:
    """``value`` without what depends on the process: timings and how much was generated rather than replayed."""
    if isinstance(value, dict):
        return {k: comparable(v) for k, v in value.items() if k not in TIMING_KEYS}
    if isinstance(value, list):
        return [comparable(v) for v in value]
    return value


#: Entries of a round's summary that are forward passes of the model at the committed mean (the validation loss): they depend on the device, not on the loop's
#: arithmetic, and a replay on another machine is not held to the saved value.
DEVICE_KEYS = ("diagnostic_after_update",)

#: How far a replayed number may be from the saved one and still be the saved round: the largest difference the loop has always accepted between a replayed and a saved
#: mean. The rounding of another machine's float64 arithmetic is orders of magnitude below it.
RESTORE_TOLERANCE = 1e-12


def beyond_rounding(saved: Any, replayed: Any, tolerance: float = RESTORE_TOLERANCE, path: str = "") -> list[str]:
    """Where two JSON values differ by more than rounding: the paths of their entries that are not equal and, as numbers, not within ``tolerance`` (absolute for numbers
    below one, relative above). The shape and everything that is not a number must be equal. Timings (``TIMING_KEYS``) are not compared."""
    if isinstance(saved, dict) and isinstance(replayed, dict):
        out = [f"{path}/{k}" for k in sorted(saved.keys() ^ replayed.keys()) if k not in TIMING_KEYS]
        for k in saved:
            if k in replayed and k not in TIMING_KEYS:
                out += beyond_rounding(saved[k], replayed[k], tolerance, f"{path}/{k}")
        return out
    if isinstance(saved, list) and isinstance(replayed, list):
        if len(saved) != len(replayed):
            return [path]
        return [p for i, (a, b) in enumerate(zip(saved, replayed)) for p in beyond_rounding(a, b, tolerance, f"{path}[{i}]")]
    number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)  # noqa: E731
    if number(saved) and number(replayed) and (isinstance(saved, float) or isinstance(replayed, float)):
        return [] if abs(saved - replayed) <= tolerance * max(1.0, abs(saved), abs(replayed)) else [path]
    return [] if type(saved) is type(replayed) and saved == replayed else [path]


def with_saved_values(saved: Any, replayed: Any) -> Any:
    """``replayed`` with every value but its timings taken from ``saved``: for two values that agree but for rounding and timings (``beyond_rounding`` is empty)."""
    if isinstance(replayed, dict):
        return {k: (v if k in TIMING_KEYS or k not in saved else with_saved_values(saved[k], v)) for k, v in replayed.items()}
    if isinstance(replayed, list):
        return [with_saved_values(a, b) for a, b in zip(saved, replayed)]
    return saved
