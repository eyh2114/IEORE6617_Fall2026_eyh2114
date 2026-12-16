"""Iterative ES learning and optimization pilot (M4D-V5): the round loop of five arms that allocate one population budget differently.

The loop of ``iterative_v2`` (read its docstring first: phases, files, resume)
with the improvement-potential prompts of ``iterative_v3``. Every arm moves
its mean once per round by a step of the same size, makes the same number of
population generation attempts, and has an archive, a parameter state and a
ledger of its own. What differs is how the population phase spends its
attempts and which direction the step takes:

=====  ===========================  ==========  =========  ==========  ====================
arm    step                         directions  prompts    replicates  decoding
=====  ===========================  ==========  =========  ==========  ====================
A      the ES gradient              m           one block  2           sampled, pairwise CRN
B      the ES gradient              m           2 blocks   1           greedy
C      the ES gradient              m           2 blocks   1           sampled, pairwise CRN
D      the ES gradient              2 m         one block  1           sampled, pairwise CRN
E      a random direction           m           one block  2           sampled, pairwise CRN
=====  ===========================  ==========  =========  ==========  ====================

(the pilot: ``m = 32``, a block of 64 prompts; 8,192 attempts in every arm).
The arms are settings of one loop (``V5Settings``), not five engines.

**The panel.** Every arm draws an ordered panel of ``panel_prompts`` prompts
in blocks of ``chunk`` and trains on a prefix of it (``train_prompts``): the
first block, or all of it. Round 1 is a uniform draw from the feasible initial
archive, the same ordered panel in every arm. From round 2 on every block is
the improvement-potential panel of M4D-V3 (cohort quotas, slots reserved for
prompts with a known fitter neighbour in the arm's own archive within a
Hamming radius, the same fallbacks) drawn from what the earlier blocks left
(``panels.select_nested_potential_panel``), over the arm's own archive and
under seeds that are the same in every arm.

**Held-back sequences.** ``excluded`` are the sequences of the fixed
validation panels. They are never a training prompt, never an elite seed and
never the fitter neighbour that makes a prompt eligible. Their labels stay in
the archive and in the oracle's cache, and a run that generates one scores it
like any other sequence. The loop receives the sequences only: no label, no
output and no result of a validation evaluation exists in it.

**Evaluation units.** A generation call covers one block of prompts with one
candidate per prompt: a *unit*, with a stable id ``rNN-P-IIII`` (round, phase,
index in the phase). The mean is evaluated on the whole panel in
``mean_replicates`` replicates (phase A before the update, phase D after it
under the same seeds and batch layout), so that the prompts that gave the
gradient, the other prompts of the panel and the whole panel can be read
separately. A perturbed model is evaluated on the blocks it trains on.

**Random numbers.** A direction is a function of ``(master seed, round,
direction)``: the arms share a bank, arm D uses twice as many of it. The
decoding seed of a population unit is a function of ``(master seed, round,
direction, replicate, block)``; the sign is not in it, so the two signs of a
pair share it, and neither is the arm, so that arms which evaluate the same
perturbed model on the same block with the same replicate draw the same random
numbers. Greedy decoding (arm B) samples nothing: ``temperature=None``, one
candidate, the seed without effect (recorded as ``GREEDY_SEED``). The random
step of arm E has a stream of its own that no other arm reads.

**The estimate and the step (phase C).** With ``J`` a perturbed model's mean
positive improvement over its training prompts, averaged over the decoding
replicates before the difference,

    D_i = J(z + sigma eps_i) - J(z - sigma eps_i),    g = sum_i D_i eps_i / (2 sigma m),

and the step is ``update_rms * d / rms(d)`` with ``d = g`` (arms A to D) or
``d = u``, a standard normal vector, in arm E. The whole vector is normalized
once. When ``g`` is exactly zero no arm moves, arm E included (it moves when,
and only when, the estimator would have moved): a recorded no-op, never
resampled, never replaced, with no change of scale. Arm E computes ``g`` like
arm A and records it and its cosine with ``u``.

Phases of a round, in order: panel, A, B, C, D, F, G, H, I (there is no
evaluation at the search temperature). A run can be stopped on purpose after
A, half of the population (``Bhalf``), B, D, G, H or the commit.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from typing import Any, Callable, ClassVar, Iterable, Mapping, Sequence

import numpy as np
import torch

from . import cohorts as cohort_math
from .archive import select_training_prompts
from .eligibility import ELIGIBILITY_VERSION, RADII, improvement_potential
from .estimator_diagnostics import DIAGNOSTICS_VERSION, direction_summary, halves, pair_classes, prompt_concentration
from .evaluator import DecodingConfig
from .iterative import REWARD, SEED_DERIVATION, paired_change, policy_metrics
from .iterative_v2 import CONTINUATION, SEED_POLICY, SELECTION_METHOD, IterativeESV2, Stopped, V2Settings, cohort_rewards, prompt_table
from .iterative_v3 import V3_SEED_STREAMS, IterativeESV3, replicate_diagnostics, strength_component
from .optimizer import commit_update
from .panels import COHORTS, NESTED_PANEL_VERSION, PANEL_VERSION, POTENTIAL_PANEL_VERSION, select_nested_potential_panel
from .parameterization import sample_z
from .provenance import ProvenanceArchiveV5, sequence_id

#: The substreams of M4D-V3, then those this loop adds. Never reorder, only append: a shared stream gives the same seed in every loop.
V5_SEED_STREAMS = V3_SEED_STREAMS + ("v5_population", "v5_mean", "v5_panel", "random_update")
PHASES = {"A": "mean before the update", "B": "population", "D": "mean after the update", "G": "refinement (no oracle)", "H": "refinement acquisition"}
#: Where a run can be stopped on purpose. ``Bhalf``: after half of the population's units.
STOP_POINTS = ("A", "Bhalf", "B", "D", "G", "H", "I")
#: What the step of a round follows: the ES gradient, or a random direction of the same size (the control).
UPDATES = ("gradient", "random_direction")
#: The decoding seed recorded for a greedy unit. Greedy decoding samples nothing: the seed has no effect.
GREEDY_SEED = 0
POPULATION_SEED_DERIVATION = "numpy.random.SeedSequence(master, spawn_key=(stream, round, direction, replicate, block)).generate_state(1)[0]"
MEAN_SEED_DERIVATION = "numpy.random.SeedSequence(master, spawn_key=(stream, round, replicate, block)).generate_state(1)[0]"
LOOP_VERSION = 1


def unit_id(round: int, phase: str, index: int) -> str:
    """The stable id of a unit of work: an evaluation of a block, a round's refinement, a round's acquisition."""
    return f"r{round:02d}-{phase}-{index:04d}"


@dataclass(frozen=True)
class V5Settings:
    """The fixed hyperparameters of one arm. Every seed is a substream of ``master_seed`` (``V5_SEED_STREAMS``); the arms of a comparison share it."""

    label: str  # the arm's name in the comparison (A to E); it enters no seed
    update: str  # one of UPDATES
    rounds: int
    directions: int
    replicates: int  # decoding replicates per direction and sign
    train_prompts: int  # prompts a perturbed model is evaluated on: a prefix of the panel, in whole blocks
    panel_prompts: int  # the ordered panel every arm draws; the mean is evaluated on all of it
    chunk: int  # prompts of a block: one generation call, one candidate per prompt
    greedy: bool  # the population decodes greedily (then one replicate and no temperature)
    train_temperature: "float | None"  # of the population; None with greedy decoding
    mean_temperature: float  # of the mean's evaluations A and D
    mean_replicates: int  # one-candidate replicates of the mean per prompt
    sigma: float
    update_rms: float
    quotas: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]  # per block and cohort R, E, H: (improvement-eligible slots, unrestricted slots)
    radii: tuple[int, ...]
    elite_seeds: int
    refinement_depth: int
    refinement_samples: int
    refinement_temperatures: tuple[float, ...]
    refinement_greedy: bool
    acquisition_candidates: int
    max_new_tokens: int
    batch_prompts: int
    score_batch: int
    master_seed: int

    #: Every arm of this loop moves its mean: for the shared loop it is an ``es`` arm.
    arm: ClassVar[str] = "es"
    STREAMS: ClassVar[tuple[str, ...]] = V5_SEED_STREAMS

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label:
            raise ValueError("label is the arm's name")
        if self.update not in UPDATES:
            raise ValueError(f"update must be one of {UPDATES}, got {self.update!r}")
        for name in ("rounds", "directions", "replicates", "train_prompts", "panel_prompts", "chunk", "mean_replicates", "elite_seeds", "refinement_depth", "refinement_samples",
                     "acquisition_candidates", "max_new_tokens", "batch_prompts", "score_batch"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if isinstance(self.master_seed, bool) or not isinstance(self.master_seed, int) or self.master_seed < 0:
            raise ValueError(f"master_seed must be a non-negative integer, got {self.master_seed!r}")
        if self.train_prompts % self.chunk or self.panel_prompts % self.chunk or self.train_prompts > self.panel_prompts:
            raise ValueError("the training prompts and the panel are whole blocks, and the training prompts a prefix of the panel")
        if not isinstance(self.greedy, bool):
            raise ValueError("greedy is true or false")
        if self.greedy and (self.train_temperature is not None or self.replicates != 1):
            raise ValueError("greedy decoding has no temperature and one replicate: a second one would repeat the first")
        for name in ("mean_temperature", "sigma", "update_rms") + (() if self.greedy else ("train_temperature",)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite, got {value!r}")
        if (len(self.quotas) != 3 or any(len(q) != 2 or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in q) for q in self.quotas)
                or sum(sum(q) for q in self.quotas) != self.chunk):
            raise ValueError("the quotas are (eligible, unrestricted) slots of the cohorts R, E and H, and add up to a block")
        if not self.radii or any(isinstance(r, bool) or not isinstance(r, int) or r < 1 for r in self.radii) or list(self.radii) != sorted(set(self.radii)):
            raise ValueError("radii are increasing positive integers")
        if not isinstance(self.refinement_greedy, bool) or (not self.refinement_greedy and not self.refinement_temperatures):
            raise ValueError("refinement needs greedy decoding or at least one temperature")
        self.refinement()  # validates temperatures and depth
        seeds = list(self.seed_schedule().values())
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"two substreams of master seed {self.master_seed} have the same seed; use another master seed")

    # ---- what the shared loop reads

    seed = V2Settings.seed
    refinement_seed = V2Settings.refinement_seed
    modes = V2Settings.modes
    refinement = V2Settings.refinement
    total_attempts = V2Settings.total_attempts

    @property
    def train_chunks(self) -> int:
        return self.train_prompts // self.chunk

    @property
    def panel_chunks(self) -> int:
        return self.panel_prompts // self.chunk

    @property
    def population_evaluations(self) -> int:
        """The population's units: a block of prompts under one perturbed model in one decoding replicate."""
        return 2 * self.directions * self.replicates * self.train_chunks

    @property
    def mean_evaluations(self) -> int:
        """The units of one evaluation of the mean (phase A, and again phase D)."""
        return self.mean_replicates * self.panel_chunks

    # ---- seeds

    def _spawn(self, stream: str, *key: int) -> int:
        return int(np.random.SeedSequence(entropy=self.master_seed, spawn_key=(self.STREAMS.index(stream), *key)).generate_state(1)[0])

    def population_seed(self, round: int, direction: int, replicate: int, chunk: int) -> int:
        """The decoding seed of a population unit: both signs of ``direction`` in ``replicate`` on block ``chunk``. Neither the sign nor the arm enters."""
        if not (1 <= round <= self.rounds and direction >= 0 and replicate >= 0 and 0 <= chunk < self.panel_chunks):
            raise ValueError("no such round, direction, replicate or block")
        return self._spawn("v5_population", round, direction, replicate, chunk)

    def mean_seed(self, round: int, replicate: int, chunk: int) -> int:
        """The decoding seed of one unit of the mean: the same before (A) and after (D) the update."""
        if not (1 <= round <= self.rounds and 0 <= replicate < self.mean_replicates and 0 <= chunk < self.panel_chunks):
            raise ValueError("no such round, replicate or block")
        return self._spawn("v5_mean", round, replicate, chunk)

    @property
    def panel_draws(self) -> int:
        """Seeded draws a block can make from round 2 on (those of the improvement-potential panel of M4D-V3)."""
        return len(COHORTS) * (len(self.radii) + 2) + 2

    def panel_seed(self, round: int, block: int, draw: int) -> int:
        return self.seed("v5_panel", round, block * self.panel_draws + draw)

    def seed_schedule(self) -> dict[tuple, int]:
        """Every seed the arm can use, by stream and position."""
        out: dict[tuple, int] = {}
        for t in range(1, self.rounds + 1):
            for kind in ("diverse_seed_selection", "candidate_selection"):
                out[(kind, t, 0)] = self.seed(kind, t)
            if t == 1:
                out[("selection", 1, 0)] = self.seed("selection", 1)
            else:
                out.update({("v5_panel", t, b, i): self.panel_seed(t, b, i) for b in range(self.panel_chunks) for i in range(self.panel_draws)})
            out.update({("direction", t, i): self.seed("direction", t, i) for i in range(self.directions)})
            out.update({("v5_mean", t, r, c): self.mean_seed(t, r, c) for r in range(self.mean_replicates) for c in range(self.panel_chunks)})
            if not self.greedy:
                out.update({("v5_population", t, i, r, c): self.population_seed(t, i, r, c)
                            for i in range(self.directions) for r in range(self.replicates) for c in range(self.train_chunks)})
            if self.update == "random_direction":
                out[("random_update", t, 0)] = self.seed("random_update", t)
            fn = self.refinement_seed(t)
            for m in range(len(self.modes())):
                for depth in range(1, self.refinement_depth + 1):
                    out[("refinement_decoding", t, m, depth)] = fn(m, depth)
        return out

    # ---- schedule

    def potential_quotas(self) -> dict[str, tuple[int, int]]:
        """Per cohort and block: (improvement-eligible slots, unrestricted slots)."""
        return dict(zip(COHORTS, self.quotas))

    def attempts_per_round(self) -> dict[str, int]:
        """Scheduled generation attempts of one round, by phase."""
        mean = self.panel_prompts * self.mean_replicates
        return {"A": mean, "B": 2 * self.directions * self.replicates * self.train_prompts, "D": mean, "G": self.refinement().attempts(self.elite_seeds)["total"]}

    def oracle_upper_bound(self) -> int:
        """The most new evaluations the run can make: every attempt of A, B and D, and the acquisition allowance, in every round."""
        a = self.attempts_per_round()
        return self.rounds * (a["A"] + a["B"] + a["D"] + self.acquisition_candidates)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "quotas": [list(q) for q in self.quotas], "radii": list(self.radii), "refinement_temperatures": list(self.refinement_temperatures), "arm": self.arm}

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "V5Settings":
        """From a run configuration (``configs/es/m4d_v5_*.json``). Refuses anything this loop does not implement."""
        p, u, tr, g = config["perturbation"], config["update"], config["training"], config["generation"]
        me, rf, aq, seed = config["mean_evaluation"], config["refinement"], config["acquisition"], config["seed"]
        if p["distribution"] != "isotropic_gaussian" or p["antithetic"] is not True:
            raise ValueError("only antithetic isotropic Gaussian perturbations are implemented")
        greedy = {"greedy": True, "sampled": False}.get(p["decoding"])
        if greedy is None or p["common_random_numbers"] != ("none_greedy_decoding_samples_nothing" if greedy else "pairwise"):
            raise ValueError("the population decodes greedily (no random numbers) or samples with pairwise common random numbers")
        rules = {"normalized_gradient_ascent": "gradient", "normalized_random_direction": "random_direction"}
        if u["rule"] not in rules or u["gradient"] != "replicate_averaged_antithetic" or u["applied"] is not True or u["zero_gradient"] != "no_op":
            raise ValueError(f"the update is one of {tuple(rules)} of a fixed size, the gradient is the antithetic estimate on replicate-averaged rewards, and a zero gradient is a no-op")
        if tr["reward"] != REWARD or tr["candidates_per_prompt"] != 1 or me["candidates_per_prompt"] != 1:
            raise ValueError(f"the reward is {REWARD}, and a unit generates one candidate per prompt")
        panel = tr["panel"]
        if (panel["policy"], panel["round_one"]) != ("improvement_potential_nested", "uniform_initial_archive") or set(panel["quotas_per_block"]) != set(COHORTS):
            raise ValueError("the panel is the nested improvement-potential panel with quotas for R, E and H per block, and a uniform draw from the initial archive in round 1")
        if any(set(panel["quotas_per_block"][c]) != {"eligible", "unrestricted"} for c in COHORTS):
            raise ValueError("a cohort's quota names its eligible and its unrestricted slots")
        if (panel["neighbours"], panel["within"]) != ("strictly_fitter_feasible_in_the_arm_archive", "exact_hamming_radius"):
            raise ValueError("eligibility is a strictly fitter feasible sequence of the arm's archive within an exact Hamming radius")
        if me["prompts"] != panel["prompts"] or me["when"] != "before_and_after_update_same_seeds":
            raise ValueError("the mean is evaluated on the whole panel before and after the update under the same seeds")
        if (rf["seed_policy"], rf["continuation"], aq["method"]) != (SEED_POLICY, CONTINUATION, SELECTION_METHOD):
            raise ValueError(f"refinement uses the seed policy {SEED_POLICY!r}, the continuation {CONTINUATION!r} and the selection method {SELECTION_METHOD!r}")
        if (seed["derivation"], seed["streams"], seed["population_derivation"], seed["mean_derivation"]) != (SEED_DERIVATION, list(V5_SEED_STREAMS), POPULATION_SEED_DERIVATION,
                                                                                                            MEAN_SEED_DERIVATION):
            raise ValueError(f"every seed is derived from seed.master by {SEED_DERIVATION!r} over the streams {V5_SEED_STREAMS}; the population's by "
                             f"{POPULATION_SEED_DERIVATION!r}, the mean's by {MEAN_SEED_DERIVATION!r}")
        for temperature in {me["temperature"]} | ({tr["temperature"]} if not greedy else set()):
            DecodingConfig(num_candidates=1, temperature=temperature, max_new_tokens=g["max_new_tokens"], batch_prompts=g["batch_prompts"], top_p=g["top_p"], top_k=g["top_k"],
                           precision=g["precision"])  # refuses an unsupported sampling scheme
        return cls(label=config["arm"], update=rules[u["rule"]], rounds=config["rounds"], directions=p["directions"], replicates=p["decoding_replicates"], train_prompts=tr["prompts"],
                   panel_prompts=panel["prompts"], chunk=panel["block"], greedy=greedy, train_temperature=tr["temperature"], mean_temperature=me["temperature"],
                   mean_replicates=me["replicates"], sigma=p["sigma"], update_rms=u["rms"],
                   quotas=tuple((panel["quotas_per_block"][c]["eligible"], panel["quotas_per_block"][c]["unrestricted"]) for c in COHORTS), radii=tuple(panel["radii"]),
                   elite_seeds=rf["seeds"], refinement_depth=rf["depth"], refinement_samples=rf["samples"], refinement_temperatures=tuple(rf["temperatures"]),
                   refinement_greedy=rf["greedy"], acquisition_candidates=aq["candidates"], max_new_tokens=g["max_new_tokens"], batch_prompts=g["batch_prompts"],
                   score_batch=rf["score_batch"], master_seed=seed["master"])


# ---------------------------------------------------------------- helpers


def merge_units(rows: Sequence[Mapping[str, Any]], replicates: int, chunks: int, size: int) -> dict[str, Any]:
    """One row for the mean's evaluation of a panel from its units (replicate ``r``, block ``c`` at position ``r * chunks + c``; one candidate per prompt each).

    The result has ``replicates`` candidates per prompt, in the order the
    reward helpers expect: prompt by prompt, a prompt's candidates in the order
    of the replicates.
    """
    if len(rows) != replicates * chunks or any(r["candidates_per_prompt"] != 1 or len(r["parsed"]) != size for r in rows):
        raise ValueError("an evaluation of the mean is one unit per replicate and block, one candidate per prompt")
    out: dict[str, Any] = {"round": rows[0]["round"], "phase": rows[0]["phase"], "source": rows[0]["source"], "temperature": rows[0]["temperature"],
                           "candidates_per_prompt": replicates, "parsed": [], "fitness": [], "cache_hit": [],
                           "decoding_seeds": [r["decoding_seed"] for r in rows], "seconds": sum(r["seconds"] for r in rows)}
    for prompt in range(chunks * size):
        c, position = divmod(prompt, size)
        for r in range(replicates):
            row = rows[r * chunks + c]
            for name in ("parsed", "fitness", "cache_hit"):
                out[name].append(row[name][position])
    return out


def part_of(row: Mapping[str, Any], lo: int, hi: int) -> dict[str, Any]:
    """A merged row restricted to the prompts ``lo`` to ``hi`` of its panel."""
    k = row["candidates_per_prompt"]
    return {**{name: row[name] for name in ("round", "phase", "source", "temperature", "candidates_per_prompt")},
            **{name: row[name][lo * k:hi * k] for name in ("parsed", "fitness", "cache_hit")}}


def anchor_digest(space) -> "str | None":
    """16 hex digits of the tensors of the SFT anchor a search space holds (``None`` for a space without one)."""
    reference = getattr(space, "reference", None)
    if reference is None:
        return None
    digest = hashlib.sha256()
    for name in sorted(reference):
        digest.update(name.encode())
        digest.update(reference[name].detach().cpu().numpy().tobytes())
    return digest.hexdigest()[:16]


# ---------------------------------------------------------------- the loop


class IterativeESV5(IterativeESV2):
    """Runs the rounds of one arm of M4D-V5. One object per run; see the module docstring and ``IterativeESV2``.

    ``archive`` is a ``ProvenanceArchiveV5`` at round 0. ``excluded`` are the
    sequences that are never a training prompt or an elite seed (the fixed
    validation panels). ``session``, if given, is told before a unit of work
    starts and when it is on disk (``session_journal.SessionJournal``): it
    keeps the journal of units and may end the session before a unit starts.
    ``base_digest``, if given, returns a digest of the base model's weights;
    it is compared with its first value after every update.
    """

    PHASES = PHASES
    STOP_POINTS = STOP_POINTS
    FRONTIER_PHASES = ("A", "B", "D", "H")
    TABLES = (("mean_before", "A"), ("population", None), ("mean_after", "D"))
    ARCHIVE = ProvenanceArchiveV5
    INCUMBENT_FIELDS = IterativeESV2.INCUMBENT_FIELDS + ("decoding_seed", "replicate", "sample", "known_before_round")

    def __init__(self, model, tokenizer, space, oracle, archive, settings: V5Settings, out_dir, *, excluded: Iterable[Sequence[int]] = (), session=None,
                 base_digest: "Callable[[], str] | None" = None, stop_at_fitness: "float | None" = None, **kwargs: Any) -> None:
        if not isinstance(settings, V5Settings):
            raise ValueError("the settings must be V5Settings")
        if stop_at_fitness is not None and (isinstance(stop_at_fitness, bool) or not isinstance(stop_at_fitness, (int, float)) or not math.isfinite(stop_at_fitness)):
            raise ValueError("stop_at_fitness is a fitness, or None")
        #: The run ends after the round in which the best known fitness reaches this value (``None``: every round is run). It is no setting of the loop's arithmetic:
        #: a round is the same round with and without it.
        self.stop_at_fitness = stop_at_fitness
        super().__init__(model, tokenizer, space, oracle, archive, settings, out_dir, **kwargs)
        self.excluded = frozenset(tuple(int(v) for v in s) for s in excluded)
        self.session = session
        self._base_digest = base_digest
        self._base_at_start = base_digest() if base_digest is not None else None
        self._anchor_at_start = anchor_digest(space)
        #: Prompts that carried a nonzero antithetic difference in an earlier round of this run (rebuilt when a run is replayed). Never an input of a draw.
        self._informative: set[tuple[int, ...]] = set()
        log = self.log
        self.log = lambda message: log(f"[arm {settings.label}] {message}")
        if len(self._selectable(archive.feasible())) < max(settings.panel_prompts, settings.elite_seeds):
            raise ValueError("the initial archive, without the held-back sequences, has fewer feasible sequences than a panel needs")

    def reached_stop(self) -> bool:
        """Has the best known fitness, after the last completed round, reached the stopping value?"""
        return self.stop_at_fitness is not None and bool(self.summaries) and self.summaries[-1]["archive"]["best_fitness"] >= self.stop_at_fitness

    def run(self) -> list[dict[str, Any]]:
        """Every round that is not done yet, in order, until the stopping fitness is reached (if one is set). Raises ``Stopped`` at ``stop_after``.

        The round that reaches the stopping value is completed whole (its
        refinement and acquisition included) and no later round is run; a
        resumed session replays the completed rounds and ends at the same one.
        """
        for t in range(len(self.summaries) + 1, self.settings.rounds + 1):
            if self.reached_stop():
                self.log(f"the best known fitness reached {self.stop_at_fitness:g} in round {t - 1}; no later round is run")
                break
            self.run_round(t)
        return self.summaries

    # ---------------------------------------------------------------- units of work

    def _unit_starts(self, kind: str, t: int, phase: str, index: int, *, attempts: int = 0, submissions: int = 0) -> None:
        if self.session is not None:
            self.session.starts(unit_id(t, phase, index), kind, attempts=attempts, submissions=submissions)

    def _unit_done(self, kind: str, t: int, phase: str, index: int) -> None:
        if self.session is not None:
            self.session.done(unit_id(t, phase, index), kind)

    def _acquisition_context(self, t: int) -> dict[str, Any]:
        return {**super()._acquisition_context(t), "unit": unit_id(t, "H", 0)}

    # ---------------------------------------------------------------- the panel

    def _selectable(self, sequences: Mapping[tuple[int, ...], Any]) -> dict[tuple[int, ...], Any]:
        return {k: v for k, v in sequences.items() if k not in self.excluded}

    def _gradient_prompts(self, chosen: Sequence[tuple[int, ...]]) -> Sequence[tuple[int, ...]]:
        return chosen[: self.settings.train_prompts]

    def _choose_panel(self, t: int):
        s, archive = self.settings, self.archive
        feasible = self._selectable(archive.feasible())
        # The arm's own labels as of the round, without the held-back sequences: they are neither prompts nor the neighbour that makes a prompt eligible.
        potential = improvement_potential(self._selectable(archive.labels()), s.radii)
        known = {r: [k for k in feasible if potential[k].eligible(r)] for r in s.radii}
        quotas = s.potential_quotas()
        n, blocks = s.panel_prompts, s.panel_chunks
        if t == 1:  # a uniform draw from the feasible initial archive: an ordered sample, so that every block is a uniform sample too
            chosen, drawn = select_training_prompts(feasible, feasible, n, s.seed("selection", 1))
            info = {"policy": "uniform_initial_archive", "version": PANEL_VERSION, "seed": drawn["seed"], "blocks": blocks, "block_prompts": s.chunk, "radii": list(s.radii),
                    "requested": {"H": n}, "eligible": {"R": 0, "E": 0, "H": len(feasible)}, "realized": {"R": 0, "E": 0, "H": n},
                    "drawn": {"R": 0, "E": 0, "H": n, "fallback_latest": 0, "fallback_history": 0}, "fallback_used": False,
                    "fallbacks": {"to_a_larger_radius": 0, "eligible_slots_without_potential": 0, "across_cohorts": 0},
                    "improvement_eligible": {"R": {f"r{r}": 0 for r in s.radii}, "E": {f"r{r}": 0 for r in s.radii}, "H": {f"r{r}": len(known[r]) for r in s.radii}},
                    "cohort": ["H"] * n, "intended": ["unrestricted"] * n, "drawn_as": ["H"] * n, "block": [i // s.chunk for i in range(n)]}
            eligible = {"R": {}, "E": {}, "H": feasible}
        else:
            eligible = {name: self._selectable(members) for name, members in archive.cohorts().items()}
            chosen, info = select_nested_potential_panel(eligible, known, quotas, lambda b, i: s.panel_seed(t, b, i), blocks)
        records = []
        for sequence in chosen:
            p = potential[sequence]
            records.append({**{k: v for k, v in p.to_dict().items() if k != "fitness"},
                            "representative_fitter_neighbour_id": sequence_id(p.representative) if p.representative is not None else None,
                            "times_training_prompt_before": archive.meta[sequence]["times_training_prompt"],
                            "nonzero_difference_in_an_earlier_round": sequence in self._informative})
        extra = {"eligibility_version": ELIGIBILITY_VERSION, "potential_panel_version": POTENTIAL_PANEL_VERSION, "nested_panel_version": NESTED_PANEL_VERSION,
                 "quotas_per_block": {name: {"eligible": quotas[name][0], "unrestricted": quotas[name][1]} for name in COHORTS},
                 "train_prompts": s.train_prompts, "gradient_prompt_ids": [sequence_id(c) for c in chosen[: s.train_prompts]],
                 "held_back_sequences": len(self.excluded), "held_back_in_the_archive": sum(k in self.excluded for k in archive.entries),
                 "panel_eligible": {f"r{r}": sum(x[f"fitter_neighbours_r{r}"] > 0 for x in records) for r in s.radii},
                 "potential": records,
                 "note": "the representative fitter neighbour is diagnostic metadata: it is not shown to the model, is no candidate and enters no reward"}
        return chosen, info, eligible, extra

    def _block(self, prompts: list[dict], cohorts: Sequence[str], c: int) -> tuple[list[dict], list[str]]:
        """Block ``c`` of the panel as a batch of its own (the position in the batch is the prompt's id)."""
        size = self.settings.chunk
        return [{**p, "prompt_id": j} for j, p in enumerate(prompts[c * size:(c + 1) * size])], list(cohorts[c * size:(c + 1) * size])

    # ---------------------------------------------------------------- phases A, B, D

    def _mean_units(self, t: int, phase: str, source: str, prompts: list[dict], cohorts: Sequence[str], acc: dict) -> dict[str, Any]:
        """The committed mean on the whole panel: one unit per replicate and block. Returns the merged row."""
        s = self.settings
        rows = []
        for r in range(s.mean_replicates):
            for c in range(s.panel_chunks):
                block, labels = self._block(prompts, cohorts, c)
                index = r * s.panel_chunks + c
                row = self._evaluate(t, phase, source, block, 1, s.mean_seed(t, r, c), s.mean_temperature, index=index,
                                     extra={"replicate": r, "chunk": c, "unit": unit_id(t, phase, index)})
                self._stage(row, block, labels, acc[phase], offset=c * s.chunk)
                rows.append(row)
        self._done(t, phase)
        return merge_units(rows, s.mean_replicates, s.panel_chunks, s.chunk)

    def _before(self, t, prompts, cohorts, acc):
        return {"A": self._mean_units(t, "A", "mean_before", prompts, cohorts, acc)}

    def _after(self, t, prompts, cohorts, acc):
        return {"D": self._mean_units(t, "D", "mean_after", prompts, cohorts, acc)}

    def _population_seed(self, t: int, direction: int, replicate: int, chunk: int, sign: int) -> int:
        """The decoding seed of a population unit. Here the sign does not enter: the two signs of a pair share it (pairwise common random numbers). A later loop may
        decode the two signs under seeds of their own (``iterative_m6``)."""
        return self.settings.population_seed(t, direction, replicate, chunk)

    def _within_population(self, t: int, index: int) -> None:
        if self.stop_after == (t, "Bhalf") and index + 1 == self.settings.population_evaluations // 2:
            raise Stopped(f"stopped on purpose in round {t} after {index + 1} of the population's units")

    def _population(self, t, prompts, cohorts, acc, mean_before):
        """Phase B: both signs of every direction on the arm's training blocks, in its decoding replicates."""
        s = self.settings
        m, replicates, chunks, n, size = s.directions, s.replicates, s.train_chunks, s.train_prompts, s.chunk
        per_prompt = np.zeros((m, replicates, 2, n))  # the reward of every prompt: direction, replicate, sign (+, -), prompt
        fitness = np.full((m, replicates, 2, n), np.nan)
        outputs = np.empty((m, replicates, 2, n), dtype=object)
        tables, seeds, directions = [], [], []
        for i in range(m):
            eps = self.distribution.direction(self.space.dimension, s.seed("direction", t, i))
            directions.append(eps)
            for r in range(replicates):
                for j, (sign, source) in enumerate(((1, "es_plus"), (-1, "es_minus"))):
                    for c in range(chunks):
                        seed = GREEDY_SEED if s.greedy else self._population_seed(t, i, r, c, sign)  # the same for the two signs, and for no other pair
                        if j == 0:
                            seeds.append(seed)
                        index = ((i * replicates + r) * 2 + j) * chunks + c
                        block, labels = self._block(prompts, cohorts, c)
                        row = self._evaluate(t, "B", source, block, 1, seed, s.train_temperature, index=index, direction=i, sign=sign,
                                             z=mean_before + sign * self.distribution.offset(eps), extra={"replicate": r, "chunk": c, "unit": unit_id(t, "B", index)})
                        self._stage(row, block, labels, acc["B"], offset=c * size)
                        table = prompt_table(row, block)
                        where = slice(c * size, (c + 1) * size)
                        per_prompt[i, r, j, where] = table["reward_sum"] / table["attempts"]
                        fitness[i, r, j, where] = [np.nan if f is None else f for f in row["fitness"]]
                        outputs[i, r, j, where] = [sequence_id(x) if x is not None else None for x in row["parsed"]]  # the identity of every output; None if it did not parse
                        padded = {name: np.zeros(n, dtype=values.dtype) for name, values in table.items()}
                        for name, values in table.items():
                            padded[name][where] = values
                        tables.append(padded)
                        self._within_population(t, index)
        reward = per_prompt.mean(axis=3)  # J of a perturbed model in one replicate, over its training prompts: direction, replicate, sign
        return {"tables": tables, "rewards": reward.mean(axis=1).reshape(-1).tolist(), "decoding_seeds": sorted(set(seeds)) if s.greedy else seeds, "directions": directions,
                "reward": reward, "per_prompt": per_prompt, "fitness": fitness, "outputs": outputs, "mean_before": mean_before,
                "sequences": [tuple(p["sequence"]) for p in prompts[:n]], "prompt_fitness": [float(p["fitness"]) for p in prompts[:n]]}

    # ---------------------------------------------------------------- phase C

    def _intended_mean(self, before: torch.Tensor, applied: torch.Tensor) -> torch.Tensor:
        """Where a step along ``applied`` must take the mean: ``update_rms * applied / rms(applied)`` from ``before``. (A loop with another step size overrides the three
        methods here: ``iterative_effective``.)"""
        return before + self.settings.update_rms * applied / (float(applied.norm()) / math.sqrt(self.space.dimension))

    def _step_size_checks(self, record: Mapping[str, Any], before: torch.Tensor, after: torch.Tensor, moved: bool) -> dict[str, Any]:
        """The commit checks of the step's size."""
        return {"update_rms_is_the_fixed_size_or_zero": bool(abs(record["update_rms"] - self.settings.update_rms) <= 1e-12 if moved else record["update_rms"] == 0.0)}

    def _step_record(self, gradient: torch.Tensor, applied: torch.Tensor, before: torch.Tensor, after: torch.Tensor, moved: bool) -> dict[str, Any]:
        """What a loop with another step size records with the update. Nothing here."""
        return {}

    def _update(self, t, pop, cohorts, training):
        """Phase C: the antithetic estimate on replicate-averaged rewards, the step (along it, or along a random direction in the control) and the checks of the commit."""
        s = self.settings
        m, n, dim = s.directions, s.train_prompts, self.space.dimension
        per_prompt, reward = pop["per_prompt"], pop["reward"]
        plus, minus = per_prompt[:, :, 0].mean(axis=1), per_prompt[:, :, 1].mean(axis=1)  # averaged over the decoding replicates before the difference: (directions, prompts)
        pp = plus - minus
        differences = pp.mean(axis=1)  # D_i
        eps = torch.stack(pop["directions"])
        gradient = self.distribution.gradient(eps, differences.tolist())
        if not torch.isfinite(gradient).all():
            raise ValueError("the gradient estimate has NaN or infinite entries; the run stops")
        norm = float(gradient.norm())
        before = self.mean()
        if s.update == "gradient":
            applied = gradient
        else:  # the control: a random direction of the same size, when and only when the estimator would have moved
            random_direction = sample_z(dim, s.seed("random_update", t))
            applied = random_direction if norm > 0.0 else gradient
        record = commit_update(self.space, self.optimizer, applied)
        after = self.mean()
        moved = not record["skipped"]
        intended = self._intended_mean(before, applied) if moved else before
        checks = {
            "coordinates_are_the_intended_update": bool(torch.allclose(after, intended, rtol=0.0, atol=1e-12)),
            "largest_deviation_from_the_intended_update": float((after - intended).abs().max()),
            "model_holds_the_committed_coordinates": bool(self.space.is_at_committed() and torch.equal(self.space.get_coordinates(), after)),
            **self._step_size_checks(record, before, after, moved),
            "moved_exactly_when_the_gradient_is_not_zero": moved == (norm > 0.0),
            "sft_anchor_unchanged": anchor_digest(self.space) == self._anchor_at_start,
            "lora_a_unchanged": (all(torch.equal(p.detach(), self.space.reference[name]) for name, p in self.space.params.items() if "lora_A" in name)
                                 if hasattr(self.space, "params") else None),
            "base_weights_unchanged": (self._base_digest() == self._base_at_start) if self._base_digest is not None else None,
        }
        failed = [name for name, value in checks.items() if value is False]
        if failed:
            raise RuntimeError(f"the update of round {t} failed its checks: {failed}")
        ones, z_now = np.ones(dim), after.numpy()
        update = {**record, "applied": moved, "zero_gradient": norm == 0.0, "direction": s.update,
                  "gradient_norm": norm, "gradient_rms": norm / math.sqrt(dim),  # of the ES estimate, whatever direction was applied
                  "applied_direction_norm": float(applied.norm()), "cosine_of_the_gradient_and_the_applied_direction": cohort_math.cosine(gradient.numpy(), applied.numpy()),
                  "gradient_strength_cosine": cohort_math.cosine(gradient.numpy(), ones), "z_strength_cosine": cohort_math.cosine(z_now, ones), "z_mean": float(z_now.mean()),
                  "checks": checks}
        update.update(self._step_record(gradient, applied, before, after, moved))

        # ---- diagnostics: nothing below is an input of an update, a draw or a selection
        labels = list(cohorts[:n])
        diag = cohort_math.gradient_diagnostics(plus, minus, eps.numpy(), s.sigma, labels, reference=gradient.numpy())
        if diag["identity"]["max_abs_deviation"] > 1e-12 or diag["identity"]["max_abs_deviation_from_the_update_gradient"] > 1e-12:
            raise RuntimeError("the cohort gradients do not recombine to the gradient estimate")
        replicate_d = reward[:, :, 0] - reward[:, :, 1]  # D[i, r]
        prompt_d = per_prompt[:, :, 0] - per_prompt[:, :, 1]  # (directions, replicates, prompts)
        replicate_gradients = torch.stack([self.distribution.gradient(eps, replicate_d[:, r].tolist()) for r in range(s.replicates)])
        agreement = replicate_diagnostics(replicate_d, prompt_d, replicate_gradients.numpy(), gradient.numpy())
        self._informative.update(pop["sequences"][j] for j in np.flatnonzero((pp != 0).any(axis=0)).tolist())
        split = {}
        for name, (a, b) in halves(m).items():
            ga, gb = (self.distribution.gradient(eps[idx], differences[idx].tolist()).numpy() if idx else np.zeros(dim) for idx in (a, b))
            split[name] = {"directions": [len(a), len(b)], "cosine": cohort_math.cosine(ga, gb), "norms": [float(np.linalg.norm(ga)), float(np.linalg.norm(gb))]}
        outputs, fitness = pop["outputs"], pop["fitness"]
        classes = pair_classes(outputs[:, :, 0], outputs[:, :, 1], fitness[:, :, 0], fitness[:, :, 1], per_prompt[:, :, 0], per_prompt[:, :, 1])
        diag.pop("gradient")
        # The same decomposition by the starting fitness of the prompt instead of its cohort.
        tier_of = [f"{f:g}" for f in pop["prompt_fitness"]]
        tier_names = [f"{f:g}" for f in sorted(set(pop["prompt_fitness"]))]
        by_tier = cohort_math.gradient_diagnostics(plus, minus, eps.numpy(), s.sigma, tier_of, reference=gradient.numpy(), names=tier_names)["cohorts"]
        tiers = {name: {k: v for k, v in by_tier[name].items() if k != "gradient"} for name in tier_names}
        for j, name in enumerate(tier_of):
            tiers[name].setdefault("prompts_with_a_positive_reward", 0)
            tiers[name]["prompts_with_a_positive_reward"] += int((per_prompt[:, :, :, j] > 0).any())
        previous = self.summaries[-1]["gradient"]["vector"] if self.summaries else None
        training.update(direction_seeds=[s.seed("direction", t, i) for i in range(m)],
                        population_seeds=None if s.greedy else [[[s.population_seed(t, i, r, c) for c in range(s.train_chunks)] for r in range(s.replicates)] for i in range(m)],
                        prompt_plus=per_prompt[:, :, 0].tolist(), prompt_minus=per_prompt[:, :, 1].tolist(), replicate_gradients=replicate_gradients.tolist(),
                        gradient=gradient.tolist(), applied_direction=applied.tolist(), cohort_gradients={name: diag["cohorts"][name].pop("gradient") for name in COHORTS})
        block = {"reward_plus": reward[:, :, 0].mean(axis=1).tolist(), "reward_minus": reward[:, :, 1].mean(axis=1).tolist(), "differences": differences.tolist(),
                 "rms_difference": float(np.sqrt(np.mean(differences**2))), "nonzero_differences": int((differences != 0).sum()),
                 "replicate_differences": replicate_d.tolist(),
                 "estimator": "g = sum_i D_i eps_i / (2 sigma m), D_i = J(z + sigma eps_i) - J(z - sigma eps_i), J averaged over the decoding replicates before the difference",
                 "vector": gradient.tolist(), "applied_direction": s.update,
                 "applied_vector": applied.tolist() if s.update == "random_direction" else None,
                 "direction_span_rank": int(torch.linalg.matrix_rank(eps.double())),
                 "cosine_with_the_previous_round_gradient": cohort_math.cosine(gradient.numpy(), np.asarray(previous)) if previous is not None else None,
                 "prompts_with_a_positive_reward": int((per_prompt > 0).any(axis=(0, 1, 2)).sum()), "by_starting_fitness": tiers,
                 "direction_summary": direction_summary(differences), "prompt_concentration": prompt_concentration(pp), "pair_classes": classes,
                 "zero_difference_pairs": classes["pairs"] - classes["nonzero_difference"], "split_half": split,
                 "definitions": {"effective_prompts": "(sum_j a_j)^2 / sum_j a_j^2 with a_j the sum over the directions of |plus minus minus| of prompt j, rewards averaged over "
                                                      "the decoding replicates first (the definition of M4D-V4A and V4B); undefined when no prompt carries a difference",
                                 "informative_prompt": "a prompt with a_j != 0", "pair": "the two signs' outputs for one prompt, direction and decoding replicate",
                                 "diagnostics_version": DIAGNOSTICS_VERSION},
                 "replicates": agreement, "strength": strength_component(gradient.numpy(), pop["mean_before"].numpy()), "cohort_decomposition": diag}
        return update, block

    # ---------------------------------------------------------------- the summary

    def _decoding_record(self, t: int) -> dict[str, Any]:
        s = self.settings
        return {"mean_seeds": [[s.mean_seed(t, r, c) for c in range(s.panel_chunks)] for r in range(s.mean_replicates)], "mean_temperature": s.mean_temperature,
                "population": "greedy" if s.greedy else "sampled", "train_temperature": s.train_temperature,
                "random_update_seed": s.seed("random_update", t) if s.update == "random_direction" else None}

    def _cohort_rewards(self, tables, cohorts):
        n = self.settings.train_prompts
        return {"mean_before": cohort_rewards(tables["mean_before"], cohorts), "population": cohort_rewards(tables["population"], cohorts[:n]),
                "mean_after": cohort_rewards(tables["mean_after"], cohorts)}

    def _reward_evaluations(self) -> int:
        return 2 * self.settings.mean_evaluations + self.settings.population_evaluations

    _displacement = IterativeESV3._displacement

    def _extend(self, summary, context):
        s, rows, prompts, panel = self.settings, context["rows"], context["prompts"], context["panel"]
        n, total = s.train_prompts, s.panel_prompts
        summary["label"] = s.label
        summary["panel"].update({k: panel[k] for k in ("radii", "fallbacks", "improvement_eligible", "quotas_per_block", "panel_eligible", "train_prompts", "held_back_sequences")},
                                blocks=s.panel_chunks, block_prompts=s.chunk, ids=panel["ids"], fitness=panel["fitness"], cohort=panel["cohort"],
                                intended={kind: panel["intended"].count(kind) for kind in sorted(set(panel["intended"]))},
                                drawn_as={kind: panel["drawn_as"].count(kind) for kind in sorted(set(panel["drawn_as"]))},
                                by_block=[{"block": b, "cohorts": {name: sum(c == name and blk == b for c, blk in zip(panel["cohort"], panel["block"])) for name in COHORTS},
                                           "fitness_mean": float(np.mean([f for f, blk in zip(panel["fitness"], panel["block"]) if blk == b])),
                                           "eligible_at_the_first_radius": sum(x[f"fitter_neighbours_r{s.radii[0]}"] > 0 for x, blk in zip(panel["potential"], panel["block"]) if blk == b)}
                                          for b in range(s.panel_chunks)])
        summary["population"].update(directions=s.directions, replicates=s.replicates, train_prompts=n, blocks=s.train_chunks, candidates_per_prompt=1,
                                     decoding="greedy" if s.greedy else "sampled", temperature=s.train_temperature,
                                     common_random_numbers="none: greedy decoding samples nothing" if s.greedy else "pairwise: one seed per direction, replicate and block, both signs")
        parts = {"gradient_prompts": (0, n), "other_prompts": (n, total), "all_prompts": (0, total)}
        summary["learning_in_batch"] = {
            name: ({"prompts": hi - lo, "before": policy_metrics(part_of(rows["A"], lo, hi), prompts[lo:hi]), "after": policy_metrics(part_of(rows["D"], lo, hi), prompts[lo:hi]),
                    "change": paired_change(part_of(rows["A"], lo, hi), part_of(rows["D"], lo, hi), prompts[lo:hi])} if hi > lo else {"prompts": 0})
            for name, (lo, hi) in parts.items()}
        summary["learning_in_batch"]["note"] = ("the mean on the round's panel before and after the update under the same decoding seeds: on the prompts that gave the gradient, "
                                                "on the panel's other prompts (none when the arm trains on the whole panel) and on all of them; not a held-out measure")
        summary["displacement"] = self._displacement()
        summary["loop_version"] = LOOP_VERSION
        if not math.isfinite(summary["displacement"]["rms_of_z"]):
            raise RuntimeError("the mean is not finite")


def logical_units(out_dir) -> dict[str, dict[str, int]]:
    """The units of work a run's own files hold, by unit id: the generation attempts and the oracle submissions of each.

    A reward evaluation is a row of ``evals.jsonl`` (its attempts are its
    scheduled candidates, its submissions the parsed ones); a round's
    refinement is its ``refinement.jsonl`` (attempts, no submission); a round's
    acquisition is its ``refinement_scores.jsonl`` (submissions, no attempt).
    For ``session_journal.reconcile``.
    """
    from pathlib import Path

    from .iterative import read_log
    from .iterative_v2 import read_jsonl

    out_dir = Path(out_dir)
    units = {row["unit"]: {"attempts": len(row["parsed"]), "submissions": sum(s is not None for s in row["parsed"])} for row in read_log(out_dir / "evals.jsonl")}
    for folder in sorted((out_dir / "rounds").glob("round_*")):
        t = int(folder.name.split("_")[1])
        if (folder / "refinement.jsonl").exists() and (folder / "refinement_meta.json").exists():
            units[unit_id(t, "G", 0)] = {"attempts": len(read_jsonl(folder / "refinement.jsonl")), "submissions": 0}
        if (folder / "refinement_scores.jsonl").exists():
            units[unit_id(t, "H", 0)] = {"attempts": 0, "submissions": len(read_jsonl(folder / "refinement_scores.jsonl"))}
    return units
