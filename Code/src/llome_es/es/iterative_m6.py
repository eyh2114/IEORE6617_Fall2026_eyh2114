"""M6: two changes to how the rewards of the adaptive diagonal Gaussian ES are evaluated, and nothing else (docs/ES_M6.md).

The loop of ``iterative_adaptive`` (read its docstring first, and that of
``diagonal``: the distribution, the two estimators, the updates) with one of
two changes. The search-gradient framework, the mean estimator, the update
rules, the directions, the panel, the mean's evaluations, the refinement, the
acquisition and the archive are those of M5, unchanged and not copied.

=====  ====================  =====================  ==============================================
arm    decoding of a pair    covariance reward      loop
=====  ====================  =====================  ==============================================
A      pairwise CRN          ``M_i``                ``iterative_adaptive`` itself (M5's arm B)
B      independent signs     ``M_i``                this loop, ``pairing = independent_signs``
C      pairwise CRN          ``K_i = M_i - J_i0``   this loop, ``baseline = matched_center``
=====  ====================  =====================  ==============================================

**Independent signs (arm B).** The plus side of direction ``i`` in replicate
``r`` on block ``c`` is decoded under the seed the pairwise loop gives the pair
(substream ``v5_population``: the seed arm A uses for both signs); the minus
side under a seed of the appended substream ``m6_negative_population`` with the
same key. The standardized directions are those of arm A. Both estimators are
the unchanged ones: only the random numbers of the minus side differ.

**Matched center (arm C).** After the population (phase B, which is bit for
bit that of the pairwise loop) the committed mean, as it is before the update,
is evaluated once for every direction and decoding replicate on the training
blocks, under the seed, temperature, prompts, batch layout and generation
settings of that direction's pair (phase ``K``). With ``J_i0[r]`` its reward,

    K[i, r] = (J_i+[r] + J_i-[r]) / 2 - J_i0[r],        K_i = mean_r K[i, r],
    g_l = sum_i (K_i - mean(K)) (eps_i^2 - 1) / (m - 1),

the estimator of ``diagonal.log_scale_gradient`` applied to ``K`` instead of
``M``. The coefficient of the baseline is exactly one. ``J_i0`` does not depend
on ``eps_i``, so the expectation of the estimate is unchanged; what it removes
is the part of the decoding noise that the centre shares with its pair. The
mean estimator does not see the centre: it is the pairwise loop's, on the same
population. The gradient from the unadjusted ``M`` is computed from the same
observations and recorded; it is never applied.

**The centre's outputs are a control variate and nothing else.** They are
scored through the arm's oracle (they need a reward) and counted, attempt by
attempt and label by label, in the accounting of phase ``K``; they are never
staged: no centre output enters the archive, a collection, the elite seeds, a
later panel or the frontier. A sequence the centre scored first enters the
archive only if the search pipeline (the population, the mean's evaluations,
the acquisition) later produces it by itself; the oracle then answers from its
cache, the sequence is archived with the label ``run_cache``, and the round's
summary counts it (``center``: the centre's labels, those that are in the
archive at the end of the round, and those that are *centre-only*). The
ordinal of a new evaluation in the archive stays the ledger's ordinal (the
centre's new evaluations advance it).

**What is recorded for the analysis** (``gradient.reward_evaluation`` of a
round's summary, full vectors in ``training.json``): per direction and
decoding replicate ``D``, ``M`` and, in arm C, ``J0`` and ``K``; the decoding
noise ``V_noise(X) = sum_i (X_i[1] - X_i[2])^2 / (2 m)`` of each; in arm C both
covariance gradients with their replicate gradients, and the within-direction
relation of the centre and the pair average. Nothing recorded is an input of
an update, a draw or a selection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any, ClassVar, Mapping

import numpy as np
import torch

from . import cohorts as cohort_math
from .diagonal import LOG_SCALE_ESTIMATOR, DiagonalGaussian, log_scale_gradient
from .iterative_adaptive import DISTRIBUTION, AdaptiveSettings, IterativeESAdaptive
from .iterative_v2 import prompt_table
from .iterative_v3 import pearson
from .iterative_v5 import PHASES as V5_PHASES
from .iterative_v5 import STOP_POINTS as V5_STOP_POINTS
from .iterative_v5 import V5_SEED_STREAMS, unit_id
from .provenance import sequence_id

#: The substreams of the V5 loop, then the one this loop adds. Never reorder, only append: a shared stream gives the same seed in every loop.
M6_SEED_STREAMS = V5_SEED_STREAMS + ("m6_negative_population",)
NEGATIVE_SEED_DERIVATION = "numpy.random.SeedSequence(master, spawn_key=(stream m6_negative_population, round, direction, replicate, block)).generate_state(1)[0]"
PAIRINGS = ("pairwise", "independent_signs")
BASELINES = ("other_directions", "matched_center")
#: The arms this loop runs. Pairwise decoding with the baseline of the other directions is the loop of ``iterative_adaptive`` (a configuration without the block).
ARMS = (("independent_signs", "other_directions"), ("pairwise", "matched_center"))
COMMON_RANDOM_NUMBERS = {"pairwise": "pairwise", "independent_signs": "none_independent_signs"}
CENTER_ESTIMATOR = "g_l = sum_i (K_i - mean(K)) (eps_i^2 - 1) / (m - 1), K_i = (J_i+ + J_i-) / 2 - J_i0, J_i0 the committed mean under the pair's decoding seed"
ESTIMATORS = {"other_directions": LOG_SCALE_ESTIMATOR, "matched_center": CENTER_ESTIMATOR}
BLOCK = "reward_evaluation"  # the block of a configuration that makes it one of this loop
CENTER_PHASE, CENTER_SOURCE = "K", "center"
PHASES = {"A": V5_PHASES["A"], "B": V5_PHASES["B"], CENTER_PHASE: "matched center (the committed mean under each pair's seed; scored, never archived)",
          **{p: V5_PHASES[p] for p in ("D", "G", "H")}}
STOP_POINTS = V5_STOP_POINTS + (CENTER_PHASE,)
LOOP_VERSION = 1


# ---------------------------------------------------------------- numerics of the record (also used by the review)


def noise_variance(x) -> "float | None":
    """``sum_i (X_i[1] - X_i[2])^2 / (2 m)`` for ``x`` of shape (m, 2): the average conditional decoding variance of the statistic of one replicate, estimated within
    the directions from two independent decoding replicates. ``None`` unless there are exactly two replicates."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 2:
        return None
    return float(((x[:, 0] - x[:, 1]) ** 2).sum() / (2 * x.shape[0]))


def center_adjusted(reward_plus, reward_minus, center) -> np.ndarray:
    """``K[i, r] = (J_i+[r] + J_i-[r]) / 2 - J_i0[r]``: the pair average of a direction in a decoding replicate minus the centre's reward under the same seed."""
    return (np.asarray(reward_plus, dtype=np.float64) + np.asarray(reward_minus, dtype=np.float64)) / 2.0 - np.asarray(center, dtype=np.float64)


def estimator_record(eps, rewards) -> dict[str, Any]:
    """Of a covariance estimate from per-replicate direction rewards ``rewards`` (m, R): the gradient of the replicate average, the replicate gradients and scalars."""
    x = np.asarray(rewards, dtype=np.float64)
    gradient = log_scale_gradient(eps, x.mean(axis=1).tolist())
    replicate = torch.stack([log_scale_gradient(eps, x[:, r].tolist()) for r in range(x.shape[1])])
    two = x.shape[1] == 2
    return {"vector": gradient, "replicate_vectors": replicate,
            "summary": {"gradient_rms": float(gradient.norm()) / math.sqrt(gradient.numel()), "zero_gradient": not bool(gradient.any()),
                        "reward_std_over_directions": float(np.std(x.mean(axis=1))),
                        "replicates": {"gradient_rms": [float(g.norm()) / math.sqrt(g.numel()) for g in replicate],
                                       "cosine": cohort_math.cosine(replicate[0].numpy(), replicate[1].numpy()) if two else None,
                                       "reward_correlation": pearson(x[:, 0], x[:, 1]) if two else None},
                        "decoding_noise_variance": noise_variance(x)}}


# ---------------------------------------------------------------- settings


class CenterBaselineGaussian(DiagonalGaussian):
    """The diagonal Gaussian of an arm whose covariance estimate is made from centre-adjusted pair averages. The state, the sampling, the mean estimator and the update
    are the parent's; the log-scale gradient is the parent's function of other numbers (``K`` in place of ``M``), which this class names."""

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "log_scale_estimator": CENTER_ESTIMATOR, "covariance_baseline": "matched_center", "baseline_coefficient": 1.0}


@dataclass(frozen=True)
class M6Settings(AdaptiveSettings):
    """The fixed hyperparameters of an arm of this loop: those of ``AdaptiveSettings``, how the two signs of a pair are decoded, and the covariance reward."""

    pairing: str = "pairwise"
    baseline: str = "other_directions"

    STREAMS: ClassVar[tuple[str, ...]] = M6_SEED_STREAMS

    def __post_init__(self) -> None:
        if (self.pairing, self.baseline) not in ARMS:
            raise ValueError(f"an arm of this loop is one of {ARMS} (decoding of a pair, covariance reward); pairwise decoding with the baseline of the other directions "
                             "is the loop of iterative_adaptive")
        super().__post_init__()
        if self.greedy or not self.learn_covariance:
            raise ValueError("the arms of this loop sample their population and learn the covariance")

    # ---- the distribution

    def distribution(self, dimension: int) -> DiagonalGaussian:
        if self.baseline != "matched_center":
            return super().distribution(dimension)
        return CenterBaselineGaussian(self.sigma, dimension, learn_covariance=self.learn_covariance, covariance_learning_rate=self.covariance_learning_rate,
                                      normalize_trace=self.normalize_covariance_trace)

    # ---- seeds

    @property
    def independent_signs(self) -> bool:
        return self.pairing == "independent_signs"

    @property
    def center(self) -> bool:
        return self.baseline == "matched_center"

    def negative_population_seed(self, round: int, direction: int, replicate: int, chunk: int) -> int:
        """The decoding seed of the minus side of a pair when the two signs are decoded independently."""
        if not (1 <= round <= self.rounds and direction >= 0 and replicate >= 0 and 0 <= chunk < self.panel_chunks):
            raise ValueError("no such round, direction, replicate or block")
        return self._spawn("m6_negative_population", round, direction, replicate, chunk)

    def unit_seed(self, round: int, direction: int, replicate: int, chunk: int, sign: int) -> int:
        """The decoding seed of a population unit: the pair's, except for the minus side of an arm that decodes its signs independently."""
        if sign not in (1, -1):
            raise ValueError("sign is +1 or -1")
        if self.independent_signs and sign < 0:
            return self.negative_population_seed(round, direction, replicate, chunk)
        return self.population_seed(round, direction, replicate, chunk)

    def seed_schedule(self) -> dict[tuple, int]:
        out = super().seed_schedule()
        if self.independent_signs:
            out.update({("m6_negative_population", t, i, r, c): self.negative_population_seed(t, i, r, c)
                        for t in range(1, self.rounds + 1) for i in range(self.directions) for r in range(self.replicates) for c in range(self.train_chunks)})
        return out

    # ---- schedule

    @property
    def center_evaluations(self) -> int:
        """The centre's units of a round: a training block under the committed mean, once per direction and decoding replicate."""
        return self.directions * self.replicates * self.train_chunks if self.center else 0

    def attempts_per_round(self) -> dict[str, int]:
        a = super().attempts_per_round()
        if not self.center:
            return a
        return {"A": a["A"], "B": a["B"], CENTER_PHASE: self.directions * self.replicates * self.train_prompts, "D": a["D"], "G": a["G"]}

    def oracle_upper_bound(self) -> int:
        """The most new evaluations the run can make: those of the pairwise loop and every attempt of the centre, in every round."""
        return super().oracle_upper_bound() + self.rounds * self.attempts_per_round().get(CENTER_PHASE, 0)

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "M6Settings":
        """From a run configuration with a ``reward_evaluation`` block. Everything else is validated as the adaptive loop validates it."""
        block, p, u, seed = config.get(BLOCK), config["perturbation"], config["update"], config["seed"]
        if not isinstance(block, Mapping) or set(block) - {"decoding_pairing", "covariance_baseline", "baseline_coefficient", "note"} or p["distribution"] != DISTRIBUTION:
            raise ValueError(f"this loop needs perturbation.distribution {DISTRIBUTION!r} and a {BLOCK} block with decoding_pairing and covariance_baseline")
        pairing, baseline = block.get("decoding_pairing"), block.get("covariance_baseline")
        if pairing not in PAIRINGS or baseline not in BASELINES:
            raise ValueError(f"decoding_pairing is one of {PAIRINGS} and covariance_baseline one of {BASELINES}")
        if p["common_random_numbers"] != COMMON_RANDOM_NUMBERS[pairing] or u.get("covariance_estimator") != ESTIMATORS[baseline]:
            raise ValueError("perturbation.common_random_numbers and update.covariance_estimator must say what the reward_evaluation block says")
        if block.get("baseline_coefficient") != (1.0 if baseline == "matched_center" else None):
            raise ValueError("the matched-center baseline has the coefficient 1 exactly; the other arm has no baseline coefficient")
        if seed["streams"] != list(M6_SEED_STREAMS) or seed.get("negative_population_derivation") != NEGATIVE_SEED_DERIVATION:
            raise ValueError(f"the seed streams are {M6_SEED_STREAMS} and the minus side's seed is derived by {NEGATIVE_SEED_DERIVATION!r}")
        center, tr = config.get("center_evaluation"), config["training"]
        if (center is not None) != (baseline == "matched_center"):
            raise ValueError("a center_evaluation block belongs to the matched-center arm, and to no other")
        if center is not None and ({k: center.get(k) for k in ("prompts", "candidates_per_prompt", "temperature", "per", "decoding_seed", "state", "archived")}
                                   != {"prompts": tr["prompts"], "candidates_per_prompt": 1, "temperature": tr["temperature"], "per": "direction_and_decoding_replicate",
                                       "decoding_seed": "of_the_pair", "state": "committed_mean_before_the_update", "archived": False}):
            raise ValueError("the centre is the committed mean before the update on the training prompts, once per direction and decoding replicate, under the pair's "
                             "seed and temperature, one candidate per prompt, and is never archived")
        pairwise = {**config, "perturbation": {**p, "common_random_numbers": "pairwise"}, "update": {**u, "covariance_estimator": LOG_SCALE_ESTIMATOR},
                    "seed": {**seed, "streams": list(V5_SEED_STREAMS)}}
        base = AdaptiveSettings.from_config(pairwise)
        return cls(**{f.name: getattr(base, f.name) for f in fields(AdaptiveSettings)}, pairing=pairing, baseline=baseline)


def settings_class(config: Mapping[str, Any]) -> "type | None":
    """The settings class of a configuration of the diagonal Gaussian loops: this loop's with a ``reward_evaluation`` block, the adaptive loop's without, ``None`` for
    a configuration of another distribution."""
    if config.get("perturbation", {}).get("distribution") != DISTRIBUTION:
        return None
    return M6Settings if BLOCK in config else AdaptiveSettings


# ---------------------------------------------------------------- the loop


class IterativeESM6(IterativeESAdaptive):
    """Runs the rounds of one arm of M6. One object per run; see the module docstring and ``IterativeESAdaptive``."""

    STOP_POINTS = STOP_POINTS

    def __init__(self, model, tokenizer, space, oracle, archive, settings: M6Settings, out_dir, **kwargs: Any) -> None:
        if not isinstance(settings, M6Settings):
            raise ValueError("the settings must be M6Settings")
        stop = kwargs.get("stop_after")
        if stop is not None and stop[1] == CENTER_PHASE and not settings.center:
            raise ValueError("only the matched-center arm has a phase K to stop after")
        if settings.center:
            self.PHASES = PHASES  # the phases of this arm, in the order of their work: the accounting of a round has one block per phase
        super().__init__(model, tokenizer, space, oracle, archive, settings, out_dir, **kwargs)
        self._initial = frozenset(archive.initial_labels())  # the GA sequences: their labels are answered without a query
        #: Every sequence a centre unit scored, by the round that first did: its fitness and whether that was a new oracle evaluation. Rebuilt when a run is replayed.
        self._center_scored: dict[tuple[int, ...], dict[str, Any]] = {}
        self._center_round: "dict[str, Any] | None" = None

    # ---------------------------------------------------------------- phase B and the centre

    def _population_seed(self, t, direction, replicate, chunk, sign):
        return self.settings.unit_seed(t, direction, replicate, chunk, sign)

    def _population(self, t, prompts, cohorts, acc, mean_before):
        pop = super()._population(t, prompts, cohorts, acc, mean_before)
        if not self.settings.center:
            return pop
        self._done(t, "B")  # a stop after the population comes before the centre's first unit
        pop["center"] = self._center(t, prompts, cohorts, acc[CENTER_PHASE], mean_before)
        self._done(t, CENTER_PHASE)
        return pop

    def _center(self, t, prompts, cohorts, acc, mean_before) -> dict[str, Any]:
        """Phase K: the committed mean on the training blocks, once per direction and decoding replicate, under the seed of that direction's pair. Scored, never staged."""
        s = self.settings
        if not self.space.is_at_committed() or not torch.equal(self.mean(), mean_before) or not torch.equal(self.space.get_coordinates(), mean_before):
            raise RuntimeError("the centre is evaluated at the committed mean, before the update")
        m, replicates, chunks, n, size = s.directions, s.replicates, s.train_chunks, s.train_prompts, s.chunk
        per_prompt = np.zeros((m, replicates, n))
        outputs = np.empty((m, replicates, n), dtype=object)
        scored: dict[tuple[int, ...], dict[str, Any]] = {}
        seeds, copies, parsed = [], 0, 0
        for i in range(m):
            for r in range(replicates):
                for c in range(chunks):
                    seed = s.population_seed(t, i, r, c)  # the seed both signs of direction i have in this replicate and block
                    index = (i * replicates + r) * chunks + c
                    block, _ = self._block(prompts, cohorts, c)
                    row = self._evaluate(t, CENTER_PHASE, CENTER_SOURCE, block, 1, seed, s.train_temperature, index=index,
                                         extra={"replicate": r, "chunk": c, "unit": unit_id(t, CENTER_PHASE, index), "center_of_direction": i})
                    seeds.append(seed)
                    table = prompt_table(row, block)
                    where = slice(c * size, (c + 1) * size)
                    per_prompt[i, r, where] = table["reward_sum"] / table["attempts"]
                    outputs[i, r, where] = [sequence_id(x) if x is not None else None for x in row["parsed"]]
                    copies, parsed = copies + int(table["copies"].sum()), parsed + int(table["parsed"].sum())
                    self._count_center(t, row, acc, scored)
        if not self.space.is_at_committed() or not torch.equal(self.space.get_coordinates(), mean_before):
            raise RuntimeError("the centre's evaluations moved the model")
        self._center_round = {"round": t, "scored": scored, "copies": copies, "parsed": parsed}
        return {"per_prompt": per_prompt, "reward": per_prompt.mean(axis=2), "outputs": outputs, "decoding_seeds": seeds}

    def _count_center(self, t: int, row: Mapping[str, Any], acc: dict, scored: dict) -> None:
        """The accounting of one centre unit: what the shared loop counts when it stages an evaluation, without staging anything."""
        acc["generation_seconds"] += row["seconds"]
        acc["scoring_seconds"] += row["scoring_seconds"]
        for sequence, fitness, hit in zip(row["parsed"], row["fitness"], row["cache_hit"]):
            acc["generation_attempts"] += 1
            if sequence is None:
                acc["parse_failures"] += 1
                continue
            key = tuple(sequence)
            acc["parsed_candidate_occurrences"] += 1
            acc["oracle_submissions"] += 1
            new = key not in self._initial and hit is False
            if key in self._initial:
                acc["cache_hits_from_initial_archive"] += 1
            elif new:
                acc["new_oracle_evaluations"] += 1
                self.archive.evaluations += 1  # the ordinal of the next label the archive receives stays the ledger's ordinal
            else:
                acc["cache_hits_from_this_run"] += 1
            acc["_parsed"].add(key)
            acc["_scored"].add(key)
            if fitness is not None:
                acc["feasible_occurrences"] += 1
                acc["_feasible"].add(key)
                if key not in self.archive.entries:
                    acc["_novel_feasible"].add(key)
            scored.setdefault(key, {"fitness": fitness, "new_evaluation": new})
            self._center_scored.setdefault(key, {"round": t, "fitness": fitness, "new_evaluation": new})

    # ---------------------------------------------------------------- phase C

    def _covariance_rewards(self, pop, pair_means):
        if not self.settings.center:
            return pair_means
        reward = pop["reward"]
        k = center_adjusted(reward[:, :, 0], reward[:, :, 1], pop["center"]["reward"]).mean(axis=1)  # K_i: averaged over the decoding replicates
        if not np.isfinite(k).all():
            raise ValueError("a centre-adjusted reward is NaN or infinite; nothing was changed")
        return k

    def _update(self, t, pop, cohorts, training):
        s = self.settings
        eps = torch.stack(pop["directions"])
        update, block = super()._update(t, pop, cohorts, training)  # the mean's update is the pairwise loop's; the covariance update uses what _covariance_rewards returned

        # ---- the record: nothing below is an input of an update, a draw or a selection
        reward = pop["reward"]
        d, m_pair = reward[:, :, 0] - reward[:, :, 1], (reward[:, :, 0] + reward[:, :, 1]) / 2.0  # D[i, r], M[i, r]
        unadjusted = estimator_record(eps, m_pair)
        record: dict[str, Any] = {
            "decoding_pairing": s.pairing, "covariance_baseline": s.baseline, "applied_covariance_estimator": ESTIMATORS[s.baseline], "version": LOOP_VERSION,
            "decoding_noise_variance": {"D": noise_variance(d), "M": noise_variance(m_pair)},
            "variance_over_directions": {"D": float(np.var(d.mean(axis=1), ddof=1)), "M": float(np.var(m_pair.mean(axis=1), ddof=1))},
            "definition": "decoding_noise_variance(X) = sum_i (X_i[1] - X_i[2])^2 / (2 m): the conditional decoding variance of X in one replicate, from the two "
                          "independent decoding replicates of every direction; variance_over_directions: the sample variance of the replicate-averaged X over the directions",
            "other_directions": unadjusted["summary"]}
        if s.independent_signs:
            negative = [[[s.negative_population_seed(t, i, r, c) for c in range(s.train_chunks)] for r in range(s.replicates)] for i in range(s.directions)]
            training.update(negative_population_seeds=negative)
        if s.center:
            j0 = pop["center"]["reward"]  # J0[i, r]
            k = center_adjusted(reward[:, :, 0], reward[:, :, 1], j0)
            adjusted = estimator_record(eps, k)
            applied = torch.tensor(block["covariance_vector"], dtype=torch.float64)
            if not torch.equal(adjusted["vector"], applied):
                raise RuntimeError(f"round {t}: the covariance gradient that was applied is not the centre-adjusted one")
            previous = self.summaries[-1]["gradient"].get("unadjusted_covariance_vector") if self.summaries else None
            v_m, v_k = record["decoding_noise_variance"]["M"], noise_variance(k)
            slope = float(np.cov(m_pair.ravel(), j0.ravel())[0, 1] / np.var(j0.ravel(), ddof=1)) if np.var(j0.ravel()) > 0 else None
            record["decoding_noise_variance"].update(J0=noise_variance(j0), K=v_k)
            record["variance_over_directions"].update(J0=float(np.var(j0.mean(axis=1), ddof=1)), K=float(np.var(k.mean(axis=1), ddof=1)))
            record.update(
                matched_center=adjusted["summary"],
                noise_ratio_K_over_M=(v_k / v_m) if v_k is not None and v_m else None,
                center={"reward_mean": float(j0.mean()), "reward_std": float(j0.std()),
                        "correlation_with_the_pair_average": pearson(m_pair.ravel(), j0.ravel()),
                        "correlation_of_the_replicate_differences": (pearson(m_pair[:, 0] - m_pair[:, 1], j0[:, 0] - j0[:, 1]) if s.replicates == 2 else None),
                        "slope_of_the_pair_average_on_the_center": slope,
                        "note": "correlation_with_the_pair_average: over every direction and replicate; correlation_of_the_replicate_differences: of M[i,1] - M[i,2] with "
                                "J0[i,1] - J0[i,2], the relation within a direction (the direction's own effect is in neither difference); the slope is descriptive: the "
                                "baseline's coefficient is exactly one and is never fitted"},
                cosine_of_the_two_estimates=cohort_math.cosine(adjusted["vector"].numpy(), unadjusted["vector"].numpy()),
                unadjusted_cosine_with_the_previous_round=(cohort_math.cosine(unadjusted["vector"].numpy(), np.asarray(previous)) if previous is not None else None))
            # In this arm the fields the adaptive loop writes for "the covariance estimate" describe the applied one: the centre-adjusted estimate.
            update["covariance"]["replicates"] = {"gradient_rms": adjusted["summary"]["replicates"]["gradient_rms"], "cosine": adjusted["summary"]["replicates"]["cosine"],
                                                  "pair_mean_correlation": adjusted["summary"]["replicates"]["reward_correlation"]}
            update["covariance"]["pair_mean_std"], update["covariance"]["pair_mean_range"] = float(np.std(k.mean(axis=1))), float(np.ptp(k.mean(axis=1)))
            update["covariance"]["note"] = "replicates, pair_mean_std and pair_mean_range describe the centre-adjusted rewards K the applied estimate was made from"
            block["covariance_estimator"] = CENTER_ESTIMATOR
            block["center_rewards"], block["replicate_center_rewards"] = j0.mean(axis=1).tolist(), j0.tolist()
            block["adjusted_pair_means"], block["replicate_adjusted_pair_means"] = k.mean(axis=1).tolist(), k.tolist()
            block["unadjusted_covariance_vector"] = unadjusted["vector"].tolist()
            training.update(replicate_log_scale_gradients=adjusted["replicate_vectors"].tolist(), unadjusted_log_scale_gradient=unadjusted["vector"].tolist(),
                            unadjusted_replicate_log_scale_gradients=unadjusted["replicate_vectors"].tolist(), center_rewards=j0.mean(axis=1).tolist(),
                            replicate_center_rewards=j0.tolist(), adjusted_pair_means=k.mean(axis=1).tolist(), replicate_adjusted_pair_means=k.tolist(),
                            center_prompt_rewards=pop["center"]["per_prompt"].tolist(), center_seeds=pop["center"]["decoding_seeds"])
        block[BLOCK] = record
        return update, block

    # ---------------------------------------------------------------- the summary

    def _reward_evaluations(self) -> int:
        return super()._reward_evaluations() + self.settings.center_evaluations

    def _extend(self, summary, context):
        super()._extend(summary, context)
        s, t = self.settings, summary["round"]
        summary[BLOCK] = {"decoding_pairing": s.pairing, "covariance_baseline": s.baseline, "version": LOOP_VERSION}
        summary["m6_loop_version"] = LOOP_VERSION
        if s.independent_signs:
            summary["population"]["common_random_numbers"] = ("none between the two signs: the plus side has the seed of the pairwise loop (one per direction, replicate and "
                                                               "block), the minus side a seed of its own stream with the same key")
            summary["population"]["negative_decoding_seeds"] = [s.negative_population_seed(t, i, r, c) for i in range(s.directions) for r in range(s.replicates)
                                                                for c in range(s.train_chunks)]
        if not s.center:
            return
        record = self._center_round
        if record is None or record["round"] != t:
            raise RuntimeError("the round has no record of its centre")
        archive, acc = self.archive, summary["accounting"][CENTER_PHASE]
        scored, incumbent = record["scored"], archive.best().fitness
        only = {k: v for k, v in scored.items() if k not in archive.entries}
        first = {k: v for k, v in self._center_scored.items() if v["new_evaluation"]}
        summary["center"] = {
            "evaluations": s.center_evaluations, "generation_attempts": acc["generation_attempts"], "new_oracle_evaluations": acc["new_oracle_evaluations"],
            "parse_rate": record["parsed"] / acc["generation_attempts"], "feasible_rate": acc["feasible_occurrences"] / acc["generation_attempts"],
            "copy_rate": record["copies"] / acc["generation_attempts"],
            "distinct_scored_sequences": len(scored),
            "in_the_archive_at_the_end_of_the_round": len(scored) - len(only),
            "center_only": len(only), "center_only_feasible": sum(v["fitness"] is not None for v in only.values()),
            "center_only_above_the_archive_incumbent": sum(v["fitness"] is not None and v["fitness"] > incumbent for v in only.values()),
            "best_center_only_fitness": max((v["fitness"] for v in only.values() if v["fitness"] is not None), default=None),
            "cumulative": {"sequences_first_scored_by_the_center": len(first),
                           "of_them_archived_later_through_the_search_pipeline": sum(k in archive.entries for k in first),
                           "of_them_center_only": sum(k not in archive.entries for k in first)},
            "note": "a centre output is a control variate: scored through the arm's oracle and counted in phase K, never staged. in_the_archive: the sequence is a GA "
                    "sequence or was produced by the population, the mean's evaluations or the acquisition (by this round's end); center_only: it is in no archive, "
                    "collection, seed set or panel, whatever its fitness. center_only_above_the_archive_incumbent is a count for the record and is never acted on."}
        if CENTER_SOURCE in archive.sources:
            raise RuntimeError("the archive accepts centre outputs: they must never be staged")
        self._center_round = None
