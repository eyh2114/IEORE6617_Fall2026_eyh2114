"""Iterative ES with an adaptive diagonal Gaussian search distribution (M5): the round loop of ``iterative_v5`` with learned exploration scales.

The loop of ``iterative_v5`` (read its docstring first: panel, units, seeds,
phases, resume) with one thing replaced: the population is drawn from

    Z ~ N(mu, sigma^2 diag(s^2)),    s = exp(l),

and the round updates the log relative standard deviations ``l`` as well as
the mean ``mu`` (``diagonal.DiagonalGaussian``; read that docstring for the
two estimators and the update). ``l`` starts at zero: the first round's
population is the isotropic one, and the first covariance update is felt in
the second round. Everything else is the V5 loop, unchanged and not copied:
panel, units, decoding seeds and pairwise common random numbers, the mean's
evaluations, elite seeds, refinement, acquisition, archive, accounting,
checkpoint and resume.

**Sampling (phase B).** The standardized draw ``eps_i`` of a direction is the
draw of the isotropic runs: a function of ``(master seed, round, direction)``
alone, from the same stream. The scales enter no draw and no seed; no new
random number exists. The candidates are ``mu +- sigma s eps_i``.

**The two estimates and the two updates (phase C).** Both come from the one
population of the frozen state ``(mu_t, l_t)``; no model is evaluated for the
covariance. With ``J`` averaged over the decoding replicates and the training
prompts, ``D_i = J_i+ - J_i-`` and ``M_i = (J_i+ + J_i-) / 2``:

    g_mu = sum_i D_i (eps_i / s) / (2 m sigma),      mu <- mu + update_rms * g_mu / rms(g_mu)
    g_l  = sum_i (M_i - mean(M)) (eps_i^2 - 1) / (m - 1),      l <- l + eta_l g_l   [then, if asked, l <- l - log(mean(exp(2 l))) / 2]

The order: the covariance update is proposed and validated (nothing changes;
an invalid one stops the run), the mean update is computed, checked and
committed by the V5 loop on the score directions ``eps_i / s`` (a gradient
that is not finite stops the run before the mean moves), and then the
validated log-scales are committed. A mean gradient that is exactly zero
moves no mean and does not stop the covariance update; a covariance gradient
that is exactly zero leaves the log-scales bit for bit and does not stop the
mean update. The model is never touched by a covariance update: the scales
are numbers of the distribution, the adapter holds the committed mean.

**What uses the scales.** The population only. The mean's evaluations (A, D)
and the refinement use the committed mean, as before; no model is sampled
from the distribution for the refinement.

**Without covariance learning** (``learn_covariance`` false) ``l`` stays zero
and every number of the run that the isotropic loop also computes is the
isotropic loop's, bit for bit; the covariance gradient is computed from the
same observations and recorded as a diagnostic, never applied.

**The record.** ``training.json`` of a round holds the full vectors (mean and
log-scales before and after, scales, coordinate standard deviations, the
covariance diagonal, both raw gradients, the raw log-scale update, the change
after the normalization, the pair averages and differences, per direction and
per decoding replicate, beside the prompt-level rewards the V5 loop writes);
the round's summary holds scalars (``distribution``). ``checkpoint/state.json``
holds the distribution's state beside the optimizer's. A resumed run replays
every completed round and compares the mean, the log-scales and the hashes of
the round's files with the saved ones; on another machine, where the replayed
numbers can differ from the saved ones by rounding, the saved mean and the
saved log-scales are kept (``iterative_v2``, "Resume on another machine").
Nothing recorded here is an input of an update, a draw or a selection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any, Mapping

import numpy as np
import torch

from . import cohorts as cohort_math
from .diagonal import (DIAGONAL_VERSION, LOG_SCALE_ESTIMATOR, MEAN_ESTIMATOR, DiagonalGaussian, DistributionError, component_grams, expected_weight_perturbation,
                       scale_summary, weight_perturbation)
from .iterative_v2 import RESTORE_TOLERANCE
from .iterative_v3 import pearson
from .iterative_v5 import IterativeESV5, V5Settings

#: The keys of ``perturbation`` this loop adds to those of the V5 loop.
DISTRIBUTION_KEYS = ("learn_covariance", "covariance_learning_rate", "normalize_covariance_trace", "initial_log_scale")
DISTRIBUTION = "diagonal_gaussian"
LOOP_VERSION = 1


@dataclass(frozen=True)
class AdaptiveSettings(V5Settings):
    """The fixed hyperparameters of one arm: those of ``V5Settings`` and the three of the distribution. The seed streams are those of the V5 loop."""

    learn_covariance: bool = False
    covariance_learning_rate: "float | None" = None  # eta_l; given when, and only when, the covariance is learned
    normalize_covariance_trace: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.update != "gradient":
            raise ValueError("the adaptive loop follows the ES gradient: it has no random-direction control")
        if self.directions < 2:
            raise ValueError("the covariance estimator needs at least two directions")
        self.distribution(1)  # validates the three settings together

    def distribution(self, dimension: int) -> DiagonalGaussian:
        """The search distribution at its start (``l = 0``) for a space of ``dimension`` coordinates."""
        return DiagonalGaussian(self.sigma, dimension, learn_covariance=self.learn_covariance, covariance_learning_rate=self.covariance_learning_rate,
                                normalize_trace=self.normalize_covariance_trace)

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "AdaptiveSettings":
        """From a run configuration with ``perturbation.distribution: diagonal_gaussian``. Everything else is validated as the V5 loop validates it."""
        p, u = config["perturbation"], config["update"]
        if p["distribution"] != DISTRIBUTION or not set(DISTRIBUTION_KEYS) <= set(p):
            raise ValueError(f"the adaptive loop needs perturbation.distribution {DISTRIBUTION!r} with {DISTRIBUTION_KEYS}")
        if p["initial_log_scale"] != "zero":
            raise ValueError("the log standard deviations start at zero: the isotropic distribution")
        if u.get("covariance_estimator") != LOG_SCALE_ESTIMATOR or u.get("mean_estimator") != MEAN_ESTIMATOR:
            raise ValueError("update.mean_estimator and update.covariance_estimator must name the two estimators of diagonal.py")
        isotropic = {**config, "perturbation": {**{k: v for k, v in p.items() if k not in DISTRIBUTION_KEYS}, "distribution": "isotropic_gaussian"}}
        base = V5Settings.from_config(isotropic)
        return cls(**{f.name: getattr(base, f.name) for f in fields(V5Settings)}, learn_covariance=p["learn_covariance"],
                   covariance_learning_rate=p["covariance_learning_rate"], normalize_covariance_trace=p["normalize_covariance_trace"])


class IterativeESAdaptive(IterativeESV5):
    """Runs the rounds of one arm with a diagonal Gaussian search distribution. One object per run; see the module docstring and ``IterativeESV5``.

    ``lora_scaling`` is the factor ``alpha / r`` of the adapter's effective
    update (it scales the reported weight perturbations and nothing else).
    """

    def __init__(self, model, tokenizer, space, oracle, archive, settings: AdaptiveSettings, out_dir, *, lora_scaling: float = 1.0, **kwargs: Any) -> None:
        if not isinstance(settings, AdaptiveSettings):
            raise ValueError("the settings must be AdaptiveSettings")
        super().__init__(model, tokenizer, space, oracle, archive, settings, out_dir, **kwargs)
        self.distribution = settings.distribution(space.dimension)  # replaces the isotropic distribution of the shared loop
        self.lora_scaling = float(lora_scaling)
        self._groups = list(getattr(space, "ranks", [space.dimension]))
        self._grams = component_grams(space.reference, space.b_names) if hasattr(space, "b_names") else None
        self._round_record: "dict[str, Any] | None" = None  # what phase C leaves for the round's summary

    # ---------------------------------------------------------------- phase C

    def _update(self, t, pop, cohorts, training):
        """Phase C: both estimates from the frozen state, the mean's update by the V5 loop on the score directions, then the commit of the validated log-scales."""
        s, dist = self.settings, self.distribution
        eps = torch.stack(pop["directions"])  # the standardized draws: (directions, coordinates)
        reward = pop["reward"]  # J of a perturbed model in one decoding replicate, over its training prompts: direction, replicate, sign
        j_plus, j_minus = reward[:, :, 0].mean(axis=1), reward[:, :, 1].mean(axis=1)  # averaged over the decoding replicates: one J per direction and sign (the V5 loop's reward_plus, reward_minus)
        pair_means = (j_plus + j_minus) / 2.0  # M_i
        if not np.isfinite(pair_means).all():
            raise DistributionError("a reward of the population is NaN or infinite; nothing was changed")
        mean_before, log_scale_before, scale_before = self.mean(), dist.log_scale, dist.scale

        proposal = dist.propose(eps, self._covariance_rewards(pop, pair_means).tolist())  # validated; raises before anything is changed
        scored = {**pop, "directions": list(dist.score_directions(eps))}  # eps / s: the V5 loop's estimate on them is g_mu, and its diagnostics decompose that estimate
        update, block = super()._update(t, scored, cohorts, training)  # computes, checks and commits the mean (or records a no-op); raises before the commit on a gradient that is not finite
        adapter_before = self._adapter_digest()
        dist.commit(proposal)
        if self._adapter_digest() != adapter_before or not self.space.is_at_committed() or not torch.equal(self.space.get_coordinates(), self.mean()):
            raise RuntimeError(f"the covariance update of round {t} changed the model")

        # ---- the record: nothing below is an input of an update, a draw or a selection
        replicate_means = (reward[:, :, 0] + reward[:, :, 1]) / 2.0  # M[i, r]
        replicate_gradients = torch.stack([dist.log_scale_gradient(eps, replicate_means[:, r].tolist()) for r in range(s.replicates)])
        offsets = self.settings.sigma * (scale_before * eps)  # the displacements the population used
        realized = offsets.norm(dim=1)
        covariance = {
            **proposal.summary(),
            "pair_mean_std": float(np.std(pair_means)), "pair_mean_range": float(np.max(pair_means) - np.min(pair_means)),
            "cosine_with_the_previous_round_gradient": (cohort_math.cosine(proposal.gradient.numpy(), np.asarray(self._previous_log_scale_gradient()))
                                                        if self._previous_log_scale_gradient() is not None else None),
            "replicates": {"gradient_rms": [float(g.norm()) / math.sqrt(g.numel()) for g in replicate_gradients],
                           "cosine": (cohort_math.cosine(replicate_gradients[0].numpy(), replicate_gradients[1].numpy()) if s.replicates == 2 else None),
                           "pair_mean_correlation": pearson(replicate_means[:, 0], replicate_means[:, 1]) if s.replicates == 2 else None},
            "by_layer": self._by_layer(proposal),
        }
        update["covariance"] = covariance
        block["estimator"] = (f"{MEAN_ESTIMATOR}; J averaged over the decoding replicates and the training prompts before the difference; s the relative standard "
                              "deviations the population was drawn with")
        block["covariance_estimator"] = LOG_SCALE_ESTIMATOR
        block["pair_means"] = pair_means.tolist()
        block["replicate_pair_means"] = replicate_means.tolist()
        block["covariance_vector"] = proposal.gradient.tolist()
        after = dist.log_scale
        training.update(
            distribution={"name": dist.name, "sigma": s.sigma, "learn_covariance": s.learn_covariance, "covariance_learning_rate": s.covariance_learning_rate,
                          "normalize_covariance_trace": s.normalize_covariance_trace, "version": DIAGONAL_VERSION},
            mean_before_update=mean_before.tolist(), mean_after_update=self.mean().tolist(),
            scale_before=scale_before.tolist(), coordinate_std_before=(s.sigma * scale_before).tolist(), covariance_diagonal_before=((s.sigma * scale_before) ** 2).tolist(),
            scale_after=torch.exp(after).tolist(), coordinate_std_after=(s.sigma * torch.exp(after)).tolist(), covariance_diagonal_after=((s.sigma * torch.exp(after)) ** 2).tolist(),
            covariance_update=proposal.to_dict(), replicate_log_scale_gradients=replicate_gradients.tolist(),
            reward_plus=j_plus.tolist(), reward_minus=j_minus.tolist(), pair_differences=(j_plus - j_minus).tolist(), pair_means=pair_means.tolist(),
            replicate_reward_plus=reward[:, :, 0].tolist(), replicate_reward_minus=reward[:, :, 1].tolist(),
            population_displacement_norms=realized.tolist())
        self._round_record = {
            "log_scale_before": log_scale_before.tolist(), "log_scale_after": after.tolist(), "update": covariance,
            "population": {"state": scale_summary(log_scale_before, s.sigma, self._groups),
                           "displacement_norm": {"mean": float(realized.mean()), "min": float(realized.min()), "max": float(realized.max()), "rms": float(realized.pow(2).mean().sqrt()),
                                                 "expected_rms": s.sigma * float(scale_before.pow(2).sum().sqrt())},
                           "weight_perturbation": self._weight_perturbation(log_scale_before, offsets)},
            "after_update": {"state": scale_summary(after, s.sigma, self._groups), "weight_perturbation": self._weight_perturbation(after, None)},
        }
        return update, block

    def _covariance_rewards(self, pop, pair_means: np.ndarray) -> np.ndarray:
        """The reward of every direction that enters the covariance estimate: the pair averages ``M_i``. A later loop may subtract a baseline measured for the direction
        (``iterative_m6``); the estimator is the same function of what is returned here."""
        return pair_means

    def _restore_saved(self, t) -> None:
        """On the replay of a saved round: the saved mean (the V2 loop) and the saved log standard deviations in place of the recomputed ones where they differ
        by rounding only. Nothing is done on the machine that wrote the round; a difference above the tolerance stops the run."""
        super()._restore_saved(t)
        saved = self._saved.get(t)
        if saved is None:
            return
        target, now = torch.tensor(saved["distribution"]["log_scale_after"], dtype=torch.float64), self.distribution.log_scale
        if now.shape == target.shape and torch.equal(now, target):
            return
        gap = float((now - target).abs().max()) if now.shape == target.shape else math.inf
        if not gap <= RESTORE_TOLERANCE:
            raise RuntimeError(f"replaying the log did not reproduce the saved log standard deviations of round {t}")
        self.distribution.set_log_scale(target)
        self._round_record["log_scale_after"] = target.tolist()
        self.restored.setdefault(t, {})["log_scale_max_abs_deviation"] = gap

    def _adapter_digest(self) -> str:
        """A digest of the adapter tensors the model holds now (the committed mean, outside a candidate)."""
        import hashlib

        digest = hashlib.sha256()
        for name in sorted(self.space.params):
            digest.update(name.encode())
            digest.update(self.space.params[name].detach().cpu().numpy().tobytes())
        return digest.hexdigest()[:16]

    def _previous_log_scale_gradient(self):
        return self.summaries[-1]["gradient"]["covariance_vector"] if self.summaries else None

    def _by_layer(self, proposal) -> list[dict[str, Any]]:
        out, start = [], 0
        for index, size in enumerate(self._groups):
            g, c = proposal.gradient[start:start + size], proposal.change[start:start + size]
            out.append({"layer": index, "gradient_mean": float(g.mean()), "gradient_rms": float(g.norm()) / math.sqrt(size), "change_mean": float(c.mean()),
                        "change_rms": float(c.norm()) / math.sqrt(size)})
            start += size
        return out

    def _weight_perturbation(self, log_scale, offsets) -> "dict[str, Any] | None":
        """The expected squared change of the effective weights under the distribution, and what the population's displacements realized."""
        if self._grams is None:
            return None
        out = expected_weight_perturbation(self._grams, log_scale, self.settings.sigma, self.lora_scaling)
        if offsets is not None:
            realized = weight_perturbation(self._grams, offsets, self.lora_scaling)
            out["realized_squared"] = {"mean": float(realized.mean()), "min": float(realized.min()), "max": float(realized.max())}
        return out

    # ---------------------------------------------------------------- the summary and the checkpoint

    def _extend(self, summary, context):
        super()._extend(summary, context)
        record, t = self._round_record, summary["round"]
        if record is None:
            raise RuntimeError("the round has no record of its distribution")
        summary["distribution"] = {**self.distribution.describe(), **record}
        summary["adaptive_loop_version"] = LOOP_VERSION
        saved = self._saved.get(t)
        if saved is not None and (saved["distribution"]["log_scale_before"] != record["log_scale_before"] or saved["distribution"]["log_scale_after"] != record["log_scale_after"]):
            raise RuntimeError(f"replaying the log did not reproduce the saved log standard deviations of round {t}")
        if self.distribution.log_scale.tolist() != record["log_scale_after"]:
            raise RuntimeError("the distribution does not hold the log standard deviations the round committed")
        self._round_record = None

    def _state(self, t, summary):
        return {**super()._state(t, summary), "distribution": self.distribution.state_dict()}
