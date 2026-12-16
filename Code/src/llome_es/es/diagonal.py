"""An adaptive diagonal Gaussian search distribution for ES: ordinary search gradients for the mean and the log standard deviations.

The distribution over the coordinates ``z`` of a search space is

    Z ~ N(mu, sigma^2 diag(s^2)),    s = exp(l),

with a fixed reference scale ``sigma`` and two learned vectors: the mean
``mu`` (kept by ``optimizer.SearchOptimizer``, as in the isotropic runs) and
the log relative standard deviations ``l`` (kept here). ``l = 0`` is the
isotropic distribution ``N(mu, sigma^2 I)`` exactly.

Three vectors are kept apart for a direction ``i``:

``eps_i``                    the standardized draw, ``eps_i ~ N(0, I)`` (``direction``: the draw of the isotropic runs,
                             a function of its seed alone; the scales never enter a draw);
``sigma * s * eps_i``        the displacement in the coordinates (``offset``);
``mu +- sigma * s * eps_i``  the two antithetic candidates.

No direction is normalized or rescaled.

**The two estimators.** With ``J_i+`` and ``J_i-`` the rewards of the two
candidates of direction ``i``, ``D_i = J_i+ - J_i-`` and
``M_i = (J_i+ + J_i-) / 2``, for ``m`` directions:

    g_mu = sum_i D_i (eps_i / s) / (2 m sigma)                      (``mean_gradient``)
    g_l  = sum_i (M_i - mean(M)) (eps_i^2 - 1) / (m - 1)            (``log_scale_gradient``)

Both are the score-function (search-gradient) estimators of the gradient of
``F(mu, l) = E[J(Z)]``: the score of the mean is ``eps / (sigma s)``, the
score of the log standard deviation is ``eps^2 - 1``, the same for the two
signs of a pair. Averaging the two signs' contributions gives ``D_i`` in the
first and ``M_i`` in the second. The second subtracts a baseline: for
direction ``i`` the mean of the pair averages of the *other* directions, which
is ``(M_i - mean(M)) m / (m - 1)`` and gives the denominator ``m - 1``. It
needs ``m >= 2``. Division by ``s`` in the first is what makes it the gradient
with respect to the mean of a non-isotropic distribution; at ``s = 1`` it is
the isotropic estimator of ``gradient.antithetic_gradient_vector``, computed
by the same operations in the same order.

**The update of the log standard deviations** is plain gradient ascent,

    l <- l + eta_l g_l,

with no normalization of the gradient. With ``normalize_trace`` the result is
then shifted by one constant so that ``mean(s^2) = 1``,

    l <- l - (1/2) log(mean(exp(2 l))),

which leaves every ratio ``s_j / s_k`` as it was and the trace of the
covariance at ``d sigma^2``. This is a renormalization after the update, not
the gradient of a trace-constrained objective.

There is no safeguard: no clipping, bound, ratio limit, entropy term,
shrinkage, momentum, adaptive rate, acceptance test or signal-to-noise
threshold. What exists is numerical integrity: a gradient, a log-scale or a
standard deviation that is not finite, a standard deviation that is zero, or a
displacement that is not finite raises ``DistributionError`` before anything
is changed. Nothing is repaired or clipped.

A proposed update (``propose``) and its commit (``commit``) are two steps so
that a loop can compute both gradients from one frozen state, validate both
updates, and only then change the mean and the scales.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch

from .gradient import antithetic_gradient_vector
from .optimizer import SearchOptimizer, UpdateSettings
from .parameterization import sample_z

#: Raise with any change that alters a number this module computes.
DIAGONAL_VERSION = 1
MEAN_ESTIMATOR = "g_mu = sum_i D_i (eps_i / s) / (2 m sigma), D_i = J_i+ - J_i-"
LOG_SCALE_ESTIMATOR = "g_l = sum_i (M_i - mean(M)) (eps_i^2 - 1) / (m - 1), M_i = (J_i+ + J_i-) / 2"


class DistributionError(ValueError):
    """A distribution state, an update of it or a displacement drawn from it is not numerically valid. Nothing was changed."""


def _vector(x, name: str) -> torch.Tensor:
    v = torch.as_tensor(x, dtype=torch.float64).detach().cpu().flatten()
    if v.numel() == 0:
        raise ValueError(f"{name} is empty")
    return v


def _rms(x: torch.Tensor) -> float:
    return float(x.norm()) / math.sqrt(x.numel())


# ---------------------------------------------------------------- the estimators


def score_directions(directions, scale) -> torch.Tensor:
    """``eps / s``: the standardized draws divided by the relative standard deviations (the score of the mean, times ``sigma``)."""
    e = torch.as_tensor(directions, dtype=torch.float64)
    return e / torch.as_tensor(scale, dtype=torch.float64)


def mean_gradient(directions, differences, sigma: float, scale) -> torch.Tensor:
    """``sum_i D_i (eps_i / s) / (2 m sigma)``: the antithetic estimate of the gradient of the expected reward with respect to the mean.

    ``directions`` are the standardized draws (m, d), ``differences`` the
    ``D_i``. At ``scale = 1`` the division changes no bit and the result is the
    isotropic estimate.
    """
    return antithetic_gradient_vector(score_directions(directions, scale), differences, sigma)


def log_scale_gradient(directions, pair_means) -> torch.Tensor:
    """``sum_i (M_i - mean(M)) (eps_i^2 - 1) / (m - 1)``: the estimate of the gradient with respect to the log standard deviations.

    ``directions`` are the standardized draws (m, d), ``pair_means`` the
    ``M_i``. Neither ``sigma`` nor the scales enter: the score of a log
    standard deviation is ``eps^2 - 1`` whatever the state. Pair averages that
    are all the same number give exactly zero (their mean can differ from them
    in the last bit, so the case is decided before the subtraction).
    """
    e = torch.as_tensor(directions, dtype=torch.float64)
    m_i = _vector(pair_means, "the pair averages")
    if e.dim() != 2 or e.shape[0] != m_i.numel():
        raise ValueError("directions must be (m, d) with one pair average per direction")
    m = e.shape[0]
    if m < 2:
        raise ValueError("the covariance estimator needs at least two directions: its baseline is the mean of the other directions")
    if bool((m_i == m_i[0]).all()):
        return torch.zeros(e.shape[1], dtype=torch.float64)
    centred = m_i - m_i.mean()
    return (centred @ (e * e - 1.0)) / (m - 1)


def normalize_log_scale(log_scale) -> tuple[torch.Tensor, float]:
    """``l - (1/2) log(mean(exp(2 l)))`` and the constant subtracted: afterwards ``mean(s^2) = 1`` and every ratio ``s_j / s_k`` is unchanged."""
    l = _vector(log_scale, "the log-scales")
    shift = 0.5 * (float(torch.logsumexp(2.0 * l, dim=0)) - math.log(l.numel()))
    return l - shift, shift


def validate_distribution(mean, log_scale, sigma: float) -> None:
    """Raise ``DistributionError`` unless the mean and the log-scales are finite and every standard deviation ``sigma exp(l)`` is finite and positive."""
    if not (isinstance(sigma, (int, float)) and math.isfinite(sigma) and sigma > 0):
        raise DistributionError(f"sigma must be positive and finite, got {sigma!r}")
    mu, l = _vector(mean, "the mean"), _vector(log_scale, "the log-scales")
    if mu.numel() != l.numel():
        raise DistributionError("the mean and the log-scales have different sizes")
    if not torch.isfinite(mu).all():
        raise DistributionError("the mean has NaN or infinite entries")
    if not torch.isfinite(l).all():
        raise DistributionError("the log standard deviations have NaN or infinite entries")
    s = torch.exp(l)
    if not torch.isfinite(s).all() or bool((s <= 0).any()):
        raise DistributionError("a relative standard deviation exp(l) is zero or not finite in float64")
    std = sigma * s
    if not torch.isfinite(std).all() or bool((std <= 0).any()):
        raise DistributionError("a coordinate standard deviation sigma exp(l) is zero or not finite in float64")


# ---------------------------------------------------------------- what is reported of a state


def scale_summary(log_scale, sigma: float, groups: "Sequence[int] | None" = None) -> dict[str, Any]:
    """Observational summaries of a state ``l``. ``groups``: the sizes of consecutive blocks of coordinates (the ranks of the LoRA layers).

    ``entropy_change`` is ``sum_j l_j``: the differential entropy of the
    Gaussian minus that of the isotropic distribution of the same ``sigma``.
    """
    l = _vector(log_scale, "the log-scales")
    s = torch.exp(l)
    d = l.numel()
    q = torch.quantile(s, torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], dtype=torch.float64))
    ratio = float(s.max() / s.min())
    out = {"sigma": sigma, "sigma_eff": sigma * _rms(s), "trace": sigma**2 * float((s * s).sum()), "trace_over_isotropic": float((s * s).mean()),
           "scale_ratio": ratio, "condition_number": ratio**2, "entropy_change": float(l.sum()), "log_scale_rms": _rms(l), "log_scale_mean": float(l.mean()),
           "scale": {"min": float(s.min()), "q05": float(q[0]), "q25": float(q[1]), "median": float(q[2]), "q75": float(q[3]), "q95": float(q[4]), "max": float(s.max()),
                     "mean": float(s.mean()), "rms": _rms(s)}}
    if groups is not None:
        if sum(groups) != d:
            raise ValueError("the groups do not add up to the dimension")
        start, layers = 0, []
        for index, size in enumerate(groups):
            part, lpart = s[start:start + size], l[start:start + size]
            layers.append({"layer": index, "coordinates": size, "rms_scale": _rms(part), "min_scale": float(part.min()), "max_scale": float(part.max()),
                           "mean_log_scale": float(lpart.mean())})
            start += size
        out["by_layer"] = layers
    return out


def component_grams(reference: Mapping[str, torch.Tensor], b_names: Sequence[str]) -> list[torch.Tensor]:
    """Per LoRA layer the Gram matrix of its rank components ``b_j a_j^T`` in the Frobenius inner product: ``(B^T B) * (A A^T)`` (float64).

    Its diagonal holds ``|b_j|^2 |a_j|^2``, the squared norm of a component
    without the factor ``alpha / r``. From the SFT anchor, which never changes.
    """
    out = []
    for name in b_names:
        b = reference[name].detach().cpu().to(torch.float64)
        a = reference[name.replace("lora_B", "lora_A")].detach().cpu().to(torch.float64)
        if b.shape[1] != a.shape[0]:
            raise ValueError(f"{name}: lora_B and lora_A do not have the same rank")
        out.append((b.T @ b) * (a @ a.T))
    return out


def weight_perturbation(grams: Sequence[torch.Tensor], displacements, lora_scaling: float = 1.0) -> torch.Tensor:
    """``|delta W|_F^2`` of coordinate displacements ``v`` (n, d): ``scaling^2 sum_l v_l^T G_l v_l``, the effective weight change ``scaling * B diag(v_l) A`` of every layer."""
    v = torch.as_tensor(displacements, dtype=torch.float64)
    v = v[None, :] if v.dim() == 1 else v
    total, start = torch.zeros(v.shape[0], dtype=torch.float64), 0
    for g in grams:
        part = v[:, start:start + g.shape[0]]
        total = total + ((part @ g) * part).sum(dim=1)
        start += g.shape[0]
    if start != v.shape[1]:
        raise ValueError("the displacements do not have one coordinate per rank component")
    return lora_scaling**2 * total


def expected_weight_perturbation(grams: Sequence[torch.Tensor], log_scale, sigma: float, lora_scaling: float = 1.0) -> dict[str, Any]:
    """``E|delta W|_F^2 = sigma^2 sum_lj s_lj^2 |U_lj|_F^2`` of a displacement ``sigma s eps``, in all and by layer, and the same at ``s = 1``."""
    s2 = torch.exp(2.0 * _vector(log_scale, "the log-scales"))
    diagonal = torch.cat([torch.diagonal(g) for g in grams]) * lora_scaling**2
    if diagonal.numel() != s2.numel():
        raise ValueError("the log-scales do not have one coordinate per rank component")
    by_layer, isotropic, start = [], [], 0
    for g in grams:
        stop = start + g.shape[0]
        by_layer.append(sigma**2 * float((s2[start:stop] * diagonal[start:stop]).sum()))
        isotropic.append(sigma**2 * float(diagonal[start:stop].sum()))
        start = stop
    total, reference = sum(by_layer), sum(isotropic)
    return {"expected_squared": total, "expected_squared_isotropic": reference, "ratio_to_isotropic": total / reference if reference > 0 else None,
            "by_layer": by_layer, "by_layer_isotropic": isotropic, "lora_scaling": lora_scaling,
            "definition": "sigma^2 sum_lj s_lj^2 |U_lj|_F^2 with U_lj = scaling * b_lj a_lj^T of the SFT adapter: the expected squared Frobenius norm of the change of the "
                          "effective weights under a displacement sigma s eps"}


# ---------------------------------------------------------------- the distribution


@dataclass(frozen=True)
class ScaleUpdate:
    """A proposed update of the log-scales, computed from one frozen state and validated; ``DiagonalGaussian.commit`` applies it."""

    before: torch.Tensor  # l_t
    gradient: torch.Tensor  # g_l, the raw estimate
    learning_rate: "float | None"
    raw_update: torch.Tensor  # eta_l g_l (zeros when nothing is applied)
    proposed: torch.Tensor  # l_t + eta_l g_l, before the normalization
    log_scale: torch.Tensor  # l_{t+1}
    normalized: bool
    shift: "float | None"  # the constant the normalization subtracted from every log-scale
    applied: bool
    skip_reason: "str | None"

    @property
    def change(self) -> torch.Tensor:
        """``l_{t+1} - l_t``: what the update did, the normalization included."""
        return self.log_scale - self.before

    def to_dict(self) -> dict[str, Any]:
        """The full vectors and what was done."""
        change = self.change
        return {"applied": self.applied, "skip_reason": self.skip_reason, "learning_rate": self.learning_rate, "normalized": self.normalized,
                "normalization_shift": self.shift, "normalization_factor": math.exp(-self.shift) if self.shift is not None else None,
                "log_scale_before": self.before.tolist(), "log_scale_gradient": self.gradient.tolist(), "raw_log_scale_update": self.raw_update.tolist(),
                "log_scale_before_normalization": self.proposed.tolist(), "log_scale_after": self.log_scale.tolist(), "log_scale_change": change.tolist()}

    def summary(self) -> dict[str, Any]:
        """Scalars of the update: sizes and how many coordinates grew or shrank."""
        change, d = self.change, self.before.numel()
        return {"applied": self.applied, "skip_reason": self.skip_reason, "learning_rate": self.learning_rate, "normalized": self.normalized,
                "normalization_shift": self.shift, "normalization_factor": math.exp(-self.shift) if self.shift is not None else None,
                "gradient_rms": _rms(self.gradient), "gradient_norm": float(self.gradient.norm()), "gradient_mean": float(self.gradient.mean()),
                "gradient_max_abs": float(self.gradient.abs().max()), "zero_gradient": not bool(self.gradient.any()),
                "raw_update_rms": _rms(self.raw_update), "raw_update_mean": float(self.raw_update.mean()), "change_rms": _rms(change),
                "change_max_abs": float(change.abs().max()), "fraction_increased": float((change > 0).sum()) / d, "fraction_decreased": float((change < 0).sum()) / d,
                "fraction_unchanged": float((change == 0).sum()) / d}


class DiagonalGaussian:
    """Perturbations ``sigma * s * eps`` with ``eps ~ N(0, I)`` and ``s = exp(l)``: covariance ``sigma^2 diag(s^2)``. Starts at ``l = 0``.

    With ``learn_covariance`` the log-scales follow ``propose`` and
    ``commit``; without it they never move and the distribution is the
    isotropic one (the same directions, displacements and mean estimates, bit
    for bit). A learning rate must be given when, and only when, the
    covariance is learned.
    """

    name = "diagonal_gaussian"

    def __init__(self, sigma: float, dimension: int, *, learn_covariance: bool = False, covariance_learning_rate: "float | None" = None,
                 normalize_trace: bool = False) -> None:
        if isinstance(sigma, bool) or not (isinstance(sigma, (int, float)) and math.isfinite(sigma) and sigma > 0):
            raise ValueError(f"sigma must be positive and finite, got {sigma!r}")
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
            raise ValueError(f"dimension must be a positive integer, got {dimension!r}")
        if not isinstance(learn_covariance, bool) or not isinstance(normalize_trace, bool):
            raise ValueError("learn_covariance and normalize_trace are true or false")
        rate = covariance_learning_rate
        if learn_covariance:
            if rate is None or isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0:
                raise ValueError(f"covariance learning needs an explicit covariance learning rate that is positive and finite, got {rate!r}")
        elif rate is not None or normalize_trace:
            raise ValueError("without covariance learning there is no covariance learning rate and no trace normalization")
        self.sigma, self.dimension = float(sigma), dimension
        self.learn_covariance, self.covariance_learning_rate, self.normalize_trace = learn_covariance, (float(rate) if rate is not None else None), normalize_trace
        self._log_scale = torch.zeros(dimension, dtype=torch.float64)
        self._scale = torch.exp(self._log_scale)  # exactly one at the start
        self.updates = 0  # proposals committed (those that changed nothing count)

    # ---- the state

    @property
    def log_scale(self) -> torch.Tensor:
        return self._log_scale.clone()

    @property
    def scale(self) -> torch.Tensor:
        """The relative standard deviations ``s = exp(l)``."""
        return self._scale.clone()

    def set_log_scale(self, log_scale) -> None:
        """Put the distribution at ``l`` (a saved state, or a state a test or a diagnostic sets). Validated first; an invalid ``l`` changes nothing."""
        l = _vector(log_scale, "the log-scales").clone()
        if l.numel() != self.dimension:
            raise DistributionError(f"the log-scales must have {self.dimension} entries, got {l.numel()}")
        validate_distribution(torch.zeros(self.dimension, dtype=torch.float64), l, self.sigma)
        self._log_scale, self._scale = l, torch.exp(l)

    # ---- sampling

    def direction(self, dimension: int, seed: int) -> torch.Tensor:
        """A standardized draw ``eps`` (float64), a function of the seed only: the draw of the isotropic distribution. The scales do not enter."""
        return sample_z(dimension, seed)

    def offset(self, eps) -> torch.Tensor:
        """The displacement ``sigma * s * eps`` from the mean: the antithetic candidates are ``mean + offset`` and ``mean - offset``."""
        out = self.sigma * (self._scale * torch.as_tensor(eps, dtype=torch.float64))
        if not torch.isfinite(out).all():
            raise DistributionError("a candidate displacement sigma s eps has NaN or infinite entries")
        return out

    # ---- the estimators at this state

    def score_directions(self, directions) -> torch.Tensor:
        """``eps / s`` for standardized draws (m, d)."""
        return score_directions(directions, self._scale)

    def gradient(self, directions, differences) -> torch.Tensor:
        """The antithetic estimate ``sum_i D_i u_i / (2 sigma m)`` along the directions ``u`` it is given.

        The estimate of the gradient with respect to the mean is this on
        ``u = score_directions(eps)`` (``mean_gradient`` does both steps). The
        round loop calls it with score directions, so that its diagnostics
        decompose the estimate it applies.
        """
        return antithetic_gradient_vector(directions, differences, self.sigma)

    def mean_gradient(self, directions, differences) -> torch.Tensor:
        """``sum_i D_i (eps_i / s) / (2 m sigma)`` from standardized draws."""
        return mean_gradient(directions, differences, self.sigma, self._scale)

    def log_scale_gradient(self, directions, pair_means) -> torch.Tensor:
        """``sum_i (M_i - mean(M)) (eps_i^2 - 1) / (m - 1)`` from standardized draws."""
        g = log_scale_gradient(directions, pair_means)
        if g.numel() != self.dimension:
            raise ValueError(f"the directions must have {self.dimension} coordinates")
        return g

    # ---- the update

    def propose(self, directions, pair_means) -> ScaleUpdate:
        """The update of the log-scales the pair averages of this state's population give. Changes nothing.

        Raises ``DistributionError`` when the gradient or the state it leads to
        is not numerically valid. Without covariance learning, and for a
        gradient that is exactly zero, the proposal leaves the log-scales bit
        for bit (the gradient is still returned: a recorded diagnostic).
        """
        g = self.log_scale_gradient(directions, pair_means)
        if not torch.isfinite(g).all():
            raise DistributionError("the covariance gradient estimate has NaN or infinite entries; the distribution was not changed")
        before, zeros = self.log_scale, torch.zeros(self.dimension, dtype=torch.float64)

        def unchanged(reason: str) -> ScaleUpdate:
            return ScaleUpdate(before=before, gradient=g, learning_rate=self.covariance_learning_rate, raw_update=zeros, proposed=before.clone(), log_scale=before.clone(),
                               normalized=False, shift=None, applied=False, skip_reason=reason)

        if not self.learn_covariance:
            return unchanged("covariance learning is off: the gradient is recorded and never applied")
        if not bool(g.any()):
            return unchanged("the covariance gradient estimate is exactly zero")
        raw = self.covariance_learning_rate * g
        proposed = before + raw
        if not torch.isfinite(proposed).all():
            raise DistributionError("the updated log standard deviations have NaN or infinite entries; the distribution was not changed")
        new, shift = normalize_log_scale(proposed) if self.normalize_trace else (proposed, None)
        if shift is not None and not math.isfinite(shift):
            raise DistributionError("the trace of the updated covariance is not finite; the distribution was not changed")
        validate_distribution(zeros, new, self.sigma)
        return ScaleUpdate(before=before, gradient=g, learning_rate=self.covariance_learning_rate, raw_update=raw, proposed=proposed, log_scale=new,
                           normalized=self.normalize_trace, shift=shift, applied=True, skip_reason=None)

    def commit(self, update: ScaleUpdate) -> None:
        """Make a proposal of ``propose`` the state. It must have been computed from the current state."""
        if not torch.equal(update.before, self._log_scale):
            raise RuntimeError("the proposal was not computed from the distribution's current state")
        if update.applied:
            self.set_log_scale(update.log_scale)
        self.updates += 1

    # ---- checkpointing

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "sigma": self.sigma, "dimension": self.dimension, "covariance": "sigma^2 diag(exp(2 l))", "initial_log_scale": "zero",
                "learn_covariance": self.learn_covariance, "covariance_learning_rate": self.covariance_learning_rate, "normalize_covariance_trace": self.normalize_trace,
                "mean_estimator": MEAN_ESTIMATOR, "log_scale_estimator": LOG_SCALE_ESTIMATOR,
                "log_scale_update": ("l + eta_l g_l" + (", then l - log(mean(exp(2 l))) / 2 (a renormalization after the update)" if self.normalize_trace else ""))
                if self.learn_covariance else "none", "version": DIAGONAL_VERSION}

    def state_dict(self) -> dict[str, Any]:
        """Everything needed to continue: the log-scales, the number of committed proposals, and the settings they belong to."""
        return {"describe": self.describe(), "log_scale": self._log_scale.tolist(), "updates": self.updates}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Continue from ``state_dict()``. Refuses a state written under other settings."""
        if state["describe"] != self.describe():
            raise ValueError(f"the saved distribution state belongs to {state['describe']}, not to {self.describe()}")
        self.set_log_scale(state["log_scale"])
        self.updates = int(state["updates"])


# ---------------------------------------------------------------- one update, as a function


def adaptive_es_update(mu, log_s, eps, j_plus, j_minus, sigma: float, eta_mu: float, eta_shape: "float | None", learn_covariance: bool,
                       normalize_covariance_trace: bool) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """One update of the mean and the log-scales from one antithetic population, with the objects the round loop uses.

    ``eps`` are the standardized draws (m, d) of the frozen state ``(mu,
    log_s)``, ``j_plus`` and ``j_minus`` the rewards at ``mu + sigma s eps_i``
    and ``mu - sigma s eps_i``. The mean moves by ``eta_mu g_mu / rms(g_mu)``
    (a gradient that is exactly zero moves nothing), the log-scales by
    ``eta_shape g_l`` and, if asked, the renormalization. Both gradients come
    from the state before the update; both updates are validated before either
    is returned. Returns the new mean, the new log-scales and a record.
    """
    mu = _vector(mu, "the mean")
    e = torch.as_tensor(eps, dtype=torch.float64)
    plus, minus = _vector(j_plus, "the rewards"), _vector(j_minus, "the rewards")
    if e.dim() != 2 or e.shape != (plus.numel(), mu.numel()) or minus.numel() != plus.numel():
        raise ValueError("eps must be (m, d) with one reward per direction and sign")
    if not torch.isfinite(plus).all() or not torch.isfinite(minus).all():
        raise DistributionError("a reward is NaN or infinite; nothing was changed")
    distribution = DiagonalGaussian(sigma, mu.numel(), learn_covariance=learn_covariance, covariance_learning_rate=eta_shape if learn_covariance else None,
                                    normalize_trace=normalize_covariance_trace)
    distribution.set_log_scale(log_s)
    validate_distribution(mu, distribution.log_scale, sigma)
    differences, pair_means = plus - minus, (plus + minus) / 2.0
    g_mu = distribution.mean_gradient(e, differences)
    proposal = distribution.propose(e, pair_means)  # raises before anything is changed
    optimizer = SearchOptimizer(mu.numel(), UpdateSettings(step_size=eta_mu, normalize=True))
    optimizer.mean = mu.clone()
    record = optimizer.update(g_mu)  # raises on a gradient that is not finite, before the mean moves
    validate_distribution(optimizer.mean, proposal.log_scale, sigma)
    return optimizer.mean.clone(), proposal.log_scale.clone(), {"mean_gradient": g_mu, "log_scale_gradient": proposal.gradient, "differences": differences,
                                                                 "pair_means": pair_means, "mean_update": record.to_dict(), "scale_update": proposal}
