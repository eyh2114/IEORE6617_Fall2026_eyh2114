"""Updating the ES search vector ``z`` from a gradient estimate.

The optimizer works on a vector and knows nothing about model tensors: a
search space (``parameterization.SearchSpace``) turns ``z`` into an adapter.
``z = 0`` is the SFT initialization, so the distance of the mean from the
initialization is simply its size.

Three things are kept apart, because later methods change them one at a time:

1. **The perturbation distribution** (``IsotropicGaussian``): how candidate
   points are drawn around the mean, together with the gradient estimator that
   is correct for that distribution. Here the covariance is ``sigma^2 I`` and
   the estimator is the antithetic one of ``gradient``. A method that adapts
   the covariance replaces this object, and must bring its own estimator: the
   isotropic formula is not valid for other covariances.
2. **The step rule** (``GradientAscent``): how a gradient estimate becomes an
   ascent direction, including any preconditioning and its state. Plain ascent
   has neither. Adam on the ES gradient would be another rule with the same
   three methods, holding its moment estimates.
3. **Gradient normalization** (``UpdateSettings.normalize``): one positive
   scalar that fixes the size of the step and leaves its direction alone.

Only isotropic perturbations and plain gradient ascent are implemented.

Sizes. ``step_size`` and both limits are root-mean-square sizes over the
coordinates of ``z``, i.e. the Euclidean norm divided by ``sqrt(dimension)``,
the unit in which ``sigma`` and the update size ``eta`` have been expressed so
far (in the full-adapter and projection spaces this is the size of the change
in units of each tensor's RMS entry). Every record reports the Euclidean norm
as well.

An update, with ``g`` the gradient estimate and ``m`` the mean:

- ``normalize=True``: the step is ``step_size * g / rms(g)``, whose RMS size is
  exactly ``step_size``. ``normalize=False``: the step is ``step_size * g``.
- If the step's RMS size exceeds ``max_update_rms`` it is scaled down to it.
- If the new mean's RMS distance from the SFT initialization exceeds
  ``max_distance_rms``, the new mean is scaled back onto that distance (the
  nearest point of the allowed ball).
- A gradient that is exactly zero makes no update; it is recorded as skipped.
  A gradient with a NaN or infinite entry is an error and changes nothing.

Putting the pieces together for one ES step (a sketch; no training loop is
implemented here)::

    eps = [distribution.direction(space.dimension, seed) for seed in direction_seeds]
    for i, e in enumerate(eps):
        for sign in (+1, -1):
            with space.candidate(optimizer.mean + sign * distribution.offset(e)):
                reward[i, sign] = evaluate_model(...).reward(name)
    record = commit_update(space, optimizer, distribution.gradient(eps, reward_plus - reward_minus))
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Protocol

import torch

from .gradient import antithetic_gradient_vector
from .parameterization import SearchSpace, sample_z


def _rms(x: torch.Tensor) -> float:
    return float(x.norm()) / math.sqrt(x.numel())


# ---------------------------------------------------------------- 1. the perturbation distribution


@dataclass(frozen=True)
class IsotropicGaussian:
    """Perturbations ``sigma * eps`` with ``eps ~ N(0, I)``: covariance ``sigma^2 I``, the same in every coordinate."""

    sigma: float

    def __post_init__(self) -> None:
        if not (isinstance(self.sigma, (int, float)) and math.isfinite(self.sigma) and self.sigma > 0):
            raise ValueError(f"sigma must be positive and finite, got {self.sigma!r}")

    def direction(self, dimension: int, seed: int) -> torch.Tensor:
        """A standard normal direction ``eps`` (float64), a function of the seed only. Never rescaled to an exact norm."""
        return sample_z(dimension, seed)

    def offset(self, eps: torch.Tensor) -> torch.Tensor:
        """The displacement from the mean: the antithetic candidates are ``mean + offset`` and ``mean - offset``."""
        return self.sigma * torch.as_tensor(eps, dtype=torch.float64)

    def gradient(self, directions, differences) -> torch.Tensor:
        """The antithetic estimate ``sum_i D_i eps_i / (2 sigma n)`` of the gradient of the expected reward at the mean."""
        return antithetic_gradient_vector(directions, differences, self.sigma)

    def describe(self) -> dict[str, Any]:
        return {"name": "isotropic_gaussian", "sigma": self.sigma, "covariance": "sigma^2 I", "estimator": "antithetic, sum_i D_i eps_i / (2 sigma n)"}


# ---------------------------------------------------------------- 2. the step rule


class StepRule(Protocol):
    """Maps a gradient estimate to an ascent direction; owns any preconditioning and its state."""

    name: str

    def direction(self, gradient: torch.Tensor) -> torch.Tensor: ...

    def state_dict(self) -> dict[str, Any]: ...

    def load_state_dict(self, state: Mapping[str, Any]) -> None: ...


class GradientAscent:
    """No preconditioning and no state: the ascent direction is the gradient estimate itself."""

    name = "gradient_ascent"

    def direction(self, gradient: torch.Tensor) -> torch.Tensor:
        return gradient

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state:
            raise ValueError("gradient ascent has no state to load")


# ---------------------------------------------------------------- 3. normalization and limits


@dataclass(frozen=True)
class UpdateSettings:
    """Step size, gradient normalization and the two limits. Sizes are RMS over the coordinates of ``z``."""

    step_size: float
    normalize: bool = True  # True: normalized gradient ascent; False: standard gradient ascent
    max_update_rms: float | None = None  # largest allowed RMS size of one update
    max_distance_rms: float | None = None  # largest allowed RMS distance of the mean from the SFT initialization

    def __post_init__(self) -> None:
        if not isinstance(self.normalize, bool):
            raise ValueError("normalize must be True or False")
        for name in ("step_size", "max_update_rms", "max_distance_rms"):
            value = getattr(self, name)
            if value is None and name != "step_size":
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite, got {value!r}")


@dataclass(frozen=True)
class UpdateRecord:
    """What one update did. ``*_norm`` is Euclidean, ``*_rms`` is the norm over ``sqrt(dimension)``."""

    step: int  # index of this update (skipped ones count)
    skipped: bool  # nothing was changed
    skip_reason: str | None
    normalized: bool  # the gradient was rescaled to RMS 1 before the step
    gradient_norm: float  # of the estimate, before any normalization
    gradient_rms: float
    proposed_update_norm: float  # step_size times the direction, before the limits
    proposed_update_rms: float
    update_norm: float  # of the change actually made to the mean
    update_rms: float
    clipped_update: bool  # the step was scaled down to max_update_rms
    clipped_distance: bool  # the new mean was scaled back to max_distance_rms
    distance_norm: float  # of the mean from the SFT initialization, after the update
    distance_rms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SearchOptimizer:
    """The mean of the search distribution in ``z`` and the rule that moves it. Starts at the SFT initialization."""

    def __init__(self, dimension: int, settings: UpdateSettings, rule: StepRule | None = None) -> None:
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
            raise ValueError(f"dimension must be a positive integer, got {dimension!r}")
        self.dimension = dimension
        self.settings = settings
        self.rule = rule if rule is not None else GradientAscent()
        self.mean = torch.zeros(dimension, dtype=torch.float64)
        self.steps = 0

    def update(self, gradient) -> UpdateRecord:
        """Move the mean along ``gradient`` (an ascent direction estimate) and report what was done."""
        g = torch.as_tensor(gradient, dtype=torch.float64).detach().cpu().flatten()
        if g.numel() != self.dimension:
            raise ValueError(f"the gradient must have {self.dimension} entries, got {g.numel()}")
        if not torch.isfinite(g).all():
            raise ValueError("the gradient estimate has NaN or infinite entries; the mean was not changed")
        s, step_index = self.settings, self.steps
        gradient_norm, here = float(g.norm()), self.mean

        def record(**fields) -> UpdateRecord:
            self.steps += 1
            return UpdateRecord(step=step_index, normalized=s.normalize, gradient_norm=gradient_norm, gradient_rms=gradient_norm / math.sqrt(self.dimension),
                                distance_norm=float(self.mean.norm()), distance_rms=_rms(self.mean), **fields)

        nothing = {"proposed_update_norm": 0.0, "proposed_update_rms": 0.0, "update_norm": 0.0, "update_rms": 0.0, "clipped_update": False, "clipped_distance": False}
        if gradient_norm == 0.0:  # nothing to normalize and no direction to move in: an explicit no-op
            return record(skipped=True, skip_reason="the gradient estimate is exactly zero", **nothing)

        direction = self.rule.direction(g / _rms(g) if s.normalize else g)
        step = s.step_size * direction
        if not torch.isfinite(step).all():
            raise ValueError("the step is not finite; the mean was not changed")
        proposed_norm = float(step.norm())
        clipped_update = s.max_update_rms is not None and _rms(step) > s.max_update_rms
        if clipped_update:
            step = step * (s.max_update_rms / _rms(step))
        new = here + step
        clipped_distance = s.max_distance_rms is not None and _rms(new) > s.max_distance_rms
        if clipped_distance:
            new = new * (s.max_distance_rms / _rms(new))
        self.mean = new
        applied = new - here
        return record(skipped=False, skip_reason=None, proposed_update_norm=proposed_norm, proposed_update_rms=proposed_norm / math.sqrt(self.dimension),
                      update_norm=float(applied.norm()), update_rms=_rms(applied), clipped_update=clipped_update, clipped_distance=clipped_distance)

    # ---------------------------------------------------------------- checkpointing

    def describe(self) -> dict[str, Any]:
        return {"dimension": self.dimension, "rule": self.rule.name, **asdict(self.settings)}

    def state_dict(self) -> dict[str, Any]:
        """Everything needed to continue: the mean, the step count, the rule's state, and the settings they belong to."""
        return {"describe": self.describe(), "mean": self.mean.tolist(), "steps": self.steps, "rule_state": self.rule.state_dict()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Continue from ``state_dict()``. Refuses a state written under a different dimension, rule or settings."""
        if state["describe"] != self.describe():
            raise ValueError(f"the saved optimizer state belongs to {state['describe']}, not to {self.describe()}")
        mean = torch.as_tensor(state["mean"], dtype=torch.float64)
        if mean.shape != (self.dimension,) or not torch.isfinite(mean).all():
            raise ValueError("the saved mean has the wrong size or is not finite")
        self.rule.load_state_dict(state["rule_state"])
        self.mean, self.steps = mean, int(state["steps"])


def commit_update(space: SearchSpace, optimizer: SearchOptimizer, gradient) -> dict[str, Any]:
    """Update the optimizer's mean, commit it to the search space, and return the record with the weight change.

    The space must hold the optimizer's current mean when this is called. To
    the fields of ``UpdateRecord`` this adds ``relative_parameter_change`` and
    ``relative_update_change`` (the effective ``B A`` weight change), both of
    the committed adapter relative to the SFT adapter.
    """
    if not torch.equal(space.get_coordinates(), optimizer.mean):
        raise RuntimeError("the search space is not at the optimizer's mean")
    record = optimizer.update(gradient)
    if not record.skipped:
        space.set_coordinates(optimizer.mean)
    change = space.relative_weight_change()
    return {**record.to_dict(), "relative_parameter_change": change["parameters"], "relative_update_change": change["update"]}
