"""The M4D-V5 loop with a step of a fixed effective-weight displacement, in rank scaling or in multiplicative ProductSVD.

Everything of ``iterative_v5`` (read its docstring first) is kept: the panel,
the population phase, pairwise common random numbers, the antithetic estimator,
the reward, refinement, acquisition, the archive and the accounting. Two things
are settings here that were fixed there:

**The search space** (``EffectiveSettings.space``). ``rank_scaling`` or
``product_svd_multiplicative`` (``product_svd.ProductSVD`` in multiplicative
mode on a stored basis: ``M(z) = U diag(s (1 + z)) V'`` per layer). The loop
uses a space through the ``SearchSpace`` interface only; which one a run has is
checked against its settings when the loop is built.

**The size of the step.** The V5 step is ``update_rms * g / rms(g)``: a fixed
root-mean-square size of the coordinates. Coordinates of two spaces are not
comparable, so here the step has a fixed size on the effective weights:

    z_{t+1} = z_t + delta * g / q(g),

``q(d)`` the relative change of the pooled effective update ``B A`` that a
coordinate displacement ``d`` makes, against the norm of the immutable SFT
adapter's ``B A`` (``effective_measure``). Both maps are affine in ``z``, so
``q`` of a displacement does not depend on where the mean is, and the step of
every round changes the effective weights by exactly ``delta``:

* multiplicative ProductSVD: ``q(d) = ||s * d|| / ||s||`` (``SpectralBasis.effective_change``);
* rank scaling: ``q(d) = sqrt(sum_l d_l' G_l d_l / sum_l ||B_l A_l||^2)`` with
  the Gram matrix ``G_l = (B_l'B_l) * (A_l A_l')`` of the layer's rank
  components (``RankGeometry.effective_change``).

The optimizer is the unchanged ``SearchOptimizer`` with a step rule
(``EffectiveWeightStep``, a ``StepRule``) that returns ``g / q(g)`` and no
coordinate normalization. A gradient that is exactly zero is the optimizer's
recorded no-op, as before. Nothing is scaled by a KL divergence or by any
other measure of behaviour.

What a round records in addition (``update`` and ``effective`` of its summary):
the analytic and the realized displacement of the step (the realized one from
the float32 tensors in the model), the cumulative displacement of the mean from
the SFT adapter, analytic and realized, pooled and per layer, and, in the
ProductSVD space, where on the spectrum the step and the mean's displacement
lie (bands of singular components), the relative change of the spectral
coefficients and the coefficients whose sign has reversed. These are records:
none of them is an input of an update, a draw or a selection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any, Callable, ClassVar, Mapping, Sequence

import numpy as np
import torch

from .iterative_v5 import IterativeESV5, V5Settings
from .optimizer import SearchOptimizer, UpdateSettings
from .parameterization import RankScaling
from .product_svd import ProductSVD, RankGeometry, SpectralBasis, lora_multipliers, lora_pairs, realized_change

#: The search spaces this loop runs in, by the name a configuration gives them.
SPACES = ("rank_scaling", "product_svd_multiplicative")
#: The update rule of this loop, as a configuration names it and as the optimizer's state records it.
RULE = "effective_weight_normalized_gradient_ascent"
#: What the step's size is measured in.
MEASURE = "relative_change_of_the_pooled_effective_update"
#: Largest accepted relative difference between a displacement measured on the float32 tensors in the model and its analytic value.
REALIZED_TOLERANCE = 1e-3
EFFECTIVE_VERSION = 1


def space_name(space) -> str:
    """The name of a search space among ``SPACES``; ``ValueError`` for any other space."""
    if isinstance(space, ProductSVD):
        if space.mode != "multiplicative":
            raise ValueError("of the ProductSVD spaces only the multiplicative one is run by this loop")
        return "product_svd_multiplicative"
    if isinstance(space, RankScaling):
        return "rank_scaling"
    raise ValueError(f"this loop runs in one of {SPACES}, not in {type(space).__name__}")


def space_geometry(space, model) -> dict[str, Any]:
    """The layers of a space's adapter, their LoRA multipliers and, for rank scaling, the Gram geometry of its directions. Read-only."""
    pairs = lora_pairs(list(space.params))
    if isinstance(space, ProductSVD):
        return {"pairs": pairs, "multipliers": list(space.lora_multipliers), "geometry": None}
    multipliers = lora_multipliers(model, pairs)
    return {"pairs": pairs, "multipliers": multipliers, "geometry": RankGeometry(space.reference, pairs, multipliers)}


def effective_measure(space, model=None, geometry: "Mapping[str, Any] | None" = None) -> Callable[[Any], dict[str, Any]]:
    """``d -> {"global": q(d), "by_layer": [...]}``: the relative change of the effective update a coordinate displacement makes (float64, analytic).

    Relative to the norm of the immutable SFT adapter's ``B A``, pooled over the
    layers with their LoRA multipliers; per layer relative to that layer's norm.
    """
    space_name(space)
    if isinstance(space, ProductSVD):
        return lambda d: space.effective_change(d)
    rank = (geometry if geometry is not None else space_geometry(space, model))["geometry"]
    return lambda d: rank.effective_change(torch.as_tensor(d, dtype=torch.float64).detach().cpu().numpy())


class EffectiveWeightStep:
    """A ``StepRule``: the ascent direction is the gradient estimate divided by its effective-weight displacement ``q``. No state.

    With ``UpdateSettings(step_size=delta, normalize=False)`` the step is
    ``delta * g / q(g)``, whose effective-weight displacement is ``delta``
    whatever the size of ``g``.
    """

    name = RULE

    def __init__(self, measure: Callable[[Any], Mapping[str, Any]]) -> None:
        self.measure = measure

    def direction(self, gradient: torch.Tensor) -> torch.Tensor:
        q = float(self.measure(gradient)["global"])
        if not (math.isfinite(q) and q > 0.0):
            raise ValueError(f"the effective-weight displacement of the gradient estimate is {q!r}: the step has no size")
        return gradient / q

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state:
            raise ValueError("the effective-weight step has no state to load")


@dataclass(frozen=True, kw_only=True)
class EffectiveSettings(V5Settings):
    """``V5Settings`` with the search space and a step measured on the effective weights.

    ``update_rms`` holds the size of the step, which in this loop is an
    effective-weight displacement and not a root-mean-square of coordinates:
    read it as ``update_displacement``; ``to_dict`` writes it under that name.
    """

    space: str
    spectral_bands: tuple[tuple[int, int], ...] = ()  # ProductSVD only: bands of singular components (first, last; counted from 1 in every layer) the spectral record sums over

    STEP: ClassVar[str] = RULE

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.space not in SPACES:
            raise ValueError(f"space must be one of {SPACES}, got {self.space!r}")
        if self.update != "gradient":
            raise ValueError("this loop follows the ES gradient; it has no random-direction control")
        bands = self.spectral_bands
        if (self.space == "rank_scaling") != (not bands):
            raise ValueError("spectral bands are given for the ProductSVD space, and for no other")
        if bands and (any(len(b) != 2 or any(isinstance(v, bool) or not isinstance(v, int) for v in b) or b[0] > b[1] for b in bands) or bands[0][0] != 1
                      or any(b[0] != a[1] + 1 for a, b in zip(bands, bands[1:]))):
            raise ValueError("spectral bands are (first, last) component ranges that start at 1 and follow one another without a gap")

    @property
    def update_displacement(self) -> float:
        """The relative effective-weight displacement of every step that is made."""
        return self.update_rms

    def to_dict(self) -> dict[str, Any]:
        out = super().to_dict()
        out["update_displacement"] = out.pop("update_rms")
        out.update(step=RULE, step_measure=MEASURE, spectral_bands=[list(b) for b in self.spectral_bands])
        return out

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "EffectiveSettings":
        """From a run configuration whose ``update.rule`` is ``RULE``. Every other block is read as the V5 loop reads it."""
        u, par = config["update"], config["parameterization"]
        if u.get("rule") != RULE or u.get("measure") != MEASURE or "rms" in u:
            raise ValueError(f"the update is {RULE!r} with a displacement measured as {MEASURE!r}; it has no coordinate RMS")
        base = V5Settings.from_config({**config, "update": {**u, "rule": "normalized_gradient_ascent", "rms": u["displacement"]}})
        bands = tuple(tuple(b) for b in config.get("diagnostics", {}).get("spectral_bands", ()))
        return cls(**{f.name: getattr(base, f.name) for f in fields(V5Settings)}, space=par["name"], spectral_bands=bands)


def settings_from_config(config: Mapping[str, Any]) -> V5Settings:
    """The settings of a run configuration of the V5 runner: ``EffectiveSettings`` if its update rule is this loop's, ``V5Settings`` otherwise."""
    return EffectiveSettings.from_config(config) if config["update"].get("rule") == RULE else V5Settings.from_config(config)


def loop_for(settings: V5Settings) -> type:
    """The loop that runs ``settings``."""
    return IterativeESEffective if isinstance(settings, EffectiveSettings) else IterativeESV5


# ---------------------------------------------------------------- records


def band_masks(ranks: Sequence[int], bands: Sequence[Sequence[int]]) -> list[np.ndarray]:
    """One boolean mask over the coordinates per band: the components ``first`` to ``last`` (from 1) of every layer."""
    if any(rank != bands[-1][1] for rank in ranks):
        raise ValueError(f"the bands cover components 1 to {bands[-1][1]}; the layers have ranks {sorted(set(ranks))}")
    index = np.concatenate([np.arange(1, rank + 1) for rank in ranks])
    return [(index >= lo) & (index <= hi) for lo, hi in bands]


def spectral_record(basis: SpectralBasis, bands: Sequence[Sequence[int]], before, after) -> dict[str, Any]:
    """Where on the spectrum a multiplicative step and the mean's displacement lie, and what happened to the spectral coefficients.

    ``before`` and ``after`` are the mean before and after the step. A
    coordinate ``z_i`` is the relative change of its coefficient: the singular
    value ``s_i`` has become ``s_i (1 + z_i)``. Energy is the squared change of
    the effective update, ``(m s_i d_i)^2`` with the layer's LoRA multiplier
    ``m``; a band's share is its energy over the energy of all components.
    """
    before, after = (np.asarray(v, dtype=np.float64).reshape(-1) for v in (before, after))
    weight = basis.multipliers() * basis.singular_values()
    masks, names = band_masks(basis.ranks, bands), [f"{lo}-{hi}" for lo, hi in bands]
    total = float(np.sum(weight**2))

    def energy(d: np.ndarray) -> dict[str, Any]:
        e = (weight * d) ** 2
        whole = float(e.sum())
        return {"displacement": math.sqrt(whole / total),
                "displacement_by_band": {name: math.sqrt(float(e[mask].sum()) / total) for name, mask in zip(names, masks)},
                "energy_share_by_band": {name: (float(e[mask].sum()) / whole if whole > 0 else None) for name, mask in zip(names, masks)}}

    component = np.concatenate([np.arange(1, rank + 1) for rank in basis.ranks])
    layer = np.concatenate([np.full(rank, i) for i, rank in enumerate(basis.ranks)])

    def where(i: int) -> dict[str, Any]:
        return {"layer": basis.layers[int(layer[i])].layer, "component": int(component[i]), "relative_change": float(after[i])}

    negative = np.flatnonzero(1.0 + after < 0.0)
    crossed = np.flatnonzero(np.sign(1.0 + before) != np.sign(1.0 + after))
    largest = int(np.abs(after).argmax())
    return {
        "bands": [list(b) for b in bands],
        "sft_energy_share_by_band": {name: float(np.sum(weight[mask] ** 2)) / total for name, mask in zip(names, masks)},
        "step": energy(after - before), "cumulative": energy(after),
        "coefficient_change": {
            "definition": "z_i = (s_i(z) - s_i) / s_i, the relative change of a spectral coefficient from its SFT value",
            "rms": float(np.sqrt(np.mean(after**2))), "mean": float(after.mean()), "largest": where(largest),
            "by_band": {name: {"rms": float(np.sqrt(np.mean(after[mask] ** 2))), "mean": float(after[mask].mean()), "min": float(after[mask].min()), "max": float(after[mask].max()),
                               "increased": int((after[mask] > 0).sum()), "decreased": int((after[mask] < 0).sum())} for name, mask in zip(names, masks)},
            "smallest_coefficient_over_its_sft_value": float((1.0 + after).min())},
        "sign_reversals": {"definition": "coefficients with s_i (1 + z_i) < 0: the singular direction enters the update with the opposite sign",
                           "reversed": int(negative.size), "coefficients": [where(int(i)) for i in negative],
                           "crossed_zero_in_this_step": int(crossed.size), "exactly_zero": int((1.0 + after == 0.0).sum())},
    }


@torch.no_grad()
def realized_step(space, before, pairs: Sequence[tuple[str, str]], multipliers: Sequence[float]) -> float:
    """The relative change of the effective update between the adapter a space writes at ``before`` and the adapter now in the model (float64 on the float32 tensors).

    ``lora_A`` is the anchor's in both. Relative to the SFT adapter's ``B A``,
    pooled with the LoRA multipliers: the measured counterpart of ``q`` of the
    step.
    """
    previous = space.tensors(before)
    diff = base = 0.0
    for (a_name, b_name), m in zip(pairs, multipliers):
        a, a0 = space.params[a_name].detach().double().cpu(), space.reference[a_name].detach().double().cpu()
        b, b0 = space.params[b_name].detach().double().cpu(), space.reference[b_name].detach().double().cpu()
        db = b - previous[b_name].detach().double().cpu()
        diff += m * m * max(float(((db.T @ db) * (a @ a.T)).sum()), 0.0)
        base += m * m * float(((b0.T @ b0) * (a0 @ a0.T)).sum())
    return math.sqrt(diff / base)


# ---------------------------------------------------------------- the loop


class IterativeESEffective(IterativeESV5):
    """One arm of the V5 loop in the space its settings name, with a step of a fixed effective-weight displacement. See the module docstring."""

    def __init__(self, model, tokenizer, space, oracle, archive, settings: EffectiveSettings, out_dir, **kwargs: Any) -> None:
        if not isinstance(settings, EffectiveSettings):
            raise ValueError("the settings must be EffectiveSettings")
        if space_name(space) != settings.space:
            raise ValueError(f"the settings are for the space {settings.space!r}, the model is in {space_name(space)!r}")
        super().__init__(model, tokenizer, space, oracle, archive, settings, out_dir, **kwargs)
        self._geometry = space_geometry(space, model)
        self._measure = effective_measure(space, model, self._geometry)
        if settings.spectral_bands:
            band_masks(space.basis.ranks, settings.spectral_bands)  # refuses bands that do not cover the layers' components
        # The unchanged optimizer with another step rule: no coordinate normalization, the direction is g / q(g), the step delta * g / q(g).
        self.optimizer = SearchOptimizer(space.dimension, UpdateSettings(step_size=settings.update_displacement, normalize=False), rule=EffectiveWeightStep(self._measure))

    def q(self, displacement) -> float:
        """The relative effective-weight displacement of a coordinate displacement."""
        return float(self._measure(displacement)["global"])

    # ---------------------------------------------------------------- phase C: what differs from the V5 step

    def _intended_mean(self, before: torch.Tensor, applied: torch.Tensor) -> torch.Tensor:
        return before + self.settings.update_displacement * applied / self.q(applied)

    def _step_size_checks(self, record: Mapping[str, Any], before: torch.Tensor, after: torch.Tensor, moved: bool) -> dict[str, Any]:
        delta = self.settings.update_displacement
        analytic = self.q(after - before) if moved else 0.0
        realized = realized_step(self.space, before, self._geometry["pairs"], self._geometry["multipliers"])
        self._step = {"analytic": analytic, "realized": realized}
        return {"update_displacement_is_the_fixed_size_or_zero": bool(abs(analytic - delta) <= 1e-12 if moved else bool(torch.equal(after, before))),
                "realized_step_displacement_is_the_fixed_size_or_zero": bool(abs(realized - delta) <= REALIZED_TOLERANCE * delta if moved else realized == 0.0)}

    def _step_record(self, gradient: torch.Tensor, applied: torch.Tensor, before: torch.Tensor, after: torch.Tensor, moved: bool) -> dict[str, Any]:
        rms = float(applied.norm()) / math.sqrt(self.space.dimension)
        return {"step_rule": RULE, "step_measure": MEASURE, "update_displacement": self.settings.update_displacement,
                "effective_displacement_of_the_step": self._step["analytic"], "realized_effective_displacement_of_the_step": self._step["realized"],
                "effective_displacement_of_the_gradient": self.q(gradient) if float(gradient.norm()) > 0.0 else 0.0,
                # how large the step would be on the effective weights if it had coordinate RMS 1: what the two normalizations differ by, in this direction
                "effective_displacement_per_unit_coordinate_rms": self.q(applied) / rms if rms > 0.0 else None}

    # ---------------------------------------------------------------- the summary

    def _displacement(self) -> dict[str, Any]:
        out = super()._displacement()
        if isinstance(self.space, ProductSVD):
            out["definitions"] = {**out["definitions"],
                                  "rms_of_z": "root mean square of the multiplicative ProductSVD coordinates (the relative changes of the spectral coefficients)",
                                  "relative_parameter_change_lora_B": "the same over the lora_B tensors alone, the only ones the ProductSVD map changes"}
        return out

    def _effective(self, before: torch.Tensor) -> dict[str, Any]:
        """The mean's displacement from the SFT adapter on the effective weights after this round, and the spectral record of the ProductSVD space."""
        z = self.mean()
        analytic = self._measure(z)
        realized = realized_change(self.space.params, self.space.reference, self._geometry["pairs"], self._geometry["multipliers"])
        steps = sum(bool(r["update"]["applied"]) for r in self.summaries)  # of the earlier rounds; this round's is added by the caller
        out = {"version": EFFECTIVE_VERSION, "space": self.settings.space, "measure": MEASURE,
               "cumulative_displacement": analytic["global"], "cumulative_displacement_realized": realized["global"],
               "cumulative_displacement_by_layer": analytic["by_layer"], "cumulative_displacement_realized_by_layer": realized["by_layer"],
               "path_length_before_this_round": steps * self.settings.update_displacement,
               "definitions": {"cumulative_displacement": "q(z): the norm of the change of the effective update B A from the SFT adapter over the norm of the SFT adapter's B A, all "
                                                          "layers pooled, analytic in float64",
                               "cumulative_displacement_realized": "the same measured on the float32 tensors in the model",
                               "path_length": "the number of steps made times the displacement of a step: what the cumulative displacement would be if every step had the same direction"}}
        if analytic["global"] > 0.0 and abs(realized["global"] - analytic["global"]) > REALIZED_TOLERANCE * analytic["global"]:
            raise RuntimeError("the displacement of the adapter in the model is not the analytic displacement of the mean")
        if isinstance(self.space, ProductSVD):
            out["spectral"] = spectral_record(self.space.basis, self.settings.spectral_bands, before.numpy(), z.numpy())
        return out

    def _extend(self, summary, context):
        super()._extend(summary, context)
        effective = self._effective(context["mean_before"])
        effective["path_length"] = effective.pop("path_length_before_this_round") + (self.settings.update_displacement if summary["update"]["applied"] else 0.0)
        summary["effective"] = effective
