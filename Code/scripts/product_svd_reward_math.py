"""Numerics of the ProductSVD reward-signal calibration (Phase 5; docs/ES_PRODUCT_SVD.md). NumPy only: no model, no oracle.

One *condition* is a search space at one perturbation size. Its observations
are the rewards of ``m`` antithetic pairs on ``B`` prompt blocks under ``R``
decoding replicates:

``J[i, s, b, r]``      the objective of the model ``mean + s sigma eps_i`` (``s``: 0 plus, 1 minus) on block ``b`` under replicate ``r``
``D[i, b, r]``         ``J[i, 0, b, r] - J[i, 1, b, r]``, the antithetic reward difference
``pp[i, b, r, j]``     the same difference for prompt ``j`` of the block alone (objectives that are a mean over prompts: ``D = mean_j pp``)

The estimator is not here: a gradient estimate is ``IsotropicGaussian.gradient``
of the ES runs, called by the script. What is here are the readings of ``D``:

``repeat_variance``   The repeat-variance decomposition of two measurements
    ``a`` and ``b`` of the same directions (``llome_es.es.agreement.replicate_agreement``):
    the *signal variance* is the mean of ``a_i b_i`` (what repeats), the
    *noise variance* the mean of ``(a_i - b_i)^2 / 2`` (what does not, for one
    measurement), their ratio the signal-to-noise ratio of one measurement.
    The signal variance is an unbiased estimate and can be negative; it is
    never clipped. The ratio is ``None`` with a stated reason when the noise
    variance is zero; a ratio of a negative signal variance is reported as it
    is and flagged. Intervals resample the directions.

``sign_table``        Signs of the two measurements, direction by direction,
    with zero differences counted on their own.

``leave_out``         The per-prompt differences without the most influential
    prompts of every block (influence: ``prompt_concentration`` of the ES
    diagnostics, the sum over directions of the absolute difference).

Nothing here is an input of an update, of a draw or of a selection.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llome_es.es.agreement import correlation_ci, gram_cosine, null_summary, permuted_cosines, replicate_agreement  # noqa: E402
from llome_es.es.estimator_diagnostics import direction_summary, prompt_concentration  # noqa: E402

#: Objectives that are the mean over the prompts of a per-prompt value (so that ``D = mean_j pp``).
PROMPT_MEAN_OBJECTIVES = ("mean_positive_improvement", "best_of_two_improvement", "feasibility_rate", "improvement_probability", "novel_improving_rate")
#: Every objective, the primary first. ``mean_feasible_fitness`` is a ratio (sum of fitness over the feasible responses of the evaluation) and has no per-prompt form.
OBJECTIVES = (*PROMPT_MEAN_OBJECTIVES, "mean_feasible_fitness")
PRIMARY = "mean_positive_improvement"
OBJECTIVE_NOTES = {
    "mean_positive_improvement": "the reward of the ES runs: max(0, f(output) - f(prompt)) for a parsed feasible output, 0 for a copy, an unparseable or an infeasible output; "
                                 "mean over every scheduled response of the evaluation",
    "best_of_two_improvement": "per prompt the larger of its two responses' improvements; mean over the prompts",
    "feasibility_rate": "share of the scheduled responses that parse and are feasible",
    "improvement_probability": "share of the scheduled responses with a positive improvement",
    "novel_improving_rate": "share of the scheduled responses with a positive improvement whose sequence is not in the GA archive",
    "mean_feasible_fitness": "sum of the fitness of the feasible responses divided by the number of feasible responses of the evaluation (not by the scheduled responses); "
                             "undefined for an evaluation without a feasible response",
}


# ---------------------------------------------------------------- observations


def evaluation_values(fitness: Sequence["float | None"], prompt_fitness: Sequence[float], novel: Sequence[bool], k: int) -> dict[str, Any]:
    """The objectives of one evaluation and their per-prompt values.

    ``fitness`` lists the responses prompt by prompt, ``k`` each (``None``:
    unparsed or infeasible); ``novel[i]`` says whether response ``i`` parsed to
    a sequence outside the GA archive. Returns ``J`` (objective -> value,
    ``None`` where undefined) and ``by_prompt`` (objective -> array over prompts).
    """
    feasible = np.array([f is not None for f in fitness], dtype=bool).reshape(-1, k)
    values = np.array([0.0 if f is None else float(f) for f in fitness], dtype=np.float64).reshape(-1, k)
    base = np.asarray(prompt_fitness, dtype=np.float64)
    if len(base) != len(values):
        raise ValueError("fitness does not hold k responses per prompt")
    gain = np.where(feasible, np.maximum(0.0, values - base[:, None]), 0.0)
    new = np.asarray(novel, dtype=bool).reshape(-1, k) & (gain > 0)
    by_prompt = {"mean_positive_improvement": gain.mean(axis=1), "best_of_two_improvement": gain.max(axis=1), "feasibility_rate": feasible.mean(axis=1),
                 "improvement_probability": (gain > 0).mean(axis=1), "novel_improving_rate": new.mean(axis=1)}
    J: dict[str, "float | None"] = {name: float(v.mean()) for name, v in by_prompt.items()}
    J["mean_feasible_fitness"] = float(values[feasible].mean()) if feasible.any() else None
    return {"J": J, "by_prompt": by_prompt}


def differences(J) -> np.ndarray:
    """``D[i, b, r]`` from ``J[i, s, b, r]``; ``nan`` where an objective was undefined on either side."""
    J = np.asarray(J, dtype=np.float64)
    if J.ndim != 4 or J.shape[1] != 2:
        raise ValueError("J has the shape (directions, 2 signs, blocks, replicates)")
    return J[:, 0] - J[:, 1]


def distribution(d) -> dict[str, Any]:
    """``direction_summary`` of the ES diagnostics, on the defined entries, with how many were undefined."""
    d = np.asarray(d, dtype=np.float64).ravel()
    defined = d[np.isfinite(d)]
    if not len(defined):
        return {"directions": 0, "undefined": int(len(d))}
    return {**direction_summary(defined), "undefined": int(len(d) - len(defined))}


# ---------------------------------------------------------------- two measurements of the same directions


def sign_table(a, b) -> dict[str, Any]:
    """Signs of two measurements of the same directions; zero differences are counted separately and enter no agreement rate."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    both = (a != 0) & (b != 0)
    same = int((np.sign(a[both]) == np.sign(b[both])).sum())
    return {"directions": int(len(a)), "both_nonzero": int(both.sum()), "same_sign": same, "opposite_sign": int(both.sum()) - same,
            "same_sign_share_of_both_nonzero": same / int(both.sum()) if both.any() else None,
            "zero_in_the_first_only": int(((a == 0) & (b != 0)).sum()), "zero_in_the_second_only": int(((a != 0) & (b == 0)).sum()), "zero_in_both": int(((a == 0) & (b == 0)).sum())}


def _interval(values: np.ndarray) -> "list[float] | None":
    values = values[np.isfinite(values)]
    return [float(x) for x in np.quantile(values, [0.025, 0.975])] if len(values) else None


def repeat_variance(a, b, gram=None, *, resamples: int = 10_000, permutations: int = 2_000, seed: int = 0) -> dict[str, Any]:
    """The repeat-variance decomposition of two measurements of the same directions, with intervals over directions. See the module docstring."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) < 2:
        raise ValueError("two measurements of the same directions, at least two")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return {"directions": int(len(a)), "defined": False, "reason": "the objective is undefined for a model of this condition"}
    gram = np.eye(len(a)) if gram is None else np.asarray(gram, dtype=np.float64)
    base = replicate_agreement(a, b, gram, resamples=resamples, permutations=permutations, seed=seed)
    signal, noise = base["signal_variance"], base["noise_variance"]
    index = np.random.default_rng(seed).integers(0, len(a), size=(resamples, len(a)))
    x, y = a[index], b[index]
    signals, noises = (x * y).mean(axis=1), ((x - y) ** 2).mean(axis=1) / 2
    ratios = np.full(resamples, np.nan)
    np.divide(signals, noises, out=ratios, where=noises > 0)
    if noise > 0:
        snr, reason = signal / noise, None if signal > 0 else "the estimated signal variance is not positive: no reproducible part can be told from the noise; the ratio is reported as it is, not clipped"
    else:
        snr, reason = None, "the noise variance is zero (the two measurements are identical): the ratio is undefined"
    centred_a, centred_b = a - a.mean(), b - b.mean()
    return {
        "directions": int(len(a)), "defined": True,
        "rms_first": base["rms_a"], "rms_second": base["rms_b"],
        "signal_variance": signal, "noise_variance": noise, "signal_to_noise": snr, "signal_to_noise_note": reason, "signal_variance_is_positive": bool(signal > 0),
        "signal_variance_about_the_mean": float((centred_a * centred_b).mean()),
        "interval_95": {"signal_variance": _interval(signals), "noise_variance": _interval(noises), "signal_to_noise": _interval(ratios)},
        "share_of_resamples_with_a_signal_variance_not_above_zero": float(np.mean(signals <= 0)),
        "resamples_with_an_undefined_ratio": int(np.sum(~np.isfinite(ratios))),
        "correlation": base["correlation"], "signs": sign_table(a, b),
        "gradient_cosine": base["gradient_cosine"], "gradient_cosine_null": base["gradient_cosine_null"],
    }


def paired_difference(stat: Callable[[np.ndarray, np.ndarray], float], first: tuple, second: tuple, *, resamples: int = 10_000, seed: int = 0) -> dict[str, Any]:
    """``stat(a, b)`` of one condition minus that of another, with an interval from resampling the directions jointly (the two share directions and decoding seeds)."""
    (a1, b1), (a2, b2) = (tuple(np.asarray(v, dtype=np.float64) for v in pair) for pair in (first, second))
    index = np.random.default_rng(seed).integers(0, len(a1), size=(resamples, len(a1)))
    draws = np.array([stat(a1[i], b1[i]) - stat(a2[i], b2[i]) for i in index])
    value = stat(a1, b1) - stat(a2, b2)
    return {"difference": float(value), "interval_95": _interval(draws), "share_of_resamples_above_zero": float(np.mean(draws > 0))}


def signal_variance(a, b) -> float:
    return float(np.mean(np.asarray(a) * np.asarray(b)))


def noise_variance(a, b) -> float:
    return float(np.mean((np.asarray(a) - np.asarray(b)) ** 2) / 2)


# ---------------------------------------------------------------- gradient estimates of the cells of one condition


def cosine(a, b) -> "float | None":
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / norm) if norm > 0 else None


def cell_agreement(D, eps, *, permutations: int = 2_000, resamples: int = 10_000, seed: int = 0) -> dict[str, Any]:
    """Agreement of the gradient estimates of the (block, replicate) cells of one condition, on its shared directions.

    ``D`` is (directions, blocks, replicates), ``eps`` (directions, dimension).
    The cosine of two estimates ``sum_i d_i eps_i`` is computed on the Gram
    matrix of the directions; its null permutes one cell's differences over
    the directions (the same values, no knowledge of the direction they belong
    to). Pairs of cells are grouped by what they share. Everything is
    conditional on this direction panel.
    """
    D, eps = np.asarray(D, dtype=np.float64), np.asarray(eps, dtype=np.float64)
    m, blocks, replicates = D.shape
    gram = eps @ eps.T
    cells = [(b, r) for b in range(blocks) for r in range(replicates)]
    rows = []
    for x, (b1, r1) in enumerate(cells):
        for b2, r2 in cells[x + 1:]:
            a, c = D[:, b1, r1], D[:, b2, r2]
            value = gram_cosine(a, c, gram)
            kind = "same_block_other_replicate" if b1 == b2 else ("other_block_same_replicate_index" if r1 == r2 else "other_block_other_replicate")
            rows.append({"cells": [[b1, r1], [b2, r2]], "kind": kind, "gradient_cosine": value,
                         "gradient_cosine_null": null_summary(value, permuted_cosines(a, c, gram, permutations, seed)),
                         "difference_correlation": correlation_ci(a, c, resamples, seed), "signs": sign_table(a, c)})
    groups = {}
    for kind in ("same_block_other_replicate", "other_block_same_replicate_index", "other_block_other_replicate"):
        values = [r["gradient_cosine"] for r in rows if r["kind"] == kind and r["gradient_cosine"] is not None]
        correlations = [r["difference_correlation"]["value"] for r in rows if r["kind"] == kind and r["difference_correlation"] is not None]
        groups[kind] = {"pairs": sum(r["kind"] == kind for r in rows), "mean_gradient_cosine": float(np.mean(values)) if values else None,
                        "mean_difference_correlation": float(np.mean(correlations)) if correlations else None}
    return {"pairs": rows, "by_kind": groups,
            "note": "another block never shares a decoding seed, whatever the replicate index: a decoding seed belongs to (pair, replicate, block)"}


# ---------------------------------------------------------------- prompts


def concentration(pp) -> dict[str, Any]:
    """``prompt_concentration`` of the ES diagnostics. ``pp`` is (directions, prompts): replicate-averaged per-prompt differences."""
    return prompt_concentration(pp)


def influence_order(pp) -> list[int]:
    """Prompts by decreasing influence (the sum over the directions of the absolute difference; ties by index)."""
    amounts = np.abs(np.asarray(pp, dtype=np.float64)).sum(axis=0)
    return [int(j) for j in np.lexsort((np.arange(len(amounts)), -amounts))]


def leave_out(pp, k: int) -> np.ndarray:
    """``D[i, b, r]`` of the prompts that remain when the ``k`` most influential prompts of every block are dropped. ``pp`` is (directions, blocks, replicates, prompts)."""
    pp = np.asarray(pp, dtype=np.float64)
    m, blocks, replicates, n = pp.shape
    if not 0 <= k < n:
        raise ValueError("at least one prompt of a block remains")
    out = np.empty((m, blocks, replicates))
    for b in range(blocks):
        keep = sorted(influence_order(pp[:, b].mean(axis=1))[k:])
        out[:, b] = pp[:, b][:, :, keep].mean(axis=2)
    return out


def gradient_contributions(pp_mean, eps, sigma: float) -> dict[str, Any]:
    """Each prompt's share of the squared norm of the estimate, ``g_j . g / |g|^2`` with ``g = sum_j g_j`` (the shares sum to 1 and can be negative).

    ``pp_mean`` is (directions, prompts). Also the smallest cosine between the
    estimate and the estimate without one prompt.
    """
    pp_mean, eps = np.asarray(pp_mean, dtype=np.float64), np.asarray(eps, dtype=np.float64)
    m, n = pp_mean.shape
    parts = pp_mean.T @ eps / (2.0 * m * sigma * n)
    g = parts.sum(axis=0)
    total = float(g @ g)
    if total == 0.0:
        return {"prompts": n, "defined": False}
    shares = np.sort(parts @ g / total)[::-1]
    without = [cosine(g - parts[j], g) for j in range(n)]
    return {"prompts": n, "defined": True, "top1_share": float(shares[0]), "top5_share": float(shares[:5].sum()), "top10_share": float(shares[:10].sum()),
            "prompts_with_a_negative_share": int((shares < 0).sum()), "sum_of_the_negative_shares": float(shares[shares < 0].sum()),
            "smallest_cosine_with_the_estimate_without_one_prompt": float(min(v for v in without if v is not None)) if any(v is not None for v in without) else None}


# ---------------------------------------------------------------- where a proposed update lies


def band_shares(squares, rank_index, bands: Sequence[Sequence[int]]) -> dict[str, float]:
    """Shares of ``sum(squares)`` by singular-rank band (1-based, inclusive)."""
    squares, rank_index = np.asarray(squares, dtype=np.float64), np.asarray(rank_index)
    total = float(squares.sum())
    return {f"{low}-{high}": (float(squares[(rank_index >= low - 1) & (rank_index < high)].sum()) / total if total > 0 else float("nan")) for low, high in bands}


def permutation_null(stat: Callable[[np.ndarray], Mapping[str, float]], d, eps, sigma: float, permutations: int, seed: int) -> dict[str, dict[str, float]]:
    """``stat`` of the estimate from the measured differences permuted over the directions: mean and central 95% range of every entry.

    The same differences attached to directions at random: what the shares of a
    proposed update look like when the differences carry no information about
    the directions.
    """
    d, eps = np.asarray(d, dtype=np.float64), np.asarray(eps, dtype=np.float64)
    rng = np.random.default_rng(seed)
    rows: dict[str, list[float]] = {}
    for _ in range(permutations):
        g = d[rng.permutation(len(d))] @ eps / (2.0 * sigma * len(d))
        for key, value in stat(g).items():
            rows.setdefault(key, []).append(value)
    out = {}
    for key, values in rows.items():
        v = np.asarray(values, dtype=np.float64)
        v = v[np.isfinite(v)]
        out[key] = {"mean": float(v.mean()), "low": float(np.quantile(v, 0.025)), "high": float(np.quantile(v, 0.975))} if len(v) else None
    return out
