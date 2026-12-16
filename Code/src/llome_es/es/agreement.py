"""Agreement between two replicates of antithetic reward differences, and gradient cosines. NumPy only.

``a`` and ``b`` hold, for the same directions ``eps_i`` in the same order, the
antithetic difference ``D_i = F(+eps_i) - F(-eps_i)`` measured twice: under two
decoding seeds, on two prompt blocks, or at two perturbation scales. The
antithetic gradient estimate is ``g = sum_i D_i eps_i`` up to a positive factor,
so the cosine between two estimates is ``a' G b / sqrt(a' G a * b' G b)`` with
``G`` the Gram matrix of the directions (``gram_matrix``).

Null references permute one replicate over the directions: the same values, no
information about which direction they belong to.
"""

from __future__ import annotations

import numpy as np


def gram_matrix(directions) -> np.ndarray:
    """``E E'`` for directions given as rows."""
    e = np.asarray(directions, dtype=float)
    return e @ e.T


def gram_cosine(a, b, gram) -> float | None:
    """Cosine between the gradient estimates built from ``a`` and from ``b``; ``None`` if either is zero."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    norm = (a @ gram @ a) * (b @ gram @ b)
    return float(a @ gram @ b / np.sqrt(norm)) if norm > 0 else None


def permuted_cosines(a, b, gram, permutations: int, seed: int) -> np.ndarray:
    """Cosines with ``b`` permuted over the directions (``permutations`` draws; degenerate draws dropped)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    shuffled = np.array([b[rng.permutation(len(b))] for _ in range(permutations)])
    numerator = shuffled @ (gram @ a)
    norm = (a @ gram @ a) * np.einsum("ri,ij,rj->r", shuffled, gram, shuffled)
    keep = norm > 0
    return numerator[keep] / np.sqrt(norm[keep])


def null_summary(observed: float | None, null: np.ndarray) -> dict | None:
    """The central 95% range of a permutation null and the two-sided share of draws at least as extreme as ``observed``."""
    if observed is None or len(null) == 0:
        return None
    low, high = np.quantile(null, [0.025, 0.975])
    return {"low": float(low), "high": float(high), "p_value": float((1 + np.sum(np.abs(null) >= abs(observed))) / (1 + len(null)))}


def sign_agreement(a, b) -> dict:
    """Share of directions whose two differences have the same sign, among those where neither is zero."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    both = (a != 0) & (b != 0)
    return {"same": float(np.mean(np.sign(a[both]) == np.sign(b[both]))) if both.any() else None, "compared": int(both.sum()), "directions": int(len(a))}


def correlation_ci(a, b, resamples: int, seed: int) -> dict | None:
    """Pearson correlation over directions with a 95% bootstrap interval (directions resampled)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.std() == 0 or b.std() == 0:
        return None
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(a), size=(resamples, len(a)))
    x, y = a[index], b[index]
    x, y = x - x.mean(axis=1, keepdims=True), y - y.mean(axis=1, keepdims=True)
    denominator = np.sqrt((x**2).sum(axis=1) * (y**2).sum(axis=1))
    values = (x * y).sum(axis=1)[denominator > 0] / denominator[denominator > 0]
    low, high = np.quantile(values, [0.025, 0.975])
    return {"value": float(np.corrcoef(a, b)[0, 1]), "low": float(low), "high": float(high)}


def replicate_agreement(a, b, gram, *, resamples: int = 10_000, permutations: int = 2_000, seed: int = 0) -> dict:
    """How well two replicates of ``D`` agree.

    ``signal_variance`` is the mean of ``a_i * b_i`` (the part of ``D`` that
    repeats), ``noise_variance`` the mean of ``(a_i - b_i)^2 / 2`` (the part
    that does not, for one replicate), and ``signal_to_noise`` their ratio.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    signal, noise = float(np.mean(a * b)), float(np.mean((a - b) ** 2) / 2)
    cosine = gram_cosine(a, b, gram)
    return {
        "rms_a": float(np.sqrt(np.mean(a**2))), "rms_b": float(np.sqrt(np.mean(b**2))),
        "signal_variance": signal, "noise_variance": noise, "signal_to_noise": signal / noise if noise > 0 else None,
        "correlation": correlation_ci(a, b, resamples, seed), "sign_agreement": sign_agreement(a, b),
        "gradient_cosine": cosine, "gradient_cosine_null": null_summary(cosine, permuted_cosines(a, b, gram, permutations, seed)),
    }


def alignment_with(d, directions, target, *, permutations: int = 2_000, seed: int = 0) -> dict:
    """How much of the gradient estimate ``sum_i d_i eps_i`` points along the unit vector ``target``.

    ``cosine``: between the estimate and ``target``. ``attainable``: the largest
    cosine any combination of the given directions can have with ``target`` (the
    norm of its projection onto their span); with fewer directions than
    dimensions this is below 1. ``component_correlation``: correlation over
    directions between ``d_i`` and ``eps_i . target``. ``slope``: least-squares
    slope through the origin of ``d_i`` on ``eps_i . target``.
    """
    d, e, u = np.asarray(d, dtype=float), np.asarray(directions, dtype=float), np.asarray(target, dtype=float)
    u = u / np.linalg.norm(u)
    component, gram = e @ u, e @ e.T
    norm = d @ gram @ d
    cosine = float(d @ component / np.sqrt(norm)) if norm > 0 else None
    coefficients, *_ = np.linalg.lstsq(e.T, u, rcond=None)
    rng = np.random.default_rng(seed)
    shuffled = np.array([d[rng.permutation(len(d))] for _ in range(permutations)])
    norms = np.einsum("ri,ij,rj->r", shuffled, gram, shuffled)
    null = (shuffled @ component)[norms > 0] / np.sqrt(norms[norms > 0])
    return {
        "cosine": cosine, "attainable": float(np.linalg.norm(e.T @ coefficients)), "cosine_null": null_summary(cosine, null),
        "component_correlation": float(np.corrcoef(d, component)[0, 1]) if d.std() > 0 and component.std() > 0 else None,
        "slope": float(d @ component / (component @ component)),
    }


def prompt_structure(d_a, d_b, *, halves=None, splits: int = 2_000, permutations: int = 1_000, seed: int = 0) -> dict:
    """How the antithetic differences are distributed over prompts, and whether prompts move together.

    ``d_a`` and ``d_b`` are (directions, prompts) arrays of per-prompt
    differences under two decoding seeds; most statistics use their mean ``d``.

    - ``prompts_with_a_difference``, ``top5_share`` (of the summed absolute
      differences), ``effective_prompts`` (inverse Herfindahl of those sums).
    - ``variance_ratio``: variance over directions of the prompt total, divided
      by the sum of the prompts' own variances. 1 if prompts respond to a
      direction independently, above 1 if they move together, below 1 if gains
      on some prompts come with losses on others. ``variance_ratio_null`` is the
      same ratio with every prompt's differences permuted over the directions
      independently (prompts decoupled), with a two-sided p-value.
    - ``signal_variance_ratio``: the same from products across the two decoding
      seeds only (``d_a`` against ``d_b``), which decoding noise does not enter.
    - ``split_half``: correlation over directions between the mean differences
      of two random halves of the prompts, over ``splits`` random splits; and
      where the fixed split ``halves`` (two index lists) falls among them.
    """
    d_a, d_b = np.asarray(d_a, dtype=float), np.asarray(d_b, dtype=float)
    d = (d_a + d_b) / 2
    n_dir, n_prompts = d.shape
    rng = np.random.default_rng(seed)
    influence = np.abs(d).sum(axis=0)
    total = influence.sum()

    def ratio(x):
        centred = x - x.mean(axis=0)
        own = (centred**2).sum(axis=1).mean()
        return float((centred.sum(axis=1) ** 2).mean() / own) if own > 0 else None

    observed = ratio(d)
    null = np.array([ratio(np.stack([d[rng.permutation(n_dir), p] for p in range(n_prompts)], axis=1)) for _ in range(permutations)]) if observed is not None else np.array([])
    a, b = d_a - d_a.mean(axis=0), d_b - d_b.mean(axis=0)
    cross = a.T @ b / n_dir
    out = {
        "prompts": n_prompts, "prompts_with_a_difference": int((influence > 0).sum()),
        "top5_share": float(np.sort(influence)[-5:].sum() / total) if total > 0 else None,
        "effective_prompts": float(total**2 / (influence**2).sum()) if total > 0 else None,
        "variance_ratio": observed,
        "variance_ratio_null": {"low": float(np.quantile(null, 0.025)), "high": float(np.quantile(null, 0.975)),
                                "p_value": float(min(1.0, 2 * min((1 + np.sum(null <= observed)) / (1 + len(null)), (1 + np.sum(null >= observed)) / (1 + len(null)))))} if len(null) else None,
        "signal_variance_ratio": float(cross.sum() / np.trace(cross)) if np.trace(cross) > 0 else None,
    }
    values = []
    for _ in range(splits):
        order = rng.permutation(n_prompts)
        x, y = d[:, order[: n_prompts // 2]].mean(axis=1), d[:, order[n_prompts // 2:]].mean(axis=1)
        if x.std() > 0 and y.std() > 0:
            values.append(np.corrcoef(x, y)[0, 1])
    values = np.array(values)
    if len(values):
        out["split_half"] = {"splits": int(len(values)), "mean": float(values.mean()), "low": float(np.quantile(values, 0.025)), "high": float(np.quantile(values, 0.975)),
                             "share_negative": float(np.mean(values < 0))}
        if halves is not None:
            x, y = d[:, list(halves[0])].mean(axis=1), d[:, list(halves[1])].mean(axis=1)
            fixed = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else None
            out["split_half"].update({"fixed": fixed, "fixed_percentile": float(np.mean(values <= fixed)) if fixed is not None else None})
    else:
        out["split_half"] = None
    return out


def attainable_reference(n_directions: int, dim: int, *, draws: int = 2_000, seed: int = 0, observed: float | None = None) -> dict:
    """The attainable cosine (see ``alignment_with``) for random Gaussian directions instead of the ones actually sampled.

    The bound on the cosine between a gradient estimate and a target is a
    property of the sampled directions' span. This gives its mean and central
    95% range over ``draws`` random sets of ``n_directions`` standard normal
    directions in ``dim`` dimensions (by symmetry the target does not matter),
    and the share of such sets whose bound is at least ``observed``.
    """
    rng = np.random.default_rng(seed)
    target = np.zeros(dim)
    target[0] = 1.0
    values = np.empty(draws)
    for j in range(draws):
        e = rng.normal(size=(n_directions, dim))
        coefficients, *_ = np.linalg.lstsq(e.T, target, rcond=None)
        values[j] = np.linalg.norm(e.T @ coefficients)
    low, high = np.quantile(values, [0.025, 0.975])
    out = {"mean": float(values.mean()), "low": float(low), "high": float(high), "draws": draws}
    if observed is not None:
        out["share_at_least_observed"] = float(np.mean(values >= observed))
    return out
