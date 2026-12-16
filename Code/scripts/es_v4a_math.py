"""Numerical pieces of the fixed-state ES diagnostic (M4D-V4A, docs/ES_V4A.md). NumPy only: no model, no oracle, no file.

Everything the diagnostic computes from its stored observations is here, so
that it can be tested on the CPU and so that the generation stages and the
analysis use one definition.

**Observations.** ``rewards[direction, replicate, sign, prompt]`` is the
positive-improvement reward of the one candidate a perturbed model generated
for a prompt: sign 0 is ``z + sigma * eps``, sign 1 is ``z - sigma * eps``.
Invalid, infeasible, copied, worsened and equally fit outputs are zeros and
stay in every mean.

**The estimator.** With ``D[i, r]`` the mean over the prompts of
``rewards[i, r, 0] - rewards[i, r, 1]``,

    g(S, G) = sum_{i in S} [mean_{r in G} D[i, r]] eps[i] / (2 |S| sigma)

for a set ``S`` of directions and a set ``G`` of decoding replicates. It is
linear in ``D``: the estimate of all replicates is the mean of the replicate
estimates, and the estimate of two equally large disjoint direction sets is
the mean of their estimates. Nothing is normalized before it is averaged.

**What can and cannot be compared.** A decoding seed belongs to one direction
and one replicate, so two estimates on disjoint direction sets share no random
number: they are independent estimates of the same gradient. Two estimates on
the same directions and disjoint replicate groups share the directions: their
agreement measures the decoding noise only.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------- small helpers


def cosine(a, b) -> "float | None":
    """The cosine of two vectors; ``None`` when either is zero (it is undefined, not zero)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return None
    return float(a @ b / (na * nb))


def pearson(a, b) -> "float | None":
    """The correlation of two vectors; ``None`` when one of them is constant."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    a, b = a - a.mean(), b - b.mean()
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / norm) if norm > 0 else None


def rms(v) -> float:
    v = np.asarray(v, dtype=np.float64)
    return float(np.sqrt(np.mean(v**2)))


def describe(values: Sequence["float | None"]) -> dict[str, Any]:
    """Mean, median and range of the defined values; how many were undefined."""
    v = [float(x) for x in values if x is not None]
    if not v:
        return {"n": len(values), "defined": 0, "mean": None, "median": None, "min": None, "max": None}
    return {"n": len(values), "defined": len(v), "mean": float(np.mean(v)), "median": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v))}


# ---------------------------------------------------------------- observations and the estimator


def check_rewards(rewards) -> np.ndarray:
    r = np.asarray(rewards, dtype=np.float64)
    if r.ndim != 4 or r.shape[2] != 2:
        raise ValueError("rewards have the shape (directions, replicates, 2 signs, prompts)")
    if not np.isfinite(r).all():
        raise FloatingPointError("a reward is not finite")
    return r


def prompt_differences(rewards) -> np.ndarray:
    """Per prompt, plus minus minus: shape (directions, replicates, prompts)."""
    r = check_rewards(rewards)
    return r[:, :, 0] - r[:, :, 1]


def antithetic_differences(rewards) -> np.ndarray:
    """``D[i, r]``: the mean over the prompts of the plus reward minus the minus reward; shape (directions, replicates)."""
    return prompt_differences(rewards).mean(axis=2)


def _indices(values, size: int, what: str) -> list[int]:
    out = list(range(size)) if values is None else [int(v) for v in values]
    if not out or len(set(out)) != len(out) or min(out) < 0 or max(out) >= size:
        raise ValueError(f"{what} are distinct indices below {size}, at least one")
    return out


def estimate(D, eps, sigma: float, directions=None, replicates=None) -> np.ndarray:
    """``g(S, G)`` of the module docstring. ``D`` is (directions, replicates), ``eps`` (directions, dimension)."""
    D, eps = np.asarray(D, dtype=np.float64), np.asarray(eps, dtype=np.float64)
    if D.ndim != 2 or eps.ndim != 2 or D.shape[0] != eps.shape[0]:
        raise ValueError("one row of differences and one direction vector per direction")
    if not sigma > 0:
        raise ValueError("sigma must be positive")
    S, G = _indices(directions, D.shape[0], "directions"), _indices(replicates, D.shape[1], "replicates")
    d = D[np.ix_(S, G)].mean(axis=1)  # raw differences averaged over the replicates: nothing is normalized first
    g = d @ eps[S] / (2.0 * len(S) * sigma)
    if not np.isfinite(g).all():
        raise FloatingPointError("the gradient estimate is not finite")
    return g


def replicate_gradients(D, eps, sigma: float, directions=None) -> np.ndarray:
    """One estimate per decoding replicate on the same directions: shape (replicates, dimension)."""
    D = np.asarray(D, dtype=np.float64)
    return np.stack([estimate(D, eps, sigma, directions, [r]) for r in range(D.shape[1])])


# ---------------------------------------------------------------- subsets


def prefix(m: int) -> tuple[int, ...]:
    """The first ``m`` directions in the stored order (Bank A, then Bank B)."""
    return tuple(range(m))


def consecutive_blocks(total: int, m: int) -> list[tuple[int, ...]]:
    """The stored order cut into disjoint blocks of ``m``."""
    return [tuple(range(start, start + m)) for start in range(0, total - m + 1, m)]


def disjoint_group_pairs(replicates: int, k: int) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Every unordered pair of disjoint groups of ``k`` replicates (28, 210 and 35 pairs for 1, 2 and 4 of 8)."""
    groups = list(itertools.combinations(range(replicates), k))
    return [(a, b) for a, b in itertools.combinations(groups, 2) if not set(a) & set(b)]


def random_subsets(total: int, m: int, draws: int, seed: int) -> list[tuple[int, ...]]:
    rng = np.random.default_rng(seed)
    return [tuple(sorted(int(i) for i in rng.choice(total, size=m, replace=False))) for _ in range(draws)]


def random_disjoint_pairs(total: int, m: int, draws: int, seed: int) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    if 2 * m > total:
        raise ValueError("two disjoint subsets of that size do not fit")
    rng, out = np.random.default_rng(seed), []
    for _ in range(draws):
        order = [int(i) for i in rng.permutation(total)]
        out.append((tuple(sorted(order[:m])), tuple(sorted(order[m : 2 * m]))))
    return out


# ---------------------------------------------------------------- agreement of two estimates


def _pair_row(da, db, gram, info_a=None, info_b=None) -> dict[str, Any]:
    """Two estimates given by their direction weights on a common Gram matrix (``gram[i, j] = eps_i . eps_j / (2 m sigma)^2``)."""
    na2, nb2, ab = float(da @ gram @ da), float(db @ gram @ db), float(da @ gram @ db)
    zero_a, zero_b = not da.any(), not db.any()
    na, nb = math.sqrt(max(na2, 0.0)), math.sqrt(max(nb2, 0.0))
    row = {"cosine": None if zero_a or zero_b else ab / (na * nb), "directional_difference_correlation": pearson(da, db),
           "relative_norm_difference": abs(na - nb) / ((na + nb) / 2) if na + nb > 0 else None, "distance": math.sqrt(max(na2 + nb2 - 2 * ab, 0.0)),
           "norm_a": na, "norm_b": nb, "zero_a": zero_a, "zero_b": zero_b, "inner": ab}
    if info_a is not None:
        both, either = int((info_a & info_b).sum()), int((info_a | info_b).sum())
        row.update(informative_prompts_in_both=both, informative_prompts_in_either=either, informative_prompt_jaccard=both / either if either else None)
    return row


def summarize_pairs(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out = {"pairs": len(rows), "zero_gradient_frequency": float(np.mean([r[z] for r in rows for z in ("zero_a", "zero_b")])) if rows else None}
    for key in ("cosine", "directional_difference_correlation", "relative_norm_difference", "distance", "informative_prompt_jaccard"):
        if rows and key in rows[0]:
            out[key] = describe([r[key] for r in rows])
    out["norm"] = describe([r[n] for r in rows for n in ("norm_a", "norm_b")])
    return out


def decoding_pairs(D, pp, eps, sigma: float, directions: Sequence[int], pairs) -> list[dict[str, Any]]:
    """The same directions, two disjoint groups of decoding replicates: one row per pair of groups.

    ``pp`` is ``prompt_differences``; a prompt is informative for a group when
    one of the group's evaluations on these directions has a nonzero difference
    for it.
    """
    D, pp, eps = np.asarray(D, dtype=np.float64), np.asarray(pp, dtype=np.float64), np.asarray(eps, dtype=np.float64)
    S = _indices(directions, D.shape[0], "directions")
    gram = eps[S] @ eps[S].T / (2.0 * len(S) * sigma) ** 2
    Ds, informative = D[S], (pp[S] != 0).any(axis=0)  # (replicates, prompts)
    rows = []
    for a, b in pairs:
        a, b = list(a), list(b)
        rows.append({"groups": [a, b], **_pair_row(Ds[:, a].mean(axis=1), Ds[:, b].mean(axis=1), gram, informative[a].any(axis=0), informative[b].any(axis=0))})
    return rows


def direction_pairs(D, eps, sigma: float, pairs, replicates: Sequence[int]) -> list[dict[str, Any]]:
    """Two disjoint direction sets of equal size, the same replicate indices: one row per pair. The two estimates share no random number."""
    D, eps = np.asarray(D, dtype=np.float64), np.asarray(eps, dtype=np.float64)
    G = _indices(replicates, D.shape[1], "replicates")
    rows = []
    for a, b in pairs:
        if set(a) & set(b) or len(a) != len(b):
            raise ValueError("the two direction sets are disjoint and equally large")
        ga, gb = estimate(D, eps, sigma, a, G), estimate(D, eps, sigma, b, G)
        na, nb = float(np.linalg.norm(ga)), float(np.linalg.norm(gb))
        rows.append({"directions": [list(a), list(b)], "cosine": cosine(ga, gb), "relative_norm_difference": abs(na - nb) / ((na + nb) / 2) if na + nb > 0 else None,
                     "distance": float(np.linalg.norm(ga - gb)), "norm_a": na, "norm_b": nb, "zero_a": na == 0.0, "zero_b": nb == 0.0, "inner": float(ga @ gb),
                     "directional_difference_correlation": None})
    return rows


# ---------------------------------------------------------------- decoding noise


def decoding_noise(D, eps, sigma: float, directions=None) -> dict[str, Any]:
    """The decoding noise of the estimate on fixed directions, from all its replicates.

    With replicate gradients ``g_r`` (independent given the directions, equal
    in distribution) and their mean ``g``: the trace of their covariance is
    estimated by ``sum_r |g_r - g|^2 / (R - 1)``; the mean of ``R`` replicates
    has the noise ``trace / R``; and ``|g|^2 - trace / R`` is an unbiased
    estimate of the squared norm of what the replicates share (the conditional
    expectation of the estimate given the directions). When it is negative the
    replicates show no common part that can be told from their noise: it is
    reported as it is, flagged, and never clipped.
    """
    G = replicate_gradients(D, eps, sigma, directions)
    R = G.shape[0]
    if R < 2:
        raise ValueError("the decoding variance needs at least two replicates")
    mean = G.mean(axis=0)
    trace = float(((G - mean) ** 2).sum() / (R - 1))
    norm2 = float(mean @ mean)
    signal2 = norm2 - trace / R
    predicted = {str(k): (signal2 / (signal2 + trace / k) if signal2 > 0 else None) for k in (1, 2, 4, 8, 16)}
    return {"replicates": R, "replicate_gradient_norms": [float(np.linalg.norm(g)) for g in G], "zero_replicate_gradients": int((~G.any(axis=1)).sum()),
            "mean_gradient_norm": math.sqrt(norm2), "mean_gradient_squared_norm": norm2, "trace_of_the_decoding_noise_covariance": trace,
            "decoding_variance_of_the_replicate_average": trace / R, "noise_corrected_squared_signal_norm": signal2, "signal_estimate_is_positive": bool(signal2 > 0),
            "noise_corrected_signal_norm": math.sqrt(signal2) if signal2 > 0 else None,
            "share_of_the_squared_norm_that_is_decoding_noise": (trace / R) / norm2 if norm2 > 0 else None,
            "predicted_cosine_of_two_independent_k_replicate_averages": predicted,
            "note": "the prediction is signal / (signal + trace / k), an extrapolation from the replicate covariance; it is None when the corrected signal is not positive. "
                    "Two independent averages of all the replicates do not exist in this collection."}


# ---------------------------------------------------------------- what independent directions share


def common_signal(D_bar, eps, sigma: float) -> dict[str, Any]:
    """An unbiased estimate of the squared norm of the gradient the directions' single estimates share.

    ``h_i = D_bar[i] eps[i] / (2 sigma)`` is the estimate from direction ``i``
    alone; the ``h_i`` are independent and each is unbiased for the gradient of
    the Gaussian-smoothed objective. The mean of ``h_i . h_j`` over the pairs
    ``i != j`` is therefore unbiased for its squared norm, whatever the
    decoding noise and however few directions there are. The standard error is
    the jackknife over directions. A value that is not positive means no shared
    gradient is detectable: reported as it is.
    """
    D_bar, eps = np.asarray(D_bar, dtype=np.float64), np.asarray(eps, dtype=np.float64)
    M = len(D_bar)
    if M < 3:
        return {"directions": M, "squared_norm": None, "standard_error": None, "positive": False, "norm": None}
    h = D_bar[:, None] * eps / (2.0 * sigma)
    total, squares = h.sum(axis=0), (h * h).sum(axis=1)

    def u(vector, own, n):
        return float((vector @ vector - own) / (n * (n - 1)))

    value = u(total, squares.sum(), M)
    leave = np.array([u(total - h[i], squares.sum() - squares[i], M - 1) for i in range(M)])
    se = float(np.sqrt((M - 1) / M * ((leave - leave.mean()) ** 2).sum()))
    return {"directions": M, "squared_norm": value, "standard_error": se, "positive": bool(value > 0), "norm": math.sqrt(value) if value > 0 else None,
            "z": value / se if se > 0 else None}


def variance_components(D, eps, sigma: float) -> dict[str, Any]:
    """What the squared norm of an estimate is made of: ``E |g(m, k)|^2 = S + (A + B / k) / m``.

    ``h_ir = D[i, r] eps[i] / (2 sigma)`` is the estimate from one direction
    and one decoding replicate. ``S`` is the squared norm of its expectation
    (``common_signal``); ``B`` the decoding variance of one replicate
    (``E |h_ir - E[h_ir | direction]|^2``, from the replicates of each
    direction); ``A`` the variance from the choice of the direction
    (``E |E[h | direction]|^2 - S``), which is not zero for a noise-free
    objective: for an exactly linear one it is ``(dimension + 1) S``. All three
    are unbiased estimates and none is clipped; ``A`` and ``S`` can come out
    negative when the decoding noise dominates.

    At a fixed number of evaluations ``m k`` the term ``B / (m k)`` is the
    same however they are split, and ``A / m`` falls with the directions only.
    """
    D, eps = np.asarray(D, dtype=np.float64), np.asarray(eps, dtype=np.float64)
    M, K = D.shape
    if M < 3 or K < 2:
        return {"directions": M, "replicates": K, "S": None, "A": None, "B": None}
    weight = (eps * eps).sum(axis=1) / (4.0 * sigma**2)
    B = float((D.var(axis=1, ddof=1) * weight).mean())
    S = common_signal(D.mean(axis=1), eps, sigma)["squared_norm"]
    A = float((D.mean(axis=1) ** 2 * weight).mean()) - S - B / K
    return {"directions": M, "replicates": K, "S": S, "A": A, "B": B, "A_over_S": A / S if S > 0 else None, "B_over_S": B / S if S > 0 else None,
            "A_for_a_linear_noise_free_objective_over_S": eps.shape[1] + 1}


def predicted_squared_norm(components: Mapping[str, Any], m: int, k: int) -> "float | None":
    """``S + (A + B / k) / m`` from ``variance_components``; ``None`` when they could not be estimated."""
    if components.get("S") is None:
        return None
    return components["S"] + (components["A"] + components["B"] / k) / m


def expected_squared_norm(D, eps, sigma: float, m: int, k: int, draws: int, seed: int) -> dict[str, Any]:
    """The mean squared norm of ``g`` over resampled sets of ``m`` directions and ``k`` replicates (one value when both are everything)."""
    D = np.asarray(D, dtype=np.float64)
    M, R = D.shape
    if m == M and k == R:
        g = estimate(D, eps, sigma)
        return {"mean": float(g @ g), "draws": 1, "resampled": False}
    rng, values = np.random.default_rng(seed), []
    for _ in range(draws):
        S = rng.choice(M, size=m, replace=False) if m < M else np.arange(M)
        G = rng.choice(R, size=k, replace=False) if k < R else np.arange(R)
        g = estimate(D, eps, sigma, S.tolist(), G.tolist())
        values.append(float(g @ g))
    return {"mean": float(np.mean(values)), "draws": draws, "resampled": True, "min": float(np.min(values)), "max": float(np.max(values))}


def span_projection(eps_a, eps_b, g_a, g_b) -> dict[str, Any]:
    """Ranks of the two direction sets and how much of each estimate lies in the other set's span."""
    eps_a, eps_b, g_a, g_b = (np.asarray(x, dtype=np.float64) for x in (eps_a, eps_b, g_a, g_b))

    def into(basis, g, other):
        coefficients, *_ = np.linalg.lstsq(basis.T, g, rcond=None)
        projected = basis.T @ coefficients
        total = float(g @ g)
        return {"fraction_of_squared_norm": float(projected @ projected) / total if total > 0 else None, "cosine_of_the_projection_with_the_other_estimate": cosine(projected, other)}

    dimension = eps_a.shape[1]
    return {"dimension": dimension, "rank_a": int(np.linalg.matrix_rank(eps_a)), "rank_b": int(np.linalg.matrix_rank(eps_b)),
            "rank_of_both": int(np.linalg.matrix_rank(np.vstack([eps_a, eps_b]))),
            "a_in_span_of_b": into(eps_b, g_a, g_b), "b_in_span_of_a": into(eps_a, g_b, g_a),
            "fraction_expected_for_a_random_vector": {"in_span_of_a": len(eps_a) / dimension, "in_span_of_b": len(eps_b) / dimension}}


def cross_prediction(D_bar_other, eps_other, g, sigma: float) -> dict[str, Any]:
    """Does an estimate predict the reward differences along directions it did not use?

    For a locally linear objective the antithetic difference along ``eps`` is
    ``2 sigma eps . gradient``. The measured differences of the other
    directions are compared with that prediction from ``g``.
    """
    predicted = 2.0 * sigma * (np.asarray(eps_other, dtype=np.float64) @ np.asarray(g, dtype=np.float64))
    measured = np.asarray(D_bar_other, dtype=np.float64)
    slope = float(predicted @ measured / (predicted @ predicted)) if predicted.any() else None
    return {"directions": len(measured), "correlation": pearson(predicted, measured), "slope_of_measured_on_predicted_through_the_origin": slope,
            "sign_agreement": float(np.mean(np.sign(predicted[measured != 0]) == np.sign(measured[measured != 0]))) if (measured != 0).any() else None,
            "directions_with_a_nonzero_measured_difference": int((measured != 0).sum())}


def linear_reference_cosine(m: int, dimension: int) -> float:
    """The expected agreement of two independent ``m``-direction estimates of an exactly linear, noise-free objective: about ``m / (m + dimension + 1)``."""
    return m / (m + dimension + 1)


# ---------------------------------------------------------------- prompts


def prompt_concentration(pp_mean) -> dict[str, Any]:
    """From the replicate-averaged per-prompt differences (directions, prompts): informative prompts, their effective number, the share of the five largest."""
    amounts = np.abs(np.asarray(pp_mean, dtype=np.float64)).sum(axis=0)
    total = float(amounts.sum())
    if total == 0.0:
        return {"informative_prompts": 0, "effective_prompts": None, "top5_share": None}
    return {"informative_prompts": int((amounts != 0).sum()), "effective_prompts": float(total**2 / float((amounts**2).sum())),
            "top5_share": float(np.sort(amounts)[::-1][:5].sum() / total)}


def prompt_gradients(pp_mean, eps, sigma: float) -> np.ndarray:
    """Each prompt's share of the estimate: ``g = sum_j out[j]``; shape (prompts, dimension)."""
    pp_mean, eps = np.asarray(pp_mean, dtype=np.float64), np.asarray(eps, dtype=np.float64)
    m, n = pp_mean.shape
    return pp_mean.T @ eps / (2.0 * m * sigma * n)


# ---------------------------------------------------------------- candidate policies


def normalized_step(g, eta: float) -> tuple[np.ndarray, bool]:
    """``eta * g / rms(g)`` and whether it is a no-op. An exactly zero ``g`` gives the zero step (nothing is divided); a nonfinite ``g`` raises."""
    g = np.asarray(g, dtype=np.float64)
    if not np.isfinite(g).all():
        raise FloatingPointError("the vector is not finite")
    if not g.any():
        return np.zeros_like(g), True
    return eta * g / rms(g), False


def strength_component(v) -> dict[str, Any]:
    """The part of a coordinate vector along a uniform rescaling of the adapter (all ones)."""
    v = np.asarray(v, dtype=np.float64)
    total = float(v @ v)
    return {"cosine_with_all_ones": cosine(v, np.ones(len(v))), "fraction_of_squared_norm": float(v.sum() ** 2 / len(v)) / total if total > 0 else None,
            "expected_fraction_for_a_random_direction": 1.0 / len(v)}


def span_residual(eps, v) -> "float | None":
    """The norm of the part of ``v`` outside the span of the rows of ``eps``, over the norm of ``v``."""
    eps, v = np.asarray(eps, dtype=np.float64), np.asarray(v, dtype=np.float64)
    norm = float(np.linalg.norm(v))
    if norm == 0.0:
        return None
    coefficients, *_ = np.linalg.lstsq(eps.T, v, rcond=None)
    return float(np.linalg.norm(v - eps.T @ coefficients)) / norm


POLICY_ORDER = ("sft", "es_low", "es_high", "negative", "ambient", "in_span", "es_high_small", "es_high_large")


def policy_names(ambient: int, in_span: int) -> list[str]:
    return ["sft", "es_low", "es_high", "negative", *[f"ambient_{i + 1}" for i in range(ambient)], *[f"in_span_{i + 1}" for i in range(in_span)], "es_high_small", "es_high_large"]


def build_policies(D, eps, sigma: float, *, eta: float, low_directions: Sequence[int], low_replicates: Sequence[int], small: float, large: float,
                   ambient: Sequence[Sequence[float]], coefficients: Sequence[Sequence[float]]) -> dict[str, Any]:
    """The candidate coordinates, every one from ``z = 0``. A function of the gradient observations and of the controls' random vectors only.

    ``ambient``: one standard normal vector of the dimension per ambient
    control. ``coefficients``: one standard normal vector of one entry per
    direction for every in-span control; the control is that combination of the
    directions, which is what the estimator returns for reward differences that
    are pure noise. Every nonzero step is scaled to its root-mean-square size.
    """
    D, eps = np.asarray(D, dtype=np.float64), np.asarray(eps, dtype=np.float64)
    g_low, g_high = estimate(D, eps, sigma, low_directions, low_replicates), estimate(D, eps, sigma)
    out: dict[str, Any] = {}

    def add(name, kind, vector, step, **extra):
        z, no_op = normalized_step(vector, step) if vector is not None else (np.zeros(eps.shape[1]), False)
        out[name] = {"kind": kind, "update_rms": step if vector is not None else 0.0, "no_op": bool(no_op), "z": z, **extra}

    add("sft", "anchor", None, 0.0)
    add("es_low", "gradient", g_low, eta, gradient="g_low", sign=1)
    add("es_high", "gradient", g_high, eta, gradient="g_high", sign=1)
    add("negative", "gradient", -g_high, eta, gradient="g_high", sign=-1)
    for i, vector in enumerate(ambient):
        add(f"ambient_{i + 1}", "ambient_random", np.asarray(vector, dtype=np.float64), eta, index=i + 1)
    for i, c in enumerate(coefficients):
        c = np.asarray(c, dtype=np.float64)
        if c.shape != (eps.shape[0],):
            raise ValueError("an in-span control has one coefficient per direction")
        add(f"in_span_{i + 1}", "in_span_random", c @ eps, eta, index=i + 1)
    add("es_high_small", "gradient", g_high, small, gradient="g_high", sign=1)
    add("es_high_large", "gradient", g_high, large, gradient="g_high", sign=1)
    return {"policies": out, "g_low": g_low, "g_high": g_high}


# ---------------------------------------------------------------- evaluation panels


def uniform_draw(members: Sequence[tuple], n: int, seed: int) -> list[tuple]:
    """``n`` of ``members`` uniformly without replacement, in the order drawn. The members are sorted first: the draw depends on the set and the seed only."""
    members = sorted(tuple(int(v) for v in s) for s in members)
    if len(set(members)) != len(members):
        raise ValueError("the members are distinct sequences")
    if n > len(members):
        raise ValueError(f"{n} cannot be drawn from {len(members)}")
    rng = np.random.default_rng(seed)
    return [members[int(i)] for i in rng.choice(len(members), size=n, replace=False)]


def tier_allocation(available: Sequence[int], request: int) -> list[int]:
    """Slots per fitness tier (tiers in ascending order of fitness), ``request`` each where the tier can fill it.

    A tier with fewer members takes all of them. Each slot it leaves open goes
    to the other tiers one at a time, in descending order of fitness, to the
    next tier that still has a member left, and round again until the panel is
    full or every tier is exhausted.
    """
    allocation = [min(int(a), request) for a in available]
    missing = request * len(available) - sum(allocation)
    order = list(range(len(available)))[::-1]
    while missing > 0:
        progressed = False
        for i in order:
            if missing and allocation[i] < available[i]:
                allocation[i] += 1
                missing -= 1
                progressed = True
        if not progressed:
            break
    return allocation


def tiered_panel(feasible: Mapping[tuple, float], tiers: Sequence[float], per_tier: int, exclude, seed_of) -> tuple[list[tuple], dict[str, Any]]:
    """A panel with equal slots for the given fitness tiers, drawn uniformly within a tier (``seed_of(tier index)``), without the excluded sequences."""
    exclude = {tuple(s) for s in exclude}
    members = [sorted(s for s, f in feasible.items() if f == tier and s not in exclude) for tier in tiers]
    allocation = tier_allocation([len(m) for m in members], per_tier)
    chosen: list[tuple] = []
    for i, (group, slots) in enumerate(zip(members, allocation)):
        chosen += uniform_draw(group, slots, seed_of(i))
    info = {"tiers": [float(t) for t in tiers], "requested": [per_tier] * len(tiers), "eligible": [len(m) for m in members], "realized": allocation,
            "shortage": [max(0, per_tier - len(m)) for m in members], "requested_total": per_tier * len(tiers), "realized_total": len(chosen),
            "rule": "a tier short of its request takes all its members; each open slot goes to the other tiers one at a time in descending order of fitness, "
                    "and round again; uniform without replacement within a tier"}
    return chosen, info


# ---------------------------------------------------------------- paired statistics


def bootstrap_mean_interval(values, draws: int, seed: int, strata=None, level: float = 0.95) -> "list[float] | None":
    """A percentile interval of the mean under resampling of the units (prompts or directions) with replacement; within strata when they are given."""
    v = np.asarray(values, dtype=np.float64)
    if len(v) < 2:
        return None
    rng = np.random.default_rng(seed)
    if strata is None:
        means = v[rng.integers(0, len(v), size=(draws, len(v)))].mean(axis=1)
    else:
        strata = np.asarray(strata)
        total = np.zeros(draws)
        for value in sorted(set(strata.tolist())):
            members = v[strata == value]
            total += members[rng.integers(0, len(members), size=(draws, len(members)))].sum(axis=1)
        means = total / len(v)
    low, high = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return [float(low), float(high)]


def paired_summary(a, b, *, draws: int, seed: int, strata=None) -> dict[str, Any]:
    """``a - b`` for two policies' per-prompt rewards under matched decoding replicates: arrays (units, replicates).

    The unit (a prompt, or a direction) is what is resampled: its replicates
    stay together, and no candidate is treated as an independent observation.
    """
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("two arrays of the shape (units, replicates)")
    d = a - b
    per_unit = d.mean(axis=1)
    mean_a, mean_b, mean_d = float(a.mean()), float(b.mean()), float(d.mean())
    n = len(per_unit)
    out = {"units": n, "replicates": a.shape[1], "mean_a": mean_a, "mean_b": mean_b, "mean_difference": mean_d,
           "relative_difference": mean_d / mean_b if mean_b != 0 else None, "median_difference": float(np.median(per_unit)),
           "units_better": int((per_unit > 0).sum()), "units_worse": int((per_unit < 0).sum()), "units_unchanged": int((per_unit == 0).sum()),
           "by_replicate": [float(x) for x in d.mean(axis=0)], "replicates_with_a_positive_difference": int((d.mean(axis=0) > 0).sum()),
           "interval95": bootstrap_mean_interval(per_unit, draws, seed), "interval95_stratified": bootstrap_mean_interval(per_unit, draws, seed, strata) if strata is not None else None}
    if n > 1:
        leave = (per_unit.sum() - per_unit) / (n - 1)
        top = int(np.argmax(np.abs(per_unit)))
        out["leave_one_out"] = {"most_influential_unit": top, "its_difference": float(per_unit[top]), "mean_without_it": float(leave[top]), "min": float(leave.min()),
                                "max": float(leave.max()), "sign_changes_without_one_unit": bool(mean_d != 0 and (np.sign(leave) != np.sign(mean_d)).any())}
    return out
