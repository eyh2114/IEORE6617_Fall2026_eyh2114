"""Numerics of the ProductSVD single-update screening (Phase 6B to 6D; docs/ES_PRODUCT_SVD.md). NumPy only: no model, no oracle.

Policies. A *policy* is a coordinate vector of one search space, applied once
to the SFT anchor (``z = 0``). Every policy but the unchanged SFT model has the
same size in the effective weights: ``dz = delta v / change(v)`` with
``change`` the analytic relative displacement of the pooled effective update
(``product_svd_common.analytic_change``), so that ``change(dz) = delta``
whatever the direction ``v`` and the search space. The perturbation ``sigma``
that estimated a gradient is not in it.

Held-out metrics. One policy at one temperature is ``R`` evaluations of the
same prompts under ``R`` decoding seeds, ``k`` responses per prompt. A metric
is either the mean over prompts of a per-prompt value (the mean over the
prompt's replicates and responses) or a ratio of two sums over prompts
(conditional on feasibility, per parsed output). Comparisons of two policies
are paired by prompt and resample the prompts, each with all its replicates
and responses: the interval describes the evaluation uncertainty of two fixed
policies on prompts like these, not the uncertainty of a gradient estimate.

Behaviour matching. ``match_scale`` rescales a fixed direction until its
teacher-forced KL reaches a target, within a cap on the scale.

Nothing here is an input of an optimization run.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

#: Metrics that are the mean over prompts of a per-prompt value.
PROMPT_MEAN_METRICS = ("mean_positive_improvement", "best_of_k_improvement", "success_at_k", "feasibility_rate", "parse_rate", "copy_rate", "improving_rate")
#: Metrics that are a ratio of two sums over prompts: name -> (numerator, denominator).
RATIO_METRICS = {"improvement_given_feasible": ("gain_sum", "feasible_count"), "edit_distance_of_parsed": ("hamming_sum", "parsed_count")}
METRICS = (*PROMPT_MEAN_METRICS, *RATIO_METRICS)
PRIMARY = "mean_positive_improvement"
METRIC_NOTES = {
    "mean_positive_improvement": "the reward of the ES runs: max(0, f(output) - f(prompt)) for a parsed feasible output, 0 otherwise; mean over every scheduled response",
    "best_of_k_improvement": "per prompt and decoding replicate the largest improvement of its k responses; mean over replicates and prompts",
    "success_at_k": "share of (prompt, decoding replicate) with at least one improving response among its k",
    "feasibility_rate": "share of the scheduled responses that parse and are feasible",
    "parse_rate": "share of the scheduled responses that parse to a sequence",
    "copy_rate": "share of the scheduled responses that parse to the prompt's own sequence",
    "improving_rate": "share of the scheduled responses with a positive improvement",
    "improvement_given_feasible": "sum of the positive improvements divided by the number of feasible responses (feasible responses that do not improve count with zero)",
    "edit_distance_of_parsed": "mean Hamming distance between a parsed output and its prompt, over the parsed outputs (copies count with zero)",
}


# ---------------------------------------------------------------- policies


def scaled_to(direction, change: Callable[[np.ndarray], float], displacement: float) -> np.ndarray:
    """``direction`` rescaled so that its analytic relative effective-weight displacement is ``displacement``."""
    v = np.asarray(direction, dtype=np.float64).reshape(-1)
    size = float(change(v))
    if not (math.isfinite(size) and size > 0):
        raise ValueError("a direction that changes no weight cannot be scaled to a displacement")
    return displacement * v / size


def permuted_differences(differences, seed: int) -> tuple[np.ndarray, list[int]]:
    """The measured differences attached to the directions in another order: ``d[permutation]`` and the permutation (a function of the seed)."""
    d = np.asarray(differences, dtype=np.float64)
    permutation = np.random.default_rng(seed).permutation(len(d))
    return d[permutation], [int(i) for i in permutation]


# ---------------------------------------------------------------- the held-out panel


def allocation(counts: Sequence[int], size: int) -> list[int]:
    """``size`` slots over strata in proportion to ``counts`` (largest remainders; ties to the earlier stratum); never more than a stratum holds."""
    total = sum(counts)
    if size > total:
        raise ValueError(f"{size} prompts are asked for and {total} are available")
    exact = [size * c / total for c in counts]
    out = [int(math.floor(x)) for x in exact]
    order = sorted(range(len(counts)), key=lambda i: (-(exact[i] - out[i]), i))
    for i in order[: size - sum(out)]:
        out[i] += 1
    if any(a > c for a, c in zip(out, counts)) or sum(out) != size:
        raise ValueError("the proportional allocation does not fit the strata")
    return out


def stratum_of(fitness: float, boundaries: Sequence[float]) -> int:
    """The stratum of a starting fitness: the number of boundaries it reaches (stratum ``s`` is ``boundaries[s-1] <= f < boundaries[s]``)."""
    return int(sum(fitness >= b for b in boundaries))


def stratified_panel(pool: Mapping[tuple, float], boundaries: Sequence[float], size: int, seed_of: Callable[..., int]) -> dict[str, Any]:
    """``size`` prompts of ``pool`` (sequence -> fitness), allocated to the fitness strata in proportion to the pool and drawn uniformly within each.

    The draws of stratum ``s`` use ``seed_of(0, s)`` on its members in sorted
    order; the panel order is a permutation under ``seed_of(1)``, so that an
    evaluation batch mixes the strata. Returns the chosen sequences in panel
    order, the rest of the pool in sorted order, and the counts.
    """
    members = [sorted(s for s, f in pool.items() if stratum_of(f, boundaries) == k) for k in range(len(boundaries) + 1)]
    take = allocation([len(m) for m in members], size)
    chosen: list[tuple] = []
    for k, (group, n) in enumerate(zip(members, take)):
        picks = np.random.default_rng(seed_of(0, k)).choice(len(group), size=n, replace=False) if n else []
        chosen += [group[int(i)] for i in sorted(picks)]
    order = np.random.default_rng(seed_of(1)).permutation(len(chosen))
    panel = [chosen[int(i)] for i in order]
    taken = set(panel)
    return {"panel": panel, "rest": sorted(s for s in pool if s not in taken), "available_by_stratum": [len(m) for m in members], "chosen_by_stratum": take}


# ---------------------------------------------------------------- held-out metrics


def prompt_table(rows: Sequence[Mapping[str, Any]], prompt_fitness: Sequence[float], prompt_sequences: Sequence[Sequence[int]], k: int, archive: "set | None" = None) -> dict[str, Any]:
    """Per-prompt sums of one policy at one temperature, from its stored evaluations (one row per decoding replicate).

    ``rows[r]["parsed"]`` and ``rows[r]["fitness"]`` list the responses prompt
    by prompt, ``k`` each. Returns arrays over prompts (``attempts`` is ``R k``)
    and the sets of distinct improving sequences (all, and outside ``archive``).
    """
    n, R = len(prompt_fitness), len(rows)
    base = np.asarray(prompt_fitness, dtype=np.float64)
    own = [tuple(int(v) for v in s) for s in prompt_sequences]
    gain = np.zeros((n, R, k))
    feasible, parsed, copy = (np.zeros((n, R, k), dtype=bool) for _ in range(3))
    hamming = np.zeros((n, R, k))
    improving: set = set()
    for r, row in enumerate(rows):
        if len(row["parsed"]) != n * k or len(row["fitness"]) != n * k:
            raise ValueError("an evaluation does not hold k responses per prompt")
        for i, (s, f) in enumerate(zip(row["parsed"], row["fitness"])):
            j, x = divmod(i, k)
            if s is None:
                continue
            key = tuple(int(v) for v in s)
            parsed[j, r, x] = True
            copy[j, r, x] = key == own[j]
            hamming[j, r, x] = sum(a != b for a, b in zip(key, own[j]))
            if f is not None:
                feasible[j, r, x] = True
                gain[j, r, x] = max(0.0, float(f) - base[j])
                if gain[j, r, x] > 0:
                    improving.add(key)
    attempts = R * k
    best = gain.max(axis=2)
    return {
        "prompts": n, "replicates": R, "responses": k, "attempts": attempts,
        "mean_positive_improvement": gain.mean(axis=(1, 2)), "best_of_k_improvement": best.mean(axis=1), "success_at_k": (best > 0).mean(axis=1),
        "feasibility_rate": feasible.mean(axis=(1, 2)), "parse_rate": parsed.mean(axis=(1, 2)), "copy_rate": copy.mean(axis=(1, 2)), "improving_rate": (gain > 0).mean(axis=(1, 2)),
        "gain_sum": gain.sum(axis=(1, 2)), "feasible_count": feasible.sum(axis=(1, 2)).astype(np.float64), "hamming_sum": hamming.sum(axis=(1, 2)), "parsed_count": parsed.sum(axis=(1, 2)).astype(np.float64),
        "by_replicate": {PRIMARY: gain.mean(axis=(0, 2)), "best_of_k_improvement": best.mean(axis=0), "success_at_k": (best > 0).mean(axis=0)},
        "distinct_improving": improving, "distinct_novel_improving": {s for s in improving if archive is not None and s not in archive},
    }


def identical_share(rows: Sequence[Mapping[str, Any]], reference_rows: Sequence[Mapping[str, Any]]) -> float:
    """The share of a policy's responses that are the reference's response to the same prompt under the same decoding seed.

    Two responses are the same if they parse to the same sequence, or if neither
    parses and their texts are equal. ``rows`` and ``reference_rows`` are the
    evaluations of the two policies in the same order (decoding replicates).
    """
    same = total = 0
    for row, ref in zip(rows, reference_rows, strict=True):
        if len(row["parsed"]) != len(ref["parsed"]):
            raise ValueError("two evaluations of the same panel hold different numbers of responses")
        for i, (a, b) in enumerate(zip(row["parsed"], ref["parsed"])):
            same += (a == b) if (a is not None or b is not None) else (row["text"][i] == ref["text"][i])
            total += 1
    return same / total


def value(table: Mapping[str, Any], metric: str, index=None) -> "float | None":
    """A metric of one policy on the prompts ``index`` (default: all). ``None`` where a ratio has no denominator."""
    pick = (lambda a: a) if index is None else (lambda a: a[index])
    if metric in RATIO_METRICS:
        numerator, denominator = (float(pick(table[key]).sum()) for key in RATIO_METRICS[metric])
        return numerator / denominator if denominator > 0 else None
    return float(pick(table[metric]).mean())


def bootstrap_index(prompts: int, resamples: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, prompts, size=(resamples, prompts))


def _draws(table: Mapping[str, Any], metric: str, index: np.ndarray) -> np.ndarray:
    if metric in RATIO_METRICS:
        numerator, denominator = (table[key][index].sum(axis=1) for key in RATIO_METRICS[metric])
        out = np.full(len(index), np.nan)
        np.divide(numerator, denominator, out=out, where=denominator > 0)
        return out
    return table[metric][index].mean(axis=1)


def _interval(draws: np.ndarray) -> "list[float] | None":
    draws = draws[np.isfinite(draws)]
    return [float(x) for x in np.quantile(draws, [0.025, 0.975])] if len(draws) else None


def paired(first: "Mapping[str, Any] | Sequence[Mapping[str, Any]]", second: "Mapping[str, Any] | Sequence[Mapping[str, Any]]", metric: str, index: np.ndarray, subset=None) -> dict[str, Any]:
    """A metric of one policy minus that of another on the same prompts, with a 95% interval from resampling the prompts.

    Either side may be a list of policies: its value is then the mean of their
    values (the average of a set of controls). ``index`` is a matrix of
    resampled prompt positions (``bootstrap_index``); with ``subset`` (prompt
    positions) the comparison is on those prompts and ``index`` resamples
    positions within the subset.
    """
    sides = [[side] if isinstance(side, Mapping) else list(side) for side in (first, second)]
    if subset is not None:
        subset = np.asarray(subset)
        keys = set(PROMPT_MEAN_METRICS) | {k for pair in RATIO_METRICS.values() for k in pair}
        sides = [[{key: t[key][subset] for key in keys} for t in side] for side in sides]
    values = [[value(t, metric) for t in side] for side in sides]
    if any(v is None for side in values for v in side):
        return {"difference": None, "interval_95": None, "share_of_resamples_above_zero": None}
    draws = np.mean([_draws(t, metric, index) for t in sides[0]], axis=0) - np.mean([_draws(t, metric, index) for t in sides[1]], axis=0)
    finite = draws[np.isfinite(draws)]
    return {"difference": float(np.mean(values[0]) - np.mean(values[1])), "interval_95": _interval(draws), "share_of_resamples_above_zero": float(np.mean(finite > 0)) if len(finite) else None}


def prompt_changes(first: Mapping[str, Any], second: Mapping[str, Any], metric: str = PRIMARY, tolerance: float = 1e-15) -> dict[str, int]:
    """How many prompts have a larger, a smaller and the same per-prompt value under the first policy than under the second."""
    d = first[metric] - second[metric]
    return {"increase": int((d > tolerance).sum()), "decrease": int((d < -tolerance).sum()), "unchanged": int((np.abs(d) <= tolerance).sum())}


def against_controls(guided: Mapping[str, Any], controls: Sequence[Mapping[str, Any]], reference: Mapping[str, Any], metric: str, index: np.ndarray) -> dict[str, Any]:
    """A reward-guided policy against a set of control policies of the same size: each control's change from the reference, their mean and range, and the guided policy minus their mean."""
    changes = [paired(c, reference, metric, index) for c in controls]
    own = paired(guided, reference, metric, index)
    values = [c["difference"] for c in changes]
    defined = [v for v in values if v is not None]
    return {
        "controls": len(controls), "control_changes": changes,
        "mean_control_change": paired(controls, reference, metric, index) if controls else None,
        "range_of_control_changes": [min(defined), max(defined)] if defined else None,
        "guided_minus_mean_control": paired(guided, controls, metric, index) if controls else None,
        "controls_below_the_guided": sum(v < own["difference"] for v in defined) if own["difference"] is not None else None,
    }


# ---------------------------------------------------------------- behaviour matching


def typical_ratio(typical: Mapping[str, float]) -> dict[str, Any]:
    """The pairs of parameterizations whose typical KL differ by more than their ratio allows are found by the caller; this gives every pair's ratio (larger over smaller)."""
    names = list(typical)
    return {f"{a} / {b}" if typical[a] >= typical[b] else f"{b} / {a}": max(typical[a], typical[b]) / min(typical[a], typical[b]) for x, a in enumerate(names) for b in names[x + 1:]}


def affected_arms(typical: Mapping[str, float], ratio: float) -> list[str]:
    """The parameterizations that are in a pair whose typical KL differ by more than ``ratio`` (in the order given)."""
    names = list(typical)
    hit = {a for a in names for b in names if a != b and max(typical[a], typical[b]) > ratio * min(typical[a], typical[b])}
    return [a for a in names if a in hit]


def match_scale(measure: Callable[[float], float], target: float, start_kl: float, *, max_scale: float, tolerance: float, max_steps: int) -> dict[str, Any]:
    """The scale ``s`` of a fixed direction at which its KL is ``target`` (within a relative ``tolerance``), by the fixed point ``s <- s sqrt(target / KL(s))``.

    ``measure(s)`` gives the KL of the direction at ``s`` times its primary
    size; ``start_kl`` is ``measure(1)``. The KL of a small step grows with the
    square of its size, which is what the iteration uses; it stops when the
    target is met, after ``max_steps`` measurements, or at ``max_scale`` with
    the KL still below the target (``capped``: the direction cannot reach the
    target within the permitted displacement). Nothing but the KL enters.
    """
    if not (target > 0 and start_kl > 0 and max_scale >= 1):
        raise ValueError("the target and the starting KL are positive and the cap is at least the primary size")
    scale, kl = 1.0, float(start_kl)
    history = [[scale, kl]]
    met = lambda x: abs(x / target - 1.0) <= tolerance  # noqa: E731
    while not met(kl) and len(history) <= max_steps:
        proposal = min(scale * math.sqrt(target / kl), max_scale)
        if proposal == scale:  # at the cap and still below the target
            break
        scale = proposal
        kl = float(measure(scale))
        history.append([scale, kl])
    reached = met(kl)
    return {"scale": scale, "kl": kl, "reached": bool(reached), "capped": bool(not reached and scale == max_scale and kl < target), "measurements": len(history) - 1, "history": history}
