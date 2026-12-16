"""Readings of one antithetic gradient estimate: where its reward differences come from (NumPy only).

Used by the iterative loop of M4D-V5 for the gradient diagnostics of a round.
The definitions are those of the sampling study M4D-V4B, kept identical so
that a round of the pilot can be read beside that study (a test compares the
two implementations):

``prompt_concentration``  A prompt's amount is the sum over the directions of
    the absolute value of its reward difference (plus minus minus, averaged
    over the decoding replicates first). A prompt is *informative* when its
    amount is not zero. The *effective number of prompts* is the participation
    ratio ``(sum_j a_j)^2 / sum_j a_j^2``: the number of prompts when all carry
    the same amount, 1 when one prompt carries everything, undefined (``None``)
    when no prompt carries a difference.

``pair_classes``  Why the two outputs of an antithetic pair for one prompt
    have, or have not, a reward difference: five mutually exclusive classes
    (``PAIR_CLASSES``).

``halves``  Disjoint halves of the directions, for the split-half cosine of an
    estimate.

Nothing here is an input of an update, of a draw or of a selection.
"""

from __future__ import annotations

from typing import Any

import numpy as np

#: Why a pair of outputs for one prompt has, or has not, a reward difference. Mutually exclusive and exhaustive.
PAIR_CLASSES = ("identical_output", "different_outputs_equal_positive_reward", "different_outputs_equal_fitness_zero_reward", "different_outputs_both_zero_reward_otherwise",
                "nonzero_difference")
DIAGNOSTICS_VERSION = 1


def prompt_concentration(pp) -> dict[str, Any]:
    """Informative prompts, their effective number and the shares of the largest one and five. ``pp`` is (directions, prompts): the per-prompt reward differences."""
    amounts = np.abs(np.asarray(pp, dtype=np.float64)).sum(axis=0)
    total = float(amounts.sum())
    if total == 0.0:
        return {"prompts": int(len(amounts)), "informative_prompts": 0, "effective_prompts": None, "top1_share": None, "top5_share": None, "most_influential_prompt": None}
    ordered = np.sort(amounts)[::-1]
    return {"prompts": int(len(amounts)), "informative_prompts": int((amounts != 0).sum()), "effective_prompts": float(total**2 / float((amounts**2).sum())),
            "top1_share": float(ordered[0] / total), "top5_share": float(ordered[:5].sum() / total), "most_influential_prompt": int(np.argmax(amounts))}


def pair_classes(id_a, id_b, fitness_a, fitness_b, reward_a, reward_b) -> dict[str, Any]:
    """Counts of ``PAIR_CLASSES`` over pairs of outputs, and their total.

    ``id`` is an output's sequence identity (``None`` if it did not parse),
    ``fitness`` its raw fitness (``None`` or ``nan`` if unparsed or
    infeasible), ``reward`` its positive improvement over the prompt. Two
    outputs that did not parse count as different outputs.
    """
    ids_a, ids_b = np.asarray(id_a, dtype=object).ravel(), np.asarray(id_b, dtype=object).ravel()
    fa, fb = (np.array([np.nan if v is None else float(v) for v in np.asarray(x, dtype=object).ravel()]) for x in (fitness_a, fitness_b))
    ra, rb = np.asarray(reward_a, dtype=np.float64).ravel(), np.asarray(reward_b, dtype=np.float64).ravel()
    if not len(ids_a) == len(ids_b) == len(fa) == len(fb) == len(ra) == len(rb):
        raise ValueError("one entry per pair in every argument")
    same = np.array([a is not None and a == b for a, b in zip(ids_a, ids_b)], dtype=bool)
    equal_reward = ra == rb
    if (same & ~equal_reward).any():
        raise ValueError("two identical outputs for one prompt cannot have different rewards")
    equal_fitness = ~np.isnan(fa) & ~np.isnan(fb) & (fa == fb)
    counts: dict[str, Any] = {"identical_output": int(same.sum()),
                              "different_outputs_equal_positive_reward": int((~same & equal_reward & (ra > 0)).sum()),
                              "different_outputs_equal_fitness_zero_reward": int((~same & equal_reward & (ra == 0) & equal_fitness).sum()),
                              "different_outputs_both_zero_reward_otherwise": int((~same & equal_reward & (ra == 0) & ~equal_fitness).sum()),
                              "nonzero_difference": int((~equal_reward).sum())}
    counts["pairs"] = len(ids_a)
    if sum(counts[c] for c in PAIR_CLASSES) != counts["pairs"]:
        raise RuntimeError("the classes of a pair are not exhaustive")  # cannot happen
    counts["overlapping"] = {"both_zero_reward": int((equal_reward & (ra == 0)).sum()), "identical_output_with_zero_reward": int((same & (ra == 0)).sum()),
                             "identical_output_with_positive_reward": int((same & (ra > 0)).sum()), "different_outputs_equal_fitness": int((~same & equal_fitness).sum())}
    return counts


def halves(m: int) -> dict[str, tuple[list[int], list[int]]]:
    """Disjoint halves of ``m`` directions: the first and the second half of the stored order, and alternating directions."""
    return {"first_second": (list(range(m // 2)), list(range(m // 2, 2 * (m // 2)))), "even_odd": (list(range(0, m, 2)), list(range(1, m, 2)))}


def direction_summary(differences) -> dict[str, Any]:
    """The directional reward differences of one estimate: how many are nonzero, their signs and their spread."""
    d = np.asarray(differences, dtype=np.float64)
    m = len(d)
    return {"directions": m, "nonzero": int((d != 0).sum()), "nonzero_fraction": float((d != 0).mean()), "positive_fraction": float((d > 0).mean()),
            "negative_fraction": float((d < 0).mean()), "mean_difference": float(d.mean()), "std_difference": float(d.std(ddof=1)) if m > 1 else None,
            "rms_difference": float(np.sqrt(np.mean(d**2))), "quantiles_min_q1_median_q3_max": [float(q) for q in np.quantile(d, [0.0, 0.25, 0.5, 0.75, 1.0])]}
