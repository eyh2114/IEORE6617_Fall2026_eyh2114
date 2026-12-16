"""The antithetic ES gradient split by training prompt and by cohort of prompts. NumPy only; no model, no oracle.

With ``m`` directions ``eps_i``, perturbation scale ``sigma`` and ``n`` training
prompts, let ``J+[i, p]`` and ``J-[i, p]`` be the mean reward of prompt ``p``
under the two perturbed models of direction ``i`` (the mean over that prompt's
scheduled attempts) and ``D[i, p] = J+[i, p] - J-[i, p]``. The contribution of
prompt ``p`` is

    g_p = sum_i D[i, p] eps_i / (2 m sigma),

and because every prompt has the same number of attempts the estimate the
update uses is their plain mean, ``g = mean_p g_p``. For cohorts ``c`` of sizes
``n_c`` the cohort gradients ``g_c = mean_{p in c} g_p`` satisfy

    g = sum_c (n_c / n) g_c.

A cohort gradient is never normalized on its own before the update: the *raw*
cohort gradient ``g_c`` and its *size-weighted contribution* ``(n_c / n) g_c``
are both reported, and the share of ``g`` a cohort accounts for is the
projection of its weighted contribution on ``g`` (the shares add up to one).

Everything here is computed from observations that were already generated and
scored. A cosine with a zero vector is ``None``, never a number.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def prompt_gradients(differences, directions, sigma: float) -> np.ndarray:
    """``g_p`` for every prompt: shape (prompts, dimension). ``differences`` is ``D`` (directions, prompts), ``directions`` the ``eps`` (directions, dimension)."""
    d, eps = np.asarray(differences, dtype=np.float64), np.asarray(directions, dtype=np.float64)
    if d.ndim != 2 or eps.ndim != 2 or d.shape[0] != eps.shape[0]:
        raise ValueError("differences are (directions, prompts) and directions (directions, dimension)")
    if not sigma > 0:
        raise ValueError("sigma must be positive")
    return d.T @ eps / (2.0 * d.shape[0] * sigma)


def cosine(a, b) -> "float | None":
    """The cosine of two vectors; ``None`` if either has zero norm."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return None
    return float(a @ b / (na * nb))


def concentration(values) -> dict[str, Any]:
    """How concentrated non-negative per-prompt amounts are: the share of the five largest and the effective number of prompts.

    The effective number is the participation ratio ``(sum v)^2 / sum v^2``:
    ``n`` when every prompt has the same amount, 1 when one prompt has it all.
    Both are ``None`` when the total is zero.
    """
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 1 or (v < 0).any():
        raise ValueError("amounts are a vector of non-negative numbers")
    total = float(v.sum())
    if total == 0.0:
        return {"total": 0.0, "top5_share": None, "effective_prompts": None, "prompts": int(v.size), "prompts_nonzero": 0}
    return {"total": total, "top5_share": float(np.sort(v)[::-1][:5].sum() / total), "effective_prompts": float(total**2 / float((v**2).sum())),
            "prompts": int(v.size), "prompts_nonzero": int((v != 0).sum())}


def gradient_diagnostics(plus, minus, directions, sigma: float, cohorts: Sequence[str], *, reference=None, names: Sequence[str] = ("R", "E", "H")) -> dict[str, Any]:
    """The cohort decomposition of one round's gradient estimate and its concentration. See the module docstring.

    ``plus`` and ``minus`` are the per-prompt mean rewards (directions,
    prompts); ``cohorts`` names the cohort of every prompt. ``reference`` is
    the gradient the update used, compared with the recombined one.
    """
    jp, jm = np.asarray(plus, dtype=np.float64), np.asarray(minus, dtype=np.float64)
    if jp.shape != jm.shape or jp.ndim != 2 or jp.shape[1] != len(cohorts):
        raise ValueError("plus and minus are (directions, prompts), with one cohort name per prompt")
    if set(cohorts) - set(names):
        raise ValueError(f"cohort names are {tuple(names)}")
    eps = np.asarray(directions, dtype=np.float64)
    m, n = jp.shape
    d = jp - jm
    per_prompt = prompt_gradients(d, eps, sigma)
    full = per_prompt.mean(axis=0)
    labels = np.asarray(list(cohorts))
    norm_full = float(np.linalg.norm(full))
    absolute, reward = np.abs(d).sum(axis=0), (jp + jm).sum(axis=0)

    by_cohort: dict[str, Any] = {}
    recombined = np.zeros_like(full)
    for name in names:
        index = np.flatnonzero(labels == name)
        if index.size == 0:
            by_cohort[name] = {"prompts": 0, "weight": 0.0, "gradient": None, "gradient_norm": None, "weighted_contribution_norm": 0.0, "cosine_with_full": None,
                               "share_of_full_gradient": 0.0 if norm_full else None, "rms_directional_difference": None, "directions_with_nonzero_difference": None,
                               "prompts_with_nonzero_difference": None, "prompt_direction_pairs_nonzero": None,
                               "absolute_differences": concentration([]), "reward": concentration([])}
            continue
        g_c, weight = per_prompt[index].mean(axis=0), index.size / n
        recombined += weight * g_c
        d_c = d[:, index].mean(axis=1)  # the cohort's antithetic difference per direction
        by_cohort[name] = {
            "prompts": int(index.size), "weight": weight, "gradient": g_c.tolist(), "gradient_norm": float(np.linalg.norm(g_c)),
            "weighted_contribution_norm": float(weight * np.linalg.norm(g_c)), "cosine_with_full": cosine(g_c, full),
            "share_of_full_gradient": float(weight * (g_c @ full) / norm_full**2) if norm_full else None,
            "rms_directional_difference": float(np.sqrt(np.mean(d_c**2))), "directions_with_nonzero_difference": float((d_c != 0).mean()),
            "prompts_with_nonzero_difference": float((d[:, index] != 0).any(axis=0).mean()), "prompt_direction_pairs_nonzero": float((d[:, index] != 0).mean()),
            "absolute_differences": concentration(absolute[index]), "reward": concentration(reward[index]),
        }
    present = [name for name in names if by_cohort[name]["prompts"]]
    cosines = {f"{a}-{b}": cosine(by_cohort[a]["gradient"], by_cohort[b]["gradient"]) for i, a in enumerate(present) for b in present[i + 1:]}

    # Leaving out the most influential prompt: the one whose contribution g_p is largest.
    norms = np.linalg.norm(per_prompt, axis=1)
    top = int(np.argmax(norms))
    without = np.delete(per_prompt, top, axis=0).mean(axis=0) if n > 1 else np.zeros_like(full)
    order = np.argsort(-norms, kind="stable")[:5]
    out = {
        "directions": m, "prompts": n, "sigma": sigma, "gradient": full.tolist(), "gradient_norm": norm_full,
        "identity": {"statement": "g = sum_c (n_c / n) g_c with the realized cohort sizes", "max_abs_deviation": float(np.abs(full - recombined).max()),
                     "max_abs_deviation_from_the_update_gradient": float(np.abs(full - np.asarray(reference, dtype=np.float64)).max()) if reference is not None else None},
        "cohorts": by_cohort, "cosines_between_cohorts": cosines,
        "rms_directional_difference": float(np.sqrt(np.mean(d.mean(axis=1) ** 2))),
        "absolute_differences": concentration(absolute), "reward": concentration(reward),
        "most_influential_prompts": [{"prompt_index": int(p), "cohort": str(labels[p]), "contribution_norm": float(norms[p]), "cosine_with_full": cosine(per_prompt[p], full)}
                                     for p in order],
        "leave_one_out": {"removed_prompt_index": top, "removed_cohort": str(labels[top]), "gradient_norm_without": float(np.linalg.norm(without)),
                          "cosine_with_full": cosine(without, full), "norm_ratio": float(np.linalg.norm(without) / norm_full) if norm_full else None},
    }
    return out
