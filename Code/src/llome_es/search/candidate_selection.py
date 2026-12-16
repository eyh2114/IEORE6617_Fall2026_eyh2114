"""Choose which generated sequences to send to the oracle: deduplicate, then sample uniformly. No oracle here.

The pool is the set of distinct parseable sequences of a refinement run. Each
keeps one likelihood, the largest length-normalized ``log pi(y | parent)`` seen
for it (a sequence can be generated from several parents), how often it
occurred and where it came from. Up to ``n`` of them are drawn uniformly without
replacement with a logged seed. Sequences that happen to be labelled already
are not removed: selecting one costs no new evaluation, and the selection is
not topped up to reach ``n`` new evaluations.

``likelihood_quantile`` is the authors' optional filter
(``filter_by_likelihood_lower_threshold``, 0.6 in their f2 configuration): keep
only sequences whose likelihood is at or above that quantile of the pool, when
the pool is larger than ``n``. It is off by default.

Two ways of drawing the uniform sample (``method``):

``"uniform"`` (the default, the B3 design)
    A seeded draw without replacement from the pool in lexicographic order.
``"priority"``
    Every sequence has a pseudo-random priority that is a function of the
    sequence and the seed alone (``selection_priority``); the ``n`` eligible
    sequences of smallest priority are selected. For one pool this is a
    uniform sample without replacement, as above. Across pools it is *nested*:
    a sequence selected from a pool is selected from every subset of the pool
    that contains it, and two pools agree on the sequences they share as far as
    their sizes allow. That is what comparing generation budgets or
    continuation rules on one ledger needs.

Nothing here knows fitness or feasibility, and this module does not import the
oracle.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

SELECTION_METHODS = ("uniform", "priority")


def selection_priority(sequence: Sequence[int], seed: int) -> int:
    """A seeded pseudo-random rank of a sequence: the first 8 bytes of SHA-256 of ``"<seed>:<json list>"``. Smaller is selected first."""
    return int.from_bytes(hashlib.sha256(f"{int(seed)}:{json.dumps([int(v) for v in sequence])}".encode()).digest()[:8], "big")


@dataclass
class Selection:
    selected: list[tuple[int, ...]]  # the sequences to score, in the order drawn
    pool: list[dict[str, Any]]  # every distinct parseable sequence, in lexicographic order
    info: dict[str, Any]


def distinct_pool(occurrences: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The distinct parseable sequences of ``refinement`` occurrence records, in lexicographic order.

    Each entry: ``sequence``; ``normalized_logp``, the largest observed;
    ``occurrences``; ``first_occurrence``, the index of the first record that
    produced it; ``seed_indices`` and ``modes``, every starting seed and
    decoding mode it was reached from; ``min_depth``.
    """
    pool: dict[tuple[int, ...], dict[str, Any]] = {}
    for index, o in enumerate(occurrences):
        if not o["parsed"]:
            continue
        key = tuple(int(v) for v in o["sequence"])
        if o["normalized_logp"] is None:
            raise ValueError("a parseable occurrence has no likelihood")
        entry = pool.get(key)
        if entry is None:
            pool[key] = {"sequence": list(key), "normalized_logp": float(o["normalized_logp"]), "occurrences": 1, "first_occurrence": index,
                         "seed_indices": {o["seed_index"]}, "modes": {o["mode"]}, "min_depth": o["depth"]}
        else:
            entry["normalized_logp"] = max(entry["normalized_logp"], float(o["normalized_logp"]))
            entry["occurrences"] += 1
            entry["seed_indices"].add(o["seed_index"])
            entry["modes"].add(o["mode"])
            entry["min_depth"] = min(entry["min_depth"], o["depth"])
    out = [pool[k] for k in sorted(pool)]
    for entry in out:
        entry["seed_indices"], entry["modes"] = sorted(entry["seed_indices"]), sorted(entry["modes"])
    return out


def select_candidates(occurrences: Sequence[Mapping[str, Any]], n: int, seed: int, *, likelihood_quantile: "float | None" = None,
                      method: str = "uniform") -> Selection:
    """At most ``n`` distinct sequences, drawn uniformly without replacement from the pool. See the module docstring.

    The draw depends only on the set of sequences, their likelihoods (if the
    filter is on) and the seed, not on the order of the occurrences. With
    ``method="priority"`` the selected sequences are in order of priority.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    if likelihood_quantile is not None and not 0.0 <= likelihood_quantile < 1.0:
        raise ValueError("likelihood_quantile must be in [0, 1) or None")
    if method not in SELECTION_METHODS:
        raise ValueError(f"method must be one of {SELECTION_METHODS}, got {method!r}")
    pool = distinct_pool(occurrences)
    eligible = list(range(len(pool)))
    threshold = None
    if likelihood_quantile is not None and len(pool) > n:
        values = np.array([e["normalized_logp"] for e in pool])
        threshold = float(np.quantile(values, likelihood_quantile))
        eligible = [i for i in eligible if values[i] >= threshold]
    if method == "priority":
        chosen = sorted(eligible, key=lambda i: (selection_priority(pool[i]["sequence"], seed), pool[i]["sequence"]))[:n]
    else:
        rng = np.random.default_rng(seed)
        if len(eligible) > n:
            chosen = [eligible[i] for i in rng.choice(len(eligible), size=n, replace=False)]
        else:
            chosen = [eligible[i] for i in rng.permutation(len(eligible))]
    picked = set(chosen)
    for i, entry in enumerate(pool):
        entry["selected"] = i in picked
    info = {
        "seed": int(seed), "method": method, "requested": n, "parsed_occurrences": sum(e["occurrences"] for e in pool), "distinct_pool": len(pool),
        "likelihood_quantile": likelihood_quantile, "likelihood_threshold": threshold, "eligible": len(eligible),
        "selected": len(chosen), "all_eligible_selected": len(eligible) <= n,
    }
    return Selection(selected=[tuple(pool[i]["sequence"]) for i in chosen], pool=pool, info=info)
