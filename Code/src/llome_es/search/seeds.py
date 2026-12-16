"""Seed sequences for refinement, chosen from labels that already exist; nothing is scored here.

Three policies (``SEED_POLICIES``), chosen by a run's configuration:

``"latest_fitness"`` (the original; ``select_seeds``)
    The fittest of the latest scored pool, topped up from the cumulative
    archive only if the pool has too few feasible sequences. Equal fitness is
    ordered by a seeded permutation.
``"cumulative_fitness"`` (``select_seeds_cumulative``)
    The fittest of the whole cumulative archive, with the same seeded
    permutation among equals. A control for the third policy: the eligible
    population of the third with the tie-breaking of the first.
``"cumulative_diverse"`` (``select_seeds_diverse``)
    Fitness first, Hamming diversity among equals, over the whole cumulative
    archive: fitness tiers are taken in descending order; a tier that fits in
    the remaining allowance is kept whole; the first tier that does not is
    thinned by farthest-point selection.

Every policy sees feasible sequences and their scalar fitness, and a seed for
its ties. None sees the oracle, the structure of the objective, a label of a
diagnostic, or which sequences have a known improvement.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from ..es.archive import select_elites
from .candidate_selection import selection_priority

SEED_POLICIES = ("latest_fitness", "cumulative_fitness", "cumulative_diverse")
#: Version of ``select_seeds_diverse``; recorded by the runs that use it. Raise it with any change that alters a selection.
DIVERSE_SELECTOR_VERSION = 1


def _table(feasible: Mapping[Sequence[int], float]) -> dict[tuple[int, ...], float]:
    return {tuple(int(v) for v in s): float(f) for s, f in feasible.items()}


def select_seeds(latest_feasible: Mapping[Sequence[int], float], archive_feasible: Mapping[Sequence[int], float], n: int, seed: int) -> tuple[list[tuple[int, ...]], dict[str, Any]]:
    """``n`` distinct feasible sequences: the fittest of the latest pool; if it has fewer, all of it plus the fittest of the rest of the archive.

    Both arguments map a feasible sequence to its raw fitness. Sequences of
    equal fitness are ordered by a seeded permutation (``es.archive.select_elites``),
    so the choice does not depend on insertion order. Fewer than ``n`` feasible
    sequences in the whole archive is a configuration error.
    """
    latest = {tuple(int(v) for v in s): float(f) for s, f in latest_feasible.items()}
    rest = {tuple(int(v) for v in s): float(f) for s, f in archive_feasible.items() if tuple(int(v) for v in s) not in latest}
    if len(latest) >= n:
        chosen, info = select_elites(latest, n, seed)
        from_archive = 0
    else:
        if len(latest) + len(rest) < n:
            raise ValueError(f"{n} distinct feasible seeds are required but the latest pool has {len(latest)} and the rest of the archive {len(rest)}")
        chosen, info = select_elites(latest, len(latest), seed) if latest else ([], {"seed": seed, "candidates": 0})
        from_archive = n - len(chosen)
        extra, fallback = select_elites(rest, from_archive, seed)
        chosen = chosen + extra
        info = {**info, "fallback": fallback}
    fitness = {**rest, **latest}
    info.update(requested=n, latest_pool_feasible=len(latest), from_latest_pool=n - from_archive, from_cumulative_archive=from_archive,
                fitness=[fitness[s] for s in chosen])
    return chosen, info


def _origin(chosen: Sequence[tuple[int, ...]], latest_feasible: Mapping[Sequence[int], float]) -> dict[str, int]:
    """How many of the chosen seeds are in the latest scored pool. A description: the cumulative policies do not use the pool."""
    latest = {tuple(int(v) for v in s) for s in latest_feasible}
    inside = sum(s in latest for s in chosen)
    return {"latest_pool_feasible": len(latest), "from_latest_pool": inside, "from_cumulative_archive": len(chosen) - inside}


def select_seeds_cumulative(latest_feasible: Mapping[Sequence[int], float], archive_feasible: Mapping[Sequence[int], float], n: int, seed: int) -> tuple[list[tuple[int, ...]], dict[str, Any]]:
    """The ``n`` fittest distinct feasible sequences of the cumulative archive, equal fitness ordered by a seeded permutation.

    ``latest_feasible`` only describes the result (how many seeds the latest pool holds).
    """
    table = _table(archive_feasible)
    if len(table) < n:
        raise ValueError(f"{n} distinct feasible seeds are required but the archive has {len(table)}")
    chosen, info = select_elites(table, n, seed)
    info.update(policy="cumulative_fitness", requested=n, eligible=len(table), fitness=[table[s] for s in chosen], **_origin(chosen, latest_feasible))
    return chosen, info


def farthest_point(members: Sequence[tuple[int, ...]], selected: Sequence[tuple[int, ...]], k: int, seed: int) -> list[tuple[int, ...]]:
    """``k`` of ``members``, one at a time: each the member whose smallest Hamming distance to everything selected so far is largest.

    ``selected`` are sequences chosen before (fitter tiers); they count in the
    distances and are not returned. Distances are integers over the positions
    of the sequences. Equal distances, and the first choice when nothing is
    selected yet, go to the member of smallest seeded priority
    (``candidate_selection.selection_priority``: a function of the sequence and
    the seed, so the result does not depend on the order of ``members``).

    The distance of every member to the selected set is kept and updated when
    a member is added: ``k * len(members) * length`` operations, no pairwise
    matrix.
    """
    if not 0 <= k <= len(members):
        raise ValueError(f"{k} of {len(members)} members cannot be selected")
    if k == 0:
        return []
    x = np.array(members, dtype=np.int16)
    order = sorted(range(len(members)), key=lambda i: (selection_priority(members[i], seed), members[i]))
    rank = np.empty(len(members), dtype=np.int64)
    rank[order] = np.arange(len(members))
    nearest = np.full(len(members), x.shape[1] + 1, dtype=np.int64)  # larger than any distance: nothing selected yet
    for s in selected:
        nearest = np.minimum(nearest, (x != np.array(s, dtype=np.int16)).sum(axis=1))
    taken = np.zeros(len(members), dtype=bool)
    out = []
    for _ in range(k):
        best = np.where(taken, -1, nearest).max()
        ties = np.flatnonzero(~taken & (nearest == best))
        i = int(ties[np.argmin(rank[ties])])
        taken[i] = True
        out.append(members[i])
        nearest = np.minimum(nearest, (x != x[i]).sum(axis=1))
    return out


def select_seeds_diverse(latest_feasible: Mapping[Sequence[int], float], archive_feasible: Mapping[Sequence[int], float], n: int, seed: int) -> tuple[list[tuple[int, ...]], dict[str, Any]]:
    """``n`` distinct feasible sequences of the cumulative archive: fitness first, Hamming diversity among equals.

    The eligible sequences are grouped by fitness and the groups are taken in
    descending order. A group that fits in what is left of the allowance is
    kept whole. The first group that does not fit is thinned by
    ``farthest_point`` against the seeds already chosen, and the selection
    ends there. So no sequence is chosen while a fitter one is left out, and
    when at least ``n`` sequences share the best fitness all ``n`` seeds are
    chosen among them by distance alone.

    ``latest_feasible`` only describes the result. Depends on the set of
    eligible sequences, their fitness and ``seed``; not on any order.
    """
    table = _table(archive_feasible)
    if len(table) < n:
        raise ValueError(f"{n} distinct feasible seeds are required but the archive has {len(table)}")
    tiers: dict[float, list[tuple[int, ...]]] = {}
    for s, f in table.items():
        tiers.setdefault(f, []).append(s)
    chosen: list[tuple[int, ...]] = []
    used = []
    for f in sorted(tiers, reverse=True):
        room = n - len(chosen)
        if room == 0:
            break
        members = sorted(tiers[f])
        if len(members) <= room:
            picked = sorted(members, key=lambda s: (selection_priority(s, seed), s))
            rule = "whole tier"
        else:
            picked = farthest_point(members, chosen, room, seed)
            rule = "farthest point"
        chosen += picked
        used.append({"fitness": f, "members": len(members), "selected": len(picked), "rule": rule})
    info = {"policy": "cumulative_diverse", "version": DIVERSE_SELECTOR_VERSION, "seed": seed, "requested": n, "eligible": len(table), "fitness_tiers": len(tiers),
            "tiers": used, "best_fitness": table[chosen[0]], "cutoff_fitness": table[chosen[-1]], "fitness": [table[s] for s in chosen], **_origin(chosen, latest_feasible)}
    return chosen, info


def choose_seeds(policy: str, latest_feasible: Mapping[Sequence[int], float], archive_feasible: Mapping[Sequence[int], float], n: int, seed: int) -> tuple[list[tuple[int, ...]], dict[str, Any]]:
    """The seeds of a round under ``policy`` (one of ``SEED_POLICIES``)."""
    if policy not in SEED_POLICIES:
        raise ValueError(f"policy must be one of {SEED_POLICIES}, got {policy!r}")
    return {"latest_fitness": select_seeds, "cumulative_fitness": select_seeds_cumulative, "cumulative_diverse": select_seeds_diverse}[policy](latest_feasible, archive_feasible, n, seed)
