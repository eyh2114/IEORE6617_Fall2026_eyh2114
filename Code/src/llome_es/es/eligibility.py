"""Observed improvement potential of training prompts, from an arm's own scored archive (M4D-V3). No oracle, no model.

For a feasible scored sequence ``x`` and a Hamming radius ``r``, its observed
improvement potential is

    h_r(x) = max over feasible scored y with hamming(x, y) <= r and f(y) > f(x) of f(y) - f(x),

and 0 if the archive holds no such ``y``. ``x`` is *improvement-eligible* at
radius ``r`` when ``h_r(x) > 0``: the archive already holds a strictly fitter
feasible sequence within ``r`` substitutions of it.

This is an eligibility criterion read off labels the run already holds. It
says nothing about whether the model can write the fitter neighbour, no mutant
is generated and no sequence is scored to compute it. The *representative*
fitter neighbour recorded with a prompt is diagnostic metadata: it is never
shown to the model, never used as a candidate and never enters a reward.

The neighbourhood search and the improvement relation are those of the SFT and
MargE pair construction (``data.sft_pairs``): exact Hamming distances and a
target that is strictly fitter than its input. What differs from the PropEn
pairing is stated here once: every fitter sequence within the radius counts
(not only those among the 29 nearest other sequences), inputs are feasible
sequences only, and nothing of the pair pipeline that follows is applied (no
cap on infeasible inputs, no train/validation split, no text formatting). The
result is a table of prompts, not of training pairs.

The result depends on the set of labelled sequences only, never on their
order: sequences are put in lexicographic order first.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from ..data.sft_pairs import fitter_neighbours

#: The radii of the panel: eligibility at the first, a fallback at the second.
RADII = (4, 8)
ELIGIBILITY_VERSION = 1

Key = tuple[int, ...]


@dataclass(frozen=True)
class Potential:
    """What the archive knows about improving one feasible sequence. ``by_radius`` maps a radius to the count of fitter neighbours and to ``h_r``."""

    sequence: Key
    fitness: float
    neighbours: dict[int, int]  # radius -> number of strictly fitter feasible sequences within it
    max_improvement: dict[int, float]  # radius -> h_r (0.0 if none)
    nearest_distance: "int | None"  # Hamming distance to the nearest fitter neighbour within the largest radius
    representative: "Key | None"  # the nearest fitter neighbour; among equally near the fittest, then the lexicographically first
    representative_fitness: "float | None"
    neighbour_indices: "tuple[int, ...] | None" = None  # positions in the lexicographic order of the feasible sequences, if asked for
    neighbour_distances: "tuple[int, ...] | None" = None  # their Hamming distances

    def eligible(self, radius: int) -> bool:
        return self.neighbours[radius] > 0

    def to_dict(self) -> dict[str, Any]:
        return {"fitness": self.fitness, **{f"fitter_neighbours_r{r}": n for r, n in self.neighbours.items()},
                **{f"max_improvement_r{r}": h for r, h in self.max_improvement.items()}, "nearest_fitter_distance": self.nearest_distance,
                "representative_fitter_neighbour": list(self.representative) if self.representative is not None else None,
                "representative_fitness": self.representative_fitness}


def feasible_table(labels: Mapping[Sequence[int], "float | None"]) -> tuple[list[Key], np.ndarray]:
    """The feasible sequences of a label table in lexicographic order, and their fitness. Infeasible sequences (``None``) are dropped: they are neither inputs nor targets."""
    table: dict[Key, float] = {}
    for sequence, fitness in labels.items():
        if fitness is None:
            continue
        if isinstance(fitness, bool) or not isinstance(fitness, (int, float)) or not np.isfinite(fitness):
            raise ValueError(f"fitness {fitness!r} is neither finite nor None (infeasible)")
        key = tuple(int(v) for v in sequence)
        if key in table:
            raise ValueError("the labels list a sequence twice")
        table[key] = float(fitness)
    members = sorted(table)
    return members, np.array([table[k] for k in members], dtype=np.float64)


def improvement_potential(labels: Mapping[Sequence[int], "float | None"], radii: Sequence[int] = RADII, *, inputs: "Iterable[Sequence[int]] | None" = None,
                          with_neighbours: bool = False) -> dict[Key, Potential]:
    """The improvement potential of feasible scored sequences against the feasible scored sequences of ``labels``.

    ``labels`` maps every scored sequence the run holds to its raw fitness
    (``None`` if infeasible). ``inputs`` restricts the sequences the potential
    is computed for (default: every feasible one); each must be feasible and in
    ``labels``. ``radii`` are increasing Hamming radii. With
    ``with_neighbours`` every result also lists its fitter neighbours within
    the largest radius as positions in the lexicographic order of the feasible
    sequences (``feasible_table``).
    """
    radii = tuple(int(r) for r in radii)
    if not radii or any(r < 1 for r in radii) or list(radii) != sorted(set(radii)):
        raise ValueError("radii are increasing positive integers")
    members, fitness = feasible_table(labels)
    position = {k: i for i, k in enumerate(members)}
    if inputs is None:
        wanted = list(range(len(members)))
    else:
        keys = [tuple(int(v) for v in s) for s in inputs]
        missing = [k for k in keys if k not in position]
        if missing:
            raise KeyError(f"{len(missing)} inputs are not feasible scored sequences of the labels")
        wanted = [position[k] for k in keys]
    if not members:
        return {}
    X = np.array(members, dtype=np.int64)
    out: dict[Key, Potential] = {}
    for i, (targets, distances) in zip(wanted, fitter_neighbours(X, fitness, radii[-1], inputs=wanted)):
        gain = fitness[targets] - fitness[i]
        neighbours = {r: int((distances <= r).sum()) for r in radii}
        best = {r: float(gain[distances <= r].max()) if neighbours[r] else 0.0 for r in radii}
        representative = None
        if len(targets):  # nearest first, then fittest, then the lexicographically first (targets are in lexicographic order)
            nearest = targets[distances == distances.min()]
            representative = int(nearest[fitness[nearest] == fitness[nearest].max()][0])
        out[members[i]] = Potential(
            sequence=members[i], fitness=float(fitness[i]), neighbours=neighbours, max_improvement=best,
            nearest_distance=int(distances.min()) if len(targets) else None,
            representative=members[representative] if representative is not None else None,
            representative_fitness=float(fitness[representative]) if representative is not None else None,
            neighbour_indices=tuple(int(t) for t in targets) if with_neighbours else None,
            neighbour_distances=tuple(int(d) for d in distances) if with_neighbours else None)
    return out


def brute_force_potential(labels: Mapping[Sequence[int], "float | None"], radii: Sequence[int] = RADII) -> dict[Key, dict[str, Any]]:
    """The same quantities by plain loops over every pair: the reference the fast search is tested against. Small archives only."""
    feasible = {tuple(int(v) for v in s): float(f) for s, f in labels.items() if f is not None}
    out = {}
    for x, fx in feasible.items():
        fitter = [(sum(a != b for a, b in zip(x, y)), fy, y) for y, fy in feasible.items() if fy > fx]
        within = {r: [(d, fy, y) for d, fy, y in fitter if d <= r] for r in radii}
        widest = within[max(radii)]
        nearest = min(widest, key=lambda t: (t[0], -t[1], t[2])) if widest else None
        out[x] = {"neighbours": {r: len(within[r]) for r in radii}, "max_improvement": {r: max((fy - fx for _, fy, _ in within[r]), default=0.0) for r in radii},
                  "nearest_distance": nearest[0] if nearest else None, "representative": nearest[2] if nearest else None}
    return out
