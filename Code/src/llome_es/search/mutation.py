"""Uniform substitutions of a seed at a fixed Hamming distance. A generic, black-box proposal: no oracle, no model.

A proposal at distance ``k``:

1. one of the seeds, uniformly;
2. ``k`` distinct positions of it, uniformly without replacement;
3. at each, a state drawn uniformly from the other states.

The result differs from its parent at exactly ``k`` positions. Nothing else
enters: not the fitness or feasibility of anything, not the structure of the
objective, not which states or positions were useful anywhere. A proposal is
never rejected or redrawn for being infeasible or unfit; that is only known
after it is scored, and this module scores nothing.

The draws are those of the offline uniform-mutation comparison of the
bottleneck investigation (docs/BOTTLENECK.md, part B), random number for
random number (a test compares the two).
"""

from __future__ import annotations

import numpy as np

#: Version of ``mutate``; recorded by the runs that use it. Raise it with any change that alters a proposal.
MUTATION_VERSION = 1


def mutate(seeds: np.ndarray, distance: int, states: int, rng: np.random.Generator) -> tuple[int, np.ndarray]:
    """One proposal from ``seeds`` (an integer array, one row per seed). Returns the parent's row index and the new sequence."""
    if seeds.ndim != 2 or len(seeds) == 0:
        raise ValueError("seeds must be a non-empty two-dimensional array")
    if not 1 <= distance <= seeds.shape[1] or states < 2:
        raise ValueError("the distance must be between 1 and the sequence length, and there must be at least two states")
    parent = int(rng.integers(len(seeds)))
    x = seeds[parent].copy()
    for p in rng.choice(x.shape[0], size=distance, replace=False):
        x[p] = (x[p] + 1 + rng.integers(states - 1)) % states  # one of the other states, uniformly
    return parent, x
