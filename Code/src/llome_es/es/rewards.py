"""Reward formulations for one generated candidate. Pure Python.

A candidate is described by the fitness of its prompt (always feasible) and its
own fitness, which is ``None`` when the output did not parse or is infeasible.
A model's reward on a set of candidates is the mean over all of them, invalid
ones included.

Raw oracle scores are never altered; these are transformations for the search.
"""

from __future__ import annotations

from typing import Callable

Reward = Callable[[float, "float | None"], float]


def raw_fitness(prompt_fitness: float, fitness: float | None) -> float:
    """The output's fitness; 0 when it is unparseable or infeasible (the paper's Eq. 9 convention)."""
    return fitness if fitness is not None else 0.0


def positive_improvement(prompt_fitness: float, fitness: float | None) -> float:
    """``max(0, output - input)``; 0 when unparseable or infeasible."""
    return max(0.0, fitness - prompt_fitness) if fitness is not None else 0.0


def feasibility_aware(penalty: float) -> Reward:
    """The output's fitness, or ``-penalty`` when it is unparseable or infeasible."""
    if not penalty > 0:
        raise ValueError("penalty must be positive")

    def reward(prompt_fitness: float, fitness: float | None) -> float:
        return fitness if fitness is not None else -penalty

    return reward


def feasible_indicator(prompt_fitness: float, fitness: float | None) -> float:
    """1 for a feasible output, else 0: the mean is the feasible rate."""
    return 1.0 if fitness is not None else 0.0


# With the same prompts for every model, ``output - input`` (invalid as fitness 0)
# differs from ``raw_fitness`` by a constant, so it is not listed separately.
FORMULATIONS: dict[str, Reward] = {
    "raw_fitness": raw_fitness,
    "positive_improvement": positive_improvement,
    "feasibility_aware_penalty_1": feasibility_aware(1.0),
    "feasibility_aware_penalty_0.05": feasibility_aware(0.05),
    "feasible_rate": feasible_indicator,
}


def per_prompt_rewards(fitness, prompt_fitness, k: int) -> dict:
    """Per-prompt values of each reward for one evaluation: NumPy arrays of shape (prompts,).

    ``fitness`` lists the candidates prompt by prompt, ``k`` per prompt, with
    ``None`` for an unparseable or infeasible output.

    ``mean_positive_improvement``: mean over the prompt's candidates of
    ``max(0, output - input)``, invalid as 0. ``best_of_k``: the largest of
    those, ``R_K(x)``. ``raw_fitness``: mean fitness, invalid as 0.
    ``feasible_rate``: share of feasible candidates.
    """
    import numpy as np

    prompt_fitness = np.asarray(prompt_fitness, dtype=float)
    feasible = np.array([f is not None for f in fitness]).reshape(-1, k)
    values = np.array([f if f is not None else 0.0 for f in fitness], dtype=float).reshape(-1, k)
    if len(values) != len(prompt_fitness):
        raise ValueError("fitness does not hold k candidates per prompt")
    gain = np.where(feasible, np.maximum(0.0, values - prompt_fitness[:, None]), 0.0)
    return {
        "mean_positive_improvement": gain.mean(axis=1),
        "best_of_k": gain.max(axis=1),
        "raw_fitness": values.mean(axis=1),
        "feasible_rate": feasible.mean(axis=1),
        "improving_candidates": (gain > 0).mean(axis=1),
    }
