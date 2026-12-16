"""The genetic algorithm LLOME uses to produce its initial labelled sequences.

This is a thin port of two pieces of the authors' code:

* ``holo.optim.DiscreteEvolution.step`` (pytorch-holo 0.0.1): selection,
  recombination and mutation, here in :func:`surviving_mask` and
  :func:`next_generation`;
* the loop in LLOME's ``synthetic_dataset_generator.train_optimizer``, here in
  :func:`run_ga`.

The operations, their order and the order of random draws are the original's,
so that from the same seed and starting sequence the populations are identical
to the original optimizer's (``tests/test_genetic_reference.py``). What differs:

* **Fitness is maximized.** The original minimizes a negated score. Here higher
  fitness is better, infeasible is ``-inf``, the best particle is the argmax and
  the survivors are the highest-fitness particles.
* **The oracle is ours.** Scores come from a ``TrackedOracle`` on the committed
  benchmark instance; no instance is generated.
* **Randomness is local.** Draws come from a ``torch.Generator`` seeded with
  ``ga_seed`` instead of torch's global generator, which is left untouched.
* **Each population is scored once.** The original scores every population
  twice (once to select from it, once to record it). The numbers are the same.

Needs torch but not pytorch-holo, Hydra or SLURM. See docs/METHOD_NOTES.md.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

# Particles are float32 tensors, as in LLOME (its config sets dtype: float32).
# Keeping the dtype keeps the random draws identical to the original's.
_DTYPE = "float32"


@dataclass(frozen=True)
class GAConfig:
    """Hyperparameters. Defaults are the paper's and LLOME's f2 settings."""

    num_particles: int = 1000        # n
    num_generations: int = 10        # LLOME's num_opt_steps
    mutation_prob: float = 0.005     # p_m, per position
    recombine_prob: float = 0.0882   # p_r, per position
    survival_quantile: float = 0.1   # alpha: fraction of particles kept
    ga_seed: int = 50494             # seeds selection, recombination and mutation draws
    init_seed: int = 50494           # seeds the draw of the starting sequence

    def __post_init__(self) -> None:
        # Same constraints as DiscreteEvolution.__init__.
        if not 0.0 < self.mutation_prob < 1.0:
            raise ValueError("mutation_prob must be in (0, 1)")
        if not 0.0 <= self.recombine_prob < 1.0:
            raise ValueError("recombine_prob must be in [0, 1)")
        if self.num_particles < 1:
            raise ValueError("num_particles must be positive")
        if not 0.0 < self.survival_quantile < 1.0:
            raise ValueError("survival_quantile must be in (0, 1)")
        if self.survival_quantile * self.num_particles < 2:
            raise ValueError("survival_quantile must keep at least two particles")
        if self.num_generations < 1:
            raise ValueError("num_generations must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Generation:
    """One population after selection, recombination and mutation, with its scores."""

    index: int             # 1 for the first population produced
    sequences: np.ndarray  # int64 (n, L)
    raw: np.ndarray        # float64 (n,): fitness, -inf if infeasible
    feasible: np.ndarray   # bool (n,)
    cache_hit: np.ndarray  # bool (n,): the oracle had already scored this sequence


@dataclass(frozen=True)
class GAResult:
    config: GAConfig
    initial_sequence: np.ndarray
    initial_fitness: float
    generations: list[Generation] = field(default_factory=list)
    stopped_early: bool = False  # the optimum was found before num_generations

    @property
    def population_evaluations(self) -> int:
        """Particles scored across all generations: generations run x num_particles.

        This is the paper's nominal count (10 x 1,000 = 10,000). It counts
        repeated sequences every time; the number of distinct sequences is the
        tracker's ``oracle_calls_unique``.
        """
        return sum(len(g.sequences) for g in self.generations)

    @property
    def best_ever_fitness(self) -> float:
        """Highest fitness scored at any point: the starting sequence or any particle of any generation.

        Not the same as the best of the last generation. Every particle is
        mutated each generation, the best ones included, so a best particle can
        be lost.
        """
        return max([self.initial_fitness] + [float(g.raw.max()) for g in self.generations])


def sample_initial_sequence(oracle: Any, seed: int) -> np.ndarray:
    """Int64 (L,): one feasible sequence drawn from the instance's transition matrix.

    The draw is the original ``Ehrlich.initial_solution()``: the first state from
    the stationary distribution, then one row of the transition matrix per step.
    The original always seeds it with the instance seed; here the seed is an
    explicit argument. With ``seed == oracle.config.random_seed`` the result is
    the original's initial solution. Nothing about the instance is regenerated.
    """
    import torch

    from llome_es.oracle.ehrlich import _sample_chain, _stationary_dist

    generator = torch.Generator().manual_seed(seed)
    P = torch.from_numpy(np.asarray(oracle.transition_matrix))
    return _sample_chain(_stationary_dist(P), P, oracle.config.dim, 1, generator)[0].numpy()


def surviving_mask(fitness, survival_quantile: float):
    """Bool tensor (n,): the particles that survive selection. Higher fitness survives.

    A particle survives if its fitness is at least the ``1 - survival_quantile``
    quantile of the population, so roughly the top ``survival_quantile`` fraction
    is kept, plus ties. If that quantile is ``-inf`` or undefined, which happens
    when fewer than about that fraction of particles are feasible, every particle
    survives and the generation is mutation only.

    The threshold is computed as ``-quantile(-fitness, survival_quantile)`` so
    that its arithmetic is exactly the original's, which works on the negated
    score and keeps ``loss <= quantile(loss, survival_quantile)``.
    """
    import torch

    fitness = torch.as_tensor(fitness)
    threshold = -torch.quantile(-fitness, survival_quantile)
    if threshold > -float("inf"):
        return fitness >= threshold
    return torch.ones_like(fitness, dtype=torch.bool)


def next_generation(particles, fitness, config: GAConfig, num_states: int, generator):
    """Select, recombine and mutate. Returns the new population; ``particles`` is not modified.

    Args:
        particles: float32 tensor (n, L) of states.
        fitness: (n,) fitness of each particle, ``-inf`` if infeasible.
        config: hyperparameters.
        num_states: alphabet size; mutations draw uniformly from ``0..num_states-1``.
        generator: ``torch.Generator`` supplying every random draw.

    1. Selection: see :func:`surviving_mask`.
    2. Recombination: each non-survivor is replaced, in place, by a child of two
       survivors drawn with replacement. Each position comes from the first
       parent with probability ``recombine_prob``, otherwise from the second.
    3. Mutation: every particle, survivors included, has each position replaced
       with probability ``mutation_prob`` by a uniformly random state (which may
       equal the old one).
    """
    import torch

    n = particles.shape[0]
    surviving = surviving_mask(torch.as_tensor(fitness, dtype=particles.dtype), config.survival_quantile)
    survivors = particles[surviving]
    num_surviving = survivors.shape[0]
    num_missing = n - num_surviving

    parent_1 = torch.randint(0, num_surviving, (num_missing,), generator=generator)
    parent_2 = torch.randint(0, num_surviving, (num_missing,), generator=generator)
    from_first = (
        torch.rand((num_missing, particles.shape[1]), generator=generator, dtype=particles.dtype)
        < config.recombine_prob
    )
    children = torch.where(from_first, survivors[parent_1], survivors[parent_2])
    population = particles.clone()
    population[~surviving] = children

    mutate = torch.rand(population.shape, generator=generator, dtype=population.dtype) < config.mutation_prob
    replacements = torch.randint(num_states, population.shape, generator=generator, dtype=population.dtype)
    return torch.where(mutate, replacements, population)


def run_ga(tracked: Any, config: GAConfig = GAConfig(), initial_sequence: Any = None) -> GAResult:
    """Run the genetic algorithm, scoring through ``tracked`` (a ``TrackedOracle``).

    The run starts from ``num_particles`` copies of one sequence, as the
    original does: ``initial_sequence`` if given, otherwise
    :func:`sample_initial_sequence` with ``config.init_seed``. Each generation
    builds the next population from the current one and its fitness, then scores
    it. Exactly ``config.num_generations`` generations are run, whatever the
    number of distinct sequences that produces, unless the optimum (fitness 1)
    was already present in a population that has been selected from, which is
    the original's stopping rule.

    Oracle submissions: the starting sequence once, then every particle of every
    generation. Ledger context is ``{"phase": "ga", "generation": g}``, with
    generation 0 for the starting sequence.
    """
    import torch

    oracle = tracked.oracle
    if initial_sequence is None:
        initial_sequence = sample_initial_sequence(oracle, config.init_seed)
    initial = oracle.as_batch(initial_sequence)
    if initial.shape[0] != 1:
        raise ValueError("initial_sequence must be a single sequence")
    num_states = oracle.config.num_states
    generator = torch.Generator().manual_seed(config.ga_seed)

    initial_fitness = float(tracked.score(initial, context={"phase": "ga", "generation": 0}).raw[0])
    particles = torch.from_numpy(initial[0]).to(getattr(torch, _DTYPE)).repeat(config.num_particles, 1)
    fitness = np.full(config.num_particles, initial_fitness)
    best_selected_from = initial_fitness  # best fitness among populations already used for selection

    generations: list[Generation] = []
    stopped_early = False
    for index in range(1, config.num_generations + 1):
        particles = next_generation(particles, fitness, config, num_states, generator)
        sequences = particles.to(torch.int64).numpy()
        result = tracked.score(sequences, context={"phase": "ga", "generation": index})
        generations.append(
            Generation(index=index, sequences=sequences, raw=result.raw, feasible=result.feasible, cache_hit=result.cache_hit)
        )
        if best_selected_from == 1.0:
            stopped_early = index < config.num_generations
            break
        fitness = result.raw
        best_selected_from = max(best_selected_from, float(fitness.max()))

    return GAResult(
        config=config,
        initial_sequence=initial[0].copy(),
        initial_fitness=initial_fitness,
        generations=generations,
        stopped_early=stopped_early,
    )
