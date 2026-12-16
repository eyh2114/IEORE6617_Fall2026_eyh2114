"""Scored sequences of an iterative ES run: initial labels, the cumulative archive, the latest-round pool, prompt selection.

Three things with separate meanings:

``SeededOracle``
    The run's ``TrackedOracle`` with the labels of the initial archive in front
    of it. A submitted sequence that has an initial label is answered from it:
    no new evaluation, counted as a cache hit. Every other sequence goes to the
    tracked oracle, which stays the only thing that evaluates the underlying
    oracle and the only writer of the run's ledger. The initial labels were paid
    for by the run that produced them (the GA); that cost is reported
    separately and never added to this run's new evaluations.

``SequenceArchive`` (cumulative)
    Every distinct sequence scored so far, feasible or not, with the provenance
    of its *first* discovery, which later rediscoveries never overwrite, and
    how often and when it was last generated. Occurrence-level records (one per
    parsed candidate) are kept separately. Entries are never removed.

Latest-round pool
    The distinct scored sequences generated during the latest completed round,
    new or seen before, feasible or not. It replaces the previous pool when a
    round is committed. Before the first round it is the initial archive.

A round's outputs are *staged* as they are scored and *committed* together at
the end of the round, so the training prompts of a round cannot change while it
runs. ``feasible(provisional=True)`` is the committed archive plus what is
staged, which is what elite selection inside a round uses.

Rounds are numbered from 1; round 0 is the initialization.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

INITIAL_SOURCE = "initial_ga"
#: Where a generated sequence can come from, in the order the phases of a round run.
SOURCES = ("mean_before", "es_plus", "es_minus", "mean_after", "elite")
LABELS = ("new", "run_cache", "initial_archive")

Key = "tuple[int, ...]"


def _key(sequence: Iterable[int]) -> tuple[int, ...]:
    return tuple(int(s) for s in sequence)


# ---------------------------------------------------------------- initial labels in front of the tracked oracle


@dataclass(frozen=True)
class SeededScore:
    """As ``oracle.tracked.ScoreResult``, plus which submissions were answered from the initial labels."""

    raw: np.ndarray  # float64: feasible in [0, 1], infeasible -inf
    feasible: np.ndarray  # bool
    reward: np.ndarray  # float64, finite: raw if feasible, else the tracker's infeasible_reward
    cache_hit: np.ndarray  # bool: no new oracle evaluation (an initial label, or scored earlier in this run)
    initial: np.ndarray  # bool: answered from the initial labels


class SeededOracle:
    """A ``TrackedOracle`` preceded by labels that are already known. See the module docstring.

    ``initial`` maps a sequence to its raw fitness, or ``None`` if it is
    infeasible. The labels must belong to the tracked oracle's instance; this
    class cannot check that (it does not evaluate anything), the caller must.
    The tracked oracle never receives a sequence that has an initial label, so
    its ledger holds exactly the sequences this run had to evaluate; resuming
    it under different initial labels must be prevented by putting their
    identity in the tracker's ``config``.

    Counters follow the tracked oracle's definitions. ``oracle_calls_unique`` is
    the number of new evaluations made by this run and is what the budget
    limits; ``oracle_calls_total`` counts every submission, including those
    answered from the initial labels; ``cache_hits`` is their difference.
    ``initial_hits`` counts the submissions answered from the initial labels
    since this object was made (it is not stored in the ledger).
    """

    def __init__(self, tracked, initial: Mapping[Sequence[int], "float | None"]) -> None:
        self.tracked = tracked
        self.oracle = tracked.oracle  # the instance: sequence validation and sizes only
        self._initial: dict[tuple[int, ...], float] = {}
        for sequence, fitness in initial.items():
            if fitness is not None and not (isinstance(fitness, (int, float)) and not isinstance(fitness, bool) and np.isfinite(fitness)):
                raise ValueError(f"initial label {fitness!r} is neither a finite fitness nor None (infeasible)")
            self._initial[_key(sequence)] = -np.inf if fitness is None else float(fitness)
        if self._initial:
            self.oracle.as_batch(np.array(list(self._initial)))  # every labelled sequence is a sequence of this instance
        self.initial_hits = 0

    def __contains__(self, sequence) -> bool:
        return _key(sequence) in self._initial

    @property
    def budget(self):
        return self.tracked.budget

    def counters(self) -> dict[str, int]:
        t = self.tracked.counters()
        return {"oracle_calls_total": t["oracle_calls_total"] + self.initial_hits, "oracle_calls_unique": t["oracle_calls_unique"],
                "cache_hits": t["cache_hits"] + self.initial_hits}

    def score(self, X: Any, context: "dict[str, Any] | None" = None) -> SeededScore:
        """Score a batch. Sequences without an initial label go to the tracked oracle in one call.

        All or nothing, like the tracked oracle: if it raises (malformed batch,
        query cap), nothing is counted here either.
        """
        keys = [tuple(row) for row in self.oracle.as_batch(X).tolist()]
        initial = np.array([k in self._initial for k in keys], dtype=bool)
        rest = [k for k, known in zip(keys, initial) if not known]
        scored = self.tracked.score(np.array(rest, dtype=np.int64).reshape(len(rest), -1) if rest else np.empty((0,), dtype=np.int64), context=context)
        raw = np.empty(len(keys), dtype=np.float64)
        cache_hit = np.ones(len(keys), dtype=bool)
        raw[~initial], cache_hit[~initial] = scored.raw, scored.cache_hit
        raw[initial] = [self._initial[k] for k, known in zip(keys, initial) if known]
        feasible = np.isfinite(raw)
        self.initial_hits += int(initial.sum())
        return SeededScore(raw=raw, feasible=feasible, reward=np.where(feasible, raw, self.tracked.infeasible_reward), cache_hit=cache_hit, initial=initial)


# ---------------------------------------------------------------- the archive


@dataclass
class Entry:
    """One distinct scored sequence. The ``first_*`` fields are set once, when it is first discovered."""

    sequence: tuple[int, ...]
    fitness: "float | None"  # raw oracle fitness; None if infeasible
    feasible: bool
    first_round: int  # 0 for the initial archive
    first_source: str  # INITIAL_SOURCE or one of SOURCES
    first_parent: "tuple[int, ...] | None"  # the prompt it was generated from
    first_direction: "int | None"  # perturbation direction, for an ES candidate
    first_sign: "int | None"  # +1 or -1, for an ES candidate
    last_round_generated: int  # most recent round in which it was generated (0: only in the initial archive)
    occurrences: int  # how many times the model generated it in this run

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["sequence"], d["first_parent"] = list(self.sequence), (list(self.first_parent) if self.first_parent is not None else None)
        return d


class SequenceArchive:
    """The cumulative archive and the latest-round pool. See the module docstring."""

    #: The sources ``stage`` accepts. A subclass with other phases names its own.
    sources: tuple[str, ...] = SOURCES

    def __init__(self, initial_rows: Iterable[Mapping[str, Any]]) -> None:
        """``initial_rows`` hold ``sequence``, ``raw_score`` (``None`` if infeasible) and ``feasible``, as a GA run's ``sequences.jsonl``."""
        self.entries: dict[tuple[int, ...], Entry] = {}
        for row in initial_rows:
            key, fitness = _key(row["sequence"]), row["raw_score"]
            if key in self.entries:
                raise ValueError("the initial archive lists a sequence twice")
            if bool(row["feasible"]) != (fitness is not None):
                raise ValueError("an initial row is feasible without a fitness, or infeasible with one")
            self.entries[key] = Entry(key, None if fitness is None else float(fitness), fitness is not None, 0, INITIAL_SOURCE, None, None, None, 0, 0)
        if not self.entries:
            raise ValueError("the initial archive is empty")
        self.initial_size = len(self.entries)
        self.pool: set[tuple[int, ...]] = set(self.entries)  # the latest-round pool; before round 1, the initial archive
        self.pool_round = 0
        self._staged: list[dict[str, Any]] = []
        self._staged_labels: dict[tuple[int, ...], "float | None"] = {}

    # ---------------------------------------------------------------- reading

    def __len__(self) -> int:
        return len(self.entries)

    def __contains__(self, sequence) -> bool:
        """Whether the sequence is in the committed archive (staged sequences are not)."""
        return _key(sequence) in self.entries

    def initial_labels(self) -> dict[tuple[int, ...], "float | None"]:
        """The labels the run starts with, for ``SeededOracle``."""
        return {k: e.fitness for k, e in self.entries.items() if e.first_round == 0}

    def feasible(self, provisional: bool = False) -> dict[tuple[int, ...], float]:
        """Fitness of every feasible sequence in the committed archive; with ``provisional``, also of the staged ones."""
        out = {k: e.fitness for k, e in self.entries.items() if e.feasible}
        if provisional:
            out.update({k: f for k, f in self._staged_labels.items() if f is not None})
        return out

    def pool_feasible(self) -> dict[tuple[int, ...], float]:
        """Fitness of the feasible sequences of the latest-round pool."""
        return {k: self.entries[k].fitness for k in self.pool if self.entries[k].feasible}

    def best(self) -> Entry:
        """The best feasible sequence known; among equals, the one discovered first. Staged sequences are not considered."""
        feasible = [e for e in self.entries.values() if e.feasible]
        if not feasible:
            raise ValueError("the archive holds no feasible sequence")
        return max(feasible, key=lambda e: e.fitness)  # max keeps the first of equals, and entries are in order of discovery

    def staged(self) -> list[dict[str, Any]]:
        return list(self._staged)

    def rows(self) -> list[dict[str, Any]]:
        return [e.to_dict() for e in self.entries.values()]

    # ---------------------------------------------------------------- writing

    def stage(self, *, round: int, source: str, sequence, fitness: "float | None", new_evaluation: bool, parent=None, parent_fitness: "float | None" = None,
              prompt_index: "int | None" = None, sample: "int | None" = None, direction: "int | None" = None, sign: "int | None" = None,
              decoding_seed: "int | None" = None) -> dict[str, Any]:
        """Record one scored occurrence of a generated sequence for the round in progress. Returns the occurrence record.

        ``fitness`` is the raw oracle fitness, ``None`` if infeasible.
        ``new_evaluation`` says whether this occurrence caused an oracle
        evaluation. The record's ``label`` is ``"new"`` for that, otherwise
        ``"initial_archive"`` or ``"run_cache"`` according to where the label
        came from; ``known_before_round`` says whether the sequence was in the
        archive when the round began.
        """
        if source not in self.sources:
            raise ValueError(f"source must be one of {self.sources}, got {source!r}")
        if round != self.pool_round + 1:
            raise ValueError(f"round {round} cannot be staged: the last committed round is {self.pool_round}")
        key = _key(sequence)
        fitness = None if fitness is None else float(fitness)
        entry = self.entries.get(key)
        known = entry.fitness if entry is not None else self._staged_labels.get(key, ...)
        if known is not ... and known != fitness:
            raise ValueError(f"sequence scored {fitness!r} now but {known!r} before: the oracle labels are inconsistent")
        seen = entry is not None or key in self._staged_labels
        if new_evaluation and seen:
            raise ValueError("a sequence that was already scored cannot need a new evaluation")
        label = "new" if new_evaluation else ("initial_archive" if entry is not None and entry.first_round == 0 else "run_cache")
        record = {
            "round": round, "source": source, "prompt_index": prompt_index, "sample": sample,
            "parent": list(_key(parent)) if parent is not None else None, "parent_fitness": parent_fitness,
            "direction": direction, "sign": sign, "decoding_seed": decoding_seed,
            "sequence": list(key), "fitness": fitness, "feasible": fitness is not None,
            "label": label, "known_before_round": entry is not None, "first_occurrence": not seen,
        }
        self._staged.append(record)
        self._staged_labels[key] = fitness
        return record

    def commit_round(self, round: int) -> list[dict[str, Any]]:
        """Merge the staged occurrences into the archive and make their distinct sequences the latest-round pool.

        Returns the round's occurrence records, in the order they were staged.
        """
        if round != self.pool_round + 1:
            raise ValueError(f"round {round} cannot be committed: the last committed round is {self.pool_round}")
        for r in self._staged:
            key = tuple(r["sequence"])
            entry = self.entries.get(key)
            if entry is None:
                entry = self.entries[key] = Entry(key, r["fitness"], r["feasible"], round, r["source"], tuple(r["parent"]) if r["parent"] is not None else None,
                                                  r["direction"], r["sign"], round, 0)
            entry.occurrences += 1
            entry.last_round_generated = round
        occurrences, self._staged = self._staged, []
        self.pool = set(self._staged_labels)  # every distinct scored output of the round, new or not, feasible or not
        self._staged_labels = {}
        self.pool_round = round
        return occurrences


# ---------------------------------------------------------------- prompt selection


def select_training_prompts(pool_feasible: Iterable[Sequence[int]], archive_feasible: Iterable[Sequence[int]], n: int, seed: int) -> tuple[list[tuple[int, ...]], dict[str, Any]]:
    """``n`` distinct feasible sequences for ES training: uniformly from the latest-round pool, topped up from the archive.

    If the pool has at least ``n`` feasible sequences, ``n`` are drawn uniformly
    without replacement. Otherwise all of them are taken and the rest is drawn
    uniformly from the other feasible sequences of the cumulative archive. If
    the archive cannot supply ``n`` distinct feasible sequences this is a
    configuration error: prompts are never repeated and the batch never shrinks.

    The draw depends only on the two sets and the seed (candidates are put in
    lexicographic order first), not on the order in which they are given.
    """
    pool = sorted({_key(s) for s in pool_feasible})
    rng = np.random.default_rng(seed)
    if len(pool) >= n:
        chosen = [pool[i] for i in rng.choice(len(pool), size=n, replace=False)]
        from_pool = n
    else:
        chosen = [pool[i] for i in rng.permutation(len(pool))]
        from_pool = len(chosen)
        rest = sorted({_key(s) for s in archive_feasible} - set(pool))
        if len(rest) < n - from_pool:
            raise ValueError(f"{n} distinct feasible training prompts are required but the latest-round pool has {from_pool} and the rest of the archive {len(rest)}")
        chosen += [rest[i] for i in rng.choice(len(rest), size=n - from_pool, replace=False)]
    return chosen, {"seed": seed, "requested": n, "latest_pool_feasible": len(pool), "from_latest_pool": from_pool, "from_cumulative_archive": n - from_pool}


def select_elites(feasible: Mapping[Sequence[int], float], n: int, seed: int) -> tuple[list[tuple[int, ...]], dict[str, Any]]:
    """The ``n`` fittest distinct feasible sequences, ties broken by a seeded random order.

    Sequences of equal fitness are ordered by a permutation drawn from
    ``seed`` over the candidates in lexicographic order, so the selection does
    not depend on insertion or dictionary order.
    """
    table = {_key(s): float(f) for s, f in feasible.items()}
    items = sorted(table)
    if len(items) < n:
        raise ValueError(f"{n} elite prompts are required but only {len(items)} feasible sequences are known")
    tie = np.random.default_rng(seed).permutation(len(items))
    order = sorted(range(len(items)), key=lambda i: (-table[items[i]], int(tie[i])))
    chosen = [items[i] for i in order[:n]]
    cutoff = table[chosen[-1]]
    return chosen, {"seed": seed, "requested": n, "candidates": len(items), "best_fitness": table[chosen[0]], "cutoff_fitness": cutoff,
                    "selected_at_cutoff": sum(table[s] == cutoff for s in chosen), "candidates_at_cutoff": sum(f == cutoff for f in table.values())}
