"""The scored sequences of an iterative MargE run: the cumulative archive and the latest scored dataset.

``es.archive.SequenceArchive`` with the one difference the MargE loop needs.
There a round stages every generated candidate, because ES scores them all.
Here a round stages the sequences that were *selected and scored*
(``search.acquire``), one record per distinct sequence, cache hits included;
committing the round makes them the latest scored dataset (``pool``), which
the next round's seeds and the round's training pairs are taken from.
Candidates that were generated but not selected are never in the archive:
they have no label.

Everything else is inherited: entries keep the provenance of their first
discovery, a label that contradicts an earlier one is an error, nothing is
ever removed, and ``initial_labels`` feeds ``SeededOracle``. ``occurrences`` of
an entry counts the rounds in which the sequence was selected and scored.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from ..es.archive import SequenceArchive

SEARCH_SOURCE = "marge_search"
LABELS = ("new", "run_cache", "initial_archive")


class ScoredArchive(SequenceArchive):
    """See the module docstring."""

    def stage_scored(self, *, round: int, row: Mapping[str, Any], parent: "Sequence[int] | None" = None, provenance: "Mapping[str, Any] | None" = None) -> dict[str, Any]:
        """Record one selected and scored sequence of the round in progress. Returns the record.

        ``row`` is a row of ``search.acquire``: ``sequence``, ``raw_score``
        (``None`` if infeasible), ``feasible`` and ``label``. ``parent`` is the
        parent of the sequence's first occurrence in the round's candidate
        pool; ``provenance`` (seed indices, decoding modes, first depth,
        occurrences in the pool) is copied into the record.
        """
        if round != self.pool_round + 1:
            raise ValueError(f"round {round} cannot be staged: the last committed round is {self.pool_round}")
        key = tuple(int(v) for v in row["sequence"])
        fitness = None if row["raw_score"] is None else float(row["raw_score"])
        if bool(row["feasible"]) != (fitness is not None) or row["label"] not in LABELS:
            raise ValueError("a scored row is feasible without a fitness, infeasible with one, or has an unknown label")
        if key in self._staged_labels:
            raise ValueError("a sequence was selected twice in one round")
        entry = self.entries.get(key)
        if entry is not None and entry.fitness != fitness:
            raise ValueError(f"sequence scored {fitness!r} now but {entry.fitness!r} before: the oracle labels are inconsistent")
        expected = "new" if entry is None else ("initial_archive" if entry.first_round == 0 else "run_cache")
        if row["label"] != expected:
            raise ValueError(f"the oracle answered {row['label']!r} for a sequence the archive holds as {expected!r}")
        record = {
            "round": round, "source": SEARCH_SOURCE, "sequence": list(key), "fitness": fitness, "feasible": fitness is not None, "label": row["label"],
            "known_before_round": entry is not None, "parent": [int(v) for v in parent] if parent is not None else None, "direction": None, "sign": None,
            **dict(provenance or {}),
        }
        self._staged.append(record)
        self._staged_labels[key] = fitness
        return record

    def latest_dataset(self) -> dict[tuple[int, ...], "float | None"]:
        """The latest scored dataset: every sequence selected and scored in the last committed round (the initial archive before round 1), with its fitness."""
        return {k: self.entries[k].fitness for k in self.pool}
