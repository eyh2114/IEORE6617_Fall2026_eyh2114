"""Summaries of a genetic-algorithm run: unique sequences, per-generation statistics, pair counts.

These describe a run for inspection. They do not change it, and the pair counts
are a preview of how much SFT training data the sequences could yield, not the
dataset-formatting step itself.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

import numpy as np

from .genetic import GAResult


def unique_sequences(result: GAResult) -> list[dict[str, Any]]:
    """One row per distinct sequence among the generations, in order of first appearance.

    This is what LLOME writes as its initial dataset (``plain_pairs.jsonl``).
    The starting sequence is included only if it appears in a generation, which
    it almost always does as an unmutated copy.

    Row fields: ``sequence``, ``raw_score`` (``None`` if infeasible), ``feasible``,
    ``first_generation``, ``occurrences`` (particles equal to it, all generations).
    """
    rows: dict[tuple[int, ...], dict[str, Any]] = {}
    for generation in result.generations:
        for sequence, raw, feasible in zip(generation.sequences.tolist(), generation.raw, generation.feasible):
            key = tuple(sequence)
            if key not in rows:
                rows[key] = {
                    "sequence": sequence,
                    "raw_score": float(raw) if feasible else None,
                    "feasible": bool(feasible),
                    "first_generation": generation.index,
                    "occurrences": 0,
                }
            rows[key]["occurrences"] += 1
    return list(rows.values())


def serialize_rows(rows: list[dict[str, Any]]) -> bytes:
    """The exact bytes of ``sequences.jsonl``: one strict-JSON object per line, LF line endings.

    Hashing these bytes identifies a dataset, so that a regenerated run can be
    compared with a saved one without keeping its ledger.
    """
    return "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows).encode("utf-8")


def generation_stats(result: GAResult) -> list[dict[str, Any]]:
    """Per generation: feasibility, fitness of feasible particles, and how many sequences are new.

    ``best_fitness`` is the best of that generation. ``best_fitness_so_far`` is
    the best ever scored up to and including it, starting sequence included; the
    two differ whenever a best particle has been lost to mutation.
    ``above_start`` counts particles fitter than the starting sequence, and
    ``distinct_above_start`` the distinct sequences among them.
    """
    stats = []
    seen: set[tuple[int, ...]] = set()
    best_so_far = result.initial_fitness
    for generation in result.generations:
        keys = [tuple(s) for s in generation.sequences.tolist()]
        distinct = set(keys)
        new = distinct - seen
        seen |= distinct
        fitness = generation.raw[generation.feasible]
        above = generation.raw > result.initial_fitness
        best_so_far = max(best_so_far, float(generation.raw.max()))
        stats.append(
            {
                "generation": generation.index,
                "particles": len(keys),
                "feasible": int(generation.feasible.sum()),
                "fraction_feasible": float(generation.feasible.mean()),
                "best_fitness": float(fitness.max()) if len(fitness) else None,
                "best_fitness_so_far": best_so_far,
                "mean_fitness_feasible": float(fitness.mean()) if len(fitness) else None,
                "median_fitness_feasible": float(np.median(fitness)) if len(fitness) else None,
                "above_start": int(above.sum()),
                "distinct_above_start": len({k for k, a in zip(keys, above) if a}),
                "distinct_in_generation": len(distinct),
                "new_distinct": len(new),
                "cumulative_distinct": len(seen),
                "oracle_cache_hits": int(generation.cache_hit.sum()),
            }
        )
    return stats


def best_ever(result: GAResult) -> dict[str, Any]:
    """The highest fitness scored at any point of the run, and what became of it.

    Generation 0 is the starting sequence. ``in_final_generation`` says whether a
    particle with the best-ever fitness is still present at the end.
    """
    best = result.best_ever_fitness
    first = 0 if result.initial_fitness == best else next(
        g.index for g in result.generations if g.raw.max() == best
    )
    sequences = {tuple(s) for g in result.generations for s, f in zip(g.sequences.tolist(), g.raw) if f == best}
    if result.initial_fitness == best:
        sequences.add(tuple(result.initial_sequence.tolist()))
    final = result.generations[-1]
    return {
        "fitness": best,
        "starting_fitness": result.initial_fitness,
        "exceeds_start": best > result.initial_fitness,
        "generation_first_reached": first,
        "generations_containing_it": [g.index for g in result.generations if g.raw.max() == best],
        "distinct_sequences_with_it": len(sequences),
        "example_sequence": list(min(sequences)),
        "in_final_generation": bool(final.raw.max() == best),
        "best_fitness_of_final_generation": float(final.raw.max()),
    }


def relative_to_start(rows: list[dict[str, Any]], starting_fitness: float) -> dict[str, Any]:
    """Distinct sequences (rows from :func:`unique_sequences`) grouped by fitness relative to the start."""
    feasible = [r for r in rows if r["feasible"]]
    above = [r for r in feasible if r["raw_score"] > starting_fitness]
    return {
        "starting_fitness": starting_fitness,
        "distinct_sequences": len(rows),
        "infeasible": len(rows) - len(feasible),
        "feasible_below_start": sum(r["raw_score"] < starting_fitness for r in feasible),
        "feasible_equal_to_start": sum(r["raw_score"] == starting_fitness for r in feasible),
        "feasible_above_start": len(above),
        "particles_above_start": sum(r["occurrences"] for r in above),
        "above_start_by_value": [
            {"fitness": value, "distinct": count}
            for value, count in sorted(Counter(r["raw_score"] for r in above).items())
        ],
        "above_start_by_first_generation": [
            {"generation": generation, "distinct": count}
            for generation, count in sorted(Counter(r["first_generation"] for r in above).items())
        ],
    }


def fitness_distribution(raw: Any) -> dict[str, Any]:
    """Counts by fitness value. ``raw`` uses ``-inf`` or ``None`` for infeasible."""
    values = [None if (v is None or v == -np.inf) else float(v) for v in raw]
    feasible = sorted(v for v in values if v is not None)
    counts = Counter(feasible)
    return {
        "count": len(values),
        "infeasible": len(values) - len(feasible),
        "feasible": len(feasible),
        "fraction_feasible": len(feasible) / len(values) if values else None,
        "zero": counts.get(0.0, 0),
        "min": feasible[0] if feasible else None,
        "median": float(np.median(feasible)) if feasible else None,
        "mean": float(np.mean(feasible)) if feasible else None,
        "max": feasible[-1] if feasible else None,
        "by_value": [{"fitness": value, "count": count} for value, count in sorted(counts.items())],
    }


def improvement_pair_stats(
    sequences: Any,
    raw: Any,
    max_distance: float = 0.25,
    n_neighbors: int = 30,
    chunk: int = 256,
    starting_fitness: float | None = None,
) -> dict[str, Any]:
    """How many (worse, better) pairs of nearby distinct sequences exist.

    Follows the pairing rule of the paper's Algorithm 2 and LLOME's
    ``find_dense_pairs``: a pair is two distinct sequences at fractional Hamming
    distance at most ``max_distance`` whose scores differ, where one is among the
    other's ``n_neighbors`` nearest neighbours. The worse one is the input and
    the better one the target. An infeasible sequence scores below every feasible
    one; two infeasible sequences have the same score and form no pair.

    Differences from LLOME, which make this an estimate: neighbours are exact
    (ties broken by index) where LLOME uses approximate search, and LLOME then
    caps pairs containing an infeasible sequence at 10% of the dataset.

    With ``starting_fitness`` (the fitness of the GA's starting sequence), each
    pair is also put in exactly one class, under ``by_kind``:

    * ``repair``: the input is infeasible and the target feasible. Teaches
      feasibility, not fitness.
    * ``restore``: both feasible, target no fitter than the start. The input is a
      damaged copy and the target undoes the damage.
    * ``beyond_start``: both feasible, target fitter than the start. These are
      the pairs that show a real gain; ``beyond_start_input_at_or_above_start``
      counts those whose input is itself at least as fit as the start, i.e. the
      edit is an improvement on an undamaged sequence.

    ``sequences`` must be distinct. ``raw`` uses ``-inf`` or ``None`` for infeasible.
    """
    X = np.asarray(sequences, dtype=np.int64)
    scores = np.array([-np.inf if (v is None) else float(v) for v in raw], dtype=np.float64)
    m, length = X.shape if X.ndim == 2 else (0, 0)
    max_mismatches = int(np.floor(max_distance * length + 1e-9))
    feasible = np.isfinite(scores)

    knn_pairs: set[tuple[int, int]] = set()
    pairs_within_distance = 0
    # The same classes counted over every pair within the distance, with no
    # neighbour limit. These do not depend on which neighbours are chosen.
    unlimited = {"repair": 0, "restore": 0, "beyond_start": 0, "beyond_start_input_at_or_above_start": 0}
    nearest = []
    for start in range(0, m, chunk):
        block = X[start : start + chunk]
        distance = (block[:, None, :] != X[None, :, :]).sum(axis=2)  # (b, m) mismatch counts
        rows = np.arange(start, start + len(block))
        distance[np.arange(len(block)), rows] = length + 1           # never pair a sequence with itself
        nearest.extend(distance.min(axis=1).tolist() if m > 1 else [])

        close = distance <= max_mismatches
        differs = scores[rows][:, None] != scores[None, :]
        later = np.arange(m)[None, :] > rows[:, None]
        valid = close & differs & later
        pairs_within_distance += int(valid.sum())
        if starting_fitness is not None:
            worse = np.minimum(scores[rows][:, None], scores[None, :])
            better = np.maximum(scores[rows][:, None], scores[None, :])
            worse_feasible = np.isfinite(worse)
            unlimited["repair"] += int((valid & ~worse_feasible).sum())
            unlimited["restore"] += int((valid & worse_feasible & (better <= starting_fitness)).sum())
            unlimited["beyond_start"] += int((valid & worse_feasible & (better > starting_fitness)).sum())
            unlimited["beyond_start_input_at_or_above_start"] += int(
                (valid & (worse >= starting_fitness) & (better > starting_fitness)).sum()
            )

        k = min(n_neighbors, m - 1)
        if k > 0:
            neighbours = np.argsort(distance, axis=1, kind="stable")[:, :k]
            for i, js in zip(rows.tolist(), neighbours.tolist()):
                for j in js:
                    if close[i - start, j] and scores[i] != scores[j]:
                        knn_pairs.add((i, j) if i < j else (j, i))

    inputs = {i if scores[i] < scores[j] else j for i, j in knn_pairs}
    targets = {j if scores[i] < scores[j] else i for i, j in knn_pairs}
    both_feasible = [(i, j) for i, j in knn_pairs if feasible[i] and feasible[j]]
    gains = [abs(scores[i] - scores[j]) for i, j in both_feasible]

    by_kind = None
    if starting_fitness is not None:
        by_kind = {"repair": 0, "restore": 0, "beyond_start": 0, "beyond_start_input_at_or_above_start": 0}
        beyond_targets: set[int] = set()
        beyond_inputs: set[int] = set()
        for i, j in knn_pairs:
            worse, better = (i, j) if scores[i] < scores[j] else (j, i)
            if not feasible[worse]:
                by_kind["repair"] += 1
            elif scores[better] <= starting_fitness:
                by_kind["restore"] += 1
            else:
                by_kind["beyond_start"] += 1
                by_kind["beyond_start_input_at_or_above_start"] += int(scores[worse] >= starting_fitness)
                beyond_targets.add(better)
                beyond_inputs.add(worse)
        by_kind["beyond_start_distinct_targets"] = len(beyond_targets)
        by_kind["beyond_start_distinct_inputs"] = len(beyond_inputs)

    return {
        "starting_fitness": starting_fitness,
        "by_kind": by_kind,
        "distinct_sequences": m,
        "max_fractional_distance": max_distance,
        "max_mismatches": max_mismatches,
        "n_neighbors": n_neighbors,
        "pairs": len(knn_pairs),
        "pairs_both_feasible": len(both_feasible),
        "pairs_with_an_infeasible_sequence": len(knn_pairs) - len(both_feasible),
        "sequences_usable_as_input": len(inputs),
        "sequences_usable_as_target": len(targets),
        "mean_fitness_gain_both_feasible": float(np.mean(gains)) if gains else None,
        "pairs_within_distance_ignoring_neighbour_limit": pairs_within_distance,
        "within_distance_by_kind": unlimited if starting_fitness is not None else None,
        "median_distance_to_nearest_sequence": float(np.median(nearest)) / length if nearest else None,
    }
