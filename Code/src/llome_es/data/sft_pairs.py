"""Build SFT training pairs from already-scored sequences, following LLOME.

Ports three pieces of the authors' code (prescient-design/llome, commit c15ef89):

* ``synthetic_dataset_formatter.find_dense_pairs``: the PropEn-style pairing.
  Two distinct sequences form a pair when one is among the other's nearest
  neighbours, their fractional Hamming distance is at most ``max_distance``, and
  their scores differ. The worse one is the input and the better one the target.
* ``synthetic_dataset_formatter.filter_infeasible_examples``: pairs whose input
  is infeasible are downsampled to at most ``max_proportion_infeasible`` of the
  result, and the result is shuffled.
* ``finetune_utils.formatting_texts_func_edit_pairs``: the text of an example,
  ``"<inc> " + json.dumps(input) + "\\n" + json.dumps(target)``.

Nothing here scores a sequence: every fitness value comes from the caller, so
building a dataset makes no oracle queries. See docs/SFT_DATASET.md for how
this differs from the original.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PairConfig:
    """Settings. Defaults are LLOME's ``propen_dataset_formatting_sft`` values for f2."""

    max_distance: float = 0.25               # dist_x_threshold: fractional Hamming distance
    n_neighbors: int = 30                    # counts the sequence itself, as LLOME's neighbour search does
    max_proportion_infeasible: float = 0.1   # cap on pairs whose input is infeasible
    tie_seed: int = 0                        # breaks ties between equally near neighbours
    filter_seed: int = 0                     # LLOME's ``seed`` for the infeasible cap and the shuffle
    split_seed: int = 0                      # train/validation split
    validation_fraction: float = 0.05        # LLOME's ``train_size`` is 0.95
    control_code: str = "<inc>"

    def __post_init__(self) -> None:
        if not 0.0 < self.max_distance <= 1.0:
            raise ValueError("max_distance must be in (0, 1]")
        if self.n_neighbors < 2:
            raise ValueError("n_neighbors must be at least 2 (it counts the sequence itself)")
        if not 0.0 <= self.max_proportion_infeasible < 1.0:
            raise ValueError("max_proportion_infeasible must be in [0, 1)")
        if not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be in (0, 1)")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Pair:
    """A (worse, better) pair, as indices into the scored sequences."""

    input_index: int
    target_index: int
    mismatches: int  # Hamming distance in positions


# ------------------------------------------------------------------- pairing


def hamming_distances(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Int (len(X), len(Y)): number of differing positions between every row of ``X`` and every row of ``Y``.

    Accumulated position by position, so the only large array is the result
    (no ``len(X)`` by ``len(Y)`` by length intermediate).
    """
    X, Y = np.asarray(X), np.asarray(Y)
    if X.ndim != 2 or Y.ndim != 2 or X.shape[1] != Y.shape[1]:
        raise ValueError("X and Y must be (rows, L) with the same L")
    out = np.zeros((len(X), len(Y)), dtype=np.uint8 if X.shape[1] < 256 else np.int32)
    for j in range(X.shape[1]):
        out += X[:, j, None] != Y[None, :, j]
    return out.astype(np.int32)


def hamming_matrix(X: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Int (m, m): number of differing positions between every two sequences."""
    X = np.asarray(X)
    out = np.empty((len(X), len(X)), dtype=np.int32)
    for start in range(0, len(X), chunk):
        out[start : start + chunk] = hamming_distances(X[start : start + chunk], X)
    return out


def check_scored(sequences: Any, fitness: Any) -> tuple[np.ndarray, np.ndarray]:
    """``(m, L)`` distinct sequences and their fitness (finite, or ``-inf`` for infeasible), validated."""
    X = np.asarray(sequences, dtype=np.int64)
    fitness = np.asarray(fitness, dtype=np.float64)
    if X.ndim != 2 or len(X) != len(fitness):
        raise ValueError("sequences must be (m, L) with one fitness value each")
    if len(np.unique(X, axis=0)) != len(X):
        raise ValueError("sequences must be distinct")
    if np.isnan(fitness).any() or np.isposinf(fitness).any():
        raise ValueError("fitness must be finite or -inf")
    return X, fitness


def fitter_neighbours(sequences: Any, fitness: Any, max_mismatches: int, *, inputs: Any = None, chunk: int = 256) -> list[tuple[np.ndarray, np.ndarray]]:
    """For every input, all sequences with strictly higher fitness within ``max_mismatches`` positions: an exact radius search.

    The improvement relation is that of ``find_improvement_pairs`` (the target
    is strictly fitter; ``-inf`` is below every feasible fitness), without its
    restriction to each sequence's nearest neighbours. Returns, for every
    index of ``inputs`` (default: every sequence) in order, the indices of its
    fitter neighbours (ascending) and their Hamming distances.

    Memory: inputs are taken ``chunk`` at a time, fittest first, and compared
    only with the sequences that are fitter than the least fit input of the
    chunk; no full distance matrix is formed.
    """
    X, fitness = check_scored(sequences, fitness)
    if isinstance(max_mismatches, bool) or not isinstance(max_mismatches, (int, np.integer)) or max_mismatches < 0:
        raise ValueError("max_mismatches must be a non-negative integer")
    idx = np.arange(len(X)) if inputs is None else np.asarray(inputs, dtype=np.int64)
    order = np.argsort(-fitness, kind="stable")  # fittest first
    sorted_fitness, compact = fitness[order], X[order].astype(np.min_scalar_type(int(X.max()) if X.size else 0))
    rank = np.empty(len(X), dtype=np.int64)
    rank[order] = np.arange(len(X))
    todo = idx[np.argsort(rank[idx], kind="stable")]
    found: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for start in range(0, len(todo), chunk):
        block = todo[start : start + chunk]
        fitter = int(np.searchsorted(-sorted_fitness, -fitness[block].min(), side="left"))  # how many sequences are fitter than the least fit input of the block
        distance = hamming_distances(compact[rank[block]], compact[:fitter])
        for row, i in enumerate(block.tolist()):
            keep = np.flatnonzero((distance[row] <= max_mismatches) & (sorted_fitness[:fitter] > fitness[i]))
            by_index = np.argsort(order[keep], kind="stable")
            found[i] = (order[keep][by_index], distance[row][keep][by_index])
    return [found[int(i)] for i in idx]


def nearest_neighbours(distance: np.ndarray, n_others: int, tie_seed: int) -> np.ndarray:
    """Int (m, n_others): each row's nearest other rows, exact, with ties broken at random.

    Ties are common (many sequences are equally near), so the choice among them
    is arbitrary. It is made here with an independent random order per row from
    ``tie_seed``, which makes it reproducible without favouring low indices.
    """
    m = len(distance)
    n_others = min(n_others, m - 1)
    d = distance.astype(np.float64)
    d[np.arange(m), np.arange(m)] = np.inf  # a sequence is not its own neighbour
    tie_order = np.random.default_rng(tie_seed).random((m, m))
    return np.lexsort((tie_order, d), axis=1)[:, :n_others]


def find_improvement_pairs(sequences: Any, fitness: Any, config: PairConfig = PairConfig()) -> list[Pair]:
    """All candidate pairs, before the infeasible cap, sorted by (input index, target index).

    Args:
        sequences: (m, L) distinct sequences.
        fitness: (m,) fitness, higher is better, ``-inf`` for infeasible.

    A pair's target has strictly higher fitness than its input. An infeasible
    sequence is below every feasible one, so it can be an input but never a
    target, and two infeasible sequences never pair.
    """
    X, fitness = check_scored(sequences, fitness)

    max_mismatches = int(np.floor(config.max_distance * X.shape[1] + 1e-9))
    distance = hamming_matrix(X)
    neighbours = nearest_neighbours(distance, config.n_neighbors - 1, config.tie_seed)

    found: set[tuple[int, int]] = set()
    for i, row in enumerate(neighbours.tolist()):
        for j in row:
            if distance[i, j] <= max_mismatches and fitness[i] != fitness[j]:
                found.add((i, j) if fitness[i] < fitness[j] else (j, i))  # (input, target)
    return [Pair(i, j, int(distance[i, j])) for i, j in sorted(found)]


def cap_infeasible_pairs(pairs: list[Pair], fitness: Any, max_proportion: float, seed: int) -> list[Pair]:
    """LLOME's ``filter_infeasible_examples``: downsample pairs with an infeasible input, then shuffle.

    With ``n`` pairs whose input is feasible, at most
    ``round(n * p / (1 - p))`` pairs with an infeasible input are kept, drawn
    without replacement; then all kept pairs are shuffled. Both draws come from
    one generator seeded with ``seed``, which gives the same result as the
    original's ``random.seed(seed)`` followed by ``random.sample`` and
    ``random.shuffle``, without touching the global generator.
    """
    fitness = np.asarray(fitness, dtype=np.float64)
    feasible_input = [k for k, p in enumerate(pairs) if np.isfinite(fitness[p.input_index])]
    infeasible_input = [k for k, p in enumerate(pairs) if not np.isfinite(fitness[p.input_index])]
    max_infeasible = int(np.round(len(feasible_input) * max_proportion / (1 - max_proportion)))
    rng = random.Random(seed)
    infeasible_input = rng.sample(infeasible_input, k=min(len(infeasible_input), max_infeasible))
    kept = feasible_input + infeasible_input
    rng.shuffle(kept)
    return [pairs[k] for k in kept]


# ---------------------------------------------------------------- formatting


def format_prompt(sequence: Any, control_code: str = "<inc>") -> str:
    """The model input: control code, the sequence as a JSON list, and a newline."""
    prefix = f"{control_code} " if control_code else ""
    return f"{prefix}{json.dumps([int(s) for s in sequence])}\n"


def format_completion(sequence: Any) -> str:
    """The target text: the sequence as a JSON list. No end-of-sequence marker, as in LLOME."""
    return json.dumps([int(s) for s in sequence])


def format_example(input_sequence: Any, target_sequence: Any, control_code: str = "<inc>") -> str:
    """The full training text, identical to LLOME's ``formatting_texts_func_edit_pairs``."""
    return format_prompt(input_sequence, control_code) + format_completion(target_sequence)


# --------------------------------------------------------------------- split


def split_by_input(pairs: list[Pair], validation_fraction: float, seed: int) -> set[int]:
    """Input indices assigned to validation.

    Whole inputs are assigned, so no prompt appears in both sets. Inputs are
    visited in a seeded random order and moved to validation until validation
    holds at least ``validation_fraction`` of the pairs.
    """
    by_input: dict[int, int] = {}
    for p in pairs:
        by_input[p.input_index] = by_input.get(p.input_index, 0) + 1
    inputs = sorted(by_input)
    random.Random(seed).shuffle(inputs)
    wanted = validation_fraction * len(pairs)
    validation: set[int] = set()
    count = 0
    for index in inputs:
        if count >= wanted:
            break
        validation.add(index)
        count += by_input[index]
    return validation


# ------------------------------------------------------------------- records


def pair_record(
    pair: Pair, pair_id: int, sequences: np.ndarray, fitness: np.ndarray, split: str, control_code: str = "<inc>"
) -> dict[str, Any]:
    """Everything stored for one training pair.

    ``improvement`` is ``target_fitness - input_fitness`` with an infeasible
    input counted as 0, the paper's convention for its reward (Eq. 9). Whether
    the input was feasible is in ``input_feasible`` and ``kind``.
    """
    x, y = sequences[pair.input_index], sequences[pair.target_index]
    fx, fy = float(fitness[pair.input_index]), float(fitness[pair.target_index])
    input_feasible = bool(np.isfinite(fx))
    return {
        "pair_id": pair_id,
        "split": split,
        "kind": "improve" if input_feasible else "repair",
        "input_index": pair.input_index,
        "target_index": pair.target_index,
        "input": [int(s) for s in x],
        "target": [int(s) for s in y],
        "input_fitness": fx if input_feasible else None,
        "target_fitness": fy,
        "input_feasible": input_feasible,
        "target_feasible": bool(np.isfinite(fy)),
        "hamming": pair.mismatches,
        "hamming_normalized": pair.mismatches / len(x),
        "improvement": fy - (fx if input_feasible else 0.0),
        "prompt": format_prompt(x, control_code),
        "completion": format_completion(y),
        "text": format_example(x, y, control_code),
    }


def serialize_jsonl(records: list[dict[str, Any]]) -> bytes:
    """Strict JSON, one object per line, LF line endings."""
    return "".join(json.dumps(r, allow_nan=False) + "\n" for r in records).encode("utf-8")
