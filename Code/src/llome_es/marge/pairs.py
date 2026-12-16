"""The training pairs of one MargE round, built from the round's scored dataset. No oracle.

The scored dataset of a round is every sequence that was selected and scored
in it, cache hits included (``search.acquire``). Pairs are built from that
dataset *only*: no historical replay, and the seeds the round started from are
in it only if the model generated them again and the selection drew them
(docs/LLOME_MARGE_HANDOFF.md, section 11). The construction is the one of the
SFT dataset (``data.sft_pairs``): exact Hamming nearest neighbours with seeded
ties, a pair when the two fitness values differ and the distance is at most
``max_distance``, the worse sequence as the input, and the cap on pairs whose
input is infeasible. Nothing is split off for validation: a round trains on
all of its pairs, and its validation loss would not be a search benchmark.

The reward of a pair is ``loss.improvement_rewards``: ``max(0, f(y) - f(x))``
with an infeasible input counted as fitness 0. A repair pair whose target has
fitness 0 has reward 0; it is kept and counted (``zero_reward_pairs``).

``round_pairs`` is what the round runner trains on and what the exploration
scripts use to measure pair yields, so the two cannot drift apart.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from ..data.sft_pairs import PairConfig, cap_infeasible_pairs, find_improvement_pairs, pair_record
from .loss import improvement_rewards


@dataclass
class RoundPairs:
    records: list[dict[str, Any]]  # one per training pair (``data.sft_pairs.pair_record``), in training order
    rewards: np.ndarray  # (pairs,) float64, the reward of each record
    stats: dict[str, Any]

    def __len__(self) -> int:
        return len(self.records)


def _summary(values: Sequence[float]) -> "dict[str, float] | None":
    if not values:
        return None
    return {"mean": statistics.fmean(values), "min": min(values), "max": max(values), "std": statistics.pstdev(values)}


def round_pairs(scored: Mapping[Sequence[int], "float | None"], config: PairConfig = PairConfig(), *,
                new: "Iterable[Sequence[int]] | None" = None) -> RoundPairs:
    """The pairs of a scored dataset and what they consist of.

    ``scored`` maps each distinct sequence of the dataset to its raw fitness,
    ``None`` if infeasible. The result depends on the set of sequences and
    their labels only, not on their order (sequences are put in lexicographic
    order first), and on ``config.tie_seed`` and ``config.filter_seed``.

    ``new``, if given, is the set of sequences counted as newly discovered
    (for example those that are not in the initial archive); the statistics
    then say how many pairs contain one. It does not change the pairs.

    Fewer than two sequences, or no two that qualify, give no pairs: the caller
    then skips training for the round. Nothing is broadened to find some.
    """
    table: dict[tuple[int, ...], "float | None"] = {}
    for sequence, fitness in scored.items():
        key = tuple(int(v) for v in sequence)
        if key in table:
            raise ValueError("the scored dataset lists a sequence twice")
        if fitness is not None and not (isinstance(fitness, (int, float)) and not isinstance(fitness, bool) and math.isfinite(fitness)):
            raise ValueError(f"fitness {fitness!r} is neither finite nor None (infeasible)")
        table[key] = None if fitness is None else float(fitness)
    members = sorted(table)
    new_set = None if new is None else {tuple(int(v) for v in s) for s in new}
    feasible = sum(f is not None for f in table.values())
    stats: dict[str, Any] = {
        "sequences": len(members), "feasible_sequences": feasible, "infeasible_sequences": len(members) - feasible,
        "new_sequences": None if new_set is None else sum(s in new_set for s in members),
        "settings": {k: getattr(config, k) for k in ("max_distance", "n_neighbors", "max_proportion_infeasible", "tie_seed", "filter_seed")},
        "source": "the scored dataset only; no replay, no validation split",
    }
    if len(members) < 2:
        stats.update(candidate_pairs=0, pairs=0, pairs_with_infeasible_input=0, candidate_pairs_with_infeasible_input=0, distinct_inputs=0, distinct_targets=0)
        return RoundPairs([], np.empty(0, dtype=np.float64), stats)

    X = np.array(members, dtype=np.int64)
    fitness = np.array([-math.inf if table[s] is None else table[s] for s in members], dtype=np.float64)
    candidates = find_improvement_pairs(X, fitness, config)
    kept = cap_infeasible_pairs(candidates, fitness, config.max_proportion_infeasible, config.filter_seed) if candidates else []
    records = [pair_record(p, i, X, fitness, "train", config.control_code) for i, p in enumerate(kept)]
    rewards = improvement_rewards([r["input_fitness"] for r in records], [r["target_fitness"] for r in records]) if records else np.empty(0, dtype=np.float64)
    if rewards.tolist() != [r["improvement"] for r in records]:
        raise RuntimeError("the rewards are not the stored improvements of the pairs")

    inputs, targets = {tuple(r["input"]) for r in records}, {tuple(r["target"]) for r in records}
    stats.update(
        candidate_pairs=len(candidates), candidate_pairs_with_infeasible_input=sum(not math.isfinite(fitness[p.input_index]) for p in candidates),
        pairs=len(records), pairs_with_infeasible_input=sum(not r["input_feasible"] for r in records),
        infeasible_input_fraction=sum(not r["input_feasible"] for r in records) / len(records) if records else None,
        distinct_inputs=len(inputs), distinct_targets=len(targets), sequences_in_a_pair=len(inputs | targets),
        reward=_summary(rewards.tolist()), zero_reward_pairs=int((rewards == 0).sum()),
        reward_counts={f"{v:.6g}": c for v, c in sorted(Counter(rewards.tolist()).items())},
        hamming=_summary([float(r["hamming"]) for r in records]), hamming_counts={str(v): c for v, c in sorted(Counter(r["hamming"] for r in records).items())},
        input_fitness=_summary([r["input_fitness"] for r in records if r["input_feasible"]]), target_fitness=_summary([r["target_fitness"] for r in records]),
    )
    if new_set is not None:
        with_new = [r for r in records if tuple(r["input"]) in new_set or tuple(r["target"]) in new_set]
        stats.update(
            pairs_with_a_new_sequence=len(with_new), fraction_of_pairs_with_a_new_sequence=len(with_new) / len(records) if records else None,
            pairs_with_a_new_target=sum(tuple(r["target"]) in new_set for r in records), pairs_between_new_sequences=sum(tuple(r["input"]) in new_set and tuple(r["target"]) in new_set for r in records),
            distinct_new_inputs=len(inputs & new_set), distinct_new_targets=len(targets & new_set),
        )
    return RoundPairs(records, rewards, stats)
