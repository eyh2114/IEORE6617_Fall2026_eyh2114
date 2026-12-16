"""A round's acquisition list from several proposal channels: the model's candidates and uniform mutations of the seeds. No oracle here.

The list has a fixed total allowance, divided between channels (``Allowances``):

``llm``
    The first candidates of the model's distinct pool in its seeded priority
    order (``candidate_selection``: ``method="priority"``), as many as the
    channel's allowance.
``single`` and ``double``
    Uniform substitutions of the round's seeds at Hamming distance 1 and 2
    (``mutation.mutate``), each channel from its own random stream, proposed
    until its allowance holds that many distinct sequences that are not
    selected already. A proposal that is already selected (by the model's
    channel, by the other mutation channel, or earlier in its own) is drawn
    again; the number of proposals per channel is limited
    (``attempts_per_slot`` times the number of sequences wanted), so the
    selection always ends.

A sequence the archive already holds a label for is not rejected: it takes a
slot and costs no new evaluation, as in the original selection.

**Backfill**, in this order and before any label is known. If the model's pool
holds fewer distinct candidates than its allowance, the open slots go to the
mutation channels, half each (the odd one to the single substitutions); this
applies only when the run has a mutation channel. If a mutation channel does
not fill its slots within its proposal limit, they go to the model's remaining
candidates in priority order. What is still open stays open: the list is
shorter, and the shortfall is recorded.

**Evaluation order.** The finished list is put in a seeded pseudo-random order
of its own (``selection_priority`` under ``order_seed``), a function of the
sequences and the seed, not of the channel, the order of selection or any
label. The oracle is asked in that order, so the count of evaluations at which
a fitness level is first reached does not depend on which channel is listed
first.

**Provenance.** Every selected sequence has one *acquiring* channel, the one
whose slot it took, and ``also_generated_by``: the other channels that
produced it (the model's pool for a sequence a mutation channel acquired; a
mutation channel whose proposal fell on a sequence that was selected already).

Nothing here knows fitness or feasibility, and this module does not import the
oracle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .candidate_selection import selection_priority
from .mutation import MUTATION_VERSION, mutate

CHANNELS = ("llm", "single", "double")
MUTATION_DISTANCE = {"single": 1, "double": 2}
#: Version of ``select_by_channel``; recorded by the runs that use it. Raise it with any change that alters a list or its order.
ACQUISITION_VERSION = 1


@dataclass(frozen=True)
class Allowances:
    """Selected candidates per channel, and the limit on mutation proposals per wanted sequence."""

    llm: int
    single: int = 0
    double: int = 0
    attempts_per_slot: int = 100

    def __post_init__(self) -> None:
        for name in ("llm", "single", "double"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"the {name} allowance must be a non-negative integer, got {value!r}")
        if isinstance(self.attempts_per_slot, bool) or not isinstance(self.attempts_per_slot, int) or self.attempts_per_slot < 1:
            raise ValueError("attempts_per_slot must be a positive integer")
        if self.total < 1:
            raise ValueError("the allowances are all zero")

    @property
    def total(self) -> int:
        return self.llm + self.single + self.double

    @property
    def mutations(self) -> bool:
        return self.single + self.double > 0

    def to_dict(self) -> dict[str, int]:
        return {"llm": self.llm, "single": self.single, "double": self.double, "total": self.total, "attempts_per_slot": self.attempts_per_slot}


@dataclass
class ChannelSelection:
    selected: list[tuple[int, ...]]  # the acquisition list, in evaluation order
    rows: list[dict[str, Any]]  # one per selected sequence, in the same order: its acquiring channel and provenance
    proposals: list[dict[str, Any]]  # every mutation proposal, in the order made
    info: dict[str, Any]


def select_by_channel(llm_order: Sequence[Sequence[int]], seeds: Sequence[Sequence[int]], allowances: Allowances, states: "int | None", *,
                      single_seed: "int | None" = None, double_seed: "int | None" = None, order_seed: int) -> ChannelSelection:
    """The acquisition list of a round. See the module docstring.

    ``llm_order``: the model's distinct candidates, the whole pool, in its
    priority order. ``seeds``: the round's seeds; a mutation's parent is one of
    them. ``states``: the number of states of a position (needed with a
    mutation channel). The three seeds are those of the two mutation streams
    and of the evaluation order.
    """
    pool_order = [tuple(int(v) for v in s) for s in llm_order]
    pool = set(pool_order)
    if len(pool) != len(pool_order):
        raise ValueError("the model's candidates must be distinct")
    if allowances.mutations and (states is None or single_seed is None or double_seed is None or not len(seeds)):
        raise ValueError("a mutation channel needs the number of states, its seeds and the round's seed sequences")
    rows: dict[tuple[int, ...], dict[str, Any]] = {}

    def add(key: tuple[int, ...], channel: str, slot: str, parent_index: "int | None" = None) -> None:
        rows[key] = {"sequence": list(key), "channel": channel, "slot": slot, "parent_index": parent_index, "mutation_distance": MUTATION_DISTANCE.get(channel),
                     "selection_rank": len(rows), "also_generated_by": set()}

    taken = pool_order[: allowances.llm]
    for key in taken:
        add(key, "llm", "allowance")
    llm_shortfall = allowances.llm - len(taken)
    extra = {"single": (llm_shortfall + 1) // 2, "double": llm_shortfall // 2} if allowances.mutations else {"single": 0, "double": 0}

    proposals: list[dict[str, Any]] = []
    stats: dict[str, dict[str, Any]] = {}
    seed_array = np.array([[int(v) for v in s] for s in seeds], dtype=np.int64) if allowances.mutations else None
    for channel, seed in (("single", single_seed), ("double", double_seed)):
        allowance = getattr(allowances, channel)
        wanted = allowance + extra[channel]
        limit = allowances.attempts_per_slot * wanted
        rng = np.random.default_rng(seed) if wanted else None
        got = attempts = duplicates = 0
        while got < wanted and attempts < limit:
            parent, x = mutate(seed_array, MUTATION_DISTANCE[channel], states, rng)
            attempts += 1
            key = tuple(int(v) for v in x)
            if key in rows:  # selected already: drawn again, and the sequence remembers that this channel produced it too
                duplicates += 1
                if rows[key]["channel"] != channel:
                    rows[key]["also_generated_by"].add(channel)
                outcome = "already selected"
            else:
                add(key, channel, "allowance" if got < allowance else "backfill", parent)
                if key in pool:
                    rows[key]["also_generated_by"].add("llm")
                got += 1
                outcome = "selected"
            proposals.append({"channel": channel, "attempt": attempts, "parent_index": parent, "sequence": list(key), "outcome": outcome})
        stats[channel] = {"allowance": allowance, "extra_for_the_models_shortfall": extra[channel], "wanted": wanted, "selected": got, "proposal_attempts": attempts,
                          "proposals_already_selected": duplicates, "proposal_attempt_limit": limit, "shortfall": wanted - got, "seed": seed if wanted else None}

    open_slots = stats["single"]["shortfall"] + stats["double"]["shortfall"]
    backfill = [key for key in pool_order[len(taken):] if key not in rows][:open_slots]
    for key in backfill:
        add(key, "llm", "backfill")

    order = sorted(rows, key=lambda key: (selection_priority(key, order_seed), key))
    out = []
    for rank, key in enumerate(order):
        row = rows[key]
        out.append({**row, "evaluation_rank": rank, "also_generated_by": sorted(row["also_generated_by"])})
    info = {
        "version": ACQUISITION_VERSION, "mutation_version": MUTATION_VERSION if allowances.mutations else None, "allowances": allowances.to_dict(), "requested": allowances.total,
        "selected": len(out), "shortfall": allowances.total - len(out),
        "llm": {"allowance": allowances.llm, "distinct_pool": len(pool_order), "selected_in_the_allowance": len(taken), "shortfall": llm_shortfall,
                "selected_as_backfill_for_the_mutation_channels": len(backfill), "selected": len(taken) + len(backfill)},
        "single": stats["single"], "double": stats["double"],
        "mutation_selected_also_in_the_models_pool": sum(r["channel"] != "llm" and "llm" in r["also_generated_by"] for r in out),
        "selected_also_proposed_by_another_mutation_channel": sum(any(c != "llm" for c in r["also_generated_by"]) for r in out),
        "evaluation_order": {"rule": "seeded priority of the sequence (candidate_selection.selection_priority), independent of channel, selection order and labels", "seed": int(order_seed)},
    }
    return ChannelSelection(selected=[tuple(r["sequence"]) for r in out], rows=out, proposals=proposals, info=info)
