"""The mixed training panel of the iterative ES pilot with matched controls (M4D-V2). No oracle, no model.

From round 2 on, a round's training prompts are drawn from three mutually
exclusive cohorts of feasible scored sequences, defined by the round before
(``provenance.ProvenanceArchive.cohorts``):

``R``  sequences of the previous round's scored refinement pool;
``E``  sequences of its other scored pools (population, mean evaluations), without ``R``;
``H``  feasible archive sequences that did not occur in the previous round's scored pool.

Each cohort gives its quota (24, 24 and 16 of 64 in the pilot), uniformly
without replacement, with a seed of its own. A cohort with fewer sequences than
its quota gives all it has; the shortage is filled first from the latest-round
sequences not yet chosen (``R`` and ``E`` together), then from the historical
ones. A prompt is never repeated, and fewer distinct feasible sequences than
the panel needs is an error.

This policy is an experimental modification of the uniform draw from the latest
pool (``archive.select_training_prompts``); it has not been validated as a
method. It sees sequences, cohort membership and seeds only: no fitness enters
the draw.

The draw depends on the sets and the seeds, not on any order: every cohort is
put in lexicographic order first.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

COHORTS = ("R", "E", "H")
#: Index of each draw in the round's seed stream: the three cohorts, then the two fallback draws.
DRAWS = ("R", "E", "H", "fallback_latest", "fallback_history")
PANEL_VERSION = 1


def _draw(members: Sequence[tuple[int, ...]], n: int, seed: int) -> list[tuple[int, ...]]:
    """``min(n, len(members))`` of ``members`` (in lexicographic order), uniformly without replacement."""
    rng = np.random.default_rng(seed)
    if len(members) > n:
        return [members[i] for i in rng.choice(len(members), size=n, replace=False)]
    return [members[i] for i in rng.permutation(len(members))]


def select_cohort_panel(cohorts: Mapping[str, Iterable[Sequence[int]]], quotas: Mapping[str, int],
                        seed_of: Callable[[int], int]) -> tuple[list[tuple[int, ...]], dict[str, Any]]:
    """The round's training prompts and a record of how they were drawn. See the module docstring.

    ``cohorts`` maps ``R``, ``E`` and ``H`` to their eligible (feasible, scored)
    sequences; ``quotas`` to the number wanted from each. ``seed_of(i)`` is the
    seed of draw ``i`` of ``DRAWS``.

    The prompts are returned in the order drawn: ``R``, ``E``, ``H``, then the
    fallback draws. The record lists, for every prompt, the cohort it belongs
    to (its actual membership) and the draw that chose it.
    """
    if set(cohorts) != set(COHORTS) or set(quotas) != set(COHORTS):
        raise ValueError(f"cohorts and quotas are given for {COHORTS}")
    members = {name: sorted({tuple(int(v) for v in s) for s in cohorts[name]}) for name in COHORTS}
    sets = {name: set(members[name]) for name in COHORTS}
    if sets["R"] & sets["E"] or sets["R"] & sets["H"] or sets["E"] & sets["H"]:
        raise ValueError("the cohorts must be mutually exclusive")
    for name in COHORTS:
        if isinstance(quotas[name], bool) or not isinstance(quotas[name], int) or quotas[name] < 0:
            raise ValueError(f"the quota of {name} must be a non-negative integer")
    n = sum(quotas.values())
    if n < 1:
        raise ValueError("the panel needs at least one prompt")
    available = sum(len(m) for m in members.values())
    if available < n:
        raise ValueError(f"{n} distinct feasible training prompts are required but the cohorts hold {available} "
                         f"(R {len(members['R'])}, E {len(members['E'])}, H {len(members['H'])})")

    chosen: list[tuple[int, ...]] = []
    drawn_as: list[str] = []
    seeds = {}
    for index, name in enumerate(COHORTS):
        seeds[name] = int(seed_of(index))
        picked = _draw(members[name], quotas[name], seeds[name])
        chosen += picked
        drawn_as += [name] * len(picked)
    taken = set(chosen)
    for index, (label, source) in enumerate((("fallback_latest", sorted((sets["R"] | sets["E"]) - taken)), ("fallback_history", None)), start=len(COHORTS)):
        shortage = n - len(chosen)
        if shortage == 0:
            break
        rest = source if source is not None else sorted(sets["H"] - set(chosen))
        seeds[label] = int(seed_of(index))
        picked = _draw(rest, shortage, seeds[label])
        chosen += picked
        drawn_as += [label] * len(picked)
    if len(chosen) != n or len(set(chosen)) != n:
        raise RuntimeError("the panel is not the requested number of distinct prompts")  # cannot happen: availability was checked
    cohort = ["R" if s in sets["R"] else "E" if s in sets["E"] else "H" for s in chosen]
    info = {
        "policy": "cohort_mixed", "version": PANEL_VERSION, "requested": {name: quotas[name] for name in COHORTS}, "eligible": {name: len(members[name]) for name in COHORTS},
        "realized": {name: cohort.count(name) for name in COHORTS}, "drawn": {label: drawn_as.count(label) for label in DRAWS},
        "fallback_used": any(d.startswith("fallback") for d in drawn_as), "seeds": seeds, "cohort": cohort, "drawn_as": drawn_as,
    }
    return chosen, info


# ---------------------------------------------------------------- the improvement-potential panel (M4D-V3)

POTENTIAL_PANEL_VERSION = 1
#: What a prompt of the improvement-potential panel was drawn as, apart from the eligible draws (``eligible_r<radius>``).
FILL, UNRESTRICTED, FALLBACKS = "eligible_slot_without_potential", "unrestricted", ("fallback_latest", "fallback_history")


def select_potential_panel(cohorts: Mapping[str, Iterable[Sequence[int]]], eligible: Mapping[int, Iterable[Sequence[int]]], quotas: Mapping[str, Sequence[int]],
                           seed_of: Callable[[int], int]) -> tuple[list[tuple[int, ...]], dict[str, Any]]:
    """The training prompts of a round of M4D-V3: cohort quotas, each split into improvement-eligible and unrestricted slots.

    ``cohorts`` are the mutually exclusive cohorts ``R``, ``E`` and ``H`` of
    feasible scored sequences (as for ``select_cohort_panel``). ``eligible``
    maps each Hamming radius, in increasing order, to the sequences for which
    the archive holds a strictly fitter feasible neighbour within that radius
    (``eligibility.improvement_potential``); a sequence eligible at a radius is
    eligible at every larger one. ``quotas`` maps a cohort to
    ``(eligible slots, unrestricted slots)``.

    For every cohort, each draw is uniform without replacement over the
    cohort's members not yet chosen, in lexicographic order, with a seed of its
    own:

    1. the eligible slots from the members eligible at the first radius;
    2. what is still open of them from the members eligible at the next radius, and so on;
    3. what is still open of them from the other members (no known fitter neighbour);
    4. the unrestricted slots from the remaining members, whatever their potential.

    A cohort with fewer members than its quota gives all it has; the shortage
    is filled as in ``select_cohort_panel``: from the latest-round sequences
    not yet chosen (``R`` and ``E``), then from history. A prompt is never
    repeated; fewer distinct feasible sequences than the panel needs is an error.

    Nothing enters a draw beyond membership in ``eligible``: a larger known
    gain does not make a prompt more likely.

    ``seed_of(i)``: with ``s = len(radii) + 2`` draws per cohort, draw ``j`` of
    cohort number ``c`` has index ``c * s + j``; the two fallback draws have
    ``3 s`` and ``3 s + 1``.
    """
    if set(cohorts) != set(COHORTS) or set(quotas) != set(COHORTS):
        raise ValueError(f"cohorts and quotas are given for {COHORTS}")
    radii = [int(r) for r in eligible]
    if not radii or radii != sorted(set(radii)):
        raise ValueError("eligibility is given for increasing radii")
    members = {name: sorted({tuple(int(v) for v in s) for s in cohorts[name]}) for name in COHORTS}
    sets = {name: set(members[name]) for name in COHORTS}
    if sets["R"] & sets["E"] or sets["R"] & sets["H"] or sets["E"] & sets["H"]:
        raise ValueError("the cohorts must be mutually exclusive")
    known = {r: {tuple(int(v) for v in s) for s in eligible[r]} for r in radii}
    if any(not known[a] <= known[b] for a, b in zip(radii, radii[1:])):
        raise ValueError("a sequence eligible at a radius must be eligible at every larger radius")
    for name in COHORTS:
        if len(quotas[name]) != 2 or any(isinstance(q, bool) or not isinstance(q, int) or q < 0 for q in quotas[name]):
            raise ValueError(f"the quota of {name} is (eligible slots, unrestricted slots), two non-negative integers")
    n = sum(sum(quotas[name]) for name in COHORTS)
    if n < 1:
        raise ValueError("the panel needs at least one prompt")
    available = sum(len(m) for m in members.values())
    if available < n:
        raise ValueError(f"{n} distinct feasible training prompts are required but the cohorts hold {available} "
                         f"(R {len(members['R'])}, E {len(members['E'])}, H {len(members['H'])})")

    per_cohort = len(radii) + 2
    chosen: list[tuple[int, ...]] = []
    intended: list[str] = []
    drawn_as: list[str] = []
    seeds: dict[str, int] = {}
    drawn: dict[str, Any] = {}
    for c, name in enumerate(COHORTS):
        wanted_eligible, wanted_unrestricted = quotas[name]
        taken: set[tuple[int, ...]] = set()
        drawn[name] = {}
        steps = [(f"eligible_r{r}", "eligible", known[r]) for r in radii] + [(FILL, "eligible", None), (UNRESTRICTED, UNRESTRICTED, None)]
        open_eligible = wanted_eligible
        for j, (label, slot, accepted) in enumerate(steps):
            want = open_eligible if slot == "eligible" else wanted_unrestricted
            pool = [s for s in members[name] if s not in taken and (accepted is None or s in accepted)]
            picked: list[tuple[int, ...]] = []
            if want and pool:
                seeds[f"{name}:{label}"] = int(seed_of(c * per_cohort + j))
                picked = _draw(pool, want, seeds[f"{name}:{label}"])
            drawn[name][label] = len(picked)
            taken.update(picked)
            chosen += picked
            intended += [slot] * len(picked)
            drawn_as += [label] * len(picked)
            if slot == "eligible":
                open_eligible -= len(picked)
    for index, label in enumerate(FALLBACKS, start=len(COHORTS) * per_cohort):
        shortage = n - len(chosen)
        rest = sorted(((sets["R"] | sets["E"]) if label == "fallback_latest" else sets["H"]) - set(chosen))
        picked = []
        if shortage and rest:
            seeds[label] = int(seed_of(index))
            picked = _draw(rest, shortage, seeds[label])
        drawn[label] = len(picked)
        chosen += picked
        intended += ["fallback"] * len(picked)
        drawn_as += [label] * len(picked)
    if len(chosen) != n or len(set(chosen)) != n:
        raise RuntimeError("the panel is not the requested number of distinct prompts")  # cannot happen: availability was checked
    cohort = ["R" if s in sets["R"] else "E" if s in sets["E"] else "H" for s in chosen]
    labels = [f"eligible_r{r}" for r in radii]
    info = {
        "policy": "improvement_potential", "version": POTENTIAL_PANEL_VERSION, "radii": radii,
        "requested": {name: {"eligible": quotas[name][0], "unrestricted": quotas[name][1], "total": sum(quotas[name])} for name in COHORTS},
        "eligible": {name: len(members[name]) for name in COHORTS},
        "improvement_eligible": {name: {f"r{r}": sum(s in known[r] for s in members[name]) for r in radii} for name in COHORTS},
        "realized": {name: cohort.count(name) for name in COHORTS}, "drawn": drawn,
        "fallbacks": {"to_a_larger_radius": sum(drawn_as.count(label) for label in labels[1:]), "eligible_slots_without_potential": drawn_as.count(FILL),
                      "across_cohorts": sum(drawn_as.count(label) for label in FALLBACKS)},
        "seeds": seeds, "cohort": cohort, "intended": intended, "drawn_as": drawn_as,
    }
    info["fallback_used"] = any(info["fallbacks"].values())
    return chosen, info


# ---------------------------------------------------------------- the nested improvement-potential panel (M4D-V5)

NESTED_PANEL_VERSION = 1


def select_nested_potential_panel(cohorts: Mapping[str, Iterable[Sequence[int]]], eligible: Mapping[int, Iterable[Sequence[int]]], quotas: Mapping[str, Sequence[int]],
                                  seed_of: Callable[[int, int], int], blocks: int) -> tuple[list[tuple[int, ...]], dict[str, Any]]:
    """An ordered panel of ``blocks`` blocks, each an improvement-potential panel of M4D-V3 with the same quotas, without a repeated prompt.

    Block ``b`` is ``select_potential_panel`` on the cohorts without the
    prompts of the blocks before it, with the seeds ``seed_of(b, i)``. Every
    block therefore has the cohort quotas and the improvement-eligible slots
    where the cohorts can still give them, and the fallbacks of M4D-V3 where
    they cannot; a prefix of whole blocks is itself such a panel. An arm that
    trains on the first block and an arm that trains on the whole panel see
    the same first block.

    The record holds one entry per block (the record of ``select_potential_panel``)
    and the panel's totals; ``block`` gives every prompt's block. Fewer
    distinct feasible sequences than the panel needs is an error.
    """
    if isinstance(blocks, bool) or not isinstance(blocks, int) or blocks < 1:
        raise ValueError("blocks must be a positive integer")
    members = {name: {tuple(int(v) for v in s) for s in cohorts[name]} for name in COHORTS} if set(cohorts) == set(COHORTS) else None
    if members is None:
        raise ValueError(f"cohorts are given for {COHORTS}")
    per_block = sum(sum(quotas[name]) for name in COHORTS)
    if sum(len(m) for m in members.values()) < blocks * per_block:
        raise ValueError(f"{blocks * per_block} distinct feasible training prompts are required but the cohorts hold {sum(len(m) for m in members.values())}")
    chosen: list[tuple[int, ...]] = []
    records: list[dict[str, Any]] = []
    for b in range(blocks):
        taken = set(chosen)
        rest = {name: members[name] - taken for name in COHORTS}
        picked, info = select_potential_panel(rest, eligible, quotas, lambda i, b=b: seed_of(b, i))
        chosen += picked
        records.append(info)
    if len(set(chosen)) != len(chosen):
        raise RuntimeError("a prompt is repeated in the panel")  # cannot happen: a block is drawn from what the earlier blocks left
    first = records[0]
    total = lambda key: {name: sum(r[key][name] for r in records) for name in COHORTS}  # noqa: E731
    info = {
        "policy": "improvement_potential_nested", "version": NESTED_PANEL_VERSION, "potential_panel_version": POTENTIAL_PANEL_VERSION, "blocks": blocks, "block_prompts": per_block,
        "radii": first["radii"],
        "requested": {name: {k: blocks * v for k, v in first["requested"][name].items()} for name in COHORTS},
        "eligible": first["eligible"], "improvement_eligible": first["improvement_eligible"],  # the cohorts before any block was drawn
        "realized": total("realized"),
        "drawn": {**{name: {label: sum(r["drawn"][name][label] for r in records) for label in first["drawn"][name]} for name in COHORTS},
                  **{label: sum(r["drawn"][label] for r in records) for label in FALLBACKS}},
        "fallbacks": {k: sum(r["fallbacks"][k] for r in records) for k in first["fallbacks"]},
        "fallback_used": any(r["fallback_used"] for r in records),
        "cohort": [c for r in records for c in r["cohort"]], "intended": [x for r in records for x in r["intended"]], "drawn_as": [x for r in records for x in r["drawn_as"]],
        "block": [b for b, r in enumerate(records) for _ in r["cohort"]],
        "by_block": [{k: r[k] for k in ("requested", "eligible", "improvement_eligible", "realized", "drawn", "fallbacks", "fallback_used", "seeds")} for r in records],
    }
    return chosen, info
