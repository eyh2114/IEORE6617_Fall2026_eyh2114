"""Numerical pieces of the ES sampling and allocation study (M4D-V4B, docs/ES_V4B.md). NumPy only: no model, no oracle, no file.

**Two estimators, one interface.** With ``eps[i]`` a standard normal direction
and ``J`` the mean positive-improvement reward over a prompt subset:

    antithetic   g = sum_i (J(z + sigma eps_i) - J(z - sigma eps_i)) eps_i / (2 sigma m)
    forward      g = sum_i (J(z + sigma eps_i) - J_baseline(block of i)) eps_i / (sigma m)

The forward estimator is centered on an evaluation of the unperturbed mean
(one for greedy decoding; one per decoding block for stochastic decoding,
shared by the directions of the block). Every scheduled observation enters,
whatever its sign; nothing is selected.

**Nested collection.** The observations are collected once per estimator
family and every estimator of the matrix is a prefix of the directions and a
prefix of the prompts of its family (``reconstruct``). An observation the
schedule does not hold is ``nan`` in the stored arrays, and an estimator that
would touch one raises: nothing unscheduled is ever used.

The pieces shared with the fixed-state diagnostic (cosines, the normalized
step, spans, paired statistics) are those of ``es_v4a_math``.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

import es_v4a_math as vm

#: The estimator families: decoding (greedy, stochastic) by estimator (antithetic, forward).
FAMILIES = ("g_at", "s_at", "g_fd", "s_fd")
FAMILY_OF = {("greedy", "antithetic"): "g_at", ("stochastic", "antithetic"): "s_at", ("greedy", "forward"): "g_fd", ("stochastic", "forward"): "s_fd"}
#: Mutually exclusive classes of a pair of outputs for one prompt (the two signs, or a candidate and its baseline).
PAIR_CLASSES = ("identical_output", "different_outputs_equal_positive_reward", "different_outputs_equal_fitness_zero_reward", "different_outputs_both_zero_reward_otherwise",
                "nonzero_difference")


# ---------------------------------------------------------------- the collection schedule


def direction_prompts(tiers: Sequence[Sequence[int]]) -> list[int]:
    """How many prompts (a prefix of the panel) each direction of a family is evaluated on. ``tiers`` are (directions, prompts) with decreasing prompts."""
    out: list[int] = []
    for directions, prompts in tiers:
        if directions < 1 or prompts < 1 or (out and prompts >= out[-1]):
            raise ValueError("tiers are (directions, prompts) with at least one direction each and strictly decreasing prompts")
        out += [int(prompts)] * int(directions)
    return out


def family_schedule(gradient: Mapping[str, Any], family: str, panel: int) -> dict[str, Any]:
    """One family's physical collection: per direction its prompts, the baseline evaluations, the attempts."""
    if family not in FAMILIES:
        raise ValueError(f"family is one of {FAMILIES}")
    antithetic = family.endswith("_at")
    tiers = gradient["schedule"]["antithetic" if antithetic else "greedy_fd" if family == "g_fd" else "stochastic_fd"]
    prompts = direction_prompts(tiers)
    if prompts[0] != panel:
        raise ValueError("the first directions of a family are evaluated on the whole panel")
    blocks = 0 if antithetic else 1 if family == "g_fd" else int(gradient["fd_blocks"])
    return {"family": family, "estimator": "antithetic" if antithetic else "forward", "decoding": "greedy" if family.startswith("g_") else "stochastic",
            "directions": len(prompts), "prompts": prompts, "blocks": blocks, "baseline_attempts": blocks * panel,
            "attempts": (2 if antithetic else 1) * sum(prompts) + blocks * panel}


def reference_attempts(gradient: Mapping[str, Any]) -> int:
    """The additional decoding replicates of the historical reference: its first replicate is the stochastic antithetic collection."""
    ref = gradient["reference"]
    return 2 * ref["directions"] * ref["prompts"] * (ref["replicates"] - 1)


def physical_attempts(gradient: Mapping[str, Any], panel: int) -> dict[str, int]:
    out = {family: family_schedule(gradient, family, panel)["attempts"] for family in FAMILIES}
    out["reference"] = reference_attempts(gradient)
    out["total"] = sum(out.values())
    return out


def block_of(direction: int, blocks: int) -> int:
    """The decoding block of a direction of the stochastic forward family (0 for the single greedy baseline)."""
    return int(direction) % blocks if blocks > 1 else 0


def nominal_attempts(spec: Mapping[str, Any]) -> int:
    """The generation attempts an estimator would need on its own, baselines included."""
    if spec["estimator"] == "antithetic":
        return 2 * spec["directions"] * spec["prompts"] * spec.get("replicates", 1)
    return (spec["directions"] + spec["baselines"]) * spec["prompts"]


def check_estimator(spec: Mapping[str, Any], gradient: Mapping[str, Any], panel: int) -> None:
    """Refuse an estimator the collection schedule cannot give, or one that is not at the nominal budget."""
    family = FAMILY_OF[(spec["decoding"], spec["estimator"])]
    schedule = family_schedule(gradient, family, panel)
    m, n, replicates = spec["directions"], spec["prompts"], spec.get("replicates", 1)
    if m < 1 or m > schedule["directions"] or any(p < n for p in schedule["prompts"][:m]):
        raise ValueError(f"{spec['id']}: its directions are not evaluated on its prompts in the collection of {family}")
    if spec["baselines"] != schedule["blocks"]:
        raise ValueError(f"{spec['id']}: the baselines of an estimator are those of its family ({schedule['blocks']})")
    if replicates != 1:
        ref = gradient["reference"]
        if family != "s_at" or replicates != ref["replicates"] or m > ref["directions"] or n > ref["prompts"]:
            raise ValueError(f"{spec['id']}: more than one decoding replicate exists for the reference estimator only")
    if nominal_attempts(spec) != gradient["nominal_attempts"]:
        raise ValueError(f"{spec['id']}: {nominal_attempts(spec)} attempts, not the nominal {gradient['nominal_attempts']}")


# ---------------------------------------------------------------- the estimators


def antithetic_estimate(differences, eps, sigma: float) -> np.ndarray:
    """``sum_i d_i eps_i / (2 sigma m)`` for the per-direction differences plus minus minus."""
    return _weighted(differences, eps, 2.0 * sigma)


def forward_estimate(differences, eps, sigma: float) -> np.ndarray:
    """``sum_i d_i eps_i / (sigma m)`` for the per-direction differences candidate minus baseline."""
    return _weighted(differences, eps, sigma)


def _weighted(differences, eps, scale: float) -> np.ndarray:
    d, eps = np.asarray(differences, dtype=np.float64), np.asarray(eps, dtype=np.float64)
    if d.ndim != 1 or eps.ndim != 2 or len(d) != len(eps) or not len(d):
        raise ValueError("one difference and one direction vector per direction, at least one")
    if not scale > 0:
        raise ValueError("sigma must be positive")
    g = d @ eps / (scale * len(d))
    if not np.isfinite(g).all():
        raise FloatingPointError("the gradient estimate is not finite")
    return g


def _used(values: np.ndarray, what: str) -> np.ndarray:
    if np.isnan(values).any():
        raise ValueError(f"{what}: an observation the collection schedule does not hold")
    return values


def reconstruct(spec: Mapping[str, Any], observations: Mapping[str, Mapping[str, Any]], eps, sigma: float) -> dict[str, Any]:
    """One estimator of the matrix from its family's stored observations.

    ``observations[family]["reward"]`` is ``(directions, 2 signs, prompts)``
    for an antithetic family (sign 0 plus, 1 minus) and ``(directions,
    prompts)`` for a forward one, with ``nan`` where nothing was scheduled;
    a forward family also has ``"baseline"`` ``(blocks, prompts)`` and the
    stochastic antithetic one ``"reference"`` ``(directions, further
    replicates, 2, prompts)``. The estimator uses the first ``directions``
    directions and the first ``prompts`` prompts, and for a forward family
    the baseline of each direction's block on the same prompts.

    Returns the estimate ``g``, the per-direction difference ``d`` (averaged
    over the decoding replicates, never normalized first), the per-prompt
    differences ``pp`` ``(directions, prompts)``, the two sides ``J_a``
    (plus, or candidate) and ``J_b`` (minus, or the block's baseline), the
    factor ``scale`` with ``g = d @ eps / (scale * m)`` and the attempts.
    """
    family = FAMILY_OF[(spec["decoding"], spec["estimator"])]
    m, n, replicates = int(spec["directions"]), int(spec["prompts"]), int(spec.get("replicates", 1))
    eps = np.asarray(eps, dtype=np.float64)[:m]
    data = observations[family]
    if spec["estimator"] == "antithetic":
        r = np.asarray(data["reward"], dtype=np.float64)[:m, :, :n][:, None]  # (m, 1, 2, n)
        if replicates > 1:
            r = np.concatenate([r, np.asarray(data["reference"], dtype=np.float64)[:m, : replicates - 1, :, :n]], axis=1)
        r = _used(r, spec["id"])
        pp_r = r[:, :, 0] - r[:, :, 1]  # (m, replicates, n)
        pp = pp_r.mean(axis=1)
        g = antithetic_estimate(pp.mean(axis=1), eps, sigma)
        out = {"J_a": r[:, :, 0].mean(axis=(1, 2)), "J_b": r[:, :, 1].mean(axis=(1, 2)), "scale": 2.0 * sigma, "block": None,
               "replicate_differences": pp_r.mean(axis=2), "attempts": int(r.size)}
    else:
        blocks = np.asarray(data["baseline"], dtype=np.float64).shape[0]
        which = np.array([block_of(i, blocks) for i in range(m)])
        candidate = _used(np.asarray(data["reward"], dtype=np.float64)[:m, :n], spec["id"])
        baseline = _used(np.asarray(data["baseline"], dtype=np.float64)[:, :n], spec["id"])
        pp = candidate - baseline[which]
        g = forward_estimate(pp.mean(axis=1), eps, sigma)
        out = {"J_a": candidate.mean(axis=1), "J_b": baseline.mean(axis=1)[which], "scale": float(sigma), "block": which.tolist(), "replicate_differences": None,
               "attempts": int(candidate.size + baseline.size)}
    return {"id": spec["id"], "family": family, "directions": m, "prompts": n, "replicates": replicates, "g": g, "d": pp.mean(axis=1), "pp": pp, **out}


def subset_estimate(rec: Mapping[str, Any], eps, directions: Sequence[int]) -> np.ndarray:
    """The same estimator on a subset of its directions (normalized by the subset's size)."""
    S = [int(i) for i in directions]
    return np.asarray(rec["d"])[S] @ np.asarray(eps, dtype=np.float64)[S] / (rec["scale"] * len(S))


def prompt_gradients(rec: Mapping[str, Any], eps) -> np.ndarray:
    """Each prompt's share of the estimate, ``g = sum_j out[j]``: shape (prompts, dimension)."""
    pp = np.asarray(rec["pp"], dtype=np.float64)
    m, n = pp.shape
    return pp.T @ np.asarray(eps, dtype=np.float64)[:m] / (rec["scale"] * m * n)


def without_prompt(rec: Mapping[str, Any], eps, prompt: int) -> np.ndarray:
    """The estimate on the same directions without one prompt."""
    pp = np.delete(np.asarray(rec["pp"], dtype=np.float64), prompt, axis=1)
    m = pp.shape[0]
    return pp.mean(axis=1) @ np.asarray(eps, dtype=np.float64)[:m] / (rec["scale"] * m)


def prompt_concentration(pp) -> dict[str, Any]:
    """Informative prompts, their effective number (the definition of M4D-V4A) and the shares of the largest one and five.

    A prompt's amount is the sum over the directions of its absolute reward
    difference; the effective number is ``(sum a)^2 / sum a^2``. Undefined
    (``None``) when no prompt carries a difference.
    """
    amounts = np.abs(np.asarray(pp, dtype=np.float64)).sum(axis=0)
    total = float(amounts.sum())
    if total == 0.0:
        return {"prompts": int(len(amounts)), "informative_prompts": 0, "effective_prompts": None, "top1_share": None, "top5_share": None, "most_influential_prompt": None}
    ordered = np.sort(amounts)[::-1]
    return {"prompts": int(len(amounts)), "informative_prompts": int((amounts != 0).sum()), "effective_prompts": float(total**2 / float((amounts**2).sum())),
            "top1_share": float(ordered[0] / total), "top5_share": float(ordered[:5].sum() / total), "most_influential_prompt": int(np.argmax(amounts))}


def direction_summary(rec: Mapping[str, Any]) -> dict[str, Any]:
    """The directional reward differences of one estimator: how many are nonzero, their signs and spread, the two sides."""
    d = np.asarray(rec["d"], dtype=np.float64)
    m = len(d)
    quantiles = [float(q) for q in np.quantile(d, [0.0, 0.25, 0.5, 0.75, 1.0])]
    return {"directions": m, "nonzero": int((d != 0).sum()), "nonzero_fraction": float((d != 0).mean()), "positive_fraction": float((d > 0).mean()),
            "negative_fraction": float((d < 0).mean()), "mean_difference": float(d.mean()), "std_difference": float(d.std(ddof=1)) if m > 1 else None,
            "quantiles_min_q1_median_q3_max": quantiles, "mean_reward_a": float(np.mean(rec["J_a"])), "variance_reward_a": float(np.var(rec["J_a"], ddof=1)) if m > 1 else None,
            "mean_reward_b": float(np.mean(rec["J_b"])), "variance_reward_b": float(np.var(rec["J_b"], ddof=1)) if m > 1 else None}


def pair_classes(id_a, id_b, fitness_a, fitness_b, reward_a, reward_b) -> dict[str, int]:
    """Why a pair of outputs for one prompt has, or has not, a reward difference. Mutually exclusive counts (``PAIR_CLASSES``) and their total.

    ``id`` is the output's sequence identity (``None`` if it did not parse),
    ``fitness`` its raw fitness (``nan`` or ``None`` if unparsed or
    infeasible), ``reward`` its positive improvement over the prompt. Two
    outputs that did not parse count as different outputs.
    """
    ids_a, ids_b = np.asarray(id_a, dtype=object).ravel(), np.asarray(id_b, dtype=object).ravel()
    fa, fb = (np.array([np.nan if v is None else float(v) for v in np.asarray(x, dtype=object).ravel()]) for x in (fitness_a, fitness_b))
    ra, rb = np.asarray(reward_a, dtype=np.float64).ravel(), np.asarray(reward_b, dtype=np.float64).ravel()
    if not len(ids_a) == len(ids_b) == len(fa) == len(fb) == len(ra) == len(rb):
        raise ValueError("one entry per pair in every argument")
    same = np.array([a is not None and a == b for a, b in zip(ids_a, ids_b)], dtype=bool)
    equal_reward = ra == rb
    if (same & ~equal_reward).any():
        raise ValueError("two identical outputs for one prompt cannot have different rewards")
    equal_fitness = ~np.isnan(fa) & ~np.isnan(fb) & (fa == fb)
    counts = {"identical_output": int(same.sum()),
              "different_outputs_equal_positive_reward": int((~same & equal_reward & (ra > 0)).sum()),
              "different_outputs_equal_fitness_zero_reward": int((~same & equal_reward & (ra == 0) & equal_fitness).sum()),
              "different_outputs_both_zero_reward_otherwise": int((~same & equal_reward & (ra == 0) & ~equal_fitness).sum()),
              "nonzero_difference": int((~equal_reward).sum())}
    counts["pairs"] = len(ids_a)
    if sum(counts[c] for c in PAIR_CLASSES) != counts["pairs"]:
        raise RuntimeError("the classes of a pair are not exhaustive")  # cannot happen
    counts["overlapping"] = {"both_zero_reward": int((equal_reward & (ra == 0)).sum()), "identical_output_with_zero_reward": int((same & (ra == 0)).sum()),
                             "identical_output_with_positive_reward": int((same & (ra > 0)).sum()), "different_outputs_equal_fitness": int((~same & equal_fitness).sum())}
    return counts


# ---------------------------------------------------------------- candidate policies


def es_name(estimator_id: str) -> str:
    return f"es_{estimator_id}"


def span_name(estimator_id: str) -> str:
    return f"span_{estimator_id}"


def policy_names(estimator_ids: Sequence[str], ambient: int) -> list[str]:
    """The policies of one state in their fixed order: the unchanged mean, the ES candidates, the ambient controls, the in-span controls."""
    return ["mean", *[es_name(e) for e in estimator_ids], *[f"ambient_{i + 1}" for i in range(ambient)], *[span_name(e) for e in estimator_ids]]


def build_policies(mean, gradients: Mapping[str, Any], eps, directions_of: Mapping[str, int], *, eta: float, ambient: Sequence[Sequence[float]],
                   coefficients: Mapping[str, Sequence[float]]) -> dict[str, dict[str, Any]]:
    """The candidate coordinates of one state, every one a single step from ``mean``.

    ``gradients`` maps an estimator to its estimate; ``directions_of`` to the
    number of directions it sampled (a prefix of ``eps``). An ES candidate is
    ``mean + eta g / rms(g)``, and the unchanged mean when ``g`` is exactly
    zero (a no-op, reported; never replaced by a random step). An ambient
    control is a standard normal vector scaled to the same root mean square;
    an in-span control is the combination of the estimator's sampled
    directions with the given standard normal coefficients, scaled likewise:
    what the estimator returns for reward differences that are pure noise.
    """
    mean, eps = np.asarray(mean, dtype=np.float64), np.asarray(eps, dtype=np.float64)
    out: dict[str, dict[str, Any]] = {"mean": {"kind": "mean", "update_rms": 0.0, "no_op": False, "z": mean.copy(), "step": np.zeros_like(mean)}}

    def add(name, kind, vector, **extra):
        step, no_op = vm.normalized_step(vector, eta)
        out[name] = {"kind": kind, "update_rms": 0.0 if no_op else eta, "no_op": bool(no_op), "z": mean + step, "step": step, **extra}

    for estimator, g in gradients.items():
        add(es_name(estimator), "gradient", np.asarray(g, dtype=np.float64), estimator=estimator)
    for i, vector in enumerate(ambient):
        add(f"ambient_{i + 1}", "ambient_random", np.asarray(vector, dtype=np.float64), index=i + 1)
    for estimator in gradients:
        c, m = np.asarray(coefficients[estimator], dtype=np.float64), int(directions_of[estimator])
        if c.shape != (m,):
            raise ValueError("an in-span control has one coefficient per sampled direction of its estimator")
        add(span_name(estimator), "in_span_random", c @ eps[:m], estimator=estimator)
    return out


# ---------------------------------------------------------------- fitness-stratified nested panels


def proportional_allocation(reference: Sequence[int], available: Sequence[int], n: int) -> list[int]:
    """``n`` slots over fitness tiers in proportion to ``reference``, never more than a tier has ``available``.

    Each tier first takes the whole part of its proportional share, capped by
    what it has. The slots still open go one at a time to the tier whose
    allocation is furthest below its share among the tiers with a member
    left (ties: the lower tier). Raises if the tiers together cannot fill it.
    """
    reference, available = [int(v) for v in reference], [int(v) for v in available]
    total = sum(reference)
    if len(reference) != len(available) or total < 1 or n < 0:
        raise ValueError("one reference count and one availability per tier, and a positive reference total")
    if sum(available) < n:
        raise ValueError(f"{n} slots cannot be filled from {sum(available)} available members")
    share = [n * r / total for r in reference]
    allocation = [min(int(np.floor(s)), a) for s, a in zip(share, available)]
    while sum(allocation) < n:
        open_tiers = [i for i in range(len(share)) if allocation[i] < available[i]]
        best = max(open_tiers, key=lambda i: (share[i] - allocation[i], -i))
        allocation[best] += 1
    return allocation


def stratified_draw(members: Mapping[tuple, float], n: int, seed: int, *, reference: "Mapping[tuple, float] | None" = None) -> tuple[list[tuple], dict[str, Any]]:
    """``n`` of ``members`` (sequence -> fitness), stratified by exact fitness in proportion to ``reference`` (default: the members themselves).

    Uniform without replacement within a tier, tiers in ascending order, one
    generator for the cell. The members are sorted first: the draw depends on
    the sets and the seed only. Returned in ascending order of fitness, the
    members of a tier in the order drawn.
    """
    reference = members if reference is None else reference
    tiers = sorted(set(reference.values()) | set(members.values()))
    groups = {t: sorted(tuple(int(v) for v in s) for s, f in members.items() if f == t) for t in tiers}
    ref_counts = [sum(1 for f in reference.values() if f == t) for t in tiers]
    allocation = proportional_allocation(ref_counts, [len(groups[t]) for t in tiers], n)
    rng = np.random.default_rng(seed)
    chosen: list[tuple] = []
    for t, slots in zip(tiers, allocation):
        chosen += [groups[t][int(i)] for i in rng.choice(len(groups[t]), size=slots, replace=False)] if slots else []
    total = sum(ref_counts)
    info = {"tiers": [float(t) for t in tiers], "reference": ref_counts, "available": [len(groups[t]) for t in tiers], "share": [n * r / total for r in ref_counts],
            "realized": allocation, "capped_by_availability": [float(t) for t, a, r in zip(tiers, allocation, ref_counts) if a < int(np.floor(n * r / total))], "seed": int(seed)}
    return chosen, info


def deal(items: Sequence[Any], chunks: int, rng: np.random.Generator) -> list[list[Any]]:
    """Deal an ordered list into ``chunks`` equal parts: every run of ``chunks`` consecutive items gives one item to each part, in a random order of the parts.

    With the items in ascending order of fitness every part receives nearly
    the same fitness distribution.
    """
    if len(items) % chunks:
        raise ValueError(f"{len(items)} items do not deal into {chunks} equal parts")
    parts: list[list[Any]] = [[] for _ in range(chunks)]
    for start in range(0, len(items), chunks):
        for item, part in zip(items[start : start + chunks], rng.permutation(chunks)):
            parts[int(part)].append(item)
    return parts


def nested_panel(cells: Sequence[Mapping[str, Any]], chunks: int, seed_of) -> tuple[list[tuple], list[dict[str, Any]], list[dict[str, Any]]]:
    """A frozen ordered panel whose chunk prefixes are fitness-stratified samples of the same cells.

    ``cells`` are ``{"label", "members", "n", "reference"}``: mutually
    exclusive pools (sequence -> fitness), the number wanted from each (a
    multiple of ``chunks``) and, optionally, the distribution the draw is
    proportional to. ``members`` may be a function of the sequences the
    earlier cells of the panel have taken (a pool of "whatever is left").
    Every cell is drawn with ``stratified_draw`` (seed
    ``seed_of(cell index)``) and dealt into the chunks with the same
    generator's successor (seed ``seed_of(100 + cell index)``); a chunk's
    prompts are then shuffled (seed ``seed_of(1000 + chunk)``). The panel is
    chunk 0, chunk 1, ...: each prefix of whole chunks holds the same number
    of prompts of every cell and nearly the same fitness distribution.

    Returns the panel, one record per prompt (cell, chunk, position) and one
    record per cell.
    """
    per_chunk: list[list[tuple[tuple, str]]] = [[] for _ in range(chunks)]
    records = []
    seen: set[tuple] = set()
    for index, cell in enumerate(cells):
        members = cell["members"](set(seen)) if callable(cell["members"]) else cell["members"]
        chosen, info = stratified_draw(members, cell["n"], seed_of(index), reference=cell.get("reference"))
        if seen & set(chosen):
            raise ValueError("the cells of a panel are mutually exclusive")
        seen |= set(chosen)
        for chunk, part in enumerate(deal(chosen, chunks, np.random.default_rng(seed_of(100 + index)))):
            per_chunk[chunk] += [(s, cell["label"]) for s in part]
        records.append({"label": cell["label"], "requested": cell["n"], "eligible": len(members), "deal_seed": int(seed_of(100 + index)), **info})
    panel, meta = [], []
    for chunk, items in enumerate(per_chunk):
        order = np.random.default_rng(seed_of(1000 + chunk)).permutation(len(items))
        for i in order:
            sequence, label = items[int(i)]
            meta.append({"position": len(panel), "chunk": chunk, "cell": label})
            panel.append(sequence)
    return panel, meta, records


def fitness_distribution(fitness: Sequence[float]) -> dict[str, Any]:
    values = np.asarray(fitness, dtype=np.float64)
    tiers = sorted(set(values.tolist()))
    return {"n": int(len(values)), "mean": float(values.mean()), "min": float(values.min()), "max": float(values.max()),
            "tiers": {repr(float(t)): int((values == t).sum()) for t in tiers}}


# ---------------------------------------------------------------- agreement of estimates


def cosine_matrix(vectors: Mapping[str, Any]) -> dict[str, Any]:
    """The pairwise cosines of named vectors; ``None`` where one of the two is exactly zero."""
    names = list(vectors)
    return {"names": names, "cosine": [[vm.cosine(vectors[a], vectors[b]) for b in names] for a in names]}


def fraction_in_span(eps, g) -> "float | None":
    """The share of the squared norm of ``g`` inside the span of the rows of ``eps``."""
    residual = vm.span_residual(eps, g)
    return None if residual is None else float(1.0 - residual**2)


def halves(m: int, blocks: "int | None" = None) -> dict[str, tuple[list[int], list[int]]]:
    """Disjoint halves of an estimator's directions for the exploratory stability reading.

    ``first_second``: the first and the second half of the stored order.
    ``even_odd``: alternating directions. For a stochastic forward estimator
    (``blocks`` given, even) also ``by_block``: the directions of the first
    half of the decoding blocks against those of the second half; these two
    halves share no baseline, whereas the other splits put directions of one
    block, and so of one baseline, on both sides.
    """
    out = {"first_second": (list(range(m // 2)), list(range(m // 2, 2 * (m // 2)))), "even_odd": (list(range(0, m, 2)), list(range(1, m, 2)))}
    if blocks and blocks > 1 and blocks % 2 == 0:
        out["by_block"] = ([i for i in range(m) if i % blocks < blocks // 2], [i for i in range(m) if i % blocks >= blocks // 2])
    return out
