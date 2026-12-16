#!/usr/bin/env python
"""What the plateau-state generation studies hold beyond their per-pool reports. Offline: no model, no GPU, no oracle call.

Experiments 3B and 3C of the search bottleneck investigation
(``crossed_generation.py``, docs/BOTTLENECK.md) generated from fixed seed
panels and scored every candidate. Their reports describe each pool. This
reads the same attempts and the same labels and looks across the pools:

1. **Replays.** Block ``k`` has the same decoding seeds in every combination,
   so a seed that sits at the same position in two panels is generated from
   twice. How many attempts of such seeds are identical in both.
2. **Seed classes.** Per combination, what the seeds of each class produced:
   the elite seeds the runner's panel also holds (at the same position, or at
   another), the other elite seeds, and the seeds of lower fitness.
3. **Climbers.** The candidates of a lower-fitness seed that are fitter than
   it: how far they climb, and what the ones that reach the incumbent are.
4. **The sequences above the incumbent**, once each over both studies: the
   seed, the substitutions, and the motif they complete.
5. **Seed structure.** For the elite seeds of every panel, and for every
   elite sequence of each arm's archive, the substitutions that would put the
   last missing element of a motif in place without taking an element from
   another motif, and how many of them the model wrote one substitution from
   a seed. An elite sequence without one has no fitter single substitution.
6. **Rates.** Sequences above the incumbent per generation attempt for bodies
   of attempts that are not replays of each other, with exact intervals, and
   the comparison with uniform mutation per scored candidate.

    python scripts/generation_synthesis.py --config configs/diagnostics/NAME.json --check
    python scripts/generation_synthesis.py --config configs/diagnostics/NAME.json --out-dir results/marge/NEW_FOLDER
    python scripts/generation_synthesis.py --config configs/diagnostics/NAME.json --out-dir results/marge/FOLDER --report-only

**Strictly offline.** Motif-level information is read here (part 5 and the
description of the sequences in part 4). It stays in this script's result
folder: nothing here is read by a run, the search or the ES code
(``tests/test_bottleneck_diagnostics.py``). Every fitness used is a label
that exists; the structure of part 5 says nothing about feasibility.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import crossed_generation as cg  # noqa: E402
from diagnostics_common import FAMILY_STEP, family_labels, hamming_matrix, load_arm  # noqa: E402
from landscape_diagnostics import alignments  # noqa: E402
from plateau_seed_panels import load_panels  # noqa: E402
from score_unselected_pools import git_state, level, read_json, read_jsonl, recorded, sha256  # noqa: E402
from seed_policy_panels import ancestry, lineage_of  # noqa: E402

RECORD, REPORT = "synthesis.json", "report.md"
CONFIG_KEYS = {"name", "purpose", "approval", "studies", "runner_panels", "landscape_followup", "mutation_baseline", "incumbent_fitness", "confidence", "round_attempts"}
SAME, MOVED, OTHER, LOWER = ("elite, the runner's seed at its position", "elite, a seed of the runner's panel at another position", "elite, not in the runner's panel",
                             "lower fitness")
ELITE = (SAME, MOVED, OTHER)
ARM_TITLES = {"marge": "MargE", "frozen": "Frozen SFT"}
COMMON_BLOCKS = 12  # every combination of both studies has the greedy trajectory and blocks 1 to 12


def load_config(path: Path) -> dict:
    config = read_json(path)
    if set(config) != CONFIG_KEYS:
        raise SystemExit(f"the configuration must have exactly the fields {sorted(CONFIG_KEYS)}")
    return config


# ------------------------------------------------------------------ exact intervals and tests (no SciPy: it is not a requirement of the project)


def poisson_cdf(k: int, mu: float) -> float:
    if k < 0:
        return 0.0
    term = total = math.exp(-mu)
    for i in range(1, k + 1):
        term *= mu / i
        total += term
    return min(total, 1.0)


def solve(f, lo: float, hi: float) -> float:
    """The root of a function that is positive at ``lo`` and negative at ``hi``."""
    for _ in range(200):
        mid = (lo + hi) / 2
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def poisson_interval(k: int, confidence: float = 0.95) -> tuple[float, float]:
    """The exact (Garwood) interval for the mean of a Poisson count."""
    a = (1 - confidence) / 2
    top = k + 10 * math.sqrt(k + 1) + 20
    lower = 0.0 if k == 0 else solve(lambda mu: a - (1 - poisson_cdf(k - 1, mu)), 0.0, top)
    return lower, solve(lambda mu: poisson_cdf(k, mu) - a, 0.0, top)


def binomial_pmf(k: int, n: int, p: float) -> float:
    return math.comb(n, k) * p**k * (1 - p) ** (n - k)


def binomial_two_sided(k: int, n: int, p: float) -> float:
    """Exact two-sided p-value: the total probability of the outcomes no more likely than the observed one."""
    observed = binomial_pmf(k, n, p)
    return min(1.0, sum(q for q in (binomial_pmf(i, n, p) for i in range(n + 1)) if q <= observed * (1 + 1e-9)))


def clopper_pearson(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    a = (1 - confidence) / 2
    tail_up = lambda p: sum(binomial_pmf(i, n, p) for i in range(k, n + 1))  # noqa: E731
    tail_down = lambda p: sum(binomial_pmf(i, n, p) for i in range(0, k + 1))  # noqa: E731
    lower = 0.0 if k == 0 else solve(lambda p: a - tail_up(p), 0.0, 1.0)
    upper = 1.0 if k == n else solve(lambda p: tail_down(p) - a, 0.0, 1.0)
    return lower, upper


def compare_rates(k1: int, n1: float, k2: int, n2: float, confidence: float = 0.95) -> dict:
    """Two Poisson counts with exposures ``n1`` and ``n2``: the ratio of the rates, its exact conditional interval, and the exact test of equal rates."""
    total = k1 + k2
    out = {"first": {"count": k1, "exposure": n1}, "second": {"count": k2, "exposure": n2}, "rate_ratio": (k1 / n1) / (k2 / n2) if k2 else None,
           "rate_ratio_interval": None, "p_value_equal_rates": None}
    if total:
        lo, hi = clopper_pearson(k1, total, confidence)
        odds = lambda p: None if p >= 1.0 else p / (1 - p) * n2 / n1  # noqa: E731
        out["rate_ratio_interval"] = [odds(lo), odds(hi)]
        out["p_value_equal_rates"] = binomial_two_sided(k1, total, n1 / (n1 + n2))
    return out


def rate(k: int, attempts: int, confidence: float, round_attempts: int) -> dict:
    lo, hi = poisson_interval(k, confidence)
    per = lambda x: 1e5 * x / attempts if attempts else None  # noqa: E731
    expected = k * round_attempts / attempts if attempts else None
    return {"count": k, "attempts": attempts, "per_100000_attempts": per(k), "interval_per_100000_attempts": [per(lo), per(hi)],
            "expected_in_a_round": expected, "interval_in_a_round": [lo * round_attempts / attempts, hi * round_attempts / attempts] if attempts else None,
            "probability_of_at_least_one_in_a_round": 1 - math.exp(-expected) if attempts else None}


# ------------------------------------------------------------------ seeds


def seed_classes(seeds: list[tuple], fitness: list[float], runner: list[tuple], incumbent: float) -> list[str]:
    """The class of each seed of a panel against the runner's panel of the same arm."""
    held = set(runner)
    out = []
    for j, (s, f) in enumerate(zip(seeds, fitness)):
        if f != incumbent:
            out.append(f"{LOWER}, {level(f)}")
        elif j < len(runner) and runner[j] == s:
            out.append(SAME)
        else:
            out.append(MOVED if s in held else OTHER)
    return out


def completions(instance, sequence) -> list[dict]:
    """The substitutions that put the last missing element of a motif in place, at each of its best placements.

    ``free``: afterwards no other motif has fewer elements in place, so the
    product of the motif fractions is higher. Structure only: whether the
    mutant is feasible is not looked at.
    """
    k = instance.config.motif_length
    x = np.asarray(sequence, dtype=np.int64)
    before = alignments(instance, x)
    out: dict[tuple, dict] = {}
    for m, a in enumerate(before):
        if a["matched"] != k - 1:
            continue
        for place in a["alignments"]:
            (miss,) = place["missing"]
            key = (miss["position"], miss["needs"])
            if key in out:
                continue
            y = x.copy()
            y[miss["position"]] = miss["needs"]
            after = alignments(instance, y)
            out[key] = {"motif": m + 1, "position": miss["position"], "state": miss["needs"],
                        "free": all(after[j]["matched"] >= before[j]["matched"] for j in range(len(before)) if j != m)}
    return list(out.values())


def panel_structure(instance, seeds: list[tuple], fitness: list[float], incumbent: float) -> dict:
    """Per elite seed of a panel, its free completing substitutions."""
    free = {j: {(c["position"], c["state"]) for c in completions(instance, s) if c["free"]} for j, (s, f) in enumerate(zip(seeds, fitness)) if f == incumbent}
    counts = Counter(c for cs in free.values() for c in cs)
    return {"free": free, "summary": {"elite_seeds": len(free), "seeds_with_a_free_completion": sum(bool(cs) for cs in free.values()),
                                      "free_completions": sum(len(cs) for cs in free.values()),
                                      "by_position_and_state": [{"position": p, "state": s, "seeds": n} for (p, s), n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]}}


def archive_structure(instance, elite: list[tuple], runner: list[tuple]) -> dict:
    """Every elite sequence of an arm's archive: its family, its motif elements, its free completing substitutions."""
    family = family_labels(hamming_matrix(elite) <= int(FAMILY_STEP * len(elite[0])))
    sizes = Counter(family.tolist())
    largest = sizes.most_common(1)[0][0]
    free = {s: {(c["position"], c["state"]) for c in completions(instance, s) if c["free"]} for s in elite}
    counts = Counter(c for cs in free.values() for c in cs)
    x_runner = np.array(runner, dtype=np.int16)
    distance = {s: int((x_runner != np.array(s, dtype=np.int16)).sum(axis=1).min()) for s in elite}
    having = [s for s in elite if free[s]]
    in_largest = dict(zip(elite, (family == largest).tolist()))
    patterns = Counter(", ".join(str(a["matched"]) for a in alignments(instance, s)) for s in elite)
    return {"family": in_largest, "distance": distance,
            "summary": {"elite_sequences": len(elite), "families": len(sizes), "largest_family": sizes[largest], "motif_elements": dict(patterns),
                        "with_a_free_completion": len(having), "free_completions": sum(len(free[s]) for s in having),
                        "by_position_and_state": [{"position": p, "state": s, "sequences": n} for (p, s), n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))],
                        "with_a_free_completion_in_the_runner_s_panel": sum(s in set(runner) for s in having),
                        "with_a_free_completion_in_the_largest_family": sum(in_largest[s] for s in having),
                        "hamming_to_the_nearest_seed_of_the_runner_s_panel": {"all_elite_sequences": spread(list(distance.values())),
                                                                               "those_with_a_free_completion": spread([distance[s] for s in having])}}}


def attempt_key(o: dict) -> tuple:
    return (o["arm"], o["mode"], o["seed_index"], o["depth"], o["candidate"])


def attempt_value(o: dict):
    return tuple(o["sequence"]) if o["parsed"] else ("unparsed", o.get("text"))


def replay(reference: dict, attempts: dict, positions: set[int]) -> dict:
    """How many attempts from the seeds at ``positions`` are the same in two combinations (same arm, mode, seed, depth and sample)."""
    keys = [k for k in attempts if k[2] in positions and k in reference]
    return {"seeds": len(positions), "attempts_compared": len(keys), "identical": sum(attempts[k] == reference[k] for k in keys)}


# ------------------------------------------------------------------ one combination


def spread(values: list) -> "dict | None":
    return {"min": int(min(values)), "median": float(np.median(values)), "max": int(max(values))} if values else None


def analyze_combination(instance, occurrences: list[dict], panel: dict, classes: list[str], labels: dict, arm: dict, structure: dict, incumbent: float, percentiles: dict,
                        has_free: "dict | None" = None) -> dict:
    """``occurrences``: every attempt of the combination. ``arm``: ``known`` (the arm's own labels), ``elite`` (array), ``parent`` and ``root`` (lineages).

    ``has_free`` caches, per sequence at the incumbent's fitness, whether it has a free completing substitution (shared between combinations).
    """
    has_free = {} if has_free is None else has_free

    def exit_capable(s: tuple) -> bool:
        if s not in has_free:
            has_free[s] = any(c["free"] for c in completions(instance, s))
        return has_free[s]

    seeds, fitness = panel["seeds"], np.array(panel["fitness"], dtype=np.float64)
    x_seeds = np.array(seeds, dtype=np.int16)
    n = len(seeds)
    attempts, parsed = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)
    pool: dict[tuple, dict] = {}
    singles: set[tuple] = set()
    for o in occurrences:
        j = o["seed_index"]
        attempts[j] += 1
        if not o["parsed"]:
            continue
        parsed[j] += 1
        s = tuple(o["sequence"])
        e = pool.setdefault(s, {"seeds": set(), "arms": set(), "modes": set(), "depths": set(), "times": 0})
        e["seeds"].add(j), e["arms"].add(o["arm"]), e["modes"].add(o["mode"]), e["depths"].add(o["depth"])
        e["times"] += 1
        if o["hamming_to_seed"] == 1:
            p = int(np.flatnonzero(x_seeds[j] != np.array(s, dtype=np.int16))[0])
            singles.add((j, p, s[p]))

    order = list(dict.fromkeys(classes))
    members = {c: {j for j in range(n) if classes[j] == c} for c in order}
    rows = {c: {"seeds": len(members[c]), "attempts": int(attempts[list(members[c])].sum()), "parsed": int(parsed[list(members[c])].sum()), "distinct": 0, "feasible": 0,
                "fitter_than_its_seed": 0, "at_the_incumbent": 0, "at_the_incumbent_with_a_free_completion": 0, "above_the_incumbent": 0, "best_fitness": None} for c in order}
    improved_seeds = {c: set() for c in order}
    transitions: Counter = Counter()
    reached, discoveries = [], []
    block_of = lambda name: 0 if name == "greedy" else int(name[5:])  # noqa: E731
    new_by_block: Counter = Counter()
    for s, e in pool.items():
        y = labels[s]
        new_by_block[min(block_of(a) for a in e["arms"])] += 1
        for c in order:
            mine = e["seeds"] & members[c]
            if not mine:
                continue
            r = rows[c]
            r["distinct"] += 1
            if y is None:
                continue
            r["feasible"] += 1
            r["best_fitness"] = y if r["best_fitness"] is None else max(r["best_fitness"], y)
            r["at_the_incumbent"] += int(y == incumbent)
            r["at_the_incumbent_with_a_free_completion"] += int(y == incumbent and exit_capable(s))
            r["above_the_incumbent"] += int(y > incumbent)
            r["fitter_than_its_seed"] += int(y > fitness[list(mine)].max())  # against the fittest seed of the class it was reached from
            improved_seeds[c] |= {j for j in mine if y > fitness[j]}
        if y is None:
            continue
        xs = np.array(s, dtype=np.int16)
        lower = [j for j in e["seeds"] if fitness[j] < incumbent]
        if lower and y > fitness[lower].max():
            j = max(lower, key=lambda j: (fitness[j], -j))
            transitions[(level(fitness[j]), level(y))] += 1
            if y >= incumbent:
                reached.append({"fitness": y, "new_to_the_arm": s not in arm["known"], "free_completion": y == incumbent and exit_capable(s),
                                "hamming_to_seed": int((x_seeds[lower] != xs).sum(axis=1).min()),
                                "nearest_elite": int((arm["elite"] != xs).sum(axis=1).min()),
                                "seed_of_the_incumbent_s_lineage": any(lineage_of(arm["parent"], seeds[i]) == arm["root"] for i in lower)})
        if y > incumbent:
            j = min(e["seeds"], key=lambda j: (int((x_seeds[j] != xs).sum()), j))
            changed = [int(p) for p in np.flatnonzero(x_seeds[j] != xs)]
            before, after = alignments(instance, seeds[j]), alignments(instance, s)
            discoveries.append({
                "sequence": list(s), "fitness": y, "seed_index": j, "seed_class": classes[j], "seed_fitness": float(fitness[j]), "hamming_to_seed": len(changed),
                "substitutions": [{"position": p, "from": int(x_seeds[j][p]), "to": int(xs[p])} for p in changed],
                "motif_elements_of_the_seed": [a["matched"] for a in before], "motif_elements": [a["matched"] for a in after],
                "motifs_completed": [m + 1 for m, (a, b) in enumerate(zip(before, after)) if b["presence"] == 1.0 > a["presence"]],
                "free_completions_of_the_seed_it_holds": [{"position": p, "state": t} for (p, t) in sorted(structure["free"].get(j, ())) if xs[p] == t],
                "arms": sorted(e["arms"]), "modes": sorted(e["modes"]), "depths": sorted(e["depths"]), "times_generated": e["times"], "new_to_the_arm": s not in arm["known"],
                "likelihood_percentile": percentiles.get(s)})
    for c in order:
        rows[c]["seeds_with_a_fitter_candidate"] = len(improved_seeds[c])

    elite = {j for j in range(n) if fitness[j] == incumbent}
    elite_singles = {t for t in singles if t[0] in elite}
    hits = [(j, p, t) for (j, p, t) in sorted(elite_singles) if (p, t) in structure["free"].get(j, ())]
    hit_levels = Counter()
    for j, p, t in hits:
        mutant = list(seeds[j])
        mutant[p] = t
        hit_levels[level(labels[tuple(mutant)])] += 1
    possible = len(elite) * instance.config.dim * (instance.config.num_states - 1)
    free_total = structure["summary"]["free_completions"]
    free_positions = {j: {p for (p, _) in structure["free"].get(j, ())} for j in elite}
    at_position = sum(p in free_positions[j] for (j, p, _) in elite_singles)
    position_count = sum(len(ps) for ps in free_positions.values())
    blocks = sorted(k for k in new_by_block if k > 0)
    return {
        "attempts": int(attempts.sum()), "parsed": int(parsed.sum()), "distinct": len(pool), "seed_classes": rows,
        "lower_fitness_seeds": {"seeds": int((fitness < incumbent).sum()), "of_the_incumbent_s_lineage": sum(lineage_of(arm["parent"], seeds[j]) == arm["root"] for j in range(n) if fitness[j] < incumbent),
                                "climbs": [{"seed_fitness": a, "candidate_fitness": b, "candidates": c} for (a, b), c in sorted(transitions.items(), key=lambda kv: (float(kv[0][0]), float(kv[0][1])))],
                                "reaching_the_incumbent_or_more": {
                                    "candidates": len(reached), "above_the_incumbent": sum(r["fitness"] > incumbent for r in reached), "new_to_the_arm": sum(r["new_to_the_arm"] for r in reached),
                                    "from_a_seed_of_the_incumbent_s_lineage": sum(r["seed_of_the_incumbent_s_lineage"] for r in reached),
                                    "at_the_incumbent_with_a_free_completion": sum(r["free_completion"] for r in reached),
                                    "hamming_to_seed": spread([r["hamming_to_seed"] for r in reached]), "hamming_to_the_nearest_elite_sequence_of_the_arm": spread([r["nearest_elite"] for r in reached])}},
        "discoveries": sorted(discoveries, key=lambda d: (d["arms"], d["sequence"])),
        "single_substitutions_of_elite_seeds": {"distinct": len(elite_singles), "possible": possible, "free_completions_of_the_panel": free_total, "free_completions_generated": len(hits),
                                                "expected_if_uniform": len(elite_singles) * free_total / possible if possible else None, "labels_of_those_generated": dict(hit_levels),
                                                "at_the_position_of_a_free_completion": at_position,
                                                "at_such_a_position_expected_if_uniform": len(elite_singles) * position_count / (len(elite) * instance.config.dim) if elite else None,
                                                "generated_by_position_and_state": [{"position": p, "state": t, "seeds": c} for (p, t), c in sorted(Counter((p, t) for _, p, t in hits).items())]},
        "new_distinct_candidates": {"first_block": new_by_block[blocks[0]], "last_block": new_by_block[blocks[-1]], "blocks": len(blocks)},
        "_seeds_of": {s: e["seeds"] for s, e in pool.items() if labels[s] is not None and labels[s] > incumbent}, "_attempts": attempts, "_classes": classes,
        "_common": {"attempts": sum(block_of(o["arm"]) <= COMMON_BLOCKS for o in occurrences),
                    "above": sum(labels[s] is not None and labels[s] > incumbent and min(block_of(a) for a in e["arms"]) <= COMMON_BLOCKS for s, e in pool.items())},
    }


# ------------------------------------------------------------------ the study


def inputs(config: dict) -> dict:
    """The files the configuration pins, verified. No model, no oracle."""
    studies = []
    for spec in config["studies"]:
        folder = (ROOT / spec["folder"]).resolve()
        if sha256(folder / cg.SCORING) != spec["scoring_sha256"] or sha256(folder / cg.SUMMARY) != spec["summary_sha256"]:
            raise SystemExit(f"{spec['folder']} is not the scored and summarized study the configuration pins")
        study = cg.load_config(ROOT / spec["config"])
        if study["name"] != read_json(folder / cg.SCORING)["study"] or study["incumbent_fitness"] != config["incumbent_fitness"]:
            raise SystemExit(f"{spec['config']} is not the configuration of {spec['folder']}, or has another incumbent")
        studies.append({"config": study, "folder": folder, "name": study["name"]})
    for key, name in (("landscape_followup", "followup.json"), ("mutation_baseline", "mutation.json")):
        if sha256(ROOT / config[key]["folder"] / name) != config[key]["sha256"]:
            raise SystemExit(f"{config[key]['folder']} is not the result the configuration pins")
    runner = load_panels(config["runner_panels"]["folder"], config["runner_panels"]["sha256"])
    return {"studies": studies, "runner": runner}


def check(config: dict) -> dict:
    found = inputs(config)
    return {"name": config["name"], "approved": config["approval"]["approved"], "needs_a_gpu": False, "oracle_evaluations": 0,
            "studies": {s["name"]: list(s["config"]["combinations"]) for s in found["studies"]}, "runner_panels": {k: v["sha256"] for k, v in found["runner"].items()}}


def analyze(config: dict) -> dict:
    from llome_es.oracle import load_f2

    instance = load_f2()
    found = inputs(config)
    runner, incumbent, confidence = found["runner"], config["incumbent_fitness"], config["confidence"]
    arms: dict[str, dict] = {}
    structures: dict[str, dict] = {}
    combos: dict[str, dict] = {}
    references: dict[tuple, dict] = {}  # (model, arm) -> the attempts of the combination that generated from the runner's panel with that model
    has_free: dict[tuple, bool] = {}
    hashes = {}
    for study in found["studies"]:
        cfg, folder = study["config"], study["folder"]
        for name, spec in cfg["arms"].items():
            if name not in arms:
                run = load_arm({k: v for k, v in spec.items() if k != "diagnostic"}, rounds=[])
                elite = sorted(s for s, (f, _) in run["known"].items() if f == incumbent)
                parent = ancestry(run)
                roots = {lineage_of(parent, s) for s in elite}
                if len(roots) != 1 or any(run["known"].get(s, (None,))[0] != incumbent for s in runner[name]["seeds"]):
                    raise SystemExit(f"{name}: the elite is not one lineage, or the runner's panel is not at the incumbent")
                arms[name] = {"known": run["known"], "elite": np.array(elite, dtype=np.int16), "parent": parent, "root": roots.pop(), "run": run["run"], "hashes": run["hashes"],
                              "archive": archive_structure(instance, elite, runner[name]["seeds"])}
                hashes[name] = (run["run_dir"], run["hashes"])
        scoring = read_json(folder / cg.SCORING)
        if sha256(folder / cg.LABELS) != scoring["labels_sha256"]:
            raise SystemExit(f"the labels of {study['name']} are not the ones its scoring recorded")
        labels = {tuple(r["sequence"]): r["raw_score"] for r in read_jsonl(folder / cg.LABELS)}
        summary = read_json(folder / cg.SUMMARY)
        panels = load_panels(cfg["panels"]["folder"], cfg["panels"]["sha256"])
        for name, c in cfg["combinations"].items():
            arm_name, panel = cg.arm_of(cfg, name), panels[c["panel"]]
            if c["panel"] not in structures:
                structures[c["panel"]] = panel_structure(instance, panel["seeds"], panel["fitness"], incumbent)
                archive = arms[arm_name]["archive"]
                mine = [s for s, f in zip(panel["seeds"], panel["fitness"]) if f == incumbent]
                structures[c["panel"]]["summary"] |= {"arm": arm_name, "elite_seeds_in_the_largest_family_of_the_arm_s_elite": sum(archive["family"][s] for s in mine),
                                                      "hamming_to_the_nearest_seed_of_the_runner_s_panel": spread([archive["distance"][s] for s in mine])}
            classes = seed_classes(panel["seeds"], panel["fitness"], runner[arm_name]["seeds"], incumbent)
            loaded = cg.load_combination(cfg, folder, name)
            occurrences = [o for a in cg.arms_of(cfg, name) for o in loaded["occurrences"][a]]
            del loaded
            attempts = {attempt_key(o): attempt_value(o) for o in occurrences}
            is_reference = panel["seeds"] == runner[arm_name]["seeds"]
            reference = None if is_reference else references.get((c["model"], arm_name))
            same = {j for j, k in enumerate(classes) if k == SAME}
            replayed = replay(reference, attempts, same) if reference is not None and same else None
            if is_reference:
                references[(c["model"], arm_name)] = attempts
            percentiles = {tuple(d["sequence"]): d["likelihood_percentile"] for d in summary["combinations"][name]["pools"][-1]["discoveries"]}
            result = analyze_combination(instance, occurrences, panel, classes, labels, arms[arm_name], structures[c["panel"]], incumbent, percentiles, has_free)
            if result["distinct"] != summary["combinations"][name]["pools"][-1]["distinct"] or len(result["discoveries"]) != summary["combinations"][name]["pools"][-1]["above_the_incumbent"]:
                raise SystemExit(f"{name}: the pool rebuilt here is not the one the study's summary describes")
            combos[name] = {"study": study["name"], "model": c["model"], "model_title": cfg["models"][c["model"]]["title"], "arm": arm_name, "panel": c["panel"],
                            "panel_title": c.get("panel_title") or f"{ARM_TITLES.get(c['panel'], c['panel'])}, the runner's top {len(panel['seeds'])}",
                            "generates_from_the_runner_s_panel": is_reference, "replay": replayed,
                            "is_a_replay_for_its_seeds_at_the_runner_s_positions": bool(replayed and replayed["identical"] == replayed["attempts_compared"] > 0), **result}
            del occurrences, attempts
    for run_dir, recorded_hashes in hashes.values():
        if sha256(run_dir / "oracle_ledger.jsonl") != recorded_hashes["ledger_sha256"] or sha256(run_dir / "run.json") != recorded_hashes["run_json_sha256"]:
            raise RuntimeError("a run's record or ledger changed while the study ran")

    # bodies of attempts that are not replays of each other, by model, arm and kind of seed
    bodies: dict[tuple, dict] = {}
    for name, c in combos.items():
        for kind, wanted in (("elite seeds", lambda k: k in ELITE), ("lower-fitness seeds", lambda k: k.startswith(LOWER))):
            js = {j for j, k in enumerate(c["_classes"]) if wanted(k) and not (k == SAME and c["is_a_replay_for_its_seeds_at_the_runner_s_positions"])}
            if not js:
                continue
            body = bodies.setdefault((c["model"], c["arm"], kind), {"model": c["model_title"], "seeds_of": ARM_TITLES[c["arm"]], "kind": kind, "combinations": [], "attempts": 0, "found": set()})
            body["combinations"].append(name)
            body["attempts"] += int(c["_attempts"][list(js)].sum())
            body["found"] |= {s for s, seeds in c["_seeds_of"].items() if seeds & js}
    rates = [{k: v for k, v in b.items() if k != "found"} | {"above_the_incumbent": rate(len(b["found"]), b["attempts"], confidence, config["round_attempts"])} for b in bodies.values()]
    body = lambda model, arm, kind: bodies.get((model, arm, kind))  # noqa: E731

    def versus(label: str, first: "dict | None", second: "dict | None") -> "dict | None":
        if first is None or second is None:
            return None
        return {"comparison": label, "unit": "generation attempts", **compare_rates(len(first["found"]), first["attempts"], len(second["found"]), second["attempts"], confidence)}

    comparisons = [c for c in (
        versus("elite seeds: the frozen arm's with the SFT adapter against the MargE arm's with the MargE adapter", body("sft", "frozen", "elite seeds"), body("marge10", "marge", "elite seeds")),
        versus("the frozen arm's seeds with the SFT adapter: elite against lower-fitness", body("sft", "frozen", "elite seeds"), body("sft", "frozen", "lower-fitness seeds")),
        versus("the MargE arm's seeds with the MargE adapter: elite against lower-fitness", body("marge10", "marge", "elite seeds"), body("marge10", "marge", "lower-fitness seeds")),
    ) if c is not None]
    for arm_name in arms:  # the two models on the same panel: the blocks both have, which use the same decoding seeds
        models = sorted((c for c in combos.values() if c["generates_from_the_runner_s_panel"] and c["arm"] == arm_name), key=lambda c: -c["_common"]["above"])
        if len(models) == 2:
            first, second = models
            comparisons.append({"comparison": f"{ARM_TITLES[arm_name]} runner's panel, the blocks both models have: the {first['model_title']} against the {second['model_title']}",
                                "unit": "generation attempts", **compare_rates(first["_common"]["above"], first["_common"]["attempts"], second["_common"]["above"], second["_common"]["attempts"], confidence)})
    mutation = read_json(ROOT / config["mutation_baseline"]["folder"] / "mutation.json")
    for name, c in combos.items():
        if not (c["generates_from_the_runner_s_panel"] and c["model"] == {"marge": "marge10", "frozen": "sft"}[c["arm"]]):
            continue  # each arm's own model on the runner's panel: the panel the mutation baseline started from
        for condition in mutation["conditions"]:
            if condition["panel"] != c["arm"]:
                continue
            found_by_mutation = sum(r["above_the_incumbent"] for r in condition["replications"])
            scored = sum(r["new_evaluations"] for r in condition["replications"])
            comparisons.append({"comparison": f"{ARM_TITLES[c['arm']]} runner's panel: uniform substitutions at Hamming distance {condition['distance']} against the model's candidates ({name})",
                                "unit": "scored candidates", **compare_rates(found_by_mutation, scored, len(c["discoveries"]), c["distinct"], confidence)})

    followup = read_json(ROOT / config["landscape_followup"]["folder"] / "followup.json")["single_substitutions"]["panel"]
    titles = {c["panel"]: c["panel_title"] for c in combos.values()}
    structure = {}
    for panel, s in structures.items():
        structure[panel] = {"title": titles[panel], **s["summary"]}
        if panel in followup:  # the runner's panels: every single substitution of every seed was scored in the landscape follow-up
            structure[panel]["scored_single_substitutions"] = {"fitter": followup[panel]["outcomes"]["fitter"], "seeds_with_a_fitter_substitution": followup[panel]["sequences_with_a_fitter_substitution"],
                                                               "fitter_by_position_and_state": followup[panel]["fitter_by_position_and_state"]}

    distinct: dict[tuple, dict] = {}
    for name, c in combos.items():
        for d in c["discoveries"]:
            entry = distinct.setdefault(tuple(d["sequence"]), {**{k: d[k] for k in ("sequence", "fitness", "motif_elements", "motifs_completed")}, "found_by": []})
            entry["found_by"].append({"combination": name, **{k: d[k] for k in ("seed_index", "seed_class", "seed_fitness", "hamming_to_seed", "substitutions", "motif_elements_of_the_seed",
                                                                                 "free_completions_of_the_seed_it_holds", "arms", "modes", "depths", "times_generated", "likelihood_percentile")}})
    for c in combos.values():
        for key in [k for k in c if k.startswith("_")]:
            del c[key]
    return {"incumbent_fitness": incumbent, "confidence": confidence, "round_attempts": config["round_attempts"],
            "instance": {"motifs": instance.config.num_motifs, "motif_length": instance.config.motif_length, "quantization": instance.config.quantization or instance.config.motif_length},
            "combinations": combos, "seed_structure": structure, "elite_archives": {name: a["archive"]["summary"] for name, a in arms.items()},
            "sequences_above_the_incumbent": sorted(distinct.values(), key=lambda d: (d["found_by"][0]["combination"], d["sequence"])), "rates": rates, "comparisons": comparisons,
            "sources": {"runs": {name: {"run": a["run"], **a["hashes"]} for name, a in arms.items()}, "studies": config["studies"], "runner_panels": config["runner_panels"],
                        "landscape_followup": config["landscape_followup"], "mutation_baseline": config["mutation_baseline"]}}


def run(config: dict, out_dir: Path) -> int:
    if not config["approval"]["approved"]:
        raise SystemExit(f"configuration {config['name']} is not approved")
    out_dir = out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{recorded(out_dir)} must be a new folder")
    record = {"study": config["name"], "purpose": config["purpose"], "approval": config["approval"], "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "git": git_state(), "device": "cpu", "model_loaded": False, "oracle_evaluations": 0, **analyze(config)}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / RECORD).write_text(json.dumps(record, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    (out_dir / REPORT).write_text(render(record) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {recorded(out_dir / REPORT)}")
    return 0


# ------------------------------------------------------------------ report


def pct(x, digits: int = 1) -> str:
    return "" if x is None else f"{100 * x:.{digits}f}%"


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]


def interval(values, digits: int = 1) -> str:
    return "" if values is None else f"{values[0]:.{digits}f} to " + ("no upper limit" if values[1] is None else f"{values[1]:.{digits}f}")


def render(r: dict) -> str:
    inc = r["incumbent_fitness"]
    title = lambda c: f"{c['model_title']} on {c['panel_title']}"  # noqa: E731
    combos = r["combinations"]
    lines = [f"# The plateau-state generation studies, across their pools: `{r['study']}`", "",
             f"{r['created_utc']}, commit `{(r['git']['commit'] or 'unknown')[:7]}`{' (modified tree)' if r['git']['dirty'] else ''}. CPU, no model, no oracle call: every fitness below is a "
             "label the studies' own ledgers hold. An offline diagnostic; nothing here enters an archive or chooses a seed.", "", r["purpose"], "",
             f"The incumbent is {inc:.6g}. *Above the incumbent* counts distinct sequences fitter than it. A *seed class* is a seed's relation to the runner's top-64 panel of the same "
             "arm. A candidate reached from seeds of two classes is counted in both.", "", "## 1. Replays", "",
             "Block k has the same decoding seeds in every combination. Where a panel holds a seed of the runner's panel at the same position, the same model generated from it twice:", ""]
    rows = [[title(c), c["replay"]["seeds"], f"{c['replay']['attempts_compared']:,}", f"{c['replay']['identical']:,}", pct(c["replay"]["identical"] / c["replay"]["attempts_compared"])]
            for c in combos.values() if c["replay"]]
    lines += table(["Combination", "Seeds at the runner's positions", "Attempts compared", "Identical", "Share"], rows) + [""]
    lines += ["Attempts that are identical add no information: for those seeds the combination repeats what the runner's panel gave. Section 6 leaves them out.", "",
              "## 2. What each class of seeds produced", ""]
    rows = []
    for c in combos.values():
        for k, s in c["seed_classes"].items():
            rows.append([title(c), k, s["seeds"], f"{s['attempts']:,}", pct(s["parsed"] / s["attempts"]), f"{s['distinct']:,}", pct(s["feasible"] / s["distinct"] if s["distinct"] else None),
                         f"{s['fitter_than_its_seed']:,} ({s['seeds_with_a_fitter_candidate']})", f"{s['at_the_incumbent']:,}", f"{s['at_the_incumbent_with_a_free_completion']:,}",
                         s["above_the_incumbent"],
                         "" if s["best_fitness"] is None else f"{s['best_fitness']:.6g}"])
    lines += table(["Combination", "Seed class", "Seeds", "Attempts", "Parsed", "Distinct candidates", "Feasible", "Fitter than their seed (number of seeds with one)", "At the incumbent",
                    "Of those, with a free completion (section 5)", "Above the incumbent", "Best fitness"], rows) + [""]
    lines += ["## 3. Lower-fitness seeds: how far their candidates climb", "",
              "A candidate is counted against the fittest lower-fitness seed it was reached from. Reaching the incumbent's fitness is not frontier expansion; it is listed to show "
              "whether a lower seed moves at all within one round of generation.", ""]
    rows, detail = [], []
    for c in combos.values():
        low = c["lower_fitness_seeds"]
        if not low["seeds"]:
            continue
        rows += [[title(c), x["seed_fitness"], x["candidate_fitness"], x["candidates"]] for x in low["climbs"]]
        q = low["reaching_the_incumbent_or_more"]
        h, e = q["hamming_to_seed"], q["hamming_to_the_nearest_elite_sequence_of_the_arm"]
        detail.append([title(c), low["seeds"], low["of_the_incumbent_s_lineage"], q["candidates"], q["above_the_incumbent"], q["at_the_incumbent_with_a_free_completion"], q["new_to_the_arm"],
                       q["from_a_seed_of_the_incumbent_s_lineage"],
                       "" if h is None else f"{h['min']} / {h['median']:g} / {h['max']}", "" if e is None else f"{e['min']} / {e['median']:g} / {e['max']}"])
    lines += table(["Combination", "Seed fitness", "Candidate fitness", "Distinct candidates"], rows) + [""]
    lines += table(["Combination", "Lower-fitness seeds", "Of the incumbent's lineage", "Candidates at the incumbent or above", "Above the incumbent",
                    "At the incumbent with a free completion (section 5)", "New to the arm",
                    "From a seed of the incumbent's lineage", "Hamming distance to the seed (min / median / max)", "To the nearest elite sequence of the arm (min / median / max)"], detail) + [""]
    lines += ["## 4. The sequences above the incumbent", "",
              f"{len(r['sequences_above_the_incumbent'])} distinct sequences over both studies. *Motif elements*: for each of the motifs, how many of its elements are in place, in the "
              "seed and in the sequence. *Free completion held*: a substitution of section 5 that the sequence carries.", ""]
    rows = []
    for d in r["sequences_above_the_incumbent"]:
        for f in d["found_by"]:
            rows.append([f"{d['fitness']:.6g}", title(combos[f["combination"]]), f["seed_class"], f"{f['seed_fitness']:.6g}", f["hamming_to_seed"],
                         "; ".join(f"{s['from']} to {s['to']} at {s['position']}" for s in f["substitutions"]),
                         f"{', '.join(map(str, f['motif_elements_of_the_seed']))} to {', '.join(map(str, d['motif_elements']))}",
                         "; ".join(f"state {s['state']} at {s['position']}" for s in f["free_completions_of_the_seed_it_holds"]) or "none",
                         ", ".join(f["modes"]), ", ".join(map(str, f["depths"])), ", ".join(f["arms"]), pct(f["likelihood_percentile"])])
    lines += table(["Fitness", "Combination", "Seed class", "Seed fitness", "Hamming distance to the seed", "Substitutions (state to state at position)", "Motif elements, seed to sequence",
                    "Free completion held", "Modes", "Depths", "Arms", "Likelihood percentile"], rows) + [""]
    repeated = [d for d in r["sequences_above_the_incumbent"] if len(d["found_by"]) > 1]
    lines += [f"{len(repeated)} of them {'was' if len(repeated) == 1 else 'were'} found by more than one combination"
              + (": " + "; ".join(", ".join(f["combination"] for f in d["found_by"]) for d in repeated) if repeated else "") + ".", "",
              "## 5. Seed structure: completing substitutions that take nothing from another motif", "",
              "For each elite seed, the substitutions that put the last missing element of a motif in place at one of its best placements and leave every other motif with as many "
              "elements as before (*free*). If such a mutant is feasible it is fitter than the seed. **Structure only: feasibility is not looked at here**, and for the runner's panels the "
              "scored single substitutions of the landscape follow-up show how many are feasible.", "",
              "Every elite sequence of both arms has one motif complete and the others one element short ("
              + "; ".join(f"{ARM_TITLES[a]}: " + ", ".join(f"elements {k} for {v:,}" for k, v in s["motif_elements"].items()) for a, s in r["elite_archives"].items())
              + f"; a motif has {r['instance']['motif_length']} elements). For such a sequence a single substitution raises the fitness only by completing a motif without taking an "
              "element from another: completing one and breaking another leaves the fitness equal or lower. **So an elite sequence without a free completion has no fitter single "
              "substitution, whatever the feasibility**, and one with a free completion has one exactly if that mutant is feasible.", ""]
    rows = []
    for panel, s in r["seed_structure"].items():
        scored = s.get("scored_single_substitutions")
        d = s["hamming_to_the_nearest_seed_of_the_runner_s_panel"]
        rows.append([s["title"], s["elite_seeds"], s["elite_seeds_in_the_largest_family_of_the_arm_s_elite"], f"{d['min']} / {d['median']:g} / {d['max']}", s["seeds_with_a_free_completion"],
                     s["free_completions"],
                     "; ".join(f"state {x['state']} at {x['position']}: {x['seeds']}" for x in s["by_position_and_state"]) or "none",
                     "not scored" if scored is None else f"{scored['fitter']} fitter, for {scored['seeds_with_a_fitter_substitution']} seeds"
                     + (" (" + "; ".join(f"state {x['to']} at {x['position']}: {x['sequences']}" for x in scored["fitter_by_position_and_state"]) + ")" if scored["fitter_by_position_and_state"] else "")])
    lines += table(["Panel", "Elite seeds", "In the largest family of the arm's elite", "Hamming distance to the nearest seed of the runner's panel (min / median / max)",
                    "Seeds with a free completion", "Free completions", "By substitution: seeds", "All single substitutions scored (landscape follow-up)"], rows) + [""]
    lines += ["Every elite sequence of each arm's archive (the arm's own labels), by the same rule. A *family*: sequences linked by chains of steps of at most a quarter of the length.", ""]
    rows = []
    for a, s in r["elite_archives"].items():
        d = s["hamming_to_the_nearest_seed_of_the_runner_s_panel"]
        far, every = d["those_with_a_free_completion"], d["all_elite_sequences"]
        rows.append([ARM_TITLES[a], f"{s['elite_sequences']:,}", f"{s['families']} (largest {s['largest_family']:,})", f"{s['with_a_free_completion']:,}", f"{s['free_completions']:,}",
                     "; ".join(f"state {x['state']} at {x['position']}: {x['sequences']}" for x in s["by_position_and_state"]) or "none", s["with_a_free_completion_in_the_runner_s_panel"],
                     s["with_a_free_completion_in_the_largest_family"], "" if far is None else f"{far['min']} / {far['median']:g} / {far['max']}",
                     f"{every['min']} / {every['median']:g} / {every['max']}"])
    lines += table(["Arm", "Elite sequences", "Families", "With a free completion", "Free completions", "By substitution: sequences", "Of them in the runner's panel", "Of them in the largest family",
                    "Their Hamming distance to the nearest seed of the runner's panel (min / median / max)", "The same for all elite sequences"], rows) + [""]
    lines += ["What the model wrote one substitution from an elite seed:", ""]
    rows = []
    for c in combos.values():
        s = c["single_substitutions_of_elite_seeds"]
        rows.append([title(c), f"{s['distinct']:,} of {s['possible']:,}", f"{s['at_the_position_of_a_free_completion']:,} ({s['at_such_a_position_expected_if_uniform']:.0f})",
                     s["free_completions_of_the_panel"], s["free_completions_generated"], f"{s['expected_if_uniform']:.1f}",
                     "; ".join(f"state {x['state']} at {x['position']}: {x['seeds']}" for x in s["generated_by_position_and_state"]) or "none",
                     "; ".join(f"{k}: {v}" for k, v in sorted(s["labels_of_those_generated"].items())) or "none"])
    lines += table(["Combination", "Distinct single substitutions of elite seeds", "Of them at the position of a free completion (expected if uniform over positions)",
                    "Free completions of the panel", "Of them generated", "Expected if the single substitutions were uniform",
                    "Generated, by substitution: seeds", "Their labels"], rows) + [""]
    lines += ["## 6. Rates", "",
              f"Attempts that are not replays of each other, by model, arm and kind of seed. Intervals are exact Poisson intervals at {pct(r['confidence'], 0)}. *In a round*: per "
              f"{r['round_attempts']:,} attempts, the generation of one round of the primary runs. The counts are small, and discoveries cluster in a few seeds, so the intervals are "
              "at best lower bounds on the uncertainty.", ""]
    rows = []
    for b in r["rates"]:
        a = b["above_the_incumbent"]
        rows.append([b["model"], b["seeds_of"], b["kind"], ", ".join(b["combinations"]), f"{a['attempts']:,}", a["count"], f"{a['per_100000_attempts']:.2f} ({interval(a['interval_per_100000_attempts'], 2)})",
                     f"{a['expected_in_a_round']:.2f} ({interval(a['interval_in_a_round'], 2)})", pct(a["probability_of_at_least_one_in_a_round"])])
    lines += table(["Model", "Seeds of", "Kind", "Combinations", "Attempts", "Distinct sequences above the incumbent", "Per 100,000 attempts (interval)", "Expected in a round (interval)",
                    "Chance of at least one in a round"], rows) + [""]
    rows = [[c["comparison"], c["unit"], f"{c['first']['count']} in {c['first']['exposure']:,}", f"{c['second']['count']} in {c['second']['exposure']:,}",
             "" if c["rate_ratio"] is None else f"{c['rate_ratio']:.1f}", interval(c["rate_ratio_interval"]), "" if c["p_value_equal_rates"] is None else f"{c['p_value_equal_rates']:.3g}"]
            for c in r["comparisons"]]
    lines += table(["Comparison (first against second)", "Unit", "First", "Second", "Ratio of rates", "Interval of the ratio", "Exact p-value of equal rates"], rows) + [""]
    lines += ["The comparisons were chosen after seeing the counts, and there are several: read a p-value as a description of how far apart two counts are, not as a test planned "
              "in advance.", "", "New distinct candidates per block (does the pool run dry?):", ""]
    lines += table(["Combination", "Blocks", "New distinct candidates in the first block", "In the last block"],
                   [[title(c), c["new_distinct_candidates"]["blocks"], f"{c['new_distinct_candidates']['first_block']:,}", f"{c['new_distinct_candidates']['last_block']:,}"] for c in combos.values()])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--check", action="store_true", help="verify the configuration and the files it pins; reads no attempt, writes nothing")
    parser.add_argument("--report-only", action="store_true", help=f"rewrite {REPORT} from {RECORD}")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.check:
        print(json.dumps(check(config), indent=1))
        return 0
    if args.out_dir is None:
        parser.error("--out-dir is required")
    if args.report_only:
        (args.out_dir / REPORT).write_text(render(read_json(args.out_dir / RECORD)) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {recorded((args.out_dir / REPORT).resolve())}")
        return 0
    return run(config, args.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
