"""Beyond single substitutions at the plateau: pairs of substitutions, motif relocations, neutral steps, and the exact neighbourhoods of the next seeds. Offline.

The follow-up to ``landscape_diagnostics.py`` that was approved after
Experiment 3A (docs/BOTTLENECK.md, second instruction, part A). Four parts,
all scored on this diagnostic's own ledger:

1. **Double substitutions.** Every pair of substitutions (496 position pairs
   x 31 x 31 states = 476,656) of a few representatives of the dominant MargE
   family. Are there feasible improvements at Hamming distance two, how often,
   and what is each one's pair of intermediate single substitutions:
   infeasible, less fit, equally fit or fitter?
2. **Motif relocation.** For every representative of both arms, every
   incomplete motif and every placement: the sequence with the whole motif
   written there (one to four substitutions). For the relocations that are
   fitter, every subset of their substitutions is scored too, to see whether
   some order of the substitutions never passes through an infeasible or a
   less fit sequence.
3. **Neutral steps that change the motif configuration.** Among the equally
   fit single substitutions of a sequence, those after which some motif has
   another set of best placements; every single substitution of each such
   mutant is then scored (a neutral step followed by one more step).
4. **The neighbourhoods of the actual next seeds.** Every single substitution
   of the 64 seeds each arm would have started its next round from
   (``plateau_seed_panels.py``): the exact local-search reference for the
   mutation and generation experiments.

    python scripts/landscape_followup.py --config configs/diagnostics/NAME.json --check
    python scripts/landscape_followup.py --config configs/diagnostics/NAME.json --out-dir results/marge/NEW_FOLDER
    python scripts/landscape_followup.py --config configs/diagnostics/NAME.json --out-dir results/marge/FOLDER --report-only

**Strictly offline.** Motif-level information and every label made here stay
in this script's output folder and ledger. They enter no optimization
archive and choose no seed, prompt or training example
(``tests/test_bottleneck_diagnostics.py``). No model, no GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from landscape_diagnostics import alignments, offsets_of  # noqa: E402
from plateau_seed_panels import load_panels  # noqa: E402
from score_unselected_pools import git_state, level, read_json, recorded, sha256  # noqa: E402

RECORD, REPORT, LEDGER, DOUBLES = "followup.json", "report.md", "followup_ledger.jsonl", "fitter_doubles.jsonl"
CONFIG_KEYS = {"name", "purpose", "approval", "landscape", "panels", "plateau_fitness", "double_substitutions", "oracle"}
ARM_TITLES = {"marge": "MargE", "frozen": "Frozen SFT"}
OUTCOMES = ("infeasible", "less fit", "equally fit", "fitter")  # the code of an outcome is its index
PATHS = ("a single substitution", "some order never passes through an infeasible or a less fit sequence", "feasible in some order, but only through a less fit sequence",
         "every order passes through an infeasible sequence")


def load_config(path: Path) -> dict:
    config = read_json(path)
    if set(config) != CONFIG_KEYS:
        raise SystemExit(f"the configuration must have exactly the fields {sorted(CONFIG_KEYS)}")
    return config


# ------------------------------------------------------------------ scoring helpers


def score(oracle, X: np.ndarray, context: dict) -> tuple[np.ndarray, np.ndarray]:
    """Feasibility and fitness (``nan`` where infeasible) of the rows of ``X``, through the diagnostic's oracle."""
    result = oracle.score(np.asarray(X, dtype=np.int64), context=context)
    feasible = np.asarray(result.feasible, dtype=bool)
    return feasible, np.where(feasible, np.asarray(result.raw, dtype=np.float64), np.nan)


def outcome_codes(feasible: np.ndarray, fitness: np.ndarray, parent: float) -> np.ndarray:
    """0 infeasible, 1 less fit, 2 equally fit, 3 fitter than ``parent``."""
    with np.errstate(invalid="ignore"):
        return np.where(~feasible, 0, np.where(fitness > parent, 3, np.where(fitness == parent, 2, 1))).astype(np.int8)


def single_neighbours(x, states: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every single substitution of ``x``: positions, new states and the sequences, in order of position and state."""
    x = np.asarray(x, dtype=np.int64)
    pos = np.repeat(np.arange(len(x)), states - 1)
    to = np.concatenate([np.delete(np.arange(states), x[p]) for p in range(len(x))])
    X = np.tile(x, (len(pos), 1))
    X[np.arange(len(pos)), pos] = to
    return pos, to, X


def double_neighbours(x, states: int, first: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Every pair of substitutions of ``x`` whose lower position is ``first``: the new state there, the other position, its new state, and the sequences."""
    x = np.asarray(x, dtype=np.int64)
    others = np.arange(first + 1, len(x))
    alt = [np.delete(np.arange(states), x[p]) for p in range(len(x))]
    a = np.tile(np.repeat(alt[first], states - 1), len(others))
    j = np.repeat(others, (states - 1) ** 2)
    b = np.concatenate([np.tile(alt[p], states - 1) for p in others]) if len(others) else np.empty(0, dtype=np.int64)
    X = np.tile(x, (len(j), 1))
    X[:, first] = a
    X[np.arange(len(j)), j] = b
    return a, j, b, X


def configuration(instance, sequence) -> tuple:
    """For each motif: how many elements its best placements match, and the set of those placements (start, matched elements)."""
    return tuple((a["matched"], frozenset((p["start"], tuple(p["matched_elements"])) for p in a["alignments"])) for a in alignments(instance, sequence))


def position_kinds(instance, sequence) -> np.ndarray:
    """Per position: 1 if it holds a matched motif element at a best placement, 2 if a best placement misses an element there, 0 otherwise."""
    kinds = np.zeros(len(sequence), dtype=np.int8)
    parent = alignments(instance, sequence)
    for m in parent:
        for a in m["alignments"]:
            for x in a["missing"]:
                kinds[x["position"]] = 2
    for m in parent:
        for a in m["alignments"]:
            kinds[a["matched_positions"]] = 1
    return kinds


KINDS = ("other", "matched motif element", "missing motif element")


# ------------------------------------------------------------------ part 4 (and the base of the others): single substitutions


def single_scan(oracle, sequence, parent: float, states: int, context: dict) -> dict:
    pos, to, X = single_neighbours(sequence, states)
    feasible, fitness = score(oracle, X, context)
    return {"sequence": tuple(int(v) for v in sequence), "pos": pos, "to": to, "X": X, "feasible": feasible, "fitness": fitness, "code": outcome_codes(feasible, fitness, parent)}


def singles_summary(scans: list[dict]) -> dict:
    """Outcome counts of the single substitutions of a set of sequences, and where the fitter ones are."""
    codes = np.concatenate([s["code"] for s in scans])
    n, counts = len(codes), np.bincount(codes, minlength=4)
    per_sequence = [int((s["code"] == 3).sum()) for s in scans]
    patterns, levels = Counter(), Counter()
    for s in scans:
        for p, t, f in zip(s["pos"][s["code"] == 3].tolist(), s["to"][s["code"] == 3].tolist(), s["fitness"][s["code"] == 3].tolist()):
            patterns[(p, t)] += 1
            levels[level(f)] += 1
    feasible = n - int(counts[0])
    return {"sequences": len(scans), "substitutions": n, "outcomes": {o: int(c) for o, c in zip(OUTCOMES, counts)}, "feasible": feasible,
            "share_of_all": {o: float(c / n) for o, c in zip(OUTCOMES, counts)},
            "sequences_with_a_fitter_substitution": sum(c > 0 for c in per_sequence),
            "fitter_substitutions_per_sequence": {str(k): v for k, v in sorted(Counter(per_sequence).items())},
            "fitter_by_fitness": dict(sorted(levels.items())),
            "fitter_by_position_and_state": [{"position": p, "to": t, "sequences": c} for (p, t), c in patterns.most_common(12)],
            "best_fitness_reached": max((float(np.nanmax(s["fitness"][s["code"] == 3])) for s in scans if (s["code"] == 3).any()), default=None)}


# ------------------------------------------------------------------ part 3: neutral steps that change the motif configuration


def neutral_steps(instance, oracle, scans: list[dict], parent: float, states: int, context: dict) -> dict:
    """The equally fit single substitutions that change some motif's best placements, and what one more substitution reaches from each."""
    kinds, examples, with_exit, sequences_with_exit, second, fitter_second, best = Counter(), [], 0, set(), 0, 0, None
    equally_fit = 0
    for index, s in enumerate(scans):
        base = configuration(instance, s["sequence"])
        for k in np.flatnonzero(s["code"] == 2):
            equally_fit += 1
            after = configuration(instance, s["X"][k])
            if after == base:
                continue
            gained = sum(len(b[1] - a[1]) for a, b in zip(base, after))
            lost = sum(len(a[1] - b[1]) for a, b in zip(base, after))
            kind = "gains a placement" if gained and not lost else ("loses a placement" if lost and not gained else "gains one and loses one")
            kinds[kind] += 1
            step = single_scan(oracle, s["X"][k], parent, states, {**context, "phase": "neutral_second_step"})
            second += len(step["code"])
            exits = np.flatnonzero(step["code"] == 3)
            fitter_second += len(exits)
            if len(exits):
                with_exit += 1
                sequences_with_exit.add(index)
                top = float(np.nanmax(step["fitness"][exits]))
                best = top if best is None else max(best, top)
                # an exit that the parent did not have: the same second substitution applied to the parent is not fitter
                new = [int(e) for e in exits if not (s["code"][(s["pos"] == step["pos"][e]) & (s["to"] == step["to"][e])] == 3).any()]
                if len(examples) < 12:
                    examples.append({"sequence_index": index, "first": {"position": int(s["pos"][k]), "from": int(s["sequence"][s["pos"][k]]), "to": int(s["to"][k])}, "kind": kind,
                                     "fitter_second_steps": [{"position": int(step["pos"][e]), "to": int(step["to"][e]), "fitness": float(step["fitness"][e])} for e in exits[:4]],
                                     "second_steps_that_are_not_fitter_on_the_parent": len(new)})
    return {"sequences": len(scans), "equally_fit_single_substitutions": equally_fit, "configuration_changing": int(sum(kinds.values())), "by_kind": dict(kinds),
            "second_step_substitutions_scored": second, "configuration_changing_with_a_fitter_second_step": with_exit, "sequences_with_such_a_path": len(sequences_with_exit),
            "fitter_second_steps": fitter_second, "best_fitness_reached": best, "examples": examples}


# ------------------------------------------------------------------ part 1: double substitutions


def path_class(codes: list[int]) -> int:
    """Index into ``PATHS`` for an improvement of two substitutions, from the outcome codes of its two intermediate single substitutions."""
    return 1 if max(codes) >= 2 else (2 if max(codes) == 1 else 3)


def double_scan(instance, oracle, single: dict, parent: float, states: int, context: dict) -> tuple[dict, list[dict]]:
    """Every pair of substitutions of one sequence, against its single substitutions."""
    x = np.asarray(single["sequence"], dtype=np.int64)
    table = np.full((len(x), states), -1, dtype=np.int8)  # outcome of the single substitution (position, state)
    table[single["pos"], single["to"]] = single["code"]
    value = np.full((len(x), states), np.nan)
    value[single["pos"], single["to"]] = single["fitness"]
    kinds = position_kinds(instance, x)
    counts, fitter_rows, levels, paths, kind_pairs, beyond = np.zeros(4, dtype=np.int64), [], Counter(), Counter(), Counter(), 0
    for i in range(len(x) - 1):
        a, j, b, X = double_neighbours(x, states, i)
        feasible, fitness = score(oracle, X, context)
        code = outcome_codes(feasible, fitness, parent)
        counts += np.bincount(code, minlength=4)
        hits = np.flatnonzero(code == 3)
        if not len(hits):
            continue
        presence = instance.motif_presence(X[hits]).tolist()
        for k, vector in zip(hits.tolist(), presence):
            first, second = int(table[i, a[k]]), int(table[j[k], b[k]])
            best_single = np.nanmax([value[i, a[k]], value[j[k], b[k]], parent])
            cls = path_class([first, second])
            levels[level(float(fitness[k]))] += 1
            paths[PATHS[cls]] += 1
            kind_pairs[" + ".join(sorted((KINDS[kinds[i]], KINDS[kinds[j[k]]])))] += 1
            beyond += bool(fitness[k] > best_single)
            fitter_rows.append({"positions": [i, int(j[k])], "from": [int(x[i]), int(x[j[k]])], "to": [int(a[k]), int(b[k])], "fitness": float(fitness[k]), "motif_presence": vector,
                                "single_substitutions": [OUTCOMES[first], OUTCOMES[second]], "path": PATHS[cls], "fitter_than_both_single_substitutions": bool(fitness[k] > best_single)})
    n = int(counts.sum())
    intermediates = Counter(" + ".join(sorted(r["single_substitutions"])) for r in fitter_rows)
    summary = {"sequence": [int(v) for v in x], "double_substitutions": n, "outcomes": {o: int(c) for o, c in zip(OUTCOMES, counts)}, "feasible": n - int(counts[0]),
               "fitter": int(counts[3]), "fitter_share_of_all": float(counts[3] / n), "fitter_share_of_feasible": float(counts[3] / max(n - int(counts[0]), 1)),
               "single_substitutions": {o: int(c) for o, c in zip(OUTCOMES, np.bincount(single["code"], minlength=4))},
               "fitter_by_fitness": dict(sorted(levels.items())), "fitter_than_both_of_their_single_substitutions": beyond,
               "fitter_by_their_single_substitutions": dict(intermediates.most_common()), "fitter_by_path": {p: paths.get(p, 0) for p in PATHS[1:]},
               "fitter_by_kind_of_positions": dict(kind_pairs.most_common()),
               "fitter_by_motif_presence": dict(Counter(", ".join(f"{v:g}" for v in r["motif_presence"]) for r in fitter_rows).most_common())}
    return summary, fitter_rows


# ------------------------------------------------------------------ part 2: motif relocation


def relocations(instance, sequence) -> list[dict]:
    """For every incomplete motif and every placement: the sequence with the whole motif written there, and the positions that change."""
    x = np.asarray(sequence, dtype=np.int64)
    presence = [a["presence"] for a in alignments(instance, x)]
    out = []
    for m, (motif, offsets) in enumerate(zip(instance.motifs, offsets_of(instance))):
        if presence[m] == 1.0:
            continue
        for start in range(instance.config.dim - int(offsets.max())):
            y = x.copy()
            y[start + offsets] = motif
            changed = np.flatnonzero(y != x)
            if len(changed):
                out.append({"motif": m, "start": start, "sequence": y, "changed": changed})
    return out


def subset_sequences(x: np.ndarray, target: np.ndarray, changed: np.ndarray) -> np.ndarray:
    """The sequences that apply a proper, non-empty subset of the substitutions leading from ``x`` to ``target``; row ``mask - 1`` applies the positions in bit mask ``mask``."""
    out = np.tile(x, (2 ** len(changed) - 2, 1))
    for mask in range(1, 2 ** len(changed) - 1):
        for bit, p in enumerate(changed):
            if mask >> bit & 1:
                out[mask - 1, p] = target[p]
    return out


def path_through(ok: np.ndarray, d: int) -> bool:
    """Is there an order of ``d`` substitutions whose every intermediate (rows of ``ok``, by bit mask - 1) is acceptable?"""
    full = 2 ** d - 1
    reach = {0: True}
    for mask in range(1, full + 1):
        reach[mask] = (mask == full or bool(ok[mask - 1])) and any(reach[mask ^ (1 << bit)] for bit in range(d) if mask >> bit & 1)
    return reach[full]


def relocation_scan(instance, oracle, sequence, parent: float, context: dict) -> dict:
    x = np.asarray(sequence, dtype=np.int64)
    moves = relocations(instance, x)
    feasible, fitness = score(oracle, np.array([m["sequence"] for m in moves]), {**context, "phase": "motif_relocation"})
    code = outcome_codes(feasible, fitness, parent)
    by_distance: dict[int, Counter] = {}
    fitter = []
    for m, c, f in zip(moves, code.tolist(), fitness.tolist()):
        d = len(m["changed"])
        by_distance.setdefault(d, Counter())[OUTCOMES[c]] += 1
        if c != 3:
            continue
        if d == 1:
            cls = 0
        else:
            subsets = subset_sequences(x, m["sequence"], m["changed"])
            ok_f, fit = score(oracle, subsets, {**context, "phase": "relocation_path"})
            with np.errstate(invalid="ignore"):
                cls = 1 if path_through(ok_f & (fit >= parent), d) else (2 if path_through(ok_f, d) else 3)
        fitter.append({"motif": m["motif"], "start": m["start"], "substitutions": d, "positions": m["changed"].tolist(), "fitness": f,
                       "motif_presence": instance.motif_presence(m["sequence"][None, :]).tolist()[0], "path": PATHS[cls]})
    return {"sequence": [int(v) for v in x], "relocations": len(moves), "by_substitutions": {str(d): {o: c.get(o, 0) for o in OUTCOMES} for d, c in sorted(by_distance.items())},
            "fitter": fitter, "fewest_substitutions_of_a_fitter_relocation": min((r["substitutions"] for r in fitter), default=None),
            "best_fitness_reached": max((r["fitness"] for r in fitter), default=None)}


def relocation_summary(scans: list[dict]) -> dict:
    by_distance: dict[str, Counter] = {}
    for s in scans:
        for d, c in s["by_substitutions"].items():
            by_distance.setdefault(d, Counter()).update(c)
    fitter = [r for s in scans for r in s["fitter"]]
    return {"sequences": len(scans), "relocations": sum(s["relocations"] for s in scans), "by_substitutions": {d: dict(c) for d, c in sorted(by_distance.items())},
            "fitter": len(fitter), "sequences_with_a_fitter_relocation": sum(bool(s["fitter"]) for s in scans),
            "sequences_by_fewest_substitutions_of_a_fitter_relocation": {str(k): v for k, v in sorted(Counter(s["fewest_substitutions_of_a_fitter_relocation"] or 0 for s in scans).items())},
            "fitter_by_path": {p: sum(r["path"] == p for r in fitter) for p in PATHS},
            "fitter_by_substitutions_and_path": {f"{d}: {p}": c for (d, p), c in sorted(Counter((r["substitutions"], r["path"]) for r in fitter).items())},
            "fitter_by_fitness": dict(sorted(Counter(level(r["fitness"]) for r in fitter).items())),
            "fitter_by_motif": {str(k): v for k, v in sorted(Counter(r["motif"] for r in fitter).items())},
            "best_fitness_reached": max((r["fitness"] for r in fitter), default=None)}


# ------------------------------------------------------------------ inputs


def double_representatives(landscape: dict, spec: dict) -> list[int]:
    """The first representatives of the arm, in the order of the landscape diagnostic's rule, that are in its largest family and hold its most common motif-presence vector."""
    reps = landscape["representatives"][spec["arm"]]
    largest = max(r["family_size"] for r in reps)
    common = Counter(tuple(r["motif_presence"]) for r in reps if r["family_size"] == largest).most_common(1)[0][0]
    picks = [r["representative"] for r in reps if r["family_size"] == largest and tuple(r["motif_presence"]) == common][: spec["representatives"]]
    if len(picks) < spec["representatives"]:
        raise SystemExit(f"the landscape diagnostic has only {len(picks)} representatives of the dominant family")
    return picks


def prepare(config: dict):
    from llome_es.oracle import load_f2

    instance = load_f2()
    if instance.instance_id != config["oracle"]["instance_id"]:
        raise SystemExit("the committed oracle instance is not the one the configuration names")
    folder = (ROOT / config["landscape"]["folder"]).resolve()
    if sha256(folder / "landscape.json") != config["landscape"]["landscape_json_sha256"]:
        raise SystemExit(f"{recorded(folder / 'landscape.json')} is not the file the configuration pins")
    landscape = read_json(folder / "landscape.json")
    if landscape["plateau_fitness"] != config["plateau_fitness"] or landscape["instance"]["instance_id"] != instance.instance_id:
        raise SystemExit("the landscape diagnostic is of another fitness level or instance")
    panels = load_panels(config["panels"]["folder"], config["panels"]["sha256"])
    if any(set(p["fitness"]) != {config["plateau_fitness"]} for p in panels.values()):
        raise SystemExit("a panel holds a seed that is not at the plateau fitness")
    picks = double_representatives(landscape, config["double_substitutions"])
    L, v = instance.config.dim, instance.config.num_states
    reps = {arm: [tuple(r["sequence"]) for r in landscape["representatives"][arm]] for arm in panels}
    planned = {"single_substitutions_of_the_representatives": sum(len(r) for r in reps.values()) * L * (v - 1),
               "double_substitutions": len(picks) * (L * (L - 1) // 2) * (v - 1) ** 2,
               "motif_relocations_of_the_representatives": sum(len(relocations(instance, s)) for r in reps.values() for s in r),
               "motif_relocations_of_the_panel_seeds": sum(len(relocations(instance, s)) for p in panels.values() for s in p["seeds"]),
               "single_substitutions_of_the_panel_seeds": sum(len(p["seeds"]) for p in panels.values()) * L * (v - 1)}
    if config["oracle"]["budget"] < sum(planned.values()):
        raise SystemExit(f"the oracle cap must be at least the {sum(planned.values()):,} evaluations known in advance")
    return instance, landscape, panels, reps, picks, planned


def check(config: dict) -> dict:
    instance, landscape, panels, reps, picks, planned = prepare(config)
    return {"name": config["name"], "approved": config["approval"]["approved"], "needs_a_gpu": False, "plateau_fitness": config["plateau_fitness"],
            "representatives": {arm: len(r) for arm, r in reps.items()}, "double_substitutions_of": {"arm": config["double_substitutions"]["arm"], "representatives": picks},
            "panel_seeds": {arm: len(p["seeds"]) for arm, p in panels.items()}, "planned_submissions": planned,
            "not_known_in_advance": ["subsets of the fitter relocations", "single substitutions of the configuration-changing neutral mutants"],
            "oracle_cap": config["oracle"]["budget"]}


def run(config: dict, out_dir: Path) -> int:
    from llome_es.oracle import TrackedOracle

    if not config["approval"]["approved"]:
        raise SystemExit(f"configuration {config['name']} is not approved")
    instance, landscape, panels, reps, picks, planned = prepare(config)
    out_dir = out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{recorded(out_dir)} must be a new folder")
    out_dir.mkdir(parents=True, exist_ok=True)
    plateau, states = config["plateau_fitness"], instance.config.num_states
    identity = {"kind": "landscape_followup", "name": config["name"], "instance_id": instance.instance_id, "infeasible_reward": config["oracle"]["infeasible_reward"],
                "landscape_json_sha256": config["landscape"]["landscape_json_sha256"], "panels": config["panels"]["sha256"], "plateau_fitness": plateau,
                "double_substitutions": config["double_substitutions"], "initial_dataset": None, "labels_enter_an_optimization_archive": False}
    oracle = TrackedOracle(instance, infeasible_reward=config["oracle"]["infeasible_reward"], budget=config["oracle"]["budget"], ledger_path=out_dir / LEDGER,
                           experiment_id=f"marge-diagnostic-{config['name']}", config=identity)
    groups = {"representatives": reps, "panel": {arm: p["seeds"] for arm, p in panels.items()}}
    scans: dict = {}
    for group, by_arm in groups.items():
        for arm, sequences in by_arm.items():
            scans[(group, arm)] = [single_scan(oracle, s, plateau, states, {"phase": "single_substitutions", "set": group, "arm": arm, "i": i}) for i, s in enumerate(sequences)]
            if any(not (sc["feasible"].any()) for sc in scans[(group, arm)]):
                raise RuntimeError("a sequence has no feasible single substitution: the input is not what it is taken for")
            print(f"single substitutions, {group}, {arm}: done ({oracle.oracle_calls_unique:,} new evaluations so far)", flush=True)
    singles = {group: {arm: singles_summary(scans[(group, arm)]) for arm in by_arm} for group, by_arm in groups.items()}
    neutral = {group: {arm: neutral_steps(instance, oracle, scans[(group, arm)], plateau, states, {"set": group, "arm": arm}) for arm in by_arm} for group, by_arm in groups.items()}
    print(f"neutral steps: done ({oracle.oracle_calls_unique:,})", flush=True)
    relocation = {arm: [relocation_scan(instance, oracle, s, plateau, {"arm": arm, "i": i}) for i, s in enumerate(sequences)] for arm, sequences in reps.items()}
    panel_relocation = {arm: [relocation_scan(instance, oracle, s, plateau, {"set": "panel", "arm": arm, "i": i}) for i, s in enumerate(p["seeds"])] for arm, p in panels.items()}
    print(f"motif relocations: done ({oracle.oracle_calls_unique:,})", flush=True)
    arm = config["double_substitutions"]["arm"]
    doubles, rows = [], []
    for k in picks:
        summary, fitter = double_scan(instance, oracle, scans[("representatives", arm)][k], plateau, states, {"phase": "double_substitutions", "arm": arm, "i": k})
        doubles.append({"representative": k, **summary})
        rows.extend({"arm": arm, "representative": k, **r} for r in fitter)
        print(f"double substitutions, representative {k}: {summary['fitter']:,} fitter of {summary['double_substitutions']:,} ({oracle.oracle_calls_unique:,})", flush=True)
    with (out_dir / DOUBLES).open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    patterns = Counter((tuple(r["positions"]), tuple(r["to"])) for r in rows)
    total = {o: sum(d["outcomes"][o] for d in doubles) for o in OUTCOMES}
    n = sum(total.values())
    record = {
        "diagnostic": config["name"], "purpose": config["purpose"], "approval": config["approval"], "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_state(), "command": "python scripts/landscape_followup.py " + " ".join(recorded(Path(a)) if Path(a).is_absolute() else a for a in sys.argv[1:]),
        "device": "cpu", "model_loaded": False, "plateau_fitness": plateau, "landscape": config["landscape"], "panels": config["panels"], "planned_submissions": planned,
        "oracle": {"instance_id": instance.instance_id, "experiment_id": oracle.experiment_id, "config_fingerprint": oracle.config_fingerprint, "ledger": LEDGER,
                   "budget": config["oracle"]["budget"], "infeasible_reward": config["oracle"]["infeasible_reward"], **oracle.counters(), "cache_started_empty": True,
                   "labels_enter_an_optimization_archive": False},
        "single_substitutions": singles, "neutral_steps": neutral,
        "relocation": {"representatives": {a: relocation_summary(s) for a, s in relocation.items()}, "panel": {a: relocation_summary(s) for a, s in panel_relocation.items()},
                       "by_representative": relocation},
        "double_substitutions": {
            "arm": arm, "rule": "the first representatives, in the order of the landscape diagnostic's rule, that are in the arm's largest family and hold its most common "
                                "motif-presence vector",
            "representatives": doubles,
            "all": {"sequences": len(doubles), "double_substitutions": n, "outcomes": total, "feasible": n - total["infeasible"], "fitter": total["fitter"],
                    "fitter_share_of_all": total["fitter"] / n, "fitter_share_of_feasible": total["fitter"] / max(n - total["infeasible"], 1),
                    "fitter_by_fitness": dict(sorted(sum((Counter(d["fitter_by_fitness"]) for d in doubles), Counter()).items())),
                    "fitter_by_path": {p: sum(d["fitter_by_path"][p] for d in doubles) for p in PATHS[1:]},
                    "fitter_by_their_single_substitutions": dict(sum((Counter(d["fitter_by_their_single_substitutions"]) for d in doubles), Counter()).most_common()),
                    "fitter_by_kind_of_positions": dict(sum((Counter(d["fitter_by_kind_of_positions"]) for d in doubles), Counter()).most_common()),
                    "fitter_by_motif_presence": dict(sum((Counter(d["fitter_by_motif_presence"]) for d in doubles), Counter()).most_common()),
                    "fitter_than_both_of_their_single_substitutions": sum(d["fitter_than_both_of_their_single_substitutions"] for d in doubles),
                    "most_common_fitter_pairs": [{"positions": list(p), "to": list(t), "representatives": c} for (p, t), c in patterns.most_common(15)]},
        },
    }
    (out_dir / RECORD).write_text(json.dumps(record, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    (out_dir / REPORT).write_text(render(record) + "\n", encoding="utf-8", newline="\n")
    c = oracle.counters()
    print(f"{c['oracle_calls_total']:,} submissions, {c['oracle_calls_unique']:,} new evaluations; wrote {recorded(out_dir / REPORT)}")
    return 0


# ------------------------------------------------------------------ report


def pct(x, digits: int = 1) -> str:
    return "" if x is None else f"{100 * x:.{digits}f}%"


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]


def counts(d: dict) -> str:
    return "; ".join(f"{k}: {v:,}" for k, v in d.items()) or "none"


def render(record: dict) -> str:
    plateau, o = record["plateau_fitness"], record["oracle"]
    title = lambda name: ARM_TITLES.get(name, name)  # noqa: E731
    lines = [
        f"# Beyond single substitutions at the plateau: `{record['diagnostic']}`", "",
        f"{record['created_utc']}, commit `{(record['git']['commit'] or 'unknown')[:7]}`{' (modified tree)' if record['git']['dirty'] else ''}. "
        "CPU only: no model was loaded and nothing was generated. Strictly offline: motif-level information and the labels made here stay in this folder and its ledger, "
        "and reach no optimizer.", "", record["purpose"], "",
        f"*Fitter*, *equally fit* and *less fit* are against {plateau:.6g}, the fitness of every sequence examined here. *Representatives* are the 16 sequences per arm of "
        f"`{record['landscape']['folder']}`; *panel seeds* are the 64 seeds each arm would have started its next round from (`{record['panels']['folder']}`).", "",
        "## 1. Single substitutions: the representatives and the actual next seeds", "",
    ]
    rows = []
    for group, label in (("representatives", "16 representatives"), ("panel", "64 panel seeds")):
        for arm, s in record["single_substitutions"][group].items():
            c = s["outcomes"]
            rows.append([title(arm), label, f"{s['substitutions']:,}", f"{s['feasible']:,} ({pct(s['feasible'] / s['substitutions'])})",
                         f"{c['fitter']:,} ({pct(s['share_of_all']['fitter'], 3)})", f"{c['equally fit']:,} ({pct(s['share_of_all']['equally fit'])})",
                         f"{c['less fit']:,} ({pct(s['share_of_all']['less fit'])})", f"{c['infeasible']:,} ({pct(s['share_of_all']['infeasible'])})",
                         f"{s['sequences_with_a_fitter_substitution']} of {s['sequences']}", "" if s["best_fitness_reached"] is None else f"{s['best_fitness_reached']:.6g}"])
    lines += table(["Arm", "Sequences", "Substitutions", "Feasible", "Fitter", "Equally fit", "Less fit", "Infeasible", "Sequences with a fitter substitution", "Best fitness reached"],
                   rows) + [""]
    for arm, s in record["single_substitutions"]["panel"].items():
        lines += [f"**{title(arm)}, panel seeds.** Fitter substitutions per seed (number of fitter substitutions: seeds): {counts(s['fitter_substitutions_per_sequence'])}. "
                  f"By fitness: {counts(s['fitter_by_fitness'])}. Most common (position, new state: seeds): "
                  + ("; ".join(f"({p['position']}, {p['to']}): {p['sequences']}" for p in s["fitter_by_position_and_state"]) or "none") + ".", ""]
    lines += ["A uniform single substitution of a uniformly chosen panel seed is fitter with the probability in the *Fitter* column: the exact reference for a mutation or "
              "generation experiment that starts from these seeds.", "",
              "## 2. Double substitutions of the dominant MargE family", ""]
    d = record["double_substitutions"]
    lines += [f"Every pair of substitutions of {len(d['representatives'])} representatives ({d['rule']}): representatives "
              f"{', '.join(str(r['representative']) for r in d['representatives'])} of the {title(d['arm'])} arm.", ""]
    rows = []
    for r in d["representatives"] + [{"representative": "all", **d["all"]}]:
        c = r["outcomes"]
        n = r["double_substitutions"]
        rows.append([r["representative"], f"{n:,}", f"{r['feasible']:,} ({pct(r['feasible'] / n)})", f"{c['fitter']:,}", pct(r["fitter_share_of_all"], 4),
                     pct(r["fitter_share_of_feasible"], 4), f"{c['equally fit']:,} ({pct(c['equally fit'] / n)})", f"{c['less fit']:,} ({pct(c['less fit'] / n)})",
                     f"{c['infeasible']:,} ({pct(c['infeasible'] / n)})", counts(r["fitter_by_fitness"])])
    lines += table(["Representative", "Double substitutions", "Feasible", "Fitter", "Fitter, share of all", "Fitter, share of feasible", "Equally fit", "Less fit", "Infeasible",
                    "Fitter by fitness"], rows) + [""]
    a = d["all"]
    lines += ["**The intermediate single substitutions of the fitter pairs.** Each fitter pair has two intermediates, one per substitution applied alone.", ""]
    lines += table(["The two single substitutions are", "Fitter pairs"], [[k, f"{v:,}"] for k, v in a["fitter_by_their_single_substitutions"].items()] or [["(no fitter pair)", 0]]) + [""]
    lines += table(["Path", "Fitter pairs"], [[p, f"{v:,}"] for p, v in a["fitter_by_path"].items()]) + [""]
    lines += [f"Fitter than both of their single substitutions: {a['fitter_than_both_of_their_single_substitutions']:,} of {a['fitter']:,}. "
              f"By the kind of the two positions in the parent: {counts(a['fitter_by_kind_of_positions'])}. By motif fractions (motifs 0 to 3): {counts(a['fitter_by_motif_presence'])}.", ""]
    if a["most_common_fitter_pairs"]:
        lines += ["Most common fitter pairs (positions, new states: representatives that have it):", ""]
        lines += table(["Positions", "New states", "Representatives"], [[" and ".join(map(str, p["positions"])), " and ".join(map(str, p["to"])), p["representatives"]]
                                                                         for p in a["most_common_fitter_pairs"]]) + [""]
    lines += ["## 3. Motif relocation", "",
              "For every incomplete motif and every placement, the sequence with the whole motif written at that placement. *Substitutions* is the number of positions that "
              "change (elements already in place cost nothing). For a fitter relocation of two or more substitutions, every subset of its substitutions was scored to "
              "classify its paths.", ""]
    rows = []
    for group, label in (("representatives", "16 representatives"), ("panel", "64 panel seeds")):
        for arm, s in record["relocation"][group].items():
            rows.append([title(arm), label, f"{s['relocations']:,}", f"{s['fitter']:,}", f"{s['sequences_with_a_fitter_relocation']} of {s['sequences']}",
                         counts({("none" if k == "0" else k): v for k, v in s["sequences_by_fewest_substitutions_of_a_fitter_relocation"].items()}),
                         counts(s["fitter_by_fitness"]), "" if s["best_fitness_reached"] is None else f"{s['best_fitness_reached']:.6g}"])
    lines += table(["Arm", "Sequences", "Relocations", "Fitter", "Sequences with a fitter relocation", "Sequences by the fewest substitutions of a fitter relocation",
                    "Fitter by fitness", "Best fitness reached"], rows) + [""]
    rows = []
    for group, label in (("representatives", "representatives"), ("panel", "panel seeds")):
        for arm, s in record["relocation"][group].items():
            for dist, c in s["by_substitutions"].items():
                total = sum(c.values())
                rows.append([title(arm), label, dist, f"{total:,}", c.get("fitter", 0), c.get("equally fit", 0), c.get("less fit", 0), c.get("infeasible", 0)])
    lines += table(["Arm", "Sequences", "Substitutions", "Relocations", "Fitter", "Equally fit", "Less fit", "Infeasible"], rows) + [""]
    lines += ["Paths of the fitter relocations (substitutions: path: relocations):", ""]
    for group, label in (("representatives", "representatives"), ("panel", "panel seeds")):
        for arm, s in record["relocation"][group].items():
            lines += [f"- **{title(arm)}, {label}**: {counts(s['fitter_by_substitutions_and_path'])}. By motif: {counts(s['fitter_by_motif'])}."]
    lines += ["", "## 4. Neutral steps that change the motif configuration", "",
              "An equally fit single substitution *changes the configuration* if afterwards some motif has another set of best placements (it gained a placement, lost one, or "
              "both). Every single substitution of each such mutant was then scored.", ""]
    rows = []
    for group, label in (("representatives", "16 representatives"), ("panel", "64 panel seeds")):
        for arm, s in record["neutral_steps"][group].items():
            rows.append([title(arm), label, f"{s['equally_fit_single_substitutions']:,}", f"{s['configuration_changing']:,}", counts(s["by_kind"]),
                         f"{s['second_step_substitutions_scored']:,}", s["configuration_changing_with_a_fitter_second_step"], f"{s['sequences_with_such_a_path']} of {s['sequences']}",
                         "" if s["best_fitness_reached"] is None else f"{s['best_fitness_reached']:.6g}"])
    lines += table(["Arm", "Sequences", "Equally fit single substitutions", "Changing the configuration", "By kind", "Second-step substitutions scored",
                    "Configuration-changing mutants with a fitter second step", "Sequences with such a path", "Best fitness reached"], rows) + [""]
    lines += ["## Accounting", "",
              f"- New oracle evaluations of this diagnostic: {o['oracle_calls_unique']:,} ({o['oracle_calls_total']:,} submissions, {o['cache_hits']:,} repeats), on its own ledger "
              f"`{o['ledger']}` (experiment `{o['experiment_id']}`, cap {o['budget']:,}, cache empty at the start). Calibration cost of the branch; in no archive, curve or table "
              "of the iterative runs.",
              f"- Submissions known in advance: {counts(record['planned_submissions'])}. The rest are the subsets of the fitter relocations and the second steps of the "
              "configuration-changing neutral mutants."]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--check", action="store_true", help="verify the configuration and the inputs; writes nothing, scores nothing")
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
        return 0
    return run(config, args.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
