"""Fitness landscape diagnostics at the plateau of finished iterative runs. Offline: no model, no GPU.

Experiment 3A of the post-extension search bottleneck investigation
(docs/BOTTLENECK.md). Three parts:

1. **What a fitness value means.** The oracle's value of a feasible sequence
   is the product over the motifs of the quantized fraction of the motif's
   elements found at the motif's spacing (``EhrlichOracle.motif_presence``).
   The script lists the values the instance can take, and verifies on every
   label the runs and their diagnostics hold that the label is that product.
2. **The plateau population of each arm**: the distinct sequences at the
   plateau fitness that the arm generated and that have a label. Which motif
   is complete, which elements of the others are missing, where the motifs
   sit, and how the sequences vary at motif positions and elsewhere.
3. **Single substitutions.** A fixed number of representatives per arm are
   chosen by a deterministic farthest-point rule, every single-position
   substitution of each is scored on this diagnostic's own ledger, and the
   outcomes are counted: infeasible, fitter, equally fit, less fit.

    python scripts/landscape_diagnostics.py --config configs/diagnostics/NAME.json --check
    python scripts/landscape_diagnostics.py --config configs/diagnostics/NAME.json --out-dir results/marge/NEW_FOLDER
    python scripts/landscape_diagnostics.py --config configs/diagnostics/NAME.json --out-dir results/marge/FOLDER --report-only

**Strictly offline.** Motif-level information and the labels of the mutants
are diagnostic data: they stay in this script's output folder and ledger,
enter no optimization archive, seed nothing and train nothing. The round
runner and the search do not import this module
(``tests/test_diagnostics_isolation.py``). The runs are read, never written.
"""

from __future__ import annotations

import argparse
import itertools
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

from diagnostics_common import FAMILY_STEP, family_labels, hamming_matrix  # noqa: E402
from score_unselected_pools import GA_ROOT, ROWS, git_state, level, read_json, read_jsonl, recorded, sha256  # noqa: E402
from score_unselected_pools import RECORD as POOL_RECORD  # noqa: E402

RECORD, REPORT, LEDGER, MUTANTS = "landscape.json", "report.md", "mutation_ledger.jsonl", "mutants.jsonl"
CONFIG_KEYS = {"name", "purpose", "approval", "arms", "plateau_fitness", "representatives", "context_levels_from", "oracle"}
ARM_TITLES = {"marge": "MargE", "frozen": "Frozen SFT"}


def load_config(path: Path) -> dict:
    config = read_json(path)
    if set(config) != CONFIG_KEYS:
        raise SystemExit(f"the configuration must have exactly the fields {sorted(CONFIG_KEYS)}")
    if not isinstance(config["approval"], dict) or not isinstance(config["approval"].get("approved"), bool):
        raise SystemExit("approval.approved must be true or false")
    return config


# ------------------------------------------------------------------ the oracle's structure


def offsets_of(instance) -> np.ndarray:
    """Element offsets of each motif relative to its first element, from the instance's spacings."""
    c = instance.config.num_motifs
    return np.concatenate([np.zeros((c, 1), dtype=np.int64), instance.spacings.cumsum(axis=1)], axis=1)


def alignments(instance, sequence) -> list[dict]:
    """For every motif: the most elements found at its spacing anywhere in the sequence, and every placement that finds that many."""
    x = np.asarray(sequence, dtype=np.int64)
    k, q = instance.config.motif_length, instance.config.quantization or instance.config.motif_length
    step = math.ceil(k / q)
    out = []
    for motif, offsets in zip(instance.motifs, offsets_of(instance)):
        starts = np.arange(instance.config.dim - offsets.max())
        hits = x[starts[:, None] + offsets[None, :]] == motif[None, :]
        best = int(hits.sum(axis=1).max())
        places = []
        for s in starts[hits.sum(axis=1) == best]:
            mask = hits[s]
            places.append({"start": int(s), "matched_elements": [int(j) for j in np.flatnonzero(mask)], "matched_positions": [int(s + offsets[j]) for j in np.flatnonzero(mask)],
                           "missing": [{"element": int(j), "position": int(s + offsets[j]), "needs": int(motif[j]), "has": int(x[s + offsets[j]])} for j in np.flatnonzero(~mask)]})
        out.append({"matched": best, "presence": (best // step) / (k / step), "alignments": places})
    return out


def attainable_values(instance) -> list[dict]:
    """Every value the instance's fitness can take, with the motif-presence combinations that give it (as sorted tuples)."""
    k, q = instance.config.motif_length, instance.config.quantization or instance.config.motif_length
    step = math.ceil(k / q)
    presences = sorted({(m // step) / (k / step) for m in range(k + 1)})
    values: dict[float, set] = {}
    for combo in itertools.combinations_with_replacement(presences, instance.config.num_motifs):
        values.setdefault(float(np.prod(combo)), set()).add(tuple(sorted(combo, reverse=True)))
    return [{"fitness": v, "motif_presences": [list(c) for c in sorted(combos, reverse=True)]} for v, combos in sorted(values.items())]


def vector_key(presence) -> str:
    return ", ".join(f"{p:g}" for p in presence)


# ------------------------------------------------------------------ the labels that exist


def load_labels(arm: dict) -> dict:
    """Every label an arm's run and its unselected-pool diagnostic hold: sequence -> (fitness or None, where it comes from)."""
    run_dir = (ROOT / arm["run"]).resolve()
    record = read_json(run_dir / "run.json")
    if record.get("finished") is not True or record.get("config_name") != arm["config_name"]:
        raise SystemExit(f"{recorded(run_dir)} is not the finished run of configuration {arm['config_name']!r}")
    if sha256(run_dir / "oracle_ledger.jsonl") != arm["ledger_sha256"]:
        raise SystemExit(f"the ledger of {recorded(run_dir)} is not the one the configuration pins")
    labels: dict[tuple, tuple] = {}
    for row in read_jsonl(run_dir / "oracle_ledger.jsonl"):
        labels.setdefault(tuple(row["sequence"]), (row["raw_score"] if row["feasible"] else None, f"run, round {row['context']['round']}"))
    run_labels = len(labels)
    if arm.get("diagnostic"):
        folder = (ROOT / arm["diagnostic"]).resolve()
        diagnostic = read_json(folder / POOL_RECORD)
        if diagnostic["source"]["ledger_sha256"] != arm["ledger_sha256"] or diagnostic["source"]["run"] != arm["run"]:
            raise SystemExit(f"{recorded(folder)} is not a diagnostic of {arm['run']}")
        for row in read_jsonl(folder / ROWS):
            labels.setdefault(tuple(row["sequence"]), (row["raw_score"], f"unselected, round {row['round']}"))
    return {"run": arm["run"], "run_dir": run_dir, "record": record, "labels": labels, "run_labels": run_labels,
            "hashes": {"run_json_sha256": sha256(run_dir / "run.json"), "ledger_sha256": arm["ledger_sha256"]}}


def verify_interpretation(instance, arms: dict) -> dict:
    """Every label is the product of the motif presences if the sequence is feasible, and infeasible otherwise."""
    labels: dict[tuple, "float | None"] = {}
    for arm in arms.values():
        for sequence, (value, _) in arm["labels"].items():
            labels[sequence] = value
        ga_file = GA_ROOT / arm["record"]["initial_archive"]["ga_run"] / "sequences.jsonl"
        for row in read_jsonl(ga_file):
            labels[tuple(row["sequence"])] = row["raw_score"] if row["feasible"] else None
    sequences = sorted(labels)
    x = np.array(sequences, dtype=np.int64)
    product, feasible = instance.motif_presence(x).prod(axis=1), instance.is_feasible(x)
    wrong = sum((labels[s] is None) != (not f) or (labels[s] is not None and labels[s] != p) for s, p, f in zip(sequences, product.tolist(), feasible.tolist()))
    return {"labels_checked": len(sequences), "feasible": int(feasible.sum()), "labels_that_are_not_the_product_of_the_motif_presences": int(wrong)}


# ------------------------------------------------------------------ the plateau population


def entropy(counts: Counter) -> float:
    total = sum(counts.values())
    return float(-sum(c / total * math.log2(c / total) for c in counts.values()))


def population(instance, arm: dict, plateau: float, context_from: float) -> dict:
    labels = arm["labels"]
    members = sorted(s for s, (value, _) in labels.items() if value is not None and value >= plateau)
    above = sum(labels[s][0] > plateau for s in members)
    x = np.array(members, dtype=np.int64)
    presence = instance.motif_presence(x)
    detail = [alignments(instance, s) for s in members]
    if any([m["presence"] for m in d] != p for d, p in zip(detail, presence.tolist())):
        raise RuntimeError("the alignments do not reproduce the oracle's motif presences")
    c, length = instance.config.num_motifs, instance.config.dim
    motifs = []
    for i in range(c):
        complete = [d[i] for d in detail if d[i]["presence"] == 1.0]
        partial = [d[i] for d in detail if d[i]["presence"] < 1.0]
        missing = Counter((m["element"], m["position"], m["needs"], m["has"]) for d in partial for a in d["alignments"] for m in a["missing"])
        motifs.append({
            "motif": i, "elements": instance.motifs[i].tolist(), "offsets": offsets_of(instance)[i].tolist(), "complete_in": len(complete), "partial_in": len(partial),
            "presence_counts": {f"{k:g}": v for k, v in sorted(Counter(d[i]["presence"] for d in detail).items())},
            "start_of_the_complete_motif": {str(k): v for k, v in sorted(Counter(a["start"] for d in complete for a in d["alignments"]).items())},
            "start_of_the_best_partial_placement": {str(k): v for k, v in Counter(a["start"] for d in partial for a in d["alignments"]).most_common(6)},
            "partial_with_one_best_placement": sum(len(d["alignments"]) == 1 for d in partial),
            "missing_element_counts": {str(k): v for k, v in sorted(Counter(m["element"] for d in partial for a in d["alignments"] for m in a["missing"]).items())},
            "most_common_missing": [{"element": e, "position": p, "needs": needs, "has": has, "placements": n} for (e, p, needs, has), n in missing.most_common(6)],
        })
    matched = np.zeros((len(members), length), dtype=bool)
    owner = [Counter() for _ in range(length)]
    for row, d in enumerate(detail):
        for i, m in enumerate(d):
            for a in m["alignments"]:
                for j, p in zip(a["matched_elements"], a["matched_positions"]):
                    matched[row, p] = True
                    owner[p][(i, j)] += 1
    positions = []
    for p in range(length):
        counts = Counter(x[:, p].tolist())
        state, n = counts.most_common(1)[0]
        role = owner[p].most_common(1)[0][0] if owner[p] else None
        positions.append({"position": p, "consensus": int(state), "consensus_share": n / len(members), "distinct_states": len(counts), "entropy_bits": entropy(counts),
                          "matched_share": float(matched[:, p].mean()), "most_common_role": None if role is None else {"motif": role[0], "element": role[1]}})
    relevant = [p for p in positions if p["matched_share"] >= 0.5]
    other = [p for p in positions if p["matched_share"] < 0.5]
    mean = lambda rows, key: float(np.mean([r[key] for r in rows])) if rows else None  # noqa: E731
    d = hamming_matrix(members)
    label = family_labels(d <= int(FAMILY_STEP * length))
    # Context: what the fitness levels below the plateau look like in motif terms.
    context: dict[str, Counter] = {}
    others = sorted(s for s, (value, _) in labels.items() if value is not None and context_from <= value < plateau)
    if others:
        for s, p in zip(others, instance.motif_presence(np.array(others, dtype=np.int64)).tolist()):
            context.setdefault(level(labels[s][0]), Counter())[vector_key(sorted(p, reverse=True))] += 1
    return {
        "sequences": len(members), "above_the_plateau": above, "scored_by_the_run": sum(labels[s][1].startswith("run") for s in members),
        "labelled_only_by_the_unselected_pool_diagnostic": sum(labels[s][1].startswith("unselected") for s in members),
        "motif_presence_vectors": {vector_key(k): v for k, v in sorted(Counter(tuple(p) for p in presence.tolist()).items(), reverse=True)},
        "motifs": motifs, "positions": positions,
        "variation": {"positions_holding_a_matched_motif_element_in_at_least_half": len(relevant), "other_positions": len(other),
                      "mean_entropy_bits_motif_positions": mean(relevant, "entropy_bits"), "mean_entropy_bits_other_positions": mean(other, "entropy_bits"),
                      "mean_consensus_share_motif_positions": mean(relevant, "consensus_share"), "mean_consensus_share_other_positions": mean(other, "consensus_share"),
                      "mean_distinct_states_motif_positions": mean(relevant, "distinct_states"), "mean_distinct_states_other_positions": mean(other, "distinct_states")},
        "consensus": [p["consensus"] for p in positions], "consensus_fitness_label": None if tuple(p["consensus"] for p in positions) not in labels
        else labels[tuple(p["consensus"] for p in positions)][0],
        "mean_pairwise_hamming": float(d[np.triu_indices(len(members), k=1)].mean()) if len(members) > 1 else None,
        "families": int(label.max()) + 1, "largest_family": int(np.bincount(label).max()),
        "levels_below_the_plateau": {k: dict(v.most_common()) for k, v in sorted(context.items(), key=lambda kv: float(kv[0]))},
        "_members": members, "_distance": d, "_family": label,
    }


def representatives(pop: dict, n: int) -> list[int]:
    """Indices of ``n`` members, far apart: the medoid first, then always the member farthest from those chosen. Ties go to the lexicographically smallest."""
    d = pop["_distance"].astype(np.int64)
    chosen = [int(np.argmin(d.sum(axis=1)))]
    nearest = d[chosen[0]].copy()
    while len(chosen) < min(n, len(d)):
        nxt = int(np.argmax(nearest))  # argmax returns the first, and the members are in lexicographic order
        chosen.append(nxt)
        nearest = np.minimum(nearest, d[nxt])
    return chosen


def between_arms(pops: dict) -> "dict | None":
    if len(pops) != 2:
        return None
    (a_name, a), (b_name, b) = pops.items()
    shared = set(a["_members"]) & set(b["_members"])
    x, y = np.array(a["_members"], dtype=np.int16), np.array(b["_members"], dtype=np.int16)
    nearest_a = np.array([(y != row).sum(axis=1).min() for row in x])
    nearest_b = np.array([(x != row).sum(axis=1).min() for row in y])
    return {"arms": [a_name, b_name], "sequences_in_both": len(shared), "consensus_hamming": int(sum(u != v for u, v in zip(a["consensus"], b["consensus"]))),
            "positions_where_the_consensus_differs": [p for p, (u, v) in enumerate(zip(a["consensus"], b["consensus"])) if u != v],
            "mean_distance_to_the_nearest_of_the_other_arm": {a_name: float(nearest_a.mean()), b_name: float(nearest_b.mean())},
            "smallest_distance_between_the_arms": int(min(nearest_a.min(), nearest_b.min()))}


# ------------------------------------------------------------------ single substitutions


def substitutions(sequence, states: int) -> list[tuple]:
    """Every single-position substitution, in order of position and state."""
    out = []
    for p in range(len(sequence)):
        for s in range(states):
            if s != sequence[p]:
                out.append((p, s, tuple(sequence[:p]) + (s,) + tuple(sequence[p + 1:])))
    return out


def scan(instance, oracle, name: str, index: int, sequence: tuple, parent_fitness: float, known: dict) -> tuple[dict, list[dict]]:
    """Score every single substitution of one representative and count the outcomes."""
    mutants = substitutions(sequence, instance.config.num_states)
    result = oracle.score(np.array([m[2] for m in mutants], dtype=np.int64), context={"phase": "single_substitution_scan", "arm": name, "representative": index})
    parent = alignments(instance, sequence)
    parent_vector = [m["presence"] for m in parent]
    matched = {p for m in parent for a in m["alignments"] for p in a["matched_positions"]}
    missing = {x["position"] for m in parent for a in m["alignments"] for x in a["missing"]}
    kind = lambda p: "matched motif element" if p in matched else ("missing motif element" if p in missing else "other")  # noqa: E731
    allowed = instance.transition_matrix > 0
    rows, outcome, by_kind, neutral_vectors, agree, compared = [], Counter(), {}, Counter(), 0, 0
    presence = instance.motif_presence(np.array([m[2] for m in mutants], dtype=np.int64)).tolist()
    for (p, s, mutant), raw, feasible, vector in zip(mutants, result.raw.tolist(), result.feasible.tolist(), presence):
        value = float(raw) if feasible else None
        o = "infeasible" if value is None else ("fitter" if value > parent_fitness else ("equally fit" if value == parent_fitness else "less fit"))
        outcome[o] += 1
        by_kind.setdefault(kind(p), Counter())[o] += 1
        if o == "equally fit":
            neutral_vectors["same motif presences" if vector == parent_vector else "other motif presences"] += 1
        if mutant in known:
            compared += 1
            agree += known[mutant][0] == value
        rows.append({"arm": name, "representative": index, "position": p, "from": int(sequence[p]), "to": s, "feasible": bool(feasible), "raw_score": value,
                     "motif_presence": vector, "outcome": o, "position_kind": kind(p)})
    completing = []
    for i, m in enumerate(parent):
        if m["presence"] == 1.0:
            continue
        for a in m["alignments"]:
            for x in a["missing"]:
                row = next(r for r in rows if r["position"] == x["position"] and r["to"] == x["needs"])
                p, s = x["position"], x["needs"]
                left = p == 0 or bool(allowed[sequence[p - 1], s])
                right = p == len(sequence) - 1 or bool(allowed[s, sequence[p + 1]])
                completing.append({"motif": i, "element": x["element"], "position": p, "needs": s, "has": x["has"], "position_holds_another_matched_element": p in matched,
                                   "transition_from_the_left_allowed": left, "transition_to_the_right_allowed": right, "outcome": row["outcome"], "raw_score": row["raw_score"],
                                   "motif_presence": row["motif_presence"]})
    fitter = [{k: r[k] for k in ("position", "from", "to", "raw_score", "motif_presence", "position_kind")} for r in rows if r["outcome"] == "fitter"]
    total = len(rows)
    summary = {"arm": name, "representative": index, "sequence": list(sequence), "fitness": parent_fitness, "motif_presence": parent_vector,
               "substitutions": total, "outcomes": {k: outcome.get(k, 0) for k in ("infeasible", "fitter", "equally fit", "less fit")},
               "feasible": total - outcome.get("infeasible", 0), "by_position_kind": {k: dict(v) for k, v in sorted(by_kind.items())},
               "positions_by_kind": {k: sum(kind(p) == k for p in range(len(sequence))) for k in ("matched motif element", "missing motif element", "other")},
               "equally_fit_by_motif_presence": dict(neutral_vectors), "fitter_substitutions": fitter, "completing_substitutions": completing,
               "mutants_with_an_earlier_label": compared, "earlier_labels_that_agree": agree}
    return summary, rows


def scan_summary(scans: list[dict]) -> dict:
    total = Counter()
    for s in scans:
        total.update(s["outcomes"])
    n = sum(total.values())
    feasible = n - total["infeasible"]
    kinds: dict[str, Counter] = {}
    for s in scans:
        for k, v in s["by_position_kind"].items():
            kinds.setdefault(k, Counter()).update(v)
    completing = [c for s in scans for c in s["completing_substitutions"]]
    reasons = Counter()
    for c in completing:
        if c["outcome"] == "infeasible":
            blocked = [side for side, ok in (("left", c["transition_from_the_left_allowed"]), ("right", c["transition_to_the_right_allowed"])) if not ok]
            reasons["infeasible: the transition " + " and ".join(f"on the {b}" for b in blocked) + " is not allowed"] += 1
        elif c["outcome"] == "fitter":
            reasons["fitter"] += 1
        else:
            reasons[f"feasible, {c['outcome']}" + (": the position held a matched element of another motif" if c["position_holds_another_matched_element"] else "")] += 1
    neutral = Counter()
    for s in scans:
        neutral.update(s["equally_fit_by_motif_presence"])
    return {"representatives": len(scans), "substitutions": n, "outcomes": dict(total), "feasible": feasible,
            "share_of_all": {k: v / n for k, v in total.items()}, "share_of_feasible": {k: v / feasible for k, v in total.items() if k != "infeasible"} if feasible else {},
            "by_position_kind": {k: dict(v) for k, v in sorted(kinds.items())},
            "representatives_with_a_fitter_substitution": sum(s["outcomes"]["fitter"] > 0 for s in scans),
            "fitter_substitutions": sum(s["outcomes"]["fitter"] for s in scans),
            "best_fitness_reached": max((f["raw_score"] for s in scans for f in s["fitter_substitutions"]), default=None),
            "equally_fit_by_motif_presence": dict(neutral),
            "completing_substitutions": len(completing), "completing_substitution_outcomes": dict(reasons.most_common()),
            "completing_blocked_by_exactly_one_transition": sum(c["outcome"] == "infeasible" and c["transition_from_the_left_allowed"] != c["transition_to_the_right_allowed"]
                                                                for c in completing),
            "mutants_with_an_earlier_label": sum(s["mutants_with_an_earlier_label"] for s in scans),
            "earlier_labels_that_agree": sum(s["earlier_labels_that_agree"] for s in scans)}


# ------------------------------------------------------------------ run


def prepare(config: dict):
    from llome_es.oracle import load_f2

    instance = load_f2()
    if instance.instance_id != config["oracle"]["instance_id"]:
        raise SystemExit("the committed oracle instance is not the one the configuration names")
    arms = {name: load_labels(arm) for name, arm in config["arms"].items()}
    pops = {name: population(instance, arm, config["plateau_fitness"], config["context_levels_from"]) for name, arm in arms.items()}
    reps = {name: representatives(pop, config["representatives"]) for name, pop in pops.items()}
    budget = sum(len(r) for r in reps.values()) * instance.config.dim * (instance.config.num_states - 1)
    if config["oracle"]["budget"] != budget:
        raise SystemExit(f"the oracle cap must be the number of single substitutions of the representatives, {budget}")
    return instance, arms, pops, reps


def check(config: dict) -> dict:
    instance, arms, pops, reps = prepare(config)
    return {"name": config["name"], "approved": config["approval"]["approved"], "needs_a_gpu": False, "interpretation": verify_interpretation(instance, arms),
            "plateau_fitness": config["plateau_fitness"], "plateau_sequences": {name: pop["sequences"] for name, pop in pops.items()},
            "representatives": {name: len(r) for name, r in reps.items()}, "single_substitutions": config["oracle"]["budget"], "oracle_cap": config["oracle"]["budget"]}


def public(pop: dict) -> dict:
    return {k: v for k, v in pop.items() if not k.startswith("_")}


def run(config: dict, out_dir: Path) -> int:
    from llome_es.oracle import TrackedOracle

    if not config["approval"]["approved"]:
        raise SystemExit(f"configuration {config['name']} is not approved")
    instance, arms, pops, reps = prepare(config)
    out_dir = out_dir.resolve()
    if (out_dir.exists() and any(out_dir.iterdir())) or any(out_dir == arm["run_dir"] or arm["run_dir"] in out_dir.parents for arm in arms.values()):
        raise SystemExit(f"{recorded(out_dir)} must be a new folder outside the runs")
    interpretation = verify_interpretation(instance, arms)
    if interpretation["labels_that_are_not_the_product_of_the_motif_presences"]:
        raise RuntimeError("a label is not the product of the motif presences: the interpretation of the fitness does not hold")
    out_dir.mkdir(parents=True, exist_ok=True)
    identity = {"kind": "landscape_single_substitutions", "name": config["name"], "instance_id": instance.instance_id, "infeasible_reward": config["oracle"]["infeasible_reward"],
                "sources": {name: {"run": arm["run"], "ledger_sha256": arm["hashes"]["ledger_sha256"]} for name, arm in arms.items()},
                "plateau_fitness": config["plateau_fitness"], "representatives": config["representatives"], "initial_dataset": None,
                "labels_enter_an_optimization_archive": False}
    oracle = TrackedOracle(instance, infeasible_reward=config["oracle"]["infeasible_reward"], budget=config["oracle"]["budget"], ledger_path=out_dir / LEDGER,
                           experiment_id=f"marge-diagnostic-{config['name']}", config=identity)
    known = {}
    for arm in arms.values():
        known.update(arm["labels"])
    scans, rows, chosen = {}, [], {}
    for name, pop in pops.items():
        members, picks = pop["_members"], reps[name]
        distance = pop["_distance"][np.ix_(picks, picks)]
        chosen[name] = [{"representative": k, "sequence": list(members[i]), "label_from": arms[name]["labels"][members[i]][1], "family": int(pop["_family"][i]),
                         "family_size": int((pop["_family"] == pop["_family"][i]).sum()),
                         "distance_to_the_nearest_other_representative": int(np.sort(distance[k])[1]) if len(picks) > 1 else None,
                         "motif_presence": [m["presence"] for m in alignments(instance, members[i])],
                         "alignments": alignments(instance, members[i])} for k, i in enumerate(picks)]
        scans[name] = []
        for k, i in enumerate(picks):
            summary, mutants = scan(instance, oracle, name, k, members[i], arms[name]["labels"][members[i]][0], known)
            scans[name].append(summary)
            rows.extend(mutants)
    with (out_dir / MUTANTS).open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    if any(sha256(arm["run_dir"] / "run.json") != arm["hashes"]["run_json_sha256"] or sha256(arm["run_dir"] / "oracle_ledger.jsonl") != arm["hashes"]["ledger_sha256"]
           for arm in arms.values()):
        raise RuntimeError("a run's record or ledger changed while the diagnostic ran")
    everything = [s for name in scans for s in scans[name]]
    record = {
        "diagnostic": config["name"], "purpose": config["purpose"], "approval": config["approval"], "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_state(), "command": "python scripts/landscape_diagnostics.py " + " ".join(recorded(Path(a)) if Path(a).is_absolute() else a for a in sys.argv[1:]),
        "device": "cpu", "model_loaded": False,
        "sources": {name: {"run": arm["run"], "diagnostic": config["arms"][name].get("diagnostic"), **arm["hashes"], "labels": len(arm["labels"]),
                           "labels_from_the_run": arm["run_labels"]} for name, arm in arms.items()},
        "instance": {"instance_id": instance.instance_id, "states": instance.config.num_states, "length": instance.config.dim, "motifs": instance.motifs.tolist(),
                     "spacings": instance.spacings.tolist(), "offsets": offsets_of(instance).tolist(), "motif_length": instance.config.motif_length,
                     "quantization": instance.config.quantization, "allowed_transitions": int((instance.transition_matrix > 0).sum()),
                     "transitions": instance.config.num_states ** 2, "attainable_values": attainable_values(instance)},
        "interpretation": interpretation, "plateau_fitness": config["plateau_fitness"],
        "population": {name: public(pop) for name, pop in pops.items()}, "between_arms": between_arms(pops),
        "representatives": {"rule": "the medoid of the arm's plateau population (smallest total Hamming distance to the others), then repeatedly the sequence whose smallest "
                                    "Hamming distance to those already chosen is largest; ties go to the lexicographically smallest sequence", **chosen},
        "oracle": {"instance_id": instance.instance_id, "experiment_id": oracle.experiment_id, "config_fingerprint": oracle.config_fingerprint, "ledger": LEDGER,
                   "budget": config["oracle"]["budget"], "infeasible_reward": config["oracle"]["infeasible_reward"], **oracle.counters(), "cache_started_empty": True,
                   "labels_enter_an_optimization_archive": False},
        "scan": {"by_arm": {name: scan_summary(s) for name, s in scans.items()}, "all": scan_summary(everything), "representatives": scans},
    }
    (out_dir / RECORD).write_text(json.dumps(record, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    (out_dir / REPORT).write_text(render(record) + "\n", encoding="utf-8", newline="\n")
    c = oracle.counters()
    print(f"scored {c['oracle_calls_total']:,} single substitutions ({c['oracle_calls_unique']:,} new evaluations); wrote {recorded(out_dir / REPORT)}")
    return 0


# ------------------------------------------------------------------ report


def pct(x) -> str:
    return "" if x is None else f"{100 * x:.1f}%"


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]


def show(sequence) -> str:
    return " ".join(str(v) for v in sequence)


def render(record: dict) -> str:
    inst, o, plateau = record["instance"], record["oracle"], record["plateau_fitness"]
    title = lambda name: ARM_TITLES.get(name, name)  # noqa: E731
    v = record["interpretation"]
    lines = [
        f"# Fitness landscape at the plateau: `{record['diagnostic']}`", "",
        f"{record['created_utc']}, commit `{(record['git']['commit'] or 'unknown')[:7]}`{' (modified tree)' if record['git']['dirty'] else ''}. CPU only: no model was loaded and "
        "nothing was generated. Strictly offline: motif-level information and the mutants' labels stay in this folder and its ledger, and reach no optimizer.", "",
        record["purpose"], "",
        "## 1. What the fitness means", "",
        f"- The instance (`{inst['instance_id']}`): sequences of length {inst['length']} over {inst['states']} states; {len(inst['motifs'])} motifs of {inst['motif_length']} "
        f"elements, each with a fixed spacing; quantization {inst['quantization']}. {inst['allowed_transitions']} of the {inst['transitions']} transitions between "
        "consecutive states are allowed; a sequence with any other transition is infeasible.",
        "- For a feasible sequence the oracle takes, for each motif, the largest number of the motif's elements found at the motif's spacing at any placement in the "
        f"sequence, divides it by {inst['motif_length']}, and multiplies the four fractions (`EhrlichOracle.motif_presence`, `score`).",
        f"- Verified on every label the two runs, their unselected-pool diagnostics and the GA archive hold: {v['labels_checked']:,} sequences ({v['feasible']:,} feasible), "
        f"{v['labels_that_are_not_the_product_of_the_motif_presences']} labels differ from that product.", "",
    ]
    lines += table(["Motif", "Elements", "Offsets of the elements from the first"], [[i, show(m), show(off)] for i, (m, off) in enumerate(zip(inst["motifs"], inst["offsets"]))]) + [""]
    near = [a for a in inst["attainable_values"] if a["fitness"] >= 0.28]
    lines += ["Values the fitness can take from 0.28 up, with the motif fractions that give them (in any order of the motifs):", ""]
    lines += table(["Fitness", "Motif fractions"], [[f"{a['fitness']:.6g}", "; ".join("(" + ", ".join(f"{p:g}" for p in c) + ")" for c in a["motif_presences"])] for a in near]) + [""]
    only = next(a for a in inst["attainable_values"] if a["fitness"] == plateau)["motif_presences"]
    higher = [c for a in inst["attainable_values"] if a["fitness"] > plateau for c in a["motif_presences"]]
    fewest = min((sum(p == 1.0 for p in c) for c in higher), default=None)
    lines += [f"**{plateau:.6g} is {' or '.join('(' + ', '.join(f'{p:g}' for p in c) + ')' for c in only)}** in some order of the motifs."
              + ("" if fewest is None else f" Every value above {plateau:.6g} needs at least {fewest} complete motif{'s' if fewest != 1 else ''}."), "",
              "## 2. The plateau sequences", ""]
    rows = []
    for name, pop in record["population"].items():
        rows.append([title(name), f"{pop['sequences']:,}", f"{pop['scored_by_the_run']:,}", f"{pop['labelled_only_by_the_unselected_pool_diagnostic']:,}", pop["above_the_plateau"],
                     f"{pop['mean_pairwise_hamming']:.2f}", pop["families"], f"{pop['largest_family']:,}"])
    lines += table(["Arm", f"Distinct sequences at {plateau:.6g}", "Scored by the run", "Labelled only afterwards (unselected)", "Above the plateau", "Mean pairwise Hamming", "Families",
                    "Largest family"], rows) + ["", "### Motif-score vectors", "", "Fractions of motifs 0, 1, 2, 3 in that order.", ""]
    vectors = sorted({k for pop in record["population"].values() for k in pop["motif_presence_vectors"]}, reverse=True)
    lines += table(["Vector (motif 0, 1, 2, 3)"] + [title(n) for n in record["population"]],
                   [[k] + [f"{pop['motif_presence_vectors'].get(k, 0):,}" for pop in record["population"].values()] for k in vectors]) + [""]
    lines += ["Levels below the plateau that the arms' labelled sequences hold (fractions sorted, largest first):", ""]
    rows = []
    for name, pop in record["population"].items():
        for lv, counts in pop["levels_below_the_plateau"].items():
            rows.append([title(name), lv, "; ".join(f"({k}): {n:,}" for k, n in counts.items())])
    lines += table(["Arm", "Fitness", "Motif fractions: sequences"], rows) + ["", "### Each motif: complete or partial, where, and what is missing", ""]
    for name, pop in record["population"].items():
        rows = []
        for m in pop["motifs"]:
            starts = ", ".join(f"{k} ({n:,})" for k, n in m["start_of_the_complete_motif"].items()) or "none"
            partial = ", ".join(f"{k} ({n:,})" for k, n in m["start_of_the_best_partial_placement"].items()) or "none"
            miss = "; ".join(f"element {x['element']} (state {x['needs']}) at position {x['position']}, which holds {x['has']}: {x['placements']:,}" for x in m["most_common_missing"][:3])
            rows.append([m["motif"], show(m["elements"]), f"{m['complete_in']:,}", f"{m['partial_in']:,}", starts, partial,
                         ", ".join(f"{k}: {n:,}" for k, n in m["missing_element_counts"].items()) or "", miss])
        lines += [f"**{title(name)}**", ""] + table(["Motif", "Elements", "Complete in", "Partial in", "Start of the complete motif (sequences)",
                                                     "Start of the best partial placement (placements)", "Missing element index: placements", "Most common missing elements"], rows) + [""]
    lines += ["### Variation by position", "",
              "*Motif position*: a position that holds a matched motif element in at least half of the arm's plateau sequences.", ""]
    rows = []
    for name, pop in record["population"].items():
        w = pop["variation"]
        rows.append([title(name), w["positions_holding_a_matched_motif_element_in_at_least_half"], w["other_positions"], f"{w['mean_entropy_bits_motif_positions']:.3f}",
                     f"{w['mean_entropy_bits_other_positions']:.3f}", pct(w["mean_consensus_share_motif_positions"]), pct(w["mean_consensus_share_other_positions"]),
                     f"{w['mean_distinct_states_motif_positions']:.1f}", f"{w['mean_distinct_states_other_positions']:.1f}"])
    lines += table(["Arm", "Motif positions", "Other positions", "Mean entropy, motif positions (bits)", "Mean entropy, other positions", "Mean consensus share, motif positions",
                    "Mean consensus share, other positions", "Mean distinct states, motif positions", "Mean distinct states, other positions"], rows) + [""]
    names = list(record["population"])
    head = ["Position"] + [c for n in names for c in (f"{title(n)}: consensus (share)", "entropy", "matched in", "role")]
    rows = []
    for p in range(inst["length"]):
        row = [p]
        for n in names:
            x = record["population"][n]["positions"][p]
            role = "" if x["most_common_role"] is None or x["matched_share"] < 0.05 else f"motif {x['most_common_role']['motif']}, element {x['most_common_role']['element']}"
            row += [f"{x['consensus']} ({pct(x['consensus_share'])})", f"{x['entropy_bits']:.2f}", pct(x["matched_share"]), role]
        rows.append(row)
    lines += table(head, rows) + [""]
    b = record["between_arms"]
    if b:
        lines += ["### The two arms' populations", "",
                  f"- Sequences at the plateau found by both arms: {b['sequences_in_both']}.",
                  f"- The two consensus sequences differ at {b['consensus_hamming']} of {inst['length']} positions ({', '.join(map(str, b['positions_where_the_consensus_differs']))}).",
                  "- Mean Hamming distance from a plateau sequence to the nearest plateau sequence of the other arm: "
                  + ", ".join(f"{title(k)} {val:.1f}" for k, val in b["mean_distance_to_the_nearest_of_the_other_arm"].items())
                  + f"; the smallest distance between the arms is {b['smallest_distance_between_the_arms']}.", ""]
        for n in names:
            lines += [f"- {title(n)} consensus: `{show(record['population'][n]['consensus'])}`"]
        lines += [""]

    lines += ["## 3. Single substitutions of the representatives", "",
              f"Rule: {record['representatives']['rule']}.", ""]
    rows = []
    for name in names:
        for r in record["representatives"][name]:
            rows.append([title(name), r["representative"], f"`{show(r['sequence'])}`", ", ".join(f"{p:g}" for p in r["motif_presence"]), r["label_from"],
                         f"{r['family']} ({r['family_size']:,})", r["distance_to_the_nearest_other_representative"]])
    lines += table(["Arm", "#", "Sequence", "Motif fractions", "Label from", "Family (size)", "Hamming to the nearest other representative"], rows) + [""]
    s = record["scan"]
    lines += [f"Every single-position substitution of each representative ({inst['length']} positions x {inst['states'] - 1} other states) was scored: "
              f"{o['oracle_calls_total']:,} submissions, **{o['oracle_calls_unique']:,} new oracle evaluations** on the ledger `{o['ledger']}` "
              f"(experiment `{o['experiment_id']}`, cap {o['budget']:,}, cache empty at the start).", ""]
    rows = []
    for label, x in [(title(n), s["by_arm"][n]) for n in names] + [("Both arms", s["all"])]:
        oc, n = x["outcomes"], x["substitutions"]
        rows.append([label, x["representatives"], f"{n:,}", f"{x['feasible']:,} ({pct(x['feasible'] / n)})", f"{oc.get('fitter', 0):,} ({pct(oc.get('fitter', 0) / n)})",
                     f"{oc.get('equally fit', 0):,} ({pct(oc.get('equally fit', 0) / n)})", f"{oc.get('less fit', 0):,} ({pct(oc.get('less fit', 0) / n)})",
                     f"{oc.get('infeasible', 0):,} ({pct(oc.get('infeasible', 0) / n)})", x["representatives_with_a_fitter_substitution"],
                     "" if x["best_fitness_reached"] is None else f"{x['best_fitness_reached']:.6g}"])
    lines += table(["", "Representatives", "Substitutions", "Feasible", "Fitter", "Equally fit", "Less fit", "Infeasible", "Representatives with a fitter substitution",
                    "Best fitness reached"], rows) + ["", "Shares of the feasible substitutions: "
                                                      + "; ".join(f"{title(n) if n in s['by_arm'] else n}: " + ", ".join(f"{k} {pct(val)}" for k, val in x["share_of_feasible"].items())
                                                                  for n, x in list(s["by_arm"].items()) + [("both arms", s["all"])]) + ".", "",
                                                      "By the kind of position in the parent sequence:", ""]
    rows = []
    for k, c in s["all"]["by_position_kind"].items():
        n = sum(c.values())
        rows.append([k, f"{n:,}"] + [f"{c.get(x, 0):,} ({pct(c.get(x, 0) / n)})" for x in ("fitter", "equally fit", "less fit", "infeasible")])
    lines += table(["Position holds", "Substitutions", "Fitter", "Equally fit", "Less fit", "Infeasible"], rows) + [""]
    e = s["all"]["equally_fit_by_motif_presence"]
    lines += [f"Equally fit substitutions: {e.get('same motif presences', 0):,} keep every motif's fraction, {e.get('other motif presences', 0):,} change which motifs "
              "hold which fraction (a neutral move between motif configurations).", "",
              "### The substitutions that would complete a motif", "",
              "For each representative and each motif that is not complete, the substitution that puts the missing element in place at a best placement.", ""]
    lines += table(["Outcome", "Substitutions"], [[k, n] for k, n in s["all"]["completing_substitution_outcomes"].items()]) + [""]
    rows = []
    for name in names:
        for r in s["representatives"][name]:
            oc = r["outcomes"]
            comp = "; ".join(f"motif {c['motif']} el. {c['element']} @ {c['position']} ({c['has']}→{c['needs']}): "
                             + (c["outcome"] if c["outcome"] != "infeasible" else "infeasible ("
                                + "/".join(side for side, ok in (("left", c["transition_from_the_left_allowed"]), ("right", c["transition_to_the_right_allowed"])) if not ok) + ")")
                             for c in r["completing_substitutions"])
            rows.append([title(name), r["representative"], r["feasible"], oc["fitter"], oc["equally fit"], oc["less fit"], oc["infeasible"], comp])
    lines += table(["Arm", "#", "Feasible", "Fitter", "Equally fit", "Less fit", "Infeasible", "Completing substitutions and their outcome"], rows) + [""]
    fitter = [(title(n), r["representative"], f) for n in names for r in s["representatives"][n] for f in r["fitter_substitutions"]]
    if fitter:
        lines += ["### Fitter single substitutions", ""]
        lines += table(["Arm", "#", "Position", "From", "To", "Fitness", "Motif fractions"],
                       [[a, k, f["position"], f["from"], f["to"], f"{f['raw_score']:.6g}", ", ".join(f"{p:g}" for p in f["motif_presence"])] for a, k, f in fitter]) + [""]
    else:
        lines += [f"**No representative has a single substitution above {plateau:.6g}.**", ""]
    lines += ["## Accounting", "",
              f"- New oracle evaluations of this diagnostic: {o['oracle_calls_unique']:,} ({o['oracle_calls_total']:,} submissions, {o['cache_hits']:,} repeats), on its own ledger. "
              "Calibration cost of the branch; in no archive, curve or table of the iterative runs.",
              f"- {s['all']['mutants_with_an_earlier_label']:,} of the mutants already had a label from a run or an unselected-pool diagnostic; "
              f"{s['all']['earlier_labels_that_agree']:,} of those labels agree.",
              "- The runs' records and ledgers have the same hashes after the diagnostic as before."]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--check", action="store_true", help="verify the configuration and the runs; score nothing, write nothing")
    parser.add_argument("--report-only", action="store_true", help="rewrite report.md from landscape.json")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.check:
        print(json.dumps(check(config), indent=2))
        print("inputs verified; nothing was scored")
        return 0
    if args.out_dir is None:
        raise SystemExit("--out-dir is required")
    if args.report_only:
        (args.out_dir / REPORT).write_text(render(read_json(args.out_dir / RECORD)) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {recorded(args.out_dir / REPORT)}")
        return 0
    return run(config, args.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
