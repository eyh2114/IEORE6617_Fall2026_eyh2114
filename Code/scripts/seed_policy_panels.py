"""Experiment 3C: alternative seed populations for the plateau state, from what the primary optimizer knows.

Part D of the second bottleneck instruction (docs/BOTTLENECK.md). For each
finished arm, three seed panels of the same size as the runner's (which is
the first policy, ``plateau_seed_panels.py``):

``diverse``  Hamming-diverse selection among the elite: of the archive's
             sequences at the incumbent's fitness, repeatedly the one farthest
             (largest smallest Hamming distance) from those already chosen.
``mixed``    the first ``elite`` seeds of the runner's panel, and ``lower``
             sequences of lower fitness (at least ``lower_fitness_floor``),
             each the farthest from the seeds already chosen.
``lineage``  seeds from different historical search lineages: the first
             ``incumbent_lineage`` seeds of the runner's panel, and the fittest
             ``per_lineage`` members of each of the next lineages in order of
             the best fitness a lineage reached.

A *lineage* is the GA sequence a sequence descends from: its parent is the
nearest of the seeds it was reached from in the round the run first scored
it, and so on back to the GA archive.

**Only what the primary optimizer has**: sequences, their ancestry in the
run's own round files, and the fitness labels of the arm's own archive (the
GA archive and the run's ledger). No label of a diagnostic, no motif
information and no knowledge of where improvements are enters a panel
(``tests/test_bottleneck_diagnostics.py``). Ties are broken by a seeded
priority of the sequence. No model, no GPU, no oracle call.

    python scripts/seed_policy_panels.py --config configs/diagnostics/NAME.json --check
    python scripts/seed_policy_panels.py --config configs/diagnostics/NAME.json --out-dir results/marge/NEW_FOLDER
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

from diagnostics_common import diversity, load_arm  # noqa: E402
from plateau_seed_panels import RECORD, load_panels, panel_digest  # noqa: E402
from score_unselected_pools import git_state, level, read_json, read_jsonl, recorded  # noqa: E402

CONFIG_KEYS = {"name", "purpose", "approval", "arms", "top_panels", "seeds", "priority_seed", "policies"}
POLICIES = ("diverse", "mixed", "lineage")


def load_config(path: Path) -> dict:
    config = read_json(path)
    if set(config) != CONFIG_KEYS or set(config["policies"]) != set(POLICIES):
        raise SystemExit(f"the configuration must have exactly the fields {sorted(CONFIG_KEYS)} and the policies {POLICIES}")
    p = config["policies"]
    if p["mixed"]["elite"] + p["mixed"]["lower"] != config["seeds"] or p["lineage"]["incumbent_lineage"] > config["seeds"]:
        raise SystemExit("a policy does not add up to the number of seeds")
    return config


def ancestry(arm: dict) -> dict:
    """Each labelled sequence's parent: ``None`` for a GA sequence, otherwise the nearest of the seeds it was reached from in the round the run first scored it."""
    parent: dict = {s: None for s, (_, when) in arm["known"].items() if when == 0}
    for t in range(1, arm["record"]["completed_rounds"] + 1):
        folder = arm["run_dir"] / f"round_{t:02d}"
        seeds = [tuple(s) for s in read_json(folder / "seeds.json")["seeds"]]
        for row in read_jsonl(folder / "scored.jsonl"):
            s = tuple(row["sequence"])
            if s in parent:
                continue
            reached_from = [seeds[j] for j in row["seed_indices"]]
            parent[s] = min(reached_from, key=lambda c: (sum(a != b for a, b in zip(s, c)), c))
    return parent


def lineage_of(parent: dict, s: tuple) -> tuple:
    """The GA sequence ``s`` descends from."""
    seen = set()
    while parent[s] is not None and s not in seen:
        seen.add(s)
        s = parent[s]
    return s


def farthest_point(candidates: list[tuple], k: int, priority, chosen: "list[tuple] | None" = None) -> list[tuple]:
    """``k`` of ``candidates``, each the one whose smallest Hamming distance to those already chosen is largest; ties, and the first pick, by smallest priority."""
    candidates = sorted(set(candidates) - set(chosen or []), key=priority)
    if len(candidates) < k:
        raise SystemExit(f"only {len(candidates)} candidates for {k} seeds")
    x = np.array(candidates, dtype=np.int16)
    nearest = np.full(len(candidates), np.iinfo(np.int32).max, dtype=np.int64)
    for s in chosen or []:
        nearest = np.minimum(nearest, (x != np.array(s, dtype=np.int16)).sum(axis=1))
    picked: list[int] = []
    for _ in range(k):
        i = int(np.argmax(nearest))  # the first of equals: the smallest priority
        picked.append(i)
        nearest = np.minimum(nearest, (x != x[i]).sum(axis=1))
        nearest[i] = -1
    return [candidates[i] for i in picked]


def build_arm(config: dict, name: str, spec: dict, top: dict) -> dict:
    from llome_es.search import selection_priority

    arm = load_arm({k: v for k, v in spec.items() if k != "diagnostic"}, rounds=[])  # the arm's own labels only
    if top["run"] != arm["run"] or top["ledger_sha256"] != arm["hashes"]["ledger_sha256"]:
        raise SystemExit(f"the runner's panel of {name} was not built from this run")
    fitness = {s: f for s, (f, _) in arm["known"].items() if f is not None}
    parent = ancestry(arm)
    if any(s not in parent for s in fitness):
        raise SystemExit(f"{name}: a labelled sequence has no recorded origin")
    priority = lambda s: (selection_priority(s, config["priority_seed"]), s)  # noqa: E731
    n, incumbent, p = config["seeds"], max(fitness.values()), config["policies"]
    elite = [s for s, f in fitness.items() if f == incumbent]
    runner = list(top["seeds"])
    if len(runner) != n or any(fitness.get(s) != incumbent for s in runner):
        raise SystemExit(f"{name}: the runner's panel is not {n} seeds at the incumbent's fitness")
    lineage = {s: lineage_of(parent, s) for s in fitness}
    best = Counter()
    for s, root in lineage.items():
        best[root] = max(best[root], fitness[s])
    order = sorted(best, key=lambda root: (-best[root], priority(root)))  # lineages by the best fitness they reached

    panels = {}
    panels["diverse"] = farthest_point(elite, n, priority)
    kept = runner[: p["mixed"]["elite"]]
    lower = [s for s, f in fitness.items() if p["mixed"]["lower_fitness_floor"] <= f < incumbent]
    panels["mixed"] = kept + farthest_point(lower, p["mixed"]["lower"], priority, kept)
    seeds = runner[: p["lineage"]["incumbent_lineage"]]
    own = {lineage[s] for s in seeds}
    used = []
    for root in order:
        if len(seeds) >= n:
            break
        if root in own:
            continue
        members = sorted((s for s in fitness if lineage[s] == root), key=lambda s: (-fitness[s], priority(s)))[: min(p["lineage"]["per_lineage"], n - len(seeds))]
        seeds += members
        used.append({"best_fitness": best[root], "seeds": len(members)})
    panels["lineage"] = seeds

    out = {}
    for policy, chosen in panels.items():
        if len(chosen) != n or len(set(chosen)) != n or any(s not in fitness for s in chosen):
            raise SystemExit(f"{name}/{policy}: not {n} distinct feasible sequences of the arm's archive")
        values = [fitness[s] for s in chosen]
        out[f"{name}-{policy}"] = {
            "arm": name, "policy": policy, "run": arm["run"], "ledger_sha256": arm["hashes"]["ledger_sha256"], "incumbent_fitness": incumbent,
            "fitness_counts": {level(f): c for f, c in sorted(Counter(values).items(), reverse=True)}, "at_the_incumbent": sum(f == incumbent for f in values),
            "diversity": diversity(chosen), "lineages": len({lineage[s] for s in chosen}), "in_the_runner_s_panel": len(set(chosen) & set(runner)),
            "sha256": panel_digest(chosen), "fitness": values, "seeds": [list(s) for s in chosen],
        }
    out[f"{name}-lineage"]["other_lineages"] = used
    summary = {"feasible_labelled_sequences": len(fitness), "incumbent_fitness": incumbent, "at_the_incumbent": len(elite),
               "lineages_at_the_incumbent": len({lineage[s] for s in elite}), "lineages_with_a_feasible_sequence": len(best),
               "best_fitness_of_the_fittest_lineages": [best[root] for root in order[:8]], "lower_fitness_candidates_of_the_mixed_policy": len(lower),
               "the_runner_s_panel": {"diversity": diversity(runner), "lineages": len({lineage[s] for s in runner})}}
    return {"panels": out, "summary": summary}


def build(config: dict) -> dict:
    top = load_panels(config["top_panels"]["folder"], config["top_panels"]["sha256"])
    panels, arms = {}, {}
    for name, spec in config["arms"].items():
        built = build_arm(config, name, spec, top[name])
        panels.update(built["panels"])
        arms[name] = built["summary"]
    return {"panels": panels, "arms": arms}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--check", action="store_true", help="build the panels and print their summary; writes nothing")
    args = parser.parse_args()
    config = load_config(args.config)
    built = build(config)
    summary = {"arms": built["arms"], "panels": {name: {k: v for k, v in p.items() if k not in ("seeds", "fitness")} for name, p in built["panels"].items()}}
    if args.check:
        print(json.dumps({"name": config["name"], "needs_a_gpu": False, "oracle_evaluations": 0, **summary}, indent=1))
        return 0
    if args.out_dir is None:
        parser.error("--out-dir is required")
    if not config["approval"]["approved"]:
        raise SystemExit(f"configuration {config['name']} is not approved")
    out_dir = args.out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{recorded(out_dir)} must be a new folder")
    out_dir.mkdir(parents=True, exist_ok=True)
    record = {"name": config["name"], "purpose": config["purpose"], "approval": config["approval"], "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "git": git_state(), "device": "cpu", "model_loaded": False, "oracle_evaluations": 0, "policies": config["policies"], "priority_seed": config["priority_seed"],
              "uses": "sequences, their ancestry in the run's round files, and the fitness labels of the arm's own archive (the GA archive and the run's ledger)",
              "labels_of_diagnostics_read": False, "motif_information_read": False, **built}
    (out_dir / RECORD).write_text(json.dumps(record, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=1))
    print(f"wrote {recorded(out_dir / RECORD)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
