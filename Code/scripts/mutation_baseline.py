"""Conventional mutation from the plateau seeds: uniform substitutions at fixed Hamming distances. Offline.

Part B of the second bottleneck instruction (docs/BOTTLENECK.md). From each
arm's fixed seed panel (``plateau_seed_panels.py``), a proposal is made by

- choosing a seed uniformly,
- choosing ``d`` positions uniformly without replacement,
- replacing the state at each with one drawn uniformly from the other states.

Nothing else enters a proposal: no motif, no missing state, no transition
rule, no fitness label (``propose`` takes the seeds and a random generator and
nothing more). Proposals are deduplicated within a replication; one the arm's
own archive already holds a label for is answered from that label and is not
a new evaluation, as in the runner. A replication ends at a fixed number of
new unique oracle evaluations. Several independent replications per panel and
distance.

    python scripts/mutation_baseline.py --config configs/diagnostics/NAME.json --check
    python scripts/mutation_baseline.py --config configs/diagnostics/NAME.json --out-dir results/marge/NEW_FOLDER
    python scripts/mutation_baseline.py --config configs/diagnostics/NAME.json --out-dir results/marge/FOLDER --report-only

This is a diagnostic, not a change of the primary algorithm: its labels are on
its own ledger and enter no archive. No model, no GPU.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from diagnostics_common import load_arm  # noqa: E402
from plateau_seed_panels import load_panels  # noqa: E402
from score_unselected_pools import git_state, level, read_json, recorded, sha256  # noqa: E402

RECORD, REPORT, LEDGER, ROWS = "mutation.json", "report.md", "mutation_ledger.jsonl", "mutants.jsonl"
CONFIG_KEYS = {"name", "purpose", "approval", "arms", "panels", "incumbent_fitness", "distances", "replications", "evaluations", "seed", "thresholds", "max_proposals_per_evaluation",
               "oracle"}
ARM_TITLES = {"marge": "MargE", "frozen": "Frozen SFT"}


def load_config(path: Path) -> dict:
    config = read_json(path)
    if set(config) != CONFIG_KEYS:
        raise SystemExit(f"the configuration must have exactly the fields {sorted(CONFIG_KEYS)}")
    logical = len(config["arms"]) * len(config["distances"]) * config["replications"] * config["evaluations"]
    if config["oracle"]["budget"] != logical:
        raise SystemExit(f"the oracle cap must be panels x distances x replications x evaluations, {logical}")
    return config


def propose(seeds: np.ndarray, distance: int, states: int, rng: np.random.Generator) -> tuple[int, np.ndarray]:
    """One proposal: a uniformly chosen seed with ``distance`` uniformly chosen positions set to uniformly chosen other states. Returns the seed's index and the sequence."""
    parent = int(rng.integers(len(seeds)))
    x = seeds[parent].copy()
    for p in rng.choice(x.shape[0], size=distance, replace=False):
        x[p] = (x[p] + 1 + rng.integers(states - 1)) % states  # one of the other states, uniformly
    return parent, x


def draw(seeds: np.ndarray, known: dict, distance: int, evaluations: int, states: int, rng: np.random.Generator, max_proposals: int) -> dict:
    """Proposals in order until ``evaluations`` distinct sequences without a label in ``known`` have been drawn (or ``max_proposals`` proposals made)."""
    seen: set = set()
    new, parents, known_labels, proposals, duplicates = [], [], [], 0, 0
    while len(new) < evaluations and proposals < max_proposals:
        parent, x = propose(seeds, distance, states, rng)
        proposals += 1
        key = tuple(int(v) for v in x)
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        if key in known:
            known_labels.append(known[key][0])
            continue
        new.append(key)
        parents.append(parent)
    return {"new": new, "parents": parents, "proposals": proposals, "duplicates": duplicates, "already_labelled_by_the_arm": len(known_labels),
            "already_labelled_and_feasible": sum(f is not None for f in known_labels)}


def measure(drawn: dict, feasible: np.ndarray, fitness: np.ndarray, parent_fitness: np.ndarray, incumbent: float, thresholds: list[float]) -> dict:
    """What one replication's new evaluations found, in the order they were made."""
    n = len(drawn["new"])
    parents = parent_fitness[np.array(drawn["parents"], dtype=np.int64)] if n else np.empty(0)
    with np.errstate(invalid="ignore"):
        fitter, equal, above = feasible & (fitness > parents), feasible & (fitness == parents), feasible & (fitness > incumbent)
        reach = {level(t): (int(np.flatnonzero(feasible & (fitness >= t))[0]) + 1 if (feasible & (fitness >= t)).any() else None) for t in thresholds}
    return {"new_evaluations": n, "proposals": drawn["proposals"], "duplicates": drawn["duplicates"], "already_labelled_by_the_arm": drawn["already_labelled_by_the_arm"],
            "feasible": int(feasible.sum()), "feasible_rate": float(feasible.mean()) if n else None,
            "mean_fitness_of_feasible": float(np.nanmean(fitness[feasible])) if feasible.any() else None,
            "fitness_counts": {level(v): int(c) for v, c in sorted(Counter(fitness[feasible].tolist()).items())},
            "fitter_than_the_parent": int(fitter.sum()), "equal_to_the_parent": int(equal.sum()), "less_fit_than_the_parent": int((feasible & ~fitter & ~equal).sum()),
            "above_the_incumbent": int(above.sum()), "parents_of_those_above_the_incumbent": len({drawn["parents"][i] for i in np.flatnonzero(above)}),
            "best_fitness": float(np.nanmax(fitness[feasible])) if feasible.any() else None, "evaluations_to_reach": reach}


def stat(values: list) -> "dict | None":
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {"mean": statistics.fmean(values), "sd": statistics.stdev(values) if len(values) > 1 else 0.0, "min": min(values), "max": max(values)}


def summarize(replications: list[dict], thresholds: list[float]) -> dict:
    keys = ("new_evaluations", "proposals", "duplicates", "already_labelled_by_the_arm", "feasible", "feasible_rate", "mean_fitness_of_feasible", "fitter_than_the_parent",
            "equal_to_the_parent", "less_fit_than_the_parent", "above_the_incumbent", "parents_of_those_above_the_incumbent")
    levels = sorted({k for r in replications for k in r["fitness_counts"]}, key=float)
    reach = {}
    for t in map(level, thresholds):
        costs = [r["evaluations_to_reach"][t] for r in replications if r["evaluations_to_reach"][t] is not None]
        reach[t] = {"replications_that_reached_it": len(costs), "median_evaluations": statistics.median(costs) if costs else None, "min_evaluations": min(costs) if costs else None,
                    "max_evaluations": max(costs) if costs else None, "evaluations": [r["evaluations_to_reach"][t] for r in replications]}
    best = [r["best_fitness"] for r in replications]
    return {"replications": len(replications), **{k: stat([r[k] for r in replications]) for k in keys},
            "replications_with_a_sequence_above_the_incumbent": sum(r["above_the_incumbent"] > 0 for r in replications),
            "best_fitness": {"min": min(best), "max": max(best), "counts": {level(v): c for v, c in sorted(Counter(best).items())}},
            "mean_fitness_counts": {k: statistics.fmean(r["fitness_counts"].get(k, 0) for r in replications) for k in levels}, "evaluations_to_reach": reach}


def prepare(config: dict):
    from llome_es.oracle import load_f2

    instance = load_f2()
    if instance.instance_id != config["oracle"]["instance_id"]:
        raise SystemExit("the committed oracle instance is not the one the configuration names")
    panels = load_panels(config["panels"]["folder"], config["panels"]["sha256"])
    arms = {}
    for name, spec in config["arms"].items():
        arm = load_arm({k: v for k, v in spec.items() if k != "diagnostic"}, rounds=[])  # the arm's own labels only: the GA archive and its ledger
        if panels[name]["run"] != arm["run"] or panels[name]["ledger_sha256"] != arm["hashes"]["ledger_sha256"]:
            raise SystemExit(f"the {name} panel was not built from the run the configuration names")
        best = max(f for f, _ in arm["known"].values() if f is not None)
        if best != config["incumbent_fitness"]:
            raise SystemExit(f"{name}: the best fitness the arm knows is {best}, not the configured incumbent")
        arms[name] = arm
    return instance, panels, arms


def check(config: dict) -> dict:
    instance, panels, arms = prepare(config)
    return {"name": config["name"], "approved": config["approval"]["approved"], "needs_a_gpu": False,
            "panels": {name: {"seeds": len(p["seeds"]), "sha256": p["sha256"], "labels_the_arm_holds": len(arms[name]["known"])} for name, p in panels.items()},
            "conditions": len(panels) * len(config["distances"]), "replications": config["replications"], "new_evaluations_per_replication": config["evaluations"],
            "oracle_cap": config["oracle"]["budget"]}


def run(config: dict, out_dir: Path) -> int:
    from llome_es.oracle import TrackedOracle

    if not config["approval"]["approved"]:
        raise SystemExit(f"configuration {config['name']} is not approved")
    instance, panels, arms = prepare(config)
    out_dir = out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{recorded(out_dir)} must be a new folder")
    out_dir.mkdir(parents=True, exist_ok=True)
    states, incumbent, thresholds = instance.config.num_states, config["incumbent_fitness"], config["thresholds"]
    identity = {"kind": "uniform_mutation_baseline", "name": config["name"], "instance_id": instance.instance_id, "infeasible_reward": config["oracle"]["infeasible_reward"],
                "panels": config["panels"]["sha256"], "distances": config["distances"], "replications": config["replications"], "evaluations": config["evaluations"],
                "seed": config["seed"], "initial_dataset": None, "labels_enter_an_optimization_archive": False}
    oracle = TrackedOracle(instance, infeasible_reward=config["oracle"]["infeasible_reward"], budget=config["oracle"]["budget"], ledger_path=out_dir / LEDGER,
                           experiment_id=f"marge-diagnostic-{config['name']}", config=identity)
    conditions, pooled = [], {}
    with (out_dir / ROWS).open("w", encoding="utf-8", newline="\n") as rows:
        for a, (name, panel) in enumerate(panels.items()):
            seeds, parent_fitness = np.array(panel["seeds"], dtype=np.int64), np.array(panel["fitness"], dtype=np.float64)
            for distance in config["distances"]:
                replications, above = [], set()
                for r in range(config["replications"]):
                    rng = np.random.default_rng([config["seed"], a, distance, r])
                    drawn = draw(seeds, arms[name]["known"], distance, config["evaluations"], states, rng, config["max_proposals_per_evaluation"] * config["evaluations"])
                    result = oracle.score(np.array(drawn["new"], dtype=np.int64), context={"phase": "uniform_mutation", "panel": name, "d": distance, "rep": r})
                    feasible = np.asarray(result.feasible, dtype=bool)
                    fitness = np.where(feasible, np.asarray(result.raw, dtype=np.float64), np.nan)
                    replications.append({"replication": r, **measure(drawn, feasible, fitness, parent_fitness, incumbent, thresholds)})
                    for order, (key, parent, ok, f) in enumerate(zip(drawn["new"], drawn["parents"], feasible.tolist(), fitness.tolist())):
                        rows.write(json.dumps({"panel": name, "distance": distance, "replication": r, "order": order + 1, "parent": parent, "sequence": list(key), "feasible": ok,
                                               "raw_score": f if ok else None}, allow_nan=False) + "\n")
                        if ok and f > incumbent:
                            above.add(key)
                conditions.append({"panel": name, "distance": distance, "replications": replications, "summary": summarize(replications, thresholds),
                                   "distinct_sequences_above_the_incumbent_over_all_replications": len(above)})
                pooled[(name, distance)] = above
                print(f"{name}, distance {distance}: done ({oracle.oracle_calls_unique:,} new evaluations on the ledger so far)", flush=True)
    for arm in arms.values():
        if sha256(arm["run_dir"] / "oracle_ledger.jsonl") != arm["hashes"]["ledger_sha256"]:
            raise RuntimeError("a run's ledger changed while the diagnostic ran")
    record = {
        "diagnostic": config["name"], "purpose": config["purpose"], "approval": config["approval"], "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_state(), "command": "python scripts/mutation_baseline.py " + " ".join(recorded(Path(a)) if Path(a).is_absolute() else a for a in sys.argv[1:]),
        "device": "cpu", "model_loaded": False, "incumbent_fitness": incumbent, "panels": config["panels"], "distances": config["distances"],
        "replications": config["replications"], "evaluations": config["evaluations"], "seed": config["seed"], "thresholds": thresholds,
        "proposal": "a uniformly chosen seed; d positions uniformly without replacement; each set to a state drawn uniformly from the other states. No motif, missing state, "
                    "transition rule or fitness label is used.",
        "oracle": {"instance_id": instance.instance_id, "experiment_id": oracle.experiment_id, "config_fingerprint": oracle.config_fingerprint, "ledger": LEDGER,
                   "budget": config["oracle"]["budget"], "infeasible_reward": config["oracle"]["infeasible_reward"], **oracle.counters(), "cache_started_empty": True,
                   "labels_enter_an_optimization_archive": False},
        "conditions": conditions,
    }
    (out_dir / RECORD).write_text(json.dumps(record, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    (out_dir / REPORT).write_text(render(record) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {recorded(out_dir / REPORT)}")
    return 0


# ------------------------------------------------------------------ report


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]


def ms(s, digits: int = 1, scale: float = 1.0, unit: str = "") -> str:
    return "" if s is None else f"{scale * s['mean']:.{digits}f}{unit} ± {scale * s['sd']:.{digits}f}"


def render(record: dict) -> str:
    title = lambda name: ARM_TITLES.get(name, name)  # noqa: E731
    o, n, reps = record["oracle"], record["evaluations"], record["replications"]
    lines = [
        f"# Uniform mutation from the plateau seeds: `{record['diagnostic']}`", "",
        f"{record['created_utc']}, commit `{(record['git']['commit'] or 'unknown')[:7]}`{' (modified tree)' if record['git']['dirty'] else ''}. "
        "CPU only: no model was loaded. An offline diagnostic, not a change of the primary algorithm: its labels are on its own ledger and enter no archive.", "",
        record["purpose"], "",
        f"**Proposal.** {record['proposal']} Proposals are deduplicated within a replication; a proposal the arm's own archive already holds a label for is answered from "
        f"it and is not a new evaluation. Each replication ends at {n:,} new unique oracle evaluations. {reps} independent replications per panel and distance (seed "
        f"{record['seed']}). Mean ± standard deviation over the replications. The incumbent is {record['incumbent_fitness']:.6g}; every panel seed is at it, so *fitter than "
        "the parent* and *above the incumbent* are the same event here.", "",
        "## Yield per replication", "",
    ]
    rows = []
    for c in record["conditions"]:
        s = c["summary"]
        rows.append([title(c["panel"]), c["distance"], ms(s["new_evaluations"], 0), ms(s["proposals"], 0), ms(s["duplicates"], 1), ms(s["already_labelled_by_the_arm"], 1),
                     ms(s["feasible_rate"], 1, 100, "%"), ms(s["mean_fitness_of_feasible"], 3), ms(s["equal_to_the_parent"], 1), ms(s["less_fit_than_the_parent"], 1),
                     ms(s["above_the_incumbent"], 2), f"{s['replications_with_a_sequence_above_the_incumbent']} of {s['replications']}",
                     c["distinct_sequences_above_the_incumbent_over_all_replications"], ", ".join(f"{k}: {v}" for k, v in s["best_fitness"]["counts"].items())])
    lines += table(["Panel", "Hamming distance", "New evaluations", "Proposals", "Duplicates", "Already labelled by the arm", "Feasible", "Mean fitness of feasible",
                    "Equal to the parent", "Less fit than the parent", "Above the incumbent", "Replications with one above", "Distinct above, all replications",
                    "Best fitness (replications)"], rows) + [""]
    lines += ["## Fitness distribution of the feasible new evaluations", "", "Mean count per replication at each fitness level.", ""]
    levels = sorted({k for c in record["conditions"] for k in c["summary"]["mean_fitness_counts"]}, key=float)
    lines += table(["Panel", "Hamming distance"] + levels,
                   [[title(c["panel"]), c["distance"]] + [f"{c['summary']['mean_fitness_counts'].get(k, 0):.1f}" for k in levels] for c in record["conditions"]]) + [""]
    lines += ["## Oracle cost of reaching a threshold", "",
              "New unique evaluations made when a replication first held a sequence at or above the threshold, in the order the proposals were drawn.", ""]
    rows = []
    for c in record["conditions"]:
        for t, r in c["summary"]["evaluations_to_reach"].items():
            rows.append([title(c["panel"]), c["distance"], t, f"{r['replications_that_reached_it']} of {c['summary']['replications']}",
                         "" if r["median_evaluations"] is None else f"{r['median_evaluations']:g}", "" if r["min_evaluations"] is None else r["min_evaluations"],
                         "" if r["max_evaluations"] is None else r["max_evaluations"], ", ".join("-" if v is None else str(v) for v in r["evaluations"])])
    lines += table(["Panel", "Hamming distance", "Threshold", "Replications that reached it", "Median evaluations", "Fewest", "Most", "Each replication"], rows) + [""]
    lines += ["## Accounting", "",
              f"- Logical evaluations: {len(record['conditions'])} conditions x {reps} replications x {n:,} = {len(record['conditions']) * reps * n:,}. On the diagnostic's ledger "
              f"`{o['ledger']}` (experiment `{o['experiment_id']}`, cache empty at the start): {o['oracle_calls_total']:,} submissions, {o['oracle_calls_unique']:,} new "
              f"evaluations, {o['cache_hits']:,} answered from the diagnostic's own cache (a sequence drawn in more than one replication).",
              "- Calibration cost of the branch; in no archive, curve or table of the iterative runs. A sequence found here is not a discovery of a run."]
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
