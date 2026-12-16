"""Every single substitution of chosen sequences at a fitness level of finished iterative runs. Offline: no model, no GPU.

Added on 2026-12-06 after the fifteen-round extension of the
diverse arms (docs/DIVERSE_EXT15_DIAGNOSTICS.md): does the population at the
incumbent fitness hold *gateway* sequences, sequences one substitution away
from a fitter one? Per arm the script scans

- the **breakthrough** sequence: the first sequence at the level the arm knew;
- the **seeds** of one round (the last) that are at the level;
- a **stratified sample** of the arm's other sequences at the level that were
  never a seed: strata are the rounds in which the arm first scored them,
  the sample is allocated in proportion (largest remainder) and drawn with a
  seeded generator inside each stratum.

Every single substitution (length x (states - 1) per sequence) is scored on
this diagnostic's own ledger and counted as infeasible, fitter, equally fit
or less fit. The report gives, per arm and class, the share of sequences with
a fitter substitution, the number per sequence, the shares of the outcomes,
what happens to the substitutions that would complete a motif, whether the
number of fitter substitutions goes with the Hamming measures of a sequence,
and the seeds beside the sample. A structural census of the arm's whole
population at the level (no oracle call, feasibility not looked at) says how
many sequences outside the scan have a completing substitution that costs no
other motif an element.

    python scripts/landscape_scan.py --config configs/diagnostics/NAME.json --check
    python scripts/landscape_scan.py --config configs/diagnostics/NAME.json --out-dir results/marge/NEW_FOLDER
    python scripts/landscape_scan.py --config configs/diagnostics/NAME.json --out-dir results/marge/FOLDER --report-only

**Strictly offline.** The labels of the mutants and the motif-level
information are diagnostic data: they stay in this script's output folder and
ledger, enter no optimization archive, seed nothing and train nothing. The
runs are read, never written. Nothing under ``src/llome_es`` imports this
module (``tests/test_bottleneck_diagnostics.py``).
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

from generation_synthesis import clopper_pearson, completions  # noqa: E402
from landscape_diagnostics import alignments, scan, scan_summary  # noqa: E402
from score_unselected_pools import GA_ROOT, git_state, level, read_json, read_jsonl, recorded, sha256  # noqa: E402

RECORD, REPORT, LEDGER, SCANS, SEQUENCES = "landscape.json", "report.md", "scan_ledger.jsonl", "scans.jsonl", "sequences.json"
CONFIG_KEYS = {"name", "purpose", "approval", "arms", "fitness", "seed_round", "sample", "permutations", "oracle"}
ARM_KEYS = {"key", "label", "run", "config_name", "ledger_sha256", "id_prefix"}
CLASSES = ("breakthrough", "seed", "sample")
CLASS_TITLES = {"breakthrough": "breakthrough sequence", "seed": "seeds of the round", "sample": "sample of the sequences never a seed"}
MEASURES = {"hamming_to_the_breakthrough": "Hamming distance to the arm's breakthrough sequence",
            "mean_hamming_to_the_population": "mean Hamming distance to the arm's other sequences at the level",
            "hamming_to_the_nearest_in_the_population": "Hamming distance to the nearest other sequence at the level"}
COLUMNS = ("id", "arm", "class", "round", "fitter", "equally_fit", "less_fit", "infeasible", "best_fitness_reached", "free_completions", *MEASURES, "sequence")


def dump(value, depth: int = 0) -> str:
    """JSON, one space of indentation per level, with every list or object that holds no other list or object on one line."""
    if not isinstance(value, (dict, list)) or not value or not any(isinstance(v, (dict, list)) for v in (value.values() if isinstance(value, dict) else value)):
        return json.dumps(value, allow_nan=False)
    pad = " " * (depth + 1)
    if isinstance(value, dict):
        return "{\n" + ",\n".join(f"{pad}{json.dumps(str(k))}: {dump(v, depth + 1)}" for k, v in value.items()) + "\n" + " " * depth + "}"
    return "[\n" + ",\n".join(pad + dump(v, depth + 1) for v in value) + "\n" + " " * depth + "]"


def load_config(path: Path) -> dict:
    config = read_json(path)
    if set(config) != CONFIG_KEYS:
        raise SystemExit(f"the configuration must have exactly the fields {sorted(CONFIG_KEYS)}")
    if not isinstance(config["approval"], dict) or not isinstance(config["approval"].get("approved"), bool):
        raise SystemExit("approval.approved must be true or false")
    if not config["arms"] or any(set(a) != ARM_KEYS for a in config["arms"]) or len({a["key"] for a in config["arms"]}) != len(config["arms"]):
        raise SystemExit(f"arms is a list of distinct arms, each with exactly the fields {sorted(ARM_KEYS)}")
    sample = config["sample"]
    if set(sample) != {"size", "seed"} or any(isinstance(sample[k], bool) or not isinstance(sample[k], int) or sample[k] < 0 for k in sample):
        raise SystemExit("sample gives a size and a seed, both non-negative integers")
    return config


# ------------------------------------------------------------------ the runs


def load_arm(spec: dict) -> dict:
    """A finished run as this diagnostic reads it: when the arm first knew each sequence and with what fitness, and the seeds of every round."""
    run_dir = (ROOT / spec["run"]).resolve()
    if not (run_dir / "run.json").is_file() or not (run_dir / "oracle_ledger.jsonl").is_file():
        raise SystemExit(f"{recorded(run_dir)} holds no run record and ledger on this machine")
    record = read_json(run_dir / "run.json")
    if record.get("finished") is not True or record.get("config_name") != spec["config_name"]:
        raise SystemExit(f"{recorded(run_dir)} is not the finished run of configuration {spec['config_name']!r}")
    if sha256(run_dir / "oracle_ledger.jsonl") != spec["ledger_sha256"]:
        raise SystemExit(f"the ledger of {recorded(run_dir)} is not the one the configuration pins")
    ga_file = GA_ROOT / record["initial_archive"]["ga_run"] / "sequences.jsonl"
    if sha256(ga_file) != record["initial_archive"]["sequences_sha256"]:
        raise SystemExit("the GA archive is not the one the run started from")
    first: dict[tuple, dict] = {}
    for row in read_jsonl(ga_file):
        first.setdefault(tuple(row["sequence"]), {"fitness": row["raw_score"] if row["feasible"] else None, "round": 0, "order": len(first)})
    instance = None
    for row in read_jsonl(run_dir / "oracle_ledger.jsonl"):
        instance = row["instance_id"]
        first.setdefault(tuple(row["sequence"]), {"fitness": row["raw_score"] if row["feasible"] else None, "round": row["context"]["round"], "order": len(first)})
    seeds = {}
    for t in range(1, record["completed_rounds"] + 1):
        folder = run_dir / f"round_{t:02d}"
        if sha256(folder / "seeds.json") != read_json(folder / "progress.json")["stages"]["seeds"]["sha256"]:
            raise SystemExit(f"{recorded(folder)}: seeds.json is not the file the run recorded")
        seeds[t] = [tuple(s) for s in read_json(folder / "seeds.json")["seeds"]]
    return {**spec, "run_dir": run_dir, "record": record, "first": first, "seeds": seeds, "instance_id": instance,
            "hashes": {"run_json_sha256": sha256(run_dir / "run.json"), "ledger_sha256": spec["ledger_sha256"]}}


def allocate(sizes: dict, n: int) -> dict:
    """``n`` draws over strata in proportion to their sizes: the whole parts, then the largest remainders (among equals the first stratum)."""
    total = sum(sizes.values())
    if n >= total:
        return dict(sizes)
    share = {k: n * v / total for k, v in sizes.items()}
    out = {k: int(math.floor(x)) for k, x in share.items()}
    for k in sorted(sizes, key=lambda k: (-(share[k] - out[k]), k))[: n - sum(out.values())]:
        out[k] += 1
    return out


def choose(arm: dict, index: int, config: dict) -> dict:
    """The arm's population at the level, its classes, and the sequences to scan, in order."""
    f, first, seeds = config["fitness"], arm["first"], arm["seeds"]
    members = sorted((s for s, info in first.items() if info["fitness"] == f), key=lambda s: first[s]["order"])
    if not members:
        raise SystemExit(f"{arm['key']}: the arm knows no sequence at {f:.6g}")
    higher = sorted((s for s, info in first.items() if info["fitness"] is not None and info["fitness"] >= f), key=lambda s: first[s]["order"])
    ids = {s: f"{arm['id_prefix']}-H{n}" for n, s in enumerate(higher, 1)}  # as scripts/extension_analysis.py numbers them
    population = set(members)
    breakthrough = members[0]
    if config["seed_round"] not in seeds:
        raise SystemExit(f"{arm['key']}: the run has no round {config['seed_round']}")
    final = [s for s in seeds[config["seed_round"]] if s in population and s != breakthrough]
    ever = {s for round_seeds in seeds.values() for s in round_seeds}
    never = [s for s in members if s not in ever and s != breakthrough]
    strata: dict[int, list] = {}
    for s in never:
        strata.setdefault(first[s]["round"], []).append(s)
    wanted = allocate({t: len(v) for t, v in strata.items()}, config["sample"]["size"])
    sample = []
    for t in sorted(strata):
        pool = sorted(strata[t])
        rng = np.random.default_rng([config["sample"]["seed"], index, t])
        sample += [pool[i] for i in sorted(rng.choice(len(pool), size=wanted[t], replace=False).tolist())]
    chosen = [(breakthrough, "breakthrough")] + [(s, "seed") for s in final] + [(s, "sample") for s in sample]
    return {"members": members, "ids": ids, "breakthrough": breakthrough, "chosen": chosen,
            "summary": {"sequences_at_the_level": len(members), "first_known_in_round": dict(sorted(Counter(first[s]["round"] for s in members).items())),
                        "breakthrough": {"id": ids[breakthrough], "round": first[breakthrough]["round"], "a_seed_of_the_round": breakthrough in seeds[config["seed_round"]]},
                        "seeds_of_the_round": len(seeds[config["seed_round"]]), "seeds_of_the_round_at_the_level": sum(s in population for s in seeds[config["seed_round"]]),
                        "a_seed_in_an_earlier_round_only": sum(s in ever and s not in set(seeds[config["seed_round"]]) and s != breakthrough for s in members),
                        "never_a_seed": len(never), "never_a_seed_by_round": {t: len(v) for t, v in sorted(strata.items())},
                        "sampled_by_round": {t: wanted[t] for t in sorted(strata)}, "sampled": len(sample), "scanned": len(chosen)}}


def prepare(config: dict):
    from llome_es.oracle import load_f2

    instance = load_f2()
    if instance.instance_id != config["oracle"]["instance_id"]:
        raise SystemExit("the committed oracle instance is not the one the configuration names")
    arms = [load_arm(spec) for spec in config["arms"]]
    if any(arm["instance_id"] not in (None, instance.instance_id) for arm in arms):
        raise SystemExit("a run's ledger is of another oracle instance than the configuration names")
    plans = [choose(arm, i, config) for i, arm in enumerate(arms)]
    budget = sum(len(p["chosen"]) for p in plans) * instance.config.dim * (instance.config.num_states - 1)
    if config["oracle"]["budget"] != budget:
        raise SystemExit(f"the oracle cap must be the number of single substitutions of the chosen sequences, {budget}")
    return instance, arms, plans


def check(config: dict) -> dict:
    instance, arms, plans = prepare(config)
    return {"name": config["name"], "approved": config["approval"]["approved"], "needs_a_gpu": False, "fitness": config["fitness"],
            "arms": {arm["key"]: plan["summary"] for arm, plan in zip(arms, plans)},
            "single_substitutions_per_sequence": instance.config.dim * (instance.config.num_states - 1), "oracle_cap": config["oracle"]["budget"]}


# ------------------------------------------------------------------ statistics


def ranks(values) -> np.ndarray:
    """Ranks from 1, equal values sharing their mean rank."""
    x = np.asarray(values, dtype=float)
    order = np.argsort(x, kind="stable")
    out = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        out[order[i: j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return out


def spearman(x, y, permutations: int, seed: int) -> dict:
    """Spearman's rank correlation with a two-sided permutation p-value; undefined when either side does not vary."""
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return {"n": len(x), "rho": None, "p_permutation": None, "note": "undefined: one of the two does not vary"}
    rx, ry = ranks(x), ranks(y)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    rng = np.random.default_rng(seed)
    cx = (rx - rx.mean()) / rx.std()
    cy = (ry - ry.mean()) / ry.std()
    hits = sum(abs(float((cx * rng.permutation(cy)).mean())) >= abs(rho) - 1e-12 for _ in range(permutations))
    return {"n": len(x), "rho": rho, "p_permutation": (1 + hits) / (1 + permutations), "permutations": permutations}


def fisher(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact test of the table [[a, b], [c, d]]: the total probability of the tables no more likely than the one observed."""
    row, col, n = a + b, a + c, a + b + c + d
    p = lambda k: math.comb(col, k) * math.comb(n - col, row - k) / math.comb(n, row)  # noqa: E731
    observed = p(a)
    return float(min(1.0, sum(p(k) for k in range(max(0, row + col - n), min(row, col) + 1) if p(k) <= observed * (1 + 1e-9))))


def group(rows: list[dict], scans: list[dict]) -> dict:
    """Counts of one group of scanned sequences. ``rows`` and ``scans`` are parallel."""
    n = len(rows)
    with_fitter = sum(r["fitter"] > 0 for r in rows)
    low, high = clopper_pearson(with_fitter, n) if n else (None, None)
    total = scan_summary(scans) if scans else None
    reached = Counter(level(f["raw_score"]) for s in scans for f in s["fitter_substitutions"])
    return {"sequences": n, "with_a_fitter_substitution": with_fitter, "share_with_a_fitter_substitution": with_fitter / n if n else None,
            "share_95_interval": [low, high], "fitter_substitutions": sum(r["fitter"] for r in rows),
            "fitter_substitutions_per_sequence": dict(sorted(Counter(r["fitter"] for r in rows).items())),
            "mean_fitter_substitutions": float(np.mean([r["fitter"] for r in rows])) if n else None,
            "fitness_reached_by_the_fitter_substitutions": {k: reached[k] for k in sorted(reached, key=float)},
            "substitutions": total["substitutions"] if total else 0, "outcomes": total["outcomes"] if total else {},
            "share_of_all": total["share_of_all"] if total else {}, "share_of_feasible": total["share_of_feasible"] if total else {},
            "equally_fit_per_sequence": spread([r["equally_fit"] for r in rows]), "feasible_per_sequence": spread([r["fitter"] + r["equally_fit"] + r["less_fit"] for r in rows]),
            "completing_substitutions": total["completing_substitutions"] if total else 0,
            "completing_substitution_outcomes": total["completing_substitution_outcomes"] if total else {},
            "mutants_with_a_label_of_the_runs": total["mutants_with_an_earlier_label"] if total else 0,
            "labels_of_the_runs_that_agree": total["earlier_labels_that_agree"] if total else 0}


def spread(values: list) -> "dict | None":
    return {"min": float(min(values)), "median": float(np.median(values)), "mean": float(np.mean(values)), "max": float(max(values))} if values else None


def census(instance, arm: dict, plan: dict, scanned: dict) -> dict:
    """Every sequence of the arm at the level: its completing substitutions that cost no other motif an element. Structure only, no oracle call."""
    free = {s: [c for c in completions(instance, s) if c["free"]] for s in plan["members"]}
    patterns = Counter(", ".join(str(a["matched"]) for a in alignments(instance, s)) for s in plan["members"])
    having = [s for s in plan["members"] if free[s]]
    inside = [s for s in having if s in scanned]
    # On the scanned sequences the oracle says what a free completion is worth: fitter, or infeasible.
    agreement = Counter()
    fitter_not_free = 0
    for s, summary in scanned.items():
        keys = {(c["position"], c["state"]) for c in free[s]}
        outcome = {(c["position"], c["needs"]): c["outcome"] for c in summary["completing_substitutions"]}
        for key in keys:
            agreement[outcome.get(key, "not among the scan's completing substitutions")] += 1
        fitter_not_free += sum((f["position"], f["to"]) not in keys for f in summary["fitter_substitutions"])
    return {"sequences": len(plan["members"]), "motif_elements_in_place": dict(patterns.most_common()),
            "with_a_free_completing_substitution": len(having), "free_completing_substitutions": sum(len(free[s]) for s in having),
            "of_them_scanned": len(inside), "of_them_not_scanned": len(having) - len(inside),
            "not_scanned": [{"id": plan["ids"][s], "round": arm["first"][s]["round"], "sequence": list(s),
                             "free_completions": [{"motif": c["motif"], "position": c["position"], "state": c["state"]} for c in free[s]]} for s in having if s not in scanned],
            "on_the_scanned_sequences": {"free_completions": sum(agreement.values()), "outcomes_by_the_oracle": dict(agreement.most_common()),
                                         "fitter_substitutions_that_are_no_free_completion": fitter_not_free},
            "_free": {s: len(v) for s, v in free.items()}}


# ------------------------------------------------------------------ run


def run(config: dict, out_dir: Path) -> int:
    from llome_es.oracle import TrackedOracle

    if not config["approval"]["approved"]:
        raise SystemExit(f"configuration {config['name']} is not approved")
    instance, arms, plans = prepare(config)
    out_dir = out_dir.resolve()
    if (out_dir.exists() and any(out_dir.iterdir())) or any(out_dir == arm["run_dir"] or arm["run_dir"] in out_dir.parents for arm in arms):
        raise SystemExit(f"{recorded(out_dir)} must be a new folder outside the runs")
    git = git_state()  # before anything is written
    out_dir.mkdir(parents=True, exist_ok=True)
    identity = {"kind": "landscape_scan", "name": config["name"], "instance_id": instance.instance_id, "infeasible_reward": config["oracle"]["infeasible_reward"],
                "sources": {arm["key"]: {"run": arm["run"], "ledger_sha256": arm["ledger_sha256"]} for arm in arms}, "fitness": config["fitness"],
                "seed_round": config["seed_round"], "sample": config["sample"], "initial_dataset": None, "labels_enter_an_optimization_archive": False}
    oracle = TrackedOracle(instance, infeasible_reward=config["oracle"]["infeasible_reward"], budget=config["oracle"]["budget"], ledger_path=out_dir / LEDGER,
                           experiment_id=f"marge-diagnostic-{config['name']}", config=identity)
    known = {s: (info["fitness"], info["round"]) for arm in arms for s, info in arm["first"].items()}
    rows, scans, by_arm, censuses = [], [], {}, {}
    with (out_dir / SCANS).open("w", encoding="utf-8", newline="\n") as f:
        for arm, plan in zip(arms, plans):
            members = np.array(plan["members"], dtype=np.int16)
            scanned = {}
            for k, (s, kind) in enumerate(plan["chosen"]):
                summary, _ = scan(instance, oracle, arm["key"], k, s, config["fitness"], known)
                distance = (members != np.array(s, dtype=np.int16)).sum(axis=1)
                others = distance[distance > 0]
                row = {"id": plan["ids"][s], "arm": arm["key"], "class": kind, "round": arm["first"][s]["round"], "fitter": summary["outcomes"]["fitter"],
                       "equally_fit": summary["outcomes"]["equally fit"], "less_fit": summary["outcomes"]["less fit"], "infeasible": summary["outcomes"]["infeasible"],
                       "best_fitness_reached": max((x["raw_score"] for x in summary["fitter_substitutions"]), default=None), "free_completions": None,
                       "hamming_to_the_breakthrough": int(sum(a != b for a, b in zip(s, plan["breakthrough"]))),
                       "mean_hamming_to_the_population": float(others.mean()) if len(others) else None,
                       "hamming_to_the_nearest_in_the_population": int(others.min()) if len(others) else None, "sequence": list(s)}
                summary.update(id=row["id"], sequence_class=kind)
                f.write(json.dumps(summary, allow_nan=False) + "\n")
                rows.append(row)
                scans.append(summary)
                scanned[s] = summary
            censuses[arm["key"]] = census(instance, arm, plan, scanned)
            for row in rows:
                if row["arm"] == arm["key"]:
                    row["free_completions"] = censuses[arm["key"]]["_free"][tuple(row["sequence"])]
            del censuses[arm["key"]]["_free"]
    if any(sha256(arm["run_dir"] / "run.json") != arm["hashes"]["run_json_sha256"] or sha256(arm["run_dir"] / "oracle_ledger.jsonl") != arm["hashes"]["ledger_sha256"] for arm in arms):
        raise RuntimeError("a run's record or ledger changed while the diagnostic ran")

    pick = lambda test: ([r for r in rows if test(r)], [s for r, s in zip(rows, scans) if test(r)])  # noqa: E731
    for i, (arm, plan) in enumerate(zip(arms, plans)):
        mine = [r for r in rows if r["arm"] == arm["key"]]
        seeds, sample = [r for r in mine if r["class"] == "seed"], [r for r in mine if r["class"] == "sample"]
        a, c = sum(r["fitter"] > 0 for r in seeds), sum(r["fitter"] > 0 for r in sample)
        by_arm[arm["key"]] = {
            "label": arm["label"], "run": arm["run"], **arm["hashes"], "population": plan["summary"],
            "all_scanned": group(*pick(lambda r: r["arm"] == arm["key"])),
            "by_class": {k: group(*pick(lambda r: r["arm"] == arm["key"] and r["class"] == k)) for k in CLASSES},
            "seeds_beside_the_sample": {"seeds_with_a_fitter_substitution": [a, len(seeds)], "sample_with_a_fitter_substitution": [c, len(sample)],
                                        "fisher_exact_two_sided_p": fisher(a, len(seeds) - a, c, len(sample) - c) if seeds and sample else None,
                                        "mean_fitter_substitutions": [float(np.mean([r["fitter"] for r in g])) if g else None for g in (seeds, sample)],
                                        "mean_equally_fit_substitutions": [float(np.mean([r["equally_fit"] for r in g])) if g else None for g in (seeds, sample)]},
            "hamming_measures": {m: {"all_scanned": spread([r[m] for r in mine if r[m] is not None]),
                                     "with_a_fitter_substitution": spread([r[m] for r in mine if r[m] is not None and r["fitter"] > 0]),
                                     "without": spread([r[m] for r in mine if r[m] is not None and r["fitter"] == 0]),
                                     "spearman_with_the_number_of_fitter_substitutions": spearman(
                                         [r[m] for r in mine if r[m] is not None], [r["fitter"] for r in mine if r[m] is not None], config["permutations"], 1000 * i + j),
                                     "spearman_with_the_number_of_equally_fit_substitutions": spearman(
                                         [r[m] for r in mine if r[m] is not None], [r["equally_fit"] for r in mine if r[m] is not None], config["permutations"], 1000 * i + j + 500)}
                                 for j, m in enumerate(MEASURES)},
            "census_of_the_structure": censuses[arm["key"]],
        }
    gateways = [{"id": r["id"], "arm": r["arm"], "class": r["class"], "round": r["round"], "sequence": r["sequence"], "motif_elements_in_place": [a["matched"] for a in alignments(instance, r["sequence"])],
                 "fitter_substitutions": [{k: x[k] for k in ("position", "from", "to", "raw_score")} for x in s["fitter_substitutions"]],
                 **{m: r[m] for m in MEASURES}} for r, s in zip(rows, scans) if r["fitter"] > 0]
    mutants = {(tuple(g["sequence"][:x["position"]]) + (x["to"],) + tuple(g["sequence"][x["position"] + 1:])) for g in gateways for x in g["fitter_substitutions"]}
    record = {
        "diagnostic": config["name"], "purpose": config["purpose"], "approval": config["approval"], "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git, "command": "python scripts/landscape_scan.py " + " ".join(recorded(Path(a)) if Path(a).is_absolute() else a for a in sys.argv[1:]),
        "device": "cpu", "model_loaded": False, "fitness": config["fitness"], "seed_round": config["seed_round"], "sample": config["sample"],
        "instance": {"instance_id": instance.instance_id, "states": instance.config.num_states, "length": instance.config.dim, "motifs": instance.config.num_motifs,
                     "motif_length": instance.config.motif_length, "quantization": instance.config.quantization,
                     "single_substitutions_per_sequence": instance.config.dim * (instance.config.num_states - 1)},
        "oracle": {"instance_id": instance.instance_id, "experiment_id": oracle.experiment_id, "config_fingerprint": oracle.config_fingerprint, "ledger": LEDGER,
                   "budget": config["oracle"]["budget"], "infeasible_reward": config["oracle"]["infeasible_reward"], **oracle.counters(), "cache_started_empty": True,
                   "labels_enter_an_optimization_archive": False},
        "arms": by_arm, "all": group(rows, scans),
        "gateways": gateways,
        "fitter_mutants": {"distinct": len(mutants), "known_to_a_run": sum(m in known for m in mutants)},
        "files": {"per_sequence": SEQUENCES, "every_scan": SCANS},
    }
    (out_dir / RECORD).write_text(dump(record) + "\n", encoding="utf-8", newline="\n")
    lines = ",\n".join(" " + json.dumps([r[c] for c in COLUMNS], allow_nan=False) for r in rows)
    (out_dir / SEQUENCES).write_text('{"columns": ' + json.dumps(list(COLUMNS)) + ',\n"rows": [\n' + lines + "\n]}\n", encoding="utf-8", newline="\n")
    (out_dir / REPORT).write_text(render(record) + "\n", encoding="utf-8", newline="\n")
    c = oracle.counters()
    print(f"scored {c['oracle_calls_total']:,} single substitutions ({c['oracle_calls_unique']:,} new evaluations); wrote {recorded(out_dir / REPORT)}")
    return 0


# ------------------------------------------------------------------ report


def pct(x) -> str:
    return "" if x is None else f"{100 * x:.1f}%"


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows] + [""]


def show(sequence) -> str:
    return " ".join(str(v) for v in sequence)


def render(r: dict) -> str:
    o, f = r["oracle"], r["fitness"]
    per = r["instance"]["single_substitutions_per_sequence"]
    lines = [
        f"# Single substitutions of sequences at {f:.6g}", "",
        f"Diagnostic `{r['diagnostic']}`, {r['created_utc']}, commit `{(r['git']['commit'] or 'unknown')[:7]}`{' (modified tree)' if r['git']['dirty'] else ''}. "
        "CPU only: no model was loaded and nothing was generated.", "", r["purpose"], "",
        "## What was scanned", "",
        f"Every single substitution ({per} per sequence: {r['instance']['length']} positions, {r['instance']['states'] - 1} other states) of, per arm: the breakthrough sequence "
        f"(the first sequence at {f:.6g} the arm knew), the seeds of round {r['seed_round']} at {f:.6g}, and a sample of {r['sample']['size']} of the arm's other sequences at "
        f"{f:.6g} that were never a seed, stratified by the round in which the arm first scored them (seed {r['sample']['seed']}).", "",
    ]
    rows = []
    for a in r["arms"].values():
        p = a["population"]
        rows.append([a["label"], p["sequences_at_the_level"], f"{p['breakthrough']['id']} (round {p['breakthrough']['round']})", p["seeds_of_the_round_at_the_level"],
                     p["a_seed_in_an_earlier_round_only"], p["never_a_seed"], ", ".join(f"round {t}: {n} of {p['never_a_seed_by_round'][t]}" for t, n in p["sampled_by_round"].items()),
                     p["scanned"]])
    lines += table(["Arm", f"Sequences at {f:.6g}", "Breakthrough", f"Seeds of round {r['seed_round']} at the level", "A seed in an earlier round only (not scanned)", "Never a seed",
                    "Sampled", "Scanned"], rows)
    lines += [f"- Ledger `{o['ledger']}`, experiment `{o['experiment_id']}`, fingerprint `{o['config_fingerprint']}`: {o['oracle_calls_total']:,} submissions, "
              f"**{o['oracle_calls_unique']:,} new oracle evaluations** (cap {o['budget']:,}), {o['cache_hits']:,} repeats (a mutant shared by two scanned sequences). The cache started empty.",
              f"- Agreement with the runs: {r['all']['mutants_with_a_label_of_the_runs']:,} mutants have a label of a run as well; "
              f"{r['all']['mutants_with_a_label_of_the_runs'] - r['all']['labels_of_the_runs_that_agree']} differ.",
              "- These labels are diagnostic data. They enter no optimization archive, and a sequence found here is not a discovery of a run.", "",
              "## Sequences with a fitter substitution", ""]
    rows = []
    for a in r["arms"].values():
        for name, g in [("all scanned", a["all_scanned"])] + [(CLASS_TITLES[k], a["by_class"][k]) for k in CLASSES]:
            low, high = g["share_95_interval"]
            rows.append([a["label"], name, g["sequences"], g["with_a_fitter_substitution"], pct(g["share_with_a_fitter_substitution"]),
                         "" if low is None else f"{pct(low)} to {pct(high)}", g["fitter_substitutions"],
                         ", ".join(f"{k}: {v}" for k, v in g["fitter_substitutions_per_sequence"].items()),
                         ", ".join(f"{k}: {v}" for k, v in g["fitness_reached_by_the_fitter_substitutions"].items())])
    lines += table(["Arm", "Group", "Sequences", "With a fitter substitution", "Share", "95% interval (Clopper-Pearson)", "Fitter substitutions",
                    "Sequences by number of fitter substitutions", "Fitness reached: substitutions"], rows)
    lines += ["## Outcomes of the substitutions", ""]
    rows = []
    for a in r["arms"].values():
        for name, g in [("all scanned", a["all_scanned"])] + [(CLASS_TITLES[k], a["by_class"][k]) for k in CLASSES]:
            s, sf = g["share_of_all"], g["share_of_feasible"]
            rows.append([a["label"], name, f"{g['substitutions']:,}", pct(1 - s.get("infeasible", 0)) if g["substitutions"] else "", pct(s.get("infeasible", 0)) if g["substitutions"] else "",
                         f"{g['outcomes'].get('fitter', 0)} ({100 * s.get('fitter', 0):.3f}%)" if g["substitutions"] else "", f"{g['outcomes'].get('equally fit', 0):,} ({pct(s.get('equally fit', 0))})",
                         f"{g['outcomes'].get('less fit', 0):,} ({pct(s.get('less fit', 0))})", pct(sf.get("equally fit")), pct(sf.get("less fit"))])
    lines += table(["Arm", "Group", "Substitutions", "Feasible", "Infeasible", "Fitter", "Equally fit (neutral)", "Less fit (deleterious)", "Neutral, of the feasible",
                    "Deleterious, of the feasible"], rows)
    lines += ["## The substitutions that would complete a motif", "",
              "A substitution that puts the missing element of a motif in place at one of the motif's best placements, and what the oracle says of it.", ""]
    rows = []
    for a in r["arms"].values():
        g = a["all_scanned"]
        for k, v in g["completing_substitution_outcomes"].items():
            rows.append([a["label"], g["completing_substitutions"], k, v])
    lines += table(["Arm", "Completing substitutions of the scanned sequences", "Outcome", "Substitutions"], rows)
    lines += ["## Hamming measures and the fitter substitutions", "",
              "Spearman's rank correlation over the scanned sequences of an arm, with a two-sided permutation p-value. It is undefined when no scanned sequence has a fitter substitution "
              "or every one has the same number.", ""]
    rows = []
    for a in r["arms"].values():
        for m, title in MEASURES.items():
            h = a["hamming_measures"][m]
            sp, sn = h["spearman_with_the_number_of_fitter_substitutions"], h["spearman_with_the_number_of_equally_fit_substitutions"]
            fmt = lambda d: "" if d is None else f"{d['mean']:.2f} ({d['min']:g} to {d['max']:g})"  # noqa: E731
            cor = lambda c: "undefined" if c["rho"] is None else f"{c['rho']:+.3f} (p {c['p_permutation']:.4f}, n {c['n']})"  # noqa: E731
            rows.append([a["label"], title, fmt(h["all_scanned"]), fmt(h["with_a_fitter_substitution"]), fmt(h["without"]), cor(sp), cor(sn)])
    lines += table(["Arm", "Measure", "All scanned: mean (range)", "With a fitter substitution", "Without", "Spearman with the number of fitter substitutions",
                    "Spearman with the number of neutral substitutions"], rows)
    lines += ["## The seeds beside the sample", ""]
    rows = []
    for a in r["arms"].values():
        c = a["seeds_beside_the_sample"]
        (x, n), (y, m) = c["seeds_with_a_fitter_substitution"], c["sample_with_a_fitter_substitution"]
        num = lambda v: "" if v is None else f"{v:.3f}"  # noqa: E731
        rows.append([a["label"], f"{x} of {n}", f"{y} of {m}", "" if c["fisher_exact_two_sided_p"] is None else f"{c['fisher_exact_two_sided_p']:.4f}",
                     " / ".join(num(v) for v in c["mean_fitter_substitutions"]), " / ".join("" if v is None else f"{v:.1f}" for v in c["mean_equally_fit_substitutions"])])
    lines += table(["Arm", "Seeds with a fitter substitution", "Sampled sequences with one", "Fisher exact p (two-sided)", "Mean fitter substitutions: seeds / sample",
                    "Mean neutral substitutions: seeds / sample"], rows)
    lines += ["## Gateway sequences", ""]
    if r["gateways"]:
        lines += [f"{len(r['gateways'])} scanned sequences have a fitter single substitution ({r['fitter_mutants']['distinct']} distinct fitter mutants; "
                  f"{r['fitter_mutants']['known_to_a_run']} of them known to a run).", ""]
        rows = [[g["id"], r["arms"][g["arm"]]["label"], g["class"], g["round"], "; ".join(f"position {x['position']}: {x['from']} to {x['to']} gives {x['raw_score']:.6g}" for x in g["fitter_substitutions"]),
                 g["hamming_to_the_breakthrough"], "" if g["mean_hamming_to_the_population"] is None else f"{g['mean_hamming_to_the_population']:.2f}", f"`{show(g['sequence'])}`"]
                for g in r["gateways"]]
        lines += table(["Sequence", "Arm", "Class", "First scored in round", "Fitter substitutions", "Hamming to the breakthrough", "Mean Hamming to the population", "Sequence"], rows)
    else:
        lines += ["No scanned sequence has a fitter single substitution.", ""]
    lines += ["## Census of the structure (no oracle call)", "",
              f"For every sequence of an arm at {f:.6g}, scanned or not: the substitutions that put the last missing element of a motif in place without costing another motif an element "
              "(*free completions*). Structure only: whether the mutant is feasible is not looked at, so a sequence counted here need not have a fitter substitution. On the scanned "
              "sequences the oracle's outcome of each free completion is known.", ""]
    rows = []
    for a in r["arms"].values():
        c = a["census_of_the_structure"]
        s = c["on_the_scanned_sequences"]
        rows.append([a["label"], c["sequences"], "; ".join(f"{k}: {v}" for k, v in c["motif_elements_in_place"].items()), c["with_a_free_completing_substitution"], c["of_them_scanned"],
                     c["of_them_not_scanned"], "; ".join(f"{k}: {v}" for k, v in s["outcomes_by_the_oracle"].items()) or "none", s["fitter_substitutions_that_are_no_free_completion"]])
    lines += table(["Arm", "Sequences", "Motif elements in place: sequences", "With a free completion", "Of them scanned", "Of them not scanned",
                    "Free completions of the scanned sequences, by the oracle's outcome", "Fitter substitutions that are no free completion"], rows)
    lines += ["## Accounting", "",
              f"- New oracle evaluations of this diagnostic: {o['oracle_calls_unique']:,}, on its own ledger, reported apart from the runs' evaluations and from the GA's.",
              "- The runs' records and ledgers have the same hashes after the diagnostic as before: " + "; ".join(
                  f"`{a['run']}` record `{a['run_json_sha256'][:16]}`, ledger `{a['ledger_sha256'][:16]}`" for a in r["arms"].values()) + "."]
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
