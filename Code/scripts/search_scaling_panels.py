"""Seed panels of the search-scaling diagnostics: native and nested diverse seed populations at fixed states of the finished runs.

docs/SEARCH_SCALING.md (the instruction of 2026-12-05, sections 3 and 5). A *state* is a finished primary
run after one of its rounds: its archive as it was then (the GA archive and the run's own ledger up to that round)
and that round's scored dataset. For a state, two kinds of panel:

``native``   the 64 seeds the runner selects for the next round (``diagnostics_common.round_seeds``: the runner's
             selector and seed derivation). For the last round of a run it must be the panel of
             ``plateau_seed_panels.py``; for an earlier round it must be the seeds the run itself recorded for
             the next round.
``diverse``  an *ordered* panel of up to 200 seeds from the cumulative archive, by the fitness-tiered
             farthest-point rule of the diversity-aware iterative experiment (``search.seeds.select_seeds_diverse``,
             ``farthest_point``): fitness tiers in descending order, and inside every tier the farthest-point
             order against everything chosen before. Its first ``n`` seeds are, for every ``n``, the set
             ``select_seeds_diverse`` returns for ``n`` (verified here for every size used); the nested panels
             of 64, 128, 192 and 200 seeds are its prefixes.

The one difference from the selector: a tier that fits whole is ordered by farthest point here and by seeded
priority there. Membership is the same; only with this order is a smaller panel a prefix of a larger one when a
tier that fits in the larger panel does not fit in the smaller.

**Only what the primary optimizer has**: sequences, scalar fitness, feasibility, a seed for ties. No label of a
diagnostic, of the diversity and hybrid runs, or of an unselected candidate is read; no motif information; no
sequence a diagnostic discovered. Lineages (from the run's own round files) describe a panel and select nothing.
No model, no GPU, no oracle call.

    python scripts/search_scaling_panels.py --config configs/diagnostics/NAME.json --check
    python scripts/search_scaling_panels.py --config configs/diagnostics/NAME.json --out-dir results/marge/NEW_FOLDER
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

from diagnostics_common import hamming_matrix, load_arm, round_seeds  # noqa: E402
from plateau_seed_panels import RECORD, load_panels as load_plateau_panels, panel_digest  # noqa: E402
from score_unselected_pools import git_state, level, read_json, read_jsonl, recorded  # noqa: E402
from seed_policy_panels import ancestry, lineage_of  # noqa: E402

CONFIG_KEYS = {"name", "purpose", "approval", "runs", "plateau_panels", "master_seed", "sizes", "states", "panels"}
POLICIES = ("native", "diverse")


def load_config(path: Path) -> dict:
    config = read_json(path)
    if set(config) != CONFIG_KEYS:
        raise SystemExit(f"the configuration must have exactly the fields {sorted(CONFIG_KEYS)}")
    for name, p in config["panels"].items():
        if p["state"] not in config["states"] or p["policy"] not in POLICIES:
            raise SystemExit(f"panel {name}: unknown state or policy")
        if p["policy"] == "diverse" and p["seeds"] != max(config["sizes"]):
            raise SystemExit(f"panel {name}: an ordered diverse panel has as many seeds as the largest size")
    if sorted(config["sizes"]) != config["sizes"]:
        raise SystemExit("sizes must be ascending")
    return config


def ordered_diverse_panel(archive: dict, n: int, seed: int) -> tuple[list[tuple], list[dict]]:
    """``n`` feasible sequences of ``archive`` (sequence -> fitness) in an order whose every prefix is a diverse elite selection.

    Fitness tiers in descending order; the members of a tier in farthest-point order (``search.seeds.farthest_point``)
    against every sequence of the fitter tiers and the tier's members chosen before. The first ``m`` sequences are,
    as a set, ``search.seeds.select_seeds_diverse(..., m, seed)[0]`` for every ``m <= n``.
    """
    from llome_es.search import farthest_point

    if len(archive) < n:
        raise SystemExit(f"{n} seeds are required but the archive has {len(archive)} feasible sequences")
    tiers: dict[float, list[tuple]] = {}
    for s, f in archive.items():
        tiers.setdefault(float(f), []).append(tuple(int(v) for v in s))
    chosen: list[tuple] = []
    used = []
    for f in sorted(tiers, reverse=True):
        room = n - len(chosen)
        if room == 0:
            break
        members = sorted(tiers[f])
        picked = farthest_point(members, chosen, min(room, len(members)), seed)
        used.append({"fitness": f, "members": len(members), "selected": len(picked), "from_position": len(chosen) + 1})
        chosen += picked
    return chosen, used


def population(seeds: list[tuple], fitness: dict, lineage: dict, incumbent: float, native: "list[tuple] | None") -> dict:
    """What a seed population looks like (section 5.3 of the instruction). Describes; selects nothing."""
    n = len(seeds)
    d = hamming_matrix(seeds).astype(np.int64)
    off = d + np.eye(n, dtype=np.int64) * 10_000
    nearest = off.min(axis=1)
    x = np.array(seeds, dtype=np.int64)
    entropy = []
    for position in range(x.shape[1]):
        p = np.bincount(x[:, position]) / n
        p = p[p > 0]
        entropy.append(float(-(p * np.log2(p)).sum()))
    roots = Counter(lineage[s] for s in seeds)
    values = [fitness[s] for s in seeds]
    return {
        "seeds": n, "fitness_counts": {level(f): c for f, c in sorted(Counter(values).items(), reverse=True)}, "at_the_incumbent": sum(f == incumbent for f in values),
        "lineages": len(roots), "dominant_lineage_fraction": max(roots.values()) / n, "seeds_per_lineage": sorted(roots.values(), reverse=True)[:10],
        "mean_pairwise_hamming": float(d[np.triu_indices(n, k=1)].mean()),
        "nearest_neighbour_hamming": {"mean": float(nearest.mean()), "min": int(nearest.min()), "median": float(np.median(nearest)), "max": int(nearest.max()),
                                      "counts": {str(int(k)): int(c) for k, c in sorted(Counter(nearest.tolist()).items())}},
        "position_entropy_bits": {"mean": float(np.mean(entropy)), "min": float(np.min(entropy)), "max": float(np.max(entropy)),
                                  "positions_with_one_state": int(sum(e == 0.0 for e in entropy))},
        "not_in_the_native_panel": None if native is None else len(set(seeds) - set(native)),
    }


def build(config: dict) -> dict:
    from llome_es.marge.runner import derive_seed
    from llome_es.search import DIVERSE_SELECTOR_VERSION, select_seeds_diverse

    plateau = load_plateau_panels(config["plateau_panels"]["folder"], config["plateau_panels"]["sha256"])
    arms, parents = {}, {}
    for name, spec in config["runs"].items():
        arms[name] = load_arm(spec, rounds=[])  # the run's own labels only: the GA archive and its ledger
        parents[name] = ancestry(arms[name])
    states, panels = {}, {}
    for state_name, state in config["states"].items():
        arm, after = arms[state["run"]], state["after_round"]
        if not 1 <= after <= arm["record"]["completed_rounds"]:
            raise SystemExit(f"state {state_name}: the run has no round {after}")
        archive = {s: f for s, (f, when) in arm["known"].items() if f is not None and when <= after}  # what the run knew after that round
        incumbent = max(archive.values())
        if incumbent != arm["record"]["rounds"][after - 1]["optimization"]["cumulative_best_fitness"]:
            raise SystemExit(f"state {state_name}: the archive rebuilt for round {after} does not have the best fitness the run recorded")
        lineage = {s: lineage_of(parents[state["run"]], s) for s in archive}
        native, info = round_seeds(arm, after + 1)
        if after == arm["record"]["completed_rounds"]:
            if panel_digest(native) != plateau[state["run"]]["sha256"]:
                raise SystemExit(f"state {state_name}: the native panel is not the plateau panel of {state['run']}")
            reproduced = "the plateau panel (plateau_seed_panels.py)"
        else:
            made = [tuple(s) for s in read_json(arm["run_dir"] / f"round_{after + 1:02d}" / "seeds.json")["seeds"]]
            if made != native:
                raise SystemExit(f"state {state_name}: the selector does not reproduce the seeds the run recorded for round {after + 1}")
            reproduced = f"the seeds the run recorded for round {after + 1}"
        latest = {tuple(r["sequence"]): r["raw_score"] for r in read_jsonl(arm["run_dir"] / f"round_{after:02d}" / "scored.jsonl") if r["feasible"]}
        states[state_name] = {"run": arm["run"], "ledger_sha256": arm["hashes"]["ledger_sha256"], "after_round": after, "for_round": after + 1, "incumbent_fitness": incumbent,
                              "archive_sequences": sum(when <= after for _, when in arm["known"].values()), "archive_feasible": len(archive),
                              "archive_at_the_incumbent": sum(f == incumbent for f in archive.values()), "latest_dataset_feasible": len(latest),
                              "lineages_in_the_archive": len(set(lineage.values())), "lineages_at_the_incumbent": len({lineage[s] for s, f in archive.items() if f == incumbent})}
        for name, p in config["panels"].items():
            if p["state"] != state_name:
                continue
            common = {"state": state_name, "run": arm["run"], "ledger_sha256": arm["hashes"]["ledger_sha256"], "after_round": after, "for_round": after + 1,
                      "policy": p["policy"], "incumbent_fitness": incumbent}
            if p["policy"] == "native":
                seeds = list(native)
                panels[name] = {**common, "selection_seed": info["seed"], "reproduces": reproduced, "sizes": {str(len(seeds)): population(seeds, archive, lineage, incumbent, None)}}
            else:
                seed = derive_seed(config["master_seed"], "diverse_seed_selection", after + 1)
                seeds, tiers = ordered_diverse_panel(archive, p["seeds"], seed)
                prefix = {}
                for n in config["sizes"]:
                    standalone, _ = select_seeds_diverse(latest, archive, n, seed)
                    if set(standalone) != set(seeds[:n]) or len(set(seeds[:n])) != n:
                        raise SystemExit(f"panel {name}: its first {n} seeds are not the diverse elite selection of {n} seeds")
                    prefix[str(n)] = {"same_set_as_select_seeds_diverse": True, "same_order": list(standalone) == seeds[:n]}
                if any(archive[a] < archive[b] for a, b in zip(seeds, seeds[1:])):
                    raise SystemExit(f"panel {name}: a seed precedes a fitter one")
                panels[name] = {**common, "selection_seed": seed, "selector_version": DIVERSE_SELECTOR_VERSION, "tiers": tiers, "prefix_property": prefix,
                                "sizes": {str(n): population(seeds[:n], archive, lineage, incumbent, list(native)) for n in config["sizes"]}}
            if len(set(seeds)) != len(seeds) or any(s not in archive for s in seeds):
                raise SystemExit(f"panel {name}: not distinct feasible sequences of the state's archive")
            panels[name].update(sha256=panel_digest(seeds), fitness=[archive[s] for s in seeds], seeds=[list(s) for s in seeds])
    return {"states": states, "panels": panels}


def load_panels(folder: str, expected: "dict | None" = None) -> dict:
    """The panels of a result folder by name: ``seeds`` (tuples, in order), ``fitness``, ``sha256``, ``state``, ``run``, ``incumbent_fitness``. ``expected``: the digests a configuration pins."""
    record = read_json((ROOT / folder).resolve() / RECORD)
    out = {}
    for name, p in record["panels"].items():
        seeds = [tuple(s) for s in p["seeds"]]
        if panel_digest(seeds) != p["sha256"] or (expected is not None and expected.get(name) != p["sha256"]):
            raise SystemExit(f"the {name} panel in {folder} is not the one recorded or pinned")
        out[name] = {"seeds": seeds, "fitness": p["fitness"], "sha256": p["sha256"], "state": p["state"], "run": p["run"], "ledger_sha256": p["ledger_sha256"],
                     "after_round": p["after_round"], "for_round": p["for_round"], "policy": p["policy"], "incumbent_fitness": p["incumbent_fitness"]}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--check", action="store_true", help="build the panels and print their summary; writes nothing")
    args = parser.parse_args()
    config = load_config(args.config)
    built = build(config)
    summary = {"states": built["states"], "panels": {name: {k: v for k, v in p.items() if k not in ("seeds", "fitness")} for name, p in built["panels"].items()}}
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
              "git": git_state(), "device": "cpu", "model_loaded": False, "oracle_evaluations": 0, "master_seed": config["master_seed"], "sizes": config["sizes"],
              "rule": {"native": "search.select_seeds on the state's latest scored dataset and its archive, with the runner's seed for the next round",
                       "diverse": "fitness tiers in descending order, every tier in farthest-point order (search.seeds.farthest_point) against everything chosen before, with the "
                                  "seed marge.runner.derive_seed gives the stream 'diverse_seed_selection' for the next round; every prefix is the set select_seeds_diverse returns"},
              "uses": "sequences, scalar fitness and feasibility of the state's own archive (the GA archive and the run's ledger up to the state's round); lineages only describe",
              "labels_of_diagnostics_read": False, "labels_of_other_runs_read": False, "motif_information_read": False, **built}
    (out_dir / RECORD).write_text(json.dumps(record, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=1))
    print(f"wrote {recorded(out_dir / RECORD)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
