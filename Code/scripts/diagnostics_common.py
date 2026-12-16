"""Shared by the offline diagnostics of finished iterative runs: reading a run's pools with every label that exists, and sequence diversity.

Nothing here is used by the round runner or the search (``src/llome_es/marge``,
``src/llome_es/search``): the diagnostics read finished runs, and what they
learn stays in their own result folders (``tests/test_bottleneck_diagnostics.py``).
No model, no GPU. This module calls no oracle.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from score_unselected_pools import GA_ROOT, RECORD, ROWS, read_json, read_jsonl, recorded, sha256  # noqa: E402

FAMILY_STEP = 0.25  # a family: sequences linked by chains of steps of at most this fraction of the length (as in compare_marge_pilot.py)


def hamming_matrix(sequences) -> np.ndarray:
    """Pairwise Hamming distances (positions) of equal-length sequences."""
    x = np.asarray(sequences, dtype=np.int16)
    out = np.zeros((len(x), len(x)), dtype=np.int16)
    for start in range(0, len(x), 256):
        out[start: start + 256] = (x[start: start + 256, None, :] != x[None, :, :]).sum(axis=2)
    return out


def family_labels(near: np.ndarray) -> np.ndarray:
    """Connected components of the relation ``near``, numbered in order of their first member."""
    label = -np.ones(len(near), dtype=np.int64)
    families = 0
    for i in range(len(near)):
        if label[i] >= 0:
            continue
        frontier = np.zeros(len(near), dtype=bool)
        frontier[i], label[i] = True, families
        while frontier.any():
            frontier = near[frontier].any(axis=0) & (label < 0)
            label[frontier] = families
        families += 1
    return label


def diversity(sequences) -> dict:
    """Mean pairwise Hamming distance and the families of a set of distinct sequences."""
    n = len(sequences)
    if n == 0:
        return {"sequences": 0, "mean_pairwise_hamming": None, "families": 0, "largest_family": 0}
    if n == 1:
        return {"sequences": 1, "mean_pairwise_hamming": None, "families": 1, "largest_family": 1}
    d = hamming_matrix(sequences)
    label = family_labels(d <= int(FAMILY_STEP * len(sequences[0])))
    return {"sequences": n, "mean_pairwise_hamming": float(d[np.triu_indices(n, k=1)].mean()), "families": int(label.max()) + 1,
            "largest_family": int(np.bincount(label).max())}


def load_arm(arm: dict, rounds: "list[int] | None" = None) -> dict:
    """A finished run with, for every round asked for, its distinct pool and every label that exists for it.

    ``arm``: ``run`` (the run folder), ``config_name``, ``ledger_sha256`` and
    optionally ``diagnostic``, the folder of a ``score_unselected_pools.py``
    result for the same run. Files are verified against the hashes the run
    recorded. A pool entry is labelled if the run selected and scored it in
    that round, or if the diagnostic scored it for that round.
    """
    from llome_es.search.candidate_selection import distinct_pool

    run_dir = (ROOT / arm["run"]).resolve()
    record = read_json(run_dir / "run.json")
    if record.get("finished") is not True or record.get("config_name") != arm["config_name"]:
        raise SystemExit(f"{recorded(run_dir)} is not the finished run of configuration {arm['config_name']!r}")
    if sha256(run_dir / "oracle_ledger.jsonl") != arm["ledger_sha256"]:
        raise SystemExit(f"the ledger of {recorded(run_dir)} is not the one the configuration pins")
    archive = record["initial_archive"]
    ga_file = GA_ROOT / archive["ga_run"] / "sequences.jsonl"
    if sha256(ga_file) != archive["sequences_sha256"]:
        raise SystemExit("the GA archive is not the one the run started from")
    known: dict[tuple, tuple] = {}  # sequence -> (fitness or None, the round in which the run learned it; 0 is the GA archive)
    for row in read_jsonl(ga_file):
        known[tuple(row["sequence"])] = (row["raw_score"] if row["feasible"] else None, 0)
    for row in read_jsonl(run_dir / "oracle_ledger.jsonl"):
        known.setdefault(tuple(row["sequence"]), (row["raw_score"] if row["feasible"] else None, row["context"]["round"]))

    extra: dict[tuple, "float | None"] = {}  # (round, sequence) -> label of the unselected-pool diagnostic
    diagnostic_rounds: list[int] = []
    if arm.get("diagnostic"):
        folder = (ROOT / arm["diagnostic"]).resolve()
        diagnostic = read_json(folder / RECORD)
        if diagnostic["source"]["ledger_sha256"] != arm["ledger_sha256"] or diagnostic["source"]["run"] != arm["run"]:
            raise SystemExit(f"{recorded(folder)} is not a diagnostic of {arm['run']}")
        rows = read_jsonl(folder / ROWS)
        if len(rows) != diagnostic["oracle"]["oracle_calls_total"]:
            raise SystemExit(f"{recorded(folder)}: the scored rows are not the ledger's submissions")
        for row in rows:
            extra[(row["round"], tuple(row["sequence"]))] = row["raw_score"]
        diagnostic_rounds = diagnostic["source"]["rounds"]

    by_round = {r["round"]: r for r in record["rounds"]}
    pools = {}
    for t in sorted(by_round) if rounds is None else rounds:  # an empty list: the run's labels only, no pool
        folder = run_dir / f"round_{t:02d}"
        progress = read_json(folder / "progress.json")["stages"]
        for name, digest in (("occurrences.jsonl", progress["refinement"]["occurrences_sha256"]), ("seeds.json", progress["seeds"]["sha256"]),
                             ("scored.jsonl", progress["acquisition"]["sha256"])):
            if sha256(folder / name) != digest:
                raise SystemExit(f"{recorded(folder / name)} is not the file the run recorded")
        pool = distinct_pool(read_jsonl(folder / "occurrences.jsonl"))
        if len(pool) != progress["selection"]["distinct_pool"]:
            raise SystemExit(f"round {t}: the pool rebuilt from the occurrences is not the run's")
        scored = {tuple(r["sequence"]): r for r in read_jsonl(folder / "scored.jsonl")}
        seeds = read_json(folder / "seeds.json")
        seed_fitness = np.array(seeds["info"]["fitness"], dtype=np.float64)
        seed_array = np.array(seeds["seeds"], dtype=np.int16)
        sequences = [tuple(e["sequence"]) for e in pool]
        if not set(scored) <= set(sequences):
            raise SystemExit(f"round {t}: the run scored a sequence that is not in its pool")
        n = len(pool)
        x = np.array(sequences, dtype=np.int16)
        selected, labelled, feasible = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
        fitness = np.full(n, np.nan)
        seed_best, hamming, novel = np.empty(n), np.empty(n, dtype=np.int64), np.empty(n, dtype=bool)
        for i, (sequence, entry) in enumerate(zip(sequences, pool)):
            if sequence in scored:
                selected[i], labelled[i], value = True, True, scored[sequence]["raw_score"]
            elif (t, sequence) in extra:
                labelled[i], value = True, extra[(t, sequence)]
            else:
                value = None
            if labelled[i] and value is not None:
                feasible[i], fitness[i] = True, value
            origin = entry["seed_indices"]
            seed_best[i] = seed_fitness[origin].max()  # an improvement is counted against the fittest seed a sequence was reached from
            hamming[i] = (seed_array[origin] != x[i]).sum(axis=1).min()
            before = known.get(sequence)
            novel[i] = before is None or before[1] >= t  # the run held no label for it when the round began
        logp = np.array([e["normalized_logp"] for e in pool])
        rank = np.empty(n, dtype=np.int64)
        rank[np.argsort(logp, kind="stable")] = np.arange(n)  # 0 is the least likely; equal likelihoods in lexicographic order
        pools[t] = {
            "round": t, "sequences": sequences, "entries": pool, "x": x, "logp": logp, "rank": rank, "selected": selected, "labelled": labelled, "feasible": feasible,
            "fitness": fitness, "seed_best": seed_best, "hamming": hamming, "novel": novel, "incumbent": float(by_round[t]["optimization"]["incumbent_before"]),
            "modes": {m: np.array([m in e["modes"] for e in pool]) for m in sorted({m for e in pool for m in e["modes"]})},
            "seed_indices": [e["seed_indices"] for e in pool], "seed_fitness": seed_fitness, "seeds": seeds["seeds"],
            "fully_labelled": bool(labelled.all()), "run_round": by_round[t],
        }
    return {"run": arm["run"], "run_dir": run_dir, "record": record, "known": known, "pools": pools, "diagnostic_rounds": diagnostic_rounds,
            "hashes": {"run_json_sha256": sha256(run_dir / "run.json"), "ledger_sha256": arm["ledger_sha256"]}}


def round_seeds(arm: dict, round: int) -> tuple[list[tuple[int, ...]], dict]:
    """The seeds the runner selects for ``round``: the fittest of round ``round - 1``'s scored dataset, topped up from the archive as it was then.

    ``arm`` is a result of ``load_arm`` (any rounds). Uses the run's own
    labels only (the GA archive and its ledger) and the runner's selector and
    seed derivation, so for a round the run made it returns the run's seeds,
    and for the round after the last it returns the seeds the run would have
    started from. No label of a diagnostic is read.
    """
    from llome_es.marge.runner import derive_seed
    from llome_es.search import select_seeds

    settings = arm["record"]["settings"]
    scored = read_jsonl(arm["run_dir"] / f"round_{round - 1:02d}" / "scored.jsonl")
    latest = {tuple(r["sequence"]): r["raw_score"] for r in scored if r["feasible"]}
    archive = {s: f for s, (f, when) in arm["known"].items() if f is not None and when < round}
    return select_seeds(latest, archive, settings["seeds"], derive_seed(settings["master_seed"], "seed_selection", round))
