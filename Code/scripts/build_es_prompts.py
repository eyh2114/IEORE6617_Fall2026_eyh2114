#!/usr/bin/env python
"""M4A: build a fixed set of ES prompts, disjoint from everything used so far.

    python scripts/build_es_prompts.py                                   # the ES training prompts
    python scripts/build_es_prompts.py --role confirmatory --seed-start 3000000
    python scripts/build_es_prompts.py --role panel --seed-start 4000000    # the development benchmark's evaluation panel

The prompts are feasible sequences drawn independently from the instance's
transition matrix, the same draw as the SFT development prompts
(``eval_prompts.jsonl``) but from a different range of seeds. A draw is skipped
if the sequence is already a development prompt, a GA sequence (which covers
every SFT training and validation sequence), or an earlier prompt.

With the default role these are the ES training prompts: the only prompts ES
may use to compute rewards and update parameters (and to calibrate). The
development prompts stay reserved for judging models.

``--role confirmatory`` builds a held-out set for confirmatory evaluation: also
disjoint from every existing ES prompt set, and never to be used for an ES
update, calibration, or the choice of a configuration.

Scoring the prompts costs one oracle query each, through its own
``TrackedOracle`` (own experiment id and ledger). Writes ``prompts.jsonl``,
``ledger.jsonl`` and ``manifest.json`` to a new folder under ``data/es/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_sft_checkpoints import git_state, read_jsonl  # noqa: E402
from llome_es.benchmarks import load_instance  # noqa: E402
from llome_es.data.genetic import sample_initial_sequence  # noqa: E402
from llome_es.data.sft_pairs import format_prompt, serialize_jsonl  # noqa: E402
from llome_es.oracle import TrackedOracle  # noqa: E402

SFT_DATASET = ROOT / "data" / "sft" / "f2_seed50494-n1000-g10-ga50494-init50494-v1"
GA_RUN = ROOT / "data" / "ga_init" / "f2_seed50494-n1000-g10-ga50494-init50494"
ROLES = {
    "training": {"folder": "prompts", "purpose": "ES training prompts",
                 "role": "ES training prompts: the only prompts ES may use to compute rewards and update parameters"},
    "confirmatory": {"folder": "confirmatory-prompts", "purpose": "ES confirmatory evaluation prompts",
                     "role": "confirmatory evaluation prompts: held out; never used for an ES update, calibration, or the choice of a configuration"},
    # The development benchmark's panel for the standardized panel evaluation (scripts/panel_evaluation.py,
    # docs/EHRLICH_OOS.md): the counterpart of the out-of-sample benchmarks' panels, with their seed base 4000000.
    "panel": {"folder": "evaluation-panel", "purpose": "standardized panel evaluation prompts",
              "role": "evaluation panel: saved checkpoints generate from it and are measured; never used for an ES or MargE update, a calibration, "
                      "the choice of a configuration, a seed or a training example, and never part of an optimization archive"},
}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--num-prompts", type=int, default=256)
    p.add_argument("--seed-start", type=int, default=2_000_000)
    p.add_argument("--role", choices=sorted(ROLES), default="training")
    p.add_argument("--out-dir", type=Path)
    args = p.parse_args()

    sft = json.loads((SFT_DATASET / "manifest.json").read_text())
    instance = sft["source_ga"]["instance"]
    oracle = load_instance(instance)
    role = ROLES[args.role]
    out_dir = args.out_dir or ROOT / "data" / "es" / f"{instance}-{role['folder']}-seeds{args.seed_start}-n{args.num_prompts}-v1"
    if out_dir.exists():
        raise SystemExit(f"{out_dir} already exists; a different prompt set gets a new folder")

    development = read_jsonl(SFT_DATASET / "eval_prompts.jsonl")
    excluded = {tuple(r["sequence"]) for r in development} | {tuple(r["sequence"]) for r in read_jsonl(GA_RUN / "sequences.jsonl")}
    for name in ("train.jsonl", "val.jsonl"):
        for r in read_jsonl(SFT_DATASET / name):
            excluded |= {tuple(r["input"]), tuple(r["target"])}
    used_seeds = {r["init_seed"] for r in development}
    other_sets = []
    if args.role != "training":  # the training set was built first and is pinned; later sets also avoid every existing ES prompt set
        for folder in sorted((ROOT / "data" / "es").glob("*/prompts.jsonl")):
            rows = read_jsonl(folder)
            excluded |= {tuple(r["sequence"]) for r in rows}
            used_seeds |= {r["init_seed"] for r in rows}
            other_sets.append(folder.parent.name)

    prompts, seeds, skipped, seed = [], [], [], args.seed_start
    while len(prompts) < args.num_prompts:
        candidate = tuple(int(s) for s in sample_initial_sequence(oracle, seed))
        if seed in used_seeds or candidate in excluded or candidate in set(prompts):
            skipped.append(seed)
        else:
            prompts.append(candidate)
            seeds.append(seed)
        seed += 1

    out_dir.mkdir(parents=True)
    config = {"purpose": role["purpose"], "instance": instance, "instance_id": oracle.instance_id,
              "first_seed": args.seed_start, "count": args.num_prompts, "infeasible_reward": -1.0}
    tracked = TrackedOracle(oracle, budget=args.num_prompts, ledger_path=out_dir / "ledger.jsonl",
                            experiment_id=f"es-{role['folder']}-{instance}-seeds{args.seed_start}-n{args.num_prompts}", config=config)
    scored = tracked.score(np.array(prompts), context={"phase": "es_prompts"})
    if not scored.feasible.all():
        raise SystemExit("a sampled prompt is infeasible; this should not happen")
    records = [{"prompt_id": k, "init_seed": seeds[k], "sequence": list(prompts[k]), "fitness": float(scored.raw[k]),
                "feasible": True, "prompt": format_prompt(prompts[k], sft["config"]["control_code"])} for k in range(len(prompts))]
    data = serialize_jsonl(records)
    (out_dir / "prompts.jsonl").write_bytes(data)
    fitness = [r["fitness"] for r in records]
    manifest = {
        "name": out_dir.name, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "role": role["role"],
        "instance": instance, "instance_id": oracle.instance_id,
        "sampling": {"draw": "sample_initial_sequence(oracle, seed), one feasible sequence per seed", "first_seed": args.seed_start,
                     "last_seed": seed - 1, "skipped_seeds": skipped},
        "disjoint_from": {"sft_dataset": sft["name"], "development_prompts_sha256": sft["files"]["eval_prompts.jsonl"]["sha256"],
                          "ga_run": GA_RUN.name, "sequences_excluded": len(excluded),
                          **({"es_prompt_sets": other_sets} if other_sets else {})},
        "count": len(records),
        "fitness": {"mean": statistics.fmean(fitness), "median": statistics.median(fitness), "max": max(fitness), "zero": sum(f == 0 for f in fitness)},
        "oracle": {**tracked.counters(), "experiment_id": tracked.experiment_id, "config_fingerprint": tracked.config_fingerprint},
        "files": {"prompts.jsonl": {"sha256": hashlib.sha256(data).hexdigest(), "records": len(records)},
                  "ledger.jsonl": {"sha256": hashlib.sha256((out_dir / "ledger.jsonl").read_bytes()).hexdigest()}},
        "git": git_state(), "command": " ".join(sys.argv),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: manifest[k] for k in ("name", "count", "fitness", "oracle")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
