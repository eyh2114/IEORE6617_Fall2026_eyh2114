"""Generate the initial labelled sequences with LLOME's genetic algorithm.

Runs the GA port (src/llome_es/data/genetic.py) on a serialized, pinned Ehrlich
instance (by default the canonical benchmark f2_seed50494; see
src/llome_es/benchmarks.py), scoring through a TrackedOracle, and writes to the
output directory:

  ledger.jsonl      every oracle submission (TrackedOracle ledger)
  sequences.jsonl   one row per distinct sequence, in order of first appearance
  summary.json      configuration, seeds, counters, per-generation statistics,
                    fitness distributions, improvement-pair estimate, versions

Presets:

  pilot          200 particles x 2 generations. A debugging configuration to
                 check GA behaviour and output; not a paper-matched baseline.
  reproduction   1,000 particles x 10 generations: the paper's settings, a
                 nominal 10,000 population evaluations.

The run always does the configured number of generations. It does not continue
until some number of distinct sequences is reached.

Seeds: --init-seed draws the starting sequence and --ga-seed drives selection,
recombination and mutation. Both default to the instance's own seed, which is
the original's convention. Keeping --init-seed and changing --ga-seed repeats
the GA from the same starting sequence.

    python scripts/generate_ga_dataset.py --preset pilot
    python scripts/generate_ga_dataset.py --preset reproduction
    python scripts/generate_ga_dataset.py --preset reproduction --ga-seed 101
    python scripts/generate_ga_dataset.py --preset reproduction --instance f2_seed0 --ga-seed 101
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from llome_es.data import GAConfig, run_ga  # noqa: E402
from llome_es.data.ga_report import (  # noqa: E402
    best_ever,
    fitness_distribution,
    generation_stats,
    improvement_pair_stats,
    relative_to_start,
    serialize_rows,
    unique_sequences,
)
from llome_es.benchmarks import INSTANCES, load_instance  # noqa: E402
from llome_es.oracle import TrackedOracle  # noqa: E402

PRESETS = {
    "pilot": {"num_particles": 200, "num_generations": 2},
    "reproduction": {"num_particles": 1000, "num_generations": 10},
}
OUTPUT_FILES = ("ledger.jsonl", "sequences.jsonl", "summary.json")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=sorted(PRESETS), required=True)
    p.add_argument("--instance", choices=sorted(INSTANCES), default="f2_seed50494", help="pinned Ehrlich instance")
    p.add_argument("--num-particles", type=int, help="override the preset")
    p.add_argument("--num-generations", type=int, help="override the preset")
    p.add_argument("--mutation-prob", type=float, default=GAConfig.mutation_prob)
    p.add_argument("--recombine-prob", type=float, default=GAConfig.recombine_prob)
    p.add_argument("--survival-quantile", type=float, default=GAConfig.survival_quantile)
    p.add_argument("--ga-seed", type=int, help="seeds selection, recombination and mutation (default: the instance seed)")
    p.add_argument("--init-seed", type=int, help="seeds the draw of the starting sequence (default: the instance seed)")
    p.add_argument("--infeasible-reward", type=float, default=-1.0)
    p.add_argument("--out-dir", help="default: data/ga_init/<run name> for reproduction, results/ga_init/<run name> for pilot")
    p.add_argument("--overwrite", action="store_true", help="replace this script's files in an existing output directory")
    return p.parse_args(argv)


def git_state() -> dict[str, object]:
    def git(*args: str) -> str | None:
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True, timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    status = git("status", "--porcelain")
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(status) if status is not None else None}


def print_report(summary: dict) -> None:
    c = summary["counters"]
    print(f"\nexperiment {summary['experiment_id']}  (instance {summary['instance']}, id {summary['instance_id']}; "
          f"GA seed {summary['ga']['ga_seed']})")
    print(f"initial sequence (init seed {summary['ga']['init_seed']}): fitness {summary['initial_fitness']}")
    print(f"  {summary['initial_sequence']}")
    print("\ncounts")
    print(f"  population evaluations (generations x particles): {summary['population_evaluations']}")
    print(f"  oracle_calls_total  (plus the starting sequence):  {c['oracle_calls_total']}")
    print(f"  oracle_calls_unique (distinct sequences scored):   {c['oracle_calls_unique']}")
    print(f"  cache_hits          (repeats):                     {c['cache_hits']}")
    print(f"  distinct sequences in the dataset:                 {summary['dataset']['distinct_sequences']}")

    print("\nby generation")
    print("  gen  feasible  best     best so far  mean(feas)  above start  distinct   new  cumulative")
    for g in summary["generations"]:
        best = "-" if g["best_fitness"] is None else f"{g['best_fitness']:.5f}"
        mean = "-" if g["mean_fitness_feasible"] is None else f"{g['mean_fitness_feasible']:.5f}"
        print(f"  {g['generation']:>3}  {g['fraction_feasible']:>8.3f}  {best:>7}  {g['best_fitness_so_far']:>11.5f}  {mean:>10}  "
              f"{g['above_start']:>11}  {g['distinct_in_generation']:>8}  {g['new_distinct']:>4}  {g['cumulative_distinct']:>10}")

    b = summary["best_ever"]
    print(f"\nbest-ever fitness: {b['fitness']} (start {b['starting_fitness']}), first reached in generation "
          f"{b['generation_first_reached']}, present in generations {b['generations_containing_it']}")
    print(f"  distinct sequences with it: {b['distinct_sequences_with_it']}; still present at the end: "
          f"{b['in_final_generation']} (final generation's best: {b['best_fitness_of_final_generation']})")

    r = summary["relative_to_start"]
    print(f"\ndistinct sequences relative to the starting fitness {r['starting_fitness']}")
    print(f"  infeasible {r['infeasible']} | feasible below {r['feasible_below_start']} | equal "
          f"{r['feasible_equal_to_start']} | above {r['feasible_above_start']} "
          f"({r['particles_above_start']} particles)")
    for row in r["above_start_by_value"]:
        print(f"    fitness {row['fitness']:<10.8g} {row['distinct']} distinct")

    for label, key in (("distinct sequences", "fitness_distinct"), ("all population evaluations", "fitness_population")):
        d = summary[key]
        print(f"\nfitness over {label}: {d['count']} total, {d['feasible']} feasible "
              f"({d['fraction_feasible']:.3f}), {d['infeasible']} infeasible")
        for row in d["by_value"]:
            print(f"  {row['fitness']:<12.8g} {row['count']}")

    p = summary["improvement_pairs"]
    print(f"\nimprovement pairs (distance <= {p['max_fractional_distance']}, {p['n_neighbors']} nearest neighbours, scores differ)")
    print(f"  pairs: {p['pairs']}  (both feasible: {p['pairs_both_feasible']}, "
          f"with an infeasible sequence: {p['pairs_with_an_infeasible_sequence']})")
    print(f"  sequences usable as input: {p['sequences_usable_as_input']} of {p['distinct_sequences']}; "
          f"as target: {p['sequences_usable_as_target']}")
    print(f"  mean fitness gain, both feasible: {p['mean_fitness_gain_both_feasible']}")
    print(f"  pairs within distance without the neighbour limit: {p['pairs_within_distance_ignoring_neighbour_limit']}")
    k = p["by_kind"]
    print("  by kind")
    print(f"    repair       (infeasible input -> feasible target):          {k['repair']}")
    print(f"    restore      (both feasible, target not above the start):    {k['restore']}")
    print(f"    beyond start (both feasible, target above the start):        {k['beyond_start']}")
    print(f"      of which the input is at or above the start:               {k['beyond_start_input_at_or_above_start']}")
    print(f"      distinct targets {k['beyond_start_distinct_targets']}, distinct inputs {k['beyond_start_distinct_inputs']}")
    w = p["within_distance_by_kind"]
    print(f"  without the neighbour limit: repair {w['repair']}, restore {w['restore']}, beyond start {w['beyond_start']} "
          f"(input at or above the start: {w['beyond_start_input_at_or_above_start']})")


def main(argv=None) -> int:
    args = parse_args(argv)
    preset = PRESETS[args.preset]
    pinned = INSTANCES[args.instance]
    oracle = load_instance(args.instance)  # a serialized, pinned instance; nothing is generated
    config = GAConfig(
        num_particles=args.num_particles or preset["num_particles"],
        num_generations=args.num_generations or preset["num_generations"],
        mutation_prob=args.mutation_prob,
        recombine_prob=args.recombine_prob,
        survival_quantile=args.survival_quantile,
        ga_seed=pinned.seed if args.ga_seed is None else args.ga_seed,
        init_seed=pinned.seed if args.init_seed is None else args.init_seed,
    )
    run_name = (
        f"{args.instance}-n{config.num_particles}-g{config.num_generations}"
        f"-ga{config.ga_seed}-init{config.init_seed}"
    )
    experiment_id = f"ga-init-{run_name}"
    default_root = ROOT / ("data" if args.preset == "reproduction" else "results") / "ga_init"
    out_dir = Path(args.out_dir) if args.out_dir else default_root / run_name
    existing = [out_dir / name for name in OUTPUT_FILES if (out_dir / name).exists()]
    if existing and not args.overwrite:
        print(f"{out_dir} already holds a run ({', '.join(p.name for p in existing)}); pass --overwrite to replace it")
        return 1
    for path in existing:
        path.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)

    run_config = {
        "purpose": "initial labelled sequences (LLOME genetic algorithm)",
        "algorithm": "port of holo.optim.DiscreteEvolution (pytorch-holo 0.0.1) with LLOME's train_optimizer loop",
        "preset": args.preset,
        "instance": args.instance,
        "instance_id": oracle.instance_id,
        "ga": config.to_dict(),
        "infeasible_reward": args.infeasible_reward,
    }
    tracked = TrackedOracle(
        oracle,
        budget=config.num_particles * config.num_generations + 1,  # cannot be exceeded: a hard guard
        infeasible_reward=args.infeasible_reward,
        ledger_path=out_dir / "ledger.jsonl",
        experiment_id=experiment_id,
        config=run_config,
    )
    result = run_ga(tracked, config)

    rows = unique_sequences(result)
    population_raw = np.concatenate([g.raw for g in result.generations])
    summary = {
        "experiment_id": experiment_id,
        "config_fingerprint": tracked.config_fingerprint,
        "preset": args.preset,
        "note": (
            "Debugging configuration; not a paper-matched baseline."
            if args.preset == "pilot"
            else "Paper settings: 1,000 particles x 10 generations."
        ),
        "instance": args.instance,
        "instance_role": pinned.role,
        "instance_id": oracle.instance_id,
        "ga": config.to_dict(),
        "infeasible_reward": args.infeasible_reward,
        "initial_sequence": result.initial_sequence.tolist(),
        "initial_fitness": result.initial_fitness,
        "generations_run": len(result.generations),
        "stopped_early": result.stopped_early,
        "population_evaluations": result.population_evaluations,
        "counters": tracked.counters(),
        "dataset": {
            "distinct_sequences": len(rows),
            "initial_sequence_in_dataset": tuple(result.initial_sequence.tolist()) in {tuple(r["sequence"]) for r in rows},
        },
        "generations": generation_stats(result),
        "best_ever": best_ever(result),
        "relative_to_start": relative_to_start(rows, result.initial_fitness),
        "fitness_distinct": fitness_distribution([r["raw_score"] for r in rows]),
        "fitness_population": fitness_distribution(population_raw),
        "improvement_pairs": improvement_pair_stats(
            [r["sequence"] for r in rows], [r["raw_score"] for r in rows], starting_fitness=result.initial_fitness
        ),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "git": git_state(),
        },
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    (out_dir / "sequences.jsonl").write_bytes(serialize_rows(rows))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")

    print_report(summary)
    print(f"\nwrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
