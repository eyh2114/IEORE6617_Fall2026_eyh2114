"""ProductSVD exploration and update magnitude: do two arms with the same sigma start identically?

The instruction (docs/LLOME_PRODUCT_SVD_MAGNITUDE_INSTRUCTIONS.md, section 4):
"Verify that arms sharing the same sigma produce identical first-round
population observations and gradient estimates before their different mean
updates."

Two arms of the experiment share the master seed and every seed derived from
it, and the arm's name enters no seed. Arms with the same sigma therefore put
the same perturbed models on the same round-1 panel under the same decoding
seeds: everything of round 1 up to the gradient estimate must be the same, and
the first steps differ only in their size (``z_1 = eta g / q(g)``, so the two
means after round 1 are in the ratio of the two step sizes).

``first-round DIR DIR`` compares the records of two runs (finished, or stopped
after their first round): the settings, the round-1 panel, every evaluation row
of the mean before the update (phase A) and of the population (phase B) apart
from its timings, the direction and decoding seeds, the per-prompt rewards of
both signs, the replicate gradients, the gradient estimate and its whole
diagnostic block, and the means after the first step. CPU, no model, no oracle
call; it reads the two folders and writes nothing but the optional ``--out``
file. Exit code 0 if every check holds, 1 if not.

    python scripts/product_svd_magnitude_checks.py first-round results/es/product-svd-magnitude-arm-a-v1 results/es/product-svd-magnitude-arm-c-v1 [--out FILE]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

RESULT = "iterative_es_v5.json"
#: Fields of an evaluation row that are timings of the process, not observations.
TIMINGS = ("seconds", "scoring_seconds")
#: What the two arms may differ in: the arm's name, the size of the step, and descriptive text.
ARM_SETTINGS = ("label", "update_displacement")
#: Blocks of round 1's training record that are made before the update.
BEFORE_THE_UPDATE = ("cohort", "direction_seeds", "population_seeds", "prompt_plus", "prompt_minus", "replicate_gradients", "gradient", "cohort_gradients", "mean_before", "population")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def first_round(folder: Path) -> dict[str, Any]:
    """What a run recorded of its first round. ``SystemExit`` if the round is not complete."""
    state = read_json(folder / "run.json")
    saved = folder / "checkpoint" / "rounds.json"
    rounds = read_json(folder / RESULT)["rounds"] if (folder / RESULT).exists() else read_json(saved) if saved.exists() else []
    if not rounds or rounds[0]["round"] != 1:
        raise SystemExit(f"{folder} does not hold a completed first round")
    rows = []
    with open(folder / "evals.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["round"] == 1 and row["phase"] in ("A", "B"):
                rows.append({k: v for k, v in row.items() if k not in TIMINGS})
    rows.sort(key=lambda r: (r["phase"], r["index"]))
    return {"folder": folder.as_posix(), "settings": state["settings"], "config_sha256": state["config_sha256"], "summary": rounds[0], "rows": rows,
            "panel": (folder / "rounds" / "round_01" / "panel.json").read_bytes(), "training": read_json(folder / "rounds" / "round_01" / "training.json")}


def compare_first_round(a: Path, b: Path) -> dict[str, Any]:
    """The first rounds of two runs that share sigma. Returns the checks (all must be true) and what was compared."""
    x, y = first_round(a), first_round(b)
    sx, sy = x["settings"], y["settings"]
    eta_x, eta_y = sx["update_displacement"], sy["update_displacement"]
    gx, gy = x["summary"]["gradient"], y["summary"]["gradient"]
    zx, zy = np.asarray(x["summary"]["z"], dtype=np.float64), np.asarray(y["summary"]["z"], dtype=np.float64)
    moved = bool(x["summary"]["update"]["applied"]) and bool(y["summary"]["update"]["applied"])
    ratio = eta_y / eta_x
    # z_1 = eta * (g / q(g)) from z_0 = 0: a ratio of the step sizes that is a power of two scales the float64 coordinates exactly.
    exact = ratio > 0 and float(np.log2(ratio)).is_integer()
    scaled = zx * ratio
    gap = float(np.max(np.abs(scaled - zy))) if zx.size else 0.0
    population = [r for r in x["rows"] if r["phase"] == "B"]
    checks = {
        "same_sigma": sx["sigma"] == sy["sigma"],
        "same_master_seed": sx["master_seed"] == sy["master_seed"],
        "settings_differ_in_the_arm_and_the_step_only": {k: v for k, v in sx.items() if k not in ARM_SETTINGS} == {k: v for k, v in sy.items() if k not in ARM_SETTINGS},
        "round_one_panel_identical": x["panel"] == y["panel"],
        "mean_and_population_rows_identical": x["rows"] == y["rows"] and len(x["rows"]) > 0,
        "population_rows_present": len(population) > 0,
        "seeds_rewards_and_gradients_of_the_training_record_identical": all(x["training"][k] == y["training"][k] for k in BEFORE_THE_UPDATE),
        "gradient_estimate_identical": gx["vector"] == gy["vector"],
        "gradient_diagnostics_identical": gx == gy,
        "mean_before_and_population_summaries_identical": all(x["summary"][k] == y["summary"][k] for k in ("panel", "mean_before", "population")),
        "means_after_the_first_step_are_in_the_ratio_of_the_step_sizes": bool(np.array_equal(scaled, zy)) if exact else bool(np.allclose(scaled, zy, rtol=1e-12, atol=0.0)),
        "the_first_steps_differ_as_configured": (eta_x == eta_y) == bool(np.array_equal(zx, zy)) if moved else True,
    }
    return {"what": "the first round of two arms with the same sigma: identical observations and gradient estimate before the update; the means after it differ by the ratio of the step sizes",
            "arms": {"first": {"folder": x["folder"], "arm": sx["label"], "sigma": sx["sigma"], "update_displacement": eta_x, "config_sha256": x["config_sha256"]},
                     "second": {"folder": y["folder"], "arm": sy["label"], "sigma": sy["sigma"], "update_displacement": eta_y, "config_sha256": y["config_sha256"]}},
            "compared": {"evaluation_rows": len(x["rows"]), "population_rows": len(population), "gradient_dimension": len(gx["vector"]), "ratio_of_the_step_sizes": ratio,
                         "ratio_is_a_power_of_two_so_the_scaling_is_exact": bool(exact), "largest_gap_of_the_scaled_mean": gap, "both_first_steps_were_made": moved,
                         "fields_not_compared": list(TIMINGS)},
            "checks": checks, "identical": all(checks.values())}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="stage", required=True)
    first = sub.add_parser("first-round", help="compare the first rounds of two arms with the same sigma")
    first.add_argument("runs", nargs=2, type=Path, metavar="DIR")
    first.add_argument("--out", type=Path, help="write the comparison to this file (not into a run's folder)")
    args = parser.parse_args(argv)
    a, b = (p if p.is_absolute() else ROOT / p for p in args.runs)
    record = compare_first_round(a, b)
    text = json.dumps(record, indent=2) + "\n"
    if args.out:
        out = args.out if args.out.is_absolute() else ROOT / args.out
        if out.resolve().parent in (a.resolve(), b.resolve()):
            raise SystemExit("the comparison is not written into a run's folder")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8", newline="\n")
    print(text, end="")
    print("identical before the update" if record["identical"] else "THE FIRST ROUNDS DIFFER: " + ", ".join(k for k, v in record["checks"].items() if not v))
    return 0 if record["identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
