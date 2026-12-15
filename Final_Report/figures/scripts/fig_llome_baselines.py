"""Figure for Section 6.1 (LLOME baselines): best fitness against new oracle evaluations.

Reads the oracle ledgers of the four development runs in the project repository
(read-only) and writes figures/llome_baselines.pdf. Also prints the numbers the
section's table uses, so that the table can be checked against the ledgers.

    python figures/scripts/fig_llome_baselines.py --project ../../IEORE6617_LLOME_Blackbox
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

GA_BEST = 0.09375  # best fitness of the GA archive every run starts from
BLUE, ORANGE = "#257de0", "#f47230"
RUNS = [  # label, folder under results/marge, color, line style
    ("Latest-round seeds, MargE", "b5-pilot-v1-ext10", BLUE, "-"),
    ("Latest-round seeds, frozen SFT", "b5-pilot-frozen-v1-ext10", BLUE, (0, (4, 2))),
    ("Archive seeds, MargE", "d1a-diverse-marge-v1-ext15", ORANGE, "-"),
    ("Archive seeds, frozen SFT", "d1b-diverse-frozen-v1-ext15", ORANGE, (0, (4, 2))),
]


def best_so_far(ledger: Path) -> list[float]:
    """Best feasible fitness known after each new (uncached) oracle evaluation."""
    curve, best = [], GA_BEST
    with ledger.open(encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            if row["cache_hit"]:
                continue
            if row["feasible"] and row["raw_score"] is not None:
                best = max(best, row["raw_score"])
            curve.append(best)
    return curve


def first_reached(curve: list[float], level: float):
    return next((i + 1 for i, value in enumerate(curve) if value >= level), None)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "llome_baselines.pdf")
    args = parser.parse_args()

    curves = {
        label: best_so_far(args.project / "results" / "marge" / folder / "oracle_ledger.jsonl")
        for label, folder, _, _ in RUNS
    }
    common = min(len(curve) for curve in curves.values())
    for label, curve in curves.items():
        print(
            f"{label}: evaluations {len(curve)}, final {curve[-1]:.6f}, "
            f"first at 0.421875 {first_reached(curve, 0.421875)}, first at 0.5625 {first_reached(curve, 0.5625)}, "
            f"AUC({common}) {sum(curve[:common]) / common:.4f}"
        )

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6})
    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    for label, _, color, style in RUNS:
        curve = curves[label]
        ax.step(range(1, len(curve) + 1), curve, where="post", color=color, linestyle=style, linewidth=1.4, label=label)
    ax.set_xlabel("New oracle evaluations")
    ax.set_ylabel("Best fitness")
    ax.set_xlim(0, 30000)
    ax.set_ylim(0, 0.62)
    ax.set_xticks(range(0, 30001, 5000))
    ax.set_xticklabels([f"{x:,}" for x in range(0, 30001, 5000)])
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="lower right", handlelength=2.6)
    fig.tight_layout(pad=0.3)
    fig.savefig(args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
