"""Figure for Section 6.4 (search-space parameterization).

Reads the stored summary of the fifteen-round comparison of rank scaling and
multiplicative SVD in the project repository (read-only) and writes
figures/parameterization_iterative.pdf: the validation reward of the committed
mean by round and its KL divergence from the SFT model. Prints the plotted numbers.

    python figures/scripts/fig_parameterization.py --project ../../IEORE6617_LLOME_Blackbox
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE = "#257de0", "#f47230"
ARMS = [("A", "Rank scaling", BLUE), ("B", "Multiplicative SVD", ORANGE)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "parameterization_iterative.pdf")
    args = parser.parse_args()
    path = args.project / "results" / "es" / "product-svd-iterative-comparison" / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    curves = summary["model_learning"]["curves"]
    kl = summary["psi"]["kl"]["arms"]

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6})
    fig, (left, right) = plt.subplots(1, 2, figsize=(5.5, 2.2))
    for arm, label, color in ARMS:
        rows = curves[arm]["0.6"]["aggregate"]
        rounds = [row["round"] for row in rows]
        change = [0.0] + [1000 * row["change_from_the_initial_mean"]["estimate"] for row in rows[1:]]
        low = [0.0] + [1000 * row["change_from_the_initial_mean"]["low"] for row in rows[1:]]
        high = [0.0] + [1000 * row["change_from_the_initial_mean"]["high"] for row in rows[1:]]
        left.fill_between(rounds, low, high, color=color, alpha=0.13, linewidth=0)
        left.plot(rounds, change, color=color, linewidth=1.4, marker="o", markersize=2.6, label=label)
        divergence = [0.0] + [1000 * row["kl_mean"] for row in kl[arm]["rounds"]]
        right.plot(range(len(divergence)), divergence, color=color, linewidth=1.4, marker="o", markersize=2.6, label=label)
        print(
            f"{label}: SFT reward x1000 {1000 * rows[0]['reward']['estimate']:.3f}; "
            f"change x1000 by round {[round(v, 3) for v in change]}; "
            f"round 15 [{low[-1]:.3f}, {high[-1]:.3f}]; KL x1000 by round {[round(v, 3) for v in divergence]}"
        )
    left.axhline(0, color="black", linewidth=0.6)
    left.set_xlabel("Round")
    left.set_ylabel(r"Reward change ($\times 10^{-3}$)")
    left.legend(frameon=False, loc="upper left", handlelength=1.8)
    right.set_xlabel("Round")
    right.set_ylabel(r"KL from SFT ($\times 10^{-3}$)")
    for ax in (left, right):
        ax.set_xticks(range(0, 16, 5))
        ax.set_xlim(0, 15.3)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    right.set_ylim(0, None)
    fig.tight_layout(pad=0.3, w_pad=1.5)
    fig.savefig(args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
