"""Figure for Section 6.6 (adaptive Gaussian ES).

Reads stored summaries of the project repository (read-only) and writes
figures/adaptive_es.pdf. Left: the validation reward of the committed mean by
round for the isotropic, the adaptive and the trace-normalized run, with the
interval after round 15. Right: the RMS of the log-scales by round for the two
adaptive runs, beside what steps of the recorded sizes in unrelated directions
would accumulate. Prints the plotted numbers and the numbers the section's text
uses.

    python figures/scripts/fig_adaptive_es.py --project ../../IEORE6617_LLOME_Blackbox
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
ARMS = [("A", "Isotropic", BLUE), ("B", "Adaptive", ORANGE), ("C", "Trace-normalized", AQUA)]


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "adaptive_es.pdf")
    args = parser.parse_args()
    es = args.project / "results" / "es"
    monitor = load(es / "m5-adaptive-validation-v1" / "validation.json")["metrics"]["monitor"]
    comparison = load(es / "m5-adaptive-comparison" / "summary.json")
    readings = load(es / "m5-adaptive-endpoint-readings" / "summary.json")
    primary = comparison["learning"]["primary"]["by_arm"]
    rate = readings["config"]["covariance_learning_rate"]

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6})
    fig, (left, right) = plt.subplots(1, 2, figsize=(5.5, 2.3))

    for position, (arm, label, color) in enumerate(ARMS):
        change = [0.0] + [
            1000 * monitor[f"{arm}:{r}"]["temperatures"]["0.6"]["aggregate"]["change_from_the_initial_mean"]
            for r in range(1, 16)
        ]
        interval = primary[arm]["aggregate"]
        low, high = 1000 * interval["low"], 1000 * interval["high"]
        assert abs(1000 * interval["estimate"] - change[-1]) < 1e-9
        left.plot(range(16), change, color=color, linewidth=1.3, label=label)
        x = 15.5 + 0.4 * position
        left.plot([x, x], [low, high], color=color, linewidth=0.8)
        left.plot([x], [change[-1]], color=color, marker="o", markersize=2.6)
        frontier = comparison["frontier"]["runs"][arm]
        print(
            f"{label}: change x1000 by round {[round(v, 3) for v in change]}; round 15 {change[-1]:+.3f} "
            f"[{low:+.3f}, {high:+.3f}]; final best {frontier['final_best_fitness']:.6f}, "
            f"evaluations {frontier['oracle_calls_unique']}"
        )
    for name, contrast in comparison["primary"]["contrasts"].items():
        e, f = contrast["estimate"], contrast["fresh_endpoint_seeds"]
        print(
            f"{name}: {1000 * e['estimate']:+.3f} [{1000 * e['low']:+.3f}, {1000 * e['high']:+.3f}]; "
            f"fresh seeds {1000 * f['estimate']:+.3f} [{1000 * f['low']:+.3f}, {1000 * f['high']:+.3f}]"
        )
    left.axhline(0, color="black", linewidth=0.6)
    left.set_xlabel("Round")
    left.set_ylabel(r"Reward change ($\times 10^{-3}$)")
    left.set_xticks(range(0, 16, 5))
    left.set_xlim(0, 17.0)
    left.set_ylim(-0.02, 0.66)
    left.legend(frameon=False, loc="upper left", handlelength=1.8)

    for arm, label, color in ARMS[1:]:
        record = readings["covariance"][arm]
        rounds = record["by_round"]
        moved = [0.0] + [row["log_scale_rms_after"] for row in rounds]
        reference = [0.0] + [
            math.sqrt(sum((rate * row["rms"]) ** 2 for row in rounds[: k + 1])) for k in range(len(rounds))
        ]
        summed = record["summed_updates"]
        assert abs(reference[-1] - summed["rms_of_unrelated_steps_of_the_recorded_sizes"]) < 1e-9
        right.plot(range(16), moved, color=color, linewidth=1.3, label=label)
        right.plot(range(16), reference, color=color, linewidth=1.0, linestyle=(0, (3, 1.5)))
        print(
            f"{label}: log-scale RMS by round {[round(v, 4) for v in moved]}; unrelated steps {[round(v, 4) for v in reference]}; "
            f"permuted rewards: mean {summed['permuted']['rms_mean']:.4f}, 95th percentile {summed['permuted']['rms_q95']:.4f}, "
            f"p {summed['permuted']['rms_p']:.3f}"
        )
    isotropic = readings["covariance"]["A"]["summed_updates"]
    print(f"Isotropic, unapplied covariance gradients: would have summed to {isotropic['rms']:.4f}")
    right.plot([], [], color="#6b6b6b", linewidth=1.0, linestyle=(0, (3, 1.5)), label="Unrelated steps")
    right.set_xlabel("Round")
    right.set_ylabel("Log-scale RMS")
    right.set_xticks(range(0, 16, 5))
    right.set_xlim(0, 15.3)
    right.set_ylim(0, 0.08)
    right.legend(frameon=False, loc="upper left", handlelength=1.8)

    for ax in (left, right):
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout(pad=0.3, w_pad=1.5)
    fig.savefig(args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
