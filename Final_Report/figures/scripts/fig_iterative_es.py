"""Figure for Section 6.5 (iterative isotropic ES).

Reads stored summaries of the project repository (read-only) and writes
figures/iterative_es.pdf. Left: the validation reward of the committed mean by
round for four runs of the reference configuration under different seeds, beside
the control that takes random steps of the same size. Right: best fitness against
new oracle evaluations for the same four runs and the control. Prints the plotted numbers and the
numbers the section's text uses.

    python figures/scripts/fig_iterative_es.py --project ../../IEORE6617_LLOME_Blackbox
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

GA_BEST = 0.09375  # best fitness of the GA archive every run starts from
BLUE, GRAY = "#257de0", "#6b6b6b"

# number, run folder under results/es, where its validation curve is stored
ES_RUNS = [
    (1, "m4d-v6-arm-a-v1", ("comparison", "m4d-v6-comparison", "A")),
    (2, "m5-adaptive-arm-a-v1", ("validation", "m5-adaptive-validation-v1", "A")),
    (3, "product-svd-iterative-arm-a-v1", ("comparison", "product-svd-iterative-comparison", "A")),
    (4, "m4d-v7-arm-l-v1", ("comparison", "m4d-v7-comparison", "L")),
]


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def comparison_curve(es: Path, folder: str, arm: str):
    """Change of the validation reward x1000 by round, and the last round's interval."""
    rows = load(es / folder / "summary.json")["model_learning"]["curves"][arm]["0.6"]["aggregate"]
    change = [0.0] + [1000 * row["change_from_the_initial_mean"]["estimate"] for row in rows[1:]]
    last = rows[-1]["change_from_the_initial_mean"]
    return change, (1000 * last["low"], 1000 * last["high"]), 1000 * rows[0]["reward"]["estimate"]


def validation_curve(es: Path, folder: str, arm: str):
    """The same from a validation summary; the interval from the M5 comparison."""
    monitor = load(es / folder / "validation.json")["metrics"]["monitor"]
    change = [0.0] + [
        1000 * monitor[f"{arm}:{r}"]["temperatures"]["0.6"]["aggregate"]["change_from_the_initial_mean"]
        for r in range(1, 16)
    ]
    primary = load(es / "m5-adaptive-comparison" / "summary.json")["learning"]["primary"]["by_arm"][arm]["aggregate"]
    assert abs(1000 * primary["estimate"] - change[-1]) < 1e-9
    initial = 1000 * monitor["SFT"]["temperatures"]["0.6"]["aggregate"]["mean_positive_improvement"]
    return change, (1000 * primary["low"], 1000 * primary["high"]), initial


def es_frontier(es: Path, run: str):
    """Best fitness after each new oracle evaluation of an ES run, from its incumbent record."""
    summary = load(es / run / "iterative_es_v5.json")
    total = summary["trajectory"][-1]["oracle_calls_unique"]
    steps = [
        (inc["oracle_evaluation_index"], inc["fitness"], inc["source"], row["round"])
        for row in summary["rounds"]
        for inc in row["frontier"]["incumbents"]
    ]
    curve, best, position = [], GA_BEST, 0
    for index, fitness, _, _ in steps:
        curve += [best] * (index - 1 - position)
        best, position = fitness, index - 1
    curve += [best] * (total - position)
    by_round = [row["best_fitness"] for row in summary["trajectory"]]
    return curve, steps, by_round


def first_reached(curve, level):
    return next((i + 1 for i, value in enumerate(curve) if value >= level), None)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "iterative_es.pdf")
    args = parser.parse_args()
    es = args.project / "results" / "es"

    learning, frontier = {}, {}
    for number, run, (kind, folder, arm) in ES_RUNS:
        learning[number] = (comparison_curve if kind == "comparison" else validation_curve)(es, folder, arm)
        frontier[number] = es_frontier(es, run)
    control_rows = load(es / "m4d-v5-comparison" / "summary.json")["model_learning"]["curves"]["E"]["0.6"]["aggregate"]
    control = [0.0] + [1000 * row["change_from_the_initial_mean"]["estimate"] for row in control_rows[1:]]
    control_low = [0.0] + [1000 * row["change_from_the_initial_mean"]["low"] for row in control_rows[1:]]
    control_high = [0.0] + [1000 * row["change_from_the_initial_mean"]["high"] for row in control_rows[1:]]

    for number, run, _ in ES_RUNS:
        change, (low, high), initial = learning[number]
        curve, steps, by_round = frontier[number]
        print(
            f"run {number} ({run}): SFT reward x1000 {initial:.3f}; change x1000 by round {[round(v, 3) for v in change]}; "
            f"round 15 {change[-1]:+.3f} [{low:+.3f}, {high:+.3f}] ({100 * change[-1] / initial:+.1f}%); "
            f"evaluations {len(curve)}, final best {curve[-1]:.6f}, "
            f"first at 0.421875 {first_reached(curve, 0.421875)}, at 0.5625 {first_reached(curve, 0.5625)}, "
            f"at 0.75 {first_reached(curve, 0.75)}; best after round 5 {by_round[4]:.6f}; "
            f"new best sequences {len(steps)}, from refinement {sum(source == 'refinement' for _, _, source, _ in steps)}"
        )
    control_curve, control_steps, _ = es_frontier(es, "m4d-v5-arm-e-v1")
    print(
        f"random steps: evaluations {len(control_curve)}, final best {control_curve[-1]:.6f}, "
        f"new best sequences at evaluations {[(index, fitness) for index, fitness, _, _ in control_steps]}"
    )
    print(
        f"random steps: change x1000 by round {[round(v, 3) for v in control]}; "
        f"round 5 [{control_low[-1]:+.3f}, {control_high[-1]:+.3f}]"
    )

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6})
    fig, (left, right) = plt.subplots(1, 2, figsize=(5.5, 2.3))

    left.fill_between(range(6), control_low, control_high, color=GRAY, alpha=0.15, linewidth=0)
    for position, (number, _, _) in enumerate(ES_RUNS):
        change, (low, high), _ = learning[number]
        left.plot(range(16), change, color=BLUE, linewidth=1.2, label="ES (four runs)" if position == 0 else None)
        x = 15.5 + 0.35 * position
        left.plot([x, x], [low, high], color=BLUE, linewidth=0.8)
        left.plot([x], [change[-1]], color=BLUE, marker="o", markersize=2.6)
        left.text(17.0, change[-1], str(number), color="black", va="center", ha="left", fontsize=7)
    left.plot(range(6), control, color="#333333", linewidth=1.5, linestyle=(0, (3, 1.5)), label="Random steps")
    left.axhline(0, color="black", linewidth=0.6)
    left.set_xlabel("Round")
    left.set_ylabel(r"Reward change ($\times 10^{-3}$)")
    left.set_xticks(range(0, 16, 5))
    left.set_xlim(0, 17.8)
    left.set_ylim(-0.17, 0.9)
    left.legend(frameon=False, loc="upper left", handlelength=2.2)

    ends = {}
    for position, (number, _, _) in enumerate(ES_RUNS):
        curve = frontier[number][0]
        right.step(range(1, len(curve) + 1), curve, where="post", color=BLUE, linewidth=1.2)
        ends.setdefault(curve[-1], []).append(number)
    right.step(range(1, len(control_curve) + 1), control_curve, where="post", color="#333333", linewidth=1.5,
               linestyle=(0, (3, 1.5)), zorder=5)
    right.text(len(control_curve) + 900, control_curve[-1] - 0.035, "Random steps", color="#333333",
               va="center", ha="left", fontsize=7)
    for level, numbers in ends.items():
        right.text(41600, level, ", ".join(str(n) for n in sorted(numbers)), color="black", va="center", ha="left", fontsize=7)
    right.set_xlabel("New oracle evaluations")
    right.set_ylabel("Best fitness")
    right.set_xlim(0, 45500)
    right.set_ylim(0, 0.8)
    right.set_xticks(range(0, 40001, 10000))
    right.set_xticklabels([f"{x:,}" for x in range(0, 40001, 10000)])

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
