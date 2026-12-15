"""Figures for Section 6.3 (ES gradient estimation).

Reads the stored summaries of two fixed-state studies in the project repository
(read-only) and writes

    figures/es_gradient_fixed_state.pdf   one guided step from the SFT adapter and its controls
    figures/es_gradient_allocation.pdf    one step of seven antithetic estimators at two states

It also prints every plotted number, so that the text can be checked against the files.
Forward-difference estimators are in the second study's files and are left out here.

    python figures/scripts/fig_es_gradient.py --project ../../IEORE6617_LLOME_Blackbox
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#6b6b6b"
ANTITHETIC = ["G-AT-32", "G-AT-64", "G-AT-128", "S-AT-32", "S-AT-64", "S-AT-128", "REF-V3"]


def style(ax) -> None:
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def fixed_state(project: Path, out: Path) -> None:
    """One step from the SFT adapter on the held-out GA panel at temperature 0.6."""
    folder = project / "results" / "es" / "m4d-v4a-fixed-state-v1"
    policies = json.loads((folder / "summary_policies.json").read_text(encoding="utf-8"))["policies"]

    def change(policy: str) -> tuple[float, float, float]:
        cell = policies["paired"][f"{policy} - sft"]["G"]["0.6"]["reward"]
        base = cell["mean_b"]
        return tuple(100 * value / base for value in (cell["mean_difference"], *cell["interval95"]))

    guided = [
        ("Guided step", "es_high", BLUE),
        ("Guided step, half size", "es_high_small", BLUE),
        ("Guided step, double size", "es_high_large", BLUE),
        ("Guided step, 8,192 attempts", "es_low", BLUE),
        ("Reversed step", "negative", ORANGE),
    ]
    controls = [f"ambient_{i}" for i in range(1, 5)] + [f"in_span_{i}" for i in range(1, 5)]
    for label, policy, _ in guided:
        print(f"{label}: {change(policy)[0]:+.2f}% [{change(policy)[1]:+.2f}, {change(policy)[2]:+.2f}]")
    print("random steps:", [round(change(policy)[0], 2) for policy in controls])

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6})
    fig, ax = plt.subplots(figsize=(4.6, 2.0))
    labels = [label for label, _, _ in guided] + ["Random steps (8)"]
    for position, (label, policy, color) in enumerate(guided):
        mean, low, high = change(policy)
        ax.plot([low, high], [position, position], color=color, linewidth=1.2)
        ax.plot(mean, position, marker="o", markersize=4.5, color=color)
    for index, policy in enumerate(controls):
        ax.plot(change(policy)[0], len(guided) + (index - 3.5) * 0.07, marker="o", markersize=3.5, color=GRAY, alpha=0.8)
    ax.axvline(0, color="black", linewidth=0.6)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_ylim(len(labels) - 0.4, -0.6)
    ax.set_xlim(-7.5, 10)
    ax.set_xlabel("Change in held-out reward (%)")
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout(pad=0.3)
    fig.savefig(out)
    print("wrote", out)


def allocation(project: Path, out: Path) -> None:
    folder = project / "results" / "es" / "m4d-v4b-sampling-v1"
    cells = [("E", "0.6"), ("E", "0.8"), ("M", "0.6"), ("M", "0.8")]
    names = {"E": "SFT state", "M": "Later state"}
    tables = {
        state: json.loads((folder / f"summary_{state}.json").read_text(encoding="utf-8"))["learning"]["table"]
        for state in "EM"
    }

    def relative(state: str, temperature: str, key: str) -> float:
        return 100 * tables[state][key][temperature]["against_the_mean"]["relative_difference"]

    def above_zero(state: str, temperature: str, key: str) -> bool:
        return tables[state][key][temperature]["against_the_mean"]["interval95"][0] > 0

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6, "mathtext.fontset": "dejavuserif"})
    fig, ax = plt.subplots(figsize=(5.5, 2.3))
    width = 0.16
    for position, (state, temperature) in enumerate(cells):
        sampled = [f"es_{name}" for name in ANTITHETIC if not name.startswith("G-")]
        greedy = [f"es_{name}" for name in ANTITHETIC if name.startswith("G-")]
        random = [f"ambient_{i}" for i in range(1, 5)] + [f"span_{name}" for name in ANTITHETIC]
        groups = [(sampled, BLUE, "o", -1.0), (greedy, AQUA, "^", 0.0), (random, GRAY, "s", 1.0)]
        for keys, color, marker, offset in groups:
            values = sorted(relative(state, temperature, key) for key in keys)
            spread = [position + offset * 1.35 * width + (i - (len(values) - 1) / 2) * 0.022 for i in range(len(values))]
            ax.plot(spread, values, linestyle="none", marker=marker, markersize=3.6, color=color, alpha=0.85, markeredgewidth=0)
            ax.plot([spread[0] - 0.02, spread[-1] + 0.02], [sum(values) / len(values)] * 2, color=color, linewidth=1.2)
        guided = sampled + greedy
        print(
            f"{state} at {temperature}: guided {min(relative(state, temperature, k) for k in guided):+.1f} to "
            f"{max(relative(state, temperature, k) for k in guided):+.1f}% "
            f"(mean {sum(relative(state, temperature, k) for k in guided) / len(guided):+.2f}, "
            f"{sum(above_zero(state, temperature, k) for k in guided)} of {len(guided)} intervals above zero, "
            f"{sum(relative(state, temperature, k) > 0 for k in guided)} positive); "
            f"random {min(relative(state, temperature, k) for k in random):+.1f} to "
            f"{max(relative(state, temperature, k) for k in random):+.1f}% "
            f"(mean {sum(relative(state, temperature, k) for k in random) / len(random):+.2f}, "
            f"{sum(above_zero(state, temperature, k) for k in random)} of {len(random)} intervals above zero, "
            f"{sum(relative(state, temperature, k) > 0 for k in random)} positive)"
        )
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels([f"{names[state]}\n$T={temperature}$" for state, temperature in cells])
    ax.set_xlim(-0.5, len(cells) - 0.5)
    ax.set_ylabel("Change in held-out reward (%)")
    ax.tick_params(axis="x", length=0)
    style(ax)
    handles = [
        plt.Line2D([], [], linestyle="none", marker="o", markersize=4, color=BLUE, label="Guided step, sampled decoding (4)"),
        plt.Line2D([], [], linestyle="none", marker="^", markersize=4, color=AQUA, label="Guided step, greedy decoding (3)"),
        plt.Line2D([], [], linestyle="none", marker="s", markersize=4, color=GRAY, label="Random step (11)"),
    ]
    fig.legend(handles=handles, frameon=False, loc="upper center", ncol=3, handletextpad=0.1, columnspacing=1.0, fontsize=7.5)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.91))
    fig.savefig(out)
    print("wrote", out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    fixed_state(args.project, args.out_dir / "es_gradient_fixed_state.pdf")
    allocation(args.project, args.out_dir / "es_gradient_allocation.pdf")


if __name__ == "__main__":
    main()
