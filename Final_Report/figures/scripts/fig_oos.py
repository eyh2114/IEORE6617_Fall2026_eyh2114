"""Figure and numbers for Section 6.7 (out-of-sample optimization).

Reads one stored analysis of the project repository (read-only) and writes
figures/oos.pdf: the best fitness against new oracle evaluations of the six
Pythia-160M methods on each of the five out-of-sample instances. Prints the
numbers of the section's tables and of its text, those of the higher-fitness
prompt set from the stored evaluation on the pooled final archives.

    python figures/scripts/fig_oos.py --project ../../IEORE6617_LLOME_Blackbox
"""
import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BLUE, ORANGE, DARK, LIGHT = "#257de0", "#f47230", "#333333", "#9cc4f0"
METHODS = ["frozen", "marge", "reference", "greedy", "svd", "adaptive"]
NAMES = {
    "frozen": "Frozen SFT", "marge": "MargE", "reference": "ES reference",
    "greedy": "ES greedy", "svd": "ES-SVD", "adaptive": "ES adaptive", "sft": "SFT adapter",
}
OTHER_ES = ["greedy", "svd", "adaptive"]


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def curve(method: dict, start: float):
    """The best fitness as a step function of new oracle evaluations."""
    points = {0: start}
    for level, evaluations in method["evaluations_to"].items():
        if evaluations is not None:
            points[evaluations] = max(points.get(evaluations, 0.0), float(level))
    xs = sorted(points)
    ys, best = [], 0.0
    for x in xs:
        best = max(best, points[x])
        ys.append(best)
    assert abs(ys[-1] - method["final_best"]) < 1e-6, (ys[-1], method["final_best"])
    xs.append(method["oracle_calls_unique"])
    ys.append(ys[-1])
    return [x / 1000 for x in xs], ys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "oos.pdf")
    args = parser.parse_args()
    summary = load(args.project / "results" / "oos" / "adaptive-v1" / "summary.json")
    runs = summary["per_benchmark"]
    names = sorted(runs)

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6})
    fig, axes = plt.subplots(2, 3, figsize=(5.5, 3.3), sharex=True, sharey=True)
    flat = axes.ravel()
    for axis, name in zip(flat, names):
        methods = runs[name]["methods"]
        start = runs[name]["initial_best_fitness"][0]
        for key in OTHER_ES:
            axis.step(*curve(methods[key], start), where="post", color=LIGHT, linewidth=0.8, zorder=2)
        axis.step(*curve(methods["reference"], start), where="post", color=BLUE, linewidth=1.3, zorder=3)
        axis.step(*curve(methods["marge"], start), where="post", color=ORANGE, linewidth=1.3, zorder=4)
        axis.step(*curve(methods["frozen"], start), where="post", color=DARK, linewidth=1.3, zorder=5)
        axis.set_title(name, fontsize=8, pad=3)
        axis.grid(axis="y", color="#dddddd", linewidth=0.5)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        axis.tick_params(width=0.6, length=2.5)
    for axis in flat[:5]:
        axis.set_xlim(0, 66)
        axis.set_ylim(0, 0.62)
        axis.set_yticks([0, 0.2, 0.4, 0.6])
        axis.set_xticks([0, 20, 40, 60])
    for axis in (flat[0], flat[3]):
        axis.set_ylabel("Best fitness")
    for axis in (flat[2], flat[3], flat[4]):
        axis.set_xlabel("Evaluations (thousands)")
    flat[2].tick_params(labelbottom=True)
    flat[5].axis("off")
    handles = [
        Line2D([], [], color=DARK, linewidth=1.3, label="Frozen SFT"),
        Line2D([], [], color=ORANGE, linewidth=1.3, label="MargE"),
        Line2D([], [], color=BLUE, linewidth=1.3, label="ES reference"),
        Line2D([], [], color=LIGHT, linewidth=0.8, label="Other ES variants"),
    ]
    flat[5].legend(handles=handles, loc="center", frameon=False, fontsize=8)
    fig.tight_layout(pad=0.4, w_pad=0.8, h_pad=0.8)
    fig.savefig(args.out)
    print(f"wrote {args.out}")

    # Table 1: optimization.
    print("\nInitial best fitness:", {n: runs[n]["initial_best_fitness"][0] for n in names})
    print("Common budget:", {n: runs[n]["common_budget"] for n in names})
    for key, title in (
        ("auc_oracle", "AUC over the common oracle budget"),
        ("best_at_common_oracle", "Best fitness at the common oracle budget"),
        ("final_best", "Final best fitness"),
        ("auc_attempts", "AUC over the common generation attempts"),
        ("oracle_calls_unique", "New oracle evaluations"),
        ("generation_attempts", "Generation attempts"),
    ):
        print(f"\n{title}")
        for m in METHODS:
            values = [runs[n]["methods"][m][key] for n in names]
            above = sum(v > runs[n]["methods"]["frozen"][key] + 1e-12 for v, n in zip(values, names))
            print(f"  {NAMES[m]:14s}", " ".join(f"{v:9.3f}" for v in values), f"| mean {statistics.mean(values):.3f} | above frozen SFT on {above}")

    # Table 2: the final models on the two fixed prompt sets.
    evaluation = summary["evaluation"]["benchmarks"]
    for panel in ("archive", "independent"):
        for temperature in ("T0.8", "T1"):
            print(f"\n{panel} prompts, {temperature}: improvement x1000 per instance | mean | above SFT | feasible | copy | parse")
            for m in ["sft"] + METHODS[1:]:
                cells = [evaluation[n][panel]["means"][m][temperature] for n in names]
                base = [evaluation[n][panel]["means"]["sft"][temperature] for n in names]
                gains = [1000 * c["positive_improvement"] for c in cells]
                above = sum(c["positive_improvement"] > b["positive_improvement"] for c, b in zip(cells, base))
                ratios = [c["positive_improvement"] / b["positive_improvement"] for c, b in zip(cells, base)]
                print(
                    f"  {NAMES[m]:14s}", " ".join(f"{g:6.3f}" for g in gains), f"| {statistics.mean(gains):.3f} | {above} of 5",
                    f"| ratio {min(ratios):.2f} to {max(ratios):.2f}",
                    f"| {100 * statistics.mean(c['feasible_rate'] for c in cells):.1f}%",
                    f"| {100 * statistics.mean(c['copy_rate'] for c in cells):.1f}%",
                    f"| {100 * statistics.mean(c['parse_rate'] for c in cells):.1f}%",
                )

    # The higher-fitness prompts: 256 sequences of the pooled final archives per instance.
    pooled = load(args.project / "results" / "oos" / "eval-pooled" / "summaries" / "oos-pooled-final-v1" / "summary.json")
    tags = {"sft": "sft", "marge": "marge-final", "reference": "es-reference-final",
            "greedy": "es-greedy-final", "svd": "es-svd-final", "adaptive": "es-adaptive-final"}
    stems = [n.lower().replace("-", "") for n in names]
    fitness = [pooled["checkpoints"][f"{s}-sft@pooled"]["panel_fitness"] for s in stems]
    print("\nHigher-fitness prompts, panel fitness mean and max:", [(round(f["mean"], 3), f["max"]) for f in fitness])
    for temperature in ("T0.8", "T1"):
        print(f"\nhigher-fitness prompts, {temperature}: improvement x1000 per instance | mean | above SFT (significant) | feasible | copy | success@16")
        for m in ["sft"] + METHODS[1:]:
            cells = [pooled["checkpoints"][f"{s}-{tags[m]}@pooled"]["metrics"][temperature]["all"] for s in stems]
            base = [pooled["checkpoints"][f"{s}-sft@pooled"]["metrics"][temperature]["all"] for s in stems]
            gains = [1000 * c["positive_improvement"]["mean"] for c in cells]
            above = sum(c["positive_improvement"]["mean"] > b["positive_improvement"]["mean"] for c, b in zip(cells, base))
            resolved = 0
            if m != "sft":
                for s in stems:
                    record = next(c for c in pooled["comparisons"] if c["a"] == f"{s}-{tags[m]}@pooled")
                    difference = record["by_temperature"][temperature]["positive_improvement"]
                    resolved += difference["excludes_zero"] and difference["mean"] > 0
            successes = [c["success_at_16"]["mean"] for c in cells]
            print(
                f"  {NAMES[m]:14s}", " ".join(f"{g:6.3f}" for g in gains), f"| {statistics.mean(gains):.3f} | {above} of 5 ({resolved})",
                f"| {100 * statistics.mean(c['feasible_rate']['mean'] for c in cells):.1f}%",
                f"| {100 * statistics.mean(c['copy_rate']['mean'] for c in cells):.1f}%",
                f"| {100 * min(successes):.1f}% to {100 * max(successes):.1f}%",
            )

    # Where the ES runs found their new best sequences.
    print("\nIncumbent discoveries of the ES runs (A / B / D / H = mean before, population, mean after, refinement):")
    for n in names:
        for m, record in runs[n]["es"].items():
            if m not in METHODS:
                continue
            found = {k: v for k, v in record.items() if "incumbent" in k}
            print(f"  {n} {NAMES[m]:14s} {found}")


if __name__ == "__main__":
    main()
