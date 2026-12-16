"""The figures of ``scripts/product_svd_single_update.py summary --figures``: PNG files from its summary.

Colour follows the search space of a condition in every figure (the project's
series palette, as in the earlier ProductSVD figures: rank scaling blue,
additive ProductSVD orange, multiplicative ProductSVD aqua). A filled mark is
a reward-guided step, a hollow mark of the same colour its reversed step; grey
marks are the reward-independent controls (circles: ambient random steps;
crosses: permuted-reward steps). A vertical bar is a 95% interval from
resampling the prompts. A panel has one y axis. Every number drawn is in the
summary's tables (``report.md``).
"""

from __future__ import annotations

import textwrap
from pathlib import Path

from product_svd_common import ARM_TITLES, ARMS

NOTE = ("One checkpoint, one evaluation panel, one gradient estimate per condition. Changes against the unchanged SFT model on the same prompts and decoding seeds; "
        "bars: 95% intervals from resampling the prompts.")
RELATIVE = ("mean_positive_improvement", "best_of_k_improvement", "improvement_given_feasible")


def figures(summary: dict, folder: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from archive_decoding import AXIS, GRID, INK, SECONDARY, SERIES

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    setup = summary["setup"]
    k = setup["responses"]
    style = {a: SERIES[ARMS.index(a)] for a in ARMS}
    first = setup["primary_temperature"]
    temperatures = [first] + [t for t in setup["temperatures"] if t != first]
    note = NOTE + (" A functional check: not interpreted." if summary["smoke"] or summary["kind"] != "diagnostic" else "")

    def wrapped(width_inches: float) -> str:
        return textwrap.fill(note, int(width_inches * 13.5))
    control_grey, permuted_grey = "#9a9a9a", "#5f5f5f"
    out: list[Path] = []

    def finish(ax, title, ylabel):
        ax.set_title(title, fontsize=10, loc="left", color=INK)
        ax.set_ylabel(ylabel, color=INK, fontsize=9)
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.axhline(0.0, color=SECONDARY, linewidth=1.0, zorder=1)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.tick_params(colors=SECONDARY, labelsize=8)

    def label(c):
        return f"{ARM_TITLES[c['arm']].replace(' ProductSVD', '')}\nq {c['target']:g}"

    def factor(metric, sft):
        return 100.0 / sft if metric in RELATIVE else 100.0

    def legend():
        return [Line2D([], [], color=INK, marker="o", markersize=7, markeredgecolor="white", linewidth=0, label="Reward-guided step (colour: search space)"),
                Line2D([], [], color=INK, marker="o", markersize=7, markerfacecolor="white", markeredgewidth=1.2, linewidth=0, label="Reversed step"),
                Line2D([], [], color=control_grey, marker="o", markersize=5, linewidth=0, label="Ambient random steps"),
                Line2D([], [], color=permuted_grey, marker="x", markersize=6, linewidth=0, label="Permuted-reward steps"),
                Line2D([], [], color=INK, marker="_", markersize=12, linewidth=0, label="Mean of a set of controls")]

    def save(fig, name, top=0.9):
        fig.legend(handles=legend(), frameon=False, fontsize=8.5, loc="lower center", ncol=5, handlelength=1.6)
        fig.suptitle(wrapped(fig.get_figwidth()), fontsize=8, color=SECONDARY, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0.07, 1, top))
        path = folder / name
        fig.savefig(path, dpi=160)
        plt.close(fig)
        out.append(path)

    def draw(ax, part, temperature, metric):
        """One panel: every condition's guided and reversed step and its two sets of controls, as changes from the SFT model."""
        conditions = part["conditions"]
        for x, c in enumerate(conditions):
            v = next(row for row in c["by_temperature"] if row["temperature"] == temperature)["comparisons"][metric]
            f = factor(metric, v["sft_value"])
            colour, marker = style[c["arm"]]
            for block, offset, grey, mark in ((v["ambient"], 0.16, control_grey, "o"), (v["permuted"], 0.32, permuted_grey, "x")):
                values = [f * item["difference"] for item in block["control_changes"] if item["difference"] is not None]
                if values:
                    ax.plot([x + offset] * len(values), values, color=grey, marker=mark, markersize=5 if mark == "o" else 6, linewidth=0, zorder=2)
                    ax.plot([x + offset - 0.06, x + offset + 0.06], [f * block["mean_control_change"]["difference"]] * 2, color=INK, linewidth=1.6, zorder=3)
            for comparison, offset, hollow in ((v["guided_minus_sft"], -0.2, False), (v["reversed_minus_sft"], -0.04, True)):
                if comparison is None or comparison["difference"] is None:
                    continue
                ax.plot([x + offset] * 2, [f * b for b in comparison["interval_95"]], color=colour, linewidth=1.4, alpha=0.7, zorder=2)
                ax.plot([x + offset], [f * comparison["difference"]], color=colour, marker=marker, markersize=7, markeredgecolor=colour if hollow else "white",
                        markerfacecolor="white" if hollow else colour, markeredgewidth=1.2 if hollow else 0.8, linewidth=0, zorder=4)
        ax.set_xticks(range(len(conditions)))
        ax.set_xticklabels([label(c) for c in conditions], fontsize=8)
        ax.set_xlim(-0.5, len(conditions) - 0.4)

    def reward_figure(part, name, heading):
        fig, axes = plt.subplots(1, len(temperatures), figsize=(6.6 * len(temperatures), 4.8), squeeze=False)
        for ax, temperature in zip(axes[0], temperatures):
            draw(ax, part, temperature, "mean_positive_improvement")
            finish(ax, f"{heading}: temperature {temperature:g}" + (" (primary)" if temperature == first else ""), "Change (% of the SFT model's reward)")
        save(fig, name)

    # ---- 1: the primary reward on the held-out panel, weight-matched
    reward_figure(summary["primary"], "held_out_reward.png", "Mean positive improvement")

    # ---- 2: best of k and success at k, at both temperatures
    fig, axes = plt.subplots(len(temperatures), 2, figsize=(13.2, 4.4 * len(temperatures)), squeeze=False)
    for row, temperature in enumerate(temperatures):
        draw(axes[row][0], summary["primary"], temperature, "best_of_k_improvement")
        finish(axes[row][0], f"Best-of-{k} positive improvement: temperature {temperature:g}", "Change (% of the SFT model's)")
        draw(axes[row][1], summary["primary"], temperature, "success_at_k")
        finish(axes[row][1], f"Success@{k}: temperature {temperature:g}", "Change (percentage points)")
    save(fig, "best_of_k_and_success.png", top=0.95)

    # ---- 3: teacher-forced KL of every policy, at the primary displacement and after the rescaling
    b = summary["behaviour"]
    spaces = list(b["kl_by_space_and_kind"])
    kinds = [("guided", "o", None), ("reversed", "o", "white"), ("ambient", "o", control_grey), ("permuted", "x", permuted_grey)]
    panels = [("At the primary effective displacement", b["kl_by_space_and_kind"])] + ([("After rescaling to the common KL target", b["matched_kl_by_space_and_kind"])] if b["secondary_comparison"] else [])
    fig, axes = plt.subplots(1, len(panels), figsize=(6.6 * len(panels), 4.6), sharey=True, squeeze=False)
    for ax, (heading, data) in zip(axes[0], panels):
        for x, arm in enumerate(spaces):
            colour, _ = style[arm]
            for j, (kind, mark, face) in enumerate(kinds):
                values = [v for v in data.get(arm, {}).get(kind, []) if v > 0]
                if not values:
                    continue
                position = x + (j - 1.5) * 0.17
                if kind in ("guided", "reversed"):
                    ax.plot([position] * len(values), values, color=colour, marker=mark, markersize=6, markerfacecolor=colour if face is None else face, markeredgecolor=colour, markeredgewidth=1.1,
                            linewidth=0, zorder=3)
                else:
                    ax.plot([position] * len(values), values, color=face, marker=mark, markersize=5 if mark == "o" else 6, linewidth=0, zorder=2)
        ax.axhline(b["target"]["kl"], color=INK, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
        ax.set_yscale("log")
        ax.set_xticks(range(len(spaces)))
        ax.set_xticklabels([ARM_TITLES[a] for a in spaces], fontsize=8.5)
        ax.set_title(heading, fontsize=10, loc="left", color=INK)
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.tick_params(colors=SECONDARY, labelsize=8)
    axes[0][0].set_ylabel("Mean KL(SFT || policy) per answer position (log scale)", color=INK, fontsize=9)
    fig.legend(handles=legend()[:4] + [Line2D([], [], color=INK, linewidth=1.0, linestyle=(0, (4, 3)), label="KL target: mean of the rank-scaling ambient steps")],
               frameon=False, fontsize=8.5, loc="lower center", ncol=5, handlelength=1.6)
    fig.suptitle("Teacher-forced KL of every policy on the fixed prefixes (the Phase 5 prompts and the SFT model's answers). No oracle call.", fontsize=8, color=SECONDARY, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 0.93))
    path = folder / "policy_kl.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    out.append(path)

    # ---- 4: the guided step against the SFT model by starting fitness of the prompt
    bounds = setup["panel"]["strata_boundaries"]
    names = [f"below {bounds[0]:g}"] + [f"{a:g} to below {c:g}" for a, c in zip(bounds, bounds[1:])] + [f"{bounds[-1]:g} and above"]
    fig, axes = plt.subplots(1, len(temperatures), figsize=(6.6 * len(temperatures), 4.6), squeeze=False)
    for ax, temperature in zip(axes[0], temperatures):
        sft = next(row for row in summary["primary"]["sft"] if row["temperature"] == temperature)["by_stratum"]
        conditions = summary["primary"]["conditions"]
        width = 0.8 / max(len(conditions), 1)
        for j, c in enumerate(conditions):
            block = next(row for row in c["by_temperature"] if row["temperature"] == temperature)["by_stratum"]["mean_positive_improvement"]["guided_minus_sft"]
            colour, marker = style[c["arm"]]
            hollow = c["target"] != min(x["target"] for x in conditions if x["arm"] == c["arm"])
            for s, (cell, ref) in enumerate(zip(block, sft)):
                if cell["difference"] is None or not ref["value"]:
                    continue
                position, f = s + (j - (len(conditions) - 1) / 2) * width, 100.0 / ref["value"]
                ax.plot([position] * 2, [f * v for v in cell["interval_95"]], color=colour, linewidth=1.3, alpha=0.7, zorder=2)
                ax.plot([position], [f * cell["difference"]], color=colour, marker=marker, markersize=6.5, markerfacecolor="white" if hollow else colour, markeredgecolor=colour, markeredgewidth=1.1,
                        linewidth=0, zorder=3)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([f"{name}\n({s['prompts']} prompts)" for name, s in zip(names, sft)], fontsize=8)
        finish(ax, f"Guided step by starting fitness of the prompt: temperature {temperature:g}", "Change of the reward (% of the SFT model's in the stratum)")
    fig.legend(handles=[Line2D([], [], color=style[c["arm"]][0], marker=style[c["arm"]][1], markersize=7, markeredgecolor=style[c["arm"]][0],
                               markerfacecolor="white" if c["target"] != min(x["target"] for x in summary["primary"]["conditions"] if x["arm"] == c["arm"]) else style[c["arm"]][0],
                               linewidth=0, label=f"{ARM_TITLES[c['arm']]}, q {c['target']:g}") for c in summary["primary"]["conditions"]],
               frameon=False, fontsize=8.5, loc="lower center", ncol=max(len(summary["primary"]["conditions"]), 1), handlelength=1.4)
    fig.suptitle(wrapped(fig.get_figwidth()), fontsize=8, color=SECONDARY, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 0.9))
    path = folder / "by_starting_fitness.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    out.append(path)

    # ---- 5: the behaviour-matched comparison
    if summary.get("secondary"):
        reward_figure(summary["secondary"], "held_out_reward_behaviour_matched.png", "Behaviour-matched steps, mean positive improvement")
    return out
