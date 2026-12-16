"""The figures of ``scripts/product_svd_reward_signal.py summary --figures``: five PNG files from its summary.

Colour and marker follow the arm in every figure (the project's series
palette, as in the behavioural calibration: rank scaling blue, additive
ProductSVD orange, multiplicative ProductSVD aqua); the target ``q`` is the
position on the x axis. A panel has one y axis. A vertical bar is a 95%
interval from resampling the directions, a grey bar the central 95% range of a
permutation null. Every number drawn is in the summary's tables (``report.md``).
"""

from __future__ import annotations

from pathlib import Path

from product_svd_common import ARM_TITLES, ARMS

NOTE = "One checkpoint, one prompt panel, one direction panel, one set of decoding seeds; primary objective (mean positive improvement). Intervals resample the directions."
PRIMARY = "mean_positive_improvement"


def figures(summary: dict, folder: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    from archive_decoding import AXIS, GRID, INK, SECONDARY, SERIES

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    conditions = summary["conditions"]
    arms = [a for a in ARMS if any(c["arm"] == a for c in conditions)]
    targets = sorted({c["target"] for c in conditions})
    style = {a: SERIES[ARMS.index(a)] for a in ARMS}
    dodge = {a: (i - (len(arms) - 1) / 2) * 0.2 for i, a in enumerate(arms)}
    note = NOTE + (" A functional check: not interpreted." if summary["smoke"] or summary["kind"] != "diagnostic" else "")
    out: list[Path] = []

    def x_of(c):
        return targets.index(c["target"]) + dodge[c["arm"]]

    def finish(ax, title, xlabel, ylabel, targets_axis=True):
        ax.set_title(title, fontsize=10, loc="left", color=INK)
        ax.set_xlabel(xlabel, color=INK, fontsize=9)
        ax.set_ylabel(ylabel, color=INK, fontsize=9)
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.tick_params(colors=SECONDARY, labelsize=8)
        if targets_axis:
            ax.set_xticks(range(len(targets)))
            ax.set_xticklabels([f"q = {q:g}" for q in targets])
            ax.set_xlim(-0.5, len(targets) - 0.5)

    def handles(extra=()):
        return [Line2D([], [], color=style[a][0], marker=style[a][1], markersize=7, markeredgecolor="white", markeredgewidth=0.8, linewidth=0, label=ARM_TITLES[a]) for a in arms] + list(extra)

    def save(fig, name, legend, top=0.93):
        fig.legend(handles=legend, frameon=False, fontsize=8.5, loc="lower center", ncol=len(legend), handlelength=2.0)
        fig.suptitle(note, fontsize=8, color=SECONDARY, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0.07, 1, top))
        path = folder / name
        fig.savefig(path, dpi=160)
        plt.close(fig)
        out.append(path)

    def point(ax, c, value, interval=None, hollow=False, x=None, size=7):
        colour, marker = style[c["arm"]]
        x = x_of(c) if x is None else x
        if interval is not None:
            ax.plot([x, x], interval, color=colour, linewidth=1.4, alpha=0.7, zorder=2)
        ax.plot([x], [value], color=colour, marker=marker, markersize=size, markeredgecolor=colour if hollow else "white", markerfacecolor="white" if hollow else colour,
                markeredgewidth=1.2 if hollow else 0.8, linewidth=0, zorder=3)

    def zero(ax):
        ax.axhline(0.0, color=SECONDARY, linewidth=1.0, zorder=1)

    xlabel = "Target relative change q of the effective update"
    null_handle = Line2D([], [], color="#bdbdbd", linewidth=6, label="Range when the differences are permuted over the directions")

    # ---- 1: what repeats across the decoding replicates
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    for c in conditions:
        v = c["objectives"][PRIMARY]["across_replicates"]
        if v["correlation"] is not None:
            point(axes[0], c, v["correlation"]["value"], (v["correlation"]["low"], v["correlation"]["high"]))
        point(axes[1], c, v["signal_variance"], v["interval_95"]["signal_variance"])
        point(axes[2], c, v["noise_variance"], v["interval_95"]["noise_variance"])
    for ax in axes[:2]:
        zero(ax)
    finish(axes[0], "Reward differences D: correlation of the two replicates", xlabel, "Pearson correlation over directions")
    finish(axes[1], "Signal variance: mean of D0 x D1", xlabel, "Squared reward difference")
    finish(axes[2], "Noise variance: mean of (D0 - D1)^2 / 2", xlabel, "Squared reward difference")
    save(fig, "reward_signal.png", handles())

    # ---- 2: gradient estimates of the four (block, replicate) cells
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6), sharey=True)
    kinds = [("same_block_other_replicate", "Same prompt block, other decoding replicate"), ("other", "Other prompt block (no shared decoding seed)")]
    for ax, (kind, title) in zip(axes, kinds):
        for c in conditions:
            cells = c["objectives"][PRIMARY].get("cells")
            if not cells:
                continue
            same_block = "same_block_other_replicate"
            rows = [r for r in cells["pairs"] if (r["kind"] == same_block) == (kind == same_block) and r["gradient_cosine"] is not None]
            offsets = [(j - (len(rows) - 1) / 2) * 0.035 for j in range(len(rows))]
            nulls = [r["gradient_cosine_null"] for r in rows if r["gradient_cosine_null"]]
            if nulls:
                ax.plot([x_of(c)] * 2, [min(n["low"] for n in nulls), max(n["high"] for n in nulls)], color="#bdbdbd", linewidth=9, solid_capstyle="butt", zorder=1)
            for r, o in zip(rows, offsets):
                point(ax, c, r["gradient_cosine"], x=x_of(c) + o, size=6)
        zero(ax)
        finish(ax, title, xlabel, "Cosine of two gradient estimates on the shared directions" if ax is axes[0] else "")
    save(fig, "gradient_agreement.png", handles([null_handle]))

    # ---- 3: behavioural activity against reproducible reward signal
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))
    for c in conditions:
        o = c["objectives"][PRIMARY]
        kl = c["behaviour"]["kl_mean"]
        for ax, v in ((axes[0], o["across_replicates"]), (axes[1], o["across_blocks"])):
            point(ax, c, v["signal_variance"], v["interval_95"]["signal_variance"], x=kl)
            # Conditions of similar behaviour sit side by side: rank scaling is labelled to the left of its mark.
            left = c["arm"] == ARMS[0]
            ax.annotate(f"q {c['target']:g}", (kl, v["signal_variance"]), textcoords="offset points", xytext=(-6, 5) if left else (6, 5), ha="right" if left else "left", fontsize=7.5, color=SECONDARY)
    for ax, title in zip(axes, ("Signal variance across the decoding replicates", "Signal variance across the two prompt blocks")):
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 3.0)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        zero(ax)
        finish(ax, title, "Mean KL(SFT || perturbed) per answer position (log scale): the size of the behavioural change", "Squared reward difference that repeats", targets_axis=False)
    save(fig, "behaviour_and_signal.png", handles())

    # ---- 4: where the proposed update lies
    bands = [f"{a}-{b}" for a, b in summary["setup"]["bands"]]
    shades = ["#1b4f8f", "#4f8fd6", "#a9c8ee"][: len(bands)] if len(bands) <= 3 else [plt.cm.Blues(0.9 - 0.6 * i / (len(bands) - 1)) for i in range(len(bands))]
    rows = [c for c in conditions if c["proposed_update"]["defined"]]
    fig, ax = plt.subplots(figsize=(12.5, 0.62 * max(len(rows), 1) + 2.2))
    for row, c in enumerate(rows):
        m, null = c["proposed_update"]["measured"], c["proposed_update"]["permuted_differences"]
        left = 0.0
        parts = [(m[f"displacement {b}"], shade) for b, shade in zip(bands, shades)] + [(m["displacement outside the singular span"], "#bdbdbd")]
        for share, shade in parts:
            if share <= 0:
                continue
            ax.barh(row, 100 * share, left=100 * left, height=0.52, color=shade, edgecolor="white", linewidth=2)
            if share >= 0.06:
                ax.text(100 * (left + share / 2), row, f"{100 * share:.0f}%", ha="center", va="center", fontsize=8, color="white" if shade in shades[:2] else INK)
            left += share
        ax.text(102, row, f"strength {100 * m['strength']:.1f}% (permuted: {100 * null['strength']['low']:.1f} to {100 * null['strength']['high']:.1f}%)", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{ARM_TITLES[c['arm']]}, q {c['target']:g}" for c in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 150)
    ax.set_xticks([0, 25, 50, 75, 100])
    finish(ax, "Where the effective-weight displacement of the proposed update lies, by singular rank within a layer", "% of the squared effective-weight displacement", "", targets_axis=False)
    ax.grid(False)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=shade) for shade in shades] + [plt.Rectangle((0, 0), 1, 1, color="#bdbdbd")],
               labels=[f"Components {b}" for b in bands] + ["Outside the singular span"], frameon=False, fontsize=8.5, loc="lower center", ncol=len(bands) + 1, handlelength=1.2)
    fig.suptitle(note + "\nStrength: the share of the displacement along the per-layer adapter-strength directions (a layer's own update B A), beside its range under permuted differences.",
                 fontsize=8, color=SECONDARY, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 0.9))
    path = folder / "proposed_update.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    out.append(path)

    # ---- 5: yield
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    ref = summary["reference"]["yield"]
    for c in conditions:
        y = c["yield"]
        point(axes[0], c, 100 * y["improving_responses"] / y["generation_attempts"])
        point(axes[1], c, 100 * y["distinct_novel_improving_sequences"] / y["generation_attempts"])
        if y["per_unique_oracle_evaluation"]["improving_responses"] is not None:
            point(axes[2], c, y["per_unique_oracle_evaluation"]["improving_responses"])
    axes[0].axhline(100 * ref["improving_responses"] / ref["generation_attempts"], color=SECONDARY, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
    finish(axes[0], "Responses with a positive improvement", xlabel, "% of generation attempts")
    finish(axes[1], "Distinct novel improving sequences", xlabel, "per 100 generation attempts")
    finish(axes[2], "Improving responses per new oracle evaluation", xlabel, "responses per evaluation")
    for ax in axes:
        ax.set_ylim(bottom=0)
    save(fig, "yield.png", handles([Line2D([], [], color=SECONDARY, linewidth=1.2, linestyle=(0, (4, 3)), label="Unperturbed SFT model (left panel)")]))
    return out
