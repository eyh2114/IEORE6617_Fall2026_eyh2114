"""The figures of ``scripts/product_svd_calibration.py summary --figures``: five PNG files from its summary.

Colour and marker follow the arm in every figure, in the fixed order of the
project's series palette (``archive_decoding.SERIES``: rank scaling blue,
additive ProductSVD orange, multiplicative ProductSVD aqua). A panel has one
y axis. A point is the mean over the perturbed models of an arm and a target;
its vertical bar is the range over those models. The dashed grey line is the
unperturbed SFT model under the same decoding seeds. Every number drawn is in
the summary's tables (``report.md``).
"""

from __future__ import annotations

from pathlib import Path

from product_svd_common import ARM_TITLES, ARMS

NOTE = "One checkpoint, one prompt panel, one set of directions and decoding seeds. No sequence is scored."


def figures(summary: dict, folder: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D

    from archive_decoding import AXIS, GRID, INK, SECONDARY, SERIES

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    arms = [a for a in ARMS if any(c["arm"] == a for c in summary["cells"])]
    style = {a: SERIES[ARMS.index(a)] for a in ARMS}
    targets = summary["setup"]["targets"]
    cell = {(c["arm"], c["target"]): c for c in summary["cells"]}
    ref = summary["reference"]
    note = NOTE + (" A functional check: not interpreted." if summary["smoke"] else "")
    out: list[Path] = []
    dodge = {a: (i - (len(arms) - 1) / 2) * 0.16 for i, a in enumerate(arms)}

    def finish(ax, title, xlabel, ylabel):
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

    def target_axis(ax):
        ax.set_xticks(range(len(targets)))
        ax.set_xticklabels([f"{q:g}" for q in targets])
        ax.set_xlim(-0.5, len(targets) - 0.5)

    def handles(reference: bool = False):
        items = [Line2D([], [], color=style[a][0], marker=style[a][1], markersize=6, markeredgecolor="white", markeredgewidth=0.8, linewidth=2, label=ARM_TITLES[a]) for a in arms]
        if reference:
            items.append(Line2D([], [], color=SECONDARY, linewidth=1.2, linestyle=(0, (4, 3)), label="Unperturbed SFT model"))
        return items

    def save(fig, name, legend, top=0.93):
        fig.legend(handles=legend, frameon=False, fontsize=8.5, loc="lower center", ncol=len(legend), handlelength=3.0)
        fig.suptitle(note, fontsize=8.5, color=SECONDARY, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0.07, 1, top))
        path = folder / name
        fig.savefig(path, dpi=160)
        plt.close(fig)
        out.append(path)

    def series(ax, value, scale=1.0, log=False):
        """One line per arm against the target: ``value(cell)`` gives (mean, low, high) or None."""
        for a in arms:
            points = [(j + dodge[a], value(cell[(a, q)])) for j, q in enumerate(targets) if (a, q) in cell]
            points = [(x, v) for x, v in points if v is not None and (not log or v[0] > 0)]
            if not points:
                continue
            colour, marker = style[a]
            xs = [x for x, _ in points]
            ax.plot(xs, [scale * v[0] for _, v in points], color=colour, marker=marker, markersize=6, markeredgecolor="white", markeredgewidth=0.8, linewidth=2, zorder=3)
            for x, v in points:
                if v[1] is not None and (not log or v[1] > 0):
                    ax.plot([x, x], [scale * v[1], scale * v[2]], color=colour, linewidth=1.2, alpha=0.6, zorder=2)

    def spread_of(key):
        return lambda c: (c["behaviour"][key]["mean"], c["behaviour"][key]["min"], c["behaviour"][key]["max"]) if c["behaviour"].get(key) else None

    def reference_line(ax, value, scale=1.0):
        if value is not None:
            ax.axhline(scale * value, color=SECONDARY, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)

    xlabel = "Target relative change q of the effective update"

    # ---- 1: behaviour against the target
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.2))
    panels = [
        ("parse_rate", "Parse rate", "% of responses", 100.0, ref["parse_rate"]["mean"]),
        ("agreement_with_sft", "Same response as the SFT model (same decoding seed)", "% of responses", 100.0, None),
        (None, "The two signs of a pair give the same response", "% of responses", 100.0, None),
        ("copy_rate", "Copies of the prompt", "% of responses", 100.0, ref["copy_rate"]["mean"]),
        ("mean_hamming_to_prompt", "Hamming distance to the prompt (parsed outputs)", "positions of 32", 1.0, ref["mean_hamming_to_prompt"]["mean"]),
        ("unique_per_prompt", f"Distinct parsed outputs per prompt (of {summary['setup']['responses']})", "outputs", 1.0, ref["unique_per_prompt"]["mean"]),
    ]
    for ax, (key, title, ylabel, scale, line) in zip(axes.flat, panels):
        if key is None:
            series(ax, lambda c: (c["plus_minus_agreement"]["mean"], c["plus_minus_agreement"]["min"], c["plus_minus_agreement"]["max"]), scale)
        else:
            series(ax, spread_of(key), scale)
        if key == "agreement_with_sft" and ref["agreement_with_sft_under_another_decoding_seed"]:
            reference_line(ax, ref["agreement_with_sft_under_another_decoding_seed"]["mean"], scale)
            ax.annotate("SFT model under another decoding seed", (len(targets) - 0.52, scale * ref["agreement_with_sft_under_another_decoding_seed"]["mean"]), fontsize=7.5, color=SECONDARY,
                        ha="right", va="bottom")
        reference_line(ax, line, scale)
        target_axis(ax)
        finish(ax, title, xlabel, ylabel)
    save(fig, "behaviour_by_scale.png", handles(reference=True))

    # ---- 2: the teacher-forced logit diagnostic
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.3), sharey=True)
    for ax, (key, title) in zip(axes, [("q50", "Median over prompts"), ("mean", "Mean over prompts"), ("q95", "95% quantile over prompts")]):
        series(ax, lambda c, key=key: (c["kl"]["pooled_over_prompts_and_models"][key], c["kl"]["over_models"][key]["min"], c["kl"]["over_models"][key]["max"]), log=True)
        ax.set_yscale("log")
        target_axis(ax)
        finish(ax, title, xlabel, "KL(SFT || perturbed), nats per position" if ax is axes[0] else "")
    save(fig, "logit_kl_by_scale.png", handles())

    # ---- 3: the realized size of every perturbed model
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    for a in arms:
        colour, marker = style[a]
        for j, q in enumerate(targets):
            if (a, q) not in cell:
                continue
            values = cell[(a, q)]["realized_q"]["values"]
            offsets = np.linspace(-0.055, 0.055, len(values)) if len(values) > 1 else [0.0]
            ax.scatter([j + dodge[a] + o for o in offsets], [v / q for v in values], s=40, color=colour, marker=marker, edgecolor="white", linewidth=0.6, zorder=3)
    ax.axhline(1.0, color=SECONDARY, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
    target_axis(ax)
    finish(ax, "Realized relative change of the effective update over its target, one point per perturbed model", xlabel, "Realized q / target q (float32 tensors)")
    save(fig, "realized_q.png", handles() + [Line2D([], [], color=SECONDARY, linewidth=1.2, linestyle=(0, (4, 3)), label="Target")], top=0.92)

    # ---- 4: behavioural change against the realized size, model by model
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for a in arms:
        colour, marker = style[a]
        models = [m for q in targets if (a, q) in cell for m in cell[(a, q)]["by_model"]]
        axes[0].scatter([m["realized_q"] for m in models], [max(m["kl_mean"], 1e-12) for m in models], s=40, color=colour, marker=marker, edgecolor="white", linewidth=0.6, zorder=3)
        axes[1].scatter([m["realized_q"] for m in models], [100 * m["agreement_with_sft"] for m in models], s=40, color=colour, marker=marker, edgecolor="white", linewidth=0.6, zorder=3)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[1].set_xscale("log")
    for ax in axes:
        ax.set_xticks(targets)
        ax.set_xticklabels([f"{q:g}" for q in targets])
        ax.minorticks_off()
    finish(axes[0], "Logit change against the realized weight change", "Realized q (log scale)", "Mean KL(SFT || perturbed) over prompts, nats per position")
    finish(axes[1], "Agreement with the SFT model against the realized weight change", "Realized q (log scale)", "% of responses that are the SFT model's")
    save(fig, "behaviour_against_realized_q.png", handles())

    # ---- 5: where the perturbation lies on the singular directions
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1.0, 1.15]})
    ax = axes[0]
    q_mid = targets[len(targets) // 2]
    bands = list(summary["cells"][0]["spectral"]["energy_by_band"])
    shades = ["#1b4f8f", "#4f8fd6", "#a9c8ee"][: len(bands)] if len(bands) <= 3 else [plt.cm.Blues(0.9 - 0.6 * i / (len(bands) - 1)) for i in range(len(bands))]
    rows = [a for a in arms if (a, q_mid) in cell]
    for row, a in enumerate(rows):
        s = cell[(a, q_mid)]["spectral"]
        left = 0.0
        parts = [(f"Components {b}", s["energy_by_band"][b], shade) for b, shade in zip(bands, shades)] + [("Outside the singular span", s["energy_outside_the_singular_span"], "#bdbdbd")]
        for label, share, shade in parts:
            if share <= 0:
                continue
            ax.barh(row, 100 * share, left=100 * left, height=0.52, color=shade, edgecolor="white", linewidth=2)
            if share >= 0.06:
                ax.text(100 * (left + share / 2), row, f"{100 * share:.0f}%", ha="center", va="center", fontsize=8, color="white" if shade in shades[:2] else INK)
            left += share
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([ARM_TITLES[a] for a in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    finish(ax, "Where the squared weight change lies (the same at every q)", "% of the squared effective weight change", "")
    ax.grid(False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=shade) for shade in shades] + [plt.Rectangle((0, 0), 1, 1, color="#bdbdbd")],
              labels=[f"Components {b}" for b in bands] + ["Outside the singular span"], frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, handlelength=1.2)
    ax = axes[1]
    for a in arms:
        if a == "rank_scaling":
            continue
        colour, marker = style[a]
        if (a, q_mid) not in cell:
            continue
        by_rank = cell[(a, q_mid)]["spectral"]["relative_change_by_singular_rank"]
        ax.plot(range(1, len(by_rank) + 1), by_rank, color=colour, marker=marker, markersize=6, markeredgecolor="white", markeredgewidth=0.8, linewidth=2, label=ARM_TITLES[a])
    ax.axhline(1.0, color=SECONDARY, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
    ax.annotate("a change as large as the singular value", (1, 1.0), fontsize=7.5, color=SECONDARY, va="bottom")
    ax.set_yscale("log")
    ax.set_xlim(0.5, 16.5)
    ax.set_xticks([1, 4, 8, 12, 16])
    finish(ax, f"Mean |change| of a singular value relative to it (q = {q_mid:g})", "Singular component of a layer (1 = largest)", "|w z| / s")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right", handlelength=3.0)
    fig.suptitle(note, fontsize=8.5, color=SECONDARY, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    path = folder / "spectral_energy.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    out.append(path)
    return out
