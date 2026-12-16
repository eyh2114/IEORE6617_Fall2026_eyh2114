"""The report of ``scripts/product_svd_single_update.py summary``: ``report.md`` from its summary. No model, no oracle.

Changes of a reward (mean positive improvement, best of k, improvement given
feasibility) are given relative to the unchanged SFT model's value on the same
prompts and decoding seeds, in percent; the SFT value is the fixed denominator,
so an interval is that of the difference alone. Changes of a rate are in
percentage points. Every interval is a 95% interval from resampling the
prompts, each with all its decoding replicates and responses.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from product_svd_common import ARM_TITLES

RELATIVE = ("mean_positive_improvement", "best_of_k_improvement", "improvement_given_feasible")
RATES = ("success_at_k", "feasibility_rate", "parse_rate", "copy_rate", "improving_rate")
TITLES = {"mean_positive_improvement": "Mean positive improvement", "best_of_k_improvement": "Best-of-{k} positive improvement", "success_at_k": "Success@{k}",
          "feasibility_rate": "Feasibility rate", "improvement_given_feasible": "Positive improvement given feasibility"}
KIND_TITLES = {"guided": "reward-guided", "reversed": "reversed", "ambient": "ambient random", "permuted": "permuted-reward"}


def scale_of(metric: str, sft: "float | None") -> tuple[float, str]:
    if metric in RELATIVE:
        return (100.0 / sft, "%") if sft else (float("nan"), "%")
    if metric in RATES:
        return 100.0, " pt"
    return 1.0, ""


def change(comparison: "dict | None", metric: str, sft: "float | None", interval: bool = True) -> str:
    """A paired difference in the unit of its metric, with its interval."""
    if comparison is None or comparison["difference"] is None:
        return "n/a"
    factor, unit = scale_of(metric, sft)
    digits = ".2f" if unit else ".3f"
    text = f"{factor * comparison['difference']:+{digits}}{unit}"
    if interval and comparison["interval_95"] is not None:
        low, high = (factor * v for v in comparison["interval_95"])
        text += f" ({low:+{digits}} to {high:+{digits}})"
    return text


def level(metric: str, value: "float | None") -> str:
    if value is None:
        return "n/a"
    if metric in RATES:
        return f"{100 * value:.2f}%"
    return f"{value:.6f}" if metric in RELATIVE else f"{value:.3f}"


def controls(block: "dict | None", metric: str, sft: "float | None") -> tuple[str, str, str]:
    """A set of controls: their mean change and range, the guided step minus their mean, and how many of them lie below the guided step."""
    if not block or not block["controls"]:
        return "n/a", "n/a", "n/a"
    factor, unit = scale_of(metric, sft)
    digits = ".2f" if unit else ".3f"
    low, high = block["range_of_control_changes"] or (None, None)
    spread = "n/a" if low is None else f"{change(block['mean_control_change'], metric, sft, interval=False)} [{factor * low:+{digits}} to {factor * high:+{digits}}]"
    return spread, change(block["guided_minus_mean_control"], metric, sft), f"{block['controls_below_the_guided']} of {block['controls']}"


def title(condition: dict) -> str:
    return f"{ARM_TITLES[condition['arm']]}, q {condition['target']:g}"


def temperatures_in_order(summary: dict) -> list[float]:
    first = summary["setup"]["primary_temperature"]
    return [first] + [t for t in summary["setup"]["temperatures"] if t != first]


def row_at(rows: Sequence[dict], temperature: float) -> dict:
    return next(row for row in rows if row["temperature"] == temperature)


def comparison_tables(part: dict, summary: dict, lines: list[str], metrics: Sequence[str]) -> None:
    k = summary["setup"]["responses"]
    for temperature in temperatures_in_order(summary):
        primary = " (the primary practical comparison)" if temperature == summary["setup"]["primary_temperature"] else ""
        lines += ["", f"### Temperature {temperature:g}{primary}"]
        for metric in metrics:
            lines += ["", f"{TITLES[metric].format(k=k)}:", "",
                      "| Condition | SFT | Guided - SFT | Reversed - SFT | Guided - reversed | Ambient - SFT: mean [range] | Guided - ambient mean | Ambient below guided | "
                      "Permuted - SFT: mean [range] | Guided - permuted mean | Permuted below guided |", "|---|---|---|---|---|---|---|---|---|---|---|"]
            for c in part["conditions"]:
                v = row_at(c["by_temperature"], temperature)["comparisons"][metric]
                sft = v["sft_value"]
                a, p = controls(v["ambient"], metric, sft), controls(v["permuted"], metric, sft)
                lines.append(f"| {title(c)} | {level(metric, sft)} | {change(v['guided_minus_sft'], metric, sft)} | {change(v['reversed_minus_sft'], metric, sft)} | "
                             f"{change(v['guided_minus_reversed'], metric, sft)} | {a[0]} | {a[1]} | {a[2]} | {p[0]} | {p[1]} | {p[2]} |")
        lines += ["", "Held-out prompts whose mean positive improvement is larger, smaller or the same under the guided step:", "",
                  "| Condition | Against SFT: larger / smaller / same | Against the reversed step: larger / smaller / same |", "|---|---|---|"]
        for c in part["conditions"]:
            row = row_at(c["by_temperature"], temperature)
            counts = lambda x: "n/a" if x is None else f"{x['increase']} / {x['decrease']} / {x['unchanged']}"  # noqa: E731
            lines.append(f"| {title(c)} | {counts(row['prompts_against_sft'])} | {counts(row['prompts_against_reversed'])} |")


def policy_tables(part: dict, summary: dict, lines: list[str]) -> None:
    k = summary["setup"]["responses"]
    for temperature in temperatures_in_order(summary):
        sft = row_at(part["sft"], temperature)
        m = sft["metrics"]
        lines += ["", f"### Temperature {temperature:g}", "",
                  f"Unchanged SFT model: mean positive improvement {m['mean_positive_improvement']:.6f}, best-of-{k} {m['best_of_k_improvement']:.6f}, Success@{k} {100 * m['success_at_k']:.2f}%, "
                  f"feasibility {100 * m['feasibility_rate']:.2f}%, parse rate {100 * m['parse_rate']:.2f}%, copy rate {100 * m['copy_rate']:.2f}%, edit distance of parsed outputs "
                  f"{m['edit_distance_of_parsed']:.3f}, improvement given feasibility {m['improvement_given_feasible']:.6f}, {sft['distinct_improving_sequences']} distinct improving sequences "
                  f"({sft['distinct_novel_improving_sequences']} outside the GA archive).", "",
                  f"| Policy | Mean positive improvement | Best-of-{k} | Success@{k} | Feasibility | Parse rate | Copy rate | Edit distance | Improvement given feasibility | "
                  "Distinct improving (novel) | per 1,000 attempts | Prompts larger / smaller / same | Responses identical to the SFT model's |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for p in part["policies"]:
            if p["kind"] == "sft":
                continue
            row = row_at(p["by_temperature"], temperature)
            d = row["change_from_sft"]
            cell = lambda metric: change(d[metric], metric, m[metric])  # noqa: E731
            short = lambda metric: change(d[metric], metric, m[metric], interval=False)  # noqa: E731
            counts = row["prompts_against_sft"]
            lines.append(f"| {p['id']} | {cell('mean_positive_improvement')} | {cell('best_of_k_improvement')} | {cell('success_at_k')} | {short('feasibility_rate')} | {short('parse_rate')} | "
                         f"{short('copy_rate')} | {short('edit_distance_of_parsed')} | {short('improvement_given_feasible')} | {row['distinct_improving_sequences']} "
                         f"({row['distinct_novel_improving_sequences']}) | {row['distinct_improving_per_1000_attempts']:.1f} | {counts['increase']} / {counts['decrease']} / {counts['unchanged']} | "
                         f"{100 * row['responses_identical_to_sft']:.1f}% |")


def strata_tables(part: dict, summary: dict, lines: list[str]) -> None:
    setup = summary["setup"]
    bounds = setup["panel"]["strata_boundaries"]
    names = [f"below {bounds[0]:g}"] + [f"{a:g} to below {b:g}" for a, b in zip(bounds, bounds[1:])] + [f"{bounds[-1]:g} and above"]
    for temperature in temperatures_in_order(summary):
        sft = row_at(part["sft"], temperature)["by_stratum"]
        lines += ["", f"### Temperature {temperature:g}", "", "Mean positive improvement of the unchanged SFT model by stratum: "
                  + "; ".join(f"{name} ({s['prompts']} prompts): {level('mean_positive_improvement', s['value'])}" for name, s in zip(names, sft)) + ".", "",
                  "| Condition | Comparison | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
        for c in part["conditions"]:
            block = row_at(c["by_temperature"], temperature)["by_stratum"]["mean_positive_improvement"]
            for key, label in (("guided_minus_sft", "Guided - SFT"), ("guided_minus_reversed", "Guided - reversed"), ("guided_minus_mean_ambient", "Guided - ambient mean"),
                               ("guided_minus_mean_permuted", "Guided - permuted mean")):
                if block[key] is None:
                    continue
                cells = [change(s, "mean_positive_improvement", ref["value"]) if s["prompts"] else "n/a" for s, ref in zip(block[key], sft)]
                lines.append(f"| {title(c)} | {label} | " + " | ".join(cells) + " |")


def spread(values: Sequence[float], spec: str = ".3e") -> str:
    if not values:
        return "n/a"
    return format(values[0], spec) if len(values) == 1 else f"{format(float(np.median(values)), spec)} [{format(min(values), spec)} to {format(max(values), spec)}]"


def behaviour_table(part: dict, lines: list[str], matched: bool) -> None:
    head = "| Space | Kind | Policies | Coordinate RMS | Effective displacement (analytic) | Realized: largest deviation | KL: median [range] |"
    lines += ["", head + (" Scale: median [range] | Target not reached |" if matched else ""), "|---|---|---|---|---|---|---|" + ("---|---|" if matched else "")]
    groups: dict[tuple, list[dict]] = {}
    for p in part["policies"]:
        if p["kind"] != "sft":
            groups.setdefault((p["arm"], p["kind"]), []).append(p["behaviour"])
    for (arm, kind), rows in groups.items():
        deviation = max(abs(r["realized_displacement"] / r["analytic_displacement"] - 1.0) for r in rows)
        line = (f"| {ARM_TITLES[arm]} | {KIND_TITLES[kind]} | {len(rows)} | {spread([r['coordinate_rms'] for r in rows], '.4f')} | {spread([r['analytic_displacement'] for r in rows], '.4f')} | "
                f"{deviation:.1e} | {spread([r['kl_mean'] for r in rows])} |")
        if matched:
            line += f" {spread([r['scale'] for r in rows], '.3f')} | {sum(not r['reached'] for r in rows)} |"
        lines.append(line)


def report(summary: dict) -> str:
    setup, acc, b = summary["setup"], summary["accounting"], summary["behaviour"]
    k, delta = setup["responses"], setup["update"]["effective_displacement"]
    panel = setup["panel"]
    lines = [f"# Single-update learning validation: {summary['name']}", ""]
    if summary["smoke"] or summary["kind"] != "diagnostic":
        lines += ["A functional check: its numbers are not interpreted.", ""]
    if summary["partial"]:
        lines += [f"PARTIAL: {len(summary['missing_units'])} units are missing; the tables hold the policies that were evaluated.", ""]
    lines += [f"One step from the SFT adapter ({setup['checkpoint']}) along the gradient estimate of each carried-forward condition of `{setup['source']['folder']}`, its reverse and "
              f"reward-independent controls, every step with the relative effective-weight displacement {delta:g}; evaluated on {panel['prompts']} "
              f"{'held-out' if panel['source'] == 'held_out' else 'already used (functional test)'} GA-archive prompts at temperatures {', '.join(f'{t:g}' for t in setup['temperatures'])}, "
              f"{k} responses per prompt, {setup['replicates']} decoding replicates, the decoding seeds shared by every policy. One checkpoint, one evaluation panel, one gradient estimate "
              "per condition (one direction panel, one training panel, one set of training decoding seeds).", "",
              "Changes of a reward are relative to the unchanged SFT model on the same prompts and seeds (percent of its value); changes of a rate are percentage points. Intervals are 95% "
              "intervals from resampling the prompts, each with all its replicates and responses: the evaluation uncertainty of fixed policies, not the uncertainty over independently "
              "estimated gradients.", ""]

    lines += ["## 1. Accounting and integrity", "",
              "| Ledger | Policies | Generation attempts | Valid parses | Feasible | Oracle submissions | New evaluations | Cache hits | Hard cap | Generation seconds |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, row in acc["by_ledger"].items():
        lines.append(f"| {name} | {row['policies']} | {row['generation_attempts']:,} | {row['valid_parses']:,} | {row['feasible_sequences']:,} | {row['oracle_calls_total']:,} | "
                     f"{row['oracle_calls_unique']:,} | {row['cache_hits']:,} | {row['budget']:,} | {row['generation_seconds']:.0f} |")
    lines += ["", f"Scheduled: {acc['scheduled']['primary']:,} attempts in the primary comparison ({acc['scheduled']['policies']} policies x {acc['scheduled']['per_policy']:,}), "
                  f"at most {acc['scheduled']['secondary_at_most']:,} in a secondary comparison. In all {acc['generation_attempts']:,} generation attempts and {acc['oracle_calls_unique']:,} new oracle "
                  f"evaluations in {acc['sessions']} session(s) on {acc['device']}; wall time {acc['wall_seconds']:.0f} s"
                  + (f", peak GPU memory {acc['peak_gpu_memory_mib']:,.0f} MiB" if acc["peak_gpu_memory_mib"] else "") + ". The KL part generates nothing and calls no oracle.",
              f"Integrity: {', '.join(f'{key} {value}' for key, value in acc['integrity'].items())}; ledgers agree with the stored units: {acc['ledgers_agree_with_the_units']}.", ""]

    checks = setup["checks"]
    lines += ["## 2. Gradients and policies", "",
              "| Condition | Sigma of the estimate | Directions x blocks x replicates | Gradient norm (coordinates) | Largest difference of the reconstructed differences from the calibration's summary |",
              "|---|---|---|---|---|"]
    for name, g in setup["gradients"].items():
        gap = g["checks"].get("largest_difference_from_the_summary")
        lines.append(f"| {ARM_TITLES[g['arm']]}, q {g['target']:g} | {g['sigma']:.6f} | {g['directions']} x {g['blocks']} x {g['replicates']} | {g['gradient_norm']:.6e} | "
                     f"{'n/a' if gap is None else f'{gap:.1e}'} |")
    lines += ["", f"Policies: {checks['policies']['policies']} ({', '.join(f'{n} {kind}' for kind, n in checks['policies']['by_kind'].items())}); largest relative deviation of an analytic "
                  f"displacement from {delta:g}: {checks['policies']['largest_relative_deviation_from_the_displacement']:.1e}. Frozen gradients checked against the calibration's summary: "
                  f"{checks['gradients']['against_the_summary']}; against its stored units: {checks['gradients']['against_the_units']}.", ""]
    for pair in setup["gradient_agreement_within_a_space"]:
        lines.append(f"- Effective-weight cosine of the two gradient estimates of one space ({pair['conditions'][0]}, {pair['conditions'][1]}): {pair['effective_weight_cosine']:.3f}.")
    lines += ["", "Applied sizes and teacher-forced KL(SFT || policy) at the primary displacement, by space and kind (coordinate sizes are not compared between rank scaling and the ProductSVD spaces):"]
    behaviour_table(summary["primary"], lines, matched=False)
    lines += ["", f"KL on {b['prefixes']} fixed prefixes ({b['positions']:,} answer positions). Typical KL of a space's steps (median over its policies): "
                  + "; ".join(f"{ARM_TITLES[arm]} {value:.3e}" for arm, value in b["typical_kl_by_space"].items()) + ". Ratios: "
                  + "; ".join(f"{pair} {value:.2f}" for pair, value in b["ratios"].items()) + f" (allowed: {b['ratio_allowed']:g}).",
              (f"A secondary behaviour-matched comparison was prepared for {', '.join(ARM_TITLES[a] for a in b['spaces_in_a_pair_beyond_the_ratio'])}: every policy rescaled along its fixed "
               f"direction to the KL {b['target']['kl']:.3e} (the mean KL of the rank-scaling ambient steps), within a scale of {b['max_scale']:g} and a tolerance of {100 * b['tolerance']:g}%; "
               f"not reached: {len(b['not_reached'])} ({', '.join(b['not_reached']) or 'none'}); at the cap: {', '.join(b['capped']) or 'none'}. The rescaling was written before any held-out reward existed."
               if b["secondary_comparison"] else "No two spaces differ by more than the allowed ratio: no secondary comparison was made."), ""]

    lines += ["## 3. The evaluation panel", "",
              f"{panel['prompts']} prompts; by starting-fitness stratum (boundaries {', '.join(f'{x:g}' for x in panel['strata_boundaries'])}): {setup['panel_by_stratum']}; "
              f"by fitness: {panel['fitness_distribution']}. Reserved and unused: {setup['reserved']['prompts']} prompts (by stratum {setup['reserved']['by_stratum']}).", ""]
    if "eligible" in panel["pool"]:
        pool = panel["pool"]
        lines += [f"Pool: {pool['feasible_ga_sequences']} feasible GA sequences, {pool['held_back_or_used']} held back by other packages or used by the calibration, {pool['eligible']} eligible "
                  f"(by stratum {pool['eligible_by_stratum']}); allocated in proportion: {pool['chosen_by_stratum']}.", ""]
    lines += ["| Compared with | Sequences | Panel prompts in it |", "|---|---|---|"]
    lines += [f"| {o['with']} | {o['sequences']:,} | {o['panel_prompts_in_it']} |" for o in panel["overlap"]]

    lines += ["", "## 4. Weight-matched comparison", "",
              f"Every step has the relative effective-weight displacement {delta:g}. `Guided - ambient mean` and `Guided - permuted mean` compare the guided step with the average of its "
              "controls on the same prompts; `below guided` counts the controls whose change is smaller than the guided step's."]
    comparison_tables(summary["primary"], summary, lines, ("mean_positive_improvement", "best_of_k_improvement", "success_at_k", "feasibility_rate", "improvement_given_feasible"))

    lines += ["", "## 5. Every policy against the unchanged SFT model", "", "Changes from the SFT model on the same prompts and decoding seeds. The last column is the share of a policy's responses that are the SFT model's response to the same prompt under "
              "the same decoding seed: a comparison rests on the responses that differ."]
    policy_tables(summary["primary"], summary, lines)

    lines += ["", "## 6. By starting fitness of the prompt", "", "Mean positive improvement, relative to the SFT model's value in the stratum."]
    strata_tables(summary["primary"], summary, lines)

    lines += ["", "## 7. Perturbation size of the gradient estimate", "", "The guided step of the larger perturbation size minus that of the smaller one, in the same space and at the same applied displacement:", "",
              "| Space | Temperature | Mean positive improvement | Best-of-k | Success@k |", "|---|---|---|---|---|"]
    for s in summary["primary"]["perturbation_scales"]:
        for row in s["by_temperature"]:
            sft = row_at(summary["primary"]["sft"], row["temperature"])["metrics"]
            d = row["larger_minus_smaller"]
            lines.append(f"| {ARM_TITLES[s['arm']]} ({s['larger']} minus {s['smaller']}) | {row['temperature']:g} | {change(d['mean_positive_improvement'], 'mean_positive_improvement', sft['mean_positive_improvement'])} | "
                         f"{change(d['best_of_k_improvement'], 'best_of_k_improvement', sft['best_of_k_improvement'])} | {change(d['success_at_k'], 'success_at_k', sft['success_at_k'])} |")

    lines += ["", "## 8. Behaviour-matched comparison (secondary)", ""]
    if summary.get("secondary"):
        lines += [f"Every policy rescaled along its fixed direction to the common KL target {b['target']['kl']:.3e}; the reversed step is rescaled on its own and is no longer the exact negative of "
                  "the guided step. The unchanged SFT model is the one of the primary comparison (the same decoding seeds). Policies that did not reach the target are in the tables at the scale "
                  "they ended with and are listed in section 2."]
        behaviour_table(summary["secondary"], lines, matched=True)
        comparison_tables(summary["secondary"], summary, lines, ("mean_positive_improvement", "best_of_k_improvement", "success_at_k"))
        lines += ["", "### Every rescaled policy against the unchanged SFT model"]
        policy_tables(summary["secondary"], summary, lines)
    else:
        lines += ["Not made." if not b["secondary_comparison"] else "Prepared and not evaluated yet."]

    conditions, temperatures = len(setup["conditions"]), len(setup["temperatures"])
    lines += ["", "## 9. Multiple comparisons", "",
              f"A screening: {conditions} conditions x {temperatures} temperatures give {conditions * temperatures} comparisons of a guided step with the SFT model on the primary reward alone, each "
              "also read against a reversed step and two sets of controls and on further metrics" + (", and again in the behaviour-matched comparison" if summary.get("secondary") else "")
              + ". The intervals are per comparison and are not adjusted: among that many 95% intervals some exclude zero by chance. The temperatures are reported separately and are not pooled.", ""]
    return "\n".join(lines)
