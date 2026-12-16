#!/usr/bin/env python
"""M4D-V3: iterative isotropic ES with pairwise common random numbers and improvement-potential training prompts, and two matched controls.

    python scripts/iterative_es_v3.py --config configs/es/m4d_v3_integration_a.json --check
    python scripts/iterative_es_v3.py --config CONFIG --out-dir results/es/<new folder> [--stop-after ROUND[:PHASE]]
    python scripts/iterative_es_v3.py --config CONFIG --out-dir results/es/<folder> --resume [--stop-after ROUND[:PHASE]]
    python scripts/iterative_es_v3.py --out-dir results/es/<folder> --report-only
    python scripts/iterative_es_v3.py --compare results/es/<run> results/es/<the same run, interrupted and resumed>

One arm per configuration and output folder (``arm``: ``es``, ``fixed_center`` or
``frozen``). The round loop is ``llome_es.es.iterative_v3`` (read its docstring):
the loop of M4D-V2 with a decoding seed per antithetic pair and decoding
replicate instead of one for the whole population, a gradient that is the mean
of the replicates' gradients, a training panel whose cohort quotas reserve
slots for prompts with a known fitter neighbour in the arm's own archive
(``llome_es.es.eligibility``, ``llome_es.es.panels.select_potential_panel``),
and an evaluation of the mean at the search temperature before the update as
well as after it. The reward, the model, the parameterization, the update
rule, the refinement and the acquisition are those of M4D-V2. The instruction
is docs/LLOME_ES_V3_INSTRUCTIONS.md, the state and the decisions are in
docs/ES_V3.md.

Everything else is the run script of M4D-V2 (``scripts/iterative_es_v2.py``,
read its docstring): what a run starts from (the selected SFT adapter and the
GA archive, nothing else), the approval a configuration needs, the oracle and
its ledger (experiment id ``m4d-v3-<output folder name>``), the manifest and
the audit of the files a run opens, deterministic numerics, resumption and the
comparison of two runs.

``--stop-after ROUND[:PHASE]`` stops a run on purpose after phase A, S, B, D,
T, G or H of a round, after half of the population's evaluations (``Bhalf``),
or after the round's commit (``I``); it exists to test resumption.

Outputs in the output folder: ``run.json``, ``iterative_es_v3.json`` (rounds,
accounting, checks) and ``report.md`` (these three are committed); not
committed: ``evals.jsonl``, ``ledger.jsonl``, ``archive.jsonl``,
``checkpoint/`` and ``rounds/round_NN/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import iterative_es_v2 as v2  # noqa: E402
from iterative_es_v2 import num, pct, x1000  # noqa: E402

from llome_es.es.eligibility import ELIGIBILITY_VERSION  # noqa: E402
from llome_es.es.iterative_v3 import LOOP_VERSION, POPULATION_SEED_DERIVATION, V3_SEED_STREAMS, IterativeESV3, V3Settings  # noqa: E402
from llome_es.es.panels import COHORTS, POTENTIAL_PANEL_VERSION  # noqa: E402
from llome_es.es.provenance import ProvenanceArchiveV3  # noqa: E402

RESULT = "iterative_es_v3.json"
PHASE_TITLES = {"A": "Mean before", "S": "Mean before at T of the search", "B": "Population", "D": "Mean after", "T": "Mean after at T of the search",
                "G": "Refinement (no oracle)", "H": "Acquisition", "round": "Round total"}
SCORED_PHASES = ("A", "S", "B", "D", "T", "H")
DECLARED = {"mean_before": "A", "mean_before_transfer": "S", "population": "B", "mean_after": "D", "mean_transfer": "T", "refinement": "G"}
PHASE_SHORT = {"A": "A", "S": "S", "B": "B", "D": "D", "T": "T", "H": "Acquisition"}
COLLECTION_COLUMNS = (("mean_before", "Mean before"), ("mean_before_transfer", "Mean before, search T"), ("population", "Population"), ("mean_after", "Mean after"),
                      ("mean_transfer", "Mean after, search T"), ("refinement", "Refinement (R)"), ("other", "Other (E)"), ("refinement_and_other", "R and E"),
                      ("latest", "Latest (S)"), ("first_discovered", "First discovered"), ("historical_only", "Historical only"), ("cumulative_archive", "Archive"))
EVALUATIONS = (("mean_before", "before, T of training"), ("mean_before_transfer", "before, T of the search"), ("population", "population"),
               ("mean_after", "after, T of training"), ("mean_transfer", "after, T of the search"))


# ---------------------------------------------------------------- verification before running


def verify_inputs(config: dict):
    """The checks of M4D-V2's script with this loop's settings and phases; adds what is new in the schedule."""
    checks, rows, settings = v2.verify_inputs(config, V3Settings, DECLARED)
    checks.update(decoding_replicates=settings.replicates if settings.arm != "frozen" else None,
                  population_decoding_seeds=settings.population_evaluations if settings.arm == "frozen" else settings.directions * settings.replicates,
                  panel_quotas={name: {"eligible": e, "unrestricted": u} for name, (e, u) in settings.potential_quotas().items()}, eligibility_radii=list(settings.radii))
    return checks, rows, settings


def oracle_config(config: dict, settings: V3Settings, lora: dict, adapter_hash: str) -> dict:
    """What the ledger's fingerprint covers: that of M4D-V2's script, with this loop's purpose, seed streams and versions."""
    out = v2.oracle_config(config, settings, lora, adapter_hash)
    out["purpose"] = "es_iterative_v3"
    out["algorithm"].update(loop_version=LOOP_VERSION, potential_panel_version=POTENTIAL_PANEL_VERSION, eligibility_version=ELIGIBILITY_VERSION)
    out["seeds"] = {"master": settings.master_seed, "derivation": out["seeds"]["derivation"], "streams": list(V3_SEED_STREAMS), "population_derivation": POPULATION_SEED_DERIVATION}
    return out


def session_checks(logged: list[dict], settings: V3Settings) -> dict:
    """From the evaluations a run logged: is the population decoded as the loop says (a seed per antithetic pair and replicate; independent seeds in the frozen arm)?"""
    population = [r for r in logged if r["phase"] == "B"]
    others = {r["decoding_seed"] for r in logged if r["phase"] != "B"}
    seeds = [r["decoding_seed"] for r in population]
    out = {"population_and_mean_decoding_seeds_are_disjoint": not others & set(seeds)}
    if settings.arm == "frozen":
        out["frozen_population_evaluations_have_distinct_decoding_seeds"] = len(set(seeds)) == len(seeds)
        out["frozen_population_seeds_are_the_scheduled_ones"] = all(r["decoding_seed"] == settings.seed("frozen_population", r["round"], r["index"]) for r in population)
        return out
    pairs: dict[tuple, list[dict]] = {}
    for r in population:
        pairs.setdefault((r["round"], r["direction"], r["replicate"]), []).append(r)
    complete = {k: v for k, v in pairs.items() if len(v) == 2}  # a run stopped inside the population can hold one sign of its last pair
    out["both_signs_of_a_pair_share_one_decoding_seed"] = all(v[0]["decoding_seed"] == v[1]["decoding_seed"] and {v[0]["sign"], v[1]["sign"]} == {1, -1} for v in complete.values())
    out["no_two_pairs_share_a_decoding_seed"] = len({v[0]["decoding_seed"] for v in pairs.values()}) == len(pairs) and all(len(v) <= 2 for v in pairs.values())
    out["population_seeds_are_the_scheduled_ones"] = all(r["decoding_seed"] == settings.population_seed(r["round"], r["direction"], r["replicate"]) for r in population)
    return out


def derived_checks(arm: str, settings: V3Settings, rounds: list[dict], accounting: "dict | None") -> dict:
    """Checks that follow from the files alone (no model): those of M4D-V2 and this loop's."""
    out = v2.derived_checks(arm, settings, rounds, accounting)
    out["round_one_panel_is_the_uniform_draw_of_m4d_v2"] = all(r["panel"]["policy"] == ("uniform_initial_archive" if r["round"] == 1 else "improvement_potential") for r in rounds)
    out["population_decoding_seeds_distinct_in_every_round"] = all(len(set(r["population"]["decoding_seeds"])) == len(r["population"]["decoding_seeds"]) for r in rounds)
    if arm != "frozen":
        deviations = [float(max(abs(a - sum(col) / len(col)) for a, col in zip(r["gradient"]["differences"], r["gradient"]["replicate_differences"]))) for r in rounds]
        out["differences_are_the_mean_of_the_replicate_differences"] = all(d <= 1e-12 for d in deviations)
    if arm != "es":
        out["mean_at_the_search_temperature_identical_before_and_after_in_every_round"] = all(r["transfer_after_identical_to_before"] for r in rounds)
        out["no_displacement_from_the_sft_adapter_in_any_round"] = all(r["displacement"]["rms_of_z"] == 0.0 and r["displacement"]["relative_effective_update_change"] == 0.0
                                                                      for r in rounds)
    return out


def build_result(state: dict, rounds: list[dict], tracked: "dict | None") -> dict:
    return v2.build_result(state, rounds, tracked, V3Settings, derived_checks)


# ---------------------------------------------------------------- report


def mean_section(result: dict) -> list[str]:
    """The mean on the round's panel, before and after the update at both temperatures."""
    rounds, s, arm = result["rounds"], result["settings"], result["arm"]
    lines = ["", "## The mean on the round's training panel (in-batch)", "",
             f"Improvement columns are x1000. Each pair of rows is one round: before and after the update under one decoding seed at T = {s['train_temperature']:g} (the training"
             f" objective), and under another at T = {s['transfer_temperature']:g} (the temperature the refinement samples at). {s['mean_candidates']} candidates per prompt.", "",
             "| Round | T | Mean positive improvement: before | after | change | Best-of-K: before | after | change | Prompts with an improvement %: before | after | Feasible %: before | after | Parse %: before | after | Copies %: before | after | Prompts better / worse |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rounds:
        for temperature, b, a, d in ((s["train_temperature"], r["mean_before"], r["mean_after"], r["change_after_minus_before"]),
                                     (s["transfer_temperature"], r["mean_before_transfer"], r["mean_transfer"], r["change_transfer_after_minus_before"])):
            lines.append(f"| {r['round']} | {temperature:g} | {x1000(b['mean_positive_improvement'])} | {x1000(a['mean_positive_improvement'])} | {1000 * d['mean_positive_improvement']:+.3f} | "
                         f"{x1000(b['best_of_k_improvement'])} | {x1000(a['best_of_k_improvement'])} | {1000 * d['best_of_k_improvement']:+.3f} | "
                         + " | ".join(f"{pct(x[k])}" for k in ("prompts_with_an_improvement", "feasible_rate", "parse_rate", "copy_rate") for x in (b, a))
                         + f" | {d['prompts_improved_mean_positive_improvement']} / {d['prompts_worsened_mean_positive_improvement']} |")
    if arm != "es":
        same = all(r["after_identical_to_before"] and r["transfer_after_identical_to_before"] for r in rounds)
        lines += ["", f"The mean never moves in this arm; the outputs after are identical to those before at both temperatures in every round: {same}."]
    return lines


def population_section(result: dict) -> list[str]:
    rounds, s, arm = result["rounds"], result["settings"], result["arm"]
    lines = ["", "## Population phase", ""]
    if arm == "frozen":
        lines += ["`J` is one evaluation's mean positive improvement (x1000); the evaluations differ in the decoding seed only, and no two share one.", "",
                  "| Round | Evaluations | Mean J | Std of J | Min | Max | Feasible % | Parse % | Validation loss |", "|---|---|---|---|---|---|---|---|---|"]
        for r in rounds:
            p = r["population"]
            val = r["diagnostic_after_update"]["val_loss"] if r.get("diagnostic_after_update") else None
            lines.append(f"| {r['round']} | {p['evaluations']} | {x1000(p['mean_reward'])} | {x1000(p['std_reward'])} | {x1000(p['min_reward'])} | {x1000(p['max_reward'])} | "
                         f"{pct(p['feasible_rate'])} | {pct(p['parse_rate'])} | {num(val, 5)} |")
    else:
        m = s["population_evaluations"] // (2 * s["replicates"])
        lines += [f"`J` is a perturbed model's mean positive improvement on the panel in one decoding replicate (x1000); `D[i, r] = J+[i, r] - J-[i, r]`; the differences of a direction"
                  f" are averaged over its {s['replicates']} replicates for the first columns. The strength cosine is the cosine with the all-ones vector (a uniform rescaling of the SFT"
                  " adapter).", "",
                  "| Round | Mean J | RMS of the averaged D | Directions with an averaged D != 0 | Feasible % | Parse % | Norm of g | Update | Strength cosine of g | of z | Share of the squared norm along all ones | along 1 + z | Validation loss |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rounds:
            p, g, u = r["population"], r["gradient"], r["update"]
            val = r["diagnostic_after_update"]["val_loss"] if r.get("diagnostic_after_update") else None
            what = "applied" if u["applied"] else ("recorded, not applied" if arm == "fixed_center" else f"none: {u['skip_reason']}")
            st = g["strength"]
            lines.append(f"| {r['round']} | {x1000(p['mean_reward'])} | {x1000(g['rms_difference'])} | {g['nonzero_differences']} of {m} | {pct(p['feasible_rate'])} | {pct(p['parse_rate'])} | "
                         f"{u['gradient_norm']:.4g} | {what} | {num(u['gradient_strength_cosine'], 3)} | {num(u['z_strength_cosine'], 3)} | "
                         f"{pct(st['all_ones']['fraction_of_squared_norm'])} | {pct(st['current_adapter_scaling']['fraction_of_squared_norm'])} | {num(val, 5)} |")
        lines += ["", f"A direction chosen at random would carry {pct(rounds[0]['gradient']['strength']['expected_fraction_for_a_random_direction'], 2)} % of the squared norm along one fixed"
                      " direction.", "",
                  "### The decoding replicates", "",
                  "`g_r` is the gradient of replicate `r` alone; `g` is their mean (the replicate gradients are averaged as they are). The cosine is n/a when a replicate's gradient is zero."
                  " A prompt is informative in a replicate when at least one direction's two signs give it different rewards there.", "",
                  "| Round | Norm of g_1 | g_2 | Norm of g | Norm of g / mean replicate norm | Cosine of g_1 and g_2 | Correlation of D[., 1] and D[., 2] | Directions with D != 0: replicate 1 | 2 | Informative prompts: replicate 1 | 2 | both | either | Top-5 share of the absolute differences: replicate 1 | 2 | Effective prompts: replicate 1 | 2 | Replicates with a zero gradient |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rounds:
            k = r["gradient"]["replicates"]
            a, b = k["by_replicate"][0], k["by_replicate"][1]
            pair = k["pairs"][0]
            lines.append(f"| {r['round']} | {a['gradient_norm']:.4g} | {b['gradient_norm']:.4g} | {k['averaged_gradient_norm']:.4g} | {num(k['averaged_norm_over_the_mean_replicate_norm'], 3)} | "
                         f"{num(pair['gradient_cosine'], 3)} | {num(pair['directional_reward_correlation'], 3)} | {a['directions_with_a_nonzero_difference']} | "
                         f"{b['directions_with_a_nonzero_difference']} | {a['prompts_with_a_nonzero_difference']} | {b['prompts_with_a_nonzero_difference']} | {pair['informative_prompts_in_both']} | "
                         f"{pair['informative_prompts_in_either']} | {num(a['top5_share_of_the_absolute_differences'], 3)} | {num(b['top5_share_of_the_absolute_differences'], 3)} | "
                         f"{num(a['effective_prompts'], 3)} | {num(b['effective_prompts'], 3)} | {k['zero_gradient_replicates']} |")
        if s["replicates"] > 2:
            lines += ["", f"The table shows the first two of {s['replicates']} replicates; all of them are in the result file."]
    if result.get("unperturbed_validation_loss") is not None:
        lines += ["", f"Validation loss of the SFT adapter (z = 0): {result['unperturbed_validation_loss']:.5f}."]
    return lines


def displacement_section(result: dict) -> list[str]:
    rounds = result["rounds"]
    lines = ["", "## Distance of the mean from the SFT adapter", "",
             "Three measures that are easily confused. The RMS of `z` is the size of the search coordinates. The relative change of the adapter's parameters is the norm of the change of"
             " its tensors over the norm of the SFT adapter's tensors: over `lora_A` and `lora_B` together it is small because rank scaling moves `lora_B` only and `lora_A` carries most"
             " of the norm; over `lora_B` alone it is the measure of what moved. The relative change of the effective update is the norm of the change of `B @ A` over the norm of the SFT"
             " adapter's `B @ A`, with `B @ A` formed explicitly for every layer.", "",
             "| Round | RMS of z | Norm of z | Relative parameter change: whole adapter | lora_B only | lora_A | Relative change of the effective update B @ A | the same without forming B @ A |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rounds:
        d = r["displacement"]
        lines.append(f"| {r['round']} | {d['rms_of_z']:.5f} | {d['norm_of_z']:.4f} | {d['relative_parameter_change_whole_adapter']:.5f} | {d['relative_parameter_change_lora_B']:.5f} | "
                     f"{d['relative_parameter_change_lora_A']:.5f} | {d['relative_effective_update_change']:.5f} | {d['relative_effective_update_change_without_forming_BA']:.5f} |")
    return lines


def panel_section(result: dict) -> list[str]:
    rounds, s, arm = result["rounds"], result["settings"], result["arm"]
    radii = s["radii"]
    first, last = f"r{radii[0]}", f"r{radii[-1]}"
    lines = ["", "## Training panel: cohorts and known improvement potential", "",
             "R: scored refinement candidates of the previous round; E: its other scored outputs, without those in R; H: the rest of the feasible archive. A prompt is improvement-eligible"
             f" at a radius when the arm's own archive, as it was when the round began, holds a strictly fitter feasible sequence within that Hamming distance (first {radii[0]}, then "
             f"{', '.join(str(r) for r in radii[1:])}). Round 1 is the uniform draw of M4D-V2 from the feasible GA archive: nothing is reserved, potential is recorded only. Eligibility says"
             " that a fitter neighbour is known, not that the model can write it.", "",
             f"| Round | Cohort members R / E / H | of them eligible at {radii[0]}: R / E / H | at {radii[-1]}: R / E / H | Drawn R / E / H | Slots: eligible / unrestricted / cross-cohort fallback | "
             f"Eligible slots filled at {radii[0]} | at a larger radius | without potential | Panel prompts with a fitter neighbour at {radii[0]} | at {radii[-1]} |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rounds:
        p = r["panel"]
        intended, drawn_as = p["intended"], p["drawn_as"]
        at_first = drawn_as.get(f"eligible_{first}", 0)
        lines.append(f"| {r['round']} | " + " / ".join(f"{p['eligible'][k]:,}" for k in COHORTS) + " | " + " / ".join(f"{p['improvement_eligible'][k][first]:,}" for k in COHORTS) + " | "
                     + " / ".join(f"{p['improvement_eligible'][k][last]:,}" for k in COHORTS) + " | " + " / ".join(str(p["realized"][k]) for k in COHORTS)
                     + f" | {intended.get('eligible', 0)} / {intended.get('unrestricted', 0)} / {intended.get('fallback', 0)} | {at_first} | {p['fallbacks']['to_a_larger_radius']} | "
                       f"{p['fallbacks']['eligible_slots_without_potential']} | {p['panel_eligible'][first]} | {p['panel_eligible'][last]} |")
    lines += ["", "Mean positive improvement x1000 by cohort (over the cohort's scheduled attempts):", "",
              "| Round | Cohort | Prompts | Panel fitness, mean | Mean before | Population | Mean after | Mean before, search T | Mean after, search T | Prompts with a positive reward %: population |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rounds:
        cr = r["cohort_rewards"]
        for k in COHORTS:
            if cr["mean_before"][k]["prompts"]:
                lines.append(f"| {r['round']} | {k} | {cr['mean_before'][k]['prompts']} | {num(r['panel']['sampled_cohorts'][k].get('fitness_mean'))} | "
                             + " | ".join(x1000(cr[e][k]["mean_positive_improvement"]) for e in ("mean_before", "population", "mean_after", "mean_before_transfer", "mean_transfer"))
                             + f" | {pct(cr['population'][k]['prompts_with_a_positive_reward'])} |")
    if arm != "frozen":
        lines += v2.cohort_gradient_section(rounds)
        lines += ["", "The cohort decomposition uses every prompt's rewards averaged over the decoding replicates."]
    return lines


def render_report(result: dict) -> str:
    c, rounds, s, arm = result["config"], result["rounds"], result["settings"], result["arm"]
    ia, ck = result["initial_archive"], result["checkpoint"]
    quotas = {name: (e, q - e) for name, q, e in zip(COHORTS, s["quotas"], s["eligible_quotas"])}
    lines = [
        f"# M4D-V3, arm {v2.ARM_TITLES[arm]}: `{result['run']}` ({'integration test' if result['kind'] == 'integration_test' else 'exploratory pilot'})", "",
        f"Configuration `{result['config_file']}` (SHA-256 `{result['config_sha256'][:16]}`). Adapter `{ck['run']}/{ck['weights']}` (SHA-256 `{ck['sha256'][:16]}`), float32, never modified."
        " Written by `scripts/iterative_es_v3.py`.", "",
        f"- Search space: rank scaling, {c['parameterization']['dim']} coordinates, `lora_B = lora_B_SFT * (1 + z)`; start `z = 0`.",
    ]
    if arm == "frozen":
        lines.append(f"- Population phase: {s['population_evaluations']} evaluations of the SFT model itself, {s['train_candidates']} candidate per prompt, each evaluation with a decoding seed"
                     " of its own (no seed is shared to imitate antithetic pairs); no perturbation, no gradient, no update.")
    else:
        m = s["population_evaluations"] // (2 * s["replicates"])
        lines.append(f"- Population phase: {m} antithetic Gaussian directions (sigma {s['sigma']:g}, never rescaled), each in {s['replicates']} decoding replicates of {s['train_candidates']}"
                     " candidate per prompt and sign. **Pairwise common random numbers:** the two signs of a direction share the decoding seed of their replicate, and no other evaluation"
                     " has that seed. The gradient is the mean of the replicates' gradients, `g_r = sum_i D[i, r] eps_i / (2 m sigma)`; "
                     + (f"update `{s['update_rms']:g} * g / rms(g)`." if arm == "es" else "it is computed and recorded and **never applied**: the mean stays at `z = 0`."))
    lines += [
        f"- Training panel: {s['train_prompts']} prompts, fixed for the round; T = {s['train_temperature']:g}. Round 1: the uniform draw of M4D-V2 from the feasible GA archive "
        f"`{ia['ga_run']}`. Later rounds, slots for improvement-eligible prompts plus unrestricted slots: " + ", ".join(f"{name} {e} + {u}" for name, (e, u) in quotas.items())
        + f"; eligible means a strictly fitter feasible sequence of the arm's own archive within Hamming distance {s['radii'][0]} (fallback {', '.join(str(r) for r in s['radii'][1:])}); uniform"
          " draws, a larger known gain does not make a prompt more likely.",
        f"- The mean is evaluated on the panel before and after the update ({s['mean_candidates']} candidates per prompt) under one decoding seed at T = {s['train_temperature']:g} and under"
        f" another at T = {s['transfer_temperature']:g}. **Both comparisons are in-batch** (the same prompts gave the gradient): learning diagnostics, not measures of generalization, and"
        " never used to accept or reject an update.",
        f"- Refinement: {s['elite_seeds']} elite seeds (fitness first, Hamming diversity among equals, over the archive and this round's scored outputs), {s['refinement_depth']} steps, "
        f"{'greedy and ' if s['refinement_greedy'] else ''}{s['refinement_samples']} samples at each of T = {', '.join(f'{t:g}' for t in s['refinement_temperatures'])}; no oracle call. "
        f"Up to {s['acquisition_candidates']:,} distinct candidates per round are then scored, chosen by seeded priority; the others get no label.",
        "- Reward: mean positive improvement, `max(0, f(y) - f(x))`, 0 for unparseable or infeasible outputs, averaged over all scheduled attempts.", "",
    ]
    done = len(rounds)
    lines.append(f"**Complete:** all {s['rounds']} rounds." if result["finished"] else f"**INCOMPLETE:** {done} of {s['rounds']} rounds are done.")
    lines += ["", f"One trajectory, master seed {s['master_seed']}; nothing here is replicated. Every source of randomness is a substream of the master seed, fresh every round.", ""]
    if not rounds:
        return "\n".join(lines) + "\n"
    lines += v2.frontier_sections(result, SCORED_PHASES, PHASE_TITLES, PHASE_SHORT)
    lines += mean_section(result) + population_section(result) + displacement_section(result) + panel_section(result)
    lines += v2.search_sections(result, COLLECTION_COLUMNS) + v2.accounting_sections(result, PHASE_TITLES)
    return "\n".join(lines) + "\n"


V3 = v2.Variant(name="m4d-v3", result=RESULT, loop=IterativeESV3, archive=ProvenanceArchiveV3, verify_inputs=verify_inputs, oracle_config=oracle_config, build_result=build_result,
                render_report=render_report, session_checks=session_checks)


def main() -> int:
    return v2.main(V3, __doc__)


if __name__ == "__main__":
    raise SystemExit(main())
