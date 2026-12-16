#!/usr/bin/env python
"""M4B phase 4: do antithetic reward differences in the low-dimensional parameterizations carry directional signal?

    python scripts/phase4_signal.py --out-dir results/es/phase4-160m-step98
    python scripts/phase4_signal.py --out-dir ... --resume
    python scripts/phase4_signal.py --out-dir ... --analyze-only

Everything is read from ``configs/es/phase4_revised.json`` (approved 2026-12-02).
No parameter is updated and nothing is trained: every model is the SFT adapter
at ``z = +sigma * eps_i`` or ``z = -sigma * eps_i``, evaluated and restored.

A *cell* is a parameterization at one scale ``sigma``. For every direction,
every cell and both signs, the model generates on the ES training prompts of
both prompt blocks under each matched decoding seed (the seed is set before
each generation and the batch is the same for every model: common random
numbers). The unperturbed adapter is evaluated under the same seeds and under
further seeds for a decoding-noise reference.

Evaluations run direction by direction across all cells, so that if the oracle
query cap is reached the cells have (almost) equal workloads. When the cap
would be exceeded the run stops before scoring that batch, reports what is
incomplete, and the analysis uses only directions complete in every cell.

``D_i = F(+) - F(-)`` is the antithetic reward difference of direction ``i``.
The analysis reports how ``D`` agrees across decoding seeds, across prompt
blocks and across scales (signal-to-noise, correlation, sign agreement, cosine
between gradient estimates with a permutation null), and for rank scaling the
cosine of each reward's gradient estimate with the all-ones direction (global
adapter strength). See ``llome_es.es.agreement``. Exploratory.

Writes ``phase4.json`` and ``report.md`` (committed), ``evals.jsonl`` and
``ledger.jsonl`` (not committed).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_sft_checkpoints import git_state, read_jsonl, sha256  # noqa: E402
from llome_es import env_info  # noqa: E402
from llome_es.es.agreement import alignment_with, attainable_reference, gram_cosine, gram_matrix, prompt_structure, replicate_agreement  # noqa: E402
from llome_es.es.evaluator import DecodingConfig, evaluate_model  # noqa: E402
from llome_es.es.parameterization import RandomProjection, RankScaling, sample_z  # noqa: E402
from llome_es.es.rewards import per_prompt_rewards  # noqa: E402
from llome_es.es.sampling import base_weights_digest, behaviour, generate_parsed  # noqa: E402
from llome_es.oracle import TrackedOracle, load_f2  # noqa: E402
from llome_es.oracle.tracked import OracleBudgetExceeded  # noqa: E402
from llome_es.sft.modeling import default_device, load_tokenizer, load_trained  # noqa: E402
from llome_es.sft.training import encode_records, evaluate_loss, file_sha256, weights_file  # noqa: E402

SFT_DATASET = ROOT / "data" / "sft" / "f2_seed50494-n1000-g10-ga50494-init50494-v1"
DEFAULT_CONFIG = ROOT / "configs" / "es" / "phase4_revised.json"
STRENGTH = ROOT / "results" / "es" / "adapter-strength-160m-step98" / "adapter_strength.json"
SHORT = {"random_projection": "projection", "rank_scaling": "rank"}
TITLE = {"projection": "Projection (64)", "rank": "Rank scaling (192)"}
# reward: (title, role, display factor, display unit, decimals)
REWARDS = {
    "mean_positive_improvement": ("Mean positive improvement", "primary training reward", 1000, "x1000", 3),
    "best_of_k": ("Best-of-four", "secondary training reward, policy-evaluation metric", 1000, "x1000", 3),
    "feasible_rate": ("Feasible rate", "positive control", 100, "points", 2),
}
SCOPES = ("all", "A", "B")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--bootstrap-resamples", type=int, default=10_000)
    p.add_argument("--permutations", type=int, default=2_000)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--analyze-only", action="store_true")
    return p.parse_args()


def build_setup(config: dict) -> dict:
    """The run's settings in the form the loop and the analysis use, taken from the approved config."""
    cells = []
    for key, short in SHORT.items():
        par = config["parameterizations"][key]
        for position, scale in zip(("lower", "upper"), par["scales"]):
            cells.append({"cell": f"{short}-{scale['sigma']:g}", "name": short, "sigma": scale["sigma"], "target": scale["calibrated_relative_change_of_BA"],
                          "position": position, "dim": par["dim"], "direction_seed_start": par["direction_seed_start"]})
    blocks = {name: list(range(lo, hi + 1)) for name, (lo, hi) in config["prompts"]["blocks"].items()}
    prompt_ids = sorted(i for ids in blocks.values() for i in ids)
    if len(set(prompt_ids)) != len(prompt_ids):
        raise SystemExit("the prompt blocks overlap")
    g = config["generation"]
    return {
        "cells": cells, "directions": config["directions"], "blocks": blocks, "prompt_ids": prompt_ids,
        "num_samples": g["candidates_per_prompt"], "temperature": g["temperature"], "decoding_seeds": g["decoding_seeds"],
        "reference_seeds": config["unperturbed_reference"]["decoding_seeds"], "batch_prompts": g["batch_prompts"], "max_new_tokens": g["max_new_tokens"],
        "top_p": g["top_p"], "top_k": g["top_k"], "precision": config["precision"], "budget": config["safeguards"]["oracle_budget_unique"],
    }


def directions_of(setup: dict) -> dict[str, np.ndarray]:
    """Standard normal directions (rows) of each parameterization: a function of the seeds only."""
    out = {}
    for c in setup["cells"]:
        if c["name"] not in out:
            out[c["name"]] = np.stack([sample_z(c["dim"], c["direction_seed_start"] + i).numpy() for i in range(setup["directions"])])
    return out


# ---------------------------------------------------------------- analysis


def completeness(rows: list[dict], setup: dict) -> dict:
    done = {(r["cell"], r["direction"], r["sign"], r["decoding_seed"]) for r in rows}
    per_cell, common = {}, None
    need = len(setup["decoding_seeds"]) * 2
    for c in setup["cells"]:
        complete = [i for i in range(setup["directions"]) if all((c["cell"], i, s, sd) in done for s in (1, -1) for sd in setup["decoding_seeds"])]
        count = sum(1 for key in done if key[0] == c["cell"])
        per_cell[c["cell"]] = {"evaluations_done": count, "evaluations_expected": need * setup["directions"], "complete_directions": len(complete),
                               "partial_evaluations_excluded": count - need * len(complete)}
        common = set(complete) if common is None else common & set(complete)
    reference = [sd for sd in setup["reference_seeds"] if ("sft", None, None, sd) in done]
    return {"per_cell": per_cell, "directions_complete_in_every_cell": sorted(common), "reference_seeds_done": reference,
            "complete": len(common) == setup["directions"] and reference == setup["reference_seeds"]}


def analyze(rows: list[dict], prompts: list[dict], setup: dict, stats: dict) -> dict:
    k, seeds = setup["num_samples"], setup["decoding_seeds"]
    status = completeness(rows, setup)
    used = status["directions_complete_in_every_cell"]
    out = {"completeness": status, "directions_used": used}
    if len(used) < 4 or any(sd not in status["reference_seeds_done"] for sd in seeds):
        out["skipped"] = "too few complete directions, or the matched unperturbed evaluations are missing"
        return out
    position = {pid: j for j, pid in enumerate(setup["prompt_ids"])}
    scope = {"all": np.arange(len(prompts)), **{name: np.array([position[i] for i in ids]) for name, ids in setup["blocks"].items()}}
    fitness = np.array([p["fitness"] for p in prompts])
    sequences = [p["sequence"] for p in prompts]
    by = {(r["cell"], r["direction"], r["sign"], r["decoding_seed"]): r for r in rows}
    rewards = {key: per_prompt_rewards(r["fitness"], fitness, k) for key, r in by.items()}
    eps = {name: e[used] for name, e in directions_of(setup).items()}
    gram = {name: gram_matrix(e) for name, e in eps.items()}
    opts = {"resamples": stats["bootstrap_resamples"], "permutations": stats["permutations"], "seed": 0}

    def level(key, reward, sc):
        return float(rewards[key][reward][scope[sc]].mean())

    # ---- unperturbed adapter
    ref_seeds = status["reference_seeds_done"]
    base = {m: {sc: np.array([level(("sft", None, None, sd), m, sc) for sd in ref_seeds]) for sc in SCOPES} for m in REWARDS}
    ref_measures = [behaviour(by[("sft", None, None, sd)]["parsed"], sequences, k) for sd in ref_seeds]
    out["unperturbed"] = {
        "decoding_seeds": ref_seeds, "val_loss": by[("sft", None, None, ref_seeds[0])]["val_loss"],
        "rewards": {m: {sc: {"mean": float(base[m][sc].mean()), "sd_over_seeds": float(base[m][sc].std(ddof=1)) if len(ref_seeds) > 1 else None} for sc in SCOPES} for m in REWARDS},
        "behaviour": {name: statistics.fmean(x[name] for x in ref_measures) for name in ("parse_rate", "copy_rate", "unique_per_prompt", "mean_hamming_to_prompt")},
        "prompts_with_an_improvement": statistics.fmean(float((rewards[("sft", None, None, sd)]["best_of_k"] > 0).mean()) for sd in ref_seeds),
    }

    # ---- per cell: antithetic differences D[direction, seed] for every reward and prompt scope
    diff, cells = {}, []
    for c in setup["cells"]:
        label, g = c["cell"], gram[c["name"]]
        keys = [(label, i, s, sd) for i in used for s in (1, -1) for sd in seeds]
        measures = [behaviour(by[key]["parsed"], sequences, k, by[("sft", None, None, key[3])]["parsed"]) for key in keys]
        change = [by[(label, i, s, seeds[0])]["relative_update_change"] for i in used for s in (1, -1)]
        losses = [by[(label, i, s, seeds[0])]["val_loss"] for i in used for s in (1, -1)]
        entry = {**c, "models": 2 * len(used), "relative_update_change": {"mean": statistics.fmean(change), "min": min(change), "max": max(change)},
                 "val_loss": {"mean": statistics.fmean(losses), "max": max(losses)},
                 "behaviour": {name: statistics.fmean(x[name] for x in measures) for name in ("parse_rate", "copy_rate", "unique_per_prompt", "mean_hamming_to_prompt", "identical_to_reference")},
                 "parse_rate_range": [min(x["parse_rate"] for x in measures), max(x["parse_rate"] for x in measures)],
                 "prompts_with_an_improvement": statistics.fmean(float((rewards[key]["best_of_k"] > 0).mean()) for key in keys), "rewards": {}}
        for m in REWARDS:
            plus = {sc: np.array([[level((label, i, 1, sd), m, sc) for sd in seeds] for i in used]) for sc in SCOPES}
            minus = {sc: np.array([[level((label, i, -1, sd), m, sc) for sd in seeds] for i in used]) for sc in SCOPES}
            d = {sc: plus[sc] - minus[sc] for sc in SCOPES}
            diff[(label, m)] = d
            matched = np.array([base[m]["all"][ref_seeds.index(sd)] for sd in seeds])
            cell_reward = {"level": float(((plus["all"] + minus["all"]) / 2).mean()), "level_minus_unperturbed": float(((plus["all"] + minus["all"]) / 2 - matched[None, :]).mean()),
                           "d_mean_over_seeds": d["all"].mean(axis=1).tolist(), "across_seeds": {}}
            for sc in SCOPES:
                a = replicate_agreement(d[sc][:, 0], d[sc][:, 1], g, **opts)
                independent = 2 * float(base[m][sc].var(ddof=1)) if len(ref_seeds) > 1 else None
                a["independent_seed_noise_variance"] = independent
                a["crn_noise_ratio"] = a["noise_variance"] / independent if independent else None
                cell_reward["across_seeds"][sc] = a
            cell_reward["across_blocks"] = replicate_agreement(d["A"].mean(axis=1), d["B"].mean(axis=1), g, **opts)
            # Post hoc (not in the approved plan): per-prompt differences, to see whether prompts move together.
            per_prompt = [np.array([rewards[(label, i, 1, sd)][m] - rewards[(label, i, -1, sd)][m] for i in used]) for sd in seeds]
            cell_reward["prompt_structure"] = prompt_structure(per_prompt[0], per_prompt[1], halves=[scope[b].tolist() for b in setup["blocks"]], seed=0)
            entry["rewards"][m] = cell_reward
        names = list(REWARDS)
        entry["reward_gradient_cosines"] = {f"{a} vs {b}": gram_cosine(diff[(label, a)]["all"].mean(axis=1), diff[(label, b)]["all"].mean(axis=1), g)
                                            for i, a in enumerate(names) for b in names[i + 1:]}
        cells.append(entry)
    out["cells"] = cells

    # ---- across scales: the same directions at the lower and the upper sigma
    out["across_scales"] = []
    for name in dict.fromkeys(c["name"] for c in setup["cells"]):
        low, high = (next(c for c in setup["cells"] if c["name"] == name and c["position"] == pos) for pos in ("lower", "upper"))
        for m in REWARDS:
            a = replicate_agreement(diff[(low["cell"], m)]["all"].mean(axis=1), diff[(high["cell"], m)]["all"].mean(axis=1), gram[name], **opts)
            out["across_scales"].append({"name": name, "reward": m, "sigma_lower": low["sigma"], "sigma_upper": high["sigma"], "sigma_ratio": high["sigma"] / low["sigma"],
                                         "rms_ratio": a["rms_b"] / a["rms_a"] if a["rms_a"] > 0 else None, **a})

    # ---- rank scaling: does the gradient estimate point along global adapter strength (all coefficients equal)?
    strength = None
    if STRENGTH.exists():
        rows_c = {r["strength"]: r for r in json.loads(STRENGTH.read_text())["analysis"]["strengths"]}
        if 0.75 in rows_c and 1.25 in rows_c:
            strength = {m: (rows_c[1.25]["rewards"][m]["mean"] - rows_c[0.75]["rewards"][m]["mean"]) / 0.5 for m in REWARDS}
    out["rank_all_ones"] = []
    for c in setup["cells"]:
        if c["name"] != "rank":
            continue
        e, ones = eps["rank"], np.ones(c["dim"])
        if "rank_attainable_reference" not in out:  # the bound belongs to the sampled directions; this is what random ones would give
            realized = alignment_with(np.ones(len(used)), e, ones, permutations=1)["attainable"]
            out["rank_attainable_reference"] = {"realized": realized, "directions": len(used), "dim": c["dim"], "direction_seed_start": c["direction_seed_start"],
                                                **attainable_reference(len(used), c["dim"], observed=realized)}
        for m in REWARDS:
            d = diff[(c["cell"], m)]
            full = alignment_with(d["all"].mean(axis=1), e, ones, permutations=stats["permutations"], seed=0)
            parts = {"seed_" + str(sd): alignment_with(d["all"][:, j], e, ones, permutations=10)["cosine"] for j, sd in enumerate(seeds)}
            parts.update({"block_" + b: alignment_with(d[b].mean(axis=1), e, ones, permutations=10)["cosine"] for b in setup["blocks"]})
            out["rank_all_ones"].append({
                "cell": c["cell"], "sigma": c["sigma"], "reward": m, **full, "share_of_attainable": full["cosine"] / full["attainable"] if full["cosine"] is not None else None,
                "cosine_by_part": parts,
                # D_i = 2 sigma g.eps_i to first order, and strength c moves z along the all-ones vector: dR/dc = sqrt(dim) * g.u.
                "implied_reward_change_per_unit_strength": float(np.sqrt(c["dim"]) * full["slope"] / (2 * c["sigma"])),
                "strength_diagnostic_central_difference": strength[m] if strength else None,
            })
    return out


# ---------------------------------------------------------------- report


def num(x, digits=2, signed=True) -> str:
    return "n/a" if x is None else (f"{x:+.{digits}f}" if signed else f"{x:.{digits}f}")


def corr(c: dict | None) -> str:
    return "n/a" if c is None else f"{c['value']:+.2f} [{c['low']:+.2f}, {c['high']:+.2f}]"


def cosine(value, null) -> str:
    if value is None or null is None:
        return "n/a"
    star = "*" if null["p_value"] < 0.05 else ""
    return f"{value:+.2f}{star} ({null['low']:+.2f} to {null['high']:+.2f})"


def signs(s: dict) -> str:
    return "n/a" if s["same"] is None else f"{100 * s['same']:.0f}% of {s['compared']}"


def render_report(result: dict) -> str:
    s, a, config = result["setup"], result["analysis"], result["config"]
    status = a["completeness"]
    n_used = len(a["directions_used"])
    lines = [
        "# Phase 4: directional signal in the low-dimensional parameterizations (exploratory)", "",
        f"Adapter `{result['adapter']['run']}/{result['adapter']['weights']}` (SHA-256 `{result['adapter']['sha256'][:16]}`), float32, unchanged. Configuration `{result['config_path']}`"
        f" (SHA-256 `{result['config_sha256'][:16]}`). Written by `scripts/phase4_signal.py`.", "",
        f"- {s['directions']} antithetic directions per parameterization, two scales each. A perturbation is `z = sigma * eps`, Gaussian, not rescaled to an exact norm.",
        f"- ES training prompts {s['prompt_ids'][0]} to {s['prompt_ids'][-1]} in two fixed blocks (" + ", ".join(f"{b}: {ids[0]} to {ids[-1]}" for b, ids in s["blocks"].items()) + f"), {s['num_samples']} candidates per prompt, T = {s['temperature']}.",
        f"- Decoding seeds {s['decoding_seeds']}, set before each generation with identical batches for `+z`, `-z` and the unperturbed adapter. Unperturbed reference: seeds {s['reference_seeds'][0]} to {s['reference_seeds'][-1]}.",
        "- No parameter is updated. The development prompts and the confirmatory prompts are not used.", "",
    ]
    if status["complete"]:
        lines += [f"**Complete:** every cell has all {s['directions']} directions, both signs and both decoding seeds; the oracle cap was not reached."]
    else:
        lines += [f"**INCOMPLETE** ({result['stopped'] or 'not all evaluations present'}). The analysis below uses only the {n_used} directions that are complete in every cell, so all cells have equal workloads.", "",
                  "| Cell | Evaluations done | Expected | Complete directions | Partial evaluations excluded |", "|---|---|---|---|---|"]
        lines += [f"| {cell} | {v['evaluations_done']} | {v['evaluations_expected']} | {v['complete_directions']} | {v['partial_evaluations_excluded']} |" for cell, v in status["per_cell"].items()]
        lines += ["", f"Unperturbed reference seeds done: {len(status['reference_seeds_done'])} of {len(s['reference_seeds'])}."]
    if "skipped" in a:
        return "\n".join(lines + ["", f"No analysis: {a['skipped']}."]) + "\n"
    lines += ["", "`D_i` is the antithetic difference `F(+z_i) - F(-z_i)` of a reward averaged over prompts. Improvement rewards are shown x1000, the feasible rate in points.",
              "Correlations carry 95% bootstrap intervals over directions. A gradient cosine is between two estimates `sum_i D_i eps_i`; the range in brackets is the central 95%",
              "of the same cosine with one side's `D` permuted over the directions, and `*` marks a permutation p-value below 0.05. Nothing is corrected for multiplicity and",
              "nothing is replicated: single starred cells are candidates, not results.", ""]

    u = a["unperturbed"]
    lines += ["## Unperturbed adapter", "",
              f"Mean over decoding seeds {u['decoding_seeds'][0]} to {u['decoding_seeds'][-1]}, with the standard deviation over seeds (the decoding noise of one evaluation). Parse {100 * u['behaviour']['parse_rate']:.1f}%,"
              f" copies of the prompt {100 * u['behaviour']['copy_rate']:.1f}%, distinct outputs per prompt {u['behaviour']['unique_per_prompt']:.2f}, prompts with an improvement {100 * u['prompts_with_an_improvement']:.1f}%.", "",
              f"| Reward | All {len(s['prompt_ids'])} prompts: mean (sd) | Block A | Block B |", "|---|---|---|---|"]
    for m, (title, _, f, unit, dg) in REWARDS.items():
        r = u["rewards"][m]
        lines.append(f"| {title}, {unit} | " + " | ".join(f"{f * r[sc]['mean']:.{dg}f} ({f * r[sc]['sd_over_seeds']:.{dg}f})" for sc in SCOPES) + " |")

    lines += ["", "## Behaviour of the perturbed models", "",
              "Means over a cell's models and both decoding seeds. \"Same as SFT\" is the share of the unperturbed adapter's parsed outputs reproduced under the same decoding seed.",
              "Reward levels are the mean of `+z` and `-z`; the change is from the unperturbed adapter under the same seeds.", "",
              "| Parameterization | sigma | B A change: mean (min to max) | Parse % (min to max) | Same as SFT % | Copies % | Distinct outputs per prompt | Feasible %: level (change) | Mean positive improvement x1000: level (change) | Best-of-four x1000: level (change) | Validation loss: mean (max) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in a["cells"]:
        b, r, ch = c["behaviour"], c["rewards"], c["relative_update_change"]
        lines.append(f"| {TITLE[c['name']]} | {c['sigma']:g} | {ch['mean']:.3f} ({ch['min']:.3f} to {ch['max']:.3f}) | {100 * b['parse_rate']:.1f} ({100 * c['parse_rate_range'][0]:.1f} to {100 * c['parse_rate_range'][1]:.1f}) | "
                     f"{100 * b['identical_to_reference']:.1f} | {100 * b['copy_rate']:.1f} | {b['unique_per_prompt']:.2f} | {100 * r['feasible_rate']['level']:.1f} ({100 * r['feasible_rate']['level_minus_unperturbed']:+.1f}) | "
                     f"{1000 * r['mean_positive_improvement']['level']:.3f} ({1000 * r['mean_positive_improvement']['level_minus_unperturbed']:+.3f}) | "
                     f"{1000 * r['best_of_k']['level']:.3f} ({1000 * r['best_of_k']['level_minus_unperturbed']:+.3f}) | {c['val_loss']['mean']:.4f} ({c['val_loss']['max']:.4f}) |")

    def agreement_rows(get, first_cols):
        rows = []
        for c in a["cells"]:
            for m, (title, _, f, _, dg) in REWARDS.items():
                x = get(c, m)
                rows.append(f"| {first_cols(c)} | {title} | {f * x['rms_a']:.{dg}f} | {f * x['rms_b']:.{dg}f} | {num(x['signal_to_noise'])} | {corr(x['correlation'])} | {signs(x['sign_agreement'])} | "
                            f"{cosine(x['gradient_cosine'], x['gradient_cosine_null'])} |")
        return rows

    first = lambda c: f"{TITLE[c['name']]} | {c['sigma']:g}"  # noqa: E731
    lines += ["", "## Agreement across decoding seeds", "",
              f"All {len(s['prompt_ids'])} prompts; `D` under seed {s['decoding_seeds'][0]} against `D` under seed {s['decoding_seeds'][1]}. Signal-to-noise is the variance of the part of `D` that repeats across the seeds over the",
              "variance of the part that does not, for one seed.", "",
              f"| Parameterization | sigma | Reward | RMS of D, seed {s['decoding_seeds'][0]} | seed {s['decoding_seeds'][1]} | Signal-to-noise | Correlation | Same sign | Gradient cosine (null range) |", "|---|---|---|---|---|---|---|---|---|"]
    lines += agreement_rows(lambda c, m: c["rewards"][m]["across_seeds"]["all"], first)
    lines += ["", "The same within each prompt block, and the noise of `D` relative to what independent decoding seeds for `+z` and `-z` would give (from the unperturbed reference; all prompts):", "",
              "| Parameterization | sigma | Reward | Block A: signal-to-noise | correlation | gradient cosine | Block B: signal-to-noise | correlation | gradient cosine | Noise relative to independent seeds |", "|---|---|---|---|---|---|---|---|---|---|"]
    for c in a["cells"]:
        for m, (title, *_rest) in REWARDS.items():
            x = c["rewards"][m]["across_seeds"]
            cells_ = [f"{num(x[b]['signal_to_noise'])} | {corr(x[b]['correlation'])} | {cosine(x[b]['gradient_cosine'], x[b]['gradient_cosine_null'])}" for b in s["blocks"]]
            lines.append(f"| {first(c)} | {title} | " + " | ".join(cells_) + f" | {num(x['all']['crn_noise_ratio'], 2, False)} |")

    lines += ["", "## Agreement across prompt blocks", "",
              "`D` averaged over the two decoding seeds, block A against block B (different prompts, same directions, same seeds). Disagreement here includes prompt sampling as well as decoding noise.", "",
              "| Parameterization | sigma | Reward | RMS of D, block A | block B | Signal-to-noise | Correlation | Same sign | Gradient cosine (null range) |", "|---|---|---|---|---|---|---|---|---|"]
    lines += agreement_rows(lambda c, m: c["rewards"][m]["across_blocks"], first)

    lines += ["", "## Prompt-level structure (post hoc, not in the approved plan)", "",
              "Added after seeing the block disagreement above. `D` per prompt, averaged over the two decoding seeds. **Everything in this table is conditional on the prompts and",
              f"directions of this run**: it describes these {len(s['prompt_ids'])} prompts and says nothing about new ones.", "",
              "\"Variance ratio\" is the variance over directions of the prompt total over the sum of the prompts' own variances: 1 if prompts respond to a direction independently,",
              "above 1 if they move together, below 1 if gains on some prompts come with losses on others. Its reference range decouples the prompts (each prompt's differences",
              "permuted over the directions); `*` marks a two-sided p-value below 0.05. \"Between seeds\" is the same ratio from products across the two decoding seeds only,",
              "which decoding noise does not enter.", "",
              f"\"Re-partitions\": the same {len(s['prompt_ids'])} prompts are partitioned at random into two halves, 2,000 times, and the two halves' differences are correlated over directions.",
              "The partitions reuse the same prompts and the same observations, so they are **not independent replications** and the range is not a confidence interval. It shows how",
              "much the between-block correlation depends on which of these prompts fall in which half, and where the fixed blocks A and B rank among such partitions.", "",
              "| Parameterization | sigma | Reward | Prompts with a difference | Top 5 share | Effective prompts | Variance ratio (reference range) | Between seeds | Re-partitions of the same prompts: mean (central 95% of partitions) | Partitions with a negative correlation | Fixed blocks A, B (rank among partitions) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in a["cells"]:
        for m, (title, *_rest) in REWARDS.items():
            x = c["rewards"][m]["prompt_structure"]
            vn, sh = x["variance_ratio_null"], x["split_half"]
            star = "*" if vn["p_value"] < 0.05 else ""
            lines.append(f"| {first(c)} | {title} | {x['prompts_with_a_difference']} of {x['prompts']} | {100 * x['top5_share']:.0f}% | {x['effective_prompts']:.0f} | {x['variance_ratio']:.2f}{star} ({vn['low']:.2f} to {vn['high']:.2f}) | "
                         f"{num(x['signal_variance_ratio'], 2, False)} | {sh['mean']:+.2f} ({sh['low']:+.2f} to {sh['high']:+.2f}) | {100 * sh['share_negative']:.0f}% | {num(sh['fixed'])} ({100 * sh['fixed_percentile']:.0f}%) |")

    lines += ["", "## Agreement across perturbation scales", "",
              "The same directions at the lower and the upper scale of a parameterization; `D` averaged over both seeds, all prompts. If `D` were linear in sigma, the RMS ratio would equal the sigma ratio.", "",
              "| Parameterization | Reward | sigma lower, upper | RMS of D, lower | upper | RMS ratio (sigma ratio) | Correlation | Same sign | Gradient cosine (null range) |", "|---|---|---|---|---|---|---|---|---|"]
    for x in a["across_scales"]:
        title, _, f, _, dg = REWARDS[x["reward"]]
        lines.append(f"| {TITLE[x['name']]} | {title} | {x['sigma_lower']:g}, {x['sigma_upper']:g} | {f * x['rms_a']:.{dg}f} | {f * x['rms_b']:.{dg}f} | {num(x['rms_ratio'], 2, False)} ({x['sigma_ratio']:.2f}) | "
                     f"{corr(x['correlation'])} | {signs(x['sign_agreement'])} | {cosine(x['gradient_cosine'], x['gradient_cosine_null'])} |")

    ones = a["rank_all_ones"]
    lines += ["", "## Rank scaling: is the estimated gradient a change of global adapter strength?", "",
              "Cosine between each reward's gradient estimate (both seeds, all prompts) and the normalized all-ones direction, along which every rank component is scaled equally.",
              f"An estimate lies in the span of the {n_used} sampled directions, so its cosine with all-ones cannot exceed the norm of the all-ones direction's projection onto that span",
              f"(\"attainable\"). The bound is a property of the directions actually sampled (seeds {a['rank_attainable_reference']['direction_seed_start']} onwards), not of the method: it is {a['rank_attainable_reference']['realized']:.2f} for them, while {n_used} random directions",
              f"in {a['rank_attainable_reference']['dim']} dimensions give {a['rank_attainable_reference']['mean']:.2f} on average (central 95%: {a['rank_attainable_reference']['low']:.2f} to {a['rank_attainable_reference']['high']:.2f}; {100 * a['rank_attainable_reference']['share_at_least_observed']:.0f}% of random sets reach the realized value).",
              "Other directions would give a different bound and different cosines.",
              "\"Component correlation\" is the correlation over directions between `D_i` and the direction's all-ones component. The implied slope is the first-order change of the reward",
              "per unit of adapter strength `c`; the strength diagnostic's value is its difference between `c` = 1.25 and 0.75 divided by 0.5 (other prompts and seeds; a rough check).", "",
              "| sigma | Reward | Cosine with all-ones (null range) | Attainable | Share of attainable | Component correlation | Cosine by seed | Cosine by block | Implied slope per unit c | Strength diagnostic |", "|---|---|---|---|---|---|---|---|---|---|"]
    for x in ones:
        title, _, f, unit, dg = REWARDS[x["reward"]]
        parts = x["cosine_by_part"]
        by_seed = ", ".join(num(parts[k_]) for k_ in parts if k_.startswith("seed_"))
        by_block = ", ".join(num(parts[k_]) for k_ in parts if k_.startswith("block_"))
        ref = f"{f * x['strength_diagnostic_central_difference']:+.{dg}f}" if x["strength_diagnostic_central_difference"] is not None else "n/a"
        lines.append(f"| {x['sigma']:g} | {title} | {cosine(x['cosine'], x['cosine_null'])} | {x['attainable']:.2f} | {num(x['share_of_attainable'])} | {num(x['component_correlation'])} | {by_seed} | {by_block} | "
                     f"{f * x['implied_reward_change_per_unit_strength']:+.{dg}f} {unit} | {ref} {unit} |")

    shared = [c for c in a["cells"] if abs(c["target"] - 0.4) < 1e-9]
    if len(shared) == 2:
        lines += ["", "## Projection against rank scaling at the shared target change of B A (0.4)", "",
                  "| Reward | Parameterization | sigma | Same as SFT % | Feasible % | RMS of D (seed mean) | Across seeds: signal-to-noise | correlation | gradient cosine | Across blocks: correlation | gradient cosine |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for m, (title, _, f, _, dg) in REWARDS.items():
            for c in shared:
                r = c["rewards"][m]
                sd_, bl = r["across_seeds"]["all"], r["across_blocks"]
                rms = float(np.sqrt(np.mean(np.square(r["d_mean_over_seeds"]))))
                lines.append(f"| {title} | {TITLE[c['name']]} | {c['sigma']:g} | {100 * c['behaviour']['identical_to_reference']:.1f} | {100 * c['rewards']['feasible_rate']['level']:.1f} | {f * rms:.{dg}f} | "
                             f"{num(sd_['signal_to_noise'])} | {corr(sd_['correlation'])} | {cosine(sd_['gradient_cosine'], sd_['gradient_cosine_null'])} | {corr(bl['correlation'])} | {cosine(bl['gradient_cosine'], bl['gradient_cosine_null'])} |")

    lines += ["", "## Cosines between the gradient estimates of different rewards", "", "Same cell, same directions; `D` averaged over both seeds, all prompts.", "",
              "| Parameterization | sigma | Primary vs secondary | Primary vs feasible rate | Secondary vs feasible rate |", "|---|---|---|---|---|"]
    for c in a["cells"]:
        g = c["reward_gradient_cosines"]
        lines.append(f"| {first(c)} | {num(g['mean_positive_improvement vs best_of_k'])} | {num(g['mean_positive_improvement vs feasible_rate'])} | {num(g['best_of_k vs feasible_rate'])} |")

    c, o, k = result["cost"], result["oracle"], result["checks"]
    lines += ["", "## Cost and checks", "",
              f"- {c['evaluations']} evaluations, {c['candidates']:,} generated candidates; `gpu_seconds` (generation) {c['gpu_seconds']:.0f} on {c['gpu']}; wall time of the run {c['wall_seconds']:.0f} s.",
              f"- Oracle (`{o['experiment_id']}`, fingerprint `{o['config_fingerprint']}`): `oracle_calls_total` {o['oracle_calls_total']:,}, **`oracle_calls_unique` {o['oracle_calls_unique']:,}**, `cache_hits` {o['cache_hits']:,}; cap {o['budget']:,} distinct evaluations.",
              f"- Projection matrix identical to the calibrated one (SHA-256 of `Q`): {k['projection_matches_calibration']}; `P = {k['projection_factor']:g} Q`.",
              f"- Adapter restored bit for bit after every model: {k['restored_after_every_model']}. `lora_A` unchanged under rank scaling: {k['rank_scaling_leaves_lora_a']}.",
              f"- Base weights unchanged (SHA-256 before and after): {k['base_weights_unchanged']}. Adapter file hash unchanged: {k['adapter_file_unchanged']}. Validation loss after the run equals the one before: {k['validation_loss_unchanged']}."]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- run


def main() -> int:
    args = parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    evals_path = out_dir / "evals.jsonl"
    stats = {"bootstrap_resamples": args.bootstrap_resamples, "permutations": args.permutations}
    if args.analyze_only:
        result = json.loads((out_dir / "phase4.json").read_text())
        prompts_dir = ROOT / "data" / "es" / result["prompts"]["name"]
        prompts = [read_jsonl(prompts_dir / "prompts.jsonl")[i] for i in result["setup"]["prompt_ids"]]
        result["analysis"] = analyze(read_jsonl(evals_path), prompts, result["setup"], stats)
        (out_dir / "phase4.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        (out_dir / "report.md").write_text(render_report(result))
        return 0
    if evals_path.exists() and not args.resume:
        raise SystemExit(f"{out_dir} already holds a run; use --resume or a new folder")

    config = json.loads(args.config.read_text())
    setup = build_setup(config)
    prompts_dir = ROOT / "data" / "es" / config["prompts"]["set"]
    if sha256(prompts_dir / "prompts.jsonl") != config["prompts"]["sha256"]:
        raise SystemExit("the ES prompts are not the ones named in the configuration")
    all_prompts = read_jsonl(prompts_dir / "prompts.jsonl")
    prompts = [all_prompts[i] for i in setup["prompt_ids"]]
    development = {tuple(r["sequence"]) for r in read_jsonl(SFT_DATASET / "eval_prompts.jsonl")}
    if any(tuple(p["sequence"]) in development for p in prompts) or "confirmatory" in config["prompts"]["set"]:
        raise SystemExit("the run may only use the ES training prompts")

    ck = config["checkpoint"]
    adapter_dir = ROOT / "checkpoints" / "sft" / ck["run"] / ck["weights"]
    adapter_hash = file_sha256(weights_file(adapter_dir))
    if adapter_hash != ck["sha256"]:
        raise SystemExit("the adapter is not the one named in the configuration")
    cfg = json.loads((adapter_dir.parent / "run.json").read_text())["config"]
    device = default_device()
    tokenizer = load_tokenizer(cfg["model_name"], cfg["revision"])
    model = load_trained(adapter_dir, cfg).to(device).eval()
    base_digest = base_weights_digest(model)
    val_examples = encode_records(tokenizer, read_jsonl(SFT_DATASET / "val.jsonl"), None)
    val_loss_before = evaluate_loss(model, val_examples, tokenizer.pad_token_id)

    pc = config["parameterizations"]
    pars = {"projection": RandomProjection(model, dim=pc["random_projection"]["dim"], seed=pc["random_projection"]["projection_seed"]), "rank": RankScaling(model)}
    described = pars["projection"].describe()
    projection_ok = described["q_sha256"] == pc["random_projection"]["q_sha256"] and described["factor"] == pc["random_projection"]["factor"]
    if not projection_ok or pars["rank"].dim != pc["rank_scaling"]["dim"]:
        raise SystemExit("the parameterizations are not the calibrated ones")
    eps = {name: torch.from_numpy(e) for name, e in directions_of(setup).items()}

    oracle_config = {
        "purpose": "es_phase4_directional_signal", "instance_id": load_f2().instance_id,
        "checkpoint": {"base_model": cfg["model_name"], "revision": cfg["revision"], "run": adapter_dir.parent.name, "weights": adapter_dir.name, "sha256": adapter_hash, "lora": cfg["lora"]},
        "algorithm": {"name": "antithetic Gaussian perturbations in low-dimensional parameterizations; no update", "config_name": config["name"],
                      "parameterizations": config["parameterizations"], "perturbation": config["perturbation"], "directions": config["directions"],
                      "generation": config["generation"], "precision": config["precision"]},
        "seeds": {"directions": {k_: v["direction_seed_start"] for k_, v in config["parameterizations"].items()}, "projection": pc["random_projection"]["projection_seed"],
                  "decoding": setup["decoding_seeds"], "unperturbed_reference": setup["reference_seeds"]},
        "reward": config["rewards"],
        "initial_dataset": {"sft": cfg.get("dataset", SFT_DATASET.name), "es_prompts": config["prompts"]["set"], "es_prompts_sha256": config["prompts"]["sha256"], "blocks": config["prompts"]["blocks"]},
    }
    oracle = TrackedOracle(load_f2(), budget=setup["budget"], ledger_path=out_dir / "ledger.jsonl", resume=args.resume,
                           experiment_id=f"m4b-phase4-signal-{adapter_dir.parent.name}-{adapter_dir.name}", config=oracle_config)
    done = {(r["cell"], r["direction"], r["sign"], r["decoding_seed"]) for r in read_jsonl(evals_path)} if evals_path.exists() else set()
    texts_in = [p["prompt"] for p in prompts]
    k = setup["num_samples"]
    decoding = DecodingConfig(num_candidates=k, temperature=setup["temperature"], max_new_tokens=setup["max_new_tokens"], batch_prompts=setup["batch_prompts"],
                              top_p=setup["top_p"], top_k=setup["top_k"], precision=setup["precision"])
    generate_parsed(model, tokenizer, texts_in[:4], k=k, temperature=1.0, seed=0, batch_prompts=4, max_new_tokens=8)  # warm-up

    stopped: str | None = None
    restored, a_unchanged = True, True
    started_all = time.perf_counter()

    def evaluate(log, cell, direction, sign, seed, extra) -> bool:
        """Generate, score and log one evaluation. False if the oracle cap would be exceeded (nothing is scored or logged)."""
        nonlocal stopped
        if (cell, direction, sign, seed) in done:
            return True
        try:
            result = evaluate_model(model, tokenizer, prompts, decoding, seed, oracle, context={"cell": cell, "direction": direction, "sign": sign, "seed": seed})
        except OracleBudgetExceeded as err:
            stopped = f"oracle query cap reached at {cell}, direction {direction}, sign {sign}, decoding seed {seed}: {err}"
            return False
        row = result.to_row()
        log.write(json.dumps({"cell": cell, "direction": direction, "sign": sign, "decoding_seed": seed, "seconds": row.pop("seconds"), **extra, **row}) + "\n")
        log.flush()
        return True

    with evals_path.open("a") as log:
        for seed in setup["reference_seeds"]:
            if not evaluate(log, "sft", None, None, seed, {"val_loss": val_loss_before, "relative_update_change": 0.0, "relative_parameter_change": 0.0}):
                break
        for i in range(setup["directions"]):
            if stopped:
                break
            for c in setup["cells"]:
                par = pars[c["name"]]
                for sign in (1, -1):
                    if stopped:
                        break
                    par.set(sign * c["sigma"] * eps[c["name"]][i])
                    if c["name"] == "rank":
                        a_unchanged = a_unchanged and all(torch.equal(p.detach(), par.reference[n]) for n, p in par.params.items() if "lora_A" in n)
                    change = par.relative_change()
                    extra = {"val_loss": evaluate_loss(model, val_examples, tokenizer.pad_token_id), "relative_update_change": change["update"], "relative_parameter_change": change["parameters"]}
                    for seed in setup["decoding_seeds"]:
                        if not evaluate(log, c["cell"], i, sign, seed, extra):
                            break
                    par.restore()
                    restored = restored and par.is_restored()
            print(f"direction {i + 1}/{setup['directions']}; oracle {oracle.counters()}; {time.perf_counter() - started_all:.0f} s", flush=True)
    for par in pars.values():
        par.restore()
    if stopped:
        print(f"STOPPED: {stopped}", flush=True)
    val_loss_after = evaluate_loss(model, val_examples, tokenizer.pad_token_id)

    rows = read_jsonl(evals_path)
    result = {
        "config_path": str(args.config.resolve().relative_to(ROOT)) if args.config.resolve().is_relative_to(ROOT) else str(args.config.resolve()), "config_sha256": sha256(args.config), "config": config,
        "adapter": {"run": adapter_dir.parent.name, "weights": adapter_dir.name, "sha256": adapter_hash, "base_model": cfg["model_name"], "revision": cfg["revision"]},
        "prompts": {"name": config["prompts"]["set"], "sha256": config["prompts"]["sha256"]},
        "setup": setup, "statistics": stats, "stopped": stopped, "unperturbed_validation_loss": val_loss_before,
        "analysis": analyze(rows, prompts, setup, stats),
        "cost": {"evaluations": len(rows), "candidates": len(rows) * len(prompts) * k, "gpu_seconds": round(sum(r["seconds"] for r in rows), 1),
                 "wall_seconds": round(time.perf_counter() - started_all, 1), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"},
        "oracle": {**oracle.counters(), "budget": setup["budget"], "experiment_id": oracle.experiment_id, "config_fingerprint": oracle.config_fingerprint},
        "checks": {"projection_matches_calibration": projection_ok, "projection_factor": described["factor"], "restored_after_every_model": restored, "rank_scaling_leaves_lora_a": a_unchanged,
                   "base_weights_unchanged": base_weights_digest(model) == base_digest, "adapter_file_unchanged": file_sha256(weights_file(adapter_dir)) == adapter_hash,
                   "validation_loss_unchanged": val_loss_after == val_loss_before},
        "git": git_state(), "packages": {n: importlib.metadata.version(n) for n in ("torch", "transformers", "peft", "numpy")},
        "environment": env_info.collect(), "command": " ".join(sys.argv),
    }
    (out_dir / "phase4.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (out_dir / "report.md").write_text(render_report(result))
    print(f"wrote {out_dir / 'report.md'}; complete: {result['analysis']['completeness']['complete']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
