#!/usr/bin/env python
"""M4B: does one rank-scaling ES update help on the prompts it was estimated on, and does it transfer?

    python scripts/rank_gradient_transfer.py --out-dir results/es/rank-gradient-transfer-160m-step98
    python scripts/rank_gradient_transfer.py --out-dir ... --resume
    python scripts/rank_gradient_transfer.py --out-dir ... --analyze-only

Exploratory. Nothing is trained in a loop: each model is the SFT adapter with
one update in the rank-scaling parameterization (``lora_B = lora_B_SFT * (1 + z)``,
``lora_A`` frozen), evaluated and restored.

Gradient estimates are rebuilt from the stored Phase 4 observations
(``--source-dir``) of rank scaling at ``--sigma``: for direction ``i``, ``D_i`` is
the antithetic difference of mean positive improvement (the primary training
reward), averaged over the two decoding seeds, on

- ``A``: block A of the Phase 4 prompts,
- ``B``: block B,
- ``AB``: both blocks,

and the estimate is ``g = sum_i D_i eps_i / (2 sigma n)`` in ``z``.

Models, all with ``z`` of exactly the same root-mean-square size ``eta`` (one
scalar for the whole vector; the size that gives a relative change of the
effective update ``B A`` of about ``--target-update-change`` for a Gaussian
``z``, from the calibration, which is linear in ``z`` for rank scaling):

- ``es``: ``z = eta * g / rms(g)`` for each of the three estimates.
- ``permuted``: null control. The same differences assigned to the wrong
  directions (permutations without a fixed point), for each estimate.
- ``random``: fresh Gaussian ``z`` scaled to the same size.
- ``sft``: the unchanged adapter.

Every model is evaluated on all ES training prompts under the same new decoding
seeds (set before each generation, identical batches). Results are reported
separately for block A, block B and block C (the prompts not used for any
estimate). For an estimate, a block it was built from is *in-batch* (the same
prompts, new decoding seeds); every other block is *transfer*.

Differences are per prompt, averaged over the decoding seeds, with 95%
bootstrap intervals over the prompts of a block.

The oracle cap is hard: if a batch would exceed it the run stops before scoring
it, and the report lists the models that are incomplete.

Writes ``transfer.json`` and ``report.md`` (committed), ``evals.jsonl`` and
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
from llome_es.es.evaluator import DecodingConfig, evaluate_model  # noqa: E402
from llome_es.es.parameterization import RankScaling, sample_z  # noqa: E402
from llome_es.es.rewards import per_prompt_rewards  # noqa: E402
from llome_es.es.sampling import base_weights_digest, behaviour, generate_parsed  # noqa: E402
from llome_es.oracle import TrackedOracle, load_f2  # noqa: E402
from llome_es.oracle.tracked import OracleBudgetExceeded  # noqa: E402
from llome_es.sft.evaluation import bootstrap_mean_ci  # noqa: E402
from llome_es.sft.modeling import default_device, load_tokenizer, load_trained  # noqa: E402
from llome_es.sft.training import encode_records, evaluate_loss, file_sha256, weights_file  # noqa: E402
from single_update_validation import derangements  # noqa: E402

SFT_DATASET = ROOT / "data" / "sft" / "f2_seed50494-n1000-g10-ga50494-init50494-v1"
DEFAULT_SOURCE = ROOT / "results" / "es" / "phase4-160m-step98"
CALIBRATION = ROOT / "results" / "es" / "calibration-160m-step98" / "calibration.json"
PRIMARY = "mean_positive_improvement"
GRADIENTS = {"A": ["A"], "B": ["B"], "AB": ["A", "B"]}
# metric: (title, display factor, unit, decimals)
METRICS = {
    "mean_positive_improvement": ("Mean positive improvement", 1000, "x1000", 3),
    "best_of_k": ("Best-of-four", 1000, "x1000", 3),
    "feasible_rate": ("Feasible rate", 100, "points", 2),
}
MEASURES = ("parse_rate", "copy_rate", "unique_per_prompt", "mean_hamming_to_prompt", "identical_to_reference")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    p.add_argument("--sigma", type=float, default=0.1566)
    p.add_argument("--target-update-change", type=float, default=0.1, help="relative change of B A that sets the update size eta")
    p.add_argument("--permutations", type=int, default=4)
    p.add_argument("--permutation-seed", type=int, default=0)
    p.add_argument("--random-updates", type=int, default=8)
    p.add_argument("--random-seed-start", type=int, default=6000)
    p.add_argument("--num-prompts", type=int, default=256)
    p.add_argument("--decoding-seeds", type=int, nargs="+", default=[500, 501])
    p.add_argument("--batch-prompts", type=int, default=128)
    p.add_argument("--budget", type=int, default=15_000)
    p.add_argument("--bootstrap-resamples", type=int, default=10_000)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--analyze-only", action="store_true")
    return p.parse_args()


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def training_differences(source_dir: Path, source: dict, cell: str, fitness: np.ndarray) -> dict:
    """``D[gradient]`` (directions,) and per-seed values, from the stored Phase 4 evaluations of ``cell``."""
    s = source["setup"]
    k, seeds, n = s["num_samples"], s["decoding_seeds"], s["directions"]
    position = {pid: j for j, pid in enumerate(s["prompt_ids"])}
    index = {b: np.array([position[i] for i in ids]) for b, ids in s["blocks"].items()}
    values = {}
    for row in read_jsonl(source_dir / "evals.jsonl"):
        if row["cell"] == cell:
            values[(row["direction"], row["sign"], row["decoding_seed"])] = per_prompt_rewards(row["fitness"], fitness, k)[PRIMARY]
    if len(values) != n * 2 * len(seeds):
        raise SystemExit(f"the source run does not hold all evaluations of {cell}")
    per_prompt = np.array([[values[(i, 1, sd)] - values[(i, -1, sd)] for sd in seeds] for i in range(n)])  # directions x seeds x prompts
    out = {}
    for name, blocks in GRADIENTS.items():
        cols = np.concatenate([index[b] for b in blocks])
        per_seed = per_prompt[:, :, cols].mean(axis=2)
        out[name] = {"d": per_seed.mean(axis=1), "per_seed": per_seed,
                     "correlation_between_seeds": float(np.corrcoef(per_seed[:, 0], per_seed[:, 1])[0, 1]) if len(seeds) == 2 else None}
    return out


# ---------------------------------------------------------------- analysis


def analyze(rows: list[dict], models: list[dict], prompts: list[dict], setup: dict) -> dict:
    k, seeds, boot = setup["num_samples"], setup["decoding_seeds"], {"resamples": setup["bootstrap_resamples"], "seed": 0}
    fitness = np.array([p["fitness"] for p in prompts])
    sequences = [p["sequence"] for p in prompts]
    by = {(r["label"], r["decoding_seed"]): r for r in rows}
    complete = [m["label"] for m in models if all((m["label"], sd) in by for sd in seeds)]
    missing = [m["label"] for m in models if m["label"] not in complete]
    out = {"complete": not missing, "incomplete_models": missing, "models_complete": len(complete), "models_expected": len(models)}
    if "sft" not in complete:
        out["skipped"] = "the unchanged adapter was not evaluated under every decoding seed"
        return out
    info = {m["label"]: m for m in models}
    blocks = {name: np.array(ids) for name, ids in setup["blocks"].items()}
    blocks["all"] = np.arange(len(prompts))
    per_prompt, measures = {}, {}
    for label in complete:
        rewards = [per_prompt_rewards(by[(label, sd)]["fitness"], fitness, k) for sd in seeds]
        per_prompt[label] = {m: np.mean([r[m] for r in rewards], axis=0) for m in METRICS}
        per_prompt[label]["by_seed"] = np.array([r[PRIMARY] for r in rewards])
        per_prompt[label]["improving_prompts"] = np.mean([r["best_of_k"] > 0 for r in rewards], axis=0)
        measures[label] = {}
        for name, ids in blocks.items():
            rows_b = []
            for sd in seeds:
                take = [j * k + c for j in ids for c in range(k)]
                rows_b.append(behaviour([by[(label, sd)]["parsed"][t] for t in take], [sequences[j] for j in ids], k, [by[("sft", sd)]["parsed"][t] for t in take]))
            measures[label][name] = {x: statistics.fmean(r[x] for r in rows_b) for x in MEASURES}
    groups = {"random": [label for label in complete if info[label]["kind"] == "random"]}
    for g in GRADIENTS:
        groups[f"permuted-{g}"] = [label for label in complete if info[label]["kind"] == "permuted" and info[label]["gradient"] == g]
    out["group_sizes"] = {name: len(labels) for name, labels in groups.items()}

    def diff_ci(values):
        return bootstrap_mean_ci(values.tolist(), **boot)

    sft = per_prompt["sft"]
    out["sft"] = {name: {**{m: float(sft[m][ids].mean()) for m in METRICS}, "improving_prompts": float(sft["improving_prompts"][ids].mean()), **measures["sft"][name]} for name, ids in blocks.items()}
    out["es"], out["references"], out["models"] = [], [], []
    for label in complete:
        if label == "sft":
            continue
        entry = {"label": label, "kind": info[label]["kind"], "gradient": info[label]["gradient"], "blocks": {}}
        for name, ids in blocks.items():
            entry["blocks"][name] = {**{m: {"mean": float(per_prompt[label][m][ids].mean()), "minus_sft": float((per_prompt[label][m][ids] - sft[m][ids]).mean())} for m in METRICS},
                                     "improving_prompts": float(per_prompt[label]["improving_prompts"][ids].mean()), **measures[label][name]}
        out["models"].append(entry)
    group_mean = {name: {m: np.mean([per_prompt[label][m] for label in labels], axis=0) for m in METRICS} for name, labels in groups.items() if labels}
    for g, used in GRADIENTS.items():
        label = f"es-{g}"
        if label not in complete:
            continue
        for name, ids in blocks.items():
            if name == "all":
                continue
            cell = {"gradient": g, "block": name, "role": "in-batch" if name in used else "transfer", "prompts": int(len(ids)), "metrics": {}}
            for m in METRICS:
                here = per_prompt[label][m][ids]
                c = {"mean": float(here.mean()), "minus_sft": diff_ci(here - sft[m][ids])}
                if "random" in group_mean:
                    c["minus_mean_random"] = diff_ci(here - group_mean["random"][m][ids])
                    c["random_beaten"] = sum(float(here.mean()) > float(per_prompt[r][m][ids].mean()) for r in groups["random"])
                if f"permuted-{g}" in group_mean:
                    c["minus_mean_permuted"] = diff_ci(here - group_mean[f"permuted-{g}"][m][ids])
                    c["permuted_beaten"] = sum(float(here.mean()) > float(per_prompt[r][m][ids].mean()) for r in groups[f"permuted-{g}"])
                cell["metrics"][m] = c
            d = per_prompt[label][PRIMARY][ids] - sft[PRIMARY][ids]
            top = int(np.argmax(np.abs(d)))
            cell["detail"] = {
                "per_seed_minus_sft": (per_prompt[label]["by_seed"][:, ids] - sft["by_seed"][:, ids]).mean(axis=1).tolist(),
                "per_seed_minus_mean_random": [float((per_prompt[label]["by_seed"][j, ids] - np.mean([per_prompt[r]["by_seed"][j, ids] for r in groups["random"]], axis=0)).mean())
                                               for j in range(len(seeds))] if groups["random"] else None,
                "prompts_better_same_worse": [int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum())],
                "largest_prompt": {"prompt_id": int(setup["prompt_ids"][ids[top]]), "difference": float(d[top]), "share_of_absolute_differences": float(abs(d[top]) / np.abs(d).sum()) if np.abs(d).sum() > 0 else None},
                "minus_sft_without_largest_prompt": float(np.delete(d, top).mean()),
            }
            out["es"].append(cell)
    for group, labels in groups.items():
        if not labels:
            continue
        for name, ids in blocks.items():
            if name == "all":
                continue
            cell = {"group": group, "block": name, "models": len(labels), "metrics": {}}
            for m in METRICS:
                diffs = [float((per_prompt[label][m][ids] - sft[m][ids]).mean()) for label in labels]
                cell["metrics"][m] = {"mean_minus_sft": statistics.fmean(diffs), "min": min(diffs), "max": max(diffs), "pooled_minus_sft": diff_ci(group_mean[group][m][ids] - sft[m][ids])}
            out["references"].append(cell)
    behaviour_groups = {"sft": ["sft"], **{f"es-{g}": [f"es-{g}"] for g in GRADIENTS if f"es-{g}" in complete}, **{n: labels for n, labels in groups.items() if labels}}
    out["behaviour"] = {}
    for group, labels in behaviour_groups.items():
        out["behaviour"][group] = {name: {**{x: statistics.fmean(measures[label][name][x] for label in labels) for x in MEASURES},
                                          "feasible_rate": statistics.fmean(float(per_prompt[label]["feasible_rate"][ids].mean()) for label in labels),
                                          "improving_prompts": statistics.fmean(float(per_prompt[label]["improving_prompts"][ids].mean()) for label in labels)}
                                   for name, ids in blocks.items()}
    return out


# ---------------------------------------------------------------- report


def ci(c: dict, scale: float, digits: int) -> str:
    star = "*" if c["low"] > 0 or c["high"] < 0 else ""
    return f"{scale * c['mean']:+.{digits}f} [{scale * c['low']:+.{digits}f}, {scale * c['high']:+.{digits}f}]{star}"


def span(values, digits=4) -> str:
    values = list(values)
    return f"{values[0]:.{digits}f}" if len(values) == 1 else f"{statistics.fmean(values):.{digits}f} ({min(values):.{digits}f} to {max(values):.{digits}f})"


def render_report(result: dict) -> str:
    s, a = result["setup"], result["analysis"]
    lines = [
        "# Rank-scaling gradient transfer: one update, in-batch against transfer (exploratory)", "",
        f"Adapter `{result['adapter']['run']}/{result['adapter']['weights']}` (SHA-256 `{result['adapter']['sha256'][:16]}`), float32, unchanged. Rank scaling: `lora_B = lora_B_SFT * (1 + z)`,",
        f"`lora_A` frozen. Gradient estimates are rebuilt from the stored Phase 4 observations (`{result['source']['dir']}`): rank scaling at sigma = {s['sigma']:g},",
        f"{result['source']['directions']} antithetic directions, decoding seeds {result['source']['decoding_seeds']}, reward: mean positive improvement. Written by `scripts/rank_gradient_transfer.py`.", "",
        "- **Estimates:** `A` from block A (prompts " + f"{s['blocks']['A'][0]} to {s['blocks']['A'][-1]}), `B` from block B ({s['blocks']['B'][0]} to {s['blocks']['B'][-1]}), `AB` from both. Block C ({s['blocks']['C'][0]} to {s['blocks']['C'][-1]}) was used for no estimate.",
        f"- **Update:** `z = eta * g / rms(g)`, one scalar for the whole vector, eta = {s['eta']:.4f}: {s['eta_derivation']}.",
        f"- **Controls:** the unchanged adapter; {s['random_updates']} random Gaussian `z` of the same size; {s['permutations']} permuted-reward updates per estimate (the same differences on the wrong directions).",
        f"- **Evaluation:** all {len(s['prompt_ids'])} ES training prompts, {s['num_samples']} candidates each, T = {s['temperature']}, decoding seeds {s['decoding_seeds']} (not used before), identical for every model.",
        "- **In-batch** means the block an estimate was built from, evaluated under new decoding seeds. **Transfer** means prompts that estimate never saw.",
        "- The confirmatory prompts and the development prompts are not used.", "",
    ]
    if a["complete"]:
        lines.append(f"**Complete:** all {a['models_expected']} models were evaluated under every decoding seed; the oracle cap was not reached.")
    else:
        lines += [f"**INCOMPLETE** ({result['stopped'] or 'evaluations missing'}): {a['models_complete']} of {a['models_expected']} models are complete. Incomplete and excluded: {', '.join(a['incomplete_models'])}.",
                  f"Group sizes actually compared: {a.get('group_sizes')}. Comparisons against a group use only its complete models."]
    if "skipped" in a:
        return "\n".join(lines + ["", f"No analysis: {a['skipped']}."]) + "\n"
    lines += ["", "Differences are per prompt, averaged over the decoding seeds, with 95% bootstrap intervals over the prompts of the block; `*` marks an interval that excludes zero.",
              f"There are {3 * len(a['es'])} such comparisons for the ES updates alone and no correction for multiplicity; nothing is replicated.", ""]

    lines += ["## Updates", "",
              "`z` RMS is exact and equal for every model. \"B A change\" is the relative change of the effective low-rank update over all layers; \"lora_B change\" and \"all parameters\"",
              "are the norm of the parameter change over the norm of the SFT `lora_B` and of the whole adapter. Gains are the factors `1 + z` applied to the rank components.", "",
              "| Model | z RMS | B A change | Largest single-layer B A change | lora_B change | All parameters | Gains 1 + z: min to max | Cosine of z with all-ones | Validation loss |", "|---|---|---|---|---|---|---|---|---|"]
    models = result["models"]
    groups = [(m["label"], [m]) for m in models if m["kind"] == "es"]
    groups += [(f"permuted-{g} ({s['permutations']})", [m for m in models if m["kind"] == "permuted" and m["gradient"] == g]) for g in GRADIENTS]
    groups += [(f"random ({s['random_updates']})", [m for m in models if m["kind"] == "random"])]
    for name, ms in groups:
        lines.append(f"| {name} | {ms[0]['z_rms']:.4f} | {span(m['relative_update_change'] for m in ms)} | {span(m['largest_layer_update_change'] for m in ms)} | {span(m['relative_lora_b_change'] for m in ms)} | "
                     f"{span(m['relative_parameter_change'] for m in ms)} | {min(m['gain_min'] for m in ms):.2f} to {max(m['gain_max'] for m in ms):.2f} | {span((m['cosine_with_all_ones'] for m in ms), 2)} | {span(m['val_loss'] for m in ms)} |")
    sft_model = next(m for m in models if m["kind"] == "sft")
    lines += ["", f"Unchanged adapter: validation loss {sft_model['val_loss']:.4f}.", "",
              "## Estimates", "", "| Estimate | RMS of D x1000 | Correlation of D between the two estimation seeds | Cosine with A | with B | with AB |", "|---|---|---|---|---|---|"]
    for g in result["gradients"]:
        lines.append(f"| {g['name']} | {1000 * g['rms_d']:.3f} | {g['correlation_between_seeds']:+.2f} | " + " | ".join(f"{g['cosines'][o]:+.2f}" for o in GRADIENTS) + " |")

    lines += ["", "## Unchanged adapter on the evaluation seeds", "", "| Block | Prompts | Mean positive improvement x1000 | Best-of-four x1000 | Feasible % | Prompts with an improvement % | Parse % | Copies % | Distinct outputs per prompt |", "|---|---|---|---|---|---|---|---|---|"]
    for name, ids in s["blocks"].items():
        x = a["sft"][name]
        lines.append(f"| {name} | {len(ids)} | {1000 * x['mean_positive_improvement']:.3f} | {1000 * x['best_of_k']:.3f} | {100 * x['feasible_rate']:.1f} | {100 * x['improving_prompts']:.1f} | {100 * x['parse_rate']:.1f} | {100 * x['copy_rate']:.1f} | {x['unique_per_prompt']:.2f} |")

    n_random, n_perm = a["group_sizes"]["random"], s["permutations"]
    for m, (title, f, unit, dg) in METRICS.items():
        role = " (primary training reward)" if m == PRIMARY else ""
        lines += ["", f"## {title}{role}, {unit}", "",
                  f"| Estimate | Evaluated on | Role | ES update minus unchanged adapter | minus mean of the {n_random} random updates | Random updates beaten | minus mean of its {n_perm} permuted updates | Permuted beaten |", "|---|---|---|---|---|---|---|---|"]
        for e in a["es"]:
            c = e["metrics"][m]
            vs_random = f"{ci(c['minus_mean_random'], f, dg)} | {c['random_beaten']}/{n_random}" if "minus_mean_random" in c else "n/a | n/a"
            vs_permuted = f"{ci(c['minus_mean_permuted'], f, dg)} | {c['permuted_beaten']}/{a['group_sizes']['permuted-' + e['gradient']]}" if "minus_mean_permuted" in c else "n/a | n/a"
            lines.append(f"| {e['gradient']} | block {e['block']} | **{e['role']}** | {ci(c['minus_sft'], f, dg)} | {vs_random} | {vs_permuted} |")
        lines += ["", "Controls, each minus the unchanged adapter:", "", "| Control | Block | Mean over the group (min to max) | Group mean per prompt [95%] |", "|---|---|---|---|"]
        for r in a["references"]:
            c = r["metrics"][m]
            lines.append(f"| {r['group']} ({r['models']}) | {r['block']} | {f * c['mean_minus_sft']:+.{dg}f} ({f * c['min']:+.{dg}f} to {f * c['max']:+.{dg}f}) | {ci(c['pooled_minus_sft'], f, dg)} |")

    lines += ["", "## Primary reward: by decoding seed and by prompt", "",
              "ES update against the unchanged adapter, x1000. \"Without the largest prompt\" drops the one prompt with the largest absolute difference and averages the rest.", "",
              "| Estimate | Evaluated on | Role | Minus unchanged adapter, by evaluation seed | Minus mean random, by evaluation seed | Prompts better / same / worse | Largest single prompt: difference (share of absolute differences) | Minus unchanged adapter without the largest prompt |",
              "|---|---|---|---|---|---|---|---|"]
    for e in a["es"]:
        d = e["detail"]
        lp = d["largest_prompt"]
        share = f"{100 * lp['share_of_absolute_differences']:.0f}%" if lp["share_of_absolute_differences"] is not None else "n/a"
        by_random = ", ".join(f"{1000 * x:+.3f}" for x in d["per_seed_minus_mean_random"]) if d["per_seed_minus_mean_random"] else "n/a"
        lines.append(f"| {e['gradient']} | block {e['block']} | **{e['role']}** | " + ", ".join(f"{1000 * x:+.3f}" for x in d["per_seed_minus_sft"]) + f" | {by_random} | "
                     f"{' / '.join(str(x) for x in d['prompts_better_same_worse'])} | prompt {lp['prompt_id']}: {1000 * lp['difference']:+.2f} ({share}) | {1000 * d['minus_sft_without_largest_prompt']:+.3f} |")

    lines += ["", "## Copying, diversity and parsing", "",
              "Means over the decoding seeds (and over the models of a control group). Rates are over all candidates. \"Same as SFT\" is the share of the unchanged adapter's parsed",
              "outputs reproduced under the same decoding seed.", "",
              "| Model | Block | Parse % | Feasible % | Copies of the prompt % | Distinct outputs per prompt (of 4) | Hamming distance to the prompt | Same as SFT % | Prompts with an improvement % |", "|---|---|---|---|---|---|---|---|---|"]
    for group, per_block in a["behaviour"].items():
        for name in list(s["blocks"]) + ["all"]:
            x = per_block[name]
            lines.append(f"| {group} | {name} | {100 * x['parse_rate']:.1f} | {100 * x['feasible_rate']:.1f} | {100 * x['copy_rate']:.1f} | {x['unique_per_prompt']:.2f} | {x['mean_hamming_to_prompt']:.2f} | "
                         f"{100 * x['identical_to_reference']:.1f} | {100 * x['improving_prompts']:.1f} |")

    c, o, k = result["cost"], result["oracle"], result["checks"]
    lines += ["", "## Cost and checks", "",
              f"- {c['models']} models, {c['evaluations']} evaluations, {c['candidates']:,} generated candidates; `gpu_seconds` (generation) {c['gpu_seconds']:.0f} on {c['gpu']}.",
              f"- Oracle (`{o['experiment_id']}`, fingerprint `{o['config_fingerprint']}`): `oracle_calls_total` {o['oracle_calls_total']:,}, **`oracle_calls_unique` {o['oracle_calls_unique']:,}**, `cache_hits` {o['cache_hits']:,}; cap {o['budget']:,} distinct evaluations.",
              f"- Adapter restored bit for bit after every model: {k['restored_after_every_model']}. `lora_A` unchanged: {k['lora_a_unchanged']}. Base weights unchanged (SHA-256): {k['base_weights_unchanged']}.",
              f"- Adapter file hash unchanged: {k['adapter_file_unchanged']}. Validation loss after the run equals the one before: {k['validation_loss_unchanged']}. Evaluation seeds differ from the estimation seeds: {k['fresh_decoding_seeds']}."]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- run


def main() -> int:
    args = parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    evals_path = out_dir / "evals.jsonl"
    source = json.loads((args.source_dir / "phase4.json").read_text())
    prompts_dir = ROOT / "data" / "es" / source["prompts"]["name"]
    if "confirmatory" in source["prompts"]["name"] or sha256(prompts_dir / "prompts.jsonl") != source["prompts"]["sha256"]:
        raise SystemExit("the prompts are not the ES training prompts the source run used")
    prompts = read_jsonl(prompts_dir / "prompts.jsonl")[: args.num_prompts]
    if args.analyze_only:
        result = json.loads((out_dir / "transfer.json").read_text())
        result["analysis"] = analyze(read_jsonl(evals_path), result["models"], prompts, result["setup"])
        (out_dir / "transfer.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        (out_dir / "report.md").write_text(render_report(result))
        return 0
    if evals_path.exists() and not args.resume:
        raise SystemExit(f"{out_dir} already holds a run; use --resume or a new folder")
    if not source["analysis"]["completeness"]["complete"]:
        raise SystemExit("the source run is incomplete")
    ss = source["setup"]
    cell = next((c for c in ss["cells"] if c["name"] == "rank" and abs(c["sigma"] - args.sigma) < 1e-12), None)
    if cell is None:
        raise SystemExit(f"the source run has no rank-scaling cell at sigma {args.sigma}")
    used_before = set(ss["decoding_seeds"]) | set(ss["reference_seeds"])
    if set(args.decoding_seeds) & used_before:
        raise SystemExit("the evaluation decoding seeds were used for the estimates")
    blocks = {name: list(ids) for name, ids in ss["blocks"].items()}
    in_estimates = {i for ids in blocks.values() for i in ids}
    blocks["C"] = [p["prompt_id"] for p in prompts if p["prompt_id"] not in in_estimates]
    if [p["prompt_id"] for p in prompts] != list(range(len(prompts))) or not blocks["C"]:
        raise SystemExit("unexpected prompt ids")
    development = {tuple(r["sequence"]) for r in read_jsonl(SFT_DATASET / "eval_prompts.jsonl")}
    if any(tuple(p["sequence"]) in development for p in prompts):
        raise SystemExit("an evaluation prompt is a development prompt")

    adapter_dir = ROOT / "checkpoints" / "sft" / source["adapter"]["run"] / source["adapter"]["weights"]
    adapter_hash = file_sha256(weights_file(adapter_dir))
    if adapter_hash != source["adapter"]["sha256"]:
        raise SystemExit("the adapter is not the one the source run perturbed")
    cfg = json.loads((adapter_dir.parent / "run.json").read_text())["config"]
    device = default_device()
    tokenizer = load_tokenizer(cfg["model_name"], cfg["revision"])
    model = load_trained(adapter_dir, cfg).to(device).eval()
    base_digest = base_weights_digest(model)
    val_examples = encode_records(tokenizer, read_jsonl(SFT_DATASET / "val.jsonl"), None)
    val_loss_before = evaluate_loss(model, val_examples, tokenizer.pad_token_id)
    par = RankScaling(model)
    if par.dim != cell["dim"]:
        raise SystemExit("the adapter's rank components do not match the source run")

    # ---- estimates
    n = ss["directions"]
    eps = np.stack([sample_z(par.dim, cell["direction_seed_start"] + i).numpy() for i in range(n)])
    train_fitness = np.array([prompts[i]["fitness"] for i in ss["prompt_ids"]])
    diffs = training_differences(args.source_dir, source, cell["cell"], train_fitness)
    gradient = {g: (diffs[g]["d"][:, None] * eps).sum(axis=0) / (2 * cell["sigma"] * n) for g in GRADIENTS}
    calibration = json.loads(CALIBRATION.read_text())
    reference = next(x for x in calibration["norms"] if x["name"] == "rank" and abs(x["target"] - 0.15) < 1e-9)
    eta = args.target_update_change * reference["sigma"] / reference["target"]
    derivation = (f"the calibrated sigma for a B A change of {reference['target']:g} ({reference['sigma']:.4f}) times {args.target_update_change:g} / {reference['target']:g}; "
                  f"for rank scaling the B A change is linear in `z`, so a Gaussian `z` of this size changes B A by about {args.target_update_change:g}")
    perms = derangements(n, args.permutations, args.permutation_seed)
    ones = np.ones(par.dim) / np.sqrt(par.dim)

    def scaled(direction: np.ndarray) -> np.ndarray:
        return eta * direction / rms(direction)

    specs: list[tuple[dict, np.ndarray | None]] = [({"label": "sft", "kind": "sft", "gradient": None, "index": None}, None)]
    for g in GRADIENTS:
        specs.append(({"label": f"es-{g}", "kind": "es", "gradient": g, "index": None}, scaled(gradient[g])))
    for g in GRADIENTS:
        for j, perm in enumerate(perms):
            d = diffs[g]["d"][perm]
            specs.append(({"label": f"permuted-{g}-{j}", "kind": "permuted", "gradient": g, "index": j}, scaled((d[:, None] * eps).sum(axis=0))))
    for j in range(args.random_updates):
        specs.append(({"label": f"random-{j}", "kind": "random", "gradient": None, "index": j}, scaled(sample_z(par.dim, args.random_seed_start + j).numpy())))

    setup = {
        "sigma": cell["sigma"], "source_cell": cell["cell"], "eta": eta, "eta_derivation": derivation, "target_update_change": args.target_update_change,
        "permutations": args.permutations, "permutation_seed": args.permutation_seed, "permutation_list": perms, "random_updates": args.random_updates,
        "random_seed_start": args.random_seed_start, "blocks": blocks, "prompt_ids": [p["prompt_id"] for p in prompts], "num_samples": ss["num_samples"],
        "temperature": ss["temperature"], "decoding_seeds": args.decoding_seeds, "batch_prompts": args.batch_prompts, "max_new_tokens": ss["max_new_tokens"],
        "top_p": 1.0, "top_k": 0, "precision": "float32", "bootstrap_resamples": args.bootstrap_resamples, "training_reward": PRIMARY,
        "update": "z = eta * g / rms(g), rms over all rank components (one scalar); lora_B = lora_B_SFT * (1 + z)", "budget": args.budget,
    }
    config = {
        "purpose": "es_rank_scaling_gradient_transfer", "instance_id": load_f2().instance_id,
        "checkpoint": {"base_model": cfg["model_name"], "revision": cfg["revision"], "run": adapter_dir.parent.name, "weights": adapter_dir.name, "sha256": adapter_hash, "lora": cfg["lora"]},
        "algorithm": {"name": "one antithetic ES update in the rank-scaling parameterization from stored observations, with controls",
                      "parameterization": par.describe(), **{key: setup[key] for key in ("sigma", "eta", "target_update_change", "permutations", "random_updates", "update", "num_samples", "temperature", "precision")},
                      "gradients": {g: GRADIENTS[g] for g in GRADIENTS}, "blocks": {b: [ids[0], ids[-1]] for b, ids in blocks.items()},
                      "source": {"experiment_id": source["oracle"]["experiment_id"], "config_fingerprint": source["oracle"]["config_fingerprint"]}},
        "seeds": {"directions": cell["direction_seed_start"], "estimation_decoding": ss["decoding_seeds"], "decoding": args.decoding_seeds,
                  "random_updates": [args.random_seed_start, args.random_seed_start + args.random_updates - 1], "permutation": args.permutation_seed},
        "reward": {"infeasible_reward": -1.0, "training": PRIMARY, "reported": list(METRICS)},
        "initial_dataset": {"sft": cfg.get("dataset", SFT_DATASET.name), "es_prompts": source["prompts"]["name"], "es_prompts_sha256": source["prompts"]["sha256"]},
    }
    oracle = TrackedOracle(load_f2(), budget=args.budget, ledger_path=out_dir / "ledger.jsonl", resume=args.resume,
                           experiment_id=f"m4b-rank-gradient-transfer-{adapter_dir.parent.name}-{adapter_dir.name}", config=config)
    done = {(r["label"], r["decoding_seed"]) for r in read_jsonl(evals_path)} if evals_path.exists() else set()
    texts_in = [p["prompt"] for p in prompts]
    k = setup["num_samples"]
    decoding = DecodingConfig(num_candidates=k, temperature=setup["temperature"], max_new_tokens=setup["max_new_tokens"], batch_prompts=args.batch_prompts)
    generate_parsed(model, tokenizer, texts_in[:4], k=k, temperature=1.0, seed=0, batch_prompts=4, max_new_tokens=8)  # warm-up

    models, restored, a_unchanged, stopped = [], True, True, None
    started_all = time.perf_counter()
    with evals_path.open("a") as log:
        for spec, z in specs:
            if z is not None:
                par.set(torch.from_numpy(z))
            a_unchanged = a_unchanged and all(torch.equal(p.detach(), par.reference[name]) for name, p in par.params.items() if "lora_A" in name)
            change = par.relative_change(by_layer=True)
            zz = z if z is not None else np.zeros(par.dim)
            models.append({**spec, "z_rms": rms(zz), "z_norm": float(np.linalg.norm(zz)), "gain_min": float(1 + zz.min()), "gain_max": float(1 + zz.max()),
                           "relative_update_change": change["update"], "largest_layer_update_change": max(change["update_by_layer"]), "relative_lora_b_change": change["parameters_lora_B"],
                           "relative_parameter_change": change["parameters"], "cosine_with_all_ones": float(zz @ ones / np.linalg.norm(zz)) if z is not None else 0.0,
                           "cosine_with_estimates": {g: cos(zz, gradient[g]) for g in GRADIENTS} if z is not None else None,
                           "val_loss": evaluate_loss(model, val_examples, tokenizer.pad_token_id)})
            for seed in args.decoding_seeds:
                if stopped or (spec["label"], seed) in done:
                    continue
                try:
                    result = evaluate_model(model, tokenizer, prompts, decoding, seed, oracle, context={"label": spec["label"], "seed": seed})
                except OracleBudgetExceeded as err:
                    stopped = f"oracle query cap reached at {spec['label']}, decoding seed {seed}: {err}"
                    continue
                log.write(json.dumps({"label": spec["label"], "decoding_seed": seed, **result.to_row()}) + "\n")
                log.flush()
            par.restore()
            restored = restored and par.is_restored()
    if stopped:
        print(f"STOPPED: {stopped}", flush=True)
    val_loss_after = evaluate_loss(model, val_examples, tokenizer.pad_token_id)

    rows = read_jsonl(evals_path)
    result = {
        "adapter": {"run": adapter_dir.parent.name, "weights": adapter_dir.name, "sha256": adapter_hash, "base_model": cfg["model_name"], "revision": cfg["revision"]},
        "source": {"dir": str(args.source_dir.resolve().relative_to(ROOT)), "experiment_id": source["oracle"]["experiment_id"], "cell": cell["cell"], "directions": n,
                   "decoding_seeds": ss["decoding_seeds"], "direction_seed_start": cell["direction_seed_start"]},
        "prompts": {"name": source["prompts"]["name"], "sha256": source["prompts"]["sha256"]},
        "setup": setup, "stopped": stopped, "models": models,
        "gradients": [{"name": g, "blocks": GRADIENTS[g], "d": diffs[g]["d"].tolist(), "rms_d": rms(diffs[g]["d"]), "correlation_between_seeds": diffs[g]["correlation_between_seeds"],
                       "cosines": {o: cos(gradient[g], gradient[o]) for o in GRADIENTS}, "cosine_with_all_ones": cos(gradient[g], ones)} for g in GRADIENTS],
        "unperturbed_validation_loss": val_loss_before, "analysis": analyze(rows, models, prompts, setup),
        "cost": {"models": len(specs), "evaluations": len(rows), "candidates": len(rows) * len(prompts) * k, "gpu_seconds": round(sum(r["seconds"] for r in rows), 1),
                 "wall_seconds": round(time.perf_counter() - started_all, 1), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"},
        "oracle": {**oracle.counters(), "budget": args.budget, "experiment_id": oracle.experiment_id, "config_fingerprint": oracle.config_fingerprint},
        "checks": {"restored_after_every_model": restored, "lora_a_unchanged": a_unchanged, "base_weights_unchanged": base_weights_digest(model) == base_digest,
                   "adapter_file_unchanged": file_sha256(weights_file(adapter_dir)) == adapter_hash, "validation_loss_unchanged": val_loss_after == val_loss_before,
                   "fresh_decoding_seeds": not (set(args.decoding_seeds) & used_before)},
        "git": git_state(), "packages": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft", "numpy")},
        "environment": env_info.collect(), "command": " ".join(sys.argv),
    }
    (out_dir / "transfer.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (out_dir / "report.md").write_text(render_report(result))
    print(f"wrote {out_dir / 'report.md'}; complete: {result['analysis']['complete']}; oracle {oracle.counters()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
