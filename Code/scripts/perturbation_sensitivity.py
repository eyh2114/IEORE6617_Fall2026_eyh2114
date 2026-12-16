#!/usr/bin/env python
"""M4A: how the SFT adapter's generations respond to Gaussian perturbations of its parameters.

    python scripts/perturbation_sensitivity.py --out-dir results/es/sensitivity-160m-step98
    python scripts/perturbation_sensitivity.py --out-dir ... --resume          # continue an interrupted run
    python scripts/perturbation_sensitivity.py --out-dir ... --analyze-only    # rebuild the report from evals.jsonl

No parameter is updated: this measures, it does not optimize. For every
relative scale ``rho`` and every direction (a seeded standard normal draw over
all adapter tensors) the adapter is set to ``theta + rho * unit * eps`` and to
``theta - rho * unit * eps`` (an antithetic pair), and each of the two models
generates from the same ES training prompts at each temperature and decoding
seed. ``unit`` is defined by the mode, see ``llome_es.es.perturb``. The same
directions are used at every scale and in both modes.

Common random numbers: the sampling seed is set immediately before every
generation call and the batch is identical, so the plus model, the minus model
and the unperturbed model draw from the same random numbers for a given
decoding seed.

Decoding noise is measured by generating from the unperturbed adapter under
``--baseline-seeds`` different decoding seeds.

The prompts are the ES training prompts (``data/es/``), never the SFT
development prompts. The adapter file is only read; after every direction the
in-memory adapter is restored and checked bit for bit.

All parsed outputs are scored through one ``TrackedOracle`` (own experiment id,
ledger, hard budget). Every evaluation goes through
``llome_es.es.evaluator.evaluate_model``. Writes ``sensitivity.json`` and
``report.md`` (committed) and ``evals.jsonl`` and ``ledger.jsonl`` (not
committed). Rows of ``evals.jsonl`` written from 2026-12-02 on also hold the
raw text of the candidates that did not parse (``text``, ``text_kept``).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_sft_checkpoints import git_state, read_jsonl, sha256  # noqa: E402
from llome_es import env_info  # noqa: E402
from llome_es.es.evaluator import DecodingConfig, evaluate_model  # noqa: E402
from llome_es.es.perturb import Perturber, adapter_parameters, parameter_report, sample_noise  # noqa: E402
from llome_es.es.rewards import FORMULATIONS  # noqa: E402
from llome_es.es.statistics import pair_statistics  # noqa: E402
from llome_es.oracle import TrackedOracle, load_f2  # noqa: E402
from llome_es.sft.evaluation import Generation, compute_metrics  # noqa: E402
from llome_es.sft.modeling import default_device, generate_completions, load_tokenizer, load_trained  # noqa: E402
from llome_es.sft.training import encode_records, evaluate_loss, file_sha256, weights_file  # noqa: E402

DEFAULT_ADAPTER = ROOT / "checkpoints" / "sft" / "pilot-r16-lr1e-4-seed0" / "adapter_final"
DEFAULT_PROMPTS = ROOT / "data" / "es" / "f2_seed50494-prompts-seeds2000000-n256-v1"
SFT_DATASET = ROOT / "data" / "sft" / "f2_seed50494-n1000-g10-ga50494-init50494-v1"
BEHAVIOUR = {
    "parse_rate": "Parse",
    "feasible_rate": "Feasible",
    "improvement_rate": "Improved",
    "prompts_with_an_improvement_rate": "Prompts improved",
    "copy_rate": "Copies",
    "unique_outputs_per_generation": "Unique outputs",
}
REWARD_TITLES = {
    "raw_fitness": "Raw fitness (invalid counted as 0)",
    "positive_improvement": "Positive improvement, max(0, output - input) (invalid counted as 0)",
    "feasibility_aware_penalty_1": "Feasibility-aware: fitness, or -1 when invalid",
    "feasibility_aware_penalty_0.05": "Feasibility-aware: fitness, or -0.05 when invalid",
    "feasible_rate": "Feasible rate alone (for reference)",
    "mean_fitness_of_feasible": "Mean fitness of the feasible outputs only (for reference; ignores how many are feasible)",
}
CONDITIONAL = "mean_fitness_of_feasible"
BEST_OF_K = "best_of_k_improvement"
REWARD_TITLES[BEST_OF_K] = "Best-of-K improvement, R_K(x) = max(0, best feasible output - input), mean over prompts"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER)
    p.add_argument("--prompts-dir", type=Path, default=DEFAULT_PROMPTS)
    p.add_argument("--num-prompts", type=int, default=64)
    p.add_argument("--num-samples", type=int, default=4)
    p.add_argument("--per-tensor-scales", type=float, nargs="*", default=[0.03, 0.1, 0.3, 0.6, 1.0])
    p.add_argument("--global-scales", type=float, nargs="*", default=[0.01, 0.03, 0.1, 0.2, 0.3])
    p.add_argument("--pairs", type=int, default=12, help="antithetic pairs (directions) per scale")
    p.add_argument("--noise-seed-start", type=int, default=1000, help="direction k uses noise seed start + k")
    p.add_argument("--temperatures", type=float, nargs="+", default=[0.2, 0.4])
    p.add_argument("--decoding-seeds", type=int, nargs="+", default=[0, 1], help="decoding seeds for perturbed models")
    p.add_argument("--baseline-seeds", type=int, default=16, help="decoding seeds 0..n-1 for the unperturbed model")
    p.add_argument("--max-new-tokens", type=int, default=80)
    p.add_argument("--budget", type=int, default=250_000, help="hard cap on distinct oracle evaluations")
    p.add_argument("--subset-prompts", type=int, default=16, help="also report rewards on the first this-many prompts")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--analyze-only", action="store_true")
    return p.parse_args()


def key_of(row: dict) -> tuple:
    return (row["mode"], row["rho"], row["pair"], row["sign"], row["temperature"], row["decoding_seed"])


# ---------------------------------------------------------------- analysis


def reward_matrix(row: dict, prompt_fitness: list[float], k: int, reward) -> np.ndarray:
    """(prompts, samples) rewards of one evaluation."""
    values = [reward(prompt_fitness[j // k], f) for j, f in enumerate(row["fitness"])]
    return np.asarray(values, dtype=float).reshape(len(prompt_fitness), k)


def behaviour(row: dict, prompts: list[dict], k: int) -> dict:
    gens = []
    for j, (seq, f) in enumerate(zip(row["parsed"], row["fitness"])):
        p = prompts[j // k]
        # The stored rows do not hold the raw text of every candidate, so it is passed as not available
        # (None), never as an empty string: none of the metrics used below reads it.
        gens.append(Generation(p["prompt_id"], tuple(p["sequence"]), p["fitness"], None, tuple(seq) if seq is not None else None, f))
    m = compute_metrics(gens)
    out = {name: m[name] for name in BEHAVIOUR}
    out["distinct_feasible_non_copies_per_prompt"] = m["mean_distinct_feasible_non_copies_per_prompt"]
    out["mean_hamming_to_prompt"] = m["hamming"]["mean"]
    out["mean_best_improvement_with_fallback"] = m["mean_best_improvement_with_fallback"]
    return out


def mean_sd(values) -> dict:
    values = [float(v) for v in values if v is not None]
    return {"mean": statistics.fmean(values), "sd": statistics.stdev(values) if len(values) > 1 else 0.0, "min": min(values), "max": max(values), "n": len(values)}


def analyze(rows: list[dict], prompts: list[dict], setup: dict) -> dict:
    k, seeds, temps = setup["num_samples"], setup["decoding_seeds"], setup["temperatures"]
    fitness = [p["fitness"] for p in prompts]
    index = {key_of(r): r for r in rows}
    subset = setup["subset_prompts"]

    def F(row, name, n=None):
        if name == CONDITIONAL:  # mean fitness of the feasible outputs: not a per-candidate mean
            values = [f for f in row["fitness"][: None if n is None else n * k] if f is not None]
            return statistics.fmean(values) if values else 0.0
        if name == BEST_OF_K:  # R_K(x) = max(0, best feasible output - input), averaged over prompts
            return float(reward_matrix(row, fitness, k, FORMULATIONS["positive_improvement"])[:n].max(axis=1).mean())
        return float(reward_matrix(row, fitness, k, FORMULATIONS[name])[:n].mean())

    names = [*FORMULATIONS, CONDITIONAL, BEST_OF_K]

    baseline = {}
    for t in temps:
        base_rows = [index[("none", 0.0, -1, 0, t, s)] for s in range(setup["baseline_seeds"])]
        stats = [behaviour(r, prompts, k) for r in base_rows]
        baseline[str(t)] = {
            "decoding_seeds": len(base_rows),
            "behaviour": {name: mean_sd([s[name] for s in stats]) for name in stats[0]},
            "reward": {name: mean_sd([F(r, name) for r in base_rows]) for name in names},
            f"reward_first_{subset}_prompts": {name: mean_sd([F(r, name, subset) for r in base_rows]) for name in names},
            "outputs_identical_between_two_seeds": statistics.fmean(
                sum(x is not None and x == y for x, y in zip(base_rows[i]["parsed"], base_rows[i + 1]["parsed"])) / sum(y is not None for y in base_rows[i + 1]["parsed"])
                for i in range(0, len(base_rows) - 1, 2)),
        }

    sweep = []
    for mode, scales in setup["scales"].items():
        for rho in scales:
            models = {}
            for r in rows:
                if r["mode"] == mode and r["rho"] == rho:
                    models[(r["pair"], r["sign"])] = (r["val_loss"], r["relative_change"])
            entry = {
                "mode": mode, "rho": rho,
                "relative_parameter_change": statistics.fmean(c["parameters"] for _, c in models.values()),
                "relative_update_change": statistics.fmean(c["update"] for _, c in models.values()),
                "validation_loss": mean_sd([v for v, _ in models.values()]),
                "temperatures": {},
            }
            for t in temps:
                group = [r for r in rows if r["mode"] == mode and r["rho"] == rho and r["temperature"] == t]
                stats = [behaviour(r, prompts, k) for r in group]
                same = []
                for r in group:
                    ref = index[("none", 0.0, -1, 0, t, r["decoding_seed"])]["parsed"]
                    same.append(sum(x is not None and x == y for x, y in zip(r["parsed"], ref)) / sum(y is not None for y in ref))
                cell = {
                    "evaluations": len(group),
                    "behaviour": {name: mean_sd([s[name] for s in stats]) for name in stats[0]},
                    "outputs_identical_to_unperturbed_same_seed": statistics.fmean(same),
                    "reward": {}, f"reward_first_{subset}_prompts": {},
                }
                for n, label in ((None, "reward"), (subset, f"reward_first_{subset}_prompts")):
                    differences = {}
                    for name in names:
                        plus = np.array([[F(index[(mode, rho, i, +1, t, s)], name, n) for s in seeds] for i in range(setup["pairs"])])
                        minus = np.array([[F(index[(mode, rho, i, -1, t, s)], name, n) for s in seeds] for i in range(setup["pairs"])])
                        base = np.array([F(index[("none", 0.0, -1, 0, t, s)], name, n) for s in seeds])
                        stats_ = pair_statistics(plus, minus, base)
                        # Noise of D against the noise of a difference of two independent-seed evaluations
                        # of the unperturbed model (twice its variance over the baseline decoding seeds).
                        reference = 2 * baseline[str(t)][label][name]["sd"] ** 2
                        stats_["noise_ratio_to_independent_unperturbed"] = stats_["noise_variance"] / reference if reference > 0 else None
                        differences[name] = (plus - minus).ravel()
                        cell[label][name] = stats_
                    for name in ("raw_fitness", "positive_improvement", CONDITIONAL, BEST_OF_K):
                        x, y = differences[name], differences["feasible_rate"]
                        cell[label][name]["correlation_of_difference_with_feasible_rate_difference"] = (
                            float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else None)
                entry["temperatures"][str(t)] = cell
            sweep.append(entry)
    return {"baseline": baseline, "sweep": sweep}


# ---------------------------------------------------------------- report


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}"


def render_report(result: dict) -> str:
    s, a, par = result["setup"], result["analysis"], result["parameters"]
    temps = [str(t) for t in s["temperatures"]]
    n_candidates = s["num_prompts"] * s["num_samples"]
    lines = [
        "# M4A: perturbation sensitivity of the SFT adapter", "",
        f"Adapter `{result['adapter']['run']}/{result['adapter']['weights']}` (SHA-256 `{result['adapter']['sha256'][:16]}`) on `{result['adapter']['base_model']}`, float32.",
        f"Prompts: the first {s['num_prompts']} ES training prompts of `{result['prompts']['name']}`, {s['num_samples']} sampled candidates each",
        f"({n_candidates} candidates per evaluation), top_p 1.0, no top-k, up to {s['max_new_tokens']} new tokens. No parameter is updated.",
        "Written by `scripts/perturbation_sensitivity.py`.", "",
        "## Adapter parameters", "",
        "| Group | Tensors | Shape | Entries | Norm | RMS entry | Tensor norm, min to max |", "|---|---|---|---|---|---|---|",
    ]
    for kind, shape in (("lora_A", "16 x 768"), ("lora_B", "2304 x 16")):
        g = par["by_kind"][kind]
        lines.append(f"| {kind} | {g['tensors']} | {shape} | {g['size']:,} | {g['norm']:.3f} | {g['rms']:.5f} | {g['tensor_norm_min']:.3f} to {g['tensor_norm_max']:.3f} |")
    g = par["all"]
    lines += [f"| All | {g['tensors']} | | {g['size']:,} | {g['norm']:.3f} | {g['rms']:.5f} | {g['tensor_norm_min']:.3f} to {g['tensor_norm_max']:.3f} |", "",
              "Per layer (norm of `lora_A`, norm of `lora_B`): " + ", ".join(
                  f"{i}: {x['norm']:.2f}, {y['norm']:.3f}" for i, (x, y) in enumerate(zip(par["tensors"][0::2], par["tensors"][1::2]))) + ".", "",
              "## Design", "",
              "- A perturbation is `theta + rho * unit * eps`, `eps` standard normal. In mode `per_tensor`, `unit` is each tensor's own RMS entry,",
              "  so every tensor moves by about `rho` times its own norm. In mode `global`, `unit` is the RMS entry of the whole adapter",
              f"  ({par['all']['rms']:.5f}), the same for every tensor (isotropic noise): about {par['all']['rms'] / par['by_kind']['lora_B']['rms']:.1f} times the RMS entry of `lora_B`"
              f" and {par['all']['rms'] / par['by_kind']['lora_A']['rms']:.2f} times that of `lora_A`.",
              f"- {s['pairs']} directions, each used as an antithetic pair (plus and minus), the same directions at every scale and in both modes.",
              f"- Each perturbed model is evaluated at T = {', '.join(temps)} under decoding seeds {s['decoding_seeds']}. The seed is set before every",
              "  generation call, so plus, minus and unperturbed models share random numbers for a given seed.",
              f"- Decoding noise: the unperturbed adapter under {s['baseline_seeds']} decoding seeds.",
              "- A model's reward is the mean over all its candidates. D is reward(plus) - reward(minus) under the same decoding seed.", "",
              "## Decoding noise of the unperturbed adapter", "",
              f"Mean and standard deviation over {s['baseline_seeds']} decoding seeds, {n_candidates} candidates each.", "",
              "| Quantity | " + " | ".join(f"T = {t}: mean | sd" for t in temps) + " |", "|---|" + "---|---|" * len(temps)]
    for name, title in BEHAVIOUR.items():
        lines.append(f"| {title}, % | " + " | ".join(f"{pct(a['baseline'][t]['behaviour'][name]['mean'])} | {pct(a['baseline'][t]['behaviour'][name]['sd'], 2)}" for t in temps) + " |")
    for name, title in (("distinct_feasible_non_copies_per_prompt", "Distinct feasible non-copies per prompt"), ("mean_hamming_to_prompt", "Mean Hamming distance to the prompt (parsed outputs)")):
        lines.append(f"| {title} | " + " | ".join(f"{a['baseline'][t]['behaviour'][name]['mean']:.2f} | {a['baseline'][t]['behaviour'][name]['sd']:.3f}" for t in temps) + " |")
    for name, title in REWARD_TITLES.items():
        lines.append(f"| Reward: {title} | " + " | ".join(f"{a['baseline'][t]['reward'][name]['mean']:.5f} | {a['baseline'][t]['reward'][name]['sd']:.5f}" for t in temps) + " |")
    lines += ["", "Share of parsed outputs reproduced exactly under a different decoding seed: " + ", ".join(f"{pct(a['baseline'][t]['outputs_identical_between_two_seeds'])}% at T = {t}" for t in temps)
              + ". With the same seed the unperturbed model reproduces its outputs exactly.", "",
              "## Behaviour of perturbed models", "",
              "Means over all perturbed models at that scale (both signs, all directions, both decoding seeds). \"Same output\" is the share of",
              "the unperturbed model's parsed outputs that the perturbed model reproduces exactly under the same decoding seed. \"Update change\" is the relative change",
              "of the low-rank weight update B A. Validation loss is on the SFT validation pairs (unperturbed: "
              f"{result['unperturbed_validation_loss']:.4f}).", ""]
    for t in temps:
        lines += [f"### T = {t}", "",
                  "| Mode | rho | Update change | Validation loss, mean (max) | Parse % | Feasible % | Improved % | Prompts improved % | Copies % | Unique outputs % | Distinct feasible non-copies per prompt | Hamming to prompt | Same output % |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        b = a["baseline"][t]["behaviour"]
        lines.append("| unperturbed | 0 | 0 | " + f"{result['unperturbed_validation_loss']:.4f} | " + " | ".join(pct(b[n]["mean"]) for n in BEHAVIOUR)
                     + f" | {b['distinct_feasible_non_copies_per_prompt']['mean']:.2f} | {b['mean_hamming_to_prompt']['mean']:.2f} | 100 |")
        for e in a["sweep"]:
            c = e["temperatures"][t]
            b = c["behaviour"]
            lines.append(f"| {e['mode']} | {e['rho']:g} | {e['relative_update_change']:.2f} | {e['validation_loss']['mean']:.4f} ({e['validation_loss']['max']:.4f}) | "
                         + " | ".join(pct(b[n]["mean"]) for n in BEHAVIOUR)
                         + f" | {b['distinct_feasible_non_copies_per_prompt']['mean']:.2f} | {b['mean_hamming_to_prompt']['mean']:.2f} | {pct(c['outputs_identical_to_unperturbed_same_seed'])} |")
        lines.append("")
    lines += ["## Reward differences of antithetic pairs", "",
              "For each reward: the root-mean-square of D over directions and seeds; the decoding-noise standard deviation of D (how much D changes",
              "when only the decoding seed changes); the signal-to-noise ratio (variance of the part of D that repeats across decoding seeds, over",
              "the noise variance; an estimate from " + str(s["pairs"]) + " directions, negative values mean no detectable signal); the level change",
              "(mean reward of the pair minus the unperturbed reward under the same seed: negative means perturbing hurts on average); the",
              "noise variance of D over the variance of a difference between two evaluations of the unperturbed model under independent decoding",
              f"seeds (twice its variance over the {s['baseline_seeds']} baseline seeds; below 1: common random numbers remove noise); and the correlation, over",
              "directions and seeds, of D with the D of the feasible rate (near 1: this reward's differences are feasibility differences).", ""]
    for label, heading in (("reward", f"All {s['num_prompts']} prompts ({n_candidates} candidates per model)"),
                           (f"reward_first_{s['subset_prompts']}_prompts", f"First {s['subset_prompts']} prompts only ({s['subset_prompts'] * s['num_samples']} candidates per model)")):
        lines += [f"### {heading}", ""]
        for name, title in REWARD_TITLES.items():
            base = " ".join(f"T = {t}: {a['baseline'][t][label][name]['mean']:.5f} (sd over seeds {a['baseline'][t][label][name]['sd']:.5f})." for t in temps)
            lines += [f"**{title}.** Unperturbed reward, {base}", "",
                      "| Mode | rho | " + " | ".join(f"T = {t}: RMS D | noise sd | SNR | level change | noise vs independent seeds | corr. with feasible-rate D" for t in temps) + " |",
                      "|---|---|" + "---|---|---|---|---|---|" * len(temps)]
            for e in a["sweep"]:
                cells = []
                for t in temps:
                    r = e["temperatures"][t][label][name]
                    snr = f"{r['signal_to_noise']:.2f}" if r["signal_to_noise"] is not None else "n/a"
                    ratio = f"{r['noise_ratio_to_independent_unperturbed']:.2f}" if r["noise_ratio_to_independent_unperturbed"] is not None else "n/a"
                    corr = r.get("correlation_of_difference_with_feasible_rate_difference")
                    corr = f"{corr:+.2f}" if corr is not None else ""
                    cells.append(f"{r['rms_difference']:.5f} | {math.sqrt(r['noise_variance']):.5f} | {snr} | {r['mean_level_change_from_unperturbed']:+.5f} | {ratio} | {corr}")
                lines.append(f"| {e['mode']} | {e['rho']:g} | " + " | ".join(cells) + " |")
            lines.append("")
    c, o = result["cost"], result["oracle"]
    lines += ["## Cost", "",
              f"- Generated candidates: {c['candidates']:,} in {c['evaluations']:,} evaluations ({c['perturbed_models']} perturbed models and the unperturbed one).",
              f"- Generation time on the GPU: {c['generation_seconds']:.0f} s ({1000 * c['generation_seconds'] / c['candidates']:.2f} ms per candidate); whole run {c['wall_seconds']:.0f} s"
              f" on {c['gpu']}" + (f"; peak GPU memory {c['peak_memory_mib']:,.0f} MiB." if c["peak_memory_mib"] is not None else "."),
              f"- Oracle (`{o['experiment_id']}`, fingerprint `{o['config_fingerprint']}`): {o['oracle_calls_total']:,} submissions, **{o['oracle_calls_unique']:,} distinct evaluations**,"
              f" {o['cache_hits']:,} cache hits; budget {o['budget']:,}. Scoring the {result['prompts']['pool']} ES prompts cost {result['prompts']['oracle_calls_unique']} more, in their own ledger.",
              f"- Adapter restored bit for bit after every direction: {result['checks']['restored_after_every_direction']}. Adapter file hash unchanged: {result['checks']['adapter_file_unchanged']}."
              f" Validation loss after the run equals the one before: {result['checks']['validation_loss_unchanged']}."]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- run


def main() -> int:
    args = parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    evals_path = out_dir / "evals.jsonl"
    if args.analyze_only:
        result = json.loads((out_dir / "sensitivity.json").read_text())
        prompts = read_jsonl(args.prompts_dir / "prompts.jsonl")[: result["setup"]["num_prompts"]]
        result["analysis"] = analyze(read_jsonl(evals_path), prompts, result["setup"])
        (out_dir / "sensitivity.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        (out_dir / "report.md").write_text(render_report(result))
        return 0
    if evals_path.exists() and not args.resume:
        raise SystemExit(f"{out_dir} already holds a run; use --resume or a new folder")

    started_wall = time.perf_counter()
    manifest = json.loads((args.prompts_dir / "manifest.json").read_text())
    if sha256(args.prompts_dir / "prompts.jsonl") != manifest["files"]["prompts.jsonl"]["sha256"]:
        raise SystemExit("prompts.jsonl does not match the hash in its manifest")
    prompts = read_jsonl(args.prompts_dir / "prompts.jsonl")[: args.num_prompts]
    development = {tuple(r["sequence"]) for r in read_jsonl(SFT_DATASET / "eval_prompts.jsonl")}
    if any(tuple(p["sequence"]) in development for p in prompts):
        raise SystemExit("an ES prompt is also a development prompt")
    texts_in = [p["prompt"] for p in prompts]
    k = args.num_samples

    run = json.loads((args.adapter_dir.parent / "run.json").read_text())
    cfg = run["config"]
    adapter_hash = file_sha256(weights_file(args.adapter_dir))
    device = default_device()
    tokenizer = load_tokenizer(cfg["model_name"], cfg["revision"])
    model = load_trained(args.adapter_dir, cfg).to(device).eval()
    val_examples = encode_records(tokenizer, read_jsonl(SFT_DATASET / "val.jsonl"), None)
    val_loss_before = evaluate_loss(model, val_examples, tokenizer.pad_token_id)
    parameters = parameter_report(adapter_parameters(model))

    scales = {"per_tensor": args.per_tensor_scales, "global": args.global_scales}
    setup = {
        "num_prompts": len(prompts), "num_samples": k, "scales": scales, "pairs": args.pairs, "noise_seed_start": args.noise_seed_start,
        "temperatures": args.temperatures, "decoding_seeds": args.decoding_seeds, "baseline_seeds": args.baseline_seeds,
        "max_new_tokens": args.max_new_tokens, "top_p": 1.0, "top_k": 0, "precision": "float32", "subset_prompts": args.subset_prompts,
    }
    config = {
        "purpose": "es_perturbation_sensitivity", "instance_id": load_f2().instance_id,
        "checkpoint": {"base_model": cfg["model_name"], "revision": cfg["revision"], "run": args.adapter_dir.parent.name,
                       "weights": args.adapter_dir.name, "sha256": adapter_hash, "lora": cfg["lora"]},
        "algorithm": {"name": "gaussian antithetic perturbations, no update", **setup},
        "seeds": {"noise": [args.noise_seed_start, args.noise_seed_start + args.pairs - 1], "decoding": args.decoding_seeds},
        "reward": {"infeasible_reward": -1.0, "formulations": list(FORMULATIONS)},
        "initial_dataset": {"sft": cfg.get("dataset", SFT_DATASET.name), "es_prompts": manifest["name"], "es_prompts_sha256": manifest["files"]["prompts.jsonl"]["sha256"]},
    }
    oracle = TrackedOracle(load_f2(), budget=args.budget, ledger_path=out_dir / "ledger.jsonl", resume=args.resume,
                           experiment_id=f"m4a-sensitivity-{args.adapter_dir.parent.name}-{args.adapter_dir.name}", config=config)
    done = {key_of(r) for r in read_jsonl(evals_path)} if evals_path.exists() else set()
    log = evals_path.open("a")
    generation_seconds = 0.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    generate_completions(model, tokenizer, texts_in[:4], max_new_tokens=8, do_sample=True, temperature=1.0, num_return_sequences=k)

    def evaluate(mode, rho, pair, sign, noise_seed, val_loss, change):
        nonlocal generation_seconds
        for temperature in args.temperatures:
            decoding = DecodingConfig(num_candidates=k, temperature=temperature, max_new_tokens=args.max_new_tokens, batch_prompts=len(texts_in))
            for seed in (range(args.baseline_seeds) if sign == 0 else args.decoding_seeds):
                row = {"mode": mode, "rho": rho, "pair": pair, "sign": sign, "temperature": temperature, "decoding_seed": seed}
                if key_of(row) in done:
                    continue
                result = evaluate_model(model, tokenizer, prompts, decoding, seed, oracle,
                                        context={"mode": mode, "rho": rho, "pair": pair, "sign": sign, "temperature": temperature, "seed": seed})
                generation_seconds += result.accounting["generation_seconds"]
                row.update(noise_seed=noise_seed, val_loss=val_loss, relative_change=change, **result.to_row())
                log.write(json.dumps(row) + "\n")
                log.flush()

    evaluate("none", 0.0, -1, 0, None, val_loss_before, {"parameters": 0.0, "update": 0.0})
    restored = True
    for mode, mode_scales in scales.items():
        perturber = Perturber(model, mode)
        for rho in mode_scales:
            for pair in range(args.pairs):
                noise_seed = args.noise_seed_start + pair
                noise = sample_noise(perturber.params, noise_seed)
                for sign in (+1, -1):
                    perturber.apply(noise, sign * rho)
                    evaluate(mode, rho, pair, sign, noise_seed, evaluate_loss(model, val_examples, tokenizer.pad_token_id), perturber.relative_change())
                perturber.restore()
                restored = restored and perturber.is_restored()
            print(f"{mode} rho={rho:g} done; oracle {oracle.counters()}; generation {generation_seconds:.0f} s", flush=True)
    log.close()
    val_loss_after = evaluate_loss(model, val_examples, tokenizer.pad_token_id)

    rows = read_jsonl(evals_path)
    result = {
        "adapter": {"run": args.adapter_dir.parent.name, "weights": args.adapter_dir.name, "sha256": adapter_hash,
                    "base_model": cfg["model_name"], "revision": cfg["revision"], "lora": cfg["lora"]},
        "prompts": {"name": manifest["name"], "sha256": manifest["files"]["prompts.jsonl"]["sha256"], "pool": manifest["count"],
                    "used_prompt_ids": [p["prompt_id"] for p in prompts], "oracle_calls_unique": manifest["oracle"]["oracle_calls_unique"],
                    "mean_fitness": statistics.fmean(p["fitness"] for p in prompts)},
        "setup": setup, "parameters": parameters, "unperturbed_validation_loss": val_loss_before,
        "analysis": analyze(rows, prompts, setup),
        "cost": {
            "evaluations": len(rows), "candidates": len(rows) * len(prompts) * k,
            "perturbed_models": 2 * args.pairs * sum(len(v) for v in scales.values()),
            "generation_seconds": round(sum(r["seconds"] for r in rows), 1), "wall_seconds": round(time.perf_counter() - started_wall, 1),
            "wall_seconds_note": "of the last invocation only, if the run was resumed",
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "peak_memory_mib": round(torch.cuda.max_memory_allocated(device) / 1024**2, 1) if device.type == "cuda" else None,
        },
        "oracle": {**oracle.counters(), "budget": args.budget, "experiment_id": oracle.experiment_id, "config_fingerprint": oracle.config_fingerprint},
        "checks": {"restored_after_every_direction": restored, "adapter_file_unchanged": file_sha256(weights_file(args.adapter_dir)) == adapter_hash,
                   "validation_loss_unchanged": val_loss_after == val_loss_before},
        "git": git_state(), "packages": {n: importlib.metadata.version(n) for n in ("torch", "transformers", "peft", "numpy")},
        "environment": env_info.collect(), "command": " ".join(sys.argv),
    }
    (out_dir / "sensitivity.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (out_dir / "report.md").write_text(render_report(result))
    print(f"wrote {out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
