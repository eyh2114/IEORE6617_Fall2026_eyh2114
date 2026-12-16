#!/usr/bin/env python
"""M4A phase 2: does one ES update, built from the stored sensitivity observations, help on new prompts?

    python scripts/single_update_validation.py --out-dir results/es/single-update-160m-step98
    python scripts/single_update_validation.py --out-dir ... --resume
    python scripts/single_update_validation.py --out-dir ... --analyze-only

Exploratory. Nothing is trained in a loop: each candidate model is the SFT
adapter plus one update, evaluated and then discarded.

Gradient estimates are reconstructed from the per-tensor observations of
``perturbation_sensitivity.py`` (``--source-dir``): for each scale ``rho`` and
temperature, ``D_i`` is the antithetic reward difference of direction ``i`` on
the training block (the prompts used there), averaged over its decoding seeds,
and the estimate is ``sum_i D_i eps_i / (2 rho n)``. See ``llome_es.es.gradient``.

Models, each at update sizes ``--etas`` (exact root-mean-square size of the
update in units of each tensor's RMS entry):

- ``es``: the estimate for a training reward. ``mean_positive_improvement`` is
  the primary reward, ``best_of_k`` the secondary one, ``feasible_rate`` a
  positive control (its differences are known to carry signal).
- ``permuted``: null control. The primary reward's differences, assigned to the
  wrong directions (a permutation with no fixed point): the same directions and
  the same weights, but no information about which direction helped.
- ``random``: fresh Gaussian directions scaled to the same size.
- ``sft``: the unchanged adapter.

Every model is evaluated on a separate block of ES prompts (never the
development prompts, never the training block) under the same fresh decoding
seeds, with the seed set before each generation call and identical batches, so
comparisons between models are matched by prompt and by seed. A gradient built
from temperature T observations is evaluated at T.

Differences are per prompt, averaged over decoding seeds first, with 95%
percentile bootstrap intervals over prompts. Many comparisons are made and none
is corrected for multiplicity.

One ``TrackedOracle`` (own experiment id, ledger, hard budget). Every
evaluation goes through ``llome_es.es.evaluator.evaluate_model``. Writes
``single_update.json`` and ``report.md`` (committed), ``evals.jsonl`` and
``ledger.jsonl`` (not committed). Rows of ``evals.jsonl`` written from
2026-12-02 on also hold the raw text of the candidates that did not parse
(``text``, ``text_kept``).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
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
from llome_es.es.gradient import antithetic_gradient, combine, cosine, normalized  # noqa: E402
from llome_es.es.perturb import Perturber, sample_noise  # noqa: E402
from llome_es.es.rewards import per_prompt_rewards  # noqa: E402
from llome_es.oracle import TrackedOracle, load_f2  # noqa: E402
from llome_es.sft.evaluation import bootstrap_mean_ci  # noqa: E402
from llome_es.sft.modeling import default_device, generate_completions, load_tokenizer, load_trained  # noqa: E402
from llome_es.sft.training import encode_records, evaluate_loss, file_sha256, weights_file  # noqa: E402

DEFAULT_SOURCE = ROOT / "results" / "es" / "sensitivity-160m-step98"
SFT_DATASET = ROOT / "data" / "sft" / "f2_seed50494-n1000-g10-ga50494-init50494-v1"
TRAIN_REWARDS = {"mean_positive_improvement": "primary", "best_of_k": "secondary", "feasible_rate": "positive control"}
PRIMARY = "mean_positive_improvement"
METRICS = {
    "mean_positive_improvement": "Mean positive improvement",
    "best_of_k": "Best-of-four improvement",
    "feasible_rate": "Feasible rate",
    "raw_fitness": "Raw fitness",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    p.add_argument("--rhos", type=float, nargs="+", default=[0.6, 0.3])
    p.add_argument("--etas", type=float, nargs="+", default=[0.01, 0.03, 0.1])
    p.add_argument("--temperatures", type=float, nargs="+", default=[0.2, 0.4])
    p.add_argument("--permutations", type=int, default=4, help="permuted-reward null updates, built at the first rho only")
    p.add_argument("--permutation-seed", type=int, default=0)
    p.add_argument("--random-updates", type=int, default=8)
    p.add_argument("--random-seed-start", type=int, default=5000)
    p.add_argument("--eval-first-prompt", type=int, help="default: the first prompt after the training block")
    p.add_argument("--eval-prompts", type=int, default=192)
    p.add_argument("--decoding-seeds", type=int, nargs="+", default=[100, 101, 102, 103])
    p.add_argument("--batch-prompts", type=int, default=96)
    p.add_argument("--budget", type=int, default=150_000)
    p.add_argument("--bootstrap-resamples", type=int, default=10_000)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--analyze-only", action="store_true")
    return p.parse_args()


def derangements(n: int, count: int, seed: int) -> list[list[int]]:
    """``count`` distinct permutations of ``range(n)`` without fixed points."""
    rng = np.random.default_rng(seed)
    out: list[list[int]] = []
    while len(out) < count:
        perm = rng.permutation(n).tolist()
        if all(i != j for i, j in enumerate(perm)) and perm not in out:
            out.append(perm)
    return out


def training_differences(source_dir: Path, source: dict, prompt_fitness: np.ndarray, rhos, temperatures) -> dict:
    """D_i for each (rho, temperature, reward): mean over decoding seeds of reward(plus) - reward(minus)."""
    s = source["setup"]
    k, seeds, pairs = s["num_samples"], s["decoding_seeds"], s["pairs"]
    values = {}
    for row in read_jsonl(source_dir / "evals.jsonl"):
        if row["mode"] == "per_tensor" and row["rho"] in rhos:
            r = per_prompt_rewards(row["fitness"], prompt_fitness, k)
            values[(row["rho"], row["pair"], row["sign"], row["temperature"], row["decoding_seed"])] = {n: float(r[n].mean()) for n in TRAIN_REWARDS}
    out = {}
    for rho in rhos:
        for t in temperatures:
            for name in TRAIN_REWARDS:
                d = np.array([[values[(rho, i, +1, t, sd)][name] - values[(rho, i, -1, t, sd)][name] for sd in seeds] for i in range(pairs)])
                out[(rho, t, name)] = {
                    "per_seed": d.tolist(), "mean": d.mean(axis=1).tolist(),
                    "correlation_between_seeds": float(np.corrcoef(d[:, 0], d[:, 1])[0, 1]) if len(seeds) == 2 and d[:, 0].std() > 0 and d[:, 1].std() > 0 else None,
                }
    return out


# ---------------------------------------------------------------- analysis


def analyze(rows: list[dict], models: list[dict], prompts: list[dict], setup: dict) -> dict:
    k, seeds = setup["num_samples"], setup["decoding_seeds"]
    fitness = np.array([p["fitness"] for p in prompts])
    boot = {"resamples": setup["bootstrap_resamples"], "seed": 0}
    per_prompt: dict[tuple, dict[str, np.ndarray]] = {}
    per_seed: dict[tuple, dict[str, list[float]]] = {}
    extra: dict[tuple, dict] = {}
    for label_t in {(r["label"], r["temperature"]) for r in rows}:
        group = sorted((r for r in rows if (r["label"], r["temperature"]) == label_t), key=lambda r: r["decoding_seed"])
        assert [r["decoding_seed"] for r in group] == seeds, label_t
        rewards = [per_prompt_rewards(r["fitness"], fitness, k) for r in group]
        per_prompt[label_t] = {m: np.mean([x[m] for x in rewards], axis=0) for m in METRICS}
        per_seed[label_t] = {m: [float(x[m].mean()) for x in rewards] for m in METRICS}
        extra[label_t] = {
            "parse_rate": statistics.fmean(sum(s is not None for s in r["parsed"]) / len(r["parsed"]) for r in group),
            "unique_outputs_per_generation": statistics.fmean(len({tuple(s) for s in r["parsed"] if s is not None}) / len(r["parsed"]) for r in group),
            "prompts_with_an_improvement": statistics.fmean(float((x["best_of_k"] > 0).mean()) for x in rewards),
        }

    out = {"temperatures": {}}
    for t in setup["temperatures"]:
        sft = per_prompt[("sft", t)]
        random_labels = {eta: [m["label"] for m in models if m["kind"] == "random" and m["eta"] == eta] for eta in setup["etas"]}
        random_mean = {eta: {m: np.mean([per_prompt[(lab, t)][m] for lab in labs], axis=0) for m in METRICS} for eta, labs in random_labels.items()}
        entries = []
        for model in models:
            if model["temperature"] not in (None, t):
                continue
            label = model["label"]
            here = per_prompt[(label, t)]
            e = {**{key: model[key] for key in ("label", "kind", "reward", "rho", "eta", "index", "relative_parameter_change", "relative_update_change")},
                 "val_loss": model["val_loss"], **extra[(label, t)], "metrics": {}}
            for m in METRICS:
                cell = {"mean": float(here[m].mean()), "per_seed": per_seed[(label, t)][m]}
                if model["kind"] != "sft":
                    cell["minus_sft"] = bootstrap_mean_ci((here[m] - sft[m]).tolist(), **boot)
                    cell["prompts_better_same_worse_than_sft"] = [int((here[m] > sft[m]).sum()), int((here[m] == sft[m]).sum()), int((here[m] < sft[m]).sum())]
                if model["kind"] in ("es", "permuted"):
                    cell["minus_mean_random"] = bootstrap_mean_ci((here[m] - random_mean[model["eta"]][m]).tolist(), **boot)
                    randoms = [float(per_prompt[(lab, t)][m].mean()) for lab in random_labels[model["eta"]]]
                    cell["random_updates_beaten"] = sum(cell["mean"] > x for x in randoms)
                e["metrics"][m] = cell
            entries.append(e)
        summary = {}
        for eta in setup["etas"]:
            summary[str(eta)] = {}
            for m in METRICS:
                diffs = [float((per_prompt[(lab, t)][m] - sft[m]).mean()) for lab in random_labels[eta]]
                summary[str(eta)][m] = {"mean_minus_sft": statistics.fmean(diffs), "min": min(diffs), "max": max(diffs), "sd": statistics.stdev(diffs),
                                        "pooled_minus_sft": bootstrap_mean_ci((random_mean[eta][m] - sft[m]).tolist(), **boot)}
        out["temperatures"][str(t)] = {
            "sft": {m: {"mean": float(sft[m].mean()), "sd_over_decoding_seeds": statistics.stdev(per_seed[("sft", t)][m])} for m in METRICS},
            "models": entries, "random_summary": summary,
        }
    return out


# ---------------------------------------------------------------- report


def ci(c: dict, scale: float = 1.0, digits: int = 5) -> str:
    star = "*" if c["low"] > 0 or c["high"] < 0 else ""
    return f"{scale * c['mean']:+.{digits}f} [{scale * c['low']:+.{digits}f}, {scale * c['high']:+.{digits}f}]{star}"


def render_report(result: dict) -> str:
    s, a = result["setup"], result["analysis"]
    n_random = s["random_updates"]
    lines = [
        "# M4A phase 2: single-update validation (exploratory)", "",
        f"Adapter `{result['adapter']['run']}/{result['adapter']['weights']}` (SHA-256 `{result['adapter']['sha256'][:16]}`), float32. Gradient estimates are rebuilt from",
        f"`{result['source']['dir']}`: per-tensor perturbations, {result['source']['pairs']} antithetic directions, rewards on training prompts"
        f" {result['source']['prompt_ids'][0]} to {result['source']['prompt_ids'][-1]}, averaged over decoding seeds {result['source']['decoding_seeds']}.",
        f"Every model is evaluated on ES prompts {s['eval_prompt_ids'][0]} to {s['eval_prompt_ids'][-1]} ({len(s['eval_prompt_ids'])} prompts, none used for the estimates,"
        f" none a development prompt), {s['num_samples']} candidates each,",
        f"under decoding seeds {s['decoding_seeds']} (not used before), the same for every model. Written by `scripts/single_update_validation.py`.", "",
        "Differences are per prompt, averaged over the decoding seeds, with 95% bootstrap intervals over prompts; `*` marks an interval that excludes",
        f"zero. There are {sum(len(v['models']) - 1 for v in a['temperatures'].values())} model-by-temperature comparisons and no correction for multiplicity: read single starred cells as candidates",
        "for replication, not as results.", "",
        "## Models", "",
        "- **es**: `theta + eta * unit * g / rms(g)`, `g` the antithetic estimate for the named training reward and scale `rho`.",
        f"- **permuted** (null control): the primary reward's differences assigned to the wrong directions, {s['permutations']} permutations, at rho = {s['rhos'][0]:g}.",
        f"- **random**: {n_random} fresh Gaussian directions per size, scaled to the same exact size.",
        "- **sft**: the unchanged adapter.", "",
        "`eta` is the exact root-mean-square size of the update in units of each tensor's RMS entry. \"Parameter change\" is the norm of the update",
        "over the norm of the adapter; \"B A change\" is the relative change of the effective low-rank weight update.", "",
        "## Training-block reward differences used for the estimates", "",
        "| rho | T | Training reward | D per direction, x1000 (mean of two decoding seeds) | Correlation of D between the seeds |", "|---|---|---|---|---|",
    ]
    for d in result["training_differences"]:
        corr = f"{d['correlation_between_seeds']:+.2f}" if d["correlation_between_seeds"] is not None else "n/a"
        lines.append(f"| {d['rho']:g} | {d['temperature']} | {d['reward']} | " + ", ".join(f"{1000 * x:+.2f}" for x in d["mean"]) + f" | {corr} |")
    lines += ["", "Cosine between gradient estimates (same directions, different weights):", "", "| Pair | Cosine |", "|---|---|"]
    lines += [f"| {c['a']} vs {c['b']} | {c['cosine']:+.2f} |" for c in result["gradient_cosines"]]
    for t, block in a["temperatures"].items():
        sft = block["sft"]
        lines += ["", f"## T = {t}", "",
                  "Unchanged SFT adapter on the evaluation block: " + "; ".join(f"{METRICS[m].lower()} {sft[m]['mean']:.5f} (sd over decoding seeds {sft[m]['sd_over_decoding_seeds']:.5f})" for m in METRICS) + ".", "",
                  "Improvement columns are x1000. \"vs SFT\" is the model minus the unchanged adapter; \"vs random\" is the model minus the mean of the "
                  f"{n_random} random updates of the same size; \"beats\" is how many of those {n_random} it exceeds.", "",
                  "| Model | Reward | rho | eta | Parameter change | B A change | Mean positive improvement vs SFT | vs random | beats | Best-of-four vs SFT | vs random | beats | Feasible rate vs SFT, points | Parse % |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for e in block["models"]:
            if e["kind"] in ("sft", "random"):
                continue
            mp, bk, fr = e["metrics"]["mean_positive_improvement"], e["metrics"]["best_of_k"], e["metrics"]["feasible_rate"]
            name = e["kind"] if e["kind"] == "es" else f"permuted {e['index']}"
            lines.append(f"| {name} | {e['reward']} | {e['rho']:g} | {e['eta']:g} | {e['relative_parameter_change']:.4f} | {e['relative_update_change']:.4f} | "
                         f"{ci(mp['minus_sft'], 1000, 3)} | {ci(mp['minus_mean_random'], 1000, 3)} | {mp['random_updates_beaten']}/{n_random} | "
                         f"{ci(bk['minus_sft'], 1000, 3)} | {ci(bk['minus_mean_random'], 1000, 3)} | {bk['random_updates_beaten']}/{n_random} | {ci(fr['minus_sft'], 100, 2)} | {100 * e['parse_rate']:.1f} |")
        lines += ["", f"Random updates ({n_random} per size), each minus the unchanged adapter:", "",
                  "| eta | Parameter change | B A change | Mean positive improvement x1000: mean (min to max) | pooled [95%] | Best-of-four x1000: mean (min to max) | pooled [95%] | Feasible rate, points: mean (min to max) |",
                  "|---|---|---|---|---|---|---|---|"]
        for eta in s["etas"]:
            r = block["random_summary"][str(eta)]
            rows = [e for e in block["models"] if e["kind"] == "random" and e["eta"] == eta]
            mp, bk, fr = r["mean_positive_improvement"], r["best_of_k"], r["feasible_rate"]
            lines.append(f"| {eta:g} | {statistics.fmean(e['relative_parameter_change'] for e in rows):.4f} | {statistics.fmean(e['relative_update_change'] for e in rows):.4f} | "
                         f"{1000 * mp['mean_minus_sft']:+.3f} ({1000 * mp['min']:+.3f} to {1000 * mp['max']:+.3f}) | {ci(mp['pooled_minus_sft'], 1000, 3)} | "
                         f"{1000 * bk['mean_minus_sft']:+.3f} ({1000 * bk['min']:+.3f} to {1000 * bk['max']:+.3f}) | {ci(bk['pooled_minus_sft'], 1000, 3)} | "
                         f"{100 * fr['mean_minus_sft']:+.2f} ({100 * fr['min']:+.2f} to {100 * fr['max']:+.2f}) |")
    c, o = result["cost"], result["oracle"]
    lines += ["", "## Cost and checks", "",
              f"- {c['models']} models, {c['evaluations']:,} evaluations, {c['candidates']:,} candidates; generation {c['generation_seconds']:.0f} s ({1000 * c['generation_seconds'] / c['candidates']:.2f} ms per candidate)"
              f" on {c['gpu']}" + (f"; peak GPU memory {c['peak_memory_mib']:,.0f} MiB." if c["peak_memory_mib"] is not None else "."),
              f"- Oracle (`{o['experiment_id']}`, fingerprint `{o['config_fingerprint']}`): {o['oracle_calls_total']:,} submissions, **{o['oracle_calls_unique']:,} distinct evaluations**, {o['cache_hits']:,} cache hits; budget {o['budget']:,}.",
              f"- Adapter restored bit for bit after every model: {result['checks']['restored_after_every_model']}. Adapter file hash unchanged: {result['checks']['adapter_file_unchanged']}."
              f" Validation loss after the run equals the one before: {result['checks']['validation_loss_unchanged']}.",
              f"- No evaluation prompt is a training-block prompt or a development prompt: {result['checks']['evaluation_prompts_disjoint']}."]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- run


def main() -> int:
    args = parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    evals_path = out_dir / "evals.jsonl"
    source = json.loads((args.source_dir / "sensitivity.json").read_text())
    prompts_dir = ROOT / "data" / "es" / source["prompts"]["name"]
    manifest = json.loads((prompts_dir / "manifest.json").read_text())
    if sha256(prompts_dir / "prompts.jsonl") != manifest["files"]["prompts.jsonl"]["sha256"] or manifest["files"]["prompts.jsonl"]["sha256"] != source["prompts"]["sha256"]:
        raise SystemExit("the ES prompts are not the ones the source run used")
    all_prompts = read_jsonl(prompts_dir / "prompts.jsonl")
    train_ids = source["prompts"]["used_prompt_ids"]
    first = args.eval_first_prompt if args.eval_first_prompt is not None else max(train_ids) + 1
    prompts = all_prompts[first : first + args.eval_prompts]
    k = source["setup"]["num_samples"]
    if args.analyze_only:
        result = json.loads((out_dir / "single_update.json").read_text())
        result["analysis"] = analyze(read_jsonl(evals_path), result["models"], prompts, result["setup"])
        (out_dir / "single_update.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        (out_dir / "report.md").write_text(render_report(result))
        return 0
    if evals_path.exists() and not args.resume:
        raise SystemExit(f"{out_dir} already holds a run; use --resume or a new folder")
    development = {tuple(r["sequence"]) for r in read_jsonl(SFT_DATASET / "eval_prompts.jsonl")}
    disjoint = not ({p["prompt_id"] for p in prompts} & set(train_ids)) and not any(tuple(p["sequence"]) in development for p in prompts)
    if not disjoint or len(prompts) != args.eval_prompts or set(args.decoding_seeds) & set(range(source["setup"]["baseline_seeds"])):
        raise SystemExit("evaluation prompts or decoding seeds overlap with those already used")

    adapter_dir = ROOT / "checkpoints" / "sft" / source["adapter"]["run"] / source["adapter"]["weights"]
    adapter_hash = file_sha256(weights_file(adapter_dir))
    if adapter_hash != source["adapter"]["sha256"]:
        raise SystemExit("the adapter is not the one the source run perturbed")
    cfg = json.loads((adapter_dir.parent / "run.json").read_text())["config"]
    device = default_device()
    tokenizer = load_tokenizer(cfg["model_name"], cfg["revision"])
    model = load_trained(adapter_dir, cfg).to(device).eval()
    val_examples = encode_records(tokenizer, read_jsonl(SFT_DATASET / "val.jsonl"), None)
    val_loss_before = evaluate_loss(model, val_examples, tokenizer.pad_token_id)
    perturber = Perturber(model, "per_tensor")

    pairs = source["setup"]["pairs"]
    noises = [sample_noise(perturber.params, source["setup"]["noise_seed_start"] + i) for i in range(pairs)]
    train_fitness = np.array([all_prompts[i]["fitness"] for i in train_ids])
    differences = training_differences(args.source_dir, source, train_fitness, args.rhos, args.temperatures)
    perms = derangements(pairs, args.permutations, args.permutation_seed)

    # ---- the candidate updates: (description, direction with root-mean-square entry exactly 1)
    specs: list[tuple[dict, dict | None]] = [({"label": "sft", "kind": "sft", "reward": None, "rho": None, "eta": 0.0, "index": None, "temperature": None}, None)]
    gradients = {}
    for t in args.temperatures:
        for rho in args.rhos:
            for name in TRAIN_REWARDS:
                g = antithetic_gradient(noises, differences[(rho, t, name)]["mean"], rho)
                gradients[(rho, t, name)] = g
                for eta in args.etas:
                    specs.append(({"label": f"es-{name}-rho{rho:g}-eta{eta:g}-T{t:g}", "kind": "es", "reward": name, "rho": rho, "eta": eta, "index": None, "temperature": t}, normalized(g)))
        rho = args.rhos[0]
        for j, perm in enumerate(perms):
            d = differences[(rho, t, PRIMARY)]["mean"]
            g = antithetic_gradient(noises, [d[perm[i]] for i in range(pairs)], rho)
            for eta in args.etas:
                specs.append(({"label": f"permuted{j}-{PRIMARY}-rho{rho:g}-eta{eta:g}-T{t:g}", "kind": "permuted", "reward": PRIMARY, "rho": rho, "eta": eta, "index": j, "temperature": t}, normalized(g)))
    for j in range(args.random_updates):
        direction = normalized(sample_noise(perturber.params, args.random_seed_start + j))
        for eta in args.etas:
            specs.append(({"label": f"random{j}-eta{eta:g}", "kind": "random", "reward": None, "rho": None, "eta": eta, "index": j, "temperature": None}, direction))
    cosines = []
    for t in args.temperatures:
        for rho in args.rhos:
            for name in ("best_of_k", "feasible_rate"):
                cosines.append({"a": f"{PRIMARY} rho {rho:g} T {t:g}", "b": f"{name} rho {rho:g} T {t:g}", "cosine": cosine(gradients[(rho, t, PRIMARY)], gradients[(rho, t, name)])})
        if len(args.rhos) > 1:
            for name in TRAIN_REWARDS:
                cosines.append({"a": f"{name} rho {args.rhos[0]:g} T {t:g}", "b": f"{name} rho {args.rhos[1]:g} T {t:g}", "cosine": cosine(gradients[(args.rhos[0], t, name)], gradients[(args.rhos[1], t, name)])})
    if len(args.temperatures) > 1:
        for rho in args.rhos:
            for name in TRAIN_REWARDS:
                cosines.append({"a": f"{name} rho {rho:g} T {args.temperatures[0]:g}", "b": f"{name} rho {rho:g} T {args.temperatures[1]:g}",
                                "cosine": cosine(gradients[(rho, args.temperatures[0], name)], gradients[(rho, args.temperatures[1], name)])})

    setup = {
        "rhos": args.rhos, "etas": args.etas, "temperatures": args.temperatures, "permutations": args.permutations, "permutation_seed": args.permutation_seed,
        "permutation_list": perms, "random_updates": args.random_updates, "random_seed_start": args.random_seed_start,
        "eval_prompt_ids": [p["prompt_id"] for p in prompts], "num_samples": k, "decoding_seeds": args.decoding_seeds, "batch_prompts": args.batch_prompts,
        "max_new_tokens": source["setup"]["max_new_tokens"], "top_p": 1.0, "top_k": 0, "precision": "float32", "bootstrap_resamples": args.bootstrap_resamples,
        "training_rewards": TRAIN_REWARDS, "update": "theta + eta * unit * g / rms(g), unit = per-tensor RMS entry, rms over all adapter entries (exact)",
    }
    config = {
        "purpose": "es_single_update_validation", "instance_id": load_f2().instance_id,
        "checkpoint": {"base_model": cfg["model_name"], "revision": cfg["revision"], "run": adapter_dir.parent.name, "weights": adapter_dir.name, "sha256": adapter_hash, "lora": cfg["lora"]},
        "algorithm": {"name": "one antithetic ES update from stored observations, with controls", **setup,
                      "source": {"experiment_id": source["oracle"]["experiment_id"], "config_fingerprint": source["oracle"]["config_fingerprint"]}},
        "seeds": {"noise": [source["setup"]["noise_seed_start"], source["setup"]["noise_seed_start"] + pairs - 1], "decoding": args.decoding_seeds,
                  "random_updates": [args.random_seed_start, args.random_seed_start + args.random_updates - 1], "permutation": args.permutation_seed},
        "reward": {"infeasible_reward": -1.0, "training": list(TRAIN_REWARDS), "primary": PRIMARY},
        "initial_dataset": {"sft": cfg.get("dataset", SFT_DATASET.name), "es_prompts": manifest["name"], "es_prompts_sha256": manifest["files"]["prompts.jsonl"]["sha256"]},
    }
    oracle = TrackedOracle(load_f2(), budget=args.budget, ledger_path=out_dir / "ledger.jsonl", resume=args.resume,
                           experiment_id=f"m4a-single-update-{adapter_dir.parent.name}-{adapter_dir.name}", config=config)
    done = {(r["label"], r["temperature"], r["decoding_seed"]) for r in read_jsonl(evals_path)} if evals_path.exists() else set()
    log = evals_path.open("a")
    texts_in = [p["prompt"] for p in prompts]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    generate_completions(model, tokenizer, texts_in[:4], max_new_tokens=8, do_sample=True, temperature=1.0, num_return_sequences=k)

    models, restored = [], True
    started_all = time.perf_counter()
    for number, (spec, direction) in enumerate(specs):
        if direction is not None:
            perturber.apply(direction, spec["eta"])
        change = perturber.relative_change()
        models.append({**spec, "relative_parameter_change": change["parameters"], "relative_update_change": change["update"],
                       "val_loss": evaluate_loss(model, val_examples, tokenizer.pad_token_id)})
        for t in (args.temperatures if spec["temperature"] is None else [spec["temperature"]]):
            decoding = DecodingConfig(num_candidates=k, temperature=t, max_new_tokens=setup["max_new_tokens"], batch_prompts=args.batch_prompts)
            for seed in args.decoding_seeds:
                if (spec["label"], t, seed) in done:
                    continue
                result = evaluate_model(model, tokenizer, prompts, decoding, seed, oracle, context={"label": spec["label"], "temperature": t, "seed": seed})
                log.write(json.dumps({"label": spec["label"], "temperature": t, "decoding_seed": seed, **result.to_row()}) + "\n")
                log.flush()
        perturber.restore()
        restored = restored and perturber.is_restored()
        if number % 20 == 0:
            print(f"model {number + 1}/{len(specs)} {spec['label']}; oracle {oracle.counters()}; {time.perf_counter() - started_all:.0f} s", flush=True)
    log.close()
    val_loss_after = evaluate_loss(model, val_examples, tokenizer.pad_token_id)

    rows = read_jsonl(evals_path)
    setup_out = {**setup}
    result = {
        "adapter": {"run": adapter_dir.parent.name, "weights": adapter_dir.name, "sha256": adapter_hash, "base_model": cfg["model_name"], "revision": cfg["revision"]},
        "source": {"dir": str(args.source_dir.resolve().relative_to(ROOT)), "experiment_id": source["oracle"]["experiment_id"], "pairs": pairs,
                   "prompt_ids": train_ids, "decoding_seeds": source["setup"]["decoding_seeds"], "mode": "per_tensor"},
        "prompts": {"name": manifest["name"], "sha256": manifest["files"]["prompts.jsonl"]["sha256"]},
        "setup": setup_out, "models": models,
        "training_differences": [{"rho": rho, "temperature": t, "reward": name, **differences[(rho, t, name)]} for (rho, t, name) in differences],
        "gradient_cosines": cosines, "unperturbed_validation_loss": val_loss_before,
        "analysis": analyze(rows, models, prompts, setup_out),
        "cost": {"models": len(specs), "evaluations": len(rows), "candidates": len(rows) * len(prompts) * k,
                 "generation_seconds": round(sum(r["seconds"] for r in rows), 1),
                 "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                 "peak_memory_mib": round(torch.cuda.max_memory_allocated(device) / 1024**2, 1) if device.type == "cuda" else None},
        "oracle": {**oracle.counters(), "budget": args.budget, "experiment_id": oracle.experiment_id, "config_fingerprint": oracle.config_fingerprint},
        "checks": {"restored_after_every_model": restored, "adapter_file_unchanged": file_sha256(weights_file(adapter_dir)) == adapter_hash,
                   "validation_loss_unchanged": val_loss_after == val_loss_before, "evaluation_prompts_disjoint": disjoint},
        "git": git_state(), "packages": {n: importlib.metadata.version(n) for n in ("torch", "transformers", "peft", "numpy")},
        "environment": env_info.collect(), "command": " ".join(sys.argv),
    }
    (out_dir / "single_update.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (out_dir / "report.md").write_text(render_report(result))
    print(f"wrote {out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
