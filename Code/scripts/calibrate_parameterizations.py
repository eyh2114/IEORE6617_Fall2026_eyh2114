#!/usr/bin/env python
"""M4B: calibrate Gaussian perturbations of the low-dimensional parameterizations, without the oracle.

    python scripts/calibrate_parameterizations.py --out-dir results/es/calibration-160m-step98
    python scripts/calibrate_parameterizations.py --out-dir ... --resume
    python scripts/calibrate_parameterizations.py --out-dir ... --analyze-only

Parameterizations (``llome_es.es.parameterization``):

- ``projection``: ``theta_SFT + D P z``, a fixed random 64-dimensional subspace of all adapter entries.
- ``rank``: ``lora_B = lora_B_SFT * (1 + z)``, one coefficient per rank component (192), ``lora_A`` frozen.
- ``full`` (reference only): the per-tensor Gaussian perturbation of all 589,824 entries used in M4A.

A perturbation is ``z = sigma * eps`` with ``eps`` standard normal (``rho * eps``
for ``full``). For every parameterization and every target, ``sigma`` is found by
bisection so that the relative change of the effective weight update ``B A``,
averaged over the directions and both signs, equals the target. The same
``sigma`` means different things in different parameterizations; only the
calibrated effective change is comparable, and even then the perturbations
differ in which layers and which part of the update they move.

Then, with no oracle query: the spread of the effective change over directions
and layers, parameter-space norms, and, for the first ``--behaviour-directions``
directions and both signs, generation on ES prompts under one decoding seed
shared with the unperturbed adapter (parse rate, copying, diversity, how many
outputs change) and the validation loss. Nothing is trained or updated.

Writes ``calibration.json`` and ``report.md`` (committed) and ``evals.jsonl`` (not committed).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_sft_checkpoints import git_state, read_jsonl, sha256  # noqa: E402
from llome_es import env_info  # noqa: E402
from llome_es.es.parameterization import RandomProjection, RankScaling, sample_z  # noqa: E402
from llome_es.es.perturb import Perturber, sample_noise  # noqa: E402
from llome_es.es.sampling import base_weights_digest, behaviour, generate_parsed  # noqa: E402
from llome_es.sft.modeling import default_device, load_tokenizer, load_trained  # noqa: E402
from llome_es.sft.training import encode_records, evaluate_loss, file_sha256, weights_file  # noqa: E402

SFT_DATASET = ROOT / "data" / "sft" / "f2_seed50494-n1000-g10-ga50494-init50494-v1"
ES_PROMPTS = ROOT / "data" / "es" / "f2_seed50494-prompts-seeds2000000-n256-v1"
DEFAULT_ADAPTER = ROOT / "checkpoints" / "sft" / "pilot-r16-lr1e-4-seed0" / "adapter_final"
TITLES = {"projection": "Random projection (64)", "rank": "Rank scaling (192)", "full": "Full adapter (589,824), reference"}
MEASURES = ("parse_rate", "copy_rate", "unique_outputs_per_generation", "unique_per_prompt", "mean_hamming_to_prompt", "identical_to_reference", "mean_hamming_to_reference")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER)
    p.add_argument("--targets", type=float, nargs="+", default=[0.15, 0.4, 0.9])
    p.add_argument("--directions", type=int, default=32)
    p.add_argument("--behaviour-directions", type=int, default=16)
    p.add_argument("--projection-dim", type=int, default=64)
    p.add_argument("--projection-seed", type=int, default=0)
    p.add_argument("--z-seed-start", type=int, default=3000, help="projection: 3000 + i, rank: 4000 + i")
    p.add_argument("--noise-seed-start", type=int, default=1000, help="full adapter, as in M4A")
    p.add_argument("--num-prompts", type=int, default=128)
    p.add_argument("--num-samples", type=int, default=4)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--decoding-seed", type=int, default=300)
    p.add_argument("--noise-reference-seed", type=int, default=301)
    p.add_argument("--batch-prompts", type=int, default=128)
    p.add_argument("--max-new-tokens", type=int, default=80)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--analyze-only", action="store_true")
    return p.parse_args()


class Handle:
    """One interface over the three parameterizations: ``apply(direction index, coefficient)``."""

    def __init__(self, name: str, model, args) -> None:
        self.name = name
        if name == "projection":
            self.par = RandomProjection(model, dim=args.projection_dim, seed=args.projection_seed)
            self.directions = [sample_z(self.par.dim, args.z_seed_start + i) for i in range(args.directions)]
        elif name == "rank":
            self.par = RankScaling(model)
            self.directions = [sample_z(self.par.dim, args.z_seed_start + 1000 + i) for i in range(args.directions)]
        else:
            self.par = Perturber(model, "per_tensor")
            self.directions = [sample_noise(self.par.params, args.noise_seed_start + i) for i in range(args.directions)]

    def apply(self, i: int, coefficient: float) -> None:
        if self.name == "full":
            self.par.apply(self.directions[i], coefficient)
        else:
            self.par.set(coefficient * self.directions[i])

    def change(self) -> dict:
        from llome_es.es.perturb import relative_change

        return relative_change(self.par.params, self.par.reference, by_layer=True)

    def mean_update_change(self, sigma: float) -> float:
        values = []
        for i in range(len(self.directions)):
            for sign in (1, -1):
                self.apply(i, sign * sigma)
                values.append(self.change()["update"])
        self.par.restore()
        return statistics.fmean(values)

    def calibrate(self, target: float) -> float:
        """``sigma`` whose mean relative change of ``B A`` over directions and signs is ``target`` (bisection)."""
        low, high = 0.0, 1.0
        while self.mean_update_change(high) < target:
            low, high = high, 2 * high
            if high > 1e6:
                raise RuntimeError("target not reachable")
        for _ in range(40):
            mid = (low + high) / 2
            if self.mean_update_change(mid) < target:
                low = mid
            else:
                high = mid
        return (low + high) / 2


def spread(values) -> dict:
    values = [float(v) for v in values]
    return {"mean": statistics.fmean(values), "sd": statistics.stdev(values) if len(values) > 1 else 0.0, "min": min(values), "max": max(values)}


def analyze(rows: list[dict], norms: list[dict], prompts: list[dict], setup: dict) -> dict:
    k, sequences = setup["num_samples"], [p["sequence"] for p in prompts]
    reference = next(r for r in rows if r["name"] == "sft" and r["decoding_seed"] == setup["decoding_seed"])
    other_seed = next(r for r in rows if r["name"] == "sft" and r["decoding_seed"] == setup["noise_reference_seed"])
    out = {
        "unperturbed": {**behaviour(reference["parsed"], sequences, k, reference["parsed"]), "val_loss": reference["val_loss"]},
        "unperturbed_other_decoding_seed": {**behaviour(other_seed["parsed"], sequences, k, reference["parsed"]), "val_loss": other_seed["val_loss"]},
        "cells": [],
    }
    for cell in norms:
        models = [r for r in rows if r["name"] == cell["name"] and r["target"] == cell["target"]]
        measures = [behaviour(r["parsed"], sequences, k, reference["parsed"]) for r in models]
        entry = {**cell, "models": len(models), "val_loss": spread(r["val_loss"] for r in models), "behaviour": {}}
        for m in MEASURES:
            values = [x[m] for x in measures if x[m] is not None]
            entry["behaviour"][m] = {**spread(values), "models_with_a_value": len(values)} if values else None
        out["cells"].append(entry)
    return out


def render_report(result: dict) -> str:
    s, a = result["setup"], result["analysis"]
    u, o = a["unperturbed"], a["unperturbed_other_decoding_seed"]
    lines = [
        "# Perturbation calibration of the low-dimensional parameterizations (no oracle queries)", "",
        f"Adapter `{result['adapter']['run']}/{result['adapter']['weights']}` (SHA-256 `{result['adapter']['sha256'][:16]}`), float32. Written by `scripts/calibrate_parameterizations.py`.", "",
        "- **Random projection**: `theta_SFT + D P z`, `P = sqrt(p / d) Q` = "
        f"{result['parameterizations']['projection']['factor']:g} `Q`, `Q` with orthonormal columns (p = {result['parameterizations']['projection']['entries']:,} adapter entries, d = {result['parameterizations']['projection']['dim']}, "
        f"seed {result['parameterizations']['projection']['seed']}); `D` = RMS entry of each SFT tensor.",
        f"- **Rank scaling**: `lora_B = lora_B_SFT * (1 + z)`, one coefficient per rank component ({result['parameterizations']['rank']['dim']}); `lora_A` frozen.",
        "- **Full adapter** (reference): the per-tensor Gaussian perturbation of M4A, `theta + rho * unit * eps`.", "",
        "A perturbation is `z = sigma * eps` with `eps` standard normal; nothing is rescaled to an exact norm. For each target, `sigma` is set by bisection so that",
        f"the relative change of the effective weight update `B A` (all layers together), averaged over {s['directions']} directions and both signs, equals the target.", "",
        "## Calibrated scales and effective change of B A", "",
        "\"Over directions\" is the spread of the all-layer change over the 64 perturbed models (32 directions, both signs). \"Layer means\" is the range, over the 12 layers,",
        "of a layer's mean change; \"single layer\" is the range over every layer of every model.", "",
        "| Parameterization | Target | sigma | B A change over directions: mean | sd | min to max | Layer means: min to max | Single layer: min to max |", "|---|---|---|---|---|---|---|---|",
    ]
    for c in a["cells"]:
        d, lm, sl = c["update_change"], c["update_change_layer_means"], c["update_change_single_layer"]
        lines.append(f"| {TITLES[c['name']]} | {c['target']:g} | {c['sigma']:.4f} | {d['mean']:.3f} | {d['sd']:.3f} | {d['min']:.3f} to {d['max']:.3f} | {min(lm):.3f} to {max(lm):.3f} | {sl['min']:.3f} to {sl['max']:.3f} |")
    lines += ["", "## Parameter-space norms", "",
              "Norm of the parameter change over the norm of the SFT tensors: all adapter entries, `lora_A` alone, `lora_B` alone (mean over the 64 models, with the range for all entries).", "",
              "| Parameterization | Target | sigma | All entries: mean (min to max) | lora_A | lora_B |", "|---|---|---|---|---|---|"]
    for c in a["cells"]:
        p = c["parameter_change"]
        lines.append(f"| {TITLES[c['name']]} | {c['target']:g} | {c['sigma']:.4f} | {p['mean']:.4f} ({p['min']:.4f} to {p['max']:.4f}) | {c['parameter_change_lora_A']['mean']:.4f} | {c['parameter_change_lora_B']['mean']:.4f} |")
    lines += ["", "## Behaviour", "",
              f"ES prompts {s['prompt_ids'][0]} to {s['prompt_ids'][-1]} ({len(s['prompt_ids'])} prompts, calibration data), {s['num_samples']} candidates each, T = {s['temperature']}, decoding seed {s['decoding_seed']}",
              f"for every model; first {s['behaviour_directions']} directions, both signs ({2 * s['behaviour_directions']} models per row). Means over models, with the range for the parse rate.",
              "\"Same as SFT\" is the share of the unperturbed adapter's parsed outputs that a model reproduces exactly under the same decoding seed;",
              "\"Hamming to SFT output\" is over candidates parsed by both. Rates are over all candidates. Feasibility is not reported: it would need the oracle.", "",
              "| Model | Target | Parse % (min to max) | Same as SFT % | Hamming to SFT output | Copies of the prompt % | Distinct outputs per prompt (of 4) | Hamming to the prompt | Validation loss (max) |", "|---|---|---|---|---|---|---|---|---|",
              f"| Unperturbed SFT | 0 | {100 * u['parse_rate']:.1f} | 100.0 | 0.00 | {100 * u['copy_rate']:.1f} | {u['unique_per_prompt']:.2f} | {u['mean_hamming_to_prompt']:.2f} | {u['val_loss']:.4f} |",
              f"| Unperturbed SFT, decoding seed {s['noise_reference_seed']} | 0 | {100 * o['parse_rate']:.1f} | {100 * o['identical_to_reference']:.1f} | {o['mean_hamming_to_reference']:.2f} | {100 * o['copy_rate']:.1f} | {o['unique_per_prompt']:.2f} | {o['mean_hamming_to_prompt']:.2f} | {o['val_loss']:.4f} |"]
    for c in a["cells"]:
        b = c["behaviour"]
        lines.append(f"| {TITLES[c['name']]} | {c['target']:g} | {100 * b['parse_rate']['mean']:.1f} ({100 * b['parse_rate']['min']:.1f} to {100 * b['parse_rate']['max']:.1f}) | {100 * b['identical_to_reference']['mean']:.1f} | "
                     f"{b['mean_hamming_to_reference']['mean']:.2f} | {100 * b['copy_rate']['mean']:.1f} | {b['unique_per_prompt']['mean']:.2f} | {b['mean_hamming_to_prompt']['mean']:.2f} | {c['val_loss']['mean']:.4f} ({c['val_loss']['max']:.4f}) |")
    c, k = result["cost"], result["checks"]
    lines += ["", "## Cost and checks", "",
              f"- {c['models']} perturbed models generated, {c['candidates']:,} candidates; generation {c['generation_seconds']:.0f} s on {c['gpu']}. **Oracle queries: 0.**",
              f"- `z = 0` reproduces the SFT adapter bit for bit in both parameterizations: {k['zero_is_exact']}. Rebuilding the projection from its seed gives the same matrix: {k['projection_rebuilt_identically']}.",
              f"- Adapter restored bit for bit after every model: {k['restored_after_every_model']}. `lora_A` unchanged under rank scaling: {k['rank_scaling_leaves_lora_a']}.",
              f"- Base weights unchanged (SHA-256 before and after): {k['base_weights_unchanged']}. Adapter file hash unchanged: {k['adapter_file_unchanged']}. Validation loss after the run equals the one before: {k['validation_loss_unchanged']}."]
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    evals_path = out_dir / "evals.jsonl"
    manifest = json.loads((ES_PROMPTS / "manifest.json").read_text())
    if sha256(ES_PROMPTS / "prompts.jsonl") != manifest["files"]["prompts.jsonl"]["sha256"]:
        raise SystemExit("the ES prompts do not match their manifest")
    prompts = read_jsonl(ES_PROMPTS / "prompts.jsonl")[: args.num_prompts]
    if args.analyze_only:
        result = json.loads((out_dir / "calibration.json").read_text())
        result["analysis"] = analyze(read_jsonl(evals_path), result["norms"], prompts, result["setup"])
        (out_dir / "calibration.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        (out_dir / "report.md").write_text(render_report(result))
        return 0
    if evals_path.exists() and not args.resume:
        raise SystemExit(f"{out_dir} already holds a run; use --resume or a new folder")

    adapter_dir = args.adapter_dir
    adapter_hash = file_sha256(weights_file(adapter_dir))
    cfg = json.loads((adapter_dir.parent / "run.json").read_text())["config"]
    device = default_device()
    tokenizer = load_tokenizer(cfg["model_name"], cfg["revision"])
    model = load_trained(adapter_dir, cfg).to(device).eval()
    base_digest = base_weights_digest(model)
    val_examples = encode_records(tokenizer, read_jsonl(SFT_DATASET / "val.jsonl"), None)
    val_loss_before = evaluate_loss(model, val_examples, tokenizer.pad_token_id)

    handles = {name: Handle(name, model, args) for name in ("projection", "rank", "full")}
    zero_exact = True
    for name in ("projection", "rank"):
        handles[name].par.set(torch.zeros(handles[name].par.dim))
        zero_exact = zero_exact and handles[name].par.is_restored()
    rebuilt = torch.equal(RandomProjection(model, dim=args.projection_dim, seed=args.projection_seed).q, handles["projection"].par.q)

    # ---- calibration and norms: tensor arithmetic only
    norms, a_unchanged, restored = [], True, True
    for name, h in handles.items():
        for target in args.targets:
            sigma = h.calibrate(target)
            changes = []
            for i in range(args.directions):
                for sign in (1, -1):
                    h.apply(i, sign * sigma)
                    changes.append(h.change())
                    if name == "rank":
                        a_unchanged = a_unchanged and all(torch.equal(p.detach(), h.par.reference[n]) for n, p in h.par.params.items() if "lora_A" in n)
            h.par.restore()
            restored = restored and h.par.is_restored()
            layers = [c["update_by_layer"] for c in changes]
            norms.append({
                "name": name, "target": target, "sigma": sigma, "update_change": spread(c["update"] for c in changes),
                "update_change_layer_means": [statistics.fmean(row[j] for row in layers) for j in range(len(layers[0]))],
                "update_change_single_layer": spread(x for row in layers for x in row),
                "parameter_change": spread(c["parameters"] for c in changes),
                "parameter_change_lora_A": spread(c["parameters_lora_A"] for c in changes),
                "parameter_change_lora_B": spread(c["parameters_lora_B"] for c in changes),
            })
            print(f"{name} target {target:g}: sigma {sigma:.4f}, B A change {norms[-1]['update_change']}", flush=True)

    setup = {"targets": args.targets, "directions": args.directions, "behaviour_directions": args.behaviour_directions,
             "z_seeds": {"projection": args.z_seed_start, "rank": args.z_seed_start + 1000, "full": args.noise_seed_start},
             "prompt_ids": [p["prompt_id"] for p in prompts], "num_samples": args.num_samples, "temperature": args.temperature, "decoding_seed": args.decoding_seed,
             "noise_reference_seed": args.noise_reference_seed, "batch_prompts": args.batch_prompts, "max_new_tokens": args.max_new_tokens, "top_p": 1.0, "top_k": 0,
             "precision": "float32", "calibration": "bisection on the mean over directions and signs of the relative change of B A over all layers"}

    # ---- behaviour: generation only, no oracle
    done = {(r["name"], r["target"], r["direction"], r["sign"], r["decoding_seed"]) for r in read_jsonl(evals_path)} if evals_path.exists() else set()
    texts_in = [p["prompt"] for p in prompts]
    generate_parsed(model, tokenizer, texts_in[:4], k=args.num_samples, temperature=1.0, seed=0, batch_prompts=4, max_new_tokens=8)  # warm-up

    def evaluate(log, name, target, sigma, direction, sign, seed):
        if (name, target, direction, sign, seed) in done:
            return
        parsed, seconds = generate_parsed(model, tokenizer, texts_in, k=args.num_samples, temperature=args.temperature, seed=seed,
                                          batch_prompts=args.batch_prompts, max_new_tokens=args.max_new_tokens)
        log.write(json.dumps({"name": name, "target": target, "sigma": sigma, "direction": direction, "sign": sign, "decoding_seed": seed, "seconds": round(seconds, 4),
                              "val_loss": evaluate_loss(model, val_examples, tokenizer.pad_token_id), "parsed": parsed}) + "\n")
        log.flush()

    with evals_path.open("a") as log:
        for seed in (args.decoding_seed, args.noise_reference_seed):
            evaluate(log, "sft", 0.0, 0.0, None, None, seed)
        for cell in norms:
            h = handles[cell["name"]]
            for i in range(args.behaviour_directions):
                for sign in (1, -1):
                    h.apply(i, sign * cell["sigma"])
                    evaluate(log, cell["name"], cell["target"], cell["sigma"], i, sign, args.decoding_seed)
                    h.par.restore()
                    restored = restored and h.par.is_restored()
            print(f"behaviour: {cell['name']} target {cell['target']:g} done", flush=True)
    val_loss_after = evaluate_loss(model, val_examples, tokenizer.pad_token_id)

    rows = read_jsonl(evals_path)
    result = {
        "adapter": {"run": adapter_dir.parent.name, "weights": adapter_dir.name, "sha256": adapter_hash, "base_model": cfg["model_name"], "revision": cfg["revision"]},
        "prompts": {"name": manifest["name"], "sha256": manifest["files"]["prompts.jsonl"]["sha256"]},
        "parameterizations": {"projection": handles["projection"].par.describe(), "rank": handles["rank"].par.describe(),
                              "full": {"name": "full_adapter_per_tensor", "dim": sum(p.numel() for p in handles["full"].par.params.values())}},
        "setup": setup, "norms": norms, "unperturbed_validation_loss": val_loss_before, "analysis": analyze(rows, norms, prompts, setup),
        "cost": {"models": sum(r["name"] != "sft" for r in rows), "candidates": len(rows) * len(prompts) * args.num_samples,
                 "generation_seconds": round(sum(r["seconds"] for r in rows), 1), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "oracle_calls_total": 0},
        "checks": {"zero_is_exact": zero_exact, "projection_rebuilt_identically": rebuilt, "restored_after_every_model": restored, "rank_scaling_leaves_lora_a": a_unchanged,
                   "base_weights_unchanged": base_weights_digest(model) == base_digest, "adapter_file_unchanged": file_sha256(weights_file(adapter_dir)) == adapter_hash,
                   "validation_loss_unchanged": val_loss_after == val_loss_before},
        "git": git_state(), "packages": {n: importlib.metadata.version(n) for n in ("torch", "transformers", "peft", "numpy")},
        "environment": env_info.collect(), "command": " ".join(sys.argv),
    }
    (out_dir / "calibration.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (out_dir / "report.md").write_text(render_report(result))
    print(render_report(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
