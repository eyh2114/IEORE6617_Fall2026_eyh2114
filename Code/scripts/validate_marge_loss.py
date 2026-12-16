#!/usr/bin/env python
"""MargE baseline, B1: the loss and the likelihood helper on the real model. No oracle queries, no training.

    python scripts/validate_marge_loss.py --adapter-dir checkpoints/sft/pilot-r16-lr1e-4-seed0/adapter_final \
        --out-dir results/marge/loss-validation-160m-step98

Takes an SFT adapter and the GA-derived training pairs (SFT dataset v1, whose
rewards need no oracle call) and measures, at the start of a MargE round (the
reference policy is the policy itself):

1. the completion log-probabilities: agreement with the SFT loss, and how much
   they move with the batch they are computed in (the tolerance within which
   policy and reference agree before the first update);
2. for several normalization batches, the three parts of the loss gradient with
   respect to the adapter (reward, importance-weighted likelihood,
   regularization), their norms and directions;
3. reward sensitivity: the gradient with the true rewards against permuted
   rewards and no rewards, and the batch of one, where the reward must vanish.

Nothing is updated: the adapter file is read, never written, and no optimizer
step is taken. Runs on a CPU (slowly) or a GPU. Writes ``validation.json`` and
``report.md``.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_sft_checkpoints import git_state, read_jsonl, sha256  # noqa: E402
from llome_es import env_info  # noqa: E402

SFT_DATASET = ROOT / "data" / "sft" / "f2_seed50494-n1000-g10-ga50494-init50494-v1"
SELECTED = ROOT / "results" / "sft" / "selected_checkpoints.json"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--adapter-dir", type=Path, required=True, help="adapter folder; its parent holds the training run's run.json")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=64, help="normalization batch size")
    p.add_argument("--batches", type=int, default=4)
    p.add_argument("--seed", type=int, default=0, help="order of the training pairs, and the reward permutation")
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--lambda-reg", type=float, default=10.0, help="the lambda the gradients are computed at (positive)")
    p.add_argument("--lambdas", type=float, nargs="+", default=[10.0, 1.0, 0.2], help="lambdas the parts are also reported for (they follow by rescaling the regularization part)")
    p.add_argument("--float64-check", action="store_true", help="repeat the first batch with the model in float64, where rounding is negligible (slower, more memory)")
    p.add_argument("--attention-kernel", choices=("math", "default"), default="math",
                   help="'math' is what MargE uses; 'default' lets PyTorch choose (on a GPU the memory-efficient kernel, whose float32 gradients are inaccurate): a diagnostic")
    p.add_argument("--note", default=None, help="free text recorded with the result, e.g. what the adapter is")
    return p.parse_args()


def recorded_path(path: Path) -> str:
    """A path for the result file: relative to the repository, or its last two parts if it lies outside (no machine or user names in committed results)."""
    path = path.resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else f"<outside the repository>/{path.parent.name}/{path.name}"


def recorded_command(argv: list[str]) -> str:
    return " ".join(recorded_path(Path(a)) if Path(a).is_absolute() else a.replace("\\", "/") for a in argv)


def summary(values: list[float]) -> dict:
    return {"mean": statistics.fmean(values), "min": min(values), "max": max(values)}


def render_report(r: dict) -> str:
    a, lp, g, n = r["adapter"], r["logprobs"], r["gradients"], r["numerics"]
    s = g["summary"]
    lines = [
        "# MargE loss validation (B1)", "",
        f"Adapter `{a['dir']}` (SHA-256 `{a['sha256'][:16]}`), base `{a['base_model']}`; "
        + ("**the selected SFT checkpoint**." if a["is_selected_sft_checkpoint"] else "**not the selected SFT checkpoint**."),
    ]
    if r.get("note"):
        lines += ["", f"Note: {r['note']}"]
    lines += [
        "", f"Device `{r['device']}`, float32 model, log-softmax in float64. Dropout off. No oracle queries, no optimizer step. Written by `scripts/validate_marge_loss.py`.",
        "", f"Attention kernel for likelihoods and gradients: **{n['likelihood_attention_kernel']}**"
            + (" (what MargE uses)." if n["likelihood_attention_kernel"] == "math" else " (**a diagnostic, not what MargE uses**: PyTorch's choice, on a GPU the memory-efficient kernel).")
            + f" TF32: matmul {n['cuda_matmul_allow_tf32']}, cuDNN {n['cudnn_allow_tf32']}; float32 matmul precision `{n['float32_matmul_precision']}`; "
              f"parameters {', '.join(n['parameter_dtypes'])}; dropout modules active: {n['dropout_modules_active']} of {n['dropout_modules']}.", "",
        "## Completion log-probabilities", "",
        f"- {lp['train_pairs']:,} training pairs; completion length {lp['completion_tokens']} tokens, prompt {lp['prompt_tokens']} tokens.",
        f"- Reward of every pair recomputed from the stored fitness equals the stored improvement: {lp['rewards_equal_stored_improvement']}.",
        f"- Validation loss from the helper {lp['val_loss_from_helper']:.6f}, from the SFT code {lp['val_loss_from_sft_code']:.6f} (difference {lp['val_loss_difference']:.2e}).",
        f"- The same {lp['batch_dependence']['examples']} pairs scored in batches of {', '.join(str(b) for b in lp['batch_dependence']['batch_sizes'])}: "
        f"largest difference in `log pi(y|x)` {lp['batch_dependence']['max_abs_difference']:.2e} (values are around {lp['batch_dependence']['mean_logp']:.2f}).",
        "", "## Gradient of the loss, by part", "",
        f"alpha = {r['alpha']:g}, lambda = {r['lambda_reg']:g}, normalization batch {r['batch_size']}, literal batch mean. Reference = policy (start of a round), so the weights are uniform.",
        "Norms are of the gradient with respect to all trainable adapter tensors.", "",
        "| Batch | Mean reward | Reward std | Loss | Target term | Regularization term | Gradient: total | reward part | likelihood part | regularization part | reward / regularization | cos(reward, total) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for b in g["batches"]:
        d = b["decomposition"]
        lines.append(f"| {b['batch']} | {b['reward_mean']:.5f} | {b['reward_std']:.5f} | {b['loss']:.4f} | {b['target_term']:.3e} | {b['regularization_term']:.4f} | {d['total_norm']:.4e} | "
                     f"{d['reward_norm']:.3e} | {d['likelihood_norm']:.3e} | {d['regularization_norm']:.4e} | {d['reward_over_regularization']:.2e} | {d['cosine_reward_total']:+.3f} |")
    lines += [
        "",
        f"- Reward part over regularization part: mean {s['reward_over_regularization']['mean']:.2e} (range {s['reward_over_regularization']['min']:.2e} to {s['reward_over_regularization']['max']:.2e}).",
        f"- Reward part over total gradient: mean {s['reward_over_total']['mean']:.2e}.",
        f"- Likelihood part over regularization part: mean {s['likelihood_over_regularization']['mean']:.2e}.",
        f"- With everything else fixed, the regularization part would have the reward part's norm at lambda = {s['lambda_with_equal_reward_and_regularization_norms']['mean']:.2e}.",
        f"- Largest difference between the sum of the parts and autograd's gradient: {s['max_decomposition_error']:.2e}.",
        "", "## By lambda", "",
        "The reward and likelihood parts do not depend on lambda and the regularization part is proportional to it, so the same batches give every lambda. Means over the batches.", "",
        "| lambda | Total gradient norm | reward / regularization | reward / total | likelihood / total | cos(reward, total) | cos(likelihood, total) | cos(regularization, total) | "
        "rounding / total | rounding / reward part |", "|---|---|---|---|---|---|---|---|---|---|",
        *[f"| {x['lambda_reg']:g} | {x['total_norm']:.4e} | {x['reward_over_regularization']:.2e} | {x['reward_over_total']:.2e} | {x['likelihood_over_total']:.2e} | "
          f"{x['cosine_reward_total']:+.3f} | {x['cosine_likelihood_total']:+.3f} | {x['cosine_regularization_total']:+.4f} | {x['rounding_over_total']:.2e} | "
          f"{x['rounding_over_reward_part']:.2f} |" for x in s["by_lambda"]],
        "", "Rounding is the float32 difference between one batch and two halves; see \"Rounding floor\".",
        "", "## Reward sensitivity", "",
        "| Batch | norm(gradient with rewards - gradient with no rewards) | norm(gradient with rewards - gradient with permuted rewards) | relative to the total gradient |", "|---|---|---|---|",
    ]
    for b in g["batches"]:
        lines.append(f"| {b['batch']} | {b['sensitivity']['true_minus_zero_norm']:.3e} | {b['sensitivity']['true_minus_permuted_norm']:.3e} | {b['sensitivity']['true_minus_permuted_over_total']:.2e} |")
    lines += ["", "## Rounding floor", "",
              "The same gradient computed twice: in one batch, and in two halves with the whole batch's derivative coefficients held fixed (the two-pass method for a logical batch that",
              "does not fit in memory). The two are mathematically identical; the difference is float32 rounding in the forward and backward passes.", "",
              "| Batch | norm(whole batch - two halves) | relative to the total gradient | relative to the reward part | norm(sum of parts - autograd) | relative to the reward part | largest change of `log pi(y|x)` between the two batchings |",
              "|---|---|---|---|---|---|---|"]
    for b in g["batches"]:
        x = b["rounding"]
        lines.append(f"| {b['batch']} | {x['whole_batch_minus_two_halves_norm']:.3e} | {x['over_total']:.2e} | {x['over_reward_part']:.2f} | {x['parts_minus_autograd_norm']:.3e} | "
                     f"{x['parts_minus_autograd_over_reward_part']:.2f} | {x['max_logp_difference_between_batchings']:.2e} |")
    lines += ["", f"Rounding difference over the reward part: mean {s['rounding_over_reward_part']['mean']:.2f} (range {s['rounding_over_reward_part']['min']:.2f} to {s['rounding_over_reward_part']['max']:.2f})."]
    if g.get("float64_check"):
        f = g["float64_check"]
        lines += ["", "With the model itself in float64 (first batch only):", "",
                  f"- whole batch against two halves: {f['whole_batch_minus_two_halves_norm']:.1e}; sum of parts against autograd: {f['decomposition']['decomposition_error_norm']:.1e}; "
                  f"`log pi(y|x)` between batchings: {f['max_logp_difference_between_batchings']:.1e}. The differences above are rounding, not a difference in what is computed.",
                  f"- reward part over regularization part: {f['decomposition']['reward_over_regularization']:.3e} (float32 model: {f['float32']['reward_over_regularization']:.3e}); "
                  f"the float32 reward part differs from the float64 one by {f['reward_part_float32_minus_float64_relative']:.1e} of its norm."]
    one = g["singleton"]
    lines += ["", f"Batch of one ({one['examples']} examples, each alone): largest reward-part gradient norm {one['max_reward_norm']:.1e}; "
                  f"`marge_loss` refuses such a batch: {one['refused_by_default']}.",
              "", "## Cost", "",
              f"- {r['cost']['seconds']:.0f} s in total; a forward pass with four backward passes on a batch of {r['batch_size']}: {r['cost']['seconds_per_batch']:.1f} s."
              + (f" Peak GPU memory {r['cost']['gpu_peak_memory_mib_float32_batches']:.0f} MiB for the float32 batches (the graph of a batch of {r['batch_size']} kept for the diagnostics' "
                 f"extra backward passes and two more forward passes of half batches); {r['cost']['gpu_peak_memory_mib']:.0f} MiB including the float64 repeat, if it was run."
                 if r["cost"]["gpu_peak_memory_mib"] is not None else ""),
              f"- Trainable parameters: {a['trainable_parameters']:,} in {a['trainable_tensors']} tensors."]
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    if args.batch_size < 2:
        raise SystemExit("the normalization batch needs at least two examples")
    if not args.lambda_reg > 0 or any(not lam > 0 for lam in args.lambdas):
        raise SystemExit("lambda must be positive")

    import numpy as np
    import torch

    from llome_es.marge import (completion_logps, gradient_by_part, gradient_decomposition, improvement_rewards, logp_coefficients, marge_loss, numerics_settings,
                                score_completions, set_attention_kernel)
    from llome_es.sft.modeling import default_device, load_tokenizer, load_trained
    from llome_es.sft.tokenization import collate
    from llome_es.sft.training import encode_records, evaluate_loss, file_sha256, weights_file

    started = time.perf_counter()
    adapter_dir = args.adapter_dir.resolve()
    adapter_hash = file_sha256(weights_file(adapter_dir))
    cfg = json.loads((adapter_dir.parent / "run.json").read_text())["config"]
    selected = json.loads(SELECTED.read_text(encoding="utf-8"))["checkpoints"]["primary_es_initialization"]
    is_selected = adapter_hash == selected["files_sha256"][f"{selected['weights_folder']}/adapter_model.safetensors"]

    device = default_device()
    tokenizer = load_tokenizer(cfg["model_name"], cfg["revision"])
    model = load_trained(adapter_dir, cfg).to(device).eval()  # evaluation mode: dropout off, as MargE trains
    for name, p in model.named_parameters():
        p.requires_grad_("lora_" in name)
    params = [p for p in model.parameters() if p.requires_grad]
    pad_id = tokenizer.pad_token_id
    set_attention_kernel(args.attention_kernel)
    numerics = numerics_settings(model)

    train_records = read_jsonl(SFT_DATASET / "train.jsonl")
    val_records = read_jsonl(SFT_DATASET / "val.jsonl")
    train = encode_records(tokenizer, train_records, None)
    val = encode_records(tokenizer, val_records, None)
    rewards_all = improvement_rewards([r["input_fitness"] for r in train_records], [r["target_fitness"] for r in train_records])

    # ---- 1. the likelihood helper on the real model
    val_logps, val_lengths = score_completions(model, val, pad_id, batch_size=min(64, args.batch_size))
    helper_loss = -float(val_logps.sum()) / int(val_lengths.sum())
    sft_loss = evaluate_loss(model, val, pad_id, batch_size=min(64, args.batch_size))
    probe = train[: min(64, len(train))]
    sizes = [1, 16, min(64, len(probe))]
    scored = [score_completions(model, probe, pad_id, batch_size=b)[0] for b in sizes]
    logprobs = {
        "train_pairs": len(train), "val_pairs": len(val),
        "completion_tokens": sorted({len(e.input_ids) - e.prompt_length for e in train + val}),
        "prompt_tokens": sorted({e.prompt_length for e in train + val}),
        "rewards_equal_stored_improvement": rewards_all.tolist() == [r["improvement"] for r in train_records],
        "val_loss_from_helper": helper_loss, "val_loss_from_sft_code": sft_loss, "val_loss_difference": abs(helper_loss - sft_loss),
        "batch_dependence": {"examples": len(probe), "batch_sizes": sizes, "mean_logp": float(scored[0].mean()),
                             "max_abs_difference": float(max(np.abs(s - scored[0]).max() for s in scored[1:]))},
    }
    print(json.dumps(logprobs, indent=1))

    # ---- 2. and 3. gradient parts and reward sensitivity, batch by batch
    order = np.random.default_rng(args.seed).permutation(len(train))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    batches, batch_seconds = [], []
    for b in range(args.batches):
        indices = order[b * args.batch_size : (b + 1) * args.batch_size]
        if len(indices) < args.batch_size:
            break
        t0 = time.perf_counter()
        data = {k: v.to(device) for k, v in collate([train[i] for i in indices], pad_id).items()}
        rewards = torch.tensor(rewards_all[indices], dtype=torch.float64, device=device)
        logps, lengths = completion_logps(model, data)
        reference = logps.detach().clone()  # the start of a round: the reference is the policy
        out = marge_loss(logps, reference, lengths, rewards, alpha=args.alpha, lambda_reg=args.lambda_reg)
        d = gradient_decomposition(logps, reference, lengths, rewards, params, alpha=args.alpha, lambda_reg=args.lambda_reg)
        permuted = rewards[torch.as_tensor(np.random.default_rng([args.seed, b]).permutation(len(indices)), device=device)]
        c_true = logp_coefficients(logps, reference, lengths, rewards, alpha=args.alpha, lambda_reg=args.lambda_reg)["reward"]
        c_perm = logp_coefficients(logps, reference, lengths, permuted, alpha=args.alpha, lambda_reg=args.lambda_reg)["reward"]
        diff = gradient_by_part(logps, {"true_minus_permuted": c_true - c_perm}, params)["true_minus_permuted"]
        batch_seconds.append(time.perf_counter() - t0)

        # Rounding floor: the same gradient computed in one batch and in two halves (each half a new forward
        # pass, with the derivative coefficients of the whole batch held fixed). Mathematically identical.
        # Done part by part, so that the same quantities follow for any lambda (only the regularization part scales with it).
        coefficients = logp_coefficients(logps, reference, lengths, rewards, alpha=args.alpha, lambda_reg=args.lambda_reg)
        parts = gradient_by_part(logps, coefficients, params)
        half_parts = {name: torch.zeros_like(g) for name, g in parts.items()}
        half_logps = []
        for piece in (slice(0, len(indices) // 2), slice(len(indices) // 2, len(indices))):
            lp, _ = completion_logps(model, {k: v[piece] for k, v in data.items()})
            for name, g in gradient_by_part(lp, {name: c[piece] for name, c in coefficients.items()}, params).items():
                half_parts[name] += g
            half_logps.append(lp.detach())
        noise = {name: half_parts[name] - parts[name] for name in parts}
        rounding = float(sum(noise.values()).norm())
        by_lambda = []
        for lam in args.lambdas:
            scale = lam / args.lambda_reg
            total = parts["reward"] + parts["likelihood"] + scale * parts["regularization"]
            wobble = float((noise["reward"] + noise["likelihood"] + scale * noise["regularization"]).norm())
            norm = float(total.norm())
            cosine = {name: float(parts[name] @ total) / (float(parts[name].norm()) * norm) for name in parts}
            by_lambda.append({
                "lambda_reg": lam, "total_norm": norm, "regularization_norm": scale * d["regularization_norm"],
                "reward_over_regularization": d["reward_norm"] / (scale * d["regularization_norm"]), "reward_over_total": d["reward_norm"] / norm,
                "likelihood_over_total": d["likelihood_norm"] / norm,
                "cosine_reward_total": cosine["reward"], "cosine_likelihood_total": cosine["likelihood"], "cosine_regularization_total": cosine["regularization"],
                "rounding_norm": wobble, "rounding_over_total": wobble / norm, "rounding_over_reward_part": wobble / d["reward_norm"],
            })
        if b == 0 and args.float64_check:
            first = {"indices": indices, "reward_part": parts["reward"].cpu()}
        batches.append({
            "batch": b, "examples": len(indices),
            "reward_mean": float(rewards.mean()), "reward_std": float(rewards.std(unbiased=False)), "reward_min": float(rewards.min()), "reward_max": float(rewards.max()),
            "mean_logp_per_token": float((logps.detach() / lengths).mean()), "std_logp_per_token": float((logps.detach() / lengths).std(unbiased=False)),
            "loss": float(out.loss.detach()), "target_term": float(out.target.detach()), "regularization_term": float(out.regularization.detach()),
            "decomposition": d, "by_lambda": by_lambda,
            "sensitivity": {"true_minus_zero_norm": d["reward_norm"], "true_minus_permuted_norm": float(diff.norm()),
                            "true_minus_permuted_over_total": float(diff.norm()) / d["total_norm"]},
            "rounding": {"whole_batch_minus_two_halves_norm": rounding, "over_total": rounding / d["total_norm"], "over_reward_part": rounding / d["reward_norm"],
                         "parts_minus_autograd_norm": d["decomposition_error_norm"], "parts_minus_autograd_over_reward_part": d["decomposition_error_norm"] / d["reward_norm"],
                         "max_logp_difference_between_batchings": float((torch.cat(half_logps) - logps.detach()).abs().max())},
        })
        print(f"batch {b}: reward/regularization {d['reward_over_regularization']:.3e}, reward/total {d['reward_over_total']:.3e}, {batch_seconds[-1]:.1f} s")
        print(f"         rounding (whole batch against two halves) {rounding:.3e} = {rounding / d['reward_norm']:.2f} of the reward part")
        del logps, out, data

    float32_peak = round(torch.cuda.max_memory_allocated(device) / 1024**2, 1) if device.type == "cuda" else None

    # ---- the batch of one
    singles = []
    for i in order[:4]:
        data = {k: v.to(device) for k, v in collate([train[i]], pad_id).items()}
        logps, lengths = completion_logps(model, data)
        r = torch.tensor(rewards_all[[i]], dtype=torch.float64, device=device)
        singles.append(gradient_decomposition(logps, logps.detach().clone(), lengths, r, params, alpha=args.alpha, lambda_reg=args.lambda_reg)["reward_norm"])
    try:
        marge_loss(logps, logps.detach().clone(), lengths, r)
        refused = False
    except ValueError:
        refused = True

    # ---- the first batch again with the model in float64: the same mathematics with negligible rounding
    float64 = None
    if args.float64_check:
        del logps
        if device.type == "cuda":
            torch.cuda.empty_cache()
        model = model.double()
        indices = first["indices"]
        data = {k: v.to(device) for k, v in collate([train[i] for i in indices], pad_id).items()}
        rewards = torch.tensor(rewards_all[indices], dtype=torch.float64, device=device)
        logps, lengths = completion_logps(model, data)
        reference = logps.detach().clone()
        d64 = gradient_decomposition(logps, reference, lengths, rewards, params, alpha=args.alpha, lambda_reg=args.lambda_reg)
        coefficients = logp_coefficients(logps, reference, lengths, rewards, alpha=args.alpha, lambda_reg=args.lambda_reg)
        c_total = coefficients["reward"] + coefficients["likelihood"] + coefficients["regularization"]
        whole = gradient_by_part(logps, {"total": c_total}, params)["total"]
        reward_part = gradient_by_part(logps, {"reward": coefficients["reward"]}, params)["reward"].cpu()
        whole_logps = logps.detach().clone()
        del logps  # frees the graph of the whole batch: with it kept, the two half batches do not fit in float64 with the math attention kernel
        torch.cuda.empty_cache() if device.type == "cuda" else None
        halves, half_logps = torch.zeros_like(whole), []
        for piece in (slice(0, len(indices) // 2), slice(len(indices) // 2, len(indices))):
            lp, _ = completion_logps(model, {k: v[piece] for k, v in data.items()})
            halves += gradient_by_part(lp, {"total": c_total[piece]}, params)["total"]
            half_logps.append(lp.detach())
        float64 = {
            "batch": 0, "decomposition": d64,
            "whole_batch_minus_two_halves_norm": float((halves - whole).norm()),
            "max_logp_difference_between_batchings": float((torch.cat(half_logps) - whole_logps).abs().max()),
            "reward_part_float32_minus_float64_relative": float((first["reward_part"] - reward_part).norm() / reward_part.norm()),
            "float32": {k: batches[0]["decomposition"][k] for k in ("reward_norm", "regularization_norm", "reward_over_regularization")},
        }
        print(f"float64: reward/regularization {d64['reward_over_regularization']:.3e}; whole batch against two halves {float64['whole_batch_minus_two_halves_norm']:.1e}")

    ratios = [b["decomposition"]["reward_over_regularization"] for b in batches]
    result = {
        "purpose": "MargE baseline B1: loss and likelihood helper on the real model; no oracle queries, no optimizer step",
        "note": args.note,
        "adapter": {"dir": recorded_path(adapter_dir), "sha256": adapter_hash,
                    "is_selected_sft_checkpoint": is_selected, "base_model": cfg["model_name"], "revision": cfg["revision"], "lora": cfg["lora"],
                    "trainable_parameters": sum(p.numel() for p in params), "trainable_tensors": len(params)},
        "dataset": {"name": SFT_DATASET.name, "train_sha256": sha256(SFT_DATASET / "train.jsonl"), "val_sha256": sha256(SFT_DATASET / "val.jsonl")},
        "alpha": args.alpha, "lambda_reg": args.lambda_reg, "batch_size": args.batch_size, "seed": args.seed, "device": str(device),
        "numerics": numerics,
        "logprobs": logprobs,
        "gradients": {
            "batches": batches,
            "summary": {
                "reward_over_regularization": summary(ratios),
                "reward_over_total": summary([b["decomposition"]["reward_over_total"] for b in batches]),
                "reward_over_likelihood": summary([b["decomposition"]["reward_over_likelihood"] for b in batches]),
                "likelihood_over_regularization": summary([b["decomposition"]["likelihood_norm"] / b["decomposition"]["regularization_norm"] for b in batches]),
                "lambda_with_equal_reward_and_regularization_norms": summary([args.lambda_reg * x for x in ratios]),
                "max_decomposition_error": max(b["decomposition"]["decomposition_error"] for b in batches),
                "rounding_over_reward_part": summary([b["rounding"]["over_reward_part"] for b in batches]),
                "rounding_over_total": summary([b["rounding"]["over_total"] for b in batches]),
                "by_lambda": [{"lambda_reg": lam, **{key: statistics.fmean(b["by_lambda"][i][key] for b in batches) for key in batches[0]["by_lambda"][i] if key != "lambda_reg"}}
                              for i, lam in enumerate(args.lambdas)],
            },
            "singleton": {"examples": len(singles), "max_reward_norm": max(singles), "refused_by_default": refused},
            "float64_check": float64,
        },
        "oracle_calls_total": 0, "oracle_calls_unique": 0,
        "cost": {"seconds": round(time.perf_counter() - started, 1), "seconds_per_batch": statistics.fmean(batch_seconds),
                 "gpu_peak_memory_mib": round(torch.cuda.max_memory_allocated(device) / 1024**2, 1) if device.type == "cuda" else None,
                 "gpu_peak_memory_mib_float32_batches": float32_peak,
                 "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"},
        "adapter_file_unchanged": file_sha256(weights_file(adapter_dir)) == adapter_hash,
        "git": git_state(), "packages": {n: importlib.metadata.version(n) for n in ("torch", "transformers", "peft", "numpy")},
        "environment": env_info.collect(), "command": recorded_command(sys.argv),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "validation.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.out_dir / "report.md").write_text(render_report(result), encoding="utf-8")
    print(f"wrote {args.out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
