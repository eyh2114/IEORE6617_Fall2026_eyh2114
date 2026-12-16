#!/usr/bin/env python
"""M3C: compare several adapters of one SFT run on the evaluation prompts.

    python scripts/evaluate_sft_checkpoints.py --run-dir checkpoints/sft/e3-r16-lr1e-4-seed0 \\
        --adapters adapter_epoch1 adapter_epoch2 adapter_epoch3 --temperatures 0.2 0.4 \\
        --out-dir results/sft/e3-r16-lr1e-4-seed0

Every adapter is evaluated the same way: greedy decoding (one output per prompt)
and sampling at each temperature (``--num-samples`` per prompt), on the same
prompts, in float32, with top_p 1.0 and no top-k. The sampling seed is reset
before every (adapter, temperature) pair, and the batch size is fixed, so two
adapters with the same weights give the same outputs.

Parsed outputs are scored through one ``TrackedOracle`` per adapter, with its
own experiment id, ledger and hard budget. These are evaluation queries.
Writes ``checkpoint_metrics.json`` and ``checkpoint_report.md`` (committed) and
``generations_*.jsonl`` and ``ledger_*.jsonl`` (not committed).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llome_es import env_info  # noqa: E402
from llome_es.oracle import TrackedOracle, load_f2  # noqa: E402
from llome_es.sft.evaluation import Generation, compute_metrics  # noqa: E402
from llome_es.sft.modeling import default_device, generate_completions, load_base_model, load_tokenizer  # noqa: E402
from llome_es.sft.parsing import parse_generation  # noqa: E402
from llome_es.sft.training import encode_records, evaluate_loss  # noqa: E402

DEFAULT_DATASET = ROOT / "data" / "sft" / "f2_seed50494-n1000-g10-ga50494-init50494-v1"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--adapters", nargs="+", required=True, help="adapter folders inside --run-dir")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--temperatures", type=float, nargs="+", default=[0.2, 0.4])
    p.add_argument("--num-prompts", type=int, default=200)
    p.add_argument("--num-samples", type=int, default=4)
    p.add_argument("--sampling-seed", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--infeasible-reward", type=float, default=-1.0)
    return p.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_state() -> dict:
    def git(*args: str) -> str | None:
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True, timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    status = git("status", "--porcelain")
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(status) if status is not None else None}


def fmt(value, digits=4) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}" if isinstance(value, float) else f"{value:,}"


def pct(count, total) -> str:
    return f"{count:,} ({100 * count / total:.1f}%)" if total else "n/a"


ROWS = [
    ("Generations", lambda m: fmt(m["generations"])),
    ("Parse success", lambda m: pct(m["parsed"], m["generations"])),
    ("Feasible", lambda m: pct(m["feasible"], m["generations"])),
    ("Feasible, of parsed", lambda m: pct(m["feasible"], m["parsed"])),
    ("Improved (fitter than the prompt)", lambda m: pct(m["improved"], m["generations"])),
    ("Worse than the prompt (feasible)", lambda m: pct(m["worse"], m["generations"])),
    ("Copies of the prompt", lambda m: pct(m["copies"], m["generations"])),
    ("Unique outputs", lambda m: fmt(m["unique_outputs"])),
    ("Unique feasible outputs", lambda m: fmt(m["unique_feasible_outputs"])),
    ("Mean unique outputs per prompt", lambda m: fmt(m["mean_unique_outputs_per_prompt"], 2)),
    ("Mean fitness change, all generations", lambda m: fmt(m["mean_fitness_change_all"], 5)),
    ("Mean fitness change, feasible only", lambda m: fmt(m["mean_fitness_change_of_feasible"], 5)),
    ("Best fitness", lambda m: fmt(m["best_fitness"], 6)),
    ("Hamming distance to prompt: mean", lambda m: fmt(m["hamming"]["mean"], 2)),
    ("Hamming distance to prompt: median", lambda m: fmt(float(m["hamming"]["median"]), 1) if m["hamming"]["median"] is not None else "n/a"),
    ("Hamming distance to prompt: max", lambda m: fmt(m["hamming"]["max"])),
    ("Invalid: wrong length", lambda m: fmt(m["invalid_reasons"].get("wrong length", 0))),
    ("Invalid: no closing bracket", lambda m: fmt(m["invalid_reasons"].get("no closing bracket", 0))),
    ("**Search:** prompts with at least one improvement", lambda m: pct(m["prompts_with_an_improvement"], m["prompts"])),
    ("**Search:** mean best improvement per prompt, input as fallback", lambda m: fmt(m["mean_best_improvement_with_fallback"], 5)),
    ("**Search:** distinct improving sequences", lambda m: fmt(m["distinct_improving_sequences"])),
    ("**Search:** mean distinct feasible non-copies per prompt", lambda m: fmt(m["mean_distinct_feasible_non_copies_per_prompt"], 2)),
    ("Oracle submissions", lambda m: fmt(m["oracle"]["oracle_calls_total"])),
    ("New oracle evaluations", lambda m: fmt(m["oracle"]["oracle_calls_unique"])),
]


def render_report(result: dict) -> str:
    adapters, modes = result["adapters"], result["modes"]
    d = result["decoding"]
    lines = [
        f"# SFT checkpoints: {result['run']}",
        "",
        f"Adapters {', '.join(f'`{a}`' for a in adapters)} on the first {result['prompts']['count']} evaluation prompts, float32,",
        f"up to {d['max_new_tokens']} new tokens, cut after the first `]`. Greedy: one output per prompt. Sampling:",
        f"{d['num_samples']} per prompt, seed {d['sampling_seed']} reset for every adapter and temperature, top_p 1.0, no top-k.",
        "Written by `scripts/evaluate_sft_checkpoints.py`.",
        "",
        "Percentages are of all generations unless the row says otherwise. \"Mean fitness",
        "change, all generations\" counts an unparseable or infeasible output as fitness 0.",
        "\"Mean best improvement per prompt\" is max(0, best feasible output - input) averaged",
        "over all prompts, so a prompt with no improving candidate contributes 0.",
        f"Prompt fitness: mean {fmt(result['prompts']['mean_fitness'], 5)}, maximum {fmt(result['prompts']['max_fitness'], 6)}.",
        "",
        "## Validation loss",
        "",
        "| Adapter | Step | Validation loss | Weights SHA-256 (first 12) |",
        "|---|---|---|---|",
    ]
    for a in adapters:
        info = result["adapter_info"][a]
        lines.append(f"| {a} | {fmt(info['step'])} | {fmt(info['validation_loss'])} | `{info['sha256'][:12]}` |")
    for mode in modes:
        lines += ["", f"## {mode}", "", "| Metric | " + " | ".join(adapters) + " |", "|---|" + "---|" * len(adapters)]
        lines += [f"| {label} | " + " | ".join(cell(result["metrics"][a][mode]) for a in adapters) + " |" for label, cell in ROWS]
    lines += ["", "## Oracle queries (evaluation only)", "", "| Adapter | Experiment id | Submissions | New evaluations | Cache hits | Budget |", "|---|---|---|---|---|---|"]
    for a in adapters:
        o = result["oracle"][a]
        lines.append(f"| {a} | `{o['experiment_id']}` | {o['oracle_calls_total']:,} | {o['oracle_calls_unique']:,} | {o['cache_hits']:,} | {o['budget']:,} |")
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "checkpoint_metrics.json").exists():
        raise SystemExit(f"{out_dir} already holds a checkpoint evaluation; use a new folder")

    from peft import PeftModel

    run = json.loads((args.run_dir / "run.json").read_text())
    manifest = json.loads((args.dataset_dir / "manifest.json").read_text())
    prompts_path = args.dataset_dir / "eval_prompts.jsonl"
    if sha256(prompts_path) != manifest["files"]["eval_prompts.jsonl"]["sha256"]:
        raise SystemExit("eval_prompts.jsonl does not match the hash in the dataset's manifest")
    prompts = read_jsonl(prompts_path)[: args.num_prompts]
    texts_in = [p["prompt"] for p in prompts]
    modes = ["greedy"] + [f"T = {t}" for t in args.temperatures]

    device = default_device()
    tokenizer = load_tokenizer(run["config"]["model_name"], run["config"]["revision"])
    val_examples = encode_records(tokenizer, read_jsonl(args.dataset_dir / "val.jsonl"), None)
    val_by_step = {h["step"]: h["val_loss"] for h in run["history"] if "val_loss" in h}
    decoding = {"temperatures": args.temperatures, "num_samples": args.num_samples, "sampling_seed": args.sampling_seed,
                "top_p": 1.0, "top_k": 0, "max_new_tokens": args.max_new_tokens, "batch_size": args.batch_size, "precision": "float32"}
    budget = len(prompts) * (1 + args.num_samples * len(args.temperatures))

    metrics, oracle_counts, adapter_info, seconds = {}, {}, {}, {}
    for adapter in args.adapters:
        adapter_dir = args.run_dir / adapter
        weights_hash = sha256(adapter_dir / "adapter_model.safetensors")
        model = PeftModel.from_pretrained(load_base_model(run["config"]["model_name"], run["config"]["revision"]), str(adapter_dir)).to(device).eval()
        val_loss = evaluate_loss(model, val_examples, tokenizer.pad_token_id)
        epoch = re.fullmatch(r"adapter_epoch(\d+)", adapter)
        step = int(epoch.group(1)) * run["steps_per_epoch"] if epoch else (run["best_val"]["step"] if adapter == "adapter_best" else run["steps"])
        if abs(val_by_step[step] - val_loss) > 1e-3 * val_loss:
            raise SystemExit(f"{adapter}: validation loss {val_loss} is not the run's {val_by_step[step]} at step {step}")
        adapter_info[adapter] = {"sha256": weights_hash, "validation_loss": val_loss, "step": step}
        config = {
            "purpose": "sft_checkpoint_evaluation",
            "instance_id": load_f2().instance_id,
            "base_model": run["config"]["model_name"],
            "revision": run["config"]["revision"],
            "adapter": {"run": args.run_dir.name, "which": adapter, "sha256": weights_hash, "lora": run["config"]["lora"]},
            "decoding": decoding,
            "reward": {"infeasible_reward": args.infeasible_reward},
            "dataset": {"name": manifest["name"], "eval_prompts_sha256": manifest["files"]["eval_prompts.jsonl"]["sha256"],
                        "prompt_ids": [p["prompt_id"] for p in prompts]},
        }
        oracle = TrackedOracle(
            load_f2(), budget=budget, ledger_path=out_dir / f"ledger_{adapter}.jsonl",
            experiment_id=f"sft-ckpt-eval-{args.run_dir.name}-{adapter}", config=config, infeasible_reward=args.infeasible_reward,
        )
        metrics[adapter] = {}
        started = time.perf_counter()
        for mode, temperature in zip(modes, [None] + list(args.temperatures)):
            if temperature is None:
                outputs = generate_completions(model, tokenizer, texts_in, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
            else:
                torch.manual_seed(args.sampling_seed)
                torch.cuda.manual_seed_all(args.sampling_seed)
                outputs = generate_completions(
                    model, tokenizer, texts_in, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
                    do_sample=True, temperature=temperature, num_return_sequences=args.num_samples,
                )
            flat = [(p, text) for p, group in zip(prompts, outputs) for text in group]
            parsed = [parse_generation(text) for _, text in flat]
            valid = [k for k, seq in enumerate(parsed) if seq is not None]
            fitness: dict[int, float | None] = {}
            before = oracle.counters()
            if valid:
                scored = oracle.score(np.array([parsed[k] for k in valid]), context={"mode": mode})
                for k, raw, ok in zip(valid, scored.raw, scored.feasible):
                    fitness[k] = float(raw) if ok else None
            after = oracle.counters()
            generations = [
                Generation(p["prompt_id"], tuple(p["sequence"]), p["fitness"], text,
                           tuple(parsed[k]) if parsed[k] is not None else None, fitness.get(k))
                for k, (p, text) in enumerate(flat)
            ]
            m = compute_metrics(generations)
            m["oracle"] = {key: after[key] - before[key] for key in ("oracle_calls_total", "oracle_calls_unique", "cache_hits")}
            metrics[adapter][mode] = m
            rows = [{"prompt_id": g.prompt_id, "prompt_fitness": g.prompt_fitness, "text": g.text,
                     "parsed": list(g.parsed) if g.parsed is not None else None, "feasible": g.feasible, "fitness": g.fitness} for g in generations]
            name = "greedy" if temperature is None else f"t{temperature}"
            (out_dir / f"generations_{adapter}_{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            print(f"{adapter} {mode}: parsed {m['parsed']}/{m['generations']}, feasible {m['feasible']}, improved {m['improved']}, copies {m['copies']}")
        seconds[adapter] = round(time.perf_counter() - started, 2)
        oracle_counts[adapter] = {**oracle.counters(), "budget": budget, "experiment_id": oracle.experiment_id, "config_fingerprint": oracle.config_fingerprint}
        del model

    fitness_in = [p["fitness"] for p in prompts]
    result = {
        "run": args.run_dir.name,
        "adapters": args.adapters,
        "modes": modes,
        "decoding": decoding,
        "prompts": {"count": len(prompts), "mean_fitness": sum(fitness_in) / len(fitness_in), "max_fitness": max(fitness_in)},
        "adapter_info": adapter_info,
        "metrics": metrics,
        "oracle": oracle_counts,
        "generation_seconds": seconds,
        "git": git_state(),
        "packages": {n: importlib.metadata.version(n) for n in ("torch", "transformers", "peft", "accelerate", "tokenizers", "numpy")},
        "environment": env_info.collect(),
        "command": " ".join(sys.argv),
    }
    (out_dir / "checkpoint_metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (out_dir / "checkpoint_report.md").write_text(render_report(result) + "\n")
    print(f"wrote {out_dir / 'checkpoint_report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
