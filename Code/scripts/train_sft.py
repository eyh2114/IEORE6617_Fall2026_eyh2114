#!/usr/bin/env python
"""M3C: fine-tune a LoRA adapter on Pythia with the frozen SFT dataset.

    python scripts/train_sft.py --out-dir checkpoints/sft/pilot-r16-lr1e-4-seed0
    python scripts/train_sft.py --out-dir checkpoints/sft/pilot-r16-lr1e-4-seed0 --resume

Writes checkpoints, the final adapter, the tokenizer and ``run.json`` to the
output folder (under ``checkpoints/``, which is not in git). Training makes no
oracle queries. Never reads ``eval_prompts.jsonl``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llome_es import env_info  # noqa: E402
from llome_es.sft.modeling import MODEL_NAME, MODEL_REVISION, LoraSettings  # noqa: E402
from llome_es.sft.training import TrainConfig, train  # noqa: E402

DEFAULT_DATASET = ROOT / "data" / "sft" / "f2_seed50494-n1000-g10-ga50494-init50494-v1"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--config", type=Path, default=None, help="JSON file of settings (keys as the option names, with underscores); options given on the command line are ignored for keys it sets")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--resume", action="store_true", help="continue from the latest checkpoint in --out-dir")
    p.add_argument("--model", default=MODEL_NAME)
    p.add_argument("--revision", default=MODEL_REVISION)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lora-targets", nargs="+", default=["query_key_value"])
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=None, help="stop early (for smoke runs)")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-steps", type=int, default=0)
    p.add_argument("--bf16", action="store_true", help="bfloat16 autocast where supported; off by default because it is too imprecise for Pythia-160M (docs/METHOD_NOTES.md)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--checkpoint-every", type=int, default=10)
    p.add_argument("--save-every-epoch", action="store_true", help="also validate, checkpoint and save adapter_epoch<k> after every epoch")
    p.add_argument("--full-finetune", action="store_true", help="train every weight instead of a LoRA adapter")
    p.add_argument("--save-at-steps", type=int, nargs="*", default=[], help="steps at which to validate and save the weights")
    p.add_argument("--keep-last-checkpoint-only", action="store_true")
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
    tracked = git("status", "--porcelain", "--untracked-files=no")
    # "dirty" counts untracked files too (result summaries of earlier jobs of a session); the second field does not
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(status) if status is not None else None,
            "tracked_files_modified": bool(tracked) if tracked is not None else None}


def main() -> int:
    args = parse_args()
    if args.config is not None:
        for key, value in json.loads(args.config.read_text()).items():
            if key.startswith("_"):
                continue
            if not hasattr(args, key) or key in ("out_dir", "resume", "config"):
                raise SystemExit(f"{args.config}: unknown setting {key!r}")
            setattr(args, key, value)
    config = TrainConfig(
        model_name=args.model,
        revision=args.revision,
        lora=LoraSettings(args.lora_rank, args.lora_alpha, args.lora_dropout, tuple(args.lora_targets)),
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        epochs=args.epochs,
        max_steps=args.max_steps,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        bf16=args.bf16,
        seed=args.seed,
        eval_every=args.eval_every,
        checkpoint_every=args.checkpoint_every,
        save_every_epoch=args.save_every_epoch,
        full_finetune=args.full_finetune,
        save_at_steps=tuple(args.save_at_steps),
        keep_last_checkpoint_only=args.keep_last_checkpoint_only,
    )
    manifest = json.loads((args.dataset_dir / "manifest.json").read_text())
    files = {name: sha256(args.dataset_dir / name) for name in ("train.jsonl", "val.jsonl", "manifest.json")}
    for name in ("train.jsonl", "val.jsonl"):
        if files[name] != manifest["files"][name]["sha256"]:
            raise SystemExit(f"{name} does not match the hash in the dataset's manifest")
    record = {
        "dataset": {"name": manifest["name"], "dir": str(args.dataset_dir), "sha256": files},
        "git": git_state(),
        "packages": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft", "accelerate", "tokenizers", "numpy")},
        "environment": env_info.collect(),
        "command": " ".join(sys.argv),
        "config_file": str(args.config) if args.config else None,
    }
    result = train(
        config,
        read_jsonl(args.dataset_dir / "train.jsonl"),
        read_jsonl(args.dataset_dir / "val.jsonl"),
        args.out_dir,
        resume=args.resume,
        extra_record=record,
    )
    s = result.summary
    print(json.dumps({k: s[k] for k in ("steps", "gpu_seconds", "bf16_active", "gpu_peak_memory_mib", "trainable_parameters", "initial_val_loss", "final_val_loss", "final_train_loss")}, indent=2))
    print(f"wrote {args.out_dir / 'run.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
