"""Teacher-forced SFT of a LoRA adapter on edit pairs, with checkpoint and resume.

The loss is cross-entropy on completion tokens only (see ``tokenization``). The
base model stays frozen; only the adapter is trained and saved.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import torch

from .modeling import (
    MODEL_NAME,
    MODEL_REVISION,
    LoraSettings,
    add_lora,
    autocast,
    bf16_active,
    default_device,
    load_base_model,
    load_tokenizer,
    load_trainable_state,
    trainable_state,
)
from .tokenization import Encoded, collate, encode_example, response_template_ids


@dataclass(frozen=True)
class TrainConfig:
    model_name: str = MODEL_NAME
    revision: str = MODEL_REVISION
    lora: LoraSettings = field(default_factory=LoraSettings)
    learning_rate: float = 1e-4
    # Effective batch size is batch_size * grad_accum_steps.
    batch_size: int = 16
    grad_accum_steps: int = 1
    epochs: int = 1
    max_steps: int | None = None  # stop early after this many optimizer steps
    weight_decay: float = 0.01
    warmup_steps: int = 0  # linear warmup, then a constant rate
    max_grad_norm: float = 1.0
    bf16: bool = False  # bfloat16 autocast; off because it is too imprecise for Pythia-160M (METHOD_NOTES)
    seed: int = 0
    max_length: int = 512  # longer examples are an error, never truncated
    eval_every: int = 10
    checkpoint_every: int = 10
    # Also validate, checkpoint and save `adapter_epoch<k>` at the end of every epoch.
    save_every_epoch: bool = False
    # Train every weight of the model instead of a LoRA adapter (`lora` is then unused).
    full_finetune: bool = False
    # Optimizer steps at which to validate and save the weights as `<prefix>_step<N>`.
    save_at_steps: tuple[int, ...] = ()
    # Keep only the newest resumable checkpoint (full fine-tuning checkpoints are about 2 GB).
    keep_last_checkpoint_only: bool = False

    def __post_init__(self) -> None:
        if min(self.batch_size, self.grad_accum_steps, self.epochs, self.eval_every, self.checkpoint_every) < 1:
            raise ValueError("batch_size, grad_accum_steps, epochs, eval_every and checkpoint_every must be at least 1")

    @property
    def effective_batch_size(self) -> int:
        return self.batch_size * self.grad_accum_steps

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "lora": self.lora.to_dict(), "save_at_steps": list(self.save_at_steps),
                "effective_batch_size": self.effective_batch_size}


@dataclass
class TrainResult:
    model: Any
    tokenizer: Any
    summary: dict[str, Any]


def encode_records(tokenizer, records: Sequence[dict[str, Any]], max_length: int | None) -> list[Encoded]:
    """Tokenize the ``text`` of each pair record."""
    template = response_template_ids(tokenizer)
    return [encode_example(tokenizer, r["text"], template, max_length) for r in records]


def _to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def evaluate_loss(model, examples: Sequence[Encoded], pad_token_id: int, *, batch_size: int = 64, bf16: bool = False) -> float:
    """Mean cross-entropy per completion token over ``examples``."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    total, tokens = 0.0, 0
    try:
        for start in range(0, len(examples), batch_size):
            batch = _to_device(collate(examples[start : start + batch_size], pad_token_id), device)
            n = int((batch["labels"][:, 1:] != -100).sum())
            with autocast(device, bf16):
                loss = model(**batch).loss
            total += float(loss) * n
            tokens += n
    finally:
        model.train(was_training)
    return total / tokens


def masking_check(model, examples: Sequence[Encoded], pad_token_id: int) -> dict[str, Any]:
    """Check on real examples that the model's loss is the completion-only next-token loss.

    Recomputes, in float64 and from the logits alone, the mean cross-entropy of
    predicting token t+1 at position t over the completion tokens, and requires
    the model's own loss to equal it. Raises if not. Draws no random numbers.
    """
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        batch = _to_device(collate(examples, pad_token_id), device)
        with torch.no_grad():
            output = model(**batch)
        ids, labels = batch["input_ids"], batch["labels"]
        log_probs = torch.log_softmax(output.logits.double(), dim=-1)
        mask = labels != -100
        shifted = -(log_probs[:, :-1].gather(-1, ids[:, 1:, None]).squeeze(-1) * mask[:, 1:]).sum() / mask[:, 1:].sum()
        unshifted = -(log_probs.gather(-1, ids[:, :, None]).squeeze(-1) * mask).sum() / mask.sum()
        prompt_masked = all(bool((labels[i, : e.prompt_length] == -100).all()) for i, e in enumerate(examples))
        completion_labelled = all(
            bool((labels[i, e.prompt_length : len(e.input_ids)] == ids[i, e.prompt_length : len(e.input_ids)]).all())
            for i, e in enumerate(examples)
        )
        padding_masked = bool((labels[batch["attention_mask"] == 0] == -100).all())
        result = {
            "examples": len(examples),
            "model_loss": float(output.loss),
            "shifted_completion_cross_entropy": float(shifted),
            "unshifted_cross_entropy": float(unshifted),
            "label_tokens_per_example": sorted({int(n) for n in mask.sum(1).tolist()}),
            "prompt_tokens_per_example": sorted({e.prompt_length for e in examples}),
            "prompt_and_delimiter_masked": prompt_masked,
            "completion_tokens_are_labels": completion_labelled,
            "padding_masked": padding_masked,
        }
    finally:
        model.train(was_training)
    ok = prompt_masked and completion_labelled and padding_masked and abs(result["model_loss"] - result["shifted_completion_cross_entropy"]) <= 1e-4 * max(1.0, abs(result["shifted_completion_cross_entropy"]))
    if not ok:
        raise AssertionError(f"loss masking check failed: {result}")
    return result


def accumulate_gradients(model, examples: Sequence[Encoded], pad_token_id: int, batch_size: int, *, bf16: bool = False) -> float:
    """Backpropagate the loss of one optimizer step over ``examples`` in microbatches of ``batch_size``; returns that loss.

    Each microbatch's mean loss is weighted by its share of the examples, so the
    accumulated gradient is that of the mean over the whole effective batch,
    whatever the microbatch size and also for the last, smaller batch of an
    epoch. That mean is the mean per completion token as long as every example
    has the same number of completion tokens, which holds for the SFT dataset
    (65) and is recorded by every run (``tokens_per_example``).

    Does not zero the gradients, clip them or step the optimizer, and leaves
    the model's training mode as it is.
    """
    device = next(model.parameters()).device
    step_loss = 0.0
    for start in range(0, len(examples), batch_size):
        micro = examples[start : start + batch_size]
        batch = _to_device(collate(micro, pad_token_id), device)
        with autocast(device, bf16):
            loss = model(**batch).loss
        # Weight by examples so the step's loss is the mean over the effective batch.
        weighted = loss * (len(micro) / len(examples))
        weighted.backward()
        step_loss += float(weighted.detach())
    return step_loss


def weights_file(model_dir: Path) -> Path:
    """The safetensors file inside a saved adapter or model folder."""
    for name in ("adapter_model.safetensors", "model.safetensors"):
        if (model_dir / name).exists():
            return model_dir / name
    raise FileNotFoundError(f"no weights file in {model_dir}")


def file_sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def epoch_order(n: int, seed: int, epoch: int) -> list[int]:
    """The order examples are visited in an epoch. Depends only on the seed and the epoch."""
    generator = torch.Generator().manual_seed(seed * 1_000_003 + epoch)
    return torch.randperm(n, generator=generator).tolist()


def _checkpoint_path(out_dir: Path, step: int) -> Path:
    return out_dir / f"checkpoint-{step:06d}.pt"


def latest_checkpoint(out_dir: Path) -> Path | None:
    paths = sorted(out_dir.glob("checkpoint-*.pt"))
    return paths[-1] if paths else None


def _save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    """Write to a temporary file and rename, so a reset never leaves half a checkpoint."""
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _write_json(path: Path, value: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def train(
    config: TrainConfig,
    train_records: Sequence[dict[str, Any]],
    val_records: Sequence[dict[str, Any]],
    out_dir: str | Path,
    *,
    resume: bool = False,
    device: torch.device | None = None,
    extra_record: dict[str, Any] | None = None,
    log: Callable[[str], None] = print,
) -> TrainResult:
    """Train the adapter and write checkpoints, adapters and ``run.json`` to ``out_dir``.

    ``adapter_final`` is the adapter after the last step and ``adapter_best``
    the one with the lowest validation loss among the validated steps. With
    ``save_every_epoch``, ``adapter_epoch<k>`` is the adapter after epoch ``k``.

    ``resume=True`` continues from the latest checkpoint in ``out_dir``; the
    configuration must be the one the run started with. Without it, an
    ``out_dir`` that already holds a run is an error.
    """
    from transformers import set_seed

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = device or default_device()
    config_path = out_dir / "config.json"
    config_dict = json.loads(json.dumps(config.to_dict()))
    if config_path.exists():
        if not resume:
            raise FileExistsError(f"{out_dir} already holds a run; pass resume=True or use a new folder")
        if json.loads(config_path.read_text()) != config_dict:
            raise ValueError(f"the configuration differs from the one {out_dir} was started with; refusing to resume")
    else:
        _write_json(config_path, config_dict)

    set_seed(config.seed)
    tokenizer = load_tokenizer(config.model_name, config.revision)
    model = load_base_model(config.model_name, config.revision)
    if not config.full_finetune:
        model = add_lora(model, config.lora)
    model = model.to(device)
    prefix = "model" if config.full_finetune else "adapter"
    wall_started = time.perf_counter()
    pad_id = tokenizer.pad_token_id
    train_examples = encode_records(tokenizer, train_records, config.max_length)
    val_examples = encode_records(tokenizer, val_records, config.max_length)

    params = [p for p in model.parameters() if p.requires_grad]
    masking = masking_check(model, train_examples[: min(16, len(train_examples))], pad_id)
    optimizer = torch.optim.AdamW(params, lr=config.learning_rate, betas=(0.9, 0.999), weight_decay=config.weight_decay)

    effective = config.effective_batch_size
    steps_per_epoch = math.ceil(len(train_examples) / effective)
    total_steps = steps_per_epoch * config.epochs
    if config.max_steps is not None:
        total_steps = min(total_steps, config.max_steps)

    step, history, gpu_seconds, best = 0, [], 0.0, None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    checkpoint = latest_checkpoint(out_dir) if resume else None
    if checkpoint is not None:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        load_trainable_state(model, saved["adapter"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda" and saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        step, history, gpu_seconds, best = saved["step"], saved["history"], saved["gpu_seconds"], saved["best"]
        log(f"resumed from {checkpoint.name} at step {step}")

    def sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def record_validation() -> None:
        nonlocal best
        if val_examples and not any(h.get("step") == step and "val_loss" in h for h in history):
            value = evaluate_loss(model, val_examples, pad_id, bf16=config.bf16)
            history.append({"step": step, "val_loss": value})
            log(f"step {step:4d}  val_loss {value:.4f}")
            # The best-validation adapter, among the steps that trained something.
            if step > 0 and (best is None or value < best["val_loss"]):
                best = {"step": step, "val_loss": value}
                model.save_pretrained(str(out_dir / f"{prefix}_best"))
                _write_json(out_dir / f"{prefix}_best" / "best.json", best)

    def save_checkpoint() -> None:
        _save_checkpoint(
            _checkpoint_path(out_dir, step),
            {
                "step": step,
                "adapter": trainable_state(model),
                "optimizer": optimizer.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                "history": history,
                "gpu_seconds": gpu_seconds,
                "best": best,
                "config": config_dict,
            },
        )
        if config.keep_last_checkpoint_only:
            for older in out_dir.glob("checkpoint-*.pt"):
                if older != _checkpoint_path(out_dir, step):
                    older.unlink()

    if step == 0:
        record_validation()  # before any training, as LLOME does; not again on resume
    model.train()
    while step < total_steps:
        epoch, position = divmod(step, steps_per_epoch)
        order = epoch_order(len(train_examples), config.seed, epoch)
        indices = order[position * effective : (position + 1) * effective]
        rate = config.learning_rate * min(1.0, (step + 1) / config.warmup_steps) if config.warmup_steps else config.learning_rate
        for group in optimizer.param_groups:
            group["lr"] = rate

        sync()
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        step_loss = accumulate_gradients(model, [train_examples[i] for i in indices], pad_id, config.batch_size, bf16=config.bf16)
        if not math.isfinite(step_loss):
            raise FloatingPointError(f"non-finite training loss at step {step + 1}")
        torch.nn.utils.clip_grad_norm_(params, config.max_grad_norm)
        optimizer.step()
        sync()
        gpu_seconds += time.perf_counter() - started

        step += 1
        history.append({"step": step, "train_loss": step_loss, "lr": rate, "examples": len(indices)})
        log(f"step {step:4d}/{total_steps}  train_loss {step_loss:.4f}")
        last = step == total_steps
        epoch_end = config.save_every_epoch and step % steps_per_epoch == 0
        named_step = step in config.save_at_steps
        if last or epoch_end or named_step or step % config.eval_every == 0:
            record_validation()
        if last or epoch_end or named_step or step % config.checkpoint_every == 0:
            save_checkpoint()
        if epoch_end:
            model.save_pretrained(str(out_dir / f"{prefix}_epoch{step // steps_per_epoch}"))
        if named_step:
            model.save_pretrained(str(out_dir / f"{prefix}_step{step}"))
        model.train()

    record_validation()
    if latest_checkpoint(out_dir) != _checkpoint_path(out_dir, step):
        save_checkpoint()
    model.eval()
    model.save_pretrained(str(out_dir / f"{prefix}_final"))
    tokenizer.save_pretrained(str(out_dir / "tokenizer"))

    val_losses = [h for h in history if "val_loss" in h]
    train_losses = [h for h in history if "train_loss" in h]
    summary = {
        "config": config_dict,
        "device": str(device),
        "bf16_active": bf16_active(device, config.bf16),
        "train_examples": len(train_examples),
        "val_examples": len(val_examples),
        "tokens_per_example": sorted({len(e.input_ids) for e in train_examples}),
        "trainable_parameters": sum(p.numel() for p in params),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "masking_check": masking,
        "wall_seconds_this_session": round(time.perf_counter() - wall_started, 2),
        "weights_sha256": {d.name: file_sha256(weights_file(d)) for d in sorted(out_dir.glob(f"{prefix}_*")) if d.is_dir()},
        "steps_per_epoch": steps_per_epoch,
        "steps": step,
        "gpu_seconds": round(gpu_seconds, 3),
        "gpu_peak_memory_mib": round(torch.cuda.max_memory_allocated(device) / 1024**2, 1) if device.type == "cuda" else None,
        "best_val": best,
        "oracle_calls_total": 0,
        "oracle_calls_unique": 0,
        "initial_val_loss": val_losses[0]["val_loss"] if val_losses else None,
        "final_val_loss": val_losses[-1]["val_loss"] if val_losses else None,
        "final_train_loss": train_losses[-1]["train_loss"] if train_losses else None,
        "history": history,
        **(extra_record or {}),
    }
    _write_json(out_dir / "run.json", summary)
    return TrainResult(model=model, tokenizer=tokenizer, summary=summary)
