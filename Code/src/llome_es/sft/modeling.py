"""Load Pythia, attach a LoRA adapter, and generate completions."""

from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch

from .tokenization import encode_text, left_pad

MODEL_NAME = "EleutherAI/pythia-160m"
# The revision verified in M1.
MODEL_REVISION = "50f5173d932e8e61f858120bcb800b97af589f46"


@dataclass(frozen=True)
class LoraSettings:
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    # The fused attention projection of every layer. The attention output
    # projection (`dense`) and the MLP layers are left frozen.
    target_modules: tuple[str, ...] = ("query_key_value",)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "target_modules": list(self.target_modules)}


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def bf16_active(device: torch.device, bf16: bool) -> bool:
    """Whether bfloat16 autocast will actually be used on this device."""
    return bool(bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())


def autocast(device: torch.device, bf16: bool):
    """bfloat16 autocast where supported, otherwise plain float32."""
    if bf16_active(device, bf16):
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def load_tokenizer(model_name: str = MODEL_NAME, revision: str = MODEL_REVISION):
    """The model's tokenizer, with padding set to the end-of-sequence token as in LLOME.

    The padding token is only ever used to fill a batch; it is never part of an
    example's text.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_base_model(model_name: str = MODEL_NAME, revision: str = MODEL_REVISION):
    """The frozen base model in float32."""
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(model_name, revision=revision, dtype=torch.float32)


def add_lora(model, settings: LoraSettings = LoraSettings()):
    """Wrap ``model`` with a LoRA adapter; only the adapter is trainable.

    The adapter's initial weights come from torch's global generator, so seed it
    first for a reproducible start.
    """
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        r=settings.rank,
        lora_alpha=settings.alpha,
        lora_dropout=settings.dropout,
        target_modules=list(settings.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, config)


def load_trained(model_dir, run_config: dict[str, Any]):
    """The model saved by a training run: a full model, or the base model with its adapter.

    ``run_config`` is the run's ``config`` (from ``run.json``). Float32, on the CPU.
    """
    from pathlib import Path

    if run_config.get("full_finetune"):
        from transformers import AutoModelForCausalLM

        return AutoModelForCausalLM.from_pretrained(str(Path(model_dir)), dtype=torch.float32)
    from peft import PeftModel

    return PeftModel.from_pretrained(load_base_model(run_config["model_name"], run_config["revision"]), str(Path(model_dir)))


def trainable_state(model) -> dict[str, torch.Tensor]:
    """The trainable (adapter) tensors by name, copied to the CPU."""
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}


def load_trainable_state(model, state: dict[str, torch.Tensor]) -> None:
    """Copy saved adapter tensors back. The names must match exactly."""
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if set(params) != set(state):
        raise ValueError("saved adapter tensors do not match the model's trainable parameters")
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(state[name].to(device=p.device, dtype=p.dtype))


@torch.no_grad()
def generate_completions(
    model,
    tokenizer,
    prompts: Sequence[str],
    *,
    max_new_tokens: int = 80,
    do_sample: bool = False,
    temperature: float = 1.0,
    num_return_sequences: int = 1,
    batch_size: int = 64,
    bf16: bool = False,
) -> list[list[str]]:
    """Raw continuations of each prompt: ``num_return_sequences`` strings per prompt.

    The text is returned as generated, running past the answer because training
    uses no end-of-sequence token. Cut and parse it with
    ``parsing.parse_generation``. Prompts are left-padded. Sampling draws from
    torch's global generator: seed it before calling for reproducible samples.
    Raises ``RuntimeError`` if the model does not return the continuations
    grouped by prompt, in prompt order (each must start with its own prompt).
    """
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    outputs: list[list[str]] = []
    try:
        for start in range(0, len(prompts), batch_size):
            ids = [encode_text(tokenizer, p) for p in prompts[start : start + batch_size]]
            batch = {k: v.to(device) for k, v in left_pad(ids, tokenizer.pad_token_id).items()}
            width = batch["input_ids"].shape[1]
            kwargs: dict[str, Any] = {"do_sample": do_sample, "num_return_sequences": num_return_sequences}
            if do_sample:
                kwargs.update(temperature=temperature, top_k=0, top_p=1.0)
            with autocast(device, bf16):
                generated = model.generate(
                    **batch,
                    max_new_tokens=max_new_tokens,
                    num_beams=1,
                    pad_token_id=tokenizer.pad_token_id,
                    **kwargs,
                )
            # Every returned row must begin with its own prompt: num_return_sequences rows per prompt, in prompt order.
            expected = batch["input_ids"].repeat_interleave(num_return_sequences, dim=0)
            if generated.shape[0] != expected.shape[0] or not torch.equal(generated[:, :width], expected):
                raise RuntimeError("generation did not return num_return_sequences continuations for every prompt, in prompt order")
            texts = tokenizer.batch_decode(generated[:, width:], skip_special_tokens=True)
            for i in range(len(ids)):
                outputs.append(texts[i * num_return_sequences : (i + 1) * num_return_sequences])
    finally:
        model.train(was_training)
    return outputs
