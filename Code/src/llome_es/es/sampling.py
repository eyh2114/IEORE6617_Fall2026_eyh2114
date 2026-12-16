"""Seeded generation and oracle-free behaviour measures shared by the ES scripts."""

from __future__ import annotations

import hashlib
import statistics
import time
from typing import Any, Sequence

import torch

from ..sft.modeling import generate_completions
from ..sft.parsing import parse_generation

Parsed = "list[int] | None"


def generate_texts(model, tokenizer, texts: Sequence[str], *, k: int, temperature: "float | None", seed: int, batch_prompts: int,
                   max_new_tokens: int = 80) -> tuple[list[list[str]], float]:
    """``k`` sampled raw continuations per prompt (one list per prompt, in order), and the generation time in seconds.

    The seed is set immediately before generating and the batches are the same
    for every model, so two models evaluated with the same seed see the same
    random numbers (common random numbers). Top-p 1, no top-k, float32, dropout
    off and no gradients (see ``sft.modeling.generate_completions``).

    ``temperature=None`` is greedy decoding: ``do_sample=False``, one
    continuation per prompt (``k`` must be 1). Nothing is drawn, so the seed,
    which is still set, has no effect.
    """
    if temperature is None and k != 1:
        raise ValueError("greedy decoding gives one continuation per prompt")
    device = next(model.parameters()).device
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    if temperature is None:
        outputs = generate_completions(model, tokenizer, list(texts), max_new_tokens=max_new_tokens, batch_size=batch_prompts, do_sample=False)
    else:
        outputs = generate_completions(model, tokenizer, list(texts), max_new_tokens=max_new_tokens, batch_size=batch_prompts,
                                       do_sample=True, temperature=temperature, num_return_sequences=k)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return outputs, time.perf_counter() - started


def generate_parsed(model, tokenizer, texts: Sequence[str], *, k: int, temperature: float, seed: int, batch_prompts: int,
                    max_new_tokens: int = 80) -> tuple[list, float]:
    """As ``generate_texts``, with every candidate parsed (``None`` if unparseable) and listed prompt by prompt."""
    outputs, seconds = generate_texts(model, tokenizer, texts, k=k, temperature=temperature, seed=seed, batch_prompts=batch_prompts,
                                      max_new_tokens=max_new_tokens)
    return [parse_generation(text) for group in outputs for text in group], seconds


def behaviour(parsed: Sequence, prompt_sequences: Sequence[Sequence[int]], k: int, reference: Sequence | None = None) -> dict[str, Any]:
    """Oracle-free measures of one evaluation; candidates are listed prompt by prompt, ``k`` each.

    Rates use all candidates as the denominator unless named otherwise.
    ``copy_rate``: the output equals its prompt. ``unique_per_prompt``: mean
    number of distinct parsed outputs among a prompt's ``k``.
    ``mean_hamming_to_prompt``: over parsed outputs. With ``reference`` (another
    model's candidates for the same prompts and decoding seed):
    ``identical_to_reference`` is the share of the reference's parsed outputs
    that this model reproduces exactly, and ``mean_hamming_to_reference`` is
    over candidates parsed in both.
    """
    n = len(parsed)
    if n != k * len(prompt_sequences):
        raise ValueError("need k candidates per prompt")
    valid = [(i, tuple(s)) for i, s in enumerate(parsed) if s is not None]
    prompts = [tuple(p) for p in prompt_sequences]
    distances = [sum(a != b for a, b in zip(s, prompts[i // k])) for i, s in valid]
    per_prompt = [len({tuple(s) for s in parsed[j * k : (j + 1) * k] if s is not None}) for j in range(len(prompts))]
    copies = sum(d == 0 for d in distances)
    out = {
        "parse_rate": len(valid) / n, "copy_rate": copies / n, "copy_rate_of_parsed": copies / len(valid) if valid else None,
        "unique_outputs_per_generation": len({s for _, s in valid}) / n, "unique_per_prompt": statistics.fmean(per_prompt),
        "mean_hamming_to_prompt": statistics.fmean(distances) if distances else None,
    }
    if reference is not None:
        ref_valid = [i for i, s in enumerate(reference) if s is not None]
        both = [(tuple(parsed[i]), tuple(reference[i])) for i in ref_valid if parsed[i] is not None]
        out["identical_to_reference"] = sum(a == b for a, b in both) / len(ref_valid) if ref_valid else None
        out["mean_hamming_to_reference"] = statistics.fmean(sum(x != y for x, y in zip(a, b)) for a, b in both) if both else None
    return out


def base_weights_digest(model) -> str:
    """SHA-256 over every parameter that is not part of the LoRA adapter, in the model's order."""
    digest = hashlib.sha256()
    for name, p in model.named_parameters():
        if "lora_" not in name:
            digest.update(name.encode())
            digest.update(p.detach().cpu().numpy().tobytes())
    return digest.hexdigest()
