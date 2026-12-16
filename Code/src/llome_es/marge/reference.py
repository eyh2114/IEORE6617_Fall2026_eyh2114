"""The batch schedule of a MargE round and the reference likelihoods cached on exactly that schedule.

The reference policy of a round is the model as it is when the round's
training starts. Its likelihoods ``log pi_ref(y | x)`` are computed once,
before the first update, and are constants afterwards.

In float32 the likelihood of a pair changes in its last digits with the batch
it is computed in (docs/MARGE.md), so the reference is computed in the very
batches training will use: the schedule is fixed first, and both the cache and
the training loop build each batch with the same examples, in the same order,
with the same padding and masks (``sft.tokenization.collate``), the same
precision and dropout off. Policy and reference then agree before the first
update to whatever the hardware reproduces between two identical forward
passes; ``reference_discrepancy`` measures it.

A cache is bound to what it was computed from (``key``): the adapter's
weights, the tokenized examples, the schedule, the padding id and whatever
identity the caller adds (base model revision, dataset). Using it with
anything else is refused.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from ..sft.tokenization import Encoded, collate
from .logprobs import completion_logps


def batch_schedule(n: int, batch_size: int, seed: int) -> list[list[int]]:
    """The normalization batches of one epoch over ``n`` examples: a seeded permutation cut into batches of ``batch_size``.

    No batch has one example. If the last batch would be a single example it is
    appended to the batch before it, which then has ``batch_size + 1``; any
    other remainder stays a smaller last batch. The schedule depends only on
    ``(n, batch_size, seed)``.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 2:
        raise ValueError("a normalization batch needs at least two examples")
    if n < 2:
        raise ValueError(f"{n} training example(s): MargE needs at least two in a normalization batch")
    order = np.random.default_rng([int(seed), n, batch_size]).permutation(n).tolist()
    batches = [order[i : i + batch_size] for i in range(0, n, batch_size)]
    if len(batches[-1]) == 1:
        single = batches.pop()
        batches[-1] = batches[-1] + single
    return batches


def schedule_info(batches: Sequence[Sequence[int]]) -> dict[str, Any]:
    sizes = [len(b) for b in batches]
    return {"batches": len(sizes), "examples": sum(sizes), "batch_size": sizes[0], "last_batch_size": sizes[-1], "smallest_batch": min(sizes), "largest_batch": max(sizes),
            "sha256": _digest(batches)}


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def examples_digest(examples: Sequence[Encoded]) -> str:
    """SHA-256 of the token ids and prompt lengths, in order."""
    return _digest([[list(e.input_ids), e.prompt_length] for e in examples])


def trainable_digest(model) -> str:
    """SHA-256 of the names and values of the trainable tensors (the adapter)."""
    digest = hashlib.sha256()
    for name, p in model.named_parameters():
        if p.requires_grad:
            digest.update(name.encode())
            digest.update(p.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class ReferenceCache:
    logps: np.ndarray  # (n,) float64, by example index
    lengths: np.ndarray  # (n,) int64
    key: dict[str, Any]

    def require(self, key: Mapping[str, Any]) -> None:
        """Raise unless the cache was computed from exactly ``key``."""
        different = sorted(k for k in set(self.key) | set(key) if self.key.get(k) != key.get(k))
        if different:
            raise ValueError(f"the reference likelihoods were computed for something else (differs in: {', '.join(different)})")


def reference_key(model, examples: Sequence[Encoded], schedule: Sequence[Sequence[int]], pad_token_id: int, identity: "Mapping[str, Any] | None" = None) -> dict[str, Any]:
    return {"adapter": trainable_digest(model), "examples": examples_digest(examples), "schedule": _digest([list(b) for b in schedule]),
            "pad_token_id": int(pad_token_id), **dict(identity or {})}


@torch.no_grad()
def _scheduled_logps(model, examples: Sequence[Encoded], schedule: Sequence[Sequence[int]], pad_token_id: int) -> tuple[np.ndarray, np.ndarray]:
    covered = sorted(i for b in schedule for i in b)
    if covered != list(range(len(examples))):
        raise ValueError("the schedule does not hold every example exactly once")
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    logps, lengths = np.empty(len(examples), dtype=np.float64), np.empty(len(examples), dtype=np.int64)
    try:
        for batch in schedule:
            data = {k: v.to(device) for k, v in collate([examples[i] for i in batch], pad_token_id).items()}
            lp, n = completion_logps(model, data)
            logps[batch], lengths[batch] = lp.cpu().numpy(), n.cpu().numpy()
    finally:
        model.train(was_training)
    return logps, lengths


def compute_reference(model, examples: Sequence[Encoded], schedule: Sequence[Sequence[int]], pad_token_id: int,
                      identity: "Mapping[str, Any] | None" = None) -> ReferenceCache:
    """Reference likelihoods of every example under the model as it is now, computed batch by batch on ``schedule``."""
    logps, lengths = _scheduled_logps(model, examples, schedule, pad_token_id)
    return ReferenceCache(logps=logps, lengths=lengths, key=reference_key(model, examples, schedule, pad_token_id, identity))


def reference_discrepancy(model, examples: Sequence[Encoded], schedule: Sequence[Sequence[int]], pad_token_id: int, cache: ReferenceCache) -> dict[str, float]:
    """How far the model's likelihoods, recomputed on the schedule, are from the cache. Zero before the first update on reproducible hardware."""
    logps, lengths = _scheduled_logps(model, examples, schedule, pad_token_id)
    if not np.array_equal(lengths, cache.lengths):
        raise ValueError("completion lengths differ from the cached ones")
    difference = np.abs(logps - cache.logps)
    return {"max_abs": float(difference.max()), "mean_abs": float(difference.mean()), "examples_that_differ": int((difference > 0).sum()), "examples": len(logps)}


def save_reference(path: "str | Path", cache: ReferenceCache) -> None:
    Path(path).write_text(json.dumps({"key": cache.key, "logps": cache.logps.tolist(), "lengths": cache.lengths.tolist()}, allow_nan=False) + "\n", encoding="utf-8")


def load_reference(path: "str | Path", key: Mapping[str, Any]) -> ReferenceCache:
    """Read a saved cache; refused unless it was computed from exactly ``key``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cache = ReferenceCache(logps=np.array(data["logps"], dtype=np.float64), lengths=np.array(data["lengths"], dtype=np.int64), key=data["key"])
    cache.require(key)
    return cache
