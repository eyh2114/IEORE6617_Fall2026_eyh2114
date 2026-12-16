"""One round of MargE training: one epoch of AdamW on the adapter against a frozen reference. No oracle.

``train_round`` takes a model whose adapter is trainable, the tokenized pairs
and their rewards, and:

1. fixes the batch schedule (``reference.batch_schedule``);
2. caches the reference likelihoods of the model as it is, on that schedule,
   and measures how well a second pass reproduces them;
3. takes one optimizer step per scheduled batch on the literal MargE loss
   (``loss.marge_loss``), with dropout off, a new AdamW and a constant
   learning rate.

Controls that share everything else (schedule, optimizer, seeds, dropout off):

* ``rewards="zero"``: the complete MargE objective with every reward set to 0.
  The differentiable weights and the importance-weighted likelihood term stay.
* ``rewards="permuted"``: the complete MargE objective with the rewards shuffled
  among the pairs of each normalization batch (``permute_rewards``). Every
  batch keeps exactly its own rewards, so their distribution is unchanged; only
  which pair carries which reward changes. The pairs themselves do not change.
* ``objective="sft"``: ordinary cross-entropy per completion token on the same
  batches.

The reference is fixed for the round and is never refreshed between batches.
One epoch only: the reference is tied to the epoch's batches.

``microbatch`` (optional, ``None`` by default: the single pass, unchanged)
computes the same gradient of the same loss with the batch cut into pieces
(``accumulation``), for a model whose normalization batch exceeds the GPU. The
reference is then cached on the pieces, the batches likelihoods are actually
computed in.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from ..sft.tokenization import Encoded, collate
from .accumulation import AccumulatedBatch, accumulated_gradient_decomposition, layout
from .logprobs import completion_logps
from .loss import gradient_decomposition, marge_loss, weight_diagnostics
from .reference import ReferenceCache, batch_schedule, compute_reference, reference_discrepancy, reference_key, schedule_info, trainable_digest

OBJECTIVES = ("marge", "sft")
REWARD_MODES = ("true", "zero", "permuted")


@dataclass(frozen=True)
class MargeTrainConfig:
    learning_rate: float
    objective: str = "marge"
    rewards: str = "true"
    alpha: float = 1.0
    lambda_reg: float = 10.0
    batch_size: int = 64  # the normalization batch
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    max_grad_norm: float = 1.0
    epochs: int = 1
    seed: int = 0  # the batch schedule
    decomposition_every: "int | None" = None  # measure the three gradient parts at step 1 and every this many steps (four extra backward passes)
    reward_permutation_seed: "int | None" = None  # rewards="permuted" only: the seed of the within-batch shuffle, separate from the schedule's
    microbatch: "int | None" = None  # None: one pass over the normalization batch. An integer: the same gradient, backpropagated in pieces of at most this many examples

    def __post_init__(self) -> None:
        if self.objective not in OBJECTIVES or self.rewards not in REWARD_MODES:
            raise ValueError(f"objective must be one of {OBJECTIVES} and rewards one of {REWARD_MODES}")
        if self.epochs != 1:
            raise ValueError("one epoch per round: the reference likelihoods are cached on the epoch's batches")
        if not (self.learning_rate > 0 and math.isfinite(self.learning_rate)):
            raise ValueError("learning_rate must be positive and finite")
        if self.batch_size < 2:
            raise ValueError("a normalization batch needs at least two examples")
        if self.decomposition_every is not None and self.decomposition_every < 1:
            raise ValueError("decomposition_every must be positive or None")
        seed = self.reward_permutation_seed
        if (self.rewards == "permuted") != (seed is not None) or (seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0)):
            raise ValueError("reward_permutation_seed is a non-negative integer for rewards='permuted' and None otherwise")
        if self.microbatch is not None and (isinstance(self.microbatch, bool) or not isinstance(self.microbatch, int) or self.microbatch < 1):
            raise ValueError("microbatch must be a positive integer or None")

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        if out["microbatch"] is None:
            del out["microbatch"]  # the single pass: the record is the one it always was
        return out


def permute_rewards(rewards: Sequence[float], schedule: Sequence[Sequence[int]], seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The rewards shuffled within each normalization batch of ``schedule``.

    Returns ``(used, source)`` with ``used[i] = rewards[source[i]]``, where
    ``source[i]`` is an example of the same batch as ``i`` and ``source``
    restricted to a batch is a permutation of it. Each batch therefore keeps
    its own multiset of rewards. Batch ``k`` is shuffled by
    ``numpy.random.default_rng([seed, k, len(batch)])``: the assignment depends
    only on the schedule and the seed. An example can receive its own reward
    (a uniform permutation, not a derangement), and two examples with equal
    rewards can swap without changing anything; the caller records how many
    values actually changed.
    """
    rewards = np.asarray(rewards, dtype=np.float64)
    if sorted(i for b in schedule for i in b) != list(range(len(rewards))):
        raise ValueError("the schedule does not hold every example exactly once")
    source = np.empty(len(rewards), dtype=np.int64)
    for k, batch in enumerate(schedule):
        members = np.asarray(batch, dtype=np.int64)
        source[members] = members[np.random.default_rng([int(seed), k, len(members)]).permutation(len(members))]
    return rewards[source], source


def trainable_state(model) -> dict[str, torch.Tensor]:
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}


def flatten(state: Mapping[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([state[name].reshape(-1).double() for name in sorted(state)])


def effective_weight_change(before: Mapping[str, torch.Tensor], after: Mapping[str, torch.Tensor]) -> "float | None":
    """Relative change of the LoRA products ``B A`` over all adapted layers: ``||B'A' - BA|| / ||BA||``. ``None`` without LoRA tensors."""
    change = norm = 0.0
    found = False
    for name in before:
        if "lora_A" not in name:
            continue
        other = name.replace("lora_A", "lora_B")
        if other not in before:
            continue
        found = True
        old = before[other].double() @ before[name].double()
        new = after[other].double() @ after[name].double()
        change += float((new - old).pow(2).sum())
        norm += float(old.pow(2).sum())
    return math.sqrt(change / norm) if found and norm > 0 else None


def compare_updates(start: Mapping[str, torch.Tensor], a: Mapping[str, torch.Tensor], b: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    """Two adapters trained from the same start: how their updates relate."""
    da, db = flatten(a) - flatten(start), flatten(b) - flatten(start)
    na, nb = float(da.norm()), float(db.norm())
    return {
        "update_norm_a": na, "update_norm_b": nb, "difference_norm": float((da - db).norm()),
        "difference_over_update_a": float((da - db).norm()) / na if na > 0 else None,
        "cosine": float(da @ db) / (na * nb) if na > 0 and nb > 0 else None,
        "effective_weight_difference": effective_weight_change(a, b),
    }


def train_round(model, examples: Sequence[Encoded], rewards: Sequence[float], config: MargeTrainConfig, pad_token_id: int, *,
                reference: "ReferenceCache | None" = None, identity: "Mapping[str, Any] | None" = None, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Train the model's adapter for one round and return the round's record. See the module docstring.

    ``rewards`` are the true rewards of the pairs (``loss.improvement_rewards``),
    one per example; with ``config.rewards == "zero"`` they are recorded and
    zeros are used, and with ``"permuted"`` they are shuffled within each
    normalization batch (``permute_rewards``) and the assignment is recorded.
    The gradient parts (``config.decomposition_every``) are those of the MargE
    loss at the run's ``alpha`` and ``lambda_reg`` with the rewards the run
    uses; for the SFT objective they are a diagnostic of a loss it does not
    train on. ``reference`` may be a cache computed earlier; it must have
    been computed from this model, these examples and this schedule, otherwise
    it is refused. The model is left in evaluation mode with the trained
    adapter; nothing is saved here.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("the model has no trainable parameters; the adapter must be trainable")
    rewards = np.asarray(rewards, dtype=np.float64)
    if rewards.shape != (len(examples),) or not np.isfinite(rewards).all():
        raise ValueError("one finite reward per example is needed")
    device = params[0].device
    model.eval()  # dropout off for the reference and for training; gradients are still recorded

    started = time.perf_counter()
    schedule = batch_schedule(len(examples), config.batch_size, config.seed)
    permutation = None
    if config.rewards == "true":
        used_rewards = rewards
    elif config.rewards == "zero":
        used_rewards = np.zeros_like(rewards)
    else:
        used_rewards, source = permute_rewards(rewards, schedule, config.reward_permutation_seed)
        permutation = {
            "seed": config.reward_permutation_seed, "source": source.tolist(),  # used[i] = true[source[i]]
            "sha256": hashlib.sha256(json.dumps(source.tolist(), separators=(",", ":")).encode()).hexdigest(),
            "examples_given_another_examples_reward": int((source != np.arange(len(source))).sum()),
            "examples_whose_reward_value_changed": int((used_rewards != rewards).sum()),
            "every_batch_keeps_its_rewards": all(sorted(used_rewards[b].tolist()) == sorted(rewards[b].tolist()) for b in schedule),
            "correlation_with_true_rewards": float(np.corrcoef(rewards, used_rewards)[0, 1]) if rewards.std() > 0 else None,
        }
    pieces = schedule if config.microbatch is None else layout(schedule, config.microbatch)  # the batches likelihoods are computed in
    key = reference_key(model, examples, pieces, pad_token_id, identity)
    if reference is None:
        reference = compute_reference(model, examples, pieces, pad_token_id, identity)
    reference.require(key)
    discrepancy = reference_discrepancy(model, examples, pieces, pad_token_id, reference)
    reference_seconds = time.perf_counter() - started

    start_state = trainable_state(model)
    start_digest = trainable_digest(model)
    optimizer = torch.optim.AdamW(params, lr=config.learning_rate, betas=(config.beta1, config.beta2), eps=config.eps, weight_decay=config.weight_decay)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    history: list[dict[str, Any]] = []
    train_started = time.perf_counter()
    for step, batch in enumerate(schedule, start=1):
        ref = torch.as_tensor(reference.logps[batch], dtype=torch.float64, device=device)
        r = torch.as_tensor(used_rewards[batch], dtype=torch.float64, device=device)
        accumulated = None
        if config.microbatch is None:
            data = {k: v.to(device) for k, v in collate([examples[i] for i in batch], pad_token_id).items()}
            logps, lengths = completion_logps(model, data)
        else:
            accumulated = AccumulatedBatch(model, examples, batch, pad_token_id, config.microbatch)  # first pass: the batch's likelihoods, no graph
            logps, lengths = accumulated.logps, accumulated.lengths
        out = marge_loss(logps, ref, lengths, r, alpha=config.alpha, lambda_reg=config.lambda_reg)
        row: dict[str, Any] = {
            "step": step, "examples": len(batch), "marge_loss": float(out.loss.detach()), "target_term": float(out.target.detach()),
            "regularization_term": float(out.regularization.detach()), "cross_entropy": -float(logps.detach().sum()) / int(lengths.sum()),
            "reward_mean": float(r.mean()), "reward_std": float(r.std(unbiased=False)), "weights": weight_diagnostics(logps, ref),
        }
        if config.decomposition_every is not None and (step == 1 or step % config.decomposition_every == 0):
            row["gradient_parts"] = (gradient_decomposition(logps, ref, lengths, r, params, alpha=config.alpha, lambda_reg=config.lambda_reg) if accumulated is None else
                                     accumulated_gradient_decomposition(accumulated, ref, r, params, alpha=config.alpha, lambda_reg=config.lambda_reg))
        loss = out.loss if config.objective == "marge" else -logps.sum() / lengths.sum()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"non-finite loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        if accumulated is None:
            loss.backward()
        else:  # second pass: the same loss as a function of the likelihoods, differentiated by autograd, then the chain rule piece by piece
            row["accumulation"] = accumulated.backward(
                (lambda ell: marge_loss(ell, ref, lengths, r, alpha=config.alpha, lambda_reg=config.lambda_reg).loss) if config.objective == "marge" else
                (lambda ell: -ell.sum() / lengths.sum()))
            del accumulated
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, config.max_grad_norm))
        if not math.isfinite(grad_norm):
            raise FloatingPointError(f"non-finite gradient at step {step}")
        before_step = torch.cat([p.detach().reshape(-1) for p in params]).clone()
        optimizer.step()
        row.update(loss=float(loss.detach()), grad_norm=grad_norm, clipped=grad_norm > config.max_grad_norm,
                   step_update_norm=float((torch.cat([p.detach().reshape(-1) for p in params]) - before_step).norm()))
        history.append(row)
        log(f"step {step:3d}/{len(schedule)}  loss {row['loss']:.4f}  grad {grad_norm:.3e}  ESS {row['weights']['relative_ess']:.3f}")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_seconds = time.perf_counter() - train_started

    end_state = trainable_state(model)
    update = flatten(end_state) - flatten(start_state)
    start_norm = float(flatten(start_state).norm())
    ess = [h["weights"]["relative_ess"] for h in history]
    return {
        "config": config.to_dict(),
        "schedule": schedule_info(schedule),
        **({} if config.microbatch is None else {"accumulation": {
            "microbatch": config.microbatch, "pieces": len(pieces), "largest_piece": max(len(p) for p in pieces), "smallest_piece": min(len(p) for p in pieces),
            "reference_cached_on_the_pieces": True, "logp_recomputation_max_abs": max(h["accumulation"]["logp_recomputation_max_abs"] for h in history)}}),
        "reference": {"key": reference.key, "discrepancy_before_training": discrepancy,
                      "first_step_log_ratio_max_abs": max(abs(history[0]["weights"]["log_ratio_min"]), abs(history[0]["weights"]["log_ratio_max"]))},
        "rewards": {"mode": config.rewards, "true_mean": float(rewards.mean()), "true_std": float(rewards.std()), "used_mean": float(used_rewards.mean()),
                    "used_std": float(used_rewards.std()), "permutation": permutation},
        "gradient_parts_of": None if config.decomposition_every is None else (
            "the MargE loss this run trains on" if config.objective == "marge" else
            f"the MargE loss at alpha {config.alpha:g} and lambda {config.lambda_reg:g} with the true rewards: a diagnostic, not the cross-entropy this run trains on"),
        "steps": len(history), "history": history,
        "update": {"norm": float(update.norm()), "relative_to_start": float(update.norm()) / start_norm if start_norm > 0 else None,
                   "effective_weight_change": effective_weight_change(start_state, end_state), "max_abs": float(update.abs().max())},
        "weights": {"relative_ess_min": min(ess), "relative_ess_mean": float(np.mean(ess)), "relative_ess_last": ess[-1],
                    "max_weight_max": max(h["weights"]["max_weight"] for h in history),
                    "max_weight_times_batch_max": max(h["weights"]["max_weight_times_batch"] for h in history),
                    "log_ratio_std_max": max(h["weights"]["log_ratio_std"] for h in history),
                    "log_ratio_max_abs": max(max(abs(h["weights"]["log_ratio_min"]), abs(h["weights"]["log_ratio_max"])) for h in history)},
        "clipped_steps": sum(h["clipped"] for h in history), "clipped_fraction": sum(h["clipped"] for h in history) / len(history),
        "adapter_sha256": {"start": start_digest, "end": trainable_digest(model)},
        "trainable_parameters": sum(p.numel() for p in params),
        "oracle_calls_total": 0, "oracle_calls_unique": 0,
        "seconds": {"reference": round(reference_seconds, 3), "training": round(train_seconds, 3)},
        "gpu_seconds": round(train_seconds + reference_seconds, 3) if device.type == "cuda" else 0.0,
        "gpu_peak_memory_mib": round(torch.cuda.max_memory_allocated(device) / 1024**2, 1) if device.type == "cuda" else None,
        "device": str(device),
    }
