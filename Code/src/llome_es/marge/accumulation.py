"""The gradient of a normalization batch that does not fit in memory in one pass: the same loss, backpropagated in pieces. No oracle.

The MargE loss of a batch is a function of the batch's likelihoods
``ell_i = log pi_theta(y_i | x_i)`` only (``loss.marge_loss``), so by the chain
rule its parameter gradient is

    grad loss = sum_i  (d loss / d ell_i) * grad ell_i .

``AccumulatedBatch`` computes exactly that in two passes over the batch, cut
into consecutive *pieces* of at most ``microbatch`` examples:

1. without gradients, the likelihoods of every piece: the whole batch's
   ``ell``, from which the loss, the importance weights and ``d loss / d ell``
   follow (the last by autograd on the literal loss, with ``ell`` as the leaf);
2. with gradients, piece by piece, ``sum_i c_i * ell_i`` with the constants
   ``c = d loss / d ell`` of the piece, backpropagated and accumulated.

Nothing about the objective changes: the normalization batch, the
self-normalized weights (differentiated, not detached: their derivative is
inside ``c``), the reduction and the rewards are those of the single pass. Only
the arithmetic differs, by float32 rounding: a likelihood depends in its last
digits on the batch it is computed in (docs/MARGE.md), and here that batch is
the piece. The reference likelihoods of a round must therefore be cached on the
same pieces (``layout``), which ``trainer.train_round`` does; policy and
reference then agree exactly before the first update, as in the single pass.

The single pass stays the default everywhere (``MargeTrainConfig.microbatch``
is ``None``); this path exists for a model whose batch of 64 exceeds the GPU.
It is the "exact logical-batch normalization" allowed for that case
(docs/MARGE.md, B2/B3 review of 2026-12-03), and not gradient accumulation over
independently normalized microbatches, which is a different objective
(``tests/test_marge_loss.py``).
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import torch

from ..sft.tokenization import Encoded, collate
from .logprobs import completion_logps
from .loss import logp_coefficients


def split(batch: Sequence[int], microbatch: int) -> list[list[int]]:
    """``batch`` cut into consecutive pieces of at most ``microbatch`` examples, in order."""
    if isinstance(microbatch, bool) or not isinstance(microbatch, int) or microbatch < 1:
        raise ValueError("microbatch must be a positive integer")
    batch = list(batch)
    return [batch[i : i + microbatch] for i in range(0, len(batch), microbatch)]


def layout(schedule: Sequence[Sequence[int]], microbatch: int) -> list[list[int]]:
    """The pieces of every batch of ``schedule``, in order: the batches in which likelihoods are actually computed."""
    return [piece for batch in schedule for piece in split(batch, microbatch)]


def _flat(grads, params) -> torch.Tensor:
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1).double() for g, p in zip(grads, params)])


class AccumulatedBatch:
    """One normalization batch processed in pieces. Construction runs the first pass (no gradients).

    ``logps`` (B,) float64 and ``lengths`` (B,) int64 are in the order of
    ``batch``; they carry no graph.
    """

    def __init__(self, model, examples: Sequence[Encoded], batch: Sequence[int], pad_token_id: int, microbatch: int) -> None:
        self.model = model
        self.device = next(model.parameters()).device
        self.microbatch = microbatch
        self._examples, self._pad = examples, pad_token_id
        self._pieces = split(list(batch), microbatch)
        self._slices, start = [], 0
        for piece in self._pieces:
            self._slices.append(slice(start, start + len(piece)))
            start += len(piece)
        logps, lengths = [], []
        with torch.no_grad():
            for k in range(len(self._pieces)):
                lp, n = self._forward(k)
                logps.append(lp)
                lengths.append(n)
        self.logps, self.lengths = torch.cat(logps), torch.cat(lengths)

    def _forward(self, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        data = {name: v.to(self.device) for name, v in collate([self._examples[i] for i in self._pieces[k]], self._pad).items()}
        return completion_logps(self.model, data)

    def coefficients(self, loss_of: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        """``d loss / d ell`` at the batch's likelihoods, by autograd on ``loss_of`` with the likelihoods as the leaf."""
        leaf = self.logps.clone().requires_grad_(True)
        (c,) = torch.autograd.grad(loss_of(leaf), leaf)
        return c.detach()

    def backward(self, loss_of: Callable[[torch.Tensor], torch.Tensor]) -> dict[str, Any]:
        """Add the gradient of ``loss_of(ell)`` to the parameters' ``.grad`` (second pass). Returns what was done.

        ``logp_recomputation_max_abs`` is the largest difference between a
        likelihood of the second pass and the first pass's: zero when the
        hardware reproduces a forward pass.
        """
        c = self.coefficients(loss_of)
        worst = 0.0
        for k, where in enumerate(self._slices):
            lp, _ = self._forward(k)
            worst = max(worst, float((lp.detach() - self.logps[where]).abs().max()))
            (c[where] * lp).sum().backward()
        return {"microbatch": self.microbatch, "pieces": len(self._pieces), "piece_sizes": [len(p) for p in self._pieces], "logp_recomputation_max_abs": worst}

    def gradients(self, coefficients: dict[str, torch.Tensor], params: Sequence[torch.Tensor]) -> dict[str, torch.Tensor]:
        """The flattened parameter gradient ``sum_i c_i * grad(ell_i)`` for each named coefficient vector, without touching ``.grad``."""
        out = {name: None for name in coefficients}
        for k, where in enumerate(self._slices):
            lp, _ = self._forward(k)
            for j, (name, c) in enumerate(coefficients.items()):
                grads = torch.autograd.grad((c[where] * lp).sum(), params, retain_graph=j + 1 < len(coefficients), allow_unused=True)
                flat = _flat(grads, params)
                out[name] = flat if out[name] is None else out[name] + flat
        return out


def accumulated_gradient_decomposition(batch: AccumulatedBatch, reference_logps, rewards, params: Sequence[torch.Tensor], *, alpha: float = 1.0,
                                       lambda_reg: float = 10.0) -> dict[str, Any]:
    """``loss.gradient_decomposition`` for a batch processed in pieces: the same quantities under the same names.

    The three parts come from the analytic coefficients
    (``loss.logp_coefficients``); the total is the gradient the training step
    uses, from the autograd derivative of the literal loss with respect to the
    likelihoods. ``decomposition_error`` compares the two, as in the single pass.
    """
    from .loss import marge_loss

    parts = logp_coefficients(batch.logps, reference_logps, batch.lengths, rewards, alpha=alpha, lambda_reg=lambda_reg)
    total_c = batch.coefficients(lambda ell: marge_loss(ell, reference_logps, batch.lengths, rewards, alpha=alpha, lambda_reg=lambda_reg, allow_singleton=True).loss)
    g = batch.gradients({**parts, "total": total_c}, params)
    total = g.pop("total")
    norms = {name: float(v.norm()) for name, v in g.items()}
    total_norm = float(total.norm())

    def cosine(u: torch.Tensor, v: torch.Tensor) -> "float | None":
        nu, nv = float(u.norm()), float(v.norm())
        return float(u @ v) / (nu * nv) if nu > 0 and nv > 0 else None

    error = g["reward"] + g["likelihood"] + g["regularization"] - total
    return {
        "total_norm": total_norm,
        "reward_norm": norms["reward"], "likelihood_norm": norms["likelihood"], "regularization_norm": norms["regularization"],
        "reward_over_regularization": norms["reward"] / norms["regularization"] if norms["regularization"] > 0 else None,
        "reward_over_likelihood": norms["reward"] / norms["likelihood"] if norms["likelihood"] > 0 else None,
        "reward_over_total": norms["reward"] / total_norm if total_norm > 0 else None,
        "likelihood_over_total": norms["likelihood"] / total_norm if total_norm > 0 else None,
        "regularization_over_total": norms["regularization"] / total_norm if total_norm > 0 else None,
        "cosine_reward_total": cosine(g["reward"], total),
        "cosine_likelihood_total": cosine(g["likelihood"], total),
        "cosine_regularization_total": cosine(g["regularization"], total),
        "cosine_reward_likelihood": cosine(g["reward"], g["likelihood"]),
        "cosine_reward_regularization": cosine(g["reward"], g["regularization"]),
        "cosine_likelihood_regularization": cosine(g["likelihood"], g["regularization"]),
        "decomposition_error": float(error.abs().max()),
        "decomposition_error_norm": float(error.norm()),
    }
