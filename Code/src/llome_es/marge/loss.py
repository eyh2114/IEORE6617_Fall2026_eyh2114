"""The MargE objective (Chen et al. 2024, Eq. 32, 34, 35), its reward (Eq. 9) and diagnostics.

For a normalization batch of ``B`` pairs ``(x_i, y_i)`` with

    ell_i     = log pi_theta(y_i | x_i)      summed over completion tokens, differentiable
    ell_ref_i = log pi_ref(y_i | x_i)        a constant
    L_i       = number of completion tokens
    r_i       = reward of the pair           a constant

the importance weights are self-normalized within the batch,

    p = softmax(ell - ell_ref)               (w_i = exp(ell_i - ell_ref_i), p_i = w_i / sum_j w_j)

and the loss is the literal batch mean of the per-example terms:

    a_i  = ell_i / L_i
    loss = (1 / B) * sum_i [ alpha * p_i * (a_i - r_i)  -  lambda_reg * a_i ]

The weights stay differentiable: the reward enters the gradient only through
``d p / d ell``. Its derivative is

    d loss / d ell_i = [ alpha * p_i * (b_i - M + 1 / L_i)  -  lambda_reg / L_i ] / B,
    b_i = a_i - r_i,   M = sum_j p_j b_j

which splits into three parts (``logp_coefficients``):

    reward          -alpha * p_i * (r_i - R) / B,             R = sum_j p_j r_j
    likelihood      +alpha * p_i * (a_i - A + 1 / L_i) / B,   A = sum_j p_j a_j
    regularization  -lambda_reg / (L_i * B)

Two consequences, both tested:

* The reward part depends on the rewards only through ``r_i - R``. Adding a
  constant to every reward of a batch changes nothing, and in a batch of one
  the reward part is exactly zero: the loss is then
  ``(alpha - lambda_reg) * ell / L - alpha * r`` and trains like rescaled SFT.
  ``marge_loss`` therefore refuses a batch of one unless asked not to.
* The reward and likelihood parts carry ``p_i``, which is about ``1 / B``, on
  top of the ``1 / B`` of the mean; the regularization part does not. Under
  this literal reduction the per-example coefficient of the regularization
  part is larger than the other two by a factor of order
  ``B * lambda_reg / alpha``. Measured gradient norms are in docs/MARGE.md.

``marge_loss`` is the mathematics of ``MargeTrainer.marge_loss`` and
``get_batch_loss_metrics`` in the authors' code (prescient-design/llome, commit
c15ef89, MIT License; see THIRD_PARTY_NOTICES.md) with
``self_normalize_weights=True``. Differences: the weights come from a softmax
of the log ratio instead of ``exp`` followed by a division (the same numbers,
without overflow); the regularization coefficient is called ``lambda_reg`` as
in the paper (``beta`` upstream); rewards use our higher-is-better fitness.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple, Sequence

import numpy as np
import torch

PARTS = ("reward", "likelihood", "regularization")


# ---------------------------------------------------------------- reward (Eq. 9)


def improvement_rewards(input_fitness: Sequence["float | None"], target_fitness: Sequence["float | None"]) -> np.ndarray:
    """``r(x, y) = max(0, f(y) - f(x))`` with an infeasible sequence counted as fitness 0.

    Fitness is the raw oracle value, higher is better; ``None`` or ``-inf``
    means infeasible. Raw values are not altered: this is a transformation for
    training only. NaN and ``+inf`` are errors.

    The authors' ``get_ehrlich_rewards`` computes the same thing on negated
    scores (``input - target`` when the input's score is higher, i.e. worse).
    """
    if len(input_fitness) != len(target_fitness):
        raise ValueError("one input fitness and one target fitness per pair are needed")

    def effective(value: "float | None") -> float:
        if value is None:
            return 0.0
        value = float(value)
        if math.isnan(value) or value == math.inf:
            raise ValueError(f"fitness must be finite, -inf or None, got {value!r}")
        return 0.0 if value == -math.inf else value

    return np.array([max(0.0, effective(t) - effective(i)) for i, t in zip(input_fitness, target_fitness)], dtype=np.float64)


# ---------------------------------------------------------------- loss (Eq. 32)


class MargeLoss(NamedTuple):
    """``loss = target + regularization``. Everything except ``weights`` and ``log_ratios`` is a scalar."""

    loss: torch.Tensor
    target: torch.Tensor  # alpha * mean_i p_i (a_i - r_i): the importance-weighted term
    regularization: torch.Tensor  # -lambda_reg * mean_i a_i
    weights: torch.Tensor  # p, (B,), sums to one, differentiable
    log_ratios: torch.Tensor  # ell - ell_ref, (B,)


def _prepare(policy_logps, reference_logps, lengths, rewards, allow_singleton: bool = True):
    if policy_logps.dim() != 1:
        raise ValueError("policy_logps must be one-dimensional: one value per example of the normalization batch")
    dtype, device = policy_logps.dtype, policy_logps.device
    reference = torch.as_tensor(reference_logps).detach().to(device=device, dtype=dtype)
    rewards = torch.as_tensor(rewards).detach().to(device=device, dtype=dtype)
    lengths = torch.as_tensor(lengths).detach().to(device=device, dtype=dtype)
    if not (reference.shape == rewards.shape == lengths.shape == policy_logps.shape):
        raise ValueError("policy_logps, reference_logps, lengths and rewards must have the same shape")
    if len(policy_logps) == 0:
        raise ValueError("the normalization batch is empty")
    if len(policy_logps) == 1 and not allow_singleton:
        raise ValueError("a normalization batch of one makes the reward drop out of the gradient (the weight is identically 1); "
                         "use at least two examples")
    if not bool(torch.isfinite(reference).all()) or not bool(torch.isfinite(rewards).all()):
        raise ValueError("reference log-probabilities and rewards must be finite")
    if bool((lengths <= 0).any()):
        raise ValueError("completion lengths must be positive")
    return reference, lengths, rewards


def marge_loss(policy_logps: torch.Tensor, reference_logps, lengths, rewards, *, alpha: float = 1.0, lambda_reg: float = 10.0,
               allow_singleton: bool = False) -> MargeLoss:
    """The self-normalized MargE loss of one normalization batch. See the module docstring.

    ``policy_logps`` carries the gradient; ``reference_logps``, ``lengths`` and
    ``rewards`` are constants (detached here whatever they were). All four are
    (B,). The importance weights are not detached. ``allow_singleton`` exists
    for the test that demonstrates the reward dropping out of a batch of one.
    """
    reference, lengths, rewards = _prepare(policy_logps, reference_logps, lengths, rewards, allow_singleton)
    log_ratios = policy_logps - reference
    weights = torch.softmax(log_ratios, dim=0)
    normalized = policy_logps / lengths
    target = alpha * (weights * (normalized - rewards)).mean()
    regularization = -lambda_reg * normalized.mean()
    return MargeLoss(loss=target + regularization, target=target, regularization=regularization, weights=weights, log_ratios=log_ratios)


# ---------------------------------------------------------------- derivative, by part


@torch.no_grad()
def logp_coefficients(policy_logps: torch.Tensor, reference_logps, lengths, rewards, *, alpha: float = 1.0,
                      lambda_reg: float = 10.0) -> dict[str, torch.Tensor]:
    """``d loss / d ell_i`` split into its reward, likelihood and regularization parts. Constants, (B,) each.

    Their sum is the full derivative, so the gradient of the loss with respect
    to the parameters is ``sum_i c_i * grad(ell_i)`` with ``c`` that sum. Used
    to measure each part's gradient separately, and by a memory-saving
    two-pass computation of the same gradient (weights from a first pass over
    the whole logical batch, backpropagation in smaller batches).
    """
    reference, lengths, rewards = _prepare(policy_logps, reference_logps, lengths, rewards)
    ell = policy_logps.detach()
    p = torch.softmax(ell - reference, dim=0)
    a = ell / lengths
    B = len(ell)
    return {
        "reward": -alpha * p * (rewards - (p * rewards).sum()) / B,
        "likelihood": alpha * p * (a - (p * a).sum() + 1.0 / lengths) / B,
        "regularization": -lambda_reg / (lengths * B),
    }


def gradient_by_part(policy_logps: torch.Tensor, coefficients: dict[str, torch.Tensor], params: Sequence[torch.Tensor]) -> dict[str, torch.Tensor]:
    """The flattened parameter gradient of each part: ``sum_i c_i * grad(ell_i)``. Keeps the graph of ``policy_logps``."""
    out = {}
    for name, c in coefficients.items():
        grads = torch.autograd.grad((c * policy_logps).sum(), params, retain_graph=True, allow_unused=True)
        out[name] = torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1).double() for g, p in zip(grads, params)])
    return out


def gradient_decomposition(policy_logps: torch.Tensor, reference_logps, lengths, rewards, params: Sequence[torch.Tensor], *, alpha: float = 1.0,
                           lambda_reg: float = 10.0) -> dict[str, Any]:
    """Norms of the three parts of the loss gradient, and how they relate. A diagnostic: four backward passes.

    ``reward_norm`` is the size of everything in the gradient that depends on
    the rewards: it equals the norm of (gradient with the rewards) minus
    (gradient with every reward set to zero). ``decomposition_error`` is the
    largest absolute difference between the sum of the parts and the gradient
    autograd computes for the loss itself, and ``decomposition_error_norm`` the
    norm of that difference: with a float32 model it is rounding in the
    backward passes, and it is the scale below which a gradient part cannot be
    told from noise.
    """
    parts = gradient_by_part(policy_logps, logp_coefficients(policy_logps, reference_logps, lengths, rewards, alpha=alpha, lambda_reg=lambda_reg), params)
    loss = marge_loss(policy_logps, reference_logps, lengths, rewards, alpha=alpha, lambda_reg=lambda_reg, allow_singleton=True).loss
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    total = torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1).double() for g, p in zip(grads, params)])
    norms = {name: float(g.norm()) for name, g in parts.items()}
    total_norm = float(total.norm())

    def cosine(u: torch.Tensor, v: torch.Tensor) -> "float | None":
        nu, nv = float(u.norm()), float(v.norm())
        return float(u @ v) / (nu * nv) if nu > 0 and nv > 0 else None

    return {
        "total_norm": total_norm,
        "reward_norm": norms["reward"], "likelihood_norm": norms["likelihood"], "regularization_norm": norms["regularization"],
        "reward_over_regularization": norms["reward"] / norms["regularization"] if norms["regularization"] > 0 else None,
        "reward_over_likelihood": norms["reward"] / norms["likelihood"] if norms["likelihood"] > 0 else None,
        "reward_over_total": norms["reward"] / total_norm if total_norm > 0 else None,
        "likelihood_over_total": norms["likelihood"] / total_norm if total_norm > 0 else None,
        "regularization_over_total": norms["regularization"] / total_norm if total_norm > 0 else None,
        "cosine_reward_total": cosine(parts["reward"], total),
        "cosine_likelihood_total": cosine(parts["likelihood"], total),
        "cosine_regularization_total": cosine(parts["regularization"], total),
        "cosine_reward_likelihood": cosine(parts["reward"], parts["likelihood"]),
        "cosine_reward_regularization": cosine(parts["reward"], parts["regularization"]),
        "cosine_likelihood_regularization": cosine(parts["likelihood"], parts["regularization"]),
        "decomposition_error": float((parts["reward"] + parts["likelihood"] + parts["regularization"] - total).abs().max()),
        "decomposition_error_norm": float((parts["reward"] + parts["likelihood"] + parts["regularization"] - total).norm()),
    }


# ---------------------------------------------------------------- importance-weight diagnostics


@torch.no_grad()
def weight_diagnostics(policy_logps: torch.Tensor, reference_logps) -> dict[str, float]:
    """Statistics of the log ratio and of the normalized importance weights of one normalization batch.

    ``ess = 1 / sum_i p_i^2`` is the effective sample size: ``B`` for uniform
    weights, 1 when one example carries all the weight. ``relative_ess`` is
    ``ess / B``. ``max_weight_times_batch`` is the largest weight relative to
    the uniform one (1 when the weights are uniform). ``log_ratio_q05`` to
    ``log_ratio_q95`` are the 5%, 25%, 50%, 75% and 95% quantiles of
    ``ell - ell_ref``.
    """
    log_ratios = (policy_logps.detach() - torch.as_tensor(reference_logps).detach().to(device=policy_logps.device, dtype=policy_logps.dtype)).double()
    p = torch.softmax(log_ratios, dim=0)
    B = len(p)
    ess = float(1.0 / (p**2).sum())
    return {
        "batch_size": B,
        "log_ratio_min": float(log_ratios.min()), "log_ratio_max": float(log_ratios.max()), "log_ratio_mean": float(log_ratios.mean()),
        "log_ratio_std": float(log_ratios.std(unbiased=False)),
        **dict(zip(("log_ratio_q05", "log_ratio_q25", "log_ratio_q50", "log_ratio_q75", "log_ratio_q95"),
                   torch.quantile(log_ratios, torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], dtype=log_ratios.dtype, device=log_ratios.device)).tolist())),
        "max_weight": float(p.max()), "max_weight_times_batch": float(p.max()) * B,
        "entropy": float(-(p * torch.log(p.clamp_min(torch.finfo(p.dtype).tiny))).sum()),
        "ess": ess, "relative_ess": ess / B,
    }
