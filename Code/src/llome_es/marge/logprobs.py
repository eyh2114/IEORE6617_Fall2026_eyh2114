"""Log-probability of a completion given its prompt: ``log pi(y | x)``, summed over the completion tokens.

One helper for everything in the MargE baseline that needs a likelihood: the
policy term of the loss (with gradients), the frozen reference likelihoods, and
the ranking of generated candidates during refinement.

The examples are the SFT ones (``sft.tokenization``): the text
``"<inc> " + input + "\\n" + target``, with ``labels`` set to -100 on the
prompt, the newline delimiter and padding. For a causal model the logits at
position ``t`` predict token ``t + 1``, so logits and labels are shifted by one
before the completion positions are picked out.

``completion_logps_from_logits`` follows ``MargeTrainer.get_batch_logps`` of the
authors' code (prescient-design/llome, commit c15ef89, MIT License; see
THIRD_PARTY_NOTICES.md). Differences: the log-softmax is taken in float64 and
only at completion positions (at Pythia's logit magnitudes a float32
log-softmax carries about 1e-4 of rounding error per token, which matters for
the importance ratio ``log pi - log pi_ref``); a label on the first token and
an example without completion tokens are errors here, where the original
ignores the first and returns 0 for the second.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from ..sft.tokenization import IGNORE_INDEX, Encoded, collate
from .numerics import likelihood_numerics


def completion_logps_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum of the log-probabilities of the labelled tokens, and how many there are, per example.

    Args:
        logits: (batch, positions, vocabulary), as the model returns them.
        labels: (batch, positions): the token id where a token belongs to the
            completion, -100 elsewhere (prompt, delimiter, padding).

    Returns:
        ``logps`` (batch,), float64, differentiable with respect to ``logits``;
        ``lengths`` (batch,), int64, the number of completion tokens.
    """
    if logits.dim() != 3 or logits.shape[:-1] != labels.shape:
        raise ValueError(f"logits {tuple(logits.shape)} and labels {tuple(labels.shape)} do not match")
    if bool((labels[:, 0] != IGNORE_INDEX).any()):
        raise ValueError("the first token is labelled, but nothing precedes it to predict it from")
    targets = labels[:, 1:]
    mask = targets != IGNORE_INDEX
    lengths = mask.sum(dim=1)
    if bool((lengths == 0).any()):
        raise ValueError("an example has no completion tokens")
    rows = mask.nonzero(as_tuple=True)[0]
    # Only the completion positions go through the softmax: (completion tokens, vocabulary).
    token_logps = torch.log_softmax(logits[:, :-1][mask].double(), dim=-1).gather(1, targets[mask].unsqueeze(1)).squeeze(1)
    logps = torch.zeros(labels.shape[0], dtype=torch.float64, device=logits.device).index_add(0, rows, token_logps)
    return logps, lengths


def completion_logps(model, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """``log pi(y | x)`` and the completion length for a collated batch (``sft.tokenization.collate``).

    Runs the model as it is: gradients are recorded unless the caller disabled
    them, and dropout follows the model's mode. The batch must already be on
    the model's device. The forward pass uses the attention kernel of
    ``numerics`` (the accurate one; the GPU's default kernel gives float32
    gradients that are far from the float64 ones).
    """
    with likelihood_numerics():
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False).logits
    return completion_logps_from_logits(logits, batch["labels"])


@torch.no_grad()
def score_completions(model, examples: Sequence[Encoded], pad_token_id: int, *, batch_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """``log pi(y | x)`` and the completion length of every example, without gradients and with dropout off.

    Returns float64 log-probabilities and int64 lengths, in the order of
    ``examples``. The model's training mode is put back afterwards. This is the
    untempered model likelihood (temperature 1), whatever temperature a
    completion was sampled at.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    logps, lengths = [], []
    try:
        for start in range(0, len(examples), batch_size):
            batch = {k: v.to(device) for k, v in collate(examples[start : start + batch_size], pad_token_id).items()}
            lp, n = completion_logps(model, batch)
            logps.append(lp.cpu().numpy())
            lengths.append(n.cpu().numpy())
    finally:
        model.train(was_training)
    if not logps:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64)
    return np.concatenate(logps), np.concatenate(lengths)
