"""MargE baseline (Chen et al. 2024): the gradient-based LLOME variant ES is compared with. See docs/MARGE.md."""

from .logprobs import completion_logps, completion_logps_from_logits, score_completions
from .loss import (
    PARTS,
    MargeLoss,
    gradient_by_part,
    gradient_decomposition,
    improvement_rewards,
    logp_coefficients,
    marge_loss,
    weight_diagnostics,
)
from .numerics import attention_kernel, likelihood_numerics, set_attention_kernel
from .numerics import settings as numerics_settings
from .pairs import RoundPairs, round_pairs
from .reference import (
    ReferenceCache,
    batch_schedule,
    compute_reference,
    load_reference,
    reference_discrepancy,
    reference_key,
    save_reference,
    schedule_info,
    trainable_digest,
)
from .trainer import MargeTrainConfig, compare_updates, effective_weight_change, flatten, permute_rewards, train_round, trainable_state

__all__ = [
    "PARTS",
    "MargeLoss",
    "MargeTrainConfig",
    "ReferenceCache",
    "RoundPairs",
    "attention_kernel",
    "batch_schedule",
    "compare_updates",
    "completion_logps",
    "completion_logps_from_logits",
    "compute_reference",
    "effective_weight_change",
    "flatten",
    "gradient_by_part",
    "gradient_decomposition",
    "improvement_rewards",
    "likelihood_numerics",
    "load_reference",
    "logp_coefficients",
    "marge_loss",
    "numerics_settings",
    "permute_rewards",
    "reference_discrepancy",
    "reference_key",
    "round_pairs",
    "save_reference",
    "schedule_info",
    "score_completions",
    "set_attention_kernel",
    "train_round",
    "trainable_digest",
    "trainable_state",
    "weight_diagnostics",
]
