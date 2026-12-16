"""Numerical settings of the MargE likelihood and gradient computations, and a record of them.

**Attention kernel.** With the model in float32 on a CUDA GPU, PyTorch's
``scaled_dot_product_attention`` picks a fused "memory-efficient" kernel when
an attention mask is passed, which is how Pythia (GPT-NeoX) calls it. Measured
on the selected SFT checkpoint (docs/MARGE.md, "Numerics on the GPU"): the
gradient of the completion likelihoods computed through that kernel differs
from the float64 gradient by about 38% of its norm, although the likelihoods
themselves agree to a few 1e-3. Through the plain "math" kernel (separate
matmul, softmax, matmul) the difference is under 1%, as on a CPU, at the same
speed and memory. The reward-dependent part of the MargE gradient is between
0.1% and 5% of the gradient, so the fused kernel is not usable here.

Every forward pass made through ``logprobs.completion_logps`` therefore runs
with the math kernel only (``likelihood_numerics``): the reference
likelihoods, the policy term of the loss and its backward pass, the gradient
diagnostics, and the rescoring of candidates. The kernel is chosen in the
forward pass; the backward pass follows the operations the forward recorded.
On a CPU the setting changes nothing.

Generation (``es.sampling``) is not touched: it makes no backward pass and it
stays on the path every earlier experiment used.

``set_attention_kernel("default")`` restores PyTorch's choice; it exists for
the diagnostic that measures the difference, not for experiments.

**Precision.** The model is float32; the log-softmax over completion tokens is
float64 (``logprobs``). TF32 is whatever PyTorch's flags say; ``settings``
records them, and the scripts check they are the same for every configuration.
"""

from __future__ import annotations

import contextlib
from typing import Any, Iterator

import torch

ATTENTION_KERNELS = ("math", "default")
_attention_kernel = "math"


def attention_kernel() -> str:
    """Which attention kernel likelihood computations use: ``"math"`` (the setting for experiments) or ``"default"``."""
    return _attention_kernel


def set_attention_kernel(name: str) -> None:
    """Choose the kernel for every later ``completion_logps`` call. ``"default"`` is for diagnostics only."""
    global _attention_kernel
    if name not in ATTENTION_KERNELS:
        raise ValueError(f"the attention kernel must be one of {ATTENTION_KERNELS}, got {name!r}")
    _attention_kernel = name


@contextlib.contextmanager
def likelihood_numerics() -> Iterator[None]:
    """Run a forward pass with the attention kernel MargE uses. The flags are put back afterwards."""
    if _attention_kernel == "math":
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            yield
    else:
        yield


def settings(model=None) -> dict[str, Any]:
    """The numerical settings in force, for a result file. With ``model``, also the dtypes of its parameters and whether dropout is off."""
    out: dict[str, Any] = {
        "likelihood_attention_kernel": _attention_kernel,
        "generation_attention_kernel": "default (PyTorch's choice; generation makes no backward pass)",
        "model_precision": "float32", "log_softmax_precision": "float64",
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic), "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "sdp_kernels_enabled_outside_likelihoods": {"flash": bool(torch.backends.cuda.flash_sdp_enabled()), "mem_efficient": bool(torch.backends.cuda.mem_efficient_sdp_enabled()),
                                                    "math": bool(torch.backends.cuda.math_sdp_enabled())},
        "autocast": False,
    }
    if model is not None:
        dropout = [m for m in model.modules() if isinstance(m, torch.nn.Dropout)]
        out.update(parameter_dtypes=sorted({str(p.dtype) for p in model.parameters()}), model_in_training_mode=bool(model.training),
                   dropout_modules=len(dropout), dropout_modules_with_positive_rate=sum(m.p > 0 for m in dropout),
                   dropout_modules_active=sum(m.training and m.p > 0 for m in dropout))
    return out
