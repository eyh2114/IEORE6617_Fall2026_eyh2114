"""Gaussian perturbations of a LoRA adapter, applied in place and restored exactly.

The adapter's tensors are the search parameters. A perturbation is
``theta + rho * unit[t] * eps[t]`` for every tensor ``t``, where ``eps`` is
standard normal noise and ``unit`` sets what a relative scale ``rho`` of 1 means:

``per_tensor``
    ``unit[t]`` is the root-mean-square entry of tensor ``t``. The perturbation
    of every tensor then has an expected norm of ``rho`` times that tensor's
    norm, whatever its size.
``global``
    ``unit[t]`` is the root-mean-square entry of the whole adapter, the same for
    all tensors (isotropic noise). Its expected norm is ``rho`` times the norm
    of the whole adapter.

The noise is Gaussian with a fixed standard deviation ``rho * unit``. It is not
rescaled to an exact norm: ``rho`` is the expected relative norm of the
perturbation, and the realized norm varies from draw to draw (by about 2% for a
single ``lora_A`` tensor of the 160M adapter, 0.1% for the whole adapter). A
direction normalized to an exact norm would be a different method.

Nothing here computes a gradient. The reference copy of the parameters is never
modified; ``restore`` copies it back, so restoring is exact to the bit.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import torch

MODES = ("per_tensor", "global")


def adapter_parameters(model) -> dict[str, torch.nn.Parameter]:
    """The LoRA tensors of ``model`` by name, in the model's parameter order."""
    params = {name: p for name, p in model.named_parameters() if "lora_" in name}
    if not params:
        raise ValueError("the model has no LoRA parameters")
    return params


def short_name(name: str) -> str:
    """``layers.3.attention.query_key_value.lora_A`` from a full parameter name."""
    return name.replace("base_model.model.", "").replace("gpt_neox.", "").replace(".default.weight", "")


def parameter_report(params: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    """Shape, norm and entry statistics of each tensor, and totals by kind (``lora_A``, ``lora_B``)."""
    tensors = []
    for name, p in params.items():
        x = p.detach().double().flatten()
        tensors.append({
            "name": short_name(name), "kind": "lora_A" if "lora_A" in name else "lora_B", "shape": list(p.shape), "size": x.numel(),
            "norm": float(x.norm()), "rms": float(x.pow(2).mean().sqrt()), "mean": float(x.mean()), "abs_max": float(x.abs().max()),
        })

    def total(rows):
        size, square = sum(r["size"] for r in rows), sum(r["norm"] ** 2 for r in rows)
        norms, rms = [r["norm"] for r in rows], [r["rms"] for r in rows]
        return {"tensors": len(rows), "size": size, "norm": math.sqrt(square), "rms": math.sqrt(square / size),
                "tensor_norm_min": min(norms), "tensor_norm_max": max(norms), "tensor_rms_min": min(rms), "tensor_rms_max": max(rms)}

    return {"tensors": tensors, "all": total(tensors), "by_kind": {k: total([r for r in tensors if r["kind"] == k]) for k in ("lora_A", "lora_B")}}


def unit_scales(params: Mapping[str, torch.Tensor], mode: str) -> dict[str, float]:
    """For each tensor, the noise standard deviation that a relative scale of 1 stands for."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    squares = {name: float(p.detach().double().pow(2).sum()) for name, p in params.items()}
    if mode == "global":
        rms = math.sqrt(sum(squares.values()) / sum(p.numel() for p in params.values()))
        return {name: rms for name in params}
    return {name: math.sqrt(squares[name] / params[name].numel()) for name in params}


def sample_noise(params: Mapping[str, torch.Tensor], seed: int) -> dict[str, torch.Tensor]:
    """Standard normal noise shaped like ``params``, on the CPU.

    Drawn from a CPU generator seeded with ``seed``, tensor by tensor in order,
    so a seed gives the same direction on any device.
    """
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return {name: torch.randn(p.shape, generator=generator, dtype=torch.float32) for name, p in params.items()}


@torch.no_grad()
def relative_change(params: Mapping[str, torch.Tensor], reference: Mapping[str, torch.Tensor], by_layer: bool = False) -> dict[str, Any]:
    """How far the adapter tensors ``params`` are from ``reference``.

    ``parameters``: norm of the parameter change over the norm of the
    reference. ``update``: the same for the low-rank weight update ``B @ A``
    that the adapter adds to the frozen weights, over all layers.

    With ``by_layer``, also ``parameters_lora_A`` and ``parameters_lora_B`` (each
    kind's change over that kind's norm) and ``update_by_layer``: for every
    ``lora_A``/``lora_B`` pair in order, the change of that layer's ``B @ A``
    over the norm of that layer's reference ``B @ A``.
    """
    change = {n: float((p.detach().double() - reference[n].double()).pow(2).sum()) for n, p in params.items()}
    total = {n: float(r.double().pow(2).sum()) for n, r in reference.items()}
    diff, base, layers = 0.0, 0.0, []
    for name in params:
        if "lora_A" not in name:
            continue
        other = name.replace("lora_A", "lora_B")
        now = params[other].detach().double() @ params[name].detach().double()
        ref = reference[other].double() @ reference[name].double()
        d, b = float((now - ref).pow(2).sum()), float(ref.pow(2).sum())
        diff += d
        base += b
        layers.append(math.sqrt(d / b) if b else float("nan"))
    out: dict[str, Any] = {"parameters": math.sqrt(sum(change.values()) / sum(total.values())), "update": math.sqrt(diff / base) if base else float("nan")}
    if by_layer:
        for kind in ("lora_A", "lora_B"):
            names = [n for n in params if kind in n]
            out[f"parameters_{kind}"] = math.sqrt(sum(change[n] for n in names) / sum(total[n] for n in names))
        out["update_by_layer"] = layers
    return out


@torch.no_grad()
def relative_weight_change(params: Mapping[str, torch.Tensor], reference: Mapping[str, torch.Tensor]) -> dict[str, float]:
    """``parameters`` and ``update`` of ``relative_change``, computed without forming any ``B @ A``.

    For optimization loops, where the full weight update of a layer (2304 by
    768 for the 160M adapter) should not be built at every step. With
    ``dA = A - A_ref`` and ``dB = B - B_ref``, the change of a layer's update is
    ``B A - B_ref A_ref = dB A + B_ref dA``, and its squared norm is

        tr(dB'dB  A A') + 2 tr(dB'B_ref  dA A') + tr(B_ref'B_ref  dA dA'),

    which needs only rank-by-rank matrices. Every term is second order in the
    change, so nothing large is subtracted, and it is exactly 0 at the reference.
    """
    change = sum(float((p.detach().double() - reference[n].double()).pow(2).sum()) for n, p in params.items())
    total = sum(float(r.double().pow(2).sum()) for r in reference.values())
    diff, base = 0.0, 0.0
    for name in params:
        if "lora_A" not in name:
            continue
        other = name.replace("lora_A", "lora_B")
        a, a0 = params[name].detach().double(), reference[name].double()
        b, b0 = params[other].detach().double(), reference[other].double()
        da, db = a - a0, b - b0
        diff += float(((db.T @ db) * (a @ a.T)).sum() + 2 * ((db.T @ b0) * (a @ da.T)).sum() + ((b0.T @ b0) * (da @ da.T)).sum())
        base += float(((b0.T @ b0) * (a0 @ a0.T)).sum())
    return {"parameters": math.sqrt(change / total), "update": math.sqrt(max(diff, 0.0) / base) if base else float("nan")}


class Perturber:
    """Set a model's adapter to ``reference + coefficient * unit * noise``, and put the reference back.

    The reference is copied when the object is made and is never written to.
    """

    def __init__(self, model, mode: str = "per_tensor") -> None:
        self.params = adapter_parameters(model)
        self.mode = mode
        self.reference = {name: p.detach().clone() for name, p in self.params.items()}
        self.unit = unit_scales(self.reference, mode)

    @torch.no_grad()
    def apply(self, noise: Mapping[str, torch.Tensor], coefficient: float) -> None:
        """Overwrite the adapter with the reference plus ``coefficient * unit * noise`` (not cumulative)."""
        if set(noise) != set(self.params):
            raise ValueError("noise tensors do not match the adapter's parameters")
        for name, p in self.params.items():
            eps = noise[name].to(device=p.device, dtype=p.dtype)
            p.copy_(self.reference[name] + (coefficient * self.unit[name]) * eps)

    @torch.no_grad()
    def restore(self) -> None:
        for name, p in self.params.items():
            p.copy_(self.reference[name])

    def is_restored(self) -> bool:
        """Whether every adapter tensor equals the reference bit for bit."""
        return all(torch.equal(p.detach(), self.reference[name]) for name, p in self.params.items())

    def relative_change(self) -> dict[str, float]:
        """How far the adapter currently is from the reference (see ``relative_change``)."""
        return relative_change(self.params, self.reference)
