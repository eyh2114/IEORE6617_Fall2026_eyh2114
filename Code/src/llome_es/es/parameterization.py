"""Search spaces: parameterizations ``theta(z)`` of a LoRA adapter for evolution strategies.

A search space maps a vector ``z`` to adapter tensors, with ``z = 0`` giving the
SFT adapter exactly (bit for bit). An ES optimizer works on ``z`` alone and
never sees the tensors; ``SearchSpace`` is the interface it relies on.

Three states are kept apart:

- the **anchor**: the SFT adapter, copied once when the object is made and
  never written to (``reference``). Every ``theta(z)`` is computed from it, so
  nothing is cumulative, and any scaling ``D`` is computed from it once and does
  not change as the optimizer moves.
- the **committed coordinates**: the optimizer's current mean, set with
  ``set_coordinates`` (``get_coordinates`` returns them). They start at the
  anchor, ``z = 0``.
- a **temporary candidate**: ``with space.candidate(z): ...`` puts ``theta(z)``
  in the model for the duration of the block and then puts the committed state
  back, bit for bit, also when the block raises (generation or oracle scoring
  failing must not leave a perturbed model behind).

The base model's weights are never touched. Nothing here computes a gradient.

``FullAdapter`` (dimension ``p``, every adapter entry; 589,824 for the 160M adapter)
    ``theta(z) = theta_SFT + D z``. ``D`` is diagonal: in mode ``per_tensor``
    the root-mean-square entry of each entry's tensor in the SFT adapter, in
    mode ``global`` the root-mean-square entry of the whole SFT adapter (the
    two modes of ``perturb``). ``perturb.Perturber`` is the older form of the
    same map, taking noise tensor by tensor; the M4A scripts keep using it.

``RandomProjection`` (dimension ``d``, 64 by default)
    ``theta(z) = theta_SFT + D P z`` over all ``p`` adapter entries (``lora_A``
    and ``lora_B``; ``p`` = 589,824 for the 160M adapter). Notation as in the
    project plan: ``p`` is the number of adapter parameters and ``d`` the
    dimension of ``z``. ``D`` is diagonal and holds, for every entry, the
    root-mean-square entry of its tensor in the SFT adapter (fixed; the same
    units as ``perturb``'s ``per_tensor`` mode). ``P = sqrt(p / d) * Q`` where
    ``Q`` (``p`` by ``d``) has orthonormal columns, drawn once from a seed; for
    the 160M adapter and ``d = 64`` the factor is 96. With this factor,
    ``z ~ N(0, sigma^2 I)`` gives a perturbation whose entries, in units of
    ``D``, have root-mean-square size ``sigma`` in expectation: the same
    expected overall size as a full-space ``per_tensor`` perturbation with
    ``rho = sigma``. Its realized size varies from direction to direction (as a
    chi-square with ``d`` degrees of freedom) and from tensor to tensor, and is
    never rescaled.

``RankScaling`` (dimension = number of LoRA rank components, 192 for the 160M adapter)
    ``B(z) = B_SFT * (1 + z_layer)``: one coefficient per rank component, which
    multiplies that component's column of ``lora_B``. ``lora_A`` is frozen.
    The effective update of a layer becomes ``B_SFT diag(1 + z) A_SFT``. The
    scalar adapter strength ``c`` is the special case where every coefficient is
    ``c - 1`` (``set_strength``).

A Gaussian perturbation is ``z = sigma * eps`` with ``eps`` from ``sample_z``;
it is never rescaled to an exact norm. The same ``sigma`` does not mean the same
perturbation in different parameterizations; calibrate each against the
effective change of ``B A``.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
from typing import Any, ContextManager, Protocol, runtime_checkable

import torch

from .perturb import MODES, adapter_parameters, relative_change, relative_weight_change, unit_scales


@runtime_checkable
class SearchSpace(Protocol):
    """What an ES optimizer needs from a parameterization. Coordinates are float64 vectors of length ``dimension``."""

    @property
    def dimension(self) -> int: ...

    def initial_coordinates(self) -> torch.Tensor:
        """The coordinates of the SFT anchor: zeros."""

    def set_coordinates(self, z) -> None:
        """Commit ``z``: the model becomes ``theta(z)`` and stays there."""

    def get_coordinates(self) -> torch.Tensor:
        """The committed coordinates (a copy)."""

    def restore_anchor(self) -> None:
        """Commit the SFT anchor, ``z = 0``, exactly."""

    def relative_weight_change(self) -> dict[str, float]:
        """How far the model currently is from the anchor: ``parameters`` and ``update`` (the effective ``B A``)."""

    def candidate(self, z) -> ContextManager:
        """Context manager: ``theta(z)`` inside the block, the committed state after it, whatever happens."""


def sample_z(dim: int, seed: int) -> torch.Tensor:
    """Standard normal ``z`` of length ``dim`` (float64) from a CPU generator: the same on any device."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(dim, generator=generator, dtype=torch.float64)


def orthonormal_columns(rows: int, cols: int, seed: int) -> torch.Tensor:
    """A ``rows`` by ``cols`` float64 matrix with orthonormal columns, a function of ``seed`` only.

    The QR factor of a Gaussian matrix, with signs fixed so that the diagonal of
    ``R`` is positive (which makes the factorization unique).
    """
    if cols > rows:
        raise ValueError("cannot have more orthonormal columns than rows")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    gaussian = torch.randn(rows, cols, generator=generator, dtype=torch.float64)
    q, r = torch.linalg.qr(gaussian, mode="reduced")
    return q * torch.sign(torch.diagonal(r))


class AdapterParameterization:
    """Shared behaviour of the adapter search spaces (implements ``SearchSpace``).

    Holds the immutable anchor, writes ``theta(z)`` into the model, keeps track
    of the committed coordinates, and measures the change from the anchor.
    Subclasses define ``dim`` and ``tensors``.
    """

    dim: int

    def __init__(self, model) -> None:
        self.params = adapter_parameters(model)
        self.reference = {name: p.detach().clone() for name, p in self.params.items()}  # the SFT anchor; never written
        self._committed: torch.Tensor | None = None  # committed coordinates; None is the anchor, z = 0
        self._committed_tensors: dict[str, torch.Tensor] | None = None  # the adapter at the committed coordinates
        self._in_candidate = False

    def tensors(self, z) -> dict[str, torch.Tensor]:
        """The adapter tensors that differ from the reference at ``z`` (float32, on the CPU or the reference's device)."""
        raise NotImplementedError

    def _vector(self, z) -> torch.Tensor:
        z = torch.as_tensor(z, dtype=torch.float64).detach().cpu().flatten()
        if z.numel() != self.dim:
            raise ValueError(f"z must have {self.dim} entries, got {z.numel()}")
        if not torch.isfinite(z).all():
            raise ValueError("z must be finite")
        return z

    @torch.no_grad()
    def _write(self, z: torch.Tensor) -> None:
        """Put ``theta(z)`` in the model. ``z = 0`` copies the anchor itself instead of recomputing it."""
        values = self.tensors(z) if bool(z.any()) else {}
        for name, p in self.params.items():
            p.copy_(values[name].to(device=p.device, dtype=p.dtype) if name in values else self.reference[name])

    @torch.no_grad()
    def _write_committed(self) -> None:
        source = self.reference if self._committed_tensors is None else self._committed_tensors
        for name, p in self.params.items():
            p.copy_(source[name])

    # ---------------------------------------------------------------- the SearchSpace interface

    @property
    def dimension(self) -> int:
        return self.dim

    def initial_coordinates(self) -> torch.Tensor:
        """The coordinates of the SFT anchor: zeros (float64)."""
        return torch.zeros(self.dim, dtype=torch.float64)

    def set_coordinates(self, z) -> None:
        """Commit ``z``: overwrite the adapter with ``theta(z)``, computed from the anchor (not cumulative).

        Tensors that ``z`` does not move are set to the anchor's. ``z`` is
        validated before anything is written.
        """
        if self._in_candidate:
            raise RuntimeError("cannot commit coordinates while a temporary candidate is in the model")
        z = self._vector(z)
        self._write(z)
        if bool(z.any()):
            self._committed = z.clone()
            self._committed_tensors = {name: p.detach().clone() for name, p in self.params.items()}
        else:
            self._committed, self._committed_tensors = None, None

    def get_coordinates(self) -> torch.Tensor:
        """The committed coordinates (a copy; zeros while the anchor is committed)."""
        return self.initial_coordinates() if self._committed is None else self._committed.clone()

    def restore_anchor(self) -> None:
        """Commit the SFT anchor: every adapter tensor is copied back from the reference."""
        self.set_coordinates(self.initial_coordinates())

    @contextlib.contextmanager
    def candidate(self, z):
        """``theta(z)`` in the model for the duration of the block, then the committed state again.

        The committed state is copied back bit for bit when the block ends,
        also when it raises. ``z`` is validated before anything is written.
        Candidates cannot be nested, and nothing can be committed inside one.
        """
        if self._in_candidate:
            raise RuntimeError("a temporary candidate is already in the model; candidates cannot be nested")
        z = self._vector(z)
        self._in_candidate = True
        try:
            self._write(z)
            yield self
        finally:
            self._write_committed()
            self._in_candidate = False

    def relative_weight_change(self) -> dict[str, float]:
        """How far the adapter currently is from the anchor, without forming any ``B @ A`` (see ``perturb.relative_weight_change``)."""
        return relative_weight_change(self.params, self.reference)

    # ---------------------------------------------------------------- checks and the names the M4B scripts use

    def is_restored(self) -> bool:
        """Whether every adapter tensor equals the anchor bit for bit."""
        return all(torch.equal(p.detach(), self.reference[name]) for name, p in self.params.items())

    def is_at_committed(self) -> bool:
        """Whether every adapter tensor equals the committed state bit for bit (true outside a ``candidate`` block)."""
        source = self.reference if self._committed_tensors is None else self._committed_tensors
        return all(torch.equal(p.detach(), source[name]) for name, p in self.params.items())

    def set(self, z) -> None:
        """``set_coordinates`` under its earlier name."""
        self.set_coordinates(z)

    def restore(self) -> None:
        """``restore_anchor`` under its earlier name."""
        self.restore_anchor()

    def relative_change(self, by_layer: bool = False) -> dict[str, Any]:
        """How far the adapter currently is from the anchor, with per-layer detail on request (see ``perturb.relative_change``)."""
        return relative_change(self.params, self.reference, by_layer=by_layer)

    def describe(self) -> dict[str, Any]:
        raise NotImplementedError


class FullAdapter(AdapterParameterization):
    """``theta(z) = theta_SFT + D z``: one coordinate per adapter entry, in the model's parameter order."""

    def __init__(self, model, mode: str = "per_tensor") -> None:
        super().__init__(model)
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.unit = unit_scales(self.reference, mode)  # D: from the SFT anchor, once
        self.sizes = {name: p.numel() for name, p in self.params.items()}
        self.dim = sum(self.sizes.values())

    def tensors(self, z) -> dict[str, torch.Tensor]:
        z = self._vector(z)
        out, start = {}, 0
        for name, size in self.sizes.items():
            ref = self.reference[name]
            step = z[start : start + size].reshape(ref.shape)
            out[name] = ref + (self.unit[name] * step).to(device=ref.device, dtype=ref.dtype)
            start += size
        return out

    def describe(self) -> dict[str, Any]:
        return {"name": "full_adapter", "dim": self.dim, "mode": self.mode, "tensors": len(self.sizes),
                "map": "theta_SFT + D z, one coordinate per adapter entry in the model's parameter order",
                "D": "root-mean-square entry of each SFT tensor" if self.mode == "per_tensor" else "root-mean-square entry of the whole SFT adapter"}


class RandomProjection(AdapterParameterization):
    """``theta(z) = theta_SFT + D P z`` with a fixed random ``P = sqrt(p / d) Q`` (``p`` adapter entries, ``d`` = ``dim``)."""

    def __init__(self, model, dim: int = 64, seed: int = 0) -> None:
        super().__init__(model)
        self.dim, self.seed = dim, seed
        self.sizes = {name: p.numel() for name, p in self.params.items()}
        self.total = sum(self.sizes.values())
        self.unit = unit_scales(self.reference, "per_tensor")
        self.q = orthonormal_columns(self.total, dim, seed)
        self.factor = math.sqrt(self.total / dim)

    def direction(self, z) -> dict[str, torch.Tensor]:
        """``P z`` split into the adapter's tensors (float64, CPU): the change in units of ``D``."""
        flat = self.factor * (self.q @ self._vector(z))
        out, start = {}, 0
        for name, size in self.sizes.items():
            out[name] = flat[start : start + size].reshape(self.reference[name].shape)
            start += size
        return out

    def tensors(self, z) -> dict[str, torch.Tensor]:
        out = {}
        for name, step in self.direction(z).items():
            ref = self.reference[name]
            out[name] = ref + (self.unit[name] * step).to(device=ref.device, dtype=ref.dtype)
        return out

    def describe(self) -> dict[str, Any]:
        return {
            "name": "random_projection", "dim": self.dim, "seed": self.seed, "entries": self.total,
            "map": "theta_SFT + D P z, P = sqrt(p / d) Q with p adapter entries and d = dim, Q with orthonormal columns (QR of a seeded Gaussian matrix, positive diagonal of R)",
            "D": "root-mean-square entry of each SFT tensor", "factor": self.factor,
            "q_sha256": hashlib.sha256(self.q.numpy().tobytes()).hexdigest(),
        }


class RankScaling(AdapterParameterization):
    """``B(z) = B_SFT * (1 + z)``, one coefficient per LoRA rank component; ``lora_A`` frozen."""

    def __init__(self, model) -> None:
        super().__init__(model)
        self.b_names = [name for name in self.params if "lora_B" in name]
        if not self.b_names or len(self.b_names) * 2 != len(self.params):
            raise ValueError("expected one lora_B for every lora_A")
        self.ranks = [self.reference[name].shape[1] for name in self.b_names]
        self.dim = sum(self.ranks)

    def tensors(self, z) -> dict[str, torch.Tensor]:
        z = self._vector(z)
        out, start = {}, 0
        for name, rank in zip(self.b_names, self.ranks):
            ref = self.reference[name]
            gain = (1.0 + z[start : start + rank]).to(device=ref.device, dtype=ref.dtype)
            out[name] = ref * gain[None, :]
            start += rank
        return out

    def set_strength(self, c: float) -> None:
        """Multiply every ``lora_B`` by ``c`` (``c = 1`` is the SFT adapter, ``c = 0`` the base model)."""
        self.set(torch.full((self.dim,), float(c), dtype=torch.float64) - 1.0)

    def describe(self) -> dict[str, Any]:
        return {"name": "rank_scaling", "dim": self.dim, "layers": len(self.b_names), "ranks": self.ranks,
                "map": "lora_B = lora_B_SFT * (1 + z), one coefficient per rank component (column of lora_B); lora_A frozen"}
