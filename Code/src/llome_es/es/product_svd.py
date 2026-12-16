"""ProductSVD: search spaces along the singular directions of the SFT adapter's effective update ``B A``.

For every LoRA layer the immutable SFT adapter gives ``M0 = B0 A0 = U diag(s) V'``
(compact SVD, rank ``r``). Both modes move the effective update along the
singular directions and nothing else:

    M(z) = M0 + U diag(w * z) V'

``additive``
    ``w_i = c`` for every coordinate, ``c = sqrt(sum s_i^2 / d)`` over all
    layers (``d`` coordinates in all). ``z ~ N(0, sigma^2 I)`` changes the pooled
    update by a relative root-mean-square ``sigma``, spread evenly over the
    singular directions.
``multiplicative``
    ``w_i = s_i``: the singular value ``s_i`` becomes ``s_i (1 + z_i)``. The same
    ``z`` changes the pooled update by ``sigma`` as well, but in proportion to
    each direction's energy.

Coefficients are signed: ``s_i + w_i z_i`` may be negative, which is a valid
adapter (the sign can be moved into the singular vector).

The LoRA factors are kept: ``A = A0`` and

    B(z) = B0 + (U * (w * z)) T,        T = V' pinv(A0),

so that ``B(z) A0 = M0 + U diag(w * z) V'`` exactly (``V`` lies in the row space
of ``A0``). With the reduced QR factors ``B0 = QB RB`` and ``A0' = QA RA`` only
the ``r`` by ``r`` core ``RB RA'`` needs an SVD, ``Uc diag(s) Vhc``; then
``U = QB Uc``, ``V = QA Vhc'`` and ``T = solve(RA, Vhc')'``. Everything is
computed once, in float64 on the CPU, from the anchor; a candidate is always
computed from the anchor and written as float32.

What is persisted (``SpectralBasis``): the singular values and, per layer, two
``r`` by ``r`` coefficient matrices that express the basis in the immutable
factors, ``U = B0 left`` and ``V = A0' right`` (``left = inv(RB) Uc``,
``right = inv(RA) Vhc'``, so ``T = right'``), with the layer order, the LoRA
multipliers, the normalization constants, the conditioning of the solves and
the hashes of the anchor. A loaded basis is verified against the anchor
(digest, orthonormality, reconstruction) before it is used, so a resumed run
searches exactly the coordinates it was started with. Both modes use the same
basis. Nothing is truncated, clipped, reordered or recomputed as the mean moves.

The LoRA multiplier (``alpha / r``; 2 for both project checkpoints) scales a
layer's effective weight change. Sizes are defined on the effective weights:
with multipliers ``m_l`` the pooled singular values are ``m_l s`` and the
additive weight of layer ``l`` is ``c / m_l``. With equal multipliers they
cancel and the formulas above hold as written.

Nothing here computes a gradient or draws a random number.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .parameterization import AdapterParameterization

VERSION = 1
MODES = ("additive", "multiplicative")
#: Largest accepted error of a stored basis against the anchor (orthonormality and relative reconstruction, float64).
BASIS_TOLERANCE = 1e-9


# ---------------------------------------------------------------- the adapter's layers


def layer_key(name: str) -> str:
    """The module a LoRA tensor belongs to, the same for a PEFT model's parameter and for a key of its saved file."""
    for marker in (".lora_A", ".lora_B"):
        if marker in name:
            name = name.split(marker)[0]
    return name.replace("base_model.model.", "")


def lora_pairs(names: Sequence[str]) -> list[tuple[str, str]]:
    """``(lora_A name, lora_B name)`` of every layer, in the order of the ``lora_B`` tensors (the order rank scaling uses)."""
    names = list(names)
    b_names = [n for n in names if "lora_B" in n]
    if not b_names or 2 * len(b_names) != len(names):
        raise ValueError("expected one lora_B for every lora_A")
    pairs = []
    for b in b_names:
        a = b.replace("lora_B", "lora_A")
        if a not in names:
            raise ValueError(f"{b} has no lora_A")
        pairs.append((a, b))
    return pairs


def lora_multipliers(model, pairs: Sequence[tuple[str, str]]) -> list[float]:
    """The multiplier ``alpha / r`` PEFT applies to each layer's ``B A`` (its ``scaling``); 1 for a module without one (a test model)."""
    out = []
    for _, b in pairs:
        path, _, rest = b.partition(".lora_B")
        adapter = rest.strip(".").split(".")[0] if rest.strip(".") else "default"
        try:
            scaling = getattr(model.get_submodule(path), "scaling", None)
        except AttributeError:
            scaling = None
        value = scaling.get(adapter) if isinstance(scaling, Mapping) else scaling
        out.append(float(value) if value is not None else 1.0)
    if any(not (math.isfinite(m) and m > 0) for m in out):
        raise ValueError(f"LoRA multipliers must be positive and finite, got {out}")
    return out


def anchor_digest(reference: Mapping[str, torch.Tensor], pairs: Sequence[tuple[str, str]]) -> str:
    """SHA-256 over the adapter's tensors (float32 bytes, ``lora_A`` then ``lora_B`` of every layer in order) and their layers' names."""
    digest = hashlib.sha256()
    for a, b in pairs:
        digest.update(layer_key(b).encode())
        for name in (a, b):
            digest.update(reference[name].detach().to(dtype=torch.float32, device="cpu").contiguous().numpy().tobytes())
    return digest.hexdigest()


# ---------------------------------------------------------------- the decomposition


def compact_svd(a: np.ndarray, b: np.ndarray) -> dict[str, np.ndarray]:
    """The compact SVD of ``b @ a`` without forming it (float64), and the factors the map through ``lora_B`` needs.

    ``a`` is ``lora_A`` (``r`` by ``n_in``) and ``b`` is ``lora_B`` (``n_out`` by
    ``r``). Returns ``u`` (``n_out`` by ``r``), ``s`` (descending), ``v``
    (``n_in`` by ``r``), ``left`` and ``right`` (``r`` by ``r``; ``u = b @ left``,
    ``v = a.T @ right``, ``t = right.T = v.T @ pinv(a)``) and the triangular
    factors ``rb`` and ``ra``. The decomposition is that of Experiment SVD-1
    (``scripts/svd1_rank_geometry.py``). The joint sign of a pair ``(u_i, v_i)``
    is fixed so that the largest entry of ``right[:, i]`` is positive; the
    product ``u_i v_i'`` does not depend on it.
    """
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or b.shape[1] != a.shape[0]:
        raise ValueError("lora_A is r by n_in and lora_B is n_out by r")
    q_b, r_b = np.linalg.qr(b)
    q_a, r_a = np.linalg.qr(a.T)
    u_core, s, vt_core = np.linalg.svd(r_b @ r_a.T)
    left, right = np.linalg.solve(r_b, u_core), np.linalg.solve(r_a, vt_core.T)
    sign = np.sign(right[np.abs(right).argmax(axis=0), np.arange(right.shape[1])])
    sign[sign == 0] = 1.0
    u_core, vt_core, left, right = u_core * sign, vt_core * sign[:, None], left * sign, right * sign
    return {"u": q_b @ u_core, "s": s, "v": q_a @ vt_core.T, "left": left, "right": right, "rb": r_b, "ra": r_a}


def numerical_rank(s: np.ndarray, n_out: int, n_in: int) -> int:
    """Singular values above ``max(n_out, n_in) * eps * s_1`` (the tolerance of Experiment SVD-1 and of ``numpy.linalg.matrix_rank``)."""
    return int(np.sum(s > max(n_out, n_in) * np.finfo(np.float64).eps * s[0])) if s.size and s[0] > 0 else 0


@dataclass(frozen=True)
class LayerBasis:
    """One layer of a ``SpectralBasis``. ``U = B0 @ left``, ``V = A0.T @ right``, ``T = right.T``; ``singular_values`` descending."""

    layer: str
    shape: tuple[int, int, int]  # (n_out, r, n_in)
    multiplier: float
    singular_values: np.ndarray
    left: np.ndarray
    right: np.ndarray
    conditioning: Mapping[str, float]

    @property
    def rank(self) -> int:
        return int(self.shape[1])


class SpectralBasis:
    """The singular bases of every layer of one anchor, in the coordinate order of the search spaces. See the module docstring."""

    def __init__(self, layers: Sequence[LayerBasis], anchor_sha256: str, source_sha256: "str | None" = None) -> None:
        if not layers:
            raise ValueError("a basis has at least one layer")
        self.layers = list(layers)
        self.anchor_sha256 = anchor_sha256
        self.source_sha256 = source_sha256
        self.dimension = sum(layer.rank for layer in self.layers)

    # ---- construction

    @classmethod
    def from_anchor(cls, reference: Mapping[str, torch.Tensor], pairs: Sequence[tuple[str, str]], multipliers: Sequence[float],
                    source_sha256: "str | None" = None) -> "SpectralBasis":
        """Decompose every layer of the anchor. Raises ``ValueError`` for a layer that is not numerically full rank: nothing is truncated."""
        if len(multipliers) != len(pairs):
            raise ValueError("one multiplier per layer")
        layers = []
        for (a_name, b_name), multiplier in zip(pairs, multipliers):
            a = reference[a_name].detach().double().cpu().numpy()
            b = reference[b_name].detach().double().cpu().numpy()
            f = compact_svd(a, b)
            n_out, r, n_in = b.shape[0], b.shape[1], a.shape[1]
            if numerical_rank(f["s"], n_out, n_in) != r:
                raise ValueError(f"{layer_key(b_name)}: the update B A is not numerically full rank ({numerical_rank(f['s'], n_out, n_in)} of {r}); no truncation is implemented")
            sa, sb = np.linalg.svd(a, compute_uv=False), np.linalg.svd(b, compute_uv=False)
            product, gaps = b @ a, np.abs(np.diff(f["s"])) / f["s"][0]
            conditioning = {
                "lora_a_condition_number": float(sa[0] / sa[-1]), "lora_b_condition_number": float(sb[0] / sb[-1]),
                "lora_a_smallest_singular_value": float(sa[-1]), "lora_a_largest_singular_value": float(sa[0]),
                # ||U diag(x) T||_F <= ||x|| / s_min(A0): how much a unit of effective weight change can cost in lora_B
                "solve_amplification": float(1.0 / sa[-1]), "spectral_norm_of_t": float(np.linalg.norm(f["right"], 2)),
                "reconstruction_relative_error": float(np.linalg.norm(product - (f["u"] * f["s"]) @ f["v"].T) / np.linalg.norm(product)),
                "u_orthonormality_error": float(np.abs(f["u"].T @ f["u"] - np.eye(r)).max()), "v_orthonormality_error": float(np.abs(f["v"].T @ f["v"] - np.eye(r)).max()),
                "u_from_left_error": float(np.abs(b @ f["left"] - f["u"]).max()), "v_from_right_error": float(np.abs(a.T @ f["right"] - f["v"]).max()),
                "smallest_relative_gap_of_singular_values": float(gaps.min()) if gaps.size else float("inf"),
            }
            layers.append(LayerBasis(layer_key(b_name), (n_out, r, n_in), float(multiplier), f["s"], f["left"], f["right"], conditioning))
        return cls(layers, anchor_digest(reference, pairs), source_sha256)

    # ---- sizes and weights

    @property
    def ranks(self) -> list[int]:
        return [layer.rank for layer in self.layers]

    def slices(self) -> list[slice]:
        out, start = [], 0
        for rank in self.ranks:
            out.append(slice(start, start + rank))
            start += rank
        return out

    def singular_values(self) -> np.ndarray:
        """All singular values in coordinate order (layer by layer, descending within a layer)."""
        return np.concatenate([layer.singular_values for layer in self.layers])

    def multipliers(self) -> np.ndarray:
        """Every coordinate's LoRA multiplier."""
        return np.concatenate([np.full(layer.rank, layer.multiplier) for layer in self.layers])

    def constants(self) -> dict[str, float]:
        """The normalization constants: pooled squared singular values (plain and of the effective weights) and the additive weight."""
        s, m = self.singular_values(), self.multipliers()
        effective = float(np.sum((m * s) ** 2))
        return {"dimension": self.dimension, "sum_squared_singular_values": float(np.sum(s**2)), "sum_squared_effective_singular_values": effective,
                "additive_effective_weight": math.sqrt(effective / self.dimension)}

    def weights(self, mode: str) -> np.ndarray:
        """``w``: what one unit of each coordinate adds to its singular value (in units of ``B A``)."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if mode == "multiplicative":
            return self.singular_values().copy()
        return self.constants()["additive_effective_weight"] / self.multipliers()

    def effective_change(self, mode: str, dz) -> dict[str, Any]:
        """The relative change of the effective update a coordinate displacement ``dz`` makes, pooled and per layer (analytic, float64).

        Pooled: ``||m w dz|| / ||m s||``, which is ``rms(dz)`` in additive mode
        and ``||s dz|| / ||s||`` in multiplicative mode when the multipliers are
        equal. Per layer: ``||w dz||_layer / ||s||_layer``.
        """
        dz = np.asarray(dz, dtype=np.float64).reshape(-1)
        if dz.size != self.dimension:
            raise ValueError(f"dz must have {self.dimension} entries")
        step, s, m = self.weights(mode) * dz, self.singular_values(), self.multipliers()
        by_layer = [float(np.linalg.norm(step[sl]) / np.linalg.norm(s[sl])) for sl in self.slices()]
        return {"global": float(np.linalg.norm(m * step) / np.linalg.norm(m * s)), "by_layer": by_layer}

    # ---- verification against an anchor

    def factors(self, reference: Mapping[str, torch.Tensor], pairs: Sequence[tuple[str, str]]) -> list[dict[str, np.ndarray]]:
        """``u``, ``v`` and ``t`` of every layer, rebuilt from the anchor's factors (float64)."""
        out = []
        for (a_name, b_name), layer in zip(pairs, self.layers):
            a = reference[a_name].detach().double().cpu().numpy()
            b = reference[b_name].detach().double().cpu().numpy()
            out.append({"u": b @ layer.left, "v": a.T @ layer.right, "t": layer.right.T, "s": layer.singular_values, "a": a, "b": b})
        return out

    def verify(self, reference: Mapping[str, torch.Tensor], pairs: Sequence[tuple[str, str]], multipliers: Sequence[float]) -> dict[str, float]:
        """Raise ``ValueError`` unless this basis is that of ``reference``: same layers, shapes, multipliers and tensors, orthonormal, reconstructing ``B A``."""
        if [layer.layer for layer in self.layers] != [layer_key(b) for _, b in pairs]:
            raise ValueError("the basis was made for other layers, or for another order of them")
        for (a_name, b_name), layer, multiplier in zip(pairs, self.layers, multipliers):
            shape = (reference[b_name].shape[0], reference[b_name].shape[1], reference[a_name].shape[1])
            if tuple(shape) != tuple(layer.shape):
                raise ValueError(f"{layer.layer}: the basis is for tensors of shape {layer.shape}, the adapter has {shape}")
            if float(multiplier) != layer.multiplier:
                raise ValueError(f"{layer.layer}: the basis was normalized for the LoRA multiplier {layer.multiplier}, the adapter has {multiplier}")
        if anchor_digest(reference, pairs) != self.anchor_sha256:
            raise ValueError("the basis was computed from another adapter than this anchor")
        worst = {"orthonormality": 0.0, "reconstruction": 0.0}
        for f in self.factors(reference, pairs):
            r = f["s"].size
            worst["orthonormality"] = max(worst["orthonormality"], float(np.abs(f["u"].T @ f["u"] - np.eye(r)).max()), float(np.abs(f["v"].T @ f["v"] - np.eye(r)).max()))
            product = f["b"] @ f["a"]
            worst["reconstruction"] = max(worst["reconstruction"], float(np.linalg.norm(product - (f["u"] * f["s"]) @ f["v"].T) / np.linalg.norm(product)))
        if max(worst.values()) > BASIS_TOLERANCE:
            raise ValueError(f"the stored basis does not decompose this anchor: {worst}")
        return worst

    # ---- persistence

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "llome_es.product_svd.SpectralBasis", "version": VERSION,
            "definition": "per layer: B0 A0 = U diag(s) V', U = B0 @ left, V = A0' @ right, T = right' = V' pinv(A0); lora_B(z) = B0 + (U * (w z)) @ T, lora_A = A0",
            "coordinate_order": "layer by layer in the order of the model's lora_B tensors; within a layer by descending singular value",
            "anchor_sha256": self.anchor_sha256, "source_sha256": self.source_sha256, "constants": self.constants(),
            "layers": [{"layer": layer.layer, "shape": list(layer.shape), "multiplier": layer.multiplier, "singular_values": layer.singular_values.tolist(),
                        "left": layer.left.tolist(), "right": layer.right.tolist(), "conditioning": dict(layer.conditioning)} for layer in self.layers],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SpectralBasis":
        if data.get("format") != "llome_es.product_svd.SpectralBasis" or data.get("version") != VERSION:
            raise ValueError("not a spectral basis of this version")
        layers = []
        for entry in data["layers"]:
            s, left, right = (np.asarray(entry[k], dtype=np.float64) for k in ("singular_values", "left", "right"))
            r = int(entry["shape"][1])
            if s.shape != (r,) or left.shape != (r, r) or right.shape != (r, r) or not all(np.isfinite(x).all() for x in (s, left, right)):
                raise ValueError(f"{entry['layer']}: malformed basis")
            layers.append(LayerBasis(entry["layer"], tuple(int(v) for v in entry["shape"]), float(entry["multiplier"]), s, left, right, dict(entry["conditioning"])))
        basis = cls(layers, data["anchor_sha256"], data.get("source_sha256"))
        if basis.constants() != data["constants"]:
            raise ValueError("the stored normalization constants are not those of the stored singular values")
        return basis

    def text(self) -> str:
        """The basis as it is written to a file: floats in their shortest exact form, so that loading gives the same numbers bit for bit."""
        return json.dumps(self.to_dict(), indent=1, allow_nan=False) + "\n"

    def sha256(self) -> str:
        return hashlib.sha256(self.text().encode("utf-8")).hexdigest()

    def save(self, path) -> str:
        """Write the basis (atomically, ``\\n`` line ends) and return the SHA-256 of the file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(self.text(), encoding="utf-8", newline="\n")
        os.replace(tmp, path)
        return self.sha256()

    @classmethod
    def load(cls, path) -> "SpectralBasis":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# ---------------------------------------------------------------- the search space


class ProductSVD(AdapterParameterization):
    """``B(z) A0 = B0 A0 + U diag(w * z) V'`` through ``lora_B`` alone; ``mode`` sets ``w``. See the module docstring.

    ``basis`` is a stored ``SpectralBasis`` of this anchor (verified), or
    ``None`` to compute it. ``multipliers`` overrides the layers' LoRA
    multipliers read from the model. ``z = 0`` is the anchor itself, copied,
    not reconstructed.
    """

    def __init__(self, model, mode: str = "additive", basis: "SpectralBasis | None" = None, *, multipliers: "Sequence[float] | None" = None,
                 source_sha256: "str | None" = None) -> None:
        super().__init__(model)
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.pairs = lora_pairs(list(self.params))
        self.b_names = [b for _, b in self.pairs]
        self.lora_multipliers = [float(m) for m in multipliers] if multipliers is not None else lora_multipliers(model, self.pairs)
        if basis is None:
            basis = SpectralBasis.from_anchor(self.reference, self.pairs, self.lora_multipliers, source_sha256)
        else:
            basis.verify(self.reference, self.pairs, self.lora_multipliers)
        self.basis = basis
        self.ranks = basis.ranks
        self.dim = basis.dimension
        self.weights = torch.from_numpy(basis.weights(mode))  # float64, one per coordinate
        self._b0 = {b: self.reference[b].detach().double().cpu() for b in self.b_names}  # float64 working copies of the anchor's lora_B
        self._u = {b: self._b0[b] @ torch.from_numpy(layer.left) for b, layer in zip(self.b_names, basis.layers)}
        self._t = {b: torch.from_numpy(layer.right.T.copy()) for b, layer in zip(self.b_names, basis.layers)}

    def tensors(self, z) -> dict[str, torch.Tensor]:
        """``lora_B`` of every layer at ``z`` (float32, CPU): ``B0 + (U * (w z)) T``, computed in float64 from the anchor and rounded once."""
        step = self.weights * self._vector(z)
        out, start = {}, 0
        for name, rank in zip(self.b_names, self.ranks):
            ref = self.reference[name]
            out[name] = (self._b0[name] + (self._u[name] * step[start : start + rank][None, :]) @ self._t[name]).to(dtype=ref.dtype)
            start += rank
        return out

    def spectral_values(self, z) -> torch.Tensor:
        """The signed coefficients ``s + w z`` of the singular directions at ``z`` (float64)."""
        return torch.from_numpy(self.basis.singular_values()) + self.weights * self._vector(z)

    def effective_change(self, dz) -> dict[str, Any]:
        """The analytic relative change of the effective update for a displacement ``dz`` (``SpectralBasis.effective_change``)."""
        return self.basis.effective_change(self.mode, self._vector(dz).numpy())

    def describe(self) -> dict[str, Any]:
        return {"name": f"product_svd_{self.mode}", "mode": self.mode, "dim": self.dim, "layers": len(self.b_names), "ranks": self.ranks,
                "map": "lora_B = lora_B_SFT + (U * (w z)) T, so that B A = B_SFT A_SFT + U diag(w z) V' with U, s, V the compact SVD of B_SFT A_SFT per layer; lora_A frozen",
                "weights": "w = sqrt(sum s^2 / d) for every coordinate (pooled over layers, on the effective weights)" if self.mode == "additive" else "w_i = s_i",
                "lora_multipliers": self.lora_multipliers, "constants": self.basis.constants(), "basis_sha256": self.basis.sha256(),
                "anchor_sha256": self.basis.anchor_sha256, "source_sha256": self.basis.source_sha256}


# ---------------------------------------------------------------- the same sizes for rank scaling (diagnostics)


class RankGeometry:
    """Frobenius geometry of the rank-scaling directions ``b_i a_i'`` of an anchor, for matching sizes between parameterizations.

    ``G = (B'B) * (A A')`` per layer (Experiment SVD-1): a rank-scaling
    displacement ``dz`` changes the layer's update by ``sqrt(dz' G dz)``. With a
    basis, ``cross = (B'U) * (A V)`` gives the coefficients of that change on
    the singular directions, ``dz' cross``. Read-only: it changes no model.
    """

    def __init__(self, reference: Mapping[str, torch.Tensor], pairs: Sequence[tuple[str, str]], multipliers: Sequence[float], basis: "SpectralBasis | None" = None) -> None:
        self.multipliers = [float(m) for m in multipliers]
        self.gram, self.cross, self.ranks = [], [], []
        factors = basis.factors(reference, pairs) if basis is not None else [None] * len(pairs)
        for (a_name, b_name), f in zip(pairs, factors):
            a = reference[a_name].detach().double().cpu().numpy()
            b = reference[b_name].detach().double().cpu().numpy()
            self.gram.append((b.T @ b) * (a @ a.T))
            self.cross.append((b.T @ f["u"]) * (a @ f["v"]) if f is not None else None)
            self.ranks.append(b.shape[1])
        self.dimension = sum(self.ranks)
        self.update_norms_squared = [float(g.sum()) for g in self.gram]  # ||B A||_F^2 of every layer
        self.traces = [float(np.trace(g)) for g in self.gram]

    def slices(self) -> list[slice]:
        out, start = [], 0
        for rank in self.ranks:
            out.append(slice(start, start + rank))
            start += rank
        return out

    def sigma_for(self, q: float) -> float:
        """The ``sigma`` at which ``z ~ N(0, sigma^2 I)`` changes the pooled effective update by a relative root-mean-square ``q``."""
        m2 = [m * m for m in self.multipliers]
        return float(q) * math.sqrt(sum(w * n for w, n in zip(m2, self.update_norms_squared)) / sum(w * t for w, t in zip(m2, self.traces)))

    def effective_change(self, dz) -> dict[str, Any]:
        """The analytic relative change of the effective update for a rank-scaling displacement ``dz``, pooled and per layer."""
        dz = np.asarray(dz, dtype=np.float64).reshape(-1)
        if dz.size != self.dimension:
            raise ValueError(f"dz must have {self.dimension} entries")
        squares = [float(dz[sl] @ g @ dz[sl]) for sl, g in zip(self.slices(), self.gram)]
        m2 = [m * m for m in self.multipliers]
        pooled = math.sqrt(sum(w * x for w, x in zip(m2, squares)) / sum(w * n for w, n in zip(m2, self.update_norms_squared)))
        return {"global": pooled, "by_layer": [math.sqrt(max(x, 0.0) / n) for x, n in zip(squares, self.update_norms_squared)]}

    def spectral_coefficients(self, dz) -> list[np.ndarray]:
        """Per layer, the coefficients of the rank-scaling change on the singular directions ``u_j v_j'`` (needs a basis)."""
        dz = np.asarray(dz, dtype=np.float64).reshape(-1)
        if any(c is None for c in self.cross):
            raise ValueError("no spectral basis was given")
        return [dz[sl] @ c for sl, c in zip(self.slices(), self.cross)]

    def span_energy(self, dz) -> dict[str, Any]:
        """How much of a rank-scaling change lies in the span of the singular directions: squared norms inside and in all, pooled and per layer."""
        dz = np.asarray(dz, dtype=np.float64).reshape(-1)
        inside = [float(np.sum(c**2)) for c in self.spectral_coefficients(dz)]
        total = [float(dz[sl] @ g @ dz[sl]) for sl, g in zip(self.slices(), self.gram)]
        m2 = [m * m for m in self.multipliers]
        return {"inside": inside, "total": total,
                "fraction_inside": sum(w * x for w, x in zip(m2, inside)) / sum(w * x for w, x in zip(m2, total)),
                "fraction_inside_by_layer": [x / t if t else float("nan") for x, t in zip(inside, total)]}


@torch.no_grad()
def realized_change(params: Mapping[str, torch.Tensor], reference: Mapping[str, torch.Tensor], pairs: Sequence[tuple[str, str]],
                    multipliers: Sequence[float], *, explicit: bool = False) -> dict[str, Any]:
    """The relative change of the effective update the tensors in the model make (float64): pooled and per layer.

    The measured counterpart of ``effective_change``: it sees the float32
    tensors as they were written, whatever parameterization wrote them. By
    default no ``B A`` is formed: with ``dA = A - A0`` and ``dB = B - B0`` the
    squared change of a layer is ``tr(dB'dB A A') + 2 tr(dB'B0 dA A') +
    tr(B0'B0 dA dA')`` (as ``perturb.relative_weight_change``; the differences
    of float32 numbers are exact in float64, so nothing large is subtracted).
    ``explicit`` forms the products instead, for checking.
    """
    diff, base, layers = 0.0, 0.0, []
    for (a_name, b_name), m in zip(pairs, multipliers):
        a, a0 = params[a_name].detach().double(), reference[a_name].detach().double()
        b, b0 = params[b_name].detach().double(), reference[b_name].detach().double()
        if explicit:
            ref = b0 @ a0
            d, n = float((b @ a - ref).pow(2).sum()), float(ref.pow(2).sum())
        else:
            da, db = a - a0, b - b0
            d = float(((db.T @ db) * (a @ a.T)).sum() + 2 * ((db.T @ b0) * (a @ da.T)).sum() + ((b0.T @ b0) * (da @ da.T)).sum())
            n = float(((b0.T @ b0) * (a0 @ a0.T)).sum())
        d = max(d, 0.0)
        diff += m * m * d
        base += m * m * n
        layers.append(math.sqrt(d / n))
    return {"global": math.sqrt(diff / base), "by_layer": layers}
