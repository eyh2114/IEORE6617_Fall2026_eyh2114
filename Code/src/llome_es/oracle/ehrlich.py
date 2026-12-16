"""Ehrlich closed-form test function (Stanton et al., 2024), as used by LLOME.

An Ehrlich instance over sequences x in {0..v-1}^L consists of

* a sparse ergodic transition matrix P over the v states; a sequence is
  *feasible* iff every consecutive pair (x[t-1], x[t]) has P > 0,
* c motifs of length k, each with a spacing vector (gaps between elements).

For a feasible x the value is ``prod_i q(h_i(x))`` in [0, 1], where h_i is the
largest fraction of motif i's elements found at its spacing anywhere in x and q
quantizes that fraction. Infeasible x score ``-inf``. Higher is better and the
optimum is 1.

This is an independent implementation. Instance generation mirrors the draw
order of ``holo.test_functions.closed_form.Ehrlich`` in ``pytorch-holo==0.0.1``
(the version LLOME pins) so that the same ``random_seed`` yields the same
instance; see ``docs/METHOD_NOTES.md`` and ``tests/test_ehrlich_reference.py``.
Scoring is plain numpy and never touches a random number generator.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# Constants hard-coded in the reference implementation.
_BANDWIDTH_FRACTION = 0.4
_SOFTMAX_TEMP = 0.5


@dataclass(frozen=True)
class EhrlichConfig:
    """Parameters that define an instance.

    The size defaults are Ehr(32,32)-4-4-4, the function the LLOME repo's ``f2``
    configs use. ``random_seed`` picks the instance; for the instance LLOME's
    pipeline actually generates, use :data:`LLOME_F2`.
    """

    num_states: int = 32      # v: alphabet size
    dim: int = 32             # L: sequence length
    num_motifs: int = 4       # c
    motif_length: int = 4     # k
    quantization: int | None = 4  # q; None means motif_length
    random_seed: int = 0


# LLOME's dataset generator does not pass its config seed to Ehrlich. It runs
# ``random.seed(cfg.random_seed)`` and then ``random.randint(0, 2**16)``; with
# the shipped ``random_seed: 0`` that draw is 50494. See docs/METHOD_NOTES.md.
LLOME_F2_SEED = 50494
LLOME_F2 = EhrlichConfig(random_seed=LLOME_F2_SEED)

# The canonical benchmark is the serialized instance, not whatever a library
# regenerates from the seed. Load it with :func:`load_f2`.
F2_INSTANCE_PATH = Path(__file__).resolve().parents[3] / "configs" / "ehrlich" / "f2_seed50494.json"
F2_INSTANCE_ID = "88085dad2b81cf74"


def load_f2(path: str | Path = F2_INSTANCE_PATH) -> "EhrlichOracle":
    """Load the canonical f2 benchmark instance and verify it is the pinned one.

    Needs only numpy: no torch, no pytorch-holo and no instance generation.
    """
    return EhrlichOracle.load(path, expected_instance_id=F2_INSTANCE_ID)


class EhrlichOracle:
    """A fixed Ehrlich instance. Build with :meth:`generate` or :meth:`load`."""

    def __init__(
        self,
        config: EhrlichConfig,
        transition_matrix: np.ndarray,
        motifs: Sequence[Sequence[int]],
        spacings: Sequence[Sequence[int]],
    ) -> None:
        self.config = config
        self.transition_matrix = np.asarray(transition_matrix, dtype=np.float32)
        self.motifs = np.asarray(motifs, dtype=np.int64)
        self.spacings = np.asarray(spacings, dtype=np.int64)
        self._allowed = self.transition_matrix > 0

        v, L, c, k = config.num_states, config.dim, config.num_motifs, config.motif_length
        if self.transition_matrix.shape != (v, v):
            raise ValueError(f"transition_matrix must be {(v, v)}, got {self.transition_matrix.shape}")
        if self.motifs.shape != (c, k):
            raise ValueError(f"motifs must be {(c, k)}, got {self.motifs.shape}")
        if self.spacings.shape != (c, k - 1):
            raise ValueError(f"spacings must be {(c, k - 1)}, got {self.spacings.shape}")
        # Element offsets of each motif relative to its first element.
        self._offsets = np.concatenate([np.zeros((c, 1), dtype=np.int64), self.spacings.cumsum(axis=1)], axis=1)
        if self._offsets.max() >= L:
            raise ValueError("a spaced motif is longer than the sequence")
        q = k if config.quantization is None else config.quantization
        if not 1 <= q <= k:
            raise ValueError(f"quantization must be in [1, {k}], got {q}")
        self._quant_step = math.ceil(k / q)

    # ------------------------------------------------------------------ scoring

    def as_batch(self, X: Any) -> np.ndarray:
        """Validate and return X as an int64 array of shape (n, dim). Raises ValueError if malformed.

        An empty batch (``[]`` or shape ``(0, dim)``) is valid and returns shape ``(0, dim)``.
        """
        arr = np.asarray(X)
        if arr.shape in ((0,), (0, self.config.dim)):
            return np.empty((0, self.config.dim), dtype=np.int64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != self.config.dim:
            raise ValueError(f"expected sequences of length {self.config.dim}, got shape {np.shape(X)}")
        if not (np.issubdtype(arr.dtype, np.integer) or np.all(arr == np.floor(arr))):
            raise ValueError("sequences must contain integer states")
        arr = arr.astype(np.int64)
        if arr.min() < 0 or arr.max() >= self.config.num_states:
            raise ValueError(f"states must be in [0, {self.config.num_states})")
        return arr

    def is_feasible(self, X: Any) -> np.ndarray:
        """Boolean (n,): every consecutive transition is allowed."""
        X = self.as_batch(X)
        return self._allowed[X[:, :-1], X[:, 1:]].all(axis=1)

    def motif_presence(self, X: Any) -> np.ndarray:
        """Float (n, num_motifs): quantized fraction of each motif present, ignoring feasibility."""
        X = self.as_batch(X)
        k, step = self.config.motif_length, self._quant_step
        out = np.empty((X.shape[0], self.config.num_motifs), dtype=np.float64)
        for i, (motif, offsets) in enumerate(zip(self.motifs, self._offsets)):
            starts = np.arange(self.config.dim - offsets.max())
            windows = X[:, starts[:, None] + offsets[None, :]]      # (n, n_starts, k)
            best = (windows == motif).sum(axis=2).max(axis=1)       # most elements matched at any start
            out[:, i] = (best // step) / (k / step)
        return out

    def score(self, X: Any) -> np.ndarray:
        """Float64 (n,): product of motif presences if feasible, else ``-inf``. Higher is better."""
        value = self.motif_presence(X).prod(axis=1)
        return np.where(self.is_feasible(X), value, -np.inf)

    def llome_score(self, X: Any) -> np.ndarray:
        """Score in LLOME's sign convention (``negate=True``): feasible in [-1, 0], infeasible ``+inf``; lower is better."""
        return -self.score(X)

    def optimal_solution(self) -> np.ndarray:
        """A sequence with score 1: motifs laid end to end, gaps filled by repeating the previous state."""
        x = np.zeros(self.config.dim, dtype=np.int64)
        pos = 0
        for motif, offsets in zip(self.motifs, self._offsets):
            # index j of the motif element that covers each relative position
            cover = np.searchsorted(offsets, np.arange(offsets[-1] + 1), side="right") - 1
            x[pos : pos + len(cover)] = motif[cover]
            pos += len(cover)
        x[pos:] = x[pos - 1]
        if self.score(x)[0] != 1.0:
            raise RuntimeError("constructed solution is not optimal")
        return x

    # ----------------------------------------------------------- serialization

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": asdict(self.config),
            "motifs": self.motifs.tolist(),
            "spacings": self.spacings.tolist(),
            # float32 -> Python float is exact, so this round-trips bit for bit.
            "transition_matrix": self.transition_matrix.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EhrlichOracle":
        return cls(EhrlichConfig(**d["config"]), d["transition_matrix"], d["motifs"], d["spacings"])

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps({**self.to_dict(), "instance_id": self.instance_id}), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path, expected_instance_id: str | None = None) -> "EhrlichOracle":
        """Load a saved instance. Uses numpy only; nothing is regenerated.

        Raises ValueError if the file's recorded ``instance_id`` does not match
        its contents, or if the contents are not ``expected_instance_id``.
        """
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        oracle = cls.from_dict(d)
        if "instance_id" in d and d["instance_id"] != oracle.instance_id:
            raise ValueError(f"{path}: instance_id does not match contents")
        if expected_instance_id is not None and oracle.instance_id != expected_instance_id:
            raise ValueError(
                f"{path}: instance is {oracle.instance_id}, expected {expected_instance_id}"
            )
        return oracle

    @property
    def transition_matrix_sha256(self) -> str:
        return hashlib.sha256(self.transition_matrix.astype("<f4").tobytes()).hexdigest()

    @property
    def instance_id(self) -> str:
        """Short content hash of everything that affects scores (and of the generating config)."""
        payload = json.dumps(
            [asdict(self.config), self.motifs.tolist(), self.spacings.tolist(), self.transition_matrix_sha256],
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def differences_from(self, other: "EhrlichOracle", rtol: float = 1e-5) -> list[str]:
        """Ways this instance differs from ``other`` beyond float32 rounding; empty if none.

        Config, motifs, spacings and the set of allowed transitions must be
        identical: together they determine every score. The nonzero transition
        probabilities only need to agree to ``rtol``, because they come out of
        float32 arithmetic whose last bits depend on the torch build and CPU
        (see docs/METHOD_NOTES.md), and scoring only uses whether each is zero.
        This is for comparing a regenerated instance with a saved one. It never
        replaces the exact ``instance_id`` check made when loading a file.
        """
        found = []
        if self.config != other.config:
            found.append(f"config: {self.config} != {other.config}")
        if not np.array_equal(self.motifs, other.motifs):
            found.append("motifs differ")
        if not np.array_equal(self.spacings, other.spacings):
            found.append("spacings differ")
        if self._allowed.shape != other._allowed.shape or not np.array_equal(self._allowed, other._allowed):
            found.append("allowed transitions (feasibility mask) differ")
        else:
            a = self.transition_matrix[self._allowed].astype(np.float64)
            b = other.transition_matrix[self._allowed].astype(np.float64)
            worst = float((np.abs(a - b) / np.abs(b)).max()) if a.size else 0.0
            if not worst <= rtol:
                found.append(f"transition probabilities differ by up to {worst:.3g} relative (tolerance {rtol:g})")
        return found

    def constraints_repr(self, negate: bool = True, noise_std: float = 0.0) -> str:
        """The reference ``repr(Ehrlich)`` string, which LLOME pastes into prompts as the constraints."""
        cfg = self.config
        motifs = ", ".join(f"motif_{i}: {m.tolist()}" for i, m in enumerate(self.motifs))
        spacings = ", ".join(f"spacing_{i}: {s.tolist()}" for i, s in enumerate(self.spacings))
        return (
            f"Ehrlich(num_states={cfg.num_states}, dim={cfg.dim}, num_motifs={cfg.num_motifs}, "
            f"motifs=[{motifs}], spacings=[{spacings}], quantization={cfg.quantization}, "
            f"noise_std={noise_std}, negate={negate}, random_seed={cfg.random_seed})"
        )

    def __repr__(self) -> str:
        c = self.config
        return f"EhrlichOracle(Ehr({c.num_states},{c.dim})-{c.num_motifs}-{c.motif_length}-{c.quantization}, seed={c.random_seed}, id={self.instance_id})"

    # -------------------------------------------------------------- generation

    @classmethod
    def generate(cls, config: EhrlichConfig = EhrlichConfig()) -> "EhrlichOracle":
        """Sample the instance for ``config``.

        Uses torch's CPU generator with the same sequence of draws as the
        reference, so the result depends on torch's RNG stream. Persist the
        instance with :meth:`save` rather than regenerating it in experiments.
        """
        import torch

        v, L, c, k = config.num_states, config.dim, config.num_motifs, config.motif_length
        slack = L - c * k
        if slack < 0:
            raise ValueError("cannot guarantee a solution satisfying all motifs exists")
        gen = torch.Generator().manual_seed(config.random_seed)

        P = _sample_transition_matrix(v, int(v * _BANDWIDTH_FRACTION), gen)
        stationary = _stationary_dist(P)

        # One length-(c*k) chain cut into c motifs, so the motifs can be laid end to end feasibly.
        chain = _sample_chain(stationary, P, c * k, 1, gen)[0]
        motifs = chain.reshape(c, k)

        spacings = []
        for _ in range(c):
            weights = torch.rand(k - 1, generator=gen)
            weights /= weights.sum()
            spacings.append(1 + ((slack // c) * weights).floor().to(torch.int64))

        return cls(config, P.numpy(), motifs.numpy(), torch.stack(spacings).numpy())

    def initial_solution(self, n: int = 1) -> np.ndarray:
        """Int64 (n, dim): the reference's ``initial_solution(n)``, feasible chains sampled from P.

        Deterministic: the generator is reseeded with ``config.random_seed`` on every call.
        """
        import torch

        gen = torch.Generator().manual_seed(self.config.random_seed)
        P = torch.from_numpy(self.transition_matrix)
        return _sample_chain(_stationary_dist(P), P, self.config.dim, n, gen).numpy()


# The helpers below reproduce the reference's float32 arithmetic and draw order.


def _sample_transition_matrix(num_states: int, bandwidth: int, gen) -> "torch.Tensor":
    """Random row-stochastic matrix with banned (zero) transitions; self-transitions always allowed."""
    import torch

    dense = (torch.randn(num_states, num_states, generator=gen) / _SOFTMAX_TEMP).softmax(dim=-1)
    # Banded 0/1 mask with wrap-around, then rows shuffled.
    idx = torch.arange(num_states)
    band = ((idx[None, :] - idx[:, None] + bandwidth) % num_states) <= 2 * bandwidth
    if 2 * bandwidth + 1 >= num_states:
        band = torch.ones(num_states, num_states, dtype=torch.bool)
    mask = band[torch.randperm(num_states, generator=gen)] | torch.eye(num_states, dtype=torch.bool)
    P = torch.where(mask, dense, torch.zeros_like(dense))
    P = P / P.sum(dim=-1, keepdim=True)

    # Ergodicity (Perron-Frobenius): P^m must be strictly positive for m = (v-1)^2 + 1.
    Pm = P
    for _ in range((num_states - 1) ** 2):
        Pm = Pm @ P
    if not torch.all(Pm > 0):
        raise RuntimeError("sampled transition matrix is not ergodic")
    return P


def _stationary_dist(P: "torch.Tensor") -> "torch.Tensor":
    """Stationary distribution (n,) via the reference's QR least-squares solve."""
    import torch

    n = P.shape[0]
    A = torch.cat([(torch.eye(n) - P).T, torch.ones(1, n)], dim=0)
    b = torch.zeros(n + 1, 1)
    b[-1] = 1
    Q, R = torch.linalg.qr(A)
    soln = torch.linalg.solve(R, Q.T @ b)
    if torch.norm(A @ soln - b) / torch.norm(b) > 1e-5:
        raise RuntimeError("stationary distribution solve failed")
    return soln.squeeze(-1)


def _sample_chain(initial_dist, P, num_steps: int, num_samples: int, gen) -> "torch.Tensor":
    """Int64 (num_samples, num_steps) Markov chains: x0 ~ initial_dist, then rows of P."""
    import torch

    x = torch.zeros(num_samples, num_steps, dtype=torch.int64)
    x[:, 0] = torch.multinomial(initial_dist, num_samples, replacement=True, generator=gen)
    for t in range(1, num_steps):
        x[:, t] = torch.multinomial(P[x[:, t - 1]], 1, generator=gen).squeeze(-1)
    return x
