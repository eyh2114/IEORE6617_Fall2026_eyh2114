"""The authors' Ehrlich implementation (``pytorch-holo``) behind our scoring interface.

``HoloEhrlich`` builds ``holo.test_functions.closed_form.Ehrlich`` and exposes
the same ``config`` / ``instance_id`` / ``as_batch`` / ``score`` members as
:class:`~llome_es.oracle.ehrlich.EhrlichOracle`, so either can sit inside a
:class:`~llome_es.oracle.tracked.TrackedOracle`.

Scores use the paper's convention: feasible values in [0, 1], infeasible
``-inf``, higher is better. LLOME itself builds the function with
``negate=True`` and calls it directly, which flips the sign and, because
``noise_std=0.0`` is not ``None``, also draws from torch's global random
generator on every call. We call ``evaluate_true`` instead, which does neither.

torch and holo are imported lazily so that importing ``llome_es.oracle`` and
scoring a saved instance with numpy needs neither.
"""

from __future__ import annotations

import contextlib
import io
from typing import Any

import numpy as np

from .ehrlich import EhrlichConfig, EhrlichOracle

INSTALL_HINT = (
    "pytorch-holo is not installed. Install it with:\n"
    "  pip install botorch==0.11.1\n"
    "  pip install --no-deps pytorch-holo==0.0.1"
)


class HoloEhrlich:
    """An Ehrlich instance scored by the original ``pytorch-holo`` code.

    ``HoloEhrlich(config)`` lets the library generate the instance from
    ``config.random_seed``. :meth:`from_instance` instead scores a given saved
    instance with the original code, whatever the library would generate.
    """

    def __init__(self, config: EhrlichConfig = EhrlichConfig()) -> None:
        import torch

        try:
            from holo.test_functions.closed_form import Ehrlich
        except ImportError as err:
            raise ImportError(INSTALL_HINT) from err

        self.config = config
        with contextlib.redirect_stdout(io.StringIO()):  # the constructor prints its matrices
            self.fn = Ehrlich(
                num_states=config.num_states,
                dim=config.dim,
                num_motifs=config.num_motifs,
                motif_length=config.motif_length,
                quantization=config.quantization,
                noise_std=0.0,
                negate=False,
                random_seed=config.random_seed,
            )
        # The same instance as plain arrays: used for input validation, the
        # instance id and serialization.
        self._arrays = EhrlichOracle(
            config,
            self.fn.transition_matrix.numpy(),
            torch.stack(list(self.fn.motifs)).numpy(),
            torch.stack(list(self.fn.spacings)).numpy(),
        )

    @classmethod
    def from_instance(cls, instance: EhrlichOracle) -> "HoloEhrlich":
        """Score ``instance`` (e.g. the canonical one from ``load_f2()``) with the original code.

        The library still generates an instance in its constructor, but every
        array that affects scores is then replaced by ``instance``'s, so the
        result does not depend on what generation produced.
        """
        import torch
        from holo.test_functions.elemental import dmp_stationary_dist

        self = cls(instance.config)
        fn = self.fn
        fn.transition_matrix = torch.from_numpy(instance.transition_matrix.copy())
        fn.stationary_dist = dmp_stationary_dist(fn.transition_matrix)
        fn.motifs = tuple(torch.from_numpy(m.copy()) for m in instance.motifs)
        fn.spacings = [torch.from_numpy(s.copy()) for s in instance.spacings]
        self._arrays = instance
        return self

    @property
    def instance_id(self) -> str:
        return self._arrays.instance_id

    def as_batch(self, X: Any) -> np.ndarray:
        return self._arrays.as_batch(X)

    def score(self, X: Any) -> np.ndarray:
        """Float64 (n,): feasible values in [0, 1], infeasible ``-inf``. Higher is better."""
        import torch

        batch = self.as_batch(X)
        if len(batch) == 0:
            return np.empty(0, dtype=np.float64)
        with torch.no_grad():
            return self.fn.evaluate_true(torch.from_numpy(batch)).to(torch.float64).numpy()

    def to_numpy_oracle(self) -> EhrlichOracle:
        """The same instance as an :class:`EhrlichOracle` (for ``save`` or holo-free scoring)."""
        return self._arrays

    def __repr__(self) -> str:
        return f"HoloEhrlich({self._arrays!r})"
