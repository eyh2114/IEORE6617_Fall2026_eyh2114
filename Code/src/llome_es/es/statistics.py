"""Statistics of antithetic reward differences. NumPy only."""

from __future__ import annotations

import numpy as np


def pair_statistics(plus: np.ndarray, minus: np.ndarray, base: np.ndarray) -> dict:
    """Statistics of the antithetic difference. Arrays are (pairs, decoding seeds); ``base`` is (decoding seeds,).

    ``D = F(plus) - F(minus)`` under the same decoding seed. With two decoding
    seeds per pair, the part of ``D`` that repeats across seeds is signal (it
    belongs to the direction) and the part that does not is decoding noise:

    - ``noise_variance``: mean over pairs of ``(D_a - D_b)^2 / 2``.
    - ``signal_variance``: mean over pairs of ``D_a * D_b``. Unbiased for the
      mean squared signal; can come out negative when there is little signal.
    - ``unpaired_noise_variance``: what the noise of a difference would be with
      independent decoding seeds for the two models, from the seed-to-seed
      variance of each perturbed model.
    """
    d = plus - minus
    a, b = d[:, 0], d[:, 1]
    noise = float(np.mean((a - b) ** 2) / 2)
    signal = float(np.mean(a * b))
    unpaired = float(np.mean((plus[:, 0] - plus[:, 1]) ** 2) / 2 + np.mean((minus[:, 0] - minus[:, 1]) ** 2) / 2)
    return {
        "mean_plus_minus": float(np.mean((plus + minus) / 2)),
        "mean_level_change_from_unperturbed": float(np.mean((plus + minus) / 2 - base[None, :])),
        "rms_difference": float(np.sqrt(np.mean(d**2))),
        "mean_abs_difference": float(np.mean(np.abs(d))),
        "signal_variance": signal,
        "noise_variance": noise,
        "signal_to_noise": signal / noise if noise > 0 else None,
        "correlation_between_seeds": float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else None,
        "unpaired_noise_variance": unpaired,
        "common_random_numbers_noise_ratio": noise / unpaired if unpaired > 0 else None,
    }
