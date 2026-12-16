"""Antithetic ES gradient estimates and normalized updates, in the perturbation's own coordinates.

A perturbation is ``theta + rho * unit * eps`` (see ``perturb``). In the
coordinates ``u`` where ``theta = theta0 + unit * u``, the antithetic estimate
of the gradient of the expected reward from directions ``eps_i`` with reward
differences ``D_i = F(theta0 + rho*unit*eps_i) - F(theta0 - rho*unit*eps_i)`` is

    g = 1 / (2 * rho * n) * sum_i D_i * eps_i.

No backpropagation is involved: ``D_i`` are differences of measured rewards.

``antithetic_gradient`` takes directions as tensors by name (the adapter's
own); ``antithetic_gradient_vector`` is the same estimate for directions given
as search vectors ``z``, which is what ``optimizer`` uses.

An update is ``theta0 + eta * unit * g / rms(g)``, where ``rms`` is taken over
all entries of the adapter. The update is therefore normalized **exactly**:
``eta`` is its root-mean-square size in units of ``unit`` (unlike a
perturbation, whose noise is Gaussian with a fixed standard deviation and only
has that size in expectation). In mode ``per_tensor`` the update's norm is close
to, but not exactly, ``eta`` times the adapter's norm, because the update need
not be spread over the tensors in proportion to their sizes.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import torch

Direction = Mapping[str, torch.Tensor]


def combine(directions: Sequence[Direction], weights: Sequence[float]) -> dict[str, torch.Tensor]:
    """``sum_i weights[i] * directions[i]``, accumulated in float64 and returned as float32."""
    if len(directions) != len(weights) or not directions:
        raise ValueError("need one weight per direction")
    total = {name: torch.zeros_like(t, dtype=torch.float64) for name, t in directions[0].items()}
    for direction, weight in zip(directions, weights):
        for name, t in direction.items():
            total[name] += float(weight) * t.double()
    return {name: t.float() for name, t in total.items()}


def antithetic_gradient(directions: Sequence[Direction], differences: Sequence[float], rho: float) -> dict[str, torch.Tensor]:
    """The estimate ``1 / (2 rho n) * sum_i D_i eps_i``."""
    if not rho > 0:
        raise ValueError("rho must be positive")
    scale = 1.0 / (2.0 * rho * len(directions))
    return combine(directions, [scale * d for d in differences])


def antithetic_gradient_vector(directions, differences: Sequence[float], sigma: float) -> torch.Tensor:
    """The same estimate, ``1 / (2 sigma n) * sum_i D_i eps_i``, for directions given as search vectors.

    ``directions`` holds one ``eps_i`` per row (a matrix, or a sequence of
    vectors of equal length); the result is a float64 vector in the same
    coordinates. This is the form an optimizer on ``z`` uses: it needs no
    knowledge of the model tensors behind the coordinates.
    """
    if not sigma > 0:
        raise ValueError("sigma must be positive")
    if isinstance(directions, (list, tuple)):
        directions = torch.stack([torch.as_tensor(e, dtype=torch.float64) for e in directions]) if directions else torch.empty(0, 0)
    e = torch.as_tensor(directions, dtype=torch.float64)
    d = torch.as_tensor(differences, dtype=torch.float64)
    if e.ndim != 2 or e.shape[0] == 0 or d.shape != (e.shape[0],):
        raise ValueError("need a matrix of directions (one per row) and one difference per direction")
    return (d @ e) / (2.0 * sigma * e.shape[0])


def rms(direction: Direction) -> float:
    """Root-mean-square entry over all tensors."""
    square = sum(float(t.double().pow(2).sum()) for t in direction.values())
    return math.sqrt(square / sum(t.numel() for t in direction.values()))


def normalized(direction: Direction) -> dict[str, torch.Tensor]:
    """``direction`` rescaled so that its root-mean-square entry is exactly 1."""
    size = rms(direction)
    if not size > 0:
        raise ValueError("cannot normalize a zero direction")
    return {name: (t.double() / size).float() for name, t in direction.items()}


def inner(a: Direction, b: Direction) -> float:
    return sum(float((a[name].double() * b[name].double()).sum()) for name in a)


def cosine(a: Direction, b: Direction) -> float:
    return inner(a, b) / math.sqrt(inner(a, a) * inner(b, b))
