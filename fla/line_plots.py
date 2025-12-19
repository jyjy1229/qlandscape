# qlandscape/fla/line_plots.py

from __future__ import annotations

from typing import Protocol, Optional

import numpy as np


class ScalarLossModel(Protocol):
    def loss(self, params: np.ndarray) -> float: ...


def line_interpolation_loss(
    model: ScalarLossModel,
    theta_a: np.ndarray,
    theta_b: np.ndarray,
    num_points: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """
    1D slice along the line between theta_a and theta_b:
        theta(t) = (1-t)*theta_a + t*theta_b, t in [0,1].
    """
    theta_a = np.asarray(theta_a, dtype=np.float32)
    theta_b = np.asarray(theta_b, dtype=np.float32)

    ts = np.linspace(0.0, 1.0, num_points)
    losses = np.zeros_like(ts)

    for i, t in enumerate(ts):
        theta_t = (1.0 - t) * theta_a + t * theta_b
        losses[i] = model.loss(theta_t)

    return ts, losses


def plane_slice_loss(
    model: ScalarLossModel,
    theta0: np.ndarray,
    direction1: np.ndarray,
    direction2: np.ndarray,
    grid_size: int = 40,
    span: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    2D slice around theta0 along two directions:
        theta(u,v) = theta0 + u * direction1 + v * direction2,
        u,v in [-span, span].
    """
    theta0 = np.asarray(theta0, dtype=np.float32)
    d1 = np.asarray(direction1, dtype=np.float32)
    d2 = np.asarray(direction2, dtype=np.float32)

    # Normalize directions
    d1 /= np.linalg.norm(d1) + 1e-12
    d2 /= np.linalg.norm(d2) + 1e-12

    us = np.linspace(-span, span, grid_size)
    vs = np.linspace(-span, span, grid_size)
    Z = np.zeros((grid_size, grid_size), dtype=np.float64)

    for i, u in enumerate(us):
        for j, v in enumerate(vs):
            theta_uv = theta0 + u * d1 + v * d2
            Z[i, j] = model.loss(theta_uv)

    return us, vs, Z
