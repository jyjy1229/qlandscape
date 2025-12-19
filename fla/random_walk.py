# qlandscape/fla/random_walk.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Optional

import numpy as np


class LandscapeModel(Protocol):
    """Minimal protocol for FLA models."""

    num_params: int

    def loss(self, params: np.ndarray) -> float: ...
    def init_params_random(self, seed: Optional[int] = None) -> np.ndarray: ...


@dataclass
class RandomWalkResult:
    params_history: np.ndarray  # shape (T+1, d)
    loss_history: np.ndarray    # shape (T+1,)


def random_walk(
    model: LandscapeModel,
    n_steps: int,
    step_size: float,
    seed: Optional[int] = None,
    start_params: Optional[np.ndarray] = None,
) -> RandomWalkResult:
    """
    Simple isotropic Gaussian random walk in parameter space:
        theta_{t+1} = theta_t + step_size * N(0, I)

    Args:
        model: object with .loss and .init_params_random
        n_steps: number of steps
        step_size: std of the Gaussian step
        seed: RNG seed
        start_params: optional initial parameters

    Returns:
        RandomWalkResult with full parameter and loss trajectories.
    """
    rng = np.random.default_rng(seed)

    if start_params is None:
        params = model.init_params_random(seed=rng.integers(0, 2**31 - 1))
    else:
        params = np.asarray(start_params, dtype=np.float32)

    d = params.shape[0]
    params_hist = np.zeros((n_steps + 1, d), dtype=np.float32)
    loss_hist = np.zeros((n_steps + 1,), dtype=np.float64)

    params_hist[0] = params
    loss_hist[0] = model.loss(params)

    for t in range(1, n_steps + 1):
        step = rng.normal(loc=0.0, scale=step_size, size=(d,))
        params = params + step.astype(np.float32)
        params_hist[t] = params
        loss_hist[t] = model.loss(params)

    return RandomWalkResult(params_history=params_hist, loss_history=loss_hist)
