# qlandscape/fla/gradient_stats.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Iterable, Optional, List

import numpy as np


class DifferentiableModel(Protocol):
    num_params: int

    def grad(self, params: np.ndarray) -> np.ndarray: ...
    def init_params_random(self, seed: Optional[int] = None) -> np.ndarray: ...


@dataclass
class GradientStats:
    norms: np.ndarray
    mean_norm: float
    std_norm: float


def sample_gradient_stats(
    model: DifferentiableModel,
    n_samples: int,
    seed: Optional[int] = None,
    params_list: Optional[Iterable[np.ndarray]] = None,
) -> GradientStats:
    """
    Sample gradients at random parameter points and return basic statistics.
    """
    rng = np.random.default_rng(seed)

    grads: List[np.ndarray] = []

    if params_list is None:
        for i in range(n_samples):
            p = model.init_params_random(seed=rng.integers(0, 2**31 - 1))
            g = model.grad(p)
            grads.append(g)
    else:
        for p in params_list:
            g = model.grad(p)
            grads.append(g)

    norms = np.array([np.linalg.norm(g) for g in grads], dtype=np.float64)
    return GradientStats(
        norms=norms,
        mean_norm=float(norms.mean()),
        std_norm=float(norms.std(ddof=1)) if norms.size > 1 else 0.0,
    )
