# qlandscape/fla/local_minima.py

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, Optional, List, runtime_checkable

import numpy as np


@runtime_checkable
class SmoothModel(Protocol):
    num_params: int

    def loss(self, params: np.ndarray) -> float: ...
    def grad(self, params: np.ndarray) -> np.ndarray: ...
    def init_params_random(self, seed: Optional[int] = None) -> np.ndarray: ...


@dataclass
class LocalMinimum:
    params: np.ndarray
    loss: float
    basin_size: int = 1  # number of starts that converged here


def gradient_descent(
    model: SmoothModel,
    theta0: np.ndarray,
    step_size: float,
    max_iters: int = 500,
    tol_grad: float = 1e-6,
) -> LocalMinimum:
    """
    Simple gradient descent in parameter space.
    
    Args:
        model: Model with loss() and grad() methods
        theta0: Initial parameters
        step_size: Learning rate
        max_iters: Maximum number of iterations
        tol_grad: Convergence tolerance for gradient norm
        
    Returns:
        LocalMinimum with final parameters and loss
    """
    theta = np.asarray(theta0, dtype=np.float32)
    final_loss = None

    for _ in range(max_iters):
        # Use loss_and_grad if available for efficiency
        if hasattr(model, 'loss_and_grad'):
            loss_val, g = model.loss_and_grad(theta)
            final_loss = loss_val
        else:
            g = model.grad(theta)
        
        g_norm = np.linalg.norm(g)
        if g_norm < tol_grad:
            break
        theta = theta - step_size * g.astype(np.float32)

    # Compute final loss if not already computed
    if final_loss is None or not hasattr(model, 'loss_and_grad'):
        final_loss = model.loss(theta)
        
    return LocalMinimum(params=theta, loss=float(final_loss))


def multi_start_minima(
    model: SmoothModel,
    n_starts: int,
    step_size: float,
    max_iters: int = 500,
    tol_grad: float = 1e-6,
    seed: Optional[int] = None,
    merge_tol: float = 1e-2,
) -> List[LocalMinimum]:
    """
    Run gradient descent from multiple random starts and cluster the resulting
    minima by parameter-space distance.
    
    Args:
        model: Model with loss(), grad(), and init_params_random() methods
        n_starts: Number of random starting points
        step_size: Learning rate for gradient descent
        max_iters: Maximum iterations per run
        tol_grad: Convergence tolerance for gradient norm
        seed: Random seed for reproducibility
        merge_tol: Distance threshold for merging minima into same basin
        
    Returns:
        List of LocalMinimum objects, sorted by loss (best first)
    """
    rng = np.random.default_rng(seed)

    raw_minima: List[LocalMinimum] = []
    for _ in range(n_starts):
        theta0 = model.init_params_random(seed=rng.integers(0, 2**31 - 1))
        m = gradient_descent(
            model, theta0, step_size=step_size, max_iters=max_iters, tol_grad=tol_grad
        )
        raw_minima.append(m)

    # Cluster minima: two minima are the same if ||theta_i - theta_j||_2 < merge_tol
    # Keep the one with lowest loss as the representative
    clusters: List[LocalMinimum] = []

    for m in raw_minima:
        assigned = False
        for idx, c in enumerate(clusters):
            dist = np.linalg.norm(m.params - c.params)
            if dist < merge_tol:
                # Update representative if this minimum has lower loss
                if m.loss < c.loss:
                    clusters[idx] = LocalMinimum(
                        params=m.params,
                        loss=m.loss,
                        basin_size=c.basin_size + 1
                    )
                else:
                    c.basin_size += 1
                assigned = True
                break
        if not assigned:
            clusters.append(m)

    # Sort by loss (best first)
    clusters.sort(key=lambda x: x.loss)
    return clusters
