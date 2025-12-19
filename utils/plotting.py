# qlandscape/utils/plotting.py

from __future__ import annotations

from typing import Iterable, Tuple

import numpy as np
import matplotlib.pyplot as plt


def plot_random_walk(loss_history: np.ndarray, title: str = "Random walk loss"):
    """
    Simple line plot for loss vs step in a random walk.
    """
    loss_history = np.asarray(loss_history)
    plt.figure()
    plt.plot(loss_history)
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()


def plot_gradient_norm_hist(norms: np.ndarray, title: str = "Gradient norms"):
    """
    Histogram of gradient norms.
    """
    norms = np.asarray(norms)
    plt.figure()
    plt.hist(norms, bins=30)
    plt.xlabel("||grad||_2")
    plt.ylabel("Count")
    plt.title(title)
    plt.tight_layout()


def plot_line_slice(ts: np.ndarray, losses: np.ndarray, title: str = "1D slice"):
    ts = np.asarray(ts)
    losses = np.asarray(losses)
    plt.figure()
    plt.plot(ts, losses)
    plt.xlabel("t")
    plt.ylabel("Loss")
    plt.title(title)
    plt.tight_layout()


def plot_plane_slice(
    us: np.ndarray, vs: np.ndarray, Z: np.ndarray, title: str = "2D slice"
):
    """
    Contour plot of a 2D loss slice.
    """
    us = np.asarray(us)
    vs = np.asarray(vs)
    Z = np.asarray(Z)
    U, V = np.meshgrid(us, vs, indexing="ij")

    plt.figure()
    cp = plt.contourf(U, V, Z, levels=30)
    plt.colorbar(cp, label="Loss")
    plt.xlabel("u")
    plt.ylabel("v")
    plt.title(title)
    plt.tight_layout()
