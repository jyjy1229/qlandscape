# qlandscape/utils/seed.py

from __future__ import annotations

from typing import Optional, Any

import random
import numpy as np


def set_global_seed(seed: Optional[int] = None) -> Optional[Any]:
    """
    Set Python, NumPy (and JAX if installed) seeds for reproducibility.
    
    Args:
        seed: Random seed. If None, do nothing.
        
    Returns:
        JAX PRNGKey if JAX is available, else None.
        
    Note:
        JAX uses a different random number paradigm (functional keys).
        This function sets the legacy numpy/python seeds and returns
        a JAX key for use in JAX-based code.
    """
    if seed is None:
        return None

    # Python stdlib random
    random.seed(seed)
    
    # NumPy legacy random (for backwards compatibility)
    np.random.seed(seed)

    # JAX (if available)
    try:
        import jax
        jax_key = jax.random.PRNGKey(seed)
        return jax_key
    except ImportError:
        return None


def get_rng(seed: Optional[int] = None) -> np.random.Generator:
    """
    Get a NumPy random Generator with optional seed.
    
    This is preferred over np.random.seed() for new code.
    
    Args:
        seed: Random seed. If None, use system entropy.
        
    Returns:
        np.random.Generator instance
    """
    return np.random.default_rng(seed)
