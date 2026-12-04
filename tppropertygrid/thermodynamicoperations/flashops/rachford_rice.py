"""Rachford–Rice material balance for the vapour mole fraction."""

import numpy as np

from ..._numba import njit
from ..._typing import FloatArray


@njit(cache=True)
def rachford_rice(feed: FloatArray, k: FloatArray) -> float:
    """Solve the material balance for the vapour mole fraction.

    An unbracketed split returns the liquid endpoint (0) or vapour endpoint (1).
    """
    delta = k - 1
    if np.sum(feed * delta) <= 0:
        return 0.0
    if np.sum(feed * delta / k) >= 0:
        return 1.0
    beta, lo, hi = 0.5, 0.0, 1.0
    for _ in range(64):
        term = delta / (1 + beta * delta)
        f = np.sum(feed * term)
        slope = -np.sum(feed * term * term)
        if abs(f) < 2e-15 or hi - lo < 2e-15:
            break
        if f > 0:
            lo = beta
        else:
            hi = beta
        candidate = beta - f / slope
        beta = candidate if lo < candidate < hi else (lo + hi) * 0.5
    return beta
