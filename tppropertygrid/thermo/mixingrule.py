"""Classic Peng–Robinson mixing rule for attraction and its derivatives."""

import math

import numpy as np

from .._numba import njit
from .._typing import FloatArray
from ..model import A, ALPHA_M, TC


@njit(cache=True)
def attraction(T: float, pure: FloatArray, interaction: FloatArray) -> FloatArray:
    """Build the classic Peng–Robinson attraction matrices.

    Parameters
    ----------
    T : float
        Temperature in K.
    pure : ndarray
        Pure-component parameters in model order.
    interaction : ndarray
        Pairwise factors ``1 - k_ij``.

    Returns
    -------
    ndarray of shape (3, n, n)
        Pairwise attraction terms and their first and second temperature
        derivatives, for ``n`` components.
    """
    n = len(pure)
    terms = np.empty((3, n))
    for i in range(n):
        scale = math.sqrt(pure[i, A])
        reduced = math.sqrt(T / pure[i, TC])
        coefficient = scale * pure[i, ALPHA_M] * reduced
        terms[0, i] = scale * (1 + pure[i, ALPHA_M]) - coefficient
        terms[1, i] = -0.5 * coefficient / T
        terms[2, i] = 0.25 * coefficient / (T * T)
    matrices = np.empty((3, n, n))
    for i in range(n):
        for j in range(n):
            factor = interaction[i, j]
            matrices[0, i, j] = factor * terms[0, i] * terms[0, j]
            matrices[1, i, j] = factor * (
                terms[1, i] * terms[0, j] + terms[0, i] * terms[1, j]
            )
            matrices[2, i, j] = factor * (
                terms[2, i] * terms[0, j]
                + terms[0, i] * terms[2, j]
                + 2 * terms[1, i] * terms[1, j]
            )
    return matrices
