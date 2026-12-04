"""Small dense linear solve for flash Newton corrections."""

import math

import numpy as np

from .._numba import njit
from .._typing import FloatArray


@njit(cache=True)
def solve_pivoted(matrix: FloatArray, rhs: FloatArray) -> bool:
    """Solve a small dense linear system with partial pivoting.

    Parameters
    ----------
    matrix : ndarray
        Square coefficient matrix overwritten during elimination.
    rhs : ndarray
        Right-hand side overwritten with the solution on success.

    Returns
    -------
    bool
        True if elimination succeeds. A small or non-finite pivot returns
        False and may leave both arrays partially modified.
    """
    n = len(rhs)
    for i in range(n):
        pivot = i + np.argmax(np.abs(matrix[i:, i]))
        if abs(matrix[pivot, i]) < 1e-13 or not math.isfinite(matrix[pivot, i]):
            return False
        if pivot != i:
            for k in range(i, n):
                matrix[i, k], matrix[pivot, k] = matrix[pivot, k], matrix[i, k]
            rhs[i], rhs[pivot] = rhs[pivot], rhs[i]
        for j in range(i + 1, n):
            scale = matrix[j, i] / matrix[i, i]
            for k in range(i + 1, n):
                matrix[j, k] -= scale * matrix[i, k]
            rhs[j] -= scale * rhs[i]
    for i in range(n - 1, -1, -1):
        for j in range(i + 1, n):
            rhs[i] -= matrix[i, j] * rhs[j]
        rhs[i] /= matrix[i, i]
    return True
