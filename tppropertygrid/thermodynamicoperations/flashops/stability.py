"""Tangent-plane stability trials and recovery steps for TP flash."""

import math

import numpy as np

from ..._numba import njit
from ..._typing import FloatArray
from ...mathlib.linearalgebra import solve_pivoted
from ...thermo.phase import phase


@njit(cache=True)
def stability(
    T: float,
    P: float,
    potential: FloatArray,
    guess: FloatArray,
    aij: FloatArray,
    pure: FloatArray,
    preference: int,
) -> tuple[float, FloatArray, int, bool]:
    """Find a stationary tangent-plane distance from a trial composition.

    Returns
    -------
    distance : float
        Dimensionless distance. A negative converged value indicates instability.
    composition : ndarray
        Normalised trial composition at termination.
    iterations : int
        Total substitution and descent iterations.
    converged : bool
        Whether the trial met a convergence criterion.
    """
    x = guess / np.sum(guess)
    previous = np.zeros(len(x))
    for iteration in range(1, 501):
        z, logphi, a, b = phase(T, P, x, aij, pure, preference)
        if not math.isfinite(z):
            return math.nan, x, iteration, False
        w = np.exp(potential - logphi)
        total = np.sum(w)
        new = w / total
        change = new - x
        error = np.max(np.abs(change))
        if error < 5e-11:
            return -math.log(total), new, iteration, True
        step = 1.0
        if iteration % 5 == 0:
            step = extrapolation(change, previous)
            for i in range(len(x)):
                if change[i] < 0:
                    step = min(step, -0.9 * x[i] / change[i])
        if iteration % 20 == 0 and error < 1e-3:
            recovered, candidate = stability_newton(
                T, P, x, potential, aij, pure, preference, error
            )
            if recovered:
                x = candidate
                previous[:] = 0
                continue
        x += step * change
        previous = change
    distance, candidate, descent_iterations, done = minimize_tpd(
        T, P, x, potential, aij, pure
    )
    return distance, candidate, iteration + descent_iterations, done


@njit(cache=True)
def minimize_tpd(
    T: float,
    P: float,
    x: FloatArray,
    potential: FloatArray,
    aij: FloatArray,
    pure: FloatArray,
) -> tuple[float, FloatArray, int, bool]:
    """Use safeguarded descent when the stability substitution stalls.

    The line search keeps the composition positive and accepts steps that
    decrease the tangent-plane distance.
    """
    radius = 1.0
    for iteration in range(1, 6001):
        _, logphi, _, _ = phase(T, P, x, aij, pure, 0)
        gradient = np.log(x) + logphi - potential
        distance = np.sum(x * gradient)
        # The constrained gradient uses the diagonal ideal-mixture preconditioner.
        direction = x * (distance - gradient)
        if np.max(np.abs(direction)) < 5e-11:
            return distance, x, iteration, True
        upper = 50.0
        for i in range(len(x)):
            if direction[i] < 0:
                upper = min(upper, -0.95 * x[i] / direction[i])
        step = min(radius, upper)
        improved = False
        for _ in range(20):
            candidate = x + step * direction
            _, phi, _, _ = phase(T, P, candidate, aij, pure, 0)
            value = np.sum(candidate * (np.log(candidate) + phi - potential))
            if value < distance - 1e-15:
                x = candidate
                radius = min(50.0, step * 1.5)
                improved = True
                break
            step *= 0.5
        if not improved:
            return distance, x, iteration, np.max(np.abs(direction)) < 1e-6
    return distance, x, iteration, False


@njit(cache=True)
def stability_residual(
    T: float,
    P: float,
    log_w: FloatArray,
    potential: FloatArray,
    aij: FloatArray,
    pure: FloatArray,
    preference: int,
) -> FloatArray:
    """Evaluate the stability equation in log unnormalised mole amounts."""
    w = np.exp(log_w)
    _, logphi, _, _ = phase(T, P, w / np.sum(w), aij, pure, preference)
    return potential - logphi - log_w


@njit(cache=True)
def stability_newton(
    T: float,
    P: float,
    x: FloatArray,
    potential: FloatArray,
    aij: FloatArray,
    pure: FloatArray,
    preference: int,
    error: float,
) -> tuple[bool, FloatArray]:
    """Try a damped Newton correction for a stability trial.

    Return whether the correction was accepted and the resulting composition.
    Acceptance requires a smaller residual and a limited change in composition.
    """
    n = len(x)
    log_w = np.log(x)
    base = stability_residual(T, P, log_w, potential, aij, pure, preference)
    jacobian = np.empty((n, n))
    for i in range(n):
        perturbed = log_w.copy()
        perturbed[i] += 1e-6
        derivative = stability_residual(
            T, P, perturbed, potential, aij, pure, preference
        )
        jacobian[:, i] = (derivative - base) * 1e6
    direction = -base
    if not solve_pivoted(jacobian, direction):
        return False, x
    for half in range(6):
        w = np.exp(log_w + direction * (0.5**half))
        candidate = w / np.sum(w)
        _, logphi, _, _ = phase(T, P, candidate, aij, pure, preference)
        updated = np.exp(potential - logphi)
        residual = np.max(np.abs(updated / np.sum(updated) - candidate))
        # Keep the active stationary basin during Newton recovery.
        if residual < 0.5 * error and np.max(np.abs(candidate - x)) < 0.025:
            return True, candidate
    return False, x


@njit(cache=True)
def extrapolation(change: FloatArray, previous: FloatArray) -> float:
    """Estimate an acceleration factor from successive substitution steps."""
    norm = np.sum(previous * previous)
    if norm == 0:
        return 1.0
    ratio = np.sum(change * previous) / norm
    return 1 / (1 - min(0.98, ratio)) if 0.3 < ratio < 1 else 1.0
