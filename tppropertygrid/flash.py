"""Stability trials and a safeguarded two-phase TP flash for dry classic PR."""

import math

import numpy as np

from ._numba import njit
from ._typing import FloatArray, Int8Array
from .eos import phase
from .linear import solve_pivoted
from .model import B, OMEGA, PC, TC, R

OK, INVALID_ROOT, STABILITY_LIMIT, FLASH_LIMIT, NONFINITE_PROPERTY = range(5)
GAS, OIL = 0, 1


FlashResult = tuple[int, FloatArray, FloatArray, FloatArray, Int8Array, int, int]


@njit(cache=True)
def rachford_rice(feed: FloatArray, k: FloatArray) -> float:
    """Solve for vapor fraction, returning an endpoint when no split is bracketed."""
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
    """Minimize tangent-plane distance by successive substitution."""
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
    """Safeguarded descent of TPD when successive substitution stalls."""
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
    norm = np.sum(previous * previous)
    if norm == 0:
        return 1.0
    ratio = np.sum(change * previous) / norm
    return 1 / (1 - min(0.98, ratio)) if 0.3 < ratio < 1 else 1.0


@njit(cache=True)
def split_residual(
    T: float,
    P: float,
    feed: FloatArray,
    log_k: FloatArray,
    aij: FloatArray,
    pure: FloatArray,
) -> tuple[float, FloatArray, FloatArray, float, float, FloatArray]:
    k = np.exp(log_k)
    beta = rachford_rice(feed, k)
    x = feed / (1 + beta * (k - 1))
    y = x * k
    x /= np.sum(x)
    y /= np.sum(y)
    zl, phil, _, _ = phase(T, P, x, aij, pure, -1)
    zv, phiv, _, _ = phase(T, P, y, aij, pure, 1)
    return beta, y, x, zv, zl, phil - phiv - log_k


@njit(cache=True)
def split_newton(
    T: float,
    P: float,
    feed: FloatArray,
    log_k: FloatArray,
    aij: FloatArray,
    pure: FloatArray,
    change: FloatArray,
    error: float,
) -> tuple[bool, FloatArray]:
    n = len(feed)
    jacobian = np.empty((n, n))
    for i in range(n):
        perturbed = log_k.copy()
        perturbed[i] += 1e-6
        _, _, _, _, _, residual = split_residual(T, P, feed, perturbed, aij, pure)
        jacobian[:, i] = (residual - change) * 1e6
    direction = -change
    if not solve_pivoted(jacobian, direction):
        return False, log_k
    for half in range(6):
        candidate = log_k + direction * (0.5**half)
        beta, _, _, _, _, residual = split_residual(T, P, feed, candidate, aij, pure)
        if 0 < beta < 1 and np.max(np.abs(residual)) < 0.5 * error:
            return True, candidate
    return False, log_k


@njit(cache=True)
def split(
    T: float,
    P: float,
    feed: FloatArray,
    log_k: FloatArray,
    aij: FloatArray,
    pure: FloatArray,
) -> tuple[float, FloatArray, FloatArray, float, float, int, int]:
    """Solve phase equilibrium using in-bounds Rachford–Rice updates."""
    previous = np.zeros(len(feed))
    for iteration in range(1, 801):
        beta, y, x, zv, zl, change = split_residual(T, P, feed, log_k, aij, pure)
        if not (math.isfinite(zl) and math.isfinite(zv)):
            return beta, y, x, zv, zl, iteration, INVALID_ROOT
        error = np.max(np.abs(change))
        if error < 2e-11:
            if 1e-10 < beta < 1 - 1e-10 and np.max(np.abs(x - y)) > 1e-6:
                return beta, y, x, zv, zl, iteration, OK
            break
        if iteration % 20 == 0 and 0 < beta < 1 and error < 1e-3:
            recovered, seed = split_newton(T, P, feed, log_k, aij, pure, change, error)
            if recovered:
                log_k = seed
                previous[:] = 0
                continue
        step = 1.0
        if iteration % 5 == 0 and 0 < beta < 1:
            trial_step = min(12.0, extrapolation(change, previous))
            if trial_step > 1:
                seed = log_k + trial_step * change
                trial_beta, trial_y, trial_x, _, _, trial_change = split_residual(
                    T, P, feed, seed, aij, pure
                )
                if (
                    0 < trial_beta < 1
                    and np.max(np.abs(trial_change)) < error
                    and np.max(np.abs(trial_x - trial_y)) > 0.25 * np.max(np.abs(x - y))
                ):
                    step = trial_step
        log_k = log_k + step * change
        previous = change
    return beta, y, x, zv, zl, iteration, FLASH_LIMIT


@njit(cache=True)
def phase_type(T: float, P: float, z: float, x: FloatArray, pure: FloatArray) -> int:
    return GAS if z * R * T / P > 1.75 * np.sum(x * pure[:, B]) else OIL


@njit(cache=True)
def flash(
    T: float, P: float, feed: FloatArray, aij: FloatArray, pure: FloatArray
) -> FlashResult:
    """Return phase fractions, compositions, Z, identities, iteration count and status."""
    log_k = np.log(pure[:, PC] / P) + 5.373 * (1 + pure[:, OMEGA]) * (
        1 - pure[:, TC] / T
    )
    z, logphi, _, _ = phase(T, P, feed, aij, pure, 0)
    vapor_fraction = np.zeros(2)
    compositions = np.full((2, feed.size), np.nan)
    roots = np.full(2, np.nan)
    identities = np.full(2, -1, dtype=np.int8)
    if not math.isfinite(z):
        return 0, vapor_fraction, compositions, roots, identities, 0, INVALID_ROOT
    iterations = 0
    # Wilson K values often bracket the split before a stability trial is needed.
    wilson = np.exp(log_k)
    beta_seed = rachford_rice(feed, wilson)
    if 0 < beta_seed < 1:
        beta, y, x, zv, zl, elapsed, status = split(T, P, feed, log_k, aij, pure)
        iterations += elapsed
        if status == OK:
            return finish_split(beta, y, x, zv, zl, iterations)

    potential = np.log(feed) + logphi
    converged = True
    unstable = False
    for trial in range(4):
        if trial == 0:
            guess = feed / wilson
        elif trial == 1:
            guess = feed * wilson
        elif trial == 2:
            guess = feed * 0.01
            guess[np.argmax(pure[:, TC])] += 0.99
        else:
            guess = feed * 0.01
            guess[np.argmin(pure[:, TC])] += 0.99
        distance, candidate, elapsed, stable_trial = stability(
            T, P, potential, guess, aij, pure, 0
        )
        iterations += elapsed
        converged = converged and stable_trial
        if distance < -1e-10 and stable_trial:
            unstable = True
            trial_z, _, _, _ = phase(T, P, candidate, aij, pure, 0)
            seed = np.log(candidate / feed) * (1 if trial_z > z else -1)
            for scale in (1.0, 1.1, 0.9):
                beta, y, x, zv, zl, elapsed, status = split(
                    T, P, feed, seed * scale, aij, pure
                )
                iterations += elapsed
                if status == OK:
                    return finish_split(beta, y, x, zv, zl, iterations)

    if unstable or not converged:
        status = FLASH_LIMIT if unstable else STABILITY_LIMIT
        return 0, vapor_fraction, compositions, roots, identities, iterations, status
    vapor_fraction[0] = 1
    compositions[0] = feed
    roots[0] = z
    identities[0] = phase_type(T, P, z, feed, pure)
    return 1, vapor_fraction, compositions, roots, identities, iterations, OK


@njit(cache=True)
def finish_split(
    beta: float, y: FloatArray, x: FloatArray, zv: float, zl: float, iterations: int
) -> FlashResult:
    # NeqSim orders phases from lowest to highest density, with gas ahead of oil.
    if zv < zl:
        beta, y, x, zv, zl = 1 - beta, x, y, zl, zv
    fractions = np.array([beta, 1 - beta])
    compositions = np.empty((2, x.size))
    compositions[0], compositions[1] = y, x
    roots = np.array([zv, zl])
    identities = np.empty(2, dtype=np.int8)
    identities[0] = GAS
    identities[1] = OIL
    return 2, fractions, compositions, roots, identities, iterations, OK
