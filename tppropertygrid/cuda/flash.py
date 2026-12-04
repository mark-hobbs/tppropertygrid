"""Solve the dry, 20-component Peng–Robinson TP flash on CUDA.

Each thread solves one state with private scratch. Device routines write
vector results into caller-owned buffers.
"""

import math

from numba import cuda, float64

from .._status import FLASH_LIMIT, GAS, INVALID_ROOT, OIL, OK, STABILITY_LIMIT
from .._typing import FloatArray, Int8Array, Int32Array
from ..model import B, OMEGA, PC, R, TC
from .cache import KernelSpecification, kernel_specification
from .equations import CudaKernel, cuda_jit, phase_into

COMPONENTS = 20


@cuda_jit(device=True)
def total(values: FloatArray) -> float:
    """Sum the fixed-length component vector within the calling thread."""
    result = 0.0
    for i in range(COMPONENTS):
        result += values[i]
    return result


@cuda_jit(device=True)
def max_abs(values: FloatArray) -> float:
    """Return the largest absolute component, or infinity for a non-finite input."""
    largest = 0.0
    for i in range(COMPONENTS):
        value = abs(values[i])
        if not math.isfinite(value):
            return math.inf
        largest = max(largest, value)
    return largest


@cuda_jit(device=True)
def max_difference(a: FloatArray, b: FloatArray) -> float:
    """Return the largest absolute difference between component vectors."""
    largest = 0.0
    for i in range(COMPONENTS):
        largest = max(largest, abs(a[i] - b[i]))
    return largest


@cuda_jit(device=True)
def extrapolation(change: FloatArray, previous: FloatArray) -> float:
    """Estimate an acceleration factor from successive substitution steps."""
    norm, dot = 0.0, 0.0
    for i in range(COMPONENTS):
        norm += previous[i] * previous[i]
        dot += change[i] * previous[i]
    if norm == 0:
        return 1.0
    ratio = dot / norm
    return 1 / (1 - min(0.98, ratio)) if 0.3 < ratio < 1 else 1.0


@cuda_jit(device=True)
def solve_pivoted(jacobian: FloatArray, direction: FloatArray) -> bool:
    """Solve the thread-local Newton system in place with partial pivoting.

    The solution replaces ``direction``. Return False if a pivot is too
    small or non-finite.
    """
    for i in range(COMPONENTS):
        pivot = i
        for j in range(i + 1, COMPONENTS):
            if abs(jacobian[j, i]) > abs(jacobian[pivot, i]):
                pivot = j
        if abs(jacobian[pivot, i]) < 1e-13 or not math.isfinite(jacobian[pivot, i]):
            return False
        if pivot != i:
            for k in range(i, COMPONENTS):
                jacobian[i, k], jacobian[pivot, k] = jacobian[pivot, k], jacobian[i, k]
            direction[i], direction[pivot] = direction[pivot], direction[i]
        for j in range(i + 1, COMPONENTS):
            scale = jacobian[j, i] / jacobian[i, i]
            for k in range(i + 1, COMPONENTS):
                jacobian[j, k] -= scale * jacobian[i, k]
            direction[j] -= scale * direction[i]
    for i in range(COMPONENTS - 1, -1, -1):
        for j in range(i + 1, COMPONENTS):
            direction[i] -= jacobian[i, j] * direction[j]
        direction[i] /= jacobian[i, i]
    return True


@cuda_jit(device=True)
def rachford_rice(feed: FloatArray, k: FloatArray) -> float:
    """Solve for vapour mole fraction, returning 0 or 1 for an unbracketed split."""
    left, right = 0.0, 0.0
    for i in range(COMPONENTS):
        term = feed[i] * (k[i] - 1)
        left += term
        right += term / k[i]
    if left <= 0:
        return 0.0
    if right >= 0:
        return 1.0
    beta, lo, hi = 0.5, 0.0, 1.0
    for _ in range(64):
        f, slope = 0.0, 0.0
        for i in range(COMPONENTS):
            delta = k[i] - 1
            term = delta / (1 + beta * delta)
            f += feed[i] * term
            slope -= feed[i] * term * term
        if abs(f) < 2e-15 or hi - lo < 2e-15:
            break
        if f > 0:
            lo = beta
        else:
            hi = beta
        candidate = beta - f / slope
        beta = candidate if lo < candidate < hi else (lo + hi) * 0.5
    return beta


@cuda_jit(device=True)
def split_residual(
    T: float,
    P: float,
    feed: FloatArray,
    log_k: FloatArray,
    aij: FloatArray,
    pure: FloatArray,
    y: FloatArray,
    x: FloatArray,
    residual: FloatArray,
) -> tuple[float, float, float]:
    """Evaluate the material balance and log fugacity residual.

    Write vapour and liquid compositions into ``y`` and ``x``, and the
    component log fugacity residual into ``residual``. Return the vapour
    fraction and the vapour and liquid compressibility factors.
    """
    k = cuda.local.array(COMPONENTS, float64)
    for i in range(COMPONENTS):
        k[i] = math.exp(log_k[i])
    beta = rachford_rice(feed, k)
    for i in range(COMPONENTS):
        x[i] = feed[i] / (1 + beta * (k[i] - 1))
        y[i] = x[i] * k[i]
    sum_x, sum_y = total(x), total(y)
    for i in range(COMPONENTS):
        x[i] /= sum_x
        y[i] /= sum_y
    # k is dead after normalization and becomes scratch for vapor fugacities.
    zl, _, _ = phase_into(T, P, x, aij, pure, -1, residual)
    zv, _, _ = phase_into(T, P, y, aij, pure, 1, k)
    for i in range(COMPONENTS):
        residual[i] = residual[i] - k[i] - log_k[i]
    return beta, zv, zl


@cuda_jit(device=True)
def split_newton(
    T: float,
    P: float,
    feed: FloatArray,
    log_k: FloatArray,
    aij: FloatArray,
    pure: FloatArray,
    change: FloatArray,
    error: float,
    trial_y: FloatArray,
    trial_x: FloatArray,
    trial: FloatArray,
    residual: FloatArray,
) -> bool:
    """Try a damped Newton correction for the split's log K values.

    On success, ``trial`` holds the accepted values. The candidate must
    retain two phases and reduce the residual by more than half.
    """
    jacobian = cuda.local.array((COMPONENTS, COMPONENTS), float64)
    direction = cuda.local.array(COMPONENTS, float64)
    for i in range(COMPONENTS):
        trial[i] = log_k[i]
        direction[i] = -change[i]
    for j in range(COMPONENTS):
        trial[j] = log_k[j] + 1e-6
        split_residual(T, P, feed, trial, aij, pure, trial_y, trial_x, residual)
        trial[j] = log_k[j]
        for i in range(COMPONENTS):
            jacobian[i, j] = (residual[i] - change[i]) * 1e6
    if not solve_pivoted(jacobian, direction):
        return False
    step = 1.0
    for _ in range(6):
        for i in range(COMPONENTS):
            trial[i] = log_k[i] + step * direction[i]
        beta, _, _ = split_residual(
            T, P, feed, trial, aij, pure, trial_y, trial_x, residual
        )
        if 0 < beta < 1 and max_abs(residual) < 0.5 * error:
            return True
        step *= 0.5
    return False


@cuda_jit(device=True)
def split(
    T: float,
    P: float,
    feed: FloatArray,
    seed: FloatArray,
    aij: FloatArray,
    pure: FloatArray,
    y: FloatArray,
    x: FloatArray,
) -> tuple[float, float, float, int, int]:
    """Solve two-phase equilibrium from an initial log K vector.

    Write compositions into ``y`` and ``x``. Return the vapour mole fraction,
    vapour and liquid compressibility factors, iteration count and status.
    """
    log_k = cuda.local.array(COMPONENTS, float64)
    previous = cuda.local.array(COMPONENTS, float64)
    change = cuda.local.array(COMPONENTS, float64)
    trial_y = cuda.local.array(COMPONENTS, float64)
    trial_x = cuda.local.array(COMPONENTS, float64)
    trial = cuda.local.array(COMPONENTS, float64)
    residual = cuda.local.array(COMPONENTS, float64)
    for i in range(COMPONENTS):
        log_k[i] = seed[i]
        previous[i] = 0.0
    for iteration in range(1, 801):
        beta, zv, zl = split_residual(T, P, feed, log_k, aij, pure, y, x, change)
        if not (math.isfinite(zl) and math.isfinite(zv)):
            return beta, zv, zl, iteration, INVALID_ROOT
        error = max_abs(change)
        if error < 2e-11:
            if 1e-10 < beta < 1 - 1e-10 and max_difference(x, y) > 1e-6:
                return beta, zv, zl, iteration, OK
            break
        if iteration % 20 == 0 and 0 < beta < 1 and error < 1e-3:
            if split_newton(
                T,
                P,
                feed,
                log_k,
                aij,
                pure,
                change,
                error,
                trial_y,
                trial_x,
                trial,
                residual,
            ):
                for i in range(COMPONENTS):
                    log_k[i] = trial[i]
                    previous[i] = 0.0
                continue
        step = 1.0
        if iteration % 5 == 0 and 0 < beta < 1:
            trial_step = min(12.0, extrapolation(change, previous))
            if trial_step > 1:
                for i in range(COMPONENTS):
                    trial[i] = log_k[i] + trial_step * change[i]
                trial_beta, _, _ = split_residual(
                    T, P, feed, trial, aij, pure, trial_y, trial_x, residual
                )
                if (
                    0 < trial_beta < 1
                    and max_abs(residual) < error
                    and max_difference(trial_x, trial_y) > 0.25 * max_difference(x, y)
                ):
                    step = trial_step
        for i in range(COMPONENTS):
            log_k[i] += step * change[i]
            previous[i] = change[i]
    return beta, zv, zl, iteration, FLASH_LIMIT


@cuda_jit(device=True)
def stability_residual(
    T: float,
    P: float,
    log_w: FloatArray,
    potential: FloatArray,
    aij: FloatArray,
    pure: FloatArray,
    x: FloatArray,
    residual: FloatArray,
) -> None:
    """Write the normalised trial composition and log-mole stability residual."""
    for i in range(COMPONENTS):
        x[i] = math.exp(log_w[i])
    w_total = total(x)
    for i in range(COMPONENTS):
        x[i] /= w_total
    phase_into(T, P, x, aij, pure, 0, residual)
    for i in range(COMPONENTS):
        residual[i] = potential[i] - residual[i] - log_w[i]


@cuda_jit(device=True)
def stability_newton(
    T: float,
    P: float,
    x: FloatArray,
    potential: FloatArray,
    aij: FloatArray,
    pure: FloatArray,
    error: float,
    candidate: FloatArray,
    residual: FloatArray,
) -> bool:
    """Try a damped Newton correction using thread-local scratch.

    Return True when ``candidate`` holds an accepted composition with a
    smaller residual and a limited change from the current trial.
    """
    log_w = cuda.local.array(COMPONENTS, float64)
    base = cuda.local.array(COMPONENTS, float64)
    direction = cuda.local.array(COMPONENTS, float64)
    jacobian = cuda.local.array((COMPONENTS, COMPONENTS), float64)
    for i in range(COMPONENTS):
        log_w[i] = math.log(x[i])
    stability_residual(T, P, log_w, potential, aij, pure, candidate, base)
    for j in range(COMPONENTS):
        original = log_w[j]
        log_w[j] += 1e-6
        stability_residual(T, P, log_w, potential, aij, pure, candidate, residual)
        log_w[j] = original
        for i in range(COMPONENTS):
            jacobian[i, j] = (residual[i] - base[i]) * 1e6
    for i in range(COMPONENTS):
        direction[i] = -base[i]
    if not solve_pivoted(jacobian, direction):
        return False
    step = 1.0
    for _ in range(6):
        for i in range(COMPONENTS):
            candidate[i] = math.exp(log_w[i] + step * direction[i])
        w_total = total(candidate)
        for i in range(COMPONENTS):
            candidate[i] /= w_total
        phase_into(T, P, candidate, aij, pure, 0, residual)
        for i in range(COMPONENTS):
            residual[i] = math.exp(potential[i] - residual[i])
        w_total = total(residual)
        for i in range(COMPONENTS):
            residual[i] = residual[i] / w_total - candidate[i]
        if max_abs(residual) < 0.5 * error and max_difference(candidate, x) < 0.025:
            return True
        step *= 0.5
    return False


@cuda_jit(device=True)
def minimize_tpd(
    T: float,
    P: float,
    x: FloatArray,
    potential: FloatArray,
    aij: FloatArray,
    pure: FloatArray,
    gradient: FloatArray,
    direction: FloatArray,
    candidate: FloatArray,
) -> tuple[float, int, bool]:
    """Minimise tangent-plane distance by safeguarded descent.

    Update ``x`` in place and return distance, iteration count and convergence.
    """
    radius = 1.0
    for iteration in range(1, 6001):
        phase_into(T, P, x, aij, pure, 0, gradient)
        distance = 0.0
        for i in range(COMPONENTS):
            gradient[i] = math.log(x[i]) + gradient[i] - potential[i]
            distance += x[i] * gradient[i]
        upper = 50.0
        for i in range(COMPONENTS):
            direction[i] = x[i] * (distance - gradient[i])
            if direction[i] < 0:
                upper = min(upper, -0.95 * x[i] / direction[i])
        size = max_abs(direction)
        if size < 5e-11:
            return distance, iteration, True
        step = min(radius, upper)
        improved = False
        for _ in range(20):
            for i in range(COMPONENTS):
                candidate[i] = x[i] + step * direction[i]
            phase_into(T, P, candidate, aij, pure, 0, gradient)
            value = 0.0
            for i in range(COMPONENTS):
                value += candidate[i] * (
                    math.log(candidate[i]) + gradient[i] - potential[i]
                )
            if value < distance - 1e-15:
                for i in range(COMPONENTS):
                    x[i] = candidate[i]
                radius = min(50.0, step * 1.5)
                improved = True
                break
            step *= 0.5
        if not improved:
            return distance, iteration, size < 1e-6
    return distance, iteration, False


@cuda_jit(device=True)
def stability(
    T: float,
    P: float,
    potential: FloatArray,
    x: FloatArray,
    aij: FloatArray,
    pure: FloatArray,
) -> tuple[float, int, bool]:
    """Find a stationary tangent-plane distance from a trial composition.

    Update ``x`` in place and return distance, iteration count and convergence.
    A negative converged distance indicates instability.
    """
    previous = cuda.local.array(COMPONENTS, float64)
    change = cuda.local.array(COMPONENTS, float64)
    trial = cuda.local.array(COMPONENTS, float64)
    norm = total(x)
    for i in range(COMPONENTS):
        x[i] /= norm
        previous[i] = 0.0
    for iteration in range(1, 501):
        z, _, _ = phase_into(T, P, x, aij, pure, 0, trial)
        if not math.isfinite(z):
            return math.nan, iteration, False
        for i in range(COMPONENTS):
            trial[i] = math.exp(potential[i] - trial[i])
        norm = total(trial)
        for i in range(COMPONENTS):
            trial[i] /= norm
            change[i] = trial[i] - x[i]
        error = max_abs(change)
        if error < 5e-11:
            for i in range(COMPONENTS):
                x[i] = trial[i]
            return -math.log(norm), iteration, True
        step = 1.0
        if iteration % 5 == 0:
            step = extrapolation(change, previous)
            for i in range(COMPONENTS):
                if change[i] < 0:
                    step = min(step, -0.9 * x[i] / change[i])
        if iteration % 20 == 0 and error < 1e-3:
            if stability_newton(T, P, x, potential, aij, pure, error, trial, change):
                for i in range(COMPONENTS):
                    x[i] = trial[i]
                    previous[i] = 0.0
                continue
            # Newton used change as scratch. Reconstruct the substitution step.
            phase_into(T, P, x, aij, pure, 0, trial)
            for i in range(COMPONENTS):
                trial[i] = math.exp(potential[i] - trial[i])
            norm = total(trial)
            for i in range(COMPONENTS):
                change[i] = trial[i] / norm - x[i]
        for i in range(COMPONENTS):
            x[i] += step * change[i]
            previous[i] = change[i]
    distance, descent_iterations, done = minimize_tpd(
        T, P, x, potential, aij, pure, trial, change, previous
    )
    return distance, iteration + descent_iterations, done


@cuda_jit(device=True)
def store_split(
    state: int,
    beta: float,
    y: FloatArray,
    x: FloatArray,
    zv: float,
    zl: float,
    fraction: FloatArray,
    composition: FloatArray,
    roots: FloatArray,
    identity: Int8Array,
) -> None:
    """Write a split to the gas and oil slots in descending Z order."""
    if zv < zl:
        beta, y, x, zv, zl = 1 - beta, x, y, zl, zv
    fraction[0, state], fraction[1, state] = beta, 1 - beta
    roots[0, state], roots[1, state] = zv, zl
    identity[0, state], identity[1, state] = GAS, OIL
    for i in range(COMPONENTS):
        composition[0, i, state], composition[1, i, state] = y[i], x[i]


@cuda_jit(device=True)
def flash_state(
    state: int,
    T: float,
    P: float,
    feed: FloatArray,
    aij: FloatArray,
    pure: FloatArray,
    tc_extrema: Int32Array,
    fraction: FloatArray,
    composition: FloatArray,
    roots: FloatArray,
    identity: Int8Array,
) -> tuple[int, int, int]:
    """Solve equilibrium and write the active phase slots for one state.

    Try a Wilson K-value seed, then use stability trials as needed. Return
    the active phase count, total iterations and solver status.
    """
    potential = cuda.local.array(COMPONENTS, float64)
    z, _, b = phase_into(T, P, feed, aij, pure, 0, potential)
    if not math.isfinite(z):
        return 0, 0, INVALID_ROOT
    seed = cuda.local.array(COMPONENTS, float64)
    wilson = cuda.local.array(COMPONENTS, float64)
    y = cuda.local.array(COMPONENTS, float64)
    x = cuda.local.array(COMPONENTS, float64)
    trial = cuda.local.array(COMPONENTS, float64)
    for i in range(COMPONENTS):
        seed[i] = math.log(pure[i, PC] / P) + 5.373 * (1 + pure[i, OMEGA]) * (
            1 - pure[i, TC] / T
        )
        wilson[i] = math.exp(seed[i])
        potential[i] += math.log(feed[i])
    iterations = 0
    beta_seed = rachford_rice(feed, wilson)
    if 0 < beta_seed < 1:
        beta, zv, zl, elapsed, status = split(T, P, feed, seed, aij, pure, y, x)
        iterations += elapsed
        if status == OK:
            store_split(
                state, beta, y, x, zv, zl, fraction, composition, roots, identity
            )
            return 2, iterations, OK
    converged, unstable = True, False
    for i_trial in range(4):
        if i_trial == 0:
            for i in range(COMPONENTS):
                trial[i] = feed[i] / wilson[i]
        elif i_trial == 1:
            for i in range(COMPONENTS):
                trial[i] = feed[i] * wilson[i]
        else:
            for i in range(COMPONENTS):
                trial[i] = feed[i] * 0.01
            trial[tc_extrema[i_trial - 2]] += 0.99
        distance, elapsed, done = stability(T, P, potential, trial, aij, pure)
        iterations += elapsed
        converged = converged and done
        if distance < -1e-10 and done:
            unstable = True
            trial_z, _, _ = phase_into(T, P, trial, aij, pure, 0, seed)
            sign = 1 if trial_z > z else -1
            for scale in (1.0, 1.1, 0.9):
                for i in range(COMPONENTS):
                    seed[i] = math.log(trial[i] / feed[i]) * sign * scale
                beta, zv, zl, elapsed, status = split(T, P, feed, seed, aij, pure, y, x)
                iterations += elapsed
                if status == OK:
                    store_split(
                        state,
                        beta,
                        y,
                        x,
                        zv,
                        zl,
                        fraction,
                        composition,
                        roots,
                        identity,
                    )
                    return 2, iterations, OK
    if unstable or not converged:
        return 0, iterations, FLASH_LIMIT if unstable else STABILITY_LIMIT
    fraction[0, state] = 1.0
    roots[0, state] = z
    identity[0, state] = GAS if z * R * T / P > 1.75 * b else OIL
    for i in range(COMPONENTS):
        composition[0, i, state] = feed[i]
    return 1, iterations, OK


def _build_flash_kernel(specification: KernelSpecification) -> CudaKernel:
    """Build the cached grid kernel for the fixed component count."""

    @cuda_jit(fastmath=False, cache=True)
    def flash_kernel(
        T: FloatArray,
        P: FloatArray,
        matrix_indices: Int32Array,
        attraction: FloatArray,
        feed: FloatArray,
        pure: FloatArray,
        tc_extrema: Int32Array,
        count: Int8Array,
        fraction: FloatArray,
        composition: FloatArray,
        roots: FloatArray,
        identity: Int8Array,
        iterations: Int32Array,
        status: Int8Array,
    ) -> None:
        """Initialise phase slots and flash one state per thread."""
        state = cuda.grid(1)
        if state >= T.size:
            return
        for slot in range(2):
            fraction[slot, state] = 0.0
            roots[slot, state] = math.nan
            identity[slot, state] = -1
            for i in range(specification[0]):
                composition[slot, i, state] = math.nan
        count[state], iterations[state], status[state] = flash_state(
            state,
            T[state],
            P[state],
            feed,
            attraction[matrix_indices[state], 0],
            pure,
            tc_extrema,
            fraction,
            composition,
            roots,
            identity,
        )

    return flash_kernel


flash_kernel = _build_flash_kernel(kernel_specification(COMPONENTS))
