"""Compiled serial and parallel CPU execution for TP batches."""

import numpy as np
from numba import njit, prange

from .eos import attraction, phase_caloric
from .flash import GAS, NONFINITE_PROPERTY, OK, flash
from .physicalproperties import pfct, phase_diffusion
from .results import BatchResult


class CpuBackend:
    def __init__(self, *, parallel=False):
        self._run = _parallel_batch if parallel else _serial_batch

    def evaluate(self, model, temperature, pressure):
        t_flat, p_flat = temperature.ravel(), pressure.ravel()
        temperatures, inverse = np.unique(t_flat, return_inverse=True)
        matrices = _temperature_terms(temperatures, model.pure, model.interaction)
        arrays = self._run(
            t_flat,
            p_flat,
            matrices,
            inverse,
            model.feed,
            model.pure,
            model.cp,
            model.csp,
            model.methane,
            model.methane_cp,
            model.correlations,
            model.diffusion,
        )
        return BatchResult._from_flat_arrays(temperature, pressure, arrays)

    def checksum_inputs(self, model, temperature, pressure):
        result = self.evaluate(model, temperature, pressure)
        return result.contributions, result.status


@njit(cache=True)
def contribution(values, count):
    return (
        0.001 * values[0]
        + 0.001 * values[1]
        + values[2]
        + values[3]
        + values[4]
        + values[5]
        + 0.001 * values[6]
        + count
    )


@njit(error_model="numpy")
def evaluate(
    T, P, feed, matrices, pure, cp, csp, methane, methane_cp, correlations, diffusion
):
    count, beta, x, z, identities, iterations, status = flash(
        T, P, feed, matrices[0], pure
    )
    result = np.full(7, np.nan)
    kinematic = np.full(2, np.nan)
    diffusion_sum = np.full(2, np.nan)
    surface_tension_slots = np.full(2, np.nan)
    surface_tension_slots[:count] = 0.0
    if status != OK:
        return (
            result,
            count,
            beta,
            x,
            z,
            identities,
            iterations,
            status,
            kinematic,
            diffusion_sum,
            surface_tension_slots,
        )

    values = np.zeros(7)
    uncorrected_volumes = np.zeros(count)
    corrected_volumes = np.zeros(count)
    densities = np.zeros(count)
    mass = 0.0
    for i in range(count):
        v, _, _, _, _, _, _, mm, rho, h, s, cp_phase, _, cp0, speed = phase_caloric(
            T, P, x[i], matrices, pure, cp, z[i]
        )
        mu, conductivity, _, _, _, _, _, _ = pfct(
            T, P, x[i], pure, cp0, csp, methane, methane_cp, correlations
        )
        coefficients, _ = phase_diffusion(
            T, P, x[i], identities[i] == GAS, pure, diffusion, mu
        )
        diffusion_sum[i] = np.sum(coefficients)
        kinematic[i] = mu * v / (mm * 1e5)
        densities[i] = rho
        uncorrected_volumes[i] = beta[i] * v * 1e-5
        corrected_volumes[i] = beta[i] * mm / rho
        mass += beta[i] * mm
        values[1] += beta[i] * h
        values[2] += beta[i] * s
        values[3] += beta[i] * cp_phase
        values[4] += beta[i] * mu
        values[5] += beta[i] * conductivity
        values[6] += beta[i] * speed
        if not (np.isfinite(diffusion_sum[i]) and np.isfinite(kinematic[i])):
            status = NONFINITE_PROPERTY
    total_volume = np.sum(corrected_volumes)
    for i in range(count):
        fraction = corrected_volumes[i] / total_volume if total_volume != 0 else np.nan
        if not np.isfinite(fraction):
            eos_volume = np.sum(uncorrected_volumes)
            fraction = uncorrected_volumes[i] / eos_volume if eos_volume > 0 else 0
        values[0] += fraction * densities[i]
    values[1:4] /= mass * 1000
    values[4] *= 1000
    if not np.all(np.isfinite(values)):
        status = NONFINITE_PROPERTY
    return (
        values,
        count,
        beta,
        x,
        z,
        identities,
        iterations,
        status,
        kinematic,
        diffusion_sum,
        surface_tension_slots,
    )


def _batch(
    T,
    P,
    matrices,
    matrix_indices,
    feed,
    pure,
    cp,
    csp,
    methane,
    methane_cp,
    correlations,
    diffusion,
):
    size = T.size
    values = np.empty((size, 7))
    counts = np.empty(size, dtype=np.int8)
    beta = np.empty((size, 2))
    x = np.empty((size, 2, feed.size))
    z = np.empty((size, 2))
    labels = np.empty((size, 2), dtype=np.int8)
    iterations = np.empty(size, dtype=np.int32)
    status = np.empty(size, dtype=np.int8)
    kinematic = np.empty((size, 2))
    diffusion_sum = np.empty((size, 2))
    slots = np.empty((size, 2))
    contributions = np.empty(size)
    for i in prange(size):
        (
            values[i],
            counts[i],
            beta[i],
            x[i],
            z[i],
            labels[i],
            iterations[i],
            status[i],
            kinematic[i],
            diffusion_sum[i],
            slots[i],
        ) = evaluate(
            T[i],
            P[i],
            feed,
            matrices[matrix_indices[i]],
            pure,
            cp,
            csp,
            methane,
            methane_cp,
            correlations,
            diffusion,
        )
        contributions[i] = contribution(values[i], counts[i])
    return (
        values,
        counts,
        beta,
        x,
        z,
        labels,
        iterations,
        status,
        kinematic,
        diffusion_sum,
        slots,
        contributions,
    )


# The same Python function produces two dispatchers. A shared disk cache would
# let one specialization load the other's compiled scheduling policy.
_serial_batch = njit(_batch)
_parallel_batch = njit(parallel=True)(_batch)


@njit
def _temperature_terms(temperatures, pure, interaction):
    n = pure.shape[0]
    matrices = np.empty((len(temperatures), 3, n, n))
    for i in range(len(temperatures)):
        matrices[i] = attraction(temperatures[i], pure, interaction)
    return matrices
