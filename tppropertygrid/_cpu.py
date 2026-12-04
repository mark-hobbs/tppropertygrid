"""Compiled serial and parallel CPU execution for TP batches."""

from typing import Unpack

import numpy as np
from numba import prange
from numpy.typing import NDArray

from ._numba import njit
from ._status import GAS, NONFINITE_PROPERTY, OK
from ._typing import FloatArray, IndexArray, Int8Array, Int32Array
from .model import Model
from .physicalproperties.methods.commonphasephysicalproperties.pfct import pfct
from .physicalproperties.system import phase_diffusion
from .results import FlashedStates, PhaseArrays, PropertyArrays
from .thermo.mixingrule import attraction
from .thermo.phase import phase_caloric
from .thermodynamicoperations.flashops.tp_flash import flash

EquilibriumArrays = tuple[Unpack[PhaseArrays], Int32Array, Int8Array]
PhaseData = tuple[int, FloatArray, FloatArray, FloatArray, Int8Array, int]
PropertyBatch = tuple[
    FloatArray, Int8Array, FloatArray, FloatArray, FloatArray, FloatArray
]


class CpuBackend:
    """Run the TP solver with serial or threaded Numba dispatchers.

    Parameters
    ----------
    parallel : bool, optional
        Use Numba threads across independent states if true.
    """

    def __init__(self, *, parallel: bool = False) -> None:
        self._flash = _parallel_flash if parallel else _serial_flash
        self._properties = _parallel_properties if parallel else _serial_properties

    def flash(
        self,
        model: Model,
        temperature: NDArray[np.float64],
        pressure: NDArray[np.float64],
    ) -> FlashedStates:
        """Solve the batch and retain its equilibrium for property evaluation.

        Prepare attraction matrices once per distinct temperature. Property
        evaluation starts on demand and is cached for subsequent reads.
        """
        t_flat, p_flat = temperature.ravel(), pressure.ravel()
        temperatures, inverse = np.unique(t_flat, return_inverse=True)
        matrices = _temperature_terms(temperatures, model.pure, model.interaction)
        equilibrium = self._flash(
            t_flat, p_flat, matrices, inverse, model.feed, model.pure
        )

        properties: PropertyBatch | None = None

        def init_properties(*, diagnostics: bool) -> PropertyArrays:
            """Cache mixture properties and return the requested arrays."""
            nonlocal properties
            if properties is None:
                properties = self._properties(
                    t_flat,
                    p_flat,
                    matrices,
                    inverse,
                    equilibrium,
                    model.pure,
                    model.cp,
                    model.csp,
                    model.methane,
                    model.methane_cp,
                    model.correlations,
                    model.diffusion,
                )
            values, status, kinematic, diffusion, slots, contributions = properties
            if diagnostics:
                return (
                    values,
                    *equilibrium[:6],
                    status,
                    kinematic,
                    diffusion,
                    slots,
                    contributions,
                )
            return contributions, status

        return FlashedStates(
            temperature, pressure, lambda: equilibrium[:5], init_properties
        )


@njit(cache=True)
def contribution(values: FloatArray, count: int) -> float:
    """Apply the Java benchmark weights and add the active phase count."""
    total: float = (
        0.001 * values[0]
        + 0.001 * values[1]
        + values[2]
        + values[3]
        + values[4]
        + values[5]
        + 0.001 * values[6]
        + count
    )
    return total


@njit(error_model="numpy")
def evaluate_properties(
    T: float,
    P: float,
    matrices: FloatArray,
    pure: FloatArray,
    cp: FloatArray,
    csp: FloatArray,
    methane: FloatArray,
    methane_cp: FloatArray,
    correlations: FloatArray,
    diffusion: FloatArray,
    phase_data: PhaseData,
) -> tuple[FloatArray, int, FloatArray, FloatArray, FloatArray]:
    """Assemble mixture properties for one solved state.

    Use corrected volume fractions for density and mole fractions for the
    remaining aggregation. Convert molar enthalpy, entropy and heat capacity
    to the benchmark's mass-specific units.

    Returns
    -------
    tuple
        Seven mixture properties in benchmark column order, status and
        per-slot arrays for kinematic viscosity, diffusion sum and surface
        tension storage.
    """
    count, beta, x, z, identities, status = phase_data
    result = np.full(7, np.nan)
    kinematic = np.full(2, np.nan)
    diffusion_sum = np.full(2, np.nan)
    surface_tension_slots = np.full(2, np.nan)
    surface_tension_slots[:count] = 0.0
    if status != OK:
        return result, status, kinematic, diffusion_sum, surface_tension_slots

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
    return values, status, kinematic, diffusion_sum, surface_tension_slots


def _flash_batch(
    T: FloatArray,
    P: FloatArray,
    matrices: FloatArray,
    matrix_indices: IndexArray,
    feed: FloatArray,
    pure: FloatArray,
) -> EquilibriumArrays:
    """Solve flattened states using each state's indexed attraction matrix."""
    size = T.size
    counts = np.empty(size, dtype=np.int8)
    beta = np.empty((size, 2))
    x = np.empty((size, 2, feed.size))
    z = np.empty((size, 2))
    labels = np.empty((size, 2), dtype=np.int8)
    iterations = np.empty(size, dtype=np.int32)
    status = np.empty(size, dtype=np.int8)
    for i in prange(size):
        counts[i], beta[i], x[i], z[i], labels[i], iterations[i], status[i] = flash(
            T[i], P[i], feed, matrices[matrix_indices[i], 0], pure
        )
    return counts, beta, x, z, labels, iterations, status


def _properties_batch(
    T: FloatArray,
    P: FloatArray,
    matrices: FloatArray,
    matrix_indices: IndexArray,
    equilibrium: EquilibriumArrays,
    pure: FloatArray,
    cp: FloatArray,
    csp: FloatArray,
    methane: FloatArray,
    methane_cp: FloatArray,
    correlations: FloatArray,
    diffusion: FloatArray,
) -> PropertyBatch:
    """Evaluate properties and checksum contributions for flattened equilibria."""
    size = T.size
    counts, beta, x, z, labels, _, flash_status = equilibrium
    values = np.empty((size, 7))
    status = np.empty(size, dtype=np.int8)
    kinematic = np.empty((size, 2))
    diffusion_sum = np.empty((size, 2))
    slots = np.empty((size, 2))
    contributions = np.empty(size)
    for i in prange(size):
        (
            values[i],
            status[i],
            kinematic[i],
            diffusion_sum[i],
            slots[i],
        ) = evaluate_properties(
            T[i],
            P[i],
            matrices[matrix_indices[i]],
            pure,
            cp,
            csp,
            methane,
            methane_cp,
            correlations,
            diffusion,
            (counts[i], beta[i], x[i], z[i], labels[i], flash_status[i]),
        )
        contributions[i] = contribution(values[i], counts[i])
    return values, status, kinematic, diffusion_sum, slots, contributions


# A shared disk cache could load a dispatcher with the other scheduling policy.
_serial_flash = njit(_flash_batch)
_parallel_flash = njit(parallel=True)(_flash_batch)
_serial_properties = njit(_properties_batch)
_parallel_properties = njit(parallel=True)(_properties_batch)


@njit
def _temperature_terms(
    temperatures: FloatArray, pure: FloatArray, interaction: FloatArray
) -> FloatArray:
    """Build attraction matrices and their derivatives for each unique temperature."""
    n = pure.shape[0]
    matrices = np.empty((len(temperatures), 3, n, n))
    for i in range(len(temperatures)):
        matrices[i] = attraction(temperatures[i], pure, interaction)
    return matrices
