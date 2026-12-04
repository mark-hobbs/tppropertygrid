"""CUDA kernels for temperature terms, phase properties and mixture assembly."""

import math

from numba import cuda, float64

from .._status import GAS, NONFINITE_PROPERTY, OK
from .._typing import FloatArray, Int8Array, Int32Array
from ..model import A, ALPHA_M, TC
from .cache import KernelSpecification, kernel_specification
from .equations import (
    CudaKernel,
    cuda_jit,
    gas_binary_diffusion,
    liquid_binary_diffusion,
    liquid_diffusion_inputs,
    pfct,
    phase_caloric,
    pure_viscosity,
)
from .flash import COMPONENTS

# A phase record holds the inputs needed by mixture assembly. Its layout keeps
# adjacent states contiguous for every field.
VOLUME, MASS, DENSITY, ENTHALPY, ENTROPY, CP, VISCOSITY, CONDUCTIVITY, SOUND = range(9)


def _build_temperature_kernel(specification: KernelSpecification) -> CudaKernel:
    """Build a cached kernel for the attraction matrix and its derivatives."""

    @cuda_jit(fastmath=False, cache=True)
    def temperature_kernel(
        temperatures: FloatArray,
        pure: FloatArray,
        interaction: FloatArray,
        matrices: FloatArray,
    ) -> None:
        """Write one component pair's attraction terms per temperature and thread."""
        pair = cuda.grid(1)
        pairs = specification[0] * specification[0]
        row = pair // pairs
        if row >= temperatures.size:
            return
        i = (pair % pairs) // specification[0]
        j = pair % specification[0]
        t = temperatures[row]
        si = math.sqrt(pure[i, A])
        sj = math.sqrt(pure[j, A])
        ci = si * pure[i, ALPHA_M] * math.sqrt(t / pure[i, TC])
        cj = sj * pure[j, ALPHA_M] * math.sqrt(t / pure[j, TC])
        ai, aj = si * (1 + pure[i, ALPHA_M]) - ci, sj * (1 + pure[j, ALPHA_M]) - cj
        at_i, at_j = -0.5 * ci / t, -0.5 * cj / t
        att_i, att_j = 0.25 * ci / (t * t), 0.25 * cj / (t * t)
        factor = interaction[i, j]
        matrices[row, 0, i, j] = factor * ai * aj
        matrices[row, 1, i, j] = factor * (at_i * aj + ai * at_j)
        matrices[row, 2, i, j] = factor * (att_i * aj + ai * att_j + 2 * at_i * at_j)

    return temperature_kernel


temperature_kernel = _build_temperature_kernel(kernel_specification(COMPONENTS))


@cuda_jit(device=True)
def diffusion_total(
    T: float,
    P: float,
    x: FloatArray,
    gas: bool,
    pure: FloatArray,
    diffusion_parameters: FloatArray,
    viscosity: float,
) -> float:
    """Sum all Maxwell–Stefan diffusion coefficients for one phase.

    Evaluate each symmetric pair once, doubling off-diagonal terms so the
    sum matches the full matrix.
    """
    total = 0.0
    if gas:
        numerator = 2.66e-7 * T**1.5
        for i in range(COMPONENTS):
            # PFCT initializes pure-component viscosities for every active phase.
            if not math.isfinite(pure_viscosity(T, P, pure[i])):
                return math.nan
            for j in range(i, COMPONENTS):
                value = gas_binary_diffusion(
                    T,
                    P,
                    numerator,
                    diffusion_parameters[0, i, j],
                    diffusion_parameters[1, i, j],
                )
                total += value if i == j else 2 * value
    else:
        volumes = cuda.local.array(COMPONENTS, float64)
        solvent = cuda.local.array(COMPONENTS, float64)
        for i in range(COMPONENTS):
            pure_mu = pure_viscosity(T, P, pure[i])
            volumes[i], solvent[i] = liquid_diffusion_inputs(
                T, pure[i], pure_mu, viscosity
            )
        for i in range(COMPONENTS):
            total += volumes[i] * solvent[i]
            for j in range(i + 1, COMPONENTS):
                weight = 0.5 * (1 + x[j] - x[i])
                total += 2 * liquid_binary_diffusion(
                    weight, volumes[i] * solvent[j], volumes[j] * solvent[i]
                )
    return total


def _build_properties_kernel(specification: KernelSpecification) -> CudaKernel:
    """Build a cached CUDA kernel for per-phase caloric and transport properties."""

    @cuda_jit(fastmath=False, cache=True)
    def properties_kernel(
        T: FloatArray,
        P: FloatArray,
        matrix_index: Int32Array,
        matrices: FloatArray,
        pure: FloatArray,
        cp: FloatArray,
        csp: FloatArray,
        methane: FloatArray,
        methane_cp: FloatArray,
        correlations: FloatArray,
        diffusion: FloatArray,
        count: Int8Array,
        composition: FloatArray,
        roots: FloatArray,
        identity: Int8Array,
        status: Int8Array,
        phase_record: FloatArray,
        kinematic: FloatArray,
        diffusion_sum: FloatArray,
    ) -> None:
        """Evaluate one phase slot per thread and write state-contiguous records.

        Inactive and failed slots receive NaN auxiliary values.
        """
        lane = cuda.grid(1)
        slot = lane // T.size
        if slot >= 2:
            return
        state = lane % T.size
        if slot >= count[state] or status[state] != OK:
            kinematic[slot, state] = math.nan
            diffusion_sum[slot, state] = math.nan
            return

        t, p = T[state], P[state]
        x = cuda.local.array(COMPONENTS, float64)
        for i in range(specification[0]):
            x[i] = composition[slot, i, state]
        v, _, _, _, _, _, _, mm, rho, h, s, cp_phase, _, cp0, speed = phase_caloric(
            t,
            p,
            x,
            matrices[matrix_index[state]],
            pure,
            cp,
            roots[slot, state],
        )
        mu, conductivity, _, _, _, _, _, _ = pfct(
            t, p, x, pure, cp0, csp, methane, methane_cp, correlations
        )
        diffusion_sum[slot, state] = diffusion_total(
            t, p, x, identity[slot, state] == GAS, pure, diffusion, mu
        )
        kinematic[slot, state] = mu * v / (mm * 1e5)
        phase_record[slot, VOLUME, state] = v
        phase_record[slot, MASS, state] = mm
        phase_record[slot, DENSITY, state] = rho
        phase_record[slot, ENTHALPY, state] = h
        phase_record[slot, ENTROPY, state] = s
        phase_record[slot, CP, state] = cp_phase
        phase_record[slot, VISCOSITY, state] = mu
        phase_record[slot, CONDUCTIVITY, state] = conductivity
        phase_record[slot, SOUND, state] = speed

    return properties_kernel


properties_kernel = _build_properties_kernel(kernel_specification(COMPONENTS))


def _build_mixture_kernel(specification: KernelSpecification) -> CudaKernel:
    """Build a cached CUDA kernel for mixture properties and checksum terms."""

    @cuda_jit(fastmath=False, cache=True)
    def mixture_kernel(
        count: Int8Array,
        fraction: FloatArray,
        phase_record: FloatArray,
        kinematic: FloatArray,
        diffusion_sum: FloatArray,
        status: Int8Array,
        values: FloatArray,
        slots: FloatArray,
        contributions: FloatArray,
    ) -> None:
        """Combine phase records and set the property status for one state per thread.

        Write the seven mixture properties, surface-tension storage and checksum
        contribution to the output buffers.
        """
        state = cuda.grid(1)
        if state >= count.size:
            return
        n = count[state]
        slots[0, state] = 0.0 if n else math.nan
        slots[1, state] = 0.0 if n == 2 else math.nan
        if status[state] != OK:
            for field in range(specification[0]):
                values[field, state] = math.nan
            contributions[state] = math.nan
            return

        mass, corrected_volume, eos_volume = 0.0, 0.0, 0.0
        for slot in range(n):
            weight = fraction[slot, state]
            mm = phase_record[slot, MASS, state]
            mass += weight * mm
            corrected_volume += weight * mm / phase_record[slot, DENSITY, state]
            eos_volume += weight * phase_record[slot, VOLUME, state] * 1e-5
        for field in range(specification[0]):
            values[field, state] = 0.0
        for slot in range(n):
            weight = fraction[slot, state]
            density = phase_record[slot, DENSITY, state]
            mm = phase_record[slot, MASS, state]
            corrected_fraction = (
                weight * mm / density / corrected_volume
                if corrected_volume != 0
                else math.nan
            )
            if not math.isfinite(corrected_fraction):
                volume = phase_record[slot, VOLUME, state] * 1e-5
                corrected_fraction = (
                    weight * volume / eos_volume if eos_volume > 0 else 0
                )
            values[0, state] += corrected_fraction * density
            for field in range(1, 7):
                values[field, state] += weight * phase_record[slot, field + 2, state]
            if not (
                math.isfinite(kinematic[slot, state])
                and math.isfinite(diffusion_sum[slot, state])
            ):
                status[state] = NONFINITE_PROPERTY
        for field in range(1, 4):
            values[field, state] /= mass * 1000
        values[4, state] *= 1000
        for field in range(specification[0]):
            if not math.isfinite(values[field, state]):
                status[state] = NONFINITE_PROPERTY
        contributions[state] = (
            0.001 * values[0, state]
            + 0.001 * values[1, state]
            + values[2, state]
            + values[3, state]
            + values[4, state]
            + values[5, state]
            + 0.001 * values[6, state]
            + n
        )

    return mixture_kernel


mixture_kernel = _build_mixture_kernel(kernel_specification(7))
