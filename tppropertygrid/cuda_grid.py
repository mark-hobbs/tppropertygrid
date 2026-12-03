"""Full CUDA grid for the dry 20-component Peng–Robinson benchmark."""

import math
from typing import Literal, overload

import numpy as np
from numba import cuda, float64
from numpy.typing import NDArray

from ._typing import FloatArray, Int8Array, Int32Array
from .cuda_cache import KernelSpecification, kernel_specification
from .cuda_flash import COMPONENTS, flash_kernel
from .cuda_math import (
    CudaKernel,
    cuda_jit,
    gas_binary_diffusion,
    liquid_binary_diffusion,
    liquid_diffusion_inputs,
    pfct,
    phase_caloric,
    pure_viscosity,
)
from .flash import GAS, NONFINITE_PROPERTY, OK
from .model import A, ALPHA_M, TC, Model
from .results import (
    ChecksumArrays,
    DiagnosticArrays,
    FlashedStates,
    PhaseArrays,
    PhaseReader,
    PropertyArrays,
    PropertyReader,
)

CudaTimings = dict[str, float]

# A phase record holds the inputs needed by mixture assembly. Its layout keeps
# adjacent states contiguous for every field.
VOLUME, MASS, DENSITY, ENTHALPY, ENTROPY, CP, VISCOSITY, CONDUCTIVITY, SOUND = range(9)


def _build_temperature_kernel(specification: KernelSpecification) -> CudaKernel:
    @cuda_jit(fastmath=False, cache=True)
    def temperature_kernel(
        temperatures: FloatArray,
        pure: FloatArray,
        interaction: FloatArray,
        matrices: FloatArray,
    ) -> None:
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
    """Evaluate all binary pairs and use symmetry to stream the matrix sum."""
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


class CudaBackend:
    def flash(
        self,
        model: Model,
        temperature: NDArray[np.float64],
        pressure: NDArray[np.float64],
    ) -> FlashedStates:
        read_phases, init_properties = _flash_cuda(
            temperature.ravel(), pressure.ravel(), model
        )
        return FlashedStates(temperature, pressure, read_phases, init_properties)


@overload
def run_cuda(
    t: FloatArray,
    p: FloatArray,
    model: Model,
    *,
    diagnostics: Literal[False],
    threads: int = 64,
    timings: CudaTimings | None = None,
) -> ChecksumArrays: ...


@overload
def run_cuda(
    t: FloatArray,
    p: FloatArray,
    model: Model,
    *,
    diagnostics: Literal[True],
    threads: int = 64,
    timings: CudaTimings | None = None,
) -> DiagnosticArrays: ...


@overload
def run_cuda(
    t: FloatArray,
    p: FloatArray,
    model: Model,
    *,
    diagnostics: bool,
    threads: int = 64,
    timings: CudaTimings | None = None,
) -> PropertyArrays: ...


def run_cuda(
    t: FloatArray,
    p: FloatArray,
    model: Model,
    *,
    diagnostics: bool,
    threads: int = 64,
    timings: CudaTimings | None = None,
) -> PropertyArrays:
    """Return host arrays or just the contribution/status vectors for a checksum call."""
    _, init_properties = _flash_cuda(t, p, model, threads=threads, timings=timings)
    return init_properties(diagnostics=diagnostics)


def _flash_cuda(
    t: FloatArray,
    p: FloatArray,
    model: Model,
    *,
    threads: int = 64,
    timings: CudaTimings | None = None,
) -> tuple[PhaseReader, PropertyReader]:
    if model.feed.size != COMPONENTS:
        raise ValueError(
            f"The CUDA grid requires a {COMPONENTS}-component classic PR model"
        )
    size = t.size
    if size == 0:
        z = np.empty((0, 2), dtype=np.float64)
        labels = np.empty((0, 2), dtype=np.int8)
        count = np.empty(0, dtype=np.int8)
        contributions = np.empty(0, dtype=np.float64)
        phases = count, z.copy(), np.empty((0, 2, COMPONENTS)), z, labels

        def init_empty_properties(*, diagnostics: bool) -> PropertyArrays:
            if diagnostics:
                return (
                    np.empty((0, 7)),
                    *phases,
                    np.empty(0, dtype=np.int32),
                    count.copy(),
                    z.copy(),
                    z.copy(),
                    z.copy(),
                    contributions,
                )
            return contributions, count

        return lambda: phases, init_empty_properties
    if not cuda.is_available():
        raise RuntimeError("The CUDA TP grid requires an accessible CUDA device")

    def blocks(work: int) -> int:
        return (work + threads - 1) // threads

    events = []

    def record() -> None:
        if timings is not None:
            event = cuda.event()
            event.record()
            events.append(event)

    temperatures, inverse = np.unique(t, return_inverse=True)
    tc_extrema = np.array(
        [np.argmax(model.pure[:, TC]), np.argmin(model.pure[:, TC])], dtype=np.int32
    )
    d = cuda.to_device
    array = cuda.device_array
    record()
    td, pd = d(t), d(p)
    unique_t, matrix_index = d(temperatures), d(inverse.astype(np.int32))
    feed, pure, interaction = d(model.feed), d(model.pure), d(model.interaction)
    cp, csp, methane, methane_cp = (
        d(model.cp),
        d(model.csp),
        d(model.methane),
        d(model.methane_cp),
    )
    correlations, diffusion, extrema = (
        d(model.correlations),
        d(model.diffusion),
        d(tc_extrema),
    )
    record()
    matrices = array((temperatures.size, 3, COMPONENTS, COMPONENTS), np.float64)
    count, iterations, status = (
        array(size, np.int8),
        array(size, np.int32),
        array(size, np.int8),
    )
    fraction, roots, identity = (
        array((2, size), np.float64),
        array((2, size), np.float64),
        array((2, size), np.int8),
    )
    composition = array((2, COMPONENTS, size), np.float64)
    stage = array((2, 9, size), np.float64)
    kinematic, diffusion_sum, slots = (array((2, size), np.float64) for _ in range(3))
    values, contributions = array((7, size), np.float64), array(size, np.float64)

    record()
    temperature_kernel[blocks(temperatures.size * COMPONENTS**2), threads](
        unique_t, pure, interaction, matrices
    )
    record()
    flash_kernel[blocks(size), threads](
        td,
        pd,
        matrix_index,
        matrices,
        feed,
        pure,
        extrema,
        count,
        fraction,
        composition,
        roots,
        identity,
        iterations,
        status,
    )
    record()

    def read_phases() -> PhaseArrays:
        return (
            count.copy_to_host(),
            fraction.copy_to_host().T,
            composition.copy_to_host().transpose(2, 0, 1),
            roots.copy_to_host().T,
            identity.copy_to_host().T,
        )

    properties_ready = False

    def init_properties(*, diagnostics: bool) -> PropertyArrays:
        nonlocal properties_ready
        if not properties_ready:
            properties_kernel[blocks(2 * size), threads](
                td,
                pd,
                matrix_index,
                matrices,
                pure,
                cp,
                csp,
                methane,
                methane_cp,
                correlations,
                diffusion,
                count,
                composition,
                roots,
                identity,
                status,
                stage,
                kinematic,
                diffusion_sum,
            )
            record()
            mixture_kernel[blocks(size), threads](
                count,
                fraction,
                stage,
                kinematic,
                diffusion_sum,
                status,
                values,
                slots,
                contributions,
            )
            record()
            properties_ready = True
        out: PropertyArrays
        if diagnostics:
            out = (
                values.copy_to_host().T,
                *read_phases(),
                iterations.copy_to_host(),
                status.copy_to_host(),
                kinematic.copy_to_host().T,
                diffusion_sum.copy_to_host().T,
                slots.copy_to_host().T,
                contributions.copy_to_host(),
            )
        else:
            out = contributions.copy_to_host(), status.copy_to_host()
        record()
        if timings is not None:
            events[-1].synchronize()
            stages = (
                "upload",
                "allocate",
                "temperature",
                "flash",
                "properties",
                "mixture",
                "readback",
            )
            timings.update(
                {
                    name: cuda.event_elapsed_time(events[i], events[i + 1])
                    for i, name in enumerate(stages)
                }
            )
            buffers = (
                td,
                pd,
                unique_t,
                matrix_index,
                feed,
                pure,
                interaction,
                cp,
                csp,
                methane,
                methane_cp,
                correlations,
                diffusion,
                extrema,
                matrices,
                count,
                iterations,
                status,
                fraction,
                roots,
                identity,
                composition,
                stage,
                kinematic,
                diffusion_sum,
                slots,
                values,
                contributions,
            )
            timings["explicit_device_bytes"] = sum(buffer.nbytes for buffer in buffers)
            timings["upload_bytes"] = sum(buffer.nbytes for buffer in buffers[:14])
            timings["readback_bytes"] = sum(buffer.nbytes for buffer in out)
        return out

    return read_phases, init_properties
