"""Launch the CUDA TP grid and read back phase and property arrays."""

from typing import Literal, overload

import numpy as np
from numba import cuda
from numpy.typing import NDArray

from .._typing import FloatArray
from ..model import TC, Model
from ..results import (
    ChecksumArrays,
    DiagnosticArrays,
    FlashedStates,
    PhaseArrays,
    PhaseReader,
    PropertyArrays,
    PropertyReader,
)
from .flash import COMPONENTS, flash_kernel
from .grid_kernels import mixture_kernel, properties_kernel, temperature_kernel

CudaTimings = dict[str, float]


class CudaBackend:
    """Run independent TP flashes on CUDA and defer host readback until needed."""

    def flash(
        self,
        model: Model,
        temperature: NDArray[np.float64],
        pressure: NDArray[np.float64],
    ) -> FlashedStates:
        """Launch equilibrium calculations for same-shaped K and bar absolute arrays."""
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
    """Run the CUDA grid and copy results back to the host.

    Parameters
    ----------
    t, p : ndarray
        Flat, aligned arrays of temperatures in K and absolute pressures in bar.
    model : Model
        Classic Peng–Robinson model with 20 components.
    diagnostics : bool
        Read all property and phase arrays when true.
    threads : int, optional
        CUDA threads per block.
    timings : dict, optional
        Collect CUDA event intervals in milliseconds and transfer and buffer
        sizes in bytes.

    Returns
    -------
    tuple of ndarray
        Full diagnostics or per-state contributions and status codes.
    """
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
    """Launch temperature preparation and flash, keeping the results on device.

    Return callbacks for reading equilibrium and evaluating properties on demand.
    An empty batch supplies empty host arrays without launching CUDA work.
    """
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
            """Return empty host arrays in the requested result layout."""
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
        """Round a work-item count up to whole thread blocks."""
        return (work + threads - 1) // threads

    events = []

    def record() -> None:
        """Record a CUDA event when stage timing is enabled."""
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
        """Copy phase data to the host with the state axis first."""
        return (
            count.copy_to_host(),
            fraction.copy_to_host().T,
            composition.copy_to_host().transpose(2, 0, 1),
            roots.copy_to_host().T,
            identity.copy_to_host().T,
        )

    properties_ready = False

    def init_properties(*, diagnostics: bool) -> PropertyArrays:
        """Launch properties once and copy the requested result arrays to the host."""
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
