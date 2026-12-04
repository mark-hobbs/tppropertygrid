"""Compile shared scalar equations for use inside CUDA kernels.

Numba's CPU dispatchers expose their original Python bodies. This module
recompiles those bodies for the GPU and binds each dependency to its CUDA
version, so both backends can use the same equations.
"""

from collections.abc import Callable
from types import FunctionType
from typing import Literal, ParamSpec, Protocol, TypeVar, cast, overload

from numba import cuda

from .._numba import CompiledFunction
from ..physicalproperties.methods.commonphasephysicalproperties import (
    pfct as pfct_source,
)
from ..physicalproperties.methods.gasphysicalproperties import (
    diffusivity as gas_diffusion,
)
from ..physicalproperties.methods.liquidphysicalproperties import (
    diffusivity as liquid_diffusion,
    viscosity as liquid_viscosity,
)
from ..thermo import phase as phase_eos

_P = ParamSpec("_P")
_R = TypeVar("_R", covariant=True)


class CudaKernel(Protocol):
    """Describe the launch and resource queries used on Numba CUDA kernels.

    This protocol lets type checkers recognise a launch such as
    ``kernel[blocks, threads](*args)`` and resource queries on compiled
    specialisations.
    """

    def __getitem__(self, launch: tuple[int, int]) -> Callable[..., None]:
        """Configure a launch with the number of blocks and threads per block."""
        ...

    def get_regs_per_thread(self) -> dict[tuple[object, ...], int]:
        """Return register counts per thread, keyed by compiled argument signature."""
        ...

    def get_local_mem_per_thread(self) -> dict[tuple[object, ...], int]:
        """Return local memory in bytes per thread, keyed by compiled signature."""
        ...


class _DeviceDecorator(Protocol):
    """Describe the decorator for a function called from GPU code.

    The type checker carries the parameter signature through ``_P`` and the
    return type through ``_R``.
    """

    def __call__(self, function: Callable[_P, _R], /) -> Callable[_P, _R]: ...


class _KernelDecorator(Protocol):
    """Describe the decorator that turns a Python function into a CUDA kernel."""

    def __call__(self, function: Callable[..., None], /) -> CudaKernel: ...


class _CudaJit(Protocol):
    """Describe the two forms of ``cuda.jit`` used by this package.

    With ``device=True``, the decorator produces a function callable from GPU
    code. With the default ``device=False``, it produces a kernel that Python
    launches from the host. The overloads use the literal value of ``device``
    to select the decorator type. The cast keeps Numba's original decorator
    at runtime.

    ``fastmath`` permits relaxed floating-point optimisations. The kernel
    form also exposes ``cache`` for Numba's on-disk compilation cache.
    """

    @overload
    def __call__(
        self, *, device: Literal[True], fastmath: bool = False
    ) -> _DeviceDecorator: ...

    @overload
    def __call__(
        self,
        *,
        device: Literal[False] = False,
        fastmath: bool = False,
        cache: bool = False,
    ) -> _KernelDecorator: ...


cuda_jit = cast(_CudaJit, cuda.jit)


def device_equation(
    function: CompiledFunction[_P, _R], **device_dependencies: Callable[..., object]
) -> Callable[_P, _R]:
    """Compile a CPU equation's original Python body for the GPU.

    Parameters
    ----------
    function : CompiledFunction
        Numba CPU dispatcher exposing the original body as ``py_func``.
    **device_dependencies : callable
        GPU callables keyed by the global names used in the equation, such as
        ``cubic_z``. These replace the CPU bindings in a copy of its globals.

    Returns
    -------
    callable
    CUDA device function with the original signature and fast math disabled.
    """
    equation = function.py_func
    globals_for_device = equation.__globals__ | device_dependencies
    device_source = FunctionType(
        equation.__code__, globals_for_device, equation.__name__, equation.__defaults__
    )
    return cuda_jit(device=True, fastmath=False)(cast(Callable[_P, _R], device_source))


cubic_roots = device_equation(phase_eos.cubic_extrema)
cubic_z = cuda_jit(device=True, fastmath=False)(phase_eos.cubic_solver(cubic_roots))
phase_into = device_equation(phase_eos.phase_into, cubic_z=cubic_z)
phase_caloric = device_equation(phase_eos.phase_caloric)

methane_volume = device_equation(phase_eos.methane_volume, cubic_z=cubic_z)
dilute = device_equation(pfct_source.dilute)
dense = device_equation(pfct_source.dense)
reference_transport = device_equation(
    pfct_source.reference_transport,
    methane_volume=methane_volume,
    dilute=dilute,
    dense=dense,
)
low_pressure_viscosity = device_equation(
    pfct_source.low_pressure_viscosity, dilute=dilute, dense=dense
)
conductivity_alpha = device_equation(pfct_source.conductivity_alpha)
pfct = device_equation(
    pfct_source.pfct,
    methane_volume=methane_volume,
    reference_transport=reference_transport,
    low_pressure_viscosity=low_pressure_viscosity,
    conductivity_alpha=conductivity_alpha,
)
pure_viscosity = device_equation(liquid_viscosity.pure_viscosity)
gas_binary_diffusion = device_equation(gas_diffusion.gas_binary_diffusion)
liquid_diffusion_inputs = device_equation(liquid_diffusion.liquid_diffusion_inputs)
liquid_binary_diffusion = device_equation(liquid_diffusion.liquid_binary_diffusion)
