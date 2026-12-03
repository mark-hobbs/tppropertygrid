"""CUDA versions of the scalar equations shared with the CPU solver."""

from collections.abc import Callable
from types import FunctionType
from typing import Literal, ParamSpec, Protocol, TypeVar, cast, overload

from numba import cuda

from .. import eos, physicalproperties
from .._numba import CompiledFunction

_P = ParamSpec("_P")
_R = TypeVar("_R", covariant=True)


class CudaKernel(Protocol):
    def __getitem__(self, launch: tuple[int, int]) -> Callable[..., None]: ...

    def get_regs_per_thread(self) -> dict[tuple[object, ...], int]: ...

    def get_local_mem_per_thread(self) -> dict[tuple[object, ...], int]: ...


class _DeviceDecorator(Protocol):
    def __call__(self, function: Callable[_P, _R], /) -> Callable[_P, _R]: ...


class _KernelDecorator(Protocol):
    def __call__(self, function: Callable[..., None], /) -> CudaKernel: ...


class _CudaJit(Protocol):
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
    """Compile an existing scalar routine with its CUDA callees bound explicitly."""
    equation = function.py_func
    globals_for_device = equation.__globals__ | device_dependencies
    device_source = FunctionType(
        equation.__code__, globals_for_device, equation.__name__, equation.__defaults__
    )
    return cuda_jit(device=True, fastmath=False)(cast(Callable[_P, _R], device_source))


cubic_roots = device_equation(eos.cubic_extrema)
cubic_z = cuda_jit(device=True, fastmath=False)(eos.cubic_solver(cubic_roots))
phase_into = device_equation(eos.phase_into, cubic_z=cubic_z)
phase_caloric = device_equation(eos.phase_caloric)

methane_volume = device_equation(physicalproperties.methane_volume, cubic_z=cubic_z)
dilute = device_equation(physicalproperties.dilute)
dense = device_equation(physicalproperties.dense)
reference_transport = device_equation(
    physicalproperties.reference_transport,
    methane_volume=methane_volume,
    dilute=dilute,
    dense=dense,
)
low_pressure_viscosity = device_equation(
    physicalproperties.low_pressure_viscosity, dilute=dilute, dense=dense
)
conductivity_alpha = device_equation(physicalproperties.conductivity_alpha)
pfct = device_equation(
    physicalproperties.pfct,
    methane_volume=methane_volume,
    reference_transport=reference_transport,
    low_pressure_viscosity=low_pressure_viscosity,
    conductivity_alpha=conductivity_alpha,
)
pure_viscosity = device_equation(physicalproperties.pure_viscosity)
gas_binary_diffusion = device_equation(physicalproperties.gas_binary_diffusion)
liquid_diffusion_inputs = device_equation(physicalproperties.liquid_diffusion_inputs)
liquid_binary_diffusion = device_equation(physicalproperties.liquid_binary_diffusion)
