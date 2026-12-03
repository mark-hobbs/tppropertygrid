"""Indexed TP results and the benchmark's ordered checksum."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
import operator
from typing import Literal, Protocol, SupportsIndex, Unpack, cast, overload

import numpy as np

from ._numba import njit
from ._status import (
    FLASH_LIMIT,
    GAS,
    INVALID_ROOT,
    NONFINITE_PROPERTY,
    OIL,
    STABILITY_LIMIT,
)
from ._typing import FloatArray, Int8Array, Int32Array
from .thermo import PhaseState

FIELDS = (
    "density",
    "enthalpy",
    "entropy",
    "cp",
    "viscosity",
    "conductivity",
    "sound_speed",
)
STATUS = {
    INVALID_ROOT: "invalid cubic EOS root",
    STABILITY_LIMIT: "tangent-plane iteration limit",
    FLASH_LIMIT: "phase-split iteration limit or ambiguity",
    NONFINITE_PROPERTY: "non-finite property or auxiliary calculation",
}
_PHASE_LABELS = {GAS: "gas", OIL: "oil"}


PhaseArrays = tuple[Int8Array, FloatArray, FloatArray, FloatArray, Int8Array]
ChecksumArrays = tuple[FloatArray, Int8Array]
DiagnosticArrays = tuple[
    FloatArray,  # mixture properties
    Unpack[PhaseArrays],
    Int32Array,  # iterations
    Int8Array,  # status
    FloatArray,  # kinematic viscosity
    FloatArray,  # summed diffusion coefficients
    FloatArray,  # surface tension storage
    FloatArray,  # checksum contributions
]
PropertyArrays = ChecksumArrays | DiagnosticArrays
PhaseReader = Callable[[], PhaseArrays]


class PropertyReader(Protocol):
    def __call__(self, *, diagnostics: bool) -> PropertyArrays: ...


class FlashedStates:
    """Hold equilibrium and finish properties on the backend that ran the flash."""

    def __init__(
        self,
        temperature: FloatArray,
        pressure: FloatArray,
        read_phases: PhaseReader,
        init_properties: PropertyReader,
    ) -> None:
        self.temperature = temperature
        self.pressure = pressure
        self._read_phases = read_phases
        self._init_properties = init_properties

    @cached_property
    def phases(self) -> PhaseArrays:
        return self._read_phases()

    @property
    def phase_count(self) -> Int8Array:
        return self.phases[0].reshape(self.temperature.shape)

    def phase_at(self, slot: int) -> PhaseState:
        if self.temperature.ndim:
            raise ValueError("Use a scalar temperature and pressure for get_phase")
        count, beta, composition, z, identity = self.phases
        if not 0 <= slot < count[0]:
            raise IndexError(f"Phase index {slot} is out of range")
        return _phase_view(
            beta[0, slot], composition[0, slot], z[0, slot], identity[0, slot]
        )

    @overload
    def init_properties(self, *, checksum_only: Literal[True]) -> float: ...

    @overload
    def init_properties(self, *, checksum_only: Literal[False]) -> BatchResult: ...

    @overload
    def init_properties(self, *, checksum_only: bool) -> float | BatchResult: ...

    def init_properties(self, *, checksum_only: bool) -> float | BatchResult:
        arrays = self._init_properties(diagnostics=not checksum_only)
        if checksum_only:
            contributions, status = cast(ChecksumArrays, arrays)
            return _checked_checksum(
                self.temperature,
                self.pressure,
                status.reshape(self.temperature.shape),
                contributions,
            )
        return BatchResult._from_flat_arrays(
            self.temperature, self.pressure, cast(DiagnosticArrays, arrays)
        )


@dataclass(frozen=True)
class BatchResult:
    temperature: FloatArray
    pressure: FloatArray
    properties: FloatArray
    phase_count: Int8Array
    beta: FloatArray
    composition: FloatArray
    z: FloatArray
    phase_identity: Int8Array  # 0 gas, 1 oil, -1 inactive
    iterations: Int32Array
    status: Int8Array
    kinematic_viscosity: FloatArray
    diffusion_sum: FloatArray
    surface_tension_storage: FloatArray
    contributions: FloatArray

    @classmethod
    def _from_flat_arrays(
        cls, temperature: FloatArray, pressure: FloatArray, arrays: DiagnosticArrays
    ) -> BatchResult:
        shape = temperature.shape
        reshaped = cast(
            DiagnosticArrays,
            tuple(array.reshape(shape + array.shape[1:]) for array in arrays),
        )
        return cls(temperature, pressure, *reshaped)

    def phases_at(self, *index: SupportsIndex) -> tuple[PhaseState, ...]:
        """Return the active phases at a single batch index, in slot order."""
        if len(index) != self.phase_count.ndim:
            raise IndexError(
                f"Expected {self.phase_count.ndim} indices for a single TP state"
            )
        index = tuple(operator.index(value) for value in index)
        phases = []
        for slot in range(self.phase_count[index]):
            phase_index = (*index, slot)
            phases.append(
                _phase_view(
                    self.beta[phase_index],
                    self.composition[phase_index],
                    self.z[phase_index],
                    self.phase_identity[phase_index],
                )
            )
        return tuple(phases)

    @property
    def checksum(self) -> float:
        """Sum contributions as binary64 in canonical temperature–pressure order."""
        return _checked_checksum(
            self.temperature, self.pressure, self.status, self.contributions
        )


def _phase_view(
    beta: np.float64, composition: FloatArray, z: np.float64, identity: np.int8
) -> PhaseState:
    composition.flags.writeable = False
    return PhaseState(_PHASE_LABELS[int(identity)], float(beta), composition, float(z))


def _checked_checksum(
    temperature: FloatArray,
    pressure: FloatArray,
    status: Int8Array,
    contributions: FloatArray,
) -> float:
    failed = np.flatnonzero(status)
    if failed.size:
        index = np.unravel_index(failed[0], status.shape)
        raise ValueError(
            f"TP solve at index {index} (T={temperature[index]} K, "
            f"P={pressure[index]} bar) failed: {STATUS[int(status[index])]}"
        )
    return float(ordered_sum(contributions.ravel()))


@njit(cache=True)
def ordered_sum(contributions: FloatArray) -> float:
    total = 0.0
    for value in contributions:
        total += value
    return total
