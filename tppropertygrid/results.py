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
from .thermo.phase import PhaseState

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
    """Describe the callback that evaluates and reads properties."""

    def __call__(self, *, diagnostics: bool) -> PropertyArrays: ...


class FlashedStates:
    """Hold equilibrium and defer property evaluation to the original backend.

    Parameters
    ----------
    temperature, pressure : ndarray
        Broadcast temperature (K) and absolute pressure (bar) arrays.
    read_phases : callable
        Read flattened phase data into host arrays.
    init_properties : callable
        Evaluate properties and read checksum or diagnostic arrays.
    """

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
        """Cache phase counts, fractions, compositions, roots and identities."""
        return self._read_phases()

    @property
    def phase_count(self) -> Int8Array:
        """Return phase counts in the original batch shape."""
        return self.phases[0].reshape(self.temperature.shape)

    def phase_at(self, slot: int) -> PhaseState:
        """Return an active phase by zero-based slot for a scalar state."""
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
        """Finish properties and return a checked checksum or reshaped diagnostics."""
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
    """Properties and equilibrium diagnostics indexed by input state.

    Attributes
    ----------
    temperature, pressure : ndarray
        Coordinates in K and bar absolute, with the broadcast input shape.
    properties : ndarray
        Seven trailing columns for density (kg/m³), enthalpy (kJ/kg), entropy
        and heat capacity at constant pressure (kJ/(kg K)), viscosity (cP),
        thermal conductivity (W/(m K)) and speed of sound (m/s).
    phase_count, iterations, status : ndarray
        Active phases, solver iterations and status per state. Status zero
        denotes success.
    beta, composition, z, phase_identity : ndarray
        Phase mole fractions, component mole fractions, compressibility factors
        and identities. The phase axis has two slots, with identities 0 for gas,
        1 for oil and -1 for inactive. Composition adds a final component axis.
    kinematic_viscosity, diffusion_sum, surface_tension_storage : ndarray
        Per-slot kinematic viscosity (m²/s), sum of diffusion coefficients
        (m²/s) and surface-tension storage initialised to zero for active slots.
    contributions : ndarray
        Per-state terms of the benchmark checksum.
    """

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
        """Restore the broadcast shape while retaining trailing field and phase axes."""
        shape = temperature.shape
        reshaped = cast(
            DiagnosticArrays,
            tuple(array.reshape(shape + array.shape[1:]) for array in arrays),
        )
        return cls(temperature, pressure, *reshaped)

    def phases_at(self, *index: SupportsIndex) -> tuple[PhaseState, ...]:
        """Return the active phases at one batch index, in slot order.

        Parameters
        ----------
        *index : int
            One index per batch dimension. Omit for a scalar state.

        Returns
        -------
        tuple of PhaseState
            Active phase views with read-only compositions.
        """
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
        """Sum contributions in row-major order using binary64 arithmetic.

        Raises
        ------
        ValueError
            If a state failed, with its index, coordinates and solver status.
        """
        return _checked_checksum(
            self.temperature, self.pressure, self.status, self.contributions
        )


def _phase_view(
    beta: np.float64, composition: FloatArray, z: np.float64, identity: np.int8
) -> PhaseState:
    """Build a labelled phase view and mark its composition read-only."""
    composition.flags.writeable = False
    return PhaseState(_PHASE_LABELS[int(identity)], float(beta), composition, float(z))


def _checked_checksum(
    temperature: FloatArray,
    pressure: FloatArray,
    status: Int8Array,
    contributions: FloatArray,
) -> float:
    """Report the first failed state before summing contributions in row-major order."""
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
    """Accumulate a flat contribution array sequentially in Java benchmark order."""
    total = 0.0
    for value in contributions:
        total += value
    return total
