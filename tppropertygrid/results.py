"""Indexed TP results and the benchmark's ordered checksum."""

from dataclasses import dataclass
from functools import cached_property
import operator

import numpy as np
from numba import njit

from .flash import (
    FLASH_LIMIT,
    GAS,
    INVALID_ROOT,
    NONFINITE_PROPERTY,
    OIL,
    STABILITY_LIMIT,
)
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


class FlashedStates:
    """Hold equilibrium and finish properties on the backend that ran the flash."""

    def __init__(self, temperature, pressure, read_phases, init_properties):
        self.temperature = temperature
        self.pressure = pressure
        self._read_phases = read_phases
        self._init_properties = init_properties

    @cached_property
    def phases(self):
        return self._read_phases()

    @property
    def phase_count(self):
        return self.phases[0].reshape(self.temperature.shape)

    def phase_at(self, slot):
        if self.temperature.ndim:
            raise ValueError("Use a scalar temperature and pressure for get_phase")
        count, beta, composition, z, identity = self.phases
        if not 0 <= slot < count[0]:
            raise IndexError(f"Phase index {slot} is out of range")
        return _phase_view(
            beta[0, slot], composition[0, slot], z[0, slot], identity[0, slot]
        )

    def init_properties(self, *, checksum_only):
        arrays = self._init_properties(diagnostics=not checksum_only)
        if checksum_only:
            contributions, status = arrays
            return _checked_checksum(
                self.temperature,
                self.pressure,
                status.reshape(self.temperature.shape),
                contributions,
            )
        return BatchResult._from_flat_arrays(self.temperature, self.pressure, arrays)


@dataclass(frozen=True)
class BatchResult:
    temperature: np.ndarray
    pressure: np.ndarray
    properties: np.ndarray
    phase_count: np.ndarray
    beta: np.ndarray
    composition: np.ndarray
    z: np.ndarray
    phase_identity: np.ndarray  # 0 gas, 1 oil, -1 inactive
    iterations: np.ndarray
    status: np.ndarray
    kinematic_viscosity: np.ndarray
    diffusion_sum: np.ndarray
    surface_tension_storage: np.ndarray
    contributions: np.ndarray

    @classmethod
    def _from_flat_arrays(cls, temperature, pressure, arrays):
        shape = temperature.shape
        return cls(
            temperature,
            pressure,
            *(array.reshape(shape + array.shape[1:]) for array in arrays),
        )

    def phases_at(self, *index: int) -> tuple[PhaseState, ...]:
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
    def checksum(self):
        """Sum contributions as binary64 in canonical temperature–pressure order."""
        return _checked_checksum(
            self.temperature, self.pressure, self.status, self.contributions
        )


def _phase_view(beta, composition, z, identity):
    composition.flags.writeable = False
    return PhaseState(_PHASE_LABELS[identity], float(beta), composition, float(z))


def _checked_checksum(temperature, pressure, status, contributions):
    failed = np.flatnonzero(status)
    if failed.size:
        index = np.unravel_index(failed[0], status.shape)
        raise ValueError(
            f"TP solve at index {index} (T={temperature[index]} K, "
            f"P={pressure[index]} bar) failed: {STATUS[status[index]]}"
        )
    return float(ordered_sum(contributions.ravel()))


@njit(cache=True)
def ordered_sum(contributions):
    total = 0.0
    for value in contributions:
        total += value
    return total
