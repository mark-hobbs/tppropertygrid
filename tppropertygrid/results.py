"""Indexed TP results and the benchmark's ordered checksum."""

from dataclasses import dataclass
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
            composition = self.composition[phase_index]
            composition.flags.writeable = False
            phases.append(
                PhaseState(
                    label=_PHASE_LABELS[self.phase_identity[phase_index]],
                    beta=float(self.beta[phase_index]),
                    composition=composition,
                    z=float(self.z[phase_index]),
                )
            )
        return tuple(phases)

    @property
    def checksum(self):
        """Sum contributions as binary64 in canonical temperature–pressure order."""
        return _checked_checksum(
            self.temperature, self.pressure, self.status, self.contributions
        )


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
