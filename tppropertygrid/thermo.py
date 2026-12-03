"""A configured fluid, its current TP state and solved phase views."""

from __future__ import annotations

from dataclasses import dataclass
import operator
from typing import TYPE_CHECKING, SupportsIndex, cast, overload

import numpy as np
from numpy.typing import ArrayLike

from ._typing import FloatArray, Int8Array
from .model import Model

if TYPE_CHECKING:
    from .backend import FlashBackend
    from .results import BatchResult, FlashedStates


class SystemPrEos:
    """A classic Peng–Robinson fluid configured from a model pack."""

    _flashed: FlashedStates | None
    _result: BatchResult | None
    _checksum: float | None

    def __init__(
        self,
        model: Model,
        *,
        temperature: ArrayLike = 298.15,
        pressure: ArrayLike = 50.0,
    ) -> None:
        self._model = model
        self.set_temperature(temperature)
        self.set_pressure(pressure)

    @property
    def model(self) -> Model:
        return self._model

    def set_temperature(self, t_k: ArrayLike) -> None:
        """Set temperature in K and invalidate the solved state."""
        self._temperature = _state_input(t_k)
        self._clear_flash()

    def set_pressure(self, p_bar: ArrayLike) -> None:
        """Set absolute pressure in bar and invalidate the solved state."""
        self._pressure = _state_input(p_bar)
        self._clear_flash()

    def get_temperature(self) -> float | FloatArray:
        return _value(self._temperature)

    def get_pressure(self) -> float | FloatArray:
        return _value(self._pressure)

    def _clear_flash(self) -> None:
        self._flashed = None
        self._result = None
        self._checksum = None

    def _flash(self, backend: FlashBackend) -> None:
        temperature, pressure = np.broadcast_arrays(self._temperature, self._pressure)
        self._flashed = backend.flash(self.model, temperature, pressure)
        self._result = None
        self._checksum = None

    def _equilibrium(self) -> FlashedStates:
        if self._flashed is None:
            raise RuntimeError(
                "Run tp_flash() at the current temperature and pressure first"
            )
        return self._flashed

    def init_properties(self, *, checksum_only: bool = False) -> None:
        """Initialise properties from the current equilibrium.

        A checksum-only call retains the equilibrium and defers detailed readout.
        """
        equilibrium = self._equilibrium()
        if checksum_only:
            if self._result is None and self._checksum is None:
                self._checksum = equilibrium.init_properties(checksum_only=True)
        elif self._result is None:
            self._result = equilibrium.init_properties(checksum_only=False)

    def get_result(self) -> BatchResult:
        """Return the full property and phase results for the current state or batch."""
        if self._result is None:
            if self._checksum is None:
                raise RuntimeError("Run init_properties() before reading properties")
            self.init_properties()
        return cast("BatchResult", self._result)

    def get_checksum(self) -> float:
        """Return the ordered checksum of the initialised properties."""
        if self._result is None and self._checksum is not None:
            return self._checksum
        return self.get_result().checksum

    def get_number_of_phases(self) -> int | Int8Array:
        return _value(self._equilibrium().phase_count)

    def get_phase(self, phase: SupportsIndex) -> PhaseState:
        return self._equilibrium().phase_at(operator.index(phase))

    def get_beta(self, phase: SupportsIndex) -> float:
        return self.get_phase(phase).beta

    def _property(
        self, index: int, unit: str | None = None, expected_unit: str | None = None
    ) -> float | FloatArray:
        if unit != expected_unit:
            raise ValueError(f"Unsupported unit {unit!r}. Use {expected_unit!r}.")
        return _value(self.get_result().properties[..., index])

    def get_density(self, unit: str) -> float | FloatArray:
        return self._property(0, unit, "kg/m3")

    def get_enthalpy(self, unit: str) -> float | FloatArray:
        return self._property(1, unit, "kJ/kg")

    def get_entropy(self, unit: str) -> float | FloatArray:
        return self._property(2, unit, "kJ/kgK")

    def get_cp(self, unit: str) -> float | FloatArray:
        return self._property(3, unit, "kJ/kgK")

    def get_viscosity(self, unit: str) -> float | FloatArray:
        return self._property(4, unit, "cP")

    def get_thermal_conductivity(self, unit: str) -> float | FloatArray:
        return self._property(5, unit, "W/mK")

    def get_sound_speed(self) -> float | FloatArray:
        return self._property(6)


def _state_input(value: ArrayLike) -> FloatArray:
    array = np.array(value, dtype=np.float64, copy=True)
    _validate_input(array)
    array.flags.writeable = False
    return array


def _validate_input(array: FloatArray) -> None:
    if np.any((array <= 0) | ~np.isfinite(array)):
        raise ValueError(
            "Temperature and absolute pressure must be positive finite numbers"
        )


@overload
def _value(array: FloatArray) -> float | FloatArray: ...


@overload
def _value(array: Int8Array) -> int | Int8Array: ...


def _value(array: FloatArray | Int8Array) -> float | int | FloatArray | Int8Array:
    if array.ndim == 0:
        return array.item()
    view = array.view()
    view.flags.writeable = False
    return view


@dataclass(frozen=True, eq=False)
class PhaseState:
    """An active equilibrium phase with a read-only composition view."""

    label: str
    beta: float
    composition: FloatArray
    z: float

    def get_z(self) -> float:
        return self.z

    def get_phase_type_name(self) -> str:
        return self.label
