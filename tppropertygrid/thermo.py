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
    """Hold the current state of a classic Peng–Robinson fluid.

    Run ``ThermodynamicOperations.tp_flash()`` to solve phase equilibrium and
    ``init_properties()`` before reading mixture properties. Changing either
    coordinate clears the previous calculation.

    Parameters
    ----------
    model : Model
        Fluid composition and model parameters.
    temperature, pressure : array_like, optional
        Initial temperature in K and absolute pressure in bar. Inputs must
        be positive, finite and broadcastable to a common shape at flash time.
    """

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
        """Return the model parameters used for every state."""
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
        """Return the set temperature in K as a scalar or a read-only array."""
        return _value(self._temperature)

    def get_pressure(self) -> float | FloatArray:
        """Return the set absolute pressure in bar as a scalar or a read-only array."""
        return _value(self._pressure)

    def _clear_flash(self) -> None:
        """Discard equilibrium, detailed properties and any cached checksum."""
        self._flashed = None
        self._result = None
        self._checksum = None

    def _flash(self, backend: FlashBackend) -> None:
        """Broadcast the coordinates, solve equilibrium and clear properties."""
        temperature, pressure = np.broadcast_arrays(self._temperature, self._pressure)
        self._flashed = backend.flash(self.model, temperature, pressure)
        self._result = None
        self._checksum = None

    def _equilibrium(self) -> FlashedStates:
        """Return the current equilibrium or raise if the state needs a flash."""
        if self._flashed is None:
            raise RuntimeError(
                "Run tp_flash() at the current temperature and pressure first"
            )
        return self._flashed

    def init_properties(self, *, checksum_only: bool = False) -> None:
        """Initialise properties from the current equilibrium.

        Parameters
        ----------
        checksum_only : bool, optional
            Cache the checksum and defer detailed readout until requested.

        Raises
        ------
        RuntimeError
            If the current state has yet to undergo a TP flash.
        """
        equilibrium = self._equilibrium()
        if checksum_only:
            if self._result is None and self._checksum is None:
                self._checksum = equilibrium.init_properties(checksum_only=True)
        elif self._result is None:
            self._result = equilibrium.init_properties(checksum_only=False)

    def get_result(self) -> BatchResult:
        """Return full properties and phase results for the current state.

        If a checksum was initialised first, finish the detailed readout on demand.

        Raises
        ------
        RuntimeError
            If properties have yet to be initialised.
        """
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
        """Return the equilibrium phase count as a scalar or a batch-shaped array."""
        return _value(self._equilibrium().phase_count)

    def get_phase(self, phase: SupportsIndex) -> PhaseState:
        """Return an active phase of a scalar state.

        Parameters
        ----------
        phase : int
            Zero-based phase slot.

        Returns
        -------
        PhaseState
            View of the selected equilibrium phase.

        Raises
        ------
        ValueError
            If the fluid holds a batch. Use ``BatchResult.phases_at`` for a batch.
        IndexError
            If the slot is outside the active phase range.
        """
        return self._equilibrium().phase_at(operator.index(phase))

    def get_beta(self, phase: SupportsIndex) -> float:
        """Return the mole fraction of an active phase at a zero-based slot."""
        return self.get_phase(phase).beta

    def _property(
        self, index: int, unit: str | None = None, expected_unit: str | None = None
    ) -> float | FloatArray:
        """Read a property column after checking its required unit."""
        if unit != expected_unit:
            raise ValueError(f"Unsupported unit {unit!r}. Use {expected_unit!r}.")
        return _value(self.get_result().properties[..., index])

    def get_density(self, unit: str) -> float | FloatArray:
        """Return mixture density in kg/m³. Pass ``unit='kg/m3'``."""
        return self._property(0, unit, "kg/m3")

    def get_enthalpy(self, unit: str) -> float | FloatArray:
        """Return specific enthalpy in kJ/kg. Pass ``unit='kJ/kg'``."""
        return self._property(1, unit, "kJ/kg")

    def get_entropy(self, unit: str) -> float | FloatArray:
        """Return specific entropy in kJ/(kg K). Pass ``unit='kJ/kgK'``."""
        return self._property(2, unit, "kJ/kgK")

    def get_cp(self, unit: str) -> float | FloatArray:
        """Return specific isobaric heat capacity. Pass ``unit='kJ/kgK'``."""
        return self._property(3, unit, "kJ/kgK")

    def get_viscosity(self, unit: str) -> float | FloatArray:
        """Return mixture dynamic viscosity in cP. Pass ``unit='cP'``."""
        return self._property(4, unit, "cP")

    def get_thermal_conductivity(self, unit: str) -> float | FloatArray:
        """Return mixture thermal conductivity in W/(m K). Pass ``unit='W/mK'``."""
        return self._property(5, unit, "W/mK")

    def get_sound_speed(self) -> float | FloatArray:
        """Return mixture speed of sound in m/s."""
        return self._property(6)


def _state_input(value: ArrayLike) -> FloatArray:
    """Copy validated state coordinates to a read-only FP64 array."""
    array = np.array(value, dtype=np.float64, copy=True)
    _validate_input(array)
    array.flags.writeable = False
    return array


def _validate_input(array: FloatArray) -> None:
    """Require positive, finite temperature or absolute pressure values."""
    if np.any((array <= 0) | ~np.isfinite(array)):
        raise ValueError(
            "Temperature and absolute pressure must be positive finite numbers"
        )


@overload
def _value(array: FloatArray) -> float | FloatArray: ...


@overload
def _value(array: Int8Array) -> int | Int8Array: ...


def _value(array: FloatArray | Int8Array) -> float | int | FloatArray | Int8Array:
    """Extract a Python scalar or return a read-only array view."""
    if array.ndim == 0:
        return array.item()
    view = array.view()
    view.flags.writeable = False
    return view


@dataclass(frozen=True, eq=False)
class PhaseState:
    """An active equilibrium phase with a read-only composition view.

    Attributes
    ----------
    label : {'gas', 'oil'}
        Phase identity.
    beta : float
        Fraction of the total moles in this phase.
    composition : ndarray
        Component mole fractions in model order.
    z : float
        Compressibility factor.
    """

    label: str
    beta: float
    composition: FloatArray
    z: float

    def get_z(self) -> float:
        """Return the phase compressibility factor."""
        return self.z

    def get_phase_type_name(self) -> str:
        """Return the phase label, ``'gas'`` or ``'oil'``."""
        return self.label
