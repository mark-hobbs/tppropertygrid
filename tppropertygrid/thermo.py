"""A configured fluid, its current TP state and solved phase views."""

from dataclasses import dataclass
import operator

import numpy as np

from .model import Model


class SystemPrEos:
    """A classic Peng–Robinson fluid configured from a model pack."""

    def __init__(self, model: Model, *, temperature=298.15, pressure=50.0):
        self._model = model
        self.setTemperature(temperature)
        self.setPressure(pressure)

    @property
    def model(self):
        return self._model

    def setTemperature(self, T_K):
        """Set temperature in K and invalidate the solved state."""
        self._temperature = _state_input(T_K)
        self._clear_flash()

    def setPressure(self, P_bar):
        """Set absolute pressure in bar and invalidate the solved state."""
        self._pressure = _state_input(P_bar)
        self._clear_flash()

    def getTemperature(self):
        return _value(self._temperature)

    def getPressure(self):
        return _value(self._pressure)

    def _clear_flash(self):
        self._flashed = None
        self._result = None
        self._checksum = None

    def _flash(self, backend):
        temperature, pressure = np.broadcast_arrays(self._temperature, self._pressure)
        self._flashed = backend.flash(self.model, temperature, pressure)
        self._result = None
        self._checksum = None

    def _equilibrium(self):
        if self._flashed is None:
            raise RuntimeError(
                "Run TPflash() at the current temperature and pressure first"
            )
        return self._flashed

    def initProperties(self, *, checksum_only=False):
        """Initialise properties from the current equilibrium.

        A checksum-only call retains the equilibrium and defers detailed readout.
        """
        equilibrium = self._equilibrium()
        if checksum_only:
            if self._result is None and self._checksum is None:
                self._checksum = equilibrium.init_properties(checksum_only=True)
        elif self._result is None:
            self._result = equilibrium.init_properties(checksum_only=False)

    def getResult(self):
        """Return the full property and phase results for the current state or batch."""
        if self._result is None:
            if self._checksum is None:
                raise RuntimeError("Run initProperties() before reading properties")
            self.initProperties()
        return self._result

    def getChecksum(self):
        """Return the ordered checksum of the initialised properties."""
        if self._result is None and self._checksum is not None:
            return self._checksum
        return self.getResult().checksum

    def getNumberOfPhases(self):
        return _value(self._equilibrium().phase_count)

    def getPhase(self, phase):
        return self._equilibrium().phase_at(operator.index(phase))

    def getBeta(self, phase):
        return self.getPhase(phase).beta

    def _property(self, index, unit=None, expected_unit=None):
        if unit != expected_unit:
            raise ValueError(f"Unsupported unit {unit!r}. Use {expected_unit!r}.")
        return _value(self.getResult().properties[..., index])

    def getDensity(self, unit):
        return self._property(0, unit, "kg/m3")

    def getEnthalpy(self, unit):
        return self._property(1, unit, "kJ/kg")

    def getEntropy(self, unit):
        return self._property(2, unit, "kJ/kgK")

    def getCp(self, unit):
        return self._property(3, unit, "kJ/kgK")

    def getViscosity(self, unit):
        return self._property(4, unit, "cP")

    def getThermalConductivity(self, unit):
        return self._property(5, unit, "W/mK")

    def getSoundSpeed(self):
        return self._property(6)


def _state_input(value):
    array = np.array(value, dtype=np.float64, copy=True)
    _validate_input(array)
    array.flags.writeable = False
    return array


def _validate_input(array):
    if np.any((array <= 0) | ~np.isfinite(array)):
        raise ValueError(
            "Temperature and absolute pressure must be positive finite numbers"
        )


def _value(array):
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
    composition: np.ndarray
    z: float

    def getZ(self):
        return self.z

    def getPhaseTypeName(self):
        return self.label
