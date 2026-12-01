"""Temperature–pressure grids for the NeqSim property table benchmark."""

import operator

import numpy as np

from .model import load_model
from .results import BatchResult, FIELDS, STATUS, _checked_checksum, ordered_sum
from .thermo import SystemPrEos
from .thermodynamicoperations import ThermodynamicOperations, evaluate_tp_batch

__all__ = [
    "BatchResult",
    "FIELDS",
    "STATUS",
    "PropertyGrid",
    "evaluate_tp_batch",
    "ordered_sum",
    "property_grid",
]


class PropertyGrid:
    """Evaluate a rectangular benchmark grid with a configured TP operation."""

    def __init__(self, operations: ThermodynamicOperations):
        self.operations = operations

    def evaluate(
        self, pressures=150, temperatures=150, *, diagnostics=False
    ) -> float | BatchResult:
        """Return the Java-order checksum or the table indexed by temperature, then pressure."""
        pressures, temperatures = max(0, operator.index(pressures)), max(
            0, operator.index(temperatures)
        )
        t = (273.15 - 20.0) + 170.0 * np.arange(temperatures, dtype=np.float64) / max(
            1, temperatures - 1
        )
        p = 1.0 + 249.0 * np.arange(pressures, dtype=np.float64) / max(1, pressures - 1)
        if diagnostics:
            return self.operations.evaluate_tp_batch(t[:, None], p[None, :])

        temperature, pressure = np.broadcast_arrays(t[:, None], p[None, :])
        contributions, status = self.operations._checksum_inputs(temperature, pressure)
        return _checked_checksum(temperature, pressure, status, contributions)


def property_grid(pressures=150, temperatures=150, *, diagnostics=False, backend="cpu"):
    """Evaluate the benchmark grid using the bundled model."""
    operations = ThermodynamicOperations(SystemPrEos(load_model()), backend=backend)
    return PropertyGrid(operations).evaluate(
        pressures, temperatures, diagnostics=diagnostics
    )
