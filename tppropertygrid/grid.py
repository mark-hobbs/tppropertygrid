"""Temperature–pressure grids for the NeqSim property table benchmark."""

import operator

import numpy as np

from .model import load_model
from .results import BatchResult, FIELDS, STATUS, ordered_sum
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
        fluid = self.operations.system
        fluid.set_temperature(t[:, None])
        fluid.set_pressure(p[None, :])
        self.operations.tp_flash()
        fluid.init_properties(checksum_only=not diagnostics)
        return fluid.get_result() if diagnostics else fluid.get_checksum()


def property_grid(pressures=150, temperatures=150, *, diagnostics=False, backend="cpu"):
    """Evaluate the benchmark grid using the bundled model."""
    operations = ThermodynamicOperations(SystemPrEos(load_model()), backend=backend)
    return PropertyGrid(operations).evaluate(
        pressures, temperatures, diagnostics=diagnostics
    )
