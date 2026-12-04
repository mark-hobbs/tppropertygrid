"""Temperature–pressure grids for the NeqSim property table benchmark."""

import operator
from typing import Literal, SupportsIndex, overload

import numpy as np

from .model import load_model
from .results import BatchResult, FIELDS, STATUS, ordered_sum
from .thermo.system import SystemPrEos
from .thermodynamicoperations.operations import (
    ThermodynamicOperations,
    evaluate_tp_batch,
)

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
    """Evaluate a rectangular benchmark grid with a configured TP operation.

    Parameters
    ----------
    operations : ThermodynamicOperations
        Operation whose fluid and backend will evaluate the grid.
    """

    def __init__(self, operations: ThermodynamicOperations) -> None:
        self.operations = operations

    @overload
    def evaluate(
        self,
        pressures: SupportsIndex = 150,
        temperatures: SupportsIndex = 150,
        *,
        diagnostics: Literal[False] = False,
    ) -> float: ...

    @overload
    def evaluate(
        self,
        pressures: SupportsIndex = 150,
        temperatures: SupportsIndex = 150,
        *,
        diagnostics: Literal[True],
    ) -> BatchResult: ...

    @overload
    def evaluate(
        self,
        pressures: SupportsIndex = 150,
        temperatures: SupportsIndex = 150,
        *,
        diagnostics: bool,
    ) -> float | BatchResult: ...

    def evaluate(
        self,
        pressures: SupportsIndex = 150,
        temperatures: SupportsIndex = 150,
        *,
        diagnostics: bool = False,
    ) -> float | BatchResult:
        """Evaluate a uniform grid and store the new state on the configured fluid.

        Parameters
        ----------
        pressures, temperatures : int, optional
            Grid lengths over 1–250 bar absolute and 253.15–423.15 K,
            respectively. Non-positive lengths yield an empty axis. A single
            point uses the lower endpoint.
        diagnostics : bool, optional
            Request the full property and phase arrays.

        Returns
        -------
        float or BatchResult
            Java-order checksum by default, or results indexed by temperature
            and then pressure when diagnostics are requested.
        """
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


@overload
def property_grid(
    pressures: SupportsIndex = 150,
    temperatures: SupportsIndex = 150,
    *,
    diagnostics: Literal[False] = False,
    backend: str = "cpu",
) -> float: ...


@overload
def property_grid(
    pressures: SupportsIndex = 150,
    temperatures: SupportsIndex = 150,
    *,
    diagnostics: Literal[True],
    backend: str = "cpu",
) -> BatchResult: ...


@overload
def property_grid(
    pressures: SupportsIndex = 150,
    temperatures: SupportsIndex = 150,
    *,
    diagnostics: bool,
    backend: str = "cpu",
) -> float | BatchResult: ...


def property_grid(
    pressures: SupportsIndex = 150,
    temperatures: SupportsIndex = 150,
    *,
    diagnostics: bool = False,
    backend: str = "cpu",
) -> float | BatchResult:
    """Evaluate the benchmark grid using the bundled model.

    Parameters
    ----------
    pressures, temperatures : int, optional
        Grid lengths along the pressure and temperature axes, respectively.
    diagnostics : bool, optional
    Return property and phase arrays when true.
    backend : {'cpu', 'parallel', 'cuda'}, optional
        Serial CPU, threaded CPU or CUDA execution.

    Returns
    -------
    float or BatchResult
        Java-order checksum or a table indexed by temperature then pressure.

    See Also
    --------
    PropertyGrid.evaluate : Grid bounds, indexing and endpoint behaviour.
    """
    operations = ThermodynamicOperations(SystemPrEos(load_model()), backend=backend)
    return PropertyGrid(operations).evaluate(
        pressures, temperatures, diagnostics=diagnostics
    )
