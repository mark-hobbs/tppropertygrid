"""Backend contract for TP flash calculations."""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from .model import Model
from .results import FlashedStates


class FlashBackend(Protocol):
    def flash(
        self,
        model: Model,
        temperature: NDArray[np.float64],
        pressure: NDArray[np.float64],
    ) -> FlashedStates:
        """Solve equilibrium for same-shaped temperature (K) and pressure (bara) arrays."""
        ...
