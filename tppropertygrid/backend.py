"""Backend contract for TP flash calculations."""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from .model import Model
from .results import FlashedStates


class FlashBackend(Protocol):
    """Define the equilibrium stage shared by the CPU and CUDA backends."""

    def flash(
        self,
        model: Model,
        temperature: NDArray[np.float64],
        pressure: NDArray[np.float64],
    ) -> FlashedStates:
        """Solve equilibrium for a batch of temperature–pressure states.

        Parameters
        ----------
        model : Model
            Fluid composition and model parameters.
        temperature, pressure : ndarray
            Same-shaped arrays in K and bar absolute, respectively.

        Returns
        -------
        FlashedStates
            Equilibrium data with deferred property evaluation.
        """
        ...
