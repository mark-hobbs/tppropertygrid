"""Thermodynamic system configuration and solved phase views."""

from dataclasses import dataclass

import numpy as np

from .model import Model


@dataclass(frozen=True, eq=False)
class SystemPrEos:
    """A classic Peng–Robinson fluid configured from a model pack."""

    model: Model


@dataclass(frozen=True, eq=False)
class PhaseState:
    """An active equilibrium phase with a read-only composition view."""

    label: str
    beta: float
    composition: np.ndarray
    z: float
