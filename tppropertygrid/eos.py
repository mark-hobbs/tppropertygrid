"""Compatibility imports for the original equation-of-state module."""

from .thermo.mixingrule import attraction
from .thermo.phase import (
    CaloricProperties,
    CubicExtrema,
    PR_D1,
    PR_D2,
    SQRT2,
    cubic_extrema,
    cubic_solver,
    cubic_z,
    phase,
    phase_caloric,
    phase_into,
)

__all__ = [
    "CaloricProperties",
    "CubicExtrema",
    "PR_D1",
    "PR_D2",
    "SQRT2",
    "attraction",
    "cubic_extrema",
    "cubic_solver",
    "cubic_z",
    "phase",
    "phase_caloric",
    "phase_into",
]
