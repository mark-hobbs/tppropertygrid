"""Compatibility imports for the original CPU flash module."""

from .thermodynamicoperations.flashops.rachford_rice import rachford_rice
from .thermodynamicoperations.flashops.stability import (
    extrapolation,
    minimize_tpd,
    stability,
    stability_newton,
    stability_residual,
)
from .thermodynamicoperations.flashops.tp_flash import (
    FlashResult,
    finish_split,
    flash,
    phase_type,
    split,
    split_newton,
    split_residual,
)

__all__ = [
    "FlashResult",
    "extrapolation",
    "finish_split",
    "flash",
    "minimize_tpd",
    "phase_type",
    "rachford_rice",
    "split",
    "split_newton",
    "split_residual",
    "stability",
    "stability_newton",
    "stability_residual",
]
