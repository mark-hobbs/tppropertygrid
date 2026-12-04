"""Siddiqi–Lucas liquid diffusivity and composition-weighted pair mixing."""

import math

from ...._numba import njit
from ...._typing import FloatArray
from ....model import MASS, RHO_L, VC


@njit(cache=True)
def liquid_diffusion_inputs(
    T: float, component: FloatArray, pure_visc: float, viscosity: float
) -> tuple[float, float]:
    """Return solute volume and solvent viscosity factors for liquid diffusion."""
    mass, density, critical = component[MASS] * 1000, component[RHO_L], component[VC]
    molar_volume = mass / density if density > 0.01 else critical
    if molar_volume <= 0:
        molar_volume = max(20.0, 0.285 * mass)
    volume = 2.98e-11 * T * molar_volume ** (-0.5473)
    eta = pure_visc if pure_visc > 0 and math.isfinite(pure_visc) else viscosity * 1000
    return volume, max(0.01, eta) ** (-1.026)


@njit(cache=True)
def liquid_binary_diffusion(weight: float, forward: float, reverse: float) -> float:
    """Take the weighted geometric mean of the two liquid diffusivities."""
    return math.exp(weight * math.log(forward) + (1 - weight) * math.log(reverse))
