"""Binary gas diffusion from NeqSim's gas-phase Diffusivity method."""

import math

from ...._numba import njit


@njit(cache=True)
def gas_binary_diffusion(
    T: float, P: float, numerator: float, energy: float, diameter_mass_factor: float
) -> float:
    """Return gas-pair diffusivity in m²/s using a collision-integral correction."""
    reduced_t = T / energy
    omega: float = (
        1.06036 / reduced_t**0.15610
        + 0.19300 * math.exp(-0.47635 * reduced_t)
        + 1.03587 * math.exp(-1.52996 * reduced_t)
        + 1.76474 * math.exp(-3.89411 * reduced_t)
    )
    return numerator / (P * diameter_mass_factor * omega)
