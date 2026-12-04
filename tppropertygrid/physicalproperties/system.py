"""Assemble phase diffusion matrices using the benchmark's gas and liquid methods."""

import numpy as np

from .._numba import njit
from .._typing import FloatArray
from .methods.gasphysicalproperties.diffusivity import gas_binary_diffusion
from .methods.liquidphysicalproperties.diffusivity import (
    liquid_binary_diffusion,
    liquid_diffusion_inputs,
)
from .methods.liquidphysicalproperties.viscosity import pure_viscosity


@njit(cache=True)
def phase_diffusion(
    T: float,
    P: float,
    x: FloatArray,
    gas: bool,
    pure: FloatArray,
    diffusion_parameters: FloatArray,
    viscosity: float,
) -> tuple[FloatArray, FloatArray]:
    """Evaluate Maxwell–Stefan diffusion for a gas or liquid phase.

    Parameters
    ----------
    T, P : float
        Temperature in K and absolute pressure in bar.
    x : ndarray
        Phase mole fractions in model order.
    gas : bool
        Select the gas correlation when true and the liquid correlation
        otherwise.
    pure, diffusion_parameters : ndarray
        Pure-component properties and pairwise gas diffusion parameters.
    viscosity : float
        Phase viscosity in Pa s, used as a fallback in the liquid model.

    Returns
    -------
    matrix : ndarray
        Symmetric component-pair diffusion coefficients in m²/s.
    pure_visc : ndarray
        Pure-component viscosities in cP.
    """
    n = len(x)
    pure_visc = np.empty(n)
    matrix = np.empty((n, n))
    for i in range(n):
        pure_visc[i] = pure_viscosity(T, P, pure[i])
    if gas:
        numerator = 2.66e-7 * T**1.5
        for i in range(n):
            for j in range(i, n):
                value = gas_binary_diffusion(
                    T,
                    P,
                    numerator,
                    diffusion_parameters[0, i, j],
                    diffusion_parameters[1, i, j],
                )
                matrix[i, j] = matrix[j, i] = value
    else:
        volumes, solvent = np.empty(n), np.empty(n)
        for i in range(n):
            volumes[i], solvent[i] = liquid_diffusion_inputs(
                T, pure[i], pure_visc[i], viscosity
            )
        for i in range(n):
            matrix[i, i] = volumes[i] * solvent[i]
            for j in range(i + 1, n):
                weight = 0.5 * (1 + x[j] - x[i])
                value = liquid_binary_diffusion(
                    weight, volumes[i] * solvent[j], volumes[j] * solvent[i]
                )
                matrix[i, j] = matrix[j, i] = value
    return matrix, pure_visc
