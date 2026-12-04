"""Evaluate methane-reference transport and binary diffusion correlations.

These scalar routines implement the benchmark's corresponding-states
transport calculation and are shared by the CPU and CUDA solvers.
"""

import math

import numpy as np

from ._numba import njit
from ._typing import FloatArray
from .eos import cubic_z
from .model import (
    A,
    ALPHA_M,
    B,
    MASS,
    OMEGA,
    PC,
    R,
    RHO_L,
    TC,
    VC,
    VMODEL,
    V0,
    V1,
    V2,
    V3,
)


@njit(cache=True)
def methane_volume(T: float, P: float, methane: FloatArray) -> float:
    """Return the uncorrected SRK methane molar volume in units of 10⁻⁵ m³/mol."""
    rt = R * T
    a = methane[A] * (1 + methane[ALPHA_M] * (1 - math.sqrt(T / methane[TC]))) ** 2
    z = cubic_z(a * P / (rt * rt), methane[B] * P / rt, 1.0, 0.0, 0)
    return z * rt / P


@njit(cache=True)
def dilute(T: float, coefficients: FloatArray) -> float:
    """Evaluate the nine-term dilute-gas transport series in temperature."""
    result = 0.0
    for i in range(9):
        result += coefficients[i] * T ** ((i - 3) / 3.0)
    return result


@njit(cache=True)
def dense(
    T: float, density: float, red_density: float, coefficients: FloatArray
) -> float:
    """Evaluate the density-dependent methane transport correction."""
    j = coefficients
    exponent = density**0.1 * (j[1] + j[2] / T**1.5)
    exponent += red_density * math.sqrt(density) * (j[4] + j[5] / T + j[6] / T**2)
    return math.exp(j[0] + j[3] / T) * math.expm1(exponent)


@njit(cache=True)
def reference_transport(
    T: float,
    P: float,
    methane: FloatArray,
    coefficients: FloatArray,
    conductivity: bool,
) -> tuple[float, float]:
    """Evaluate the methane reference viscosity or thermal conductivity.

    Returns
    -------
    value : float
        Viscosity in Pa s if ``conductivity=False``, otherwise W/(m K).
    volume : float
        Uncorrected methane molar volume in units of 10⁻⁵ m³/mol.
    """
    v = methane_volume(T, P, methane)
    rho = 100 * methane[MASS] / v  # g/cm³; the reference uses uncorrected SRK volume
    red_density = 100 / v / 10.15 - 1
    switch = (math.tanh(T - 90.69) + 1) / 2
    value = dilute(T, coefficients[0])
    if conductivity:
        value += (-0.25276292 + 0.33432859 * (1.12 - math.log(T / 168)) ** 2) * rho
    else:
        value += (1.696985927 - 0.133372346 * (1.4 - math.log(T / 168)) ** 2) * rho
    value += switch * dense(T, rho, red_density, coefficients[1])
    value += (1 - switch) * dense(T, rho, red_density, coefficients[2])
    if conductivity and T > 400:
        value *= max(0.70, 1 - 9e-4 * (T - 400))
    return value * (1e-3 if conductivity else 1e-7), v


@njit(cache=True)
def low_pressure_viscosity(T: float, coefficients: FloatArray) -> float:
    """Evaluate the low-pressure methane viscosity in Pa s."""
    rho = 101325 / R / T / 1000
    switch = (math.tanh(T - 90.69) + 1) / 2
    return 1e-7 * (
        dilute(T, coefficients[0])
        + switch * dense(T, rho, rho / 10.15 - 1, coefficients[1])
    )


@njit(cache=True)
def conductivity_alpha(
    red_density: float, x: FloatArray, pure: FloatArray, methane_mass: float
) -> tuple[float, float]:
    """Return the methane and mixture scaling factors for thermal conductivity."""
    factor = 6.004e-4 * red_density**2.043
    ref = 1 + factor * (1000 * methane_mass) ** 1.086
    mixture = 0.0
    for i in range(len(x)):
        mixture += x[i] * math.sqrt(1 + factor * (1000 * pure[i, MASS]) ** 1.086)
    return ref, mixture * mixture


@njit(cache=True)
def pfct(
    T: float,
    P: float,
    x: FloatArray,
    pure: FloatArray,
    cp0: float,
    csp: FloatArray,
    methane: FloatArray,
    methane_cp: FloatArray,
    correlations: FloatArray,
) -> tuple[float, float, float, float, float, float, float, float]:
    """Evaluate phase transport using the PFCT corresponding-states correlation.

    Parameters
    ----------
    T, P : float
        Temperature in K and absolute pressure in bar.
    x : ndarray
        Phase mole fractions in model order.
    pure, csp : ndarray
        Pure-component parameters and pairwise corresponding-states factors.
    cp0 : float
        Ideal-gas molar heat capacity in J/(mol K).
    methane, methane_cp, correlations : ndarray
        Reference methane parameters, heat capacity and transport coefficients.

    Returns
    -------
    tuple of float
        Dynamic viscosity (Pa s), thermal conductivity (W/(m K)), then methane
        reference temperature, pressure and molar volume for viscosity and
        again for conductivity. Reference units are K, bar and 10⁻⁵ m³/mol.
    """
    volume, weighted_temperature, m1, m2 = 0.0, 0.0, 0.0, 0.0
    for i in range(len(x)):
        mass = pure[i, MASS]
        m1 += x[i] * mass
        m2 += x[i] * mass * mass
        for j in range(len(x)):
            weight = x[i] * x[j]
            volume += weight * csp[0, i, j]
            weighted_temperature += weight * csp[1, i, j]
    tc = weighted_temperature / volume
    pc = 8 * weighted_temperature / (volume * volume)
    mass = m1 + 1.304e-4 * ((m2 / m1) ** 2.303 - m1**2.303)
    t_ratio, p_ratio, m_ratio = tc / methane[TC], pc / methane[PC], mass / methane[MASS]
    base_t, base_p = T / t_ratio, P / p_ratio
    base_v = methane_volume(base_t, base_p, methane)
    scale = t_ratio ** (-1 / 6) * p_ratio ** (2 / 3)

    red = 100 / base_v / 10.15
    factor = 7.378e-3 * red**1.847
    ref_alpha = 1 + factor * (methane[MASS] * 1000) ** 0.5173
    mix_alpha = 1 + factor * (mass * 1000) ** 0.5173
    ratio = ref_alpha / mix_alpha
    visc_t, visc_p = base_t * ratio, base_p * ratio
    visc_v = base_v
    if visc_t < 75:
        mol_mass = m1 * 1000 * max(1.0, math.sqrt(m2 / (1.5 * m1 * m1)))
        sign = -1.0 if T > 564.49 else 1.0
        term = -0.07955 - sign * 0.01101 * mol_mass - 371.8 / T + 6.215 * mol_mass / T
        heavy = 10**term * 1e-3 * (1 + 0.008 * (P - 1))
        if visc_t < 65:
            viscosity = heavy
            visc_t, visc_p = base_t, base_p
        else:
            ref, visc_v = reference_transport(
                visc_t, visc_p, methane, correlations[:3], False
            )
            light = ref * scale * math.sqrt(m_ratio) / ratio
            weight = (75 - visc_t) / 10
            viscosity = (1 - weight) * light + weight * heavy
    else:
        ref, visc_v = reference_transport(
            visc_t, visc_p, methane, correlations[:3], False
        )
        viscosity = ref * scale * math.sqrt(m_ratio) / ratio

    red = 100 / base_v / 10.1521197
    ref_alpha, mix_alpha = conductivity_alpha(red, x, pure, methane[MASS])
    ratio = ref_alpha / mix_alpha
    cond_t, cond_p = base_t * ratio, base_p * ratio
    cp_ref = 0.0
    for i in range(5):
        cp_ref += methane_cp[i] * cond_t**i
    f = 1 + 0.053432 * red - 0.030182 * red**2 - 0.029725 * red**3
    internal_ref = (
        1.18653
        * low_pressure_viscosity(cond_t, correlations[:3])
        * (cp_ref - 2.5 * R)
        * f
        / methane[MASS]
    )
    low_red = 101325 / R / T / 1e3 / 10.15
    ref_alpha, mix_alpha = conductivity_alpha(low_red, x, pure, methane[MASS])
    low_ratio = mix_alpha / ref_alpha
    low_visc = (
        low_pressure_viscosity(base_t * low_ratio, correlations[:3])
        * scale
        * math.sqrt(m_ratio)
        * low_ratio
    )
    internal_mixture = 1.18653 * low_visc * (cp0 - 2.5 * R) * f / mass
    ref_cond, cond_v = reference_transport(
        cond_t, cond_p, methane, correlations[3:], True
    )
    conductivity = (
        scale / math.sqrt(m_ratio) / ratio * (ref_cond - internal_ref)
        + internal_mixture
    )
    return viscosity, conductivity, visc_t, visc_p, visc_v, cond_t, cond_p, cond_v


@njit(cache=True)
def pure_viscosity(T: float, P: float, component: FloatArray) -> float:
    """Evaluate pressure-corrected pure-component viscosity in cP."""
    tr = T / component[TC]
    if tr > 1:
        return 0.5
    model = component[VMODEL]
    a, b, c, d = component[V0], component[V1], component[V2], component[V3]
    if model == 1:
        value = a * T**b
    elif model == 2:
        value = 0.0
    elif model == 3:
        value = math.exp(a + b / T + c * T + d * T**2)
    elif model == 4:
        value = 10 ** (a * (1 / T - 1 / b))
    else:
        value = 0.7
    pr = P / component[PC]
    aa = 0.9991 - 4.674e-4 / (1.0523 * tr ** (-0.03877) - 1.0513)
    dd = 0.3257 / (1.0039 - tr**2.573) ** 0.2906 - 0.2086
    cc = (
        -0.07921
        + 2.1616 * tr
        - 13.4040 * tr**2
        + 44.1706 * tr**3
        - 84.8291 * tr**4
        + 96.1209 * tr**5
        - 59.8127 * tr**6
        + 15.6719 * tr**7
    )
    pressure_correction: float = (1 + dd * (pr / 2.118) ** aa) / (
        1 + cc * component[OMEGA] * pr
    )
    viscosity: float = value * (pressure_correction + 1) / 2
    return viscosity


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
