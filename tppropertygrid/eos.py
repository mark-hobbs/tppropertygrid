"""Evaluate the Peng–Robinson mixture equation of state.

The cubic root selection is shared with the Soave–Redlich–Kwong methane
reference used by the transport correlations. Pressure is in bar absolute
and molar volume is scaled in units of 10⁻⁵ m³/mol.
"""

from collections.abc import Callable
import math

import numpy as np

from ._numba import njit
from ._typing import FloatArray
from .model import (
    A,
    ALPHA_M,
    B,
    MASS,
    R,
    REFERENCE_PRESSURE,
    REFERENCE_TEMPERATURE,
    TC,
    VCOR,
    VCOR_T,
)

SQRT2 = math.sqrt(2.0)
PR_D1, PR_D2 = 1.0 + SQRT2, 1.0 - SQRT2


CubicExtrema = Callable[[float, float, float, float], tuple[float, float]]
CaloricProperties = tuple[
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
]


@njit(cache=True)
def attraction(T: float, pure: FloatArray, interaction: FloatArray) -> FloatArray:
    """Build the classic Peng–Robinson attraction matrices.

    Parameters
    ----------
    T : float
        Temperature in K.
    pure : ndarray
        Pure-component parameters in model order.
    interaction : ndarray
        Pairwise factors ``1 - k_ij``.

    Returns
    -------
    ndarray of shape (3, n, n)
        Pairwise attraction terms and their first and second temperature
        derivatives, for ``n`` components.
    """
    n = len(pure)
    terms = np.empty((3, n))
    for i in range(n):
        scale = math.sqrt(pure[i, A])
        reduced = math.sqrt(T / pure[i, TC])
        coefficient = scale * pure[i, ALPHA_M] * reduced
        terms[0, i] = scale * (1 + pure[i, ALPHA_M]) - coefficient
        terms[1, i] = -0.5 * coefficient / T
        terms[2, i] = 0.25 * coefficient / (T * T)
    matrices = np.empty((3, n, n))
    for i in range(n):
        for j in range(n):
            factor = interaction[i, j]
            matrices[0, i, j] = factor * terms[0, i] * terms[0, j]
            matrices[1, i, j] = factor * (
                terms[1, i] * terms[0, j] + terms[0, i] * terms[1, j]
            )
            matrices[2, i, j] = factor * (
                terms[2, i] * terms[0, j]
                + terms[0, i] * terms[2, j]
                + 2 * terms[1, i] * terms[1, j]
            )
    return matrices


@njit(cache=True)
def cubic_extrema(
    c2: float, c1: float, c0: float, minimum: float
) -> tuple[float, float]:
    """Find the outer real roots of a monic cubic above a lower bound.

    Parameters
    ----------
    c2, c1, c0 : float
        Coefficients of the quadratic, linear and constant terms.
    minimum : float
        Exclusive lower bound for an admissible root.

    Returns
    -------
    tuple of float
        Lower and upper admissible outer roots. Repeat a single admissible
        root or return two NaNs when no outer root meets the bound.
    """
    shift = c2 / 3
    p = c1 / 3 - shift * shift
    q = 0.5 * (c0 + shift * (2 * shift * shift - c1))
    discriminant = q * q + p * p * p
    if discriminant > 0 or p >= 0:
        radicand = -q - math.copysign(math.sqrt(max(0.0, discriminant)), q)
        u = math.copysign(abs(radicand) ** (1 / 3), radicand)
        z = (u - p / u if u != 0 else 0.0) - shift
        return (z, z) if z > minimum else (np.nan, np.nan)

    radius = math.sqrt(-p)
    angle = math.acos(min(1.0, max(-1.0, -q / (radius * radius * radius)))) / 3
    high = 2 * radius * math.cos(angle) - shift
    low = 2 * radius * math.cos(angle + 2 * math.pi / 3) - shift
    if low <= minimum:
        low = high  # the middle (mechanically unstable) root is never selected
    return (low, high) if high > minimum else (np.nan, np.nan)


def cubic_solver(
    extrema: CubicExtrema,
) -> Callable[[float, float, float, float, int], float]:
    """Build a branch selector around a CPU or CUDA cubic root finder.

    Passing the root finder explicitly lets both backends compile the same
    branch selection logic.
    """

    def solve(Ared: float, Bred: float, d1: float, d2: float, preference: int) -> float:
        """Return the compressibility factor for the selected cubic EOS root.

        Parameters
        ----------
        Ared, Bred : float
            Dimensionless attraction and covolume parameters.
        d1, d2 : float
            Constants in the attraction denominator of the cubic EOS.
        preference : {-1, 0, 1}
            Select the liquid root, the lowest Gibbs energy root, or the vapour
            root, respectively.

        Returns
        -------
        float
            Selected compressibility factor, or NaN if no root is admissible.
        """
        product = d1 * d2
        delta = d1 + d2
        lo, hi = extrema(
            (delta - 1) * Bred - 1,
            Ared - delta * Bred + (product - delta) * Bred**2,
            -Ared * Bred - product * Bred**2 * (1 + Bred),
            Bred,
        )
        if lo == hi or preference == -1:
            return lo
        if preference == 1:
            return hi
        coefficient = Ared / ((d1 - d2) * Bred)
        dg = (
            hi
            - lo
            - math.log((hi - Bred) / (lo - Bred))
            - coefficient
            * (
                math.log1p((d1 - d2) * Bred / (hi + d2 * Bred))
                - math.log1p((d1 - d2) * Bred / (lo + d2 * Bred))
            )
        )
        return lo if dg > 0 else hi

    return solve


cubic_z = njit(cache=True)(cubic_solver(cubic_extrema))


@njit(cache=True)
def phase_into(
    T: float,
    P: float,
    x: FloatArray,
    aij: FloatArray,
    pure: FloatArray,
    preference: int,
    cross: FloatArray,
) -> tuple[float, float, float]:
    """Evaluate a prescribed phase using caller-owned component storage.

    Parameters
    ----------
    T, P : float
        Temperature in K and absolute pressure in bar.
    x : ndarray
        Phase mole fractions in model order.
    aij, pure : ndarray
        Pairwise attraction terms at ``T`` and pure-component parameters.
    preference : {-1, 0, 1}
        Select the liquid, lowest Gibbs energy or vapour root, respectively.
    cross : ndarray
        Component scratch array overwritten with log fugacity coefficients.

    Returns
    -------
    z, a, b : float
        Compressibility factor, mixture attraction parameter and covolume.
    """
    n = len(x)
    a, b = 0.0, 0.0
    for i in range(n):
        value = 0.0
        for j in range(n):
            value += aij[i, j] * x[j]
        cross[i] = value
        a += x[i] * value
        b += x[i] * pure[i, B]
    rt = R * T
    Ared, Bred = P * a / (rt * rt), P * b / rt
    z = cubic_z(Ared, Bred, PR_D1, PR_D2, preference)
    log_volume = math.log(z - Bred)
    attraction_term = (
        Ared / (2 * SQRT2 * Bred) * math.log1p(2 * SQRT2 * Bred / (z + PR_D2 * Bred))
    )
    for i in range(n):
        ratio = pure[i, B] / b
        cross[i] = (
            ratio * (z - 1) - log_volume - attraction_term * (2 * cross[i] / a - ratio)
        )
    return z, a, b


@njit(cache=True)
def phase(
    T: float,
    P: float,
    x: FloatArray,
    aij: FloatArray,
    pure: FloatArray,
    preference: int = 0,
) -> tuple[float, FloatArray, float, float]:
    """Return Z, log fugacity coefficients and mixture parameters a and b.

    See Also
    --------
    phase_into : Input units and branch choices for the caller-owned variant.
    """
    logphi = np.empty(len(x))
    z, a, b = phase_into(T, P, x, aij, pure, preference, logphi)
    return z, logphi, a, b


@njit(cache=True)
def phase_caloric(
    T: float,
    P: float,
    x: FloatArray,
    matrices: FloatArray,
    pure: FloatArray,
    cp: FloatArray,
    z: float,
) -> CaloricProperties:
    """Evaluate caloric and volumetric properties at a known phase root.

    Parameters
    ----------
    T, P : float
        Temperature in K and absolute pressure in bar.
    x : ndarray
        Phase mole fractions in model order.
    matrices : ndarray
        Attraction matrix and its first two temperature derivatives.
    pure, cp : ndarray
        Pure-component parameters and ideal-gas heat capacity coefficients.
    z : float
        Compressibility factor of the selected phase.

    Returns
    -------
    tuple of float
        In order, scaled molar volume, attraction, covolume, first and second
        attraction derivatives, pressure derivatives with respect to
        temperature and scaled volume, molar mass (kg/mol), corrected density
        (kg/m³), molar enthalpy (J/mol), molar entropy and heat capacities
        Cp, Cv and ideal-gas Cp (J/(mol K)), and sound speed (m/s).
    """
    n = len(x)
    a, at, att, b, mass, correction = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    cp0, h0, s0 = 0.0, 0.0, 0.0
    tr = REFERENCE_TEMPERATURE
    for i in range(n):
        b += x[i] * pure[i, B]
        mass += x[i] * pure[i, MASS]
        correction += x[i] * (pure[i, VCOR] + pure[i, VCOR_T] * (T - 288.15))
        for j in range(n):
            weight = x[i] * x[j]
            a += weight * matrices[0, i, j]
            at += weight * matrices[1, i, j]
            att += weight * matrices[2, i, j]
        for k in range(5):
            c = x[i] * cp[i, k]
            cp0 += c * T**k
            h0 += c * (T ** (k + 1) - tr ** (k + 1)) / (k + 1)
            if k > 0:
                s0 += c * (T**k - tr**k) / k
            else:
                s0 += c * math.log(T / tr)
        if x[i] > 1e-100:
            s0 -= R * x[i] * math.log(x[i])
    v = z * R * T / P
    denominator = (v + PR_D1 * b) * (v + PR_D2 * b)
    log_term = math.log1p((PR_D1 - PR_D2) * b / (v + PR_D2 * b)) / ((PR_D1 - PR_D2) * b)
    dpdt = R / (v - b) - at / denominator
    dpdv = -R * T / (v - b) ** 2 + a * (2 * v + 2 * b) / denominator**2
    h = h0 + R * T * (z - 1) + (T * at - a) * log_term
    s = (
        s0
        - R * math.log(P / REFERENCE_PRESSURE)
        + R * math.log((v - b) * P / (R * T))
        + at * log_term
    )
    cv = cp0 - R + T * att * log_term
    cp_phase = cv - T * dpdt**2 / dpdv
    density = 1e5 * mass / (v - correction)
    speed = math.sqrt(-v * v * dpdv * cp_phase / (mass * cv))
    return v, a, b, at, att, dpdt, dpdv, mass, density, h, s, cp_phase, cv, cp0, speed
