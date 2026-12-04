"""Pressure-corrected pure viscosities used by the liquid diffusion model."""

import math

from ...._numba import njit
from ...._typing import FloatArray
from ....model import OMEGA, PC, TC, V0, V1, V2, V3, VMODEL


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
