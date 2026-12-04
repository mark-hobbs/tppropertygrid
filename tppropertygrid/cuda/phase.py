"""Numba CUDA prescribed-composition PR phase evaluator."""

import math

import numpy as np
from numba import cuda
from numpy.typing import ArrayLike

from .._typing import FloatArray, Int8Array
from ..model import A, ALPHA_M, B, R, TC, Model
from ..thermo.phase import PR_D1, PR_D2, SQRT2
from .equations import cubic_z, cuda_jit


@cuda_jit(fastmath=False)
def phase_kernel(
    temperature: FloatArray,
    pressure: FloatArray,
    composition: FloatArray,
    preference: Int8Array,
    pure: FloatArray,
    interaction: FloatArray,
    roots: FloatArray,
    logphi: FloatArray,
) -> None:
    """Write Z and log fugacity coefficients with one thread per supplied phase.

    Composition and fugacity buffers have shape (components, states), so
    adjacent threads access adjacent states for each component.
    """
    state = cuda.grid(1)
    if state >= temperature.size:
        return
    t = temperature[state]
    p = pressure[state]
    n = composition.shape[0]
    a, b = 0.0, 0.0
    for i in range(n):
        ai = math.sqrt(pure[i, A]) * (
            1 + pure[i, ALPHA_M] * (1 - math.sqrt(t / pure[i, TC]))
        )
        cross = 0.0
        for j in range(n):
            aj = math.sqrt(pure[j, A]) * (
                1 + pure[j, ALPHA_M] * (1 - math.sqrt(t / pure[j, TC]))
            )
            cross += ai * aj * interaction[i, j] * composition[j, state]
        logphi[i, state] = cross
        a += composition[i, state] * cross
        b += composition[i, state] * pure[i, B]
    rt = R * t
    ared, bred = p * a / (rt * rt), p * b / rt
    z = cubic_z(ared, bred, PR_D1, PR_D2, preference[state])
    roots[state] = z
    log_volume = math.log(z - bred)
    attraction_term = (
        ared / (2 * SQRT2 * bred) * math.log1p(2 * SQRT2 * bred / (z + PR_D2 * bred))
    )
    for i in range(n):
        ratio = pure[i, B] / b
        logphi[i, state] = (
            ratio * (z - 1)
            - log_volume
            - attraction_term * (2 * logphi[i, state] / a - ratio)
        )


def evaluate_phases_cuda(
    model: Model,
    temperature: ArrayLike,
    pressure: ArrayLike,
    composition: ArrayLike,
    preference: ArrayLike = 0,
    *,
    threads: int = 128,
) -> tuple[FloatArray, FloatArray]:
    """Evaluate the Peng–Robinson EOS for prescribed phase compositions.

    Parameters
    ----------
    model : Model
        Fluid parameters in composition order.
    temperature, pressure : array_like
        Positive, finite coordinates in K and bar absolute.
    composition : array_like
        Normalised mole fractions with the broadcast state shape followed
        by a component axis.
    preference : array_like, optional
        Root preference, broadcast with temperature and pressure. Use -1
        for liquid, 0 for lowest Gibbs energy and 1 for vapour.
    threads : int, optional
        Threads per CUDA block, from 1 to 1024.

    Returns
    -------
    z : ndarray
        Compressibility factors in the broadcast state shape.
    logphi : ndarray
        Log fugacity coefficients in the composition shape.

    Raises
    ------
    RuntimeError
        If CUDA is unavailable.
    ValueError
        If coordinates, compositions, root preferences or thread count are invalid.
    """
    if not cuda.is_available():
        raise RuntimeError(
            "The prescribed-composition kernel requires an accessible CUDA device"
        )
    if not (1 <= threads <= 1024):
        raise ValueError("threads must be in [1, 1024]")
    t, p, branch = np.broadcast_arrays(
        np.asarray(temperature, dtype=np.float64),
        np.asarray(pressure, dtype=np.float64),
        np.asarray(preference),
    )
    x = np.asarray(composition, dtype=np.float64)
    if (
        x.shape != t.shape + (model.feed.size,)
        or np.any(x < 0)
        or not np.all(np.isfinite(x))
        or np.any(abs(x.sum(axis=-1) - 1) > 1e-12)
    ):
        raise ValueError("Each state requires a normalized, finite phase composition")
    if (
        not np.all(np.isin(branch, [-1, 0, 1]))
        or np.any(t <= 0)
        or np.any(p <= 0)
        or not np.all(np.isfinite(t) & np.isfinite(p))
    ):
        raise ValueError(
            "Provide positive finite coordinates and root preference -1, 0 or 1"
        )
    if t.size == 0:
        return np.empty(t.shape), np.empty(x.shape)
    lane_x = np.ascontiguousarray(x.reshape(-1, model.feed.size).T)
    device_t = cuda.to_device(t.ravel())
    device_p = cuda.to_device(p.ravel())
    device_x = cuda.to_device(lane_x)
    device_branch = cuda.to_device(branch.astype(np.int8).ravel())
    device_pure = cuda.to_device(model.pure)
    device_interactions = cuda.to_device(model.interaction)
    roots = cuda.device_array(t.size, dtype=np.float64)
    logphi = cuda.device_array_like(lane_x)
    blocks = (t.size + threads - 1) // threads
    phase_kernel[blocks, threads](
        device_t,
        device_p,
        device_x,
        device_branch,
        device_pure,
        device_interactions,
        roots,
        logphi,
    )
    return roots.copy_to_host().reshape(t.shape), logphi.copy_to_host().T.reshape(
        x.shape
    )
