"""Thermodynamic operations for independently indexed TP states."""

from typing import Literal, cast, overload

import numpy as np
from numpy.typing import ArrayLike

from .._cpu import CpuBackend
from ..backend import FlashBackend
from ..model import Model
from ..results import BatchResult
from ..thermo.system import SystemPrEos, _validate_input

_UNSET = object()


class ThermodynamicOperations:
    """Run temperature–pressure calculations for a configured fluid.

    Parameters
    ----------
    system : SystemPrEos
        Fluid supplying the model and current state.
    backend : {'cpu', 'parallel', 'cuda'}, optional
        Serial CPU, threaded CPU or CUDA execution.
    """

    def __init__(self, system: SystemPrEos, *, backend: str = "cpu") -> None:
        self.system = system
        self._backend: FlashBackend
        if backend in ("cpu", "parallel"):
            self._backend = CpuBackend(parallel=backend == "parallel")
        elif backend == "cuda":
            from ..cuda.backend import CudaBackend

            self._backend = CudaBackend()
        else:
            raise ValueError(f"Unknown batch backend {backend!r}")

    @overload
    def tp_flash(self, *, checksum_only: Literal[False] = False) -> None: ...

    @overload
    def tp_flash(
        self, t_k: ArrayLike, p_bar: ArrayLike, *, checksum_only: Literal[False] = False
    ) -> BatchResult: ...

    @overload
    def tp_flash(
        self, t_k: ArrayLike, p_bar: ArrayLike, *, checksum_only: Literal[True]
    ) -> float: ...

    @overload
    def tp_flash(
        self, t_k: ArrayLike, p_bar: ArrayLike, *, checksum_only: bool
    ) -> BatchResult | float: ...

    def tp_flash(
        self,
        t_k: object = _UNSET,
        p_bar: object = _UNSET,
        *,
        checksum_only: bool = False,
    ) -> BatchResult | float | None:
        """Solve equilibrium for the current fluid or for supplied coordinates.

        Parameters
        ----------
        t_k, p_bar : array_like, optional
            Temperature in K and absolute pressure in bar. Supply both to
            evaluate independently of the fluid state, or omit both to store
            equilibrium on the fluid.
        checksum_only : bool, optional
            Return the checksum for an explicitly supplied state or batch. For the
            current fluid, set this option on ``SystemPrEos.init_properties``.

        Returns
        -------
        BatchResult, float or None
            Properties or the checksum for explicit coordinates. With no
            coordinates, the method stores equilibrium and returns ``None``.
        """
        if t_k is _UNSET and p_bar is _UNSET:
            if checksum_only:
                raise TypeError(
                    "Set checksum_only on init_properties() for the current fluid"
                )
            self.system._flash(self._backend)
            return None
        if t_k is _UNSET or p_bar is _UNSET:
            raise TypeError("Supply both temperature and pressure")
        return self._evaluate(
            cast(ArrayLike, t_k), cast(ArrayLike, p_bar), checksum_only=checksum_only
        )

    def _evaluate(
        self, t_k: ArrayLike, p_bar: ArrayLike, *, checksum_only: bool = False
    ) -> BatchResult | float:
        """Validate and broadcast explicit coordinates before evaluating them."""
        temperature, pressure = np.broadcast_arrays(
            np.asarray(t_k, dtype=np.float64),
            np.asarray(p_bar, dtype=np.float64),
        )
        _validate_input(temperature)
        _validate_input(pressure)
        equilibrium = self._backend.flash(self.system.model, temperature, pressure)
        return equilibrium.init_properties(checksum_only=checksum_only)

    def evaluate_tp_batch(self, t_k: ArrayLike, p_bar: ArrayLike) -> BatchResult:
        """Solve independent states using this operation's model and backend.

        Parameters
        ----------
        t_k, p_bar : array_like
            Positive, finite temperatures in K and absolute pressures in bar,
            broadcastable to a common shape.

        Returns
        -------
        BatchResult
            Properties and phase diagnostics in the broadcast input shape.
        """
        return cast(BatchResult, self._evaluate(t_k, p_bar))


def evaluate_tp_batch(
    model: Model, t_k: ArrayLike, p_bar: ArrayLike, *, backend: str = "cpu"
) -> BatchResult:
    """Solve and initialise independent temperature–pressure states.

    Parameters
    ----------
    model : Model
        Fluid composition and model parameters.
    t_k, p_bar : array_like
        Positive, finite temperatures in K and absolute pressures in bar,
        broadcastable to a common shape.
    backend : {'cpu', 'parallel', 'cuda'}, optional
        Serial CPU, threaded CPU or CUDA execution.

    Returns
    -------
    BatchResult
        Properties and phase diagnostics in the broadcast input shape.
    """
    return ThermodynamicOperations(
        SystemPrEos(model), backend=backend
    ).evaluate_tp_batch(t_k, p_bar)
