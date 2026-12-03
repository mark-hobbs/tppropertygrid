"""Thermodynamic operations for independently indexed TP states."""

from typing import Literal, cast, overload

import numpy as np
from numpy.typing import ArrayLike

from ._cpu import CpuBackend
from .backend import FlashBackend
from .model import Model
from .results import BatchResult
from .thermo import SystemPrEos, _validate_input

_UNSET = object()


class ThermodynamicOperations:
    """Evaluate TP batches for a configured system on the selected backend."""

    def __init__(self, system: SystemPrEos, *, backend: str = "cpu") -> None:
        self.system = system
        self._backend: FlashBackend
        if backend in ("cpu", "parallel"):
            self._backend = CpuBackend(parallel=backend == "parallel")
        elif backend == "cuda":
            from .cuda.backend import CudaBackend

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
        """Find phase equilibrium at the fluid's current temperature and pressure.

        Calling with explicit T and P also initialises and returns properties, or
        their checksum with `checksum_only=True`, independently of the fluid's state.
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
        temperature, pressure = np.broadcast_arrays(
            np.asarray(t_k, dtype=np.float64),
            np.asarray(p_bar, dtype=np.float64),
        )
        _validate_input(temperature)
        _validate_input(pressure)
        equilibrium = self._backend.flash(self.system.model, temperature, pressure)
        return equilibrium.init_properties(checksum_only=checksum_only)

    def evaluate_tp_batch(self, t_k: ArrayLike, p_bar: ArrayLike) -> BatchResult:
        """Solve and evaluate independent states, broadcasting K and bara inputs."""
        return cast(BatchResult, self._evaluate(t_k, p_bar))


def evaluate_tp_batch(
    model: Model, t_k: ArrayLike, p_bar: ArrayLike, *, backend: str = "cpu"
) -> BatchResult:
    """Solve independently indexed dry PT states. Inputs broadcast to a common shape."""
    return ThermodynamicOperations(
        SystemPrEos(model), backend=backend
    ).evaluate_tp_batch(t_k, p_bar)
