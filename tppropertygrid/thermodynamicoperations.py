"""Thermodynamic operations for independently indexed TP states."""

import numpy as np

from ._cpu import CpuBackend
from .model import Model
from .results import BatchResult
from .thermo import SystemPrEos, _validate_input

_UNSET = object()


class ThermodynamicOperations:
    """Evaluate TP batches for a configured system on the selected backend."""

    def __init__(self, system: SystemPrEos, *, backend="cpu"):
        self.system = system
        if backend in ("cpu", "parallel"):
            self._backend = CpuBackend(parallel=backend == "parallel")
        elif backend == "cuda":
            from .cuda_grid import CudaBackend

            self._backend = CudaBackend()
        else:
            raise ValueError(f"Unknown batch backend {backend!r}")

    def TPflash(self, T_K=_UNSET, P_bar=_UNSET, *, checksum_only=False):
        """Find phase equilibrium at the fluid's current temperature and pressure.

        Calling with explicit T and P also initialises and returns properties, or
        their checksum with `checksum_only=True`, independently of the fluid's state.
        """
        if T_K is _UNSET and P_bar is _UNSET:
            if checksum_only:
                raise TypeError(
                    "Set checksum_only on initProperties() for the current fluid"
                )
            self.system._flash(self._backend)
            return
        if T_K is _UNSET or P_bar is _UNSET:
            raise TypeError("Supply both temperature and pressure")
        return self._evaluate(T_K, P_bar, checksum_only=checksum_only)

    def _evaluate(self, T_K, P_bar, *, checksum_only=False):
        temperature, pressure = np.broadcast_arrays(
            np.asarray(T_K, dtype=np.float64), np.asarray(P_bar, dtype=np.float64)
        )
        _validate_input(temperature)
        _validate_input(pressure)
        equilibrium = self._backend.flash(self.system.model, temperature, pressure)
        return equilibrium.init_properties(checksum_only=checksum_only)

    def evaluate_tp_batch(self, T_K, P_bar) -> BatchResult:
        """Solve and evaluate independent states, broadcasting K and bara inputs."""
        return self._evaluate(T_K, P_bar)


def evaluate_tp_batch(model: Model, T_K, P_bar, *, backend="cpu") -> BatchResult:
    """Solve independently indexed dry PT states. Inputs broadcast to a common shape."""
    return ThermodynamicOperations(
        SystemPrEos(model), backend=backend
    ).evaluate_tp_batch(T_K, P_bar)
