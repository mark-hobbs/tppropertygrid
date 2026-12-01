"""Thermodynamic operations for independently indexed TP states."""

import numpy as np

from ._cpu import CpuBackend
from .model import Model
from .results import BatchResult
from .thermo import SystemPrEos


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

    def evaluate_tp_batch(self, T_K, P_bar) -> BatchResult:
        """Solve and evaluate independent states, broadcasting K and bara inputs."""
        temperature, pressure = np.broadcast_arrays(
            np.asarray(T_K, dtype=np.float64), np.asarray(P_bar, dtype=np.float64)
        )
        if np.any((temperature <= 0) | ~np.isfinite(temperature)) or np.any(
            (pressure <= 0) | ~np.isfinite(pressure)
        ):
            raise ValueError(
                "Temperature and absolute pressure must be positive finite numbers"
            )
        return self._backend.evaluate(self.system.model, temperature, pressure)

    def _checksum_inputs(self, temperature, pressure):
        return self._backend.checksum_inputs(self.system.model, temperature, pressure)


def evaluate_tp_batch(model: Model, T_K, P_bar, *, backend="cpu") -> BatchResult:
    """Solve independently indexed dry PT states. Inputs broadcast to a common shape."""
    return ThermodynamicOperations(
        SystemPrEos(model), backend=backend
    ).evaluate_tp_batch(T_K, P_bar)
