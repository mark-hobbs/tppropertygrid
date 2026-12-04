"""Time the standalone checksum workload and capture the Numba cold first use."""

import argparse
import importlib.metadata
import json
import os
import platform
import time
from typing import Protocol


class ChecksumRunner(Protocol):
    """Describe the grid checksum callable timed by this benchmark."""

    def __call__(
        self, pressures: int, temperatures: int, /, *, backend: str
    ) -> float: ...


def invoke(
    run: ChecksumRunner, pressures: int, temperatures: int, backend: str
) -> dict[str, float]:
    """Time one checksum call and return the elapsed seconds and checksum."""
    started = time.perf_counter()
    checksum = run(pressures, temperatures, backend=backend)
    return {"seconds": time.perf_counter() - started, "checksum": checksum}


def profile_cuda(pressures: int, temperatures: int) -> dict[str, object]:
    """Collect CUDA stage intervals, flash resource usage and solver diagnostics."""
    import numpy as np

    from benchmarks.benchmark_cuda_phase import gpu_info
    from tppropertygrid import load_model
    from tppropertygrid.cuda.backend import run_cuda
    from tppropertygrid.cuda.flash import flash_kernel

    temperature = (273.15 - 20.0) + 170.0 * np.arange(temperatures) / max(
        1, temperatures - 1
    )
    pressure = 1.0 + 249.0 * np.arange(pressures) / max(1, pressures - 1)
    t, p = np.repeat(temperature, pressures), np.tile(pressure, temperatures)
    model = load_model()
    events_ms: dict[str, float] = {}
    run_cuda(t, p, model, diagnostics=False, timings=events_ms)
    _, counts, _, _, _, _, iterations, status, *_ = run_cuda(
        t, p, model, diagnostics=True
    )
    return {
        "gpu": gpu_info(),
        **(
            {"side_length": pressures}
            if pressures == temperatures
            else {"pressures": pressures, "temperatures": temperatures}
        ),
        "event_intervals": events_ms,
        "flash_registers_per_thread": max(flash_kernel.get_regs_per_thread().values()),
        "flash_local_bytes_per_thread": max(
            flash_kernel.get_local_mem_per_thread().values()
        ),
        "phase_counts": {
            int(k): int(v)
            for k, v in zip(*np.unique(counts, return_counts=True), strict=True)
        },
        "solver_status_counts": {
            int(k): int(v)
            for k, v in zip(*np.unique(status, return_counts=True), strict=True)
        },
        "flash_iterations_p50_p99_max": np.percentile(
            iterations, [50, 99, 100]
        ).tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "parallel", "cuda"), default="cpu")
    grid = parser.add_mutually_exclusive_group()
    grid.add_argument("--sizes", nargs="+", type=int, default=(1, 5, 32, 75, 150))
    grid.add_argument(
        "--shape", nargs=2, type=int, metavar=("PRESSURES", "TEMPERATURES")
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--cuda-profile",
        action="store_true",
        help="record CUDA stage events after the wall-time run",
    )
    args = parser.parse_args()
    shapes = (
        [tuple(args.shape)] if args.shape else [(size, size) for size in args.sizes]
    )
    if min(map(min, shapes)) <= 0 or args.repeats <= 0:
        parser.error("grid dimensions and repeats must be positive")
    if args.cuda_profile and args.backend != "cuda":
        parser.error("--cuda-profile requires --backend cuda")

    started = time.perf_counter()
    from tppropertygrid import property_grid

    report = {
        "backend": args.backend,
        "python": platform.python_version(),
        "numpy": importlib.metadata.version("numpy"),
        "numba": importlib.metadata.version("numba"),
        "affinity": (
            sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else None
        ),
        "numba_num_threads": os.environ.get("NUMBA_NUM_THREADS"),
        "import_seconds": time.perf_counter() - started,
        "sizes": {},
    }
    if args.backend == "cuda":
        report["numba_cuda"] = importlib.metadata.version("numba-cuda")
    for pressures, temperatures in shapes:
        samples = [
            invoke(property_grid, pressures, temperatures, args.backend)
            for _ in range(args.repeats + 1)
        ]
        size = pressures if pressures == temperatures else f"{temperatures}x{pressures}"
        report["sizes"][size] = {"warmup": samples[0], "measurements": samples[1:]}
    if args.cuda_profile:
        report["profile"] = profile_cuda(
            *max(shapes, key=lambda shape: shape[0] * shape[1])
        )
    print(json.dumps(report, indent=2))
