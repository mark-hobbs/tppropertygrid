"""Time the standalone checksum workload and capture the Numba cold first use."""

import argparse
import importlib.metadata
import json
import os
import platform
import time


def invoke(run, size, backend):
    started = time.perf_counter()
    checksum = run(size, size, backend=backend)
    return {"seconds": time.perf_counter() - started, "checksum": checksum}


def profile_cuda(size):
    import numpy as np

    from benchmarks.benchmark_cuda_phase import gpu_info
    from tppropertygrid import load_model
    from tppropertygrid.cuda_grid import flash_kernel, run_cuda

    temperature = (273.15 - 20.0) + 170.0 * np.arange(size) / max(1, size - 1)
    pressure = 1.0 + 249.0 * np.arange(size) / max(1, size - 1)
    t, p = np.repeat(temperature, size), np.tile(pressure, size)
    model = load_model()
    events_ms = {}
    run_cuda(t, p, model, diagnostics=False, timings=events_ms)
    _, counts, _, _, _, _, iterations, status, *_ = run_cuda(
        t, p, model, diagnostics=True
    )
    return {
        "gpu": gpu_info(),
        "side_length": size,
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
    parser.add_argument("--sizes", nargs="+", type=int, default=(1, 5, 32, 75, 150))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--cuda-profile",
        action="store_true",
        help="record CUDA stage events after the wall-time run",
    )
    args = parser.parse_args()
    if min(args.sizes) <= 0 or args.repeats <= 0:
        parser.error("sizes and repeats must be positive")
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
    for size in args.sizes:
        samples = [
            invoke(property_grid, size, args.backend) for _ in range(args.repeats + 1)
        ]
        report["sizes"][size] = {"warmup": samples[0], "measurements": samples[1:]}
    if args.cuda_profile:
        report["profile"] = profile_cuda(max(args.sizes))
    print(json.dumps(report, indent=2))
