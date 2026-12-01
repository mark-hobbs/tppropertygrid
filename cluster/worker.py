"""Run this repository's benchmarks inside a Slurm/Pyxis allocation."""

import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def run_json(results, name, module, *arguments, env=None):
    """Keep a partial stdout file and stderr in run.log if a child fails."""
    command = [sys.executable, "-m", module, *map(str, arguments)]
    print(f"Running {name}: {' '.join(command)}", flush=True)
    with (results / name).open("w") as output:
        subprocess.run(command, cwd=ROOT, env=env, stdout=output, check=True)
    return json.loads((results / name).read_text())


def metadata():
    from numba import cuda

    if cuda.config.ENABLE_CUDASIM or not cuda.is_available():
        raise RuntimeError("A real, accessible CUDA GPU is required")
    device = cuda.get_current_device()
    source_paths = sorted(
        [
            *ROOT.glob("tppropertygrid/**/*.py"),
            *ROOT.glob("benchmarks/*.py"),
            *ROOT.glob("cluster/*.py"),
            ROOT / "cluster/run.sh",
            ROOT / "tppropertygrid/data/model-v1.json",
            ROOT / "pyproject.toml",
            ROOT / "uv.lock",
        ]
    )
    return {
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "hostname": platform.node(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "packages": {
            name: version(name) for name in ("numpy", "numba", "numba-cuda", "llvmlite")
        },
        "gpu": {
            "name": (
                device.name.decode() if isinstance(device.name, bytes) else device.name
            ),
            "compute_capability": device.compute_capability,
            "memory_bytes": cuda.current_context().get_memory_info().total,
        },
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "environment": {
            key: os.environ.get(key)
            for key in (
                "CUDA_VISIBLE_DEVICES",
                "SLURM_CPUS_PER_TASK",
                "NUMBA_NUM_THREADS",
                "NUMBA_CACHE_DIR",
                "CUDA_CACHE_PATH",
            )
        },
        "source_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in source_paths
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "smoke", "bench"))
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--sizes", default="1 5 32 75 150")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    try:
        sizes = [int(value) for value in args.sizes.split()]
    except ValueError:
        parser.error("sizes must be positive integers")
    if not sizes or min(sizes) <= 0 or args.repeats <= 0:
        parser.error("sizes and repeats must be positive")
    args.results.mkdir(parents=True, exist_ok=True)
    save(args.results / "metadata.json", metadata())
    if args.mode == "prepare":
        print("Locked dependencies installed; GPU access verified.", flush=True)
        return

    # Timing children are fresh processes. Run them before tests or validation
    # compile the kernels, and reuse this allocation's initially empty caches.
    if args.mode == "bench":
        for name in ("cuda-cold.json", "cuda-cached.json"):
            run_json(
                args.results,
                name,
                "benchmarks.benchmark_cpu",
                "--backend",
                "cuda",
                "--shape",
                150,
                150,
                "--repeats",
                args.repeats,
            )

    run_json(
        args.results,
        "cuda.json",
        "benchmarks.benchmark_cpu",
        "--backend",
        "cuda",
        "--sizes",
        *(sizes if args.mode == "bench" else [5]),
        "--repeats",
        args.repeats,
        "--cuda-profile",
    )

    # Explicit GPU detection above prevents pytest's hardware skips from being
    # mistaken for a successful GPU smoke check.
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "tests/test_cuda_phase.py",
            "tests/test_cuda_grid.py",
        ],
        cwd=ROOT,
        check=True,
    )
    if args.mode == "smoke":
        return

    for backend, threads in (
        ("cpu", "1"),
        ("parallel", os.environ["SLURM_CPUS_PER_TASK"]),
    ):
        env = dict(os.environ, NUMBA_NUM_THREADS=threads)
        run_json(
            args.results,
            f"{backend}.json",
            "benchmarks.benchmark_cpu",
            "--backend",
            backend,
            "--sizes",
            *sizes,
            "--repeats",
            args.repeats,
            env=env,
        )

    # This validator exits 1 on known Java history differences even when the
    # GPU matches the independent CPU solver. Preserve its report and enforce
    # GPU/CPU agreement explicitly, without suppressing unrelated failures.
    report_path = args.results / "validation.json"
    validation = subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.validate_port",
            "benchmarks/fixtures/150x150.npz",
            "--backend",
            "cuda",
            "--compare-cpu",
            "--report",
            str(report_path),
        ],
        cwd=ROOT,
    )
    if validation.returncode not in (0, 1) or not report_path.exists():
        raise RuntimeError("Full-grid validation failed to produce a report")
    report = json.loads(report_path.read_text())
    if not report["compiled_cpu"]["passed"] or report["solver_failures"]:
        raise RuntimeError(f"GPU/CPU validation failed; see {report_path}")
    print(
        f"GPU/CPU validation passed. Strict Java acceptance: {report['passed']}; "
        f"Java differing cells: {report['failed_cells']}. See {report_path}.",
        flush=True,
    )


if __name__ == "__main__":
    main()
