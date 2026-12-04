"""Validate CUDA phase evaluation and compare CPU and GPU timings on generated inputs."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import time
from typing import TypedDict

import numpy as np
from numba import cuda, get_num_threads, prange, set_num_threads

from tppropertygrid._numba import njit
from tppropertygrid._typing import FloatArray, Int8Array
from benchmarks.check import load_fixture
from tppropertygrid import Model, load_model
from tppropertygrid.cuda.phase import evaluate_phases_cuda, phase_kernel
from tppropertygrid.thermo.mixingrule import attraction
from tppropertygrid.thermo.phase import phase

PhaseOutputs = tuple[FloatArray, FloatArray]


class CpuTiming(TypedDict):
    """Store a CPU thread count and first-call and warm timings in milliseconds."""

    threads: int
    first_call_ms: float
    wall_ms: list[float]


FIXTURE = Path(__file__).resolve().parent / "fixtures" / "150x150.npz"


@njit
def reference_branches(
    temperature: FloatArray,
    pressure: FloatArray,
    composition: FloatArray,
    java_z: FloatArray,
    pure: FloatArray,
    interaction: FloatArray,
) -> tuple[FloatArray, FloatArray, Int8Array]:
    """Return CPU roots, log fugacity and the branch closest to each Java root."""
    roots = np.empty(len(temperature))
    logphi = np.empty_like(composition)
    branches = np.empty(len(temperature), dtype=np.int8)
    for i in range(len(temperature)):
        t, p, x = temperature[i], pressure[i], composition[i]
        matrix = attraction(t, pure, interaction)[0]
        low, phi_low, _, _ = phase(t, p, x, matrix, pure, -1)
        high, phi_high, _, _ = phase(t, p, x, matrix, pure, 1)
        use_low = abs(low - java_z[i]) <= abs(high - java_z[i])
        roots[i] = low if use_low else high
        logphi[i] = phi_low if use_low else phi_high
        branches[i] = -1 if use_low else 1
    return roots, logphi, branches


def validate(model: Model, fixture: Path) -> dict[str, int | float | list[int]]:
    """Check CUDA phases against Java and CPU roots and across launch geometries."""
    ref = load_fixture(fixture)
    active = ref["phase_identity"] >= 0
    temperature = np.broadcast_to(ref["temperature"][..., None], active.shape)[active]
    pressure = np.broadcast_to(ref["pressure"][..., None], active.shape)[active]
    composition, java_z = ref["composition"][active], ref["z"][active]

    # Tiny retained phases can carry sub-1e-11 normalization drift in the Java export.
    sums = composition.sum(axis=1, keepdims=True)
    max_sum_error = float(np.max(abs(sums - 1)))
    if max_sum_error > 1e-8:
        raise ValueError(
            "Java phase fractions fail the model's composition sum tolerance"
        )
    composition /= sums

    # Java exports its selected Z. Recover the matching prescribed-composition root branch.
    cpu_z, cpu_phi, branch = reference_branches(
        temperature, pressure, composition, java_z, model.pure, model.interaction
    )
    inputs = (model, temperature, pressure, composition, branch)
    z, phi = evaluate_phases_cuda(*inputs, threads=128)
    repeated_z, repeated_phi = evaluate_phases_cuda(*inputs, threads=64)
    np.testing.assert_array_equal(z, repeated_z)
    np.testing.assert_array_equal(phi, repeated_phi)
    np.testing.assert_allclose(z, java_z, rtol=0, atol=1e-8)
    np.testing.assert_allclose(z, cpu_z, rtol=0, atol=1e-8)
    np.testing.assert_allclose(phi, cpu_phi, rtol=0, atol=1e-8)
    return {
        "states": len(z),
        "maximum_java_composition_sum_error_before_normalization": max_sum_error,
        "maximum_absolute_Z_difference_vs_java": float(np.max(abs(z - java_z))),
        "maximum_absolute_Z_difference_vs_cpu": float(np.max(abs(z - cpu_z))),
        "maximum_absolute_log_phi_difference_vs_cpu": float(np.max(abs(phi - cpu_phi))),
        "identical_across_launches_threads": [64, 128],
    }


def gpu_info() -> dict[str, str]:
    """Query NVIDIA device and driver metadata for the active CUDA device."""
    device_uuid = cuda.get_current_device().uuid
    if isinstance(device_uuid, bytes):
        device_uuid = device_uuid.decode()
    fields = (
        "name",
        "driver_version",
        "compute_cap",
        "memory.total",
        "power.limit",
        "pstate",
    )
    output = subprocess.check_output(
        [
            "nvidia-smi",
            f"--id={device_uuid}",
            "--query-gpu=" + ",".join(fields),
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return dict(
        zip(fields, (value.strip() for value in output.split(",")), strict=True)
    )


@njit
def mixing_by_temperature(
    temperature_axis: FloatArray, pure: FloatArray, interaction: FloatArray
) -> FloatArray:
    """Build one attraction matrix per temperature for the timing grid."""
    n = pure.shape[0]
    matrices = np.empty((temperature_axis.size, n, n))
    for i, temperature in enumerate(temperature_axis):
        matrices[i] = attraction(temperature, pure, interaction)[0]
    return matrices


def cpu_phase_grid(
    temperature: FloatArray,
    pressure: FloatArray,
    composition: FloatArray,
    temperature_axis: FloatArray,
    pure: FloatArray,
    interaction: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Evaluate prescribed phases on a square, temperature-major grid.

    Reuse one attraction matrix across each row of pressure points.
    """
    matrices = mixing_by_temperature(temperature_axis, pure, interaction)
    z = np.empty(temperature.size)
    logphi = np.empty_like(composition)
    for i in prange(temperature.size):
        matrix = matrices[i // temperature_axis.size]
        z[i], logphi[i], _, _ = phase(
            temperature[i], pressure[i], composition[i], matrix, pure, 0
        )
    return z, logphi


cpu_phase_serial = njit(cpu_phase_grid)
cpu_phase_parallel = njit(parallel=True)(cpu_phase_grid)


def measure_cpu(
    model: Model,
    t: FloatArray,
    temperature: FloatArray,
    pressure: FloatArray,
    composition: FloatArray,
    gpu_result: PhaseOutputs,
    repeats: int,
) -> dict[str, CpuTiming]:
    """Time CPU variants and verify their outputs against the CUDA result."""
    args = (temperature, pressure, composition, t, model.pure, model.interaction)
    timings: dict[str, CpuTiming] = {}
    original_threads = get_num_threads()
    variants = [("serial", 1, cpu_phase_serial)]
    if original_threads >= 2:
        variants.append(("parallel", 2, cpu_phase_parallel))
    try:
        for mode, threads, run in variants:
            set_num_threads(threads)
            started = time.perf_counter()
            result = run(*args)
            first_call_ms = (time.perf_counter() - started) * 1000
            for actual, expected in zip(result, gpu_result, strict=True):
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)
            wall = []
            for _ in range(repeats):
                started = time.perf_counter()
                run(*args)
                wall.append((time.perf_counter() - started) * 1000)
            timings[mode] = {
                "threads": threads,
                "first_call_ms": first_call_ms,
                "wall_ms": wall,
            }
    finally:
        set_num_threads(original_threads)
    return timings


def measure(
    model: Model, size: int, repeats: int
) -> dict[str, int | float | list[float] | dict[str, CpuTiming]]:
    # The timed batch uses the original feed at independently generated coordinates.
    """Compare CPU and CUDA phase timings on a square grid at feed composition.

    Record the first CUDA call, repeated synchronous calls with transfers and
    kernel event timings with device-resident buffers.
    """
    t = 253.15 + 170 * np.arange(size) / max(1, size - 1)
    p = 1 + 249 * np.arange(size) / max(1, size - 1)
    temperature = np.repeat(t, size)
    pressure = np.tile(p, size)
    composition = np.ascontiguousarray(
        np.broadcast_to(model.feed, (temperature.size, model.feed.size))
    )
    args = (model, temperature, pressure, composition)
    started = time.perf_counter()
    gpu_result = evaluate_phases_cuda(*args)
    first_call_ms = (time.perf_counter() - started) * 1000
    wall = []
    for _ in range(repeats):
        started = time.perf_counter()
        evaluate_phases_cuda(*args)
        wall.append((time.perf_counter() - started) * 1000)

    device_inputs = tuple(
        cuda.to_device(array)
        for array in (
            temperature,
            pressure,
            np.ascontiguousarray(composition.T),
            np.zeros(temperature.size, dtype=np.int8),
            model.pure,
            model.interaction,
        )
    )
    roots = cuda.device_array(temperature.size, dtype=np.float64)
    logphi = cuda.device_array((model.feed.size, temperature.size), dtype=np.float64)
    blocks = (temperature.size + 127) // 128
    start, end = cuda.event(), cuda.event()
    kernel: list[float] = []
    for _ in range(repeats):
        start.record()
        phase_kernel[blocks, 128](*device_inputs, roots, logphi)
        end.record()
        end.synchronize()
        kernel.append(cuda.event_elapsed_time(start, end))
    return {
        "states": temperature.size,
        "first_call_ms": first_call_ms,
        "synchronous_wall_ms": wall,
        "resident_kernel_event_ms": kernel,
        "upload_bytes": sum(array.nbytes for array in device_inputs),
        "readback_bytes": roots.nbytes + logphi.nbytes,
        "cpu": measure_cpu(
            model, t, temperature, pressure, composition, gpu_result, repeats
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1, 5, 32, 75, 150])
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if min(args.sizes) <= 0 or args.repeats <= 0:
        parser.error("sizes and repeats must be positive")
    if not cuda.is_available():
        parser.error("an accessible CUDA device is required")
    model = load_model()
    timings = {size: measure(model, size, args.repeats) for size in args.sizes}
    report = {
        "workload": "Prescribed-composition PR phase evaluation",
        "gpu": gpu_info(),
        "cpu_affinity": (
            sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else None
        ),
        "cpu_temperature_reuse": "One classic mixing matrix per grid temperature, rebuilt in each timed call",
        "cuda_runtime": cuda.runtime.get_version(),
        "python": platform.python_version(),
        "numpy": version("numpy"),
        "numba": version("numba"),
        "numba_cuda": version("numba-cuda"),
        "fastmath": False,
        "validation": validate(model, args.fixture),
        "timings_by_side_length": timings,
    }
    print(json.dumps(report, indent=2))
