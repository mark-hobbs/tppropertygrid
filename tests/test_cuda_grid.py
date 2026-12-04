"""CUDA grid acceptance tests against the Java reference and CPU backend."""

from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from benchmarks.check import compare
from tppropertygrid import (
    SystemPrEos,
    ThermodynamicOperations,
    evaluate_tp_batch,
    load_model,
    property_grid,
)

FIXTURES = Path(__file__).resolve().parents[1] / "benchmarks" / "fixtures"


@pytest.fixture(scope="module")
def cuda() -> ModuleType:
    """Provide CUDA or skip the test when a device or simulator is unavailable."""
    module: ModuleType = pytest.importorskip("numba.cuda")
    if not module.is_available():
        pytest.skip("requires a CUDA device or the CUDA simulator")
    return module


@pytest.mark.parametrize(
    "shape", [(1, 1), (1, 5), (5, 1), (3, 7), (5, 0), (0, 5), (5, 5)]
)
def test_cuda_grid_against_java(cuda: ModuleType, shape: tuple[int, int]) -> None:
    """Compare CUDA phase and property arrays with Java on the small grids."""
    t, p = shape
    grid = property_grid(p, t, backend="cuda", diagnostics=True)
    assert grid.properties.shape == (t, p, 7)
    assert np.all(grid.status == 0)
    with np.load(FIXTURES / f"{t}x{p}.npz") as reference:
        report, _, _ = compare(reference, vars(grid) | {"checksum": grid.checksum})
    assert report["failed_cells"] == 0
    delta = report["checksum_delta"]
    assert delta is not None and abs(delta) <= report["checksum_budget"]
    assert property_grid(p, t, backend="cuda") == grid.checksum


def test_cuda_off_grid_and_auxiliary_outputs(cuda: ModuleType) -> None:
    """Compare irregular batches and auxiliary arrays against CPU results."""
    model = load_model()
    with np.load(FIXTURES / "off-grid.npz") as reference:
        t, p = reference["temperature"], reference["pressure"]
        gpu = evaluate_tp_batch(model, t, p, backend="cuda")
        cpu = evaluate_tp_batch(model, t, p)
        assert np.all(gpu.status == 0)
        report, _, _ = compare(reference, vars(gpu) | {"checksum": gpu.checksum})
    assert report["failed_cells"] == 0
    for name in ("kinematic_viscosity", "diffusion_sum", "surface_tension_storage"):
        np.testing.assert_allclose(
            getattr(gpu, name),
            getattr(cpu, name),
            rtol=1e-8,
            atol=1e-16,
            equal_nan=True,
        )
    active = gpu.phase_identity >= 0
    composition = np.where(active[..., None], gpu.composition, 0.0)
    residual = np.sum(gpu.beta[..., None] * composition, axis=-2) - model.feed
    assert np.max(np.abs(residual)) < 1e-8


def test_cuda_fluid_lifecycle(cuda: ModuleType) -> None:
    """Check phase readout and deferred properties on a CUDA-backed fluid."""
    fluid = SystemPrEos(load_model(), temperature=273.15 - 20.0, pressure=1.0)
    operations = ThermodynamicOperations(fluid, backend="cuda")
    operations.tp_flash()
    assert fluid.get_number_of_phases() == 2
    assert fluid.get_phase(0).get_phase_type_name() == "gas"
    with pytest.raises(RuntimeError, match="init_properties"):
        fluid.get_sound_speed()
    fluid.init_properties(checksum_only=True)
    assert fluid.get_checksum() == property_grid(1, 1, backend="cuda")
    assert fluid.get_checksum() == fluid.get_result().checksum
    assert fluid.get_sound_speed() > 0


def test_cuda_near_critical_recovery_and_launch_geometry(cuda: ModuleType) -> None:
    """Check near-critical recovery and invariance to thread-block size."""
    if cuda.config.ENABLE_CUDASIM:
        pytest.skip("the long near-critical stability recovery is tested on hardware")
    from tppropertygrid.cuda.backend import run_cuda

    model = load_model()
    points = [(35, 100), (41, 101), (48, 107), (51, 108), (113, 101), (128, 91)]
    with np.load(FIXTURES / "150x150.npz") as reference:
        rows, columns = zip(*points, strict=True)
        t, p = (
            reference["temperature"][rows, columns],
            reference["pressure"][rows, columns],
        )
    cpu = evaluate_tp_batch(model, t, p)
    gpu = evaluate_tp_batch(model, t, p, backend="cuda")
    assert np.all(gpu.status == 0)
    np.testing.assert_array_equal(gpu.phase_count, cpu.phase_count)
    np.testing.assert_allclose(gpu.beta, cpu.beta, atol=1e-7, rtol=0)
    np.testing.assert_allclose(
        gpu.composition, cpu.composition, atol=1e-7, rtol=0, equal_nan=True
    )
    np.testing.assert_allclose(gpu.properties, cpu.properties, atol=1e-8, rtol=1e-6)
    alternate = run_cuda(t, p, model, diagnostics=True, threads=32)
    fields = (
        "properties",
        "phase_count",
        "beta",
        "composition",
        "z",
        "phase_identity",
        "iterations",
        "status",
        "kinematic_viscosity",
        "diffusion_sum",
        "surface_tension_storage",
        "contributions",
    )
    for field, values in zip(fields, alternate, strict=True):
        np.testing.assert_array_equal(values, getattr(gpu, field))
