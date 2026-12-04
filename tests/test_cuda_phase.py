"""Tests for the CUDA evaluator at prescribed phase compositions."""

import gzip
from pathlib import Path

import numpy as np
import pytest

from tppropertygrid import load_model
from tppropertygrid.thermo.mixingrule import attraction
from tppropertygrid.thermo.phase import phase


def test_prescribed_compositions_on_cuda() -> None:
    """Compare CUDA roots and log fugacity coefficients against CPU results."""
    cuda = pytest.importorskip("numba.cuda")
    if not cuda.is_available():
        pytest.skip("requires an accessible CUDA device or NUMBA_ENABLE_CUDASIM=1")
    from tppropertygrid.cuda.phase import evaluate_phases_cuda

    model = load_model()
    temperatures = np.array([253.15, 253.15, 300.0, 423.15])
    pressures = np.array([1.0, 1.0, 100.0, 250.0])
    branches = [-1, 1, 0, 0]
    compositions = np.tile(model.feed, (len(temperatures), 1))
    for threads in (2, 32):
        z, phi = evaluate_phases_cuda(
            model, temperatures, pressures, compositions, branches, threads=threads
        )
        for i, (t, p, x, branch) in enumerate(
            zip(temperatures, pressures, compositions, branches)
        ):
            matrix = attraction(t, model.pure, model.interaction)[0]
            expected_z, expected_phi, *_ = phase(t, p, x, matrix, model.pure, branch)
            np.testing.assert_allclose(z[i], expected_z, rtol=1e-11, atol=1e-12)
            np.testing.assert_allclose(phi[i], expected_phi, rtol=1e-11, atol=1e-12)


def test_cuda_against_java_two_phase_cell() -> None:
    """Recover the reference roots and fugacity coefficients of a Java split."""
    cuda = pytest.importorskip("numba.cuda")
    if not cuda.is_available():
        pytest.skip("requires an accessible CUDA device or NUMBA_ENABLE_CUDASIM=1")
    from tppropertygrid.cuda.phase import evaluate_phases_cuda

    fixtures = Path(__file__).resolve().parents[1] / "benchmarks" / "fixtures"
    with (
        np.load(fixtures / "5x5.npz") as reference,
        gzip.open(fixtures / "5x5-serial-phases.tsv.gz", "rt") as samples,
    ):
        t = np.full(2, reference["temperature"][0, 0])
        p = np.full(2, reference["pressure"][0, 0])
        x = reference["composition"][0, 0]
        expected_phi = [
            np.array(row.split()[21:41], dtype=float)
            for row in samples
            if row.startswith("0\t0\t")
        ]
        z, phi = evaluate_phases_cuda(load_model(), t, p, x, [1, -1])
        np.testing.assert_allclose(z, reference["z"][0, 0], atol=2e-12, rtol=0)
        np.testing.assert_allclose(phi, expected_phi, atol=2e-11, rtol=0)
