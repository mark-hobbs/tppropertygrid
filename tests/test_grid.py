import gzip
from pathlib import Path

import numpy as np
import pytest

from benchmarks.check import compare
from tppropertygrid import (
    PropertyGrid,
    SystemPrEos,
    ThermodynamicOperations,
    evaluate_tp_batch,
    load_model,
    property_grid,
)
from tppropertygrid.eos import attraction, cubic_extrema, phase, phase_caloric
from tppropertygrid.model import R
from tppropertygrid.transport import phase_diffusion, pfct

FIXTURES = Path(__file__).resolve().parents[1] / "benchmarks" / "fixtures"


@pytest.fixture(scope="module")
def model():
    return load_model()


@pytest.mark.parametrize(
    "temperatures,pressures", [(1, 1), (1, 5), (5, 1), (3, 7), (0, 5), (5, 0), (5, 5)]
)
def test_grid_against_java(temperatures, pressures):
    table = property_grid(pressures, temperatures, diagnostics=True)
    assert table.properties.shape == (temperatures, pressures, 7)
    assert np.all(table.status == 0)
    with np.load(FIXTURES / f"{temperatures}x{pressures}.npz") as reference:
        report, _, _ = compare(reference, vars(table) | {"checksum": table.checksum})
    assert report["failed_cells"] == 0
    assert abs(report["checksum_delta"]) <= report["checksum_budget"]
    assert property_grid(pressures, temperatures) == table.checksum


def test_off_grid_and_parallel(model):
    with np.load(FIXTURES / "off-grid.npz") as reference:
        first = evaluate_tp_batch(
            model, reference["temperature"], reference["pressure"]
        )
        second = evaluate_tp_batch(
            model, reference["temperature"], reference["pressure"], backend="parallel"
        )
        report, _, _ = compare(reference, vars(first) | {"checksum": first.checksum})
    assert not np.any(first.status)
    assert report["failed_cells"] == 0
    for key, expected in vars(first).items():
        np.testing.assert_array_equal(getattr(second, key), expected)


def test_state_validation(model):
    with pytest.raises(ValueError, match="positive finite"):
        evaluate_tp_batch(model, 300.0, 0.0)
    with pytest.raises(ValueError, match="Unknown batch backend"):
        evaluate_tp_batch(model, 300.0, 50.0, backend="gpu")
    assert property_grid(-1, 5) == 0.0


def test_object_api_and_phase_views(model):
    operations = ThermodynamicOperations(SystemPrEos(model))
    grid = PropertyGrid(operations)
    table = grid.evaluate(pressures=1, temperatures=1, diagnostics=True)
    temperature, pressure = table.temperature[0, 0], table.pressure[0, 0]
    scalar = operations.TPflash(temperature, pressure)
    assert (
        operations.evaluate_tp_batch(temperature, pressure).checksum == scalar.checksum
    )
    assert (
        operations.TPflash(temperature, pressure, checksum_only=True) == scalar.checksum
    )

    assert (
        scalar.checksum == table.checksum == grid.evaluate(pressures=1, temperatures=1)
    )
    np.testing.assert_array_equal(scalar.properties, table.properties[0, 0])
    assert [phase.label for phase in scalar.phases_at()] == ["gas", "oil"]
    for slot, phase in enumerate(table.phases_at(0, 0)):
        assert phase.beta == table.beta[0, 0, slot]
        assert phase.z == table.z[0, 0, slot]
        assert np.shares_memory(phase.composition, table.composition[0, 0, slot])
        assert not phase.composition.flags.writeable
    assert table.composition.flags.writeable
    with pytest.raises(IndexError):
        table.phases_at(0)


def test_java_fluid_lifecycle(model):
    fluid = SystemPrEos(model)
    operations = ThermodynamicOperations(fluid)
    fluid.setTemperature(253.15)
    fluid.setPressure(1.0)
    with pytest.raises(RuntimeError, match="TPflash"):
        fluid.initProperties()

    assert operations.TPflash() is None
    assert fluid.getNumberOfPhases() == 2
    assert fluid.getPhase(0).getPhaseTypeName() == "gas"
    assert fluid.getPhase(1).getPhaseTypeName() == "oil"
    with pytest.raises(RuntimeError, match="initProperties"):
        fluid.getDensity("kg/m3")

    assert fluid.initProperties() is None
    first = fluid.getResult()
    properties = [
        fluid.getDensity("kg/m3"),
        fluid.getEnthalpy("kJ/kg"),
        fluid.getEntropy("kJ/kgK"),
        fluid.getCp("kJ/kgK"),
        fluid.getViscosity("cP"),
        fluid.getThermalConductivity("W/mK"),
        fluid.getSoundSpeed(),
    ]
    np.testing.assert_array_equal(properties, first.properties)
    assert fluid.getBeta(0) == first.beta[0]
    assert fluid.getPhase(0).getZ() == first.z[0]
    with pytest.raises(ValueError, match="positive finite"):
        fluid.setPressure(0.0)
    assert fluid.getResult() is first

    fluid.setPressure(250.0)
    assert fluid.getTemperature() == 253.15
    assert fluid.getPressure() == 250.0
    with pytest.raises(RuntimeError, match="TPflash"):
        fluid.getNumberOfPhases()
    with pytest.raises(RuntimeError, match="initProperties"):
        fluid.getSoundSpeed()

    operations.TPflash()
    fluid.initProperties(checksum_only=True)
    assert fluid.getChecksum() == evaluate_tp_batch(model, 253.15, 250.0).checksum
    assert fluid.getDensity("kg/m3") != properties[0]
    assert first.pressure.item() == 1.0


def test_cubic_nearly_coincident_roots():
    roots = np.array([0.24999, 0.25001, 0.7])
    a, b, c = np.poly(roots)[1:]
    lo, hi = cubic_extrema(a, b, c, 0.1)
    assert lo == pytest.approx(roots[0], abs=1e-11)
    assert hi == pytest.approx(roots[2], abs=1e-12)
    low, high = cubic_extrema(a, b, c, 0.25)
    assert low == high == hi


def test_phase_properties_and_diffusion(model):
    with (
        np.load(FIXTURES / "5x5.npz") as ref,
        gzip.open(FIXTURES / "5x5-serial-phases.tsv.gz", "rt") as stream,
    ):
        for line in stream:
            i, j, label, *columns = line.split()
            i, j, k = int(i), int(j), 0 if label == "gas" else 1
            if ref["phase_count"][i, j] == 1:
                k = 0
            expected = np.asarray(columns, dtype=float)
            t, p = ref["temperature"][i, j], ref["pressure"][i, j]
            x = ref["composition"][i, j, k]
            matrices = attraction(t, model.pure, model.interaction)
            z, phi, *_ = phase(
                t, p, x, matrices[0], model.pure, 1 if label == "gas" else -1
            )
            assert z == pytest.approx(ref["z"][i, j, k], abs=2e-12)
            v, a, b, at, att, dpdt, dpdv, mass, rho, h, s, cp, cv, cp0, speed = (
                phase_caloric(t, p, x, matrices, model.pure, model.cp, z)
            )
            mu, conductivity, vt, vp, vv, ct, cpres, cvol = pfct(
                t,
                p,
                x,
                model.pure,
                cp0,
                model.csp,
                model.methane,
                model.methane_cp,
                model.correlations,
            )
            diffusion, _ = phase_diffusion(
                t, p, x, label == "gas", model.pure, model.diffusion, mu
            )
            actual = np.r_[
                mass,
                v,
                a,
                b,
                at,
                att,
                dpdt,
                dpdv,
                rho,
                h,
                s,
                cp,
                cv,
                mu,
                conductivity,
                mu * v / (mass * 1e5),
                speed,
                phi,
                diffusion.ravel(),
                vt,
                vp,
                vv * vp / (R * vt),
                vv,
                ct,
                cpres,
                cvol * cpres / (R * ct),
                cvol,
            ]
            np.testing.assert_allclose(actual, expected[1:], atol=2e-10, rtol=2e-9)


def test_material_balance_and_fugacity(model):
    result = property_grid(5, 5, diagnostics=True)
    x = np.nan_to_num(result.composition)
    np.testing.assert_allclose(result.beta.sum(axis=-1), 1, atol=2e-15, rtol=0)
    np.testing.assert_allclose(
        np.sum(x * result.beta[..., None], axis=-2),
        np.broadcast_to(model.feed, (5, 5, len(model.names))),
        atol=1e-8,
        rtol=0,
    )
    for i, j in np.argwhere(result.phase_count == 2):
        t, p = result.temperature[i, j], result.pressure[i, j]
        matrices = attraction(t, model.pure, model.interaction)
        y, x = result.composition[i, j]
        _, g, *_ = phase(t, p, y, matrices[0], model.pure, 1)
        _, l, *_ = phase(t, p, x, matrices[0], model.pure, -1)
        np.testing.assert_allclose(np.log(y) + g, np.log(x) + l, atol=1e-9, rtol=0)
