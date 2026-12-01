"""Run differential acceptance against a compiled Python backend."""

import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit

from benchmarks.check import BALANCE_TOLERANCE, compare, load_fixture, ordered_sum, plot
from tppropertygrid import evaluate_tp_batch, load_model
from tppropertygrid.eos import attraction, phase


@njit
def _maximum_fugacity_residual(
    temperatures, pressures, compositions, roots, pure, interaction
):
    maximum = 0.0
    for i in range(len(temperatures)):
        t, p = temperatures[i], pressures[i]
        matrix = attraction(t, pure, interaction)[0]
        x, y = compositions[i]
        zx, px, _, _ = phase(t, p, x, matrix, pure, -1)
        zy, py, _, _ = phase(t, p, y, matrix, pure, -1)
        if abs(zx - roots[i, 0]) > 1e-7:
            _, px, _, _ = phase(t, p, x, matrix, pure, 1)
        if abs(zy - roots[i, 1]) > 1e-7:
            _, py, _, _ = phase(t, p, y, matrix, pure, 1)
        error = np.max(np.abs(np.log(x) + px - np.log(y) - py))
        maximum = max(maximum, error)
    return maximum


def _gibbs_reduction(T, P, composition, beta, model):
    # Normalize by RT and compare at the same conserved feed and T/P.
    matrix = attraction(T, model.pure, model.interaction)[0]
    _, feed_phi, *_ = phase(T, P, model.feed, matrix, model.pure, 0)
    mixture = np.sum(model.feed * (np.log(model.feed) + feed_phi))
    split = 0.0
    for x, fraction in zip(composition, beta, strict=True):
        _, phi, *_ = phase(T, P, x, matrix, model.pure, 0)
        split += fraction * np.sum(x * (np.log(x) + phi))
    return float(mixture - split)


def validate(path, backend, figure=None, *, compare_cpu=False):
    model = load_model()
    reference = load_fixture(path)
    result = evaluate_tp_batch(
        model, reference["temperature"], reference["pressure"], backend=backend
    )
    checksum = result.checksum if not np.any(result.status) else None
    data = vars(result) | {"checksum": checksum}
    report, errors, topology = compare(reference, data)
    report["solver_failures"] = [
        {"index": index, "status": int(result.status[tuple(index)])}
        for index in np.argwhere(result.status).tolist()
    ]
    report["computed_partial_checksum"] = ordered_sum(
        np.nan_to_num(result.contributions)
    )
    active = result.phase_identity >= 0
    x = np.where(active[..., None], result.composition, 0.0)
    deviation = np.abs(np.sum(result.beta[..., None] * x, axis=-2) - model.feed)
    report["max_feed_balance_residual"] = float(
        deviation[result.status == 0].max(initial=0)
    )
    report["max_beta_sum_residual"] = float(
        np.abs(result.beta.sum(axis=-1)[result.status == 0] - 1).max(initial=0)
    )
    report["max_composition_sum_residual"] = float(
        np.abs(x.sum(axis=-1)[active] - 1).max(initial=0)
    )
    for name, source in (("port", data), ("java", reference)):
        split = source["phase_count"] == 2
        report[f"max_{name}_log_fugacity_residual"] = _maximum_fugacity_residual(
            source["temperature"][split],
            source["pressure"][split],
            source["composition"][split],
            source["z"][split],
            model.pure,
            model.interaction,
        )
    report["phase_count_diagnostics"] = []
    for index in np.argwhere(reference["phase_count"] != result.phase_count):
        i = tuple(index)
        entry = {
            "index": index.tolist(),
            "T_K": float(result.temperature[i]),
            "P_bar": float(result.pressure[i]),
            "java_count": int(reference["phase_count"][i]),
            "port_count": int(result.phase_count[i]),
            "java_stability_outcome": str(reference["stability_outcome"][i]),
        }
        for name, source in (("java", reference), ("port", data)):
            if source["phase_count"][i] == 2:
                entry[f"{name}_split_gibbs_reduction_over_RT"] = _gibbs_reduction(
                    result.temperature[i],
                    result.pressure[i],
                    source["composition"][i],
                    source["beta"][i],
                    model,
                )
        report["phase_count_diagnostics"].append(entry)
    report["passed"] = (
        not report["solver_failures"]
        and report["failed_cells"] == 0
        and report["max_feed_balance_residual"] <= BALANCE_TOLERANCE
        and report["max_beta_sum_residual"] <= BALANCE_TOLERANCE
        and report["max_composition_sum_residual"] <= BALANCE_TOLERANCE
        and report["max_port_log_fugacity_residual"] <= 1e-8
        and np.all(x >= 0)
        and abs(report["checksum_delta"]) <= report["checksum_budget"]
    )
    if compare_cpu:
        cpu = evaluate_tp_batch(
            model, reference["temperature"], reference["pressure"], backend="parallel"
        )
        cpu_data = vars(cpu) | {"checksum": cpu.checksum}
        cpu_report, _, _ = compare(cpu_data, data)
        cpu_report["cuda_solver_failures"] = len(report["solver_failures"])
        auxiliary_mismatches = {}
        for name in (
            "z",
            "kinematic_viscosity",
            "diffusion_sum",
            "surface_tension_storage",
        ):
            expected, actual = getattr(cpu, name), getattr(result, name)
            matches = np.isclose(
                actual, expected, rtol=1e-8, atol=1e-16, equal_nan=True
            )
            auxiliary_mismatches[name] = int(np.count_nonzero(~matches))
        cpu_report["auxiliary_mismatches"] = auxiliary_mismatches
        cpu_report["passed"] = (
            not report["solver_failures"]
            and cpu_report["failed_cells"] == 0
            and not any(auxiliary_mismatches.values())
            and abs(cpu_report["checksum_delta"]) <= cpu_report["checksum_budget"]
        )
        report["compiled_cpu"] = cpu_report
    if figure is not None:
        plot(reference, errors, topology, figure, f"Python {backend} vs Java serial")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--backend", choices=("cpu", "parallel", "cuda"), default="cpu")
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--compare-cpu",
        action="store_true",
        help="also compare against the compiled parallel CPU path",
    )
    args = parser.parse_args()
    report = validate(
        args.fixture, args.backend, args.plot, compare_cpu=args.compare_cpu
    )
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.report:
        args.report.write_text(output)
    else:
        print(output, end="")
    raise SystemExit(0 if report["passed"] else 1)
