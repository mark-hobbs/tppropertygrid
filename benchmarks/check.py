"""Compare reference or port grids and report per-cell acceptance."""

import argparse
from collections.abc import Iterable, Mapping
import gzip
import json
from pathlib import Path
from typing import Any, NotRequired, TypedDict, cast

import numpy as np
from numpy.lib.npyio import NpzFile
from numpy.typing import NDArray

from tppropertygrid._typing import FloatArray, Int8Array

FIELDS = (
    "density",
    "enthalpy",
    "entropy",
    "cp",
    "viscosity",
    "conductivity",
    "sound_speed",
)
ATOL = np.array([1e-6, 1e-6, 1e-8, 1e-8, 1e-9, 1e-9, 1e-6])
RTOL = np.array([1e-6, 1e-6, 1e-6, 1e-6, 1e-5, 1e-5, 1e-6])
WEIGHTS = np.array([0.001, 0.001, 1.0, 1.0, 1.0, 1.0, 0.001])
BETA_TOLERANCE = 1e-7
BALANCE_TOLERANCE = 1e-8

BoolArray = NDArray[np.bool_]


class GridData(TypedDict):
    """Describe temperature-major grid properties, phase arrays and export metadata."""

    temperature: FloatArray
    pressure: FloatArray
    properties: FloatArray
    phase_count: Int8Array
    beta: FloatArray
    composition: FloatArray
    z: FloatArray
    phase_identity: Int8Array
    checksum: NotRequired[float | FloatArray | None]
    contributions: NotRequired[FloatArray]
    iterations: NotRequired[NDArray[np.signedinteger]]
    stability_outcome: NotRequired[NDArray[np.str_]]


GridSource = Mapping[str, object] | NpzFile


class PropertyComparison(TypedDict):
    """Summarise tolerance failures and absolute errors for one property."""

    failures: int
    nonfinite: int
    max_abs: float
    p99_abs: float
    worst_tp: list[float] | None


class ComparisonReport(TypedDict):
    """Collect cell-level phase and property errors and checksum differences."""

    cells: int
    topology_mismatches: list[list[int]]
    phase_count_mismatches: list[list[int]]
    equivalent_with_swapped_phase_labels: list[list[int]]
    beta_failures: int
    beta_max_abs: float
    composition_failures: int
    composition_max_abs: float
    reference_checksum: float
    checksum_delta: float | None
    checksum_relative_delta: float | None
    checksum_budget: float
    properties: dict[str, PropertyComparison]
    failed_cells: int
    failed_indices: list[list[int]]
    failed_states: list[list[float]]


def read_export(path: Path, temperatures: int, pressures: int) -> GridData:
    """Read a gzipped Java grid and verify its companion traversal checksum.

    Return arrays in temperature-major order, regardless of export traversal.
    """
    shape = (temperatures, pressures)
    arrays: GridData = {
        "temperature": np.empty(shape),
        "pressure": np.empty(shape),
        "properties": np.empty(shape + (7,)),
        "phase_count": np.zeros(shape, dtype=np.int8),
        "beta": np.zeros(shape + (2,)),
        "composition": np.full(shape + (2, 20), np.nan),
        "z": np.full(shape + (2,), np.nan),
        "phase_identity": np.full(shape + (2,), -1, dtype=np.int8),
        "contributions": np.empty(shape),
        "iterations": np.empty(shape, dtype=np.int16),
        "stability_outcome": np.empty(shape, dtype="U80"),
    }
    visited = set()
    traversal_checksum = 0.0
    with gzip.open(path, "rt") as stream:
        for line in stream:
            row = line.rstrip("\n").split("\t")
            i, j = map(int, row[:2])
            if not (0 <= i < temperatures and 0 <= j < pressures) or (i, j) in visited:
                raise ValueError(
                    f"Unexpected or duplicate grid index {(i, j)} in {path}"
                )
            visited.add((i, j))
            arrays["temperature"][i, j], arrays["pressure"][i, j] = map(float, row[2:4])
            count = int(row[4])
            if count not in (1, 2) or len(row) != 15 + 23 * count:
                raise ValueError(f"Malformed phase data at {(i, j)} in {path}")
            arrays["phase_count"][i, j] = count
            arrays["properties"][i, j] = np.array(row[5:12], dtype=float)
            contribution = float(row[12])
            traversal_checksum += contribution
            arrays["contributions"][i, j] = contribution
            arrays["iterations"][i, j] = int(row[13])
            arrays["stability_outcome"][i, j] = row[14]
            for phase in range(count):
                offset = 15 + phase * 23
                key = {"gas": 0, "oil": 1}[row[offset]]
                arrays["phase_identity"][i, j, phase] = key
                arrays["beta"][i, j, phase], arrays["z"][i, j, phase] = map(
                    float, row[offset + 1 : offset + 3]
                )
                arrays["composition"][i, j, phase] = np.array(
                    row[offset + 3 : offset + 23], dtype=float
                )
    if len(visited) != temperatures * pressures:
        raise ValueError(f"Incomplete coverage in {path}")
    if not np.isfinite(arrays["properties"]).all():
        raise ValueError(f"Non-finite Java properties in {path}")
    stored = dict(
        line.split("\t")
        for line in path.with_name(path.name.replace(".tsv.gz", ".summary.tsv"))
        .read_text()
        .splitlines()
    )
    if traversal_checksum != float(stored["traversal_checksum"]):
        raise ValueError(f"Traversal checksum mismatch in {path}")
    arrays["checksum"] = ordered_sum(arrays["contributions"])
    return arrays


def ordered_sum(values: FloatArray) -> float:
    """Sum array values sequentially in row-major order using Python floats."""
    total = 0.0
    for value in values.flat:
        total += float(value)
    return total


def compare(
    reference: GridSource, candidate: GridSource
) -> tuple[ComparisonReport, FloatArray, BoolArray]:
    """Compare grids at the same coordinates using the benchmark tolerances.

    Returns
    -------
    report : ComparisonReport
        Per-property and per-cell acceptance, including equivalent phase swaps.
    errors : ndarray
        Absolute property differences with a trailing property axis.
    topology : ndarray of bool
        Mask of phase count or ordered phase identity mismatches.
    """
    reference = cast(GridData, reference)
    candidate = cast(GridData, candidate)
    for axis in ("temperature", "pressure"):
        if not np.array_equal(candidate[axis], reference[axis]):
            raise ValueError(f"Different {axis} coordinates")
    topology = (candidate["phase_count"] != reference["phase_count"]) | (
        candidate["phase_identity"] != reference["phase_identity"]
    ).any(axis=-1)
    errors = np.abs(candidate["properties"] - reference["properties"])
    limits = ATOL + RTOL * np.abs(reference["properties"])
    beta = np.max(np.abs(candidate["beta"] - reference["beta"]), axis=-1)
    x = np.max(
        np.nan_to_num(np.abs(candidate["composition"] - reference["composition"])),
        axis=(-2, -1),
    )
    swapped_beta = np.max(
        np.abs(candidate["beta"][..., ::-1] - reference["beta"]), axis=-1
    )
    swapped_x = np.max(
        np.nan_to_num(
            np.abs(candidate["composition"][..., ::-1, :] - reference["composition"])
        ),
        axis=(-2, -1),
    )
    equivalent_swaps = (
        (reference["phase_count"] == 2)
        & (candidate["phase_count"] == 2)
        & (beta > BETA_TOLERANCE)
        & (swapped_beta <= BETA_TOLERANCE)
        & (swapped_x <= BETA_TOLERANCE)
    )
    reference_checksum = float(cast("float | FloatArray", reference["checksum"]))
    candidate_checksum = candidate["checksum"]
    checksum_delta = (
        float(candidate_checksum - reference_checksum)
        if candidate_checksum is not None
        else None
    )
    report: ComparisonReport = {
        "cells": int(topology.size),
        "topology_mismatches": np.argwhere(topology).tolist(),
        "phase_count_mismatches": np.argwhere(
            candidate["phase_count"] != reference["phase_count"]
        ).tolist(),
        "equivalent_with_swapped_phase_labels": np.argwhere(equivalent_swaps).tolist(),
        "beta_failures": int((beta > BETA_TOLERANCE).sum()),
        "beta_max_abs": float(beta.max(initial=0)),
        "composition_failures": int((x > BETA_TOLERANCE).sum()),
        "composition_max_abs": float(x.max(initial=0)),
        "reference_checksum": reference_checksum,
        "checksum_delta": checksum_delta,
        "checksum_relative_delta": (
            checksum_delta / abs(reference_checksum)
            if checksum_delta is not None and reference_checksum != 0
            else None
        ),
        "checksum_budget": float(np.sum(limits * WEIGHTS)),
        "properties": {},
        "failed_cells": 0,
        "failed_indices": [],
        "failed_states": [],
    }
    failed = topology | (beta > BETA_TOLERANCE) | (x > BETA_TOLERANCE)
    for k, name in enumerate(FIELDS):
        errors_k = errors[..., k]
        finite = np.isfinite(errors_k)
        bad = ~finite | (errors_k > limits[..., k])
        failed |= bad
        worst = (
            np.unravel_index(np.nanargmax(errors_k), topology.shape)
            if finite.any()
            else None
        )
        report["properties"][name] = {
            "failures": int(bad.sum()),
            "nonfinite": int((~finite).sum()),
            "max_abs": float(errors_k[finite].max(initial=0)),
            "p99_abs": (
                float(np.percentile(errors_k[finite], 99)) if finite.any() else 0
            ),
            "worst_tp": (
                [float(reference[a][worst]) for a in ("temperature", "pressure")]
                if worst
                else None
            ),
        }
    report["failed_cells"] = int(failed.sum())
    report["failed_indices"] = np.argwhere(failed).tolist()
    report["failed_states"] = [
        [
            float(reference["temperature"][tuple(index)]),
            float(reference["pressure"][tuple(index)]),
        ]
        for index in report["failed_indices"]
    ]
    return report, errors, topology


def plot(
    reference: GridSource,
    errors: FloatArray,
    topology: BoolArray,
    path: Path,
    title: str,
) -> None:
    """Save a grid plot of topology mismatches and absolute property errors."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm

    coordinates = cast(GridData, reference)
    t, p = coordinates["temperature"], coordinates["pressure"]
    figure, axes = plt.subplots(2, 4, figsize=(14, 7), layout="constrained")
    for i, ax in enumerate(axes.flat):
        image = topology if i == 0 else errors[..., i - 1]
        norm = (
            None
            if i == 0
            else SymLogNorm(
                linthresh=ATOL[i - 1],
                vmin=0,
                vmax=max(ATOL[i - 1], np.max(image[np.isfinite(image)], initial=0)),
            )
        )
        mesh = ax.pcolormesh(p, t, image, shading="nearest", norm=norm)
        ax.set_title(
            "Phase identity mismatches"
            if i == 0
            else FIELDS[i - 1].replace("_", " ").capitalize()
        )
        ax.set(xlabel="Pressure (bar absolute)", ylabel="Temperature (K)")
        figure.colorbar(mesh, ax=ax, shrink=0.85)
    figure.suptitle(title)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _composition_path(path: Path) -> Path:
    """Derive the path to a fixture's companion composition archive."""
    return path.with_name(f"{path.stem}-composition.npz")


def load_fixture(path: Path) -> GridData:
    """Read a grid fixture and its companion composition archive if needed."""
    with np.load(path) as archive:
        reference = dict(archive)
    if "composition" not in reference:
        with np.load(_composition_path(path)) as archive:
            reference["composition"] = archive["composition"]
    return cast(GridData, reference)


def write_fixture(path: Path, reference: GridData) -> None:
    """Save a compressed fixture, splitting composition out for the 150 × 150 grid."""
    arrays = cast("Mapping[str, Any]", reference)
    if reference["phase_count"].shape == (150, 150):
        np.savez_compressed(
            _composition_path(path), composition=reference["composition"]
        )
        arrays = {
            key: value for key, value in reference.items() if key != "composition"
        }
    np.savez_compressed(path, **arrays)


def history(
    source: Path,
    destination: Path,
    temperatures: int,
    pressures: int,
    plots: bool,
    orders: Iterable[str],
) -> dict[str, ComparisonReport]:
    """Publish the serial fixture and compare alternative Java traversal orders."""
    stem = f"{temperatures}x{pressures}"
    reference = read_export(source / f"{stem}-serial.tsv.gz", temperatures, pressures)
    upstream = float((source / f"{stem}.upstream.txt").read_text())
    if reference["checksum"] != upstream:
        raise ValueError(
            f"Exported checksum {reference['checksum']} differs from upstream {upstream}"
        )
    write_fixture(destination / f"{stem}.npz", reference)
    observations = {}
    for order in orders:
        alternative = read_export(
            source / f"{stem}-{order}.tsv.gz", temperatures, pressures
        )
        report, errors, topology = compare(reference, alternative)
        observations[order] = report
        if plots:
            plot(
                reference, errors, topology, destination / f"{stem}-{order}.png", order
            )
    return observations


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("temperatures", type=int)
    parser.add_argument("pressures", type=int)
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--off-grid", action="store_true")
    parser.add_argument("--orders", nargs="*", default=["cold", "row", "reverse"])
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    if args.off_grid:
        write_fixture(
            args.destination / "off-grid.npz",
            read_export(
                args.source / "off-grid.tsv.gz", args.temperatures, args.pressures
            ),
        )
        raise SystemExit(0)
    report = history(
        args.source,
        args.destination,
        args.temperatures,
        args.pressures,
        args.plots,
        args.orders,
    )
    (
        args.destination / f"{args.temperatures}x{args.pressures}-history.json"
    ).write_text(json.dumps(report, indent=2) + "\n")
