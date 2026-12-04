"""Plot phase classifications for the Java and Python property grids."""

import argparse
from pathlib import Path
from typing import TYPE_CHECKING, SupportsIndex

from matplotlib import patheffects
import matplotlib.pyplot as plt
from matplotlib.artist import Artist
from matplotlib.figure import Figure
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from tppropertygrid._typing import Int8Array

if TYPE_CHECKING:
    from benchmarks.benchmark import JavaBenchmark

_PHASE_NAMES = ("Gas", "Oil", "Gas and oil", "Unresolved")
_PHASE_COLORS = ("#68b2dc", "#be6d4d", "#264c60", "#d9d9d9")
_UNRESOLVED = 3


def _phase_classes(phase_count: Int8Array, phase_identity: Int8Array) -> Int8Array:
    """Map phase counts and identities to the four plot classes."""
    return np.select(
        [phase_count == 1, phase_count == 2],
        [phase_identity[..., 0], 2],
        default=_UNRESOLVED,
    )


def draw(path: Path, image: Path) -> None:
    """Save the serial Java phase map from a reference archive."""
    with np.load(path) as reference:
        t, p = reference["temperature"], reference["pressure"]
        classes = _phase_classes(reference["phase_count"], reference["phase_identity"])
        figure, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        colors = ListedColormap(_PHASE_COLORS[:3])
        mesh = ax.pcolormesh(
            p,
            t,
            classes,
            cmap=colors,
            norm=BoundaryNorm([-0.5, 0.5, 1.5, 2.5], colors.N),
        )
        figure.colorbar(mesh, ax=ax, ticks=[0, 1, 2]).ax.set_yticklabels(
            _PHASE_NAMES[:3]
        )
        ax.set(
            xlabel="Pressure (bar absolute)",
            ylabel="Temperature (K)",
            title="Java serial phase map",
        )
        if t.shape == (150, 150):
            ax.scatter(
                p[41, 101],
                t[41, 101],
                s=42,
                facecolors="none",
                edgecolors="white",
                label="History-dependent split",
            )
            ax.legend(loc="upper right")
        figure.savefig(image, dpi=160)
        plt.close(figure)


def plot_phase_comparison(
    *,
    pressures: SupportsIndex = 150,
    temperatures: SupportsIndex = 150,
    java_benchmark: "JavaBenchmark | None" = None,
    include_java: bool = True,
    show_mismatches: bool = True,
) -> Figure:
    """Plot Python phase classifications and optionally compare them with Java.

    Parameters
    ----------
    pressures, temperatures : int, optional
        Positive grid lengths along the pressure and temperature axes.
    java_benchmark : JavaBenchmark, optional
        Runner for resolutions without a saved Java fixture.
    include_java : bool, optional
        Add the Java panel and compare phase classifications.
    show_mismatches : bool, optional
        Mark mismatched states on both panels when comparing.

    Returns
    -------
    matplotlib.figure.Figure
        Phase map with temperature in °C and pressure in bar absolute.
    """
    from benchmarks.benchmark import _grid_dimensions
    from tppropertygrid import property_grid

    pressures, temperatures = _grid_dimensions(pressures, temperatures)
    python = property_grid(pressures, temperatures, diagnostics=True, backend="cpu")
    python_classes = _phase_classes(python.phase_count, python.phase_identity)
    python_classes[python.status != 0] = _UNRESOLVED
    temperature_c, pressure = python.temperature - 273.15, python.pressure
    panels = [("Python", python_classes)]
    agreement_title = None
    mismatch_points = None

    if include_java:
        fixture = Path(__file__).parent / "fixtures" / f"{temperatures}x{pressures}.npz"
        if fixture.is_file():
            with np.load(fixture) as archive:
                java_temperature, java_pressure = (
                    archive["temperature"],
                    archive["pressure"],
                )
                java_classes = _phase_classes(
                    archive["phase_count"], archive["phase_identity"]
                )
        else:
            if java_benchmark is None:
                from benchmarks.benchmark import JavaBenchmark

                java_benchmark = JavaBenchmark()
            java = java_benchmark.phase_grid(
                pressures=pressures, temperatures=temperatures
            )
            java_temperature, java_pressure = java["temperature"], java["pressure"]
            java_classes = _phase_classes(java["phase_count"], java["phase_identity"])
        if not (
            np.array_equal(java_temperature, python.temperature)
            and np.array_equal(java_pressure, pressure)
        ):
            raise ValueError("The Java and Python phase maps must use the same grid")

        panels.insert(0, ("Java", java_classes))
        mismatches = java_classes != python_classes
        matching = np.count_nonzero(~mismatches & (java_classes != _UNRESOLVED))
        agreement_title = (
            f"Phase classifications agree at {matching:,} of {mismatches.size:,} states"
        )
        if show_mismatches and np.any(mismatches):
            mismatch_points = temperature_c[mismatches], pressure[mismatches]

    figure, axes = plt.subplots(
        1,
        len(panels),
        figsize=(10 if include_java else 6, 5.1),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    axes = axes[0]
    if agreement_title is not None:
        figure.suptitle(agreement_title)
    axes[0].set_ylabel("Pressure (bar absolute)")

    colors = ListedColormap(_PHASE_COLORS)
    norm = BoundaryNorm(np.arange(colors.N + 1) - 0.5, colors.N)
    for ax, (title, classes) in zip(axes, panels, strict=True):
        if min(classes.shape) == 1:
            ax.scatter(
                temperature_c.ravel(),
                pressure.ravel(),
                c=classes.ravel(),
                cmap=colors,
                norm=norm,
                marker="s",
                s=44,
            )
        else:
            ax.pcolormesh(
                temperature_c,
                pressure,
                classes,
                cmap=colors,
                norm=norm,
                shading="nearest",
            )
        if temperatures > 1:
            ax.set_xlim(temperature_c.min(), temperature_c.max())
        if pressures > 1:
            ax.set_ylim(pressure.min(), pressure.max())
        if mismatch_points is not None:
            ax.scatter(
                *mismatch_points,
                s=54,
                facecolors="none",
                edgecolors="#19262d",
                zorder=3,
                path_effects=[patheffects.withStroke(linewidth=3, foreground="white")],
            )
        ax.set(
            title=title,
            xlabel="Temperature (°C)",
        )

    legend: list[Artist] = [
        Patch(facecolor=color, label=name)
        for color, name in zip(_PHASE_COLORS[:3], _PHASE_NAMES[:3], strict=True)
    ]
    if any(np.any(classes == _UNRESOLVED) for _, classes in panels):
        legend.append(Patch(facecolor=_PHASE_COLORS[-1], label=_PHASE_NAMES[-1]))
    if mismatch_points is not None:
        legend.append(
            Line2D(
                [],
                [],
                marker="o",
                linestyle="none",
                markerfacecolor="none",
                markeredgecolor="#19262d",
                label="Phase mismatch",
            )
        )
    figure.legend(
        handles=legend, loc="outside lower center", ncols=len(legend), frameon=False
    )
    return figure


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    draw(args.fixture, args.image)
