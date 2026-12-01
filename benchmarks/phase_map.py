"""Plot phase classifications for the Java and Python property grids."""

import argparse
from pathlib import Path

from matplotlib import patheffects
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

_PHASE_NAMES = ("Gas", "Oil", "Gas and oil", "Unresolved")
_PHASE_COLORS = ("#68b2dc", "#be6d4d", "#264c60", "#d9d9d9")
_UNRESOLVED = 3


def _phase_classes(phase_count, phase_identity):
    return np.select(
        [phase_count == 1, phase_count == 2],
        [phase_identity[..., 0], 2],
        default=_UNRESOLVED,
    )


def draw(path, image):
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


def plot_phase_comparison(*, pressures=150, temperatures=150, java_benchmark=None):
    """Plot phase classifications at the requested grid resolution."""
    from benchmarks.benchmark import JavaBenchmark, _grid_dimensions
    from tppropertygrid import property_grid

    pressures, temperatures = _grid_dimensions(pressures, temperatures)
    fixture = Path(__file__).with_name("fixtures") / f"{temperatures}x{pressures}.npz"
    if fixture.is_file():
        with np.load(fixture) as java:
            temperature, pressure = java["temperature"], java["pressure"]
            java_classes = _phase_classes(java["phase_count"], java["phase_identity"])
        java_title = "Java · recorded serial sweep"
    else:
        if java_benchmark is None:
            java_benchmark = JavaBenchmark()
        java = java_benchmark.phase_grid(pressures=pressures, temperatures=temperatures)
        temperature, pressure = java["temperature"], java["pressure"]
        java_classes = _phase_classes(java["phase_count"], java["phase_identity"])
        java_title = "Java · fresh serial sweep"
    python = property_grid(pressures, temperatures, diagnostics=True, backend="cpu")
    if not (
        np.array_equal(temperature, python.temperature)
        and np.array_equal(pressure, python.pressure)
    ):
        raise ValueError("The Java and Python phase maps must use the same grid")

    python_classes = _phase_classes(python.phase_count, python.phase_identity)
    python_classes[python.status != 0] = _UNRESOLVED
    different = java_classes != python_classes
    matching = np.count_nonzero(~different & (java_classes != _UNRESOLVED))
    temperature_c = temperature - 273.15

    figure, axes = plt.subplots(
        1, 2, figsize=(10, 5.1), sharex=True, sharey=True, layout="constrained"
    )
    figure.suptitle(
        f"Phase classifications agree at {matching:,} of {different.size:,} states"
    )
    axes[0].set_ylabel("Pressure (bar absolute)")

    colors = ListedColormap(_PHASE_COLORS)
    norm = BoundaryNorm(np.arange(colors.N + 1) - 0.5, colors.N)
    for ax, (title, classes) in zip(
        axes,
        (
            (java_title, java_classes),
            ("Python · serial CPU", python_classes),
        ),
        strict=True,
    ):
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
        ax.scatter(
            temperature_c[different],
            pressure[different],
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

    legend = [
        Patch(facecolor=color, label=name)
        for color, name in zip(_PHASE_COLORS[:3], _PHASE_NAMES[:3], strict=True)
    ]
    if np.any((java_classes == _UNRESOLVED) | (python_classes == _UNRESOLVED)):
        legend.append(Patch(facecolor=_PHASE_COLORS[-1], label=_PHASE_NAMES[-1]))
    if np.any(different):
        legend.append(
            Line2D(
                [],
                [],
                marker="o",
                linestyle="none",
                markerfacecolor="none",
                markeredgecolor="#19262d",
                label="Different classification",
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
