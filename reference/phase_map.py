"""Draw the Java serial phase map from a reference fixture."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np


def draw(path, image):
    with np.load(path) as reference:
        t, p = reference["temperature"], reference["pressure"]
        classes = np.where(
            reference["phase_count"] == 2, 2, reference["phase_identity"][..., 0]
        )
        figure, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        colors = ListedColormap(["#68b2dc", "#be6d4d", "#264c60"])
        mesh = ax.pcolormesh(
            p,
            t,
            classes,
            cmap=colors,
            norm=BoundaryNorm([-0.5, 0.5, 1.5, 2.5], colors.N),
        )
        figure.colorbar(mesh, ax=ax, ticks=[0, 1, 2]).ax.set_yticklabels(
            ["Gas", "Oil", "Gas and oil"]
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    draw(args.fixture, args.image)
