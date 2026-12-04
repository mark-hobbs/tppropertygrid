"""Load the standalone versioned classic PR model parameter pack."""

from dataclasses import dataclass
from importlib.resources import files
import json
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

# NeqSim's bar and 1e-5 m³/mol are paired so that P*V is in J/mol.
R = 8.3144621
REFERENCE_PRESSURE = 1.01325
REFERENCE_TEMPERATURE = 273.15

TC, PC, OMEGA, MASS, A, B, ALPHA_M, VCOR, VCOR_T, VC, RHO_L, VMODEL, V0, V1, V2, V3 = (
    range(16)
)
FIELDS = (
    "tc_k",
    "pc_bar",
    "omega",
    "mass_kg_mol",
    "a_bar_scaled_volume2",
    "b_scaled_volume",
    "m",
    "volume_correction_scaled",
    "volume_correction_t_scaled_k",
    "vc_cm3_mol",
    "liquid_density_g_cm3",
    "liquid_viscosity_model",
    "liquid_viscosity_0",
    "liquid_viscosity_1",
    "liquid_viscosity_2",
    "liquid_viscosity_3",
)

from ._typing import FloatArray


def _array(values: ArrayLike) -> FloatArray:
    """Convert model parameters to a contiguous, read-only FP64 array."""
    array = np.ascontiguousarray(values, dtype=np.float64)
    array.flags.writeable = False
    return array


@dataclass(frozen=True)
class Model:
    """Parameters for the dry classic Peng–Robinson fluid.

    Attributes
    ----------
    names : tuple of str
        Component names in the order used by all component arrays.
    feed : ndarray of shape (n,)
        Normalised feed mole fractions for the ``n`` components.
    pure, cp : ndarray
        Pure-component parameters in ``FIELDS`` order and ideal-gas heat
        capacity polynomial coefficients, one row per component.
    interaction : ndarray of shape (n, n)
        Classic mixing factors, equal to one minus the binary interaction
        coefficients.
    methane, methane_cp : ndarray
        Soave–Redlich–Kwong methane reference parameters and heat capacity
        coefficients in the same field order as ``pure`` and ``cp``.
    csp : ndarray of shape (2, n, n)
        Pairwise volume and volume-weighted temperature factors for transport.
    diffusion : ndarray of shape (2, n, n)
        Pairwise energy and combined mass–diameter factors for gas diffusion.
    correlations : ndarray of shape (6, 9)
        Methane transport coefficients, three rows each for viscosity and
        thermal conductivity.
    """

    names: tuple[str, ...]
    feed: FloatArray
    pure: FloatArray
    cp: FloatArray
    interaction: FloatArray
    methane: FloatArray
    methane_cp: FloatArray
    csp: FloatArray
    diffusion: FloatArray
    correlations: FloatArray


def load_model(path: str | Path | None = None) -> Model:
    """Load an offline model parameter pack.

    Parameters
    ----------
    path : str or pathlib.Path, optional
        JSON parameter pack. Defaults to the bundled benchmark model.

    Returns
    -------
    Model
        Validated parameters with read-only NumPy arrays.

    Raises
    ------
    ValueError
        If the model flags, feed or pairwise array dimensions are unsupported.
    """
    source = (
        Path(path)
        if path is not None
        else files(__package__).joinpath("data/model-v1.json")
    )
    data = json.loads(source.read_text(encoding="utf-8"))
    flags = data["flags"]
    components = data["components"]
    methane = data["methane_srk"]
    if (
        data["schema_version"] != 1
        or flags["eos"] != "PR-EOS"
        or flags["mixing_rule"] != "classic"
        or not flags["correct_volume"]
        or flags["multiphase_check"]
        or flags["gas_constant"] != R
        or flags["reference_pressure_bar"] != REFERENCE_PRESSURE
        or flags["reference_temperature_k"] != REFERENCE_TEMPERATURE
        or data["transport"]["viscosity_cspViscosityCorrectionFactors"] != [1.0] * 4
        or any(c["attractive_term"] != "AttractiveTermPr" for c in components)
        or methane["attractive_term"] != "AttractiveTermSrk"
    ):
        raise ValueError(
            "Unsupported model parameters. Expected dry classic PR with an SRK methane reference."
        )
    feed = _array([component["z"] for component in components])
    if (
        feed.size < 2
        or not np.all(np.isfinite(feed))
        or np.any(feed <= 0)
        or abs(feed.sum() - 1) > 1e-12
    ):
        raise ValueError("The model must have normalized positive feed mole fractions")
    cp_keys = ("cp_a", "cp_b", "cp_c", "cp_d", "cp_e")
    pure = _array([[component[key] for key in FIELDS] for component in components])
    interaction = _array(1 - np.asarray(data["binary_interactions"]))
    if interaction.shape != (feed.size, feed.size):
        raise ValueError("The interaction matrix must match the component count")
    transport = data["transport"]
    diameter = np.asarray(transport["binaryMolecularDiameter"])
    energy = np.asarray(transport["binaryEnergyParameter"])
    reduced_mass = np.asarray(transport["binaryMolecularMass"])
    if not (diameter.shape == energy.shape == reduced_mass.shape == interaction.shape):
        raise ValueError("The diffusion parameters must match the component count")
    critical_volume = (pure[:, TC] / pure[:, PC]) ** (1 / 3)
    csp_volume = (critical_volume[:, None] + critical_volume[None, :]) ** 3
    correlations = np.zeros((6, 9))
    for i, key in enumerate(
        (
            "viscosity_GVcoef",
            "viscosity_viscRefJ",
            "viscosity_viscRefK",
            "conductivity_GVcoef",
            "conductivity_condRefJ",
            "conductivity_condRefK",
        )
    ):
        correlations[i, : len(transport[key])] = transport[key]
    return Model(
        tuple(c["name"] for c in components),
        feed,
        pure,
        _array([[c[key] for key in cp_keys] for c in components]),
        interaction,
        _array([methane[key] for key in FIELDS]),
        _array([methane[key] for key in cp_keys]),
        _array(
            [csp_volume, csp_volume * np.sqrt(pure[:, TC, None] * pure[None, :, TC])]
        ),
        _array([energy, np.sqrt(reduced_mass) * diameter**2]),
        _array(correlations),
    )
