"""Compatibility imports for the original transport module."""

from .physicalproperties import (
    conductivity_alpha,
    dense,
    dilute,
    gas_binary_diffusion,
    liquid_binary_diffusion,
    liquid_diffusion_inputs,
    low_pressure_viscosity,
    methane_volume,
    pfct,
    phase_diffusion,
    pure_viscosity,
    reference_transport,
)

__all__ = [
    "conductivity_alpha",
    "dense",
    "dilute",
    "gas_binary_diffusion",
    "liquid_binary_diffusion",
    "liquid_diffusion_inputs",
    "low_pressure_viscosity",
    "methane_volume",
    "pfct",
    "phase_diffusion",
    "pure_viscosity",
    "reference_transport",
]
