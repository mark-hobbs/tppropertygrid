"""Compatibility import for the original linear solver module."""

from .mathlib.linearalgebra import solve_pivoted

__all__ = ["solve_pivoted"]
