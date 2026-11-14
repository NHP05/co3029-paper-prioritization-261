"""Compatibility shim re-exporting Dinkelbach and MC298 optimization solvers."""

from src.optimization.dinkelbach_wcrc_solver import (
    DinkelbachWCRCSolver,
    MC298MBRSolver,
    compute_expected_wcrc_components,
    scale_aligned_weights,
)

__all__ = [
    "DinkelbachWCRCSolver",
    "MC298MBRSolver",
    "compute_expected_wcrc_components",
    "scale_aligned_weights",
]
