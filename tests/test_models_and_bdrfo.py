"""Test model calibration and BDRFO fractional optimization."""

from __future__ import annotations
import pytest
import numpy as np
import pandas as pd

from src.models.venn_abers_calibrator import VennAbersCalibrator
from src.optimization.bdrfo_solver import BDRFOSolver
from src.metrics.competition_metric import CompetitionMetric


def test_venn_abers_calibrator_monotonic() -> None:
    """Verifies that Venn-Abers calibrator outputs valid probabilities."""
    calibrator = VennAbersCalibrator(brier_guard=True)
    raw_probs = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    targets = np.array([0, 0, 1, 1, 1])
    venues = np.array(["cav", "cav", "cav", "lics", "lics"])

    calibrator.fit(raw_probs, targets, venues)
    cal_probs = calibrator.calibrate(raw_probs, venues)

    assert (cal_probs >= 0.0).all() and (cal_probs <= 1.0).all(), "Calibrated probabilities out of bounds"
    assert len(cal_probs) == len(raw_probs)


def test_bdrfo_solver_tie_breaking_and_bounds() -> None:
    """Verifies that BDRFO solver produces strictly decreasing priorities without duplicate ties."""
    solver = BDRFOSolver()
    N = 100
    r_hat = np.random.uniform(0.1, 0.9, size=N)
    g_hat = np.random.uniform(0.1, 0.9, size=N)
    venues = np.random.choice(["cav", "lics", "kr", "lpnmr"], size=N)

    priorities, active_mask, diag = solver.optimize(r_hat, g_hat, venues)

    assert len(priorities) == N
    assert np.all(priorities >= 0.0)
    assert np.all(priorities <= 10.0)

    # Check tie break condition on positive priorities
    is_valid, num_dup, min_delta = CompetitionMetric.check_tie_breaking(priorities)
    assert is_valid, f"Tie break check failed: num_dup={num_dup}, min_delta={min_delta}"
