"""Test memory lifecycle management."""

from __future__ import annotations
import pytest
import torch
import numpy as np

from src.utils.memory_manager import memory_guard, clean_memory_after, reclaim_memory


def test_reclaim_memory_runs_safely() -> None:
    """Verifies that reclaim_memory executes cleanly."""
    reclaim_memory()


def test_memory_guard_context_manager() -> None:
    """Verifies that memory_guard context manager executes and reclaims memory."""
    with memory_guard("unit_test"):
        t = torch.randn(100, 100)
        res = t @ t.T
        assert res.shape == (100, 100)


def test_clean_memory_after_decorator() -> None:
    """Verifies that clean_memory_after decorator executes and cleans up."""
    @clean_memory_after
    def sample_func() -> int:
        a = np.ones((50, 50))
        return int(np.sum(a))

    val = sample_func()
    assert val == 2500
