"""Unit tests for hardware detection, determinism, resource monitoring, and config."""

from __future__ import annotations

import logging
import random

import numpy as np
import torch

from src.utils.config import ProjectConfig, load_config
from src.utils.hardware_runtime import (
    RuntimeProfile,
    detect_hardware_profile,
    resource_monitor,
    set_global_determinism,
)


def test_detect_hardware_profile_gpu_and_cpu() -> None:
    """Hardware profile returns valid fields for both auto-detect and force_cpu."""
    prof = detect_hardware_profile(force_cpu=False)
    assert isinstance(prof, RuntimeProfile)
    assert prof.profile_name in {"desktop_gpu", "laptop_cpu", "workstation_cpu"}
    assert prof.physical_cores >= 1
    assert prof.logical_cores >= prof.physical_cores
    assert prof.total_ram_gb > 0.0
    assert prof.memory_budget_gb > 0.0
    assert prof.n_jobs >= 1
    assert prof.float_dtype == "float32"

    d = prof.to_dict()
    assert d["profile_name"] == prof.profile_name
    assert d["n_jobs"] == prof.n_jobs

    cpu_prof = detect_hardware_profile(force_cpu=True)
    assert cpu_prof.use_gpu is False
    assert cpu_prof.device == "cpu"
    assert cpu_prof.catboost_task_type == "CPU"
    assert cpu_prof.xgb_device == "cpu"


def test_set_global_determinism_reproducible() -> None:
    """Setting global determinism produces identical Python, NumPy, and Torch draws."""
    set_global_determinism(seed=123, use_gpu=False)
    a1 = random.random()
    b1 = float(np.random.rand())
    c1 = float(torch.rand(1).item())

    set_global_determinism(seed=123, use_gpu=False)
    a2 = random.random()
    b2 = float(np.random.rand())
    c2 = float(torch.rand(1).item())

    assert a1 == a2
    assert b1 == b2
    assert c1 == c2


def test_resource_monitor_tracks_wall_and_rss() -> None:
    """Resource monitor yields and populates timing and RSS memory stats."""
    logger = logging.getLogger("test_resource_monitor")
    with resource_monitor("dummy_stage", logger=logger, collect_gc=True) as stats:
        _ = np.zeros(100_000, dtype=np.float32)

    assert stats["stage_name"] == "dummy_stage"
    assert stats["wall_seconds"] >= 0.0
    assert stats["rss_before_mb"] > 0.0
    assert stats["rss_after_mb"] > 0.0
    assert stats["rss_peak_mb"] >= stats["rss_before_mb"]
    assert "delta_mb" in stats


def test_load_config_resolves_relative_paths() -> None:
    """load_config resolves project paths relative to project root without hardcoding."""
    cfg = load_config()
    assert isinstance(cfg, ProjectConfig)
    assert cfg.project_root.exists()
    assert cfg.train_path.is_absolute()
    assert cfg.train_path.name == "train.csv"
    assert cfg.id_threshold == 713
    assert cfg.target_eval_n == 298
    assert cfg.n_splits == 5
    assert cfg.n_repeats == 5
