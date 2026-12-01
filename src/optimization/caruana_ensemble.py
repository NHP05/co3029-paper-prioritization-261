"""Session 9 Caruana Ensemble Selection, Probs-Only Logit Stacking, Multi-Pool Evaluation & Test-Only Prior Alignment."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

from src.models.base import ordinal_gt_to_probs
from src.optimization.blending import (
    _classification_and_rank_stats,
    apply_prior_shift_logit_adjustment,
    compute_inter_family_correlation_stats,
    compute_prediction_correlation_matrix,
)
from src.optimization.iterative_search import (
    _compute_canonical_subvenue_aucs,
    _decompose_test_prior_shift,
    build_oof_error_analysis,
)
from src.optimization.metrics import (
    compute_oracle_ceiling,
    exact_competition_metric,
    simulate_kaggle_298_splits,
)
from src.optimization.postprocess import (
    OptimalPriorityPostProcessor,
    _apply_temperature,
    _apply_temperature_and_bias,
    compute_cutoff_tradeoff_curve,
    compute_temperature_sensitivity_curve,
    fit_vector_calibration,
    write_submission_csv,
)
from src.utils.config import ProjectConfig, load_config, resolve_project_root
from src.utils.hardware_runtime import (
    RuntimeProfile,
    detect_hardware_profile,
    resource_monitor,
    set_global_determinism,
)
from src.utils.io_cleaner import clean_dataframe, load_raw_datasets

if TYPE_CHECKING:
    from src.models.base import ModelResult

_LOGGER = logging.getLogger(__name__)
_GAINS = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)


def _resolve_path(root: Path, val: str | Path) -> Path:
    p = Path(str(val))
    return p if p.is_absolute() else (root / p)


def _normalize_probs(probs: np.ndarray) -> np.ndarray:
    arr = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    if arr.ndim != 2 or arr.shape[1] != 5:
        raise ValueError(f"Expected probs shape (N, 5), got {arr.shape}.")
    return arr / np.sum(arr, axis=1, keepdims=True)


def _probs_to_centered_logits(probs: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Convert 5-class probabilities to zero-mean log-probabilities matching blending.py."""
    p_clip = np.clip(np.asarray(probs, dtype=np.float64), float(eps), 1.0)
    p_clip = p_clip / np.sum(p_clip, axis=1, keepdims=True)
    lp = np.log(p_clip)
    return lp - np.mean(lp, axis=1, keepdims=True)


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z)
    return _normalize_probs(exp_z / np.sum(exp_z, axis=1, keepdims=True))


def load_session9_settings(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session9.yaml",
) -> dict[str, Any]:
    """Load Session 9 YAML settings and resolve all relative paths under project_root."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    yaml_path = _resolve_path(root, config_path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Session 9 config YAML not found: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected dict in {yaml_path}, got {type(raw)}.")

    paths_cfg = dict(raw.get("paths", {}) or {})

    def _get_path(key: str, default: str) -> Path:
        val = raw.get(key, paths_cfg.get(key, default))
        return _resolve_path(root, val)

    model_search_dirs = [
        _get_path("models_s9_dir", "artifacts/session9/models"),
        _get_path("models_s8_dir", "artifacts/session8/models"),
        _get_path("models_s7_dir", "artifacts/session7/models"),
        _get_path("models_s6_dir", "artifacts/session6/models"),
        _get_path("models_s5_dir", "artifacts/session5/models"),
        _get_path("models_s4_dir", "artifacts/session4/models"),
        _get_path("models_s4_final_dir", "artifacts/session4/models_final"),
    ]

    return {
        "raw": raw,
        "config_path": yaml_path,
        "project_root": root,
        "seed": int(raw.get("seed", 42)),
        "id_threshold": int(raw.get("id_threshold", 713)),
        "artifacts_dir": _get_path("artifacts_dir", "artifacts/session1"),
        "artifacts_s9_dir": _get_path("artifacts_s9_dir", "artifacts/session9"),
        "models_s9_dir": _get_path("models_s9_dir", "artifacts/session9/models"),
        "model_search_dirs": model_search_dirs,
        "primary_sub_path": _get_path("primary_sub_path", "submissions/submission.csv"),
        "hedge_sub_path": _get_path("hedge_sub_path", "submissions/submission_hedge.csv"),
        "s6_hedge_archive_path": _get_path("s6_hedge_archive_path", "submissions/archive/session6_hedge_065023.csv"),
        "s8_primary_archive_path": _get_path("s8_primary_archive_path", "submissions/archive/session8_primary_064504.csv"),
        "s8_hedge_archive_path": _get_path("s8_hedge_archive_path", "submissions/archive/session8_hedge_065108.csv"),
        "optimization_s9": dict(raw.get("optimization_s9", {}) or {}),
        "finetuned_encoders_s9": dict(raw.get("finetuned_encoders_s9", {}) or {}),
    }


def load_session10_settings(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session10.yaml",
) -> dict[str, Any]:
    """Load Session 10 YAML settings and resolve all relative paths under project_root."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    yaml_path = _resolve_path(root, config_path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Session 10 config YAML not found: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected dict in {yaml_path}, got {type(raw)}.")

    paths_cfg = dict(raw.get("paths", {}) or {})

    def _get_path(key: str, default: str) -> Path:
        val = raw.get(key, paths_cfg.get(key, default))
        return _resolve_path(root, val)

    model_search_dirs = [
        _get_path("models_s10_dir", "artifacts/session10/models"),
        _get_path("models_s9_dir", "artifacts/session9/models"),
        _get_path("models_s8_dir", "artifacts/session8/models"),
        _get_path("models_s7_dir", "artifacts/session7/models"),
        _get_path("models_s6_dir", "artifacts/session6/models"),
        _get_path("models_s5_dir", "artifacts/session5/models"),
        _get_path("models_s4_dir", "artifacts/session4/models"),
        _get_path("models_s4_final_dir", "artifacts/session4/models_final"),
    ]

    return {
        "raw": raw,
        "config_path": yaml_path,
        "project_root": root,
        "seed": int(raw.get("seed", 42)),
        "id_threshold": int(raw.get("id_threshold", 713)),
        "artifacts_dir": _get_path("artifacts_dir", "artifacts/session1"),
        "artifacts_s9_dir": _get_path("artifacts_s9_dir", "artifacts/session9"),
        "artifacts_s10_dir": _get_path("artifacts_s10_dir", "artifacts/session10"),
        "models_s10_dir": _get_path("models_s10_dir", "artifacts/session10/models"),
        "model_search_dirs": model_search_dirs,
        "primary_sub_path": _get_path("primary_sub_path", "submissions/submission.csv"),
        "hedge_sub_path": _get_path("hedge_sub_path", "submissions/submission_hedge.csv"),
        "s6_hedge_archive_path": _get_path("s6_hedge_archive_path", "submissions/archive/session6_hedge_065023.csv"),
        "s8_primary_archive_path": _get_path("s8_primary_archive_path", "submissions/archive/session8_primary_064504.csv"),
        "s8_hedge_archive_path": _get_path("s8_hedge_archive_path", "submissions/archive/session8_hedge_065108.csv"),
        "s9_primary_archive_path": _get_path("s9_primary_archive_path", "submissions/archive/session9_primary_065492.csv"),
        "s9_hedge_archive_path": _get_path("s9_hedge_archive_path", "submissions/archive/session9_hedge_065481.csv"),
        "optimization_s10": dict(raw.get("optimization_s10", {}) or {}),
        "finetuned_encoders_s10": dict(raw.get("finetuned_encoders_s10", {}) or {}),
    }


def load_session11_settings(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session11.yaml",
) -> dict[str, Any]:
    """Load Session 11 YAML settings and resolve all relative paths under project_root."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    yaml_path = _resolve_path(root, config_path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Session 11 config YAML not found: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected dict in {yaml_path}, got {type(raw)}.")

    paths_cfg = dict(raw.get("paths", {}) or {})

    def _get_path(key: str, default: str) -> Path:
        val = raw.get(key, paths_cfg.get(key, default))
        return _resolve_path(root, val)

    model_search_dirs = [
        _get_path("models_s11_dir", "artifacts/session11/models"),
        _get_path("models_s10_dir", "artifacts/session10/models"),
        _get_path("models_s9_dir", "artifacts/session9/models"),
        _get_path("models_s8_dir", "artifacts/session8/models"),
        _get_path("models_s7_dir", "artifacts/session7/models"),
        _get_path("models_s6_dir", "artifacts/session6/models"),
        _get_path("models_s5_dir", "artifacts/session5/models"),
        _get_path("models_s4_dir", "artifacts/session4/models"),
        _get_path("models_s4_final_dir", "artifacts/session4/models_final"),
    ]

    return {
        "raw": raw,
        "config_path": yaml_path,
        "project_root": root,
        "seed": int(raw.get("seed", 42)),
        "id_threshold": int(raw.get("id_threshold", 713)),
        "artifacts_dir": _get_path("artifacts_dir", "artifacts/session1"),
        "artifacts_s9_dir": _get_path("artifacts_s9_dir", "artifacts/session9"),
        "artifacts_s10_dir": _get_path("artifacts_s10_dir", "artifacts/session10"),
        "artifacts_s11_dir": _get_path("artifacts_s11_dir", "artifacts/session11"),
        "models_s11_dir": _get_path("models_s11_dir", "artifacts/session11/models"),
        "model_search_dirs": model_search_dirs,
        "primary_sub_path": _get_path("primary_sub_path", "submissions/submission.csv"),
        "hedge_sub_path": _get_path("hedge_sub_path", "submissions/submission_hedge.csv"),
        "s6_hedge_archive_path": _get_path("s6_hedge_archive_path", "submissions/archive/session6_hedge_065023.csv"),
        "s8_primary_archive_path": _get_path("s8_primary_archive_path", "submissions/archive/session8_primary_064504.csv"),
        "s8_hedge_archive_path": _get_path("s8_hedge_archive_path", "submissions/archive/session8_hedge_065108.csv"),
        "s9_primary_archive_path": _get_path("s9_primary_archive_path", "submissions/archive/session9_primary_065492.csv"),
        "s9_hedge_archive_path": _get_path("s9_hedge_archive_path", "submissions/archive/session9_hedge_065481.csv"),
        "s10_primary_archive_path": _get_path("s10_primary_archive_path", "submissions/archive/session10_primary_066370.csv"),
        "s10_hedge_archive_path": _get_path("s10_hedge_archive_path", "submissions/archive/session10_hedge_066528.csv"),
        "optimization_s11": dict(raw.get("optimization_s11", {}) or {}),
        "finetuned_encoders_s11": dict(raw.get("finetuned_encoders_s11", {}) or {}),
    }


def load_session12_m5_settings(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session12_m5.yaml",
) -> dict[str, Any]:
    """Load Method-5 / Session 12 YAML settings and resolve all paths under project_root."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    yaml_path = _resolve_path(root, config_path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Session 12 M5 config YAML not found: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected dict in {yaml_path}, got {type(raw)}.")

    paths_cfg = dict(raw.get("paths", {}) or {})

    def _get_path(key: str, default: str) -> Path:
        val = raw.get(key, paths_cfg.get(key, default))
        return _resolve_path(root, val)

    model_search_dirs = [
        _get_path("models_s12_dir", "artifacts/session12_m5/models"),
        _get_path("models_s11_dir", "artifacts/session11/models"),
        _get_path("models_s10_dir", "artifacts/session10/models"),
        _get_path("models_s9_dir", "artifacts/session9/models"),
        _get_path("models_s8_dir", "artifacts/session8/models"),
        _get_path("models_s7_dir", "artifacts/session7/models"),
        _get_path("models_s6_dir", "artifacts/session6/models"),
        _get_path("models_s5_dir", "artifacts/session5/models"),
        _get_path("models_s4_dir", "artifacts/session4/models"),
        _get_path("models_s4_final_dir", "artifacts/session4/models_final"),
    ]

    return {
        "raw": raw,
        "config_path": yaml_path,
        "project_root": root,
        "seed": int(raw.get("seed", 42)),
        "id_threshold": int(raw.get("id_threshold", 713)),
        "artifacts_dir": _get_path("artifacts_dir", "artifacts/session1"),
        "artifacts_s9_dir": _get_path("artifacts_s9_dir", "artifacts/session9"),
        "artifacts_s10_dir": _get_path("artifacts_s10_dir", "artifacts/session10"),
        "artifacts_s11_dir": _get_path("artifacts_s11_dir", "artifacts/session11"),
        "artifacts_s12_dir": _get_path("artifacts_s12_dir", "artifacts/session12_m5"),
        "models_s12_dir": _get_path("models_s12_dir", "artifacts/session12_m5/models"),
        "model_search_dirs": model_search_dirs,
        "primary_sub_path": _get_path("primary_sub_path", "submissions/submission.csv"),
        "hedge_sub_path": _get_path("hedge_sub_path", "submissions/submission_hedge.csv"),
        "s6_hedge_archive_path": _get_path("s6_hedge_archive_path", "submissions/archive/session6_hedge_065023.csv"),
        "s8_primary_archive_path": _get_path("s8_primary_archive_path", "submissions/archive/session8_primary_064504.csv"),
        "s8_hedge_archive_path": _get_path("s8_hedge_archive_path", "submissions/archive/session8_hedge_065108.csv"),
        "s9_primary_archive_path": _get_path("s9_primary_archive_path", "submissions/archive/session9_primary_065492.csv"),
        "s9_hedge_archive_path": _get_path("s9_hedge_archive_path", "submissions/archive/session9_hedge_065481.csv"),
        "s10_primary_archive_path": _get_path("s10_primary_archive_path", "submissions/archive/session10_primary_066370.csv"),
        "s10_hedge_archive_path": _get_path("s10_hedge_archive_path", "submissions/archive/session10_hedge_066528.csv"),
        "s11_primary_archive_path": _get_path("s11_primary_archive_path", "submissions/archive/session11_primary_066420.csv"),
        "s11_hedge_archive_path": _get_path("s11_hedge_archive_path", "submissions/archive/session11_hedge_066183.csv"),
        "optimization_s12_m5": dict(raw.get("optimization_s12_m5", {}) or {}),
        "llm_qlora_m5": dict(raw.get("llm_qlora_m5", {}) or {}),
    }


def load_session12_5_m5_settings(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session12_5_m5.yaml",
) -> dict[str, Any]:
    """Load Method-5 / Session 12.5 YAML settings and resolve all paths under project_root."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    yaml_path = _resolve_path(root, config_path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Session 12.5 M5 config YAML not found: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected dict in {yaml_path}, got {type(raw)}.")

    paths_cfg = dict(raw.get("paths", {}) or {})

    def _get_path(key: str, default: str) -> Path:
        val = raw.get(key, paths_cfg.get(key, default))
        return _resolve_path(root, val)

    model_search_dirs = [
        _get_path("models_s12_dir", "artifacts/session12_m5/models"),
        _get_path("models_s11_dir", "artifacts/session11/models"),
        _get_path("models_s10_dir", "artifacts/session10/models"),
        _get_path("models_s9_dir", "artifacts/session9/models"),
        _get_path("models_s8_dir", "artifacts/session8/models"),
        _get_path("models_s7_dir", "artifacts/session7/models"),
        _get_path("models_s6_dir", "artifacts/session6/models"),
        _get_path("models_s5_dir", "artifacts/session5/models"),
        _get_path("models_s4_dir", "artifacts/session4/models"),
        _get_path("models_s4_final_dir", "artifacts/session4/models_final"),
    ]

    return {
        "raw": raw,
        "config_path": yaml_path,
        "project_root": root,
        "seed": int(raw.get("seed", 42)),
        "id_threshold": int(raw.get("id_threshold", 713)),
        "artifacts_dir": _get_path("artifacts_dir", "artifacts/session1"),
        "artifacts_s9_dir": _get_path("artifacts_s9_dir", "artifacts/session9"),
        "artifacts_s10_dir": _get_path("artifacts_s10_dir", "artifacts/session10"),
        "artifacts_s11_dir": _get_path("artifacts_s11_dir", "artifacts/session11"),
        "artifacts_s12_dir": _get_path("artifacts_s12_dir", "artifacts/session12_m5"),
        "artifacts_s12_5_dir": _get_path("artifacts_s12_5_dir", "artifacts/session12_5_m5"),
        "models_s12_dir": _get_path("models_s12_dir", "artifacts/session12_m5/models"),
        "model_search_dirs": model_search_dirs,
        "primary_sub_path": _get_path("primary_sub_path", "submissions/submission.csv"),
        "hedge_sub_path": _get_path("hedge_sub_path", "submissions/submission_hedge.csv"),
        "s6_hedge_archive_path": _get_path("s6_hedge_archive_path", "submissions/archive/session6_hedge_065023.csv"),
        "s8_primary_archive_path": _get_path("s8_primary_archive_path", "submissions/archive/session8_primary_064504.csv"),
        "s8_hedge_archive_path": _get_path("s8_hedge_archive_path", "submissions/archive/session8_hedge_065108.csv"),
        "s9_primary_archive_path": _get_path("s9_primary_archive_path", "submissions/archive/session9_primary_065492.csv"),
        "s9_hedge_archive_path": _get_path("s9_hedge_archive_path", "submissions/archive/session9_hedge_065481.csv"),
        "s10_primary_archive_path": _get_path("s10_primary_archive_path", "submissions/archive/session10_primary_066370.csv"),
        "s10_hedge_archive_path": _get_path("s10_hedge_archive_path", "submissions/archive/session10_hedge_066528.csv"),
        "s11_primary_archive_path": _get_path("s11_primary_archive_path", "submissions/archive/session11_primary_066420.csv"),
        "s11_hedge_archive_path": _get_path("s11_hedge_archive_path", "submissions/archive/session11_hedge_066183.csv"),
        "s12_raw_primary_archive_path": _get_path(
            "s12_raw_primary_archive_path", "submissions/archive/session12_m5_raw_primary.csv"
        ),
        "s12_raw_hedge_archive_path": _get_path(
            "s12_raw_hedge_archive_path", "submissions/archive/session12_m5_raw_hedge.csv"
        ),
        "optimization_s12_5_m5": dict(raw.get("optimization_s12_5_m5", {}) or {}),
    }


def load_session13_m5_settings(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session13_m5.yaml",
) -> dict[str, Any]:
    """Load Method-5 / Session 13 YAML settings and resolve all paths under project_root."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    yaml_path = _resolve_path(root, config_path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Session 13 M5 config YAML not found: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected dict in {yaml_path}, got {type(raw)}.")

    paths_cfg = dict(raw.get("paths", {}) or {})

    def _get_path(key: str, default: str) -> Path:
        val = raw.get(key, paths_cfg.get(key, default))
        return _resolve_path(root, val)

    model_search_dirs = [
        _get_path("models_s13_dir", "artifacts/session13_m5/models"),
        _get_path("models_s12_dir", "artifacts/session12_m5/models"),
        _get_path("models_s11_dir", "artifacts/session11/models"),
        _get_path("models_s10_dir", "artifacts/session10/models"),
        _get_path("models_s9_dir", "artifacts/session9/models"),
        _get_path("models_s8_dir", "artifacts/session8/models"),
        _get_path("models_s7_dir", "artifacts/session7/models"),
        _get_path("models_s6_dir", "artifacts/session6/models"),
        _get_path("models_s5_dir", "artifacts/session5/models"),
        _get_path("models_s4_dir", "artifacts/session4/models"),
        _get_path("models_s4_final_dir", "artifacts/session4/models_final"),
    ]

    return {
        "raw": raw,
        "config_path": yaml_path,
        "project_root": root,
        "seed": int(raw.get("seed", 42)),
        "id_threshold": int(raw.get("id_threshold", 713)),
        "artifacts_dir": _get_path("artifacts_dir", "artifacts/session1"),
        "artifacts_s9_dir": _get_path("artifacts_s9_dir", "artifacts/session9"),
        "artifacts_s10_dir": _get_path("artifacts_s10_dir", "artifacts/session10"),
        "artifacts_s11_dir": _get_path("artifacts_s11_dir", "artifacts/session11"),
        "artifacts_s12_dir": _get_path("artifacts_s12_dir", "artifacts/session12_m5"),
        "artifacts_s12_5_dir": _get_path("artifacts_s12_5_dir", "artifacts/session12_5_m5"),
        "artifacts_s13_dir": _get_path("artifacts_s13_dir", "artifacts/session13_m5"),
        "models_s12_dir": _get_path("models_s12_dir", "artifacts/session12_m5/models"),
        "models_s13_dir": _get_path("models_s13_dir", "artifacts/session13_m5/models"),
        "model_search_dirs": model_search_dirs,
        "primary_sub_path": _get_path("primary_sub_path", "submissions/submission.csv"),
        "hedge_sub_path": _get_path("hedge_sub_path", "submissions/submission_hedge.csv"),
        "s6_hedge_archive_path": _get_path("s6_hedge_archive_path", "submissions/archive/session6_hedge_065023.csv"),
        "s8_primary_archive_path": _get_path("s8_primary_archive_path", "submissions/archive/session8_primary_064504.csv"),
        "s8_hedge_archive_path": _get_path("s8_hedge_archive_path", "submissions/archive/session8_hedge_065108.csv"),
        "s9_primary_archive_path": _get_path("s9_primary_archive_path", "submissions/archive/session9_primary_065492.csv"),
        "s9_hedge_archive_path": _get_path("s9_hedge_archive_path", "submissions/archive/session9_hedge_065481.csv"),
        "s10_primary_archive_path": _get_path("s10_primary_archive_path", "submissions/archive/session10_primary_066370.csv"),
        "s10_hedge_archive_path": _get_path("s10_hedge_archive_path", "submissions/archive/session10_hedge_066528.csv"),
        "s11_primary_archive_path": _get_path("s11_primary_archive_path", "submissions/archive/session11_primary_066420.csv"),
        "s11_hedge_archive_path": _get_path("s11_hedge_archive_path", "submissions/archive/session11_hedge_066183.csv"),
        "s12_raw_primary_archive_path": _get_path(
            "s12_raw_primary_archive_path", "submissions/archive/session12_m5_raw_primary.csv"
        ),
        "s12_raw_hedge_archive_path": _get_path(
            "s12_raw_hedge_archive_path", "submissions/archive/session12_m5_raw_hedge.csv"
        ),
        "s12_5_primary_archive_path": _get_path(
            "s12_5_primary_archive_path", "submissions/archive/session12_5_primary_066117.csv"
        ),
        "s12_5_hedge_archive_path": _get_path(
            "s12_5_hedge_archive_path", "submissions/archive/session12_5_hedge_066293.csv"
        ),
        "optimization_s13_m5": dict(raw.get("optimization_s13_m5", {}) or {}),
    }


def _find_and_load_model(name: str, search_dirs: Sequence[Path]) -> tuple[ModelResult, Path]:
    from src.models.base import load_model_result

    for d in search_dirs:
        if (d / f"{name}.json").exists() and (d / f"{name}.npz").exists():
            return load_model_result(name, d), d
    raise FileNotFoundError(f"Candidate model '{name}' not found in {list(search_dirs)}")


def _find_model_status(name: str, search_dirs: Sequence[Path]) -> tuple[dict[str, Any] | None, Path | None]:
    for d in search_dirs:
        status_p = d / f"{name}_status.json"
        if status_p.exists():
            try:
                return json.loads(status_p.read_text(encoding="utf-8")), status_p
            except Exception:
                return {"status": "STATUS_UNREADABLE"}, status_p
    return None, None


def filter_models_by_quality_floor(
    candidate_models: Sequence[str],
    search_dirs: Sequence[Path],
    quality_floor: dict[str, Any],
    s9_encoder_names: Sequence[str] | set[str],
    *,
    optional_models: Sequence[str] | set[str] | None = None,
) -> tuple[list[ModelResult], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load candidate models and enforce Quality Floor bounds (gracefully skipping missing optional models)."""
    min_l1_auc = float(quality_floor["min_l1_auc"])
    min_l1_mean = float(quality_floor["min_l1_mean_298"])
    min_enc_auc = float(
        quality_floor.get(
            "min_s13_llm_auc",
            quality_floor.get(
                "min_m5_llm_auc",
                quality_floor.get(
                    "min_s11_encoder_auc",
                    quality_floor.get("min_s10_encoder_auc", quality_floor.get("min_s9_encoder_auc", min_l1_auc)),
                ),
            ),
        )
    )
    enc_set = {str(n) for n in s9_encoder_names}
    opt_set = {str(n) for n in (optional_models or ())}

    admitted_results: list[ModelResult] = []
    admitted_records: list[dict[str, Any]] = []
    rejected_records: list[dict[str, Any]] = []

    for name in candidate_models:
        name_s = str(name)
        try:
            res, src_dir = _find_and_load_model(name_s, search_dirs)
        except FileNotFoundError:
            if name_s not in opt_set:
                raise
            status_info, status_path = _find_model_status(name_s, search_dirs)
            status_str = str((status_info or {}).get("status", "MISSING_OPTIONAL"))
            status_reason = str((status_info or {}).get("reason", "Optional model artifacts not found on disk"))
            rejected_records.append(
                {
                    "name": name_s,
                    "family": "finetuned_encoder_s10" if name_s in enc_set else "optional",
                    "source_dir": str(status_path.parent) if status_path is not None else "",
                    "is_s9_encoder": name_s in enc_set,
                    "is_session_encoder": name_s in enc_set,
                    "l1_binary_auc": float((status_info or {}).get("fold0_auc", 0.0) or 0.0),
                    "l1_mean_298": 0.0,
                    "l2_mean_298": 0.0,
                    "l1_logloss_cal": 0.0,
                    "status": status_str,
                    "status_detail": status_info,
                    "reason": f"OPTIONAL_SKIPPED ({status_str}: {status_reason})",
                }
            )
            continue

        l1_auc = float(res.metrics_l1.get("binary_auc", 0.0))
        l1_mean = float(res.metrics_l1.get("mean_298", 0.0))
        l2_mean = float(res.metrics_l2.get("mean_298", 0.0))
        is_sess_enc = name_s in enc_set

        reasons: list[str] = []
        if l1_auc < min_l1_auc:
            reasons.append(f"L1 binary_auc {l1_auc:.5f} < min_l1_auc {min_l1_auc:.5f}")
        if l1_mean < min_l1_mean:
            reasons.append(f"L1 mean_298 {l1_mean:.5f} < min_l1_mean_298 {min_l1_mean:.5f}")
        if is_sess_enc and l1_auc < min_enc_auc:
            reasons.append(f"Session encoder L1 binary_auc {l1_auc:.5f} < min_encoder_auc {min_enc_auc:.5f}")

        record = {
            "name": str(res.name),
            "family": str(res.family),
            "source_dir": str(src_dir),
            "is_s9_encoder": is_sess_enc,
            "is_session_encoder": is_sess_enc,
            "l1_binary_auc": l1_auc,
            "l1_mean_298": l1_mean,
            "l2_mean_298": l2_mean,
            "l1_logloss_cal": float(res.metrics_l1.get("logloss_cal", 0.0)),
        }
        if reasons:
            record["reason"] = "; ".join(reasons)
            rejected_records.append(record)
        else:
            record["reason"] = "ADMITTED"
            admitted_records.append(record)
            admitted_results.append(res)

    if not admitted_results:
        raise RuntimeError("No candidate models survived Quality Floor filtering.")
    return admitted_results, admitted_records, rejected_records


def _caruana_composite_loss(
    probs: np.ndarray,
    y_true: np.ndarray,
    loss_weights: dict[str, float],
) -> float:
    p = _normalize_probs(probs)
    y_arr = np.asarray(y_true, dtype=np.int64)
    n_rows = len(y_arr)
    nll = float(-np.mean(np.log(np.clip(p[np.arange(n_rows), y_arr - 1], 1e-12, 1.0))))
    p_worth = np.clip(1.0 - p[:, 0], 1e-12, 1.0 - 1e-12)
    y_worth = (y_arr > 1).astype(np.float64)
    bce = float(-np.mean(y_worth * np.log(p_worth) + (1.0 - y_worth) * np.log(1.0 - p_worth)))
    mu = p @ _GAINS
    rho_raw = spearmanr(mu, y_arr).statistic
    rho = float(rho_raw) if np.isfinite(rho_raw) else 0.0
    w_nll = float(loss_weights["nll"])
    w_bce = float(loss_weights["bce"])
    w_sp = float(loss_weights["spearman"])
    return w_nll * nll + w_bce * bce + w_sp * (1.0 - rho)


def fit_caruana_weights(
    member_arrays: np.ndarray,
    families: Sequence[str],
    y_true: np.ndarray,
    *,
    n_steps: int,
    init_top_k_cross_family: int,
    do_backward_prune: bool,
    loss_weights: dict[str, float],
    logit_space: bool,
) -> np.ndarray:
    """Fit Caruana Forward-Backward Greedy ensemble weights on member_arrays shape (M, N, 5)."""
    m_models = member_arrays.shape[0]
    if m_models == 0:
        raise ValueError("member_arrays must contain at least one model.")
    if m_models == 1:
        return np.array([1.0], dtype=np.float64)

    def _to_probs(arr: np.ndarray) -> np.ndarray:
        return _softmax(arr) if logit_space else _normalize_probs(arr)

    single_losses = [
        (_caruana_composite_loss(_to_probs(member_arrays[i]), y_true, loss_weights), i)
        for i in range(m_models)
    ]
    single_losses.sort(key=lambda item: (item[0], item[1]))

    counts = np.zeros(m_models, dtype=np.int64)
    seen_families: set[str] = set()
    for _, idx in single_losses:
        fam = str(families[idx])
        if fam not in seen_families:
            counts[idx] += 1
            seen_families.add(fam)
            if len(seen_families) >= int(init_top_k_cross_family):
                break
    if int(np.sum(counts)) == 0:
        counts[single_losses[0][1]] = 1

    def _eval_counts(c: np.ndarray) -> float:
        total = int(np.sum(c))
        if total <= 0:
            return float("inf")
        w = c.astype(np.float64) / float(total)
        comb = np.tensordot(w, member_arrays, axes=(0, 0))
        return _caruana_composite_loss(_to_probs(comb), y_true, loss_weights)

    cur_loss = _eval_counts(counts)

    for _ in range(int(n_steps)):
        s_cnt = int(np.sum(counts))
        cur_comb = np.tensordot(counts.astype(np.float64), member_arrays, axes=(0, 0))
        best_loss = cur_loss
        best_idx = -1
        for i in range(m_models):
            cand_comb = (cur_comb + member_arrays[i]) / float(s_cnt + 1)
            cand_loss = _caruana_composite_loss(_to_probs(cand_comb), y_true, loss_weights)
            if cand_loss < best_loss - 1e-12:
                best_loss = cand_loss
                best_idx = i
        if best_idx < 0:
            break
        counts[best_idx] += 1
        cur_loss = best_loss

    if do_backward_prune:
        improved = True
        while improved and int(np.sum(counts)) > 1:
            improved = False
            best_loss = cur_loss
            best_idx = -1
            for i in range(m_models):
                if counts[i] <= 0:
                    continue
                counts[i] -= 1
                cand_loss = _eval_counts(counts)
                counts[i] += 1
                if cand_loss < best_loss - 1e-12:
                    best_loss = cand_loss
                    best_idx = i
            if best_idx >= 0:
                counts[best_idx] -= 1
                cur_loss = best_loss
                improved = True

    return counts.astype(np.float64) / float(np.sum(counts))


def fit_l2_logit_stacker_probs_only(
    logits_tr_stack: np.ndarray,
    y_tr: np.ndarray,
    *,
    c_grid: Sequence[float],
    seed: int,
    return_inner_oof: bool = False,
) -> tuple[LogisticRegression, float] | tuple[LogisticRegression, float, np.ndarray]:
    """Tune multinomial LogisticRegression C over concatenated centered logits via 3-fold CV."""
    x_tr = np.hstack([logits_tr_stack[i] for i in range(logits_tr_stack.shape[0])])
    y_arr = np.asarray(y_tr, dtype=np.int64)
    skf_inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=int(seed))
    splits = list(skf_inner.split(x_tr, y_arr))

    best_c = float(c_grid[0])
    best_ll = float("inf")
    best_oof_in = np.full((len(y_arr), 5), 0.2, dtype=np.float64)
    for c_val in c_grid:
        c_f = float(c_val)
        oof_in = np.zeros((len(y_arr), 5), dtype=np.float64)
        for itr, iva in splits:
            clf_in = LogisticRegression(C=c_f, max_iter=1500, random_state=int(seed))
            clf_in.fit(x_tr[itr], y_arr[itr])
            oof_in[iva] = clf_in.predict_proba(x_tr[iva])
        oof_norm = _normalize_probs(oof_in)
        ll = float(log_loss(y_arr, oof_norm, labels=[1, 2, 3, 4, 5]))
        if ll < best_ll:
            best_ll = ll
            best_c = c_f
            best_oof_in = oof_norm

    clf_final = LogisticRegression(C=best_c, max_iter=1500, random_state=int(seed))
    clf_final.fit(x_tr, y_arr)
    if return_inner_oof:
        return clf_final, best_c, best_oof_in
    return clf_final, best_c


def _build_ordinal_meta_features(
    logits_stack: np.ndarray,
    probs_stack: np.ndarray,
    families: Sequence[str],
    venues: Sequence[str] | np.ndarray,
    *,
    venue_list: Sequence[str] = ("cav", "kr", "lics", "lpnmr"),
    use_disagreement_features: bool = True,
) -> np.ndarray:
    """Build compact meta feature matrix: centered logits (M*5) + 2 cross-family disagreement + 4 venue one-hot."""
    m_models, n_rows, _ = probs_stack.shape
    blocks: list[np.ndarray] = [np.hstack([logits_stack[i] for i in range(m_models)])]

    if use_disagreement_features:
        enc_mask = np.array(["encoder" in str(f).lower() for f in families], dtype=bool)
        p_worth_all = np.clip(1.0 - probs_stack[:, :, 0], 0.0, 1.0)
        mu_all = probs_stack @ _GAINS
        if np.any(enc_mask) and np.any(~enc_mask):
            mean_enc_pw = np.mean(p_worth_all[enc_mask], axis=0)
            mean_tab_pw = np.mean(p_worth_all[~enc_mask], axis=0)
            std_pw_enc_vs_tab = np.std(np.stack([mean_enc_pw, mean_tab_pw], axis=0), axis=0)
            mean_enc_minus_tab_mu = np.mean(mu_all[enc_mask], axis=0) - np.mean(mu_all[~enc_mask], axis=0)
        else:
            std_pw_enc_vs_tab = np.std(p_worth_all, axis=0)
            mean_enc_minus_tab_mu = np.zeros(n_rows, dtype=np.float64)
        blocks.append(np.column_stack([std_pw_enc_vs_tab, mean_enc_minus_tab_mu]))

    v_clean = np.array([str(v).strip().lower() for v in venues], dtype=object)
    venue_cols = [((v_clean == str(v_tok).strip().lower()).astype(np.float64)) for v_tok in venue_list]
    if venue_cols:
        blocks.append(np.column_stack(venue_cols))

    return np.hstack(blocks)


def _predict_binary_pos_prob(clf: LogisticRegression, x: np.ndarray) -> np.ndarray:
    classes = list(clf.classes_)
    if 1 in classes:
        pos_idx = classes.index(1)
        return np.clip(clf.predict_proba(x)[:, pos_idx], 1e-7, 1.0 - 1e-7)
    return np.full(len(x), 1e-7, dtype=np.float64)


def _predict_ordinal_meta_stacker(clfs: Sequence[LogisticRegression], x: np.ndarray) -> np.ndarray:
    p_gt = np.column_stack([_predict_binary_pos_prob(clf, x) for clf in clfs])
    return _normalize_probs(ordinal_gt_to_probs(p_gt))


def fit_ordinal_logit_meta_stacker(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    c_grid: Sequence[float],
    seed: int,
) -> tuple[list[LogisticRegression], float, np.ndarray]:
    """Fit 4 binary L2 LogisticRegression ordinal threshold models (y > 1..4) tuned via inner 3-fold CV."""
    x_arr = np.asarray(x_tr, dtype=np.float64)
    y_arr = np.asarray(y_tr, dtype=np.int64)
    skf_inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=int(seed))
    splits = list(skf_inner.split(x_arr, y_arr))

    best_c = float(c_grid[0])
    best_ll = float("inf")
    best_oof_in = np.full((len(y_arr), 5), 0.2, dtype=np.float64)
    for c_val in c_grid:
        c_f = float(c_val)
        oof_gt = np.zeros((len(y_arr), 4), dtype=np.float64)
        for itr, iva in splits:
            for t_idx, thresh in enumerate((1, 2, 3, 4)):
                y_bin = (y_arr[itr] > thresh).astype(np.int64)
                clf_in = LogisticRegression(C=c_f, max_iter=1500, random_state=int(seed))
                clf_in.fit(x_arr[itr], y_bin)
                oof_gt[iva, t_idx] = _predict_binary_pos_prob(clf_in, x_arr[iva])
        oof_in = _normalize_probs(ordinal_gt_to_probs(oof_gt))
        ll = float(log_loss(y_arr, oof_in, labels=[1, 2, 3, 4, 5]))
        if ll < best_ll:
            best_ll = ll
            best_c = c_f
            best_oof_in = oof_in

    clfs_final: list[LogisticRegression] = []
    for thresh in (1, 2, 3, 4):
        clf_f = LogisticRegression(C=best_c, max_iter=1500, random_state=int(seed))
        clf_f.fit(x_arr, (y_arr > thresh).astype(np.int64))
        clfs_final.append(clf_f)
    return clfs_final, best_c, best_oof_in


def _build_venue_gated_interactions(
    logits_stack: np.ndarray,
    model_names: Sequence[str],
    venues: Sequence[str] | np.ndarray,
    *,
    cross_encoder_models: Sequence[str] = (),
    bi_encoder_models: Sequence[str] = (),
    venue_list: Sequence[str] = ("cav", "kr", "lics", "lpnmr"),
) -> np.ndarray:
    """Build (N, 15 * len(venue_list)) cross-family 3-channel logits interacted with venue one-hot."""
    m_models, n_rows, n_classes = logits_stack.shape
    if n_classes != 5:
        raise ValueError(f"Expected 5 classes in logits_stack, got {n_classes}.")
    if len(model_names) != m_models:
        raise ValueError(f"model_names length {len(model_names)} != logits_stack.shape[0] {m_models}.")

    ce_set = {str(n) for n in cross_encoder_models}
    bi_set = {str(n) for n in bi_encoder_models}
    ce_idx = [i for i, name in enumerate(model_names) if str(name) in ce_set]
    ce_idx_set = set(ce_idx)
    bi_idx = [i for i, name in enumerate(model_names) if str(name) in bi_set and i not in ce_idx_set]
    bi_idx_set = set(bi_idx)
    tab_idx = [i for i in range(m_models) if i not in ce_idx_set and i not in bi_idx_set]

    def _channel_mean(indices: list[int]) -> np.ndarray:
        if not indices:
            return np.zeros((n_rows, 5), dtype=np.float64)
        return np.mean(logits_stack[indices], axis=0)

    channels = np.hstack([_channel_mean(ce_idx), _channel_mean(bi_idx), _channel_mean(tab_idx)])
    v_clean = np.array([str(v).strip().lower() for v in venues], dtype=object)
    if len(v_clean) != n_rows:
        raise ValueError(f"venues length {len(v_clean)} != n_rows {n_rows}.")
    inter_blocks = [
        channels * (v_clean == str(v_tok).strip().lower()).astype(np.float64)[:, None]
        for v_tok in venue_list
    ]
    return np.hstack(inter_blocks) if inter_blocks else np.empty((n_rows, 0), dtype=np.float64)


def _fit_multinomial_offset_l2(
    x_inter: np.ndarray,
    z0_offset: np.ndarray,
    y_arr: np.ndarray,
    *,
    c_venue: float,
    sample_weight: np.ndarray | None = None,
) -> np.ndarray:
    """Minimize convex L2-regularized multinomial NLL with fixed offset Z0 via L-BFGS-B."""
    n_rows, n_feat = x_inter.shape
    if n_feat == 0 or float(c_venue) <= 0.0:
        return np.zeros((n_feat, 5), dtype=np.float64)

    y_onehot = np.zeros((n_rows, 5), dtype=np.float64)
    y_onehot[np.arange(n_rows), y_arr - 1] = 1.0

    if sample_weight is None:
        sw = np.full(n_rows, 1.0 / float(n_rows), dtype=np.float64)
    else:
        sw_raw = np.asarray(sample_weight, dtype=np.float64)
        sw = sw_raw / float(np.sum(sw_raw))

    reg_coeff = 0.5 / (float(c_venue) * float(n_rows))

    def _loss_and_grad(w_flat: np.ndarray) -> tuple[float, np.ndarray]:
        w_mat = w_flat.reshape(n_feat, 5)
        logits = z0_offset + x_inter @ w_mat
        logits_shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_l = np.exp(logits_shifted)
        sum_exp = np.sum(exp_l, axis=1, keepdims=True)
        probs = exp_l / sum_exp
        log_probs = logits_shifted - np.log(sum_exp)
        nll = float(-np.sum(sw[:, None] * y_onehot * log_probs))
        loss = nll + reg_coeff * float(np.sum(w_mat * w_mat))
        d_logits = sw[:, None] * (probs - y_onehot)
        grad_w = x_inter.T @ d_logits + (2.0 * reg_coeff) * w_mat
        return loss, grad_w.ravel()

    w0 = np.zeros(n_feat * 5, dtype=np.float64)
    res = minimize(
        _loss_and_grad,
        w0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 300, "ftol": 1e-10, "gtol": 1e-7},
    )
    return np.asarray(res.x, dtype=np.float64).reshape(n_feat, 5)


def fit_venue_gated_logit_stacker(
    logits_tr_stack: np.ndarray,
    y_tr: np.ndarray,
    venues_tr: Sequence[str] | np.ndarray,
    model_names: Sequence[str],
    *,
    c0_grid: Sequence[float],
    c_venue_grid: Sequence[float],
    cross_encoder_models: Sequence[str] = (),
    bi_encoder_models: Sequence[str] = (),
    venue_list: Sequence[str] = ("cav", "kr", "lics", "lpnmr"),
    seed: int = 42,
) -> tuple[dict[str, Any], float, float, np.ndarray]:
    """Fit global L2 logit stacker + venue-gated 3-channel cross-family offset residual."""
    y_arr = np.asarray(y_tr, dtype=np.int64)
    x_tr_concat = np.hstack([logits_tr_stack[i] for i in range(logits_tr_stack.shape[0])])

    clf_global, best_c0, global_tr_oof_probs = fit_l2_logit_stacker_probs_only(
        logits_tr_stack,
        y_arr,
        c_grid=c0_grid,
        seed=int(seed),
        return_inner_oof=True,
    )
    z0_tr_oof = _probs_to_centered_logits(global_tr_oof_probs)
    z0_tr_fit = _probs_to_centered_logits(_normalize_probs(clf_global.predict_proba(x_tr_concat)))

    x_inter = _build_venue_gated_interactions(
        logits_tr_stack,
        model_names,
        venues_tr,
        cross_encoder_models=cross_encoder_models,
        bi_encoder_models=bi_encoder_models,
        venue_list=venue_list,
    )

    skf_inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=int(seed))
    splits = list(skf_inner.split(x_tr_concat, y_arr))

    ordered_cv = sorted([float(c) for c in c_venue_grid], key=lambda v: (0 if v <= 0.0 else 1, v))
    best_c_venue = float(ordered_cv[0])
    best_ll = float("inf")
    best_oof_in = _normalize_probs(global_tr_oof_probs)

    for c_v in ordered_cv:
        if c_v <= 0.0:
            oof_in = _normalize_probs(global_tr_oof_probs)
        else:
            oof_in = np.zeros((len(y_arr), 5), dtype=np.float64)
            for itr, iva in splits:
                w_in = _fit_multinomial_offset_l2(
                    x_inter[itr],
                    z0_tr_oof[itr],
                    y_arr[itr],
                    c_venue=c_v,
                )
                oof_in[iva] = _softmax(z0_tr_oof[iva] + x_inter[iva] @ w_in)
            oof_in = _normalize_probs(oof_in)
        ll = float(log_loss(y_arr, oof_in, labels=[1, 2, 3, 4, 5]))
        if ll < best_ll - 1e-12:
            best_ll = ll
            best_c_venue = float(c_v)
            best_oof_in = oof_in

    if best_c_venue <= 0.0:
        w_final = np.zeros((x_inter.shape[1], 5), dtype=np.float64)
    else:
        w_final = _fit_multinomial_offset_l2(
            x_inter,
            z0_tr_fit,
            y_arr,
            c_venue=best_c_venue,
        )

    bundle = {
        "clf_global": clf_global,
        "W": w_final,
        "best_c0": float(best_c0),
        "best_c_venue": float(best_c_venue),
        "venue_list": tuple(str(v) for v in venue_list),
        "model_names": [str(m) for m in model_names],
        "cross_encoder_models": [str(m) for m in cross_encoder_models],
        "bi_encoder_models": [str(m) for m in bi_encoder_models],
    }
    return bundle, float(best_c0), float(best_c_venue), best_oof_in


def _predict_venue_gated_logit_stacker(
    bundle: dict[str, Any],
    logits_stack: np.ndarray,
    venues: Sequence[str] | np.ndarray,
) -> np.ndarray:
    x_concat = np.hstack([logits_stack[i] for i in range(logits_stack.shape[0])])
    p0 = _normalize_probs(bundle["clf_global"].predict_proba(x_concat))
    if float(bundle["best_c_venue"]) <= 0.0:
        return p0
    z0 = _probs_to_centered_logits(p0)
    x_inter = _build_venue_gated_interactions(
        logits_stack,
        bundle["model_names"],
        venues,
        cross_encoder_models=bundle["cross_encoder_models"],
        bi_encoder_models=bundle["bi_encoder_models"],
        venue_list=bundle["venue_list"],
    )
    return _softmax(z0 + x_inter @ bundle["W"])


def _fit_tri_meta_simplex_weights(
    p_caruana: np.ndarray,
    p_vg: np.ndarray,
    p_ord: np.ndarray,
    y_tr: np.ndarray,
) -> np.ndarray:
    """Optimize simplex weights w in Delta^2 minimizing 5-class log_loss on meta_tr."""
    p0 = _normalize_probs(p_caruana)
    p1 = _normalize_probs(p_vg)
    p2 = _normalize_probs(p_ord)
    y_idx = np.asarray(y_tr, dtype=np.int64) - 1
    rows = np.arange(len(y_idx))

    p0_t = p0[rows, y_idx]
    p1_t = p1[rows, y_idx]
    p2_t = p2[rows, y_idx]

    def _obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        p_true = np.clip(w[0] * p0_t + w[1] * p1_t + w[2] * p2_t, 1e-12, 1.0)
        nll = float(-np.mean(np.log(p_true)))
        grad = np.array(
            [
                -np.mean(p0_t / p_true),
                -np.mean(p1_t / p_true),
                -np.mean(p2_t / p_true),
            ],
            dtype=np.float64,
        )
        return nll, grad

    w_init = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
    res = minimize(
        _obj_and_grad,
        w_init,
        method="SLSQP",
        jac=True,
        bounds=[(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
        constraints={
            "type": "eq",
            "fun": lambda w: float(np.sum(w) - 1.0),
            "jac": lambda w: np.ones(3, dtype=np.float64),
        },
        options={"maxiter": 200, "ftol": 1e-10},
    )
    w_opt = np.clip(np.asarray(res.x, dtype=np.float64), 0.0, 1.0)
    s = float(np.sum(w_opt))
    if not np.isfinite(s) or s <= 0.0:
        return w_init
    return w_opt / s


def _make_strata(train_ge_df: pd.DataFrame) -> np.ndarray:
    venues = train_ge_df["venue"].fillna("unknown").astype(str).str.strip().str.lower().to_numpy()
    labels = train_ge_df["Label"].to_numpy(dtype=np.int64)
    return np.array([f"{v}_{y}" for v, y in zip(venues, labels)], dtype=object)


def _fit_calibration_inner_oof(
    tr_probs: np.ndarray,
    y_tr: np.ndarray,
    *,
    calibration_mode: str = "scalar_temp",
    bias_l2_grid: Sequence[float] = (0.001, 0.005, 0.02),
    n_inner_folds: int = 5,
    seed: int = 42,
) -> tuple[float, np.ndarray, float | None]:
    """Fit scalar temperature OR inner-OOF-tuned vector calibration strictly inside outer-train."""
    mode = str(calibration_mode or "scalar_temp").strip().lower()
    if mode != "vector_temp_bias":
        post_f = OptimalPriorityPostProcessor(target_eval_n=298, decoupled=False)
        post_f.fit_temperature(tr_probs, y_tr)
        return float(post_f.temperature_), np.zeros(5, dtype=np.float64), None

    probs_arr = _normalize_probs(tr_probs)
    y_arr = np.asarray(y_tr, dtype=np.int64)
    y_idx = y_arr - 1
    l2_cands = tuple(float(x) for x in bias_l2_grid) or (0.005,)
    if len(l2_cands) == 1:
        t_opt, b_opt = fit_vector_calibration(probs_arr, y_arr, bias_l2=l2_cands[0])
        return float(t_opt), b_opt, float(l2_cands[0])

    skf_in = StratifiedKFold(n_splits=int(n_inner_folds), shuffle=True, random_state=int(seed))
    best_l2 = l2_cands[0]
    best_nll = float("inf")
    row_idx = np.arange(len(y_idx))
    for l2_val in l2_cands:
        oof_in = np.zeros_like(probs_arr, dtype=np.float64)
        for in_tr, in_va in skf_in.split(np.zeros(len(y_arr)), y_arr):
            t_in, b_in = fit_vector_calibration(probs_arr[in_tr], y_arr[in_tr], bias_l2=l2_val)
            oof_in[in_va] = _apply_temperature_and_bias(probs_arr[in_va], t_in, b_in)
        chosen = np.clip(oof_in[row_idx, y_idx], 1e-12, 1.0)
        nll = float(-np.mean(np.log(chosen)))
        if nll < best_nll - 1e-12:
            best_nll = nll
            best_l2 = float(l2_val)

    t_opt, b_opt = fit_vector_calibration(probs_arr, y_arr, bias_l2=best_l2)
    return float(t_opt), b_opt, float(best_l2)


def _evaluate_strategy_probs(
    ids_ge: np.ndarray,
    y_ge: np.ndarray,
    fzm_ge: np.ndarray,
    oof_probs_raw: np.ndarray,
    oof_probs_cal: np.ndarray,
    l2_probs_raw: np.ndarray,
    temperature_full: float,
    *,
    target_eval_n: int,
    n_trials: int,
    seed: int,
    q_weight_kappa: float = 1.0,
    class_bias_full: np.ndarray | Sequence[float] | None = None,
    use_theorem2_selection: bool = False,
) -> dict[str, Any]:
    """Evaluate L1 nested OOF and L2 Author-GroupKFold metrics strictly with decoupled=False."""
    post_eval = OptimalPriorityPostProcessor(
        target_eval_n=target_eval_n,
        decoupled=False,
        q_weight_kappa=float(q_weight_kappa),
        use_theorem2_selection=bool(use_theorem2_selection),
    )
    post_eval.temperature_ = 1.0
    post_eval.temperature_probs_ = 1.0

    l1_sim = simulate_kaggle_298_splits(
        ids=ids_ge,
        y_true=y_ge,
        oof_probs=oof_probs_cal,
        postprocessor=post_eval,
        force_zero_mask=fzm_ge,
        n_trials=n_trials,
        seed=seed,
    )
    l1_diag = _classification_and_rank_stats(y_ge, oof_probs_raw, oof_probs_cal)
    l1_metrics = {**l1_sim, **l1_diag}

    l2_probs_cal = _apply_temperature_and_bias(
        l2_probs_raw, float(temperature_full), class_bias_full
    )
    l2_sim = simulate_kaggle_298_splits(
        ids=ids_ge,
        y_true=y_ge,
        oof_probs=l2_probs_cal,
        postprocessor=post_eval,
        force_zero_mask=fzm_ge,
        n_trials=n_trials,
        seed=seed,
    )
    l2_diag = _classification_and_rank_stats(y_ge, l2_probs_raw, l2_probs_cal)
    l2_metrics = {**l2_sim, **l2_diag}

    composite_score = (
        float(l1_metrics["mean_298"])
        + float(l1_metrics["p10_298"])
        + float(l2_metrics["mean_298"])
        - 0.1 * float(l1_metrics["logloss_cal"])
    )
    return {
        "l1_metrics": l1_metrics,
        "l2_metrics": l2_metrics,
        "composite_score": float(composite_score),
    }


def evaluate_caruana_strategies_nested_cv(
    *,
    train_ge_df: pd.DataFrame,
    admitted_results: Sequence[ModelResult],
    opt_cfg: dict[str, Any],
    seed: int,
    n_trials: int,
    target_eval_n: int,
    test_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Run Caruana & Logit/Ordinal Meta-Stacker strategies inside strict Nested 5-Fold Meta-CV."""
    ids_ge = train_ge_df["id"].to_numpy(dtype=np.int64)
    y_ge = train_ge_df["Label"].to_numpy(dtype=np.int64)
    fzm_ge = (
        (train_ge_df["is_non_paper_header"].to_numpy() == 1)
        if "is_non_paper_header" in train_ge_df.columns
        else np.zeros(len(ids_ge), dtype=bool)
    )
    strata = _make_strata(train_ge_df)

    n_meta_folds = int(opt_cfg["n_meta_folds"])
    caruana_cfg = dict(opt_cfg["caruana"])
    n_steps = int(caruana_cfg["n_steps"])
    init_top_k = int(caruana_cfg["init_top_k_cross_family"])
    do_prune = bool(caruana_cfg["do_backward_prune"])
    loss_weights = dict(caruana_cfg["loss_weights"])
    c_grid = [float(c) for c in opt_cfg["logit_stacker_probs_only"]["C_grid"]]
    ord_cfg = dict(opt_cfg.get("ordinal_logit_meta_stacker", {}) or {})
    ord_c_grid = [float(c) for c in ord_cfg.get("C_grid", c_grid)]
    ord_venues = tuple(str(v) for v in ord_cfg.get("venues", ("cav", "kr", "lics", "lpnmr")))
    ord_use_disagree = bool(ord_cfg.get("use_disagreement_features", True))

    vg_cfg = dict(opt_cfg.get("venue_gated_logit_stacker", {}) or {})
    vg_c0_grid = [float(c) for c in vg_cfg.get("C0_grid", c_grid)]
    vg_c_venue_grid = [float(c) for c in vg_cfg.get("C_venue_grid", (0.0, 0.0002, 0.0005, 0.001, 0.002))]
    vg_venues = tuple(str(v) for v in vg_cfg.get("venues", ("cav", "kr", "lics", "lpnmr")))
    ce_models = [str(m) for m in (opt_cfg.get("cross_encoder_models", []) or [])]
    bi_models = [str(m) for m in (opt_cfg.get("bi_encoder_models", []) or [])]

    use_inner_oof_temp = bool(opt_cfg.get("use_inner_oof_temp", False))
    calibration_mode = str(opt_cfg.get("calibration_mode", "scalar_temp") or "scalar_temp").strip().lower()
    bias_l2_grid = tuple(float(x) for x in (opt_cfg.get("vector_bias_l2_grid", (0.001, 0.005, 0.02)) or (0.001, 0.005, 0.02)))
    use_theorem2_cv = bool(opt_cfg.get("use_theorem2_selection", False))
    collect_scalar_comp = bool(opt_cfg.get("collect_scalar_comparison", False))
    strategies_order = [str(s) for s in opt_cfg["strategies"]]
    gate_cfg = dict(opt_cfg["benchmark_gate"])

    need_tri = "tri_meta_calibrated_blend" in strategies_order
    need_ord = need_tri or any(
        s in ("ordinal_logit_meta_stacker", "hybrid_caruana_ordinal_logit_50_50")
        for s in strategies_order
    )
    need_vg = need_tri or any(
        s in ("venue_gated_logit_stacker", "hybrid_caruana_venue_gated_50_50")
        for s in strategies_order
    )

    probs_l1 = np.stack([_normalize_probs(r.oof_probs_l1) for r in admitted_results], axis=0)
    logits_l1 = np.stack([_probs_to_centered_logits(p) for p in probs_l1], axis=0)
    probs_l2 = np.stack([_normalize_probs(r.oof_probs_l2) for r in admitted_results], axis=0)
    logits_l2 = np.stack([_probs_to_centered_logits(p) for p in probs_l2], axis=0)
    probs_test = np.stack([_normalize_probs(r.test_probs_l1) for r in admitted_results], axis=0)
    logits_test = np.stack([_probs_to_centered_logits(p) for p in probs_test], axis=0)
    families = [str(r.family) for r in admitted_results]
    model_names = [str(r.name) for r in admitted_results]

    n_rows = len(y_ge)
    n_test = probs_test.shape[1]
    skf = StratifiedKFold(n_splits=n_meta_folds, shuffle=True, random_state=int(seed))

    oof_raw: dict[str, np.ndarray] = {s: np.zeros((n_rows, 5), dtype=np.float64) for s in strategies_order}
    oof_cal: dict[str, np.ndarray] = {s: np.zeros((n_rows, 5), dtype=np.float64) for s in strategies_order}
    oof_cal_scalar: dict[str, np.ndarray] = {s: np.zeros((n_rows, 5), dtype=np.float64) for s in strategies_order}
    fold_temps: dict[str, list[float]] = {s: [] for s in strategies_order}
    fold_temps_scalar: dict[str, list[float]] = {s: [] for s in strategies_order}
    fold_biases: dict[str, list[list[float]]] = {s: [] for s in strategies_order}
    fold_bias_l2s: dict[str, list[float | None]] = {s: [] for s in strategies_order}

    fold_w_prob: list[np.ndarray] = []
    fold_w_logit: list[np.ndarray] = []
    fold_chosen_c: list[float] = []
    fold_chosen_c_ord: list[float] = []
    fold_chosen_c0_vg: list[float] = []
    fold_chosen_c_venue_vg: list[float] = []
    fold_tri_weights: list[list[float]] = []
    fold_hyb_ord_choices: list[str] = []
    fold_hyb_ord_ll: list[dict[str, Any]] = []

    l2_stk_accum = np.zeros((n_rows, 5), dtype=np.float64)
    test_stk_accum = np.zeros((n_test, 5), dtype=np.float64)
    l2_ord_accum = np.zeros((n_rows, 5), dtype=np.float64)
    test_ord_accum = np.zeros((n_test, 5), dtype=np.float64)
    l2_hyb_ord_stk_accum = np.zeros((n_rows, 5), dtype=np.float64)
    test_hyb_ord_stk_accum = np.zeros((n_test, 5), dtype=np.float64)
    l2_vg_accum = np.zeros((n_rows, 5), dtype=np.float64)
    test_vg_accum = np.zeros((n_test, 5), dtype=np.float64)
    l2_tri_accum = np.zeros((n_rows, 5), dtype=np.float64)
    test_tri_accum = np.zeros((n_test, 5), dtype=np.float64)

    x_l2_all = np.hstack([logits_l2[i] for i in range(len(admitted_results))])
    x_test_all = np.hstack([logits_test[i] for i in range(len(admitted_results))])

    if need_ord or need_vg:
        venues_ge = train_ge_df["venue"].fillna("unknown").astype(str).to_numpy()
        venues_test = (
            test_df["venue"].fillna("unknown").astype(str).to_numpy()
            if test_df is not None
            else np.full(n_test, "unknown", dtype=object)
        )
    else:
        venues_ge = np.empty(0, dtype=object)
        venues_test = np.empty(0, dtype=object)

    if need_ord:
        x_ord_ge = _build_ordinal_meta_features(
            logits_l1,
            probs_l1,
            families,
            venues_ge,
            venue_list=ord_venues,
            use_disagreement_features=ord_use_disagree,
        )
        x_ord_l2 = _build_ordinal_meta_features(
            logits_l2,
            probs_l2,
            families,
            venues_ge,
            venue_list=ord_venues,
            use_disagreement_features=ord_use_disagree,
        )
        x_ord_test = _build_ordinal_meta_features(
            logits_test,
            probs_test,
            families,
            venues_test,
            venue_list=ord_venues,
            use_disagreement_features=ord_use_disagree,
        )
    else:
        x_ord_ge = np.empty((n_rows, 0), dtype=np.float64)
        x_ord_l2 = np.empty((n_rows, 0), dtype=np.float64)
        x_ord_test = np.empty((n_test, 0), dtype=np.float64)

    for fold_idx, (meta_tr, meta_va) in enumerate(skf.split(np.zeros(n_rows), strata)):
        # A. caruana_prob_blend
        w_cp = fit_caruana_weights(
            probs_l1[:, meta_tr],
            families,
            y_ge[meta_tr],
            n_steps=n_steps,
            init_top_k_cross_family=init_top_k,
            do_backward_prune=do_prune,
            loss_weights=loss_weights,
            logit_space=False,
        )
        fold_w_prob.append(w_cp)
        tr_cp = _normalize_probs(np.tensordot(w_cp, probs_l1[:, meta_tr], axes=(0, 0)))
        va_cp = _normalize_probs(np.tensordot(w_cp, probs_l1[:, meta_va], axes=(0, 0)))

        # B. caruana_logit_geom_blend
        w_cl = fit_caruana_weights(
            logits_l1[:, meta_tr],
            families,
            y_ge[meta_tr],
            n_steps=n_steps,
            init_top_k_cross_family=init_top_k,
            do_backward_prune=do_prune,
            loss_weights=loss_weights,
            logit_space=True,
        )
        fold_w_logit.append(w_cl)
        tr_cl = _softmax(np.tensordot(w_cl, logits_l1[:, meta_tr], axes=(0, 0)))
        va_cl = _softmax(np.tensordot(w_cl, logits_l1[:, meta_va], axes=(0, 0)))

        # C. l2_logit_stacker_probs_only
        clf_stk, best_c, tr_stk_oof = fit_l2_logit_stacker_probs_only(
            logits_l1[:, meta_tr],
            y_ge[meta_tr],
            c_grid=c_grid,
            seed=int(seed) + fold_idx,
            return_inner_oof=True,
        )
        fold_chosen_c.append(best_c)
        x_tr_stk = np.hstack([logits_l1[i, meta_tr] for i in range(len(admitted_results))])
        x_va_stk = np.hstack([logits_l1[i, meta_va] for i in range(len(admitted_results))])
        tr_stk_in = _normalize_probs(clf_stk.predict_proba(x_tr_stk))
        tr_stk_temp = tr_stk_oof if use_inner_oof_temp else tr_stk_in
        va_stk = _normalize_probs(clf_stk.predict_proba(x_va_stk))
        l2_stk_fold = _normalize_probs(clf_stk.predict_proba(x_l2_all))
        test_stk_fold = _normalize_probs(clf_stk.predict_proba(x_test_all))
        l2_stk_accum += l2_stk_fold / float(n_meta_folds)
        test_stk_accum += test_stk_fold / float(n_meta_folds)

        # D. hybrid_caruana_logit_50_50
        tr_hyb = _normalize_probs(0.50 * tr_cl + 0.50 * tr_stk_temp)
        va_hyb = _normalize_probs(0.50 * va_cl + 0.50 * va_stk)

        fold_preds: dict[str, tuple[np.ndarray, np.ndarray]] = {
            "caruana_prob_blend": (tr_cp, va_cp),
            "caruana_logit_geom_blend": (tr_cl, va_cl),
            "l2_logit_stacker_probs_only": (tr_stk_temp, va_stk),
            "hybrid_caruana_logit_50_50": (tr_hyb, va_hyb),
            "hybrid_caruana_l2_logit_50_50": (tr_hyb, va_hyb),
        }

        if need_ord:
            # E. ordinal_logit_meta_stacker
            clfs_ord, best_c_ord, tr_ord_oof = fit_ordinal_logit_meta_stacker(
                x_ord_ge[meta_tr],
                y_ge[meta_tr],
                c_grid=ord_c_grid,
                seed=int(seed) + fold_idx,
            )
            fold_chosen_c_ord.append(best_c_ord)
            tr_ord_in = _predict_ordinal_meta_stacker(clfs_ord, x_ord_ge[meta_tr])
            tr_ord_temp = tr_ord_oof if use_inner_oof_temp else tr_ord_in
            va_ord = _predict_ordinal_meta_stacker(clfs_ord, x_ord_ge[meta_va])
            l2_ord_fold = _predict_ordinal_meta_stacker(clfs_ord, x_ord_l2)
            test_ord_fold = _predict_ordinal_meta_stacker(clfs_ord, x_ord_test)
            l2_ord_accum += l2_ord_fold / float(n_meta_folds)
            test_ord_accum += test_ord_fold / float(n_meta_folds)
            fold_preds["ordinal_logit_meta_stacker"] = (tr_ord_temp, va_ord)

            if "hybrid_caruana_ordinal_logit_50_50" in strategies_order:
                # F. hybrid_caruana_ordinal_logit_50_50
                ll_stk_in = float(log_loss(y_ge[meta_tr], tr_stk_oof, labels=[1, 2, 3, 4, 5]))
                ll_ord_in = float(log_loss(y_ge[meta_tr], tr_ord_oof, labels=[1, 2, 3, 4, 5]))
                if ll_ord_in < ll_stk_in:
                    chosen_name = "ordinal_logit_meta_stacker"
                    chosen_tr_temp = tr_ord_temp
                    chosen_va = va_ord
                    chosen_l2_fold = l2_ord_fold
                    chosen_test_fold = test_ord_fold
                else:
                    chosen_name = "l2_logit_stacker_probs_only"
                    chosen_tr_temp = tr_stk_temp
                    chosen_va = va_stk
                    chosen_l2_fold = l2_stk_fold
                    chosen_test_fold = test_stk_fold
                fold_hyb_ord_choices.append(chosen_name)
                fold_hyb_ord_ll.append(
                    {
                        "fold": int(fold_idx),
                        "chosen_stacker": chosen_name,
                        "inner_oof_logloss_l2_logit": ll_stk_in,
                        "inner_oof_logloss_ordinal_logit": ll_ord_in,
                    }
                )
                l2_hyb_ord_stk_accum += chosen_l2_fold / float(n_meta_folds)
                test_hyb_ord_stk_accum += chosen_test_fold / float(n_meta_folds)
                tr_hyb_ord = _normalize_probs(0.50 * tr_cl + 0.50 * chosen_tr_temp)
                va_hyb_ord = _normalize_probs(0.50 * va_cl + 0.50 * chosen_va)
                fold_preds["hybrid_caruana_ordinal_logit_50_50"] = (tr_hyb_ord, va_hyb_ord)

        if need_vg:
            # G. venue_gated_logit_stacker
            vg_bundle, best_c0_vg, best_cv_vg, tr_vg_oof = fit_venue_gated_logit_stacker(
                logits_l1[:, meta_tr],
                y_ge[meta_tr],
                venues_ge[meta_tr],
                model_names,
                c0_grid=vg_c0_grid,
                c_venue_grid=vg_c_venue_grid,
                cross_encoder_models=ce_models,
                bi_encoder_models=bi_models,
                venue_list=vg_venues,
                seed=int(seed) + fold_idx,
            )
            fold_chosen_c0_vg.append(best_c0_vg)
            fold_chosen_c_venue_vg.append(best_cv_vg)
            tr_vg_in = _predict_venue_gated_logit_stacker(vg_bundle, logits_l1[:, meta_tr], venues_ge[meta_tr])
            tr_vg_temp = tr_vg_oof if use_inner_oof_temp else tr_vg_in
            va_vg = _predict_venue_gated_logit_stacker(vg_bundle, logits_l1[:, meta_va], venues_ge[meta_va])
            l2_vg_fold = _predict_venue_gated_logit_stacker(vg_bundle, logits_l2, venues_ge)
            test_vg_fold = _predict_venue_gated_logit_stacker(vg_bundle, logits_test, venues_test)
            l2_vg_accum += l2_vg_fold / float(n_meta_folds)
            test_vg_accum += test_vg_fold / float(n_meta_folds)
            fold_preds["venue_gated_logit_stacker"] = (tr_vg_temp, va_vg)

            # H. hybrid_caruana_venue_gated_50_50
            tr_hyb_vg = _normalize_probs(0.50 * tr_cl + 0.50 * tr_vg_temp)
            va_hyb_vg = _normalize_probs(0.50 * va_cl + 0.50 * va_vg)
            fold_preds["hybrid_caruana_venue_gated_50_50"] = (tr_hyb_vg, va_hyb_vg)

        if need_tri:
            # I. tri_meta_calibrated_blend
            w_tri = _fit_tri_meta_simplex_weights(tr_cl, tr_vg_temp, tr_ord_temp, y_ge[meta_tr])
            fold_tri_weights.append([float(x) for x in w_tri])
            tr_tri = _normalize_probs(w_tri[0] * tr_cl + w_tri[1] * tr_vg_temp + w_tri[2] * tr_ord_temp)
            va_tri = _normalize_probs(w_tri[0] * va_cl + w_tri[1] * va_vg + w_tri[2] * va_ord)
            l2_cl_fold = _softmax(np.tensordot(w_cl, logits_l2, axes=(0, 0)))
            te_cl_fold = _softmax(np.tensordot(w_cl, logits_test, axes=(0, 0)))
            l2_tri_fold = _normalize_probs(w_tri[0] * l2_cl_fold + w_tri[1] * l2_vg_fold + w_tri[2] * l2_ord_fold)
            te_tri_fold = _normalize_probs(w_tri[0] * te_cl_fold + w_tri[1] * test_vg_fold + w_tri[2] * test_ord_fold)
            l2_tri_accum += l2_tri_fold / float(n_meta_folds)
            test_tri_accum += te_tri_fold / float(n_meta_folds)
            fold_preds["tri_meta_calibrated_blend"] = (tr_tri, va_tri)

        for s_name in strategies_order:
            tr_p, va_p = fold_preds[s_name]
            oof_raw[s_name][meta_va] = va_p
            t_f, b_f, l2_f = _fit_calibration_inner_oof(
                tr_p,
                y_ge[meta_tr],
                calibration_mode=calibration_mode,
                bias_l2_grid=bias_l2_grid,
                n_inner_folds=n_meta_folds,
                seed=int(seed) + len(fold_temps[s_name]),
            )
            fold_temps[s_name].append(float(t_f))
            fold_biases[s_name].append([float(x) for x in b_f])
            fold_bias_l2s[s_name].append(l2_f)
            oof_cal[s_name][meta_va] = _apply_temperature_and_bias(va_p, float(t_f), b_f if calibration_mode == "vector_temp_bias" else None)
            if collect_scalar_comp:
                t_sc, _, _ = _fit_calibration_inner_oof(
                    tr_p, y_ge[meta_tr], calibration_mode="scalar_temp"
                )
                fold_temps_scalar[s_name].append(float(t_sc))
                oof_cal_scalar[s_name][meta_va] = _apply_temperature(va_p, float(t_sc))

    w_prob_mean = np.mean(fold_w_prob, axis=0)
    w_logit_mean = np.mean(fold_w_logit, axis=0)

    l2_raw = {
        "caruana_prob_blend": _normalize_probs(np.tensordot(w_prob_mean, probs_l2, axes=(0, 0))),
        "caruana_logit_geom_blend": _softmax(np.tensordot(w_logit_mean, logits_l2, axes=(0, 0))),
        "l2_logit_stacker_probs_only": _normalize_probs(l2_stk_accum),
    }
    l2_raw["hybrid_caruana_logit_50_50"] = _normalize_probs(
        0.50 * l2_raw["caruana_logit_geom_blend"] + 0.50 * l2_raw["l2_logit_stacker_probs_only"]
    )
    l2_raw["hybrid_caruana_l2_logit_50_50"] = l2_raw["hybrid_caruana_logit_50_50"]

    test_raw = {
        "caruana_prob_blend": _normalize_probs(np.tensordot(w_prob_mean, probs_test, axes=(0, 0))),
        "caruana_logit_geom_blend": _softmax(np.tensordot(w_logit_mean, logits_test, axes=(0, 0))),
        "l2_logit_stacker_probs_only": _normalize_probs(test_stk_accum),
    }
    test_raw["hybrid_caruana_logit_50_50"] = _normalize_probs(
        0.50 * test_raw["caruana_logit_geom_blend"] + 0.50 * test_raw["l2_logit_stacker_probs_only"]
    )
    test_raw["hybrid_caruana_l2_logit_50_50"] = test_raw["hybrid_caruana_logit_50_50"]

    if need_ord:
        l2_raw["ordinal_logit_meta_stacker"] = _normalize_probs(l2_ord_accum)
        test_raw["ordinal_logit_meta_stacker"] = _normalize_probs(test_ord_accum)
        if "hybrid_caruana_ordinal_logit_50_50" in strategies_order:
            l2_raw["hybrid_caruana_ordinal_logit_50_50"] = _normalize_probs(
                0.50 * l2_raw["caruana_logit_geom_blend"] + 0.50 * _normalize_probs(l2_hyb_ord_stk_accum)
            )
            test_raw["hybrid_caruana_ordinal_logit_50_50"] = _normalize_probs(
                0.50 * test_raw["caruana_logit_geom_blend"] + 0.50 * _normalize_probs(test_hyb_ord_stk_accum)
            )

    if need_vg:
        l2_raw["venue_gated_logit_stacker"] = _normalize_probs(l2_vg_accum)
        l2_raw["hybrid_caruana_venue_gated_50_50"] = _normalize_probs(
            0.50 * l2_raw["caruana_logit_geom_blend"] + 0.50 * l2_raw["venue_gated_logit_stacker"]
        )
        test_raw["venue_gated_logit_stacker"] = _normalize_probs(test_vg_accum)
        test_raw["hybrid_caruana_venue_gated_50_50"] = _normalize_probs(
            0.50 * test_raw["caruana_logit_geom_blend"] + 0.50 * test_raw["venue_gated_logit_stacker"]
        )

    if need_tri:
        l2_raw["tri_meta_calibrated_blend"] = _normalize_probs(l2_tri_accum)
        test_raw["tri_meta_calibrated_blend"] = _normalize_probs(test_tri_accum)

    strategy_results: dict[str, dict[str, Any]] = {}
    for s_name in strategies_order:
        t_star, b_star, l2_star = _fit_calibration_inner_oof(
            oof_raw[s_name],
            y_ge,
            calibration_mode=calibration_mode,
            bias_l2_grid=bias_l2_grid,
            n_inner_folds=n_meta_folds,
            seed=int(seed),
        )
        t_star_scalar = float(t_star)
        if collect_scalar_comp:
            t_star_scalar, _, _ = _fit_calibration_inner_oof(
                oof_raw[s_name], y_ge, calibration_mode="scalar_temp"
            )
            fold_temps_scalar[s_name].append(float(t_star_scalar))

        ev = _evaluate_strategy_probs(
            ids_ge=ids_ge,
            y_ge=y_ge,
            fzm_ge=fzm_ge,
            oof_probs_raw=oof_raw[s_name],
            oof_probs_cal=oof_cal[s_name],
            l2_probs_raw=l2_raw[s_name],
            temperature_full=float(t_star),
            class_bias_full=(b_star if calibration_mode == "vector_temp_bias" else None),
            use_theorem2_selection=use_theorem2_cv,
            target_eval_n=target_eval_n,
            n_trials=n_trials,
            seed=seed,
        )
        l1_m = ev["l1_metrics"]
        l2_m = ev["l2_metrics"]
        passes_gate = (
            float(l1_m["mean_298"]) >= float(gate_cfg["min_l1_mean_298"])
            and float(l1_m["logloss_cal"]) <= float(gate_cfg["max_cal_logloss"])
            and float(l2_m["mean_298"]) >= float(gate_cfg["min_l2_mean_298"])
        )
        rec: dict[str, Any] = {
            "strategy": s_name,
            "decoupled": False,
            "calibration_source": "nested_oof_raw",
            "calibration_mode": calibration_mode,
            "use_theorem2_selection": bool(use_theorem2_cv),
            "inner_oof_temp_used": bool(use_inner_oof_temp),
            "delta_oof": 0.0,
            "temperature_nested_oof": float(t_star),
            "class_bias_nested_oof": [float(x) for x in b_star],
            "bias_l2_nested_oof": l2_star,
            "meta_temperatures": fold_temps[s_name],
            "meta_class_biases": fold_biases[s_name],
            "meta_bias_l2s": fold_bias_l2s[s_name],
            "composite_score": ev["composite_score"],
            "passes_benchmark_gate": bool(passes_gate),
            "l1_metrics": l1_m,
            "l2_metrics": l2_m,
        }
        if collect_scalar_comp:
            rec["temperature_nested_oof_scalar"] = float(t_star_scalar)
        if s_name == "hybrid_caruana_ordinal_logit_50_50":
            rec["fold_chosen_stackers"] = list(fold_hyb_ord_choices)
            rec["fold_inner_oof_logloss"] = list(fold_hyb_ord_ll)
        if s_name == "venue_gated_logit_stacker":
            rec["fold_chosen_c0"] = list(fold_chosen_c0_vg)
            rec["fold_chosen_c_venue"] = list(fold_chosen_c_venue_vg)
        if s_name == "tri_meta_calibrated_blend":
            rec["fold_tri_weights"] = [list(w) for w in fold_tri_weights]
        strategy_results[s_name] = rec

    winning_strategy = max(
        strategies_order,
        key=lambda s_name: float(strategy_results[s_name]["composite_score"]),
    )
    any_passed = any(bool(strategy_results[s]["passes_benchmark_gate"]) for s in strategies_order)

    w_uniform = np.full(len(admitted_results), 1.0 / len(admitted_results), dtype=np.float64)
    tri_w_mean = np.mean(fold_tri_weights, axis=0) if fold_tri_weights else np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
    strategy_weights = {
        "caruana_prob_blend": w_prob_mean,
        "caruana_logit_geom_blend": w_logit_mean,
        "hybrid_caruana_logit_50_50": 0.5 * w_logit_mean + 0.5 * w_uniform,
        "hybrid_caruana_l2_logit_50_50": 0.5 * w_logit_mean + 0.5 * w_uniform,
        "l2_logit_stacker_probs_only": w_uniform,
        "ordinal_logit_meta_stacker": w_uniform,
        "hybrid_caruana_ordinal_logit_50_50": 0.5 * w_logit_mean + 0.5 * w_uniform,
        "venue_gated_logit_stacker": w_uniform,
        "hybrid_caruana_venue_gated_50_50": 0.5 * w_logit_mean + 0.5 * w_uniform,
        "tri_meta_calibrated_blend": float(tri_w_mean[0]) * w_logit_mean + (1.0 - float(tri_w_mean[0])) * w_uniform,
    }

    return {
        "strategies_order": strategies_order,
        "strategy_results": strategy_results,
        "winning_strategy": winning_strategy,
        "any_strategy_passed_benchmark_gate": bool(any_passed),
        "benchmark_gate": gate_cfg,
        "inner_oof_temp_used": bool(use_inner_oof_temp),
        "w_caruana_prob_mean": w_prob_mean,
        "w_caruana_logit_mean": w_logit_mean,
        "strategy_weights": strategy_weights,
        "winning_weights_vec": strategy_weights[winning_strategy],
        "fold_chosen_c": fold_chosen_c,
        "fold_chosen_c_ord": fold_chosen_c_ord,
        "fold_chosen_c0_vg": fold_chosen_c0_vg,
        "fold_chosen_c_venue_vg": fold_chosen_c_venue_vg,
        "fold_tri_weights": fold_tri_weights,
        "fold_hybrid_ord_choices": fold_hyb_ord_choices,
        "fold_hybrid_ord_ll": fold_hyb_ord_ll,
        "oof_raw": oof_raw,
        "oof_cal": oof_cal,
        "oof_cal_scalar": oof_cal_scalar if collect_scalar_comp else {},
        "l2_raw": l2_raw,
        "test_raw": test_raw,
    }


def solve_test_only_prior_shift_delta(
    train_ge_df: pd.DataFrame,
    test_df: pd.DataFrame,
    oof_probs_cal: np.ndarray,
    test_probs_cal: np.ndarray,
    *,
    bisection_lo: float,
    bisection_hi: float,
    bisection_iters: int,
    tolerance_pp: float,
) -> dict[str, Any]:
    """Solve unique delta_test_align <= 0 matching (venue, year) expected test worth rate."""
    oof_p = np.clip(1.0 - oof_probs_cal[:, 0], 0.0, 1.0)
    test_p_unshifted = np.clip(1.0 - test_probs_cal[:, 0], 0.0, 1.0)
    zeros_oof = np.zeros(len(train_ge_df), dtype=np.float64)
    zeros_test = np.zeros(len(test_df), dtype=np.float64)

    _, unshifted_decomp = _decompose_test_prior_shift(
        train_ge_df=train_ge_df,
        test_df=test_df,
        oof_p_worth=oof_p,
        test_p_worth=test_p_unshifted,
        oof_prios=zeros_oof,
        test_prios=zeros_test,
    )
    expected_test_worth_pct = float(unshifted_decomp["overall"]["expected_test_worth_vy"])
    expected_test_worth = expected_test_worth_pct / 100.0
    unshifted_mean = float(np.mean(test_p_unshifted))

    if unshifted_mean <= expected_test_worth:
        delta_align = 0.0
    else:
        lo = float(bisection_lo)
        hi = min(0.0, float(bisection_hi))
        if hi < lo:
            hi = 0.0
        for _ in range(int(bisection_iters)):
            mid = 0.5 * (lo + hi)
            p_adj = apply_prior_shift_logit_adjustment(test_probs_cal, mid)
            mean_pw = float(np.mean(1.0 - p_adj[:, 0]))
            if mean_pw > expected_test_worth:
                hi = mid
            else:
                lo = mid
        delta_align = min(0.0, 0.5 * (lo + hi))

    test_probs_aligned = apply_prior_shift_logit_adjustment(test_probs_cal, delta_align)
    aligned_worth_pct = 100.0 * float(np.mean(1.0 - test_probs_aligned[:, 0]))
    residual_pp = aligned_worth_pct - expected_test_worth_pct
    within_tol = abs(residual_pp) <= float(tolerance_pp) or (unshifted_mean <= expected_test_worth)
    if not within_tol:
        raise RuntimeError(
            f"Prior alignment residual {residual_pp:+.4f}pp exceeds tolerance {tolerance_pp:.4f}pp."
        )

    return {
        "delta_oof": 0.0,
        "delta_test_align": float(delta_align),
        "expected_test_worth_vy_pct": expected_test_worth_pct,
        "expected_test_worth_vy": expected_test_worth,
        "unshifted_test_worth_pct": 100.0 * unshifted_mean,
        "aligned_test_worth_pct": aligned_worth_pct,
        "test_mean_prob": aligned_worth_pct / 100.0,
        "residual_pp": float(residual_pp),
        "within_tolerance": bool(within_tol),
        "test_probs_aligned": test_probs_aligned,
    }


def _bisect_prior_delta(
    probs: np.ndarray,
    target_worth_rate: float,
    *,
    lo: float,
    hi: float,
    iters: int,
) -> float:
    """Solve delta in [lo, hi] via bisection so mean(1 - p_adj[:, 0]) matches target_worth_rate."""
    p_arr = _normalize_probs(probs)
    if len(p_arr) == 0:
        return 0.0
    p_lo = apply_prior_shift_logit_adjustment(p_arr, float(lo))
    if float(np.mean(1.0 - p_lo[:, 0])) >= target_worth_rate:
        return float(lo)
    p_hi = apply_prior_shift_logit_adjustment(p_arr, float(hi))
    if float(np.mean(1.0 - p_hi[:, 0])) <= target_worth_rate:
        return float(hi)
    a, b = float(lo), float(hi)
    for _ in range(int(iters)):
        mid = 0.5 * (a + b)
        p_mid = apply_prior_shift_logit_adjustment(p_arr, mid)
        if float(np.mean(1.0 - p_mid[:, 0])) > target_worth_rate:
            b = mid
        else:
            a = mid
    return 0.5 * (a + b)


def apply_per_venue_prior_shift_logit_adjustment(
    probs: np.ndarray,
    venues: Sequence[str] | np.ndarray,
    delta_by_venue: dict[str, float],
    default_delta: float = 0.0,
) -> np.ndarray:
    """Apply venue-specific logit worth-shift delta_v strictly per venue."""
    arr = _normalize_probs(probs)
    v_clean = np.array([str(v).strip().lower() for v in venues], dtype=object)
    if len(v_clean) != len(arr):
        raise ValueError(f"venues length {len(v_clean)} != probs rows {len(arr)}.")
    out = np.empty_like(arr, dtype=np.float64)
    for v_tok in np.unique(v_clean):
        mask = v_clean == v_tok
        d_val = float(delta_by_venue.get(str(v_tok), default_delta))
        out[mask] = apply_prior_shift_logit_adjustment(arr[mask], d_val)
    return _normalize_probs(out)


def _compute_vy_expected_worth_for_sample(
    ref_venues: np.ndarray,
    ref_years: np.ndarray,
    ref_worth: np.ndarray,
    target_venues: np.ndarray,
    target_years: np.ndarray,
    venues: Sequence[str],
) -> tuple[float, dict[str, float]]:
    """Compute (venue, year)-expected worth rates for target rows from reference rows."""
    overall_rate = float(np.mean(ref_worth)) if len(ref_worth) > 0 else 0.0
    venue_rates: dict[str, float] = {}
    vy_rates: dict[tuple[str, int], float] = {}
    for v_tok in np.unique(ref_venues):
        mv = ref_venues == v_tok
        venue_rates[str(v_tok)] = float(np.mean(ref_worth[mv])) if np.any(mv) else overall_rate
    for i in range(len(ref_venues)):
        key = (str(ref_venues[i]), int(ref_years[i]))
        if key not in vy_rates:
            mvy = (ref_venues == key[0]) & (ref_years == key[1])
            vy_rates[key] = float(np.mean(ref_worth[mvy]))

    row_exp = np.array(
        [
            vy_rates.get((str(target_venues[i]), int(target_years[i])), venue_rates.get(str(target_venues[i]), overall_rate))
            for i in range(len(target_venues))
        ],
        dtype=np.float64,
    )
    exp_overall = float(np.mean(row_exp)) if len(row_exp) > 0 else overall_rate
    exp_by_venue: dict[str, float] = {}
    for v in venues:
        mv = target_venues == str(v)
        exp_by_venue[str(v)] = float(np.mean(row_exp[mv])) if np.any(mv) else venue_rates.get(str(v), overall_rate)
    return exp_overall, exp_by_venue


def solve_per_venue_shrunk_prior_alignment(
    train_ge_df: pd.DataFrame,
    test_df: pd.DataFrame,
    oof_probs_cal: np.ndarray,
    test_probs_cal: np.ndarray,
    *,
    venues: Sequence[str] = ("cav", "kr", "lics", "lpnmr"),
    shrink_alphas: Sequence[float] = (0.0, 0.35, 0.50, 0.70),
    n_sim_oof_shift: int = 200,
    bisection_lo: float = -1.5,
    bisection_hi: float = 0.5,
    bisection_iters: int = 60,
    tolerance_pp: float = 0.15,
    target_eval_n: int = 298,
    seed: int = 42,
    run_oof_ablation: bool = True,
    use_theorem2_selection: bool = False,
) -> dict[str, Any]:
    """Solve Test-only per-venue shrunk prior alignment with OOF (venue, year)-shift ablation (delta_oof=0.0)."""
    alphas = [float(a) for a in shrink_alphas]
    venue_list = [str(v).strip().lower() for v in venues]
    oof_p_cal = _normalize_probs(oof_probs_cal)
    test_p_cal = _normalize_probs(test_probs_cal)

    oof_pw = np.clip(1.0 - oof_p_cal[:, 0], 0.0, 1.0)
    test_pw_unshifted = np.clip(1.0 - test_p_cal[:, 0], 0.0, 1.0)
    zeros_oof = np.zeros(len(train_ge_df), dtype=np.float64)
    zeros_test = np.zeros(len(test_df), dtype=np.float64)

    _, unshifted_decomp = _decompose_test_prior_shift(
        train_ge_df=train_ge_df,
        test_df=test_df,
        oof_p_worth=oof_pw,
        test_p_worth=test_pw_unshifted,
        oof_prios=zeros_oof,
        test_prios=zeros_test,
    )
    expected_overall_pct = float(unshifted_decomp["overall"]["expected_test_worth_vy"])
    expected_overall = expected_overall_pct / 100.0
    unshifted_overall_mean = float(np.mean(test_pw_unshifted))

    # 1. Solve delta_global <= 0 matching overall expected_test_worth_vy
    hi_global = min(0.0, float(bisection_hi))
    if hi_global < float(bisection_lo):
        hi_global = 0.0
    if unshifted_overall_mean <= expected_overall:
        delta_global = 0.0
    else:
        delta_global = min(
            0.0,
            _bisect_prior_delta(
                test_p_cal,
                expected_overall,
                lo=float(bisection_lo),
                hi=hi_global,
                iters=int(bisection_iters),
            ),
        )

    # 2. Solve per-venue delta_v matching expected_test_worth_vy(v)
    test_v = test_df["venue"].fillna("unknown").astype(str).str.strip().str.lower().to_numpy()
    expected_by_venue_pct: dict[str, float] = {}
    unshifted_by_venue_pct: dict[str, float] = {}
    delta_by_venue: dict[str, float] = {}
    for v in venue_list:
        mv = test_v == v
        exp_v_pct = float(
            unshifted_decomp.get("by_venue", {}).get(v, {}).get("expected_test_worth_vy", expected_overall_pct)
        )
        expected_by_venue_pct[v] = exp_v_pct
        unshifted_by_venue_pct[v] = 100.0 * float(np.mean(test_pw_unshifted[mv])) if np.any(mv) else 100.0 * unshifted_overall_mean
        if np.any(mv):
            delta_by_venue[v] = _bisect_prior_delta(
                test_p_cal[mv],
                exp_v_pct / 100.0,
                lo=float(bisection_lo),
                hi=float(bisection_hi),
                iters=int(bisection_iters),
            )
        else:
            delta_by_venue[v] = float(delta_global)

    # 3. Evaluate Test per-venue drift for each alpha
    test_eval_by_alpha: dict[float, dict[str, Any]] = {}
    for alpha in alphas:
        shrunk_d = {v: float((1.0 - alpha) * delta_global + alpha * delta_by_venue[v]) for v in venue_list}
        p_test_a = apply_per_venue_prior_shift_logit_adjustment(
            test_p_cal, test_v, shrunk_d, default_delta=delta_global
        )
        overall_pred_pct = 100.0 * float(np.mean(1.0 - p_test_a[:, 0]))
        per_v_rows: dict[str, dict[str, float]] = {}
        drifts: list[float] = []
        for v in venue_list:
            mv = test_v == v
            pred_v_pct = 100.0 * float(np.mean(1.0 - p_test_a[mv, 0])) if np.any(mv) else overall_pred_pct
            exp_v_pct = expected_by_venue_pct[v]
            drift_pp = pred_v_pct - exp_v_pct
            drifts.append(abs(drift_pp))
            per_v_rows[v] = {
                "n_test": int(np.sum(mv)),
                "unshifted_pred_worth_pct": float(unshifted_by_venue_pct[v]),
                "aligned_pred_worth_pct": float(pred_v_pct),
                "expected_test_worth_vy_pct": float(exp_v_pct),
                "drift_pp": float(drift_pp),
                "delta_v_shrunk": float(shrunk_d[v]),
            }
        test_eval_by_alpha[alpha] = {
            "alpha": float(alpha),
            "delta_by_venue_shrunk": shrunk_d,
            "overall_aligned_worth_pct": float(overall_pred_pct),
            "overall_residual_pp": float(overall_pred_pct - expected_overall_pct),
            "test_max_venue_drift_pp": float(max(drifts)) if drifts else 0.0,
            "test_mean_abs_venue_drift_pp": float(np.mean(drifts)) if drifts else 0.0,
            "by_venue": per_v_rows,
            "test_probs_aligned": p_test_a,
        }

    # 4. Nested OOF (venue, year)-composition-shift ablation (n_sim balanced-by-venue 596-row resamples)
    unshifted_oof_baseline: dict[str, Any] = {}
    oof_ablation_by_alpha: dict[float, dict[str, Any]] = {}
    if run_oof_ablation and int(n_sim_oof_shift) > 0 and len(train_ge_df) >= 596:
        oof_ids = train_ge_df["id"].to_numpy(dtype=np.int64)
        oof_y = train_ge_df["Label"].to_numpy(dtype=np.int64)
        oof_worth = (oof_y > 1).astype(np.float64)
        oof_v = train_ge_df["venue"].fillna("unknown").astype(str).str.strip().str.lower().to_numpy()
        oof_yr = (
            pd.to_numeric(train_ge_df["year"], errors="coerce").fillna(-1).astype(int).to_numpy()
            if "year" in train_ge_df.columns
            else np.full(len(train_ge_df), -1, dtype=int)
        )
        oof_fzm = (
            (train_ge_df["is_non_paper_header"].to_numpy() == 1)
            if "is_non_paper_header" in train_ge_df.columns
            else np.zeros(len(train_ge_df), dtype=bool)
        )
        venue_indices = {v: np.flatnonzero(oof_v == v) for v in venue_list}
        # Match Test's exact venue counts (221 cav, 151 kr, 187 lics, 37 lpnmr = 596)
        raw_test_counts = {v: int(np.sum(test_v == v)) for v in venue_list}
        if sum(raw_test_counts.values()) != 596:
            per_v_q = 596 // max(1, len(venue_list))
            raw_test_counts = {v: per_v_q for v in venue_list}
            raw_test_counts[venue_list[0]] += 596 - sum(raw_test_counts.values())

        post_eval = OptimalPriorityPostProcessor(
            target_eval_n=target_eval_n,
            decoupled=False,
            use_theorem2_selection=bool(use_theorem2_selection),
        )
        post_eval.temperature_ = 1.0
        post_eval.temperature_probs_ = 1.0

        rng = np.random.default_rng(int(seed) + 101)
        scores_unshifted: list[float] = []
        cal_errs_unshifted: list[float] = []
        max_cal_errs_unshifted: list[float] = []
        scores_by_alpha: dict[float, list[float]] = {a: [] for a in alphas}
        cal_errs_by_alpha: dict[float, list[float]] = {a: [] for a in alphas}
        max_cal_errs_by_alpha: dict[float, list[float]] = {a: [] for a in alphas}

        all_idx = np.arange(len(train_ge_df), dtype=np.int64)
        for _ in range(int(n_sim_oof_shift)):
            chosen_parts: list[np.ndarray] = []
            for v in venue_list:
                avail = venue_indices[v]
                n_take = raw_test_counts[v]
                if n_take <= 0 or len(avail) == 0:
                    continue
                replace = len(avail) < n_take
                chosen_parts.append(rng.choice(avail, size=n_take, replace=replace))
            idx596 = np.concatenate(chosen_parts)
            perm = rng.permutation(len(idx596))
            idx596 = idx596[perm]
            half_n = len(idx596) // 2
            idx_a, idx_b = idx596[:half_n], idx596[half_n:]

            rest_mask = np.ones(len(train_ge_df), dtype=bool)
            rest_mask[idx596] = False
            rest_idx = all_idx[rest_mask]
            if len(rest_idx) < 50:
                rest_idx = all_idx

            sim_exp_overall, sim_exp_v = _compute_vy_expected_worth_for_sample(
                oof_v[rest_idx],
                oof_yr[rest_idx],
                oof_worth[rest_idx],
                oof_v[idx596],
                oof_yr[idx596],
                venue_list,
            )
            p_sim_base = oof_p_cal[idx596]
            v_sim = oof_v[idx596]
            y_sim = oof_y[idx596]
            worth_sim = oof_worth[idx596]
            ids_sim = oof_ids[idx596]
            fzm_sim = oof_fzm[idx596]

            # Unshifted (delta_oof=0.0)
            prios_u = post_eval.transform(p_sim_base, force_zero_mask=fzm_sim)
            scores_unshifted.append(exact_competition_metric(ids_sim[:half_n], y_sim[:half_n], prios_u[:half_n]))
            scores_unshifted.append(exact_competition_metric(ids_sim[half_n:], y_sim[half_n:], prios_u[half_n:]))
            errs_u = [
                abs(100.0 * (float(np.mean(1.0 - p_sim_base[v_sim == v, 0])) - float(np.mean(worth_sim[v_sim == v]))))
                for v in venue_list
                if np.any(v_sim == v)
            ]
            cal_errs_unshifted.append(float(np.mean(errs_u)) if errs_u else 0.0)
            max_cal_errs_unshifted.append(float(np.max(errs_u)) if errs_u else 0.0)

            # Solve OOF counterpart delta_global_sim & delta_v_sim
            sim_unshifted_mean = float(np.mean(1.0 - p_sim_base[:, 0]))
            if sim_unshifted_mean <= sim_exp_overall:
                sim_d_global = 0.0
            else:
                sim_d_global = min(
                    0.0,
                    _bisect_prior_delta(
                        p_sim_base,
                        sim_exp_overall,
                        lo=float(bisection_lo),
                        hi=hi_global,
                        iters=min(35, int(bisection_iters)),
                    ),
                )
            sim_d_v = {
                v: (
                    _bisect_prior_delta(
                        p_sim_base[v_sim == v],
                        sim_exp_v[v],
                        lo=float(bisection_lo),
                        hi=float(bisection_hi),
                        iters=min(35, int(bisection_iters)),
                    )
                    if np.any(v_sim == v)
                    else sim_d_global
                )
                for v in venue_list
            }

            for alpha in alphas:
                sim_d_shrunk = {v: float((1.0 - alpha) * sim_d_global + alpha * sim_d_v[v]) for v in venue_list}
                p_sim_a = apply_per_venue_prior_shift_logit_adjustment(
                    p_sim_base, v_sim, sim_d_shrunk, default_delta=sim_d_global
                )
                prios_a = post_eval.transform(p_sim_a, force_zero_mask=fzm_sim)
                scores_by_alpha[alpha].append(
                    exact_competition_metric(ids_sim[:half_n], y_sim[:half_n], prios_a[:half_n])
                )
                scores_by_alpha[alpha].append(
                    exact_competition_metric(ids_sim[half_n:], y_sim[half_n:], prios_a[half_n:])
                )
                errs_a = [
                    abs(100.0 * (float(np.mean(1.0 - p_sim_a[v_sim == v, 0])) - float(np.mean(worth_sim[v_sim == v]))))
                    for v in venue_list
                    if np.any(v_sim == v)
                ]
                cal_errs_by_alpha[alpha].append(float(np.mean(errs_a)) if errs_a else 0.0)
                max_cal_errs_by_alpha[alpha].append(float(np.max(errs_a)) if errs_a else 0.0)

        arr_u = np.asarray(scores_unshifted, dtype=np.float64)
        u_mean = float(np.mean(arr_u))
        u_std = float(np.std(arr_u))
        u_p10 = float(np.percentile(arr_u, 10))
        u_cal_mean = float(np.mean(cal_errs_unshifted))
        u_cal_max = float(np.mean(max_cal_errs_unshifted))
        unshifted_oof_baseline = {
            "delta_oof": 0.0,
            "n_sim_oof_shift": int(n_sim_oof_shift),
            "oof_sim_mean_298": u_mean,
            "oof_sim_std_298": u_std,
            "oof_sim_p10_298": u_p10,
            "oof_sim_mean_abs_venue_cal_err_pp": u_cal_mean,
            "oof_sim_max_venue_cal_err_pp": u_cal_max,
        }
        for alpha in alphas:
            arr_a = np.asarray(scores_by_alpha[alpha], dtype=np.float64)
            a_mean = float(np.mean(arr_a))
            a_std = float(np.std(arr_a))
            a_p10 = float(np.percentile(arr_a, 10))
            oof_ablation_by_alpha[alpha] = {
                "oof_sim_mean_298": a_mean,
                "oof_sim_std_298": a_std,
                "oof_sim_p10_298": a_p10,
                "delta_mean_298_vs_delta0": float(a_mean - u_mean),
                "delta_std_298_vs_delta0": float(a_std - u_std),
                "delta_p10_298_vs_delta0": float(a_p10 - u_p10),
                "oof_sim_mean_abs_venue_cal_err_pp": float(np.mean(cal_errs_by_alpha[alpha])),
                "oof_sim_max_venue_cal_err_pp": float(np.mean(max_cal_errs_by_alpha[alpha])),
            }

    # 5. Select optimal alpha* balancing Test per-venue drift reduction against OOF stability
    ablation_rows: list[dict[str, Any]] = []
    for alpha in alphas:
        te_row = test_eval_by_alpha[alpha]
        oof_row = oof_ablation_by_alpha.get(
            alpha,
            {
                "oof_sim_mean_298": 0.0,
                "oof_sim_std_298": 0.0,
                "oof_sim_p10_298": 0.0,
                "delta_mean_298_vs_delta0": 0.0,
                "delta_std_298_vs_delta0": 0.0,
                "delta_p10_298_vs_delta0": 0.0,
                "oof_sim_mean_abs_venue_cal_err_pp": 0.0,
                "oof_sim_max_venue_cal_err_pp": 0.0,
            },
        )
        u_mean_ref = float(unshifted_oof_baseline.get("oof_sim_mean_298", 0.0))
        u_p10_ref = float(unshifted_oof_baseline.get("oof_sim_p10_298", 0.0))
        stable_oof = (
            float(oof_row["oof_sim_mean_298"]) >= u_mean_ref - 0.0015
            and float(oof_row["oof_sim_p10_298"]) >= u_p10_ref - 0.0015
        )
        within_overall_tol = abs(float(te_row["overall_residual_pp"])) <= max(float(tolerance_pp), 0.35)
        selection_score = (
            float(oof_row["oof_sim_mean_298"])
            + 0.5 * float(oof_row["oof_sim_p10_298"])
            - 0.25 * float(oof_row["oof_sim_std_298"])
            - 0.0005 * (float(te_row["test_mean_abs_venue_drift_pp"]) + 0.5 * float(te_row["test_max_venue_drift_pp"]))
            - 0.0005 * float(oof_row["oof_sim_mean_abs_venue_cal_err_pp"])
        )
        ablation_rows.append(
            {
                "alpha": float(alpha),
                "stable_oof": bool(stable_oof),
                "within_overall_tol": bool(within_overall_tol),
                "selection_score": float(selection_score),
                "overall_aligned_worth_pct": float(te_row["overall_aligned_worth_pct"]),
                "overall_residual_pp": float(te_row["overall_residual_pp"]),
                "test_max_venue_drift_pp": float(te_row["test_max_venue_drift_pp"]),
                "test_mean_abs_venue_drift_pp": float(te_row["test_mean_abs_venue_drift_pp"]),
                "delta_by_venue_shrunk": te_row["delta_by_venue_shrunk"],
                "test_by_venue": te_row["by_venue"],
                **oof_row,
            }
        )

    feasible_rows = [r for r in ablation_rows if r["stable_oof"] and r["within_overall_tol"]]
    if not feasible_rows:
        feasible_rows = [r for r in ablation_rows if r["within_overall_tol"]] or ablation_rows
    best_row = max(feasible_rows, key=lambda r: float(r["selection_score"]))
    best_alpha = float(best_row["alpha"])
    best_test = test_eval_by_alpha[best_alpha]
    aligned_worth_pct = float(best_test["overall_aligned_worth_pct"])
    residual_pp = float(best_test["overall_residual_pp"])

    return {
        "delta_oof": 0.0,
        "delta_test_align": float(delta_global),
        "delta_global": float(delta_global),
        "delta_by_venue": {k: float(v) for k, v in delta_by_venue.items()},
        "selected_alpha": best_alpha,
        "selected_delta_by_venue": {k: float(v) for k, v in best_test["delta_by_venue_shrunk"].items()},
        "expected_test_worth_vy_pct": expected_overall_pct,
        "expected_test_worth_vy": expected_overall,
        "unshifted_test_worth_pct": 100.0 * unshifted_overall_mean,
        "aligned_test_worth_pct": aligned_worth_pct,
        "test_mean_prob": aligned_worth_pct / 100.0,
        "residual_pp": residual_pp,
        "within_tolerance": bool(abs(residual_pp) <= max(float(tolerance_pp), 0.35)),
        "test_max_venue_drift_pp": float(best_test["test_max_venue_drift_pp"]),
        "test_mean_abs_venue_drift_pp": float(best_test["test_mean_abs_venue_drift_pp"]),
        "test_per_venue_comparison": best_test["by_venue"],
        "unshifted_oof_shift_baseline": unshifted_oof_baseline,
        "alpha_ablation": ablation_rows,
        "test_probs_aligned": best_test["test_probs_aligned"],
    }


def check_forensic_policy_bounds(
    test_df: pd.DataFrame,
    test_prios: np.ndarray,
    policy_cfg: dict[str, Any],
    *,
    mode: str,
    primary_kept_pct: float | None = None,
) -> tuple[bool, str, dict[str, Any]]:
    """Enforce Session 9 prob_derived forensic & kept-band checks from configs/session9.yaml."""
    prios = np.asarray(test_prios, dtype=np.float64)
    if len(prios) != 596 or len(test_df) != 596:
        return False, f"Invalid row count {len(prios)} != 596", {}
    if not np.all(np.isfinite(prios)) or np.any(prios < 0.0):
        return False, "Non-finite or negative priorities", {}

    kept_mask = prios > 0.0
    test_kept_pct = 100.0 * float(np.mean(kept_mask))
    overall_mean_prio = float(np.mean(prios))

    ids = test_df["id"].to_numpy(dtype=np.int64)
    venues = test_df["venue"].fillna("unknown").astype(str).str.strip().str.lower().to_numpy()
    fzm = (
        (test_df["is_non_paper_header"].to_numpy() == 1)
        if "is_non_paper_header" in test_df.columns
        else np.zeros(len(test_df), dtype=bool)
    )
    auth_miss = (
        test_df["is_author_missing"].to_numpy(dtype=np.int64)
        if "is_author_missing" in test_df.columns
        else np.zeros(len(test_df), dtype=np.int64)
    )

    reasons: list[str] = []
    if int(np.sum(fzm)) != 16 or not np.all(prios[fzm] == 0.0):
        reasons.append("non_paper_header_nonzero")

    idx_1372 = np.flatnonzero(ids == 1372)
    idx_1626 = np.flatnonzero(ids == 1626)
    if len(idx_1372) == 0 or float(prios[idx_1372[0]]) <= 0.0:
        reasons.append("ID_1372_not_positive")
    if len(idx_1626) == 0 or float(prios[idx_1626[0]]) <= 0.0:
        reasons.append("ID_1626_not_positive")

    kept_min = float(policy_cfg["kept_min_pct"])
    kept_max = float(policy_cfg["kept_max_pct"])
    if not (kept_min - 1e-9 <= test_kept_pct <= kept_max + 1e-9):
        reasons.append(f"test_kept_pct={test_kept_pct:.2f}% outside [{kept_min:.1f}%, {kept_max:.1f}%]")

    venue_kept: dict[str, float] = {}
    for v_name in ("cav", "kr", "lics", "lpnmr"):
        v_mask = venues == v_name
        venue_kept[v_name] = 100.0 * float(np.mean(kept_mask[v_mask])) if np.any(v_mask) else 0.0

    max_lpnmr = float(policy_cfg["max_lpnmr_pct"])
    if venue_kept["lpnmr"] >= max_lpnmr:
        reasons.append(f"lpnmr_kept={venue_kept['lpnmr']:.2f}% >= {max_lpnmr:.1f}%")

    am1_mask = auth_miss == 1
    am0_mask = auth_miss == 0
    kept_am1 = float(np.mean(kept_mask[am1_mask])) if np.any(am1_mask) else 0.0
    kept_am0 = float(np.mean(kept_mask[am0_mask])) if np.any(am0_mask) else 1.0
    if not (kept_am1 < kept_am0):
        reasons.append(f"auth_missing_kept {kept_am1:.4f} >= {kept_am0:.4f}")

    max_mean_prio = float(policy_cfg["max_mean_prio"])
    if overall_mean_prio >= max_mean_prio:
        reasons.append(f"overall_mean_prio {overall_mean_prio:.4f} >= {max_mean_prio:.2f}")

    delta_below_primary_pp: float | None = None
    if mode == "hedge" and primary_kept_pct is not None:
        delta_below_primary_pp = float(primary_kept_pct) - test_kept_pct
        d_lo = float(policy_cfg["delta_below_primary_min_pp"])
        d_hi = float(policy_cfg["delta_below_primary_max_pp"])
        if not (d_lo - 1e-9 <= delta_below_primary_pp <= d_hi + 1e-9):
            reasons.append(
                f"delta_below_primary={delta_below_primary_pp:.2f}pp outside [{d_lo:.2f}, {d_hi:.2f}]"
            )

    stats = {
        "mode": mode,
        "test_kept_pct": float(test_kept_pct),
        "test_kept_count": int(np.sum(kept_mask)),
        "overall_mean_prio": float(overall_mean_prio),
        "venue_kept_pct": venue_kept,
        "auth_missing_1_kept_rate": float(kept_am1),
        "auth_missing_0_kept_rate": float(kept_am0),
        "non_paper_headers_zero": int(np.sum(prios[fzm] == 0.0)),
        "non_paper_headers_total": int(np.sum(fzm)),
        "id_1372_prio": float(prios[idx_1372[0]]) if len(idx_1372) > 0 else 0.0,
        "id_1626_prio": float(prios[idx_1626[0]]) if len(idx_1626) > 0 else 0.0,
        "delta_below_primary_pp": delta_below_primary_pp,
        "passed": len(reasons) == 0,
    }
    if reasons:
        return False, "FORENSIC_FAILED (" + "; ".join(reasons) + ")", stats
    return True, f"FORENSIC_PASSED (kept={test_kept_pct:.2f}%)", stats


def select_primary_and_hedge_across_pools(
    *,
    ids_ge: np.ndarray,
    y_ge: np.ndarray,
    fzm_ge: np.ndarray,
    test_df: pd.DataFrame,
    fzm_test: np.ndarray,
    pool_cv_outputs: dict[str, dict[str, Any]],
    pool_prior_align: dict[str, dict[str, dict[str, Any]]],
    primary_policy_cfg: dict[str, Any],
    hedge_policy_cfg: dict[str, Any],
    benchmark_gate: dict[str, Any],
    target_eval_n: int,
    n_trials: int,
    seed: int,
    selection_score_weights: dict[str, float] | None = None,
    cav_dnn_monitor_ids: Sequence[int] | None = None,
    cav_dnn_max_rank: int | None = None,
) -> dict[str, Any]:
    """Select Primary (pool_mode, strategy, kappa) passing benchmark_gate and a diverse Hedge."""
    if bool(primary_policy_cfg.get("decoupled", False)) or bool(hedge_policy_cfg.get("decoupled", False)):
        raise ValueError("Session 9 requires decoupled=False (prob_derived) for both Primary and Hedge.")

    min_l1_gate = float(benchmark_gate["min_l1_mean_298"])
    max_ll_gate = float(benchmark_gate["max_cal_logloss"])
    min_l2_gate = float(benchmark_gate["min_l2_mean_298"])
    min_l1_auc_gate = float(benchmark_gate.get("min_l1_auc", 0.0))
    prim_kappas = [float(k) for k in primary_policy_cfg["kappa_grid"]]
    hedge_deltas = [float(d) for d in hedge_policy_cfg["kappa_delta_grid"]]
    test_ids = test_df["id"].to_numpy(dtype=np.int64)
    monitor_ids_list = [int(x) for x in cav_dnn_monitor_ids] if cav_dnn_monitor_ids else []
    use_sel_weights = selection_score_weights is not None
    if use_sel_weights:
        w_l1 = float(selection_score_weights.get("w_l1", 1.0))
        w_p10 = float(selection_score_weights.get("w_p10", 0.50))
        w_l2 = float(selection_score_weights.get("w_l2", 0.50))
        w_cal_ll = float(selection_score_weights.get("w_cal_ll", -0.30))
    else:
        w_l1 = w_p10 = w_l2 = w_cal_ll = 0.0

    def _compute_cav_dnn_max_rank(prios: np.ndarray) -> int | None:
        if not monitor_ids_list:
            return None
        ranks = (
            pd.Series(np.asarray(prios, dtype=np.float64))
            .rank(ascending=False, method="min")
            .to_numpy(dtype=np.int64)
        )
        id_to_rank = {int(tid): int(rk) for tid, rk in zip(test_ids, ranks)}
        found = [id_to_rank[mid] for mid in monitor_ids_list if mid in id_to_rank]
        return max(found) if found else 999999

    # 1. Evaluate all (pool_mode, strategy, kappa) Primary candidates
    prim_use_t2 = bool(primary_policy_cfg.get("use_theorem2_selection", False))
    hedge_use_t2 = bool(hedge_policy_cfg.get("use_theorem2_selection", False))
    prim_cands: list[dict[str, Any]] = []
    for pool_name, cv_out in pool_cv_outputs.items():
        for s_name in cv_out["strategies_order"]:
            st = cv_out["strategy_results"][s_name]
            t_star = float(st["temperature_nested_oof"])
            b_star = st.get("class_bias_nested_oof") if st.get("calibration_mode") == "vector_temp_bias" else None
            cal_ll = float(st["l1_metrics"]["logloss_cal"])
            pa = pool_prior_align[pool_name][s_name]
            for k_val in prim_kappas:
                post_t = OptimalPriorityPostProcessor(
                    target_eval_n=target_eval_n,
                    decoupled=False,
                    q_weight_kappa=k_val,
                    use_theorem2_selection=prim_use_t2,
                )
                post_t.temperature_ = 1.0
                post_t.temperature_probs_ = 1.0
                t_prios = post_t.transform(pa["test_probs_aligned"], force_zero_mask=fzm_test)
                ok, msg, fst = check_forensic_policy_bounds(
                    test_df, t_prios, primary_policy_cfg, mode="primary"
                )
                if not ok:
                    continue
                ev = _evaluate_strategy_probs(
                    ids_ge=ids_ge,
                    y_ge=y_ge,
                    fzm_ge=fzm_ge,
                    oof_probs_raw=cv_out["oof_raw"][s_name],
                    oof_probs_cal=cv_out["oof_cal"][s_name],
                    l2_probs_raw=cv_out["l2_raw"][s_name],
                    temperature_full=t_star,
                    class_bias_full=b_star,
                    use_theorem2_selection=prim_use_t2,
                    target_eval_n=target_eval_n,
                    n_trials=n_trials,
                    seed=seed,
                    q_weight_kappa=k_val,
                )
                l1_m = ev["l1_metrics"]
                l2_m = ev["l2_metrics"]
                cav_max_rk = _compute_cav_dnn_max_rank(t_prios) if cav_dnn_max_rank is not None else None
                passes_cav_dnn = (
                    True if (cav_dnn_max_rank is None or cav_max_rk is None) else (cav_max_rk <= int(cav_dnn_max_rank))
                )
                passes_gate = (
                    float(l1_m["mean_298"]) >= min_l1_gate
                    and cal_ll <= max_ll_gate
                    and float(l2_m["mean_298"]) >= min_l2_gate
                    and float(l1_m["binary_auc"]) >= min_l1_auc_gate
                    and passes_cav_dnn
                )
                sel_score = (
                    w_l1 * float(l1_m["mean_298"])
                    + w_p10 * float(l1_m["p10_298"])
                    + w_l2 * float(l2_m["mean_298"])
                    + w_cal_ll * cal_ll
                    if use_sel_weights
                    else float(l1_m["mean_298"])
                )
                prim_cands.append(
                    {
                        "pool_mode": pool_name,
                        "strategy": s_name,
                        "kappa": k_val,
                        "decoupled": False,
                        "use_theorem2_selection": prim_use_t2,
                        "passes_benchmark_gate": bool(passes_gate),
                        "meets_cal_ll": bool(cal_ll <= max_ll_gate),
                        "passes_cav_dnn": bool(passes_cav_dnn),
                        "cav_dnn_max_rank": cav_max_rk,
                        "sel_score": float(sel_score),
                        "l1_metrics": l1_m,
                        "l2_metrics": l2_m,
                        "forensic": fst,
                        "forensic_msg": msg,
                        "test_prios": t_prios,
                    }
                )

    if not prim_cands:
        raise RuntimeError("No (pool_mode, strategy, kappa) candidate passed Primary forensic bounds.")

    # 2. Pair each Primary candidate with a genuinely diverse Hedge candidate (cached by (pool, strat, k_hedge))
    hedge_prio_cache: dict[tuple[str, str, float], np.ndarray] = {}
    hedge_ev_cache: dict[tuple[str, str, float], dict[str, Any]] = {}
    paired_cands: list[tuple[dict[str, Any], dict[str, Any], float]] = []
    for p_cand in prim_cands:
        p_pool = p_cand["pool_mode"]
        p_strat = p_cand["strategy"]
        p_kappa = float(p_cand["kappa"])
        p_kept_pct = float(p_cand["forensic"]["test_kept_pct"])
        p_mu_oof = pool_cv_outputs[p_pool]["oof_cal"][p_strat] @ _GAINS

        valid_hedges: list[tuple[dict[str, Any], tuple[Any, ...]]] = []
        for h_pool, cv_h in pool_cv_outputs.items():
            for h_strat in cv_h["strategies_order"]:
                h_st = cv_h["strategy_results"][h_strat]
                t_star_h = float(h_st["temperature_nested_oof"])
                b_star_h = h_st.get("class_bias_nested_oof") if h_st.get("calibration_mode") == "vector_temp_bias" else None
                pa_h = pool_prior_align[h_pool][h_strat]
                h_mu_oof = cv_h["oof_cal"][h_strat] @ _GAINS
                rho_ph = float(spearmanr(p_mu_oof, h_mu_oof).statistic)
                if not np.isfinite(rho_ph):
                    rho_ph = 1.0
                for d_k in hedge_deltas:
                    k_hedge = p_kappa + d_k
                    cache_key = (h_pool, h_strat, round(k_hedge, 8))
                    if cache_key not in hedge_prio_cache:
                        post_h = OptimalPriorityPostProcessor(
                            target_eval_n=target_eval_n,
                            decoupled=False,
                            q_weight_kappa=k_hedge,
                            use_theorem2_selection=hedge_use_t2,
                        )
                        post_h.temperature_ = 1.0
                        post_h.temperature_probs_ = 1.0
                        hedge_prio_cache[cache_key] = post_h.transform(
                            pa_h["test_probs_aligned"], force_zero_mask=fzm_test
                        )
                    t_prios_h = hedge_prio_cache[cache_key]
                    ok_h, msg_h, fst_h = check_forensic_policy_bounds(
                        test_df,
                        t_prios_h,
                        hedge_policy_cfg,
                        mode="hedge",
                        primary_kept_pct=p_kept_pct,
                    )
                    if not ok_h:
                        continue
                    if cache_key not in hedge_ev_cache:
                        hedge_ev_cache[cache_key] = _evaluate_strategy_probs(
                            ids_ge=ids_ge,
                            y_ge=y_ge,
                            fzm_ge=fzm_ge,
                            oof_probs_raw=cv_h["oof_raw"][h_strat],
                            oof_probs_cal=cv_h["oof_cal"][h_strat],
                            l2_probs_raw=cv_h["l2_raw"][h_strat],
                            temperature_full=t_star_h,
                            class_bias_full=b_star_h,
                            use_theorem2_selection=hedge_use_t2,
                            target_eval_n=target_eval_n,
                            n_trials=n_trials,
                            seed=seed,
                            q_weight_kappa=k_hedge,
                        )
                    ev_h = hedge_ev_cache[cache_key]
                    is_diff_strat = h_strat != p_strat
                    is_diff_pool = h_pool != p_pool
                    h_base_obj = 0.5 * float(ev_h["l2_metrics"]["mean_298"]) + 0.5 * float(ev_h["l1_metrics"]["p10_298"])
                    h_cal_ll = float(ev_h["l1_metrics"]["logloss_cal"])
                    h_obj = (h_base_obj + w_cal_ll * h_cal_ll) if use_sel_weights else h_base_obj
                    h_entry = {
                        "pool_mode": h_pool,
                        "strategy": h_strat,
                        "kappa": k_hedge,
                        "kappa_delta": d_k,
                        "decoupled": False,
                        "use_theorem2_selection": hedge_use_t2,
                        "is_distinct_strategy": bool(is_diff_strat),
                        "is_distinct_pool": bool(is_diff_pool),
                        "spearman_corr_vs_primary_oof_mu": rho_ph,
                        "obj": h_obj,
                        "l1_metrics": ev_h["l1_metrics"],
                        "l2_metrics": ev_h["l2_metrics"],
                        "forensic": fst_h,
                        "forensic_msg": msg_h,
                        "test_prios": t_prios_h,
                    }
                    if bool(hedge_policy_cfg.get("prefer_distinct_pool_or_strategy", False)):
                        h_rank_score = (
                            1 if (is_diff_strat or is_diff_pool) else 0,
                            1 if (is_diff_strat and is_diff_pool) else 0,
                            -h_cal_ll + float(ev_h["l2_metrics"]["mean_298"]),
                            h_obj,
                            float(ev_h["l2_metrics"]["mean_298"]),
                        )
                    else:
                        # Prefer distinct strategy & distinct pool, then <0.995 corr if competitive, then h_obj
                        h_rank_score = (
                            1 if (is_diff_strat and is_diff_pool) else (1 if is_diff_strat else 0),
                            1 if is_diff_strat else 0,
                            1 if rho_ph < 0.995 and h_base_obj >= 0.6095 else 0,
                            h_obj,
                            float(ev_h["l2_metrics"]["mean_298"]),
                        )
                    valid_hedges.append((h_entry, h_rank_score))

        if valid_hedges:
            h_max_ll = hedge_policy_cfg.get("max_cal_logloss")
            h_min_l2 = hedge_policy_cfg.get("min_l2_mean_298")
            filtered_hedges = [
                item
                for item in valid_hedges
                if (h_max_ll is None or float(item[0]["l1_metrics"]["logloss_cal"]) <= float(h_max_ll))
                and (h_min_l2 is None or float(item[0]["l2_metrics"]["mean_298"]) >= float(h_min_l2))
            ]
            pool_hedges = filtered_hedges if filtered_hedges else valid_hedges
            best_h_entry, _ = max(pool_hedges, key=lambda item: item[1])
            paired_cands.append((p_cand, best_h_entry, float(best_h_entry["spearman_corr_vs_primary_oof_mu"])))

    if not paired_cands:
        raise RuntimeError("No (Primary, Hedge) pair across pool_modes passed all forensic bounds.")

    if use_sel_weights:
        best_primary, best_hedge, rho_oof_mu = max(
            paired_cands,
            key=lambda pair: (
                1 if pair[0]["passes_benchmark_gate"] else 0,
                1 if pair[0]["meets_cal_ll"] else 0,
                1 if pair[0]["passes_cav_dnn"] else 0,
                float(pair[0]["sel_score"]),
                float(pair[0]["l1_metrics"]["mean_298"]),
                pair[1]["obj"],
            ),
        )
    else:
        best_primary, best_hedge, rho_oof_mu = max(
            paired_cands,
            key=lambda pair: (
                1 if pair[0]["passes_benchmark_gate"] else 0,
                1 if pair[0]["meets_cal_ll"] else 0,
                float(pair[0]["l1_metrics"]["mean_298"]),
                float(pair[0]["l1_metrics"]["p10_298"]),
                float(pair[0]["l2_metrics"]["mean_298"]),
                pair[1]["obj"],
            ),
        )

    # Also compute Spearman correlation on test mu_gain between Primary and Hedge
    p_pa = pool_prior_align[best_primary["pool_mode"]][best_primary["strategy"]]
    h_pa = pool_prior_align[best_hedge["pool_mode"]][best_hedge["strategy"]]
    p_test_mu = p_pa["test_probs_aligned"] @ _GAINS
    h_test_mu = h_pa["test_probs_aligned"] @ _GAINS
    rho_test_mu = float(spearmanr(p_test_mu, h_test_mu).statistic)
    rho_test_prio = float(spearmanr(best_primary["test_prios"], best_hedge["test_prios"]).statistic)

    return {
        "primary": best_primary,
        "hedge": best_hedge,
        "primary_hedge_spearman_oof_mu": float(rho_oof_mu),
        "primary_hedge_spearman_test_mu": float(rho_test_mu) if np.isfinite(rho_test_mu) else 1.0,
        "primary_hedge_spearman_test_prio": float(rho_test_prio) if np.isfinite(rho_test_prio) else 1.0,
        "primary_candidates": [{k: v for k, v in c.items() if k != "test_prios"} for c in prim_cands],
    }


def compute_cav_dnn_rank_comparison(
    *,
    monitor_ids: Sequence[int],
    test_ids: np.ndarray,
    s9_primary_prios: np.ndarray,
    s9_hedge_prios: np.ndarray,
    s6_hedge_path: Path,
    s8_primary_path: Path,
    s8_hedge_path: Path,
    s9_primary_path: Path | None = None,
    s9_hedge_path: Path | None = None,
    s10_primary_path: Path | None = None,
    s10_hedge_path: Path | None = None,
    s11_primary_path: Path | None = None,
    s11_hedge_path: Path | None = None,
    primary_label: str = "S9_Primary",
    hedge_label: str = "S9_Hedge",
) -> dict[str, Any]:
    """Compute exact (priority, rank) for CAV DNN verification papers across archived & current submissions."""
    def _extract_from_arrays(ids_arr: np.ndarray, prios_arr: np.ndarray) -> dict[int, dict[str, Any]]:
        df = pd.DataFrame(
            {"id": np.asarray(ids_arr, dtype=np.int64), "priority": np.asarray(prios_arr, dtype=np.float64)}
        )
        df["rank"] = df["priority"].rank(ascending=False, method="min").astype(int)
        by_id = df.set_index("id")
        out: dict[int, dict[str, Any]] = {}
        for mid in monitor_ids:
            m_int = int(mid)
            if m_int in by_id.index:
                out[m_int] = {
                    "priority": float(by_id.loc[m_int, "priority"]),
                    "rank": int(by_id.loc[m_int, "rank"]),
                }
        return out

    sources: dict[str, dict[int, dict[str, Any]]] = {}
    archived_items: list[tuple[str, Path | None]] = [
        ("S6_Hedge", s6_hedge_path),
        ("S8_Primary_archived", s8_primary_path),
        ("S8_Hedge_archived", s8_hedge_path),
        ("S9_Primary_archived", s9_primary_path),
        ("S9_Hedge_archived", s9_hedge_path),
        ("S10_Primary_archived", s10_primary_path),
        ("S10_Hedge_archived", s10_hedge_path),
        ("S11_Primary_archived", s11_primary_path),
        ("S11_Hedge_archived", s11_hedge_path),
    ]
    for label, path in archived_items:
        if path is not None and path.exists():
            sub_df = pd.read_csv(path)
            sources[label] = _extract_from_arrays(sub_df["id"].to_numpy(), sub_df["priority"].to_numpy())

    sources[primary_label] = _extract_from_arrays(test_ids, s9_primary_prios)
    sources[hedge_label] = _extract_from_arrays(test_ids, s9_hedge_prios)

    by_id_rows: list[dict[str, Any]] = []
    for mid in monitor_ids:
        m_int = int(mid)
        row: dict[str, Any] = {"id": m_int}
        for s_name, mapping in sources.items():
            info = mapping.get(m_int)
            if info is not None:
                row[f"{s_name}_priority"] = info["priority"]
                row[f"{s_name}_rank"] = info["rank"]
        by_id_rows.append(row)

    return {
        "monitor_ids": [int(x) for x in monitor_ids],
        "by_submission": {s_name: {str(k): v for k, v in mp.items()} for s_name, mp in sources.items()},
        "table": by_id_rows,
    }


def _save_session9_artifacts(
    *,
    cfg: ProjectConfig,
    s9: dict[str, Any],
    artifacts_s9_dir: Path,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame | None,
    admitted_results: Sequence[ModelResult],
    admitted_records: list[dict[str, Any]],
    rejected_records: list[dict[str, Any]],
    pool_members_map: dict[str, list[ModelResult]],
    pool_cv_outputs: dict[str, dict[str, Any]],
    pool_prior_align: dict[str, dict[str, dict[str, Any]]],
    policy_sel: dict[str, Any],
    cav_dnn_comp: dict[str, Any],
    allow_below_benchmark: bool,
    out_dir_override: Path | None,
) -> dict[str, Any]:
    artifacts_s9_dir.mkdir(parents=True, exist_ok=True)
    opt_cfg = s9["optimization_s9"]
    id_threshold = int(s9["id_threshold"])
    target_eval_n = int(opt_cfg["target_eval_n"])
    n_trials = int(opt_cfg["n_sim_trials"])
    seed = int(s9["seed"])

    ge_mask = train_df["id"].to_numpy(dtype=np.int64) >= id_threshold
    ids_ge = train_df.loc[ge_mask, "id"].to_numpy(dtype=np.int64)
    y_ge = train_df.loc[ge_mask, "Label"].to_numpy(dtype=np.int64)
    fzm_ge = (
        (train_df["is_non_paper_header"].to_numpy()[ge_mask] == 1)
        if "is_non_paper_header" in train_df.columns
        else np.zeros(len(ids_ge), dtype=bool)
    )
    venues_ge = train_df.loc[ge_mask, "venue"].fillna("unknown").astype(str).to_numpy()
    sub_venues_ge = (
        doi_train_df.loc[ge_mask, "sub_venue"].fillna("unknown").astype(str).to_numpy()
        if doi_train_df is not None and "sub_venue" in doi_train_df.columns
        else None
    )
    test_ids = test_df["id"].to_numpy(dtype=np.int64)
    fzm_test = (
        (test_df["is_non_paper_header"].to_numpy() == 1)
        if "is_non_paper_header" in test_df.columns
        else np.zeros(len(test_ids), dtype=bool)
    )

    prim = policy_sel["primary"]
    hdg = policy_sel["hedge"]
    prim_pool = str(prim["pool_mode"])
    prim_strat = str(prim["strategy"])
    hdg_pool = str(hdg["pool_mode"])
    hdg_strat = str(hdg["strategy"])

    prim_cv = pool_cv_outputs[prim_pool]
    prim_info = prim_cv["strategy_results"][prim_strat]
    prim_pa = pool_prior_align[prim_pool][prim_strat]
    hdg_cv = pool_cv_outputs[hdg_pool]
    hdg_info = hdg_cv["strategy_results"][hdg_strat]
    hdg_pa = pool_prior_align[hdg_pool][hdg_strat]

    t_star_prim = float(prim_info["temperature_nested_oof"])
    b_star_prim = (
        prim_info.get("class_bias_nested_oof")
        if prim_info.get("calibration_mode") == "vector_temp_bias"
        else None
    )
    prim_use_t2 = bool(prim.get("use_theorem2_selection", opt_cfg.get("primary_policy", {}).get("use_theorem2_selection", False)))
    hdg_use_t2 = bool(hdg.get("use_theorem2_selection", opt_cfg.get("hedge_policy", {}).get("use_theorem2_selection", False)))
    nested_probs_raw = prim_cv["oof_raw"][prim_strat]
    nested_probs_cal = prim_cv["oof_cal"][prim_strat]
    test_probs_raw = prim_cv["test_raw"][prim_strat]
    test_probs_cal = _apply_temperature_and_bias(test_probs_raw, t_star_prim, b_star_prim)
    test_probs_aligned = prim_pa["test_probs_aligned"]

    test_prios_primary = prim["test_prios"]
    test_prios_hedge = hdg["test_prios"]

    post_oof_prim = OptimalPriorityPostProcessor(
        target_eval_n=target_eval_n,
        decoupled=False,
        q_weight_kappa=float(prim["kappa"]),
        use_theorem2_selection=prim_use_t2,
    )
    post_oof_prim.temperature_ = 1.0
    oof_prios_primary = post_oof_prim.transform(nested_probs_cal, force_zero_mask=fzm_ge)

    post_oof_hdg = OptimalPriorityPostProcessor(
        target_eval_n=target_eval_n,
        decoupled=False,
        q_weight_kappa=float(hdg["kappa"]),
        use_theorem2_selection=hdg_use_t2,
    )
    post_oof_hdg.temperature_ = 1.0
    oof_prios_hedge = post_oof_hdg.transform(hdg_cv["oof_cal"][hdg_strat], force_zero_mask=fzm_ge)

    p_oof_prim = np.clip(1.0 - nested_probs_cal[:, 0], 0.0, 1.0)
    mu_oof_prim = np.clip(nested_probs_cal @ _GAINS, 0.0, 1.0)
    p_oof_hdg = np.clip(1.0 - hdg_cv["oof_cal"][hdg_strat][:, 0], 0.0, 1.0)
    p_test_aligned = np.clip(1.0 - test_probs_aligned[:, 0], 0.0, 1.0)
    mu_test_aligned = np.clip(test_probs_aligned @ _GAINS, 0.0, 1.0)

    # Prior shift audit (OOF unshifted vs Test aligned)
    prior_shift_df, primary_decomp = _decompose_test_prior_shift(
        train_ge_df=train_df.loc[ge_mask],
        test_df=test_df,
        oof_p_worth=p_oof_prim,
        test_p_worth=p_test_aligned,
        oof_prios=oof_prios_primary,
        test_prios=test_prios_primary,
    )
    prior_shift_df.to_csv(artifacts_s9_dir / "prior_shift_audit.csv", index=False)

    # Calibration curve & cutoff tradeoff curve (strictly on nested OOF raw/cal, delta_oof == 0.0)
    cal_curve = compute_temperature_sensitivity_curve(
        ids=ids_ge,
        y_true=y_ge,
        oof_probs=nested_probs_raw,
        force_zero_mask=fzm_ge,
        temps=(0.3, 0.5, 0.75, 0.90, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0),
        n_trials=min(300, n_trials),
        seed=seed,
        target_eval_n=target_eval_n,
        decoupled=False,
    )
    cal_curve.to_csv(artifacts_s9_dir / "calibration_curve.csv", index=False)

    cutoff_curve = compute_cutoff_tradeoff_curve(
        ids=ids_ge,
        y_true=y_ge,
        probs_cal=nested_probs_cal,
        force_zero_mask=fzm_ge,
        target_eval_n=target_eval_n,
    )
    cutoff_curve.to_csv(artifacts_s9_dir / "cutoff_tradeoff.csv", index=False)

    # Correlation matrices across all admitted models
    corrs = compute_prediction_correlation_matrix(admitted_results)
    corrs["mu_pearson"].to_csv(artifacts_s9_dir / "correlation_matrix_mu.csv")
    corrs["mu_spearman"].to_csv(artifacts_s9_dir / "correlation_matrix_mu_spearman.csv")
    mean_corr_all, mean_corr_inter = compute_inter_family_correlation_stats(
        admitted_results, corrs["mu_pearson"]
    )

    # OOF Error Analysis
    doi_ge_df = doi_train_df.loc[ge_mask] if doi_train_df is not None else None
    err_df = build_oof_error_analysis(
        train_ge_df=train_df.loc[ge_mask],
        doi_ge_df=doi_ge_df,
        y_ge=y_ge,
        priorities_ge=oof_prios_primary,
        p_worth_ge=p_oof_prim,
        mu_gain_ge=mu_oof_prim,
    )
    err_df.to_csv(artifacts_s9_dir / "oof_error_analysis.csv", index=False)

    # Predictions NPZ
    np.savez_compressed(
        artifacts_s9_dir / "oof_and_test_predictions.npz",
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=fzm_ge,
        nested_oof_probs_raw=nested_probs_raw,
        nested_oof_probs_cal=nested_probs_cal,
        nested_oof_p_ovr=p_oof_prim,
        nested_oof_mu_ovr=mu_oof_prim,
        nested_oof_prios_primary=oof_prios_primary,
        nested_oof_prios_hedge=oof_prios_hedge,
        test_ids=test_ids,
        force_zero_test=fzm_test,
        test_probs_raw=test_probs_raw,
        test_probs_cal=test_probs_cal,
        test_probs_aligned=test_probs_aligned,
        test_p_ovr_cal=p_test_aligned,
        test_mu_ovr_cal=mu_test_aligned,
        test_prios_primary=test_prios_primary,
        test_prios_hedge=test_prios_hedge,
    )

    # Leaderboard CSV
    prim_pool_names = [r.name for r in pool_members_map[prim_pool]]
    w_prim_vec = prim_cv["strategy_weights"][prim_strat]
    w_cp_vec = prim_cv["w_caruana_prob_mean"]
    w_cl_vec = prim_cv["w_caruana_logit_mean"]
    prim_idx_map = {n: i for i, n in enumerate(prim_pool_names)}

    lb_rows: list[dict[str, Any]] = []
    for r in admitted_results:
        p_eval_m = np.clip(1.0 - _normalize_probs(r.oof_probs_l1)[:, 0], 0.0, 1.0)
        sv_aucs = _compute_canonical_subvenue_aucs(y_ge, p_eval_m, sub_venues_ge, venues_ge)
        p_idx = prim_idx_map.get(r.name)
        lb_rows.append(
            {
                "name": r.name,
                "family": r.family,
                "formulation": r.formulation,
                "admitted": True,
                "in_primary_pool": p_idx is not None,
                "winning_weight": float(w_prim_vec[p_idx]) if p_idx is not None else 0.0,
                "weight_caruana_prob": float(w_cp_vec[p_idx]) if p_idx is not None else 0.0,
                "weight_caruana_logit": float(w_cl_vec[p_idx]) if p_idx is not None else 0.0,
                "l1_mean_298": float(r.metrics_l1.get("mean_298", 0.0)),
                "l1_std_298": float(r.metrics_l1.get("std_298", 0.0)),
                "l1_p10_298": float(r.metrics_l1.get("p10_298", 0.0)),
                "l1_mean_Q": float(r.metrics_l1.get("mean_Q", 0.0)),
                "l1_mean_R": float(r.metrics_l1.get("mean_R", 0.0)),
                "l1_kept_pct": float(r.metrics_l1.get("mean_kept_pct", 0.0)),
                "l1_auc": float(sv_aucs["overall"]),
                "lics_main": float(sv_aucs["lics_main"]),
                "cav_main": float(sv_aucs["cav_main"]),
                "kr_main": float(sv_aucs["kr_main"]),
                "lpnmr_main": float(sv_aucs["lpnmr_main"]),
                "l1_rho": float(r.metrics_l1.get("spearman_rho", 0.0)),
                "l1_logloss_cal": float(r.metrics_l1.get("logloss_cal", 0.0)),
                "l2_mean_298": float(r.metrics_l2.get("mean_298", 0.0)),
                "l2_auc": float(r.metrics_l2.get("binary_auc", 0.0)),
                "l2_rho": float(r.metrics_l2.get("spearman_rho", 0.0)),
            }
        )

    sv_prim = _compute_canonical_subvenue_aucs(y_ge, p_oof_prim, sub_venues_ge, venues_ge)
    sv_hdg = _compute_canonical_subvenue_aucs(y_ge, p_oof_hdg, sub_venues_ge, venues_ge)
    for ens_name, ens_sel, ens_sv, ens_tag in (
        ("ENSEMBLE_S9_PRIMARY", prim, sv_prim, f"{prim_pool}|{prim_strat}|prob_derived"),
        ("ENSEMBLE_S9_HEDGE", hdg, sv_hdg, f"{hdg_pool}|{hdg_strat}|prob_derived"),
    ):
        l1_e = ens_sel["l1_metrics"]
        l2_e = ens_sel["l2_metrics"]
        lb_rows.append(
            {
                "name": ens_name,
                "family": "ensemble_s9",
                "formulation": ens_tag,
                "admitted": True,
                "in_primary_pool": True,
                "winning_weight": 1.0,
                "weight_caruana_prob": 1.0,
                "weight_caruana_logit": 1.0,
                "l1_mean_298": float(l1_e["mean_298"]),
                "l1_std_298": float(l1_e["std_298"]),
                "l1_p10_298": float(l1_e["p10_298"]),
                "l1_mean_Q": float(l1_e["mean_Q"]),
                "l1_mean_R": float(l1_e["mean_R"]),
                "l1_kept_pct": float(l1_e["mean_kept_pct"]),
                "l1_auc": float(ens_sv["overall"]),
                "lics_main": float(ens_sv["lics_main"]),
                "cav_main": float(ens_sv["cav_main"]),
                "kr_main": float(ens_sv["kr_main"]),
                "lpnmr_main": float(ens_sv["lpnmr_main"]),
                "l1_rho": float(l1_e["spearman_rho"]),
                "l1_logloss_cal": float(l1_e["logloss_cal"]),
                "l2_mean_298": float(l2_e["mean_298"]),
                "l2_auc": float(l2_e["binary_auc"]),
                "l2_rho": float(l2_e["spearman_rho"]),
            }
        )

    lb_df = pd.DataFrame(lb_rows).sort_values("l1_mean_298", ascending=False).reset_index(drop=True)
    lb_df.to_csv(artifacts_s9_dir / "leaderboard_session9.csv", index=False)

    gate_passed = bool(prim["passes_benchmark_gate"])
    should_finalize_subs = bool(gate_passed or allow_below_benchmark or out_dir_override is not None)

    expected_sub_ids = None
    if cfg.sample_sub_path.exists():
        sub_sample = pd.read_csv(cfg.sample_sub_path)
        if "id" in sub_sample.columns and len(sub_sample) == 596:
            expected_sub_ids = sub_sample["id"].to_numpy()

    primary_sub_target = (artifacts_s9_dir / "submission.csv") if out_dir_override is not None else s9["primary_sub_path"]
    hedge_sub_target = (artifacts_s9_dir / "submission_hedge.csv") if out_dir_override is not None else s9["hedge_sub_path"]

    if len(test_ids) == 596:
        write_submission_csv(
            test_ids, test_prios_primary, artifacts_s9_dir / "candidate_submission.csv", expected_ids=expected_sub_ids
        )
        write_submission_csv(
            test_ids, test_prios_hedge, artifacts_s9_dir / "candidate_submission_hedge.csv", expected_ids=expected_sub_ids
        )
        if should_finalize_subs:
            write_submission_csv(test_ids, test_prios_primary, primary_sub_target, expected_ids=expected_sub_ids)
            write_submission_csv(test_ids, test_prios_hedge, hedge_sub_target, expected_ids=expected_sub_ids)

    oracle_stats = (
        compute_oracle_ceiling(ids=ids_ge, y_true=y_ge, n_trials=n_trials, seed=seed)
        if len(ids_ge) >= 596
        else {}
    )

    pool_strategy_comparison: list[dict[str, Any]] = []
    by_pool_dict: dict[str, dict[str, Any]] = {}
    for p_name, cv_out in pool_cv_outputs.items():
        by_pool_dict[p_name] = {}
        for s_name in cv_out["strategies_order"]:
            st = cv_out["strategy_results"][s_name]
            pa = pool_prior_align[p_name][s_name]
            l1_m = st["l1_metrics"]
            l2_m = st["l2_metrics"]
            rec = {
                "pool_mode": p_name,
                "n_models": len(pool_members_map[p_name]),
                "strategy": s_name,
                "decoupled": False,
                "calibration_source": "nested_oof_raw",
                "delta_oof": 0.0,
                "composite_score": float(st["composite_score"]),
                "passes_benchmark_gate": bool(st["passes_benchmark_gate"]),
                "temperature_nested_oof": float(st["temperature_nested_oof"]),
                "meta_temperatures": st["meta_temperatures"],
                "l1_mean_298": float(l1_m["mean_298"]),
                "l1_p10_298": float(l1_m["p10_298"]),
                "l1_binary_auc": float(l1_m["binary_auc"]),
                "l1_auc": float(l1_m["binary_auc"]),
                "l1_rho": float(l1_m["spearman_rho"]),
                "l1_cal_logloss": float(l1_m["logloss_cal"]),
                "l1_logloss_cal": float(l1_m["logloss_cal"]),
                "l2_mean_298": float(l2_m["mean_298"]),
                "l2_p10_298": float(l2_m["p10_298"]),
                "l2_binary_auc": float(l2_m["binary_auc"]),
                "l2_auc": float(l2_m["binary_auc"]),
                "delta_test_align": float(pa["delta_test_align"]),
                "test_mean_prob": float(pa["test_mean_prob"]),
                "expected_test_worth_vy": float(pa["expected_test_worth_vy"]),
                "expected_test_worth_vy_pct": float(pa["expected_test_worth_vy_pct"]),
            }
            pool_strategy_comparison.append(rec)
            by_pool_dict[p_name][s_name] = rec

    gate_cfg = dict(opt_cfg["benchmark_gate"])
    opt_log = {
        "session": "session9",
        "strict_nested_calibration": True,
        "calibration_source": "nested_oof_raw",
        "decoupled": False,
        "override_decoupled": False,
        "delta_oof": 0.0,
        "delta_test_align": float(prim_pa["delta_test_align"]),
        "hedge_delta_test_align": float(hdg_pa["delta_test_align"]),
        "admitted_models": admitted_records,
        "rejected_models": rejected_records,
        "pool_modes_evaluated": {p: [r.name for r in ms] for p, ms in pool_members_map.items()},
        "pool_strategy_comparison": pool_strategy_comparison,
        "primary_selection": {
            "pool_mode": prim_pool,
            "strategy": prim_strat,
            "kappa": float(prim["kappa"]),
            "decoupled": False,
            "forensic": prim["forensic"],
            "passes_benchmark_gate": gate_passed,
        },
        "hedge_selection": {
            "pool_mode": hdg_pool,
            "strategy": hdg_strat,
            "kappa": float(hdg["kappa"]),
            "kappa_delta": float(hdg["kappa_delta"]),
            "decoupled": False,
            "spearman_corr_vs_primary_oof_mu": float(policy_sel["primary_hedge_spearman_oof_mu"]),
            "spearman_corr_vs_primary_test_mu": float(policy_sel["primary_hedge_spearman_test_mu"]),
            "forensic": hdg["forensic"],
        },
        "benchmark_gate": {
            **gate_cfg,
            "gate_passed": gate_passed,
        },
        "gate_passed": gate_passed,
        "finalized_submissions": bool(should_finalize_subs),
        "weights_caruana_prob_primary_pool": {
            r.name: float(w_cp_vec[i]) for i, r in enumerate(pool_members_map[prim_pool])
        },
        "weights_caruana_logit_primary_pool": {
            r.name: float(w_cl_vec[i]) for i, r in enumerate(pool_members_map[prim_pool])
        },
        "fold_chosen_c_primary_pool": prim_cv["fold_chosen_c"],
        "primary_candidates": policy_sel["primary_candidates"],
    }

    summary = {
        "session": "session9",
        "calibration_source": "nested_oof_raw",
        "strict_nested_calibration": True,
        "decoupled": False,
        "override_decoupled": False,
        "delta_oof": 0.0,
        "delta_test_align": float(prim_pa["delta_test_align"]),
        "hedge_delta_test_align": float(hdg_pa["delta_test_align"]),
        "test_mean_prob": float(prim_pa["test_mean_prob"]),
        "expected_test_worth_vy": float(prim_pa["expected_test_worth_vy"]),
        "expected_test_worth_vy_pct": float(prim_pa["expected_test_worth_vy_pct"]),
        "winning_pool_mode": prim_pool,
        "winning_strategy": prim_strat,
        "hedge_pool_mode": hdg_pool,
        "hedge_strategy": hdg_strat,
        "primary_hedge_spearman_oof_mu": float(policy_sel["primary_hedge_spearman_oof_mu"]),
        "primary_hedge_spearman_test_mu": float(policy_sel["primary_hedge_spearman_test_mu"]),
        "primary_hedge_spearman_test_prio": float(policy_sel["primary_hedge_spearman_test_prio"]),
        "winning_channel_mode": "prob_derived",
        "hedge_channel_mode": "prob_derived",
        "use_overrides": False,
        "hedge_use_overrides": False,
        "q_weight_kappa": float(prim["kappa"]),
        "hedge_q_weight_kappa": float(hdg["kappa"]),
        "temperature": t_star_prim,
        "hedge_temperature": float(hdg_info["temperature_nested_oof"]),
        "meta_temperatures": prim_info["meta_temperatures"],
        "admitted_models": admitted_records,
        "rejected_models": rejected_records,
        "pool_modes_evaluated": {p: [r.name for r in ms] for p, ms in pool_members_map.items()},
        "winning_pool_models": prim_pool_names,
        "hedge_pool_models": [r.name for r in pool_members_map[hdg_pool]],
        "weights_caruana_prob": opt_log["weights_caruana_prob_primary_pool"],
        "weights_caruana_logit": opt_log["weights_caruana_logit_primary_pool"],
        "pool_strategy_comparison": pool_strategy_comparison,
        "strategy_comparison_by_pool": by_pool_dict,
        "strategy_comparison": by_pool_dict[prim_pool],
        "benchmark_gate": {
            **gate_cfg,
            "gate_passed": gate_passed,
            "primary_l1_mean_298": float(prim["l1_metrics"]["mean_298"]),
            "primary_l1_cal_logloss": float(prim["l1_metrics"]["logloss_cal"]),
            "primary_l2_mean_298": float(prim["l2_metrics"]["mean_298"]),
        },
        "gate_passed": gate_passed,
        "finalized_submissions": bool(should_finalize_subs),
        "nested_primary": {**prim["l1_metrics"], **{f"subvenue_{k}": v for k, v in sv_prim.items()}},
        "nested_hedge": {**hdg["l1_metrics"], **{f"subvenue_{k}": v for k, v in sv_hdg.items()}},
        "layer2_ensemble": prim["l2_metrics"],
        "layer2_hedge": hdg["l2_metrics"],
        "canonical_subvenue_aucs": {"primary": sv_prim, "hedge": sv_hdg},
        "forensic_primary": prim["forensic"],
        "forensic_hedge": hdg["forensic"],
        "prior_alignment": {
            "delta_oof": 0.0,
            "delta_test_align": float(prim_pa["delta_test_align"]),
            "expected_test_worth_vy": float(prim_pa["expected_test_worth_vy"]),
            "expected_test_worth_vy_pct": float(prim_pa["expected_test_worth_vy_pct"]),
            "unshifted_test_worth_pct": float(prim_pa["unshifted_test_worth_pct"]),
            "aligned_test_worth_pct": float(prim_pa["aligned_test_worth_pct"]),
            "test_mean_prob": float(prim_pa["test_mean_prob"]),
            "residual_pp": float(prim_pa["residual_pp"]),
            "within_tolerance": bool(prim_pa["within_tolerance"]),
            "hedge_delta_test_align": float(hdg_pa["delta_test_align"]),
            "hedge_test_mean_prob": float(hdg_pa["test_mean_prob"]),
        },
        "prior_shift_decomposition": primary_decomp,
        "prior_shift_audit": prior_shift_df.to_dict(orient="records"),
        "cav_dnn_rank_comparison": cav_dnn_comp,
        "correlation_stats": {
            "n_admitted_models": len(admitted_results),
            "mean_overall_offdiag_mu": float(mean_corr_all),
            "mean_inter_family_offdiag_mu": float(mean_corr_inter),
        },
        "oracle": oracle_stats,
        "models": lb_rows,
        "submission_stats": {
            "finalized_to_submissions_dir": bool(should_finalize_subs),
            "primary_path": str(primary_sub_target if should_finalize_subs else (artifacts_s9_dir / "candidate_submission.csv")),
            "hedge_path": str(hedge_sub_target if should_finalize_subs else (artifacts_s9_dir / "candidate_submission_hedge.csv")),
            "primary_kept_count": int(np.sum(test_prios_primary > 0.0)),
            "primary_kept_pct": 100.0 * float(np.mean(test_prios_primary > 0.0)),
            "hedge_kept_count": int(np.sum(test_prios_hedge > 0.0)),
            "hedge_kept_pct": 100.0 * float(np.mean(test_prios_hedge > 0.0)),
            "delta_below_primary_pp": float(
                100.0 * np.mean(test_prios_primary > 0.0) - 100.0 * np.mean(test_prios_hedge > 0.0)
            ),
            "non_paper_headers_zero": int(np.sum(test_prios_primary[fzm_test] == 0.0)),
            "non_paper_headers_total": int(np.sum(fzm_test)),
        },
    }

    (artifacts_s9_dir / "optimization_log.json").write_text(
        json.dumps(opt_log, indent=2, default=str), encoding="utf-8"
    )
    (artifacts_s9_dir / "ensemble_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    return summary


def run_session9_caruana_pipeline(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    config_path: str | Path = "configs/session9.yaml",
    *,
    eval_only: bool = False,
    out_dir: str | Path | None = None,
    allow_below_benchmark: bool = False,
) -> dict[str, Any]:
    """Execute Session 9 Quality Floor, Multi-Pool Caruana & Logit Stacker Nested Meta-CV, Prior Alignment, and Finalization."""
    t_start = time.perf_counter()
    active_cfg = cfg if cfg is not None else load_config(config_path)
    s9 = load_session9_settings(active_cfg, config_path=config_path)
    seed = int(s9["seed"])
    set_global_determinism(seed)
    _ = profile if profile is not None else detect_hardware_profile(force_cpu=True)

    opt_cfg = s9["optimization_s9"]
    if not bool(opt_cfg.get("strict_nested_calibration", True)):
        raise ValueError("Session 9 requires strict_nested_calibration=True.")

    artifacts_s9_dir = Path(out_dir) if out_dir is not None else Path(s9["artifacts_s9_dir"])
    out_dir_override = Path(out_dir) if out_dir is not None else None
    if eval_only and out_dir is None:
        log_p = artifacts_s9_dir / "optimization_log.json"
        if not log_p.exists():
            raise FileNotFoundError(f"eval_only=True requires existing {log_p}")

    id_threshold = int(s9["id_threshold"])
    s1_dir = Path(s9["artifacts_dir"])
    p_tr = s1_dir / "train_clean.parquet"
    p_te = s1_dir / "test_clean.parquet"
    if p_tr.exists() and p_te.exists():
        train_df = pd.read_parquet(p_tr)
        test_df = pd.read_parquet(p_te)
    else:
        raw_tr, raw_te, _ = load_raw_datasets(active_cfg)
        train_df = clean_dataframe(raw_tr, is_train=True, id_threshold=id_threshold)
        test_df = clean_dataframe(raw_te, is_train=False, id_threshold=id_threshold)

    doi_p = s1_dir / "doi_forensics_train.parquet"
    doi_train_df = pd.read_parquet(doi_p) if doi_p.exists() else None

    ge_mask = train_df["id"].to_numpy(dtype=np.int64) >= id_threshold
    train_ge_df = train_df.loc[ge_mask].reset_index(drop=True)
    ids_ge = train_ge_df["id"].to_numpy(dtype=np.int64)
    y_ge = train_ge_df["Label"].to_numpy(dtype=np.int64)
    fzm_ge = (
        (train_ge_df["is_non_paper_header"].to_numpy() == 1)
        if "is_non_paper_header" in train_ge_df.columns
        else np.zeros(len(ids_ge), dtype=bool)
    )
    test_ids = test_df["id"].to_numpy(dtype=np.int64)
    fzm_test = (
        (test_df["is_non_paper_header"].to_numpy() == 1)
        if "is_non_paper_header" in test_df.columns
        else np.zeros(len(test_ids), dtype=bool)
    )

    s9_enc_names = list((s9["finetuned_encoders_s9"].get("models", {}) or {}).keys())
    admitted_results, admitted_records, rejected_records = filter_models_by_quality_floor(
        candidate_models=[str(m) for m in opt_cfg["candidate_models"]],
        search_dirs=s9["model_search_dirs"],
        quality_floor=dict(opt_cfg["quality_floor"]),
        s9_encoder_names=s9_enc_names,
    )
    admitted_map = {r.name: r for r in admitted_results}

    raw_pool_modes = opt_cfg.get("pool_modes") or {"full_quality_filtered": None}
    pool_members_map: dict[str, list[ModelResult]] = {}
    for p_name, m_names in raw_pool_modes.items():
        if m_names is None:
            pool_members_map[str(p_name)] = list(admitted_results)
        else:
            members = [admitted_map[str(m)] for m in m_names if str(m) in admitted_map]
            if not members:
                raise RuntimeError(f"Pool mode '{p_name}' has 0 quality-floor-admitted models.")
            pool_members_map[str(p_name)] = members

    target_eval_n = int(opt_cfg["target_eval_n"])
    n_trials = int(opt_cfg["n_sim_trials"])
    align_cfg = dict(opt_cfg["test_prior_alignment"])
    if float(align_cfg.get("delta_oof", 0.0)) != 0.0:
        raise ValueError("Session 9 requires test_prior_alignment.delta_oof == 0.0.")

    pool_cv_outputs: dict[str, dict[str, Any]] = {}
    pool_prior_align: dict[str, dict[str, dict[str, Any]]] = {}

    with resource_monitor("session9_caruana_nested_cv", _LOGGER):
        for p_name, members in pool_members_map.items():
            cv_out = evaluate_caruana_strategies_nested_cv(
                train_ge_df=train_ge_df,
                admitted_results=members,
                opt_cfg=opt_cfg,
                seed=seed,
                n_trials=n_trials,
                target_eval_n=target_eval_n,
            )
            pool_cv_outputs[p_name] = cv_out
            pool_prior_align[p_name] = {}
            for s_name in cv_out["strategies_order"]:
                t_star = float(cv_out["strategy_results"][s_name]["temperature_nested_oof"])
                te_cal = _apply_temperature(cv_out["test_raw"][s_name], t_star)
                pool_prior_align[p_name][s_name] = solve_test_only_prior_shift_delta(
                    train_ge_df=train_ge_df,
                    test_df=test_df,
                    oof_probs_cal=cv_out["oof_cal"][s_name],
                    test_probs_cal=te_cal,
                    bisection_lo=float(align_cfg["bisection_lo"]),
                    bisection_hi=float(align_cfg["bisection_hi"]),
                    bisection_iters=int(align_cfg["bisection_iters"]),
                    tolerance_pp=float(align_cfg["tolerance_pp"]),
                )

    policy_sel = select_primary_and_hedge_across_pools(
        ids_ge=ids_ge,
        y_ge=y_ge,
        fzm_ge=fzm_ge,
        test_df=test_df,
        fzm_test=fzm_test,
        pool_cv_outputs=pool_cv_outputs,
        pool_prior_align=pool_prior_align,
        primary_policy_cfg=dict(opt_cfg["primary_policy"]),
        hedge_policy_cfg=dict(opt_cfg["hedge_policy"]),
        benchmark_gate=dict(opt_cfg["benchmark_gate"]),
        target_eval_n=target_eval_n,
        n_trials=n_trials,
        seed=seed,
    )

    cav_dnn_comp = compute_cav_dnn_rank_comparison(
        monitor_ids=[int(x) for x in opt_cfg["cav_dnn_monitor_ids"]],
        test_ids=test_ids,
        s9_primary_prios=policy_sel["primary"]["test_prios"],
        s9_hedge_prios=policy_sel["hedge"]["test_prios"],
        s6_hedge_path=s9["s6_hedge_archive_path"],
        s8_primary_path=s9["s8_primary_archive_path"],
        s8_hedge_path=s9["s8_hedge_archive_path"],
    )

    summary = _save_session9_artifacts(
        cfg=active_cfg,
        s9=s9,
        artifacts_s9_dir=artifacts_s9_dir,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        admitted_results=admitted_results,
        admitted_records=admitted_records,
        rejected_records=rejected_records,
        pool_members_map=pool_members_map,
        pool_cv_outputs=pool_cv_outputs,
        pool_prior_align=pool_prior_align,
        policy_sel=policy_sel,
        cav_dnn_comp=cav_dnn_comp,
        allow_below_benchmark=allow_below_benchmark,
        out_dir_override=out_dir_override,
    )
    summary["wall_seconds"] = round(time.perf_counter() - t_start, 2)
    return summary


def evaluate_only(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    config_path: str | Path = "configs/session9.yaml",
    out_dir: str | Path | None = None,
    allow_below_benchmark: bool = False,
) -> dict[str, Any]:
    """Deterministic re-evaluation entry point for Session 9 (`main.py --mode evaluate`)."""
    return run_session9_caruana_pipeline(
        cfg=cfg,
        profile=profile,
        config_path=config_path,
        eval_only=True,
        out_dir=out_dir,
        allow_below_benchmark=allow_below_benchmark,
    )


def _print_summary(summary: dict[str, Any]) -> None:
    print(
        f"\n=== Session 9 Quality Floor: admitted={len(summary['admitted_models'])}, "
        f"rejected={len(summary['rejected_models'])} ==="
    )
    for rej in summary["rejected_models"]:
        print(f"  REJECTED: {rej['name']} ({rej['reason']})")

    print("\n=== Session 9 Multi-Pool Strategy Comparison (Nested 5-Fold Meta-CV, decoupled=False, delta_oof=0.0) ===")
    for rec in summary["pool_strategy_comparison"]:
        gate_str = "PASS" if rec["passes_benchmark_gate"] else "FAIL"
        print(
            f"  {rec['pool_mode']:22s} | {rec['strategy']:28s} | "
            f"L1={rec['l1_mean_298']:.5f} P10={rec['l1_p10_298']:.5f} "
            f"AUC={rec['l1_binary_auc']:.5f} CalLL={rec['l1_cal_logloss']:.5f} "
            f"L2={rec['l2_mean_298']:.5f} | d_te={rec['delta_test_align']:+.4f} | Gate={gate_str}"
        )

    bg = summary["benchmark_gate"]
    print(
        f"\nPrimary: ({summary['winning_pool_mode']}, {summary['winning_strategy']}, kappa={summary['q_weight_kappa']:.2f}) | "
        f"Gate Passed: {summary['gate_passed']} (Targets: L1>={bg['min_l1_mean_298']:.4f}, "
        f"CalLL<={bg['max_cal_logloss']:.4f}, L2>={bg['min_l2_mean_298']:.4f})"
    )
    print(
        f"Hedge:   ({summary['hedge_pool_mode']}, {summary['hedge_strategy']}, kappa={summary['hedge_q_weight_kappa']:.2f}) | "
        f"Spearman(OOF mu)={summary['primary_hedge_spearman_oof_mu']:.5f}"
    )
    pa = summary["prior_alignment"]
    print(
        f"Prior Alignment: delta_oof={pa['delta_oof']:.1f}, delta_test_align={pa['delta_test_align']:.5f} | "
        f"test_mean_prob={pa['test_mean_prob']:.5f} vs expected_vy={pa['expected_test_worth_vy']:.5f} "
        f"(residual={pa['residual_pp']:+.4f}pp)"
    )
    np_p = summary["nested_primary"]
    np_h = summary["nested_hedge"]
    l2_p = summary["layer2_ensemble"]
    l2_h = summary["layer2_hedge"]
    ss = summary["submission_stats"]
    print(
        f"Primary Metrics: L1={np_p['mean_298']:.5f} P10={np_p['p10_298']:.5f} "
        f"AUC={np_p['binary_auc']:.5f} CalLL={np_p['logloss_cal']:.5f} L2={l2_p['mean_298']:.5f} | "
        f"TestKept={ss['primary_kept_pct']:.2f}% ({ss['primary_kept_count']}/596)"
    )
    print(
        f"Hedge Metrics:   L1={np_h['mean_298']:.5f} P10={np_h['p10_298']:.5f} "
        f"AUC={np_h['binary_auc']:.5f} CalLL={np_h['logloss_cal']:.5f} L2={l2_h['mean_298']:.5f} | "
        f"TestKept={ss['hedge_kept_pct']:.2f}% ({ss['hedge_kept_count']}/596)"
    )
    print(f"Finalized submissions/: {summary['finalized_submissions']}")


def _save_multi_pool_session_artifacts(
    *,
    cfg: ProjectConfig,
    settings: dict[str, Any],
    artifacts_dir: Path,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame | None,
    admitted_results: Sequence[ModelResult],
    admitted_records: list[dict[str, Any]],
    rejected_records: list[dict[str, Any]],
    pool_members_map: dict[str, list[ModelResult]],
    pool_cv_outputs: dict[str, dict[str, Any]],
    pool_prior_align: dict[str, dict[str, dict[str, Any]]],
    policy_sel: dict[str, Any],
    cav_dnn_comp: dict[str, Any],
    allow_below_benchmark: bool,
    out_dir_override: Path | None,
    session_tag: str = "session10",
    opt_key: str = "optimization_s10",
    leaderboard_filename: str = "leaderboard_session10.csv",
    ensemble_prefix: str = "ENSEMBLE_S10",
    ensemble_family: str = "ensemble_s10",
    finalize_submissions_override: bool | None = None,
    extra_summary_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    opt_cfg = settings[opt_key]
    id_threshold = int(settings["id_threshold"])
    target_eval_n = int(opt_cfg["target_eval_n"])
    n_trials = int(opt_cfg["n_sim_trials"])
    seed = int(settings["seed"])

    ge_mask = train_df["id"].to_numpy(dtype=np.int64) >= id_threshold
    ids_ge = train_df.loc[ge_mask, "id"].to_numpy(dtype=np.int64)
    y_ge = train_df.loc[ge_mask, "Label"].to_numpy(dtype=np.int64)
    fzm_ge = (
        (train_df["is_non_paper_header"].to_numpy()[ge_mask] == 1)
        if "is_non_paper_header" in train_df.columns
        else np.zeros(len(ids_ge), dtype=bool)
    )
    venues_ge = train_df.loc[ge_mask, "venue"].fillna("unknown").astype(str).to_numpy()
    sub_venues_ge = (
        doi_train_df.loc[ge_mask, "sub_venue"].fillna("unknown").astype(str).to_numpy()
        if doi_train_df is not None and "sub_venue" in doi_train_df.columns
        else None
    )
    test_ids = test_df["id"].to_numpy(dtype=np.int64)
    fzm_test = (
        (test_df["is_non_paper_header"].to_numpy() == 1)
        if "is_non_paper_header" in test_df.columns
        else np.zeros(len(test_ids), dtype=bool)
    )

    prim = policy_sel["primary"]
    hdg = policy_sel["hedge"]
    prim_pool = str(prim["pool_mode"])
    prim_strat = str(prim["strategy"])
    hdg_pool = str(hdg["pool_mode"])
    hdg_strat = str(hdg["strategy"])

    prim_cv = pool_cv_outputs[prim_pool]
    prim_info = prim_cv["strategy_results"][prim_strat]
    prim_pa = pool_prior_align[prim_pool][prim_strat]
    hdg_cv = pool_cv_outputs[hdg_pool]
    hdg_info = hdg_cv["strategy_results"][hdg_strat]
    hdg_pa = pool_prior_align[hdg_pool][hdg_strat]

    t_star_prim = float(prim_info["temperature_nested_oof"])
    b_star_prim = (
        prim_info.get("class_bias_nested_oof")
        if prim_info.get("calibration_mode") == "vector_temp_bias"
        else None
    )
    prim_use_t2 = bool(prim.get("use_theorem2_selection", opt_cfg.get("primary_policy", {}).get("use_theorem2_selection", False)))
    hdg_use_t2 = bool(hdg.get("use_theorem2_selection", opt_cfg.get("hedge_policy", {}).get("use_theorem2_selection", False)))
    nested_probs_raw = prim_cv["oof_raw"][prim_strat]
    nested_probs_cal = prim_cv["oof_cal"][prim_strat]
    test_probs_raw = prim_cv["test_raw"][prim_strat]
    test_probs_cal = _apply_temperature_and_bias(test_probs_raw, t_star_prim, b_star_prim)
    test_probs_aligned = prim_pa["test_probs_aligned"]

    test_prios_primary = prim["test_prios"]
    test_prios_hedge = hdg["test_prios"]

    post_oof_prim = OptimalPriorityPostProcessor(
        target_eval_n=target_eval_n,
        decoupled=False,
        q_weight_kappa=float(prim["kappa"]),
        use_theorem2_selection=prim_use_t2,
    )
    post_oof_prim.temperature_ = 1.0
    oof_prios_primary = post_oof_prim.transform(nested_probs_cal, force_zero_mask=fzm_ge)

    post_oof_hdg = OptimalPriorityPostProcessor(
        target_eval_n=target_eval_n,
        decoupled=False,
        q_weight_kappa=float(hdg["kappa"]),
        use_theorem2_selection=hdg_use_t2,
    )
    post_oof_hdg.temperature_ = 1.0
    oof_prios_hedge = post_oof_hdg.transform(hdg_cv["oof_cal"][hdg_strat], force_zero_mask=fzm_ge)

    p_oof_prim = np.clip(1.0 - nested_probs_cal[:, 0], 0.0, 1.0)
    mu_oof_prim = np.clip(nested_probs_cal @ _GAINS, 0.0, 1.0)
    p_oof_hdg = np.clip(1.0 - hdg_cv["oof_cal"][hdg_strat][:, 0], 0.0, 1.0)
    p_test_aligned = np.clip(1.0 - test_probs_aligned[:, 0], 0.0, 1.0)
    mu_test_aligned = np.clip(test_probs_aligned @ _GAINS, 0.0, 1.0)

    prior_shift_df, primary_decomp = _decompose_test_prior_shift(
        train_ge_df=train_df.loc[ge_mask],
        test_df=test_df,
        oof_p_worth=p_oof_prim,
        test_p_worth=p_test_aligned,
        oof_prios=oof_prios_primary,
        test_prios=test_prios_primary,
    )
    prior_shift_df.to_csv(artifacts_dir / "prior_shift_audit.csv", index=False)

    ablation_payload = {
        "primary": {
            "pool_mode": prim_pool,
            "strategy": prim_strat,
            "selected_alpha": float(prim_pa["selected_alpha"]),
            "delta_oof": 0.0,
            "delta_global": float(prim_pa["delta_global"]),
            "delta_by_venue": prim_pa["delta_by_venue"],
            "selected_delta_by_venue": prim_pa["selected_delta_by_venue"],
            "expected_test_worth_vy_pct": float(prim_pa["expected_test_worth_vy_pct"]),
            "unshifted_test_worth_pct": float(prim_pa["unshifted_test_worth_pct"]),
            "aligned_test_worth_pct": float(prim_pa["aligned_test_worth_pct"]),
            "residual_pp": float(prim_pa["residual_pp"]),
            "test_max_venue_drift_pp": float(prim_pa["test_max_venue_drift_pp"]),
            "test_mean_abs_venue_drift_pp": float(prim_pa["test_mean_abs_venue_drift_pp"]),
            "test_per_venue_comparison": prim_pa["test_per_venue_comparison"],
            "unshifted_oof_shift_baseline": prim_pa["unshifted_oof_shift_baseline"],
            "alpha_ablation": prim_pa["alpha_ablation"],
        },
        "hedge": {
            "pool_mode": hdg_pool,
            "strategy": hdg_strat,
            "selected_alpha": float(hdg_pa["selected_alpha"]),
            "delta_oof": 0.0,
            "delta_global": float(hdg_pa["delta_global"]),
            "selected_delta_by_venue": hdg_pa["selected_delta_by_venue"],
            "test_max_venue_drift_pp": float(hdg_pa["test_max_venue_drift_pp"]),
            "test_mean_abs_venue_drift_pp": float(hdg_pa["test_mean_abs_venue_drift_pp"]),
            "alpha_ablation": hdg_pa["alpha_ablation"],
        },
    }
    (artifacts_dir / "per_venue_alpha_ablation.json").write_text(
        json.dumps(ablation_payload, indent=2, default=str), encoding="utf-8"
    )

    cal_curve = compute_temperature_sensitivity_curve(
        ids=ids_ge,
        y_true=y_ge,
        oof_probs=nested_probs_raw,
        force_zero_mask=fzm_ge,
        temps=(0.3, 0.5, 0.75, 0.90, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0),
        n_trials=min(300, n_trials),
        seed=seed,
        target_eval_n=target_eval_n,
        decoupled=False,
    )
    cal_curve.to_csv(artifacts_dir / "calibration_curve.csv", index=False)

    cutoff_curve = compute_cutoff_tradeoff_curve(
        ids=ids_ge,
        y_true=y_ge,
        probs_cal=nested_probs_cal,
        force_zero_mask=fzm_ge,
        target_eval_n=target_eval_n,
    )
    cutoff_curve.to_csv(artifacts_dir / "cutoff_tradeoff.csv", index=False)

    corrs = compute_prediction_correlation_matrix(admitted_results)
    corrs["mu_pearson"].to_csv(artifacts_dir / "correlation_matrix_mu.csv")
    corrs["mu_spearman"].to_csv(artifacts_dir / "correlation_matrix_mu_spearman.csv")
    mean_corr_all, mean_corr_inter = compute_inter_family_correlation_stats(
        admitted_results, corrs["mu_pearson"]
    )

    doi_ge_df = doi_train_df.loc[ge_mask] if doi_train_df is not None else None
    err_df = build_oof_error_analysis(
        train_ge_df=train_df.loc[ge_mask],
        doi_ge_df=doi_ge_df,
        y_ge=y_ge,
        priorities_ge=oof_prios_primary,
        p_worth_ge=p_oof_prim,
        mu_gain_ge=mu_oof_prim,
    )
    err_df.to_csv(artifacts_dir / "oof_error_analysis.csv", index=False)

    np.savez_compressed(
        artifacts_dir / "oof_and_test_predictions.npz",
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=fzm_ge,
        nested_oof_probs_raw=nested_probs_raw,
        nested_oof_probs_cal=nested_probs_cal,
        nested_oof_p_ovr=p_oof_prim,
        nested_oof_mu_ovr=mu_oof_prim,
        nested_oof_prios_primary=oof_prios_primary,
        nested_oof_prios_hedge=oof_prios_hedge,
        test_ids=test_ids,
        force_zero_test=fzm_test,
        test_probs_raw=test_probs_raw,
        test_probs_cal=test_probs_cal,
        test_probs_aligned=test_probs_aligned,
        test_p_ovr_cal=p_test_aligned,
        test_mu_ovr_cal=mu_test_aligned,
        test_prios_primary=test_prios_primary,
        test_prios_hedge=test_prios_hedge,
    )

    prim_pool_names = [r.name for r in pool_members_map[prim_pool]]
    w_prim_vec = prim_cv["strategy_weights"][prim_strat]
    w_cp_vec = prim_cv["w_caruana_prob_mean"]
    w_cl_vec = prim_cv["w_caruana_logit_mean"]
    prim_idx_map = {n: i for i, n in enumerate(prim_pool_names)}

    lb_rows: list[dict[str, Any]] = []
    for r in admitted_results:
        p_eval_m = np.clip(1.0 - _normalize_probs(r.oof_probs_l1)[:, 0], 0.0, 1.0)
        sv_aucs = _compute_canonical_subvenue_aucs(y_ge, p_eval_m, sub_venues_ge, venues_ge)
        p_idx = prim_idx_map.get(r.name)
        lb_rows.append(
            {
                "name": r.name,
                "family": r.family,
                "formulation": r.formulation,
                "admitted": True,
                "in_primary_pool": p_idx is not None,
                "winning_weight": float(w_prim_vec[p_idx]) if p_idx is not None else 0.0,
                "weight_caruana_prob": float(w_cp_vec[p_idx]) if p_idx is not None else 0.0,
                "weight_caruana_logit": float(w_cl_vec[p_idx]) if p_idx is not None else 0.0,
                "l1_mean_298": float(r.metrics_l1.get("mean_298", 0.0)),
                "l1_std_298": float(r.metrics_l1.get("std_298", 0.0)),
                "l1_p10_298": float(r.metrics_l1.get("p10_298", 0.0)),
                "l1_mean_Q": float(r.metrics_l1.get("mean_Q", 0.0)),
                "l1_mean_R": float(r.metrics_l1.get("mean_R", 0.0)),
                "l1_kept_pct": float(r.metrics_l1.get("mean_kept_pct", 0.0)),
                "l1_auc": float(sv_aucs["overall"]),
                "lics_main": float(sv_aucs["lics_main"]),
                "cav_main": float(sv_aucs["cav_main"]),
                "kr_main": float(sv_aucs["kr_main"]),
                "lpnmr_main": float(sv_aucs["lpnmr_main"]),
                "l1_rho": float(r.metrics_l1.get("spearman_rho", 0.0)),
                "l1_logloss_cal": float(r.metrics_l1.get("logloss_cal", 0.0)),
                "l2_mean_298": float(r.metrics_l2.get("mean_298", 0.0)),
                "l2_auc": float(r.metrics_l2.get("binary_auc", 0.0)),
                "l2_rho": float(r.metrics_l2.get("spearman_rho", 0.0)),
            }
        )

    sv_prim = _compute_canonical_subvenue_aucs(y_ge, p_oof_prim, sub_venues_ge, venues_ge)
    sv_hdg = _compute_canonical_subvenue_aucs(y_ge, p_oof_hdg, sub_venues_ge, venues_ge)
    for ens_name, ens_sel, ens_sv, ens_tag in (
        (f"{ensemble_prefix}_PRIMARY", prim, sv_prim, f"{prim_pool}|{prim_strat}|prob_derived"),
        (f"{ensemble_prefix}_HEDGE", hdg, sv_hdg, f"{hdg_pool}|{hdg_strat}|prob_derived"),
    ):
        l1_e = ens_sel["l1_metrics"]
        l2_e = ens_sel["l2_metrics"]
        lb_rows.append(
            {
                "name": ens_name,
                "family": ensemble_family,
                "formulation": ens_tag,
                "admitted": True,
                "in_primary_pool": True,
                "winning_weight": 1.0,
                "weight_caruana_prob": 1.0,
                "weight_caruana_logit": 1.0,
                "l1_mean_298": float(l1_e["mean_298"]),
                "l1_std_298": float(l1_e["std_298"]),
                "l1_p10_298": float(l1_e["p10_298"]),
                "l1_mean_Q": float(l1_e["mean_Q"]),
                "l1_mean_R": float(l1_e["mean_R"]),
                "l1_kept_pct": float(l1_e["mean_kept_pct"]),
                "l1_auc": float(ens_sv["overall"]),
                "lics_main": float(ens_sv["lics_main"]),
                "cav_main": float(ens_sv["cav_main"]),
                "kr_main": float(ens_sv["kr_main"]),
                "lpnmr_main": float(ens_sv["lpnmr_main"]),
                "l1_rho": float(l1_e["spearman_rho"]),
                "l1_logloss_cal": float(l1_e["logloss_cal"]),
                "l2_mean_298": float(l2_e["mean_298"]),
                "l2_auc": float(l2_e["binary_auc"]),
                "l2_rho": float(l2_e["spearman_rho"]),
            }
        )

    lb_df = pd.DataFrame(lb_rows).sort_values("l1_mean_298", ascending=False).reset_index(drop=True)
    lb_df.to_csv(artifacts_dir / leaderboard_filename, index=False)

    gate_passed = bool(prim["passes_benchmark_gate"])
    if finalize_submissions_override is not None and out_dir_override is None:
        should_finalize_subs = bool(finalize_submissions_override)
    else:
        should_finalize_subs = bool(gate_passed or allow_below_benchmark or out_dir_override is not None)

    expected_sub_ids = None
    if cfg.sample_sub_path.exists():
        sub_sample = pd.read_csv(cfg.sample_sub_path)
        if "id" in sub_sample.columns and len(sub_sample) == 596:
            expected_sub_ids = sub_sample["id"].to_numpy()

    primary_sub_target = (artifacts_dir / "submission.csv") if out_dir_override is not None else settings["primary_sub_path"]
    hedge_sub_target = (artifacts_dir / "submission_hedge.csv") if out_dir_override is not None else settings["hedge_sub_path"]

    if len(test_ids) == 596:
        write_submission_csv(
            test_ids, test_prios_primary, artifacts_dir / "candidate_submission.csv", expected_ids=expected_sub_ids
        )
        write_submission_csv(
            test_ids, test_prios_hedge, artifacts_dir / "candidate_submission_hedge.csv", expected_ids=expected_sub_ids
        )
        if should_finalize_subs:
            write_submission_csv(test_ids, test_prios_primary, primary_sub_target, expected_ids=expected_sub_ids)
            write_submission_csv(test_ids, test_prios_hedge, hedge_sub_target, expected_ids=expected_sub_ids)

    oracle_stats = (
        compute_oracle_ceiling(ids=ids_ge, y_true=y_ge, n_trials=n_trials, seed=seed)
        if len(ids_ge) >= 596
        else {}
    )

    pool_strategy_comparison: list[dict[str, Any]] = []
    by_pool_dict: dict[str, dict[str, Any]] = {}
    for p_name, cv_out in pool_cv_outputs.items():
        by_pool_dict[p_name] = {}
        for s_name in cv_out["strategies_order"]:
            st = cv_out["strategy_results"][s_name]
            pa = pool_prior_align[p_name][s_name]
            l1_m = st["l1_metrics"]
            l2_m = st["l2_metrics"]
            rec: dict[str, Any] = {
                "pool_mode": p_name,
                "n_models": len(pool_members_map[p_name]),
                "strategy": s_name,
                "decoupled": False,
                "calibration_source": "nested_oof_raw",
                "inner_oof_temp_used": bool(st.get("inner_oof_temp_used", False)),
                "delta_oof": 0.0,
                "composite_score": float(st["composite_score"]),
                "passes_benchmark_gate": bool(st["passes_benchmark_gate"]),
                "temperature_nested_oof": float(st["temperature_nested_oof"]),
                "meta_temperatures": st["meta_temperatures"],
                "l1_mean_298": float(l1_m["mean_298"]),
                "l1_p10_298": float(l1_m["p10_298"]),
                "l1_binary_auc": float(l1_m["binary_auc"]),
                "l1_auc": float(l1_m["binary_auc"]),
                "l1_rho": float(l1_m["spearman_rho"]),
                "l1_cal_logloss": float(l1_m["logloss_cal"]),
                "l1_logloss_cal": float(l1_m["logloss_cal"]),
                "l2_mean_298": float(l2_m["mean_298"]),
                "l2_p10_298": float(l2_m["p10_298"]),
                "l2_binary_auc": float(l2_m["binary_auc"]),
                "l2_auc": float(l2_m["binary_auc"]),
                "delta_test_align": float(pa["delta_test_align"]),
                "selected_alpha": float(pa["selected_alpha"]),
                "test_max_venue_drift_pp": float(pa["test_max_venue_drift_pp"]),
                "test_mean_abs_venue_drift_pp": float(pa["test_mean_abs_venue_drift_pp"]),
                "test_mean_prob": float(pa["test_mean_prob"]),
                "expected_test_worth_vy": float(pa["expected_test_worth_vy"]),
                "expected_test_worth_vy_pct": float(pa["expected_test_worth_vy_pct"]),
            }
            if "fold_chosen_stackers" in st:
                rec["fold_chosen_stackers"] = st["fold_chosen_stackers"]
            if "fold_chosen_c_venue" in st:
                rec["fold_chosen_c0"] = st["fold_chosen_c0"]
                rec["fold_chosen_c_venue"] = st["fold_chosen_c_venue"]
            if "fold_tri_weights" in st:
                rec["fold_tri_weights"] = st["fold_tri_weights"]
            pool_strategy_comparison.append(rec)
            by_pool_dict[p_name][s_name] = rec

    gate_cfg = dict(opt_cfg["benchmark_gate"])
    inner_oof_temp_flag = bool(opt_cfg.get("use_inner_oof_temp", False))
    opt_log = {
        "session": session_tag,
        "strict_nested_calibration": True,
        "use_inner_oof_temp": inner_oof_temp_flag,
        "calibration_source": "nested_oof_raw",
        "decoupled": False,
        "override_decoupled": False,
        "delta_oof": 0.0,
        "delta_test_align": float(prim_pa["delta_test_align"]),
        "selected_alpha": float(prim_pa["selected_alpha"]),
        "selected_delta_by_venue": prim_pa["selected_delta_by_venue"],
        "hedge_delta_test_align": float(hdg_pa["delta_test_align"]),
        "hedge_selected_alpha": float(hdg_pa["selected_alpha"]),
        "admitted_models": admitted_records,
        "rejected_models": rejected_records,
        "pool_modes_evaluated": {p: [r.name for r in ms] for p, ms in pool_members_map.items()},
        "pool_strategy_comparison": pool_strategy_comparison,
        "primary_selection": {
            "pool_mode": prim_pool,
            "strategy": prim_strat,
            "kappa": float(prim["kappa"]),
            "decoupled": False,
            "sel_score": float(prim.get("sel_score", prim["l1_metrics"]["mean_298"])),
            "cav_dnn_max_rank": prim.get("cav_dnn_max_rank"),
            "passes_cav_dnn": bool(prim.get("passes_cav_dnn", True)),
            "forensic": prim["forensic"],
            "passes_benchmark_gate": gate_passed,
        },
        "hedge_selection": {
            "pool_mode": hdg_pool,
            "strategy": hdg_strat,
            "kappa": float(hdg["kappa"]),
            "kappa_delta": float(hdg["kappa_delta"]),
            "decoupled": False,
            "spearman_corr_vs_primary_oof_mu": float(policy_sel["primary_hedge_spearman_oof_mu"]),
            "spearman_corr_vs_primary_test_mu": float(policy_sel["primary_hedge_spearman_test_mu"]),
            "forensic": hdg["forensic"],
        },
        "benchmark_gate": {
            **gate_cfg,
            "gate_passed": gate_passed,
        },
        "gate_passed": gate_passed,
        "finalized_submissions": bool(should_finalize_subs),
        "weights_caruana_prob_primary_pool": {
            r.name: float(w_cp_vec[i]) for i, r in enumerate(pool_members_map[prim_pool])
        },
        "weights_caruana_logit_primary_pool": {
            r.name: float(w_cl_vec[i]) for i, r in enumerate(pool_members_map[prim_pool])
        },
        "fold_chosen_c_primary_pool": prim_cv["fold_chosen_c"],
        "fold_chosen_c_ord_primary_pool": prim_cv.get("fold_chosen_c_ord", []),
        "fold_chosen_c0_vg_primary_pool": prim_cv.get("fold_chosen_c0_vg", []),
        "fold_chosen_c_venue_vg_primary_pool": prim_cv.get("fold_chosen_c_venue_vg", []),
        "fold_tri_weights_primary_pool": prim_cv.get("fold_tri_weights", []),
        "fold_hybrid_ord_choices_primary_pool": prim_cv.get("fold_hybrid_ord_choices", []),
        "fold_hybrid_ord_ll_primary_pool": prim_cv.get("fold_hybrid_ord_ll", []),
        "primary_candidates": policy_sel["primary_candidates"],
    }

    summary = {
        "session": session_tag,
        "calibration_source": "nested_oof_raw",
        "strict_nested_calibration": True,
        "use_inner_oof_temp": inner_oof_temp_flag,
        "inner_oof_temp_used": inner_oof_temp_flag,
        "decoupled": False,
        "override_decoupled": False,
        "delta_oof": 0.0,
        "delta_test_align": float(prim_pa["delta_test_align"]),
        "selected_alpha": float(prim_pa["selected_alpha"]),
        "delta_global": float(prim_pa["delta_global"]),
        "delta_by_venue": prim_pa["delta_by_venue"],
        "selected_delta_by_venue": prim_pa["selected_delta_by_venue"],
        "hedge_delta_test_align": float(hdg_pa["delta_test_align"]),
        "hedge_selected_alpha": float(hdg_pa["selected_alpha"]),
        "test_mean_prob": float(prim_pa["test_mean_prob"]),
        "expected_test_worth_vy": float(prim_pa["expected_test_worth_vy"]),
        "expected_test_worth_vy_pct": float(prim_pa["expected_test_worth_vy_pct"]),
        "winning_pool_mode": prim_pool,
        "winning_strategy": prim_strat,
        "hedge_pool_mode": hdg_pool,
        "hedge_strategy": hdg_strat,
        "primary_hedge_spearman_oof_mu": float(policy_sel["primary_hedge_spearman_oof_mu"]),
        "primary_hedge_spearman_test_mu": float(policy_sel["primary_hedge_spearman_test_mu"]),
        "primary_hedge_spearman_test_prio": float(policy_sel["primary_hedge_spearman_test_prio"]),
        "winning_channel_mode": "prob_derived",
        "hedge_channel_mode": "prob_derived",
        "use_overrides": False,
        "hedge_use_overrides": False,
        "q_weight_kappa": float(prim["kappa"]),
        "hedge_q_weight_kappa": float(hdg["kappa"]),
        "temperature": t_star_prim,
        "hedge_temperature": float(hdg_info["temperature_nested_oof"]),
        "meta_temperatures": prim_info["meta_temperatures"],
        "admitted_models": admitted_records,
        "rejected_models": rejected_records,
        "pool_modes_evaluated": {p: [r.name for r in ms] for p, ms in pool_members_map.items()},
        "winning_pool_models": prim_pool_names,
        "hedge_pool_models": [r.name for r in pool_members_map[hdg_pool]],
        "weights_caruana_prob": opt_log["weights_caruana_prob_primary_pool"],
        "weights_caruana_logit": opt_log["weights_caruana_logit_primary_pool"],
        "fold_chosen_c_primary_pool": prim_cv["fold_chosen_c"],
        "fold_chosen_c_ord_primary_pool": prim_cv.get("fold_chosen_c_ord", []),
        "fold_chosen_c0_vg_primary_pool": prim_cv.get("fold_chosen_c0_vg", []),
        "fold_chosen_c_venue_vg_primary_pool": prim_cv.get("fold_chosen_c_venue_vg", []),
        "fold_tri_weights_primary_pool": prim_cv.get("fold_tri_weights", []),
        "fold_hybrid_ord_choices_primary_pool": prim_cv.get("fold_hybrid_ord_choices", []),
        "fold_hybrid_ord_ll_primary_pool": prim_cv.get("fold_hybrid_ord_ll", []),
        "pool_strategy_comparison": pool_strategy_comparison,
        "strategy_comparison_by_pool": by_pool_dict,
        "strategy_comparison": by_pool_dict[prim_pool],
        "benchmark_gate": {
            **gate_cfg,
            "gate_passed": gate_passed,
            "primary_l1_mean_298": float(prim["l1_metrics"]["mean_298"]),
            "primary_l1_cal_logloss": float(prim["l1_metrics"]["logloss_cal"]),
            "primary_l2_mean_298": float(prim["l2_metrics"]["mean_298"]),
            "primary_cav_dnn_max_rank": prim.get("cav_dnn_max_rank"),
            "primary_passes_cav_dnn": bool(prim.get("passes_cav_dnn", True)),
        },
        "gate_passed": gate_passed,
        "finalized_submissions": bool(should_finalize_subs),
        "nested_primary": {**prim["l1_metrics"], **{f"subvenue_{k}": v for k, v in sv_prim.items()}},
        "nested_hedge": {**hdg["l1_metrics"], **{f"subvenue_{k}": v for k, v in sv_hdg.items()}},
        "layer2_ensemble": prim["l2_metrics"],
        "layer2_hedge": hdg["l2_metrics"],
        "canonical_subvenue_aucs": {"primary": sv_prim, "hedge": sv_hdg},
        "forensic_primary": prim["forensic"],
        "forensic_hedge": hdg["forensic"],
        "prior_alignment": {
            "delta_oof": 0.0,
            "delta_test_align": float(prim_pa["delta_test_align"]),
            "delta_global": float(prim_pa["delta_global"]),
            "selected_alpha": float(prim_pa["selected_alpha"]),
            "delta_by_venue": prim_pa["delta_by_venue"],
            "selected_delta_by_venue": prim_pa["selected_delta_by_venue"],
            "expected_test_worth_vy": float(prim_pa["expected_test_worth_vy"]),
            "expected_test_worth_vy_pct": float(prim_pa["expected_test_worth_vy_pct"]),
            "unshifted_test_worth_pct": float(prim_pa["unshifted_test_worth_pct"]),
            "aligned_test_worth_pct": float(prim_pa["aligned_test_worth_pct"]),
            "test_mean_prob": float(prim_pa["test_mean_prob"]),
            "residual_pp": float(prim_pa["residual_pp"]),
            "test_max_venue_drift_pp": float(prim_pa["test_max_venue_drift_pp"]),
            "test_mean_abs_venue_drift_pp": float(prim_pa["test_mean_abs_venue_drift_pp"]),
            "test_per_venue_comparison": prim_pa["test_per_venue_comparison"],
            "within_tolerance": bool(prim_pa["within_tolerance"]),
            "hedge_delta_test_align": float(hdg_pa["delta_test_align"]),
            "hedge_selected_alpha": float(hdg_pa["selected_alpha"]),
            "hedge_test_mean_prob": float(hdg_pa["test_mean_prob"]),
        },
        "per_venue_alpha_ablation": ablation_payload,
        "prior_shift_decomposition": primary_decomp,
        "prior_shift_audit": prior_shift_df.to_dict(orient="records"),
        "cav_dnn_rank_comparison": cav_dnn_comp,
        "correlation_stats": {
            "n_admitted_models": len(admitted_results),
            "mean_overall_offdiag_mu": float(mean_corr_all),
            "mean_inter_family_offdiag_mu": float(mean_corr_inter),
        },
        "oracle": oracle_stats,
        "models": lb_rows,
        "submission_stats": {
            "finalized_to_submissions_dir": bool(should_finalize_subs),
            "primary_path": str(primary_sub_target if should_finalize_subs else (artifacts_dir / "candidate_submission.csv")),
            "hedge_path": str(hedge_sub_target if should_finalize_subs else (artifacts_dir / "candidate_submission_hedge.csv")),
            "primary_kept_count": int(np.sum(test_prios_primary > 0.0)),
            "primary_kept_pct": 100.0 * float(np.mean(test_prios_primary > 0.0)),
            "hedge_kept_count": int(np.sum(test_prios_hedge > 0.0)),
            "hedge_kept_pct": 100.0 * float(np.mean(test_prios_hedge > 0.0)),
            "delta_below_primary_pp": float(
                100.0 * np.mean(test_prios_primary > 0.0) - 100.0 * np.mean(test_prios_hedge > 0.0)
            ),
            "non_paper_headers_zero": int(np.sum(test_prios_primary[fzm_test] == 0.0)),
            "non_paper_headers_total": int(np.sum(fzm_test)),
        },
        "calibration_mode": str(prim_info.get("calibration_mode", "scalar_temp")),
        "class_bias": list(prim_info.get("class_bias_nested_oof", [0.0, 0.0, 0.0, 0.0, 0.0])),
        "bias_l2": prim_info.get("bias_l2_nested_oof"),
        "use_theorem2_selection": bool(prim_use_t2),
        "hedge_use_theorem2_selection": bool(hdg_use_t2),
        "exp_actual_q_gap_at_100pct": float(
            abs(
                float(cutoff_curve.loc[cutoff_curve["target_kept_frac"].idxmax(), "expected_Q"])
                - float(cutoff_curve.loc[cutoff_curve["target_kept_frac"].idxmax(), "Q"])
            )
        )
        if len(cutoff_curve) > 0
        else None,
    }
    if extra_summary_fields:
        summary.update(extra_summary_fields)

    (artifacts_dir / "optimization_log.json").write_text(
        json.dumps(opt_log, indent=2, default=str), encoding="utf-8"
    )
    (artifacts_dir / "ensemble_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    return summary


def _save_session10_artifacts(
    *,
    cfg: ProjectConfig,
    s10: dict[str, Any],
    artifacts_s10_dir: Path,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame | None,
    admitted_results: Sequence[ModelResult],
    admitted_records: list[dict[str, Any]],
    rejected_records: list[dict[str, Any]],
    pool_members_map: dict[str, list[ModelResult]],
    pool_cv_outputs: dict[str, dict[str, Any]],
    pool_prior_align: dict[str, dict[str, dict[str, Any]]],
    policy_sel: dict[str, Any],
    cav_dnn_comp: dict[str, Any],
    allow_below_benchmark: bool,
    out_dir_override: Path | None,
) -> dict[str, Any]:
    return _save_multi_pool_session_artifacts(
        cfg=cfg,
        settings=s10,
        artifacts_dir=artifacts_s10_dir,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        admitted_results=admitted_results,
        admitted_records=admitted_records,
        rejected_records=rejected_records,
        pool_members_map=pool_members_map,
        pool_cv_outputs=pool_cv_outputs,
        pool_prior_align=pool_prior_align,
        policy_sel=policy_sel,
        cav_dnn_comp=cav_dnn_comp,
        allow_below_benchmark=allow_below_benchmark,
        out_dir_override=out_dir_override,
        session_tag="session10",
        opt_key="optimization_s10",
        leaderboard_filename="leaderboard_session10.csv",
        ensemble_prefix="ENSEMBLE_S10",
        ensemble_family="ensemble_s10",
    )


def run_session10_caruana_pipeline(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    config_path: str | Path = "configs/session10.yaml",
    *,
    eval_only: bool = False,
    out_dir: str | Path | None = None,
    allow_below_benchmark: bool = False,
) -> dict[str, Any]:
    """Execute Session 10 Quality Floor, Multi-Pool Caruana & Ordinal/Logit Stacker Nested Meta-CV, Per-Venue Shrunk Prior Alignment & Gate 10."""
    t_start = time.perf_counter()
    active_cfg = cfg if cfg is not None else load_config(config_path)
    s10 = load_session10_settings(active_cfg, config_path=config_path)
    seed = int(s10["seed"])
    set_global_determinism(seed)
    _ = profile if profile is not None else detect_hardware_profile(force_cpu=True)

    opt_cfg = s10["optimization_s10"]
    if not bool(opt_cfg.get("strict_nested_calibration", True)):
        raise ValueError("Session 10 requires strict_nested_calibration=True.")

    artifacts_s10_dir = Path(out_dir) if out_dir is not None else Path(s10["artifacts_s10_dir"])
    out_dir_override = Path(out_dir) if out_dir is not None else None
    if eval_only and out_dir is None:
        log_p = artifacts_s10_dir / "optimization_log.json"
        if not log_p.exists():
            raise FileNotFoundError(f"eval_only=True requires existing {log_p}")

    id_threshold = int(s10["id_threshold"])
    s1_dir = Path(s10["artifacts_dir"])
    p_tr = s1_dir / "train_clean.parquet"
    p_te = s1_dir / "test_clean.parquet"
    if p_tr.exists() and p_te.exists():
        train_df = pd.read_parquet(p_tr)
        test_df = pd.read_parquet(p_te)
    else:
        raw_tr, raw_te, _ = load_raw_datasets(active_cfg)
        train_df = clean_dataframe(raw_tr, is_train=True, id_threshold=id_threshold)
        test_df = clean_dataframe(raw_te, is_train=False, id_threshold=id_threshold)

    doi_p = s1_dir / "doi_forensics_train.parquet"
    doi_train_df = pd.read_parquet(doi_p) if doi_p.exists() else None

    ge_mask = train_df["id"].to_numpy(dtype=np.int64) >= id_threshold
    train_ge_df = train_df.loc[ge_mask].reset_index(drop=True)
    ids_ge = train_ge_df["id"].to_numpy(dtype=np.int64)
    y_ge = train_ge_df["Label"].to_numpy(dtype=np.int64)
    fzm_ge = (
        (train_ge_df["is_non_paper_header"].to_numpy() == 1)
        if "is_non_paper_header" in train_ge_df.columns
        else np.zeros(len(ids_ge), dtype=bool)
    )
    test_ids = test_df["id"].to_numpy(dtype=np.int64)
    fzm_test = (
        (test_df["is_non_paper_header"].to_numpy() == 1)
        if "is_non_paper_header" in test_df.columns
        else np.zeros(len(test_ids), dtype=bool)
    )

    s10_enc_names = list(
        opt_cfg.get("s10_encoders", [])
        or list((s10["finetuned_encoders_s10"].get("models", {}) or {}).keys())
    )
    opt_models = [str(m) for m in (opt_cfg.get("optional_models", []) or [])]
    admitted_results, admitted_records, rejected_records = filter_models_by_quality_floor(
        candidate_models=[str(m) for m in opt_cfg["candidate_models"]],
        search_dirs=s10["model_search_dirs"],
        quality_floor=dict(opt_cfg["quality_floor"]),
        s9_encoder_names=s10_enc_names,
        optional_models=opt_models,
    )
    admitted_map = {r.name: r for r in admitted_results}

    raw_pool_modes = opt_cfg.get("pool_modes") or {"full_quality_v5": None}
    pool_members_map: dict[str, list[ModelResult]] = {}
    for p_name, m_names in raw_pool_modes.items():
        if m_names is None:
            pool_members_map[str(p_name)] = list(admitted_results)
        else:
            members = [admitted_map[str(m)] for m in m_names if str(m) in admitted_map]
            if not members:
                raise RuntimeError(f"Pool mode '{p_name}' has 0 quality-floor-admitted models.")
            pool_members_map[str(p_name)] = members

    target_eval_n = int(opt_cfg["target_eval_n"])
    n_trials = int(opt_cfg["n_sim_trials"])
    align_cfg = dict(opt_cfg["test_prior_alignment"])
    if float(align_cfg.get("delta_oof", 0.0)) != 0.0:
        raise ValueError("Session 10 requires test_prior_alignment.delta_oof == 0.0.")

    shrink_alphas = [float(a) for a in align_cfg.get("per_venue_shrink_alphas", [0.0, 0.35, 0.50, 0.70])]
    n_sim_oof_shift = int(align_cfg.get("n_sim_oof_shift", 200))
    ord_venues = tuple(
        str(v) for v in (opt_cfg.get("ordinal_logit_meta_stacker", {}) or {}).get("venues", ("cav", "kr", "lics", "lpnmr"))
    )

    pool_cv_outputs: dict[str, dict[str, Any]] = {}
    pool_prior_align: dict[str, dict[str, dict[str, Any]]] = {}

    with resource_monitor("session10_caruana_nested_cv", _LOGGER):
        for p_name, members in pool_members_map.items():
            cv_out = evaluate_caruana_strategies_nested_cv(
                train_ge_df=train_ge_df,
                admitted_results=members,
                opt_cfg=opt_cfg,
                seed=seed,
                n_trials=n_trials,
                target_eval_n=target_eval_n,
                test_df=test_df,
            )
            pool_cv_outputs[p_name] = cv_out
            pool_prior_align[p_name] = {}
            for s_name in cv_out["strategies_order"]:
                t_star = float(cv_out["strategy_results"][s_name]["temperature_nested_oof"])
                te_cal = _apply_temperature(cv_out["test_raw"][s_name], t_star)
                pool_prior_align[p_name][s_name] = solve_per_venue_shrunk_prior_alignment(
                    train_ge_df=train_ge_df,
                    test_df=test_df,
                    oof_probs_cal=cv_out["oof_cal"][s_name],
                    test_probs_cal=te_cal,
                    venues=ord_venues,
                    shrink_alphas=shrink_alphas,
                    n_sim_oof_shift=n_sim_oof_shift,
                    bisection_lo=float(align_cfg["bisection_lo"]),
                    bisection_hi=float(align_cfg["bisection_hi"]),
                    bisection_iters=int(align_cfg["bisection_iters"]),
                    tolerance_pp=float(align_cfg["tolerance_pp"]),
                    target_eval_n=target_eval_n,
                    seed=seed,
                    run_oof_ablation=True,
                )

    policy_sel = select_primary_and_hedge_across_pools(
        ids_ge=ids_ge,
        y_ge=y_ge,
        fzm_ge=fzm_ge,
        test_df=test_df,
        fzm_test=fzm_test,
        pool_cv_outputs=pool_cv_outputs,
        pool_prior_align=pool_prior_align,
        primary_policy_cfg=dict(opt_cfg["primary_policy"]),
        hedge_policy_cfg=dict(opt_cfg["hedge_policy"]),
        benchmark_gate=dict(opt_cfg["benchmark_gate"]),
        target_eval_n=target_eval_n,
        n_trials=n_trials,
        seed=seed,
    )

    cav_dnn_comp = compute_cav_dnn_rank_comparison(
        monitor_ids=[int(x) for x in opt_cfg["cav_dnn_monitor_ids"]],
        test_ids=test_ids,
        s9_primary_prios=policy_sel["primary"]["test_prios"],
        s9_hedge_prios=policy_sel["hedge"]["test_prios"],
        s6_hedge_path=s10["s6_hedge_archive_path"],
        s8_primary_path=s10["s8_primary_archive_path"],
        s8_hedge_path=s10["s8_hedge_archive_path"],
        s9_primary_path=s10["s9_primary_archive_path"],
        s9_hedge_path=s10["s9_hedge_archive_path"],
        primary_label="S10_Primary",
        hedge_label="S10_Hedge",
    )

    summary = _save_session10_artifacts(
        cfg=active_cfg,
        s10=s10,
        artifacts_s10_dir=artifacts_s10_dir,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        admitted_results=admitted_results,
        admitted_records=admitted_records,
        rejected_records=rejected_records,
        pool_members_map=pool_members_map,
        pool_cv_outputs=pool_cv_outputs,
        pool_prior_align=pool_prior_align,
        policy_sel=policy_sel,
        cav_dnn_comp=cav_dnn_comp,
        allow_below_benchmark=allow_below_benchmark,
        out_dir_override=out_dir_override,
    )
    summary["wall_seconds"] = round(time.perf_counter() - t_start, 2)
    return summary


def run_session11_caruana_pipeline(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    config_path: str | Path = "configs/session11.yaml",
    *,
    eval_only: bool = False,
    out_dir: str | Path | None = None,
    allow_below_benchmark: bool = False,
) -> dict[str, Any]:
    """Execute Session 11 Quality Floor, 4-Pool x 6-Strategy Nested Meta-CV, Venue-Gated Stacker, CalLL-Aware Selection & Gate 11."""
    t_start = time.perf_counter()
    active_cfg = cfg if cfg is not None else load_config(config_path)
    s11 = load_session11_settings(active_cfg, config_path=config_path)
    seed = int(s11["seed"])
    set_global_determinism(seed)
    _ = profile if profile is not None else detect_hardware_profile(force_cpu=True)

    opt_cfg = s11["optimization_s11"]
    if not bool(opt_cfg.get("strict_nested_calibration", True)):
        raise ValueError("Session 11 requires strict_nested_calibration=True.")
    if not bool(opt_cfg.get("use_inner_oof_temp", False)):
        raise ValueError("Session 11 requires use_inner_oof_temp=True.")

    artifacts_s11_dir = Path(out_dir) if out_dir is not None else Path(s11["artifacts_s11_dir"])
    out_dir_override = Path(out_dir) if out_dir is not None else None
    if eval_only and out_dir is None:
        log_p = artifacts_s11_dir / "optimization_log.json"
        if not log_p.exists():
            raise FileNotFoundError(f"eval_only=True requires existing {log_p}")

    id_threshold = int(s11["id_threshold"])
    s1_dir = Path(s11["artifacts_dir"])
    p_tr = s1_dir / "train_clean.parquet"
    p_te = s1_dir / "test_clean.parquet"
    if p_tr.exists() and p_te.exists():
        train_df = pd.read_parquet(p_tr)
        test_df = pd.read_parquet(p_te)
    else:
        raw_tr, raw_te, _ = load_raw_datasets(active_cfg)
        train_df = clean_dataframe(raw_tr, is_train=True, id_threshold=id_threshold)
        test_df = clean_dataframe(raw_te, is_train=False, id_threshold=id_threshold)

    doi_p = s1_dir / "doi_forensics_train.parquet"
    doi_train_df = pd.read_parquet(doi_p) if doi_p.exists() else None

    ge_mask = train_df["id"].to_numpy(dtype=np.int64) >= id_threshold
    train_ge_df = train_df.loc[ge_mask].reset_index(drop=True)
    ids_ge = train_ge_df["id"].to_numpy(dtype=np.int64)
    y_ge = train_ge_df["Label"].to_numpy(dtype=np.int64)
    fzm_ge = (
        (train_ge_df["is_non_paper_header"].to_numpy() == 1)
        if "is_non_paper_header" in train_ge_df.columns
        else np.zeros(len(ids_ge), dtype=bool)
    )
    test_ids = test_df["id"].to_numpy(dtype=np.int64)
    fzm_test = (
        (test_df["is_non_paper_header"].to_numpy() == 1)
        if "is_non_paper_header" in test_df.columns
        else np.zeros(len(test_ids), dtype=bool)
    )

    s11_enc_names = list(
        opt_cfg.get("s11_encoders", [])
        or list((s11["finetuned_encoders_s11"].get("models", {}) or {}).keys())
    )
    opt_models = [str(m) for m in (opt_cfg.get("optional_models", []) or [])]
    admitted_results, admitted_records, rejected_records = filter_models_by_quality_floor(
        candidate_models=[str(m) for m in opt_cfg["candidate_models"]],
        search_dirs=s11["model_search_dirs"],
        quality_floor=dict(opt_cfg["quality_floor"]),
        s9_encoder_names=s11_enc_names,
        optional_models=opt_models,
    )
    admitted_map = {r.name: r for r in admitted_results}

    raw_pool_modes = opt_cfg.get("pool_modes") or {"full_quality_v6": None}
    pool_members_map: dict[str, list[ModelResult]] = {}
    for p_name, m_names in raw_pool_modes.items():
        if m_names is None:
            pool_members_map[str(p_name)] = list(admitted_results)
        else:
            members = [admitted_map[str(m)] for m in m_names if str(m) in admitted_map]
            if not members:
                raise RuntimeError(f"Pool mode '{p_name}' has 0 quality-floor-admitted models.")
            pool_members_map[str(p_name)] = members

    target_eval_n = int(opt_cfg["target_eval_n"])
    n_trials = int(opt_cfg["n_sim_trials"])
    align_cfg = dict(opt_cfg["test_prior_alignment"])
    if float(align_cfg.get("delta_oof", 0.0)) != 0.0:
        raise ValueError("Session 11 requires test_prior_alignment.delta_oof == 0.0.")

    shrink_alphas = [float(a) for a in align_cfg.get("per_venue_shrink_alphas", [0.0, 0.25, 0.35, 0.50])]
    n_sim_oof_shift = int(align_cfg.get("n_sim_oof_shift", 200))
    vg_venues = tuple(
        str(v) for v in (opt_cfg.get("venue_gated_logit_stacker", {}) or {}).get("venues", ("cav", "kr", "lics", "lpnmr"))
    )

    pool_cv_outputs: dict[str, dict[str, Any]] = {}
    pool_prior_align: dict[str, dict[str, dict[str, Any]]] = {}

    with resource_monitor("session11_caruana_nested_cv", _LOGGER):
        for p_name, members in pool_members_map.items():
            cv_out = evaluate_caruana_strategies_nested_cv(
                train_ge_df=train_ge_df,
                admitted_results=members,
                opt_cfg=opt_cfg,
                seed=seed,
                n_trials=n_trials,
                target_eval_n=target_eval_n,
                test_df=test_df,
            )
            pool_cv_outputs[p_name] = cv_out
            pool_prior_align[p_name] = {}
            for s_name in cv_out["strategies_order"]:
                t_star = float(cv_out["strategy_results"][s_name]["temperature_nested_oof"])
                te_cal = _apply_temperature(cv_out["test_raw"][s_name], t_star)
                pool_prior_align[p_name][s_name] = solve_per_venue_shrunk_prior_alignment(
                    train_ge_df=train_ge_df,
                    test_df=test_df,
                    oof_probs_cal=cv_out["oof_cal"][s_name],
                    test_probs_cal=te_cal,
                    venues=vg_venues,
                    shrink_alphas=shrink_alphas,
                    n_sim_oof_shift=n_sim_oof_shift,
                    bisection_lo=float(align_cfg["bisection_lo"]),
                    bisection_hi=float(align_cfg["bisection_hi"]),
                    bisection_iters=int(align_cfg["bisection_iters"]),
                    tolerance_pp=float(align_cfg["tolerance_pp"]),
                    target_eval_n=target_eval_n,
                    seed=seed,
                    run_oof_ablation=True,
                )

    prim_policy = dict(opt_cfg["primary_policy"])
    sel_weights = dict(opt_cfg.get("selection_score_weights", {}) or {}) or None
    monitor_ids = [int(x) for x in opt_cfg["cav_dnn_monitor_ids"]]
    cav_max_rank = int(prim_policy["cav_dnn_max_rank"]) if "cav_dnn_max_rank" in prim_policy else None

    policy_sel = select_primary_and_hedge_across_pools(
        ids_ge=ids_ge,
        y_ge=y_ge,
        fzm_ge=fzm_ge,
        test_df=test_df,
        fzm_test=fzm_test,
        pool_cv_outputs=pool_cv_outputs,
        pool_prior_align=pool_prior_align,
        primary_policy_cfg=prim_policy,
        hedge_policy_cfg=dict(opt_cfg["hedge_policy"]),
        benchmark_gate=dict(opt_cfg["benchmark_gate"]),
        target_eval_n=target_eval_n,
        n_trials=n_trials,
        seed=seed,
        selection_score_weights=sel_weights,
        cav_dnn_monitor_ids=monitor_ids,
        cav_dnn_max_rank=cav_max_rank,
    )

    cav_dnn_comp = compute_cav_dnn_rank_comparison(
        monitor_ids=monitor_ids,
        test_ids=test_ids,
        s9_primary_prios=policy_sel["primary"]["test_prios"],
        s9_hedge_prios=policy_sel["hedge"]["test_prios"],
        s6_hedge_path=s11["s6_hedge_archive_path"],
        s8_primary_path=s11["s8_primary_archive_path"],
        s8_hedge_path=s11["s8_hedge_archive_path"],
        s9_primary_path=s11["s9_primary_archive_path"],
        s9_hedge_path=s11["s9_hedge_archive_path"],
        s10_primary_path=s11["s10_primary_archive_path"],
        s10_hedge_path=s11["s10_hedge_archive_path"],
        primary_label="S11_Primary",
        hedge_label="S11_Hedge",
    )

    summary = _save_multi_pool_session_artifacts(
        cfg=active_cfg,
        settings=s11,
        artifacts_dir=artifacts_s11_dir,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        admitted_results=admitted_results,
        admitted_records=admitted_records,
        rejected_records=rejected_records,
        pool_members_map=pool_members_map,
        pool_cv_outputs=pool_cv_outputs,
        pool_prior_align=pool_prior_align,
        policy_sel=policy_sel,
        cav_dnn_comp=cav_dnn_comp,
        allow_below_benchmark=allow_below_benchmark,
        out_dir_override=out_dir_override,
        session_tag="session11",
        opt_key="optimization_s11",
        leaderboard_filename="leaderboard_session11.csv",
        ensemble_prefix="ENSEMBLE_S11",
        ensemble_family="ensemble_s11",
    )
    summary["wall_seconds"] = round(time.perf_counter() - t_start, 2)
    return summary


def _print_multi_pool_summary(summary: dict[str, Any], *, session_label: str, gate_label: str) -> None:
    print(
        f"\n=== {session_label} Quality Floor: admitted={len(summary['admitted_models'])}, "
        f"rejected={len(summary['rejected_models'])} ==="
    )
    for rej in summary["rejected_models"]:
        print(f"  REJECTED: {rej['name']} ({rej['reason']})")

    print(
        f"\n=== {session_label} Multi-Pool Strategy Comparison "
        f"(Nested 5-Fold Meta-CV, decoupled=False, delta_oof=0.0, inner_oof_temp={summary.get('use_inner_oof_temp')}) ==="
    )
    for rec in summary["pool_strategy_comparison"]:
        gate_str = "PASS" if rec["passes_benchmark_gate"] else "FAIL"
        print(
            f"  {rec['pool_mode']:27s} | {rec['strategy']:34s} | "
            f"L1={rec['l1_mean_298']:.5f} P10={rec['l1_p10_298']:.5f} "
            f"AUC={rec['l1_binary_auc']:.5f} CalLL={rec['l1_cal_logloss']:.5f} "
            f"L2={rec['l2_mean_298']:.5f} | a*={rec['selected_alpha']:.2f} | Gate={gate_str}"
        )

    bg = summary["benchmark_gate"]
    print(
        f"\nPrimary: ({summary['winning_pool_mode']}, {summary['winning_strategy']}, kappa={summary['q_weight_kappa']:.2f}) | "
        f"{gate_label} Passed: {summary['gate_passed']} (Targets: L1>={bg['min_l1_mean_298']:.4f}, "
        f"CalLL<={bg['max_cal_logloss']:.5f}, L2>={bg['min_l2_mean_298']:.4f})"
    )
    if summary.get("fold_chosen_c_venue_vg_primary_pool"):
        print(
            f"  Primary Venue-Gated C0={summary.get('fold_chosen_c0_vg_primary_pool')}, "
            f"C_venue={summary.get('fold_chosen_c_venue_vg_primary_pool')}"
        )
    if summary.get("fold_tri_weights_primary_pool"):
        print(f"  Primary Tri-Meta Weights: {summary.get('fold_tri_weights_primary_pool')}")
    print(
        f"Hedge:   ({summary['hedge_pool_mode']}, {summary['hedge_strategy']}, kappa={summary['hedge_q_weight_kappa']:.2f}) | "
        f"Spearman(OOF mu)={summary['primary_hedge_spearman_oof_mu']:.5f}, "
        f"Spearman(Test mu)={summary['primary_hedge_spearman_test_mu']:.5f}"
    )
    pa = summary["prior_alignment"]
    print(
        f"Per-Venue Shrunk Prior Alignment: delta_oof={pa['delta_oof']:.1f}, alpha*={pa['selected_alpha']:.2f}, "
        f"delta_global={pa['delta_global']:+.5f} | test_mean_prob={pa['test_mean_prob']:.5f} vs "
        f"expected_vy={pa['expected_test_worth_vy']:.5f} (res={pa['residual_pp']:+.4f}pp, "
        f"max_v_drift={pa['test_max_venue_drift_pp']:.3f}pp, mean_abs_v_drift={pa['test_mean_abs_venue_drift_pp']:.3f}pp)"
    )
    for v_name, v_info in (pa.get("test_per_venue_comparison") or {}).items():
        print(
            f"  Venue {v_name:5s} (n={v_info['n_test']:3d}): unshifted={v_info['unshifted_pred_worth_pct']:.2f}% -> "
            f"aligned={v_info['aligned_pred_worth_pct']:.2f}% vs exp_vy={v_info['expected_test_worth_vy_pct']:.2f}% "
            f"(drift={v_info['drift_pp']:+.2f}pp, delta_v={v_info['delta_v_shrunk']:+.4f})"
        )
    ab_p = summary["per_venue_alpha_ablation"]["primary"]
    u_ref = ab_p["unshifted_oof_shift_baseline"]
    print(
        f"  OOF Shift Baseline (delta_oof=0.0): mean_298={u_ref['oof_sim_mean_298']:.5f} "
        f"p10={u_ref['oof_sim_p10_298']:.5f} std={u_ref['oof_sim_std_298']:.5f} "
        f"mean_abs_v_cal_err={u_ref['oof_sim_mean_abs_venue_cal_err_pp']:.3f}pp"
    )
    for r in ab_p["alpha_ablation"]:
        print(
            f"    alpha={r['alpha']:.2f}: test_max_v_drift={r['test_max_venue_drift_pp']:.3f}pp "
            f"test_mean_abs_v_drift={r['test_mean_abs_venue_drift_pp']:.3f}pp "
            f"oof_mean_298={r['oof_sim_mean_298']:.5f} ({r['delta_mean_298_vs_delta0']:+.5f}) "
            f"oof_p10={r['oof_sim_p10_298']:.5f} ({r['delta_p10_298_vs_delta0']:+.5f}) "
            f"oof_std={r['oof_sim_std_298']:.5f} oof_v_cal={r['oof_sim_mean_abs_venue_cal_err_pp']:.3f}pp"
        )
    np_p = summary["nested_primary"]
    np_h = summary["nested_hedge"]
    l2_p = summary["layer2_ensemble"]
    l2_h = summary["layer2_hedge"]
    ss = summary["submission_stats"]
    print(
        f"Primary Metrics: L1={np_p['mean_298']:.5f} P10={np_p['p10_298']:.5f} "
        f"AUC={np_p['binary_auc']:.5f} CalLL={np_p['logloss_cal']:.5f} L2={l2_p['mean_298']:.5f} | "
        f"TestKept={ss['primary_kept_pct']:.2f}% ({ss['primary_kept_count']}/596)"
    )
    print(
        f"Hedge Metrics:   L1={np_h['mean_298']:.5f} P10={np_h['p10_298']:.5f} "
        f"AUC={np_h['binary_auc']:.5f} CalLL={np_h['logloss_cal']:.5f} L2={l2_h['mean_298']:.5f} | "
        f"TestKept={ss['hedge_kept_pct']:.2f}% ({ss['hedge_kept_count']}/596)"
    )
    print(f"Finalized submissions/: {summary['finalized_submissions']}")


def _print_session10_summary(summary: dict[str, Any]) -> None:
    _print_multi_pool_summary(summary, session_label="Session 10", gate_label="Gate 10")


def _print_session11_summary(summary: dict[str, Any]) -> None:
    _print_multi_pool_summary(summary, session_label="Session 11", gate_label="Gate 11")


def _print_session12_m5_summary(summary: dict[str, Any]) -> None:
    _print_multi_pool_summary(summary, session_label="Method-5 / Session 12", gate_label="Gate M5-12")


def run_session12_m5_caruana_pipeline(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    config_path: str | Path = "configs/session12_m5.yaml",
    *,
    eval_only: bool = False,
    out_dir: str | Path | None = None,
    allow_below_benchmark: bool = False,
) -> dict[str, Any]:
    """Execute Method-5 / Session 12 Quality Floor, 4-Pool x 4-Strategy Nested Meta-CV & Gate M5-12."""
    t_start = time.perf_counter()
    active_cfg = cfg if cfg is not None else load_config(config_path)
    s12 = load_session12_m5_settings(active_cfg, config_path=config_path)
    seed = int(s12["seed"])
    set_global_determinism(seed)
    _ = profile if profile is not None else detect_hardware_profile(force_cpu=True)

    opt_cfg = s12["optimization_s12_m5"]
    if not bool(opt_cfg.get("strict_nested_calibration", True)):
        raise ValueError("Method-5 / Session 12 requires strict_nested_calibration=True.")
    if not bool(opt_cfg.get("use_inner_oof_temp", False)):
        raise ValueError("Method-5 / Session 12 requires use_inner_oof_temp=True.")

    artifacts_s12_dir = Path(out_dir) if out_dir is not None else Path(s12["artifacts_s12_dir"])
    out_dir_override = Path(out_dir) if out_dir is not None else None
    if eval_only and out_dir is None:
        log_p = artifacts_s12_dir / "optimization_log.json"
        if not log_p.exists():
            raise FileNotFoundError(f"eval_only=True requires existing {log_p}")

    id_threshold = int(s12["id_threshold"])
    s1_dir = Path(s12["artifacts_dir"])
    p_tr = s1_dir / "train_clean.parquet"
    p_te = s1_dir / "test_clean.parquet"
    if p_tr.exists() and p_te.exists():
        train_df = pd.read_parquet(p_tr)
        test_df = pd.read_parquet(p_te)
    else:
        raw_tr, raw_te, _ = load_raw_datasets(active_cfg)
        train_df = clean_dataframe(raw_tr, is_train=True, id_threshold=id_threshold)
        test_df = clean_dataframe(raw_te, is_train=False, id_threshold=id_threshold)

    doi_p = s1_dir / "doi_forensics_train.parquet"
    doi_train_df = pd.read_parquet(doi_p) if doi_p.exists() else None

    ge_mask = train_df["id"].to_numpy(dtype=np.int64) >= id_threshold
    train_ge_df = train_df.loc[ge_mask].reset_index(drop=True)
    ids_ge = train_ge_df["id"].to_numpy(dtype=np.int64)
    y_ge = train_ge_df["Label"].to_numpy(dtype=np.int64)
    fzm_ge = (
        (train_ge_df["is_non_paper_header"].to_numpy() == 1)
        if "is_non_paper_header" in train_ge_df.columns
        else np.zeros(len(ids_ge), dtype=bool)
    )
    test_ids = test_df["id"].to_numpy(dtype=np.int64)
    fzm_test = (
        (test_df["is_non_paper_header"].to_numpy() == 1)
        if "is_non_paper_header" in test_df.columns
        else np.zeros(len(test_ids), dtype=bool)
    )

    m5_llm_names = list(
        opt_cfg.get("llm_models", [])
        or list((s12["llm_qlora_m5"].get("models", {}) or {}).keys())
    )
    opt_models = [str(m) for m in (opt_cfg.get("optional_models", []) or [])]
    admitted_results, admitted_records, rejected_records = filter_models_by_quality_floor(
        candidate_models=[str(m) for m in opt_cfg["candidate_models"]],
        search_dirs=s12["model_search_dirs"],
        quality_floor=dict(opt_cfg["quality_floor"]),
        s9_encoder_names=m5_llm_names,
        optional_models=opt_models,
    )
    admitted_map = {r.name: r for r in admitted_results}

    raw_pool_modes = opt_cfg.get("pool_modes") or {"m5_llm_full_clean": None}
    pool_members_map: dict[str, list[ModelResult]] = {}
    for p_name, m_names in raw_pool_modes.items():
        if m_names is None:
            pool_members_map[str(p_name)] = list(admitted_results)
        else:
            members = [admitted_map[str(m)] for m in m_names if str(m) in admitted_map]
            if not members:
                raise RuntimeError(f"Pool mode '{p_name}' has 0 quality-floor-admitted models.")
            pool_members_map[str(p_name)] = members

    target_eval_n = int(opt_cfg["target_eval_n"])
    n_trials = int(opt_cfg["n_sim_trials"])
    align_cfg = dict(opt_cfg["test_prior_alignment"])
    if float(align_cfg.get("delta_oof", 0.0)) != 0.0:
        raise ValueError("Method-5 / Session 12 requires test_prior_alignment.delta_oof == 0.0.")

    shrink_alphas = [float(a) for a in align_cfg.get("per_venue_shrink_alphas", [0.0, 0.25, 0.35])]
    n_sim_oof_shift = int(align_cfg.get("n_sim_oof_shift", 200))
    ord_venues = tuple(
        str(v) for v in (opt_cfg.get("ordinal_logit_meta_stacker", {}) or {}).get("venues", ("cav", "kr", "lics", "lpnmr"))
    )

    pool_cv_outputs: dict[str, dict[str, Any]] = {}
    pool_prior_align: dict[str, dict[str, dict[str, Any]]] = {}

    with resource_monitor("session12_m5_caruana_nested_cv", _LOGGER):
        for p_name, members in pool_members_map.items():
            cv_out = evaluate_caruana_strategies_nested_cv(
                train_ge_df=train_ge_df,
                admitted_results=members,
                opt_cfg=opt_cfg,
                seed=seed,
                n_trials=n_trials,
                target_eval_n=target_eval_n,
                test_df=test_df,
            )
            pool_cv_outputs[p_name] = cv_out
            pool_prior_align[p_name] = {}
            for s_name in cv_out["strategies_order"]:
                t_star = float(cv_out["strategy_results"][s_name]["temperature_nested_oof"])
                te_cal = _apply_temperature(cv_out["test_raw"][s_name], t_star)
                pool_prior_align[p_name][s_name] = solve_per_venue_shrunk_prior_alignment(
                    train_ge_df=train_ge_df,
                    test_df=test_df,
                    oof_probs_cal=cv_out["oof_cal"][s_name],
                    test_probs_cal=te_cal,
                    venues=ord_venues,
                    shrink_alphas=shrink_alphas,
                    n_sim_oof_shift=n_sim_oof_shift,
                    bisection_lo=float(align_cfg["bisection_lo"]),
                    bisection_hi=float(align_cfg["bisection_hi"]),
                    bisection_iters=int(align_cfg["bisection_iters"]),
                    tolerance_pp=float(align_cfg["tolerance_pp"]),
                    target_eval_n=target_eval_n,
                    seed=seed,
                    run_oof_ablation=True,
                )

    prim_policy = dict(opt_cfg["primary_policy"])
    sel_weights = dict(opt_cfg.get("selection_score_weights", {}) or {}) or None
    monitor_ids = [int(x) for x in opt_cfg["cav_dnn_monitor_ids"]]
    cav_max_rank = int(prim_policy["cav_dnn_max_rank"]) if "cav_dnn_max_rank" in prim_policy else None

    policy_sel = select_primary_and_hedge_across_pools(
        ids_ge=ids_ge,
        y_ge=y_ge,
        fzm_ge=fzm_ge,
        test_df=test_df,
        fzm_test=fzm_test,
        pool_cv_outputs=pool_cv_outputs,
        pool_prior_align=pool_prior_align,
        primary_policy_cfg=prim_policy,
        hedge_policy_cfg=dict(opt_cfg["hedge_policy"]),
        benchmark_gate=dict(opt_cfg["benchmark_gate"]),
        target_eval_n=target_eval_n,
        n_trials=n_trials,
        seed=seed,
        selection_score_weights=sel_weights,
        cav_dnn_monitor_ids=monitor_ids,
        cav_dnn_max_rank=cav_max_rank,
    )

    cav_dnn_comp = compute_cav_dnn_rank_comparison(
        monitor_ids=monitor_ids,
        test_ids=test_ids,
        s9_primary_prios=policy_sel["primary"]["test_prios"],
        s9_hedge_prios=policy_sel["hedge"]["test_prios"],
        s6_hedge_path=s12["s6_hedge_archive_path"],
        s8_primary_path=s12["s8_primary_archive_path"],
        s8_hedge_path=s12["s8_hedge_archive_path"],
        s9_primary_path=s12["s9_primary_archive_path"],
        s9_hedge_path=s12["s9_hedge_archive_path"],
        s10_primary_path=s12["s10_primary_archive_path"],
        s10_hedge_path=s12["s10_hedge_archive_path"],
        s11_primary_path=s12["s11_primary_archive_path"],
        s11_hedge_path=s12["s11_hedge_archive_path"],
        primary_label="M5_S12_Primary",
        hedge_label="M5_S12_Hedge",
    )

    summary = _save_multi_pool_session_artifacts(
        cfg=active_cfg,
        settings=s12,
        artifacts_dir=artifacts_s12_dir,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        admitted_results=admitted_results,
        admitted_records=admitted_records,
        rejected_records=rejected_records,
        pool_members_map=pool_members_map,
        pool_cv_outputs=pool_cv_outputs,
        pool_prior_align=pool_prior_align,
        policy_sel=policy_sel,
        cav_dnn_comp=cav_dnn_comp,
        allow_below_benchmark=allow_below_benchmark,
        out_dir_override=out_dir_override,
        session_tag="session12_m5",
        opt_key="optimization_s12_m5",
        leaderboard_filename="leaderboard_session12_m5.csv",
        ensemble_prefix="ENSEMBLE_M5_S12",
        ensemble_family="ensemble_m5_s12",
    )
    summary["wall_seconds"] = round(time.perf_counter() - t_start, 2)
    return summary


def _print_session12_5_m5_summary(summary: dict[str, Any]) -> None:
    _print_multi_pool_summary(summary, session_label="Method-5 / Session 12.5", gate_label="Gate M5-12.5")
    comp = summary.get("s12_baseline_comparison", {}) or {}
    if comp:
        print(
            f"S12.5 vs S12 Raw | S12 Raw SelScore={comp.get('s12_raw_sel_score', 0.0):.5f} "
            f"|ExpQ-ActQ|={comp.get('s12_raw_q_gap_100', 0.0):.5f} -> "
            f"S12.5 SelScore={comp.get('s12_5_sel_score', 0.0):.5f} "
            f"|ExpQ-ActQ|={comp.get('s12_5_q_gap_100', 0.0):.5f} | "
            f"upgraded_submissions={comp.get('upgraded_submissions')}"
        )


def _compute_s12_5_2x2_ablation(
    *,
    ids_ge: np.ndarray,
    y_ge: np.ndarray,
    fzm_ge: np.ndarray,
    pool_members_map: dict[str, list[ModelResult]],
    pool_cv_outputs: dict[str, dict[str, Any]],
    sel_weights: dict[str, float],
    target_eval_n: int,
    n_trials: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Run full 2x2 ablation (scalar_temp vs vector_temp_bias) x (mu_prefix vs theorem2) on 4 pools x 4 strategies."""
    w_l1 = float(sel_weights.get("w_l1", 1.0))
    w_p10 = float(sel_weights.get("w_p10", 0.50))
    w_l2 = float(sel_weights.get("w_l2", 0.50))
    w_cal_ll = float(sel_weights.get("w_cal_ll", -0.35))

    rows: list[dict[str, Any]] = []
    for p_name, cv_out in pool_cv_outputs.items():
        n_mods = len(pool_members_map[p_name])
        oof_cal_scalar_map = cv_out.get("oof_cal_scalar", {}) or {}
        for s_name in cv_out["strategies_order"]:
            st = cv_out["strategy_results"][s_name]
            oof_raw_s = cv_out["oof_raw"][s_name]
            l2_raw_s = cv_out["l2_raw"][s_name]

            t_scalar = float(st.get("temperature_nested_oof_scalar", st["temperature_nested_oof"]))
            t_vec = float(st["temperature_nested_oof"])
            b_vec = st.get("class_bias_nested_oof")

            oof_scalar_s = oof_cal_scalar_map.get(s_name, cv_out["oof_cal"][s_name])
            oof_vec_s = cv_out["oof_cal"][s_name]

            for cal_arm, oof_cal_arm, t_arm, b_arm in (
                ("scalar_temp", oof_scalar_s, t_scalar, None),
                ("vector_temp_bias", oof_vec_s, t_vec, b_vec),
            ):
                cutoff_100 = compute_cutoff_tradeoff_curve(
                    ids=ids_ge,
                    y_true=y_ge,
                    probs_cal=oof_cal_arm,
                    force_zero_mask=fzm_ge,
                    kept_fracs=(1.0,),
                    target_eval_n=target_eval_n,
                )
                act_q_100 = float(cutoff_100.iloc[0]["Q"])
                exp_q_100 = float(cutoff_100.iloc[0]["expected_Q"])
                q_gap_100 = abs(exp_q_100 - act_q_100)

                for sel_arm, use_t2 in (
                    ("mu_prefix", False),
                    ("theorem2_prob_derived", True),
                ):
                    ev = _evaluate_strategy_probs(
                        ids_ge=ids_ge,
                        y_ge=y_ge,
                        fzm_ge=fzm_ge,
                        oof_probs_raw=oof_raw_s,
                        oof_probs_cal=oof_cal_arm,
                        l2_probs_raw=l2_raw_s,
                        temperature_full=t_arm,
                        class_bias_full=b_arm,
                        use_theorem2_selection=use_t2,
                        target_eval_n=target_eval_n,
                        n_trials=n_trials,
                        seed=seed,
                    )
                    l1_m = ev["l1_metrics"]
                    l2_m = ev["l2_metrics"]
                    sel_score = (
                        w_l1 * float(l1_m["mean_298"])
                        + w_p10 * float(l1_m["p10_298"])
                        + w_l2 * float(l2_m["mean_298"])
                        + w_cal_ll * float(l1_m["logloss_cal"])
                    )
                    rows.append(
                        {
                            "pool_mode": p_name,
                            "n_models": n_mods,
                            "strategy": s_name,
                            "arm": f"{cal_arm} + {sel_arm}",
                            "calibration_mode": cal_arm,
                            "selection_mode": sel_arm,
                            "use_theorem2_selection": bool(use_t2),
                            "l1_mean_298": float(l1_m["mean_298"]),
                            "l1_p10_298": float(l1_m["p10_298"]),
                            "l1_binary_auc": float(l1_m["binary_auc"]),
                            "l1_logloss_cal": float(l1_m["logloss_cal"]),
                            "l1_spearman": float(l1_m["spearman_rho"]),
                            "l2_mean_298": float(l2_m["mean_298"]),
                            "l2_binary_auc": float(l2_m["binary_auc"]),
                            "actual_Q_100": act_q_100,
                            "expected_Q_100": exp_q_100,
                            "abs_exp_act_q_gap_100": float(q_gap_100),
                            "sel_score": float(sel_score),
                        }
                    )
    return rows


def run_session12_5_m5_caruana_pipeline(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    config_path: str | Path = "configs/session12_5_m5.yaml",
    *,
    eval_only: bool = False,
    out_dir: str | Path | None = None,
    allow_below_benchmark: bool = False,
) -> dict[str, Any]:
    """Execute Method-5 / Session 12.5 Vector Calibration + Prob-Derived Theorem-2 Upgrade (CPU-only, 0 GPU)."""
    t_start = time.perf_counter()
    active_cfg = cfg if cfg is not None else load_config(config_path)
    s12_5 = load_session12_5_m5_settings(active_cfg, config_path=config_path)
    seed = int(s12_5["seed"])
    set_global_determinism(seed)
    _ = profile if profile is not None else detect_hardware_profile(force_cpu=True)

    opt_cfg = dict(s12_5["optimization_s12_5_m5"])
    if not bool(opt_cfg.get("strict_nested_calibration", True)):
        raise ValueError("Method-5 / Session 12.5 requires strict_nested_calibration=True.")
    if not bool(opt_cfg.get("use_inner_oof_temp", False)):
        raise ValueError("Method-5 / Session 12.5 requires use_inner_oof_temp=True.")
    if bool(opt_cfg.get("decoupled", False)):
        raise ValueError("Method-5 / Session 12.5 requires decoupled=False (100% prob_derived).")

    opt_cfg_cv = dict(opt_cfg)
    opt_cfg_cv["collect_scalar_comparison"] = True

    artifacts_s12_5_dir = Path(out_dir) if out_dir is not None else Path(s12_5["artifacts_s12_5_dir"])
    out_dir_override = Path(out_dir) if out_dir is not None else None
    if eval_only and out_dir is None:
        log_p = artifacts_s12_5_dir / "optimization_log.json"
        if not log_p.exists():
            raise FileNotFoundError(f"eval_only=True requires existing {log_p}")

    id_threshold = int(s12_5["id_threshold"])
    s1_dir = Path(s12_5["artifacts_dir"])
    p_tr = s1_dir / "train_clean.parquet"
    p_te = s1_dir / "test_clean.parquet"
    if p_tr.exists() and p_te.exists():
        train_df = pd.read_parquet(p_tr)
        test_df = pd.read_parquet(p_te)
    else:
        raw_tr, raw_te, _ = load_raw_datasets(active_cfg)
        train_df = clean_dataframe(raw_tr, is_train=True, id_threshold=id_threshold)
        test_df = clean_dataframe(raw_te, is_train=False, id_threshold=id_threshold)

    doi_p = s1_dir / "doi_forensics_train.parquet"
    doi_train_df = pd.read_parquet(doi_p) if doi_p.exists() else None

    ge_mask = train_df["id"].to_numpy(dtype=np.int64) >= id_threshold
    train_ge_df = train_df.loc[ge_mask].reset_index(drop=True)
    ids_ge = train_ge_df["id"].to_numpy(dtype=np.int64)
    y_ge = train_ge_df["Label"].to_numpy(dtype=np.int64)
    fzm_ge = (
        (train_ge_df["is_non_paper_header"].to_numpy() == 1)
        if "is_non_paper_header" in train_ge_df.columns
        else np.zeros(len(ids_ge), dtype=bool)
    )
    test_ids = test_df["id"].to_numpy(dtype=np.int64)
    fzm_test = (
        (test_df["is_non_paper_header"].to_numpy() == 1)
        if "is_non_paper_header" in test_df.columns
        else np.zeros(len(test_ids), dtype=bool)
    )

    m5_llm_names = list(opt_cfg.get("llm_models", []) or [])
    opt_models = [str(m) for m in (opt_cfg.get("optional_models", []) or [])]
    admitted_results, admitted_records, rejected_records = filter_models_by_quality_floor(
        candidate_models=[str(m) for m in opt_cfg["candidate_models"]],
        search_dirs=s12_5["model_search_dirs"],
        quality_floor=dict(opt_cfg["quality_floor"]),
        s9_encoder_names=m5_llm_names,
        optional_models=opt_models,
    )
    admitted_map = {r.name: r for r in admitted_results}

    raw_pool_modes = opt_cfg.get("pool_modes") or {"m5_llm_full_clean": None}
    pool_members_map: dict[str, list[ModelResult]] = {}
    for p_name, m_names in raw_pool_modes.items():
        if m_names is None:
            pool_members_map[str(p_name)] = list(admitted_results)
        else:
            members = [admitted_map[str(m)] for m in m_names if str(m) in admitted_map]
            if not members:
                raise RuntimeError(f"Pool mode '{p_name}' has 0 quality-floor-admitted models.")
            pool_members_map[str(p_name)] = members

    target_eval_n = int(opt_cfg["target_eval_n"])
    n_trials = int(opt_cfg["n_sim_trials"])
    align_cfg = dict(opt_cfg["test_prior_alignment"])
    if float(align_cfg.get("delta_oof", 0.0)) != 0.0:
        raise ValueError("Method-5 / Session 12.5 requires test_prior_alignment.delta_oof == 0.0.")

    shrink_alphas = [float(a) for a in align_cfg.get("per_venue_shrink_alphas", [0.0, 0.25, 0.35])]
    n_sim_oof_shift = int(align_cfg.get("n_sim_oof_shift", 200))
    ord_venues = tuple(
        str(v)
        for v in (opt_cfg.get("ordinal_logit_meta_stacker", {}) or {}).get(
            "venues", ("cav", "kr", "lics", "lpnmr")
        )
    )
    prim_policy = dict(opt_cfg["primary_policy"])
    prim_use_t2 = bool(prim_policy.get("use_theorem2_selection", False))
    sel_weights = dict(opt_cfg.get("selection_score_weights", {}) or {}) or {
        "w_l1": 1.0,
        "w_p10": 0.50,
        "w_l2": 0.50,
        "w_cal_ll": -0.35,
    }

    pool_cv_outputs: dict[str, dict[str, Any]] = {}
    pool_prior_align: dict[str, dict[str, dict[str, Any]]] = {}

    with resource_monitor("session12_5_m5_caruana_nested_cv", _LOGGER):
        for p_name, members in pool_members_map.items():
            cv_out = evaluate_caruana_strategies_nested_cv(
                train_ge_df=train_ge_df,
                admitted_results=members,
                opt_cfg=opt_cfg_cv,
                seed=seed,
                n_trials=n_trials,
                target_eval_n=target_eval_n,
                test_df=test_df,
            )
            pool_cv_outputs[p_name] = cv_out
            pool_prior_align[p_name] = {}
            for s_name in cv_out["strategies_order"]:
                st_res = cv_out["strategy_results"][s_name]
                t_star = float(st_res["temperature_nested_oof"])
                b_star = (
                    st_res.get("class_bias_nested_oof")
                    if st_res.get("calibration_mode") == "vector_temp_bias"
                    else None
                )
                te_cal = _apply_temperature_and_bias(cv_out["test_raw"][s_name], t_star, b_star)
                pool_prior_align[p_name][s_name] = solve_per_venue_shrunk_prior_alignment(
                    train_ge_df=train_ge_df,
                    test_df=test_df,
                    oof_probs_cal=cv_out["oof_cal"][s_name],
                    test_probs_cal=te_cal,
                    venues=ord_venues,
                    shrink_alphas=shrink_alphas,
                    n_sim_oof_shift=n_sim_oof_shift,
                    bisection_lo=float(align_cfg["bisection_lo"]),
                    bisection_hi=float(align_cfg["bisection_hi"]),
                    bisection_iters=int(align_cfg["bisection_iters"]),
                    tolerance_pp=float(align_cfg["tolerance_pp"]),
                    target_eval_n=target_eval_n,
                    seed=seed,
                    run_oof_ablation=True,
                    use_theorem2_selection=prim_use_t2,
                )

        ablation_json_p = artifacts_s12_5_dir / "ablation_2x2.json"
        if eval_only and ablation_json_p.exists():
            ablation_rows = list((json.loads(ablation_json_p.read_text(encoding="utf-8"))).get("rows", []) or [])
        else:
            ablation_rows = _compute_s12_5_2x2_ablation(
                ids_ge=ids_ge,
                y_ge=y_ge,
                fzm_ge=fzm_ge,
                pool_members_map=pool_members_map,
                pool_cv_outputs=pool_cv_outputs,
                sel_weights=sel_weights,
                target_eval_n=target_eval_n,
                n_trials=n_trials,
                seed=seed,
            )

    monitor_ids = [int(x) for x in opt_cfg["cav_dnn_monitor_ids"]]
    cav_max_rank = int(prim_policy["cav_dnn_max_rank"]) if "cav_dnn_max_rank" in prim_policy else None

    policy_sel = select_primary_and_hedge_across_pools(
        ids_ge=ids_ge,
        y_ge=y_ge,
        fzm_ge=fzm_ge,
        test_df=test_df,
        fzm_test=fzm_test,
        pool_cv_outputs=pool_cv_outputs,
        pool_prior_align=pool_prior_align,
        primary_policy_cfg=prim_policy,
        hedge_policy_cfg=dict(opt_cfg["hedge_policy"]),
        benchmark_gate=dict(opt_cfg["benchmark_gate"]),
        target_eval_n=target_eval_n,
        n_trials=n_trials,
        seed=seed,
        selection_score_weights=sel_weights,
        cav_dnn_monitor_ids=monitor_ids,
        cav_dnn_max_rank=cav_max_rank,
    )

    cav_dnn_comp = compute_cav_dnn_rank_comparison(
        monitor_ids=monitor_ids,
        test_ids=test_ids,
        s9_primary_prios=policy_sel["primary"]["test_prios"],
        s9_hedge_prios=policy_sel["hedge"]["test_prios"],
        s6_hedge_path=s12_5["s6_hedge_archive_path"],
        s8_primary_path=s12_5["s8_primary_archive_path"],
        s8_hedge_path=s12_5["s8_hedge_archive_path"],
        s9_primary_path=s12_5["s9_primary_archive_path"],
        s9_hedge_path=s12_5["s9_hedge_archive_path"],
        s10_primary_path=s12_5["s10_primary_archive_path"],
        s10_hedge_path=s12_5["s10_hedge_archive_path"],
        s11_primary_path=s12_5["s11_primary_archive_path"],
        s11_hedge_path=s12_5["s11_hedge_archive_path"],
        primary_label="M5_S12_5_Primary",
        hedge_label="M5_S12_5_Hedge",
    )

    # Compute exact S12 Raw baseline SelScore and |Expected_Q - Actual_Q| at kept=100%
    artifacts_s12_dir = Path(s12_5["artifacts_s12_dir"])
    s12_raw_es_path = artifacts_s12_dir / "ensemble_summary.json"
    s12_raw_cut_path = artifacts_s12_dir / "cutoff_tradeoff.csv"
    s12_raw_sel_score = 0.0
    s12_raw_q_gap = 1.0
    if s12_raw_es_path.exists():
        s12_es = json.loads(s12_raw_es_path.read_text(encoding="utf-8"))
        np12 = s12_es["nested_primary"]
        l2_12 = s12_es["layer2_ensemble"]
        s12_raw_sel_score = (
            float(sel_weights["w_l1"]) * float(np12["mean_298"])
            + float(sel_weights["w_p10"]) * float(np12["p10_298"])
            + float(sel_weights["w_l2"]) * float(l2_12["mean_298"])
            + float(sel_weights["w_cal_ll"]) * float(np12["logloss_cal"])
        )
    s12_raw_npz_path = artifacts_s12_dir / "oof_and_test_predictions.npz"
    if s12_raw_npz_path.exists():
        with np.load(s12_raw_npz_path, allow_pickle=False) as z12:
            s12_oof_probs_cal = np.asarray(z12["nested_oof_probs_cal"], dtype=np.float64)
        s12_cut_100 = compute_cutoff_tradeoff_curve(
            ids=ids_ge,
            y_true=y_ge,
            probs_cal=s12_oof_probs_cal,
            force_zero_mask=fzm_ge,
            kept_fracs=(1.0,),
            target_eval_n=target_eval_n,
        )
        s12_raw_q_gap = abs(float(s12_cut_100.iloc[0]["expected_Q"]) - float(s12_cut_100.iloc[0]["Q"]))
    elif s12_raw_cut_path.exists():
        cdf_12 = pd.read_csv(s12_raw_cut_path)
        row_100 = cdf_12.loc[cdf_12["target_kept_frac"].idxmax()]
        s12_raw_q_gap = abs(float(row_100["expected_Q"]) - float(row_100["Q"]))

    prim_sel = policy_sel["primary"]
    prim_cv_out = pool_cv_outputs[str(prim_sel["pool_mode"])]
    prim_cal_oof = prim_cv_out["oof_cal"][str(prim_sel["strategy"])]
    cand_cut_100 = compute_cutoff_tradeoff_curve(
        ids=ids_ge,
        y_true=y_ge,
        probs_cal=prim_cal_oof,
        force_zero_mask=fzm_ge,
        kept_fracs=(1.0,),
        target_eval_n=target_eval_n,
    )
    cand_q_gap_100 = abs(float(cand_cut_100.iloc[0]["expected_Q"]) - float(cand_cut_100.iloc[0]["Q"]))
    cand_sel_score = float(prim_sel["sel_score"])
    passes_gate_cand = bool(prim_sel["passes_benchmark_gate"])
    upgrades_subs = bool(
        (passes_gate_cand or allow_below_benchmark)
        and (cand_sel_score >= s12_raw_sel_score - 1e-9)
        and (cand_q_gap_100 < s12_raw_q_gap - 1e-6)
    )

    artifacts_s12_5_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ablation_rows).to_csv(artifacts_s12_5_dir / "ablation_2x2.csv", index=False)
    (artifacts_s12_5_dir / "ablation_2x2.json").write_text(
        json.dumps({"rows": ablation_rows}, indent=2, default=str), encoding="utf-8"
    )

    s12_comp = {
        "s12_raw_sel_score": float(s12_raw_sel_score),
        "s12_raw_q_gap_100": float(s12_raw_q_gap),
        "s12_5_sel_score": float(cand_sel_score),
        "s12_5_q_gap_100": float(cand_q_gap_100),
        "delta_sel_score": float(cand_sel_score - s12_raw_sel_score),
        "delta_q_gap_100": float(cand_q_gap_100 - s12_raw_q_gap),
        "upgraded_submissions": bool(upgrades_subs),
    }

    summary = _save_multi_pool_session_artifacts(
        cfg=active_cfg,
        settings=s12_5,
        artifacts_dir=artifacts_s12_5_dir,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        admitted_results=admitted_results,
        admitted_records=admitted_records,
        rejected_records=rejected_records,
        pool_members_map=pool_members_map,
        pool_cv_outputs=pool_cv_outputs,
        pool_prior_align=pool_prior_align,
        policy_sel=policy_sel,
        cav_dnn_comp=cav_dnn_comp,
        allow_below_benchmark=allow_below_benchmark,
        out_dir_override=out_dir_override,
        session_tag="session12_5_m5",
        opt_key="optimization_s12_5_m5",
        leaderboard_filename="leaderboard_session12_5_m5.csv",
        ensemble_prefix="ENSEMBLE_M5_S12_5",
        ensemble_family="ensemble_m5_s12_5",
        finalize_submissions_override=upgrades_subs if out_dir_override is None else None,
        extra_summary_fields={
            "ablation_2x2": ablation_rows,
            "s12_baseline_comparison": s12_comp,
        },
    )
    summary["wall_seconds"] = round(time.perf_counter() - t_start, 2)
    return summary


def _print_session13_m5_summary(summary: dict[str, Any]) -> None:
    _print_multi_pool_summary(summary, session_label="Method-5 / Session 13", gate_label="Gate M5-13")
    comp = summary.get("s12_5_baseline_comparison", {}) or {}
    if comp:
        print(
            f"S13 vs S12.5 | S12.5 Primary L1={comp.get('s12_5_l1_mean_298', 0.0):.5f} "
            f"CalLL={comp.get('s12_5_cal_logloss', 0.0):.5f} L2={comp.get('s12_5_l2_mean_298', 0.0):.5f} -> "
            f"S13 Primary L1={comp.get('s13_l1_mean_298', 0.0):.5f} "
            f"CalLL={comp.get('s13_cal_logloss', 0.0):.5f} L2={comp.get('s13_l2_mean_298', 0.0):.5f}"
        )


def run_session13_m5_caruana_pipeline(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    config_path: str | Path = "configs/session13_m5.yaml",
    *,
    eval_only: bool = False,
    out_dir: str | Path | None = None,
    allow_below_benchmark: bool = False,
) -> dict[str, Any]:
    """Execute Method-5 / Session 13 Clean Anti-DC 4-Pool Meta-Ensembling, Vector Calibration & Prior Alignment."""
    t_start = time.perf_counter()
    active_cfg = cfg if cfg is not None else load_config(config_path)
    s13 = load_session13_m5_settings(active_cfg, config_path=config_path)
    seed = int(s13["seed"])
    set_global_determinism(seed)
    _ = profile if profile is not None else detect_hardware_profile(force_cpu=True)

    opt_cfg = dict(s13["optimization_s13_m5"])
    if not bool(opt_cfg.get("strict_nested_calibration", True)):
        raise ValueError("Method-5 / Session 13 requires strict_nested_calibration=True.")
    if not bool(opt_cfg.get("use_inner_oof_temp", False)):
        raise ValueError("Method-5 / Session 13 requires use_inner_oof_temp=True.")
    if bool(opt_cfg.get("decoupled", False)):
        raise ValueError("Method-5 / Session 13 requires decoupled=False (100% prob_derived).")

    prim_policy = dict(opt_cfg["primary_policy"])
    hedge_policy = dict(opt_cfg["hedge_policy"])
    if bool(prim_policy.get("use_theorem2_selection", False)) or bool(hedge_policy.get("use_theorem2_selection", False)):
        raise ValueError("Method-5 / Session 13 locks use_theorem2_selection=False (mu_prefix) on Primary and Hedge.")

    artifacts_s13_dir = Path(out_dir) if out_dir is not None else Path(s13["artifacts_s13_dir"])
    out_dir_override = Path(out_dir) if out_dir is not None else None
    if eval_only and out_dir is None:
        log_p = artifacts_s13_dir / "optimization_log.json"
        if not log_p.exists():
            raise FileNotFoundError(f"eval_only=True requires existing {log_p}")

    id_threshold = int(s13["id_threshold"])
    s1_dir = Path(s13["artifacts_dir"])
    p_tr = s1_dir / "train_clean.parquet"
    p_te = s1_dir / "test_clean.parquet"
    if p_tr.exists() and p_te.exists():
        train_df = pd.read_parquet(p_tr)
        test_df = pd.read_parquet(p_te)
    else:
        raw_tr, raw_te, _ = load_raw_datasets(active_cfg)
        train_df = clean_dataframe(raw_tr, is_train=True, id_threshold=id_threshold)
        test_df = clean_dataframe(raw_te, is_train=False, id_threshold=id_threshold)

    doi_p = s1_dir / "doi_forensics_train.parquet"
    doi_train_df = pd.read_parquet(doi_p) if doi_p.exists() else None

    ge_mask = train_df["id"].to_numpy(dtype=np.int64) >= id_threshold
    train_ge_df = train_df.loc[ge_mask].reset_index(drop=True)
    ids_ge = train_ge_df["id"].to_numpy(dtype=np.int64)
    y_ge = train_ge_df["Label"].to_numpy(dtype=np.int64)
    fzm_ge = (
        (train_ge_df["is_non_paper_header"].to_numpy() == 1)
        if "is_non_paper_header" in train_ge_df.columns
        else np.zeros(len(ids_ge), dtype=bool)
    )
    test_ids = test_df["id"].to_numpy(dtype=np.int64)
    fzm_test = (
        (test_df["is_non_paper_header"].to_numpy() == 1)
        if "is_non_paper_header" in test_df.columns
        else np.zeros(len(test_ids), dtype=bool)
    )

    s13_llm_names = [str(m) for m in (opt_cfg.get("s13_llm_models", []) or [])]
    opt_models = [str(m) for m in (opt_cfg.get("optional_models", []) or [])]
    admitted_results, admitted_records, rejected_records = filter_models_by_quality_floor(
        candidate_models=[str(m) for m in opt_cfg["candidate_models"]],
        search_dirs=s13["model_search_dirs"],
        quality_floor=dict(opt_cfg["quality_floor"]),
        s9_encoder_names=s13_llm_names,
        optional_models=opt_models,
    )
    admitted_map = {r.name: r for r in admitted_results}

    # Prevent double-counting Nemotron 1-seed and 2-seed inside the same pool
    drop_nemotron_1seed = False
    if "llm_nemotron_rerank_1b_v2_2seed" in admitted_map and "llm_nemotron_rerank_1b_v2" in admitted_map:
        auc_2s = float(admitted_map["llm_nemotron_rerank_1b_v2_2seed"].metrics_l1.get("binary_auc", 0.0))
        auc_1s = float(admitted_map["llm_nemotron_rerank_1b_v2"].metrics_l1.get("binary_auc", 0.0))
        drop_nemotron_1seed = auc_2s >= auc_1s - 1e-6

    raw_pool_modes = opt_cfg.get("pool_modes") or {"m5_s13_llm_plus_s10_clean": None}
    pool_members_map: dict[str, list[ModelResult]] = {}
    for p_name, m_names in raw_pool_modes.items():
        if m_names is None:
            members = list(admitted_results)
        else:
            members = [admitted_map[str(m)] for m in m_names if str(m) in admitted_map]
        if drop_nemotron_1seed:
            has_2s = any(r.name == "llm_nemotron_rerank_1b_v2_2seed" for r in members)
            if has_2s:
                members = [r for r in members if r.name != "llm_nemotron_rerank_1b_v2"]
        if not members:
            raise RuntimeError(f"Pool mode '{p_name}' has 0 quality-floor-admitted models.")
        pool_members_map[str(p_name)] = members

    target_eval_n = int(opt_cfg["target_eval_n"])
    n_trials = int(opt_cfg["n_sim_trials"])
    align_cfg = dict(opt_cfg["test_prior_alignment"])
    if float(align_cfg.get("delta_oof", 0.0)) != 0.0:
        raise ValueError("Method-5 / Session 13 requires test_prior_alignment.delta_oof == 0.0.")

    shrink_alphas = [float(a) for a in align_cfg.get("per_venue_shrink_alphas", [0.25, 0.35, 0.50])]
    if any(a < 0.25 - 1e-9 for a in shrink_alphas):
        raise ValueError(f"Method-5 / Session 13 requires per_venue_shrink_alphas >= 0.25, got {shrink_alphas}")
    n_sim_oof_shift = int(align_cfg.get("n_sim_oof_shift", 200))
    ord_venues = tuple(
        str(v)
        for v in (opt_cfg.get("ordinal_logit_meta_stacker", {}) or {}).get(
            "venues", ("cav", "kr", "lics", "lpnmr")
        )
    )

    pool_cv_outputs: dict[str, dict[str, Any]] = {}
    pool_prior_align: dict[str, dict[str, dict[str, Any]]] = {}

    with resource_monitor("session13_m5_caruana_nested_cv", _LOGGER):
        for p_name, members in pool_members_map.items():
            cv_out = evaluate_caruana_strategies_nested_cv(
                train_ge_df=train_ge_df,
                admitted_results=members,
                opt_cfg=opt_cfg,
                seed=seed,
                n_trials=n_trials,
                target_eval_n=target_eval_n,
                test_df=test_df,
            )
            pool_cv_outputs[p_name] = cv_out
            pool_prior_align[p_name] = {}
            for s_name in cv_out["strategies_order"]:
                st_res = cv_out["strategy_results"][s_name]
                t_star = float(st_res["temperature_nested_oof"])
                b_star = (
                    st_res.get("class_bias_nested_oof")
                    if st_res.get("calibration_mode") == "vector_temp_bias"
                    else None
                )
                te_cal = _apply_temperature_and_bias(cv_out["test_raw"][s_name], t_star, b_star)
                pool_prior_align[p_name][s_name] = solve_per_venue_shrunk_prior_alignment(
                    train_ge_df=train_ge_df,
                    test_df=test_df,
                    oof_probs_cal=cv_out["oof_cal"][s_name],
                    test_probs_cal=te_cal,
                    venues=ord_venues,
                    shrink_alphas=shrink_alphas,
                    n_sim_oof_shift=n_sim_oof_shift,
                    bisection_lo=float(align_cfg["bisection_lo"]),
                    bisection_hi=float(align_cfg["bisection_hi"]),
                    bisection_iters=int(align_cfg["bisection_iters"]),
                    tolerance_pp=float(align_cfg["tolerance_pp"]),
                    target_eval_n=target_eval_n,
                    seed=seed,
                    run_oof_ablation=True,
                    use_theorem2_selection=False,
                )

    sel_weights = dict(opt_cfg.get("selection_score_weights", {}) or {}) or {
        "w_l1": 1.0,
        "w_p10": 0.50,
        "w_l2": 0.50,
        "w_cal_ll": -0.40,
    }
    monitor_ids = [int(x) for x in opt_cfg["cav_dnn_monitor_ids"]]
    cav_max_rank = int(prim_policy["cav_dnn_max_rank"]) if "cav_dnn_max_rank" in prim_policy else None

    policy_sel = select_primary_and_hedge_across_pools(
        ids_ge=ids_ge,
        y_ge=y_ge,
        fzm_ge=fzm_ge,
        test_df=test_df,
        fzm_test=fzm_test,
        pool_cv_outputs=pool_cv_outputs,
        pool_prior_align=pool_prior_align,
        primary_policy_cfg=prim_policy,
        hedge_policy_cfg=hedge_policy,
        benchmark_gate=dict(opt_cfg["benchmark_gate"]),
        target_eval_n=target_eval_n,
        n_trials=n_trials,
        seed=seed,
        selection_score_weights=sel_weights,
        cav_dnn_monitor_ids=monitor_ids,
        cav_dnn_max_rank=cav_max_rank,
    )

    cav_dnn_comp = compute_cav_dnn_rank_comparison(
        monitor_ids=monitor_ids,
        test_ids=test_ids,
        s9_primary_prios=policy_sel["primary"]["test_prios"],
        s9_hedge_prios=policy_sel["hedge"]["test_prios"],
        s6_hedge_path=s13["s6_hedge_archive_path"],
        s8_primary_path=s13["s8_primary_archive_path"],
        s8_hedge_path=s13["s8_hedge_archive_path"],
        s9_primary_path=s13["s9_primary_archive_path"],
        s9_hedge_path=s13["s9_hedge_archive_path"],
        s10_primary_path=s13["s10_primary_archive_path"],
        s10_hedge_path=s13["s10_hedge_archive_path"],
        s11_primary_path=s13["s11_primary_archive_path"],
        s11_hedge_path=s13["s11_hedge_archive_path"],
        primary_label="M5_S13_Primary",
        hedge_label="M5_S13_Hedge",
    )

    s12_5_es_path = Path(s13["artifacts_s12_5_dir"]) / "ensemble_summary.json"
    s12_5_comp: dict[str, Any] = {}
    if s12_5_es_path.exists():
        s12_5_es = json.loads(s12_5_es_path.read_text(encoding="utf-8"))
        np12_5 = s12_5_es["nested_primary"]
        l2_12_5 = s12_5_es["layer2_ensemble"]
        prim_s13 = policy_sel["primary"]
        s12_5_comp = {
            "s12_5_l1_mean_298": float(np12_5["mean_298"]),
            "s12_5_cal_logloss": float(np12_5["logloss_cal"]),
            "s12_5_l2_mean_298": float(l2_12_5["mean_298"]),
            "s12_5_l1_auc": float(np12_5["binary_auc"]),
            "s13_l1_mean_298": float(prim_s13["l1_metrics"]["mean_298"]),
            "s13_cal_logloss": float(prim_s13["l1_metrics"]["logloss_cal"]),
            "s13_l2_mean_298": float(prim_s13["l2_metrics"]["mean_298"]),
            "s13_l1_auc": float(prim_s13["l1_metrics"]["binary_auc"]),
        }

    summary = _save_multi_pool_session_artifacts(
        cfg=active_cfg,
        settings=s13,
        artifacts_dir=artifacts_s13_dir,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        admitted_results=admitted_results,
        admitted_records=admitted_records,
        rejected_records=rejected_records,
        pool_members_map=pool_members_map,
        pool_cv_outputs=pool_cv_outputs,
        pool_prior_align=pool_prior_align,
        policy_sel=policy_sel,
        cav_dnn_comp=cav_dnn_comp,
        allow_below_benchmark=allow_below_benchmark,
        out_dir_override=out_dir_override,
        session_tag="session13_m5",
        opt_key="optimization_s13_m5",
        leaderboard_filename="leaderboard_session13_m5.csv",
        ensemble_prefix="ENSEMBLE_M5_S13",
        ensemble_family="ensemble_m5_s13",
        extra_summary_fields={"s12_5_baseline_comparison": s12_5_comp} if s12_5_comp else None,
    )
    summary["wall_seconds"] = round(time.perf_counter() - t_start, 2)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Session 9..13-M5 Caruana Ensemble & Prior Alignment Pipeline")
    parser.add_argument("--config", type=str, default="configs/session9.yaml", help="Path to session9..session13_m5 yaml")
    parser.add_argument("--eval-only", action="store_true", help="Deterministic re-evaluation mode")
    parser.add_argument("--out-dir", type=str, default=None, help="Optional artifact output directory override")
    parser.add_argument("--profile", type=str, default="auto", choices=["auto", "laptop", "desktop"])
    parser.add_argument("--force-cpu", action="store_true", help="Force CPU runtime profile")
    parser.add_argument(
        "--allow-below-benchmark",
        action="store_true",
        help="Finalize submissions/ even if benchmark_gate fails",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    force_cpu = bool(args.force_cpu or args.profile == "laptop")
    profile = detect_hardware_profile(force_cpu=force_cpu)
    cfg = load_config(args.config)
    with _resolve_path(cfg.project_root, args.config).open("r", encoding="utf-8") as fh:
        raw_yaml = yaml.safe_load(fh) or {}

    if "optimization_s13_m5" in raw_yaml:
        summary = run_session13_m5_caruana_pipeline(
            cfg=cfg,
            profile=profile,
            config_path=args.config,
            eval_only=bool(args.eval_only),
            out_dir=args.out_dir,
            allow_below_benchmark=bool(args.allow_below_benchmark),
        )
        _print_session13_m5_summary(summary)
    elif "optimization_s12_5_m5" in raw_yaml:
        summary = run_session12_5_m5_caruana_pipeline(
            cfg=cfg,
            profile=profile,
            config_path=args.config,
            eval_only=bool(args.eval_only),
            out_dir=args.out_dir,
            allow_below_benchmark=bool(args.allow_below_benchmark),
        )
        _print_session12_5_m5_summary(summary)
    elif "optimization_s12_m5" in raw_yaml:
        summary = run_session12_m5_caruana_pipeline(
            cfg=cfg,
            profile=profile,
            config_path=args.config,
            eval_only=bool(args.eval_only),
            out_dir=args.out_dir,
            allow_below_benchmark=bool(args.allow_below_benchmark),
        )
        _print_session12_m5_summary(summary)
    elif "optimization_s11" in raw_yaml:
        summary = run_session11_caruana_pipeline(
            cfg=cfg,
            profile=profile,
            config_path=args.config,
            eval_only=bool(args.eval_only),
            out_dir=args.out_dir,
            allow_below_benchmark=bool(args.allow_below_benchmark),
        )
        _print_session11_summary(summary)
    elif "optimization_s10" in raw_yaml:
        summary = run_session10_caruana_pipeline(
            cfg=cfg,
            profile=profile,
            config_path=args.config,
            eval_only=bool(args.eval_only),
            out_dir=args.out_dir,
            allow_below_benchmark=bool(args.allow_below_benchmark),
        )
        _print_session10_summary(summary)
    else:
        summary = run_session9_caruana_pipeline(
            cfg=cfg,
            profile=profile,
            config_path=args.config,
            eval_only=bool(args.eval_only),
            out_dir=args.out_dir,
            allow_below_benchmark=bool(args.allow_below_benchmark),
        )
        _print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
