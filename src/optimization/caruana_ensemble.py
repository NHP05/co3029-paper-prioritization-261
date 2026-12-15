"""Session 9 Caruana Ensemble Selection, Probs-Only Logit Stacking, Multi-Pool Evaluation & Test-Only Prior Alignment."""

from __future__ import annotations

import argparse
from dataclasses import replace as dc_replace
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
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.models.base import load_model_result, ordinal_gt_to_probs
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
    _apply_temperature_and_venue_bias,
    compute_cutoff_tradeoff_curve,
    compute_temperature_sensitivity_curve,
    fit_vector_calibration,
    fit_vector_venue_calibration,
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


def load_session15_dm_settings(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session15_dm.yaml",
) -> dict[str, Any]:
    """Load Session 15 Data Mining v8 YAML settings and resolve all paths under project_root."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    yaml_path = _resolve_path(root, config_path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Session 15 DM config YAML not found: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected dict in {yaml_path}, got {type(raw)}.")

    paths_cfg = dict(raw.get("paths", {}) or {})

    def _get_path(key: str, default: str) -> Path:
        val = raw.get(key, paths_cfg.get(key, default))
        return _resolve_path(root, val)

    model_search_dirs = [
        _get_path("models_s15_dir", "artifacts/session15_dm/models"),
        _get_path("models_s14_dir", "artifacts/session14_m5/models"),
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
        "artifacts_s14_dir": _get_path("artifacts_s14_dir", "artifacts/session14_m5"),
        "artifacts_s14_5_dir": _get_path("artifacts_s14_5_dir", "artifacts/session14_5_m5"),
        "artifacts_s15_dir": _get_path("artifacts_s15_dir", "artifacts/session15_dm"),
        "models_s15_dir": _get_path("models_s15_dir", "artifacts/session15_dm/models"),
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
        "s12_5_hedge_archive_path": _get_path(
            "s12_5_hedge_archive_path", "submissions/archive/session12_5_hedge_066293.csv"
        ),
        "s13_primary_archive_path": _get_path(
            "s13_primary_archive_path", "submissions/archive/session13_primary_066553.csv"
        ),
        "s13_hedge_archive_path": _get_path(
            "s13_hedge_archive_path", "submissions/archive/session13_hedge_066876.csv"
        ),
        "s14_primary_archive_path": _get_path(
            "s14_primary_archive_path", "submissions/archive/session14_primary_066324.csv"
        ),
        "s14_hedge_archive_path": _get_path(
            "s14_hedge_archive_path", "submissions/archive/session14_hedge_066601.csv"
        ),
        "s14_5_primary_archive_path": _get_path(
            "s14_5_primary_archive_path", "submissions/archive/session14_5_primary_066201.csv"
        ),
        "s14_5_hedge_archive_path": _get_path(
            "s14_5_hedge_archive_path", "submissions/archive/session14_5_hedge_066509.csv"
        ),
        "optimization_s15_dm": dict(raw.get("optimization_s15_dm", {}) or {}),
    }


def load_session16_dm_settings(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session16_dm.yaml",
) -> dict[str, Any]:
    """Load Session 16 Data Mining v9 YAML settings and resolve all paths under project_root."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    yaml_path = _resolve_path(root, config_path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Session 16 DM config YAML not found: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected dict in {yaml_path}, got {type(raw)}.")

    paths_cfg = dict(raw.get("paths", {}) or {})

    def _get_path(key: str, default: str) -> Path:
        val = raw.get(key, paths_cfg.get(key, default))
        return _resolve_path(root, val)

    model_search_dirs = [
        _get_path("models_s16_dir", "artifacts/session16_dm/models"),
        _get_path("models_s15_dir", "artifacts/session15_dm/models"),
        _get_path("models_s14_dir", "artifacts/session14_m5/models"),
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
        "artifacts_s10_dir": _get_path("artifacts_s10_dir", "artifacts/session10"),
        "artifacts_s13_dir": _get_path("artifacts_s13_dir", "artifacts/session13_m5"),
        "artifacts_s14_dir": _get_path("artifacts_s14_dir", "artifacts/session14_m5"),
        "artifacts_s14_5_dir": _get_path("artifacts_s14_5_dir", "artifacts/session14_5_m5"),
        "artifacts_s15_dir": _get_path("artifacts_s15_dir", "artifacts/session15_dm"),
        "artifacts_s16_dir": _get_path("artifacts_s16_dir", "artifacts/session16_dm"),
        "models_s15_dir": _get_path("models_s15_dir", "artifacts/session15_dm/models"),
        "models_s16_dir": _get_path("models_s16_dir", "artifacts/session16_dm/models"),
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
        "s12_5_hedge_archive_path": _get_path("s12_5_hedge_archive_path", "submissions/archive/session12_5_hedge_066293.csv"),
        "s13_primary_archive_path": _get_path("s13_primary_archive_path", "submissions/archive/session13_primary_066553.csv"),
        "s13_hedge_archive_path": _get_path("s13_hedge_archive_path", "submissions/archive/session13_hedge_066876.csv"),
        "s14_primary_archive_path": _get_path("s14_primary_archive_path", "submissions/archive/session14_primary_066324.csv"),
        "s14_hedge_archive_path": _get_path("s14_hedge_archive_path", "submissions/archive/session14_hedge_066601.csv"),
        "s14_5_primary_archive_path": _get_path("s14_5_primary_archive_path", "submissions/archive/session14_5_primary_066201.csv"),
        "s14_5_hedge_archive_path": _get_path("s14_5_hedge_archive_path", "submissions/archive/session14_5_hedge_066509.csv"),
        "s15_primary_archive_path": _get_path("s15_primary_archive_path", "submissions/archive/session15_primary_066302.csv"),
        "s15_hedge_archive_path": _get_path("s15_hedge_archive_path", "submissions/archive/session15_hedge_066291.csv"),
        "optimization_s16_dm": dict(raw.get("optimization_s16_dm", {}) or {}),
    }


def fit_direct_hdg298_meta_simplex(
    logits_tr: np.ndarray,
    y_tr: np.ndarray,
    ids_tr: np.ndarray,
    fzm_tr: np.ndarray,
    *,
    cal_ll_penalty: float = 0.15,
    l2_weight_reg: float = 0.02,
    n_inner_sim_trials: int = 40,
    n_restarts: int = 5,
    target_eval_n: int = 298,
    seed: int = 42,
) -> np.ndarray:
    """Optimize non-negative simplex weights w in Delta^{M-1} strictly on meta_tr maximizing
    Exact_HarmonicDCG@298 - cal_ll_penalty * NLL - l2_weight_reg * ||w||_2^2.
    """
    m_models, n_rows, _ = logits_tr.shape
    if m_models == 1:
        return np.array([1.0], dtype=np.float64)

    y_idx = np.asarray(y_tr, dtype=np.int64) - 1
    row_arange = np.arange(n_rows)
    rng = np.random.default_rng(int(seed))
    eval_n = min(int(target_eval_n), max(50, n_rows // 2))

    # Pre-sample fixed 298-paper subsets strictly inside meta_tr for low-variance deterministic objective
    sim_subsets = [
        np.sort(rng.choice(n_rows, size=eval_n, replace=False))
        for _ in range(max(10, int(n_inner_sim_trials)))
    ]

    def _eval_w(w: np.ndarray) -> float:
        w_n = np.maximum(np.asarray(w, dtype=np.float64), 0.0)
        ws = float(np.sum(w_n))
        if ws <= 1e-12:
            return 1e9
        w_n = w_n / ws
        blended_logits = np.tensordot(w_n, logits_tr, axes=(0, 0))
        probs = _softmax(blended_logits)
        nll = float(-np.mean(np.log(np.clip(probs[row_arange, y_idx], 1e-12, 1.0))))

        post = OptimalPriorityPostProcessor(target_eval_n=eval_n, decoupled=False, q_weight_kappa=1.0, use_theorem2_selection=False)
        post.temperature_ = 1.0
        post.temperature_probs_ = 1.0
        prios = post.transform(probs, force_zero_mask=fzm_tr)

        hdg_scores = [
            float(exact_competition_metric(ids_tr[sub], y_tr[sub], prios[sub]))
            for sub in sim_subsets
        ]
        mean_hdg = float(np.mean(hdg_scores))
        reg = float(l2_weight_reg) * float(np.sum(w_n ** 2))
        return -(mean_hdg - float(cal_ll_penalty) * nll - reg)

    # Evaluate individual models to build informed initializations
    indiv_losses = np.array([_eval_w(np.eye(m_models)[i]) for i in range(m_models)], dtype=np.float64)
    indiv_scores = -indiv_losses
    u_rank = (indiv_scores - float(np.mean(indiv_scores))) / (float(np.std(indiv_scores)) + 1e-6)

    inits = [
        np.zeros(m_models, dtype=np.float64),
        np.clip(u_rank * 1.2, -3.0, 3.0),
    ]
    for r_i in range(max(1, int(n_restarts) - 2)):
        inits.append(0.5 * u_rank + rng.normal(0.0, 0.7, size=m_models))

    def _obj_u(u: np.ndarray) -> float:
        u_s = u - float(np.max(u))
        w = np.exp(u_s)
        w /= float(np.sum(w))
        return _eval_w(w)

    best_u = inits[0].copy()
    best_val = _obj_u(best_u)
    for u0 in inits:
        v0 = _obj_u(u0)
        if v0 < best_val:
            best_val, best_u = v0, u0.copy()
        res = minimize(
            _obj_u,
            x0=u0,
            method="Powell",
            options={"maxiter": 18, "maxfev": 140, "ftol": 1e-4, "xtol": 1e-2},
        )
        if float(res.fun) < best_val:
            best_val = float(res.fun)
            best_u = np.asarray(res.x, dtype=np.float64)

    u_s = best_u - float(np.max(best_u))
    w_opt = np.exp(u_s)
    w_opt /= float(np.sum(w_opt))
    return w_opt


def _find_and_load_model(name: str, search_dirs: Sequence[Path]) -> tuple[ModelResult, Path]:
    for d in search_dirs:
        p_npz = d / f"{name}.npz"
        p_json = d / f"{name}.json"
        if p_npz.exists() and p_json.exists():
            return load_model_result(name, d), d
    raise FileNotFoundError(f"Model artifacts not found for '{name}' in {[str(d) for d in search_dirs]}")


def _find_model_status(name: str, search_dirs: Sequence[Path]) -> tuple[dict[str, Any] | None, Path | None]:
    for d in search_dirs:
        p = d / f"{name}_status.json"
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8")), p
            except Exception:
                return None, p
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
            "min_s14_llm_auc",
            quality_floor.get(
                "min_s13_llm_auc",
                quality_floor.get(
                    "min_m5_llm_auc",
                    quality_floor.get(
                        "min_s11_encoder_auc",
                        quality_floor.get("min_s10_encoder_auc", quality_floor.get("min_s9_encoder_auc", min_l1_auc)),
                    ),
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
    group_mask: Sequence[bool] | None = None,
    group_max_weight: float | None = None,
) -> np.ndarray:
    """Fit Caruana Forward-Backward Greedy ensemble weights on member_arrays shape (M, N, 5).

    Optional ``group_mask`` + ``group_max_weight`` enforces a hard upper bound
    ``sum(w[group_mask]) <= group_max_weight`` during initialization, forward addition,
    and backward pruning (e.g., Stage-2 weight cap <= 0.35 to prevent double counting).
    """
    m_models = member_arrays.shape[0]
    if m_models == 0:
        raise ValueError("member_arrays must contain at least one model.")
    if m_models == 1:
        return np.array([1.0], dtype=np.float64)

    g_mask = (
        np.asarray(group_mask, dtype=bool)
        if (group_mask is not None and group_max_weight is not None and len(group_mask) == m_models)
        else None
    )
    if g_mask is not None and (not np.any(g_mask) or np.all(g_mask)):
        g_mask = None
    g_cap = float(group_max_weight) if (g_mask is not None and group_max_weight is not None) else None

    def _to_probs(arr: np.ndarray) -> np.ndarray:
        return _softmax(arr) if logit_space else _normalize_probs(arr)

    single_losses = [
        (_caruana_composite_loss(_to_probs(member_arrays[i]), y_true, loss_weights), i)
        for i in range(m_models)
    ]
    single_losses.sort(key=lambda item: (item[0], item[1]))

    counts = np.zeros(m_models, dtype=np.int64)
    seen_families: set[str] = set()
    if g_mask is not None and g_cap is not None:
        for _, idx in single_losses:
            if bool(g_mask[idx]):
                continue
            fam = str(families[idx])
            if fam not in seen_families:
                counts[idx] += 1
                seen_families.add(fam)
                if len(seen_families) >= int(init_top_k_cross_family):
                    break
    else:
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
        g_cnt = int(np.sum(counts[g_mask])) if g_mask is not None else 0
        cur_comb = np.tensordot(counts.astype(np.float64), member_arrays, axes=(0, 0))
        best_loss = cur_loss
        best_idx = -1
        for i in range(m_models):
            if g_mask is not None and g_cap is not None and bool(g_mask[i]):
                if float(g_cnt + 1) / float(s_cnt + 1) > g_cap + 1e-12:
                    continue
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
            s_cnt = int(np.sum(counts))
            g_cnt = int(np.sum(counts[g_mask])) if g_mask is not None else 0
            for i in range(m_models):
                if counts[i] <= 0:
                    continue
                if g_mask is not None and g_cap is not None and (not bool(g_mask[i])):
                    if float(g_cnt) / float(s_cnt - 1) > g_cap + 1e-12:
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

    w_out = counts.astype(np.float64) / float(np.sum(counts))
    if g_mask is not None and g_cap is not None:
        g_sum = float(np.sum(w_out[g_mask]))
        if g_sum > g_cap + 1e-12:
            w_out[g_mask] *= g_cap / g_sum
            non_g = ~g_mask
            rem = 1.0 - float(np.sum(w_out[g_mask]))
            ng_sum = float(np.sum(w_out[non_g]))
            if ng_sum > 1e-12:
                w_out[non_g] *= rem / ng_sum
            else:
                w_out[non_g] = rem / float(np.sum(non_g))
    return w_out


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


class _ConstantBinaryProb:
    """Fallback binary classifier when a fold contains only one class."""

    def __init__(self, p_pos: float) -> None:
        self.p_pos = float(np.clip(p_pos, 1e-6, 1.0 - 1e-6))

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        n = len(x)
        p1 = np.full(n, self.p_pos, dtype=np.float64)
        return np.column_stack([1.0 - p1, p1])


def _fit_binary_logreg_safe(
    x: np.ndarray,
    y_bin: np.ndarray,
    *,
    c_val: float,
    seed: int,
) -> Any:
    uniq = np.unique(y_bin)
    if len(uniq) < 2:
        return _ConstantBinaryProb(float(np.mean(y_bin)) if len(y_bin) > 0 else 0.5)
    clf = LogisticRegression(C=float(c_val), max_iter=1500, random_state=int(seed))
    clf.fit(x, y_bin)
    return clf


def _cond_gt_to_4class_probs(p_gt_cond: np.ndarray) -> np.ndarray:
    """Convert conditional P(y>2|y>1), P(y>3|y>1), P(y>4|y>1) to monotonic 4-class probs {2,3,4,5}."""
    arr = np.clip(np.asarray(p_gt_cond, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    mono = np.minimum.accumulate(arr, axis=1)
    p2 = np.clip(1.0 - mono[:, 0], 1e-7, 1.0)
    p3 = np.clip(mono[:, 0] - mono[:, 1], 1e-7, 1.0)
    p4 = np.clip(mono[:, 1] - mono[:, 2], 1e-7, 1.0)
    p5 = np.clip(mono[:, 2], 1e-7, 1.0)
    out = np.column_stack([p2, p3, p4, p5])
    out /= np.sum(out, axis=1, keepdims=True)
    return out


def _combine_dual_head_probs(p_worth: np.ndarray, p_cond_4: np.ndarray) -> np.ndarray:
    """Combine binary P(y>1) and conditional P(y=k|y>1), k in {2,3,4,5}, into 5-class probabilities."""
    pw = np.clip(np.asarray(p_worth, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    pc = np.clip(np.asarray(p_cond_4, dtype=np.float64), 1e-7, 1.0)
    pc /= np.sum(pc, axis=1, keepdims=True)
    out = np.column_stack([1.0 - pw, pw[:, None] * pc])
    return _normalize_probs(out)


def _predict_dual_head_binary_plus_ordinal_stacker(
    bundle: dict[str, Any],
    x: np.ndarray,
) -> np.ndarray:
    """Predict 5-class probabilities from a fitted dual-head binary + conditional ordinal stacker."""
    x_arr = np.asarray(x, dtype=np.float64)
    p_worth = _predict_binary_pos_prob(bundle["clf_bin"], x_arr)
    p_gt_cond = np.column_stack(
        [_predict_binary_pos_prob(clf, x_arr) for clf in bundle["clfs_cond"]]
    )
    p_cond_4 = _cond_gt_to_4class_probs(p_gt_cond)
    return _combine_dual_head_probs(p_worth, p_cond_4)


def fit_dual_head_binary_plus_ordinal_stacker(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    c_grid_binary: Sequence[float],
    c_grid_cond: Sequence[float],
    seed: int,
) -> tuple[dict[str, Any], float, float, np.ndarray]:
    """Fit separate Binary L2 LogReg for P(y>1) and Conditional Ordinal L2 LogReg for P(y=k|y>1)."""
    x_arr = np.asarray(x_tr, dtype=np.float64)
    y_arr = np.asarray(y_tr, dtype=np.int64)
    y_worth_all = (y_arr > 1).astype(np.int64)
    n_rows = len(y_arr)
    skf_inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=int(seed))
    splits = list(skf_inner.split(x_arr, y_arr))

    # Head 1: Binary P(y > 1) tuned by inner 3-fold binary log-loss
    best_c_bin = float(c_grid_binary[0])
    best_bin_ll = float("inf")
    best_oof_pw = np.full(n_rows, float(np.mean(y_worth_all)), dtype=np.float64)
    for c_val in c_grid_binary:
        c_f = float(c_val)
        oof_pw = np.zeros(n_rows, dtype=np.float64)
        for itr, iva in splits:
            clf_b = _fit_binary_logreg_safe(
                x_arr[itr], y_worth_all[itr], c_val=c_f, seed=int(seed)
            )
            oof_pw[iva] = _predict_binary_pos_prob(clf_b, x_arr[iva])
        ll_b = float(log_loss(y_worth_all, np.clip(oof_pw, 1e-7, 1.0 - 1e-7), labels=[0, 1]))
        if ll_b < best_bin_ll:
            best_bin_ll = ll_b
            best_c_bin = c_f
            best_oof_pw = oof_pw

    # Head 2: Conditional Ordinal P(y > k | y > 1), k in {2, 3, 4}, trained strictly on y > 1 rows
    worth_mask_all = y_arr > 1
    best_c_cond = float(c_grid_cond[0])
    best_cond_ll = float("inf")
    best_oof_c4 = np.full((n_rows, 4), 0.25, dtype=np.float64)
    for c_val in c_grid_cond:
        c_f = float(c_val)
        oof_gt_c = np.zeros((n_rows, 3), dtype=np.float64)
        for itr, iva in splits:
            itr_w = itr[y_arr[itr] > 1]
            for t_idx, thresh in enumerate((2, 3, 4)):
                y_sub = (y_arr[itr_w] > thresh).astype(np.int64)
                clf_c = _fit_binary_logreg_safe(
                    x_arr[itr_w], y_sub, c_val=c_f, seed=int(seed) + t_idx + 1
                )
                oof_gt_c[iva, t_idx] = _predict_binary_pos_prob(clf_c, x_arr[iva])
        oof_c4 = _cond_gt_to_4class_probs(oof_gt_c)
        if np.any(worth_mask_all):
            ll_c = float(
                log_loss(
                    y_arr[worth_mask_all],
                    oof_c4[worth_mask_all],
                    labels=[2, 3, 4, 5],
                )
            )
        else:
            ll_c = float("inf")
        if ll_c < best_cond_ll:
            best_cond_ll = ll_c
            best_c_cond = c_f
            best_oof_c4 = oof_c4

    clf_bin_final = _fit_binary_logreg_safe(
        x_arr, y_worth_all, c_val=best_c_bin, seed=int(seed)
    )
    clfs_cond_final = [
        _fit_binary_logreg_safe(
            x_arr[worth_mask_all],
            (y_arr[worth_mask_all] > thresh).astype(np.int64),
            c_val=best_c_cond,
            seed=int(seed) + t_idx + 1,
        )
        for t_idx, thresh in enumerate((2, 3, 4))
    ]
    bundle = {
        "clf_bin": clf_bin_final,
        "clfs_cond": clfs_cond_final,
        "c_bin": float(best_c_bin),
        "c_cond": float(best_c_cond),
    }
    oof_5class = _combine_dual_head_probs(best_oof_pw, best_oof_c4)
    return bundle, float(best_c_bin), float(best_c_cond), oof_5class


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


def fit_lpnmr_safe_routing_nested(
    *,
    p_main_tr: np.ndarray,
    p_nonllm_tr: np.ndarray,
    y_tr: np.ndarray,
    venues_tr: Sequence[str] | np.ndarray,
    p_main_va: np.ndarray | None = None,
    p_nonllm_va: np.ndarray | None = None,
    venues_va: Sequence[str] | np.ndarray | None = None,
    p_main_l2: np.ndarray | None = None,
    p_nonllm_l2: np.ndarray | None = None,
    venues_l2: Sequence[str] | np.ndarray | None = None,
    p_main_test: np.ndarray | None = None,
    p_nonllm_test: np.ndarray | None = None,
    venues_test: Sequence[str] | np.ndarray | None = None,
    beta_grid: Sequence[float] = (0.0, 0.25, 0.50, 0.70, 0.85, 1.0),
    target_venue: str = "lpnmr",
    auc_weight: float = 0.50,
    require_auc_improve_and_nll_nonincrease: bool = True,
    max_lpnmr_nll_increase: float = 0.0,
    calibrate_branches_on_tr: bool = True,
) -> dict[str, Any]:
    """1-DOF nested logit router strictly on target_venue ('lpnmr'); leaves all other venues unchanged."""
    p_m_tr = _normalize_probs(p_main_tr)
    p_n_tr = _normalize_probs(p_nonllm_tr)
    y_arr = np.asarray(y_tr, dtype=np.int64)
    v_tok = str(target_venue).strip().lower()

    if calibrate_branches_on_tr:
        post_m = OptimalPriorityPostProcessor(target_eval_n=298, decoupled=False)
        post_m.fit_temperature(p_m_tr, y_arr)
        t_m = float(post_m.temperature_)

        post_n = OptimalPriorityPostProcessor(target_eval_n=298, decoupled=False)
        post_n.fit_temperature(p_n_tr, y_arr)
        t_n = float(post_n.temperature_)
    else:
        t_m = 1.0
        t_n = 1.0

    def _to_logits(p_arr: np.ndarray, temp: float) -> np.ndarray:
        return _probs_to_centered_logits(_apply_temperature(_normalize_probs(p_arr), temp))

    l_m_tr = _to_logits(p_m_tr, t_m)
    l_n_tr = _to_logits(p_n_tr, t_n)

    v_tr_clean = np.array([str(v).strip().lower() for v in venues_tr], dtype=object)
    tr_mask = v_tr_clean == v_tok
    betas = sorted({0.0} | {float(b) for b in beta_grid})

    best_beta = 0.0
    auc_0 = float("nan")
    nll_0 = float("nan")
    auc_best = float("nan")
    nll_best = float("nan")

    if int(np.sum(tr_mask)) >= 10:
        y_lp = y_arr[tr_mask]
        yb_lp = (y_lp > 1).astype(np.int64)
        if np.unique(yb_lp).size == 2:
            p0 = _softmax(l_m_tr[tr_mask])
            nll_0 = float(log_loss(y_lp, p0, labels=[1, 2, 3, 4, 5]))
            auc_0 = float(roc_auc_score(yb_lp, 1.0 - p0[:, 0]))
            best_obj = nll_0 - float(auc_weight) * auc_0
            auc_best, nll_best = auc_0, nll_0

            for b in betas:
                if abs(b) < 1e-12:
                    continue
                p_b = _softmax((1.0 - b) * l_m_tr[tr_mask] + b * l_n_tr[tr_mask])
                nll_b = float(log_loss(y_lp, p_b, labels=[1, 2, 3, 4, 5]))
                auc_b = float(roc_auc_score(yb_lp, 1.0 - p_b[:, 0]))
                if require_auc_improve_and_nll_nonincrease:
                    if not (
                        auc_b > auc_0 + 1e-9
                        and nll_b <= nll_0 + float(max_lpnmr_nll_increase) + 1e-9
                    ):
                        continue
                obj_b = nll_b - float(auc_weight) * auc_b
                if obj_b < best_obj - 1e-12:
                    best_obj = obj_b
                    best_beta = float(b)
                    auc_best = auc_b
                    nll_best = nll_b

    def _route(
        p_main: np.ndarray | None,
        p_nonllm: np.ndarray | None,
        venues: Sequence[str] | np.ndarray | None,
    ) -> np.ndarray | None:
        if p_main is None:
            return None
        base = _normalize_probs(p_main).copy()
        if p_nonllm is None or venues is None or abs(best_beta) < 1e-12:
            return base
        v_clean = np.array([str(v).strip().lower() for v in venues], dtype=object)
        mask = v_clean == v_tok
        if not np.any(mask):
            return base
        l_m = _to_logits(p_main, t_m)
        l_n = _to_logits(p_nonllm, t_n)
        mixed = _softmax((1.0 - best_beta) * l_m[mask] + best_beta * l_n[mask])
        base[mask] = mixed
        return base

    return {
        "beta_star": float(best_beta),
        "temp_main_tr": float(t_m),
        "temp_nonllm_tr": float(t_n),
        "tr_lpnmr_n": int(np.sum(tr_mask)),
        "tr_lpnmr_auc_before": auc_0,
        "tr_lpnmr_auc_after": auc_best,
        "tr_lpnmr_nll_before": nll_0,
        "tr_lpnmr_nll_after": nll_best,
        "tr_routed": _route(p_m_tr, p_n_tr, venues_tr),
        "va_routed": _route(p_main_va, p_nonllm_va, venues_va),
        "l2_routed": _route(p_main_l2, p_nonllm_l2, venues_l2),
        "test_routed": _route(p_main_test, p_nonllm_test, venues_test),
    }


def _fit_tri_elite_v7_simplex_weights(
    l_b1_tr: np.ndarray,
    l_b2_tr: np.ndarray,
    l_b3_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    w3_bounds: tuple[float, float] = (0.10, 0.45),
    loss_weights: dict[str, float] | None = None,
) -> np.ndarray:
    """Optimize (w1, w2, w3) on centered logits minimizing (NLL + BCE - Spearman) with w3 in w3_bounds."""
    lw = dict(loss_weights or {})
    w_nll = float(lw.get("nll", 0.55))
    w_bce = float(lw.get("bce", 0.30))
    w_sp = float(lw.get("spearman", 0.15))

    y_arr = np.asarray(y_tr, dtype=np.int64)
    y_bin = (y_arr > 1).astype(np.float64)
    y_rank = pd.Series(y_arr.astype(np.float64)).rank(method="average").to_numpy(dtype=np.float64)
    y_rank_c = y_rank - float(np.mean(y_rank))
    y_rank_norm = float(np.sqrt(np.sum(y_rank_c ** 2))) + 1e-12
    row_idx = np.arange(len(y_arr))
    y_idx = y_arr - 1

    w3_lo = max(0.0, float(w3_bounds[0]))
    w3_hi = min(1.0, float(w3_bounds[1]))
    if w3_hi < w3_lo:
        w3_lo, w3_hi = w3_hi, w3_lo

    def _eval_obj(w: np.ndarray) -> float:
        p = _softmax(w[0] * l_b1_tr + w[1] * l_b2_tr + w[2] * l_b3_tr)
        nll = float(-np.mean(np.log(np.clip(p[row_idx, y_idx], 1e-12, 1.0))))
        pw = np.clip(1.0 - p[:, 0], 1e-7, 1.0 - 1e-7)
        bce = float(-np.mean(y_bin * np.log(pw) + (1.0 - y_bin) * np.log(1.0 - pw)))
        mu = p @ _GAINS
        mu_r = pd.Series(mu).rank(method="average").to_numpy(dtype=np.float64)
        mu_rc = mu_r - float(np.mean(mu_r))
        sp = float(np.sum(mu_rc * y_rank_c) / ((float(np.sqrt(np.sum(mu_rc ** 2))) + 1e-12) * y_rank_norm))
        return w_nll * nll + w_bce * bce - w_sp * sp

    best_w = np.array([(1.0 - w3_lo) * 0.5, (1.0 - w3_lo) * 0.5, w3_lo], dtype=np.float64)
    best_obj = _eval_obj(best_w)

    w3_grid = np.linspace(w3_lo, w3_hi, 15)
    u_grid = np.linspace(0.0, 1.0, 21)
    for w3 in w3_grid:
        rem = 1.0 - float(w3)
        for u in u_grid:
            w = np.array([rem * float(u), rem * (1.0 - float(u)), float(w3)], dtype=np.float64)
            obj = _eval_obj(w)
            if obj < best_obj - 1e-12:
                best_obj = obj
                best_w = w

    def _smooth_nll_bce(w: np.ndarray) -> float:
        p = _softmax(w[0] * l_b1_tr + w[1] * l_b2_tr + w[2] * l_b3_tr)
        nll = float(-np.mean(np.log(np.clip(p[row_idx, y_idx], 1e-12, 1.0))))
        pw = np.clip(1.0 - p[:, 0], 1e-7, 1.0 - 1e-7)
        bce = float(-np.mean(y_bin * np.log(pw) + (1.0 - y_bin) * np.log(1.0 - pw)))
        return w_nll * nll + w_bce * bce

    res = minimize(
        _smooth_nll_bce,
        best_w,
        method="SLSQP",
        bounds=[(0.0, 1.0), (0.0, 1.0), (w3_lo, w3_hi)],
        constraints={
            "type": "eq",
            "fun": lambda w: float(np.sum(w) - 1.0),
            "jac": lambda w: np.ones(3, dtype=np.float64),
        },
        options={"maxiter": 150, "ftol": 1e-9},
    )
    cand = np.clip(np.asarray(res.x, dtype=np.float64), [0.0, 0.0, w3_lo], [1.0, 1.0, w3_hi])
    cand_rem = float(cand[0] + cand[1])
    if cand_rem > 1e-12:
        cand[0] = (1.0 - float(cand[2])) * (float(cand[0]) / cand_rem)
        cand[1] = (1.0 - float(cand[2])) * (float(cand[1]) / cand_rem)
    else:
        cand[0] = 0.5 * (1.0 - float(cand[2]))
        cand[1] = 0.5 * (1.0 - float(cand[2]))
    cand /= float(np.sum(cand))
    if np.isfinite(cand).all() and _eval_obj(cand) < best_obj - 1e-12:
        best_w = cand
    best_w /= float(np.sum(best_w))
    return best_w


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
    selection_gamma: float = 0.0,
) -> dict[str, Any]:
    """Evaluate L1 nested OOF and L2 Author-GroupKFold metrics strictly with decoupled=False."""
    post_eval = OptimalPriorityPostProcessor(
        target_eval_n=target_eval_n,
        decoupled=False,
        q_weight_kappa=float(q_weight_kappa),
        use_theorem2_selection=bool(use_theorem2_selection),
        selection_gamma=float(selection_gamma),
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
    lpnmr_anchor_results: Sequence[ModelResult] | None = None,
    tri_branch1_results: Sequence[ModelResult] | None = None,
    tri_branch3_results: Sequence[ModelResult] | None = None,
    sub_venues_ge: Sequence[str] | np.ndarray | None = None,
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

    dh_cfg = dict(opt_cfg.get("dual_head_binary_plus_ordinal_stacker", {}) or {})
    dh_c_grid_bin = [float(c) for c in dh_cfg.get("C_grid_binary", ord_c_grid)]
    dh_c_grid_cond = [float(c) for c in dh_cfg.get("C_grid_cond", ord_c_grid)]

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
    need_tri_v7 = "tri_calibrated_elite_plus_v7" in strategies_order
    need_hdg = "direct_hdg298_meta_simplex" in strategies_order
    hdg_cfg = dict(opt_cfg.get("direct_hdg298_meta_simplex", {}) or {})
    lpnmr_route_cfg = dict(opt_cfg.get("lpnmr_safe_routing", {}) or {})
    use_lpnmr_routing = bool(lpnmr_anchor_results is not None and lpnmr_route_cfg.get("enabled", False))
    need_dh = "dual_head_binary_plus_ordinal_stacker" in strategies_order
    need_ord = need_tri or need_dh or any(
        s in ("ordinal_logit_meta_stacker", "hybrid_caruana_ordinal_logit_50_50", "hybrid_ordinal_l2_50_50")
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

    s2_cap_raw = opt_cfg.get("stage2_weight_cap")
    s2_names_set = {str(x) for x in (opt_cfg.get("stage2_model_names", []) or [])}
    s2_mask_caruana: list[bool] | None = (
        [mn in s2_names_set for mn in model_names]
        if (s2_cap_raw is not None and len(s2_names_set) > 0)
        else None
    )
    s2_cap_val: float | None = float(s2_cap_raw) if s2_mask_caruana is not None else None

    if need_tri_v7:
        b1_list = list(tri_branch1_results) if tri_branch1_results else list(admitted_results)
        b1_probs_l1 = np.stack([_normalize_probs(r.oof_probs_l1) for r in b1_list], axis=0)
        b1_logits_l1 = np.stack([_probs_to_centered_logits(p) for p in b1_probs_l1], axis=0)
        b1_logits_l2 = np.stack([_probs_to_centered_logits(_normalize_probs(r.oof_probs_l2)) for r in b1_list], axis=0)
        b1_logits_te = np.stack([_probs_to_centered_logits(_normalize_probs(r.test_probs_l1)) for r in b1_list], axis=0)
        b1_families = [str(r.family) for r in b1_list]

        b3_list = list(tri_branch3_results) if tri_branch3_results else []
        if not b3_list:
            raise ValueError("tri_calibrated_elite_plus_v7 requires non-empty tri_branch3_results.")
        b3_logits_l1 = np.mean(
            np.stack([_probs_to_centered_logits(_normalize_probs(r.oof_probs_l1)) for r in b3_list], axis=0), axis=0
        )
        b3_probs_l1_fixed = _softmax(b3_logits_l1)
        b3_probs_l2_fixed = _softmax(
            np.mean(np.stack([_probs_to_centered_logits(_normalize_probs(r.oof_probs_l2)) for r in b3_list], axis=0), axis=0)
        )
        b3_probs_te_fixed = _softmax(
            np.mean(np.stack([_probs_to_centered_logits(_normalize_probs(r.test_probs_l1)) for r in b3_list], axis=0), axis=0)
        )
        tri_v7_cfg = dict(opt_cfg.get("tri_calibrated_elite_plus_v7", {}) or {})
        tri_v7_w3_bounds = tuple(float(x) for x in (tri_v7_cfg.get("w3_bounds", (0.10, 0.45)) or (0.10, 0.45)))
        tri_v7_loss_w = dict(tri_v7_cfg.get("loss_weights", loss_weights) or loss_weights)

    if use_lpnmr_routing:
        anc_list = list(lpnmr_anchor_results or ())
        anc_probs_l1 = np.stack([_normalize_probs(r.oof_probs_l1) for r in anc_list], axis=0)
        anc_logits_l1 = np.stack([_probs_to_centered_logits(p) for p in anc_probs_l1], axis=0)
        anc_logits_l2 = np.stack([_probs_to_centered_logits(_normalize_probs(r.oof_probs_l2)) for r in anc_list], axis=0)
        anc_logits_te = np.stack([_probs_to_centered_logits(_normalize_probs(r.test_probs_l1)) for r in anc_list], axis=0)
        anc_eq_l2 = _softmax(np.mean(anc_logits_l2, axis=0))
        anc_eq_te = _softmax(np.mean(anc_logits_te, axis=0))
        anc_x_l2 = np.hstack([anc_logits_l2[i] for i in range(len(anc_list))])
        anc_x_te = np.hstack([anc_logits_te[i] for i in range(len(anc_list))])
        lp_target_venue = str(lpnmr_route_cfg.get("target_venue", "lpnmr")).strip().lower()
        lp_beta_grid = tuple(float(b) for b in lpnmr_route_cfg.get("beta_grid", (0.0, 0.25, 0.50, 0.70, 0.85, 1.0)))
        lp_auc_weight = float(lpnmr_route_cfg.get("auc_weight", 0.50))
        lp_req_improve = bool(lpnmr_route_cfg.get("require_auc_improve_and_nll_nonincrease", True))
        lp_max_nll_inc = float(lpnmr_route_cfg.get("max_lpnmr_nll_increase", 0.0))

    n_rows = len(y_ge)
    n_test = probs_test.shape[1]
    skf = StratifiedKFold(n_splits=n_meta_folds, shuffle=True, random_state=int(seed))

    oof_raw: dict[str, np.ndarray] = {s: np.zeros((n_rows, 5), dtype=np.float64) for s in strategies_order}
    oof_cal: dict[str, np.ndarray] = {s: np.zeros((n_rows, 5), dtype=np.float64) for s in strategies_order}
    oof_raw_pre: dict[str, np.ndarray] = {s: np.zeros((n_rows, 5), dtype=np.float64) for s in strategies_order} if use_lpnmr_routing else {}
    oof_cal_pre: dict[str, np.ndarray] = {s: np.zeros((n_rows, 5), dtype=np.float64) for s in strategies_order} if use_lpnmr_routing else {}
    oof_cal_scalar: dict[str, np.ndarray] = {s: np.zeros((n_rows, 5), dtype=np.float64) for s in strategies_order}
    fold_temps: dict[str, list[float]] = {s: [] for s in strategies_order}
    fold_temps_scalar: dict[str, list[float]] = {s: [] for s in strategies_order}
    fold_biases: dict[str, list[list[float]]] = {s: [] for s in strategies_order}
    fold_bias_l2s: dict[str, list[float | None]] = {s: [] for s in strategies_order}
    fold_lpnmr_betas: dict[str, list[float]] = {s: [] for s in strategies_order} if use_lpnmr_routing else {}
    non_lpnmr_max_abs_diff = 0.0
    l2_routed_accum: dict[str, np.ndarray] = {s: np.zeros((n_rows, 5), dtype=np.float64) for s in strategies_order} if use_lpnmr_routing else {}
    test_routed_accum: dict[str, np.ndarray] = {s: np.zeros((n_test, 5), dtype=np.float64) for s in strategies_order} if use_lpnmr_routing else {}
    l2_tri_v7_accum = np.zeros((n_rows, 5), dtype=np.float64)
    test_tri_v7_accum = np.zeros((n_test, 5), dtype=np.float64)
    fold_tri_v7_weights: list[list[float]] = []
    fold_b1_w_logit: list[np.ndarray] = []

    fold_w_prob: list[np.ndarray] = []
    fold_w_logit: list[np.ndarray] = []
    fold_w_hdg: list[np.ndarray] = []
    l2_hdg_accum = np.zeros((n_rows, 5), dtype=np.float64)
    test_hdg_accum = np.zeros((n_test, 5), dtype=np.float64)
    fold_chosen_c: list[float] = []
    fold_chosen_c_ord: list[float] = []
    fold_chosen_c_dh_bin: list[float] = []
    fold_chosen_c_dh_cond: list[float] = []
    fold_chosen_c0_vg: list[float] = []
    fold_chosen_c_venue_vg: list[float] = []
    fold_tri_weights: list[list[float]] = []
    fold_hyb_ord_choices: list[str] = []
    fold_hyb_ord_ll: list[dict[str, Any]] = []

    l2_stk_accum = np.zeros((n_rows, 5), dtype=np.float64)
    test_stk_accum = np.zeros((n_test, 5), dtype=np.float64)
    l2_ord_accum = np.zeros((n_rows, 5), dtype=np.float64)
    test_ord_accum = np.zeros((n_test, 5), dtype=np.float64)
    l2_dh_accum = np.zeros((n_rows, 5), dtype=np.float64)
    test_dh_accum = np.zeros((n_test, 5), dtype=np.float64)
    l2_hyb_ord_l2_accum = np.zeros((n_rows, 5), dtype=np.float64)
    test_hyb_ord_l2_accum = np.zeros((n_test, 5), dtype=np.float64)
    l2_hyb_ord_stk_accum = np.zeros((n_rows, 5), dtype=np.float64)
    test_hyb_ord_stk_accum = np.zeros((n_test, 5), dtype=np.float64)
    l2_vg_accum = np.zeros((n_rows, 5), dtype=np.float64)
    test_vg_accum = np.zeros((n_test, 5), dtype=np.float64)
    l2_tri_accum = np.zeros((n_rows, 5), dtype=np.float64)
    test_tri_accum = np.zeros((n_test, 5), dtype=np.float64)

    x_l2_all = np.hstack([logits_l2[i] for i in range(len(admitted_results))])
    x_test_all = np.hstack([logits_test[i] for i in range(len(admitted_results))])

    if need_ord or need_vg or use_lpnmr_routing:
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
            group_mask=s2_mask_caruana,
            group_max_weight=s2_cap_val,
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
            group_mask=s2_mask_caruana,
            group_max_weight=s2_cap_val,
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

            if "hybrid_ordinal_l2_50_50" in strategies_order:
                # E2. hybrid_ordinal_l2_50_50 (50/50 centered-logit blend strictly inside outer meta-fold)
                tr_hol2 = _softmax(
                    0.50 * _probs_to_centered_logits(tr_ord_temp) + 0.50 * _probs_to_centered_logits(tr_stk_temp)
                )
                va_hol2 = _softmax(
                    0.50 * _probs_to_centered_logits(va_ord) + 0.50 * _probs_to_centered_logits(va_stk)
                )
                l2_hol2_fold = _softmax(
                    0.50 * _probs_to_centered_logits(l2_ord_fold) + 0.50 * _probs_to_centered_logits(l2_stk_fold)
                )
                te_hol2_fold = _softmax(
                    0.50 * _probs_to_centered_logits(test_ord_fold) + 0.50 * _probs_to_centered_logits(test_stk_fold)
                )
                l2_hyb_ord_l2_accum += l2_hol2_fold / float(n_meta_folds)
                test_hyb_ord_l2_accum += te_hol2_fold / float(n_meta_folds)
                fold_preds["hybrid_ordinal_l2_50_50"] = (tr_hol2, va_hol2)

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

        if need_dh:
            dh_bundle, best_c_db, best_c_dc, tr_dh_oof = fit_dual_head_binary_plus_ordinal_stacker(
                x_ord_ge[meta_tr],
                y_ge[meta_tr],
                c_grid_binary=dh_c_grid_bin,
                c_grid_cond=dh_c_grid_cond,
                seed=int(seed) + 300 + fold_idx,
            )
            fold_chosen_c_dh_bin.append(best_c_db)
            fold_chosen_c_dh_cond.append(best_c_dc)
            tr_dh_in = _predict_dual_head_binary_plus_ordinal_stacker(dh_bundle, x_ord_ge[meta_tr])
            tr_dh_temp = tr_dh_oof if use_inner_oof_temp else tr_dh_in
            va_dh = _predict_dual_head_binary_plus_ordinal_stacker(dh_bundle, x_ord_ge[meta_va])
            l2_dh_fold = _predict_dual_head_binary_plus_ordinal_stacker(dh_bundle, x_ord_l2)
            test_dh_fold = _predict_dual_head_binary_plus_ordinal_stacker(dh_bundle, x_ord_test)
            l2_dh_accum += l2_dh_fold / float(n_meta_folds)
            test_dh_accum += test_dh_fold / float(n_meta_folds)
            fold_preds["dual_head_binary_plus_ordinal_stacker"] = (tr_dh_temp, va_dh)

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

        l2_cl_fold_cur = _softmax(np.tensordot(w_cl, logits_l2, axes=(0, 0)))
        te_cl_fold_cur = _softmax(np.tensordot(w_cl, logits_test, axes=(0, 0)))
        fold_l2_map: dict[str, np.ndarray] = {
            "caruana_prob_blend": _normalize_probs(np.tensordot(w_cp, probs_l2, axes=(0, 0))),
            "caruana_logit_geom_blend": l2_cl_fold_cur,
            "l2_logit_stacker_probs_only": l2_stk_fold,
            "hybrid_caruana_logit_50_50": _normalize_probs(0.50 * l2_cl_fold_cur + 0.50 * l2_stk_fold),
            "hybrid_caruana_l2_logit_50_50": _normalize_probs(0.50 * l2_cl_fold_cur + 0.50 * l2_stk_fold),
        }
        fold_te_map: dict[str, np.ndarray] = {
            "caruana_prob_blend": _normalize_probs(np.tensordot(w_cp, probs_test, axes=(0, 0))),
            "caruana_logit_geom_blend": te_cl_fold_cur,
            "l2_logit_stacker_probs_only": test_stk_fold,
            "hybrid_caruana_logit_50_50": _normalize_probs(0.50 * te_cl_fold_cur + 0.50 * test_stk_fold),
            "hybrid_caruana_l2_logit_50_50": _normalize_probs(0.50 * te_cl_fold_cur + 0.50 * test_stk_fold),
        }
        if need_ord:
            fold_l2_map["ordinal_logit_meta_stacker"] = l2_ord_fold
            fold_te_map["ordinal_logit_meta_stacker"] = test_ord_fold
            if "hybrid_ordinal_l2_50_50" in strategies_order:
                fold_l2_map["hybrid_ordinal_l2_50_50"] = l2_hol2_fold
                fold_te_map["hybrid_ordinal_l2_50_50"] = te_hol2_fold
            if "hybrid_caruana_ordinal_logit_50_50" in strategies_order:
                fold_l2_map["hybrid_caruana_ordinal_logit_50_50"] = _normalize_probs(
                    0.50 * l2_cl_fold_cur + 0.50 * chosen_l2_fold
                )
                fold_te_map["hybrid_caruana_ordinal_logit_50_50"] = _normalize_probs(
                    0.50 * te_cl_fold_cur + 0.50 * chosen_test_fold
                )
        if need_dh:
            fold_l2_map["dual_head_binary_plus_ordinal_stacker"] = l2_dh_fold
            fold_te_map["dual_head_binary_plus_ordinal_stacker"] = test_dh_fold

        if need_tri_v7:
            skf_in_tri = StratifiedKFold(n_splits=3, shuffle=True, random_state=int(seed) + fold_idx)
            tr_b1_oof = np.zeros((len(meta_tr), 5), dtype=np.float64)
            for itr_rel, iva_rel in skf_in_tri.split(np.zeros(len(meta_tr)), y_ge[meta_tr]):
                w_b1_in = fit_caruana_weights(
                    b1_logits_l1[:, meta_tr[itr_rel]],
                    b1_families,
                    y_ge[meta_tr[itr_rel]],
                    n_steps=n_steps,
                    init_top_k_cross_family=init_top_k,
                    do_backward_prune=do_prune,
                    loss_weights=loss_weights,
                    logit_space=True,
                )
                tr_b1_oof[iva_rel] = _softmax(np.tensordot(w_b1_in, b1_logits_l1[:, meta_tr[iva_rel]], axes=(0, 0)))
            w_b1_full = fit_caruana_weights(
                b1_logits_l1[:, meta_tr],
                b1_families,
                y_ge[meta_tr],
                n_steps=n_steps,
                init_top_k_cross_family=init_top_k,
                do_backward_prune=do_prune,
                loss_weights=loss_weights,
                logit_space=True,
            )
            fold_b1_w_logit.append(w_b1_full)
            va_b1 = _softmax(np.tensordot(w_b1_full, b1_logits_l1[:, meta_va], axes=(0, 0)))
            l2_b1 = _softmax(np.tensordot(w_b1_full, b1_logits_l2, axes=(0, 0)))
            te_b1 = _softmax(np.tensordot(w_b1_full, b1_logits_te, axes=(0, 0)))

            tr_b3_in = b3_probs_l1_fixed[meta_tr]
            va_b3 = b3_probs_l1_fixed[meta_va]

            def _cal_to_logits(tr_arr: np.ndarray, *others: np.ndarray) -> tuple[np.ndarray, ...]:
                pt = OptimalPriorityPostProcessor(target_eval_n=298, decoupled=False)
                pt.fit_temperature(tr_arr, y_ge[meta_tr])
                t_b = float(pt.temperature_)
                return tuple(_probs_to_centered_logits(_apply_temperature(a, t_b)) for a in (tr_arr, *others))

            lb1_tr, lb1_va, lb1_l2, lb1_te = _cal_to_logits(tr_b1_oof, va_b1, l2_b1, te_b1)
            lb2_tr, lb2_va, lb2_l2, lb2_te = _cal_to_logits(tr_stk_temp, va_stk, l2_stk_fold, test_stk_fold)
            lb3_tr, lb3_va, lb3_l2, lb3_te = _cal_to_logits(tr_b3_in, va_b3, b3_probs_l2_fixed, b3_probs_te_fixed)

            w_tv7 = _fit_tri_elite_v7_simplex_weights(
                lb1_tr, lb2_tr, lb3_tr, y_ge[meta_tr], w3_bounds=tri_v7_w3_bounds, loss_weights=tri_v7_loss_w
            )
            fold_tri_v7_weights.append([float(x) for x in w_tv7])
            tr_tv7 = _softmax(w_tv7[0] * lb1_tr + w_tv7[1] * lb2_tr + w_tv7[2] * lb3_tr)
            va_tv7 = _softmax(w_tv7[0] * lb1_va + w_tv7[1] * lb2_va + w_tv7[2] * lb3_va)
            l2_tv7 = _softmax(w_tv7[0] * lb1_l2 + w_tv7[1] * lb2_l2 + w_tv7[2] * lb3_l2)
            te_tv7 = _softmax(w_tv7[0] * lb1_te + w_tv7[1] * lb2_te + w_tv7[2] * lb3_te)
            l2_tri_v7_accum += l2_tv7 / float(n_meta_folds)
            test_tri_v7_accum += te_tv7 / float(n_meta_folds)
            fold_preds["tri_calibrated_elite_plus_v7"] = (tr_tv7, va_tv7)
            fold_l2_map["tri_calibrated_elite_plus_v7"] = l2_tv7
            fold_te_map["tri_calibrated_elite_plus_v7"] = te_tv7

        if need_hdg:
            w_hdg = fit_direct_hdg298_meta_simplex(
                logits_l1[:, meta_tr],
                y_ge[meta_tr],
                ids_ge[meta_tr],
                fzm_ge[meta_tr],
                cal_ll_penalty=float(hdg_cfg.get("cal_ll_penalty", 0.15)),
                l2_weight_reg=float(hdg_cfg.get("l2_weight_reg", 0.02)),
                n_inner_sim_trials=int(hdg_cfg.get("n_inner_sim_trials", 40)),
                n_restarts=int(hdg_cfg.get("n_restarts", 5)),
                target_eval_n=target_eval_n,
                seed=int(seed) + 700 + fold_idx,
            )
            fold_w_hdg.append(w_hdg)
            tr_hdg = _softmax(np.tensordot(w_hdg, logits_l1[:, meta_tr], axes=(0, 0)))
            va_hdg = _softmax(np.tensordot(w_hdg, logits_l1[:, meta_va], axes=(0, 0)))
            l2_hdg_f = _softmax(np.tensordot(w_hdg, logits_l2, axes=(0, 0)))
            te_hdg_f = _softmax(np.tensordot(w_hdg, logits_test, axes=(0, 0)))
            l2_hdg_accum += l2_hdg_f / float(n_meta_folds)
            test_hdg_accum += te_hdg_f / float(n_meta_folds)
            fold_preds["direct_hdg298_meta_simplex"] = (tr_hdg, va_hdg)
            fold_l2_map["direct_hdg298_meta_simplex"] = l2_hdg_f
            fold_te_map["direct_hdg298_meta_simplex"] = te_hdg_f

        if use_lpnmr_routing:
            clf_anc_stk, _, tr_anc_oof = fit_l2_logit_stacker_probs_only(
                anc_logits_l1[:, meta_tr],
                y_ge[meta_tr],
                c_grid=c_grid,
                seed=int(seed) + 500 + fold_idx,
                return_inner_oof=True,
            )
            anc_x_tr = np.hstack([anc_logits_l1[i, meta_tr] for i in range(len(anc_list))])
            anc_x_va = np.hstack([anc_logits_l1[i, meta_va] for i in range(len(anc_list))])
            anc_eq_tr = _softmax(np.mean(anc_logits_l1[:, meta_tr], axis=0))
            anc_eq_va = _softmax(np.mean(anc_logits_l1[:, meta_va], axis=0))
            anc_stk_va = _normalize_probs(clf_anc_stk.predict_proba(anc_x_va))
            anc_stk_l2 = _normalize_probs(clf_anc_stk.predict_proba(anc_x_l2))
            anc_stk_te = _normalize_probs(clf_anc_stk.predict_proba(anc_x_te))
            _ = anc_x_tr
            p_anc_tr = _softmax(0.50 * _probs_to_centered_logits(anc_eq_tr) + 0.50 * _probs_to_centered_logits(tr_anc_oof))
            p_anc_va = _softmax(0.50 * _probs_to_centered_logits(anc_eq_va) + 0.50 * _probs_to_centered_logits(anc_stk_va))
            p_anc_l2 = _softmax(0.50 * _probs_to_centered_logits(anc_eq_l2) + 0.50 * _probs_to_centered_logits(anc_stk_l2))
            p_anc_te = _softmax(0.50 * _probs_to_centered_logits(anc_eq_te) + 0.50 * _probs_to_centered_logits(anc_stk_te))
            va_non_lp_mask = np.array([str(v).strip().lower() != lp_target_venue for v in venues_ge[meta_va]], dtype=bool)

        for s_name in strategies_order:
            tr_p, va_p = fold_preds[s_name]
            if use_lpnmr_routing:
                oof_raw_pre[s_name][meta_va] = va_p
                t_pre, b_pre, _ = _fit_calibration_inner_oof(
                    tr_p,
                    y_ge[meta_tr],
                    calibration_mode=calibration_mode,
                    bias_l2_grid=bias_l2_grid,
                    n_inner_folds=n_meta_folds,
                    seed=int(seed) + len(fold_temps[s_name]),
                )
                oof_cal_pre[s_name][meta_va] = _apply_temperature_and_bias(
                    va_p, float(t_pre), b_pre if calibration_mode == "vector_temp_bias" else None
                )
                rt = fit_lpnmr_safe_routing_nested(
                    p_main_tr=tr_p,
                    p_nonllm_tr=p_anc_tr,
                    y_tr=y_ge[meta_tr],
                    venues_tr=venues_ge[meta_tr],
                    p_main_va=va_p,
                    p_nonllm_va=p_anc_va,
                    venues_va=venues_ge[meta_va],
                    p_main_l2=fold_l2_map[s_name],
                    p_nonllm_l2=p_anc_l2,
                    venues_l2=venues_ge,
                    p_main_test=fold_te_map[s_name],
                    p_nonllm_test=p_anc_te,
                    venues_test=venues_test,
                    beta_grid=lp_beta_grid,
                    target_venue=lp_target_venue,
                    auc_weight=lp_auc_weight,
                    require_auc_improve_and_nll_nonincrease=lp_req_improve,
                    max_lpnmr_nll_increase=lp_max_nll_inc,
                    calibrate_branches_on_tr=True,
                )
                tr_p_eff = rt["tr_routed"]
                va_p_eff = rt["va_routed"]
                if np.any(va_non_lp_mask):
                    non_lpnmr_max_abs_diff = max(
                        non_lpnmr_max_abs_diff,
                        float(np.max(np.abs(va_p_eff[va_non_lp_mask] - _normalize_probs(va_p)[va_non_lp_mask]))),
                    )
                fold_lpnmr_betas[s_name].append(float(rt["beta_star"]))
                l2_routed_accum[s_name] += rt["l2_routed"] / float(n_meta_folds)
                test_routed_accum[s_name] += rt["test_routed"] / float(n_meta_folds)
            else:
                tr_p_eff, va_p_eff = tr_p, va_p

            oof_raw[s_name][meta_va] = va_p_eff
            t_f, b_f, l2_f = _fit_calibration_inner_oof(
                tr_p_eff,
                y_ge[meta_tr],
                calibration_mode=calibration_mode,
                bias_l2_grid=bias_l2_grid,
                n_inner_folds=n_meta_folds,
                seed=int(seed) + len(fold_temps[s_name]),
            )
            fold_temps[s_name].append(float(t_f))
            fold_biases[s_name].append([float(x) for x in b_f])
            fold_bias_l2s[s_name].append(l2_f)
            oof_cal[s_name][meta_va] = _apply_temperature_and_bias(va_p_eff, float(t_f), b_f if calibration_mode == "vector_temp_bias" else None)
            if collect_scalar_comp:
                t_sc, _, _ = _fit_calibration_inner_oof(
                    tr_p_eff, y_ge[meta_tr], calibration_mode="scalar_temp"
                )
                fold_temps_scalar[s_name].append(float(t_sc))
                oof_cal_scalar[s_name][meta_va] = _apply_temperature(va_p_eff, float(t_sc))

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
        if "hybrid_ordinal_l2_50_50" in strategies_order:
            l2_raw["hybrid_ordinal_l2_50_50"] = _normalize_probs(l2_hyb_ord_l2_accum)
            test_raw["hybrid_ordinal_l2_50_50"] = _normalize_probs(test_hyb_ord_l2_accum)
        if "hybrid_caruana_ordinal_logit_50_50" in strategies_order:
            l2_raw["hybrid_caruana_ordinal_logit_50_50"] = _normalize_probs(
                0.50 * l2_raw["caruana_logit_geom_blend"] + 0.50 * _normalize_probs(l2_hyb_ord_stk_accum)
            )
            test_raw["hybrid_caruana_ordinal_logit_50_50"] = _normalize_probs(
                0.50 * test_raw["caruana_logit_geom_blend"] + 0.50 * _normalize_probs(test_hyb_ord_stk_accum)
            )

    if need_dh:
        l2_raw["dual_head_binary_plus_ordinal_stacker"] = _normalize_probs(l2_dh_accum)
        test_raw["dual_head_binary_plus_ordinal_stacker"] = _normalize_probs(test_dh_accum)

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

    if need_tri_v7:
        l2_raw["tri_calibrated_elite_plus_v7"] = _normalize_probs(l2_tri_v7_accum)
        test_raw["tri_calibrated_elite_plus_v7"] = _normalize_probs(test_tri_v7_accum)

    if need_hdg:
        l2_raw["direct_hdg298_meta_simplex"] = _normalize_probs(l2_hdg_accum)
        test_raw["direct_hdg298_meta_simplex"] = _normalize_probs(test_hdg_accum)

    if use_lpnmr_routing:
        for s_name in strategies_order:
            l2_raw[s_name] = _normalize_probs(l2_routed_accum[s_name])
            test_raw[s_name] = _normalize_probs(test_routed_accum[s_name])

    routing_audit: dict[str, dict[str, Any]] = {}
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
        lpnmr_auc_post = float("nan")
        if sub_venues_ge is not None and len(venues_ge) == n_rows:
            sv_post = _compute_canonical_subvenue_aucs(
                y_ge, np.clip(1.0 - oof_cal[s_name][:, 0], 0.0, 1.0), sub_venues_ge, venues_ge
            )
            lpnmr_auc_post = float(sv_post["lpnmr_main"])
        if use_lpnmr_routing:
            sv_pre = (
                _compute_canonical_subvenue_aucs(
                    y_ge, np.clip(1.0 - oof_cal_pre[s_name][:, 0], 0.0, 1.0), sub_venues_ge, venues_ge
                )
                if sub_venues_ge is not None
                else {"overall": float("nan"), "lpnmr_main": float("nan"), "lics_main": float("nan"), "cav_main": float("nan"), "kr_main": float("nan")}
            )
            diag_pre = _classification_and_rank_stats(y_ge, oof_raw_pre[s_name], oof_cal_pre[s_name])
            routing_audit[s_name] = {
                "fold_betas": list(fold_lpnmr_betas[s_name]),
                "mean_beta": float(np.mean(fold_lpnmr_betas[s_name])),
                "non_lpnmr_max_abs_diff": float(non_lpnmr_max_abs_diff),
                "before_lpnmr_main_auc": float(sv_pre["lpnmr_main"]),
                "after_lpnmr_main_auc": float(lpnmr_auc_post),
                "delta_lpnmr_main_auc": float(lpnmr_auc_post - float(sv_pre["lpnmr_main"])),
                "before_overall_auc": float(diag_pre["binary_auc"]),
                "after_overall_auc": float(l1_m["binary_auc"]),
                "before_cal_logloss": float(diag_pre["logloss_cal"]),
                "after_cal_logloss": float(l1_m["logloss_cal"]),
            }
        passes_gate = (
            float(l1_m["mean_298"]) >= float(gate_cfg["min_l1_mean_298"])
            and float(l1_m["logloss_cal"]) <= float(gate_cfg["max_cal_logloss"])
            and float(l2_m["mean_298"]) >= float(gate_cfg.get("min_l2_mean_298", 0.0))
            and float(l1_m["binary_auc"]) >= float(gate_cfg.get("min_l1_auc", 0.0))
            and (np.isnan(lpnmr_auc_post) or lpnmr_auc_post >= float(gate_cfg.get("min_lpnmr_main_auc", 0.0)))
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
        if not np.isnan(lpnmr_auc_post):
            rec["lpnmr_main_auc"] = float(lpnmr_auc_post)
        if s_name == "tri_calibrated_elite_plus_v7":
            rec["fold_tri_v7_weights"] = [list(w) for w in fold_tri_v7_weights]
            rec["mean_tri_v7_weights"] = [float(x) for x in np.mean(fold_tri_v7_weights, axis=0)]
        if use_lpnmr_routing:
            rec["lpnmr_routing"] = routing_audit[s_name]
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
    if need_tri_v7 and fold_tri_v7_weights:
        tv7_w_mean = np.mean(fold_tri_v7_weights, axis=0)
        b1_w_mean = np.mean(fold_b1_w_logit, axis=0)
        b1_name_map = {str(r.name): float(b1_w_mean[i]) for i, r in enumerate(b1_list)}
        b3_name_set = {str(r.name) for r in b3_list}
        tv7_vec = np.zeros(len(admitted_results), dtype=np.float64)
        for i, nm in enumerate(model_names):
            tv7_vec[i] = (
                float(tv7_w_mean[0]) * b1_name_map.get(nm, 0.0)
                + float(tv7_w_mean[1]) * float(w_uniform[i])
                + float(tv7_w_mean[2]) * ((1.0 / float(max(1, len(b3_name_set)))) if nm in b3_name_set else 0.0)
            )
        tv7_sum = float(np.sum(tv7_vec))
        if tv7_sum > 0.0:
            tv7_vec /= tv7_sum
    else:
        tv7_vec = w_uniform
    strategy_weights = {
        "caruana_prob_blend": w_prob_mean,
        "caruana_logit_geom_blend": w_logit_mean,
        "hybrid_caruana_logit_50_50": 0.5 * w_logit_mean + 0.5 * w_uniform,
        "hybrid_caruana_l2_logit_50_50": 0.5 * w_logit_mean + 0.5 * w_uniform,
        "l2_logit_stacker_probs_only": w_uniform,
        "ordinal_logit_meta_stacker": w_uniform,
        "dual_head_binary_plus_ordinal_stacker": w_uniform,
        "hybrid_ordinal_l2_50_50": w_uniform,
        "hybrid_caruana_ordinal_logit_50_50": 0.5 * w_logit_mean + 0.5 * w_uniform,
        "venue_gated_logit_stacker": w_uniform,
        "hybrid_caruana_venue_gated_50_50": 0.5 * w_logit_mean + 0.5 * w_uniform,
        "tri_meta_calibrated_blend": float(tri_w_mean[0]) * w_logit_mean + (1.0 - float(tri_w_mean[0])) * w_uniform,
        "tri_calibrated_elite_plus_v7": tv7_vec,
        "direct_hdg298_meta_simplex": (np.mean(fold_w_hdg, axis=0) if fold_w_hdg else w_uniform),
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
        "fold_chosen_c_dh_bin": fold_chosen_c_dh_bin,
        "fold_chosen_c_dh_cond": fold_chosen_c_dh_cond,
        "fold_chosen_c0_vg": fold_chosen_c0_vg,
        "fold_chosen_c_venue_vg": fold_chosen_c_venue_vg,
        "fold_tri_weights": fold_tri_weights,
        "fold_tri_v7_weights": fold_tri_v7_weights,
        "lpnmr_routing_audit": routing_audit,
        "fold_hybrid_ord_choices": fold_hyb_ord_choices,
        "fold_hybrid_ord_ll": fold_hyb_ord_ll,
        "oof_raw": oof_raw,
        "oof_cal": oof_cal,
        "oof_raw_pre_routing": oof_raw_pre,
        "oof_cal_pre_routing": oof_cal_pre,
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
    venues_ge: Sequence[str] | np.ndarray | None = None,
    sub_venues_ge: Sequence[str] | np.ndarray | None = None,
    selection_gamma_map: dict[tuple[str, str], float] | None = None,
) -> dict[str, Any]:
    """Select Primary (pool_mode, strategy, kappa) passing benchmark_gate and a diverse Hedge."""
    if bool(primary_policy_cfg.get("decoupled", False)) or bool(hedge_policy_cfg.get("decoupled", False)):
        raise ValueError("Session 9 requires decoupled=False (prob_derived) for both Primary and Hedge.")

    min_l1_gate = float(benchmark_gate["min_l1_mean_298"])
    max_ll_gate = float(benchmark_gate["max_cal_logloss"])
    min_l2_gate = float(benchmark_gate.get("min_l2_mean_298", 0.0))
    min_l2_true_gate = float(benchmark_gate.get("min_l2_true_mean_298", 0.0))
    min_l1_auc_gate = float(benchmark_gate.get("min_l1_auc", 0.0))
    min_lpnmr_auc_gate = float(benchmark_gate.get("min_lpnmr_main_auc", 0.0))
    prim_kappas = [float(k) for k in primary_policy_cfg["kappa_grid"]]
    hedge_deltas = [float(d) for d in hedge_policy_cfg["kappa_delta_grid"]]
    test_ids = test_df["id"].to_numpy(dtype=np.int64)
    monitor_ids_list = [int(x) for x in cav_dnn_monitor_ids] if cav_dnn_monitor_ids else []
    use_sel_weights = selection_score_weights is not None
    use_l2_true_sel = bool((selection_score_weights or {}).get("use_l2_true", False))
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
    prim_allowed_pools = (
        {str(x) for x in primary_policy_cfg["allowed_pools"]}
        if primary_policy_cfg.get("allowed_pools")
        else None
    )
    prim_cands: list[dict[str, Any]] = []
    for pool_name, cv_out in pool_cv_outputs.items():
        if prim_allowed_pools is not None and pool_name not in prim_allowed_pools:
            continue
        for s_name in cv_out["strategies_order"]:
            st = cv_out["strategy_results"][s_name]
            t_star = float(st["temperature_nested_oof"])
            b_star = st.get("class_bias_nested_oof") if st.get("calibration_mode") == "vector_temp_bias" else None
            cal_ll = float(st["l1_metrics"]["logloss_cal"])
            pa = pool_prior_align[pool_name][s_name]
            sel_gamma = (
                float(selection_gamma_map.get((pool_name, s_name), 0.0))
                if (selection_gamma_map is not None and bool(primary_policy_cfg.get("use_gamma_linear_selection", False)))
                else 0.0
            )
            for k_val in prim_kappas:
                post_t = OptimalPriorityPostProcessor(
                    target_eval_n=target_eval_n,
                    decoupled=False,
                    q_weight_kappa=k_val,
                    use_theorem2_selection=prim_use_t2,
                    selection_gamma=sel_gamma,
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
                    selection_gamma=sel_gamma,
                    target_eval_n=target_eval_n,
                    n_trials=n_trials,
                    seed=seed,
                    q_weight_kappa=k_val,
                )
                l1_m = ev["l1_metrics"]
                l2_m = ev["l2_metrics"]
                l2_true_m_val = float(l2_m["mean_298"])
                if "l2_true_raw" in cv_out and s_name in cv_out["l2_true_raw"] and (use_l2_true_sel or min_l2_true_gate > 0.0):
                    ev_l2t = _evaluate_strategy_probs(
                        ids_ge=ids_ge,
                        y_ge=y_ge,
                        fzm_ge=fzm_ge,
                        oof_probs_raw=cv_out["oof_raw"][s_name],
                        oof_probs_cal=cv_out["oof_cal"][s_name],
                        l2_probs_raw=cv_out["l2_true_raw"][s_name],
                        temperature_full=t_star,
                        class_bias_full=b_star,
                        use_theorem2_selection=prim_use_t2,
                        selection_gamma=sel_gamma,
                        target_eval_n=target_eval_n,
                        n_trials=n_trials,
                        seed=seed,
                        q_weight_kappa=k_val,
                    )
                    l2_true_m_val = float(ev_l2t["l2_metrics"]["mean_298"])
                cav_max_rk = _compute_cav_dnn_max_rank(t_prios) if cav_dnn_max_rank is not None else None
                passes_cav_dnn = (
                    True if (cav_dnn_max_rank is None or cav_max_rk is None) else (cav_max_rk <= int(cav_dnn_max_rank))
                )
                lpnmr_main_auc = (
                    float(
                        _compute_canonical_subvenue_aucs(
                            y_ge,
                            np.clip(1.0 - cv_out["oof_cal"][s_name][:, 0], 0.0, 1.0),
                            sub_venues_ge,
                            venues_ge,
                        )["lpnmr_main"]
                    )
                    if venues_ge is not None
                    else float(st.get("lpnmr_main_auc", 1.0))
                )
                passes_lpnmr_auc = bool(min_lpnmr_auc_gate <= 0.0 or lpnmr_main_auc >= min_lpnmr_auc_gate)
                passes_l2_true_gate = bool(min_l2_true_gate <= 0.0 or l2_true_m_val >= min_l2_true_gate)
                passes_gate = (
                    float(l1_m["mean_298"]) >= min_l1_gate
                    and cal_ll <= max_ll_gate
                    and float(l2_m["mean_298"]) >= min_l2_gate
                    and passes_l2_true_gate
                    and float(l1_m["binary_auc"]) >= min_l1_auc_gate
                    and passes_lpnmr_auc
                    and passes_cav_dnn
                )
                l2_for_sel = l2_true_m_val if use_l2_true_sel else float(l2_m["mean_298"])
                sel_score = (
                    w_l1 * float(l1_m["mean_298"])
                    + w_p10 * float(l1_m["p10_298"])
                    + w_l2 * l2_for_sel
                    + w_cal_ll * cal_ll
                    if use_sel_weights
                    else float(l1_m["mean_298"])
                )
                prim_cands.append(
                    {
                        "pool_mode": pool_name,
                        "strategy": s_name,
                        "kappa": k_val,
                        "selection_gamma": float(sel_gamma),
                        "decoupled": False,
                        "use_theorem2_selection": prim_use_t2,
                        "passes_benchmark_gate": bool(passes_gate),
                        "meets_cal_ll": bool(cal_ll <= max_ll_gate),
                        "passes_cav_dnn": bool(passes_cav_dnn),
                        "passes_lpnmr_auc": bool(passes_lpnmr_auc),
                        "lpnmr_main_auc": float(lpnmr_main_auc),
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
        pure_nonllm_target = hedge_policy_cfg.get("pure_nonllm_pool")
        fallback_hybrid_target = hedge_policy_cfg.get("fallback_hybrid_pool")
        allowed_hedge_pools: set[str] | None = None
        if pure_nonllm_target and str(pure_nonllm_target) in pool_cv_outputs:
            pure_pools = {str(pure_nonllm_target), "dm_v8_pure_tabular_zero_neural"}
            if p_pool in pure_pools and fallback_hybrid_target and str(fallback_hybrid_target) in pool_cv_outputs:
                allowed_hedge_pools = {str(fallback_hybrid_target)}
            elif p_pool not in pure_pools:
                allowed_hedge_pools = {str(pure_nonllm_target)}
        for h_pool, cv_h in pool_cv_outputs.items():
            if allowed_hedge_pools is not None and h_pool not in allowed_hedge_pools:
                continue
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
                    h_gamma = (
                        float(selection_gamma_map.get((h_pool, h_strat), 0.0))
                        if (bool(hedge_policy_cfg.get("use_gamma_linear_selection", False)) and selection_gamma_map is not None)
                        else 0.0
                    )
                    cache_key = (h_pool, h_strat, round(k_hedge, 8), round(h_gamma, 6))
                    if cache_key not in hedge_prio_cache:
                        post_h = OptimalPriorityPostProcessor(
                            target_eval_n=target_eval_n,
                            decoupled=False,
                            q_weight_kappa=k_hedge,
                            use_theorem2_selection=hedge_use_t2,
                            selection_gamma=h_gamma,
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
                            selection_gamma=h_gamma,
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
                        "selection_gamma": h_gamma,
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
                    if allowed_hedge_pools is not None:
                        # Cross-paradigm Hedge (e.g. Pure Non-LLM 0-LLM vs Hybrid LLM): already distinct pool!
                        h_rank_score = (
                            1 if is_diff_pool else 0,
                            float(ev_h["l1_metrics"]["mean_298"]) + 0.5 * float(ev_h["l2_metrics"]["mean_298"]) - 0.35 * h_cal_ll,
                            h_obj,
                            float(ev_h["l2_metrics"]["mean_298"]),
                        )
                    elif bool(hedge_policy_cfg.get("prefer_distinct_pool_or_strategy", False)):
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
                1 if pair[0]["passes_lpnmr_auc"] else 0,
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
    s12_5_hedge_path: Path | None = None,
    s13_primary_path: Path | None = None,
    s13_hedge_path: Path | None = None,
    s14_primary_path: Path | None = None,
    s14_hedge_path: Path | None = None,
    s14_5_primary_path: Path | None = None,
    s14_5_hedge_path: Path | None = None,
    s15_primary_path: Path | None = None,
    s15_hedge_path: Path | None = None,
    s16_primary_path: Path | None = None,
    s16_hedge_path: Path | None = None,
    s17_primary_path: Path | None = None,
    s17_hedge_path: Path | None = None,
    s18_primary_path: Path | None = None,
    s18_hedge_path: Path | None = None,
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
        ("S12_5_Hedge_archived", s12_5_hedge_path),
        ("S13_Primary_archived", s13_primary_path),
        ("S13_Hedge_archived", s13_hedge_path),
        ("S14_Primary_archived", s14_primary_path),
        ("S14_Hedge_archived", s14_hedge_path),
        ("S14_5_Primary_archived", s14_5_primary_path),
        ("S14_5_Hedge_archived", s14_5_hedge_path),
        ("S15_Primary_archived", s15_primary_path),
        ("S15_Hedge_archived", s15_hedge_path),
        ("S16_Primary_archived", s16_primary_path),
        ("S16_Hedge_archived", s16_hedge_path),
        ("S17_Primary_archived", s17_primary_path),
        ("S17_Hedge_archived", s17_hedge_path),
        ("S18_Primary_archived", s18_primary_path),
        ("S18_Hedge_archived", s18_hedge_path),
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
        if prim_info.get("calibration_mode") in ("vector_temp_bias", "vector_temp_venue_bias")
        else None
    )
    dv_star_prim = (
        prim_info.get("venue_bias_nested_oof")
        if prim_info.get("calibration_mode") == "vector_temp_venue_bias"
        else None
    )
    prim_use_t2 = bool(prim.get("use_theorem2_selection", opt_cfg.get("primary_policy", {}).get("use_theorem2_selection", False)))
    hdg_use_t2 = bool(hdg.get("use_theorem2_selection", opt_cfg.get("hedge_policy", {}).get("use_theorem2_selection", False)))
    nested_probs_raw = prim_cv["oof_raw"][prim_strat]
    nested_probs_cal = prim_cv["oof_cal"][prim_strat]
    test_probs_raw = prim_cv["test_raw"][prim_strat]
    if dv_star_prim is not None:
        test_probs_cal = _apply_temperature_and_venue_bias(
            test_probs_raw,
            t_star_prim,
            b_star_prim,
            test_df["venue"].fillna("unknown").astype(str).to_numpy(),
            dv_star_prim,
        )
    else:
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
        if prim_info.get("calibration_mode") in ("vector_temp_bias", "vector_temp_venue_bias")
        else None
    )
    dv_star_prim = (
        prim_info.get("venue_bias_nested_oof")
        if prim_info.get("calibration_mode") == "vector_temp_venue_bias"
        else None
    )
    prim_use_t2 = bool(prim.get("use_theorem2_selection", opt_cfg.get("primary_policy", {}).get("use_theorem2_selection", False)))
    hdg_use_t2 = bool(hdg.get("use_theorem2_selection", opt_cfg.get("hedge_policy", {}).get("use_theorem2_selection", False)))
    nested_probs_raw = prim_cv["oof_raw"][prim_strat]
    nested_probs_cal = prim_cv["oof_cal"][prim_strat]
    test_probs_raw = prim_cv["test_raw"][prim_strat]
    if dv_star_prim is not None:
        test_probs_cal = _apply_temperature_and_venue_bias(
            test_probs_raw,
            t_star_prim,
            b_star_prim,
            test_df["venue"].fillna("unknown").astype(str).to_numpy(),
            dv_star_prim,
        )
    else:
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


def _clone_model_result_with_l2_true(
    res: ModelResult, models_dirs: Path | Sequence[Path]
) -> tuple[ModelResult, bool]:
    """Return a shallow clone with oof_probs_l2 replaced by native L2_true_author_group OOF if available."""
    dir_list = [models_dirs] if isinstance(models_dirs, Path) else list(models_dirs)
    p_l2t: Path | None = None
    for d in dir_list:
        cand = Path(d) / f"{res.name}_l2_true.npz"
        if cand.exists():
            p_l2t = cand
            break
    if p_l2t is None:
        return res, False
    arr = np.load(p_l2t, allow_pickle=True)
    probs = _normalize_probs(np.asarray(arr["oof_probs_l2_true"], dtype=np.float64))
    cloned = dc_replace(
        res,
        oof_probs_l2=probs,
        oof_p_worth_l2=np.clip(1.0 - probs[:, 0], 0.0, 1.0),
        oof_mu_gain_l2=probs @ _GAINS,
    )
    return cloned, True


def _compute_tabular_gbdt_linear_share(model_names: Sequence[str], weights: np.ndarray | None) -> float:
    """Compute total ensemble weight share allocated to tabular/GBDT/linear/ResNet models."""
    if weights is None or len(weights) != len(model_names):
        return 0.0
    w = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(np.abs(w)))
    if w_sum <= 1e-12:
        return 0.0
    tab_prefixes = ("lgbm_", "catboost_", "xgb_", "sparse_", "dense_", "resnet_")
    tab_w = sum(float(abs(wi)) for mn, wi in zip(model_names, w) if str(mn).startswith(tab_prefixes))
    return float(tab_w / w_sum)


def _print_session15_dm_summary(summary: dict[str, Any]) -> None:
    """Print concise Session 15 Data Mining v8 evaluation & Gate S15 summary."""
    prim = summary["nested_primary"]
    hdg = summary["nested_hedge"]
    l2_leg = summary["layer2_ensemble"]
    l2_true = summary.get("layer2_true_author_ensemble", {}) or {}
    h_l2_true = summary.get("layer2_true_author_hedge", {}) or {}
    print(
        f"[Session 15 DM v8] Primary({summary.get('winning_pool_mode', '')}/{summary.get('winning_strategy', '')}, "
        f"kept={summary['forensic_primary']['test_kept_pct']:.2f}% ({summary['forensic_primary']['test_kept_count']}/596)): "
        f"L1 298={prim['mean_298']:.5f} P10={prim['p10_298']:.5f} AUC={prim['binary_auc']:.5f} "
        f"lpnmr={prim.get('subvenue_lpnmr_main', 0.0):.4f} CalLL={prim['logloss_cal']:.5f} | "
        f"L2_leg={l2_leg['mean_298']:.5f} L2_true={l2_true.get('mean_298', 0.0):.5f} | "
        f"Gate={summary['gate_passed']}"
    )
    print(
        f"[Session 15 DM v8] Hedge({summary.get('hedge_pool_mode', '')}/{summary.get('hedge_strategy', '')}, "
        f"kept={summary['forensic_hedge']['test_kept_pct']:.2f}% ({summary['forensic_hedge']['test_kept_count']}/596)): "
        f"L1 298={hdg['mean_298']:.5f} AUC={hdg['binary_auc']:.5f} lpnmr={hdg.get('subvenue_lpnmr_main', 0.0):.4f} "
        f"CalLL={hdg['logloss_cal']:.5f} | L2_leg={summary['layer2_hedge']['mean_298']:.5f} "
        f"L2_true={h_l2_true.get('mean_298', 0.0):.5f} | Finalized={summary.get('finalized_submissions')}"
    )


def run_session15_dm_caruana_pipeline(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    config_path: str | Path = "configs/session15_dm.yaml",
    *,
    eval_only: bool = False,
    out_dir: str | Path | None = None,
    allow_below_benchmark: bool = False,
) -> dict[str, Any]:
    """Run Session 15 Data Mining v8 Clean 4-Pool A/B Ensemble (Pure Non-LLM vs Hybrid LLM) & Dual L2 Evaluation."""
    t_start = time.perf_counter()
    active_cfg = cfg if cfg is not None else load_config(config_path)
    _ = profile or detect_hardware_profile()
    s15 = load_session15_dm_settings(active_cfg, config_path=config_path)
    opt_cfg = dict(s15["optimization_s15_dm"])
    seed = int(s15["seed"])
    set_global_determinism(seed, use_gpu=False)

    opt_cfg_cv = dict(opt_cfg)
    opt_cfg_cv["calibration_mode"] = str(opt_cfg.get("calibration_mode", "vector_temp_bias"))
    opt_cfg_cv["decoupled"] = bool(opt_cfg.get("decoupled", False))

    artifacts_s15_dir = (
        _resolve_path(active_cfg.project_root, out_dir)
        if out_dir is not None
        else Path(s15["artifacts_s15_dir"])
    )
    models_s15_dir = Path(s15["models_s15_dir"])
    out_dir_override = _resolve_path(active_cfg.project_root, out_dir) if out_dir is not None else None
    if eval_only and out_dir is None:
        log_p = artifacts_s15_dir / "optimization_log.json"
        if not log_p.exists():
            raise FileNotFoundError(f"eval_only=True requires existing {log_p}")

    id_threshold = int(s15["id_threshold"])
    s1_dir = Path(s15["artifacts_dir"])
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
    venues_ge = train_ge_df["venue"].fillna("unknown").astype(str).to_numpy()
    sub_venues_ge = (
        doi_train_df.loc[ge_mask, "sub_venue"].fillna("unknown").astype(str).to_numpy()
        if doi_train_df is not None and "sub_venue" in doi_train_df.columns
        else None
    )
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

    s15_new_names = list(opt_cfg.get("s15_dm_v8_models", []) or [])
    opt_models = [str(m) for m in (opt_cfg.get("optional_models", []) or [])]
    admitted_results, admitted_records, rejected_records = filter_models_by_quality_floor(
        candidate_models=[str(m) for m in opt_cfg["candidate_models"]],
        search_dirs=s15["model_search_dirs"],
        quality_floor=dict(opt_cfg["quality_floor"]),
        s9_encoder_names=s15_new_names,
        optional_models=opt_models,
    )
    admitted_map = {r.name: r for r in admitted_results}
    admitted_l2_true_map: dict[str, ModelResult] = {}
    native_l2_true_names: list[str] = []
    for r in admitted_results:
        r_clone, is_native = _clone_model_result_with_l2_true(r, models_s15_dir)
        admitted_l2_true_map[r.name] = r_clone
        if is_native:
            native_l2_true_names.append(r.name)

    raw_pool_modes = opt_cfg.get("pool_modes") or {"dm_v8_pure_nonllm_full": None}
    pool_members_map: dict[str, list[ModelResult]] = {}
    pool_members_l2_true_map: dict[str, list[ModelResult]] = {}
    for p_name, m_names in raw_pool_modes.items():
        if m_names is None:
            members = list(admitted_results)
        else:
            members = [admitted_map[str(m)] for m in m_names if str(m) in admitted_map]
            if not members:
                raise RuntimeError(f"Pool mode '{p_name}' has 0 quality-floor-admitted models.")
        pool_members_map[str(p_name)] = members
        pool_members_l2_true_map[str(p_name)] = [admitted_l2_true_map[m.name] for m in members]

    lpnmr_cfg = dict(opt_cfg.get("lpnmr_safe_routing", {}) or {})
    lpnmr_apply_pools = set(str(x) for x in (lpnmr_cfg.get("apply_only_to_pools", []) or []))
    lpnmr_anchor_names = [str(m) for m in (lpnmr_cfg.get("anchor_models", []) or [])]
    lpnmr_anchor_results = [admitted_map[m] for m in lpnmr_anchor_names if m in admitted_map]
    lpnmr_anchor_l2t_results = [admitted_l2_true_map[m] for m in lpnmr_anchor_names if m in admitted_l2_true_map]

    target_eval_n = int(opt_cfg["target_eval_n"])
    n_trials = int(opt_cfg["n_sim_trials"])
    align_cfg = dict(opt_cfg["test_prior_alignment"])
    if float(align_cfg.get("delta_oof", 0.0)) != 0.0:
        raise ValueError("Session 15 DM requires test_prior_alignment.delta_oof == 0.0.")

    shrink_alphas = [float(a) for a in align_cfg.get("per_venue_shrink_alphas", [0.25, 0.35, 0.50])]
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
        "w_cal_ll": -0.45,
    }

    pool_cv_outputs: dict[str, dict[str, Any]] = {}
    pool_cv_l2_true_outputs: dict[str, dict[str, Any]] = {}
    pool_prior_align: dict[str, dict[str, dict[str, Any]]] = {}

    with resource_monitor("session15_dm_caruana_nested_cv", _LOGGER):
        for p_name, members in pool_members_map.items():
            use_lp_for_pool = bool(
                lpnmr_cfg.get("enabled", False)
                and lpnmr_anchor_results
                and (not lpnmr_apply_pools or p_name in lpnmr_apply_pools)
            )
            opt_cfg_pool = dict(opt_cfg_cv)
            if not use_lp_for_pool:
                opt_cfg_pool["lpnmr_safe_routing"] = {"enabled": False}
            cv_out = evaluate_caruana_strategies_nested_cv(
                train_ge_df=train_ge_df,
                admitted_results=members,
                opt_cfg=opt_cfg_pool,
                seed=seed,
                n_trials=n_trials,
                target_eval_n=target_eval_n,
                test_df=test_df,
                lpnmr_anchor_results=lpnmr_anchor_results if use_lp_for_pool else None,
                sub_venues_ge=sub_venues_ge,
            )
            cv_out_l2t = evaluate_caruana_strategies_nested_cv(
                train_ge_df=train_ge_df,
                admitted_results=pool_members_l2_true_map[p_name],
                opt_cfg=opt_cfg_pool,
                seed=seed,
                n_trials=n_trials,
                target_eval_n=target_eval_n,
                test_df=test_df,
                lpnmr_anchor_results=lpnmr_anchor_l2t_results if use_lp_for_pool else None,
                sub_venues_ge=sub_venues_ge,
            )
            for s_name in cv_out["strategies_order"]:
                cv_out["strategy_results"][s_name]["l2_true_metrics"] = dict(
                    cv_out_l2t["strategy_results"][s_name]["l2_metrics"]
                )
            cv_out["l2_true_raw"] = dict(cv_out_l2t["l2_raw"])
            pool_cv_outputs[p_name] = cv_out
            pool_cv_l2_true_outputs[p_name] = cv_out_l2t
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
        venues_ge=venues_ge,
        sub_venues_ge=sub_venues_ge,
    )

    cav_dnn_comp = compute_cav_dnn_rank_comparison(
        monitor_ids=monitor_ids,
        test_ids=test_ids,
        s9_primary_prios=policy_sel["primary"]["test_prios"],
        s9_hedge_prios=policy_sel["hedge"]["test_prios"],
        s6_hedge_path=s15["s6_hedge_archive_path"],
        s8_primary_path=s15["s8_primary_archive_path"],
        s8_hedge_path=s15["s8_hedge_archive_path"],
        s9_primary_path=s15["s9_primary_archive_path"],
        s9_hedge_path=s15["s9_hedge_archive_path"],
        s10_primary_path=s15["s10_primary_archive_path"],
        s10_hedge_path=s15["s10_hedge_archive_path"],
        s11_primary_path=s15["s11_primary_archive_path"],
        s11_hedge_path=s15["s11_hedge_archive_path"],
        s12_5_hedge_path=s15["s12_5_hedge_archive_path"],
        s13_primary_path=s15["s13_primary_archive_path"],
        s13_hedge_path=s15["s13_hedge_archive_path"],
        s14_primary_path=s15["s14_primary_archive_path"],
        s14_hedge_path=s15["s14_hedge_archive_path"],
        s14_5_primary_path=s15["s14_5_primary_archive_path"],
        s14_5_hedge_path=s15["s14_5_hedge_archive_path"],
        primary_label="S15_DM_Primary",
        hedge_label="S15_DM_Hedge",
    )

    ab_cells: list[dict[str, Any]] = []
    for p_name, cv_out in pool_cv_outputs.items():
        r_map = dict(cv_out.get("lpnmr_routing_audit", {}) or {})
        m_names = [r.name for r in pool_members_map[p_name]]
        n_native_l2t = sum(1 for mn in m_names if mn in native_l2_true_names)
        for s_name in cv_out["strategies_order"]:
            st = cv_out["strategy_results"][s_name]
            ra = dict(r_map.get(s_name, {}) or {})
            w_vec = cv_out["strategy_weights"].get(s_name)
            tab_share = _compute_tabular_gbdt_linear_share(m_names, w_vec)
            sv_aucs = (
                _compute_canonical_subvenue_aucs(
                    y_ge, np.clip(1.0 - cv_out["oof_cal"][s_name][:, 0], 0.0, 1.0), sub_venues_ge, venues_ge
                )
                if sub_venues_ge is not None
                else {}
            )
            l2t_m = dict(st.get("l2_true_metrics", {}) or {})
            ab_cells.append(
                {
                    "pool_mode": p_name,
                    "n_models": len(m_names),
                    "n_native_l2_true_models": int(n_native_l2t),
                    "strategy": s_name,
                    "l1_mean_298": float(st["l1_metrics"]["mean_298"]),
                    "l1_p10_298": float(st["l1_metrics"]["p10_298"]),
                    "l1_auc": float(st["l1_metrics"]["binary_auc"]),
                    "l1_cal_logloss": float(st["l1_metrics"]["logloss_cal"]),
                    "l2_legacy_mean_298": float(st["l2_metrics"]["mean_298"]),
                    "l2_legacy_auc": float(st["l2_metrics"]["binary_auc"]),
                    "l2_true_author_mean_298": float(l2t_m.get("mean_298", 0.0)),
                    "l2_true_author_auc": float(l2t_m.get("binary_auc", 0.0)),
                    "l2_true_author_cal_logloss": float(l2t_m.get("logloss_cal", 0.0)),
                    "subvenue_aucs": {k: round(float(v), 5) for k, v in sv_aucs.items()},
                    "tabular_gbdt_linear_weight_share": round(float(tab_share), 5),
                    "lpnmr_routing_mean_beta": float(ra.get("mean_beta", 0.0)),
                    "lpnmr_before_auc": ra.get("before_lpnmr_main_auc"),
                    "lpnmr_after_auc": ra.get("after_lpnmr_main_auc"),
                    "passes_benchmark_gate": bool(st["passes_benchmark_gate"]),
                }
            )

    artifacts_s15_dir.mkdir(parents=True, exist_ok=True)
    ab_audit_payload = {
        "session": "session15_dm",
        "native_l2_true_models": native_l2_true_names,
        "lpnmr_anchor_models": [r.name for r in lpnmr_anchor_results],
        "cells": ab_cells,
    }
    (artifacts_s15_dir / "ab_pool_audit.json").write_text(
        json.dumps(ab_audit_payload, indent=2), encoding="utf-8"
    )

    diff_s13h: dict[str, Any] = {}
    s13_h_p = Path(s15["s13_hedge_archive_path"])
    if s13_h_p.exists() and len(test_ids) == 596:
        s13_df = pd.read_csv(s13_h_p).sort_values("id").reset_index(drop=True)
        for lbl, prios in (("primary", policy_sel["primary"]["test_prios"]), ("hedge", policy_sel["hedge"]["test_prios"])):
            cur_df = pd.DataFrame({"id": test_ids, "priority": prios}).sort_values("id").reset_index(drop=True)
            k_cur = cur_df["priority"].to_numpy() > 0.0
            k_s13 = s13_df["priority"].to_numpy() > 0.0
            added = cur_df.loc[k_cur & (~k_s13), "id"].astype(int).tolist()
            dropped = cur_df.loc[(~k_cur) & k_s13, "id"].astype(int).tolist()
            diff_s13h[lbl] = {
                "kept_count": int(np.sum(k_cur)),
                "s13_hedge_kept_count": int(np.sum(k_s13)),
                "net_kept_diff": int(np.sum(k_cur) - np.sum(k_s13)),
                "added_count": len(added),
                "dropped_count": len(dropped),
                "added_ids_head": added[:15],
                "dropped_ids_head": dropped[:15],
            }

    prim_pool = str(policy_sel["primary"]["pool_mode"])
    prim_strat = str(policy_sel["primary"]["strategy"])
    hdg_pool = str(policy_sel["hedge"]["pool_mode"])
    hdg_strat = str(policy_sel["hedge"]["strategy"])
    prim_sr = pool_cv_outputs[prim_pool]["strategy_results"][prim_strat]
    hdg_sr = pool_cv_outputs[hdg_pool]["strategy_results"][hdg_strat]
    prim_ra = dict((pool_cv_outputs[prim_pool].get("lpnmr_routing_audit", {}) or {}).get(prim_strat, {}) or {})
    hdg_ra = dict((pool_cv_outputs[hdg_pool].get("lpnmr_routing_audit", {}) or {}).get(hdg_strat, {}) or {})

    p_l2t_ev = _evaluate_strategy_probs(
        ids_ge=ids_ge,
        y_ge=y_ge,
        fzm_ge=fzm_ge,
        oof_probs_raw=pool_cv_outputs[prim_pool]["oof_raw"][prim_strat],
        oof_probs_cal=pool_cv_outputs[prim_pool]["oof_cal"][prim_strat],
        l2_probs_raw=pool_cv_outputs[prim_pool]["l2_true_raw"][prim_strat],
        temperature_full=float(prim_sr["temperature_nested_oof"]),
        class_bias_full=(
            prim_sr.get("class_bias_nested_oof")
            if prim_sr.get("calibration_mode") == "vector_temp_bias"
            else None
        ),
        use_theorem2_selection=prim_use_t2,
        target_eval_n=target_eval_n,
        n_trials=n_trials,
        seed=seed,
        q_weight_kappa=float(policy_sel["primary"]["kappa"]),
    )
    h_l2t_ev = _evaluate_strategy_probs(
        ids_ge=ids_ge,
        y_ge=y_ge,
        fzm_ge=fzm_ge,
        oof_probs_raw=pool_cv_outputs[hdg_pool]["oof_raw"][hdg_strat],
        oof_probs_cal=pool_cv_outputs[hdg_pool]["oof_cal"][hdg_strat],
        l2_probs_raw=pool_cv_outputs[hdg_pool]["l2_true_raw"][hdg_strat],
        temperature_full=float(hdg_sr["temperature_nested_oof"]),
        class_bias_full=(
            hdg_sr.get("class_bias_nested_oof")
            if hdg_sr.get("calibration_mode") == "vector_temp_bias"
            else None
        ),
        use_theorem2_selection=bool(opt_cfg["hedge_policy"].get("use_theorem2_selection", False)),
        target_eval_n=target_eval_n,
        n_trials=n_trials,
        seed=seed,
        q_weight_kappa=float(policy_sel["hedge"]["kappa"]),
    )

    prim_tab_share = _compute_tabular_gbdt_linear_share(
        [r.name for r in pool_members_map[prim_pool]],
        pool_cv_outputs[prim_pool]["strategy_weights"].get(prim_strat),
    )
    hdg_tab_share = _compute_tabular_gbdt_linear_share(
        [r.name for r in pool_members_map[hdg_pool]],
        pool_cv_outputs[hdg_pool]["strategy_weights"].get(hdg_strat),
    )

    summary = _save_multi_pool_session_artifacts(
        cfg=active_cfg,
        settings=s15,
        artifacts_dir=artifacts_s15_dir,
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
        session_tag="session15_dm",
        opt_key="optimization_s15_dm",
        leaderboard_filename="leaderboard_session15_dm.csv",
        ensemble_prefix="ENSEMBLE_S15_DM",
        ensemble_family="ensemble_s15_dm",
        finalize_submissions_override=None,
        extra_summary_fields={
            "eval_only_mode": bool(eval_only),
            "ab_pool_audit_path": str(artifacts_s15_dir / "ab_pool_audit.json"),
            "native_l2_true_models": native_l2_true_names,
            "layer2_true_author_ensemble": dict(p_l2t_ev["l2_metrics"]),
            "layer2_true_author_hedge": dict(h_l2t_ev["l2_metrics"]),
            "layer2_true_author_ensemble_k1": dict(prim_sr.get("l2_true_metrics", {}) or {}),
            "layer2_true_author_hedge_k1": dict(hdg_sr.get("l2_true_metrics", {}) or {}),
            "primary_tabular_gbdt_linear_share": round(float(prim_tab_share), 5),
            "hedge_tabular_gbdt_linear_share": round(float(hdg_tab_share), 5),
            "lpnmr_routing_primary": prim_ra,
            "lpnmr_routing_hedge": hdg_ra,
            "nested_primary_k1": dict(prim_sr.get("l1_metrics", {}) or {}),
            "layer2_ensemble_k1": dict(prim_sr.get("l2_metrics", {}) or {}),
            "l1_mean_298_at_k1": float(prim_sr["l1_metrics"]["mean_298"]),
            "l2_mean_298_at_k1": float(prim_sr["l2_metrics"]["mean_298"]),
            "hedge_l1_mean_298_at_k1": float(hdg_sr["l1_metrics"]["mean_298"]),
            "hedge_l2_mean_298_at_k1": float(hdg_sr["l2_metrics"]["mean_298"]),
            "diff_vs_s13_hedge_066876": diff_s13h,
        },
    )
    summary["wall_seconds"] = round(time.perf_counter() - t_start, 2)
    return summary


def _compute_venue_kept_breakdown(
    test_df: pd.DataFrame,
    prios: np.ndarray,
    venues: Sequence[str] = ("cav", "kr", "lics", "lpnmr"),
) -> dict[str, Any]:
    """Compute exact per-venue kept count and kept % on the 596-row test set."""
    v_arr = test_df["venue"].fillna("unknown").astype(str).str.lower().to_numpy()
    kept = np.asarray(prios, dtype=np.float64) > 0.0
    out: dict[str, Any] = {
        "overall_kept_count": int(np.sum(kept)),
        "overall_kept_pct": round(float(100.0 * np.mean(kept)), 2),
    }
    for v in venues:
        mask = v_arr == str(v).lower()
        n_v = int(np.sum(mask))
        k_v = int(np.sum(kept[mask])) if n_v > 0 else 0
        out[f"{v}_kept_count"] = k_v
        out[f"{v}_total"] = n_v
        out[f"{v}_kept_pct"] = round(float(100.0 * k_v / max(1, n_v)), 2)
    return out


def _fit_vector_venue_cal_inner_oof(
    tr_probs: np.ndarray,
    y_tr: np.ndarray,
    venues_tr: np.ndarray,
    *,
    bias_l2: float = 0.005,
    venue_l2_grid: Sequence[float] = (0.05, 0.20, 1.00),
    venues: Sequence[str] = ("cav", "kr", "lics", "lpnmr"),
    n_inner_folds: int = 5,
    seed: int = 42,
) -> tuple[float, np.ndarray, dict[str, float], float]:
    """Select venue_l2 strictly inside outer-train via inner StratifiedKFold NLL."""
    probs_arr = _normalize_probs(tr_probs)
    y_arr = np.asarray(y_tr, dtype=np.int64)
    v_arr = np.asarray([str(v).strip().lower() for v in venues_tr], dtype=object)
    y_idx = y_arr - 1
    row_idx = np.arange(len(y_idx))
    v_l2_cands = tuple(float(x) for x in venue_l2_grid) or (0.20,)
    best_v_l2 = v_l2_cands[0]
    best_nll = float("inf")
    if len(v_l2_cands) > 1:
        skf_in = StratifiedKFold(n_splits=int(n_inner_folds), shuffle=True, random_state=int(seed))
        for v_l2 in v_l2_cands:
            oof_in = np.zeros_like(probs_arr, dtype=np.float64)
            for in_tr, in_va in skf_in.split(np.zeros(len(y_arr)), y_arr):
                t_in, b_in, dv_in = fit_vector_venue_calibration(
                    probs_arr[in_tr],
                    y_arr[in_tr],
                    v_arr[in_tr],
                    bias_l2=float(bias_l2),
                    venue_l2=float(v_l2),
                    venue_order=venues,
                )
                oof_in[in_va] = _apply_temperature_and_venue_bias(probs_arr[in_va], t_in, b_in, v_arr[in_va], dv_in)
            nll = float(-np.mean(np.log(np.clip(oof_in[row_idx, y_idx], 1e-12, 1.0))))
            if nll < best_nll - 1e-12:
                best_nll = nll
                best_v_l2 = float(v_l2)
    t_opt, b_opt, dv_opt = fit_vector_venue_calibration(
        probs_arr, y_arr, v_arr, bias_l2=float(bias_l2), venue_l2=float(best_v_l2), venue_order=venues
    )
    return float(t_opt), b_opt, dv_opt, float(best_v_l2)


def _run_session16_venue_bias_ablation_and_adopt(
    *,
    train_ge_df: pd.DataFrame,
    ids_ge: np.ndarray,
    y_ge: np.ndarray,
    fzm_ge: np.ndarray,
    venues_ge: np.ndarray,
    sub_venues_ge: np.ndarray | None,
    pool_cv_outputs: dict[str, dict[str, Any]],
    opt_cfg: dict[str, Any],
    ord_venues: Sequence[str],
    target_eval_n: int,
    n_trials: int,
    seed: int,
) -> dict[str, Any]:
    """Run strict nested-CV ablation of vector_temp_bias vs vector_temp_venue_bias; adopt only if strictly better."""
    n_meta_folds = int(opt_cfg.get("n_meta_folds", 5))
    v_l2_grid = tuple(float(x) for x in opt_cfg.get("venue_bias_l2_grid", (0.05, 0.20, 1.00)))
    strata = _make_strata(train_ge_df)
    skf = StratifiedKFold(n_splits=n_meta_folds, shuffle=True, random_state=int(seed))
    folds = list(skf.split(np.zeros(len(y_ge)), strata))

    records: list[dict[str, Any]] = []
    adopted_pairs: list[str] = []

    for p_name, cv_out in pool_cv_outputs.items():
        for s_name in cv_out["strategies_order"]:
            st_res = cv_out["strategy_results"][s_name]
            oof_raw = cv_out["oof_raw"][s_name]
            l2_raw = cv_out["l2_raw"][s_name]
            l2t_raw = cv_out["l2_true_raw"][s_name]
            bias_l2 = float(st_res.get("bias_l2_nested_oof") or 0.005)

            oof_cal_vb = np.zeros_like(oof_raw, dtype=np.float64)
            fold_v_l2s: list[float] = []
            for f_idx, (m_tr, m_va) in enumerate(folds):
                t_f, b_f, dv_f, vl2_f = _fit_vector_venue_cal_inner_oof(
                    oof_raw[m_tr],
                    y_ge[m_tr],
                    venues_ge[m_tr],
                    bias_l2=bias_l2,
                    venue_l2_grid=v_l2_grid,
                    venues=ord_venues,
                    n_inner_folds=n_meta_folds,
                    seed=int(seed) + 900 + f_idx,
                )
                oof_cal_vb[m_va] = _apply_temperature_and_venue_bias(
                    oof_raw[m_va], t_f, b_f, venues_ge[m_va], dv_f
                )
                fold_v_l2s.append(float(vl2_f))

            t_full, b_full, dv_full, vl2_full = _fit_vector_venue_cal_inner_oof(
                oof_raw,
                y_ge,
                venues_ge,
                bias_l2=bias_l2,
                venue_l2_grid=v_l2_grid,
                venues=ord_venues,
                n_inner_folds=n_meta_folds,
                seed=int(seed) + 950,
            )
            l2_cal_vb = _apply_temperature_and_venue_bias(l2_raw, t_full, b_full, venues_ge, dv_full)
            l2t_cal_vb = _apply_temperature_and_venue_bias(l2t_raw, t_full, b_full, venues_ge, dv_full)

            post_eval = OptimalPriorityPostProcessor(target_eval_n=target_eval_n, decoupled=False, q_weight_kappa=1.0)
            post_eval.temperature_ = 1.0
            l1_sim_vb = simulate_kaggle_298_splits(
                ids=ids_ge, y_true=y_ge, oof_probs=oof_cal_vb, postprocessor=post_eval,
                force_zero_mask=fzm_ge, n_trials=n_trials, seed=seed,
            )
            l1_diag_vb = _classification_and_rank_stats(y_ge, oof_raw, oof_cal_vb)
            l1_vb = {**l1_sim_vb, **l1_diag_vb}

            l2_sim_vb = simulate_kaggle_298_splits(
                ids=ids_ge, y_true=y_ge, oof_probs=l2_cal_vb, postprocessor=post_eval,
                force_zero_mask=fzm_ge, n_trials=n_trials, seed=seed,
            )
            l2_vb = {**l2_sim_vb, **_classification_and_rank_stats(y_ge, l2_raw, l2_cal_vb)}

            l2t_sim_vb = simulate_kaggle_298_splits(
                ids=ids_ge, y_true=y_ge, oof_probs=l2t_cal_vb, postprocessor=post_eval,
                force_zero_mask=fzm_ge, n_trials=n_trials, seed=seed,
            )
            l2t_vb = {**l2t_sim_vb, **_classification_and_rank_stats(y_ge, l2t_raw, l2t_cal_vb)}

            base_l1 = float(st_res["l1_metrics"]["mean_298"])
            base_ll = float(st_res["l1_metrics"]["logloss_cal"])
            base_l2 = float(st_res["l2_metrics"]["mean_298"])
            base_l2t = float(st_res["l2_true_metrics"]["mean_298"])

            vb_l1 = float(l1_vb["mean_298"])
            vb_ll = float(l1_vb["logloss_cal"])
            vb_l2 = float(l2_vb["mean_298"])
            vb_l2t = float(l2t_vb["mean_298"])

            adopted = bool((vb_ll < base_ll - 1e-5) and ((vb_l1 + vb_l2t) > (base_l1 + base_l2t) + 1e-5))
            if adopted:
                cv_out["oof_cal"][s_name] = oof_cal_vb
                st_res["calibration_mode"] = "vector_temp_venue_bias"
                st_res["temperature_nested_oof"] = float(t_full)
                st_res["class_bias_nested_oof"] = [float(x) for x in b_full]
                st_res["venue_bias_nested_oof"] = {str(k): float(v) for k, v in dv_full.items()}
                st_res["venue_l2_nested_oof"] = float(vl2_full)
                st_res["l1_metrics"] = l1_vb
                st_res["l2_metrics"] = l2_vb
                st_res["l2_true_metrics"] = l2t_vb
                st_res["composite_score"] = float(
                    vb_l1 + float(l1_vb["p10_298"]) + vb_l2 - 0.1 * vb_ll
                )
                if sub_venues_ge is not None:
                    sv_vb = _compute_canonical_subvenue_aucs(
                        y_ge, np.clip(1.0 - oof_cal_vb[:, 0], 0.0, 1.0), sub_venues_ge, venues_ge
                    )
                    st_res["lpnmr_main_auc"] = float(sv_vb["lpnmr_main"])
                gate_cfg = dict(opt_cfg["benchmark_gate"])
                st_res["passes_benchmark_gate"] = bool(
                    vb_l1 >= float(gate_cfg["min_l1_mean_298"])
                    and vb_ll <= float(gate_cfg["max_cal_logloss"])
                    and vb_l2 >= float(gate_cfg["min_l2_mean_298"])
                    and float(st_res.get("lpnmr_main_auc", 1.0)) >= float(gate_cfg.get("min_lpnmr_main_auc", 0.0))
                )
                adopted_pairs.append(f"{p_name}/{s_name}")

            records.append(
                {
                    "pool_mode": p_name,
                    "strategy": s_name,
                    "base_l1_298": round(base_l1, 5),
                    "base_cal_ll": round(base_ll, 5),
                    "base_l2_legacy": round(base_l2, 5),
                    "base_l2_true": round(base_l2t, 5),
                    "venue_bias_l1_298": round(vb_l1, 5),
                    "venue_bias_cal_ll": round(vb_ll, 5),
                    "venue_bias_l2_legacy": round(vb_l2, 5),
                    "venue_bias_l2_true": round(vb_l2t, 5),
                    "delta_cal_ll": round(vb_ll - base_ll, 5),
                    "delta_l1_plus_l2_true": round((vb_l1 + vb_l2t) - (base_l1 + base_l2t), 5),
                    "venue_l2_full": float(vl2_full),
                    "fold_venue_l2s": fold_v_l2s,
                    "venue_offsets": {str(k): round(float(v), 5) for k, v in dv_full.items()},
                    "adopted": adopted,
                }
            )
    return {"adopted_pairs": adopted_pairs, "rows": records}


def _print_session16_dm_summary(summary: dict[str, Any]) -> None:
    """Print concise Session 16 Data Mining v9 & Metric-Direct Post-Processing summary."""
    prim = summary["nested_primary"]
    hdg = summary["nested_hedge"]
    l2_leg = summary["layer2_ensemble"]
    l2_true = summary.get("layer2_true_author_ensemble", {}) or {}
    h_l2_true = summary.get("layer2_true_author_hedge", {}) or {}
    print(
        f"[Session 16 DM v9] Primary({summary.get('winning_pool_mode', '')}/{summary.get('winning_strategy', '')}, "
        f"k={summary.get('q_weight_kappa', 1.0):.2f}, kept={summary['forensic_primary']['test_kept_pct']:.2f}% ({summary['forensic_primary']['test_kept_count']}/596)): "
        f"L1 298={prim['mean_298']:.5f} P10={prim['p10_298']:.5f} AUC={prim['binary_auc']:.5f} "
        f"lpnmr={prim.get('subvenue_lpnmr_main', 0.0):.4f} CalLL={prim['logloss_cal']:.5f} | "
        f"L2_leg={l2_leg['mean_298']:.5f} L2_true={l2_true.get('mean_298', 0.0):.5f} | "
        f"Gate={summary['gate_passed']}"
    )
    print(
        f"[Session 16 DM v9] Hedge({summary.get('hedge_pool_mode', '')}/{summary.get('hedge_strategy', '')}, "
        f"k={summary.get('hedge_q_weight_kappa', 1.0):.2f}, kept={summary['forensic_hedge']['test_kept_pct']:.2f}% ({summary['forensic_hedge']['test_kept_count']}/596)): "
        f"L1 298={hdg['mean_298']:.5f} AUC={hdg['binary_auc']:.5f} lpnmr={hdg.get('subvenue_lpnmr_main', 0.0):.4f} "
        f"CalLL={hdg['logloss_cal']:.5f} | L2_leg={summary['layer2_hedge']['mean_298']:.5f} "
        f"L2_true={h_l2_true.get('mean_298', 0.0):.5f} | Finalized={summary.get('finalized_submissions')}"
    )


def run_session16_dm_caruana_pipeline(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    config_path: str | Path = "configs/session16_dm.yaml",
    *,
    eval_only: bool = False,
    out_dir: str | Path | None = None,
    allow_below_benchmark: bool = False,
) -> dict[str, Any]:
    """Run Session 16 DM v9 + Metric-Direct Post-Processing & Clean 3-Pool A/B Pipeline."""
    t_start = time.perf_counter()
    active_cfg = cfg if cfg is not None else load_config(config_path)
    _ = profile or detect_hardware_profile()
    s16 = load_session16_dm_settings(active_cfg, config_path=config_path)
    opt_cfg = dict(s16["optimization_s16_dm"])
    seed = int(s16["seed"])
    set_global_determinism(seed, use_gpu=False)

    opt_cfg_cv = dict(opt_cfg)
    opt_cfg_cv["calibration_mode"] = str(opt_cfg.get("calibration_mode", "vector_temp_bias"))
    opt_cfg_cv["decoupled"] = bool(opt_cfg.get("decoupled", False))

    artifacts_s16_dir = (
        _resolve_path(active_cfg.project_root, out_dir)
        if out_dir is not None
        else Path(s16["artifacts_s16_dir"])
    )
    models_s16_dir = Path(s16["models_s16_dir"])
    models_s15_dir = Path(s16["models_s15_dir"])
    out_dir_override = _resolve_path(active_cfg.project_root, out_dir) if out_dir is not None else None
    if eval_only and out_dir is None:
        log_p = artifacts_s16_dir / "optimization_log.json"
        if not log_p.exists():
            raise FileNotFoundError(f"eval_only=True requires existing {log_p}")

    id_threshold = int(s16["id_threshold"])
    s1_dir = Path(s16["artifacts_dir"])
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
    venues_ge = train_ge_df["venue"].fillna("unknown").astype(str).to_numpy()
    sub_venues_ge = (
        doi_train_df.loc[ge_mask, "sub_venue"].fillna("unknown").astype(str).to_numpy()
        if doi_train_df is not None and "sub_venue" in doi_train_df.columns
        else None
    )
    fzm_ge = (
        (train_ge_df["is_non_paper_header"].to_numpy() == 1)
        if "is_non_paper_header" in train_ge_df.columns
        else np.zeros(len(ids_ge), dtype=bool)
    )
    test_ids = test_df["id"].to_numpy(dtype=np.int64)
    venues_test = test_df["venue"].fillna("unknown").astype(str).to_numpy()
    fzm_test = (
        (test_df["is_non_paper_header"].to_numpy() == 1)
        if "is_non_paper_header" in test_df.columns
        else np.zeros(len(test_ids), dtype=bool)
    )

    s16_new_names = list(opt_cfg.get("s16_dm_v9_models", []) or [])
    opt_models = [str(m) for m in (opt_cfg.get("optional_models", []) or [])]
    admitted_results, admitted_records, rejected_records = filter_models_by_quality_floor(
        candidate_models=[str(m) for m in opt_cfg["candidate_models"]],
        search_dirs=s16["model_search_dirs"],
        quality_floor=dict(opt_cfg["quality_floor"]),
        s9_encoder_names=s16_new_names,
        optional_models=opt_models,
    )
    admitted_map = {r.name: r for r in admitted_results}
    admitted_l2_true_map: dict[str, ModelResult] = {}
    native_l2_true_names: list[str] = []
    for r in admitted_results:
        r_clone, is_native = _clone_model_result_with_l2_true(r, [models_s16_dir, models_s15_dir])
        admitted_l2_true_map[r.name] = r_clone
        if is_native:
            native_l2_true_names.append(r.name)

    raw_pool_modes = opt_cfg.get("pool_modes") or {"dm_v9_pure_nonllm_full": None}
    pool_members_map: dict[str, list[ModelResult]] = {}
    pool_members_l2_true_map: dict[str, list[ModelResult]] = {}
    for p_name, m_names in raw_pool_modes.items():
        if m_names is None:
            members = list(admitted_results)
        else:
            members = [admitted_map[str(m)] for m in m_names if str(m) in admitted_map]
            if not members:
                raise RuntimeError(f"Pool mode '{p_name}' has 0 quality-floor-admitted models.")
        pool_members_map[str(p_name)] = members
        pool_members_l2_true_map[str(p_name)] = [admitted_l2_true_map[m.name] for m in members]

    lpnmr_cfg = dict(opt_cfg.get("lpnmr_safe_routing", {}) or {})
    lpnmr_apply_pools = set(str(x) for x in (lpnmr_cfg.get("apply_only_to_pools", []) or []))
    lpnmr_anchor_names = [str(m) for m in (lpnmr_cfg.get("anchor_models", []) or [])]
    lpnmr_anchor_results = [admitted_map[m] for m in lpnmr_anchor_names if m in admitted_map]
    lpnmr_anchor_l2t_results = [admitted_l2_true_map[m] for m in lpnmr_anchor_names if m in admitted_l2_true_map]

    target_eval_n = int(opt_cfg["target_eval_n"])
    n_trials = int(opt_cfg["n_sim_trials"])
    align_cfg = dict(opt_cfg["test_prior_alignment"])
    if float(align_cfg.get("delta_oof", 0.0)) != 0.0:
        raise ValueError("Session 16 DM requires test_prior_alignment.delta_oof == 0.0.")

    shrink_alphas = [float(a) for a in align_cfg.get("per_venue_shrink_alphas", [0.25, 0.35, 0.50])]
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
        "w_l2": 0.60,
        "w_cal_ll": -0.40,
    }

    pool_cv_outputs: dict[str, dict[str, Any]] = {}
    pool_cv_l2_true_outputs: dict[str, dict[str, Any]] = {}
    pool_prior_align: dict[str, dict[str, dict[str, Any]]] = {}

    with resource_monitor("session16_dm_caruana_nested_cv", _LOGGER):
        for p_name, members in pool_members_map.items():
            use_lp_for_pool = bool(
                lpnmr_cfg.get("enabled", False)
                and lpnmr_anchor_results
                and (not lpnmr_apply_pools or p_name in lpnmr_apply_pools)
            )
            opt_cfg_pool = dict(opt_cfg_cv)
            if not use_lp_for_pool:
                opt_cfg_pool["lpnmr_safe_routing"] = {"enabled": False}
            cv_out = evaluate_caruana_strategies_nested_cv(
                train_ge_df=train_ge_df,
                admitted_results=members,
                opt_cfg=opt_cfg_pool,
                seed=seed,
                n_trials=n_trials,
                target_eval_n=target_eval_n,
                test_df=test_df,
                lpnmr_anchor_results=lpnmr_anchor_results if use_lp_for_pool else None,
                sub_venues_ge=sub_venues_ge,
            )
            cv_out_l2t = evaluate_caruana_strategies_nested_cv(
                train_ge_df=train_ge_df,
                admitted_results=pool_members_l2_true_map[p_name],
                opt_cfg=opt_cfg_pool,
                seed=seed,
                n_trials=n_trials,
                target_eval_n=target_eval_n,
                test_df=test_df,
                lpnmr_anchor_results=lpnmr_anchor_l2t_results if use_lp_for_pool else None,
                sub_venues_ge=sub_venues_ge,
            )
            for s_name in cv_out["strategies_order"]:
                cv_out["strategy_results"][s_name]["l2_true_metrics"] = dict(
                    cv_out_l2t["strategy_results"][s_name]["l2_metrics"]
                )
            cv_out["l2_true_raw"] = dict(cv_out_l2t["l2_raw"])
            pool_cv_outputs[p_name] = cv_out
            pool_cv_l2_true_outputs[p_name] = cv_out_l2t

        # Optional per-venue bias calibration ablation (strictly nested CV; adopt only if strictly better)
        venue_bias_ablation = (
            _run_session16_venue_bias_ablation_and_adopt(
                train_ge_df=train_ge_df,
                ids_ge=ids_ge,
                y_ge=y_ge,
                fzm_ge=fzm_ge,
                venues_ge=venues_ge,
                sub_venues_ge=sub_venues_ge,
                pool_cv_outputs=pool_cv_outputs,
                opt_cfg=opt_cfg,
                ord_venues=ord_venues,
                target_eval_n=target_eval_n,
                n_trials=n_trials,
                seed=seed,
            )
            if bool(opt_cfg.get("test_venue_bias_ablation", True))
            else {"adopted_pairs": [], "rows": []}
        )

        # Solve per-venue shrunk test prior alignment after calibration adoption
        for p_name, cv_out in pool_cv_outputs.items():
            pool_prior_align[p_name] = {}
            for s_name in cv_out["strategies_order"]:
                st_res = cv_out["strategy_results"][s_name]
                t_star = float(st_res["temperature_nested_oof"])
                c_mode = str(st_res.get("calibration_mode", "vector_temp_bias"))
                b_star = st_res.get("class_bias_nested_oof") if c_mode in ("vector_temp_bias", "vector_temp_venue_bias") else None
                dv_star = st_res.get("venue_bias_nested_oof") if c_mode == "vector_temp_venue_bias" else None
                if dv_star is not None:
                    te_cal = _apply_temperature_and_venue_bias(
                        cv_out["test_raw"][s_name], t_star, b_star, venues_test, dv_star
                    )
                else:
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
        venues_ge=venues_ge,
        sub_venues_ge=sub_venues_ge,
    )

    cav_dnn_comp = compute_cav_dnn_rank_comparison(
        monitor_ids=monitor_ids,
        test_ids=test_ids,
        s9_primary_prios=policy_sel["primary"]["test_prios"],
        s9_hedge_prios=policy_sel["hedge"]["test_prios"],
        s6_hedge_path=s16["s6_hedge_archive_path"],
        s8_primary_path=s16["s8_primary_archive_path"],
        s8_hedge_path=s16["s8_hedge_archive_path"],
        s9_primary_path=s16["s9_primary_archive_path"],
        s9_hedge_path=s16["s9_hedge_archive_path"],
        s10_primary_path=s16["s10_primary_archive_path"],
        s10_hedge_path=s16["s10_hedge_archive_path"],
        s11_primary_path=s16["s11_primary_archive_path"],
        s11_hedge_path=s16["s11_hedge_archive_path"],
        s12_5_hedge_path=s16["s12_5_hedge_archive_path"],
        s13_primary_path=s16["s13_primary_archive_path"],
        s13_hedge_path=s16["s13_hedge_archive_path"],
        s14_primary_path=s16["s14_primary_archive_path"],
        s14_hedge_path=s16["s14_hedge_archive_path"],
        s14_5_primary_path=s16["s14_5_primary_archive_path"],
        s14_5_hedge_path=s16["s14_5_hedge_archive_path"],
        s15_primary_path=s16["s15_primary_archive_path"],
        s15_hedge_path=s16["s15_hedge_archive_path"],
        primary_label="S16_DM_Primary",
        hedge_label="S16_DM_Hedge",
    )

    ab_cells: list[dict[str, Any]] = []
    for p_name, cv_out in pool_cv_outputs.items():
        r_map = dict(cv_out.get("lpnmr_routing_audit", {}) or {})
        m_names = [r.name for r in pool_members_map[p_name]]
        n_native_l2t = sum(1 for mn in m_names if mn in native_l2_true_names)
        for s_name in cv_out["strategies_order"]:
            st = cv_out["strategy_results"][s_name]
            ra = dict(r_map.get(s_name, {}) or {})
            w_vec = cv_out["strategy_weights"].get(s_name)
            tab_share = _compute_tabular_gbdt_linear_share(m_names, w_vec)
            sv_aucs = (
                _compute_canonical_subvenue_aucs(
                    y_ge, np.clip(1.0 - cv_out["oof_cal"][s_name][:, 0], 0.0, 1.0), sub_venues_ge, venues_ge
                )
                if sub_venues_ge is not None
                else {}
            )
            l2t_m = dict(st.get("l2_true_metrics", {}) or {})
            ab_cells.append(
                {
                    "pool_mode": p_name,
                    "n_models": len(m_names),
                    "n_native_l2_true_models": int(n_native_l2t),
                    "strategy": s_name,
                    "calibration_mode": str(st.get("calibration_mode", "vector_temp_bias")),
                    "l1_mean_298": float(st["l1_metrics"]["mean_298"]),
                    "l1_p10_298": float(st["l1_metrics"]["p10_298"]),
                    "l1_auc": float(st["l1_metrics"]["binary_auc"]),
                    "l1_cal_logloss": float(st["l1_metrics"]["logloss_cal"]),
                    "l2_legacy_mean_298": float(st["l2_metrics"]["mean_298"]),
                    "l2_legacy_auc": float(st["l2_metrics"]["binary_auc"]),
                    "l2_true_author_mean_298": float(l2t_m.get("mean_298", 0.0)),
                    "l2_true_author_auc": float(l2t_m.get("binary_auc", 0.0)),
                    "l2_true_author_cal_logloss": float(l2t_m.get("logloss_cal", 0.0)),
                    "subvenue_aucs": {k: round(float(v), 5) for k, v in sv_aucs.items()},
                    "tabular_gbdt_linear_weight_share": round(float(tab_share), 5),
                    "lpnmr_routing_mean_beta": float(ra.get("mean_beta", 0.0)),
                    "lpnmr_before_auc": ra.get("before_lpnmr_main_auc"),
                    "lpnmr_after_auc": ra.get("after_lpnmr_main_auc"),
                    "passes_benchmark_gate": bool(st["passes_benchmark_gate"]),
                }
            )

    # Kappa (1.12 vs 1.00 vs k*) & Theorem-2 vs mu_prefix ablation for winning primary & hedge strategies
    prim_pool = str(policy_sel["primary"]["pool_mode"])
    prim_strat = str(policy_sel["primary"]["strategy"])
    hdg_pool = str(policy_sel["hedge"]["pool_mode"])
    hdg_strat = str(policy_sel["hedge"]["strategy"])
    prim_sr = pool_cv_outputs[prim_pool]["strategy_results"][prim_strat]
    hdg_sr = pool_cv_outputs[hdg_pool]["strategy_results"][hdg_strat]
    prim_ra = dict((pool_cv_outputs[prim_pool].get("lpnmr_routing_audit", {}) or {}).get(prim_strat, {}) or {})
    hdg_ra = dict((pool_cv_outputs[hdg_pool].get("lpnmr_routing_audit", {}) or {}).get(hdg_strat, {}) or {})

    def _eval_postproc_point(
        p_name: str, s_name: str, kappa_val: float, use_t2: bool
    ) -> dict[str, Any]:
        cv_o = pool_cv_outputs[p_name]
        sr = cv_o["strategy_results"][s_name]
        pa = pool_prior_align[p_name][s_name]
        c_mode = str(sr.get("calibration_mode", "vector_temp_bias"))
        t_s = float(sr["temperature_nested_oof"])
        b_s = sr.get("class_bias_nested_oof") if c_mode in ("vector_temp_bias", "vector_temp_venue_bias") else None
        dv_s = sr.get("venue_bias_nested_oof") if c_mode == "vector_temp_venue_bias" else None
        if dv_s is not None:
            l2_cal = _apply_temperature_and_venue_bias(cv_o["l2_raw"][s_name], t_s, b_s, venues_ge, dv_s)
            l2t_cal = _apply_temperature_and_venue_bias(cv_o["l2_true_raw"][s_name], t_s, b_s, venues_ge, dv_s)
        else:
            l2_cal = _apply_temperature_and_bias(cv_o["l2_raw"][s_name], t_s, b_s)
            l2t_cal = _apply_temperature_and_bias(cv_o["l2_true_raw"][s_name], t_s, b_s)
        post = OptimalPriorityPostProcessor(
            target_eval_n=target_eval_n, decoupled=False, q_weight_kappa=float(kappa_val), use_theorem2_selection=bool(use_t2)
        )
        post.temperature_ = 1.0
        l1_s = simulate_kaggle_298_splits(
            ids=ids_ge, y_true=y_ge, oof_probs=cv_o["oof_cal"][s_name], postprocessor=post,
            force_zero_mask=fzm_ge, n_trials=n_trials, seed=seed,
        )
        l2_s = simulate_kaggle_298_splits(
            ids=ids_ge, y_true=y_ge, oof_probs=l2_cal, postprocessor=post,
            force_zero_mask=fzm_ge, n_trials=n_trials, seed=seed,
        )
        l2t_s = simulate_kaggle_298_splits(
            ids=ids_ge, y_true=y_ge, oof_probs=l2t_cal, postprocessor=post,
            force_zero_mask=fzm_ge, n_trials=n_trials, seed=seed,
        )
        te_prios = post.transform(pa["test_probs_aligned"], force_zero_mask=fzm_test)
        vk = _compute_venue_kept_breakdown(test_df, te_prios, venues=ord_venues)
        return {
            "pool_mode": p_name,
            "strategy": s_name,
            "kappa": float(kappa_val),
            "use_theorem2_selection": bool(use_t2),
            "l1_mean_298": round(float(l1_s["mean_298"]), 5),
            "l1_p10_298": round(float(l1_s["p10_298"]), 5),
            "l2_legacy_mean_298": round(float(l2_s["mean_298"]), 5),
            "l2_true_author_mean_298": round(float(l2t_s["mean_298"]), 5),
            **vk,
        }

    kappa_ablation_rows: list[dict[str, Any]] = []
    t2_ablation_rows: list[dict[str, Any]] = []
    for role_lbl, p_n, s_n, k_sel in (
        ("primary", prim_pool, prim_strat, float(policy_sel["primary"]["kappa"])),
        ("hedge", hdg_pool, hdg_strat, float(policy_sel["hedge"]["kappa"])),
    ):
        for kv in sorted(set([1.00, 1.02, 1.04, 1.06, 1.12, round(k_sel, 2)])):
            row = _eval_postproc_point(p_n, s_n, kv, False)
            row["role"] = role_lbl
            row["is_selected_kappa"] = bool(abs(kv - k_sel) < 1e-6)
            kappa_ablation_rows.append(row)
        for use_t2 in (False, True):
            row_t2 = _eval_postproc_point(p_n, s_n, k_sel, use_t2)
            row_t2["role"] = role_lbl
            t2_ablation_rows.append(row_t2)

    artifacts_s16_dir.mkdir(parents=True, exist_ok=True)
    ab_audit_payload = {
        "session": "session16_dm",
        "native_l2_true_models": native_l2_true_names,
        "lpnmr_anchor_models": [r.name for r in lpnmr_anchor_results],
        "cells": ab_cells,
    }
    (artifacts_s16_dir / "ab_pool_audit.json").write_text(
        json.dumps(ab_audit_payload, indent=2), encoding="utf-8"
    )

    s16_ablation_payload = {
        "session": "session16_dm",
        "venue_bias_calibration_ablation": venue_bias_ablation,
        "kappa_ablation": kappa_ablation_rows,
        "theorem2_vs_mu_prefix_ablation": t2_ablation_rows,
    }
    (artifacts_s16_dir / "s16_ablation_audit.json").write_text(
        json.dumps(s16_ablation_payload, indent=2), encoding="utf-8"
    )

    def _diff_vs_ref(ref_path: Path) -> dict[str, Any]:
        out_d: dict[str, Any] = {}
        if not ref_path.exists() or len(test_ids) != 596:
            return out_d
        ref_df = pd.read_csv(ref_path).sort_values("id").reset_index(drop=True)
        k_ref = ref_df["priority"].to_numpy() > 0.0
        for lbl, prios in (("primary", policy_sel["primary"]["test_prios"]), ("hedge", policy_sel["hedge"]["test_prios"])):
            cur_df = pd.DataFrame({"id": test_ids, "priority": prios}).sort_values("id").reset_index(drop=True)
            k_cur = cur_df["priority"].to_numpy() > 0.0
            added = cur_df.loc[k_cur & (~k_ref), "id"].astype(int).tolist()
            dropped = cur_df.loc[(~k_cur) & k_ref, "id"].astype(int).tolist()
            out_d[lbl] = {
                "kept_count": int(np.sum(k_cur)),
                "ref_kept_count": int(np.sum(k_ref)),
                "net_kept_diff": int(np.sum(k_cur) - np.sum(k_ref)),
                "added_count": len(added),
                "dropped_count": len(dropped),
                "total_diff_count": len(added) + len(dropped),
                "added_ids_head": added[:15],
                "dropped_ids_head": dropped[:15],
            }
        return out_d

    diff_s13h = _diff_vs_ref(Path(s16["s13_hedge_archive_path"]))
    diff_s15p = _diff_vs_ref(Path(s16["s15_primary_archive_path"]))
    diff_s15h = _diff_vs_ref(Path(s16["s15_hedge_archive_path"]))

    venue_kept_comparison: dict[str, Any] = {
        "s16_primary": _compute_venue_kept_breakdown(test_df, policy_sel["primary"]["test_prios"], venues=ord_venues),
        "s16_hedge": _compute_venue_kept_breakdown(test_df, policy_sel["hedge"]["test_prios"], venues=ord_venues),
    }
    for ref_key, ref_path_key in (
        ("s13_hedge_066876", "s13_hedge_archive_path"),
        ("s15_primary_066302", "s15_primary_archive_path"),
        ("s15_hedge_066291", "s15_hedge_archive_path"),
    ):
        rp = Path(s16[ref_path_key])
        if rp.exists() and len(test_ids) == 596:
            rdf = pd.read_csv(rp).set_index("id").loc[test_ids]
            venue_kept_comparison[ref_key] = _compute_venue_kept_breakdown(
                test_df, rdf["priority"].to_numpy(dtype=np.float64), venues=ord_venues
            )

    def _eval_l2_true_with_cal(p_n: str, s_n: str, kappa_val: float, use_t2: bool) -> dict[str, Any]:
        cv_o = pool_cv_outputs[p_n]
        sr = cv_o["strategy_results"][s_n]
        c_mode = str(sr.get("calibration_mode", "vector_temp_bias"))
        t_s = float(sr["temperature_nested_oof"])
        b_s = sr.get("class_bias_nested_oof") if c_mode in ("vector_temp_bias", "vector_temp_venue_bias") else None
        dv_s = sr.get("venue_bias_nested_oof") if c_mode == "vector_temp_venue_bias" else None
        l2t_raw = cv_o["l2_true_raw"][s_n]
        l2t_cal = (
            _apply_temperature_and_venue_bias(l2t_raw, t_s, b_s, venues_ge, dv_s)
            if dv_s is not None
            else _apply_temperature_and_bias(l2t_raw, t_s, b_s)
        )
        post = OptimalPriorityPostProcessor(
            target_eval_n=target_eval_n, decoupled=False, q_weight_kappa=float(kappa_val), use_theorem2_selection=bool(use_t2)
        )
        post.temperature_ = 1.0
        l2t_sim = simulate_kaggle_298_splits(
            ids=ids_ge, y_true=y_ge, oof_probs=l2t_cal, postprocessor=post,
            force_zero_mask=fzm_ge, n_trials=n_trials, seed=seed,
        )
        return {**l2t_sim, **_classification_and_rank_stats(y_ge, l2t_raw, l2t_cal)}

    p_l2t_metrics = _eval_l2_true_with_cal(
        prim_pool, prim_strat, float(policy_sel["primary"]["kappa"]), prim_use_t2
    )
    h_l2t_metrics = _eval_l2_true_with_cal(
        hdg_pool, hdg_strat, float(policy_sel["hedge"]["kappa"]),
        bool(opt_cfg["hedge_policy"].get("use_theorem2_selection", False)),
    )

    prim_tab_share = _compute_tabular_gbdt_linear_share(
        [r.name for r in pool_members_map[prim_pool]],
        pool_cv_outputs[prim_pool]["strategy_weights"].get(prim_strat),
    )
    hdg_tab_share = _compute_tabular_gbdt_linear_share(
        [r.name for r in pool_members_map[hdg_pool]],
        pool_cv_outputs[hdg_pool]["strategy_weights"].get(hdg_strat),
    )

    summary = _save_multi_pool_session_artifacts(
        cfg=active_cfg,
        settings=s16,
        artifacts_dir=artifacts_s16_dir,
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
        session_tag="session16_dm",
        opt_key="optimization_s16_dm",
        leaderboard_filename="leaderboard_session16_dm.csv",
        ensemble_prefix="ENSEMBLE_S16_DM",
        ensemble_family="ensemble_s16_dm",
        finalize_submissions_override=None,
        extra_summary_fields={
            "eval_only_mode": bool(eval_only),
            "ab_pool_audit_path": str(artifacts_s16_dir / "ab_pool_audit.json"),
            "s16_ablation_audit_path": str(artifacts_s16_dir / "s16_ablation_audit.json"),
            "native_l2_true_models": native_l2_true_names,
            "layer2_true_author_ensemble": dict(p_l2t_metrics),
            "layer2_true_author_hedge": dict(h_l2t_metrics),
            "layer2_true_author_ensemble_k1": dict(prim_sr.get("l2_true_metrics", {}) or {}),
            "layer2_true_author_hedge_k1": dict(hdg_sr.get("l2_true_metrics", {}) or {}),
            "primary_tabular_gbdt_linear_share": round(float(prim_tab_share), 5),
            "hedge_tabular_gbdt_linear_share": round(float(hdg_tab_share), 5),
            "lpnmr_routing_primary": prim_ra,
            "lpnmr_routing_hedge": hdg_ra,
            "nested_primary_k1": dict(prim_sr.get("l1_metrics", {}) or {}),
            "layer2_ensemble_k1": dict(prim_sr.get("l2_metrics", {}) or {}),
            "l1_mean_298_at_k1": float(prim_sr["l1_metrics"]["mean_298"]),
            "l2_mean_298_at_k1": float(prim_sr["l2_metrics"]["mean_298"]),
            "hedge_l1_mean_298_at_k1": float(hdg_sr["l1_metrics"]["mean_298"]),
            "hedge_l2_mean_298_at_k1": float(hdg_sr["l2_metrics"]["mean_298"]),
            "venue_bias_adopted_pairs": list(venue_bias_ablation["adopted_pairs"]),
            "venue_kept_comparison": venue_kept_comparison,
            "diff_vs_s13_hedge_066876": diff_s13h,
            "diff_vs_s15_primary_066302": diff_s15p,
            "diff_vs_s15_hedge_066291": diff_s15h,
        },
    )
    summary["wall_seconds"] = round(time.perf_counter() - t_start, 2)
    return summary


def load_session17_dm_settings(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session17_dm.yaml",
) -> dict[str, Any]:
    """Load Session 17 Data Mining v10 + rich_v4 Encoder YAML settings and resolve all paths."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    yaml_path = _resolve_path(root, config_path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Session 17 DM config YAML not found: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected dict in {yaml_path}, got {type(raw)}.")

    paths_cfg = dict(raw.get("paths", {}) or {})

    def _get_path(key: str, default: str) -> Path:
        val = raw.get(key, paths_cfg.get(key, default))
        return _resolve_path(root, val)

    model_search_dirs = [
        _get_path("models_s17_dir", "artifacts/session17_dm/models"),
        _get_path("models_s16_dir", "artifacts/session16_dm/models"),
        _get_path("models_s15_dir", "artifacts/session15_dm/models"),
        _get_path("models_s14_dir", "artifacts/session14_m5/models"),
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
        "artifacts_s15_dir": _get_path("artifacts_s15_dir", "artifacts/session15_dm"),
        "artifacts_s16_dir": _get_path("artifacts_s16_dir", "artifacts/session16_dm"),
        "artifacts_s17_dir": _get_path("artifacts_s17_dir", "artifacts/session17_dm"),
        "models_s15_dir": _get_path("models_s15_dir", "artifacts/session15_dm/models"),
        "models_s16_dir": _get_path("models_s16_dir", "artifacts/session16_dm/models"),
        "models_s17_dir": _get_path("models_s17_dir", "artifacts/session17_dm/models"),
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
        "s11_5_hedge_archive_path": _get_path("s11_5_hedge_archive_path", "submissions/archive/session11_5_hedge_066535.csv"),
        "s12_5_hedge_archive_path": _get_path("s12_5_hedge_archive_path", "submissions/archive/session12_5_hedge_066293.csv"),
        "s13_primary_archive_path": _get_path("s13_primary_archive_path", "submissions/archive/session13_primary_066553.csv"),
        "s13_hedge_archive_path": _get_path("s13_hedge_archive_path", "submissions/archive/session13_hedge_066876.csv"),
        "s14_primary_archive_path": _get_path("s14_primary_archive_path", "submissions/archive/session14_primary_066324.csv"),
        "s14_hedge_archive_path": _get_path("s14_hedge_archive_path", "submissions/archive/session14_hedge_066601.csv"),
        "s14_5_primary_archive_path": _get_path("s14_5_primary_archive_path", "submissions/archive/session14_5_primary_066201.csv"),
        "s14_5_hedge_archive_path": _get_path("s14_5_hedge_archive_path", "submissions/archive/session14_5_hedge_066509.csv"),
        "s15_primary_archive_path": _get_path("s15_primary_archive_path", "submissions/archive/session15_primary_066302.csv"),
        "s15_hedge_archive_path": _get_path("s15_hedge_archive_path", "submissions/archive/session15_hedge_066291.csv"),
        "s16_primary_archive_path": _get_path("s16_primary_archive_path", "submissions/archive/session16_primary_066574.csv"),
        "s16_hedge_archive_path": _get_path("s16_hedge_archive_path", "submissions/archive/session16_hedge_066810.csv"),
        "optimization_s17_dm": dict(raw.get("optimization_s17_dm", {}) or {}),
    }


def _print_session17_dm_summary(summary: dict[str, Any]) -> None:
    """Print concise Session 17 DM v10 + rich_v4 Encoder summary."""
    prim = summary["nested_primary"]
    hdg = summary["nested_hedge"]
    l2_leg = summary["layer2_ensemble"]
    l2_true = summary.get("layer2_true_author_ensemble", {}) or {}
    h_l2_true = summary.get("layer2_true_author_hedge", {}) or {}
    print(
        f"[Session 17 DM v10] Primary({summary.get('winning_pool_mode', '')}/{summary.get('winning_strategy', '')}, "
        f"k={summary.get('q_weight_kappa', 1.0):.2f}, kept={summary['forensic_primary']['test_kept_pct']:.2f}% ({summary['forensic_primary']['test_kept_count']}/596)): "
        f"L1 298={prim['mean_298']:.5f} P10={prim['p10_298']:.5f} AUC={prim['binary_auc']:.5f} "
        f"lpnmr={prim.get('subvenue_lpnmr_main', 0.0):.4f} CalLL={prim['logloss_cal']:.5f} | "
        f"L2_leg={l2_leg['mean_298']:.5f} L2_true={l2_true.get('mean_298', 0.0):.5f} | "
        f"Gate={summary['gate_passed']}"
    )
    print(
        f"[Session 17 DM v10] Hedge({summary.get('hedge_pool_mode', '')}/{summary.get('hedge_strategy', '')}, "
        f"k={summary.get('hedge_q_weight_kappa', 1.0):.2f}, kept={summary['forensic_hedge']['test_kept_pct']:.2f}% ({summary['forensic_hedge']['test_kept_count']}/596)): "
        f"L1 298={hdg['mean_298']:.5f} AUC={hdg['binary_auc']:.5f} lpnmr={hdg.get('subvenue_lpnmr_main', 0.0):.4f} "
        f"CalLL={hdg['logloss_cal']:.5f} | L2_leg={summary['layer2_hedge']['mean_298']:.5f} "
        f"L2_true={h_l2_true.get('mean_298', 0.0):.5f} | Finalized={summary.get('finalized_submissions')}"
    )


def run_session17_dm_caruana_pipeline(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    config_path: str | Path = "configs/session17_dm.yaml",
    *,
    eval_only: bool = False,
    out_dir: str | Path | None = None,
    allow_below_benchmark: bool = False,
) -> dict[str, Any]:
    """Run Session 17 DM v10 + rich_v4 Encoder 3-Pool x 5-Strategy Nested Meta-CV Pipeline."""
    t_start = time.perf_counter()
    active_cfg = cfg if cfg is not None else load_config(config_path)
    _ = profile or detect_hardware_profile()
    s17 = load_session17_dm_settings(active_cfg, config_path=config_path)
    opt_cfg = dict(s17["optimization_s17_dm"])
    opt_cfg_cv = dict(opt_cfg)
    seed = int(s17["seed"])
    set_global_determinism(seed)

    if not bool(opt_cfg.get("strict_nested_calibration", True)):
        raise ValueError("Session 17 DM requires strict_nested_calibration=True.")

    artifacts_s17_dir = Path(out_dir) if out_dir is not None else Path(s17["artifacts_s17_dir"])
    out_dir_override = Path(out_dir) if out_dir is not None else None
    models_s17_dir = Path(s17["models_s17_dir"])
    models_s16_dir = Path(s17["models_s16_dir"])
    models_s15_dir = Path(s17["models_s15_dir"])

    id_threshold = int(s17["id_threshold"])
    s1_dir = Path(s17["artifacts_dir"])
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
    venues_ge = train_ge_df["venue"].fillna("unknown").astype(str).to_numpy()
    sub_venues_ge = (
        doi_train_df.loc[ge_mask, "sub_venue"].fillna("unknown").astype(str).to_numpy()
        if doi_train_df is not None and "sub_venue" in doi_train_df.columns
        else None
    )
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

    s17_new_names = list(opt_cfg.get("s17_v10_models", []) or [])
    opt_models = [str(m) for m in (opt_cfg.get("optional_models", []) or [])]
    admitted_results, admitted_records, rejected_records = filter_models_by_quality_floor(
        candidate_models=[str(m) for m in opt_cfg["candidate_models"]],
        search_dirs=s17["model_search_dirs"],
        quality_floor=dict(opt_cfg["quality_floor"]),
        s9_encoder_names=s17_new_names,
        optional_models=opt_models,
    )
    admitted_map = {r.name: r for r in admitted_results}
    admitted_l2_true_map: dict[str, ModelResult] = {}
    native_l2_true_names: list[str] = []
    for r in admitted_results:
        r_clone, is_native = _clone_model_result_with_l2_true(r, [models_s17_dir, models_s16_dir, models_s15_dir])
        admitted_l2_true_map[r.name] = r_clone
        if is_native:
            native_l2_true_names.append(r.name)

    raw_pool_modes = opt_cfg.get("pool_modes") or {"dm_v10_pure_nonllm_champion": None}
    pool_members_map: dict[str, list[ModelResult]] = {}
    pool_members_l2_true_map: dict[str, list[ModelResult]] = {}
    for p_name, m_names in raw_pool_modes.items():
        if m_names is None:
            members = list(admitted_results)
        else:
            members = [admitted_map[str(m)] for m in m_names if str(m) in admitted_map]
            if not members:
                raise RuntimeError(f"Pool mode '{p_name}' has 0 quality-floor-admitted models.")
        pool_members_map[str(p_name)] = members
        pool_members_l2_true_map[str(p_name)] = [admitted_l2_true_map[m.name] for m in members]

    lpnmr_cfg = dict(opt_cfg.get("lpnmr_safe_routing", {}) or {})
    lpnmr_apply_pools = set(str(x) for x in (lpnmr_cfg.get("apply_only_to_pools", []) or []))
    lpnmr_anchor_names = [str(m) for m in (lpnmr_cfg.get("anchor_models", []) or [])]
    lpnmr_anchor_results = [admitted_map[m] for m in lpnmr_anchor_names if m in admitted_map]
    lpnmr_anchor_l2t_results = [admitted_l2_true_map[m] for m in lpnmr_anchor_names if m in admitted_l2_true_map]

    target_eval_n = int(opt_cfg["target_eval_n"])
    n_trials = int(opt_cfg["n_sim_trials"])
    align_cfg = dict(opt_cfg["test_prior_alignment"])
    if float(align_cfg.get("delta_oof", 0.0)) != 0.0:
        raise ValueError("Session 17 DM requires test_prior_alignment.delta_oof == 0.0.")

    shrink_alphas = [float(a) for a in align_cfg.get("per_venue_shrink_alphas", [0.25, 0.35, 0.50])]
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
        "w_l2": 0.60,
        "w_cal_ll": -0.45,
        "use_l2_true": True,
    }

    pool_cv_outputs: dict[str, dict[str, Any]] = {}
    pool_prior_align: dict[str, dict[str, dict[str, Any]]] = {}

    with resource_monitor("session17_dm_caruana_nested_cv", _LOGGER):
        for p_name, members in pool_members_map.items():
            use_lp_for_pool = bool(
                lpnmr_cfg.get("enabled", False)
                and lpnmr_anchor_results
                and (not lpnmr_apply_pools or p_name in lpnmr_apply_pools)
            )
            opt_cfg_pool = dict(opt_cfg_cv)
            if not use_lp_for_pool:
                opt_cfg_pool["lpnmr_safe_routing"] = {"enabled": False}
            cv_out = evaluate_caruana_strategies_nested_cv(
                train_ge_df=train_ge_df,
                admitted_results=members,
                opt_cfg=opt_cfg_pool,
                seed=seed,
                n_trials=n_trials,
                target_eval_n=target_eval_n,
                test_df=test_df,
                lpnmr_anchor_results=lpnmr_anchor_results if use_lp_for_pool else None,
                sub_venues_ge=sub_venues_ge,
            )
            cv_out_l2t = evaluate_caruana_strategies_nested_cv(
                train_ge_df=train_ge_df,
                admitted_results=pool_members_l2_true_map[p_name],
                opt_cfg=opt_cfg_pool,
                seed=seed,
                n_trials=n_trials,
                target_eval_n=target_eval_n,
                test_df=test_df,
                lpnmr_anchor_results=lpnmr_anchor_l2t_results if use_lp_for_pool else None,
                sub_venues_ge=sub_venues_ge,
            )
            for s_name in cv_out["strategies_order"]:
                cv_out["strategy_results"][s_name]["l2_true_metrics"] = dict(
                    cv_out_l2t["strategy_results"][s_name]["l2_metrics"]
                )
            cv_out["l2_true_raw"] = dict(cv_out_l2t["l2_raw"])
            pool_cv_outputs[p_name] = cv_out

        for p_name, cv_out in pool_cv_outputs.items():
            pool_prior_align[p_name] = {}
            for s_name in cv_out["strategies_order"]:
                st_res = cv_out["strategy_results"][s_name]
                t_star = float(st_res["temperature_nested_oof"])
                c_mode = str(st_res.get("calibration_mode", "vector_temp_bias"))
                b_star = st_res.get("class_bias_nested_oof") if c_mode == "vector_temp_bias" else None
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
        venues_ge=venues_ge,
        sub_venues_ge=sub_venues_ge,
    )

    cav_dnn_comp = compute_cav_dnn_rank_comparison(
        monitor_ids=monitor_ids,
        test_ids=test_ids,
        s9_primary_prios=policy_sel["primary"]["test_prios"],
        s9_hedge_prios=policy_sel["hedge"]["test_prios"],
        s6_hedge_path=s17["s6_hedge_archive_path"],
        s8_primary_path=s17["s8_primary_archive_path"],
        s8_hedge_path=s17["s8_hedge_archive_path"],
        s9_primary_path=s17["s9_primary_archive_path"],
        s9_hedge_path=s17["s9_hedge_archive_path"],
        s10_primary_path=s17["s10_primary_archive_path"],
        s10_hedge_path=s17["s10_hedge_archive_path"],
        s11_primary_path=s17["s11_primary_archive_path"],
        s11_hedge_path=s17["s11_hedge_archive_path"],
        s12_5_hedge_path=s17["s12_5_hedge_archive_path"],
        s13_primary_path=s17["s13_primary_archive_path"],
        s13_hedge_path=s17["s13_hedge_archive_path"],
        s14_primary_path=s17["s14_primary_archive_path"],
        s14_hedge_path=s17["s14_hedge_archive_path"],
        s14_5_primary_path=s17["s14_5_primary_archive_path"],
        s14_5_hedge_path=s17["s14_5_hedge_archive_path"],
        s15_primary_path=s17["s15_primary_archive_path"],
        s15_hedge_path=s17["s15_hedge_archive_path"],
        s16_primary_path=s17["s16_primary_archive_path"],
        s16_hedge_path=s17["s16_hedge_archive_path"],
        primary_label="S17_DM_Primary",
        hedge_label="S17_DM_Hedge",
    )

    ab_cells: list[dict[str, Any]] = []
    for p_name, cv_out in pool_cv_outputs.items():
        r_map = dict(cv_out.get("lpnmr_routing_audit", {}) or {})
        m_names = [r.name for r in pool_members_map[p_name]]
        n_native_l2t = sum(1 for mn in m_names if mn in native_l2_true_names)
        for s_name in cv_out["strategies_order"]:
            st = cv_out["strategy_results"][s_name]
            ra = dict(r_map.get(s_name, {}) or {})
            w_vec = cv_out["strategy_weights"].get(s_name)
            tab_share = _compute_tabular_gbdt_linear_share(m_names, w_vec)
            sv_aucs = (
                _compute_canonical_subvenue_aucs(
                    y_ge, np.clip(1.0 - cv_out["oof_cal"][s_name][:, 0], 0.0, 1.0), sub_venues_ge, venues_ge
                )
                if sub_venues_ge is not None
                else {}
            )
            l2t_m = dict(st.get("l2_true_metrics", {}) or {})
            ab_cells.append(
                {
                    "pool_mode": p_name,
                    "n_models": len(m_names),
                    "n_native_l2_true_models": int(n_native_l2t),
                    "strategy": s_name,
                    "calibration_mode": str(st.get("calibration_mode", "vector_temp_bias")),
                    "l1_mean_298": float(st["l1_metrics"]["mean_298"]),
                    "l1_p10_298": float(st["l1_metrics"]["p10_298"]),
                    "l1_auc": float(st["l1_metrics"]["binary_auc"]),
                    "l1_cal_logloss": float(st["l1_metrics"]["logloss_cal"]),
                    "l2_legacy_mean_298": float(st["l2_metrics"]["mean_298"]),
                    "l2_legacy_auc": float(st["l2_metrics"]["binary_auc"]),
                    "l2_true_author_mean_298": float(l2t_m.get("mean_298", 0.0)),
                    "l2_true_author_auc": float(l2t_m.get("binary_auc", 0.0)),
                    "l2_true_author_cal_logloss": float(l2t_m.get("logloss_cal", 0.0)),
                    "subvenue_aucs": {k: round(float(v), 5) for k, v in sv_aucs.items()},
                    "tabular_gbdt_linear_weight_share": round(float(tab_share), 5),
                    "lpnmr_routing_mean_beta": float(ra.get("mean_beta", 0.0)),
                    "lpnmr_before_auc": ra.get("before_lpnmr_main_auc"),
                    "lpnmr_after_auc": ra.get("after_lpnmr_main_auc"),
                    "passes_benchmark_gate": bool(st["passes_benchmark_gate"]),
                }
            )

    prim_pool = str(policy_sel["primary"]["pool_mode"])
    prim_strat = str(policy_sel["primary"]["strategy"])
    hdg_pool = str(policy_sel["hedge"]["pool_mode"])
    hdg_strat = str(policy_sel["hedge"]["strategy"])
    prim_sr = pool_cv_outputs[prim_pool]["strategy_results"][prim_strat]
    hdg_sr = pool_cv_outputs[hdg_pool]["strategy_results"][hdg_strat]
    prim_ra = dict((pool_cv_outputs[prim_pool].get("lpnmr_routing_audit", {}) or {}).get(prim_strat, {}) or {})
    hdg_ra = dict((pool_cv_outputs[hdg_pool].get("lpnmr_routing_audit", {}) or {}).get(hdg_strat, {}) or {})

    artifacts_s17_dir.mkdir(parents=True, exist_ok=True)
    ab_audit_payload = {
        "session": "session17_dm",
        "native_l2_true_models": native_l2_true_names,
        "lpnmr_anchor_models": [r.name for r in lpnmr_anchor_results],
        "cells": ab_cells,
    }
    (artifacts_s17_dir / "ab_pool_audit.json").write_text(
        json.dumps(ab_audit_payload, indent=2), encoding="utf-8"
    )

    def _diff_and_corr_vs_ref(ref_path: Path) -> dict[str, Any]:
        out_d: dict[str, Any] = {}
        if not ref_path.exists() or len(test_ids) != 596:
            return out_d
        ref_df = pd.read_csv(ref_path).sort_values("id").reset_index(drop=True)
        p_ref = ref_df["priority"].to_numpy(dtype=np.float64)
        k_ref = p_ref > 0.0
        for lbl, prios in (("primary", policy_sel["primary"]["test_prios"]), ("hedge", policy_sel["hedge"]["test_prios"])):
            cur_df = pd.DataFrame({"id": test_ids, "priority": prios}).sort_values("id").reset_index(drop=True)
            p_cur = cur_df["priority"].to_numpy(dtype=np.float64)
            k_cur = p_cur > 0.0
            added = cur_df.loc[k_cur & (~k_ref), "id"].astype(int).tolist()
            dropped = cur_df.loc[(~k_cur) & k_ref, "id"].astype(int).tolist()
            rho_all = float(spearmanr(p_cur, p_ref).statistic)
            both_kept = k_cur & k_ref
            rho_kept = float(spearmanr(p_cur[both_kept], p_ref[both_kept]).statistic) if int(np.sum(both_kept)) >= 5 else 1.0
            out_d[lbl] = {
                "kept_count": int(np.sum(k_cur)),
                "ref_kept_count": int(np.sum(k_ref)),
                "net_kept_diff": int(np.sum(k_cur) - np.sum(k_ref)),
                "added_count": len(added),
                "dropped_count": len(dropped),
                "total_diff_count": len(added) + len(dropped),
                "spearman_all": round(rho_all, 5) if np.isfinite(rho_all) else 1.0,
                "spearman_both_kept": round(rho_kept, 5) if np.isfinite(rho_kept) else 1.0,
                "added_ids_head": added[:15],
                "dropped_ids_head": dropped[:15],
            }
        return out_d

    diff_s11_5h = _diff_and_corr_vs_ref(Path(s17["s11_5_hedge_archive_path"]))
    diff_s13h = _diff_and_corr_vs_ref(Path(s17["s13_hedge_archive_path"]))
    diff_s16p = _diff_and_corr_vs_ref(Path(s17["s16_primary_archive_path"]))
    diff_s16h = _diff_and_corr_vs_ref(Path(s17["s16_hedge_archive_path"]))

    venue_kept_comparison: dict[str, Any] = {
        "s17_primary": _compute_venue_kept_breakdown(test_df, policy_sel["primary"]["test_prios"], venues=ord_venues),
        "s17_hedge": _compute_venue_kept_breakdown(test_df, policy_sel["hedge"]["test_prios"], venues=ord_venues),
    }
    for ref_key, ref_path_key in (
        ("s13_hedge_066876", "s13_hedge_archive_path"),
        ("s16_primary_066574", "s16_primary_archive_path"),
        ("s16_hedge_066810", "s16_hedge_archive_path"),
    ):
        rp = Path(s17[ref_path_key])
        if rp.exists() and len(test_ids) == 596:
            rdf = pd.read_csv(rp).set_index("id").loc[test_ids]
            venue_kept_comparison[ref_key] = _compute_venue_kept_breakdown(
                test_df, rdf["priority"].to_numpy(dtype=np.float64), venues=ord_venues
            )

    def _eval_l2_true_s17(p_n: str, s_n: str, kappa_val: float, use_t2: bool) -> dict[str, Any]:
        cv_o = pool_cv_outputs[p_n]
        sr = cv_o["strategy_results"][s_n]
        t_s = float(sr["temperature_nested_oof"])
        b_s = sr.get("class_bias_nested_oof") if sr.get("calibration_mode") == "vector_temp_bias" else None
        l2t_raw = cv_o["l2_true_raw"][s_n]
        l2t_cal = _apply_temperature_and_bias(l2t_raw, t_s, b_s)
        post = OptimalPriorityPostProcessor(
            target_eval_n=target_eval_n, decoupled=False, q_weight_kappa=float(kappa_val), use_theorem2_selection=bool(use_t2)
        )
        post.temperature_ = 1.0
        l2t_sim = simulate_kaggle_298_splits(
            ids=ids_ge, y_true=y_ge, oof_probs=l2t_cal, postprocessor=post,
            force_zero_mask=fzm_ge, n_trials=n_trials, seed=seed,
        )
        return {**l2t_sim, **_classification_and_rank_stats(y_ge, l2t_raw, l2t_cal)}

    p_l2t_metrics = _eval_l2_true_s17(prim_pool, prim_strat, float(policy_sel["primary"]["kappa"]), prim_use_t2)
    h_l2t_metrics = _eval_l2_true_s17(
        hdg_pool, hdg_strat, float(policy_sel["hedge"]["kappa"]),
        bool(opt_cfg["hedge_policy"].get("use_theorem2_selection", False)),
    )

    prim_tab_share = _compute_tabular_gbdt_linear_share(
        [r.name for r in pool_members_map[prim_pool]],
        pool_cv_outputs[prim_pool]["strategy_weights"].get(prim_strat),
    )
    hdg_tab_share = _compute_tabular_gbdt_linear_share(
        [r.name for r in pool_members_map[hdg_pool]],
        pool_cv_outputs[hdg_pool]["strategy_weights"].get(hdg_strat),
    )

    summary = _save_multi_pool_session_artifacts(
        cfg=active_cfg,
        settings=s17,
        artifacts_dir=artifacts_s17_dir,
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
        session_tag="session17_dm",
        opt_key="optimization_s17_dm",
        leaderboard_filename="leaderboard_session17_dm.csv",
        ensemble_prefix="ENSEMBLE_S17_DM",
        ensemble_family="ensemble_s17_dm",
        finalize_submissions_override=None,
        extra_summary_fields={
            "eval_only_mode": bool(eval_only),
            "ab_pool_audit_path": str(artifacts_s17_dir / "ab_pool_audit.json"),
            "native_l2_true_models": native_l2_true_names,
            "layer2_true_author_ensemble": dict(p_l2t_metrics),
            "layer2_true_author_hedge": dict(h_l2t_metrics),
            "layer2_true_author_ensemble_k1": dict(prim_sr.get("l2_true_metrics", {}) or {}),
            "layer2_true_author_hedge_k1": dict(hdg_sr.get("l2_true_metrics", {}) or {}),
            "primary_tabular_gbdt_linear_share": round(float(prim_tab_share), 5),
            "hedge_tabular_gbdt_linear_share": round(float(hdg_tab_share), 5),
            "lpnmr_routing_primary": prim_ra,
            "lpnmr_routing_hedge": hdg_ra,
            "nested_primary_k1": dict(prim_sr.get("l1_metrics", {}) or {}),
            "layer2_ensemble_k1": dict(prim_sr.get("l2_metrics", {}) or {}),
            "l1_mean_298_at_k1": float(prim_sr["l1_metrics"]["mean_298"]),
            "l2_mean_298_at_k1": float(prim_sr["l2_metrics"]["mean_298"]),
            "hedge_l1_mean_298_at_k1": float(hdg_sr["l1_metrics"]["mean_298"]),
            "hedge_l2_mean_298_at_k1": float(hdg_sr["l2_metrics"]["mean_298"]),
            "venue_kept_comparison": venue_kept_comparison,
            "diff_vs_s11_5_hedge_066535": diff_s11_5h,
            "diff_vs_s13_hedge_066876": diff_s13h,
            "diff_vs_s16_primary_066574": diff_s16p,
            "diff_vs_s16_hedge_066810": diff_s16h,
        },
    )
    summary["wall_seconds"] = round(time.perf_counter() - t_start, 2)
    return summary


def _assert_zero_llm_pure_dm(
    candidate_models: Sequence[str],
    pool_modes: dict[str, Sequence[str] | None],
    search_dirs: Sequence[Path],
) -> None:
    """Enforce Pure Non-LLM constraint: 0 Generative LLMs and 0 external LLM search dirs."""
    forbidden_tokens = ("llm_", "qwen", "gemma", "nemotron", "llama")
    all_names: list[str] = [str(m) for m in candidate_models]
    for members in pool_modes.values():
        if members is not None:
            all_names.extend(str(m) for m in members)
    bad_models = [
        nm for nm in all_names if any(tok in nm.lower() for tok in forbidden_tokens)
    ]
    if bad_models:
        raise ValueError(
            f"Session 18 is 100% Pure Non-LLM Data Mining; forbidden LLM models found: {bad_models}"
        )
    bad_dirs = [
        str(d)
        for d in search_dirs
        if any(
            tok in str(d).lower()
            for tok in ("external_llm", "session12", "session13", "session14")
        )
    ]
    if bad_dirs:
        raise ValueError(
            f"Session 18 forbids LLM search directories; found: {bad_dirs}"
        )


def fit_and_audit_gamma_linear_selection_nested(
    *,
    ids_ge: np.ndarray,
    y_ge: np.ndarray,
    fzm_ge: np.ndarray,
    venues_ge: np.ndarray,
    sub_venues_ge: np.ndarray | None,
    strata: np.ndarray,
    oof_probs_cal: np.ndarray,
    l2_probs_cal: np.ndarray,
    l2_true_probs_cal: np.ndarray,
    gamma_grid: Sequence[float] = (0.0, 0.15, 0.30, 0.50, 0.80),
    n_meta_folds: int = 5,
    n_inner_sim_trials: int = 120,
    n_eval_trials: int = 1000,
    target_eval_n: int = 298,
    seed: int = 42,
) -> dict[str, Any]:
    """Select gamma* for U = mu + gamma * p_worth strictly inside outer meta-folds (zero leakage)."""
    g_grid = sorted({float(g) for g in gamma_grid})
    if 0.0 not in g_grid:
        g_grid = [0.0] + g_grid

    ids_arr = np.asarray(ids_ge, dtype=np.int64)
    y_arr = np.asarray(y_ge, dtype=np.int64)
    fzm_arr = np.asarray(fzm_ge, dtype=bool)
    v_arr = np.asarray([str(v).strip().lower() for v in venues_ge], dtype=object)
    sv_arr = (
        np.asarray([str(v).strip().lower() for v in sub_venues_ge], dtype=object)
        if sub_venues_ge is not None
        else v_arr
    )

    skf = StratifiedKFold(n_splits=int(n_meta_folds), shuffle=True, random_state=int(seed))
    fold_gammas: list[float] = []
    fold_records: list[dict[str, Any]] = []
    va_scores_mu: list[float] = []
    va_scores_gamma: list[float] = []

    for f_idx, (m_tr, m_va) in enumerate(skf.split(np.zeros(len(y_arr)), strata)):
        best_g = 0.0
        best_inner_score = -1.0
        inner_by_g: dict[str, float] = {}
        for g_val in g_grid:
            post_in = OptimalPriorityPostProcessor(
                target_eval_n=target_eval_n,
                decoupled=False,
                q_weight_kappa=1.0,
                use_theorem2_selection=False,
                selection_gamma=float(g_val),
            )
            post_in.temperature_ = 1.0
            post_in.temperature_probs_ = 1.0
            if len(m_tr) >= 596:
                sim_in = simulate_kaggle_298_splits(
                    ids=ids_arr[m_tr],
                    y_true=y_arr[m_tr],
                    oof_probs=oof_probs_cal[m_tr],
                    postprocessor=post_in,
                    force_zero_mask=fzm_arr[m_tr],
                    n_trials=int(n_inner_sim_trials),
                    seed=int(seed) + 100 + f_idx,
                )
                sc_in = float(sim_in["mean_298"])
            else:
                pr_tr = post_in.transform(oof_probs_cal[m_tr], force_zero_mask=fzm_arr[m_tr])
                sc_in = float(exact_competition_metric(ids_arr[m_tr], y_arr[m_tr], pr_tr, return_details=False))
            inner_by_g[f"{g_val:.2f}"] = round(sc_in, 6)
            if sc_in > best_inner_score + 1e-12:
                best_inner_score = sc_in
                best_g = float(g_val)

        fold_gammas.append(best_g)
        post_va0 = OptimalPriorityPostProcessor(
            target_eval_n=target_eval_n, decoupled=False, use_theorem2_selection=False, selection_gamma=0.0
        )
        post_va0.temperature_ = 1.0
        pr_va0 = post_va0.transform(oof_probs_cal[m_va], force_zero_mask=fzm_arr[m_va])
        sc_va0 = float(exact_competition_metric(ids_arr[m_va], y_arr[m_va], pr_va0, return_details=False))

        post_vag = OptimalPriorityPostProcessor(
            target_eval_n=target_eval_n, decoupled=False, use_theorem2_selection=False, selection_gamma=best_g
        )
        post_vag.temperature_ = 1.0
        pr_vag = post_vag.transform(oof_probs_cal[m_va], force_zero_mask=fzm_arr[m_va])
        sc_vag = float(exact_competition_metric(ids_arr[m_va], y_arr[m_va], pr_vag, return_details=False))

        va_scores_mu.append(sc_va0)
        va_scores_gamma.append(sc_vag)
        fold_records.append(
            {
                "fold": int(f_idx),
                "chosen_gamma": float(best_g),
                "inner_scores": inner_by_g,
                "outer_va_mu_prefix": round(sc_va0, 6),
                "outer_va_gamma_star": round(sc_vag, 6),
            }
        )

    med_g = float(np.median(fold_gammas))
    selected_gamma_star = min(g_grid, key=lambda g: (abs(g - med_g), g))

    fixed_grid_rows: list[dict[str, Any]] = []
    for g_val in g_grid:
        post_ev = OptimalPriorityPostProcessor(
            target_eval_n=target_eval_n,
            decoupled=False,
            q_weight_kappa=1.0,
            use_theorem2_selection=False,
            selection_gamma=float(g_val),
        )
        post_ev.temperature_ = 1.0
        post_ev.temperature_probs_ = 1.0
        sim_l1 = simulate_kaggle_298_splits(
            ids=ids_arr,
            y_true=y_arr,
            oof_probs=oof_probs_cal,
            postprocessor=post_ev,
            force_zero_mask=fzm_arr,
            n_trials=int(n_eval_trials),
            seed=int(seed),
        )
        sim_l2 = simulate_kaggle_298_splits(
            ids=ids_arr,
            y_true=y_arr,
            oof_probs=l2_probs_cal,
            postprocessor=post_ev,
            force_zero_mask=fzm_arr,
            n_trials=int(n_eval_trials),
            seed=int(seed),
        )
        sim_l2t = simulate_kaggle_298_splits(
            ids=ids_arr,
            y_true=y_arr,
            oof_probs=l2_true_probs_cal,
            postprocessor=post_ev,
            force_zero_mask=fzm_arr,
            n_trials=int(n_eval_trials),
            seed=int(seed),
        )
        pr_full = post_ev.transform(oof_probs_cal, force_zero_mask=fzm_arr)
        kept_full = pr_full > 0.0

        def _kept_pct_mask(m: np.ndarray) -> float:
            return round(100.0 * float(np.mean(kept_full[m])), 3) if np.any(m) else 0.0

        m_lics_main = (sv_arr == "lics_main") if np.any(sv_arr == "lics_main") else (v_arr == "lics")
        m_cav_main = (sv_arr == "cav_main") if np.any(sv_arr == "cav_main") else (v_arr == "cav")
        m_kr_main = (sv_arr == "kr_main") if np.any(sv_arr == "kr_main") else (v_arr == "kr")
        m_lpnmr_main = (sv_arr == "lpnmr_main") if np.any(sv_arr == "lpnmr_main") else (v_arr == "lpnmr")
        m_l2 = y_arr == 2

        fixed_grid_rows.append(
            {
                "gamma": float(g_val),
                "l1_mean_298": float(sim_l1["mean_298"]),
                "l1_p10_298": float(sim_l1["p10_298"]),
                "mean_Q": float(sim_l1["mean_Q"]),
                "mean_R": float(sim_l1["mean_R"]),
                "mean_kept_pct": float(sim_l1["mean_kept_pct"]),
                "l2_legacy_mean_298": float(sim_l2["mean_298"]),
                "l2_true_author_mean_298": float(sim_l2t["mean_298"]),
                "oof_kept_pct": round(100.0 * float(np.mean(kept_full)), 3),
                "label2_recall_pct": _kept_pct_mask(m_l2),
                "label2_lics_recall_pct": _kept_pct_mask(m_l2 & m_lics_main),
                "label2_cav_recall_pct": _kept_pct_mask(m_l2 & m_cav_main),
                "lics_main_kept_pct": _kept_pct_mask(m_lics_main),
                "cav_main_kept_pct": _kept_pct_mask(m_cav_main),
                "kr_main_kept_pct": _kept_pct_mask(m_kr_main),
                "lpnmr_main_kept_pct": _kept_pct_mask(m_lpnmr_main),
            }
        )

    mu_row = next(r for r in fixed_grid_rows if abs(float(r["gamma"])) < 1e-12)
    gstar_row = next(r for r in fixed_grid_rows if abs(float(r["gamma"]) - float(selected_gamma_star)) < 1e-12)
    return {
        "gamma_grid": g_grid,
        "fold_gammas": fold_gammas,
        "selected_gamma_star": float(selected_gamma_star),
        "nested_outer_va_mu_prefix_mean": float(np.mean(va_scores_mu)),
        "nested_outer_va_gamma_star_mean": float(np.mean(va_scores_gamma)),
        "nested_outer_va_delta": float(np.mean(va_scores_gamma) - np.mean(va_scores_mu)),
        "fold_records": fold_records,
        "mu_prefix_row": mu_row,
        "gamma_star_row": gstar_row,
        "fixed_grid_rows": fixed_grid_rows,
    }


def load_session18_dm_settings(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session18_dm.yaml",
) -> dict[str, Any]:
    """Load Session 18 100% Pure Non-LLM Data Mining v11 YAML settings and resolve all paths."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    yaml_path = _resolve_path(root, config_path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Session 18 DM config YAML not found: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected dict in {yaml_path}, got {type(raw)}.")

    paths_cfg = dict(raw.get("paths", {}) or {})

    def _get_path(key: str, default: str) -> Path:
        val = raw.get(key, paths_cfg.get(key, default))
        return _resolve_path(root, val)

    # Strictly 0 LLM directories (no session12/13/14)
    model_search_dirs = [
        _get_path("models_s18_dir", "artifacts/session18_dm/models"),
        _get_path("models_s17_dir", "artifacts/session17_dm/models"),
        _get_path("models_s16_dir", "artifacts/session16_dm/models"),
        _get_path("models_s15_dir", "artifacts/session15_dm/models"),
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
        "artifacts_s15_dir": _get_path("artifacts_s15_dir", "artifacts/session15_dm"),
        "artifacts_s16_dir": _get_path("artifacts_s16_dir", "artifacts/session16_dm"),
        "artifacts_s17_dir": _get_path("artifacts_s17_dir", "artifacts/session17_dm"),
        "artifacts_s18_dir": _get_path("artifacts_s18_dir", "artifacts/session18_dm"),
        "models_s15_dir": _get_path("models_s15_dir", "artifacts/session15_dm/models"),
        "models_s16_dir": _get_path("models_s16_dir", "artifacts/session16_dm/models"),
        "models_s17_dir": _get_path("models_s17_dir", "artifacts/session17_dm/models"),
        "models_s18_dir": _get_path("models_s18_dir", "artifacts/session18_dm/models"),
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
        "s13_hedge_archive_path": _get_path("s13_hedge_archive_path", "submissions/archive/session13_hedge_066876.csv"),
        "s15_primary_archive_path": _get_path("s15_primary_archive_path", "submissions/archive/session15_primary_066302.csv"),
        "s15_hedge_archive_path": _get_path("s15_hedge_archive_path", "submissions/archive/session15_hedge_066291.csv"),
        "s16_primary_archive_path": _get_path("s16_primary_archive_path", "submissions/archive/session16_primary_066574.csv"),
        "s16_hedge_archive_path": _get_path("s16_hedge_archive_path", "submissions/archive/session16_hedge_066810.csv"),
        "s17_primary_archive_path": _get_path("s17_primary_archive_path", "submissions/archive/session17_primary_066537.csv"),
        "s17_hedge_archive_path": _get_path("s17_hedge_archive_path", "submissions/archive/session17_hedge_066265.csv"),
        "optimization_s18_dm": dict(raw.get("optimization_s18_dm", {}) or {}),
    }


def _print_session18_dm_summary(summary: dict[str, Any]) -> None:
    """Print concise Session 18 100% Pure Non-LLM Data Mining v11 summary."""
    prim = summary["nested_primary"]
    hdg = summary["nested_hedge"]
    l2_leg = summary["layer2_ensemble"]
    l2_true = summary.get("layer2_true_author_ensemble", {}) or {}
    h_l2_true = summary.get("layer2_true_author_hedge", {}) or {}
    print(
        f"[Session 18 Pure DM v11 | 0 LLMs] Primary({summary.get('winning_pool_mode', '')}/{summary.get('winning_strategy', '')}, "
        f"gamma={summary.get('primary_selection_gamma', 0.0):.2f}, k={summary.get('q_weight_kappa', 1.0):.2f}, "
        f"kept={summary['forensic_primary']['test_kept_pct']:.2f}% ({summary['forensic_primary']['test_kept_count']}/596)): "
        f"L1 298={prim['mean_298']:.5f} P10={prim['p10_298']:.5f} AUC={prim['binary_auc']:.5f} "
        f"lpnmr={prim.get('subvenue_lpnmr_main', 0.0):.4f} CalLL={prim['logloss_cal']:.5f} | "
        f"L2_leg={l2_leg['mean_298']:.5f} L2_true={l2_true.get('mean_298', 0.0):.5f} | "
        f"Gate={summary['gate_passed']}"
    )
    print(
        f"[Session 18 Pure DM v11 | 0 LLMs] Hedge({summary.get('hedge_pool_mode', '')}/{summary.get('hedge_strategy', '')}, "
        f"gamma=0.00, k={summary.get('hedge_q_weight_kappa', 1.0):.2f}, "
        f"kept={summary['forensic_hedge']['test_kept_pct']:.2f}% ({summary['forensic_hedge']['test_kept_count']}/596)): "
        f"L1 298={hdg['mean_298']:.5f} AUC={hdg['binary_auc']:.5f} lpnmr={hdg.get('subvenue_lpnmr_main', 0.0):.4f} "
        f"CalLL={hdg['logloss_cal']:.5f} | L2_leg={summary['layer2_hedge']['mean_298']:.5f} "
        f"L2_true={h_l2_true.get('mean_298', 0.0):.5f} | Finalized={summary.get('finalized_submissions')}"
    )


def run_session18_dm_caruana_pipeline(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    config_path: str | Path = "configs/session18_dm.yaml",
    *,
    eval_only: bool = False,
    out_dir: str | Path | None = None,
    allow_below_benchmark: bool = False,
) -> dict[str, Any]:
    """Run Session 18 100% Pure Non-LLM Data Mining v11 Meta-CV & Gamma Label-2 Recovery Pipeline."""
    t_start = time.perf_counter()
    active_cfg = cfg if cfg is not None else load_config(config_path)
    _ = profile or detect_hardware_profile()
    s18 = load_session18_dm_settings(active_cfg, config_path=config_path)
    opt_cfg = dict(s18["optimization_s18_dm"])
    opt_cfg_cv = dict(opt_cfg)
    seed = int(s18["seed"])
    set_global_determinism(seed)

    if not bool(opt_cfg.get("strict_nested_calibration", True)):
        raise ValueError("Session 18 DM requires strict_nested_calibration=True.")

    raw_pool_modes = opt_cfg.get("pool_modes") or {"dm_v11_pure_nonllm_elite_9": None}
    _assert_zero_llm_pure_dm(
        candidate_models=[str(m) for m in opt_cfg["candidate_models"]],
        pool_modes=raw_pool_modes,
        search_dirs=s18["model_search_dirs"],
    )

    artifacts_s18_dir = Path(out_dir) if out_dir is not None else Path(s18["artifacts_s18_dir"])
    out_dir_override = Path(out_dir) if out_dir is not None else None
    models_s18_dir = Path(s18["models_s18_dir"])
    models_s17_dir = Path(s18["models_s17_dir"])
    models_s16_dir = Path(s18["models_s16_dir"])
    models_s15_dir = Path(s18["models_s15_dir"])

    id_threshold = int(s18["id_threshold"])
    s1_dir = Path(s18["artifacts_dir"])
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
    venues_ge = train_ge_df["venue"].fillna("unknown").astype(str).to_numpy()
    sub_venues_ge = (
        doi_train_df.loc[ge_mask, "sub_venue"].fillna("unknown").astype(str).to_numpy()
        if doi_train_df is not None and "sub_venue" in doi_train_df.columns
        else None
    )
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
    strata = _make_strata(train_ge_df)

    s18_new_names = list(opt_cfg.get("s18_v11_models", []) or [])
    opt_models = [str(m) for m in (opt_cfg.get("optional_models", []) or [])]
    admitted_results, admitted_records, rejected_records = filter_models_by_quality_floor(
        candidate_models=[str(m) for m in opt_cfg["candidate_models"]],
        search_dirs=s18["model_search_dirs"],
        quality_floor=dict(opt_cfg["quality_floor"]),
        s9_encoder_names=s18_new_names,
        optional_models=opt_models,
    )
    admitted_map = {r.name: r for r in admitted_results}
    admitted_l2_true_map: dict[str, ModelResult] = {}
    native_l2_true_names: list[str] = []
    for r in admitted_results:
        r_clone, is_native = _clone_model_result_with_l2_true(
            r, [models_s18_dir, models_s17_dir, models_s16_dir, models_s15_dir]
        )
        admitted_l2_true_map[r.name] = r_clone
        if is_native:
            native_l2_true_names.append(r.name)

    pool_members_map: dict[str, list[ModelResult]] = {}
    pool_members_l2_true_map: dict[str, list[ModelResult]] = {}
    for p_name, m_names in raw_pool_modes.items():
        if m_names is None:
            members = list(admitted_results)
        else:
            members = [admitted_map[str(m)] for m in m_names if str(m) in admitted_map]
            if not members:
                raise RuntimeError(f"Pool mode '{p_name}' has 0 quality-floor-admitted models.")
        pool_members_map[str(p_name)] = members
        pool_members_l2_true_map[str(p_name)] = [admitted_l2_true_map[m.name] for m in members]

    # Pairwise Spearman collinearity audit among Pool 1 models (on OOF expected gain mu)
    first_pool_name = next(iter(pool_members_map.keys()))
    p1_members = pool_members_map[first_pool_name]
    p1_mus = {m.name: _normalize_probs(m.oof_probs_l1) @ _GAINS for m in p1_members}
    max_pair_rho = 0.0
    max_pair_names: list[str] = []
    pair_corrs: list[dict[str, Any]] = []
    for i in range(len(p1_members)):
        for j in range(i + 1, len(p1_members)):
            n_i, n_j = p1_members[i].name, p1_members[j].name
            rho = float(spearmanr(p1_mus[n_i], p1_mus[n_j]).statistic)
            pair_corrs.append({"model_a": n_i, "model_b": n_j, "spearman_mu": round(rho, 5)})
            if rho > max_pair_rho:
                max_pair_rho = rho
                max_pair_names = [n_i, n_j]

    target_eval_n = int(opt_cfg["target_eval_n"])
    n_trials = int(opt_cfg["n_sim_trials"])
    n_meta_folds = int(opt_cfg["n_meta_folds"])
    align_cfg = dict(opt_cfg["test_prior_alignment"])
    if float(align_cfg.get("delta_oof", 0.0)) != 0.0:
        raise ValueError("Session 18 DM requires test_prior_alignment.delta_oof == 0.0.")

    shrink_alphas = [float(a) for a in align_cfg.get("per_venue_shrink_alphas", [0.25, 0.35, 0.50])]
    n_sim_oof_shift = int(align_cfg.get("n_sim_oof_shift", 200))
    ord_venues = tuple(
        str(v)
        for v in (opt_cfg.get("ordinal_logit_meta_stacker", {}) or {}).get(
            "venues", ("cav", "kr", "lics", "lpnmr")
        )
    )
    prim_policy = dict(opt_cfg["primary_policy"])
    prim_use_t2 = bool(prim_policy.get("use_theorem2_selection", False))
    gamma_cfg = dict(opt_cfg.get("gamma_linear_selection", {}) or {})
    gamma_grid = [float(g) for g in gamma_cfg.get("gamma_grid", [0.0, 0.15, 0.30, 0.50, 0.80])]
    gamma_inner_trials = int(gamma_cfg.get("n_inner_sim_trials", 120))

    sel_weights = dict(opt_cfg.get("selection_score_weights", {}) or {}) or {
        "w_l1": 1.0,
        "w_p10": 0.50,
        "w_l2": 0.60,
        "w_cal_ll": -0.40,
        "use_l2_true": True,
    }

    pool_cv_outputs: dict[str, dict[str, Any]] = {}
    pool_prior_align: dict[str, dict[str, dict[str, Any]]] = {}
    gamma_ab_by_cell: dict[str, dict[str, Any]] = {}
    selection_gamma_map: dict[tuple[str, str], float] = {}

    with resource_monitor("session18_pure_dm_caruana_nested_cv", _LOGGER):
        for p_name, members in pool_members_map.items():
            opt_cfg_pool = dict(opt_cfg_cv)
            opt_cfg_pool["lpnmr_safe_routing"] = {"enabled": False}
            cv_out = evaluate_caruana_strategies_nested_cv(
                train_ge_df=train_ge_df,
                admitted_results=members,
                opt_cfg=opt_cfg_pool,
                seed=seed,
                n_trials=n_trials,
                target_eval_n=target_eval_n,
                test_df=test_df,
                sub_venues_ge=sub_venues_ge,
            )
            cv_out_l2t = evaluate_caruana_strategies_nested_cv(
                train_ge_df=train_ge_df,
                admitted_results=pool_members_l2_true_map[p_name],
                opt_cfg=opt_cfg_pool,
                seed=seed,
                n_trials=n_trials,
                target_eval_n=target_eval_n,
                test_df=test_df,
                sub_venues_ge=sub_venues_ge,
            )
            for s_name in cv_out["strategies_order"]:
                cv_out["strategy_results"][s_name]["l2_true_metrics"] = dict(
                    cv_out_l2t["strategy_results"][s_name]["l2_metrics"]
                )
            cv_out["l2_true_raw"] = dict(cv_out_l2t["l2_raw"])
            pool_cv_outputs[p_name] = cv_out

        # Nested-CV Gamma Linear Selection A/B Audit (U = mu + gamma * p_worth vs mu_prefix)
        for p_name, cv_out in pool_cv_outputs.items():
            for s_name in cv_out["strategies_order"]:
                st_res = cv_out["strategy_results"][s_name]
                t_star = float(st_res["temperature_nested_oof"])
                c_mode = str(st_res.get("calibration_mode", "vector_temp_bias"))
                b_star = st_res.get("class_bias_nested_oof") if c_mode == "vector_temp_bias" else None
                l2_cal = _apply_temperature_and_bias(cv_out["l2_raw"][s_name], t_star, b_star)
                l2t_cal = _apply_temperature_and_bias(cv_out["l2_true_raw"][s_name], t_star, b_star)
                g_audit = fit_and_audit_gamma_linear_selection_nested(
                    ids_ge=ids_ge,
                    y_ge=y_ge,
                    fzm_ge=fzm_ge,
                    venues_ge=venues_ge,
                    sub_venues_ge=sub_venues_ge,
                    strata=strata,
                    oof_probs_cal=cv_out["oof_cal"][s_name],
                    l2_probs_cal=l2_cal,
                    l2_true_probs_cal=l2t_cal,
                    gamma_grid=gamma_grid,
                    n_meta_folds=n_meta_folds,
                    n_inner_sim_trials=gamma_inner_trials,
                    n_eval_trials=n_trials,
                    target_eval_n=target_eval_n,
                    seed=seed,
                )
                cell_key = f"{p_name}__{s_name}"
                gamma_ab_by_cell[cell_key] = g_audit
                selection_gamma_map[(p_name, s_name)] = float(g_audit["selected_gamma_star"])

        for p_name, cv_out in pool_cv_outputs.items():
            pool_prior_align[p_name] = {}
            for s_name in cv_out["strategies_order"]:
                st_res = cv_out["strategy_results"][s_name]
                t_star = float(st_res["temperature_nested_oof"])
                c_mode = str(st_res.get("calibration_mode", "vector_temp_bias"))
                b_star = st_res.get("class_bias_nested_oof") if c_mode == "vector_temp_bias" else None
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

    monitor_ids = [int(x) for x in (opt_cfg.get("cav_dnn_monitor_ids") or [])]
    extra_audit_ids = [int(x) for x in (opt_cfg.get("extra_audit_ids") or [])]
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
        venues_ge=venues_ge,
        sub_venues_ge=sub_venues_ge,
        selection_gamma_map=selection_gamma_map,
    )

    cav_dnn_comp = compute_cav_dnn_rank_comparison(
        monitor_ids=monitor_ids,
        test_ids=test_ids,
        s9_primary_prios=policy_sel["primary"]["test_prios"],
        s9_hedge_prios=policy_sel["hedge"]["test_prios"],
        s6_hedge_path=s18["s6_hedge_archive_path"],
        s8_primary_path=s18["s8_primary_archive_path"],
        s8_hedge_path=s18["s8_hedge_archive_path"],
        s9_primary_path=s18["s9_primary_archive_path"],
        s9_hedge_path=s18["s9_hedge_archive_path"],
        s10_primary_path=s18["s10_primary_archive_path"],
        s10_hedge_path=s18["s10_hedge_archive_path"],
        s11_primary_path=s18["s11_primary_archive_path"],
        s11_hedge_path=s18["s11_hedge_archive_path"],
        s13_hedge_path=s18["s13_hedge_archive_path"],
        s15_primary_path=s18["s15_primary_archive_path"],
        s15_hedge_path=s18["s15_hedge_archive_path"],
        s16_primary_path=s18["s16_primary_archive_path"],
        s16_hedge_path=s18["s16_hedge_archive_path"],
        s17_primary_path=s18["s17_primary_archive_path"],
        s17_hedge_path=s18["s17_hedge_archive_path"],
        primary_label="S18_Pure_DM_Primary",
        hedge_label="S18_Pure_DM_Hedge",
    )
    extra_id_comp = compute_cav_dnn_rank_comparison(
        monitor_ids=extra_audit_ids,
        test_ids=test_ids,
        s9_primary_prios=policy_sel["primary"]["test_prios"],
        s9_hedge_prios=policy_sel["hedge"]["test_prios"],
        s6_hedge_path=s18["s6_hedge_archive_path"],
        s8_primary_path=s18["s8_primary_archive_path"],
        s8_hedge_path=s18["s8_hedge_archive_path"],
        s13_hedge_path=s18["s13_hedge_archive_path"],
        s16_primary_path=s18["s16_primary_archive_path"],
        s16_hedge_path=s18["s16_hedge_archive_path"],
        s17_primary_path=s18["s17_primary_archive_path"],
        s17_hedge_path=s18["s17_hedge_archive_path"],
        primary_label="S18_Pure_DM_Primary",
        hedge_label="S18_Pure_DM_Hedge",
    )

    ab_cells: list[dict[str, Any]] = []
    for p_name, cv_out in pool_cv_outputs.items():
        m_names = [r.name for r in pool_members_map[p_name]]
        n_native_l2t = sum(1 for mn in m_names if mn in native_l2_true_names)
        for s_name in cv_out["strategies_order"]:
            st = cv_out["strategy_results"][s_name]
            w_vec = cv_out["strategy_weights"].get(s_name)
            tab_share = _compute_tabular_gbdt_linear_share(m_names, w_vec)
            sv_aucs = (
                _compute_canonical_subvenue_aucs(
                    y_ge, np.clip(1.0 - cv_out["oof_cal"][s_name][:, 0], 0.0, 1.0), sub_venues_ge, venues_ge
                )
                if sub_venues_ge is not None
                else {}
            )
            l2t_m = dict(st.get("l2_true_metrics", {}) or {})
            ga = gamma_ab_by_cell[f"{p_name}__{s_name}"]
            ab_cells.append(
                {
                    "pool_mode": p_name,
                    "n_models": len(m_names),
                    "n_native_l2_true_models": int(n_native_l2t),
                    "strategy": s_name,
                    "calibration_mode": str(st.get("calibration_mode", "vector_temp_bias")),
                    "l1_mean_298": float(st["l1_metrics"]["mean_298"]),
                    "l1_p10_298": float(st["l1_metrics"]["p10_298"]),
                    "l1_auc": float(st["l1_metrics"]["binary_auc"]),
                    "l1_cal_logloss": float(st["l1_metrics"]["logloss_cal"]),
                    "l2_legacy_mean_298": float(st["l2_metrics"]["mean_298"]),
                    "l2_legacy_auc": float(st["l2_metrics"]["binary_auc"]),
                    "l2_true_author_mean_298": float(l2t_m.get("mean_298", 0.0)),
                    "l2_true_author_auc": float(l2t_m.get("binary_auc", 0.0)),
                    "l2_true_author_cal_logloss": float(l2t_m.get("logloss_cal", 0.0)),
                    "subvenue_aucs": {k: round(float(v), 5) for k, v in sv_aucs.items()},
                    "tabular_gbdt_linear_weight_share": round(float(tab_share), 5),
                    "selected_gamma_star": float(ga["selected_gamma_star"]),
                    "gamma_star_l1_mean_298": float(ga["gamma_star_row"]["l1_mean_298"]),
                    "gamma_star_l2_true_mean_298": float(ga["gamma_star_row"]["l2_true_author_mean_298"]),
                    "gamma_star_label2_recall_pct": float(ga["gamma_star_row"]["label2_recall_pct"]),
                    "mu_prefix_label2_recall_pct": float(ga["mu_prefix_row"]["label2_recall_pct"]),
                    "passes_benchmark_gate": bool(st["passes_benchmark_gate"]),
                }
            )

    prim_pool = str(policy_sel["primary"]["pool_mode"])
    prim_strat = str(policy_sel["primary"]["strategy"])
    prim_gamma = float(policy_sel["primary"].get("selection_gamma", 0.0))
    hdg_pool = str(policy_sel["hedge"]["pool_mode"])
    hdg_strat = str(policy_sel["hedge"]["strategy"])
    prim_sr = pool_cv_outputs[prim_pool]["strategy_results"][prim_strat]
    hdg_sr = pool_cv_outputs[hdg_pool]["strategy_results"][hdg_strat]

    artifacts_s18_dir.mkdir(parents=True, exist_ok=True)
    ab_audit_payload = {
        "session": "session18_dm",
        "zero_llm_verified": True,
        "native_l2_true_models": native_l2_true_names,
        "pool1_max_pairwise_spearman_mu": round(float(max_pair_rho), 5),
        "pool1_max_pairwise_models": max_pair_names,
        "pool1_pairwise_spearman_mu": pair_corrs,
        "cells": ab_cells,
    }
    (artifacts_s18_dir / "ab_pool_audit.json").write_text(
        json.dumps(ab_audit_payload, indent=2), encoding="utf-8"
    )
    gamma_audit_payload = {
        "session": "session18_dm",
        "primary_cell": f"{prim_pool}__{prim_strat}",
        "primary_selected_gamma": prim_gamma,
        "hedge_cell": f"{hdg_pool}__{hdg_strat}",
        "hedge_selected_gamma": 0.0,
        "by_cell": gamma_ab_by_cell,
    }
    (artifacts_s18_dir / "gamma_ab_audit.json").write_text(
        json.dumps(gamma_audit_payload, indent=2), encoding="utf-8"
    )

    def _diff_and_corr_vs_ref(ref_path: Path) -> dict[str, Any]:
        out_d: dict[str, Any] = {}
        if not ref_path.exists() or len(test_ids) != 596:
            return out_d
        ref_df = pd.read_csv(ref_path).sort_values("id").reset_index(drop=True)
        p_ref = ref_df["priority"].to_numpy(dtype=np.float64)
        k_ref = p_ref > 0.0
        for lbl, prios in (("primary", policy_sel["primary"]["test_prios"]), ("hedge", policy_sel["hedge"]["test_prios"])):
            cur_df = pd.DataFrame({"id": test_ids, "priority": prios}).sort_values("id").reset_index(drop=True)
            p_cur = cur_df["priority"].to_numpy(dtype=np.float64)
            k_cur = p_cur > 0.0
            added = cur_df.loc[k_cur & (~k_ref), "id"].astype(int).tolist()
            dropped = cur_df.loc[(~k_cur) & k_ref, "id"].astype(int).tolist()
            rho_all = float(spearmanr(p_cur, p_ref).statistic)
            both_kept = k_cur & k_ref
            rho_kept = float(spearmanr(p_cur[both_kept], p_ref[both_kept]).statistic) if int(np.sum(both_kept)) >= 5 else 1.0
            out_d[lbl] = {
                "kept_count": int(np.sum(k_cur)),
                "ref_kept_count": int(np.sum(k_ref)),
                "net_kept_diff": int(np.sum(k_cur) - np.sum(k_ref)),
                "added_count": len(added),
                "dropped_count": len(dropped),
                "total_diff_count": len(added) + len(dropped),
                "spearman_all": round(rho_all, 5) if np.isfinite(rho_all) else 1.0,
                "spearman_both_kept": round(rho_kept, 5) if np.isfinite(rho_kept) else 1.0,
                "added_ids_head": added[:15],
                "dropped_ids_head": dropped[:15],
            }
        return out_d

    diff_s13h = _diff_and_corr_vs_ref(Path(s18["s13_hedge_archive_path"]))
    diff_s16h = _diff_and_corr_vs_ref(Path(s18["s16_hedge_archive_path"]))
    diff_s17p = _diff_and_corr_vs_ref(Path(s18["s17_primary_archive_path"]))
    diff_s17h = _diff_and_corr_vs_ref(Path(s18["s17_hedge_archive_path"]))

    venue_kept_comparison: dict[str, Any] = {
        "s18_primary": _compute_venue_kept_breakdown(test_df, policy_sel["primary"]["test_prios"], venues=ord_venues),
        "s18_hedge": _compute_venue_kept_breakdown(test_df, policy_sel["hedge"]["test_prios"], venues=ord_venues),
    }
    for ref_key, ref_path_key in (
        ("s13_hedge_066876", "s13_hedge_archive_path"),
        ("s16_hedge_066810", "s16_hedge_archive_path"),
        ("s17_primary_066537", "s17_primary_archive_path"),
    ):
        rp = Path(s18[ref_path_key])
        if rp.exists() and len(test_ids) == 596:
            rdf = pd.read_csv(rp).set_index("id").loc[test_ids]
            venue_kept_comparison[ref_key] = _compute_venue_kept_breakdown(
                test_df, rdf["priority"].to_numpy(dtype=np.float64), venues=ord_venues
            )

    def _eval_l2_true_s18(p_n: str, s_n: str, kappa_val: float, use_t2: bool, sel_gamma: float) -> dict[str, Any]:
        cv_o = pool_cv_outputs[p_n]
        sr = cv_o["strategy_results"][s_n]
        t_s = float(sr["temperature_nested_oof"])
        b_s = sr.get("class_bias_nested_oof") if sr.get("calibration_mode") == "vector_temp_bias" else None
        l2t_raw = cv_o["l2_true_raw"][s_n]
        l2t_cal = _apply_temperature_and_bias(l2t_raw, t_s, b_s)
        post = OptimalPriorityPostProcessor(
            target_eval_n=target_eval_n,
            decoupled=False,
            q_weight_kappa=float(kappa_val),
            use_theorem2_selection=bool(use_t2),
            selection_gamma=float(sel_gamma),
        )
        post.temperature_ = 1.0
        l2t_sim = simulate_kaggle_298_splits(
            ids=ids_ge, y_true=y_ge, oof_probs=l2t_cal, postprocessor=post,
            force_zero_mask=fzm_ge, n_trials=n_trials, seed=seed,
        )
        return {**l2t_sim, **_classification_and_rank_stats(y_ge, l2t_raw, l2t_cal)}

    p_l2t_metrics = _eval_l2_true_s18(prim_pool, prim_strat, float(policy_sel["primary"]["kappa"]), prim_use_t2, prim_gamma)
    h_l2t_metrics = _eval_l2_true_s18(
        hdg_pool, hdg_strat, float(policy_sel["hedge"]["kappa"]),
        bool(opt_cfg["hedge_policy"].get("use_theorem2_selection", False)), 0.0,
    )

    prim_tab_share = _compute_tabular_gbdt_linear_share(
        [r.name for r in pool_members_map[prim_pool]],
        pool_cv_outputs[prim_pool]["strategy_weights"].get(prim_strat),
    )
    hdg_tab_share = _compute_tabular_gbdt_linear_share(
        [r.name for r in pool_members_map[hdg_pool]],
        pool_cv_outputs[hdg_pool]["strategy_weights"].get(hdg_strat),
    )

    summary = _save_multi_pool_session_artifacts(
        cfg=active_cfg,
        settings=s18,
        artifacts_dir=artifacts_s18_dir,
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
        session_tag="session18_dm",
        opt_key="optimization_s18_dm",
        leaderboard_filename="leaderboard_session18_dm.csv",
        ensemble_prefix="ENSEMBLE_S18_PURE_DM",
        ensemble_family="ensemble_s18_pure_dm",
        finalize_submissions_override=None,
        extra_summary_fields={
            "zero_llm_verified": True,
            "eval_only_mode": bool(eval_only),
            "ab_pool_audit_path": str(artifacts_s18_dir / "ab_pool_audit.json"),
            "gamma_ab_audit_path": str(artifacts_s18_dir / "gamma_ab_audit.json"),
            "primary_selection_gamma": float(prim_gamma),
            "hedge_selection_gamma": 0.0,
            "primary_gamma_ab": gamma_ab_by_cell[f"{prim_pool}__{prim_strat}"],
            "hedge_gamma_ab": gamma_ab_by_cell[f"{hdg_pool}__{hdg_strat}"],
            "native_l2_true_models": native_l2_true_names,
            "pool1_max_pairwise_spearman_mu": round(float(max_pair_rho), 5),
            "pool1_max_pairwise_models": max_pair_names,
            "layer2_true_author_ensemble": dict(p_l2t_metrics),
            "layer2_true_author_hedge": dict(h_l2t_metrics),
            "layer2_true_author_ensemble_k1": dict(prim_sr.get("l2_true_metrics", {}) or {}),
            "layer2_true_author_hedge_k1": dict(hdg_sr.get("l2_true_metrics", {}) or {}),
            "primary_tabular_gbdt_linear_share": round(float(prim_tab_share), 5),
            "hedge_tabular_gbdt_linear_share": round(float(hdg_tab_share), 5),
            "nested_primary_k1": dict(prim_sr.get("l1_metrics", {}) or {}),
            "layer2_ensemble_k1": dict(prim_sr.get("l2_metrics", {}) or {}),
            "l1_mean_298_at_k1": float(prim_sr["l1_metrics"]["mean_298"]),
            "l2_mean_298_at_k1": float(prim_sr["l2_metrics"]["mean_298"]),
            "hedge_l1_mean_298_at_k1": float(hdg_sr["l1_metrics"]["mean_298"]),
            "hedge_l2_mean_298_at_k1": float(hdg_sr["l2_metrics"]["mean_298"]),
            "extra_id_audit": extra_id_comp,
            "venue_kept_comparison": venue_kept_comparison,
            "diff_vs_s13_hedge_066876": diff_s13h,
            "diff_vs_s16_hedge_066810": diff_s16h,
            "diff_vs_s17_primary_066537": diff_s17p,
            "diff_vs_s17_hedge_066265": diff_s17h,
        },
    )
    summary["wall_seconds"] = round(time.perf_counter() - t_start, 2)
    return summary


def fit_lpnmr_year_bayesian_offset_nested(
    *,
    oof_probs_cal: np.ndarray,
    l2_probs_cal: np.ndarray,
    l2_true_probs_cal: np.ndarray,
    test_probs_cal: np.ndarray,
    y_ge: np.ndarray,
    venues_ge: Sequence[str] | np.ndarray,
    years_ge: Sequence[int] | np.ndarray,
    venues_test: Sequence[str] | np.ndarray,
    years_test: Sequence[int] | np.ndarray,
    strata: np.ndarray,
    target_venue: str = "lpnmr",
    reg_lam_grid: Sequence[float] = (3.0, 6.0, 12.0),
    n_meta_folds: int = 5,
    seed: int = 42,
    require_dual_improvement: bool = True,
) -> dict[str, Any]:
    """LPNMR-only Bayesian (year) logit calibration inside strict Nested 5-Fold Meta-CV.

    Fits 2 regularized parameters ``(a_yr, b_yr)`` per ``lpnmr`` year ONLY on ``meta_tr`` rows
    where ``venue == target_venue`` (``reg_lam`` selected via inner CV on ``meta_tr``).
    Every non-``lpnmr`` row (``cav``, ``kr``, ``lics``) is strictly untouched
    (``non_lpnmr_max_abs_diff == 0.0``). Adopted ONLY if BOTH outer-OOF ``lpnmr`` AUC improves
    AND ``lpnmr`` NLL decreases.
    """
    p_oof_in = _normalize_probs(oof_probs_cal)
    p_l2_in = _normalize_probs(l2_probs_cal)
    p_l2t_in = _normalize_probs(l2_true_probs_cal)
    p_te_in = _normalize_probs(test_probs_cal)
    y_arr = np.asarray(y_ge, dtype=np.int64)
    v_ge = np.array([str(v).strip().lower() for v in venues_ge], dtype=object)
    yr_ge = np.asarray(years_ge, dtype=np.int64)
    v_te = np.array([str(v).strip().lower() for v in venues_test], dtype=object)
    yr_te = np.asarray(years_test, dtype=np.int64)
    tv = str(target_venue).strip().lower()
    lam_grid = [float(x) for x in reg_lam_grid]
    gain_centered = _GAINS - 0.50

    is_tv_ge = v_ge == tv
    is_tv_te = v_te == tv
    if int(np.sum(is_tv_ge)) < 15:
        return {
            "adopted": False,
            "reason": "insufficient_target_venue_rows",
            "non_lpnmr_max_abs_diff": 0.0,
            "oof_probs": p_oof_in,
            "l2_probs": p_l2_in,
            "l2_true_probs": p_l2t_in,
            "test_probs": p_te_in,
        }

    z_oof_in = _probs_to_centered_logits(p_oof_in)
    z_l2_in = _probs_to_centered_logits(p_l2_in)
    z_l2t_in = _probs_to_centered_logits(p_l2t_in)
    z_te_in = _probs_to_centered_logits(p_te_in)

    def _fit_year_params(z_fit: np.ndarray, y_fit: np.ndarray, yr_fit: np.ndarray, lam: float) -> dict[int, tuple[float, float]]:
        uniq_yrs = sorted(int(u) for u in np.unique(yr_fit))
        params: dict[int, tuple[float, float]] = {}
        for yr in uniq_yrs:
            m = yr_fit == yr
            if int(np.sum(m)) < 3:
                params[yr] = (0.0, 0.0)
                continue
            zy = z_fit[m]
            yy = y_fit[m] - 1

            def _obj(theta: np.ndarray) -> float:
                a_v, b_v = float(theta[0]), float(theta[1])
                z_adj = zy.copy()
                z_adj[:, 1:] += a_v
                z_adj += b_v * gain_centered[None, :]
                z_adj -= np.max(z_adj, axis=1, keepdims=True)
                lse = np.log(np.sum(np.exp(z_adj), axis=1))
                nll_sum = float(np.sum(lse - z_adj[np.arange(len(yy)), yy]))
                return nll_sum + 0.5 * float(lam) * (a_v * a_v + b_v * b_v)

            res = minimize(_obj, np.zeros(2, dtype=np.float64), method="L-BFGS-B", bounds=[(-2.5, 2.5), (-2.0, 2.0)])
            params[yr] = (float(res.x[0]), float(res.x[1]))
        return params

    def _apply_year_params(
        probs_base: np.ndarray,
        z_base: np.ndarray,
        v_mask: np.ndarray,
        yr_arr: np.ndarray,
        params: dict[int, tuple[float, float]],
    ) -> np.ndarray:
        out = probs_base.copy()
        idx_tv = np.flatnonzero(v_mask)
        if len(idx_tv) == 0:
            return out
        z_adj = z_base[idx_tv].copy()
        for local_i, g_i in enumerate(idx_tv.tolist()):
            a_v, b_v = params.get(int(yr_arr[g_i]), (0.0, 0.0))
            if a_v != 0.0 or b_v != 0.0:
                z_adj[local_i, 1:] += a_v
                z_adj[local_i] += b_v * gain_centered
        out[idx_tv] = _softmax(z_adj)
        return out

    skf = StratifiedKFold(n_splits=int(n_meta_folds), shuffle=True, random_state=int(seed))
    oof_cand = p_oof_in.copy()
    fold_lams: list[float] = []
    fold_params_list: list[dict[int, tuple[float, float]]] = []

    for fold_idx, (meta_tr, meta_va) in enumerate(skf.split(np.zeros(len(y_arr)), strata)):
        tr_tv = meta_tr[is_tv_ge[meta_tr]]
        va_tv = meta_va[is_tv_ge[meta_va]]
        if len(tr_tv) < 12:
            fold_lams.append(lam_grid[0])
            fold_params_list.append({})
            continue

        y_tr_tv = y_arr[tr_tv]
        yr_tr_tv = yr_ge[tr_tv]
        z_tr_tv = z_oof_in[tr_tv]
        inner_k = min(4, max(2, int(np.min(np.bincount((y_tr_tv > 1).astype(np.int64))))))
        in_skf = StratifiedKFold(n_splits=inner_k, shuffle=True, random_state=int(seed) + 71 + fold_idx)
        best_lam = lam_grid[0]
        best_obj = float("inf")
        for lam in lam_grid:
            in_oof = p_oof_in[tr_tv].copy()
            for itr, iva in in_skf.split(np.zeros(len(tr_tv)), (y_tr_tv > 1).astype(np.int64)):
                pm = _fit_year_params(z_tr_tv[itr], y_tr_tv[itr], yr_tr_tv[itr], lam)
                in_oof[iva] = _apply_year_params(
                    p_oof_in[tr_tv[iva]], z_tr_tv[iva], np.ones(len(iva), dtype=bool), yr_tr_tv[iva], pm
                )
            nll_in = float(log_loss(y_tr_tv, in_oof, labels=[1, 2, 3, 4, 5]))
            yw_in = (y_tr_tv > 1).astype(np.int64)
            auc_in = float(roc_auc_score(yw_in, 1.0 - in_oof[:, 0])) if np.unique(yw_in).size == 2 else 0.5
            score_in = nll_in - 0.25 * auc_in
            if score_in < best_obj:
                best_obj = score_in
                best_lam = lam

        fold_lams.append(float(best_lam))
        pm_fold = _fit_year_params(z_tr_tv, y_tr_tv, yr_tr_tv, best_lam)
        fold_params_list.append(pm_fold)
        if len(va_tv) > 0:
            oof_cand[va_tv] = _apply_year_params(
                p_oof_in[va_tv], z_oof_in[va_tv], np.ones(len(va_tv), dtype=bool), yr_ge[va_tv], pm_fold
            )

    all_yrs = sorted({yr for pm in fold_params_list for yr in pm.keys()})
    avg_params: dict[int, tuple[float, float]] = {}
    for yr in all_yrs:
        a_vals = [pm.get(yr, (0.0, 0.0))[0] for pm in fold_params_list]
        b_vals = [pm.get(yr, (0.0, 0.0))[1] for pm in fold_params_list]
        avg_params[yr] = (float(np.mean(a_vals)), float(np.mean(b_vals)))

    l2_cand = _apply_year_params(p_l2_in, z_l2_in, is_tv_ge, yr_ge, avg_params)
    l2t_cand = _apply_year_params(p_l2t_in, z_l2t_in, is_tv_ge, yr_ge, avg_params)
    te_cand = _apply_year_params(p_te_in, z_te_in, is_tv_te, yr_te, avg_params)

    non_tv_ge = ~is_tv_ge
    non_tv_te = ~is_tv_te
    non_lpnmr_diff = max(
        float(np.max(np.abs(oof_cand[non_tv_ge] - p_oof_in[non_tv_ge]))) if np.any(non_tv_ge) else 0.0,
        float(np.max(np.abs(l2_cand[non_tv_ge] - p_l2_in[non_tv_ge]))) if np.any(non_tv_ge) else 0.0,
        float(np.max(np.abs(l2t_cand[non_tv_ge] - p_l2t_in[non_tv_ge]))) if np.any(non_tv_ge) else 0.0,
        float(np.max(np.abs(te_cand[non_tv_te] - p_te_in[non_tv_te]))) if np.any(non_tv_te) else 0.0,
    )
    if non_lpnmr_diff > 0.0:
        raise RuntimeError(f"LPNMR-only year offset leaked to non-lpnmr rows: max_abs_diff={non_lpnmr_diff}")

    yw_tv = (y_arr[is_tv_ge] > 1).astype(np.int64)
    auc_before = float(roc_auc_score(yw_tv, 1.0 - p_oof_in[is_tv_ge, 0])) if np.unique(yw_tv).size == 2 else 0.5
    auc_after = float(roc_auc_score(yw_tv, 1.0 - oof_cand[is_tv_ge, 0])) if np.unique(yw_tv).size == 2 else 0.5
    nll_before = float(log_loss(y_arr[is_tv_ge], p_oof_in[is_tv_ge], labels=[1, 2, 3, 4, 5]))
    nll_after = float(log_loss(y_arr[is_tv_ge], oof_cand[is_tv_ge], labels=[1, 2, 3, 4, 5]))

    dual_ok = (auc_after > auc_before + 1e-6) and (nll_after < nll_before - 1e-6)
    adopted = bool(dual_ok if require_dual_improvement else (nll_after < nll_before))

    return {
        "adopted": adopted,
        "target_venue": tv,
        "reg_lam_grid": lam_grid,
        "fold_lams": fold_lams,
        "avg_year_params": {str(k): {"a": round(v[0], 5), "b": round(v[1], 5)} for k, v in avg_params.items()},
        "lpnmr_auc_before": round(auc_before, 5),
        "lpnmr_auc_after": round(auc_after, 5),
        "lpnmr_auc_delta": round(auc_after - auc_before, 5),
        "lpnmr_nll_before": round(nll_before, 5),
        "lpnmr_nll_after": round(nll_after, 5),
        "lpnmr_nll_delta": round(nll_after - nll_before, 5),
        "non_lpnmr_max_abs_diff": float(non_lpnmr_diff),
        "oof_probs": oof_cand if adopted else p_oof_in,
        "l2_probs": l2_cand if adopted else p_l2_in,
        "l2_true_probs": l2t_cand if adopted else p_l2t_in,
        "test_probs": te_cand if adopted else p_te_in,
    }


def load_session19_dm_settings(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session19_dm.yaml",
) -> dict[str, Any]:
    """Load Session 19 100% Pure Non-LLM Data Mining v12 YAML settings and resolve all paths."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    yaml_path = _resolve_path(root, config_path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Session 19 DM config YAML not found: {yaml_path}")
    with yaml_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    paths_cfg = dict(raw.get("paths", {}) or {})

    def _get_path(key: str, default: str) -> Path:
        val = raw.get(key, paths_cfg.get(key, default))
        return _resolve_path(root, val)

    model_search_dirs = [
        _get_path("models_s19_dir", "artifacts/session19_dm/models"),
        _get_path("models_s18_dir", "artifacts/session18_dm/models"),
        _get_path("models_s17_dir", "artifacts/session17_dm/models"),
        _get_path("models_s16_dir", "artifacts/session16_dm/models"),
        _get_path("models_s15_dir", "artifacts/session15_dm/models"),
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
        "artifacts_s15_dir": _get_path("artifacts_s15_dir", "artifacts/session15_dm"),
        "artifacts_s16_dir": _get_path("artifacts_s16_dir", "artifacts/session16_dm"),
        "artifacts_s17_dir": _get_path("artifacts_s17_dir", "artifacts/session17_dm"),
        "artifacts_s18_dir": _get_path("artifacts_s18_dir", "artifacts/session18_dm"),
        "artifacts_s19_dir": _get_path("artifacts_s19_dir", "artifacts/session19_dm"),
        "models_s15_dir": _get_path("models_s15_dir", "artifacts/session15_dm/models"),
        "models_s16_dir": _get_path("models_s16_dir", "artifacts/session16_dm/models"),
        "models_s17_dir": _get_path("models_s17_dir", "artifacts/session17_dm/models"),
        "models_s18_dir": _get_path("models_s18_dir", "artifacts/session18_dm/models"),
        "models_s19_dir": _get_path("models_s19_dir", "artifacts/session19_dm/models"),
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
        "s13_hedge_archive_path": _get_path("s13_hedge_archive_path", "submissions/archive/session13_hedge_066876.csv"),
        "s15_primary_archive_path": _get_path("s15_primary_archive_path", "submissions/archive/session15_primary_066302.csv"),
        "s15_hedge_archive_path": _get_path("s15_hedge_archive_path", "submissions/archive/session15_hedge_066291.csv"),
        "s16_primary_archive_path": _get_path("s16_primary_archive_path", "submissions/archive/session16_primary_066574.csv"),
        "s16_hedge_archive_path": _get_path("s16_hedge_archive_path", "submissions/archive/session16_hedge_066810.csv"),
        "s17_primary_archive_path": _get_path("s17_primary_archive_path", "submissions/archive/session17_primary_066537.csv"),
        "s17_hedge_archive_path": _get_path("s17_hedge_archive_path", "submissions/archive/session17_hedge_066265.csv"),
        "s18_primary_archive_path": _get_path("s18_primary_archive_path", "submissions/archive/session18_primary_066615.csv"),
        "s18_hedge_archive_path": _get_path("s18_hedge_archive_path", "submissions/archive/session18_hedge_066394.csv"),
        "optimization_s19_dm": dict(raw.get("optimization_s19_dm", {}) or {}),
    }


def _print_session19_dm_summary(summary: dict[str, Any]) -> None:
    """Print concise Session 19 100% Pure Non-LLM Data Mining v12 summary."""
    prim = summary["nested_primary"]
    hdg = summary["nested_hedge"]
    l2_leg = summary["layer2_ensemble"]
    l2_true = summary.get("layer2_true_author_ensemble", {}) or {}
    h_l2_true = summary.get("layer2_true_author_hedge", {}) or {}
    print(
        f"[Session 19 Pure DM v12 | 0 LLMs] Primary({summary.get('winning_pool_mode', '')}/{summary.get('winning_strategy', '')}, "
        f"gamma={summary.get('primary_selection_gamma', 0.0):.2f}, k={summary.get('q_weight_kappa', 1.0):.2f}, "
        f"kept={summary['forensic_primary']['test_kept_pct']:.2f}% ({summary['forensic_primary']['test_kept_count']}/596)): "
        f"L1 298={prim['mean_298']:.5f} P10={prim['p10_298']:.5f} AUC={prim['binary_auc']:.5f} "
        f"lpnmr={prim.get('subvenue_lpnmr_main', 0.0):.4f} CalLL={prim['logloss_cal']:.5f} | "
        f"L2_leg={l2_leg['mean_298']:.5f} L2_true={l2_true.get('mean_298', 0.0):.5f} | "
        f"Gate={summary['gate_passed']}"
    )
    print(
        f"[Session 19 Pure DM v12 | 0 LLMs] Hedge[{summary.get('hedge_branch_selected', '')}]({summary.get('hedge_pool_mode', '')}/{summary.get('hedge_strategy', '')}, "
        f"gamma={summary.get('hedge_selection_gamma', 0.0):.2f}, k={summary.get('hedge_q_weight_kappa', 1.0):.2f}, "
        f"kept={summary['forensic_hedge']['test_kept_pct']:.2f}% ({summary['forensic_hedge']['test_kept_count']}/596)): "
        f"L1 298={hdg['mean_298']:.5f} AUC={hdg['binary_auc']:.5f} lpnmr={hdg.get('subvenue_lpnmr_main', 0.0):.4f} "
        f"CalLL={hdg['logloss_cal']:.5f} | L2_leg={summary['layer2_hedge']['mean_298']:.5f} "
        f"L2_true={h_l2_true.get('mean_298', 0.0):.5f} | Finalized={summary.get('finalized_submissions')}"
    )


def run_session19_dm_caruana_pipeline(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    config_path: str | Path = "configs/session19_dm.yaml",
    *,
    eval_only: bool = False,
    out_dir: str | Path | None = None,
    allow_below_benchmark: bool = False,
) -> dict[str, Any]:
    """Run Session 19 100% Pure Non-LLM Data Mining v12 Meta-CV, Stage-2 Cap, LPNMR Year Calibration & Unclamped Cutoff."""
    t_start = time.perf_counter()
    active_cfg = cfg if cfg is not None else load_config(config_path)
    _ = profile or detect_hardware_profile()
    s19 = load_session19_dm_settings(active_cfg, config_path=config_path)
    opt_cfg = dict(s19["optimization_s19_dm"])
    seed = int(s19["seed"])
    set_global_determinism(seed)

    if not bool(opt_cfg.get("strict_nested_calibration", True)):
        raise ValueError("Session 19 DM requires strict_nested_calibration=True.")

    raw_pool_modes = opt_cfg.get("pool_modes") or {"dm_v12_pure_nonllm_stage1_only": None}
    _assert_zero_llm_pure_dm(
        candidate_models=[str(m) for m in opt_cfg["candidate_models"]],
        pool_modes=raw_pool_modes,
        search_dirs=s19["model_search_dirs"],
    )

    artifacts_s19_dir = Path(out_dir) if out_dir is not None else Path(s19["artifacts_s19_dir"])
    out_dir_override = Path(out_dir) if out_dir is not None else None
    models_s19_dir = Path(s19["models_s19_dir"])
    models_s18_dir = Path(s19["models_s18_dir"])
    models_s17_dir = Path(s19["models_s17_dir"])
    models_s16_dir = Path(s19["models_s16_dir"])
    models_s15_dir = Path(s19["models_s15_dir"])

    id_threshold = int(s19["id_threshold"])
    s1_dir = Path(s19["artifacts_dir"])
    train_df = pd.read_parquet(s1_dir / "train_clean.parquet")
    test_df = pd.read_parquet(s1_dir / "test_clean.parquet")
    doi_p = s1_dir / "doi_forensics_train.parquet"
    doi_train_df = pd.read_parquet(doi_p) if doi_p.exists() else None

    ge_mask = train_df["id"].to_numpy(dtype=np.int64) >= id_threshold
    train_ge_df = train_df.loc[ge_mask].reset_index(drop=True)
    ids_ge = train_ge_df["id"].to_numpy(dtype=np.int64)
    y_ge = train_ge_df["Label"].to_numpy(dtype=np.int64)
    venues_ge = train_ge_df["venue"].fillna("unknown").astype(str).to_numpy()
    years_ge = pd.to_numeric(train_ge_df["year"], errors="coerce").fillna(0).astype(np.int64).to_numpy()
    venues_test = test_df["venue"].fillna("unknown").astype(str).to_numpy()
    years_test = pd.to_numeric(test_df["year"], errors="coerce").fillna(0).astype(np.int64).to_numpy()
    sub_venues_ge = (
        doi_train_df.loc[ge_mask, "sub_venue"].fillna("unknown").astype(str).to_numpy()
        if doi_train_df is not None and "sub_venue" in doi_train_df.columns
        else None
    )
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
    strata = _make_strata(train_ge_df)

    opt_models = [
        "ft_ce_pair_persona_mxbai_v12_fp32",
        "ft_ce_rag_exemplar_bgem3_v12",
        "ft_bge_m3_v12_rich_v4_1024",
    ]
    s19_new_names = list(opt_cfg.get("s19_v12_models", []) or [])
    q_floor = dict(opt_cfg["quality_floor"])
    admitted_results, admitted_records, rejected_records = filter_models_by_quality_floor(
        candidate_models=[str(m) for m in opt_cfg["candidate_models"]],
        search_dirs=s19["model_search_dirs"],
        quality_floor=q_floor,
        s9_encoder_names=s19_new_names,
        optional_models=opt_models,
    )

    min_s19_enc_auc = float(q_floor.get("min_s19_encoder_auc", 0.795))
    s19_enc_set = {"ft_ce_rag_exemplar_bgem3_v12", "ft_bge_m3_v12_rich_v4_1024", "ft_ce_pair_persona_mxbai_v12_fp32"}
    filtered_admitted: list[ModelResult] = []
    for r in admitted_results:
        if r.name in s19_enc_set and float(r.metrics_l1.get("binary_auc", 0.0)) < min_s19_enc_auc:
            rejected_records.append({"name": r.name, "reason": f"s19_encoder_auc<{min_s19_enc_auc}"})
            continue
        filtered_admitted.append(r)
    admitted_results = filtered_admitted
    admitted_map = {r.name: r for r in admitted_results}

    admitted_l2_true_map: dict[str, ModelResult] = {}
    native_l2_true_names: list[str] = []
    l2t_dirs = [models_s19_dir, models_s18_dir, models_s17_dir, models_s16_dir, models_s15_dir]
    for r in admitted_results:
        r_clone, is_native = _clone_model_result_with_l2_true(r, l2t_dirs)
        admitted_l2_true_map[r.name] = r_clone
        if is_native:
            native_l2_true_names.append(r.name)

    max_collin_rho = float(q_floor.get("max_collinearity_spearman", 0.985))
    s2_names_set = {str(x) for x in (opt_cfg.get("stage2_model_names", []) or [])}
    collinearity_pruned: dict[str, list[dict[str, Any]]] = {}

    pool_members_map: dict[str, list[ModelResult]] = {}
    pool_members_l2_true_map: dict[str, list[ModelResult]] = {}
    for p_name, m_names in raw_pool_modes.items():
        members_raw = (
            list(admitted_results)
            if m_names is None
            else [admitted_map[str(m)] for m in m_names if str(m) in admitted_map]
        )
        pruned_list: list[dict[str, Any]] = []
        if "capped_stage2" in str(p_name):
            sorted_m = sorted(members_raw, key=lambda r: float(r.metrics_l1.get("binary_auc", 0.0)), reverse=True)
            kept_m: list[ModelResult] = []
            kept_mus: list[np.ndarray] = []
            for cand in sorted_m:
                cand_mu = _normalize_probs(cand.oof_probs_l1) @ _GAINS
                drop_hit: tuple[str, float] | None = None
                for km, kmu in zip(kept_m, kept_mus):
                    if (cand.name in s2_names_set) != (km.name in s2_names_set):
                        continue
                    rho = float(spearmanr(cand_mu, kmu).statistic)
                    if rho > max_collin_rho:
                        drop_hit = (km.name, rho)
                        break
                if drop_hit is not None:
                    pruned_list.append({"dropped": cand.name, "kept": drop_hit[0], "spearman_mu": round(drop_hit[1], 5)})
                else:
                    kept_m.append(cand)
                    kept_mus.append(cand_mu)
            kept_set = {m.name for m in kept_m}
            members = [m for m in members_raw if m.name in kept_set]
        else:
            members = members_raw
        collinearity_pruned[str(p_name)] = pruned_list
        if not members:
            raise RuntimeError(f"Pool mode '{p_name}' has 0 admitted models.")
        pool_members_map[str(p_name)] = members
        pool_members_l2_true_map[str(p_name)] = [admitted_l2_true_map[m.name] for m in members]

    target_eval_n = int(opt_cfg["target_eval_n"])
    n_trials = int(opt_cfg["n_sim_trials"])
    n_meta_folds = int(opt_cfg["n_meta_folds"])
    align_cfg = dict(opt_cfg["test_prior_alignment"])
    if float(align_cfg.get("delta_oof", 0.0)) != 0.0:
        raise ValueError("Session 19 DM requires test_prior_alignment.delta_oof == 0.0.")

    shrink_alphas = [float(a) for a in align_cfg.get("per_venue_shrink_alphas", [0.25, 0.35, 0.50])]
    n_sim_oof_shift = int(align_cfg.get("n_sim_oof_shift", 200))
    ord_venues = tuple(str(v) for v in (opt_cfg.get("ordinal_logit_meta_stacker", {}) or {}).get("venues", ("cav", "kr", "lics", "lpnmr")))
    prim_policy = dict(opt_cfg["primary_policy"])
    hdg_policy_raw = dict(opt_cfg["hedge_policy"])
    prim_use_t2 = bool(prim_policy.get("use_theorem2_selection", False))
    gamma_cfg = dict(opt_cfg.get("gamma_linear_selection", {}) or {})
    gamma_grid = [float(g) for g in gamma_cfg.get("gamma_grid", [0.0, 0.15, 0.30, 0.50, 0.80])]
    gamma_inner_trials = int(gamma_cfg.get("n_inner_sim_trials", 120))
    lp_yr_cfg = dict(opt_cfg.get("lpnmr_year_calibration", {}) or {})
    lp_yr_enabled = bool(lp_yr_cfg.get("enabled", True))
    s2_cap = float(opt_cfg.get("stage2_weight_cap", 0.35))

    sel_weights = dict(opt_cfg.get("selection_score_weights", {}) or {}) or {
        "w_l1": 1.0,
        "w_p10": 0.50,
        "w_l2": 0.60,
        "w_cal_ll": -0.40,
        "use_l2_true": True,
    }

    pool_cv_outputs: dict[str, dict[str, Any]] = {}
    pool_prior_align: dict[str, dict[str, dict[str, Any]]] = {}
    gamma_ab_by_cell: dict[str, dict[str, Any]] = {}
    lpnmr_year_ablation: dict[str, dict[str, Any]] = {}
    selection_gamma_map: dict[tuple[str, str], float] = {}
    stage2_weight_audit: dict[str, dict[str, float]] = {}

    with resource_monitor("session19_pure_dm_caruana_nested_cv", _LOGGER):
        for p_name, members in pool_members_map.items():
            opt_cfg_pool = dict(opt_cfg)
            opt_cfg_pool["lpnmr_safe_routing"] = {"enabled": False}
            if "capped_stage2" in str(p_name):
                opt_cfg_pool["stage2_weight_cap"] = s2_cap
                opt_cfg_pool["stage2_model_names"] = sorted(s2_names_set)
            else:
                opt_cfg_pool["stage2_weight_cap"] = None

            cv_out = evaluate_caruana_strategies_nested_cv(
                train_ge_df=train_ge_df,
                admitted_results=members,
                opt_cfg=opt_cfg_pool,
                seed=seed,
                n_trials=n_trials,
                target_eval_n=target_eval_n,
                test_df=test_df,
                sub_venues_ge=sub_venues_ge,
            )
            cv_out_l2t = evaluate_caruana_strategies_nested_cv(
                train_ge_df=train_ge_df,
                admitted_results=pool_members_l2_true_map[p_name],
                opt_cfg=opt_cfg_pool,
                seed=seed,
                n_trials=n_trials,
                target_eval_n=target_eval_n,
                test_df=test_df,
                sub_venues_ge=sub_venues_ge,
            )
            for s_name in cv_out["strategies_order"]:
                cv_out["strategy_results"][s_name]["l2_true_metrics"] = dict(
                    cv_out_l2t["strategy_results"][s_name]["l2_metrics"]
                )
            cv_out["l2_true_raw"] = dict(cv_out_l2t["l2_raw"])

            m_names_p = [m.name for m in members]
            s2_share_map: dict[str, float] = {}
            for s_name, w_vec in cv_out["strategy_weights"].items():
                if w_vec is not None and len(w_vec) == len(m_names_p):
                    s2_share = float(sum(float(w_vec[i]) for i, mn in enumerate(m_names_p) if mn in s2_names_set))
                    s2_share_map[s_name] = round(s2_share, 5)
            stage2_weight_audit[p_name] = s2_share_map

            cv_out["l2_cal_post_lpnmr"] = {}
            cv_out["l2_true_cal_post_lpnmr"] = {}
            cv_out["test_cal_post_lpnmr"] = {}
            for s_name in cv_out["strategies_order"]:
                st_res = cv_out["strategy_results"][s_name]
                t_star = float(st_res["temperature_nested_oof"])
                c_mode = str(st_res.get("calibration_mode", "vector_temp_bias"))
                b_star = st_res.get("class_bias_nested_oof") if c_mode == "vector_temp_bias" else None
                l2_cal_pre = _apply_temperature_and_bias(cv_out["l2_raw"][s_name], t_star, b_star)
                l2t_cal_pre = _apply_temperature_and_bias(cv_out["l2_true_raw"][s_name], t_star, b_star)
                te_cal_pre = _apply_temperature_and_bias(cv_out["test_raw"][s_name], t_star, b_star)

                cell_key = f"{p_name}__{s_name}"
                if lp_yr_enabled:
                    lp_res = fit_lpnmr_year_bayesian_offset_nested(
                        oof_probs_cal=cv_out["oof_cal"][s_name],
                        l2_probs_cal=l2_cal_pre,
                        l2_true_probs_cal=l2t_cal_pre,
                        test_probs_cal=te_cal_pre,
                        y_ge=y_ge,
                        venues_ge=venues_ge,
                        years_ge=years_ge,
                        venues_test=venues_test,
                        years_test=years_test,
                        strata=strata,
                        target_venue=str(lp_yr_cfg.get("target_venue", "lpnmr")),
                        reg_lam_grid=[float(x) for x in lp_yr_cfg.get("reg_lam_grid", [3.0, 6.0, 12.0])],
                        n_meta_folds=n_meta_folds,
                        seed=seed,
                        require_dual_improvement=bool(lp_yr_cfg.get("require_dual_improvement", True)),
                    )
                    lpnmr_year_ablation[cell_key] = {
                        k: v for k, v in lp_res.items() if k not in ("oof_probs", "l2_probs", "l2_true_probs", "test_probs")
                    }
                    if bool(lp_res["adopted"]):
                        cv_out["oof_cal"][s_name] = lp_res["oof_probs"]
                        cv_out["l2_cal_post_lpnmr"][s_name] = lp_res["l2_probs"]
                        cv_out["l2_true_cal_post_lpnmr"][s_name] = lp_res["l2_true_probs"]
                        cv_out["test_cal_post_lpnmr"][s_name] = lp_res["test_probs"]
                        p_post = lp_res["oof_probs"]
                        post_k1 = OptimalPriorityPostProcessor(
                            target_eval_n=target_eval_n, decoupled=False, q_weight_kappa=1.0, use_theorem2_selection=False
                        )
                        post_k1.temperature_ = 1.0
                        sim_l1 = simulate_kaggle_298_splits(
                            ids=ids_ge, y_true=y_ge, oof_probs=p_post, postprocessor=post_k1,
                            force_zero_mask=fzm_ge, n_trials=n_trials, seed=seed,
                        )
                        cls_l1 = _classification_and_rank_stats(y_ge, cv_out["oof_raw"][s_name], p_post)
                        st_res["l1_metrics"] = {**sim_l1, **cls_l1}
                        if sub_venues_ge is not None:
                            sv_aucs = _compute_canonical_subvenue_aucs(
                                y_ge, np.clip(1.0 - p_post[:, 0], 0.0, 1.0), sub_venues_ge, venues_ge
                            )
                            for svk, svv in sv_aucs.items():
                                st_res["l1_metrics"][f"subvenue_{svk}"] = float(svv)
                        sim_l2 = simulate_kaggle_298_splits(
                            ids=ids_ge, y_true=y_ge, oof_probs=lp_res["l2_probs"], postprocessor=post_k1,
                            force_zero_mask=fzm_ge, n_trials=n_trials, seed=seed,
                        )
                        st_res["l2_metrics"] = {
                            **sim_l2,
                            **_classification_and_rank_stats(y_ge, cv_out["l2_raw"][s_name], lp_res["l2_probs"]),
                        }
                        sim_l2t = simulate_kaggle_298_splits(
                            ids=ids_ge, y_true=y_ge, oof_probs=lp_res["l2_true_probs"], postprocessor=post_k1,
                            force_zero_mask=fzm_ge, n_trials=n_trials, seed=seed,
                        )
                        st_res["l2_true_metrics"] = {
                            **sim_l2t,
                            **_classification_and_rank_stats(y_ge, cv_out["l2_true_raw"][s_name], lp_res["l2_true_probs"]),
                        }
                        cv_out["test_raw"][s_name] = lp_res["test_probs"]
                        cv_out["l2_raw"][s_name] = lp_res["l2_probs"]
                        cv_out["l2_true_raw"][s_name] = lp_res["l2_true_probs"]
                        st_res["temperature_nested_oof"] = 1.0
                        st_res["class_bias_nested_oof"] = [0.0, 0.0, 0.0, 0.0, 0.0]
                    else:
                        cv_out["l2_cal_post_lpnmr"][s_name] = l2_cal_pre
                        cv_out["l2_true_cal_post_lpnmr"][s_name] = l2t_cal_pre
                        cv_out["test_cal_post_lpnmr"][s_name] = te_cal_pre
                else:
                    cv_out["l2_cal_post_lpnmr"][s_name] = l2_cal_pre
                    cv_out["l2_true_cal_post_lpnmr"][s_name] = l2t_cal_pre
                    cv_out["test_cal_post_lpnmr"][s_name] = te_cal_pre

            pool_cv_outputs[p_name] = cv_out

        for p_name, cv_out in pool_cv_outputs.items():
            for s_name in cv_out["strategies_order"]:
                g_audit = fit_and_audit_gamma_linear_selection_nested(
                    ids_ge=ids_ge,
                    y_ge=y_ge,
                    fzm_ge=fzm_ge,
                    venues_ge=venues_ge,
                    sub_venues_ge=sub_venues_ge,
                    strata=strata,
                    oof_probs_cal=cv_out["oof_cal"][s_name],
                    l2_probs_cal=cv_out["l2_cal_post_lpnmr"][s_name],
                    l2_true_probs_cal=cv_out["l2_true_cal_post_lpnmr"][s_name],
                    gamma_grid=gamma_grid,
                    n_meta_folds=n_meta_folds,
                    n_inner_sim_trials=gamma_inner_trials,
                    n_eval_trials=n_trials,
                    target_eval_n=target_eval_n,
                    seed=seed,
                )
                cell_key = f"{p_name}__{s_name}"
                gamma_ab_by_cell[cell_key] = g_audit
                selection_gamma_map[(p_name, s_name)] = float(g_audit["selected_gamma_star"])

        for p_name, cv_out in pool_cv_outputs.items():
            pool_prior_align[p_name] = {}
            for s_name in cv_out["strategies_order"]:
                te_cal = cv_out["test_cal_post_lpnmr"][s_name]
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

    monitor_ids = [int(x) for x in (opt_cfg.get("cav_dnn_monitor_ids") or [])]
    extra_audit_ids = [int(x) for x in (opt_cfg.get("extra_audit_ids") or [])]
    cav_max_rank = int(prim_policy["cav_dnn_max_rank"]) if "cav_dnn_max_rank" in prim_policy else None

    oof_peak_hedge_cfg = {
        "channel_mode": hdg_policy_raw.get("channel_mode", "prob_derived"),
        "decoupled": bool(hdg_policy_raw.get("decoupled", False)),
        "use_theorem2_selection": bool(hdg_policy_raw.get("use_theorem2_selection", False)),
        "use_gamma_linear_selection": bool(hdg_policy_raw.get("use_gamma_linear_selection", True)),
        "pure_nonllm_pool": next(iter(pool_cv_outputs.keys())),
        "fallback_hybrid_pool": list(pool_cv_outputs.keys())[-1],
        "kappa_grid": [float(x) for x in hdg_policy_raw.get("oof_peak_kappa_grid", [0.92, 0.94, 0.96, 0.98, 0.99])],
        "kappa_delta_grid": [-0.10, -0.08, -0.06, -0.04, -0.02, 0.0],
        "kept_min_pct": float(hdg_policy_raw.get("oof_peak_kept_min_pct", 59.8)),
        "kept_max_pct": float(hdg_policy_raw.get("oof_peak_kept_max_pct", 62.8)),
        "delta_below_primary_min_pp": -7.5,
        "delta_below_primary_max_pp": 0.5,
        "max_lpnmr_pct": float(hdg_policy_raw.get("max_lpnmr_pct", 98.0)),
        "max_mean_prio": float(hdg_policy_raw.get("max_mean_prio", 2.95)),
        "must_keep_ids": [int(x) for x in (hdg_policy_raw.get("must_keep_ids") or [])],
    }
    prec_anchor_hedge_cfg = {
        "channel_mode": hdg_policy_raw.get("channel_mode", "prob_derived"),
        "decoupled": bool(hdg_policy_raw.get("decoupled", False)),
        "use_theorem2_selection": bool(hdg_policy_raw.get("use_theorem2_selection", False)),
        "use_gamma_linear_selection": bool(hdg_policy_raw.get("use_gamma_linear_selection", True)),
        "pure_nonllm_pool": next(iter(pool_cv_outputs.keys())),
        "fallback_hybrid_pool": list(pool_cv_outputs.keys())[-1],
        "kappa_grid": [float(x) for x in hdg_policy_raw.get("precision_anchor_kappa_grid", [1.04, 1.06, 1.08, 1.10])],
        "kappa_delta_grid": [0.0, 0.02, 0.04, 0.06, 0.08],
        "kept_min_pct": float(hdg_policy_raw.get("precision_anchor_kept_min_pct", 54.8)),
        "kept_max_pct": float(hdg_policy_raw.get("precision_anchor_kept_max_pct", 56.0)),
        "delta_below_primary_min_pp": 0.5,
        "delta_below_primary_max_pp": 5.5,
        "max_lpnmr_pct": float(hdg_policy_raw.get("max_lpnmr_pct", 97.5)),
        "max_mean_prio": float(hdg_policy_raw.get("max_mean_prio", 2.85)),
        "must_keep_ids": [int(x) for x in (hdg_policy_raw.get("must_keep_ids") or [])],
    }

    sel_peak = select_primary_and_hedge_across_pools(
        ids_ge=ids_ge, y_ge=y_ge, fzm_ge=fzm_ge, test_df=test_df, fzm_test=fzm_test,
        pool_cv_outputs=pool_cv_outputs, pool_prior_align=pool_prior_align,
        primary_policy_cfg=prim_policy, hedge_policy_cfg=oof_peak_hedge_cfg,
        benchmark_gate=dict(opt_cfg["benchmark_gate"]), target_eval_n=target_eval_n,
        n_trials=n_trials, seed=seed, selection_score_weights=sel_weights,
        cav_dnn_monitor_ids=monitor_ids, cav_dnn_max_rank=cav_max_rank,
        venues_ge=venues_ge, sub_venues_ge=sub_venues_ge, selection_gamma_map=selection_gamma_map,
    )
    sel_prec = select_primary_and_hedge_across_pools(
        ids_ge=ids_ge, y_ge=y_ge, fzm_ge=fzm_ge, test_df=test_df, fzm_test=fzm_test,
        pool_cv_outputs=pool_cv_outputs, pool_prior_align=pool_prior_align,
        primary_policy_cfg=prim_policy, hedge_policy_cfg=prec_anchor_hedge_cfg,
        benchmark_gate=dict(opt_cfg["benchmark_gate"]), target_eval_n=target_eval_n,
        n_trials=n_trials, seed=seed, selection_score_weights=sel_weights,
        cav_dnn_monitor_ids=monitor_ids, cav_dnn_max_rank=cav_max_rank,
        venues_ge=venues_ge, sub_venues_ge=sub_venues_ge, selection_gamma_map=selection_gamma_map,
    )

    def _eval_l2_true_s19(p_n: str, s_n: str, kappa_val: float, use_t2: bool, sel_gamma: float) -> dict[str, Any]:
        cv_o = pool_cv_outputs[p_n]
        l2t_cal = cv_o["l2_true_cal_post_lpnmr"][s_n]
        post = OptimalPriorityPostProcessor(
            target_eval_n=target_eval_n, decoupled=False, q_weight_kappa=float(kappa_val),
            use_theorem2_selection=bool(use_t2), selection_gamma=float(sel_gamma),
        )
        post.temperature_ = 1.0
        l2t_sim = simulate_kaggle_298_splits(
            ids=ids_ge, y_true=y_ge, oof_probs=l2t_cal, postprocessor=post,
            force_zero_mask=fzm_ge, n_trials=n_trials, seed=seed,
        )
        return {**l2t_sim, **_classification_and_rank_stats(y_ge, cv_o["l2_true_raw"][s_n], l2t_cal)}

    peak_h = sel_peak["hedge"]
    prec_h = sel_prec["hedge"]
    peak_h_l2t = _eval_l2_true_s19(peak_h["pool_mode"], peak_h["strategy"], float(peak_h["kappa"]), False, float(peak_h.get("selection_gamma", 0.0)))
    prec_h_l2t = _eval_l2_true_s19(prec_h["pool_mode"], prec_h["strategy"], float(prec_h["kappa"]), False, float(prec_h.get("selection_gamma", 0.0)))

    min_gain_req = float(hdg_policy_raw.get("oof_peak_min_gain_vs_55pct", 0.0020))
    gain_l1 = float(peak_h["l1_metrics"]["mean_298"]) - float(prec_h["l1_metrics"]["mean_298"])
    gain_l2t = float(peak_h_l2t["mean_298"]) - float(prec_h_l2t["mean_298"])
    peak_in_band = (
        float(hdg_policy_raw.get("oof_peak_kept_min_pct", 59.8))
        <= float(peak_h["forensic"]["test_kept_pct"])
        <= float(hdg_policy_raw.get("oof_peak_kept_max_pct", 62.8))
    )
    choose_oof_peak = bool(peak_in_band and (gain_l1 >= min_gain_req) and (gain_l2t >= min_gain_req) and bool(peak_h["forensic"].get("passed", False)))
    policy_sel = sel_peak if choose_oof_peak else sel_prec
    hedge_branch = "OOF_PEAK_60_63PCT" if choose_oof_peak else "PRECISION_ANCHOR_55PCT"

    prim_pool = str(policy_sel["primary"]["pool_mode"])
    prim_strat = str(policy_sel["primary"]["strategy"])
    prim_gamma = float(policy_sel["primary"].get("selection_gamma", 0.0))
    hdg_pool = str(policy_sel["hedge"]["pool_mode"])
    hdg_strat = str(policy_sel["hedge"]["strategy"])
    hdg_gamma = float(policy_sel["hedge"].get("selection_gamma", 0.0))
    prim_sr = pool_cv_outputs[prim_pool]["strategy_results"][prim_strat]
    hdg_sr = pool_cv_outputs[hdg_pool]["strategy_results"][hdg_strat]

    kappa_grid_sweep = [float(k) for k in opt_cfg.get("kappa_sweep_grid", [0.92, 0.94, 0.96, 0.98, 0.99, 1.00, 1.02, 1.04, 1.06, 1.08])]
    p_oof_win = pool_cv_outputs[prim_pool]["oof_cal"][prim_strat]
    p_l2_win = pool_cv_outputs[prim_pool]["l2_cal_post_lpnmr"][prim_strat]
    p_l2t_win = pool_cv_outputs[prim_pool]["l2_true_cal_post_lpnmr"][prim_strat]
    p_te_win_aligned = pool_prior_align[prim_pool][prim_strat]["test_probs_aligned"]
    kappa_sweep_rows: list[dict[str, Any]] = []
    for kv in kappa_grid_sweep:
        post_k = OptimalPriorityPostProcessor(
            target_eval_n=target_eval_n, decoupled=False, q_weight_kappa=kv,
            use_theorem2_selection=False, selection_gamma=prim_gamma,
        )
        post_k.temperature_ = 1.0
        s_l1 = simulate_kaggle_298_splits(ids=ids_ge, y_true=y_ge, oof_probs=p_oof_win, postprocessor=post_k, force_zero_mask=fzm_ge, n_trials=n_trials, seed=seed)
        s_l2 = simulate_kaggle_298_splits(ids=ids_ge, y_true=y_ge, oof_probs=p_l2_win, postprocessor=post_k, force_zero_mask=fzm_ge, n_trials=n_trials, seed=seed)
        s_l2t = simulate_kaggle_298_splits(ids=ids_ge, y_true=y_ge, oof_probs=p_l2t_win, postprocessor=post_k, force_zero_mask=fzm_ge, n_trials=n_trials, seed=seed)
        te_pr = post_k.transform(p_te_win_aligned, force_zero_mask=fzm_test)
        kappa_sweep_rows.append(
            {
                "kappa": round(kv, 3),
                "l1_mean_298": round(float(s_l1["mean_298"]), 5),
                "l1_p10_298": round(float(s_l1["p10_298"]), 5),
                "mean_Q": round(float(s_l1["mean_Q"]), 5),
                "mean_R": round(float(s_l1["mean_R"]), 5),
                "oof_kept_pct": round(float(s_l1["mean_kept_pct"]), 3),
                "l2_legacy_mean_298": round(float(s_l2["mean_298"]), 5),
                "l2_true_author_mean_298": round(float(s_l2t["mean_298"]), 5),
                "test_kept_count": int(np.sum(te_pr > 0.0)),
                "test_kept_pct": round(100.0 * float(np.mean(te_pr > 0.0)), 3),
            }
        )

    cav_dnn_comp = compute_cav_dnn_rank_comparison(
        monitor_ids=monitor_ids,
        test_ids=test_ids,
        s9_primary_prios=policy_sel["primary"]["test_prios"],
        s9_hedge_prios=policy_sel["hedge"]["test_prios"],
        s6_hedge_path=s19["s6_hedge_archive_path"],
        s8_primary_path=s19["s8_primary_archive_path"],
        s8_hedge_path=s19["s8_hedge_archive_path"],
        s9_primary_path=s19["s9_primary_archive_path"],
        s9_hedge_path=s19["s9_hedge_archive_path"],
        s10_primary_path=s19["s10_primary_archive_path"],
        s10_hedge_path=s19["s10_hedge_archive_path"],
        s11_primary_path=s19["s11_primary_archive_path"],
        s11_hedge_path=s19["s11_hedge_archive_path"],
        s13_hedge_path=s19["s13_hedge_archive_path"],
        s15_primary_path=s19["s15_primary_archive_path"],
        s15_hedge_path=s19["s15_hedge_archive_path"],
        s16_primary_path=s19["s16_primary_archive_path"],
        s16_hedge_path=s19["s16_hedge_archive_path"],
        s17_primary_path=s19["s17_primary_archive_path"],
        s17_hedge_path=s19["s17_hedge_archive_path"],
        s18_primary_path=s19["s18_primary_archive_path"],
        s18_hedge_path=s19["s18_hedge_archive_path"],
        primary_label="S19_Pure_DM_Primary",
        hedge_label="S19_Pure_DM_Hedge",
    )
    extra_id_comp = compute_cav_dnn_rank_comparison(
        monitor_ids=extra_audit_ids,
        test_ids=test_ids,
        s9_primary_prios=policy_sel["primary"]["test_prios"],
        s9_hedge_prios=policy_sel["hedge"]["test_prios"],
        s6_hedge_path=s19["s6_hedge_archive_path"],
        s8_primary_path=s19["s8_primary_archive_path"],
        s8_hedge_path=s19["s8_hedge_archive_path"],
        s13_hedge_path=s19["s13_hedge_archive_path"],
        s16_hedge_path=s19["s16_hedge_archive_path"],
        s18_primary_path=s19["s18_primary_archive_path"],
        s18_hedge_path=s19["s18_hedge_archive_path"],
        primary_label="S19_Pure_DM_Primary",
        hedge_label="S19_Pure_DM_Hedge",
    )

    ab_cells: list[dict[str, Any]] = []
    for p_name, cv_out in pool_cv_outputs.items():
        m_names = [r.name for r in pool_members_map[p_name]]
        n_native_l2t = sum(1 for mn in m_names if mn in native_l2_true_names)
        for s_name in cv_out["strategies_order"]:
            st = cv_out["strategy_results"][s_name]
            w_vec = cv_out["strategy_weights"].get(s_name)
            tab_share = _compute_tabular_gbdt_linear_share(m_names, w_vec)
            sv_aucs = (
                _compute_canonical_subvenue_aucs(
                    y_ge, np.clip(1.0 - cv_out["oof_cal"][s_name][:, 0], 0.0, 1.0), sub_venues_ge, venues_ge
                )
                if sub_venues_ge is not None
                else {}
            )
            l2t_m = dict(st.get("l2_true_metrics", {}) or {})
            ga = gamma_ab_by_cell[f"{p_name}__{s_name}"]
            lp_ab = lpnmr_year_ablation.get(f"{p_name}__{s_name}", {})
            ab_cells.append(
                {
                    "pool_mode": p_name,
                    "n_models": len(m_names),
                    "n_native_l2_true_models": int(n_native_l2t),
                    "strategy": s_name,
                    "l1_mean_298": float(st["l1_metrics"]["mean_298"]),
                    "l1_p10_298": float(st["l1_metrics"]["p10_298"]),
                    "l1_auc": float(st["l1_metrics"]["binary_auc"]),
                    "l1_cal_logloss": float(st["l1_metrics"]["logloss_cal"]),
                    "l2_legacy_mean_298": float(st["l2_metrics"]["mean_298"]),
                    "l2_legacy_auc": float(st["l2_metrics"]["binary_auc"]),
                    "l2_true_author_mean_298": float(l2t_m.get("mean_298", 0.0)),
                    "l2_true_author_auc": float(l2t_m.get("binary_auc", 0.0)),
                    "l2_true_author_cal_logloss": float(l2t_m.get("logloss_cal", 0.0)),
                    "subvenue_aucs": {k: round(float(v), 5) for k, v in sv_aucs.items()},
                    "tabular_gbdt_linear_weight_share": round(float(tab_share), 5),
                    "stage2_weight_share": stage2_weight_audit.get(p_name, {}).get(s_name),
                    "lpnmr_year_adopted": bool(lp_ab.get("adopted", False)),
                    "lpnmr_auc_delta": lp_ab.get("lpnmr_auc_delta"),
                    "lpnmr_nll_delta": lp_ab.get("lpnmr_nll_delta"),
                    "selected_gamma_star": float(ga["selected_gamma_star"]),
                    "gamma_star_l1_mean_298": float(ga["gamma_star_row"]["l1_mean_298"]),
                    "gamma_star_l2_true_mean_298": float(ga["gamma_star_row"]["l2_true_author_mean_298"]),
                    "passes_benchmark_gate": bool(st["passes_benchmark_gate"]),
                }
            )

    artifacts_s19_dir.mkdir(parents=True, exist_ok=True)
    (artifacts_s19_dir / "ab_pool_audit.json").write_text(
        json.dumps(
            {
                "session": "session19_dm",
                "zero_llm_verified": True,
                "stage2_weight_cap": s2_cap,
                "stage2_weight_audit": stage2_weight_audit,
                "collinearity_pruned": collinearity_pruned,
                "native_l2_true_models": native_l2_true_names,
                "cells": ab_cells,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (artifacts_s19_dir / "lpnmr_year_ablation.json").write_text(
        json.dumps(
            {
                "session": "session19_dm",
                "primary_cell": f"{prim_pool}__{prim_strat}",
                "hedge_cell": f"{hdg_pool}__{hdg_strat}",
                "by_cell": lpnmr_year_ablation,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (artifacts_s19_dir / "gamma_ab_audit.json").write_text(
        json.dumps(
            {
                "session": "session19_dm",
                "primary_cell": f"{prim_pool}__{prim_strat}",
                "primary_selected_gamma": prim_gamma,
                "hedge_cell": f"{hdg_pool}__{hdg_strat}",
                "hedge_selected_gamma": hdg_gamma,
                "by_cell": gamma_ab_by_cell,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (artifacts_s19_dir / "kappa_sweep_audit.json").write_text(
        json.dumps(
            {
                "session": "session19_dm",
                "pool_mode": prim_pool,
                "strategy": prim_strat,
                "selection_gamma": prim_gamma,
                "rows": kappa_sweep_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    hedge_ab_payload = {
        "session": "session19_dm",
        "selected_branch": hedge_branch,
        "min_gain_required_both_l1_and_l2_true": min_gain_req,
        "gain_l1_298_peak_minus_prec": round(gain_l1, 5),
        "gain_l2_true_298_peak_minus_prec": round(gain_l2t, 5),
        "oof_peak_candidate": {
            "pool_mode": peak_h["pool_mode"],
            "strategy": peak_h["strategy"],
            "kappa": float(peak_h["kappa"]),
            "selection_gamma": float(peak_h.get("selection_gamma", 0.0)),
            "l1_mean_298": round(float(peak_h["l1_metrics"]["mean_298"]), 5),
            "l1_p10_298": round(float(peak_h["l1_metrics"]["p10_298"]), 5),
            "l2_true_mean_298": round(float(peak_h_l2t["mean_298"]), 5),
            "test_kept_pct": float(peak_h["forensic"]["test_kept_pct"]),
            "test_kept_count": int(peak_h["forensic"]["test_kept_count"]),
            "all_bounds_pass": bool(peak_h["forensic"].get("passed", False)),
        },
        "precision_anchor_candidate": {
            "pool_mode": prec_h["pool_mode"],
            "strategy": prec_h["strategy"],
            "kappa": float(prec_h["kappa"]),
            "selection_gamma": float(prec_h.get("selection_gamma", 0.0)),
            "l1_mean_298": round(float(prec_h["l1_metrics"]["mean_298"]), 5),
            "l1_p10_298": round(float(prec_h["l1_metrics"]["p10_298"]), 5),
            "l2_true_mean_298": round(float(prec_h_l2t["mean_298"]), 5),
            "test_kept_pct": float(prec_h["forensic"]["test_kept_pct"]),
            "test_kept_count": int(prec_h["forensic"]["test_kept_count"]),
            "all_bounds_pass": bool(prec_h["forensic"].get("passed", False)),
        },
    }
    (artifacts_s19_dir / "hedge_ab_decision.json").write_text(
        json.dumps(hedge_ab_payload, indent=2), encoding="utf-8"
    )

    def _diff_vs_ref(ref_path: Path) -> dict[str, Any]:
        out_d: dict[str, Any] = {}
        if not ref_path.exists() or len(test_ids) != 596:
            return out_d
        ref_df = pd.read_csv(ref_path).sort_values("id").reset_index(drop=True)
        p_ref = ref_df["priority"].to_numpy(dtype=np.float64)
        k_ref = p_ref > 0.0
        for lbl, prios in (("primary", policy_sel["primary"]["test_prios"]), ("hedge", policy_sel["hedge"]["test_prios"])):
            cur_df = pd.DataFrame({"id": test_ids, "priority": prios}).sort_values("id").reset_index(drop=True)
            p_cur = cur_df["priority"].to_numpy(dtype=np.float64)
            k_cur = p_cur > 0.0
            added = cur_df.loc[k_cur & (~k_ref), "id"].astype(int).tolist()
            dropped = cur_df.loc[(~k_cur) & k_ref, "id"].astype(int).tolist()
            both_kept = k_cur & k_ref
            rho_all = float(spearmanr(p_cur, p_ref).statistic)
            rho_kept = float(spearmanr(p_cur[both_kept], p_ref[both_kept]).statistic) if int(np.sum(both_kept)) >= 5 else 1.0
            out_d[lbl] = {
                "kept_count": int(np.sum(k_cur)),
                "ref_kept_count": int(np.sum(k_ref)),
                "net_kept_diff": int(np.sum(k_cur) - np.sum(k_ref)),
                "added_count": len(added),
                "dropped_count": len(dropped),
                "total_diff_count": len(added) + len(dropped),
                "spearman_all": round(rho_all, 5) if np.isfinite(rho_all) else 1.0,
                "spearman_both_kept": round(rho_kept, 5) if np.isfinite(rho_kept) else 1.0,
            }
        return out_d

    p_l2t_metrics = _eval_l2_true_s19(prim_pool, prim_strat, float(policy_sel["primary"]["kappa"]), prim_use_t2, prim_gamma)
    h_l2t_metrics = _eval_l2_true_s19(hdg_pool, hdg_strat, float(policy_sel["hedge"]["kappa"]), False, hdg_gamma)

    prim_tab_share = _compute_tabular_gbdt_linear_share(
        [r.name for r in pool_members_map[prim_pool]],
        pool_cv_outputs[prim_pool]["strategy_weights"].get(prim_strat),
    )
    hdg_tab_share = _compute_tabular_gbdt_linear_share(
        [r.name for r in pool_members_map[hdg_pool]],
        pool_cv_outputs[hdg_pool]["strategy_weights"].get(hdg_strat),
    )

    summary = _save_multi_pool_session_artifacts(
        cfg=active_cfg,
        settings=s19,
        artifacts_dir=artifacts_s19_dir,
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
        session_tag="session19_dm",
        opt_key="optimization_s19_dm",
        leaderboard_filename="leaderboard_session19_dm.csv",
        ensemble_prefix="ENSEMBLE_S19_PURE_DM",
        ensemble_family="ensemble_s19_pure_dm",
        finalize_submissions_override=None,
        extra_summary_fields={
            "zero_llm_verified": True,
            "eval_only_mode": bool(eval_only),
            "stage2_weight_cap": s2_cap,
            "stage2_weight_audit": stage2_weight_audit,
            "collinearity_pruned": collinearity_pruned,
            "hedge_branch_selected": hedge_branch,
            "hedge_ab_decision": hedge_ab_payload,
            "primary_selection_gamma": float(prim_gamma),
            "hedge_selection_gamma": float(hdg_gamma),
            "primary_lpnmr_year_ablation": lpnmr_year_ablation.get(f"{prim_pool}__{prim_strat}", {}),
            "hedge_lpnmr_year_ablation": lpnmr_year_ablation.get(f"{hdg_pool}__{hdg_strat}", {}),
            "kappa_sweep_rows": kappa_sweep_rows,
            "native_l2_true_models": native_l2_true_names,
            "layer2_true_author_ensemble": dict(p_l2t_metrics),
            "layer2_true_author_hedge": dict(h_l2t_metrics),
            "layer2_true_author_ensemble_k1": dict(prim_sr.get("l2_true_metrics", {}) or {}),
            "layer2_true_author_hedge_k1": dict(hdg_sr.get("l2_true_metrics", {}) or {}),
            "primary_tabular_gbdt_linear_share": round(float(prim_tab_share), 5),
            "hedge_tabular_gbdt_linear_share": round(float(hdg_tab_share), 5),
            "nested_primary_k1": dict(prim_sr.get("l1_metrics", {}) or {}),
            "layer2_ensemble_k1": dict(prim_sr.get("l2_metrics", {}) or {}),
            "extra_id_audit": extra_id_comp,
            "diff_vs_s13_hedge_066876": _diff_vs_ref(Path(s19["s13_hedge_archive_path"])),
            "diff_vs_s16_hedge_066810": _diff_vs_ref(Path(s19["s16_hedge_archive_path"])),
            "diff_vs_s18_primary_066615": _diff_vs_ref(Path(s19["s18_primary_archive_path"])),
            "diff_vs_s18_hedge_066394": _diff_vs_ref(Path(s19["s18_hedge_archive_path"])),
        },
    )
    summary["wall_seconds"] = round(time.perf_counter() - t_start, 2)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Session 9..18 Caruana Ensemble & Prior Alignment Pipeline")
    parser.add_argument("--config", type=str, default="configs/session18_dm.yaml", help="Path to session9..session18_dm yaml")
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

    if "optimization_s19_dm" in raw_yaml:
        summary = run_session19_dm_caruana_pipeline(
            cfg=cfg,
            profile=profile,
            config_path=args.config,
            eval_only=bool(args.eval_only),
            out_dir=args.out_dir,
            allow_below_benchmark=bool(args.allow_below_benchmark),
        )
        _print_session19_dm_summary(summary)
    elif "optimization_s18_dm" in raw_yaml:
        summary = run_session18_dm_caruana_pipeline(
            cfg=cfg,
            profile=profile,
            config_path=args.config,
            eval_only=bool(args.eval_only),
            out_dir=args.out_dir,
            allow_below_benchmark=bool(args.allow_below_benchmark),
        )
        _print_session18_dm_summary(summary)
    elif "optimization_s17_dm" in raw_yaml:
        summary = run_session17_dm_caruana_pipeline(
            cfg=cfg,
            profile=profile,
            config_path=args.config,
            eval_only=bool(args.eval_only),
            out_dir=args.out_dir,
            allow_below_benchmark=bool(args.allow_below_benchmark),
        )
        _print_session17_dm_summary(summary)
    elif "optimization_s16_dm" in raw_yaml:
        summary = run_session16_dm_caruana_pipeline(
            cfg=cfg,
            profile=profile,
            config_path=args.config,
            eval_only=bool(args.eval_only),
            out_dir=args.out_dir,
            allow_below_benchmark=bool(args.allow_below_benchmark),
        )
        _print_session16_dm_summary(summary)
    elif "optimization_s15_dm" in raw_yaml:
        summary = run_session15_dm_caruana_pipeline(
            cfg=cfg,
            profile=profile,
            config_path=args.config,
            eval_only=bool(args.eval_only),
            out_dir=args.out_dir,
            allow_below_benchmark=bool(args.allow_below_benchmark),
        )
        _print_session15_dm_summary(summary)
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
