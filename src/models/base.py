"""Shared model result contract, ordinal probability helpers, inner splits, and evaluation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import ShuffleSplit, StratifiedShuffleSplit

from src.optimization.metrics import simulate_kaggle_298_splits
from src.optimization.postprocess import OptimalPriorityPostProcessor, _apply_temperature
from src.utils.config import ProjectConfig, resolve_project_root

_GAINS = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)


@dataclass
class ModelResult:
    """Standardized Layer-1, Layer-2, and test prediction contract across all 7 families."""

    name: str
    family: str
    formulation: str
    oof_probs_l1: np.ndarray
    oof_p_worth_l1: np.ndarray
    oof_mu_gain_l1: np.ndarray
    test_probs_l1: np.ndarray
    test_p_worth_l1: np.ndarray
    test_mu_gain_l1: np.ndarray
    oof_probs_l2: np.ndarray
    oof_p_worth_l2: np.ndarray
    oof_mu_gain_l2: np.ndarray
    metrics_l1: dict[str, Any] = field(default_factory=dict)
    metrics_l2: dict[str, Any] = field(default_factory=dict)
    wall_seconds: float = 0.0
    peak_rss_mb: float = 0.0
    params: dict[str, Any] = field(default_factory=dict)


def load_session2_settings(
    cfg: ProjectConfig | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load Session 2 YAML settings and resolve all relative paths under project_root."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    if config_path is None:
        yaml_path = root / "configs" / "session2.yaml"
    else:
        p = Path(config_path)
        yaml_path = p if p.is_absolute() else (root / p)

    raw: dict[str, Any] = {}
    if yaml_path.exists():
        with yaml_path.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh) or {}
        if isinstance(loaded, dict):
            raw = loaded

    paths_cfg = dict(raw.get("paths", {}) or {})

    def _res(key: str, default: str) -> Path:
        val = raw.get(key, paths_cfg.get(key, default))
        p = Path(str(val))
        return p if p.is_absolute() else (root / p)

    artifacts_s2_dir = _res("artifacts_s2_dir", "artifacts/session2")
    models_dir = _res("models_dir", "artifacts/session2/models")
    figures_dir = _res("figures_dir", "reports/figures")
    report_md = _res("report_md", "reports/REPORT.md")
    report_pdf = _res("report_pdf", "reports/REPORT.pdf")
    primary_sub_path = _res("primary_sub_path", "submissions/submission.csv")
    hedge_sub_path = _res("hedge_sub_path", "submissions/submission_hedge.csv")

    return {
        "raw": raw,
        "project_root": root,
        "artifacts_s2_dir": artifacts_s2_dir,
        "models_dir": models_dir,
        "figures_dir": figures_dir,
        "report_md": report_md,
        "report_pdf": report_pdf,
        "primary_sub_path": primary_sub_path,
        "hedge_sub_path": hedge_sub_path,
        "w_lt713": float(raw.get("w_lt713", (raw.get("cv", {}) or {}).get("w_lt713", 0.5))),
        "dup_weight": float(raw.get("dup_weight", (raw.get("cv", {}) or {}).get("dup_weight", 1.0))),
        "inner_val_frac": float(
            raw.get("inner_val_frac", (raw.get("cv", {}) or {}).get("inner_val_frac", 0.15))
        ),
        "blending_reg_lambda": float(
            raw.get(
                "blending_reg_lambda",
                (raw.get("blending", {}) or {}).get("reg_lambda", 0.05),
            )
        ),
        "models": dict(raw.get("models", {}) or {}),
    }


def ordinal_gt_to_probs(p_gt: np.ndarray) -> np.ndarray:
    """Convert cumulative probabilities P(y>1..4) into monotonic 5-class probabilities."""
    p = np.clip(np.asarray(p_gt, dtype=np.float64), 0.0, 1.0)
    if p.ndim != 2 or p.shape[1] != 4:
        raise ValueError(f"Expected p_gt shape (N, 4), got {p.shape}.")
    p = np.minimum.accumulate(p, axis=1)

    probs = np.empty((p.shape[0], 5), dtype=np.float64)
    probs[:, 0] = 1.0 - p[:, 0]
    probs[:, 1] = p[:, 0] - p[:, 1]
    probs[:, 2] = p[:, 1] - p[:, 2]
    probs[:, 3] = p[:, 2] - p[:, 3]
    probs[:, 4] = p[:, 3]

    probs = np.clip(probs, 1e-6, None)
    probs /= np.sum(probs, axis=1, keepdims=True)
    return probs


def probs_to_p_worth_and_mu(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Derive p_worth = 1 - P(y=1) and expected gain mu = probs @ [0, 0.25, 0.5, 0.75, 1.0]."""
    probs_arr = np.asarray(probs, dtype=np.float64)
    if probs_arr.ndim != 2 or probs_arr.shape[1] != 5:
        raise ValueError(f"Expected probs shape (N, 5), got {probs_arr.shape}.")
    p_worth = np.clip(1.0 - probs_arr[:, 0], 0.0, 1.0)
    mu_gain = np.clip(probs_arr @ _GAINS, 0.0, 1.0)
    return p_worth, mu_gain


def inner_train_val_split(
    train_idx: np.ndarray,
    train_weights: np.ndarray,
    y_all: np.ndarray,
    ids_all: np.ndarray,
    id_threshold: int = 713,
    val_frac: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split train_idx into (sub_tr_pos, sub_va_pos, sub_tr_weights) without touching outer val_idx.

    Returns local indices into ``train_idx`` (0..len(train_idx)-1) where ``sub_va_pos`` is a
    stratified ``val_frac`` slice strictly of ``id >= id_threshold`` rows inside ``train_idx``.
    """
    tr_idx = np.asarray(train_idx, dtype=np.int64)
    tr_w = np.asarray(train_weights, dtype=np.float32)
    y_arr = np.asarray(y_all, dtype=np.int64)
    ids_arr = np.asarray(ids_all, dtype=np.int64)

    n_tr = len(tr_idx)
    if n_tr < 4:
        pos = np.arange(n_tr, dtype=np.int64)
        return pos, pos[:0], tr_w

    ids_tr = ids_arr[tr_idx]
    ge_local = np.flatnonzero(ids_tr >= int(id_threshold)).astype(np.int64)
    lt_local = np.flatnonzero(ids_tr < int(id_threshold)).astype(np.int64)

    pool_local = ge_local if len(ge_local) >= 10 else np.arange(n_tr, dtype=np.int64)
    y_pool = y_arr[tr_idx[pool_local]]

    uniq, counts = np.unique(y_pool, return_counts=True)
    can_stratify = len(uniq) >= 2 and int(np.min(counts)) >= 2 and int(round(val_frac * len(pool_local))) >= len(uniq)

    if can_stratify:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=float(val_frac), random_state=int(seed))
        rel_tr, rel_va = next(splitter.split(pool_local, y_pool))
    else:
        splitter = ShuffleSplit(n_splits=1, test_size=float(val_frac), random_state=int(seed))
        rel_tr, rel_va = next(splitter.split(pool_local))

    if len(ge_local) >= 10:
        sub_tr_pos = np.sort(np.concatenate([lt_local, pool_local[rel_tr]]).astype(np.int64))
        sub_va_pos = np.sort(pool_local[rel_va].astype(np.int64))
    else:
        sub_tr_pos = np.sort(pool_local[rel_tr].astype(np.int64))
        sub_va_pos = np.sort(pool_local[rel_va].astype(np.int64))

    sub_tr_weights = tr_w[sub_tr_pos].astype(np.float32)
    return sub_tr_pos, sub_va_pos, sub_tr_weights


def evaluate_model_predictions(
    ids_ge: np.ndarray,
    y_ge: np.ndarray,
    force_zero_ge: np.ndarray | None,
    probs: np.ndarray,
    p_worth: np.ndarray | None = None,
    mu_gain: np.ndarray | None = None,
    n_trials: int = 1000,
    seed: int = 42,
    use_overrides: bool = False,
    target_eval_n: int = 298,
) -> dict[str, float]:
    """Calibrate temperature on OOF probabilities and run 298-split Monte Carlo evaluation."""
    ids_arr = np.asarray(ids_ge)
    y_arr = np.asarray(y_ge, dtype=np.int64)
    probs_arr = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0)
    probs_arr = probs_arr / np.sum(probs_arr, axis=1, keepdims=True)

    fzm = (
        np.zeros(len(ids_arr), dtype=bool)
        if force_zero_ge is None
        else np.asarray(force_zero_ge, dtype=bool)
    )

    post = OptimalPriorityPostProcessor(target_eval_n=int(target_eval_n), decoupled=True)
    post.fit_temperature(probs_arr, y_arr)
    probs_cal = _apply_temperature(probs_arr, post.temperature_)

    p_ovr = None if (not use_overrides or p_worth is None) else np.clip(np.asarray(p_worth, dtype=np.float64), 0.0, 1.0)
    mu_ovr = None if (not use_overrides or mu_gain is None) else np.clip(np.asarray(mu_gain, dtype=np.float64), 0.0, 1.0)

    sim_stats = simulate_kaggle_298_splits(
        ids=ids_arr,
        y_true=y_arr,
        oof_probs=probs_arr,
        postprocessor=post,
        force_zero_mask=fzm,
        n_trials=int(n_trials),
        seed=int(seed),
        p_worth_override=p_ovr,
        mu_gain_override=mu_ovr,
    )

    labels_1_to_5 = [1, 2, 3, 4, 5]
    logloss_raw = float(log_loss(y_arr, probs_arr, labels=labels_1_to_5))
    logloss_cal = float(log_loss(y_arr, probs_cal, labels=labels_1_to_5))

    p_eval = p_ovr if p_ovr is not None else np.clip(1.0 - probs_cal[:, 0], 0.0, 1.0)
    mu_eval = mu_ovr if mu_ovr is not None else np.clip(probs_cal @ _GAINS, 0.0, 1.0)

    y_worth = (y_arr > 1).astype(np.int64)
    binary_auc = (
        float(roc_auc_score(y_worth, p_eval)) if len(np.unique(y_worth)) > 1 else 0.5
    )
    rho_val = spearmanr(y_arr, mu_eval).statistic
    spearman_rho = float(rho_val) if np.isfinite(rho_val) else 0.0

    return {
        "mean_298": float(sim_stats["mean_298"]),
        "std_298": float(sim_stats["std_298"]),
        "p10_298": float(sim_stats["p10_298"]),
        "mean_Q": float(sim_stats["mean_Q"]),
        "mean_R": float(sim_stats["mean_R"]),
        "mean_kept_pct": float(sim_stats["mean_kept_pct"]),
        "p90_pub_priv_gap": float(sim_stats["p90_pub_priv_gap"]),
        "binary_auc": binary_auc,
        "spearman_rho": spearman_rho,
        "logloss_raw": logloss_raw,
        "logloss_cal": logloss_cal,
        "temperature": float(post.temperature_),
    }


def save_model_result(res: ModelResult, out_dir: Path) -> tuple[Path, Path]:
    """Persist ModelResult arrays (.npz) and metadata/metrics (.json) cleanly."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"{res.name}.npz"
    json_path = out_dir / f"{res.name}.json"

    np.savez_compressed(
        npz_path,
        oof_probs_l1=np.asarray(res.oof_probs_l1, dtype=np.float64),
        oof_p_worth_l1=np.asarray(res.oof_p_worth_l1, dtype=np.float64),
        oof_mu_gain_l1=np.asarray(res.oof_mu_gain_l1, dtype=np.float64),
        test_probs_l1=np.asarray(res.test_probs_l1, dtype=np.float64),
        test_p_worth_l1=np.asarray(res.test_p_worth_l1, dtype=np.float64),
        test_mu_gain_l1=np.asarray(res.test_mu_gain_l1, dtype=np.float64),
        oof_probs_l2=np.asarray(res.oof_probs_l2, dtype=np.float64),
        oof_p_worth_l2=np.asarray(res.oof_p_worth_l2, dtype=np.float64),
        oof_mu_gain_l2=np.asarray(res.oof_mu_gain_l2, dtype=np.float64),
    )

    meta = {
        "name": res.name,
        "family": res.family,
        "formulation": res.formulation,
        "metrics_l1": res.metrics_l1,
        "metrics_l2": res.metrics_l2,
        "wall_seconds": float(res.wall_seconds),
        "peak_rss_mb": float(res.peak_rss_mb),
        "params": res.params,
        "npz_file": npz_path.name,
    }
    json_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return npz_path, json_path


def load_model_result(name: str, out_dir: Path) -> ModelResult:
    """Load a persisted ModelResult from `<name>.npz` and `<name>.json`."""
    out_dir = Path(out_dir)
    npz_path = out_dir / f"{name}.npz"
    json_path = out_dir / f"{name}.json"
    if not npz_path.exists() or not json_path.exists():
        raise FileNotFoundError(f"Missing ModelResult files for '{name}' in {out_dir}")

    meta = json.loads(json_path.read_text(encoding="utf-8"))
    with np.load(npz_path, allow_pickle=False) as zf:
        return ModelResult(
            name=str(meta["name"]),
            family=str(meta["family"]),
            formulation=str(meta["formulation"]),
            oof_probs_l1=zf["oof_probs_l1"].astype(np.float64),
            oof_p_worth_l1=zf["oof_p_worth_l1"].astype(np.float64),
            oof_mu_gain_l1=zf["oof_mu_gain_l1"].astype(np.float64),
            test_probs_l1=zf["test_probs_l1"].astype(np.float64),
            test_p_worth_l1=zf["test_p_worth_l1"].astype(np.float64),
            test_mu_gain_l1=zf["test_mu_gain_l1"].astype(np.float64),
            oof_probs_l2=zf["oof_probs_l2"].astype(np.float64),
            oof_p_worth_l2=zf["oof_p_worth_l2"].astype(np.float64),
            oof_mu_gain_l2=zf["oof_mu_gain_l2"].astype(np.float64),
            metrics_l1=dict(meta.get("metrics_l1", {})),
            metrics_l2=dict(meta.get("metrics_l2", {})),
            wall_seconds=float(meta.get("wall_seconds", 0.0)),
            peak_rss_mb=float(meta.get("peak_rss_mb", 0.0)),
            params=dict(meta.get("params", {})),
        )


def _aggregate_oof_ge713(
    n_train: int,
    ge713_mask: np.ndarray,
    val_indices_list: list[np.ndarray],
    val_probs_list: list[np.ndarray],
    val_p_worth_list: list[np.ndarray] | None = None,
    val_mu_gain_list: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate per-fold validation predictions over repeats for id >= id_threshold rows."""
    probs_sum = np.zeros((n_train, 5), dtype=np.float64)
    p_sum = np.zeros(n_train, dtype=np.float64)
    mu_sum = np.zeros(n_train, dtype=np.float64)
    counts = np.zeros(n_train, dtype=np.int64)

    for k, va_idx in enumerate(val_indices_list):
        idx = np.asarray(va_idx, dtype=np.int64)
        pr = np.asarray(val_probs_list[k], dtype=np.float64)
        probs_sum[idx] += pr
        if val_p_worth_list is not None and val_mu_gain_list is not None:
            p_sum[idx] += np.asarray(val_p_worth_list[k], dtype=np.float64)
            mu_sum[idx] += np.asarray(val_mu_gain_list[k], dtype=np.float64)
        else:
            pw, mg = probs_to_p_worth_and_mu(pr)
            p_sum[idx] += pw
            mu_sum[idx] += mg
        counts[idx] += 1

    if not np.all(counts[ge713_mask] > 0):
        missing = int(np.sum(counts[ge713_mask] == 0))
        raise ValueError(f"{missing} id>=threshold rows did not receive OOF predictions.")

    cnt_ge = counts[ge713_mask].astype(np.float64)
    oof_probs_ge = probs_sum[ge713_mask] / cnt_ge[:, None]
    oof_probs_ge = np.clip(oof_probs_ge, 1e-6, None)
    oof_probs_ge /= np.sum(oof_probs_ge, axis=1, keepdims=True)

    if val_p_worth_list is not None and val_mu_gain_list is not None:
        oof_p_ge = np.clip(p_sum[ge713_mask] / cnt_ge, 0.0, 1.0)
        oof_mu_ge = np.clip(mu_sum[ge713_mask] / cnt_ge, 0.0, 1.0)
    else:
        oof_p_ge, oof_mu_ge = probs_to_p_worth_and_mu(oof_probs_ge)

    return oof_probs_ge, oof_p_ge, oof_mu_ge


def save_all_oof_test_eval_helper(
    name: str,
    family: str,
    formulation: str,
    train_df: pd.DataFrame,
    id_threshold: int,
    l1_val_idx: list[np.ndarray],
    l1_val_probs: list[np.ndarray],
    l1_test_probs: list[np.ndarray],
    l2_val_idx: list[np.ndarray],
    l2_val_probs: list[np.ndarray],
    l1_val_p_worth: list[np.ndarray] | None = None,
    l1_val_mu_gain: list[np.ndarray] | None = None,
    l1_test_p_worth: list[np.ndarray] | None = None,
    l1_test_mu_gain: list[np.ndarray] | None = None,
    l2_val_p_worth: list[np.ndarray] | None = None,
    l2_val_mu_gain: list[np.ndarray] | None = None,
    use_overrides: bool = False,
    n_trials: int = 1000,
    seed: int = 42,
    target_eval_n: int = 298,
    wall_seconds: float = 0.0,
    peak_rss_mb: float = 0.0,
    params: dict[str, Any] | None = None,
    out_dir: Path | None = None,
) -> ModelResult:
    """Aggregate Layer-1 (25 folds) + Layer-2 (5 folds) predictions, evaluate, and optionally save."""
    n_train = len(train_df)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ge713_mask = ids_all >= int(id_threshold)

    ids_ge = ids_all[ge713_mask]
    y_ge = y_all[ge713_mask]
    force_zero_ge = (
        (train_df["is_non_paper_header"].to_numpy()[ge713_mask] == 1)
        if "is_non_paper_header" in train_df.columns
        else np.zeros(len(ids_ge), dtype=bool)
    )

    oof_probs_l1, oof_p_l1, oof_mu_l1 = _aggregate_oof_ge713(
        n_train=n_train,
        ge713_mask=ge713_mask,
        val_indices_list=l1_val_idx,
        val_probs_list=l1_val_probs,
        val_p_worth_list=l1_val_p_worth,
        val_mu_gain_list=l1_val_mu_gain,
    )

    test_probs_l1 = np.mean(np.stack(l1_test_probs, axis=0), axis=0).astype(np.float64)
    test_probs_l1 = np.clip(test_probs_l1, 1e-6, None)
    test_probs_l1 /= np.sum(test_probs_l1, axis=1, keepdims=True)
    if l1_test_p_worth is not None and l1_test_mu_gain is not None:
        test_p_l1 = np.clip(np.mean(np.stack(l1_test_p_worth, axis=0), axis=0), 0.0, 1.0)
        test_mu_l1 = np.clip(np.mean(np.stack(l1_test_mu_gain, axis=0), axis=0), 0.0, 1.0)
    else:
        test_p_l1, test_mu_l1 = probs_to_p_worth_and_mu(test_probs_l1)

    oof_probs_l2, oof_p_l2, oof_mu_l2 = _aggregate_oof_ge713(
        n_train=n_train,
        ge713_mask=ge713_mask,
        val_indices_list=l2_val_idx,
        val_probs_list=l2_val_probs,
        val_p_worth_list=l2_val_p_worth,
        val_mu_gain_list=l2_val_mu_gain,
    )

    metrics_l1 = evaluate_model_predictions(
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=force_zero_ge,
        probs=oof_probs_l1,
        p_worth=oof_p_l1,
        mu_gain=oof_mu_l1,
        n_trials=n_trials,
        seed=seed,
        use_overrides=use_overrides,
        target_eval_n=target_eval_n,
    )
    metrics_l2 = evaluate_model_predictions(
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=force_zero_ge,
        probs=oof_probs_l2,
        p_worth=oof_p_l2,
        mu_gain=oof_mu_l2,
        n_trials=n_trials,
        seed=seed,
        use_overrides=use_overrides,
        target_eval_n=target_eval_n,
    )

    res = ModelResult(
        name=name,
        family=family,
        formulation=formulation,
        oof_probs_l1=oof_probs_l1,
        oof_p_worth_l1=oof_p_l1,
        oof_mu_gain_l1=oof_mu_l1,
        test_probs_l1=test_probs_l1,
        test_p_worth_l1=test_p_l1,
        test_mu_gain_l1=test_mu_l1,
        oof_probs_l2=oof_probs_l2,
        oof_p_worth_l2=oof_p_l2,
        oof_mu_gain_l2=oof_mu_l2,
        metrics_l1=metrics_l1,
        metrics_l2=metrics_l2,
        wall_seconds=float(wall_seconds),
        peak_rss_mb=float(peak_rss_mb),
        params=dict(params or {}),
    )
    if out_dir is not None:
        save_model_result(res, out_dir)
    return res
