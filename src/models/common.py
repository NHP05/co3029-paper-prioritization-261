"""Shared model contracts, fold feature preprocessors, and ordinal score projections."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


@dataclass
class FoldModelResult:
    """Standardized 8-fold out-of-fold and per-fold test prediction bundle for a base model."""

    model_name: str
    task_type: str
    oof_cum: np.ndarray
    test_cum_per_fold: np.ndarray
    oof_raw_score: np.ndarray
    test_raw_score_per_fold: np.ndarray
    active_thresholds: Tuple[int, ...] = (2, 3, 4, 5)
    available: bool = True
    notes: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def test_cum_mean(self) -> np.ndarray:
        return np.mean(self.test_cum_per_fold, axis=0)

    @property
    def test_raw_score_mean(self) -> np.ndarray:
        return np.mean(self.test_raw_score_per_fold, axis=0)


def extract_meta_bool(meta_df: pd.DataFrame, col: str, fallback_col: Optional[str] = None) -> np.ndarray:
    """Safely extracts boolean indicator array from metadata DataFrame."""
    if col in meta_df.columns:
        return meta_df[col].fillna(0).astype(bool).to_numpy()
    if fallback_col is not None and fallback_col in meta_df.columns:
        return meta_df[fallback_col].fillna(0).astype(bool).to_numpy()
    if col == "is_target_domain" and "id" in meta_df.columns:
        return (meta_df["id"].to_numpy(dtype=np.int64) >= 713)
    return np.zeros(len(meta_df), dtype=bool)


def extract_meta_str(meta_df: pd.DataFrame, col: str, default: str = "unknown") -> np.ndarray:
    """Safely extracts normalized lowercase string array from metadata DataFrame."""
    if col in meta_df.columns:
        return meta_df[col].fillna(default).astype(str).str.strip().str.lower().to_numpy()
    return np.full(len(meta_df), default, dtype=object)


def probs5_to_cum4(probs_5: np.ndarray) -> np.ndarray:
    """Converts 5-class probabilities (N, 5) into cumulative (N, 4) [P(y>=2)..P(y>=5)]."""
    p = np.clip(np.asarray(probs_5, dtype=np.float64), 0.0, 1.0)
    row_sum = np.sum(p, axis=1, keepdims=True)
    p = np.where(row_sum > 1e-12, p / np.maximum(row_sum, 1e-12), 0.2)
    q2 = np.sum(p[:, 1:], axis=1)
    q3 = np.sum(p[:, 2:], axis=1)
    q4 = np.sum(p[:, 3:], axis=1)
    q5 = p[:, 4]
    return np.clip(np.column_stack([q2, q3, q4, q5]), 0.0, 1.0)


def expected_gain_from_cum4(cum_4: np.ndarray) -> np.ndarray:
    """Computes expected normalized utility E[(y-1)/4] = 1/4 * sum_{c=2}^5 P(y>=c)."""
    return np.mean(np.asarray(cum_4, dtype=np.float64), axis=1)


def prepare_fold_matrices(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    y_train: Optional[np.ndarray] = None,
    scale: bool = False,
    max_features: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fits median imputer (and optional StandardScaler / top-K F-score selector) strictly on X_train."""
    X_tr = np.where(np.isfinite(X_train), X_train, np.nan).astype(np.float32)
    X_va = np.where(np.isfinite(X_val), X_val, np.nan).astype(np.float32)
    X_te = np.where(np.isfinite(X_test), X_test, np.nan).astype(np.float32)

    imputer = SimpleImputer(strategy="median")
    X_tr = imputer.fit_transform(X_tr).astype(np.float32)
    X_va = imputer.transform(X_va).astype(np.float32)
    X_te = imputer.transform(X_te).astype(np.float32)

    if max_features is not None and X_tr.shape[1] > max_features:
        # Rank features by univariate F-statistic on Train_Fold_k only
        variances = np.var(X_tr, axis=0)
        non_const = np.flatnonzero(variances > 1e-10)
        if len(non_const) == 0:
            sel_cols = np.arange(min(max_features, X_tr.shape[1]))
        elif y_train is not None and len(np.unique(y_train)) >= 2:
            f_vals, _ = f_classif(X_tr[:, non_const], y_train)
            f_vals = np.nan_to_num(f_vals, nan=0.0, posinf=0.0, neginf=0.0)
            top_local = np.argsort(-f_vals)[: min(max_features, len(non_const))]
            sel_cols = np.sort(non_const[top_local])
        else:
            top_local = np.argsort(-variances[non_const])[: min(max_features, len(non_const))]
            sel_cols = np.sort(non_const[top_local])
        X_tr = X_tr[:, sel_cols]
        X_va = X_va[:, sel_cols]
        X_te = X_te[:, sel_cols]

    if scale:
        scaler = StandardScaler()
        X_tr = np.clip(scaler.fit_transform(X_tr), -10.0, 10.0).astype(np.float32)
        X_va = np.clip(scaler.transform(X_va), -10.0, 10.0).astype(np.float32)
        X_te = np.clip(scaler.transform(X_te), -10.0, 10.0).astype(np.float32)

    return X_tr, X_va, X_te


class FoldOrdinalScoreProjector:
    """Fits per-threshold logistic projections strictly on Train_Fold_k continuous ranker/regressor scores."""

    def __init__(self, c_reg: float = 1.0) -> None:
        self.c_reg = float(c_reg)
        self._mean: float = 0.0
        self._std: float = 1.0
        self._clfs: Dict[int, Optional[LogisticRegression]] = {}
        self._priors: Dict[int, float] = {}

    def fit(
        self,
        scores_train: np.ndarray,
        y_train: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "FoldOrdinalScoreProjector":
        s = np.nan_to_num(np.asarray(scores_train, dtype=np.float64), nan=0.0)
        y = np.asarray(y_train, dtype=np.int64)
        self._mean = float(np.mean(s))
        self._std = float(np.std(s))
        if self._std < 1e-8:
            self._std = 1.0
        s_z = ((s - self._mean) / self._std)[:, None]

        for c in (2, 3, 4, 5):
            z = (y >= c).astype(np.int64)
            prior = float(np.mean(z))
            self._priors[c] = prior
            if len(np.unique(z)) < 2:
                self._clfs[c] = None
            else:
                clf = LogisticRegression(C=self.c_reg, solver="lbfgs", max_iter=200)
                clf.fit(s_z, z, sample_weight=sample_weight)
                self._clfs[c] = clf
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        s = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=0.0)
        s_z = ((s - self._mean) / self._std)[:, None]
        out = np.zeros((len(s), 4), dtype=np.float64)
        for idx, c in enumerate((2, 3, 4, 5)):
            clf = self._clfs[c]
            if clf is None:
                out[:, idx] = self._priors[c]
            else:
                out[:, idx] = clf.predict_proba(s_z)[:, 1]
        return np.clip(out, 1e-6, 1.0 - 1e-6)


def make_domain_venue_groups(
    is_target_domain: np.ndarray,
    venues: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Creates contiguous group ordering and group metadata for LTR rankers.

    Groups papers by (is_target_domain, venue) so Hist-713 vs Target-1781 and
    different venues are ranked within coherent cohorts, and Hist-713 groups
    cleanly receive group weight w_hist.
    """
    keys = [f"{int(t)}_{str(v)}" for t, v in zip(is_target_domain, venues)]
    unique_keys, inverse = np.unique(keys, return_inverse=True)
    sort_order = np.argsort(inverse, kind="mergesort")
    sorted_qids = inverse[sort_order]
    _, group_counts = np.unique(sorted_qids, return_counts=True)
    return sort_order, group_counts


def resample_indices_for_domain_weight(
    is_target_domain: np.ndarray,
    w_hist: float,
    seed: int = 42,
) -> np.ndarray:
    """Selects deterministic training indices respecting w_hist for models without sample_weight."""
    target_idx = np.flatnonzero(is_target_domain)
    hist_idx = np.flatnonzero(~is_target_domain)
    if w_hist <= 0.0 or len(hist_idx) == 0:
        return target_idx
    if w_hist >= 1.0:
        return np.sort(np.concatenate([target_idx, hist_idx]))

    n_keep = max(1, int(round(float(w_hist) * len(hist_idx))))
    rng = np.random.default_rng(seed)
    chosen_hist = np.sort(rng.choice(hist_idx, size=min(n_keep, len(hist_idx)), replace=False))
    return np.sort(np.concatenate([target_idx, chosen_hist]))


def build_base_trainer_fold_arrays(
    fold_datasets: Sequence[Any],
) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extracts global train index mappings, labels, folds, target mask, and frontmatter mask."""
    max_val_idx = max(int(np.max(fd.val_idx)) for fd in fold_datasets)
    max_tr_idx = max(
        int(np.max(fd.train_idx)) if hasattr(fd, "train_idx") and len(fd.train_idx) > 0 else 0
        for fd in fold_datasets
    )
    n_train = max(max_val_idx, max_tr_idx) + 1
    n_test = len(fold_datasets[0].test_ids)
    y_all = np.zeros(n_train, dtype=np.int64)
    folds_all = np.full(n_train, -1, dtype=np.int64)
    target_all = np.zeros(n_train, dtype=bool)
    fm_all = np.zeros(n_train, dtype=bool)

    for fd in fold_datasets:
        if hasattr(fd, "train_idx") and len(fd.train_idx) > 0:
            t_idx = np.asarray(fd.train_idx, dtype=np.int64)
            y_all[t_idx] = np.asarray(fd.y_train_fold, dtype=np.int64)
            target_all[t_idx] = extract_meta_bool(fd.train_meta, "is_target_domain")
            fm_all[t_idx] = extract_meta_bool(fd.train_meta, "is_frontmatter", "is_frontmatter_collision")
        v_idx = np.asarray(fd.val_idx, dtype=np.int64)
        y_all[v_idx] = np.asarray(fd.y_val_fold, dtype=np.int64)
        folds_all[v_idx] = int(fd.fold)
        target_all[v_idx] = extract_meta_bool(fd.val_meta, "is_target_domain")
        fm_all[v_idx] = extract_meta_bool(fd.val_meta, "is_frontmatter", "is_frontmatter_collision")

    return n_train, y_all, folds_all, target_all, fm_all, np.full(n_test, False, dtype=bool)
