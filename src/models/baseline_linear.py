"""Sparse/dense ordinal cumulative linear baseline and OOF feature-set evaluator."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.optimization.cv_splitter import FoldSplit
from src.optimization.metrics import simulate_kaggle_298_splits
from src.optimization.postprocess import OptimalPriorityPostProcessor, _apply_temperature

_GAINS = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)


class SparseOrdinalLinearBaseline:
    """Four-threshold ordinal cumulative L2 LogisticRegression baseline (y > 1..4)."""

    def __init__(self, C: float = 1.0, max_iter: int = 1000, seed: int = 42) -> None:
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.seed = int(seed)
        self._models: list[LogisticRegression | float] = []

    def fit(
        self,
        X: Any,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "SparseOrdinalLinearBaseline":
        """Fit 4 binary cumulative classifiers for thresholds k in {1, 2, 3, 4}."""
        y_arr = np.asarray(y, dtype=np.int64)
        self._models = []
        for threshold in (1, 2, 3, 4):
            y_bin = (y_arr > threshold).astype(np.int64)
            if len(np.unique(y_bin)) < 2:
                self._models.append(float(y_bin[0]))
                continue
            clf = LogisticRegression(
                C=self.C,
                max_iter=self.max_iter,
                random_state=self.seed + threshold,
                solver="lbfgs",
            )
            clf.fit(X, y_bin, sample_weight=sample_weight)
            self._models.append(clf)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Predict monotonic 5-class probabilities floored at 1e-6 and row-normalized."""
        n_rows = X.shape[0]
        p_gt = np.empty((n_rows, 4), dtype=np.float64)
        for col_idx, model in enumerate(self._models):
            if isinstance(model, float):
                p_gt[:, col_idx] = model
            else:
                p_gt[:, col_idx] = model.predict_proba(X)[:, 1]

        p_gt = np.clip(p_gt, 0.0, 1.0)
        p_gt = np.minimum.accumulate(p_gt, axis=1)

        probs = np.empty((n_rows, 5), dtype=np.float64)
        probs[:, 0] = 1.0 - p_gt[:, 0]
        probs[:, 1] = p_gt[:, 0] - p_gt[:, 1]
        probs[:, 2] = p_gt[:, 1] - p_gt[:, 2]
        probs[:, 3] = p_gt[:, 2] - p_gt[:, 3]
        probs[:, 4] = p_gt[:, 3]

        probs = np.clip(probs, 1e-6, None)
        probs /= np.sum(probs, axis=1, keepdims=True)
        return probs


def _prepare_fold_matrices(
    X_train: Any,
    X_test: Any,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
) -> tuple[Any, Any, Any]:
    """Scale sparse or dense feature matrices strictly inside a CV fold."""
    if sparse.issparse(X_train):
        x_csr = X_train.tocsr()
        x_test_csr = X_test.tocsr() if sparse.issparse(X_test) else sparse.csr_matrix(X_test)
        return x_csr[train_idx], x_csr[val_idx], x_test_csr

    x_arr = np.asarray(
        X_train.to_numpy() if isinstance(X_train, pd.DataFrame) else X_train,
        dtype=np.float64,
    )
    x_test_arr = np.asarray(
        X_test.to_numpy() if isinstance(X_test, pd.DataFrame) else X_test,
        dtype=np.float64,
    )
    x_arr = np.nan_to_num(x_arr, nan=0.0, posinf=0.0, neginf=0.0)
    x_test_arr = np.nan_to_num(x_test_arr, nan=0.0, posinf=0.0, neginf=0.0)

    scaler = StandardScaler()
    x_tr = scaler.fit_transform(x_arr[train_idx])
    x_va = scaler.transform(x_arr[val_idx])
    x_te = scaler.transform(x_test_arr)
    return x_tr, x_va, x_te


def evaluate_oof_feature_set(
    X_train: Any,
    X_test: Any,
    train_df: pd.DataFrame,
    splits: list[FoldSplit],
    cfg: Any,
    feature_name: str = "baseline",
    C: float = 1.0,
    return_preds: bool = False,
) -> dict[str, Any]:
    """Evaluate a sparse or dense feature matrix via OOF CV + 298-split simulation."""
    n_train = len(train_df)
    n_test = X_test.shape[0]
    y_all = train_df["Label"].to_numpy(dtype=np.int64)

    oof_sum = np.zeros((n_train, 5), dtype=np.float64)
    oof_counts = np.zeros(n_train, dtype=np.int64)
    test_sum = np.zeros((n_test, 5), dtype=np.float64)

    seed = int(getattr(cfg, "seed", 42))
    for sp in splits:
        x_tr, x_va, x_te = _prepare_fold_matrices(X_train, X_test, sp.train_idx, sp.val_idx)
        model = SparseOrdinalLinearBaseline(C=C, max_iter=1000, seed=seed)
        model.fit(x_tr, y_all[sp.train_idx], sample_weight=sp.train_weights)

        oof_sum[sp.val_idx] += model.predict_proba(x_va)
        oof_counts[sp.val_idx] += 1
        test_sum += model.predict_proba(x_te)

    id_threshold = int(getattr(cfg, "id_threshold", 713))
    eval_mask = (train_df["id"].to_numpy() >= id_threshold) & (oof_counts > 0)
    if not np.any(eval_mask):
        raise ValueError("No id >= id_threshold rows received OOF predictions.")

    oof_probs_eval = oof_sum[eval_mask] / oof_counts[eval_mask, None]
    test_probs = test_sum / float(max(1, len(splits)))

    y_eval = y_all[eval_mask]
    ids_eval = train_df["id"].to_numpy()[eval_mask]

    target_eval_n = int(getattr(cfg, "target_eval_n", 298))
    post = OptimalPriorityPostProcessor(target_eval_n=target_eval_n, decoupled=True)
    post.fit_temperature(oof_probs_eval, y_eval)

    oof_probs_cal = _apply_temperature(oof_probs_eval, post.temperature_)
    labels_1_to_5 = [1, 2, 3, 4, 5]
    oof_logloss_raw = float(log_loss(y_eval, oof_probs_eval, labels=labels_1_to_5))
    oof_logloss_cal = float(log_loss(y_eval, oof_probs_cal, labels=labels_1_to_5))

    y_worth = (y_eval > 1).astype(np.int64)
    p_worth_cal = 1.0 - oof_probs_cal[:, 0]
    binary_auc = (
        float(roc_auc_score(y_worth, p_worth_cal)) if len(np.unique(y_worth)) > 1 else 0.5
    )
    mu_cal = oof_probs_cal @ _GAINS
    rho_val = spearmanr(y_eval, mu_cal).statistic
    spearman_rho = float(rho_val) if np.isfinite(rho_val) else 0.0

    if "is_non_paper_header" in train_df.columns:
        fzm_eval = train_df["is_non_paper_header"].to_numpy()[eval_mask] == 1
    else:
        fzm_eval = np.zeros(len(ids_eval), dtype=bool)

    n_sim_trials = int(getattr(cfg, "n_sim_trials", 1000))
    sim_stats = simulate_kaggle_298_splits(
        ids=ids_eval,
        y_true=y_eval,
        oof_probs=oof_probs_eval,
        postprocessor=post,
        force_zero_mask=fzm_eval,
        n_trials=n_sim_trials,
        seed=seed,
    )

    result: dict[str, Any] = {
        "feature_name": feature_name,
        "n_features": int(X_train.shape[1]),
        "C": float(C),
        "n_eval_rows": int(np.sum(eval_mask)),
        "n_splits": int(len(splits)),
        "temperature": float(post.temperature_),
        "oof_logloss_raw": oof_logloss_raw,
        "oof_logloss_cal": oof_logloss_cal,
        "binary_auc": binary_auc,
        "spearman_rho": spearman_rho,
        **sim_stats,
    }
    if return_preds:
        result["oof_probs_ge713"] = oof_probs_eval
        result["oof_probs_cal_ge713"] = oof_probs_cal
        result["test_probs"] = test_probs
        result["eval_mask"] = eval_mask
        result["postprocessor"] = post
    return result
