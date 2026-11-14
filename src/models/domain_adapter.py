"""Domain-shift weight adapter with nested Target-1781 OOF tuning for Hist-713 weighting."""

from __future__ import annotations
from typing import Any, Dict, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import log_loss, roc_auc_score

from src.utils.logger import get_logger
from src.utils.hardware_runtime import HardwareRuntime
from src.models.common import extract_meta_bool, prepare_fold_matrices

logger = get_logger(__name__)


class DomainAdapter:
    """Computes and tunes Hist-713 domain-shift sample weights w_hist via nested Target-1781 OOF."""

    def __init__(self, w_hist: float = 0.5) -> None:
        self.w_hist = float(w_hist)
        self.tuning_history: Dict[float, Dict[str, float]] = {}

    def fit(self, train_df: pd.DataFrame) -> "DomainAdapter":
        """No-op compatibility method; domain indicator comes from is_target_domain."""
        return self

    def compute_sample_weights(
        self,
        df_or_mask: pd.DataFrame | np.ndarray,
        w_hist: Optional[float] = None,
    ) -> np.ndarray:
        """Assigns 1.0 to Target-1781 rows and w_hist to Hist-713 rows."""
        w_h = self.w_hist if w_hist is None else float(w_hist)
        if isinstance(df_or_mask, pd.DataFrame):
            is_target = extract_meta_bool(df_or_mask, "is_target_domain")
        else:
            is_target = np.asarray(df_or_mask, dtype=bool)
        weights = np.where(is_target, 1.0, max(0.0, w_h)).astype(np.float32)
        return weights

    def tune_w_hist(
        self,
        fold_datasets: Sequence[Any],
        w_grid: Sequence[float] = (0.0, 0.15, 0.25, 0.40, 0.60, 0.80, 1.0),
        seed: int = 42,
    ) -> float:
        """Tunes Hist-713 domain-shift weight w_hist using nested OOF Target-1781 log-loss & AUC."""
        n_train = int(max(np.max(fd.val_idx) for fd in fold_datasets)) + 1
        y_all = np.zeros(n_train, dtype=np.int64)
        target_all = np.zeros(n_train, dtype=bool)
        fm_all = np.zeros(n_train, dtype=bool)

        for fd in fold_datasets:
            v_idx = np.asarray(fd.val_idx, dtype=np.int64)
            y_all[v_idx] = np.asarray(fd.y_val_fold, dtype=np.int64)
            target_all[v_idx] = extract_meta_bool(fd.val_meta, "is_target_domain")
            fm_all[v_idx] = extract_meta_bool(fd.val_meta, "is_frontmatter", "is_frontmatter_collision")

        eval_mask = target_all & (~fm_all)
        if not np.any(eval_mask):
            eval_mask = np.ones(n_train, dtype=bool)

        # If dataset has no Hist-713 rows, keep 1.0
        has_hist = any(not np.all(extract_meta_bool(fd.train_meta, "is_target_domain")) for fd in fold_datasets)
        if not has_hist:
            self.w_hist = 1.0
            return self.w_hist

        n_jobs = min(8, HardwareRuntime.get_num_workers())
        best_w = self.w_hist
        best_loss = np.inf
        self.tuning_history.clear()

        for w_cand in w_grid:
            oof_p2 = np.zeros(n_train, dtype=np.float64)
            oof_p4 = np.zeros(n_train, dtype=np.float64)

            for fd in fold_datasets:
                is_t_tr = extract_meta_bool(fd.train_meta, "is_target_domain")
                fm_tr = extract_meta_bool(fd.train_meta, "is_frontmatter", "is_frontmatter_collision")
                w_tr = np.where(is_t_tr, 1.0, float(w_cand)).astype(np.float32)

                # Filter zero-weight and frontmatter samples cleanly
                keep = (w_tr > 0.0) & (~fm_tr)
                if not np.any(keep):
                    keep = w_tr > 0.0
                X_tr, X_va, _ = prepare_fold_matrices(
                    fd.X_train_fold, fd.X_val_fold, fd.X_val_fold[:1], scale=False
                )
                X_tr_k = X_tr[keep]
                y_tr_k = np.asarray(fd.y_train_fold, dtype=np.int64)[keep]
                w_tr_k = w_tr[keep]

                clf2 = LGBMClassifier(
                    n_estimators=160,
                    learning_rate=0.04,
                    num_leaves=23,
                    max_depth=5,
                    subsample=0.85,
                    colsample_bytree=0.80,
                    random_state=seed + int(fd.fold),
                    n_jobs=n_jobs,
                    verbose=-1,
                )
                clf2.fit(X_tr_k, (y_tr_k >= 2).astype(int), sample_weight=w_tr_k)
                oof_p2[fd.val_idx] = clf2.predict_proba(X_va)[:, 1]

                clf4 = LGBMClassifier(
                    n_estimators=140,
                    learning_rate=0.04,
                    num_leaves=23,
                    max_depth=5,
                    subsample=0.85,
                    colsample_bytree=0.80,
                    random_state=seed + 100 + int(fd.fold),
                    n_jobs=n_jobs,
                    verbose=-1,
                )
                y4 = (y_tr_k >= 4).astype(int)
                if len(np.unique(y4)) >= 2:
                    clf4.fit(X_tr_k, y4, sample_weight=w_tr_k)
                    oof_p4[fd.val_idx] = clf4.predict_proba(X_va)[:, 1]
                else:
                    oof_p4[fd.val_idx] = float(np.mean(y4))

            y_e2 = (y_all[eval_mask] >= 2).astype(int)
            p_e2 = np.clip(oof_p2[eval_mask], 1e-6, 1.0 - 1e-6)
            ll2 = float(log_loss(y_e2, p_e2, labels=[0, 1]))
            auc2 = float(roc_auc_score(y_e2, p_e2)) if len(np.unique(y_e2)) >= 2 else 0.5

            y_e4 = (y_all[eval_mask] >= 4).astype(int)
            p_e4 = np.clip(oof_p4[eval_mask], 1e-6, 1.0 - 1e-6)
            ll4 = float(log_loss(y_e4, p_e4, labels=[0, 1]))
            obj = 0.55 * ll2 + 0.25 * ll4 + 0.40 * (1.0 - auc2)

            self.tuning_history[float(w_cand)] = {
                "target_obj_loss": obj,
                "target_bce_ge2": ll2,
                "target_bce_ge4": ll4,
                "target_auc_ge2": auc2,
            }
            if obj < best_loss:
                best_loss = obj
                best_w = float(w_cand)

        self.w_hist = best_w
        logger.info(
            f"Tuned Hist-713 domain weight via Target-1781 OOF: w_hist*={best_w:.2f} "
            f"(loss={best_loss:.5f}, table={self.tuning_history})"
        )
        return best_w
