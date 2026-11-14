"""8-fold Multi-Modal RBF Kernel Ridge & SVC trainer over frozen neural embeddings."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC

from src.models.common import (
    FoldModelResult,
    FoldOrdinalScoreProjector,
    build_base_trainer_fold_arrays,
    extract_meta_bool,
)
from src.models.gbdt_trainers import (
    _compute_domain_sample_weights,
    _finalize_bundle_results,
    _init_bundle_containers,
    _logit,
)
from src.models.tabular_dl_trainers import _unavailable_bundle
from src.utils.logger import get_logger

logger = get_logger("Method4.KernelMultiModal")

_DEFAULT_BACKBONE_WEIGHTS: Dict[str, float] = {
    "qwen3_instr": 1.6,
    "qwen3_doc": 1.5,
    "pplx_4b": 1.5,
    "zembed_4b": 1.3,
    "sciembed_149m": 1.0,
    "specter2_prox": 1.0,
    "specter2_cls": 0.7,
    "ultrabert_380m": 0.4,
}


def _l2_normalize_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(norms, 1e-8)).astype(np.float64)


def _rbf_gram_from_cos(cos_mat: np.ndarray, gamma: float) -> np.ndarray:
    sqdist = np.maximum(0.0, 2.0 * (1.0 - np.clip(cos_mat, -1.0, 1.0)))
    return np.exp(-float(gamma) * sqdist)


class KernelMultiModalTrainer:
    """Fits exact inside-fold RBF Kernel Ridge & Calibrated SVC models on cached embeddings."""

    def __init__(
        self,
        embeddings_dir: str | Path = "artifacts/embeddings",
        gamma: float = 2.5,
        krr_alpha: float = 0.5,
        svc_c: float = 0.8,
        max_hist_weight: float = 0.35,
        tab_kernel_weight: float = 0.22,
        random_state: int = 42,
    ) -> None:
        self.embeddings_dir = Path(embeddings_dir)
        self.gamma = float(gamma)
        self.krr_alpha = float(krr_alpha)
        self.svc_c = float(svc_c)
        self.max_hist_weight = float(max_hist_weight)
        self.tab_kernel_weight = float(tab_kernel_weight)
        self.random_state = int(random_state)

    def _load_aligned_embeddings(
        self,
        fold_datasets: Sequence[Any],
    ) -> Optional[Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray]]:
        """Loads cached frozen embeddings when aligned with Train/Test IDs on disk."""
        if not self.embeddings_dir.exists():
            return None

        n_train = int(max(np.max(fd.val_idx) for fd in fold_datasets)) + 1
        n_test = len(fold_datasets[0].test_ids)

        tr_ids = np.full(n_train, -1, dtype=np.int64)
        for fd in fold_datasets:
            if hasattr(fd, "train_idx") and len(fd.train_idx) > 0:
                tr_ids[np.asarray(fd.train_idx, dtype=np.int64)] = np.asarray(fd.train_ids, dtype=np.int64)
            tr_ids[np.asarray(fd.val_idx, dtype=np.int64)] = np.asarray(fd.val_ids, dtype=np.int64)
        te_ids = np.asarray(fold_datasets[0].test_ids, dtype=np.int64)

        tr_embs: Dict[str, np.ndarray] = {}
        te_embs: Dict[str, np.ndarray] = {}
        tr_id_to_idx = {int(pid): idx for idx, pid in enumerate(tr_ids.tolist())}
        te_id_to_idx = {int(pid): idx for idx, pid in enumerate(te_ids.tolist())}

        # Preferred format: <key>.safetensors with train_emb, train_ids, test_emb, test_ids
        has_safetensors = any((self.embeddings_dir / f"{k}.safetensors").exists() for k in _DEFAULT_BACKBONE_WEIGHTS)
        if has_safetensors:
            from safetensors import safe_open

            for key in _DEFAULT_BACKBONE_WEIGHTS:
                p_st = self.embeddings_dir / f"{key}.safetensors"
                if not p_st.exists():
                    continue
                with safe_open(str(p_st), framework="np") as f:
                    keys = set(f.keys())
                    if not {"train_emb", "test_emb"}.issubset(keys):
                        continue
                    arr_tr = np.asarray(f.get_tensor("train_emb"))
                    arr_te = np.asarray(f.get_tensor("test_emb"))
                    if len(arr_tr) != n_train or len(arr_te) != n_test:
                        continue
                    if "train_ids" in keys and "test_ids" in keys:
                        c_tr_ids = np.asarray(f.get_tensor("train_ids"), dtype=np.int64)
                        c_te_ids = np.asarray(f.get_tensor("test_ids"), dtype=np.int64)
                        if not (np.array_equal(c_tr_ids, tr_ids) and np.array_equal(c_te_ids, te_ids)):
                            if set(tr_ids.tolist()) != set(c_tr_ids.tolist()) or set(te_ids.tolist()) != set(c_te_ids.tolist()):
                                return None
                            c_tr_map = {int(pid): idx for idx, pid in enumerate(c_tr_ids.tolist())}
                            c_te_map = {int(pid): idx for idx, pid in enumerate(c_te_ids.tolist())}
                            arr_tr = arr_tr[[c_tr_map[int(pid)] for pid in tr_ids.tolist()]]
                            arr_te = arr_te[[c_te_map[int(pid)] for pid in te_ids.tolist()]]
                    tr_embs[key] = _l2_normalize_rows(arr_tr)
                    te_embs[key] = _l2_normalize_rows(arr_te)
        else:
            train_id_file = self.embeddings_dir / "train_ids.npy"
            test_id_file = self.embeddings_dir / "test_ids.npy"
            if train_id_file.exists() and test_id_file.exists():
                cached_tr_ids = np.load(train_id_file)
                cached_te_ids = np.load(test_id_file)
                if len(cached_tr_ids) != n_train or len(cached_te_ids) != n_test:
                    return None
                if not (np.array_equal(cached_tr_ids, tr_ids) and np.array_equal(cached_te_ids, te_ids)):
                    return None

            for key in _DEFAULT_BACKBONE_WEIGHTS:
                p_tr = self.embeddings_dir / f"train_{key}.npy"
                p_te = self.embeddings_dir / f"test_{key}.npy"
                if p_tr.exists() and p_te.exists():
                    arr_tr = np.load(p_tr)
                    arr_te = np.load(p_te)
                    if len(arr_tr) == n_train and len(arr_te) == n_test:
                        tr_embs[key] = _l2_normalize_rows(arr_tr)
                        te_embs[key] = _l2_normalize_rows(arr_te)

        if not tr_embs:
            return None
        _ = (tr_id_to_idx, te_id_to_idx)

        # Precompute normalized full cosine matrices across train-train and test-train once;
        # no labels are involved in raw frozen embeddings so fold subsetting slices cleanly.
        return tr_embs, te_embs, tr_ids

    def fit_predict_folds(
        self,
        fold_datasets: Sequence[Any],
        w_hist: float = 0.5,
    ) -> Dict[str, FoldModelResult]:
        n_train, _, _, _, _, _ = build_base_trainer_fold_arrays(fold_datasets)
        n_folds = len(fold_datasets)
        n_test = len(fold_datasets[0].test_ids)
        specs = [
            ("krr_concat8_rbf_w", "regression", (2, 3, 4, 5)),
            ("krr_concat8_rbf_tgt", "regression", (2, 3, 4, 5)),
            ("krr_qwen3_instr_rbf", "regression", (2, 3, 4, 5)),
            ("krr_qwen3_doc_rbf", "regression", (2, 3, 4, 5)),
            ("krr_pplx_rbf", "regression", (2, 3, 4, 5)),
            ("krr_zembed_rbf", "regression", (2, 3, 4, 5)),
            ("svc_concat8_rbf", "binary", (2,)),
        ]

        loaded = self._load_aligned_embeddings(fold_datasets)
        if loaded is None:
            return _unavailable_bundle(
                specs, n_train, n_folds, n_test, "Aligned cached neural embeddings unavailable"
            )
        tr_embs, te_embs, _ = loaded
        buffers = _init_bundle_containers(specs, n_train, n_folds, n_test)

        # Build weighted fused cosine matrices (deterministic, zero label usage)
        cos_tr = np.zeros((n_train, n_train), dtype=np.float64)
        cos_te = np.zeros((n_test, n_train), dtype=np.float64)
        tw = 0.0
        for key, wt in _DEFAULT_BACKBONE_WEIGHTS.items():
            if key in tr_embs:
                cos_tr += wt * (tr_embs[key] @ tr_embs[key].T)
                cos_te += wt * (te_embs[key] @ tr_embs[key].T)
                tw += wt
        cos_tr /= max(tw, 1e-8)
        cos_te /= max(tw, 1e-8)
        K_concat_tr = _rbf_gram_from_cos(cos_tr, self.gamma)
        K_concat_te = _rbf_gram_from_cos(cos_te, self.gamma)

        single_grams: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for mkey, bkey in (
            ("krr_qwen3_instr_rbf", "qwen3_instr"),
            ("krr_qwen3_doc_rbf", "qwen3_doc"),
            ("krr_pplx_rbf", "pplx_4b"),
            ("krr_zembed_rbf", "zembed_4b"),
        ):
            if bkey in tr_embs:
                Ztr = tr_embs[bkey]
                Zte = te_embs[bkey]
                single_grams[mkey] = (
                    _rbf_gram_from_cos(Ztr @ Ztr.T, self.gamma),
                    _rbf_gram_from_cos(Zte @ Ztr.T, self.gamma),
                )

        eff_wh = min(float(w_hist), self.max_hist_weight) if w_hist > 0.0 else 0.0

        for f_idx, fd in enumerate(fold_datasets):
            tr_idx = np.asarray(fd.train_idx, dtype=np.int64)
            va_idx = np.asarray(fd.val_idx, dtype=np.int64)
            y_tr_all = np.asarray(fd.y_train_fold, dtype=np.int64)
            fm_tr = extract_meta_bool(fd.train_meta, "is_frontmatter", "is_frontmatter_collision")
            fm_va = extract_meta_bool(fd.val_meta, "is_frontmatter", "is_frontmatter_collision")
            fm_te = extract_meta_bool(fd.test_meta, "is_frontmatter", "is_frontmatter_collision")
            tgt_tr = extract_meta_bool(fd.train_meta, "is_target_domain")

            keep_all = ~fm_tr
            if not np.any(keep_all):
                keep_all = np.ones(len(tr_idx), dtype=bool)
            idx_all = tr_idx[keep_all]
            y_all = y_tr_all[keep_all]
            g_all = (np.clip(y_all, 1, 5) - 1.0) / 4.0
            sw_all = _compute_domain_sample_weights(tgt_tr[keep_all], eff_wh)

            keep_tgt = keep_all & tgt_tr
            idx_tgt = tr_idx[keep_tgt] if np.sum(keep_tgt) >= 30 else idx_all
            y_tgt = y_tr_all[keep_tgt] if np.sum(keep_tgt) >= 30 else y_all
            g_tgt = (np.clip(y_tgt, 1, 5) - 1.0) / 4.0
            sw_tgt = np.ones(len(idx_tgt), dtype=np.float64)

            # Strictly inside-fold standardized High-SNR tabular RBF kernel
            X_tr_raw = np.nan_to_num(np.asarray(fd.X_train_fold, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            X_va_raw = np.nan_to_num(np.asarray(fd.X_val_fold, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            X_te_raw = np.nan_to_num(np.asarray(fd.X_test_fold_k, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            scaler_tab = RobustScaler().fit(X_tr_raw[keep_all])
            X_tr_s = np.clip(scaler_tab.transform(X_tr_raw), -5.0, 5.0)
            X_va_s = np.clip(scaler_tab.transform(X_va_raw), -5.0, 5.0)
            X_te_s = np.clip(scaler_tab.transform(X_te_raw), -5.0, 5.0)
            gamma_tab = 1.0 / (2.0 * max(1, X_tr_s.shape[1]))
            w_t = self.tab_kernel_weight if X_tr_s.shape[1] > 0 else 0.0

            def _build_fold_grams(
                K_tr_full: np.ndarray,
                K_te_full: np.ndarray,
                fit_idx: np.ndarray,
                local_mask: np.ndarray,
                blend_tab: bool = False,
            ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
                K_sub = K_tr_full[np.ix_(fit_idx, fit_idx)]
                K_va = K_tr_full[np.ix_(va_idx, fit_idx)]
                K_te = K_te_full[:, fit_idx]
                if blend_tab and w_t > 0.0:
                    X_sup = X_tr_s[local_mask]
                    K_sub = (1.0 - w_t) * K_sub + w_t * rbf_kernel(X_sup, X_sup, gamma=gamma_tab)
                    K_va = (1.0 - w_t) * K_va + w_t * rbf_kernel(X_va_s, X_sup, gamma=gamma_tab)
                    K_te = (1.0 - w_t) * K_te + w_t * rbf_kernel(X_te_s, X_sup, gamma=gamma_tab)
                return K_sub, K_va, K_te

            def _fit_krr(
                model_key: str,
                K_tr_full: np.ndarray,
                K_te_full: np.ndarray,
                fit_idx: np.ndarray,
                local_mask: np.ndarray,
                fit_y: np.ndarray,
                fit_g: np.ndarray,
                fit_sw: np.ndarray,
                blend_tab: bool = False,
            ) -> None:
                K_sub, K_va, K_te = _build_fold_grams(
                    K_tr_full, K_te_full, fit_idx, local_mask, blend_tab=blend_tab
                )
                A = K_sub + np.diag(self.krr_alpha / np.maximum(fit_sw, 1e-6))
                try:
                    A_inv = np.linalg.inv(A)
                    dual = A_inv @ fit_g
                    s_tr = np.asarray(K_sub @ dual, dtype=np.float64)
                    h_diag = np.clip(np.sum(K_sub * A_inv.T, axis=1), 0.0, 0.95)
                    s_tr_loo = (s_tr - h_diag * fit_g) / np.maximum(1.0 - h_diag, 0.05)
                    s_va = np.asarray(K_va @ dual, dtype=np.float64)
                    s_te = np.asarray(K_te @ dual, dtype=np.float64)
                except np.linalg.LinAlgError:
                    krr = KernelRidge(alpha=self.krr_alpha, kernel="precomputed")
                    krr.fit(K_sub, fit_g, sample_weight=fit_sw)
                    s_tr_loo = np.asarray(krr.predict(K_sub), dtype=np.float64)
                    s_va = np.asarray(krr.predict(K_va), dtype=np.float64)
                    s_te = np.asarray(krr.predict(K_te), dtype=np.float64)
                proj = FoldOrdinalScoreProjector(c_reg=1.0).fit(s_tr_loo, fit_y, sample_weight=fit_sw)
                va_cum = proj.transform(s_va)
                te_cum = proj.transform(s_te)
                if np.any(fm_va):
                    va_cum[fm_va] = 0.0
                if np.any(fm_te):
                    te_cum[fm_te] = 0.0
                buffers[model_key]["oof_cum"][va_idx] = va_cum
                buffers[model_key]["test_cum_per_fold"][f_idx] = te_cum
                buffers[model_key]["oof_raw_score"][va_idx] = np.where(fm_va, 0.0, s_va)
                buffers[model_key]["test_raw_score_per_fold"][f_idx] = np.where(fm_te, 0.0, s_te)

            local_tgt_mask = keep_tgt if np.sum(keep_tgt) >= 30 else keep_all
            _fit_krr(
                "krr_concat8_rbf_w", K_concat_tr, K_concat_te, idx_all, keep_all, y_all, g_all, sw_all, blend_tab=False
            )
            _fit_krr(
                "krr_concat8_rbf_tgt", K_concat_tr, K_concat_te, idx_tgt, local_tgt_mask, y_tgt, g_tgt, sw_tgt, blend_tab=True
            )

            for mkey, (K_m_tr, K_m_te) in single_grams.items():
                _fit_krr(mkey, K_m_tr, K_m_te, idx_all, keep_all, y_all, g_all, sw_all, blend_tab=False)

            # Calibrated RBF SVC on Concat8 + Tabular Kernel
            y_bin = (y_all >= 2).astype(np.int64)
            K_sub, K_va, K_te = _build_fold_grams(
                K_concat_tr, K_concat_te, idx_all, keep_all, blend_tab=True
            )
            if len(np.unique(y_bin)) >= 2:
                base_svc = SVC(C=self.svc_c, kernel="precomputed", random_state=self.random_state + int(fd.fold))
                cal_svc = CalibratedClassifierCV(base_svc, cv=3, method="sigmoid", ensemble=False)
                cal_svc.fit(K_sub, y_bin, sample_weight=sw_all)
                p_tr = _logit(cal_svc.predict_proba(K_sub)[:, 1])
                p_va_prob = cal_svc.predict_proba(K_va)[:, 1]
                p_te_prob = cal_svc.predict_proba(K_te)[:, 1]
                proj = FoldOrdinalScoreProjector(c_reg=1.5).fit(p_tr, y_all, sample_weight=sw_all)
                va_cum = proj.transform(_logit(p_va_prob))
                te_cum = proj.transform(_logit(p_te_prob))
                if np.any(fm_va):
                    va_cum[fm_va] = 0.0
                if np.any(fm_te):
                    te_cum[fm_te] = 0.0
                buffers["svc_concat8_rbf"]["oof_cum"][va_idx] = va_cum
                buffers["svc_concat8_rbf"]["test_cum_per_fold"][f_idx] = te_cum
                buffers["svc_concat8_rbf"]["oof_raw_score"][va_idx] = np.where(fm_va, 0.0, p_va_prob)
                buffers["svc_concat8_rbf"]["test_raw_score_per_fold"][f_idx] = np.where(fm_te, 0.0, p_te_prob)

        res = _finalize_bundle_results(buffers)
        for mkey in ("krr_qwen3_instr_rbf", "krr_qwen3_doc_rbf", "krr_pplx_rbf", "krr_zembed_rbf"):
            if mkey not in single_grams:
                res[mkey] = FoldModelResult(
                    model_name=mkey,
                    task_type="regression",
                    oof_cum=np.full((n_train, 4), 0.5, dtype=np.float64),
                    test_cum_per_fold=np.full((n_folds, n_test, 4), 0.5, dtype=np.float64),
                    oof_raw_score=np.zeros(n_train, dtype=np.float64),
                    test_raw_score_per_fold=np.zeros((n_folds, n_test), dtype=np.float64),
                    active_thresholds=(2, 3, 4, 5),
                    available=False,
                    notes=f"Backbone missing for {mkey}",
                )
        logger.info(f"Completed 8-fold KernelMultiModal bundle (eff_w_hist={eff_wh:.3f}, gamma={self.gamma:.2f})")
        return res
