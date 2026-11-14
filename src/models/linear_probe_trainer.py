"""8-fold regularized linear, logistic, and MLP probe trainers."""

from __future__ import annotations

from typing import Any, Dict, Sequence
import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.neural_network import MLPClassifier

from src.models.common import (
    FoldModelResult,
    FoldOrdinalScoreProjector,
    build_base_trainer_fold_arrays,
    expected_gain_from_cum4,
    extract_meta_bool,
    prepare_fold_matrices,
    probs5_to_cum4,
    resample_indices_for_domain_weight,
)
from src.models.gbdt_trainers import (
    _align_multiclass_proba,
    _compute_domain_sample_weights,
    _finalize_bundle_results,
    _init_bundle_containers,
    _run_binary_fold_projection,
)
from src.utils.logger import get_logger

logger = get_logger("Method4.LinearProbes")


class LinearProbeStackerTrainer:
    """8-fold Ridge, Logistic (binary + multiclass), RBF KernelRidge, and MLP probe trainers."""

    def __init__(
        self,
        max_features: int = 1024,
        logistic_c: float = 0.08,
        ridge_alphas: Sequence[float] = (50.0, 150.0, 400.0, 800.0),
        krr_alpha: float = 0.5,
        mlp_hidden: Sequence[int] = (128, 64),
        mlp_alpha: float = 2.0,
        random_state: int = 42,
    ) -> None:
        self.max_features = int(max_features)
        self.logistic_c = float(logistic_c)
        self.ridge_alphas = tuple(float(a) for a in ridge_alphas)
        self.krr_alpha = float(krr_alpha)
        self.mlp_hidden = tuple(int(h) for h in mlp_hidden)
        self.mlp_alpha = float(mlp_alpha)
        self.random_state = int(random_state)

    def fit_predict_folds(
        self,
        fold_datasets: Sequence[Any],
        w_hist: float = 0.5,
    ) -> Dict[str, FoldModelResult]:
        n_train, _, _, _, _, _ = build_base_trainer_fold_arrays(fold_datasets)
        n_folds = len(fold_datasets)
        n_test = len(fold_datasets[0].test_ids)
        specs = [
            ("linear_logistic_binary", "binary", (2,)),
            ("linear_logistic_multiclass", "multiclass", (2, 3, 4, 5)),
            ("linear_ridge", "regression", (2, 3, 4, 5)),
            ("tab_ridge_target", "regression", (2, 3, 4, 5)),
            ("tab_krr_rbf", "regression", (2, 3, 4, 5)),
            ("mlp_probe", "mlp_multiclass", (2, 3, 4, 5)),
        ]
        buffers = _init_bundle_containers(specs, n_train, n_folds, n_test)

        for f_idx, fd in enumerate(fold_datasets):
            seed = self.random_state + int(fd.fold)
            fm_tr = extract_meta_bool(fd.train_meta, "is_frontmatter", "is_frontmatter_collision")
            keep = ~fm_tr if int(np.sum(~fm_tr)) >= 20 else np.ones(len(fm_tr), dtype=bool)

            y_tr = np.asarray(fd.y_train_fold, dtype=np.int64)[keep]
            X_tr, X_va, X_te = prepare_fold_matrices(
                fd.X_train_fold[keep],
                fd.X_val_fold,
                fd.X_test_fold_k,
                y_train=y_tr,
                scale=True,
                max_features=self.max_features,
            )
            v_idx = np.asarray(fd.val_idx, dtype=np.int64)
            is_target_tr = extract_meta_bool(fd.train_meta, "is_target_domain")[keep]
            sw_tr = _compute_domain_sample_weights(is_target_tr, w_hist)

            # 1. Logistic Regression Binary (y >= 2)
            y_bin = (y_tr >= 2).astype(np.int64)
            if len(np.unique(y_bin)) >= 2:
                lr_bin = LogisticRegression(
                    C=self.logistic_c,
                    solver="lbfgs",
                    max_iter=1000,
                    random_state=seed,
                )
                lr_bin.fit(X_tr, y_bin, sample_weight=sw_tr)
                p_tr_bin = lr_bin.predict_proba(X_tr)[:, 1]
                p_va_bin = lr_bin.predict_proba(X_va)[:, 1]
                p_te_bin = lr_bin.predict_proba(X_te)[:, 1]
            else:
                prior = float(np.mean(y_bin))
                p_tr_bin = np.full(len(X_tr), prior, dtype=np.float64)
                p_va_bin = np.full(len(X_va), prior, dtype=np.float64)
                p_te_bin = np.full(len(X_te), prior, dtype=np.float64)

            val_c, test_c, val_raw, test_raw = _run_binary_fold_projection(
                p_tr_bin, p_va_bin, p_te_bin, y_tr, sw_tr
            )
            buffers["linear_logistic_binary"]["oof_cum"][v_idx] = val_c
            buffers["linear_logistic_binary"]["test_cum_per_fold"][f_idx] = test_c
            buffers["linear_logistic_binary"]["oof_raw_score"][v_idx] = val_raw
            buffers["linear_logistic_binary"]["test_raw_score_per_fold"][f_idx] = test_raw

            # 2. Logistic Regression MultiClass (1..5)
            y_mc = np.clip(y_tr - 1, 0, 4)
            lr_mc = LogisticRegression(
                C=self.logistic_c,
                solver="lbfgs",
                max_iter=1000,
                random_state=seed,
            )
            lr_mc.fit(X_tr, y_mc, sample_weight=sw_tr)
            classes_ = getattr(lr_mc, "classes_", None)
            val_mc_cum = probs5_to_cum4(_align_multiclass_proba(lr_mc.predict_proba(X_va), classes_))
            test_mc_cum = probs5_to_cum4(_align_multiclass_proba(lr_mc.predict_proba(X_te), classes_))
            buffers["linear_logistic_multiclass"]["oof_cum"][v_idx] = val_mc_cum
            buffers["linear_logistic_multiclass"]["test_cum_per_fold"][f_idx] = test_mc_cum
            buffers["linear_logistic_multiclass"]["oof_raw_score"][v_idx] = expected_gain_from_cum4(val_mc_cum)
            buffers["linear_logistic_multiclass"]["test_raw_score_per_fold"][f_idx] = expected_gain_from_cum4(test_mc_cum)

            # 3. Regularized Ridge Regression on normalized gain (y - 1) / 4
            y_gain = (np.clip(y_tr, 1, 5) - 1.0) / 4.0
            ridge = RidgeCV(alphas=self.ridge_alphas)
            ridge.fit(X_tr, y_gain, sample_weight=sw_tr)
            proj_r = FoldOrdinalScoreProjector(c_reg=1.0).fit(
                ridge.predict(X_tr), y_tr, sample_weight=sw_tr
            )
            val_r_raw = np.asarray(ridge.predict(X_va), dtype=np.float64)
            test_r_raw = np.asarray(ridge.predict(X_te), dtype=np.float64)
            buffers["linear_ridge"]["oof_cum"][v_idx] = proj_r.transform(val_r_raw)
            buffers["linear_ridge"]["test_cum_per_fold"][f_idx] = proj_r.transform(test_r_raw)
            buffers["linear_ridge"]["oof_raw_score"][v_idx] = val_r_raw
            buffers["linear_ridge"]["test_raw_score_per_fold"][f_idx] = test_r_raw

            # 3b. Strictly Target-domain Ridge Regression on normalized gain
            if int(np.sum(is_target_tr)) >= 20:
                X_tr_t, y_tr_t, y_gain_t = X_tr[is_target_tr], y_tr[is_target_tr], y_gain[is_target_tr]
                sw_t = np.ones(len(y_tr_t), dtype=np.float64)
            else:
                X_tr_t, y_tr_t, y_gain_t, sw_t = X_tr, y_tr, y_gain, sw_tr
            ridge_t = RidgeCV(alphas=self.ridge_alphas)
            ridge_t.fit(X_tr_t, y_gain_t, sample_weight=sw_t)
            proj_rt = FoldOrdinalScoreProjector(c_reg=1.0).fit(
                ridge_t.predict(X_tr_t), y_tr_t, sample_weight=sw_t
            )
            val_rt_raw = np.asarray(ridge_t.predict(X_va), dtype=np.float64)
            test_rt_raw = np.asarray(ridge_t.predict(X_te), dtype=np.float64)
            buffers["tab_ridge_target"]["oof_cum"][v_idx] = proj_rt.transform(val_rt_raw)
            buffers["tab_ridge_target"]["test_cum_per_fold"][f_idx] = proj_rt.transform(test_rt_raw)
            buffers["tab_ridge_target"]["oof_raw_score"][v_idx] = val_rt_raw
            buffers["tab_ridge_target"]["test_raw_score_per_fold"][f_idx] = test_rt_raw

            # 3c. Regularized Tabular RBF KernelRidge on normalized gain (exact LOO hat-matrix calibration)
            gamma_tab = 1.0 / (2.0 * max(1, X_tr.shape[1]))
            K_tr_rbf = rbf_kernel(X_tr, X_tr, gamma=gamma_tab)
            K_va_rbf = rbf_kernel(X_va, X_tr, gamma=gamma_tab)
            K_te_rbf = rbf_kernel(X_te, X_tr, gamma=gamma_tab)
            A_tab = K_tr_rbf + np.diag(self.krr_alpha / np.maximum(sw_tr, 1e-6))
            try:
                A_tab_inv = np.linalg.inv(A_tab)
                dual_tab = A_tab_inv @ y_gain
                s_tr_k = np.asarray(K_tr_rbf @ dual_tab, dtype=np.float64)
                h_diag_k = np.clip(np.sum(K_tr_rbf * A_tab_inv.T, axis=1), 0.0, 0.95)
                s_tr_k_loo = (s_tr_k - h_diag_k * y_gain) / np.maximum(1.0 - h_diag_k, 0.05)
                val_k_raw = np.asarray(K_va_rbf @ dual_tab, dtype=np.float64)
                test_k_raw = np.asarray(K_te_rbf @ dual_tab, dtype=np.float64)
            except np.linalg.LinAlgError:
                krr = KernelRidge(alpha=self.krr_alpha, kernel="rbf", gamma=gamma_tab)
                krr.fit(X_tr, y_gain, sample_weight=sw_tr)
                s_tr_k_loo = np.asarray(krr.predict(X_tr), dtype=np.float64)
                val_k_raw = np.asarray(krr.predict(X_va), dtype=np.float64)
                test_k_raw = np.asarray(krr.predict(X_te), dtype=np.float64)
            proj_k = FoldOrdinalScoreProjector(c_reg=1.0).fit(
                s_tr_k_loo, y_tr, sample_weight=sw_tr
            )
            buffers["tab_krr_rbf"]["oof_cum"][v_idx] = proj_k.transform(val_k_raw)
            buffers["tab_krr_rbf"]["test_cum_per_fold"][f_idx] = proj_k.transform(test_k_raw)
            buffers["tab_krr_rbf"]["oof_raw_score"][v_idx] = val_k_raw
            buffers["tab_krr_rbf"]["test_raw_score_per_fold"][f_idx] = test_k_raw

            # 4. Regularized MLP Probe
            res_idx = resample_indices_for_domain_weight(is_target_tr, w_hist=w_hist, seed=seed)
            X_mlp_fit = X_tr[res_idx]
            y_mlp_fit = np.clip(y_tr[res_idx] - 1, 0, 4)
            use_es = len(X_mlp_fit) >= 80 and int(np.min(np.unique(y_mlp_fit, return_counts=True)[1])) >= 2
            mlp = MLPClassifier(
                hidden_layer_sizes=self.mlp_hidden,
                alpha=self.mlp_alpha,
                early_stopping=use_es,
                validation_fraction=0.12 if use_es else 0.1,
                n_iter_no_change=12,
                max_iter=180,
                random_state=seed,
            )
            mlp.fit(X_mlp_fit, y_mlp_fit)
            mlp_classes = getattr(mlp, "classes_", None)
            val_mlp_cum = probs5_to_cum4(_align_multiclass_proba(mlp.predict_proba(X_va), mlp_classes))
            test_mlp_cum = probs5_to_cum4(_align_multiclass_proba(mlp.predict_proba(X_te), mlp_classes))
            buffers["mlp_probe"]["oof_cum"][v_idx] = val_mlp_cum
            buffers["mlp_probe"]["test_cum_per_fold"][f_idx] = test_mlp_cum
            buffers["mlp_probe"]["oof_raw_score"][v_idx] = expected_gain_from_cum4(val_mlp_cum)
            buffers["mlp_probe"]["test_raw_score_per_fold"][f_idx] = expected_gain_from_cum4(test_mlp_cum)

        logger.info(f"Completed 8-fold Linear/MLP probes (w_hist={w_hist:.3f})")
        return _finalize_bundle_results(buffers)
