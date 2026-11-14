"""Method-4 unified 8-fold OOF training, Target-1781 meta-stacking, and Cross-Venn-Abers orchestration."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import numpy as np

from src.features.feature_distillation import FeatureDistiller

from src.models.common import (
    FoldModelResult,
    build_base_trainer_fold_arrays,
    extract_meta_bool,
    extract_meta_str,
)
from src.models.domain_adapter import DomainAdapter
from src.models.gbdt_trainers import (
    CatBoostBundleTrainer,
    LightGBMBundleTrainer,
    XGBoostBundleTrainer,
)
from src.models.kernel_multimodal_trainer import KernelMultiModalTrainer
from src.models.linear_probe_trainer import LinearProbeStackerTrainer
from src.models.meta_stacker import ConvexNonNegativeMetaStacker, MetaStackerResult
from src.models.tabular_dl_trainers import (
    TabICLTrainer,
    TabMOrdinalTrainer,
    TabPFNTrainer,
)
from src.models.venn_abers_calibrator import CrossVennAbersOrdinalCalibrator
from src.optimization.dinkelbach_wcrc_solver import (
    DinkelbachWCRCSolver,
    MC298MBRSolver,
    compute_expected_wcrc_components,
)
from src.utils.logger import get_logger

logger = get_logger("Method4.UnifiedTrainer")


def _exact_wcrc_eval(
    active_mask: np.ndarray,
    g_score: np.ndarray,
    y_true: np.ndarray,
    ids: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Evaluates discrete WCRC harmonic score on realized labels without leakage.

    Q uses graded utility (y - 1) / 4 with DCG weights 1 / log2(r + 1);
    R uses binary coverage recall of genuine papers (y >= 2).
    """
    sel_idx = np.flatnonzero(active_mask)
    m = len(sel_idx)
    y_f = np.asarray(y_true, dtype=np.float64)
    g_true = np.clip((y_f - 1.0) / 4.0, 0.0, 1.0)
    r_true = (y_f >= 2.0).astype(np.float64)
    total_pos = float(np.sum(r_true))
    if m == 0 or total_pos <= 0.0:
        return {"Q": 0.0, "R": 0.0, "Score": 0.0, "m": float(m)}

    if ids is not None:
        order_keys = sorted(
            sel_idx.tolist(),
            key=lambda i: (-float(g_score[i]), str(ids[i])),
        )
    else:
        order_keys = sorted(sel_idx.tolist(), key=lambda i: -float(g_score[i]))

    ord_idx = np.asarray(order_keys, dtype=np.int64)
    ranks = np.arange(1, m + 1, dtype=np.float64)
    w = 1.0 / np.log2(ranks + 1.0)
    g_ord = g_true[ord_idx]
    r_ord = r_true[ord_idx]
    num = float(np.sum(w * g_ord))
    q_val = num / float(np.sum(w))
    r_val = float(np.sum(r_ord)) / total_pos
    score = (2.0 * q_val * r_val / (q_val + r_val)) if (q_val + r_val) > 0.0 else 0.0
    return {"Q": q_val, "R": r_val, "Score": score, "m": float(m)}


class Method4UnifiedTrainer:
    """Orchestrates domain-weight tuning, 7 heterogeneous 8-fold base families,
    Target-1781 convex non-negative meta-stacking, Cross-Venn-Abers calibration,
    and artifact serialization for deterministic --cpu-replay inference."""

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        cpu_replay: bool = False,
        checkpoint_dir: str = "artifacts/models",
        random_state: int = 42,
    ) -> None:
        self.config = dict(config or {})
        self.cpu_replay = bool(cpu_replay)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.random_state = int(random_state)

        model_cfg = self.config.get("models", {})
        self.w_hist_grid: Sequence[float] = tuple(
            float(w) for w in model_cfg.get("w_hist_grid", (0.0, 0.25, 0.5, 0.75, 1.0))
        )
        self.w_hist_fixed: Optional[float] = (
            None if model_cfg.get("w_hist") is None else float(model_cfg["w_hist"])
        )
        self.calibration_method: str = str(model_cfg.get("calibration_method", "hybrid_venn_abers"))
        self.calibration_smooth_alpha: float = float(model_cfg.get("calibration_smooth_alpha", 0.85))
        opt_cfg = self.config.get("optimization", {})
        mbr_cfg = opt_cfg.get("mbr", {}) if isinstance(opt_cfg.get("mbr"), dict) else {}
        self.mbr_scenarios: int = int(
            mbr_cfg.get("n_scenarios", opt_cfg.get("mbr_scenarios", 500))
        )
        self.enable_lightgbm: bool = bool(model_cfg.get("enable_lightgbm", True))
        self.enable_catboost: bool = bool(model_cfg.get("enable_catboost", True))
        self.enable_xgboost: bool = bool(model_cfg.get("enable_xgboost", True))
        self.enable_tabm: bool = bool(model_cfg.get("enable_tabm", True))
        self.enable_tabicl: bool = bool(model_cfg.get("enable_tabicl", True))
        self.enable_tabpfn: bool = bool(model_cfg.get("enable_tabpfn", True))
        self.enable_linear_probes: bool = bool(model_cfg.get("enable_linear_probes", True))
        self.enable_kernel_multimodal: bool = bool(model_cfg.get("enable_kernel_multimodal", True))
        self.enable_feature_distillation: bool = bool(model_cfg.get("enable_feature_distillation", True))
        self.distilled_feature_dim: int = int(model_cfg.get("distilled_feature_dim", 60))
        self.enable_base_calibration: bool = bool(model_cfg.get("enable_base_calibration", False))
        self.meta_stacker_objective: str = str(model_cfg.get("meta_stacker_objective", "hybrid_mc298"))

        self.w_hist_: float = 0.5
        self.w_hist_history_: Dict[float, Dict[str, float]] = {}
        self.base_results_: Dict[str, FoldModelResult] = {}
        self.meta_result_: Optional[MetaStackerResult] = None
        self.calibrator_: Optional[CrossVennAbersOrdinalCalibrator] = None

    def _collect_meta_arrays(
        self,
        fold_datasets: Sequence[Any],
        n_train: int,
    ) -> Dict[str, np.ndarray]:
        """Extracts aligned train IDs and venue metadata across fold datasets."""
        train_ids = np.zeros(n_train, dtype=np.int64)
        train_venues = np.full(n_train, "unknown", dtype=object)

        for fd in fold_datasets:
            if hasattr(fd, "train_idx") and len(fd.train_idx) > 0:
                t_idx = np.asarray(fd.train_idx, dtype=np.int64)
                train_ids[t_idx] = np.asarray(fd.train_ids, dtype=np.int64)
                train_venues[t_idx] = extract_meta_str(fd.train_meta, "venue")
            v_idx = np.asarray(fd.val_idx, dtype=np.int64)
            train_ids[v_idx] = np.asarray(fd.val_ids, dtype=np.int64)
            train_venues[v_idx] = extract_meta_str(fd.val_meta, "venue")

        test_meta = fold_datasets[0].test_meta
        test_ids = np.asarray(fold_datasets[0].test_ids, dtype=np.int64)
        test_venues = extract_meta_str(test_meta, "venue")
        fm_test = extract_meta_bool(test_meta, "is_frontmatter", "is_frontmatter_collision")
        return {
            "train_ids": train_ids,
            "train_venues": train_venues,
            "test_ids": test_ids,
            "test_venues": test_venues,
            "fm_test": fm_test,
        }

    def _build_trainers(self) -> List[Any]:
        """Instantiates configured 8-fold base model trainer bundles."""
        mcfg = self.config.get("models", {})
        trainers: List[Any] = []
        if self.enable_lightgbm:
            trainers.append(
                LightGBMBundleTrainer(
                    n_estimators=int(mcfg.get("lgb_n_estimators", 800)),
                    learning_rate=float(mcfg.get("lgb_lr", 0.03)),
                    random_state=self.random_state,
                    cpu_only=self.cpu_replay,
                )
            )
        if self.enable_catboost:
            trainers.append(
                CatBoostBundleTrainer(
                    iterations=int(mcfg.get("cb_iterations", 900)),
                    learning_rate=float(mcfg.get("cb_lr", 0.035)),
                    random_state=self.random_state,
                    cpu_only=self.cpu_replay,
                )
            )
        if self.enable_xgboost:
            trainers.append(
                XGBoostBundleTrainer(
                    n_estimators=int(mcfg.get("xgb_n_estimators", 800)),
                    learning_rate=float(mcfg.get("xgb_lr", 0.03)),
                    random_state=self.random_state,
                    cpu_only=self.cpu_replay,
                )
            )
        if self.enable_tabm:
            trainers.append(
                TabMOrdinalTrainer(
                    max_features=int(mcfg.get("tabm_max_features", 384)),
                    epochs=int(mcfg.get("tabm_epochs", 40)),
                    k_heads=int(mcfg.get("tabm_k_heads", 16)),
                    random_state=self.random_state,
                    cpu_only=self.cpu_replay,
                )
            )
        if self.enable_tabicl:
            trainers.append(
                TabICLTrainer(
                    n_estimators=int(mcfg.get("tabicl_n_estimators", 8)),
                    max_features=int(mcfg.get("tabicl_max_features", 300)),
                    allow_auto_download=not self.cpu_replay,
                    random_state=self.random_state,
                    cpu_only=self.cpu_replay,
                )
            )
        if self.enable_tabpfn:
            trainers.append(
                TabPFNTrainer(
                    n_estimators=int(mcfg.get("tabpfn_n_estimators", 4)),
                    max_features=int(mcfg.get("tabpfn_max_features", 96)),
                    random_state=self.random_state,
                    cpu_only=self.cpu_replay,
                )
            )
        if self.enable_linear_probes:
            trainers.append(
                LinearProbeStackerTrainer(
                    max_features=int(mcfg.get("linear_max_features", 1024)),
                    random_state=self.random_state,
                )
            )
        if self.enable_kernel_multimodal:
            paths_cfg = self.config.get("paths", {})
            emb_dir = paths_cfg.get("embeddings_dir", "artifacts/embeddings")
            trainers.append(
                KernelMultiModalTrainer(
                    embeddings_dir=emb_dir,
                    gamma=float(mcfg.get("kernel_rbf_gamma", 2.5)),
                    krr_alpha=float(mcfg.get("kernel_krr_alpha", 0.5)),
                    svc_c=float(mcfg.get("kernel_svc_c", 0.8)),
                    max_hist_weight=float(mcfg.get("kernel_max_hist_weight", 0.35)),
                    random_state=self.random_state,
                )
            )
        return trainers

    def fit_cv(
        self,
        fold_datasets: Sequence[Any],
        save_artifacts: bool = True,
    ) -> Dict[str, Any]:
        """Runs nested Hist-713 tuning, 8-fold base training, Target meta-stacking & calibration."""
        if not fold_datasets:
            raise ValueError("fold_datasets cannot be empty.")

        # High-SNR Feature Distillation: distill down to ~45-65 domain features for tree/TabPFN/Kernel models
        raw_fold_datasets = fold_datasets
        if self.enable_feature_distillation:
            distiller = FeatureDistiller(target_dim=self.distilled_feature_dim)
            distilled_fold_datasets = distiller.distill_folds(fold_datasets)
        else:
            distilled_fold_datasets = fold_datasets

        n_train, y_all, folds_all, target_all, fm_all, _ = build_base_trainer_fold_arrays(raw_fold_datasets)
        meta_arrays = self._collect_meta_arrays(raw_fold_datasets, n_train)

        # 1. Tune Hist-713 domain-shift weight strictly via Target-1781 nested OOF
        if self.w_hist_fixed is not None:
            self.w_hist_ = self.w_hist_fixed
            self.w_hist_history_ = {}
        else:
            adapter = DomainAdapter(w_hist=0.75)
            eff_grid = [w for w in self.w_hist_grid if w >= 0.50] or list(self.w_hist_grid)
            self.w_hist_ = adapter.tune_w_hist(
                raw_fold_datasets, w_grid=eff_grid, seed=self.random_state
            )
            self.w_hist_history_ = dict(adapter.tuning_history)

        # 2. Fit all 8-fold base trainer bundles
        base_results: Dict[str, FoldModelResult] = {}
        distilled_types = (
            LightGBMBundleTrainer,
            CatBoostBundleTrainer,
            XGBoostBundleTrainer,
            TabPFNTrainer,
            KernelMultiModalTrainer,
        )
        for trainer in self._build_trainers():
            use_folds = distilled_fold_datasets if isinstance(trainer, distilled_types) else raw_fold_datasets
            bundle = trainer.fit_predict_folds(use_folds, w_hist=self.w_hist_)
            base_results.update(bundle)

        avail_names = [k for k, v in base_results.items() if v.available]
        skipped_names = {k: v.notes for k, v in base_results.items() if not v.available}
        if not avail_names:
            raise RuntimeError("Every base trainer bundle failed or was unavailable.")
        self.base_results_ = base_results
        logger.info(f"Available base models ({len(avail_names)}): {avail_names}")
        if skipped_names:
            logger.info(f"Gracefully skipped models ({len(skipped_names)}): {skipped_names}")

        # 3. Optional Base Model Pre-Calibration & Convex Non-Negative Meta-Stacker
        base_results_for_stacker = base_results
        if self.enable_base_calibration:
            base_results_for_stacker = {}
            for name, r in base_results.items():
                if not r.available:
                    base_results_for_stacker[name] = r
                    continue
                b_cal = CrossVennAbersOrdinalCalibrator(
                    method=self.calibration_method,
                    smooth_alpha=self.calibration_smooth_alpha,
                )
                b_oof = b_cal.fit_transform_oof(
                    raw_cum_oof=r.oof_cum,
                    y=y_all,
                    folds=folds_all,
                    is_target_domain=target_all,
                    is_frontmatter=fm_all,
                )
                cal_test_fold = np.zeros_like(r.test_cum_per_fold)
                for f_pos, k in enumerate(b_cal.folds_seen):
                    for c_idx, c in enumerate(b_cal.THRESHOLDS):
                        cal_test_fold[f_pos, :, c_idx] = b_cal.fold_calibrators[k][c].predict_proba(
                            r.test_cum_per_fold[f_pos, :, c_idx]
                        )
                base_results_for_stacker[name] = replace(
                    r,
                    oof_cum=b_oof["cum_probs"],
                    test_cum_per_fold=cal_test_fold,
                )

        stacker = ConvexNonNegativeMetaStacker(
            l2_uniform_reg=float(self.config.get("models", {}).get("meta_l2_reg", 0.015)),
            brier_blend=float(self.config.get("models", {}).get("meta_brier_blend", 0.10)),
            objective=self.meta_stacker_objective,
        )
        meta_res = stacker.fit_predict_oof_and_test(
            base_results=base_results_for_stacker,
            y_all=y_all,
            folds_all=folds_all,
            is_target_domain=target_all,
            is_frontmatter=fm_all,
            ids_all=meta_arrays["train_ids"],
        )
        self.meta_result_ = meta_res

        # 4. Cross-Venn-Abers Ordinal Calibration strictly on Target-1781 OOF
        calibrator = CrossVennAbersOrdinalCalibrator(
            method=self.calibration_method,
            smooth_alpha=self.calibration_smooth_alpha,
        )
        oof_cal = calibrator.fit_transform_oof(
            raw_cum_oof=meta_res.raw_meta_oof_cum,
            y=y_all,
            folds=folds_all,
            is_target_domain=target_all,
            is_frontmatter=fm_all,
        )
        test_cal = calibrator.predict(
            raw_cum_test=meta_res.raw_meta_test_cum_per_fold,
            is_frontmatter=meta_arrays["fm_test"],
        )
        self.calibrator_ = calibrator

        # 5. Evaluate OOF decision quality strictly on Target-1781 validated rows
        eval_mask = target_all & (folds_all >= 0)
        dink = DinkelbachWCRCSolver()
        dink_mask_oof, dink_diag_oof = dink.solve(
            r_hat=oof_cal["r_hat"][eval_mask],
            g_hat=oof_cal["g_hat"][eval_mask],
            is_frontmatter=fm_all[eval_mask],
            ids=meta_arrays["train_ids"][eval_mask],
        )
        dink_realized = _exact_wcrc_eval(
            dink_mask_oof,
            oof_cal["g_hat"][eval_mask] + 1e-7 * meta_res.raw_meta_oof_g[eval_mask],
            y_all[eval_mask],
            ids=meta_arrays["train_ids"][eval_mask],
        )

        mbr = MC298MBRSolver(
            n_scenarios=self.mbr_scenarios,
            sample_size=min(298, int(np.sum(eval_mask))),
            seed=self.random_state,
        )
        mbr_mask_oof, mbr_diag_oof = mbr.solve(
            probs_5class=oof_cal["probs_5class"][eval_mask],
            g_hat=oof_cal["g_hat"][eval_mask],
            venues=meta_arrays["train_venues"][eval_mask],
            is_frontmatter=fm_all[eval_mask],
            ids=meta_arrays["train_ids"][eval_mask],
            init_active_mask=dink_mask_oof,
            r_hat=oof_cal["r_hat"][eval_mask],
        )
        mbr_realized = _exact_wcrc_eval(
            mbr_mask_oof,
            oof_cal["g_hat"][eval_mask] + 1e-7 * meta_res.raw_meta_oof_g[eval_mask],
            y_all[eval_mask],
            ids=meta_arrays["train_ids"][eval_mask],
        )

        # Solve Test decision mask (unconstrained Dinkelbach + MC298 MBR)
        dink_mask_test, dink_diag_test = dink.solve(
            r_hat=test_cal["r_hat"],
            g_hat=test_cal["g_hat"],
            is_frontmatter=meta_arrays["fm_test"],
            ids=meta_arrays["test_ids"],
        )
        mbr_mask_test, mbr_diag_test = mbr.solve(
            probs_5class=test_cal["probs_5class"],
            g_hat=test_cal["g_hat"],
            venues=meta_arrays["test_venues"],
            is_frontmatter=meta_arrays["fm_test"],
            ids=meta_arrays["test_ids"],
            init_active_mask=dink_mask_test,
            r_hat=test_cal["r_hat"],
        )

        logger.info(
            f"Target-1781 OOF WCRC | Dinkelbach Score={dink_realized['Score']:.5f} (m={int(dink_realized['m'])}) "
            f"| MC298-MBR Score={mbr_realized['Score']:.5f} (m={int(mbr_realized['m'])})"
        )
        logger.info(
            f"Test-596 Selection | Dinkelbach m*={int(dink_diag_test['m_star'])} "
            f"| MC298-MBR m*={int(mbr_diag_test['final_active_count'])} "
            f"(E[WCRC-298]={mbr_diag_test['final_mc_score']:.5f})"
        )

        bundle: Dict[str, Any] = {
            "w_hist": float(self.w_hist_),
            "w_hist_history": self.w_hist_history_,
            "available_models": avail_names,
            "skipped_models": skipped_names,
            "base_results": base_results,
            "meta_result": meta_res,
            "meta_weights_per_threshold": meta_res.weights_per_threshold,
            "calibrator": calibrator,
            "train_ids": meta_arrays["train_ids"],
            "test_ids": meta_arrays["test_ids"],
            "y_all": y_all,
            "folds_all": folds_all,
            "is_target_domain": target_all,
            "is_frontmatter_train": fm_all,
            "is_frontmatter_test": meta_arrays["fm_test"],
            "train_venues": meta_arrays["train_venues"],
            "test_venues": meta_arrays["test_venues"],
            "raw_meta_oof_cum": meta_res.raw_meta_oof_cum,
            "raw_meta_test_cum_per_fold": meta_res.raw_meta_test_cum_per_fold,
            "raw_meta_oof_g": meta_res.raw_meta_oof_g,
            "raw_meta_test_g": meta_res.raw_meta_test_g,
            "oof_calibrated": oof_cal,
            "test_calibrated": test_cal,
            "oof_target_dinkelbach_realized": dink_realized,
            "oof_target_mbr_realized": mbr_realized,
            "oof_target_dinkelbach_diag": dink_diag_oof,
            "oof_target_mbr_diag": mbr_diag_oof,
            "test_dinkelbach_mask": dink_mask_test,
            "test_dinkelbach_diag": dink_diag_test,
            "test_mbr_mask": mbr_mask_test,
            "test_mbr_diag": mbr_diag_test,
        }
        if save_artifacts:
            self.save_artifacts(bundle)
        return bundle

    def save_artifacts(self, bundle: Dict[str, Any]) -> Path:
        """Persists OOF, test calibrated posteriors, and metadata cleanly for --cpu-replay."""
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        npz_path = self.checkpoint_dir / "oof_and_test_bundle.npz"
        json_path = self.checkpoint_dir / "summary.json"

        np.savez_compressed(
            npz_path,
            train_ids=bundle["train_ids"],
            test_ids=bundle["test_ids"],
            y_all=bundle["y_all"],
            folds_all=bundle["folds_all"],
            is_target_domain=bundle["is_target_domain"],
            is_frontmatter_train=bundle["is_frontmatter_train"],
            is_frontmatter_test=bundle["is_frontmatter_test"],
            test_venues=bundle["test_venues"].astype(str),
            train_venues=bundle["train_venues"].astype(str),
            raw_meta_oof_cum=bundle["raw_meta_oof_cum"],
            raw_meta_test_cum_per_fold=bundle["raw_meta_test_cum_per_fold"],
            raw_meta_oof_g=bundle["raw_meta_oof_g"],
            raw_meta_test_g=bundle["raw_meta_test_g"],
            oof_cum_probs=bundle["oof_calibrated"]["cum_probs"],
            oof_r_hat=bundle["oof_calibrated"]["r_hat"],
            oof_g_hat=bundle["oof_calibrated"]["g_hat"],
            oof_probs_5class=bundle["oof_calibrated"]["probs_5class"],
            test_cum_probs=bundle["test_calibrated"]["cum_probs"],
            test_r_hat=bundle["test_calibrated"]["r_hat"],
            test_g_hat=bundle["test_calibrated"]["g_hat"],
            test_probs_5class=bundle["test_calibrated"]["probs_5class"],
            test_dinkelbach_mask=bundle["test_dinkelbach_mask"],
            test_mbr_mask=bundle["test_mbr_mask"],
        )

        summary = {
            "w_hist": bundle["w_hist"],
            "w_hist_history": {str(k): v for k, v in bundle["w_hist_history"].items()},
            "available_models": bundle["available_models"],
            "skipped_models": bundle["skipped_models"],
            "meta_weights_per_threshold": {
                str(k): v for k, v in bundle["meta_weights_per_threshold"].items()
            },
            "oof_target_dinkelbach_realized": bundle["oof_target_dinkelbach_realized"],
            "oof_target_mbr_realized": bundle["oof_target_mbr_realized"],
            "test_dinkelbach_diag": {
                k: v.tolist() if isinstance(v, np.ndarray) else (float(v) if isinstance(v, (int, float, np.number)) else v)
                for k, v in bundle["test_dinkelbach_diag"].items()
            },
            "test_mbr_diag": {
                k: v.tolist() if isinstance(v, np.ndarray) else (float(v) if isinstance(v, (int, float, np.number)) else v)
                for k, v in bundle["test_mbr_diag"].items()
            },
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        logger.info(f"Saved model OOF/test inference artifacts -> {npz_path}")
        return npz_path

    @classmethod
    def load_artifacts(cls, checkpoint_dir: str = "artifacts/models") -> Dict[str, Any]:
        """Loads persisted OOF/test bundle for deterministic CPU-only inference replay."""
        cp = Path(checkpoint_dir)
        npz_path = cp / "oof_and_test_bundle.npz"
        json_path = cp / "summary.json"
        if not npz_path.exists():
            raise FileNotFoundError(f"Saved model bundle not found: {npz_path}")

        data = np.load(npz_path, allow_pickle=False)
        summary: Dict[str, Any] = {}
        if json_path.exists():
            with open(json_path, "r", encoding="utf-8") as f:
                summary = json.load(f)

        return {
            "train_ids": data["train_ids"],
            "test_ids": data["test_ids"],
            "y_all": data["y_all"],
            "folds_all": data["folds_all"],
            "is_target_domain": data["is_target_domain"],
            "is_frontmatter_train": data["is_frontmatter_train"],
            "is_frontmatter_test": data["is_frontmatter_test"],
            "test_venues": data["test_venues"].astype(object),
            "train_venues": data["train_venues"].astype(object),
            "raw_meta_oof_cum": data["raw_meta_oof_cum"],
            "raw_meta_test_cum_per_fold": data["raw_meta_test_cum_per_fold"],
            "raw_meta_oof_g": data["raw_meta_oof_g"],
            "raw_meta_test_g": data["raw_meta_test_g"],
            "oof_calibrated": {
                "cum_probs": data["oof_cum_probs"],
                "r_hat": data["oof_r_hat"],
                "g_hat": data["oof_g_hat"],
                "probs_5class": data["oof_probs_5class"],
            },
            "test_calibrated": {
                "cum_probs": data["test_cum_probs"],
                "r_hat": data["test_r_hat"],
                "g_hat": data["test_g_hat"],
                "probs_5class": data["test_probs_5class"],
            },
            "test_dinkelbach_mask": data["test_dinkelbach_mask"],
            "test_mbr_mask": data["test_mbr_mask"],
            "summary": summary,
        }
