"""8-fold GBDT base trainers (LightGBM, CatBoost, XGBoost) with Hist-713 weighting."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

from src.models.common import (
    FoldModelResult,
    FoldOrdinalScoreProjector,
    build_base_trainer_fold_arrays,
    expected_gain_from_cum4,
    extract_meta_bool,
    extract_meta_str,
    prepare_fold_matrices,
    probs5_to_cum4,
)
from src.utils.logger import get_logger

logger = get_logger("Method4.GBDT")


def _logit(p: np.ndarray) -> np.ndarray:
    """Computes stabilized log-odds from probability array."""
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def _align_multiclass_proba(
    probs: np.ndarray,
    classes: Optional[Sequence[int]],
    n_classes: int = 5,
) -> np.ndarray:
    """Aligns classifier predict_proba columns to fixed 0..n_classes-1 slots."""
    out = np.zeros((len(probs), n_classes), dtype=np.float64)
    if classes is None:
        k = min(n_classes, probs.shape[1])
        out[:, :k] = probs[:, :k]
    else:
        for col_idx, cls in enumerate(classes):
            c_int = int(cls)
            if 0 <= c_int < n_classes and col_idx < probs.shape[1]:
                out[:, c_int] = probs[:, col_idx]
    row_sum = np.sum(out, axis=1, keepdims=True)
    return np.where(row_sum > 1e-12, out / np.maximum(row_sum, 1e-12), 1.0 / n_classes)


def _compute_domain_sample_weights(
    is_target_domain: np.ndarray,
    w_hist: float,
) -> np.ndarray:
    """Assigns weight 1.0 to Target-1781 rows and w_hist to Hist-713 rows."""
    t_mask = np.asarray(is_target_domain, dtype=bool)
    return np.where(t_mask, 1.0, float(max(1e-4, w_hist))).astype(np.float64)


def _build_sorted_ltr_groups(
    is_target_domain: np.ndarray,
    venues: np.ndarray,
    sample_weights: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Builds contiguous query groups sorted for LTR training.

    Groups by (is_target_domain, venue) when groups have >=2 items; falls back to
    grouping by is_target_domain alone if every venue group is singleton.
    """
    t_mask = np.asarray(is_target_domain, dtype=bool)
    keys = np.array([f"{int(t)}_{str(v)}" for t, v in zip(t_mask, venues)], dtype=object)
    _, counts_check = np.unique(keys, return_counts=True)
    if int(np.max(counts_check)) < 2:
        keys = np.array([f"dom_{int(t)}" for t in t_mask], dtype=object)

    _, inverse = np.unique(keys, return_inverse=True)
    sort_order = np.argsort(inverse, kind="mergesort")
    sorted_qids = inverse[sort_order]
    _, first_idx, group_counts = np.unique(sorted_qids, return_index=True, return_counts=True)
    # np.unique returns values sorted by unique qid, preserving exact group order
    order_of_groups = np.argsort(first_idx)
    group_counts = group_counts[order_of_groups]
    first_idx = first_idx[order_of_groups]
    sorted_sw = np.asarray(sample_weights, dtype=np.float64)[sort_order]
    group_weights = sorted_sw[first_idx]
    return sort_order, sorted_qids, group_counts, sorted_sw, group_weights


def _split_internal_es_indices(
    y_train: np.ndarray,
    is_target_train: np.ndarray,
    seed: int = 42,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Splits a small leak-free Target-1781 holdout from Train_Fold_k for early stopping."""
    target_idx = np.flatnonzero(is_target_train)
    if len(target_idx) < 80:
        return None
    y_target = y_train[target_idx]
    _, counts = np.unique(y_target, return_counts=True)
    strat = y_target if int(np.min(counts)) >= 2 else (y_target >= 2).astype(np.int64)
    if len(np.unique(strat)) < 2:
        return None
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    fit_loc, es_loc = next(splitter.split(target_idx, strat))
    es_global = np.sort(target_idx[es_loc])
    es_mask = np.zeros(len(y_train), dtype=bool)
    es_mask[es_global] = True
    fit_global = np.flatnonzero(~es_mask)
    return fit_global, es_global


def _run_binary_fold_projection(
    p_train: np.ndarray,
    p_val: np.ndarray,
    p_test: np.ndarray,
    y_train: np.ndarray,
    sw_train: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Converts native binary P(y>=2) into monotonic-aware (N, 4) cumulative probs."""
    proj = FoldOrdinalScoreProjector(c_reg=1.0).fit(_logit(p_train), y_train, sample_weight=sw_train)
    val_cum = proj.transform(_logit(p_val))
    test_cum = proj.transform(_logit(p_test))
    val_cum[:, 0] = np.clip(p_val, 1e-6, 1.0 - 1e-6)
    test_cum[:, 0] = np.clip(p_test, 1e-6, 1.0 - 1e-6)
    return val_cum, test_cum, np.asarray(p_val, dtype=np.float64), np.asarray(p_test, dtype=np.float64)


def _run_ranker_fold_projection(
    s_train: np.ndarray,
    s_val: np.ndarray,
    s_test: np.ndarray,
    y_train: np.ndarray,
    sw_train: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Projects raw ranker scores into (N, 4) cumulative probs strictly via Train_Fold_k."""
    proj = FoldOrdinalScoreProjector(c_reg=1.0).fit(s_train, y_train, sample_weight=sw_train)
    return (
        proj.transform(s_val),
        proj.transform(s_test),
        np.asarray(s_val, dtype=np.float64),
        np.asarray(s_test, dtype=np.float64),
    )


def _init_bundle_containers(
    model_specs: Sequence[Tuple[str, str, Tuple[int, ...]]],
    n_train: int,
    n_folds: int,
    n_test: int,
) -> Dict[str, Dict[str, Any]]:
    """Allocates output OOF and per-fold test buffers for a GBDT trainer bundle."""
    buffers: Dict[str, Dict[str, Any]] = {}
    for name, task_type, active_thr in model_specs:
        buffers[name] = {
            "task_type": task_type,
            "active_thresholds": active_thr,
            "oof_cum": np.zeros((n_train, 4), dtype=np.float64),
            "test_cum_per_fold": np.zeros((n_folds, n_test, 4), dtype=np.float64),
            "oof_raw_score": np.zeros(n_train, dtype=np.float64),
            "test_raw_score_per_fold": np.zeros((n_folds, n_test), dtype=np.float64),
            "notes": [],
        }
    return buffers


def _finalize_bundle_results(
    buffers: Dict[str, Dict[str, Any]],
) -> Dict[str, FoldModelResult]:
    """Converts accumulated fold buffers into FoldModelResult dictionary."""
    out: Dict[str, FoldModelResult] = {}
    for name, buf in buffers.items():
        out[name] = FoldModelResult(
            model_name=name,
            task_type=buf["task_type"],
            oof_cum=buf["oof_cum"],
            test_cum_per_fold=buf["test_cum_per_fold"],
            oof_raw_score=buf["oof_raw_score"],
            test_raw_score_per_fold=buf["test_raw_score_per_fold"],
            active_thresholds=buf["active_thresholds"],
            available=True,
            notes="; ".join(buf["notes"][:3]),
        )
    return out


class LightGBMBundleTrainer:
    """8-fold LightGBM base models: binary (y>=2), multiclass (1..5), lambdarank, rank_xendcg."""

    def __init__(
        self,
        n_estimators: int = 800,
        learning_rate: float = 0.03,
        num_leaves: int = 31,
        min_child_samples: int = 20,
        subsample: float = 0.8,
        colsample_bytree: float = 0.65,
        reg_alpha: float = 1.0,
        reg_lambda: float = 5.0,
        include_xendcg: bool = True,
        max_features: Optional[int] = 60,
        random_state: int = 42,
        cpu_only: bool = False,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.num_leaves = int(num_leaves)
        self.min_child_samples = int(min_child_samples)
        self.subsample = float(subsample)
        self.colsample_bytree = float(colsample_bytree)
        self.reg_alpha = float(reg_alpha)
        self.reg_lambda = float(reg_lambda)
        self.include_xendcg = bool(include_xendcg)
        self.max_features = None if max_features is None else int(max_features)
        self.random_state = int(random_state)
        self.cpu_only = bool(cpu_only)

    def _base_params(self, fold: int, n_train: int) -> Dict[str, Any]:
        return {
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "min_child_samples": max(5, min(self.min_child_samples, max(5, n_train // 10))),
            "subsample": self.subsample,
            "subsample_freq": 1,
            "colsample_bytree": self.colsample_bytree,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
            "n_jobs": -1,
            "random_state": self.random_state + int(fold),
            "verbosity": -1,
        }

    def _fit_with_optional_es(
        self,
        estimator_cls: Any,
        X_tr: np.ndarray,
        y_target: np.ndarray,
        sw_tr: np.ndarray,
        is_target_tr: np.ndarray,
        params: Dict[str, Any],
        fold: int,
    ) -> Any:
        import lightgbm as lgb

        es_split = _split_internal_es_indices(
            y_train=(y_target + 1 if np.max(y_target) <= 4 and len(np.unique(y_target)) > 2 else y_target),
            is_target_train=is_target_tr,
            seed=self.random_state + int(fold),
        )
        n_est = self.n_estimators
        if es_split is not None and self.n_estimators > 150:
            fit_idx, es_idx = es_split
            es_model = estimator_cls(n_estimators=self.n_estimators, **params)
            es_model.fit(
                X_tr[fit_idx],
                y_target[fit_idx],
                sample_weight=sw_tr[fit_idx],
                eval_set=[(X_tr[es_idx], y_target[es_idx])],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            best_it = int(getattr(es_model, "best_iteration_", 0) or 0)
            if best_it > 0:
                n_est = min(self.n_estimators, max(40, int(round(best_it * 1.1))))
        model = estimator_cls(n_estimators=n_est, **params)
        model.fit(X_tr, y_target, sample_weight=sw_tr)
        return model

    def fit_predict_folds(
        self,
        fold_datasets: Sequence[Any],
        w_hist: float = 0.5,
    ) -> Dict[str, FoldModelResult]:
        import lightgbm as lgb

        n_train, _, _, _, _, _ = build_base_trainer_fold_arrays(fold_datasets)
        n_folds = len(fold_datasets)
        n_test = len(fold_datasets[0].test_ids)
        specs = [
            ("lgbm_binary", "binary", (2,)),
            ("lgbm_multiclass", "multiclass", (2, 3, 4, 5)),
            ("lgbm_reg_gain", "regression", (2, 3, 4, 5)),
            ("lgbm_lambdarank", "ranker", (2, 3, 4, 5)),
        ]
        if self.include_xendcg:
            specs.append(("lgbm_rank_xendcg", "ranker", (2, 3, 4, 5)))
        buffers = _init_bundle_containers(specs, n_train, n_folds, n_test)

        ranker_objectives = [("lgbm_lambdarank", "lambdarank")]
        if self.include_xendcg:
            ranker_objectives.append(("lgbm_rank_xendcg", "rank_xendcg"))

        for f_idx, fd in enumerate(fold_datasets):
            fm_tr = extract_meta_bool(fd.train_meta, "is_frontmatter", "is_frontmatter_collision")
            keep = ~fm_tr if int(np.sum(~fm_tr)) >= 20 else np.ones(len(fm_tr), dtype=bool)
            y_tr = np.asarray(fd.y_train_fold, dtype=np.int64)[keep]
            X_tr, X_va, X_te = prepare_fold_matrices(
                fd.X_train_fold[keep],
                fd.X_val_fold,
                fd.X_test_fold_k,
                y_train=y_tr,
                scale=False,
                max_features=self.max_features,
            )
            v_idx = np.asarray(fd.val_idx, dtype=np.int64)
            is_target_tr = extract_meta_bool(fd.train_meta, "is_target_domain")[keep]
            venues_tr = extract_meta_str(fd.train_meta, "venue")[keep]
            sw_tr = _compute_domain_sample_weights(is_target_tr, w_hist)
            base_params = self._base_params(fd.fold, len(y_tr))

            # 1. Binary (y >= 2)
            y_bin = (y_tr >= 2).astype(np.int64)
            bin_model = self._fit_with_optional_es(
                lgb.LGBMClassifier,
                X_tr,
                y_bin,
                sw_tr,
                is_target_tr,
                {**base_params, "objective": "binary"},
                fd.fold,
            )
            val_c, test_c, val_raw, test_raw = _run_binary_fold_projection(
                bin_model.predict_proba(X_tr)[:, 1],
                bin_model.predict_proba(X_va)[:, 1],
                bin_model.predict_proba(X_te)[:, 1],
                y_tr,
                sw_tr,
            )
            buffers["lgbm_binary"]["oof_cum"][v_idx] = val_c
            buffers["lgbm_binary"]["test_cum_per_fold"][f_idx] = test_c
            buffers["lgbm_binary"]["oof_raw_score"][v_idx] = val_raw
            buffers["lgbm_binary"]["test_raw_score_per_fold"][f_idx] = test_raw

            # 2. MultiClass (0..4)
            y_mc = np.clip(y_tr - 1, 0, 4)
            mc_model = self._fit_with_optional_es(
                lgb.LGBMClassifier,
                X_tr,
                y_mc,
                sw_tr,
                is_target_tr,
                {**base_params, "objective": "multiclass", "num_class": 5},
                fd.fold,
            )
            classes_ = getattr(mc_model, "classes_", None)
            val_p5 = _align_multiclass_proba(mc_model.predict_proba(X_va), classes_)
            test_p5 = _align_multiclass_proba(mc_model.predict_proba(X_te), classes_)
            val_mc_cum = probs5_to_cum4(val_p5)
            test_mc_cum = probs5_to_cum4(test_p5)
            buffers["lgbm_multiclass"]["oof_cum"][v_idx] = val_mc_cum
            buffers["lgbm_multiclass"]["test_cum_per_fold"][f_idx] = test_mc_cum
            buffers["lgbm_multiclass"]["oof_raw_score"][v_idx] = expected_gain_from_cum4(val_mc_cum)
            buffers["lgbm_multiclass"]["test_raw_score_per_fold"][f_idx] = expected_gain_from_cum4(test_mc_cum)

            # 2b. Continuous-gain Regression (normalized gain (y - 1) / 4)
            y_gain = (np.clip(y_tr, 1, 5) - 1.0) / 4.0
            reg_model = lgb.LGBMRegressor(
                n_estimators=min(self.n_estimators, 240),
                learning_rate=0.025,
                num_leaves=15,
                min_child_samples=30,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.5,
                reg_alpha=2.0,
                reg_lambda=8.0,
                n_jobs=-1,
                random_state=self.random_state + int(fd.fold),
                verbosity=-1,
            )
            reg_model.fit(X_tr, y_gain, sample_weight=sw_tr)
            val_c, test_c, val_raw, test_raw = _run_ranker_fold_projection(
                reg_model.predict(X_tr),
                reg_model.predict(X_va),
                reg_model.predict(X_te),
                y_tr,
                sw_tr,
            )
            buffers["lgbm_reg_gain"]["oof_cum"][v_idx] = val_c
            buffers["lgbm_reg_gain"]["test_cum_per_fold"][f_idx] = test_c
            buffers["lgbm_reg_gain"]["oof_raw_score"][v_idx] = val_raw
            buffers["lgbm_reg_gain"]["test_raw_score_per_fold"][f_idx] = test_raw

            # 3. Ranking (lambdarank / rank_xendcg)
            sort_ord, _, grp_counts, sorted_sw, _ = _build_sorted_ltr_groups(
                is_target_tr, venues_tr, sw_tr
            )
            X_ltr = X_tr[sort_ord]
            y_ltr = np.clip(y_tr[sort_ord] - 1, 0, 4)
            n_rank_est = min(self.n_estimators, 120)
            for key, obj_name in ranker_objectives:
                rank_params = {
                    **base_params,
                    "n_estimators": n_rank_est,
                    "num_leaves": 15,
                    "min_child_samples": max(5, min(30, max(5, len(y_tr) // 10))),
                    "colsample_bytree": 0.5,
                    "reg_alpha": 2.0,
                    "reg_lambda": 8.0,
                    "objective": obj_name,
                }
                if obj_name == "lambdarank":
                    rank_params["label_gain"] = [0, 1, 2, 3, 4]
                rank_model = lgb.LGBMRanker(**rank_params)
                rank_model.fit(
                    X_ltr,
                    y_ltr,
                    group=grp_counts.tolist(),
                    sample_weight=sorted_sw,
                )
                val_c, test_c, val_raw, test_raw = _run_ranker_fold_projection(
                    rank_model.predict(X_tr),
                    rank_model.predict(X_va),
                    rank_model.predict(X_te),
                    y_tr,
                    sw_tr,
                )
                buffers[key]["oof_cum"][v_idx] = val_c
                buffers[key]["test_cum_per_fold"][f_idx] = test_c
                buffers[key]["oof_raw_score"][v_idx] = val_raw
                buffers[key]["test_raw_score_per_fold"][f_idx] = test_raw

        logger.info(f"Completed 8-fold LightGBM bundle (w_hist={w_hist:.3f})")
        return _finalize_bundle_results(buffers)


class CatBoostBundleTrainer:
    """8-fold CatBoost base models: Logloss (y>=2), MultiClass (1..5), YetiRank."""

    def __init__(
        self,
        iterations: int = 900,
        learning_rate: float = 0.035,
        depth: int = 6,
        l2_leaf_reg: float = 5.0,
        max_features: Optional[int] = 60,
        random_state: int = 42,
        cpu_only: bool = False,
    ) -> None:
        self.iterations = int(iterations)
        self.learning_rate = float(learning_rate)
        self.depth = int(depth)
        self.l2_leaf_reg = float(l2_leaf_reg)
        self.max_features = None if max_features is None else int(max_features)
        self.random_state = int(random_state)
        self.cpu_only = bool(cpu_only)

    def _fit_clf_with_fallback(
        self,
        clf_kwargs: Dict[str, Any],
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        sw_tr: np.ndarray,
        is_target_tr: np.ndarray,
        fold: int,
    ) -> Any:
        from catboost import CatBoostClassifier, Pool

        es_split = _split_internal_es_indices(
            y_train=(y_tr + 1 if np.max(y_tr) <= 4 and len(np.unique(y_tr)) > 2 else y_tr),
            is_target_train=is_target_tr,
            seed=self.random_state + int(fold),
        )
        task_candidates = ["CPU"] if self.cpu_only else ["GPU", "CPU"]
        last_err: Optional[Exception] = None
        for task_type in task_candidates:
            try:
                kw = {
                    **clf_kwargs,
                    "task_type": task_type,
                    "verbose": 0,
                    "allow_writing_files": False,
                    "random_seed": self.random_state + int(fold),
                }
                if es_split is not None and self.iterations > 180:
                    fit_idx, es_idx = es_split
                    es_model = CatBoostClassifier(iterations=self.iterations, **kw)
                    es_model.fit(
                        Pool(X_tr[fit_idx], y_tr[fit_idx], weight=sw_tr[fit_idx]),
                        eval_set=Pool(X_tr[es_idx], y_tr[es_idx], weight=sw_tr[es_idx]),
                        early_stopping_rounds=60,
                    )
                    best_it = es_model.get_best_iteration()
                    if best_it is not None and best_it > 0:
                        kw["iterations"] = min(self.iterations, max(50, int(round(best_it * 1.1))))
                    else:
                        kw["iterations"] = self.iterations
                else:
                    kw["iterations"] = self.iterations

                model = CatBoostClassifier(**kw)
                model.fit(Pool(X_tr, y_tr, weight=sw_tr))
                return model
            except Exception as exc:
                last_err = exc
                if task_type == "GPU":
                    logger.warning(f"CatBoost GPU fallback to CPU on fold {fold}: {exc}")
        raise RuntimeError(f"CatBoostClassifier failed on all backends: {last_err}")

    def fit_predict_folds(
        self,
        fold_datasets: Sequence[Any],
        w_hist: float = 0.5,
    ) -> Dict[str, FoldModelResult]:
        from catboost import CatBoostRanker, CatBoostRegressor, Pool

        n_train, _, _, _, _, _ = build_base_trainer_fold_arrays(fold_datasets)
        n_folds = len(fold_datasets)
        n_test = len(fold_datasets[0].test_ids)
        specs = [
            ("catboost_logloss", "binary", (2,)),
            ("catboost_multiclass", "multiclass", (2, 3, 4, 5)),
            ("catboost_reg_gain", "regression", (2, 3, 4, 5)),
            ("catboost_yetirank", "ranker", (2, 3, 4, 5)),
        ]
        buffers = _init_bundle_containers(specs, n_train, n_folds, n_test)

        for f_idx, fd in enumerate(fold_datasets):
            fm_tr = extract_meta_bool(fd.train_meta, "is_frontmatter", "is_frontmatter_collision")
            keep = ~fm_tr if int(np.sum(~fm_tr)) >= 20 else np.ones(len(fm_tr), dtype=bool)
            y_tr = np.asarray(fd.y_train_fold, dtype=np.int64)[keep]
            X_tr, X_va, X_te = prepare_fold_matrices(
                fd.X_train_fold[keep],
                fd.X_val_fold,
                fd.X_test_fold_k,
                y_train=y_tr,
                scale=False,
                max_features=self.max_features,
            )
            v_idx = np.asarray(fd.val_idx, dtype=np.int64)
            is_target_tr = extract_meta_bool(fd.train_meta, "is_target_domain")[keep]
            venues_tr = extract_meta_str(fd.train_meta, "venue")[keep]
            sw_tr = _compute_domain_sample_weights(is_target_tr, w_hist)

            common_kw = {
                "learning_rate": self.learning_rate,
                "depth": self.depth,
                "l2_leaf_reg": self.l2_leaf_reg,
            }

            # 1. Logloss binary (y >= 2)
            bin_model = self._fit_clf_with_fallback(
                {**common_kw, "loss_function": "Logloss"},
                X_tr,
                (y_tr >= 2).astype(np.int64),
                sw_tr,
                is_target_tr,
                fd.fold,
            )
            val_c, test_c, val_raw, test_raw = _run_binary_fold_projection(
                bin_model.predict_proba(X_tr)[:, 1],
                bin_model.predict_proba(X_va)[:, 1],
                bin_model.predict_proba(X_te)[:, 1],
                y_tr,
                sw_tr,
            )
            buffers["catboost_logloss"]["oof_cum"][v_idx] = val_c
            buffers["catboost_logloss"]["test_cum_per_fold"][f_idx] = test_c
            buffers["catboost_logloss"]["oof_raw_score"][v_idx] = val_raw
            buffers["catboost_logloss"]["test_raw_score_per_fold"][f_idx] = test_raw

            # 2. MultiClass (0..4)
            mc_model = self._fit_clf_with_fallback(
                {**common_kw, "loss_function": "MultiClass"},
                X_tr,
                np.clip(y_tr - 1, 0, 4),
                sw_tr,
                is_target_tr,
                fd.fold,
            )
            classes_ = getattr(mc_model, "classes_", None)
            val_p5 = _align_multiclass_proba(mc_model.predict_proba(X_va), classes_)
            test_p5 = _align_multiclass_proba(mc_model.predict_proba(X_te), classes_)
            val_mc_cum = probs5_to_cum4(val_p5)
            test_mc_cum = probs5_to_cum4(test_p5)
            buffers["catboost_multiclass"]["oof_cum"][v_idx] = val_mc_cum
            buffers["catboost_multiclass"]["test_cum_per_fold"][f_idx] = test_mc_cum
            buffers["catboost_multiclass"]["oof_raw_score"][v_idx] = expected_gain_from_cum4(val_mc_cum)
            buffers["catboost_multiclass"]["test_raw_score_per_fold"][f_idx] = expected_gain_from_cum4(test_mc_cum)

            # 2b. Continuous-gain RMSE Regression
            y_gain = (np.clip(y_tr, 1, 5) - 1.0) / 4.0
            cb_reg = CatBoostRegressor(
                iterations=min(self.iterations, 450),
                learning_rate=0.03,
                depth=5,
                l2_leaf_reg=8.0,
                loss_function="RMSE",
                task_type="CPU",
                random_seed=self.random_state + int(fd.fold),
                verbose=0,
                allow_writing_files=False,
            )
            cb_reg.fit(Pool(X_tr, y_gain, weight=sw_tr))
            val_c, test_c, val_raw, test_raw = _run_ranker_fold_projection(
                cb_reg.predict(X_tr),
                cb_reg.predict(X_va),
                cb_reg.predict(X_te),
                y_tr,
                sw_tr,
            )
            buffers["catboost_reg_gain"]["oof_cum"][v_idx] = val_c
            buffers["catboost_reg_gain"]["test_cum_per_fold"][f_idx] = test_c
            buffers["catboost_reg_gain"]["oof_raw_score"][v_idx] = val_raw
            buffers["catboost_reg_gain"]["test_raw_score_per_fold"][f_idx] = test_raw

            # 3. YetiRank with per-sample group_weight on CPU
            sort_ord, sorted_qids, _, sorted_sw, _ = _build_sorted_ltr_groups(
                is_target_tr, venues_tr, sw_tr
            )
            y_ltr = np.clip(y_tr[sort_ord] - 1, 0, 4).astype(np.float64)
            rank_pool = Pool(
                data=X_tr[sort_ord],
                label=y_ltr,
                group_id=sorted_qids,
                group_weight=sorted_sw,
            )
            rank_model = CatBoostRanker(
                iterations=min(self.iterations, 600),
                learning_rate=self.learning_rate,
                depth=min(self.depth, 6),
                l2_leaf_reg=self.l2_leaf_reg,
                loss_function="YetiRank",
                task_type="CPU",
                random_seed=self.random_state + int(fd.fold),
                verbose=0,
                allow_writing_files=False,
            )
            rank_model.fit(rank_pool)
            val_c, test_c, val_raw, test_raw = _run_ranker_fold_projection(
                rank_model.predict(X_tr),
                rank_model.predict(X_va),
                rank_model.predict(X_te),
                y_tr,
                sw_tr,
            )
            buffers["catboost_yetirank"]["oof_cum"][v_idx] = val_c
            buffers["catboost_yetirank"]["test_cum_per_fold"][f_idx] = test_c
            buffers["catboost_yetirank"]["oof_raw_score"][v_idx] = val_raw
            buffers["catboost_yetirank"]["test_raw_score_per_fold"][f_idx] = test_raw

        logger.info(f"Completed 8-fold CatBoost bundle (w_hist={w_hist:.3f})")
        return _finalize_bundle_results(buffers)


class XGBoostBundleTrainer:
    """8-fold XGBoost base models: binary:logistic, multi:softprob, rank:pairwise."""

    def __init__(
        self,
        n_estimators: int = 800,
        learning_rate: float = 0.03,
        max_depth: int = 5,
        min_child_weight: float = 5.0,
        subsample: float = 0.8,
        colsample_bytree: float = 0.65,
        reg_alpha: float = 1.0,
        reg_lambda: float = 5.0,
        max_features: Optional[int] = 60,
        random_state: int = 42,
        cpu_only: bool = False,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.min_child_weight = float(min_child_weight)
        self.subsample = float(subsample)
        self.colsample_bytree = float(colsample_bytree)
        self.reg_alpha = float(reg_alpha)
        self.reg_lambda = float(reg_lambda)
        self.max_features = None if max_features is None else int(max_features)
        self.random_state = int(random_state)
        self.cpu_only = bool(cpu_only)

    def _device(self) -> str:
        if self.cpu_only:
            return "cpu"
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _base_params(self, fold: int, device: str) -> Dict[str, Any]:
        return {
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "min_child_weight": self.min_child_weight,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
            "tree_method": "hist",
            "device": device,
            "n_jobs": -1,
            "random_state": self.random_state + int(fold),
            "verbosity": 0,
        }

    def _fit_clf_with_es(
        self,
        X_tr: np.ndarray,
        y_target: np.ndarray,
        sw_tr: np.ndarray,
        is_target_tr: np.ndarray,
        params: Dict[str, Any],
        fold: int,
    ) -> Any:
        import xgboost as xgb

        es_split = _split_internal_es_indices(
            y_train=(y_target + 1 if np.max(y_target) <= 4 and len(np.unique(y_target)) > 2 else y_target),
            is_target_train=is_target_tr,
            seed=self.random_state + int(fold),
        )
        n_est = self.n_estimators
        if es_split is not None and self.n_estimators > 150:
            fit_idx, es_idx = es_split
            es_model = xgb.XGBClassifier(
                n_estimators=self.n_estimators,
                early_stopping_rounds=50,
                **params,
            )
            es_model.fit(
                X_tr[fit_idx],
                y_target[fit_idx],
                sample_weight=sw_tr[fit_idx],
                eval_set=[(X_tr[es_idx], y_target[es_idx])],
                verbose=False,
            )
            best_it = int(getattr(es_model, "best_iteration", 0) or 0)
            if best_it > 0:
                n_est = min(self.n_estimators, max(40, int(round(best_it * 1.1))))

        model = xgb.XGBClassifier(n_estimators=n_est, **params)
        model.fit(X_tr, y_target, sample_weight=sw_tr, verbose=False)
        model.set_params(device="cpu")
        return model

    def fit_predict_folds(
        self,
        fold_datasets: Sequence[Any],
        w_hist: float = 0.5,
    ) -> Dict[str, FoldModelResult]:
        import xgboost as xgb

        n_train, _, _, _, _, _ = build_base_trainer_fold_arrays(fold_datasets)
        n_folds = len(fold_datasets)
        n_test = len(fold_datasets[0].test_ids)
        specs = [
            ("xgb_binary", "binary", (2,)),
            ("xgb_multiclass", "multiclass", (2, 3, 4, 5)),
            ("xgb_reg_gain", "regression", (2, 3, 4, 5)),
            ("xgb_rank", "ranker", (2, 3, 4, 5)),
        ]
        buffers = _init_bundle_containers(specs, n_train, n_folds, n_test)
        device = self._device()

        for f_idx, fd in enumerate(fold_datasets):
            fm_tr = extract_meta_bool(fd.train_meta, "is_frontmatter", "is_frontmatter_collision")
            keep = ~fm_tr if int(np.sum(~fm_tr)) >= 20 else np.ones(len(fm_tr), dtype=bool)
            y_tr = np.asarray(fd.y_train_fold, dtype=np.int64)[keep]
            X_tr, X_va, X_te = prepare_fold_matrices(
                fd.X_train_fold[keep],
                fd.X_val_fold,
                fd.X_test_fold_k,
                y_train=y_tr,
                scale=False,
                max_features=self.max_features,
            )
            v_idx = np.asarray(fd.val_idx, dtype=np.int64)
            is_target_tr = extract_meta_bool(fd.train_meta, "is_target_domain")[keep]
            venues_tr = extract_meta_str(fd.train_meta, "venue")[keep]
            sw_tr = _compute_domain_sample_weights(is_target_tr, w_hist)
            base_params = self._base_params(fd.fold, device)

            # 1. Binary logistic (y >= 2)
            bin_model = self._fit_clf_with_es(
                X_tr,
                (y_tr >= 2).astype(np.int64),
                sw_tr,
                is_target_tr,
                {**base_params, "objective": "binary:logistic", "eval_metric": "logloss"},
                fd.fold,
            )
            val_c, test_c, val_raw, test_raw = _run_binary_fold_projection(
                bin_model.predict_proba(X_tr)[:, 1],
                bin_model.predict_proba(X_va)[:, 1],
                bin_model.predict_proba(X_te)[:, 1],
                y_tr,
                sw_tr,
            )
            buffers["xgb_binary"]["oof_cum"][v_idx] = val_c
            buffers["xgb_binary"]["test_cum_per_fold"][f_idx] = test_c
            buffers["xgb_binary"]["oof_raw_score"][v_idx] = val_raw
            buffers["xgb_binary"]["test_raw_score_per_fold"][f_idx] = test_raw

            # 2. MultiClass softprob (0..4)
            y_mc = np.clip(y_tr - 1, 0, 4)
            n_present = int(len(np.unique(y_mc)))
            mc_params = {
                **base_params,
                "objective": "multi:softprob",
                "num_class": max(2, n_present) if n_present < 5 else 5,
                "eval_metric": "mlogloss",
            }
            # Remap contiguous labels if a rare fold lacks one rating level
            uniq_classes = np.sort(np.unique(y_mc))
            if len(uniq_classes) == 5:
                mc_model = self._fit_clf_with_es(
                    X_tr, y_mc, sw_tr, is_target_tr, mc_params, fd.fold
                )
                val_p5 = _align_multiclass_proba(mc_model.predict_proba(X_va), uniq_classes)
                test_p5 = _align_multiclass_proba(mc_model.predict_proba(X_te), uniq_classes)
            else:
                remap = {int(c): idx for idx, c in enumerate(uniq_classes)}
                y_mapped = np.array([remap[int(c)] for c in y_mc], dtype=np.int64)
                mc_model = self._fit_clf_with_es(
                    X_tr, y_mapped, sw_tr, is_target_tr, mc_params, fd.fold
                )
                val_p5 = _align_multiclass_proba(mc_model.predict_proba(X_va), uniq_classes)
                test_p5 = _align_multiclass_proba(mc_model.predict_proba(X_te), uniq_classes)

            val_mc_cum = probs5_to_cum4(val_p5)
            test_mc_cum = probs5_to_cum4(test_p5)
            buffers["xgb_multiclass"]["oof_cum"][v_idx] = val_mc_cum
            buffers["xgb_multiclass"]["test_cum_per_fold"][f_idx] = test_mc_cum
            buffers["xgb_multiclass"]["oof_raw_score"][v_idx] = expected_gain_from_cum4(val_mc_cum)
            buffers["xgb_multiclass"]["test_raw_score_per_fold"][f_idx] = expected_gain_from_cum4(test_mc_cum)

            # 2b. Continuous-gain Regression (normalized gain (y - 1) / 4)
            y_gain = (np.clip(y_tr, 1, 5) - 1.0) / 4.0
            xgb_reg = xgb.XGBRegressor(
                n_estimators=min(self.n_estimators, 240),
                learning_rate=0.025,
                max_depth=4,
                min_child_weight=8.0,
                subsample=0.8,
                colsample_bytree=0.5,
                reg_alpha=2.0,
                reg_lambda=8.0,
                tree_method="hist",
                device=device,
                n_jobs=-1,
                random_state=self.random_state + int(fd.fold),
                verbosity=0,
            )
            xgb_reg.fit(X_tr, y_gain, sample_weight=sw_tr, verbose=False)
            xgb_reg.set_params(device="cpu")
            val_c, test_c, val_raw, test_raw = _run_ranker_fold_projection(
                xgb_reg.predict(X_tr),
                xgb_reg.predict(X_va),
                xgb_reg.predict(X_te),
                y_tr,
                sw_tr,
            )
            buffers["xgb_reg_gain"]["oof_cum"][v_idx] = val_c
            buffers["xgb_reg_gain"]["test_cum_per_fold"][f_idx] = test_c
            buffers["xgb_reg_gain"]["oof_raw_score"][v_idx] = val_raw
            buffers["xgb_reg_gain"]["test_raw_score_per_fold"][f_idx] = test_raw

            # 3. rank:pairwise with per-group domain weights
            sort_ord, sorted_qids, _, _, group_weights = _build_sorted_ltr_groups(
                is_target_tr, venues_tr, sw_tr
            )
            rank_model = xgb.XGBRanker(
                n_estimators=min(self.n_estimators, 120),
                objective="rank:pairwise",
                **base_params,
            )
            rank_model.fit(
                X_tr[sort_ord],
                np.clip(y_tr[sort_ord] - 1, 0, 4),
                qid=sorted_qids,
                sample_weight=group_weights,
                verbose=False,
            )
            rank_model.set_params(device="cpu")
            val_c, test_c, val_raw, test_raw = _run_ranker_fold_projection(
                rank_model.predict(X_tr),
                rank_model.predict(X_va),
                rank_model.predict(X_te),
                y_tr,
                sw_tr,
            )
            buffers["xgb_rank"]["oof_cum"][v_idx] = val_c
            buffers["xgb_rank"]["test_cum_per_fold"][f_idx] = test_c
            buffers["xgb_rank"]["oof_raw_score"][v_idx] = val_raw
            buffers["xgb_rank"]["test_raw_score_per_fold"][f_idx] = test_raw

        logger.info(f"Completed 8-fold XGBoost bundle (w_hist={w_hist:.3f}, device={device})")
        return _finalize_bundle_results(buffers)
