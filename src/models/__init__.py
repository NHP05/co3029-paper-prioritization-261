"""Model result contracts, baseline models, and all 7 Session 2 model families."""

from __future__ import annotations

import importlib
from typing import Any

_SUBMODULES = {
    "base",
    "baseline_linear",
    "sparse_linear",
    "catboost_models",
    "lgbm_models",
    "xgb_models",
    "neural_kernel_models",
    "bagging_models",
    "graph_lp_model",
}

_SYMBOL_TO_MODULE = {
    # Contract & helpers
    "ModelResult": "src.models.base",
    "load_session2_settings": "src.models.base",
    "ordinal_gt_to_probs": "src.models.base",
    "probs_to_p_worth_and_mu": "src.models.base",
    "inner_train_val_split": "src.models.base",
    "evaluate_model_predictions": "src.models.base",
    "save_model_result": "src.models.base",
    "load_model_result": "src.models.base",
    "save_all_oof_test_eval_helper": "src.models.base",
    # Session 1 baseline
    "SparseOrdinalLinearBaseline": "src.models.baseline_linear",
    "evaluate_oof_feature_set": "src.models.baseline_linear",
    # Family 1: Sparse Linear
    "build_session2_sparse_matrices": "src.models.sparse_linear",
    "train_sparse_ordinal_logreg": "src.models.sparse_linear",
    "train_sparse_calibrated_svc": "src.models.sparse_linear",
    "train_sparse_ridge_nbsvm": "src.models.sparse_linear",
    "run_sparse_linear_models": "src.models.sparse_linear",
    # Family 2: CatBoost
    "train_catboost_multiclass": "src.models.catboost_models",
    "train_catboost_ordinal": "src.models.catboost_models",
    "run_catboost_models": "src.models.catboost_models",
    # Family 3: LightGBM
    "train_lgbm_ordinal": "src.models.lgbm_models",
    "train_lgbm_hurdle": "src.models.lgbm_models",
    "run_lgbm_models": "src.models.lgbm_models",
    # Family 4: XGBoost
    "train_xgb_multiclass": "src.models.xgb_models",
    "train_xgb_ordinal": "src.models.xgb_models",
    "run_xgb_models": "src.models.xgb_models",
    # Family 5: Neural & Kernel
    "CoralMLP": "src.models.neural_kernel_models",
    "run_rbf_svm_ordinal": "src.models.neural_kernel_models",
    "run_coral_mlp": "src.models.neural_kernel_models",
    "train_neural_kernel_models": "src.models.neural_kernel_models",
    "run_neural_kernel_models": "src.models.neural_kernel_models",
    # Family 6: Bagging
    "run_extratrees_ordinal": "src.models.bagging_models",
    "run_rf_multiclass": "src.models.bagging_models",
    "train_bagging_models": "src.models.bagging_models",
    "run_bagging_models": "src.models.bagging_models",
    # Family 7: Graph LP
    "build_multirel_transition_matrix": "src.models.graph_lp_model",
    "run_multirel_graph_lp": "src.models.graph_lp_model",
    "train_graph_lp_model": "src.models.graph_lp_model",
    "run_graph_lp_model": "src.models.graph_lp_model",
}

__all__ = sorted(_SUBMODULES | set(_SYMBOL_TO_MODULE))


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        return importlib.import_module(f"src.models.{name}")
    mod_path = _SYMBOL_TO_MODULE.get(name)
    if mod_path is not None:
        mod = importlib.import_module(mod_path)
        if name == "run_neural_kernel_models":
            return getattr(mod, "train_neural_kernel_models")
        if name == "run_bagging_models":
            return getattr(mod, "train_bagging_models")
        if name == "run_graph_lp_model":
            return getattr(mod, "train_graph_lp_model")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
