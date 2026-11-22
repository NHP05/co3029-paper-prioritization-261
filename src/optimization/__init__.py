"""Evaluation metrics, cross-validation splitters, blending, post-processing, and optimization."""

from typing import Any

from src.optimization.blending import (
    DirichletSimplexBlender,
    compute_prediction_correlation_matrix,
    evaluate_layer2_ensemble,
    evaluate_nested_meta_cv,
)
from src.optimization.cv_splitter import (
    FoldSplit,
    build_layer1_splits,
    build_layer2_author_group_splits,
    build_lt713_internal_splits,
)
from src.optimization.metrics import (
    compute_oracle_ceiling,
    exact_competition_metric,
    simulate_kaggle_298_splits,
)
from src.optimization.postprocess import (
    OptimalPriorityPostProcessor,
    compute_cutoff_tradeoff_curve,
    compute_temperature_sensitivity_curve,
    write_submission_csv,
)

_LAZY_ITERATIVE_SEARCH = {
    "build_oof_error_analysis",
    "check_accept_reject_gate",
    "load_all_saved_model_results",
    "rebuild_final_artifacts_from_saved",
    "run_autonomous_optimization_loop",
    "select_diverse_top_families",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_ITERATIVE_SEARCH:
        from src.optimization import iterative_search

        return getattr(iterative_search, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "DirichletSimplexBlender",
    "FoldSplit",
    "OptimalPriorityPostProcessor",
    "build_layer1_splits",
    "build_layer2_author_group_splits",
    "build_lt713_internal_splits",
    "build_oof_error_analysis",
    "check_accept_reject_gate",
    "compute_cutoff_tradeoff_curve",
    "compute_oracle_ceiling",
    "compute_prediction_correlation_matrix",
    "compute_temperature_sensitivity_curve",
    "evaluate_layer2_ensemble",
    "evaluate_nested_meta_cv",
    "exact_competition_metric",
    "load_all_saved_model_results",
    "rebuild_final_artifacts_from_saved",
    "run_autonomous_optimization_loop",
    "select_diverse_top_families",
    "simulate_kaggle_298_splits",
    "write_submission_csv",
]
