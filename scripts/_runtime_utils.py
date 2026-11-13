"""Shared configuration, data loading, and OOF evaluation helpers for Method-4 scripts."""

from __future__ import annotations

import inspect
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.data.preprocessor import Preprocessor
from src.data.scholarly_enrichment import ScholarlyEnrichment
from src.features.feature_pipeline import FeaturePipeline, FoldDataset
from src.inference.submission_generator import SubmissionGenerator
from src.metrics.competition_metric import CompetitionMetric
from src.utils.config_loader import ConfigLoader
from src.validation.mc298_evaluator import MC298Evaluator
from src.validation.target_domain_splitter import TargetDomainSplitter


def load_config(config_path: Optional[str]) -> Dict[str, Any]:
    """Loads YAML config from `config_path` or falls back to default config."""
    if config_path:
        return ConfigLoader.load(config_path)
    return ConfigLoader.get_default_config()


def resolve_runtime_settings(
    cfg: Dict[str, Any],
    *,
    cache_dir: Optional[str] = None,
    checkpoint_dir: Optional[str] = None,
    reports_dir: Optional[str] = None,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolves runtime paths and parameters from configs/default.yaml and CLI overrides."""
    paths_cfg = cfg.get("paths", {})
    data_cfg = cfg.get("data", {})
    val_cfg = cfg.get("validation", {})
    enrich_cfg = cfg.get("enrichment", {})
    inf_cfg = cfg.get("inference", {})
    opt_cfg = cfg.get("optimization", {})
    mbr_cfg = opt_cfg.get("mbr", {}) if isinstance(opt_cfg.get("mbr"), dict) else {}
    sub_cfg = opt_cfg.get("submission", {}) if isinstance(opt_cfg.get("submission"), dict) else {}
    feat_cfg = cfg.get("features", {})

    raw_dir = data_cfg.get("raw_dir") or (
        str(Path(paths_cfg["raw_train"]).parent) if "raw_train" in paths_cfg else "data/raw"
    )
    raw_train = paths_cfg.get("raw_train") or str(Path(raw_dir) / "train.csv")
    raw_test = paths_cfg.get("raw_test") or str(Path(raw_dir) / "Test.csv")
    processed_dir = data_cfg.get("processed_dir") or (
        str(Path(paths_cfg["clean_train"]).parent) if "clean_train" in paths_cfg else "data/processed"
    )
    resolved_cache_dir = (
        cache_dir
        or paths_cfg.get("artifacts_dir")
        or paths_cfg.get("cache_dir")
        or "artifacts"
    )
    folds_path = paths_cfg.get("folds_path") or data_cfg.get("folds_path") or os.path.join(
        resolved_cache_dir, "folds_8.parquet"
    )
    scholarly_cache = (
        paths_cfg.get("scholarly_cache")
        or enrich_cfg.get("cache_path")
        or "data/processed/scholarly_metadata_cache.parquet"
    )
    resolved_ckpt = (
        checkpoint_dir
        or paths_cfg.get("model_checkpoint_dir")
        or paths_cfg.get("models_dir")
        or os.path.join(resolved_cache_dir, "models")
    )
    sample_submission = (
        inf_cfg.get("sample_submission_path")
        or paths_cfg.get("sample_submission")
        or "data/raw/Submission.csv"
    )
    final_submission = (
        output_path
        or inf_cfg.get("output_path")
        or paths_cfg.get("final_submission")
        or paths_cfg.get("submission_path")
        or "submissions/submission.csv"
    )
    resolved_reports = reports_dir or paths_cfg.get("reports_dir") or "reports"
    seed = int(
        val_cfg.get(
            "seed",
            val_cfg.get("random_state", data_cfg.get("random_state", cfg.get("seed", 42))),
        )
    )

    return {
        "raw_dir": raw_dir,
        "raw_train": raw_train,
        "raw_test": raw_test,
        "processed_dir": processed_dir,
        "cache_dir": resolved_cache_dir,
        "folds_path": folds_path,
        "scholarly_cache": scholarly_cache,
        "sim_threshold": float(enrich_cfg.get("title_sim_threshold", enrich_cfg.get("sim_threshold", 0.88))),
        "citation_cutoff_year": int(enrich_cfg.get("citation_cutoff_year", 2025)),
        "n_folds": int(val_cfg.get("n_folds", data_cfg.get("n_splits", 8))),
        "group_title_sim_threshold": float(
            val_cfg.get("group_title_sim_threshold", data_cfg.get("title_sim_threshold", 0.85))
        ),
        "seed": seed,
        "checkpoint_dir": resolved_ckpt,
        "sample_submission": sample_submission,
        "final_submission": final_submission,
        "reports_dir": resolved_reports,
        "min_priority": float(inf_cfg.get("min_priority", sub_cfg.get("active_priority_min", 0.50))),
        "max_priority": float(inf_cfg.get("max_priority", sub_cfg.get("active_priority_max", 0.99))),
        "min_separation": float(inf_cfg.get("min_separation", sub_cfg.get("min_tie_break_delta", 1e-4))),
        "model_keys": feat_cfg.get("model_keys", None),
        "include_reranker": bool(feat_cfg.get("include_reranker", True)),
        "svd_dim": int(feat_cfg.get("svd_dim", 64)),
        "n_vmf_clusters": int(feat_cfg.get("n_vmf_clusters", 24)),
        "mbr_enabled": bool(mbr_cfg.get("enabled", opt_cfg.get("use_mbr", True))),
        "mbr_scenarios": int(mbr_cfg.get("n_scenarios", opt_cfg.get("mbr_scenarios", 500))),
        "mbr_sample_size": int(mbr_cfg.get("sample_size", 298)),
        "mbr_seed": int(mbr_cfg.get("seed", seed)),
    }


def load_clean_data(settings: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Invokes Preprocessor cleanly across classmethod and instance-method signatures."""
    init_params = inspect.signature(Preprocessor).parameters
    prep_kwargs: Dict[str, Any] = {}
    if "raw_dir" in init_params:
        prep_kwargs["raw_dir"] = settings["raw_dir"]
    if "processed_dir" in init_params:
        prep_kwargs["processed_dir"] = settings["processed_dir"]
    target = Preprocessor(**prep_kwargs) if prep_kwargs else Preprocessor

    ep_params = inspect.signature(target.ensure_processed_data).parameters
    ep_kwargs: Dict[str, Any] = {}
    if "raw_train_path" in ep_params:
        ep_kwargs["raw_train_path"] = settings["raw_train"]
    elif "raw_train" in ep_params:
        ep_kwargs["raw_train"] = settings["raw_train"]
    if "raw_test_path" in ep_params:
        ep_kwargs["raw_test_path"] = settings["raw_test"]
    elif "raw_test" in ep_params:
        ep_kwargs["raw_test"] = settings["raw_test"]
    if "raw_dir" in ep_params:
        ep_kwargs["raw_dir"] = settings["raw_dir"]
    if "processed_dir" in ep_params:
        ep_kwargs["processed_dir"] = settings["processed_dir"]
    return target.ensure_processed_data(**ep_kwargs)


def load_clean_enriched_folds(
    settings: Dict[str, Any],
    *,
    allow_network: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Loads cleaned train/test frames, offline enrichment cache, and 8-fold TargetDomain splits."""
    train_df, test_df = load_clean_data(settings)
    enricher = ScholarlyEnrichment(
        parquet_path=settings["scholarly_cache"],
        sim_threshold=settings["sim_threshold"],
        citation_cutoff_year=settings["citation_cutoff_year"],
    )
    train_df = enricher.enrich(train_df, allow_network=allow_network)
    test_df = enricher.enrich(test_df, allow_network=allow_network)

    splitter = TargetDomainSplitter(
        n_splits=settings["n_folds"],
        random_state=settings["seed"],
        title_sim_threshold=settings["group_title_sim_threshold"],
    )
    folds_df = splitter.load_or_create_folds(train_df, save_path=settings["folds_path"])
    return train_df, test_df, folds_df


def build_fold_datasets(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    settings: Dict[str, Any],
    *,
    cpu_replay: bool = False,
    force_recompute_features: bool = False,
) -> List[FoldDataset]:
    """Constructs or replays cached 8-fold leak-free FoldDataset objects."""
    pipeline = FeaturePipeline(
        cache_dir=settings["cache_dir"],
        model_keys=settings["model_keys"],
        include_reranker=settings["include_reranker"],
        svd_dim=settings["svd_dim"],
        n_vmf_clusters=settings["n_vmf_clusters"],
        seed=settings["seed"],
    )
    return pipeline.build_all_folds(
        train_df=train_df,
        test_df=test_df,
        folds_df=folds_df,
        cpu_replay=cpu_replay,
        use_feature_cache=True,
        force_recompute_features=force_recompute_features,
        enrichment_cache_path=settings["scholarly_cache"],
    )


def mask_to_priorities(
    ids: np.ndarray,
    active_mask: np.ndarray,
    g_hat: np.ndarray,
    raw_meta_g: Optional[np.ndarray] = None,
    is_frontmatter: Optional[np.ndarray] = None,
    min_priority: float = 0.50,
    max_priority: float = 0.99,
) -> np.ndarray:
    """Converts discrete selection mask & scores into tie-free SubmissionGenerator priorities."""
    n = len(ids)
    raw_tie = g_hat if raw_meta_g is None else raw_meta_g
    fm = np.zeros(n, dtype=bool) if is_frontmatter is None else np.asarray(is_frontmatter, dtype=bool)
    gen = SubmissionGenerator(min_priority=min_priority, max_priority=max_priority)
    return gen._map_priorities(
        ids=np.asarray(ids, dtype=np.int64),
        active_mask=np.asarray(active_mask, dtype=bool),
        g_hat=np.asarray(g_hat, dtype=np.float64),
        raw_meta_g=np.asarray(raw_tie, dtype=np.float64),
        is_frontmatter=fm,
    )


def evaluate_target_oof(
    ids: np.ndarray,
    priorities: np.ndarray,
    labels: np.ndarray,
    is_target_domain: np.ndarray,
    *,
    n_mc_runs: int = 1000,
    sample_size: int = 298,
    seed: int = 42,
) -> Dict[str, Any]:
    """Computes scale-aligned Target WCRC, unaligned WCRC, and MC-298 statistics cleanly."""
    t_mask = np.asarray(is_target_domain, dtype=bool)
    t_ids = np.asarray(ids, dtype=np.int64)[t_mask]
    t_prios = np.asarray(priorities, dtype=np.float64)[t_mask]
    t_labels = np.asarray(labels, dtype=np.int64)[t_mask]

    aligned = CompetitionMetric.compute_metrics(
        t_prios, t_labels, ids=t_ids, scale_aligned_298=True
    )
    unaligned = CompetitionMetric.compute_metrics(
        t_prios, t_labels, ids=t_ids, scale_aligned_298=False
    )

    eff_sample = min(int(sample_size), max(1, len(t_ids) - 1))
    df_target = pd.DataFrame({
        "id": t_ids,
        "Label": t_labels,
        "is_target_domain": True,
    })
    mc_eval = MC298Evaluator(n_splits=int(n_mc_runs), sample_size=eff_sample, random_state=int(seed))
    mc_res = mc_eval.evaluate(df_target, t_prios, ids=t_ids)

    return {
        "target_score": float(aligned["Score"]),
        "target_q": float(aligned["Q"]),
        "target_r": float(aligned["R"]),
        "target_score_unaligned": float(unaligned["Score"]),
        "active_count": int(aligned["recommended_count"]),
        "mc298_mean": float(mc_res["mean"]),
        "mc298_median": float(mc_res["median"]),
        "mc298_std": float(mc_res["std"]),
        "mc298_p10": float(mc_res["p10"]),
        "mc298_p25": float(mc_res["p25"]),
        "mc298_p90": float(mc_res["p90"]),
        "prob_ge_070": float(mc_res["prob_ge_070"]),
        "mc298_min": float(mc_res["min"]),
        "mc298_max": float(mc_res["max"]),
        "mc298_mean_q": float(mc_res["mean_q"]),
        "mc298_mean_r": float(mc_res["mean_r"]),
        "n_mc_runs": int(n_mc_runs),
    }


def slice_fold_datasets(
    fold_datasets: Sequence[FoldDataset],
    col_indices: Sequence[int],
) -> List[FoldDataset]:
    """Creates zero-leakage column-subset FoldDataset views without recomputing features."""
    idx_arr = np.asarray(col_indices, dtype=np.int64)
    old_to_new = {int(old_i): new_i for new_i, old_i in enumerate(idx_arr.tolist())}
    sliced: List[FoldDataset] = []

    for fd in fold_datasets:
        sub_names = [fd.feature_names[int(i)] for i in idx_arr.tolist()]
        sub_groups: Dict[str, List[int]] = {}
        for grp_name, grp_cols in fd.feature_groups.items():
            mapped = [old_to_new[int(c)] for c in grp_cols if int(c) in old_to_new]
            if mapped:
                sub_groups[grp_name] = mapped
        sliced.append(
            FoldDataset(
                fold=fd.fold,
                feature_names=sub_names,
                feature_groups=sub_groups,
                X_train_fold=fd.X_train_fold[:, idx_arr],
                X_val_fold=fd.X_val_fold[:, idx_arr],
                X_test_fold_k=fd.X_test_fold_k[:, idx_arr],
                y_train_fold=fd.y_train_fold,
                y_val_fold=fd.y_val_fold,
                train_idx=fd.train_idx,
                val_idx=fd.val_idx,
                train_ids=fd.train_ids,
                val_ids=fd.val_ids,
                test_ids=fd.test_ids,
                train_meta=fd.train_meta,
                val_meta=fd.val_meta,
                test_meta=fd.test_meta,
            )
        )
    return sliced
