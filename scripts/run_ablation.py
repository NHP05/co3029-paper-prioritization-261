"""Systematic ablation study across feature families, model families, calibration, and solvers."""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts._runtime_utils import (
    build_fold_datasets,
    evaluate_target_oof,
    load_clean_enriched_folds,
    load_config,
    mask_to_priorities,
    resolve_runtime_settings,
    slice_fold_datasets,
)
from src.features.feature_pipeline import FoldDataset
from src.models.common import expected_gain_from_cum4
from src.models.gbdt_trainers import LightGBMBundleTrainer
from src.models.linear_probe_trainer import LinearProbeStackerTrainer
from src.models.method4_unified_trainer import Method4UnifiedTrainer
from src.models.venn_abers_calibrator import CrossVennAbersOrdinalCalibrator
from src.optimization.dinkelbach_wcrc_solver import DinkelbachWCRCSolver, MC298MBRSolver
from src.utils.hardware_runtime import HardwareRuntime
from src.utils.logger import get_logger

logger = get_logger("Scripts.Ablation")


def _score_prob_predictions(
    *,
    category: str,
    step: str,
    n_features: int,
    ids: np.ndarray,
    y_all: np.ndarray,
    is_target: np.ndarray,
    is_fm: np.ndarray,
    r_hat: np.ndarray,
    g_hat: np.ndarray,
    settings: Dict[str, Any],
    n_mc_runs: int,
    active_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Solves selection (if not given) on Target-1781 OOF and returns standardized ablation row."""
    t_mask = np.asarray(is_target, dtype=bool)
    if active_mask is None:
        dink = DinkelbachWCRCSolver()
        t_active, _ = dink.solve(
            r_hat=r_hat[t_mask],
            g_hat=g_hat[t_mask],
            is_frontmatter=is_fm[t_mask],
            ids=ids[t_mask],
        )
        full_mask = np.zeros(len(ids), dtype=bool)
        full_mask[t_mask] = t_active
    else:
        full_mask = np.asarray(active_mask, dtype=bool)

    prios = mask_to_priorities(
        ids=ids,
        active_mask=full_mask,
        g_hat=g_hat,
        is_frontmatter=is_fm,
        min_priority=settings["min_priority"],
        max_priority=settings["max_priority"],
    )
    metrics = evaluate_target_oof(
        ids=ids,
        priorities=prios,
        labels=y_all,
        is_target_domain=is_target,
        n_mc_runs=n_mc_runs,
        sample_size=settings["mbr_sample_size"],
        seed=settings["seed"],
    )
    return {
        "category": category,
        "step": step,
        "n_features": int(n_features),
        "target_score": metrics["target_score"],
        "target_q": metrics["target_q"],
        "target_r": metrics["target_r"],
        "target_score_unaligned": metrics["target_score_unaligned"],
        "mc298_mean": metrics["mc298_mean"],
        "mc298_p10": metrics["mc298_p10"],
        "mc298_p90": metrics["mc298_p90"],
        "prob_ge_070": metrics["prob_ge_070"],
        "active_count": metrics["active_count"],
    }


def _fit_fast_probe(
    fold_datasets: Sequence[FoldDataset],
    *,
    w_hist: float,
    cpu_replay: bool,
    seed: int,
) -> Dict[str, Any]:
    """Fits standardized 8-fold GBDT/Linear probe for controlled feature-group ablations."""
    lgb_trainer = LightGBMBundleTrainer(
        n_estimators=250,
        learning_rate=0.05,
        include_xendcg=False,
        random_state=seed,
        cpu_only=cpu_replay,
    )
    res_map = lgb_trainer.fit_predict_folds(fold_datasets, w_hist=w_hist)
    for pref in ("lgbm_multiclass", "lgbm_binary", "lgbm_lambdarank"):
        if pref in res_map and res_map[pref].available:
            return {"result": res_map[pref]}

    lin_trainer = LinearProbeStackerTrainer(random_state=seed)
    lin_map = lin_trainer.fit_predict_folds(fold_datasets, w_hist=w_hist)
    return {"result": lin_map["linear_logistic_multiclass"]}


def _run_feature_family_ablation(
    fold_datasets: Sequence[FoldDataset],
    bundle: Dict[str, Any],
    settings: Dict[str, Any],
    *,
    cpu_replay: bool,
    n_mc_runs: int,
) -> List[Dict[str, Any]]:
    """Evaluates full features vs leave-one-group-out across all FoldDataset feature groups."""
    ids = np.asarray(bundle["train_ids"], dtype=np.int64)
    y_all = np.asarray(bundle["y_all"], dtype=np.int64)
    is_target = np.asarray(bundle["is_target_domain"], dtype=bool)
    is_fm = np.asarray(bundle["is_frontmatter_train"], dtype=bool)
    w_hist = float(bundle["w_hist"])

    n_total_cols = len(fold_datasets[0].feature_names)
    all_cols = list(range(n_total_cols))
    feature_groups = fold_datasets[0].feature_groups
    rows: List[Dict[str, Any]] = []

    subsets: List[tuple[str, List[int]]] = [("all_features_probe", all_cols)]
    for grp_name in sorted(feature_groups.keys()):
        drop_set = set(feature_groups[grp_name])
        kept = [i for i in all_cols if i not in drop_set]
        if kept and len(kept) < n_total_cols:
            subsets.append((f"drop_{grp_name}", kept))

    for step_name, kept_cols in subsets:
        sub_folds = slice_fold_datasets(fold_datasets, kept_cols) if len(kept_cols) < n_total_cols else fold_datasets
        probe = _fit_fast_probe(sub_folds, w_hist=w_hist, cpu_replay=cpu_replay, seed=settings["seed"])
        res = probe["result"]
        r_hat = np.asarray(res.oof_cum[:, 0], dtype=np.float64)
        g_hat = expected_gain_from_cum4(res.oof_cum)
        rows.append(
            _score_prob_predictions(
                category="feature_family",
                step=step_name,
                n_features=len(kept_cols),
                ids=ids,
                y_all=y_all,
                is_target=is_target,
                is_fm=is_fm,
                r_hat=r_hat,
                g_hat=g_hat,
                settings=settings,
                n_mc_runs=n_mc_runs,
            )
        )
    return rows


def _run_model_family_ablation(
    bundle: Dict[str, Any],
    n_features: int,
    settings: Dict[str, Any],
    *,
    n_mc_runs: int,
) -> List[Dict[str, Any]]:
    """Evaluates individual 8-fold base models vs ConvexNonNegativeMetaStacker."""
    ids = np.asarray(bundle["train_ids"], dtype=np.int64)
    y_all = np.asarray(bundle["y_all"], dtype=np.int64)
    is_target = np.asarray(bundle["is_target_domain"], dtype=bool)
    is_fm = np.asarray(bundle["is_frontmatter_train"], dtype=bool)

    rows: List[Dict[str, Any]] = []
    for name, res in bundle.get("base_results", {}).items():
        if not getattr(res, "available", False):
            continue
        rows.append(
            _score_prob_predictions(
                category="model_family",
                step=f"base_{name}",
                n_features=n_features,
                ids=ids,
                y_all=y_all,
                is_target=is_target,
                is_fm=is_fm,
                r_hat=np.asarray(res.oof_cum[:, 0], dtype=np.float64),
                g_hat=expected_gain_from_cum4(res.oof_cum),
                settings=settings,
                n_mc_runs=n_mc_runs,
            )
        )

    raw_cum = np.asarray(bundle["raw_meta_oof_cum"], dtype=np.float64)
    rows.append(
        _score_prob_predictions(
            category="model_family",
            step="meta_stacker_uncalibrated",
            n_features=n_features,
            ids=ids,
            y_all=y_all,
            is_target=is_target,
            is_fm=is_fm,
            r_hat=raw_cum[:, 0],
            g_hat=np.asarray(bundle["raw_meta_oof_g"], dtype=np.float64),
            settings=settings,
            n_mc_runs=n_mc_runs,
        )
    )
    return rows


def _run_calibration_and_opt_ablation(
    bundle: Dict[str, Any],
    n_features: int,
    settings: Dict[str, Any],
    *,
    n_mc_runs: int,
) -> List[Dict[str, Any]]:
    """Evaluates calibration steps (raw, isotonic, Venn-Abers) and optimization solvers."""
    ids = np.asarray(bundle["train_ids"], dtype=np.int64)
    y_all = np.asarray(bundle["y_all"], dtype=np.int64)
    folds_all = np.asarray(bundle["folds_all"], dtype=np.int64)
    is_target = np.asarray(bundle["is_target_domain"], dtype=bool)
    is_fm = np.asarray(bundle["is_frontmatter_train"], dtype=bool)
    venues = np.asarray(bundle["train_venues"], dtype=object)

    raw_cum = np.asarray(bundle["raw_meta_oof_cum"], dtype=np.float64)
    raw_g = np.asarray(bundle["raw_meta_oof_g"], dtype=np.float64)
    rows: List[Dict[str, Any]] = []

    # Calibration variants
    rows.append(
        _score_prob_predictions(
            category="calibration",
            step="cal_raw_uncalibrated",
            n_features=n_features,
            ids=ids,
            y_all=y_all,
            is_target=is_target,
            is_fm=is_fm,
            r_hat=raw_cum[:, 0],
            g_hat=raw_g,
            settings=settings,
            n_mc_runs=n_mc_runs,
        )
    )

    iso_cal = CrossVennAbersOrdinalCalibrator(method="isotonic").fit_transform_oof(
        raw_cum_oof=raw_cum,
        y=y_all,
        folds=folds_all,
        is_target_domain=is_target,
        is_frontmatter=is_fm,
    )
    rows.append(
        _score_prob_predictions(
            category="calibration",
            step="cal_isotonic_oof",
            n_features=n_features,
            ids=ids,
            y_all=y_all,
            is_target=is_target,
            is_fm=is_fm,
            r_hat=iso_cal["r_hat"],
            g_hat=iso_cal["g_hat"],
            settings=settings,
            n_mc_runs=n_mc_runs,
        )
    )

    oof_cal = bundle["oof_calibrated"]
    r_va = np.asarray(oof_cal["r_hat"], dtype=np.float64)
    g_va = np.asarray(oof_cal["g_hat"], dtype=np.float64)
    p5_va = np.asarray(oof_cal["probs_5class"], dtype=np.float64)
    rows.append(
        _score_prob_predictions(
            category="calibration",
            step="cal_venn_abers_oof",
            n_features=n_features,
            ids=ids,
            y_all=y_all,
            is_target=is_target,
            is_fm=is_fm,
            r_hat=r_va,
            g_hat=g_va,
            settings=settings,
            n_mc_runs=n_mc_runs,
        )
    )

    # Optimization variants on Venn-Abers Target-1781 OOF posteriors
    t_idx = np.flatnonzero(is_target & (~is_fm))
    topk_half = np.zeros(len(ids), dtype=bool)
    if len(t_idx) > 0:
        half_k = max(1, len(t_idx) // 2)
        order_t = t_idx[np.argsort(-g_va[t_idx], kind="mergesort")]
        topk_half[order_t[:half_k]] = True

    rows.append(
        _score_prob_predictions(
            category="optimization",
            step="opt_naive_topk_50pct",
            n_features=n_features,
            ids=ids,
            y_all=y_all,
            is_target=is_target,
            is_fm=is_fm,
            r_hat=r_va,
            g_hat=g_va,
            settings=settings,
            n_mc_runs=n_mc_runs,
            active_mask=topk_half,
        )
    )

    thr_mask = (r_va >= 0.50) & (~is_fm) & is_target
    rows.append(
        _score_prob_predictions(
            category="optimization",
            step="opt_threshold_rhat_0.50",
            n_features=n_features,
            ids=ids,
            y_all=y_all,
            is_target=is_target,
            is_fm=is_fm,
            r_hat=r_va,
            g_hat=g_va,
            settings=settings,
            n_mc_runs=n_mc_runs,
            active_mask=thr_mask,
        )
    )

    t_all = np.flatnonzero(is_target & (folds_all >= 0))
    dink_mask = np.zeros(len(ids), dtype=bool)
    mbr_mask = np.zeros(len(ids), dtype=bool)
    if len(t_all) > 0:
        t_dink, _ = DinkelbachWCRCSolver().solve(
            r_hat=r_va[t_all],
            g_hat=g_va[t_all],
            is_frontmatter=is_fm[t_all],
            ids=ids[t_all],
        )
        dink_mask[t_all] = t_dink

        mbr = MC298MBRSolver(
            n_scenarios=settings["mbr_scenarios"],
            sample_size=min(settings["mbr_sample_size"], len(t_all)),
            seed=settings["mbr_seed"],
        )
        t_mbr, _ = mbr.solve(
            probs_5class=p5_va[t_all],
            g_hat=g_va[t_all],
            venues=venues[t_all],
            is_frontmatter=is_fm[t_all],
            ids=ids[t_all],
            init_active_mask=t_dink,
            r_hat=r_va[t_all],
        )
        mbr_mask[t_all] = t_mbr

    rows.append(
        _score_prob_predictions(
            category="optimization",
            step="opt_dinkelbach_wcrc",
            n_features=n_features,
            ids=ids,
            y_all=y_all,
            is_target=is_target,
            is_fm=is_fm,
            r_hat=r_va,
            g_hat=g_va,
            settings=settings,
            n_mc_runs=n_mc_runs,
            active_mask=dink_mask,
        )
    )
    rows.append(
        _score_prob_predictions(
            category="optimization",
            step="opt_mc298_mbr",
            n_features=n_features,
            ids=ids,
            y_all=y_all,
            is_target=is_target,
            is_fm=is_fm,
            r_hat=r_va,
            g_hat=g_va,
            settings=settings,
            n_mc_runs=n_mc_runs,
            active_mask=mbr_mask,
        )
    )
    return rows


def run_ablation(args: argparse.Namespace) -> pd.DataFrame:
    """Computes full ablation table across features, models, calibration, and solvers."""
    cfg = load_config(args.config)
    settings = resolve_runtime_settings(
        cfg,
        cache_dir=args.cache_dir,
        checkpoint_dir=args.checkpoint_dir,
        reports_dir=args.reports_dir,
    )
    HardwareRuntime.setup(cpu_only=args.cpu_replay, seed=settings["seed"])

    train_df, test_df, folds_df = load_clean_enriched_folds(settings, allow_network=False)
    fold_datasets = build_fold_datasets(
        train_df, test_df, folds_df, settings, cpu_replay=args.cpu_replay
    )
    n_features = len(fold_datasets[0].feature_names)

    trainer = Method4UnifiedTrainer(
        config=cfg,
        cpu_replay=args.cpu_replay,
        checkpoint_dir=settings["checkpoint_dir"],
        random_state=settings["seed"],
    )
    bundle = trainer.fit_cv(fold_datasets, save_artifacts=not args.no_save)

    rows: List[Dict[str, Any]] = []
    if not args.skip_feature_ablation:
        rows.extend(
            _run_feature_family_ablation(
                fold_datasets,
                bundle,
                settings,
                cpu_replay=args.cpu_replay,
                n_mc_runs=args.n_mc_runs,
            )
        )
    rows.extend(
        _run_model_family_ablation(
            bundle,
            n_features=n_features,
            settings=settings,
            n_mc_runs=args.n_mc_runs,
        )
    )
    rows.extend(
        _run_calibration_and_opt_ablation(
            bundle,
            n_features=n_features,
            settings=settings,
            n_mc_runs=args.n_mc_runs,
        )
    )

    abl_df = pd.DataFrame(rows)
    tables_dir = os.path.join(settings["reports_dir"], "tables")
    os.makedirs(tables_dir, exist_ok=True)
    out_path = os.path.join(tables_dir, "ablation_table.csv")
    abl_df.to_csv(out_path, index=False)
    logger.info(f"Saved {len(abl_df)} ablation rows -> {out_path}")
    return abl_df


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Method-4 Systematic Ablation Runner")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config path")
    parser.add_argument("--cpu-replay", action="store_true", help="Run on CPU using cached features/models")
    parser.add_argument("--cache-dir", type=str, default=None, help="Artifacts cache directory")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Model artifact directory")
    parser.add_argument("--reports-dir", type=str, default=None, help="Reports output directory")
    parser.add_argument("--n-mc-runs", type=int, default=1000, help="MC-298 draws per ablation step")
    parser.add_argument("--skip-feature-ablation", action="store_true", help="Skip leave-one-group-out probes")
    parser.add_argument("--no-save", action="store_true", help="Do not overwrite checkpoint bundle artifacts")
    return parser.parse_args(argv)


if __name__ == "__main__":
    run_ablation(parse_args())
