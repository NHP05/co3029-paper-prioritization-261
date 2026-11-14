"""Zero-leakage 8-fold CV training, nested OOF evaluation, and 1000-run MC-298 reporting."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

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
)
from src.metrics.competition_metric import CompetitionMetric
from src.models.common import expected_gain_from_cum4
from src.models.method4_unified_trainer import Method4UnifiedTrainer
from src.optimization.dinkelbach_wcrc_solver import DinkelbachWCRCSolver, MC298MBRSolver
from src.utils.hardware_runtime import HardwareRuntime
from src.utils.logger import get_logger

logger = get_logger("Scripts.TrainCV")


def _compute_oof_decisions(
    bundle: Dict[str, Any],
    settings: Dict[str, Any],
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Solves Target-1781 Dinkelbach + MC298-MBR on calibrated OOF posteriors cleanly."""
    ids = np.asarray(bundle["train_ids"], dtype=np.int64)
    y_all = np.asarray(bundle["y_all"], dtype=np.int64)
    folds_all = np.asarray(bundle["folds_all"], dtype=np.int64)
    is_target = np.asarray(bundle["is_target_domain"], dtype=bool)
    is_fm = np.asarray(bundle["is_frontmatter_train"], dtype=bool)
    venues = np.asarray(bundle["train_venues"], dtype=object)

    oof_cal = bundle["oof_calibrated"]
    r_hat = np.asarray(oof_cal["r_hat"], dtype=np.float64)
    g_hat = np.asarray(oof_cal["g_hat"], dtype=np.float64)
    probs_5 = np.asarray(oof_cal["probs_5class"], dtype=np.float64)
    raw_g = np.asarray(bundle["raw_meta_oof_g"], dtype=np.float64)

    n = len(ids)
    active_dink = np.zeros(n, dtype=bool)
    active_mbr = np.zeros(n, dtype=bool)
    priorities = np.zeros(n, dtype=np.float64)

    dink = DinkelbachWCRCSolver()
    t_idx = np.flatnonzero(is_target & (folds_all >= 0))
    if len(t_idx) > 0:
        t_dink_mask, _ = dink.solve(
            r_hat=r_hat[t_idx],
            g_hat=g_hat[t_idx],
            is_frontmatter=is_fm[t_idx],
            ids=ids[t_idx],
        )
        active_dink[t_idx] = t_dink_mask

        mbr = MC298MBRSolver(
            n_scenarios=settings["mbr_scenarios"],
            sample_size=min(settings["mbr_sample_size"], len(t_idx)),
            seed=settings["mbr_seed"],
        )
        t_mbr_mask, _ = mbr.solve(
            probs_5class=probs_5[t_idx],
            g_hat=g_hat[t_idx],
            venues=venues[t_idx],
            is_frontmatter=is_fm[t_idx],
            ids=ids[t_idx],
            init_active_mask=t_dink_mask,
            r_hat=r_hat[t_idx],
        )
        active_mbr[t_idx] = t_mbr_mask
        priorities[t_idx] = mask_to_priorities(
            ids=ids[t_idx],
            active_mask=t_dink_mask,
            g_hat=g_hat[t_idx],
            raw_meta_g=raw_g[t_idx],
            is_frontmatter=is_fm[t_idx],
            min_priority=settings["min_priority"],
            max_priority=settings["max_priority"],
        )

    h_idx = np.flatnonzero(~is_target & (folds_all >= 0))
    if len(h_idx) > 0:
        h_dink_mask, _ = dink.solve(
            r_hat=r_hat[h_idx],
            g_hat=g_hat[h_idx],
            is_frontmatter=is_fm[h_idx],
            ids=ids[h_idx],
        )
        active_dink[h_idx] = h_dink_mask
        active_mbr[h_idx] = h_dink_mask
        priorities[h_idx] = mask_to_priorities(
            ids=ids[h_idx],
            active_mask=h_dink_mask,
            g_hat=g_hat[h_idx],
            raw_meta_g=raw_g[h_idx],
            is_frontmatter=is_fm[h_idx],
            min_priority=settings["min_priority"],
            max_priority=settings["max_priority"],
        )

    oof_df = pd.DataFrame({
        "id": ids,
        "fold": folds_all,
        "is_target_domain": is_target,
        "is_frontmatter": is_fm,
        "Label": y_all,
        "r_hat": r_hat,
        "g_hat": g_hat,
        "raw_meta_g": raw_g,
        "active_dinkelbach": active_dink,
        "active_mbr": active_mbr,
        "priority": priorities,
    }).sort_values("id").reset_index(drop=True)
    return oof_df, priorities


def _compute_per_fold_metrics(oof_df: pd.DataFrame) -> pd.DataFrame:
    """Computes Target-1781 per-fold WCRC and binary AUC diagnostics."""
    t_df = oof_df[oof_df["is_target_domain"] & (oof_df["fold"] >= 0)].copy()
    rows: List[Dict[str, Any]] = []
    for fold_id in sorted(t_df["fold"].unique().tolist()):
        sub = t_df[t_df["fold"] == fold_id]
        y_sub = sub["Label"].to_numpy(dtype=np.int64)
        p_sub = sub["priority"].to_numpy(dtype=np.float64)
        ids_sub = sub["id"].to_numpy(dtype=np.int64)
        r_sub = sub["r_hat"].to_numpy(dtype=np.float64)

        m_res = CompetitionMetric.compute_metrics(p_sub, y_sub, ids=ids_sub, scale_aligned_298=False)
        y_bin = (y_sub >= 2).astype(int)
        auc_bin = float(roc_auc_score(y_bin, r_sub)) if len(np.unique(y_bin)) == 2 else float("nan")
        rows.append({
            "fold": int(fold_id),
            "n_target": int(len(sub)),
            "active_count": int(m_res["recommended_count"]),
            "score_unaligned": float(m_res["Score"]),
            "q_unaligned": float(m_res["Q"]),
            "r_coverage": float(m_res["R"]),
            "auc_ge_2": auc_bin,
        })
    return pd.DataFrame(rows)


def _summarize_base_models(
    bundle: Dict[str, Any],
    settings: Dict[str, Any],
) -> pd.DataFrame:
    """Summarizes Target-1781 OOF WCRC, binary AUC, and meta weights per base model."""
    base_results = bundle.get("base_results", {})
    meta_weights = bundle.get("meta_weights_per_threshold", {})
    ids = np.asarray(bundle["train_ids"], dtype=np.int64)
    y_all = np.asarray(bundle["y_all"], dtype=np.int64)
    folds_all = np.asarray(bundle["folds_all"], dtype=np.int64)
    is_target = np.asarray(bundle["is_target_domain"], dtype=bool)
    is_fm = np.asarray(bundle["is_frontmatter_train"], dtype=bool)

    eval_mask = is_target & (folds_all >= 0)
    y_t = y_all[eval_mask]
    ids_t = ids[eval_mask]
    fm_t = is_fm[eval_mask]
    y_bin = (y_t >= 2).astype(int)

    dink = DinkelbachWCRCSolver()
    rows: List[Dict[str, Any]] = []
    for name, res in base_results.items():
        if not getattr(res, "available", False):
            continue
        r_t = np.asarray(res.oof_cum[eval_mask, 0], dtype=np.float64)
        g_t = expected_gain_from_cum4(res.oof_cum[eval_mask])
        d_mask, _ = dink.solve(r_hat=r_t, g_hat=g_t, is_frontmatter=fm_t, ids=ids_t)
        prios = mask_to_priorities(
            ids=ids_t,
            active_mask=d_mask,
            g_hat=g_t,
            is_frontmatter=fm_t,
            min_priority=settings["min_priority"],
            max_priority=settings["max_priority"],
        )
        m_res = CompetitionMetric.compute_metrics(prios, y_t, ids=ids_t, scale_aligned_298=True)
        auc_bin = float(roc_auc_score(y_bin, r_t)) if len(np.unique(y_bin)) == 2 else float("nan")
        avg_w = float(np.mean([meta_weights.get(thr, {}).get(name, 0.0) for thr in (2, 3, 4, 5)]))
        rows.append({
            "model_name": name,
            "task_type": str(res.task_type),
            "target_score_aligned": float(m_res["Score"]),
            "target_q": float(m_res["Q"]),
            "target_r": float(m_res["R"]),
            "active_count": int(m_res["recommended_count"]),
            "auc_ge_2": auc_bin,
            "mean_meta_weight": avg_w,
        })
    return pd.DataFrame(rows).sort_values("target_score_aligned", ascending=False).reset_index(drop=True)


def run_train_cv(args: argparse.Namespace) -> Dict[str, Any]:
    """Executes end-to-end 8-fold zero-leakage CV training and exports OOF/MC-298 reports."""
    cfg = load_config(args.config)
    settings = resolve_runtime_settings(
        cfg,
        cache_dir=args.cache_dir,
        checkpoint_dir=args.checkpoint_dir,
        reports_dir=args.reports_dir,
    )
    profile, device = HardwareRuntime.setup(cpu_only=args.cpu_replay, seed=settings["seed"])
    logger.info(f"CV training started | profile={profile} | device={device} | cpu_replay={args.cpu_replay}")

    train_df, test_df, folds_df = load_clean_enriched_folds(settings, allow_network=False)
    fold_datasets = build_fold_datasets(
        train_df,
        test_df,
        folds_df,
        settings,
        cpu_replay=args.cpu_replay,
        force_recompute_features=args.force_recompute_features,
    )

    trainer = Method4UnifiedTrainer(
        config=cfg,
        cpu_replay=args.cpu_replay,
        checkpoint_dir=settings["checkpoint_dir"],
        random_state=settings["seed"],
    )
    bundle = trainer.fit_cv(fold_datasets, save_artifacts=True)

    oof_df, priorities = _compute_oof_decisions(bundle, settings)
    ids = np.asarray(bundle["train_ids"], dtype=np.int64)
    y_all = np.asarray(bundle["y_all"], dtype=np.int64)
    is_target = np.asarray(bundle["is_target_domain"], dtype=bool)

    mc_summary = evaluate_target_oof(
        ids=ids,
        priorities=priorities,
        labels=y_all,
        is_target_domain=is_target,
        n_mc_runs=args.n_mc_runs,
        sample_size=settings["mbr_sample_size"],
        seed=settings["seed"],
    )
    all_2494_metrics = CompetitionMetric.compute_metrics(
        priorities, y_all, ids=ids, scale_aligned_298=False
    )
    mc_summary["all_2494_score"] = float(all_2494_metrics["Score"])
    mc_summary["all_2494_q"] = float(all_2494_metrics["Q"])
    mc_summary["all_2494_r"] = float(all_2494_metrics["R"])
    mc_summary["w_hist"] = float(bundle["w_hist"])
    mc_summary["available_models"] = list(bundle["available_models"])

    tables_dir = os.path.join(settings["reports_dir"], "tables")
    os.makedirs(tables_dir, exist_ok=True)
    oof_df.to_csv(os.path.join(tables_dir, "oof_predictions.csv"), index=False)

    fold_df = _compute_per_fold_metrics(oof_df)
    fold_df.to_csv(os.path.join(tables_dir, "cv_fold_metrics.csv"), index=False)

    base_df = _summarize_base_models(bundle, settings)
    base_df.to_csv(os.path.join(tables_dir, "base_model_summary.csv"), index=False)

    with open(os.path.join(tables_dir, "mc298_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(mc_summary, fh, indent=2)

    logger.info(
        f"Nested w_hist={bundle['w_hist']:.3f} | Target-1781 OOF WCRC(aligned)={mc_summary['target_score']:.5f} "
        f"(Q={mc_summary['target_q']:.5f}, R={mc_summary['target_r']:.5f}, m={mc_summary['active_count']})"
    )
    logger.info(
        f"MC-298 ({args.n_mc_runs} draws) | Mean={mc_summary['mc298_mean']:.5f} "
        f"| Median={mc_summary['mc298_median']:.5f} | Std={mc_summary['mc298_std']:.5f} "
        f"| P10={mc_summary['mc298_p10']:.5f} | P90={mc_summary['mc298_p90']:.5f} "
        f"| P(>=0.70)={mc_summary['prob_ge_070']:.4f}"
    )
    return mc_summary


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Method-4 Zero-Leakage 8-Fold CV Runner")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config path")
    parser.add_argument("--cpu-replay", action="store_true", help="Run strictly on CPU from cached artifacts")
    parser.add_argument("--cache-dir", type=str, default=None, help="Artifacts cache directory")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Model artifact directory")
    parser.add_argument("--reports-dir", type=str, default=None, help="Reports output directory")
    parser.add_argument("--n-mc-runs", type=int, default=1000, help="Number of MC-298 stratified draws")
    parser.add_argument("--force-recompute-features", action="store_true", help="Ignore cached fold .npz files")
    return parser.parse_args(argv)


if __name__ == "__main__":
    run_train_cv(parse_args())
