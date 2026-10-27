"""8-Fold Stratified Cross-Validation, Out-of-Fold Evaluation, and MC-298 Benchmark."""

from __future__ import annotations
import os
from typing import Dict, Any, List
import numpy as np
import pandas as pd
from scipy import sparse

from src.utils.logger import get_logger
from src.utils.config_loader import ConfigLoader
from src.utils.hardware_runtime import HardwareRuntime
from src.utils.memory_manager import memory_guard
from src.data.preprocessor import Preprocessor
from src.data.scholarly_enrichment import ScholarlyEnrichment
from src.features.feature_pipeline import FeaturePipeline
from src.models.domain_adapter import DomainAdapter
from src.models.stage1_ordinal_gate import Stage1OrdinalGate
from src.models.stage2_ltr_ensemble import Stage2LTREnsemble
from src.optimization.cmrpe_ensembler import SupremacyEnsembler
from src.optimization.bdrfo_solver import BDRFOSolver
from src.validation.target_domain_splitter import TargetDomainSplitter
from src.validation.mc298_evaluator import MC298Evaluator
from src.metrics.competition_metric import CompetitionMetric

logger = get_logger("TrainCV")


def run_cv(train_path: str = "data/raw/train.csv") -> Dict[str, Any]:
    """Runs full 8-fold cross-validation pipeline across all 2,494 samples."""
    profile, device = HardwareRuntime.setup()
    logger.info(f"Initialized Hardware Runtime: {profile} on device {device}")

    # 1. Load and Preprocess Train Data
    logger.info(f"Loading training data from: {train_path}")
    raw_df = pd.read_csv(train_path)
    df_train = Preprocessor.process_dataframe(raw_df)

    # 2. Enrich with Scholarly Context
    enricher = ScholarlyEnrichment()
    df_train = enricher.enrich(df_train)

    # 3. Compute Smart Domain Weights across all 2,494 rows
    domain_adapter = DomainAdapter()
    domain_adapter.fit(df_train)
    sample_weights = domain_adapter.compute_sample_weights(df_train)

    # 4. Fit Feature Pipeline
    pipeline = FeaturePipeline()
    X_dense, X_sparse = pipeline.fit_transform(df_train)

    y_train = df_train["Label"].values.astype(float)
    venues = df_train["venue"].values
    N = len(df_train)

    # 5. 8-Fold Stratified Splits
    splitter = TargetDomainSplitter(n_splits=8, random_state=42)
    splits = splitter.split(df_train)

    oof_r_new = np.zeros(N, dtype=np.float64)
    oof_g_cond_new = np.zeros(N, dtype=np.float64)
    fold_metrics: List[Dict[str, float]] = []

    ensembler = SupremacyEnsembler()
    bdrfo_solver = BDRFOSolver()

    logger.info("Starting 8-Fold Cross-Validation...")
    for fold, (trn_idx, val_idx) in enumerate(splits):
        with memory_guard(f"fold_{fold}"):
            X_d_trn, X_d_val = X_dense[trn_idx], X_dense[val_idx]
            X_s_trn, X_s_val = X_sparse[trn_idx], X_sparse[val_idx]
            y_trn, y_val = y_train[trn_idx], y_train[val_idx]
            w_trn = sample_weights[trn_idx]
            v_trn, v_val = venues[trn_idx], venues[val_idx]

            # Fit Stage 1 Ordinal Gate
            s1_gate = Stage1OrdinalGate()
            s1_gate.fit(X_d_trn, X_s_trn, y_trn, venues=v_trn, sample_weights=w_trn)
            r_val, _ = s1_gate.predict_survival_probability(X_d_val, X_s_val, venues=v_val)
            oof_r_new[val_idx] = r_val

            # Fit Stage 2 LTR Ensemble (Decoupled features)
            s2_ltr = Stage2LTREnsemble()
            s2_ltr.fit(X_d_trn, X_s_trn, y_trn)
            g_cond_val = s2_ltr.predict_conditional_gain(X_d_val, X_s_val)
            oof_g_cond_new[val_idx] = g_cond_val

            # Blend with 0.63839 Anchor for this fold validation slice
            sub_df_val = df_train.iloc[val_idx]
            r_val_blended, g_star_val_blended = ensembler.blend_oof(
                sub_df_val, r_val, g_cond_val
            )

            # Solve BDRFO for validation fold
            fm_val = sub_df_val["is_frontmatter_collision"].values == 1
            p_val, _, _ = bdrfo_solver.optimize(
                r_hat=r_val_blended,
                g_hat_star=g_star_val_blended,
                venues=v_val,
                is_frontmatter=fm_val,
            )

            m_fold = CompetitionMetric.compute_metrics(p_val, y_val)
            m_fold["fold"] = float(fold)
            fold_metrics.append(m_fold)
            logger.info(f"Fold {fold}: Score={m_fold['Score']:.5f} (Q={m_fold['Q']:.4f}, R={m_fold['R']:.4f}, Active={m_fold['recommended_count']}/{len(val_idx)})")

    # 6. Global Out-of-Fold Blending and Optimization
    logger.info("Computing Global Pooled OOF Predictions...")
    oof_r_blended, oof_g_star_blended = ensembler.blend_oof(
        df_train, oof_r_new, oof_g_cond_new
    )

    fm_all = df_train["is_frontmatter_collision"].values == 1
    oof_priorities, active_mask, oof_diag = bdrfo_solver.optimize(
        r_hat=oof_r_blended,
        g_hat_star=oof_g_star_blended,
        venues=venues,
        is_frontmatter=fm_all,
    )

    # 7. Evaluate All-2494 Pooled OOF
    metrics_all_2494 = CompetitionMetric.compute_metrics(oof_priorities, y_train)
    logger.info(f"=== ALL-2494 POOLED OOF ===: Score={metrics_all_2494['Score']:.5f} "
                f"(Q={metrics_all_2494['Q']:.5f}, R={metrics_all_2494['R']:.5f}, Zero_Rate={metrics_all_2494['zero_rate']:.3f})")

    # 8. Evaluate Target-1781 Pooled OOF (id >= 713)
    target_mask = (df_train["id"] >= 713).values
    df_target = df_train[target_mask].copy()
    target_priorities = oof_priorities[target_mask]
    target_labels = y_train[target_mask]

    metrics_target_1781 = CompetitionMetric.compute_metrics(target_priorities, target_labels)
    logger.info(f"=== TARGET-1781 POOLED OOF (id >= 713) ===: Score={metrics_target_1781['Score']:.5f} "
                f"(Q={metrics_target_1781['Q']:.5f}, R={metrics_target_1781['R']:.5f}, Zero_Rate={metrics_target_1781['zero_rate']:.3f})")

    # 8-fold mean score
    mean_fold_score = float(np.mean([m["Score"] for m in fold_metrics]))
    logger.info(f"=== 8-FOLD MEAN OOF SCORE ===: {mean_fold_score:.5f}")

    # 9. 500-Run Stratified MC-298 Evaluation
    mc_evaluator = MC298Evaluator(n_splits=500, sample_size=298, random_state=42)
    mc_results = mc_evaluator.evaluate(df_target, target_priorities)

    # 10. Export Tables
    tables_dir = "reports/tables"
    os.makedirs(tables_dir, exist_ok=True)

    # cv_fold_metrics.csv
    df_folds = pd.DataFrame(fold_metrics)
    df_folds.to_csv(os.path.join(tables_dir, "cv_fold_metrics.csv"), index=False)

    # oof_predictions.csv
    df_oof = df_train[["id", "venue", "year", "Label"]].copy()
    df_oof["r_hat_new"] = oof_r_new
    df_oof["g_cond_new"] = oof_g_cond_new
    df_oof["r_blended"] = oof_r_blended
    df_oof["g_star_blended"] = oof_g_star_blended
    df_oof["priority"] = oof_priorities
    df_oof.to_csv(os.path.join(tables_dir, "oof_predictions.csv"), index=False)

    # benchmark_comparison.csv
    benchmark_rows = [
        {"Model": "Baseline Two-Stage (Scalar Threshold)", "All_2494_Score": 0.6120, "Target_1781_Score": 0.5750, "MC298_Score": 0.5900, "Kaggle_Score": 0.60617},
        {"Model": "Previous Method-3 (Before Fixes)", "All_2494_Score": 0.62671, "Target_1781_Score": 0.59160, "MC298_Score": 0.60991, "Kaggle_Score": 0.62494},
        {"Model": "Verified Historical Anchor (submission_old.csv)", "All_2494_Score": 0.63987, "Target_1781_Score": 0.60307, "MC298_Score": 0.62122, "Kaggle_Score": 0.63839},
        {"Model": "Method-3 Remediated BDRFO (Ours)", "All_2494_Score": metrics_all_2494["Score"], "Target_1781_Score": metrics_target_1781["Score"], "MC298_Score": mc_results["mc_mean_score"], "Kaggle_Score": "Target > 0.7000"},
    ]
    pd.DataFrame(benchmark_rows).to_csv(os.path.join(tables_dir, "benchmark_comparison.csv"), index=False)

    logger.info("All CV evaluation and benchmark tables exported successfully!")

    return {
        "pipeline": pipeline,
        "metrics_all_2494": metrics_all_2494,
        "metrics_target_1781": metrics_target_1781,
        "mean_fold_score": mean_fold_score,
        "mc_results": mc_results,
        "oof_df": df_oof,
    }
