"""Generate empirical publication figures from OOF predictions and ablation tables."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.metrics.competition_metric import CompetitionMetric
from src.utils.logger import get_logger
from src.validation.mc298_evaluator import MC298Evaluator

logger = get_logger("Figures")


def generate_all_figures(
    tables_dir: str = "reports/tables",
    fig_dir: str = "reports/figures",
) -> None:
    """Generate diagnostic figures strictly from empirical CV/OOF/ablation tables."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    oof_path = os.path.join(tables_dir, "oof_predictions.csv")
    if not os.path.exists(oof_path):
        raise FileNotFoundError(f"Missing required empirical OOF data: {oof_path}")

    os.makedirs(fig_dir, exist_ok=True)
    oof_df = pd.read_csv(oof_path)

    priority_col = "priority" if "priority" in oof_df.columns else "g_hat"
    ids = oof_df["id"].to_numpy()
    p_oof = oof_df[priority_col].to_numpy(dtype=np.float64)
    y_true = oof_df["Label"].to_numpy(dtype=np.float64)

    # 1. Ablation comparison chart (if ablation_table.csv exists)
    ablation_path = os.path.join(tables_dir, "ablation_table.csv")
    if os.path.exists(ablation_path):
        abl_df = pd.read_csv(ablation_path)
        score_col = "mc298_mean" if "mc298_mean" in abl_df.columns else "target_score"
        if score_col in abl_df.columns and "step" in abl_df.columns:
            plt.figure(figsize=(10, 5), dpi=200)
            labels = abl_df["step"].astype(str).tolist()
            vals = abl_df[score_col].to_numpy(dtype=np.float64)
            bars = plt.bar(range(len(labels)), vals, color="#2b6cb0", edgecolor="black")
            plt.xticks(range(len(labels)), labels, rotation=25, ha="right", fontsize=9)
            for bar, v in zip(bars, vals):
                plt.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 0.003,
                    f"{v:.4f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
            plt.ylabel(score_col)
            plt.title("Systematic Pipeline Ablation")
            plt.grid(axis="y", linestyle="--", alpha=0.4)
            plt.tight_layout()
            plt.savefig(os.path.join(fig_dir, "ablation_comparison.png"))
            plt.close()

    # 2. Target-domain MC-298 score distribution (1000 draws)
    target_mask = (
        oof_df["is_target_domain"].to_numpy(dtype=bool)
        if "is_target_domain" in oof_df.columns
        else (oof_df["id"].to_numpy() >= 713)
    )
    df_target = oof_df[target_mask].reset_index(drop=True)
    p_target = p_oof[target_mask]
    y_target = y_true[target_mask]
    ids_target = ids[target_mask]

    mc_eval = MC298Evaluator(n_splits=1000, sample_size=298, random_state=42)
    mc_res = mc_eval.evaluate(df_target, p_target, ids=ids_target)

    plt.figure(figsize=(8, 4.5), dpi=200)
    rng = np.random.default_rng(42)
    sample_scores = []
    n_tar = len(df_target)
    for _ in range(250):
        idx = rng.choice(n_tar, size=298, replace=False)
        res = CompetitionMetric.compute_metrics(p_target[idx], y_target[idx], ids=ids_target[idx])
        sample_scores.append(res["Score"])
    plt.hist(sample_scores, bins=25, color="#3182ce", edgecolor="black", alpha=0.75)
    plt.axvline(mc_res["mean"], color="#c53030", linewidth=2.0, label=f"MC-298 Mean = {mc_res['mean']:.5f}")
    plt.axvline(mc_res["p90"], color="#2f855a", linestyle="--", linewidth=2.0, label=f"MC-298 P90 = {mc_res['p90']:.5f}")
    plt.xlabel("WCRC-298 Score")
    plt.ylabel("Count")
    plt.title("Target-Domain 298-Sample Score Distribution")
    plt.legend(loc="upper left")
    plt.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "mc298_distribution.png"))
    plt.close()

    # 3. Empirical Q/R/Score frontier across active cutoffs on Target-1781
    order_key = oof_df["g_hat"].to_numpy(dtype=np.float64) if "g_hat" in oof_df.columns else p_oof
    g_tar = order_key[target_mask]
    sort_idx = np.argsort(-g_tar)
    y_sorted = y_target[sort_idx]
    ids_sorted = ids_target[sort_idx]

    m_grid = np.linspace(100, n_tar, num=30, dtype=int)
    q_vals, r_vals, s_vals = [], [], []
    for m in m_grid:
        synth_p = np.zeros(n_tar, dtype=np.float64)
        synth_p[sort_idx[:m]] = np.linspace(0.99, 0.50, m)
        m_res = CompetitionMetric.compute_metrics(
            synth_p, y_target, ids=ids_target, scale_aligned_298=True
        )
        q_vals.append(m_res["Q"])
        r_vals.append(m_res["R"])
        s_vals.append(m_res["Score"])

    plt.figure(figsize=(8, 4.5), dpi=200)
    plt.plot(m_grid, q_vals, label="Relevance Q (scale-aligned)", color="#e53e3e")
    plt.plot(m_grid, r_vals, label="Coverage R", color="#3182ce")
    plt.plot(m_grid, s_vals, label="Harmonic Score S", color="#2f855a", linewidth=2.2)
    plt.xlabel("Active Set Size m (Target-1781)")
    plt.ylabel("Metric Value")
    plt.title("Empirical Relevance-Coverage Frontier on Target-1781 OOF")
    plt.legend(loc="best")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "frontier_qr_curve.png"))
    plt.close()

    # 4. Ordinal discrimination AUCs if calibrated columns exist
    if "r_hat" in oof_df.columns and "g_hat" in oof_df.columns:
        r_tar = oof_df["r_hat"].to_numpy(dtype=np.float64)[target_mask]
        labels_list = ["y >= 2", "y >= 3", "y >= 4", "y >= 5"]
        aucs = [
            float(roc_auc_score((y_target >= 2).astype(int), r_tar)),
            float(roc_auc_score((y_target >= 3).astype(int), g_tar)),
            float(roc_auc_score((y_target >= 4).astype(int), g_tar)),
            float(roc_auc_score((y_target >= 5).astype(int), g_tar)),
        ]
        plt.figure(figsize=(7, 4), dpi=200)
        bars = plt.bar(labels_list, aucs, color="#2c7a7b", edgecolor="black")
        for bar, val in zip(bars, aucs):
            plt.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.01,
                f"{val:.3f}",
                ha="center",
                fontsize=9,
            )
        plt.ylim(0.5, 1.0)
        plt.ylabel("ROC AUC")
        plt.title("Target-1781 OOF Ordinal Threshold ROC-AUC")
        plt.grid(axis="y", linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "ordinal_roc_auc.png"))
        plt.close()

    logger.info(f"Generated empirical diagnostic figures in {fig_dir}")


if __name__ == "__main__":
    generate_all_figures()
