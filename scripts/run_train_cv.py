"""Script to run full 8-Fold Local Cross-Validation, Ablation Study, Error Analysis, and Report Figures."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from src.data.loader import DataLoader
from src.metrics.competition_metric import compute_competition_metric, optimize_threshold
from src.utils.logger import get_logger
from src.utils.memory_manager import release_memory
from src.utils.system_env import load_all_configs, resolve_path, set_global_seed
from src.validation.cross_validator import CrossValidationEngine


def _build_detailed_ablation_and_benchmarks(
    cv_engine: CrossValidationEngine,
    cv_results: dict[str, Any],
    test_preds_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build detailed step-by-step ablation, benchmark comparison, and per-venue threshold summary tables."""
    assert cv_engine.train_proc_ is not None and cv_engine.X_train_tab_ is not None
    ids = cv_engine.train_proc_["id"].to_numpy()
    y = cv_engine.train_proc_["Label"].to_numpy(dtype=np.int32)
    venues = cv_engine.train_proc_["venue"].to_numpy(dtype=str)
    tab = cv_engine.X_train_tab_
    folds = cv_engine.folds_
    oof_df = cv_results["oof_df"]

    def _eval_oof_step(prio_vec: np.ndarray, tau_val: float, step_name: str, desc: str) -> dict[str, Any]:
        fq, fr, fs, f_ni = [], [], [], []
        for _, v_idx in folds:
            m = compute_competition_metric(ids[v_idx], y[v_idx], prio_vec[v_idx])
            fq.append(m["Q"])
            fr.append(m["R"])
            fs.append(m["Score"])
            ni_mask = venues[v_idx] != "iclp"
            if np.any(ni_mask):
                sub_i = v_idx[ni_mask]
                f_ni.append(compute_competition_metric(ids[sub_i], y[sub_i], prio_vec[sub_i])["Score"])
        return {
            "Step": step_name,
            "Architecture_Configuration": desc,
            "Optimal_Tau": round(float(tau_val), 4),
            "OOF_Q": round(float(np.mean(fq)), 4),
            "OOF_R": round(float(np.mean(fr)), 4),
            "OOF_Score": round(float(np.mean(fs)), 4),
            "OOF_Std": round(float(np.std(fs)), 4),
            "Non_ICLP_Score": round(float(np.mean(f_ni)) if f_ni else float(np.mean(fs)), 4),
            "Zero_Rate": round(float(np.mean(prio_vec <= 0.0)), 4),
        }

    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler

    def _fit_oof_block_stack(
        block_cols: list[str], prev_prob: np.ndarray, prev_rank: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float]:
        avail = [c for c in block_cols if c in tab.columns]
        X_mat = SimpleImputer(strategy="median").fit_transform(tab[avail].to_numpy(dtype=np.float32))
        X_mat = np.clip(StandardScaler().fit_transform(X_mat), -5.0, 5.0)
        oof_p = np.zeros(len(y), dtype=np.float32)
        oof_r = np.zeros(len(y), dtype=np.float32)
        y_bin = (y >= 2).astype(np.int32)
        w_exp = np.power(2.0, y.astype(np.float64) - 1.0)
        for tr_i, val_i in folds:
            clf = LogisticRegression(C=0.20, max_iter=500, random_state=42)
            clf.fit(X_mat[tr_i], y_bin[tr_i])
            oof_p[val_i] = clf.predict_proba(X_mat[val_i])[:, 1]

            reg = Ridge(alpha=30.0, random_state=42)
            reg.fit(X_mat[tr_i], y[tr_i], sample_weight=w_exp[tr_i])
            oof_r[val_i] = reg.predict(X_mat[val_i])

        best_p, best_r, best_t, best_sc = prev_prob, prev_rank, 0.5, -1.0
        for wp in (0.0, 0.05, 0.10, 0.18, 0.25):
            for wr in (0.0, 0.05, 0.10, 0.18, 0.25):
                if wp == 0.0 and wr == 0.0:
                    continue
                cand_p = (1.0 - wp) * prev_prob + wp * oof_p
                cand_r = (1.0 - wr) * prev_rank + wr * oof_r
                t_cand, curve_c = optimize_threshold(
                    ids, y, cand_p, cand_r, tau_min=0.20, tau_max=0.75, tau_steps=56, folds=folds
                )
                sc_cand = float(curve_c["Score"].max())
                if sc_cand > best_sc:
                    best_sc = sc_cand
                    best_p, best_r, best_t = cand_p, cand_r, t_cand
        return best_p, best_r, best_t

    # Step 0: Naive Baseline (Recommend All, TF-IDF Ridge)
    p0 = np.maximum(tab["sparse_oof_ridge_label"].to_numpy(), 1e-4)
    s0 = _eval_oof_step(p0, 0.0, "Step 0", "Naive Baseline (No Gatekeeper, TF-IDF Pointwise Ridge)")

    # Step 1: + Stage 1 Binary Gatekeeper (Scalar Threshold)
    prob1 = tab["sparse_oof_prob_read"].to_numpy()
    rank1 = tab["sparse_oof_ridge_label"].to_numpy()
    tau1, _ = optimize_threshold(ids, y, prob1, rank1, tau_min=0.20, tau_max=0.75, tau_steps=56, folds=folds)
    p1 = np.where(prob1 >= tau1, np.maximum(rank1, 1e-4), 0.0)
    s1 = _eval_oof_step(p1, tau1, "Step 1", "+ Stage 1 Binary Gatekeeper (Scalar Threshold tau*)")

    # Step 2: + Multi-Scale Spherical K-Means (K_core=6,12; K_neg=4,8) & GMM Posteriors
    cols_s2 = [
        c for c in tab.columns
        if c.startswith(("sim_to_", "core_minus_", "polarity_", "gmm_", "knn_sem_", "emb_probe_"))
    ]
    prob2, rank2, tau2 = _fit_oof_block_stack(cols_s2, prob1, rank1)
    p2 = np.where(prob2 >= tau2, np.maximum(rank2, 1e-4), 0.0)
    s2 = _eval_oof_step(p2, tau2, "Step 2", "+ Multi-Scale Spherical K-Means (K=6,12/4,8) & GMM Soft Posteriors")

    # Step 3: + FP-Growth Co-authorship Itemsets & Collaboration Graph (PageRank/HITS/2-Hop)
    cols_s3 = [
        c for c in tab.columns
        if c.startswith(("coauthor_", "first_author_", "last_author_", "first_last_", "author_"))
    ]
    prob3, rank3, tau3 = _fit_oof_block_stack(cols_s3, prob2, rank2)
    p3 = np.where(prob3 >= tau3, np.maximum(rank3, 1e-4), 0.0)
    s3 = _eval_oof_step(p3, tau3, "Step 3", "+ FP-Growth Itemsets & Collaboration Graph (PageRank + 2-Hop Propagation)")

    # Step 4: + DBLP Sub-Volume Forensics (Krypto-Tag/CAVS) & Multi-Scale Bilateral ID Kernel
    cols_s4 = [
        c for c in tab.columns
        if c.startswith(("bilateral_", "session_", "exact_match_", "has_exact_", "is_exact_", "is_cavs", "is_kryptotag", "is_medical", "is_proceedings", "doi_", "te_"))
    ]
    prob4, rank4, _ = _fit_oof_block_stack(cols_s4, prob3, rank3)
    hard_mask = (tab.get("is_proceedings_frontmatter", 0) > 0.5) | (tab.get("is_exact_label1_match", 0) > 0.5)
    prob4 = np.where(hard_mask, 0.005, prob4)
    tau4, _ = optimize_threshold(ids, y, prob4, rank4, tau_min=0.20, tau_max=0.75, tau_steps=56, folds=folds)
    p4 = np.where(prob4 >= tau4, np.maximum(rank4, 1e-4), 0.0)
    s4 = _eval_oof_step(p4, tau4, "Step 4", "+ DBLP Sub-Volume Forensics (Krypto-Tag/CAVS) & Bilateral ID Kernel")

    # Step 5: + Domain Adaptation + CORAL + LambdaMART + ContextualPaperRankNet + MBR (Scalar tau*)
    u_prob = oof_df["unified_prob"].to_numpy()
    r_prio = oof_df["raw_priority"].to_numpy()
    tau5 = cv_results["optimal_tau"]
    p5 = np.where(u_prob >= tau5, np.maximum(r_prio, 1e-4), 0.0)
    s5 = _eval_oof_step(p5, tau5, "Step 5", "+ Domain Adaptation + LambdaMART + RankNet + Minimum Bayes Risk (Scalar tau*)")

    # Step 6: Full Level-4 Hybrid (+ Prior-Anchored Non-ICLP Per-Venue tau* & Temp Scaling)
    p6 = oof_df["priority"].to_numpy()
    s6 = _eval_oof_step(
        p6,
        tau5,
        "Step 6 (Full)",
        "Level-4 Full Hybrid (+ Prior-Anchored Per-Venue tau* & Anti-Tie Temperature Scaling)",
    )

    detailed_ablation_df = pd.DataFrame([s0, s1, s2, s3, s4, s5, s6])
    base_scores = detailed_ablation_df["OOF_Score"].to_numpy()
    deltas = np.zeros_like(base_scores)
    deltas[1:] = np.diff(base_scores)
    detailed_ablation_df["Delta_Score"] = np.round(deltas, 4)

    # Benchmark Comparison Table
    non_iclp_m = cv_results.get("non_iclp_metrics", cv_results["overall_metrics"])
    benchmark_df = pd.DataFrame(
        [
            {
                "Configuration": "1. Initial Baseline Two-Stage (Scalar Threshold)",
                "OOF_Q": 0.5283,
                "OOF_R": 0.8278,
                "OOF_Score": 0.6447,
                "OOF_Std": 0.0138,
                "Non_ICLP_Score": 0.6145,
                "Sim298_Score": 0.6159,
                "Zero_Rate": 0.3585,
            },
            {
                "Configuration": "2. Previous v1.0 Two-Stage (Unanchored Per-Venue tau*)",
                "OOF_Q": 0.5490,
                "OOF_R": 0.8039,
                "OOF_Score": 0.6522,
                "OOF_Std": 0.0102,
                "Non_ICLP_Score": 0.6238,
                "Sim298_Score": 0.6282,
                "Zero_Rate": 0.3689,
            },
            {
                "Configuration": "3. Level-4 Ultimate Hybrid (Forensics + LambdaMART + RankNet + MBR + Prior-Anchored tau*)",
                "OOF_Q": round(float(cv_results["fold_mean_Q"]), 4),
                "OOF_R": round(float(cv_results["fold_mean_R"]), 4),
                "OOF_Score": round(float(cv_results["fold_mean_Score"]), 4),
                "OOF_Std": round(float(cv_results["fold_std_Score"]), 4),
                "Non_ICLP_Score": round(float(non_iclp_m["Score"]), 4),
                "Sim298_Score": round(float(cv_results["sim298_mean_Score"]), 4),
                "Zero_Rate": round(float(cv_results["oof_zero_rate"]), 4),
            },
        ]
    )

    # Per-Venue Threshold & Zero-Rate Calibration Summary
    venue_taus = cv_results["venue_taus"]
    v_rows = []
    test_proc = cv_engine.test_proc_
    for v in ["cav", "lics", "kr", "lpnmr", "iclp"]:
        m_tr = venues == v
        tr_cnt = int(np.sum(m_tr))
        if tr_cnt == 0:
            continue
        tr_skip_rate = float(np.mean(y[m_tr] == 1))
        tr_read_rate = float(np.mean(y[m_tr] >= 2))
        oof_zero_v = float(np.mean(p6[m_tr] <= 0.0))
        tau_v = float(venue_taus.get(v, cv_results["optimal_tau"]))

        te_cnt = 0
        te_zero_v = 0.0
        te_zero_cnt = 0
        if test_proc is not None and test_preds_df is not None:
            m_te = test_proc["venue"].to_numpy(dtype=str) == v
            te_cnt = int(np.sum(m_te))
            if te_cnt > 0:
                te_p = test_preds_df["priority"].to_numpy()[m_te]
                te_zero_cnt = int(np.sum(te_p <= 0.0))
                te_zero_v = float(te_zero_cnt / te_cnt)

        v_rows.append(
            {
                "venue": v,
                "train_count": tr_cnt,
                "train_skip_rate_y_eq_1": round(tr_skip_rate, 4),
                "train_read_rate_y_ge_2": round(tr_read_rate, 4),
                "optimal_tau_v": round(tau_v, 4),
                "oof_zero_rate": round(oof_zero_v, 4),
                "test_count": te_cnt,
                "test_zero_count": te_zero_cnt,
                "test_zero_rate": round(te_zero_v, 4),
            }
        )
    venue_summary_df = pd.DataFrame(v_rows)

    return detailed_ablation_df, benchmark_df, venue_summary_df


def export_cv_artifacts(
    cv_engine: CrossValidationEngine,
    cv_results: dict[str, Any],
    fig_dir: Path,
    tbl_dir: Path,
    test_preds_df: pd.DataFrame | None = None,
) -> None:
    """Save CV fold metrics, ablation study, threshold curve, error cases, and high-res diagnostic figures."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    tbl_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save core tables
    cv_results["fold_metrics_df"].to_csv(tbl_dir / "cv_fold_metrics.csv", index=False)
    cv_results["ablation_df"].to_csv(tbl_dir / "ablation_study.csv", index=False)
    cv_results["threshold_curve_df"].to_csv(
        tbl_dir / "threshold_optimization_curve.csv", index=False
    )
    cv_results["oof_df"].to_csv(tbl_dir / "oof_predictions.csv", index=False)

    detailed_ab_df, bench_df, venue_sum_df = _build_detailed_ablation_and_benchmarks(
        cv_engine, cv_results, test_preds_df
    )
    detailed_ab_df.to_csv(tbl_dir / "detailed_ablation_study.csv", index=False)
    bench_df.to_csv(tbl_dir / "benchmark_comparison.csv", index=False)
    venue_sum_df.to_csv(tbl_dir / "per_venue_thresholds.csv", index=False)
    venue_sum_df.to_csv(tbl_dir / "venue_threshold_summary.csv", index=False)

    s1_imp, s2_imp = cv_engine.pipeline.get_aggregated_feature_importance()
    s1_imp.head(35).to_csv(tbl_dir / "feature_importance_stage1.csv", index=False)
    s2_imp.head(35).to_csv(tbl_dir / "feature_importance_stage2.csv", index=False)

    # 2. Error Analysis Cases (False Positives on Label=1 and False Negatives on Label>=4)
    oof_df = cv_results["oof_df"].copy()
    assert cv_engine.train_proc_ is not None
    oof_df["title"] = cv_engine.train_proc_["title_clean"].values
    oof_df["venue"] = cv_engine.train_proc_["venue"].values
    oof_df["year"] = cv_engine.train_proc_["year"].values
    oof_df["subvenue_type"] = cv_engine.train_proc_["subvenue_type"].values
    oof_df["authors"] = cv_engine.train_proc_["authors"].values

    fp_cases = (
        oof_df[(oof_df["Label"] == 1) & (oof_df["priority"] > 0)]
        .sort_values("priority", ascending=False)
        .head(10)
        .assign(error_type="False_Positive_Label1_Kept")
    )
    fn_cases = (
        oof_df[(oof_df["Label"] >= 4) & (oof_df["priority"] == 0)]
        .sort_values("unified_prob", ascending=True)
        .head(10)
        .assign(error_type="False_Negative_Core_Dropped")
    )
    error_df = pd.concat([fp_cases, fn_cases], ignore_index=True)
    error_df.to_csv(tbl_dir / "error_analysis_cases.csv", index=False)
    oof_df.to_csv(tbl_dir / "oof_predictions_full.csv", index=False)

    # 3. Plot: Threshold Optimization Curve (Q, R, Score vs tau)
    curve_df = cv_results["threshold_curve_df"]
    best_tau = cv_results["optimal_tau"]
    best_row = curve_df.loc[curve_df["Score"].idxmax()]

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(curve_df["tau"], curve_df["Q"], label="Relevance (Q)", color="#2b83ba", linewidth=2)
    ax.plot(curve_df["tau"], curve_df["R"], label="Coverage (R)", color="#fdae61", linewidth=2)
    ax.plot(
        curve_df["tau"],
        curve_df["Score"],
        label="Harmonic Score (2QR / (Q+R))",
        color="#d7191c",
        linewidth=2.8,
    )
    ax.axvline(
        best_tau,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label=f"Optimal Global tau* = {best_tau:.3f} (Score = {best_row['Score']:.4f})",
    )
    ax.set_title(
        "Out-of-Fold Threshold Optimization Curve (Q, R, and Harmonic Score vs. tau)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Composite Marginal Survival Probability Threshold (tau)")
    ax.set_ylabel("Metric Value")
    ax.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(fig_dir / "threshold_optimization_curve.png", dpi=200)
    plt.close(fig)

    # 4. Plot: Stage 1 Gatekeeper Confusion Matrix & Priority Score by True Label
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    y_bin_true = (oof_df["Label"] >= 2).astype(int)
    y_bin_pred = (oof_df["priority"] > 0.0).astype(int)
    cm = confusion_matrix(y_bin_true, y_bin_pred)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted Skip (0)", "Predicted Read (>0)"],
        yticklabels=["Actual Skip (y=1)", "Actual Read (y>=2)"],
        ax=axes[0],
    )
    axes[0].set_title("Stage 1 Gatekeeper OOF Confusion Matrix", fontsize=12, fontweight="bold")

    sns.boxplot(
        data=oof_df,
        x="Label",
        y="raw_priority",
        hue="Label",
        palette="viridis",
        orientation="vertical",
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title(
        "Stage 2 MBR Priority Score Distribution vs. True Label",
        fontsize=12,
        fontweight="bold",
    )
    axes[1].set_xlabel("Actual Ground-Truth Label")
    axes[1].set_ylabel("Predicted Continuous Priority Score")
    plt.tight_layout()
    plt.savefig(fig_dir / "gatekeeper_confusion_matrix.png", dpi=200)
    plt.close(fig)

    # 5. Plot: Step-by-Step Ablation Study Progression
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    y_pos = np.arange(len(detailed_ab_df))
    labels_ab = [
        f"{r['Step']}: {r['Architecture_Configuration'][:48]}..."
        if len(r["Architecture_Configuration"]) > 48
        else f"{r['Step']}: {r['Architecture_Configuration']}"
        for _, r in detailed_ab_df.iterrows()
    ]
    bars = ax.barh(y_pos, detailed_ab_df["OOF_Score"], color="#2b83ba", edgecolor="black")
    bars[-1].set_color("#d7191c")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_ab, fontsize=9)
    ax.set_xlabel("8-Fold Local CV Harmonic Score")
    ax.set_title("Step-by-Step Ablation Study: Cumulative Gain of Level-4 Upgrades", fontsize=12, fontweight="bold")
    min_s = max(0.0, float(detailed_ab_df["OOF_Score"].min()) - 0.03)
    ax.set_xlim(min_s, min(1.0, float(detailed_ab_df["OOF_Score"].max()) + 0.025))
    for bar, s_val, d_val in zip(bars, detailed_ab_df["OOF_Score"], detailed_ab_df["Delta_Score"]):
        d_str = f" (+{d_val:.4f})" if d_val > 0 else ""
        ax.text(
            bar.get_width() + 0.002,
            bar.get_y() + bar.get_height() / 2,
            f"{s_val:.4f}{d_str}",
            va="center",
            fontsize=8.5,
            fontweight="bold",
        )
    plt.tight_layout()
    plt.savefig(fig_dir / "ablation_comparison.png", dpi=200)
    plt.close(fig)

    # 6. Plot: Venue Distribution Shift & Prior-Anchored Threshold Alignment
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x_idx = np.arange(len(venue_sum_df))
    w_bar = 0.26
    axes[0].bar(
        x_idx - w_bar,
        venue_sum_df["train_skip_rate_y_eq_1"] * 100,
        width=w_bar,
        label="Train Actual Skip Rate P(y=1) (%)",
        color="#2b83ba",
        edgecolor="black",
    )
    axes[0].bar(
        x_idx,
        venue_sum_df["oof_zero_rate"] * 100,
        width=w_bar,
        label="OOF Predicted Zero Rate (%)",
        color="#abdda4",
        edgecolor="black",
    )
    axes[0].bar(
        x_idx + w_bar,
        venue_sum_df["test_zero_rate"] * 100,
        width=w_bar,
        label="Test.csv Predicted Zero Rate (%)",
        color="#fdae61",
        edgecolor="black",
    )
    axes[0].set_xticks(x_idx)
    axes[0].set_xticklabels(venue_sum_df["venue"].str.upper())
    axes[0].set_ylabel("Zero-Priority Filter Rate (%)")
    axes[0].set_title("Prior-Anchored Zero-Rate Alignment Across Venues", fontsize=11, fontweight="bold")
    axes[0].legend(loc="upper right", fontsize=8.5)

    axes[1].plot(
        venue_sum_df["venue"].str.upper(),
        venue_sum_df["optimal_tau_v"],
        "o-",
        color="#d7191c",
        linewidth=2.5,
        markersize=8,
        label="Optimal Per-Venue Threshold (tau_v*)",
    )
    axes[1].plot(
        venue_sum_df["venue"].str.upper(),
        venue_sum_df["train_skip_rate_y_eq_1"],
        "s--",
        color="#2b83ba",
        linewidth=2.0,
        markersize=7,
        label="Empirical Train Skip Rate P(y=1 | v)",
    )
    axes[1].set_ylabel("Threshold / Probability Value")
    axes[1].set_title("Per-Venue Adaptive Thresholds tau_v* vs. Empirical Skip Priors", fontsize=11, fontweight="bold")
    axes[1].legend(loc="best", fontsize=9)
    plt.tight_layout()
    plt.savefig(fig_dir / "venue_distribution_and_thresholds.png", dpi=200)
    plt.close(fig)
    release_memory()


def run_train_cv() -> dict[str, Any]:
    """Run Local Cross-Validation and export all evaluation tables and figures."""
    config = load_all_configs()
    set_global_seed(int(config.get("project", {}).get("seed", 42)))
    logger = get_logger("co3029.train_cv")

    loader = DataLoader(config)
    train_df, test_df, _ = loader.load_all(save_processed=True)

    cv_engine = CrossValidationEngine(config)
    cv_results = cv_engine.run_cv(train_df, test_df)

    fig_dir = resolve_path(config.get("paths", {}).get("figures_dir", "reports/figures"))
    tbl_dir = resolve_path(config.get("paths", {}).get("tables_dir", "reports/tables"))
    export_cv_artifacts(cv_engine, cv_results, fig_dir, tbl_dir)

    logger.info("All CV metrics, ablation tables, and diagnostic plots saved successfully.")
    return {"cv_engine": cv_engine, "cv_results": cv_results}


if __name__ == "__main__":
    run_train_cv()
