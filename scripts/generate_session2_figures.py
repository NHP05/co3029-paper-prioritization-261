"""Generate 4 publication-grade 300-DPI figures for Session 2 in reports/figures/."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.utils.config import ProjectConfig, load_config
from src.utils.io_cleaner import clean_dataframe, load_raw_datasets
from src.features.doi_forensics import build_doi_forensic_features

# Global styling
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Segoe UI"],
        "axes.edgecolor": "#4A5568",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    }
)

_NAVY = "#1B365D"
_BLUE = "#2B6CB0"
_TEAL = "#2C7A7B"
_ORANGE = "#DD6B20"
_RED = "#C53030"
_GREEN = "#2F855A"
_GRAY = "#718096"
_GOLD = "#B7791F"

PUBLIC_BASELINE_SCORE = 0.60953
PRIOR_SUB_SCORE = 0.64833


def _resolve_baseline_064833_path(cfg: ProjectConfig) -> Path:
    candidates = [
        cfg.project_root / "submissions" / "submission_064833_baseline.csv",
        cfg.baseline_sub_path,
        cfg.project_root / "submission" / "submission_064833_baseline.csv",
    ]
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


def _resolve_s2_dir(cfg: ProjectConfig) -> Path:
    return getattr(cfg, "artifacts_s2_dir", cfg.project_root / "artifacts" / "session2")


def _resolve_s1_dir(cfg: ProjectConfig) -> Path:
    s1 = cfg.project_root / "artifacts" / "session1"
    return s1 if s1.exists() else cfg.artifacts_dir


def _resolve_figures_dir(cfg: ProjectConfig) -> Path:
    return getattr(cfg, "figures_dir", cfg.project_root / "reports" / "figures")


def _load_clean_and_doi(cfg: ProjectConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    s1_dir = _resolve_s1_dir(cfg)
    tr_p = s1_dir / "train_clean.parquet"
    te_p = s1_dir / "test_clean.parquet"
    doi_tr_p = s1_dir / "doi_forensics_train.parquet"
    doi_te_p = s1_dir / "doi_forensics_test.parquet"

    if tr_p.exists() and te_p.exists() and doi_tr_p.exists() and doi_te_p.exists():
        return (
            pd.read_parquet(tr_p),
            pd.read_parquet(te_p),
            pd.read_parquet(doi_tr_p),
            pd.read_parquet(doi_te_p),
        )

    tr_raw, te_raw, _ = load_raw_datasets(cfg)
    tr = clean_dataframe(tr_raw, is_train=True, id_threshold=cfg.id_threshold)
    te = clean_dataframe(te_raw, is_train=False, id_threshold=cfg.id_threshold)
    doi_tr, doi_te = build_doi_forensic_features(tr, te, cfg)
    return tr, te, doi_tr, doi_te


def generate_fig1(cfg: ProjectConfig, out_dir: Path) -> Path:
    """Fig 1: id<713 vs id>=713 vs Test venue composition & sub_venue worth-reading rates."""
    tr, te, doi_tr, doi_te = _load_clean_and_doi(cfg)
    tr_lt = tr[tr["is_ge_713"] == 0].copy()
    tr_ge = tr[tr["is_ge_713"] == 1].copy()

    venues = sorted(set(tr["venue"].unique()) | set(te["venue"].unique()))
    # Sort venues by test share descending
    te_counts = te["venue"].value_counts()
    venues = sorted(venues, key=lambda v: (-te_counts.get(v, 0), v))

    lt_share = [100.0 * (tr_lt["venue"] == v).mean() for v in venues]
    ge_share = [100.0 * (tr_ge["venue"] == v).mean() for v in venues]
    te_share = [100.0 * (te["venue"] == v).mean() for v in venues]

    # Sub-venue worth-reading rate on id >= 713
    ge_mask = tr["is_ge_713"] == 1
    sv_tr = doi_tr.loc[ge_mask, "sub_venue"].astype(str)
    sv_te = doi_te["sub_venue"].astype(str)
    y_worth_ge = (tr.loc[ge_mask, "Label"] > 1).astype(float)

    sv_rows = []
    for sv in sorted(set(sv_tr.unique()) | set(sv_te.unique())):
        m_tr = sv_tr == sv
        n_tr = int(m_tr.sum())
        n_te = int((sv_te == sv).sum())
        if n_tr + n_te < 2:
            continue
        worth_rate = 100.0 * float(y_worth_ge[m_tr].mean()) if n_tr > 0 else 0.0
        sv_rows.append({"sub_venue": sv, "n_tr": n_tr, "n_te": n_te, "worth_rate": worth_rate})
    sv_df = pd.DataFrame(sv_rows).sort_values(["worth_rate", "n_tr"], ascending=[True, True])
    overall_worth = 100.0 * float(y_worth_ge.mean())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.4), gridspec_kw={"width_ratios": [1.0, 1.15]})

    x = np.arange(len(venues))
    w = 0.26
    b1 = ax1.bar(x - w, lt_share, width=w, label=f"Train id < {cfg.id_threshold} (n={len(tr_lt)})", color=_GRAY, alpha=0.85)
    b2 = ax1.bar(x, ge_share, width=w, label=f"Train id >= {cfg.id_threshold} (n={len(tr_ge)})", color=_BLUE, alpha=0.92)
    b3 = ax1.bar(x + w, te_share, width=w, label=f"Test (n={len(te)})", color=_ORANGE, alpha=0.92)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h >= 3.0:
                ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels([v.upper() for v in venues], fontsize=10, fontweight="bold")
    ax1.set_ylabel("Share of Split (%)", fontsize=10.5, fontweight="bold")
    ax1.set_title("A. Venue Distribution Shift Across Regimes", fontsize=12, fontweight="bold", color=_NAVY, pad=10)
    ax1.set_ylim(0, max(lt_share + ge_share + te_share) * 1.24)
    ax1.legend(frameon=True, fontsize=9, loc="upper left")

    y_pos = np.arange(len(sv_df))
    colors = [
        _RED if r < 25.0 else (_ORANGE if r < 50.0 else (_TEAL if r < 70.0 else _GREEN))
        for r in sv_df["worth_rate"]
    ]
    bars_sv = ax2.barh(y_pos, sv_df["worth_rate"], color=colors, height=0.68, alpha=0.9)
    ax2.axvline(overall_worth, color=_NAVY, linestyle="--", linewidth=1.4, label=f"Overall id>={cfg.id_threshold} ({overall_worth:.1f}%)")

    for bar, (_, row) in zip(bars_sv, sv_df.iterrows()):
        val = float(row["worth_rate"])
        lbl = f"{val:.1f}%  (tr={int(row['n_tr'])}, te={int(row['n_te'])})"
        ax2.text(min(val + 1.2, 102.0), bar.get_y() + bar.get_height() / 2.0, lbl, va="center", ha="left", fontsize=8.0)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(sv_df["sub_venue"], fontsize=9)
    ax2.set_xlabel("Worth-Reading Rate P(Label > 1) in Train id >= 713 (%)", fontsize=10.5, fontweight="bold")
    ax2.set_title("B. Sub-Venue Worth-Reading Rate & Test Presence", fontsize=12, fontweight="bold", color=_NAVY, pad=10)
    ax2.set_xlim(0, 128)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.legend(frameon=True, fontsize=9, loc="lower right")

    fig.suptitle("Distribution Shift & DOI Sub-Venue Forensics", fontsize=14, fontweight="bold", color=_NAVY, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = out_dir / "fig1_distribution_shift_and_subvenues.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _load_model_summaries_and_oofs(cfg: ProjectConfig) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    s2_dir = _resolve_s2_dir(cfg)
    s1_dir = _resolve_s1_dir(cfg)
    final_dir = s2_dir / "models_final"
    models_dir = final_dir if final_dir.exists() else (s2_dir / "models")

    rows: list[dict[str, Any]] = []
    oof_mu_map: dict[str, np.ndarray] = {}

    if models_dir.exists():
        for json_path in sorted(models_dir.glob("*.json")):
            meta = json.loads(json_path.read_text(encoding="utf-8"))
            name = str(meta.get("name", json_path.stem))
            family = str(meta.get("family", "unknown"))
            m1 = meta.get("metrics_l1", {}) or {}
            m2 = meta.get("metrics_l2", {}) or {}
            rows.append(
                {
                    "name": name,
                    "family": family,
                    "kind": "model",
                    "mean_298": float(m1.get("mean_298", 0.0)),
                    "std_298": float(m1.get("std_298", 0.0)),
                    "p10_298": float(m1.get("p10_298", 0.0)),
                    "mean_Q": float(m1.get("mean_Q", 0.0)),
                    "mean_R": float(m1.get("mean_R", 0.0)),
                    "l2_mean_298": float(m2.get("mean_298", 0.0)),
                }
            )
            npz_path = models_dir / f"{json_path.stem}.npz"
            if npz_path.exists():
                with np.load(npz_path) as data:
                    if "oof_mu_gain_l1" in data:
                        oof_mu_map[name] = np.asarray(data["oof_mu_gain_l1"], dtype=np.float64)

    # Also include Session 1 dense baseline if not already in models
    s1_sum_path = s1_dir / "session1_summary.json"
    if s1_sum_path.exists():
        s1_sum = json.loads(s1_sum_path.read_text(encoding="utf-8"))
        l1_dense = s1_sum.get("layer1_all_pillars_dense", {})
        if l1_dense:
            rows.append(
                {
                    "name": "s1_dense_ordinal_baseline",
                    "family": "session1_ref",
                    "kind": "baseline",
                    "mean_298": float(l1_dense.get("mean_298", 0.0)),
                    "std_298": float(l1_dense.get("std_298", 0.0)),
                    "p10_298": float(l1_dense.get("p10_298", 0.0)),
                    "mean_Q": float(l1_dense.get("mean_Q", 0.0)),
                    "mean_R": float(l1_dense.get("mean_R", 0.0)),
                    "l2_mean_298": float(s1_sum.get("layer2_best", {}).get("mean_298", 0.0)),
                }
            )

    # Include Ensemble entries from ensemble_summary.json
    ens_path = s2_dir / "ensemble_summary.json"
    if ens_path.exists():
        ens = json.loads(ens_path.read_text(encoding="utf-8"))
        for key, label in (
            ("base_ensemble", "ensemble_base_7fam"),
            ("nested_primary", "ensemble_final_nested_cv"),
            ("nested_meta_primary", "ensemble_final_nested_cv"),
            ("full_primary", "ensemble_final_primary"),
            ("full_hedge", "ensemble_final_hedge"),
            ("nested_hedge", "ensemble_final_nested_hedge"),
            ("primary", "ensemble_final_primary"),
            ("hedge", "ensemble_final_hedge"),
        ):
            sub = ens.get(key)
            if isinstance(sub, dict) and "mean_298" in sub and not any(r["name"] == label for r in rows):
                l2_ens = ens.get("layer2_ensemble", {}) if "primary" in key else {}
                rows.append(
                    {
                        "name": label,
                        "family": "ensemble",
                        "kind": "ensemble",
                        "mean_298": float(sub.get("mean_298", 0.0)),
                        "std_298": float(sub.get("std_298", 0.0)),
                        "p10_298": float(sub.get("p10_298", 0.0)),
                        "mean_Q": float(sub.get("mean_Q", 0.0)),
                        "mean_R": float(sub.get("mean_R", 0.0)),
                        "l2_mean_298": float(sub.get("l2_mean_298", l2_ens.get("mean_298", 0.0))),
                    }
                )

    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = df.drop_duplicates(subset=["name"]).sort_values("mean_298", ascending=True).reset_index(drop=True)
    return df, oof_mu_map


def generate_fig2(cfg: ProjectConfig, out_dir: Path) -> Path:
    """Fig 2: Model + ensemble leaderboard (mean_298 +- std) & 7-family correlation heatmap."""
    s2_dir = _resolve_s2_dir(cfg)
    s1_dir = _resolve_s1_dir(cfg)
    lb_df, oof_mu_map = _load_model_summaries_and_oofs(cfg)

    oracle_cut = 0.7550
    s1_sum_path = s1_dir / "session1_summary.json"
    if s1_sum_path.exists():
        s1_sum = json.loads(s1_sum_path.read_text(encoding="utf-8"))
        oracle_cut = float(s1_sum.get("oracle_ceiling", {}).get("oracle_mean_298", 0.7550))

    corr_csv = s2_dir / "correlation_matrix_mu.csv"
    corr_df: pd.DataFrame | None = None
    if corr_csv.exists():
        corr_df = pd.read_csv(corr_csv, index_col=0)
    elif len(oof_mu_map) >= 2:
        corr_df = pd.DataFrame(oof_mu_map).corr(method="pearson")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 7.2), gridspec_kw={"width_ratios": [1.05, 1.0]})

    if len(lb_df) > 0:
        y_pos = np.arange(len(lb_df))
        colors = [
            _GREEN if k == "ensemble" else (_GRAY if k == "baseline" else _BLUE)
            for k in lb_df["kind"]
        ]
        ax1.barh(
            y_pos,
            lb_df["mean_298"],
            xerr=lb_df["std_298"],
            color=colors,
            alpha=0.9,
            height=0.68,
            error_kw={"ecolor": "#2D3748", "elinewidth": 1.0, "capsize": 2.5},
        )
        for idx, row in lb_df.iterrows():
            ax1.text(
                float(row["mean_298"]) + float(row["std_298"]) + 0.0025,
                idx,
                f"{row['mean_298']:.4f}",
                va="center",
                ha="left",
                fontsize=8.2,
                fontweight="bold" if row["kind"] == "ensemble" else "normal",
            )
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(lb_df["name"], fontsize=8.8)
        ax1.axvline(PUBLIC_BASELINE_SCORE, color=_RED, linestyle=":", linewidth=1.4, label=f"Kaggle Public Baseline ({PUBLIC_BASELINE_SCORE:.5f})")
        ax1.axvline(PRIOR_SUB_SCORE, color=_ORANGE, linestyle="--", linewidth=1.5, label=f"Prior Baseline Sub ({PRIOR_SUB_SCORE:.5f})")
        ax1.axvline(oracle_cut, color=_NAVY, linestyle="-.", linewidth=1.5, label=f"Oracle Cut Ceiling ({oracle_cut:.4f})")
        min_x = max(0.45, float(lb_df["mean_298"].min() - lb_df["std_298"].max() - 0.02))
        ax1.set_xlim(min_x, oracle_cut + 0.025)
        ax1.legend(loc="lower right", fontsize=8.3, frameon=True)
    else:
        ax1.text(0.5, 0.5, "Awaiting Session 2 models in artifacts/session2/models/", ha="center", va="center", fontsize=11)

    ax1.set_xlabel("Simulated 298-Split Score (mean +- std)", fontsize=10.5, fontweight="bold")
    ax1.set_title("A. Layer 1 Model & Ensemble Leaderboard", fontsize=12, fontweight="bold", color=_NAVY, pad=10)

    if corr_df is not None and len(corr_df) >= 2:
        # Shorten labels slightly if needed
        sns.heatmap(
            corr_df.astype(float),
            ax=ax2,
            annot=True,
            fmt=".2f",
            cmap="YlGnBu",
            vmin=0.45,
            vmax=1.0,
            square=True,
            cbar_kws={"shrink": 0.78, "label": "Pearson r (OOF mu_gain)"},
            annot_kws={"size": 7.2},
        )
        ax2.tick_params(axis="x", labelsize=8.0, rotation=45)
        ax2.tick_params(axis="y", labelsize=8.0, rotation=0)
    else:
        ax2.text(0.5, 0.5, "Awaiting correlation_matrix_mu.csv", ha="center", va="center", fontsize=11)

    ax2.set_title("B. Cross-Family OOF Prediction Correlation (mu_gain)", fontsize=12, fontweight="bold", color=_NAVY, pad=10)
    fig.suptitle("Session 2 Model Diversity, Leaderboard & Ensemble Gain", fontsize=14, fontweight="bold", color=_NAVY, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = out_dir / "fig2_model_leaderboard_and_corr_heatmap.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig3(cfg: ProjectConfig, out_dir: Path) -> Path:
    """Fig 3: Temperature scaling T sensitivity & Q/R/Harmonic Score cutoff tradeoff."""
    s2_dir = _resolve_s2_dir(cfg)
    cal_path = s2_dir / "calibration_curve.csv"
    cut_path = s2_dir / "cutoff_tradeoff.csv"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8))

    ens_path = s2_dir / "ensemble_summary.json"
    full_primary_score: float | None = None
    if ens_path.exists():
        ens_data = json.loads(ens_path.read_text(encoding="utf-8"))
        fp_sub = ens_data.get("full_primary", {})
        if isinstance(fp_sub, dict) and "mean_298" in fp_sub:
            full_primary_score = float(fp_sub["mean_298"])

    if cal_path.exists():
        cal_df = pd.read_csv(cal_path)
        t_col = "temperature" if "temperature" in cal_df.columns else cal_df.columns[0]
        score_col = "mean_298" if "mean_298" in cal_df.columns else ("score" if "score" in cal_df.columns else None)
        ll_col = "oof_logloss" if "oof_logloss" in cal_df.columns else ("logloss" if "logloss" in cal_df.columns else ("logloss_cal" if "logloss_cal" in cal_df.columns else None))

        t_vals = cal_df[t_col].to_numpy(dtype=float)
        if score_col:
            s_vals = cal_df[score_col].to_numpy(dtype=float)
            ax1.plot(t_vals, s_vals, marker="o", color=_BLUE, linewidth=2.2, label="Prob-Derived 298-Split Score")
            best_i = int(np.argmax(s_vals))
            ax1.scatter([t_vals[best_i]], [s_vals[best_i]], color=_TEAL, s=85, zorder=5, label=f"Peak Prob-Derived T={t_vals[best_i]:.2f} ({s_vals[best_i]:.4f})")
            if full_primary_score is not None:
                ax1.axhline(
                    full_primary_score,
                    color=_GREEN,
                    linestyle="--",
                    linewidth=1.5,
                    label=f"Primary override_decoupled ({full_primary_score:.4f})",
                )
            y_lo = min(float(np.min(s_vals)) - 0.012, 0.555)
            y_hi = max(float(np.max(s_vals)), full_primary_score or 0.0) + 0.012
            ax1.set_ylim(y_lo, y_hi)
            ax1.set_ylabel("Simulated 298-Split Score", fontsize=10.5, fontweight="bold", color=_BLUE)
        if ll_col:
            ax1_r = ax1.twinx()
            ax1_r.grid(False)
            ll_vals = cal_df[ll_col].to_numpy(dtype=float)
            ax1_r.plot(t_vals, ll_vals, marker="s", linestyle=":", color=_ORANGE, linewidth=2.0, label="OOF Calibrated LogLoss")
            best_ll = int(np.argmin(ll_vals))
            ax1_r.scatter([t_vals[best_ll]], [ll_vals[best_ll]], color=_RED, s=75, zorder=5, label=f"Min NLL T*={t_vals[best_ll]:.2f} ({ll_vals[best_ll]:.4f})")
            ax1_r.set_ylim(float(np.min(ll_vals)) - 0.04, float(np.max(ll_vals)) + 0.08)
            ax1_r.set_ylabel("OOF Multinomial NLL (LogLoss)", fontsize=10.5, fontweight="bold", color=_ORANGE)
            h1, l1 = ax1.get_legend_handles_labels()
            h2, l2 = ax1_r.get_legend_handles_labels()
            ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.55, 0.98), fontsize=8.0, frameon=True)
        else:
            ax1.legend(loc="best", fontsize=8.2, frameon=True)
        ax1.set_xlabel("Temperature Parameter T", fontsize=10.5, fontweight="bold")
    else:
        ax1.text(0.5, 0.5, "Awaiting calibration_curve.csv", ha="center", va="center", fontsize=11)

    ax1.set_title("A. Temperature Calibration Sensitivity (T)", fontsize=12, fontweight="bold", color=_NAVY, pad=10)

    if cut_path.exists():
        cut_df = pd.read_csv(cut_path)
        k_col = "kept_pct" if "kept_pct" in cut_df.columns else ("kept_frac" if "kept_frac" in cut_df.columns else cut_df.columns[0])
        k_vals = cut_df[k_col].to_numpy(dtype=float)
        if np.max(k_vals) <= 1.05:
            k_vals = k_vals * 100.0
        q_col = "mean_Q" if "mean_Q" in cut_df.columns else ("Q" if "Q" in cut_df.columns else "q")
        r_col = "mean_R" if "mean_R" in cut_df.columns else ("R" if "R" in cut_df.columns else "r")
        sc_col = "mean_298" if "mean_298" in cut_df.columns else ("score" if "score" in cut_df.columns else "Score")

        ax2.plot(k_vals, cut_df[q_col].to_numpy(dtype=float), marker="^", color=_TEAL, linewidth=1.9, label="Relevance (Q)")
        ax2.plot(k_vals, cut_df[r_col].to_numpy(dtype=float), marker="v", color=_ORANGE, linewidth=1.9, label="Coverage (R)")
        sc_arr = cut_df[sc_col].to_numpy(dtype=float)
        ax2.plot(k_vals, sc_arr, marker="o", color=_NAVY, linewidth=2.5, label="Harmonic Score 2QR/(Q+R)")

        opt_i = int(np.argmax(sc_arr))
        ax2.axvline(k_vals[opt_i], color=_GREEN, linestyle="--", linewidth=1.4, label=f"Peak Kept={k_vals[opt_i]:.1f}% (Score={sc_arr[opt_i]:.4f})")
        ax2.scatter([k_vals[opt_i]], [sc_arr[opt_i]], color=_GREEN, s=85, zorder=5)
        ax2.set_xlabel("Recommended Papers Kept (%)", fontsize=10.5, fontweight="bold")
        ax2.set_ylabel("Metric Value", fontsize=10.5, fontweight="bold")
        ax2.set_ylim(0.30, 1.03)
        ax2.legend(loc="best", fontsize=8.5, frameon=True)
    else:
        ax2.text(0.5, 0.5, "Awaiting cutoff_tradeoff.csv", ha="center", va="center", fontsize=11)

    ax2.set_title("B. Relevance (Q), Coverage (R) & Score vs. Kept %", fontsize=12, fontweight="bold", color=_NAVY, pad=10)
    fig.suptitle("Post-Processing Calibration & Bayes-Optimal Cutoff Tradeoff", fontsize=14, fontweight="bold", color=_NAVY, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = out_dir / "fig3_calibration_and_cutoff_tradeoff.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig4(cfg: ProjectConfig, out_dir: Path) -> Path:
    """Fig 4: Primary submission vs 0.64833 baseline forensics + spotlight fixes."""
    _, te, _, doi_te = _load_clean_and_doi(cfg)
    base_path = _resolve_baseline_064833_path(cfg)
    prim_path = getattr(cfg, "primary_sub_path", cfg.submissions_dir / "submission.csv")

    df = te[["id", "venue", "is_author_missing", "is_non_paper_header"]].copy()
    df["sub_venue"] = doi_te["sub_venue"].to_numpy()

    if base_path.exists():
        b_df = pd.read_csv(base_path).rename(columns={"priority": "prio_base"})
        df = df.merge(b_df[["id", "prio_base"]], on="id", how="left")
    else:
        df["prio_base"] = 0.0

    if prim_path.exists():
        p_df = pd.read_csv(prim_path).rename(columns={"priority": "prio_new"})
        df = df.merge(p_df[["id", "prio_new"]], on="id", how="left")
    else:
        df["prio_new"] = 0.0

    df["prio_base"] = df["prio_base"].fillna(0.0).astype(float)
    df["prio_new"] = df["prio_new"].fillna(0.0).astype(float)
    df["kept_base"] = (df["prio_base"] > 0.0).astype(float) * 100.0
    df["kept_new"] = (df["prio_new"] > 0.0).astype(float) * 100.0

    # Panel A: Kept % by venue + auth_missing slices
    slices: list[tuple[str, pd.Series]] = []
    for v in sorted(df["venue"].unique()):
        slices.append((v.upper(), df["venue"] == v))
    slices.append(("Auth=Present", df["is_author_missing"] == 0))
    slices.append(("Auth=Missing", df["is_author_missing"] == 1))
    if (df["sub_venue"] == "lmcs_in_lics").any():
        slices.append(("lmcs_in_lics", df["sub_venue"] == "lmcs_in_lics"))

    s_labels, base_pcts, new_pcts = [], [], []
    for lbl, mask in slices:
        s_labels.append(f"{lbl}\n(n={int(mask.sum())})")
        base_pcts.append(float(df.loc[mask, "kept_base"].mean()))
        new_pcts.append(float(df.loc[mask, "kept_new"].mean()))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 6.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    x = np.arange(len(s_labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, base_pcts, width=w, color=_GRAY, alpha=0.85, label="0.64833 Baseline")
    b2 = ax1.bar(x + w / 2, new_pcts, width=w, color=_BLUE, alpha=0.92, label="Session 2 Primary")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 1.0, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.8)

    ax1.set_xticks(x)
    ax1.set_xticklabels(s_labels, fontsize=8.8)
    ax1.set_ylabel("Recommended Kept Rate (%)", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, 114)
    ax1.set_title("A. Kept % by Venue, Missing Author & lmcs_in_lics", fontsize=12, fontweight="bold", color=_NAVY, pad=10)
    ax1.legend(loc="upper right", fontsize=9, frameon=True)

    # Panel B: Forensic rescue tail & spotlight IDs (1372, 1626, plus sorted tail of 0 < prio < 1.5 in baseline)
    rescue_mask = (df["prio_base"] > 0.0) & (df["prio_base"] < 1.5)
    rescue_ids = df.loc[rescue_mask].sort_values("prio_base")["id"].tolist()
    spot_ids = [1372, 1626]
    show_ids = list(dict.fromkeys(spot_ids + rescue_ids[:12]))
    sub_b = df[df["id"].isin(show_ids)].copy()
    sub_b["sort_key"] = sub_b["id"].apply(lambda i: (0 if i in spot_ids else 1, float(df.loc[df["id"] == i, "prio_base"].iloc[0])))
    sub_b = sub_b.sort_values("sort_key")

    y_b = np.arange(len(sub_b))
    h_b = 0.36
    ax2.barh(y_b - h_b / 2, sub_b["prio_base"], height=h_b, color=_GRAY, alpha=0.85, label="0.64833 Baseline")
    ax2.barh(y_b + h_b / 2, sub_b["prio_new"], height=h_b, color=_TEAL, alpha=0.92, label="Session 2 Primary")

    y_lbls = [
        f"ID {int(r.id)} ({r.venue}/{r.sub_venue})"
        + (" [SPOT]" if int(r.id) in spot_ids else " [Tail]")
        for r in sub_b.itertuples(index=False)
    ]
    ax2.set_yticks(y_b)
    ax2.set_yticklabels(y_lbls, fontsize=8.2)
    ax2.invert_yaxis()
    ax2.set_xlabel("Assigned Priority ([0, 10])", fontsize=10.5, fontweight="bold")
    ax2.set_title("B. Forensic Spotlight (ID 1372, 1626) & 0.0864-Step Tail Removal", fontsize=12, fontweight="bold", color=_NAVY, pad=10)
    ax2.legend(loc="lower right", fontsize=9, frameon=True)

    fig.suptitle("Submission Forensics: Session 2 Primary vs. 0.64833 Baseline", fontsize=14, fontweight="bold", color=_NAVY, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = out_dir / "fig4_submission_vs_064833_forensics.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_session2_figures(cfg: ProjectConfig | None = None, out_dir: Path | None = None) -> list[Path]:
    """Generate all 4 Session 2 300-DPI PNG figures."""
    cfg = cfg or load_config()
    fig_dir = out_dir or _resolve_figures_dir(cfg)
    fig_dir.mkdir(parents=True, exist_ok=True)
    return [
        generate_fig1(cfg, fig_dir),
        generate_fig2(cfg, fig_dir),
        generate_fig3(cfg, fig_dir),
        generate_fig4(cfg, fig_dir),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Session 2 300-DPI PNG figures.")
    parser.add_argument("--config", type=str, default=None, help="YAML config path.")
    parser.add_argument("--out-dir", type=str, default=None, help="Output figures directory.")
    args = parser.parse_args(argv)

    cfg_path = args.config
    if cfg_path is None:
        cand = _PROJECT_ROOT / "configs" / "session2.yaml"
        if cand.exists():
            cfg_path = str(cand)
    cfg = load_config(cfg_path)
    paths = generate_all_session2_figures(cfg=cfg, out_dir=Path(args.out_dir) if args.out_dir else None)
    for p in paths:
        print(f"Generated figure: {p} ({p.stat().st_size / 1024.0:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
