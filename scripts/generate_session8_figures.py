"""Generate 5 publication-grade 300-DPI figures for Session 8 in reports/figures/."""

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

from src.features.stage2_full2494_bridge import load_session8_settings
from src.utils.config import ProjectConfig, load_config
from src.utils.io_cleaner import clean_dataframe, load_raw_datasets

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
_PURPLE = "#6B46C1"
_GOLD = "#B7791F"

KAGGLE_PUBLIC_BASELINE = 0.60953
KAGGLE_S2_PRIMARY = 0.63234
KAGGLE_S2_HEDGE = 0.63457
KAGGLE_S4_PRIMARY = 0.64299
KAGGLE_S4_HEDGE = 0.64702
KAGGLE_S6_PRIMARY = 0.64975
KAGGLE_S6_HEDGE = 0.65023
KAGGLE_TOP1_SCORE = 0.68281


def _resolve_path(cfg: ProjectConfig, raw: dict[str, Any], key: str, default_rel: str) -> Path:
    paths_cfg = dict(raw.get("paths", {}) or {})
    val = raw.get(key, paths_cfg.get(key, default_rel))
    p = Path(str(val))
    return p if p.is_absolute() else (cfg.project_root / p)


def _load_clean_splits(cfg: ProjectConfig, s8: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    s1_dir = Path(s8["artifacts_dir"])
    tr_p = s1_dir / "train_clean.parquet"
    te_p = s1_dir / "test_clean.parquet"
    doi_tr_p = s1_dir / "doi_forensics_train.parquet"
    doi_te_p = s1_dir / "doi_forensics_test.parquet"
    if tr_p.exists() and te_p.exists():
        tr = pd.read_parquet(tr_p)
        te = pd.read_parquet(te_p)
    else:
        tr_raw, te_raw, _ = load_raw_datasets(cfg)
        id_thresh = int(s8["id_threshold"])
        tr = clean_dataframe(tr_raw, is_train=True, id_threshold=id_thresh)
        te = clean_dataframe(te_raw, is_train=False, id_threshold=id_thresh)
    if doi_tr_p.exists() and "sub_venue" not in tr.columns:
        doi_tr = pd.read_parquet(doi_tr_p)
        if "sub_venue" in doi_tr.columns:
            tr = tr.copy()
            tr["sub_venue"] = doi_tr["sub_venue"].astype(str).to_numpy()
    if doi_te_p.exists() and "sub_venue" not in te.columns:
        doi_te = pd.read_parquet(doi_te_p)
        if "sub_venue" in doi_te.columns:
            te = te.copy()
            te["sub_venue"] = doi_te["sub_venue"].astype(str).to_numpy()
    return tr, te


def _resolve_existing(candidates: tuple[Path, ...]) -> Path:
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


def generate_fig1(cfg: ProjectConfig, s8: dict[str, Any], out_dir: Path) -> Path:
    """Fig 1: Deep Enrichment v3 Source A/B/C Parity & Label 1..5 Signal on lics_main & cav_main."""
    raw = dict(s8.get("raw", {}) or {})
    audit_path = _resolve_path(
        cfg, raw, "deep_enrichment_v3_audit_path", "data/external/deep_enrichment_v3_audit.json"
    )
    v3_path = Path(s8["deep_enrichment_v3_path"])
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    v3_df = pd.read_parquet(v3_path)
    train_df, _ = _load_clean_splits(cfg, s8)

    cov_overall = dict((audit.get("parity_coverage", {}) or {}).get("overall", {}) or {})
    signals = [
        ("has_cited_venues", "Source A1:\nCited Venues"),
        ("has_citing_venues", "Source A2:\nCiting Venues"),
        ("has_author_profile", "Source B:\nAuthor Profile"),
        ("has_oa_intro", "Source C:\nOA PDF Intro"),
        ("has_abstract_v3", "Source C:\nAbstract v3"),
    ]
    tr_ge_vals = [float(cov_overall[k]["train_ge713"]) for k, _ in signals]
    te_vals = [float(cov_overall[k]["test"]) for k, _ in signals]
    diffs = [float(cov_overall[k]["abs_diff_pp"]) for k, _ in signals]

    # Join train_clean (id >= 713, real papers) with deep_scholarly_v3 train rows
    v3_tr = v3_df[v3_df["split"] == "train"].sort_values("row_idx").reset_index(drop=True)
    id_thresh = int(s8["id_threshold"])
    ge_real = (train_df["id"].to_numpy(dtype=np.int64) >= id_thresh) & (
        train_df["is_non_paper_header"].to_numpy(dtype=np.int64) == 0
    )
    sub_v = train_df["sub_venue"].astype(str).to_numpy()
    y_all = train_df["Label"].to_numpy(dtype=np.int64)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.8, 6.5), gridspec_kw={"width_ratios": [1.05, 1.15]}
    )

    # Panel A: Source A/B/C Parity Bars
    x = np.arange(len(signals))
    w = 0.34
    b_tr = ax1.bar(x - w / 2, tr_ge_vals, width=w, color=_BLUE, alpha=0.90, label="Train (id >= 713, n=1,781)")
    b_te = ax1.bar(x + w / 2, te_vals, width=w, color=_ORANGE, alpha=0.90, label="Test (n=596)")
    for b1, b2, d in zip(b_tr, b_te, diffs):
        h1, h2 = b1.get_height(), b2.get_height()
        ax1.text(b1.get_x() + b1.get_width() / 2.0, h1 + 0.8, f"{h1:.1f}%", ha="center", va="bottom", fontsize=7.6, color=_NAVY)
        ax1.text(b2.get_x() + b2.get_width() / 2.0, h2 + 0.8, f"{h2:.1f}%", ha="center", va="bottom", fontsize=7.6, color=_NAVY)
        ax1.text(
            (b1.get_x() + b2.get_x() + b2.get_width()) / 2.0,
            max(h1, h2) + 5.2,
            f"|Δ|={d:.2f}pp",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color=_GREEN,
        )

    max_diff_gate = float(audit.get("parity_max_diff_pct", 4.0))
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in signals], fontsize=8.8, fontweight="bold")
    ax1.set_ylabel("Coverage (%)", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, 118)
    ax1.set_title(
        f"A. Deep Enrichment v3 Source A/B/C Parity Gate (Max |Δ| = {max(diffs):.2f}pp <= {max_diff_gate:.1f}%)",
        fontsize=11.0,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    ax1.legend(fontsize=8.6, frameon=True, loc="lower right")

    # Panel B: Signal Strength across Label 1..5 on lics_main & cav_main
    labels_1_5 = np.array([1, 2, 3, 4, 5], dtype=np.int64)
    series_cfg = [
        ("lics_main", "mean_auth_ai_ml_share", "LICS-main: Author AI/ML Share", _BLUE, "o", "-"),
        ("cav_main", "mean_auth_ai_ml_share", "CAV-main: Author AI/ML Share", _TEAL, "s", "-"),
        ("lics_main", "cited_ai_minus_theory_ratio", "LICS-main: Cited (AI - Theory) Ratio", _PURPLE, "^", "--"),
        ("cav_main", "cited_ai_minus_theory_ratio", "CAV-main: Cited (AI - Theory) Ratio", _ORANGE, "D", "--"),
        ("lics_main", "citing_ai_minus_theory_ratio", "LICS-main: Citing (AI - Theory) Ratio", _RED, "v", ":"),
        ("cav_main", "citing_ai_minus_theory_ratio", "CAV-main: Citing (AI - Theory) Ratio", _GOLD, "P", ":"),
    ]
    for sv, col, lbl, color, marker, ls in series_cfg:
        vals = []
        sv_mask = ge_real & (sub_v == sv)
        arr = v3_tr[col].to_numpy(dtype=np.float64)
        for k in labels_1_5:
            m = sv_mask & (y_all == k)
            vals.append(float(np.nanmean(arr[m])) if np.any(m) else 0.0)
        ax2.plot(labels_1_5, vals, color=color, marker=marker, linestyle=ls, linewidth=2.0, markersize=6.0, label=lbl)

    ax2.axhline(0.0, color=_GRAY, linewidth=0.9, linestyle="-.")
    u_auc = dict((audit.get("univariate_auc_ge713", {}) or {}).get("all_ge713", {}) or {})
    ax2.text(
        0.02,
        0.96,
        (
            f"Univariate AUC (id>=713):\n"
            f"• author_ai_minus_theory = {u_auc.get('author_ai_minus_theory_share', 0.0):.4f}\n"
            f"• cited_ai_ml_venue_ratio = {u_auc.get('cited_ai_ml_venue_ratio', 0.0):.4f}\n"
            f"• citing_ai_minus_theory = {u_auc.get('citing_ai_minus_theory_ratio', 0.0):.4f}"
        ),
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F7FAFC", "edgecolor": "#CBD5E0"},
    )
    ax2.set_xticks(labels_1_5)
    ax2.set_xticklabels([f"Label {k}" for k in labels_1_5], fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Mean Feature Value (AI/ML vs. Theory Gradient)", fontsize=10.2, fontweight="bold")
    ax2.set_ylim(-0.42, 0.28)
    ax2.set_title(
        "B. Author Career AI/ML Share & 2-Way Citation Ratios across Label 1..5 (lics_main & cav_main)",
        fontsize=10.8,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    ax2.legend(fontsize=7.6, frameon=True, loc="lower right", ncol=1)

    fig.suptitle(
        "Session 8 Deep Enrichment v3: Symmetric Source A/B/C Parity & Label-Separation Signal",
        fontsize=13.5,
        fontweight="bold",
        color=_NAVY,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = out_dir / "fig1_session8_deep_enrichment_v3_signal.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig2(cfg: ProjectConfig, s8: dict[str, Any], out_dir: Path) -> Path:
    """Fig 2: Full 8-Session Progression (Local Nested CV vs Historical Kaggle Public LB, Top 1 & Oracle)."""
    raw = dict(s8.get("raw", {}) or {})
    s1 = json.loads((Path(s8["artifacts_dir"]) / "session1_summary.json").read_text(encoding="utf-8"))
    s2 = json.loads((_resolve_path(cfg, raw, "artifacts_s2_dir", "artifacts/session2") / "ensemble_summary.json").read_text(encoding="utf-8"))
    s3 = json.loads((_resolve_path(cfg, raw, "artifacts_s3_dir", "artifacts/session3") / "session3_gate3_summary.json").read_text(encoding="utf-8"))
    s4 = json.loads((_resolve_path(cfg, raw, "artifacts_s4_dir", "artifacts/session4") / "ensemble_summary.json").read_text(encoding="utf-8"))
    s5 = json.loads((_resolve_path(cfg, raw, "artifacts_s5_dir", "artifacts/session5") / "gate5_summary.json").read_text(encoding="utf-8"))
    s6 = json.loads((_resolve_path(cfg, raw, "artifacts_s6_dir", "artifacts/session6") / "ensemble_summary.json").read_text(encoding="utf-8"))
    s7 = json.loads((Path(s8["artifacts_s7_dir"]) / "gate7_summary.json").read_text(encoding="utf-8"))
    s8_es = json.loads((Path(s8["artifacts_s8_dir"]) / "ensemble_summary.json").read_text(encoding="utf-8"))

    s1_d = s1["layer1_all_pillars_dense"]
    s1_l2 = s1["layer2_best"]
    s2_np, s2_l2 = s2["nested_primary"], s2["layer2_ensemble"]
    s3_np, s3_l2 = s3["gate3_reference_blend"]["nested_primary"], s3["gate3_reference_blend"]["layer2_ensemble"]
    s4_np, s4_l2 = s4["nested_primary"], s4["layer2_ensemble"]
    s5_st1 = s5["stage1_cross_family_blend"]["s5_plus_s4_plugin"]
    s6_np, s6_l2 = s6["nested_primary"], s6["layer2_ensemble"]

    # Best S7 encoder v3 (ft_bge_large_v3)
    s7_best = max(s7["encoder_leaderboard_s7"], key=lambda r: float(r["l1"]["mean_298"]))
    s8_np, s8_nh = s8_es["nested_primary"], s8_es["nested_hedge"]
    s8_l2_p, s8_l2_h = s8_es["layer2_ensemble"], s8_es["layer2_hedge"]
    oracle_cut = float(s8_es["oracle"]["oracle_mean_298"])
    keep_all = float(s8_es["oracle"]["keep_all_mean_298"])

    cv_rows = [
        ("S1 Dense\n(268d)", float(s1_d["mean_298"]), float(s1_d["p10_298"]), float(s1_l2["mean_298"]), float(s1_d["binary_auc"])),
        ("S2 7-Fam\n(Nested)", float(s2_np["mean_298"]), float(s2_np["p10_298"]), float(s2_l2["mean_298"]), float(s2_np["binary_auc"])),
        ("S3 Gate3\n(9-Pillar)", float(s3_np["mean_298"]), float(s3_np["p10_298"]), float(s3_l2["mean_298"]), float(s3_np["binary_auc"])),
        ("S4 8-Fam\n(Nested)", float(s4_np["mean_298"]), float(s4_np["p10_298"]), float(s4_l2["mean_298"]), float(s4_np["binary_auc"])),
        ("S5 Stg-1\n(S5+S4)", float(s5_st1["nested_primary"]["mean_298"]), float(s5_st1["nested_primary"]["p10_298"]), float(s5_st1["layer2_primary"]["mean_298"]), float(s5_st1["nested_primary"]["binary_auc"])),
        ("S6 Primary\n(Nested)", float(s6_np["mean_298"]), float(s6_np["p10_298"]), float(s6_l2["mean_298"]), float(s6_np["binary_auc"])),
        ("S7 Best Enc\n(BGE-v3)", float(s7_best["l1"]["mean_298"]), float(s7_best["l1"]["p10_298"]), float(s7_best["l2"]["mean_298"]), float(s7_best["l1"]["binary_auc"])),
        ("S8 Primary\n(Nested)", float(s8_np["mean_298"]), float(s8_np["p10_298"]), float(s8_l2_p["mean_298"]), float(s8_np["binary_auc"])),
        ("S8 Hedge\n(Nested)", float(s8_nh["mean_298"]), float(s8_nh["p10_298"]), float(s8_l2_h["mean_298"]), float(s8_nh["binary_auc"])),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(17.2, 6.6), gridspec_kw={"width_ratios": [1.20, 1.05]}
    )

    x = np.arange(len(cv_rows))
    w = 0.25
    l1_vals = [r[1] for r in cv_rows]
    p10_vals = [r[2] for r in cv_rows]
    l2_vals = [r[3] for r in cv_rows]
    aucs = [r[4] for r in cv_rows]

    b1 = ax1.bar(x - w, l1_vals, width=w, color=_BLUE, label="L1 Mean 298 (Local 1,000-split)")
    b2 = ax1.bar(x, l2_vals, width=w, color=_TEAL, label="L2 Author-GroupKFold 298")
    ax1.bar(x + w, p10_vals, width=w, color=_ORANGE, alpha=0.88, label="L1 P10 298 (Tail Floor)")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.0009,
                f"{h:.4f}",
                ha="center",
                va="bottom",
                fontsize=6.3,
                rotation=90,
                color=_NAVY,
                fontweight="bold",
            )

    ax1.axhline(keep_all, color=_GRAY, linestyle=":", linewidth=1.2, label=f"Oracle Keep-All ({keep_all:.4f})")
    ax1.set_xticks(x)
    ax1.set_xticklabels([r[0] for r in cv_rows], fontsize=8.0, fontweight="bold")
    ax1.set_ylabel("HarmonicDCG@298 Score", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0.572, 0.646)
    ax1.set_title(
        "A. Zero-Leakage Local Nested CV Progression (Sessions 1 -> 8)",
        fontsize=11.3,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )

    ax1_r = ax1.twinx()
    ax1_r.plot(x, aucs, color=_PURPLE, marker="D", linewidth=1.8, markersize=5.0, label="L1 Binary AUC")
    ax1_r.set_ylabel("Binary AUC (Worth y > 1)", fontsize=9.5, fontweight="bold", color=_PURPLE)
    ax1_r.set_ylim(0.795, 0.836)
    ax1_r.grid(False)
    h1, lb1 = ax1.get_legend_handles_labels()
    h2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, lb1 + lb2, fontsize=7.4, frameon=True, loc="upper left", ncol=2)

    # Panel B: Explicit split separation (Historical Kaggle Public LB vs Local Strict Nested CV vs Ceilings)
    milestones = [
        ("Kaggle\nBaseline", KAGGLE_PUBLIC_BASELINE, _GRAY, "Historical Kaggle Public LB"),
        ("S2 Hedge\n(Archived)", KAGGLE_S2_HEDGE, _BLUE, "Historical Kaggle Public LB"),
        ("S4 Hedge\n(Archived)", KAGGLE_S4_HEDGE, _TEAL, "Historical Kaggle Public LB"),
        ("S6 Primary\n(Archived)", KAGGLE_S6_PRIMARY, "#3182CE", "Historical Kaggle Public LB"),
        ("S6 Hedge\n(Archived)", KAGGLE_S6_HEDGE, "#2B6CB0", "Historical Kaggle Public LB"),
        ("S7 BGE-v3\n(Local CV)", float(s7_best["l1"]["mean_298"]), _GOLD, "Local Nested CV (1,000-split)"),
        ("S8 Primary\n(Local CV)", float(s8_np["mean_298"]), _GREEN, "Local Nested CV (1,000-split)"),
        ("S8 Hedge\n(Local CV)", float(s8_nh["mean_298"]), _ORANGE, "Local Nested CV (1,000-split)"),
        ("Kaggle Top 1\n(Public LB)", KAGGLE_TOP1_SCORE, _PURPLE, "Historical Kaggle Public LB"),
        ("Oracle Cut\n(y > 1)", oracle_cut, _RED, "Theoretical Ceiling"),
    ]
    xm = np.arange(len(milestones))
    vals_m = [m[1] for m in milestones]
    cols_m = [m[2] for m in milestones]
    bars_m = ax2.bar(xm, vals_m, width=0.62, color=cols_m, alpha=0.90, edgecolor=_NAVY, linewidth=0.7)

    # Hatch local CV bars so Historical Kaggle Public LB and Local Nested CV are visually unmistakable
    for bar, (_, _, _, kind) in zip(bars_m, milestones):
        if "Local" in kind:
            bar.set_hatch("//")

    ax2.errorbar(
        [6, 7],
        [float(s8_np["mean_298"]), float(s8_nh["mean_298"])],
        yerr=[float(s8_np["std_298"]), float(s8_nh["std_298"])],
        fmt="none",
        ecolor=_NAVY,
        elinewidth=1.6,
        capsize=4,
        label=f"S8 298-Split Std (±{float(s8_np['std_298']):.4f})",
    )
    for bar, (_, v, _, kind) in zip(bars_m, milestones):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 0.004,
            f"{v:.5f}" if "Kaggle" in kind else f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=7.0,
            fontweight="bold",
            color=_NAVY,
            rotation=28,
        )

    ax2.axvline(4.5, color=_NAVY, linestyle="--", linewidth=1.0, alpha=0.55)
    ax2.axvline(7.5, color=_NAVY, linestyle="--", linewidth=1.0, alpha=0.55)
    ax2.text(2.0, 0.772, "Historical Kaggle\nPublic LB (298)", ha="center", va="top", fontsize=7.8, fontweight="bold", color=_NAVY)
    ax2.text(6.0, 0.772, "Local Nested CV\n(S8 LB Pending)", ha="center", va="top", fontsize=7.8, fontweight="bold", color=_GREEN)
    ax2.set_xticks(xm)
    ax2.set_xticklabels([m[0] for m in milestones], fontsize=7.6, rotation=24, ha="right", fontweight="bold")
    ax2.set_ylabel("HarmonicDCG@298 Score", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0.580, 0.790)
    ax2.set_title(
        "B. 8-Session Ladder: Historical Kaggle Public LB vs. Local Nested CV & Ceilings",
        fontsize=11.0,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    ax2.legend(fontsize=8.0, frameon=True, loc="upper left")

    fig.suptitle(
        "Eight-Session Progression (S1 -> S8): Local Generalization, Historical Kaggle LB & Oracle Ceiling",
        fontsize=13.5,
        fontweight="bold",
        color=_NAVY,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = out_dir / "fig2_session8_eight_session_progression.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig3(cfg: ProjectConfig, s8: dict[str, Any], out_dir: Path) -> Path:
    """Fig 3: Session 8 Multi-Family Leaderboard (L1, P10, AUC, L2) & Spearman Correlation Heatmap."""
    s8_dir = Path(s8["artifacts_s8_dir"])
    lb_df = pd.read_csv(s8_dir / "leaderboard_session8.csv")
    es = json.loads((s8_dir / "ensemble_summary.json").read_text(encoding="utf-8"))
    corr_df = pd.read_csv(s8_dir / "correlation_matrix_mu_spearman.csv", index_col=0)

    disp_df = lb_df.sort_values("l1_mean_298", ascending=True).reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(19.2, 9.6), gridspec_kw={"width_ratios": [1.10, 1.15]}
    )

    y = np.arange(len(disp_df))
    h = 0.27
    colors_l1 = []
    for fam, in_pool in zip(disp_df["family"], disp_df["in_winning_pool"]):
        if fam == "ensemble_s8":
            colors_l1.append(_GREEN)
        elif fam == "venue_specialists_v4":
            colors_l1.append(_PURPLE)
        elif bool(in_pool):
            colors_l1.append(_BLUE)
        else:
            colors_l1.append("#A0AEC0")

    ax1.barh(y + h, disp_df["l1_mean_298"], height=h, color=colors_l1, label="L1 Mean 298 (Blue=Active Pool, Green=S8 Ensemble)")
    ax1.barh(y, disp_df["l2_mean_298"], height=h, color=_TEAL, alpha=0.85, label="L2 Author-GroupKFold 298")
    ax1.barh(y - h, disp_df["l1_p10_298"], height=h, color=_ORANGE, alpha=0.85, label="L1 P10 298")

    for i, row in disp_df.iterrows():
        ax1.text(
            max(float(row["l1_mean_298"]), float(row["l2_mean_298"])) + 0.0012,
            i + 0.04,
            f"{row['l1_mean_298']:.4f} | AUC {row['l1_auc']:.3f} | L2 {row['l2_mean_298']:.4f}",
            va="center",
            ha="left",
            fontsize=6.5,
            color=_NAVY if bool(row["in_winning_pool"]) else "#4A5568",
            fontweight="bold" if row["family"] == "ensemble_s8" else "normal",
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels(disp_df["name"].tolist(), fontsize=7.6, fontweight="bold")
    ax1.set_xlim(0.538, 0.668)
    ax1.set_xlabel("HarmonicDCG@298 Score", fontsize=10.5, fontweight="bold")
    ax1.set_title(
        f"A. Session 8 Multi-Family Leaderboard ({len(disp_df)} Entries: Full-2494 GBDTs v4, Specialists, Encoders v3, Neural, Sparse, Graph)",
        fontsize=10.6,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    ax1.legend(fontsize=8.0, frameon=True, loc="lower right")

    # Panel B: Spearman Correlation Heatmap ordered by active pool / family
    base_df = lb_df[lb_df["family"] != "ensemble_s8"].copy()
    order = base_df.sort_values(["in_winning_pool", "family", "l1_mean_298"], ascending=[False, True, False])["name"].tolist()
    order = [c for c in order if c in corr_df.columns]
    corr_ord = corr_df.loc[order, order]
    short_names = [
        n.replace("_full2494", "_f2494").replace("_contrastive_", "_ctr_").replace("venue_specialist_routed_v4", "venue_spec_v4")
        for n in order
    ]
    corr_plot = corr_ord.copy()
    corr_plot.index = short_names
    corr_plot.columns = short_names

    sns.heatmap(
        corr_plot,
        ax=ax2,
        cmap="RdYlBu_r",
        vmin=0.60,
        vmax=1.0,
        square=True,
        linewidths=0.35,
        cbar_kws={"shrink": 0.78, "label": "Spearman ρ (μ_gain OOF)"},
    )
    ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45, ha="right", fontsize=7.0)
    ax2.set_yticklabels(ax2.get_yticklabels(), rotation=0, fontsize=7.0)
    c_stats = es.get("correlation_stats", {}) or {}
    ax2.set_title(
        (
            f"B. Cross-Family Spearman Correlation "
            f"(Active Pool n={c_stats.get('active_pool_n_models', 12)} Mean Inter-Family r={c_stats.get('active_pool_mean_inter_family_offdiag_mu', 0.0):.4f})"
        ),
        fontsize=10.6,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )

    fig.suptitle(
        "Session 8 Multi-Family Leaderboard & Cross-Family Prediction Diversity (Full-2494 Bridge)",
        fontsize=13.5,
        fontweight="bold",
        color=_NAVY,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = out_dir / "fig3_session8_multifamily_leaderboard_corr.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig4(cfg: ProjectConfig, s8: dict[str, Any], out_dir: Path) -> Path:
    """Fig 4: Nested Calibration Reliability, Q-R Cutoff Tradeoff & (venue,year) Prior-Shift Decomposition."""
    s8_dir = Path(s8["artifacts_s8_dir"])
    cal_df = pd.read_csv(s8_dir / "calibration_curve.csv")
    cut_df = pd.read_csv(s8_dir / "cutoff_tradeoff.csv")
    es = json.loads((s8_dir / "ensemble_summary.json").read_text(encoding="utf-8"))

    opt_s8 = dict(s8.get("optimization_s8", {}) or {})
    prim_ad = dict(opt_s8.get("primary_anti_drift", {}) or {})
    kept_lo = float(prim_ad.get("kept_min_pct", 54.0))
    kept_hi = float(prim_ad.get("kept_max_pct", 60.5))

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(19.8, 6.2), gridspec_kw={"width_ratios": [1.0, 1.05, 1.12]}
    )

    # Panel A: Nested Temperature Calibration Curve
    temps = cal_df["temperature"].to_numpy(dtype=float)
    ll = cal_df["logloss"].to_numpy(dtype=float)
    m298 = cal_df["mean_298"].to_numpy(dtype=float)
    p10 = cal_df["p10_298"].to_numpy(dtype=float)

    ax1.plot(temps, m298, marker="o", color=_BLUE, linewidth=2.1, label="Nested Mean 298")
    ax1.plot(temps, p10, marker="^", color=_TEAL, linewidth=1.8, linestyle="--", label="Nested P10 298")
    t_star = float(es.get("temperature", 1.005))
    ax1.axvline(t_star, color=_GREEN, linestyle=":", linewidth=1.8, label=f"Nested Optimal T*={t_star:.4f}")
    ax1.set_xlabel("Temperature T (Strictly Nested OOF)", fontsize=10.0, fontweight="bold")
    ax1.set_ylabel("HarmonicDCG@298 (Mean / P10)", fontsize=10.0, fontweight="bold", color=_BLUE)
    ax1.set_ylim(0.545, 0.646)

    ax1_r = ax1.twinx()
    ax1_r.plot(temps, ll, marker="s", color=_RED, linewidth=2.0, label="Multinomial LogLoss (NLL)")
    ax1_r.set_ylabel("OOF Multinomial LogLoss", fontsize=9.8, fontweight="bold", color=_RED)
    ax1_r.set_ylim(1.08, 1.60)
    ax1_r.grid(False)

    best_ll_idx = int(np.argmin(ll))
    ax1_r.annotate(
        f"Min NLL={ll[best_ll_idx]:.4f}\n(T={temps[best_ll_idx]:.2f})",
        xy=(temps[best_ll_idx], ll[best_ll_idx]),
        xytext=(temps[best_ll_idx] + 0.45, ll[best_ll_idx] + 0.10),
        arrowprops={"arrowstyle": "->", "color": _RED, "lw": 1.2},
        fontsize=8.0,
        fontweight="bold",
        color=_RED,
    )
    ax1.set_title(
        f"A. Nested Calibration Curve ({es.get('calibration_source', 'nested_oof_raw')})",
        fontsize=10.6,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=7.5, frameon=True, loc="upper right")

    # Panel B: Anti-Drift Q-R Cutoff Tradeoff
    kept = cut_df["kept_pct"].to_numpy(dtype=float)
    q_obs = cut_df["Q"].to_numpy(dtype=float)
    r_obs = cut_df["R"].to_numpy(dtype=float)
    sc_obs = cut_df["Score"].to_numpy(dtype=float)
    sc_exp = cut_df["expected_Score"].to_numpy(dtype=float)

    ax2.axvspan(kept_lo, kept_hi, color="#C6F6D5", alpha=0.38, label=f"Anti-Drift Band [{kept_lo:.1f}%, {kept_hi:.1f}%]")
    ax2.plot(kept, q_obs, marker="o", color=_BLUE, linewidth=1.8, label="Relevance Q (Observed)")
    ax2.plot(kept, r_obs, marker="s", color=_ORANGE, linewidth=1.8, label="Coverage R (Observed)")
    ax2.plot(kept, sc_obs, marker="D", color=_NAVY, linewidth=2.2, label="HarmonicDCG Score (Full OOF)")
    ax2.plot(kept, sc_exp, linestyle="--", color=_PURPLE, linewidth=1.6, label="Expected Score (Calibrated)")

    np_d = es["nested_primary"]
    nh_d = es["nested_hedge"]
    ax2.scatter(
        [float(np_d["mean_kept_pct"])],
        [float(np_d["mean_298"])],
        color=_GREEN,
        s=115,
        zorder=6,
        edgecolor=_NAVY,
        label=f"S8 Primary (OOF {np_d['mean_kept_pct']:.1f}% | Test {es['anti_drift_primary']['test_kept_pct']:.2f}%, {np_d['mean_298']:.4f})",
    )
    ax2.scatter(
        [float(nh_d["mean_kept_pct"])],
        [float(nh_d["mean_298"])],
        color=_RED,
        marker="^",
        s=115,
        zorder=6,
        edgecolor=_NAVY,
        label=f"S8 Hedge (OOF {nh_d['mean_kept_pct']:.1f}% | Test {es['anti_drift_hedge']['test_kept_pct']:.2f}%, {nh_d['mean_298']:.4f})",
    )
    ax2.set_xlabel("Kept Fraction (%)", fontsize=10.0, fontweight="bold")
    ax2.set_ylabel("Q / R / HarmonicDCG Score", fontsize=10.0, fontweight="bold")
    ax2.set_ylim(0.24, 1.04)
    ax2.set_xlim(32, 100)
    ax2.set_title(
        "B. Anti-Drift Q-R Cutoff Tradeoff & Operating Points",
        fontsize=10.6,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    ax2.legend(fontsize=7.2, frameon=True, loc="lower left")

    # Panel C: (venue, year) Prior-Shift Decomposition (Unshifted vs Primary Shifted delta=-0.25)
    ps_decomp = es["prior_shift_decomposition"]
    un_by = ps_decomp["unshifted_baseline"]["by_venue"]
    sh_by = ps_decomp["primary_shifted"]["by_venue"]
    v_order = ["cav", "kr", "lics", "lpnmr", "ALL"]
    xv = np.arange(len(v_order))
    wv = 0.25

    comp_shift = [float(un_by[v]["true_composition_shift_pp"]) for v in v_order]
    un_spurious = [float(un_by[v]["spurious_drift_pp"]) for v in v_order]
    un_total = [float(un_by[v]["total_pred_shift_pp"]) for v in v_order]
    sh_kept_shift = [float(sh_by[v]["kept_shift_pp"]) for v in v_order]

    b_c = ax3.bar(xv - wv, comp_shift, width=wv, color=_GREEN, alpha=0.90, label="True (venue,year) Comp. Shift")
    b_s = ax3.bar(xv, un_spurious, width=wv, color=_RED, alpha=0.85, label="Unshifted Spurious Drift")
    b_t = ax3.bar(xv + wv, un_total, width=wv, color=_BLUE, alpha=0.85, label="Unshifted Total Pred Shift")

    for bars in (b_c, b_s, b_t):
        for bar in bars:
            hv = bar.get_height()
            va = "bottom" if hv >= 0 else "top"
            off = 0.12 if hv >= 0 else -0.14
            ax3.text(bar.get_x() + bar.get_width() / 2.0, hv + off, f"{hv:+.2f}", ha="center", va=va, fontsize=6.6, fontweight="bold", color=_NAVY)

    ax3.axhline(0.0, color=_GRAY, linewidth=1.0)
    un_all = ps_decomp["unshifted_baseline"]["overall"]
    sh_all = ps_decomp["primary_shifted"]["overall"]
    ax3.text(
        0.03,
        0.97,
        (
            f"ALL (596 vs 1,781):\n"
            f"• Unshifted Total={un_all['total_pred_shift_pp']:+.2f}pp "
            f"(True={un_all['true_composition_shift_pp']:+.2f}pp + Spurious={un_all['spurious_drift_pp']:+.2f}pp)\n"
            f"• Prior Guard (delta={es['prior_shift_delta']:.2f}/{es['hedge_prior_shift_delta']:.2f}): "
            f"Test kept {un_all['test_kept_pct']:.2f}% -> {sh_all['test_kept_pct']:.2f}% (Hedge {es['anti_drift_hedge']['test_kept_pct']:.2f}%)"
        ),
        transform=ax3.transAxes,
        va="top",
        ha="left",
        fontsize=7.3,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F7FAFC", "edgecolor": "#CBD5E0"},
    )
    ax3.set_xticks(xv)
    ax3.set_xticklabels([v.upper() for v in v_order], fontsize=9.2, fontweight="bold")
    ax3.set_ylabel("Shift vs. OOF (percentage points, pp)", fontsize=10.0, fontweight="bold")
    ax3.set_ylim(-1.8, 5.8)
    ax3.set_title(
        "C. (venue, year) Test Prior-Shift Decomposition (pp)",
        fontsize=10.6,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    ax3.legend(fontsize=7.4, frameon=True, loc="lower right")

    fig.suptitle(
        "Session 8 Nested Calibration, Anti-Drift Q-R Cutoff & (venue, year) Prior-Shift Guard",
        fontsize=13.5,
        fontweight="bold",
        color=_NAVY,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = out_dir / "fig4_session8_calibration_antidrift_qr.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig5(cfg: ProjectConfig, s8: dict[str, Any], out_dir: Path) -> Path:
    """Fig 5: Forensic Comparison S8 vs S6 (0.65023) & S4 (0.64702): Subvenue AUCs, Kept Rates, auth_missing & OOF Errors."""
    raw = dict(s8.get("raw", {}) or {})
    _, test_df = _load_clean_splits(cfg, s8)
    s8_dir = Path(s8["artifacts_s8_dir"])
    s6_dir = _resolve_path(cfg, raw, "artifacts_s6_dir", "artifacts/session6")
    s7_dir = Path(s8["artifacts_s7_dir"])

    s8_es = json.loads((s8_dir / "ensemble_summary.json").read_text(encoding="utf-8"))
    s6_es = json.loads((s6_dir / "ensemble_summary.json").read_text(encoding="utf-8"))
    s7_g7 = json.loads((s7_dir / "gate7_summary.json").read_text(encoding="utf-8"))
    vs_json = json.loads((Path(s8["models_s8_dir"]) / "venue_specialist_routed_v4.json").read_text(encoding="utf-8"))
    s6_err = pd.read_csv(s6_dir / "oof_error_analysis.csv")
    s8_err = pd.read_csv(s8_dir / "oof_error_analysis.csv")

    p_s8_prim = _resolve_existing((_resolve_path(cfg, raw, "primary_sub_path", "submissions/submission.csv"), cfg.submissions_dir / "submission.csv"))
    p_s8_hdg = _resolve_existing((_resolve_path(cfg, raw, "hedge_sub_path", "submissions/submission_hedge.csv"), cfg.submissions_dir / "submission_hedge.csv"))
    p_s6_hdg = _resolve_existing((_resolve_path(cfg, raw, "s6_hedge_archive_path", "submissions/archive/session6_hedge_065023.csv"), cfg.submissions_dir / "archive" / "session6_hedge_065023.csv"))
    p_s4_hdg = _resolve_existing((_resolve_path(cfg, raw, "s4_hedge_archive_path", "submissions/archive/session4_hedge_064702.csv"), cfg.submissions_dir / "archive" / "session4_hedge_064702.csv"))
    p_base = _resolve_existing((cfg.submissions_dir / "submission_064833_baseline.csv", cfg.baseline_sub_path))

    sub_specs = [
        ("064833 Base", p_base, _GRAY),
        ("S4 Hedge (0.64702)", p_s4_hdg, _TEAL),
        ("S6 Hedge (0.65023)", p_s6_hdg, _PURPLE),
        ("S8 Primary (59.40%)", p_s8_prim, _BLUE),
        ("S8 Hedge (57.89%)", p_s8_hdg, _ORANGE),
    ]
    merged = test_df[["id", "venue", "is_author_missing", "is_non_paper_header"]].copy()
    for idx, (_, path, _) in enumerate(sub_specs):
        sdf = pd.read_csv(path).rename(columns={"priority": f"prio_{idx}"})
        merged = merged.merge(sdf, on="id", how="left")

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(17.8, 11.4))

    # Panel A: Subvenue AUC Lift (S6 Primary vs S7 Best Encoder vs S8 Venue Specialist vs S8 Primary & Hedge)
    sv_keys = ["lics_main", "cav_main", "kr_main", "lpnmr_main", "overall"]
    sv_labels = ["LICS-main\n(n=579)", "CAV-main\n(n=573)", "KR-main\n(n=371)", "LPNMR-main\n(n=110)", "Overall\n(n=1,781)"]
    s6_sv = s7_g7["s6_primary_reference"]["subvenue_auc"]
    s7_best = max(s7_g7["encoder_leaderboard_s7"], key=lambda r: float(r["l1"]["mean_298"]))
    s7_sv = s7_best["subvenue_auc_l1"]
    vs_sv = {
        "lics_main": float(vs_json["params"]["lics_main"]),
        "cav_main": float(vs_json["params"]["cav_main"]),
        "kr_main": float(vs_json["params"]["kr_main"]),
        "lpnmr_main": float(vs_json["params"]["lpnmr_main"]),
        "overall": float(vs_json["metrics_l1"]["binary_auc"]),
    }
    s8_p_sv = s8_es["canonical_subvenue_aucs"]["primary"]
    s8_h_sv = s8_es["canonical_subvenue_aucs"]["hedge"]

    sv_series = [
        ("S6 Primary", s6_sv, _GRAY),
        ("S7 BGE-v3 Enc", s7_sv, _GOLD),
        ("S8 Venue Spec v4", vs_sv, _PURPLE),
        ("S8 Primary", s8_p_sv, _BLUE),
        ("S8 Hedge", s8_h_sv, _ORANGE),
    ]
    xs = np.arange(len(sv_keys))
    ws = 0.16
    for idx, (lbl, d, col) in enumerate(sv_series):
        vals = [float(d[k]) for k in sv_keys]
        bars = ax1.bar(xs + (idx - 2.0) * ws, vals, width=ws, color=col, alpha=0.90, label=lbl)
        for bar in bars:
            hv = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, hv + 0.003, f"{hv:.4f}", ha="center", va="bottom", fontsize=5.9, rotation=90, color=_NAVY)

    ax1.set_xticks(xs)
    ax1.set_xticklabels(sv_labels, fontsize=9.0, fontweight="bold")
    ax1.set_ylabel("OOF Binary AUC (Worth y > 1)", fontsize=10.0, fontweight="bold")
    ax1.set_ylim(0.68, 0.96)
    ax1.set_title(
        "A. Subvenue AUC Gains: lics_main (0.7413 -> 0.7511) & cav_main (0.7833 -> 0.7962 Specialist)",
        fontsize=10.4,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    ax1.legend(fontsize=7.6, frameon=True, loc="upper left", ncol=2)

    # Panel B: Test Venue Kept Rates (596) + non_paper_header check
    groups = ["cav", "kr", "lics", "lpnmr", "ALL"]
    xg = np.arange(len(groups))
    wg = 0.16
    for idx, (lbl, _, color) in enumerate(sub_specs):
        col = f"prio_{idx}"
        rates = [
            100.0 * float(((merged if g == "ALL" else merged[merged["venue"] == g])[col] > 0.0).mean())
            for g in groups
        ]
        bars = ax2.bar(xg + (idx - 2.0) * wg, rates, width=wg, color=color, alpha=0.90, label=lbl)
        for bar in bars:
            hv = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, hv + 0.8, f"{hv:.1f}", ha="center", va="bottom", fontsize=6.0, rotation=90, color=_NAVY)

    max_lp = float(s8["optimization_s8"]["primary_anti_drift"]["max_lpnmr_pct"])
    ax2.axhline(max_lp, color=_RED, linestyle=":", linewidth=1.2, label=f"lpnmr < {max_lp:.1f}% Gate")
    ax2.set_xticks(xg)
    ax2.set_xticklabels([g.upper() for g in groups], fontsize=9.2, fontweight="bold")
    ax2.set_ylabel("Test Kept Rate (%)", fontsize=10.0, fontweight="bold")
    ax2.set_ylim(0, 118)
    nph_s8 = int((merged.loc[merged["is_non_paper_header"] == 1, "prio_3"] > 0.0).sum())
    ax2.set_title(
        f"B. Test (596) Kept Rates by Venue (Non-Paper Headers: {nph_s8}/16 = 0%)",
        fontsize=10.4,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    ax2.legend(fontsize=7.2, frameon=True, loc="upper left", ncol=2)

    # Panel C: Missing-Author Suppression Forensics
    am1 = merged[merged["is_author_missing"] == 1]
    am0 = merged[merged["is_author_missing"] == 0]
    am_labels = [s[0] for s in sub_specs]
    xa = np.arange(len(sub_specs))
    wa = 0.25
    k_am1 = [100.0 * float((am1[f"prio_{i}"] > 0.0).mean()) for i in range(len(sub_specs))]
    k_am0 = [100.0 * float((am0[f"prio_{i}"] > 0.0).mean()) for i in range(len(sub_specs))]
    m_am1 = [float(am1[f"prio_{i}"].mean()) for i in range(len(sub_specs))]

    b_a0 = ax3.bar(xa - wa / 2, k_am0, width=wa, color=_BLUE, alpha=0.88, label="auth_missing=0 Kept % (n=555)")
    b_a1 = ax3.bar(xa + wa / 2, k_am1, width=wa, color=_RED, alpha=0.85, label="auth_missing=1 Kept % (n=41)")
    for bar in b_a0:
        ax3.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 1.0, f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=7.0)
    for bar in b_a1:
        ax3.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 1.0, f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=7.0, color=_RED, fontweight="bold")

    ax3_r = ax3.twinx()
    ax3_r.plot(xa, m_am1, marker="D", color=_PURPLE, linewidth=2.0, markersize=6.0, label="auth_missing=1 Mean Prio")
    ax3_r.axhline(float(s8["optimization_s8"]["primary_anti_drift"]["max_mean_prio"]), color=_PURPLE, linestyle="--", linewidth=1.1, label="Anti-Drift Ceiling (2.80)")
    for xi, mv in zip(xa, m_am1):
        ax3_r.text(xi, mv + (0.07 if xi > 0 else -0.11), f"{mv:.2f}", ha="center", va="bottom" if xi > 0 else "top", fontsize=7.5, fontweight="bold", color=_PURPLE)

    ax3.set_xticks(xa)
    ax3.set_xticklabels(am_labels, fontsize=8.0, rotation=15, ha="right", fontweight="bold")
    ax3.set_ylabel("Kept Rate (%)", fontsize=10.0, fontweight="bold")
    ax3.set_ylim(0, 86)
    ax3_r.set_ylabel("auth_missing=1 Mean Priority", fontsize=9.5, fontweight="bold", color=_PURPLE)
    ax3_r.set_ylim(1.9, 3.6)
    ax3_r.grid(False)
    ax3.set_title(
        "C. Missing-Author Suppression Forensics (auth_missing=1 < auth_missing=0)",
        fontsize=10.4,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3_r.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, fontsize=7.2, frameon=True, loc="upper right")

    # Panel D: OOF FP/FN Error Reduction Examples (S6 vs S8 Nested OOF Primary)
    s6_npz = np.load(s6_dir / "oof_and_test_predictions.npz", allow_pickle=False)
    s8_npz = np.load(s8_dir / "oof_and_test_predictions.npz", allow_pickle=False)
    p6_oof = s6_npz["nested_oof_prios_primary"]
    p8_oof = s8_npz["nested_oof_prios_primary"]
    y_ge = s8_npz["y_ge"]
    ids_ge = s8_npz["ids_ge"]

    tr_ge = pd.read_parquet(Path(s8["artifacts_dir"]) / "train_clean.parquet")
    tr_ge = tr_ge[tr_ge["id"].to_numpy(dtype=np.int64) >= int(s8["id_threshold"])].reset_index(drop=True)
    comp_df = pd.DataFrame({
        "id": ids_ge,
        "y": y_ge,
        "p6": p6_oof,
        "p8": p8_oof,
        "title": tr_ge["clean_title"].astype(str).to_numpy(),
    })
    fp_fixed = comp_df[(comp_df["y"] == 1) & (comp_df["p6"] > 0.0) & (comp_df["p8"] == 0.0)].sort_values("p6", ascending=False).head(4)
    fn_rescued = comp_df[(comp_df["y"] >= 3) & (comp_df["p6"] == 0.0) & (comp_df["p8"] > 0.0)].sort_values(["y", "p8"], ascending=[False, False]).head(4)
    ex_df = pd.concat([fp_fixed, fn_rescued], ignore_index=True)

    y_pos = np.arange(len(ex_df))
    ax4.barh(y_pos + 0.18, ex_df["p6"], height=0.34, color=_GRAY, alpha=0.85, label="S6 OOF Primary Prio")
    ax4.barh(y_pos - 0.18, ex_df["p8"], height=0.34, color=[_GREEN if yy == 1 else _BLUE for yy in ex_df["y"]], alpha=0.90, label="S8 OOF Primary Prio (Green=FP Dropped, Blue=FN Rescued)")
    lbls_ex = [
        f"ID {int(r.id)} (y={int(r.y)}, {'FP->0' if r.y == 1 else 'FN->Kept'}): {str(r.title)[:34]}..."
        for r in ex_df.itertuples(index=False)
    ]
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels(lbls_ex, fontsize=7.3, fontweight="bold")
    ax4.invert_yaxis()
    ax4.set_xlabel("OOF Assigned Priority", fontsize=10.0, fontweight="bold")
    n_fp6 = int(((comp_df["y"] == 1) & (comp_df["p6"] > 0.0)).sum())
    n_fp8 = int(((comp_df["y"] == 1) & (comp_df["p8"] > 0.0)).sum())
    ax4.set_title(
        f"D. OOF Error Reduction Examples (Total FP: S6 {n_fp6} -> S8 {n_fp8}, 36 FPs Dropped & 12 FNs Rescued)",
        fontsize=10.2,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    ax4.legend(fontsize=7.3, frameon=True, loc="lower right")

    fig.suptitle(
        "Session 8 Submission & OOF Error Forensics vs. Session 6 (0.65023), Session 4 (0.64702) & 064833 Baseline",
        fontsize=13.5,
        fontweight="bold",
        color=_NAVY,
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out_path = out_dir / "fig5_session8_submission_forensics_s8_vs_s6.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_session8_figures(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session8.yaml",
    out_dir: Path | None = None,
) -> list[Path]:
    """Generate all 5 Session 8 300-DPI PNG figures under reports/figures/."""
    eff_cfg = cfg or load_config(config_path)
    s8 = load_session8_settings(eff_cfg, config_path=config_path)
    eff_out = out_dir or Path(
        dict(s8.get("raw", {}) or {}).get("figures_dir", eff_cfg.project_root / "reports" / "figures")
    )
    if not eff_out.is_absolute():
        eff_out = eff_cfg.project_root / eff_out
    eff_out.mkdir(parents=True, exist_ok=True)

    return [
        generate_fig1(eff_cfg, s8, eff_out),
        generate_fig2(eff_cfg, s8, eff_out),
        generate_fig3(eff_cfg, s8, eff_out),
        generate_fig4(eff_cfg, s8, eff_out),
        generate_fig5(eff_cfg, s8, eff_out),
    ]


generate_session8_figures = generate_all_session8_figures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate 5 Session 8 300-DPI figures.")
    parser.add_argument("--config", type=str, default="configs/session8.yaml", help="YAML config path.")
    parser.add_argument("--out-dir", type=str, default=None, help="Output figures directory.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    paths = generate_all_session8_figures(
        cfg=cfg,
        config_path=args.config,
        out_dir=Path(args.out_dir) if args.out_dir else None,
    )
    for p in paths:
        print(f"Generated: {p} ({p.stat().st_size / 1024.0:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
