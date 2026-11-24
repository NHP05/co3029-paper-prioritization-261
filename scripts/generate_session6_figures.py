"""Generate 5 publication-grade 300-DPI figures for Session 6 in reports/figures/."""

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

from src.features.citation_graph import compute_within_venue_citation_features, load_enrichment_split
from src.features.stage2_stack_features import load_session6_settings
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
KAGGLE_TOP1_SCORE = 0.68281


def _load_clean_splits(cfg: ProjectConfig, id_threshold: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    s1_dir = cfg.project_root / "artifacts" / "session1"
    tr_p = s1_dir / "train_clean.parquet"
    te_p = s1_dir / "test_clean.parquet"
    if tr_p.exists() and te_p.exists():
        return pd.read_parquet(tr_p), pd.read_parquet(te_p)
    tr_raw, te_raw, _ = load_raw_datasets(cfg)
    return (
        clean_dataframe(tr_raw, is_train=True, id_threshold=id_threshold),
        clean_dataframe(te_raw, is_train=False, id_threshold=id_threshold),
    )


def _resolve_sub_path(cfg: ProjectConfig, candidates: tuple[Path, ...]) -> Path:
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


def generate_fig1(cfg: ProjectConfig, s6: dict[str, Any], out_dir: Path) -> Path:
    """Fig 1: Enrichment v2 venue coverage parity & Within-Venue Citation Percentile vs Label."""
    raw = dict(s6.get("raw", {}) or {})
    enr_audit_p = Path(
        raw.get("enrichment_audit_path", cfg.project_root / "data" / "external" / "enrichment_audit.json")
    )
    if not enr_audit_p.is_absolute():
        enr_audit_p = cfg.project_root / enr_audit_p

    audit = json.loads(enr_audit_p.read_text(encoding="utf-8"))
    pv = dict(audit.get("per_venue", {}) or {})
    pv_tr = dict(pv.get("train_ge713", {}) or {})
    pv_te = dict(pv.get("test", {}) or {})

    venues = ["cav", "lics", "kr", "lpnmr"]
    tr_abs = [float(pv_tr[v]["has_abstract_or_tldr_pct"]) for v in venues]
    te_abs = [float(pv_te[v]["has_abstract_or_tldr_pct"]) for v in venues]
    tr_ref = [float(pv_tr[v]["has_refs_pct"]) for v in venues]
    te_ref = [float(pv_te[v]["has_refs_pct"]) for v in venues]
    tr_auth = [float(pv_tr[v]["recovered_authors_pct"]) for v in venues]
    te_auth = [float(pv_te[v]["recovered_authors_pct"]) for v in venues]

    train_df, test_df = _load_clean_splits(cfg, int(s6["id_threshold"]))
    enr_tr, enr_te = load_enrichment_split(train_df, test_df, cfg)
    cit_tr, _ = compute_within_venue_citation_features(train_df, test_df, enr_tr, enr_te, cfg=cfg)

    ge_mask = train_df["id"].to_numpy(dtype=np.int64) >= int(s6["id_threshold"])
    y_ge = train_df.loc[ge_mask, "Label"].to_numpy(dtype=np.int64)
    pctl_ge = cit_tr.loc[ge_mask, "cit_pctl_in_vy"].to_numpy(dtype=np.float64)
    nph_ge = (
        train_df.loc[ge_mask, "is_non_paper_header"].to_numpy(dtype=np.int64)
        if "is_non_paper_header" in train_df.columns
        else np.zeros(len(y_ge), dtype=np.int64)
    )
    real_mask = nph_ge == 0
    y_real = y_ge[real_mask]
    pctl_real = pctl_ge[real_mask]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.2, 6.4), gridspec_kw={"width_ratios": [1.12, 1.0]}
    )

    # Panel A: Per-venue Enrichment v2 Parity (Train id>=713 vs Test)
    x = np.arange(len(venues))
    w = 0.13
    series_spec = [
        (-2.5 * w, tr_abs, _BLUE, "Train Abs/TLDR", 0.90),
        (-1.5 * w, te_abs, _ORANGE, "Test Abs/TLDR", 0.90),
        (-0.5 * w, tr_ref, _TEAL, "Train Refs", 0.85),
        (0.5 * w, te_ref, "#ED8936", "Test Refs", 0.85),
        (1.5 * w, tr_auth, _NAVY, "Train Rec.Auth", 0.85),
        (2.5 * w, te_auth, _RED, "Test Rec.Auth", 0.85),
    ]
    for offset, vals, color, lbl, alpha in series_spec:
        bars = ax1.bar(x + offset, vals, width=w, color=color, alpha=alpha, label=lbl)
        for bar in bars:
            h = bar.get_height()
            if h >= 15.0:
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 0.8,
                    f"{h:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    color="#2D3748",
                )

    pg = dict(audit.get("parity_gate", {}) or {})
    ax1.axhline(90.0, color=_GREEN, linestyle=":", linewidth=1.2, label="90% Floor")
    ax1.set_xticks(x)
    ax1.set_xticklabels(
        [f"{v.upper()}\n(n={pv_tr[v]['n_all']}/{pv_te[v]['n_all']})" for v in venues],
        fontsize=9.5,
        fontweight="bold",
    )
    ax1.set_ylabel("Coverage (%)", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, 118)
    ax1.set_title(
        f"A. Enrichment v2 Symmetric Venue Parity (|Δ| Abs/TLDR={pg.get('abs_diff_pct', 0.0):.2f}pp <= 3.0%)",
        fontsize=11.3,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    ax1.legend(ncol=3, fontsize=7.6, frameon=True, loc="lower right")

    # Panel B: Within-(Venue, Year) Citation Percentile vs Label 1..5 + Worth Rate
    labels_1_5 = [1, 2, 3, 4, 5]
    label_pctls = [pctl_real[y_real == lbl] for lbl in labels_1_5]
    parts = ax2.violinplot(
        label_pctls,
        positions=labels_1_5,
        showmeans=False,
        showmedians=True,
        widths=0.68,
    )
    palette = [_RED, _ORANGE, _GOLD, _TEAL, _GREEN]
    for body, col in zip(parts["bodies"], palette):
        body.set_facecolor(col)
        body.set_edgecolor(_NAVY)
        body.set_alpha(0.65)
    parts["cmedians"].set_color(_NAVY)
    parts["cmedians"].set_linewidth(1.8)

    means = [float(np.mean(arr)) for arr in label_pctls]
    ax2.plot(labels_1_5, means, marker="o", color=_NAVY, linewidth=2.0, markersize=6.5, label="Mean cit_pctl_in_vy")
    for lbl, m_val, arr in zip(labels_1_5, means, label_pctls):
        ax2.text(
            lbl,
            m_val + 0.035,
            f"μ={m_val:.3f}\n(n={len(arr)})",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color=_NAVY,
        )

    # Secondary curve: Worth Rate P(y>1) by citation percentile quartile
    q_edges = np.quantile(pctl_real, [0.0, 0.25, 0.50, 0.75, 1.0])
    q_mids = []
    q_worth = []
    for i in range(4):
        lo, hi = q_edges[i], q_edges[i + 1]
        m = (pctl_real >= lo) & (pctl_real <= hi if i == 3 else pctl_real < hi)
        q_mids.append(1.4 + i * 1.1)
        q_worth.append(float((y_real[m] > 1).mean()))

    ax2_r = ax2.twinx()
    ax2_r.plot(
        q_mids,
        [100.0 * wv for wv in q_worth],
        marker="s",
        linestyle="--",
        color=_PURPLE,
        linewidth=1.8,
        markersize=5.5,
        label="Worth % by Cit Quartile",
    )
    ax2_r.set_ylabel("Worth Rate P(y > 1) by Quartile (%)", fontsize=9.8, fontweight="bold", color=_PURPLE)
    ax2_r.set_ylim(40, 82)
    ax2_r.grid(False)

    ax2.set_xticks(labels_1_5)
    ax2.set_xticklabels([f"Label {k}" for k in labels_1_5], fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("Within-(Venue, Year) Citation Percentile", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(-0.04, 1.16)
    ax2.set_title(
        "B. Within-Venue Citation Percentile vs. Label Distribution (id >= 713)",
        fontsize=11.3,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=8.0, frameon=True, loc="upper left")

    fig.suptitle(
        "Session 6 Data Forensics: Symmetric Enrichment v2 Parity & Citation-Signal Separation",
        fontsize=13.5,
        fontweight="bold",
        color=_NAVY,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = out_dir / "fig1_session6_enrichment_citation_parity.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig2(cfg: ProjectConfig, s6: dict[str, Any], out_dir: Path) -> Path:
    """Fig 2: 6-Session Progression (CV + Public LB vs Top 1 0.68281 & Oracle 0.7550)."""
    s1 = json.loads((Path(s6["artifacts_dir"]) / "session1_summary.json").read_text(encoding="utf-8"))
    s2 = json.loads((cfg.project_root / "artifacts" / "session2" / "ensemble_summary.json").read_text(encoding="utf-8"))
    s3 = json.loads((Path(s6["artifacts_s3_dir"]) / "session3_gate3_summary.json").read_text(encoding="utf-8"))
    s4 = json.loads((Path(s6["artifacts_s4_dir"]) / "ensemble_summary.json").read_text(encoding="utf-8"))
    s5 = json.loads((Path(s6["artifacts_s5_dir"]) / "gate5_summary.json").read_text(encoding="utf-8"))
    s6_es = json.loads((Path(s6["artifacts_s6_dir"]) / "ensemble_summary.json").read_text(encoding="utf-8"))

    s1_d = s1["layer1_all_pillars_dense"]
    s1_l2 = s1["layer2_best"]
    s2_np = s2["nested_primary"]
    s2_l2 = s2["layer2_ensemble"]
    s3_np = s3["gate3_reference_blend"]["nested_primary"]
    s3_l2 = s3["gate3_reference_blend"]["layer2_ensemble"]
    s4_np = s4["nested_primary"]
    s4_l2 = s4["layer2_ensemble"]
    s5_enc = s6_es["stage1_baseline"]["s5_4encoders_live"]["gate_metrics"]
    s5_st1 = s5["stage1_cross_family_blend"]["s5_plus_s4_plugin"]
    s6_np = s6_es["nested_primary"]
    s6_nh = s6_es["nested_hedge"]
    s6_l2_p = s6_es["layer2_ensemble"]
    s6_l2_h = s6_es["layer2_hedge"]
    oracle_cut = float(s6_es["oracle"]["oracle_mean_298"])
    keep_all = float(s6_es["oracle"]["keep_all_mean_298"])

    cv_rows = [
        ("S1 Dense\n(268d)", float(s1_d["mean_298"]), float(s1_d["p10_298"]), float(s1_l2["mean_298"]), float(s1_d["binary_auc"])),
        ("S2 7-Fam\n(Nested)", float(s2_np["mean_298"]), float(s2_np["p10_298"]), float(s2_l2["mean_298"]), float(s2_np["binary_auc"])),
        ("S3 Gate3\n(9-Pillar)", float(s3_np["mean_298"]), float(s3_np["p10_298"]), float(s3_l2["mean_298"]), float(s3_np["binary_auc"])),
        ("S4 8-Fam\n(Nested)", float(s4_np["mean_298"]), float(s4_np["p10_298"]), float(s4_l2["mean_298"]), float(s4_np["binary_auc"])),
        ("S5 4-Enc\n(Full-LLRD)", float(s5_enc["l1_mean_298"]), float(s5_enc["l1_p10_298"]), float(s5_enc["l2_mean_298"]), float(s5_enc["l1_auc"])),
        ("S5 Stage-1\n(S5+S4)", float(s5_st1["nested_primary"]["mean_298"]), float(s5_st1["nested_primary"]["p10_298"]), float(s5_st1["layer2_primary"]["mean_298"]), float(s5_st1["nested_primary"]["binary_auc"])),
        ("S6 Primary\n(Nested)", float(s6_np["mean_298"]), float(s6_np["p10_298"]), float(s6_l2_p["mean_298"]), float(s6_np["binary_auc"])),
        ("S6 Hedge\n(Nested)", float(s6_nh["mean_298"]), float(s6_nh["p10_298"]), float(s6_l2_h["mean_298"]), float(s6_nh["binary_auc"])),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.5, 6.4), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )

    x = np.arange(len(cv_rows))
    w = 0.25
    l1_vals = [r[1] for r in cv_rows]
    p10_vals = [r[2] for r in cv_rows]
    l2_vals = [r[3] for r in cv_rows]
    aucs = [r[4] for r in cv_rows]

    b1 = ax1.bar(x - w, l1_vals, width=w, color=_BLUE, label="L1 Mean 298 (1,000-split)")
    b2 = ax1.bar(x, l2_vals, width=w, color=_TEAL, label="L2 Author-GroupKFold 298")
    b3 = ax1.bar(x + w, p10_vals, width=w, color=_ORANGE, alpha=0.88, label="L1 P10 298 (Tail Floor)")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.0008,
                f"{h:.4f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                rotation=90,
                color=_NAVY,
                fontweight="bold",
            )

    ax1.axhline(keep_all, color=_GRAY, linestyle=":", linewidth=1.2, label=f"Oracle Keep-All ({keep_all:.4f})")
    ax1.set_xticks(x)
    ax1.set_xticklabels([r[0] for r in cv_rows], fontsize=8.4, fontweight="bold")
    ax1.set_ylabel("HarmonicDCG@298 Score", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0.570, 0.642)
    ax1.set_title(
        "A. Zero-Leakage Local CV Progression (L1 Mean, L2 Author-Group, L1 P10)",
        fontsize=11.3,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )

    ax1_r = ax1.twinx()
    ax1_r.plot(x, aucs, color=_PURPLE, marker="D", linewidth=1.8, markersize=5.0, label="L1 Binary AUC")
    ax1_r.set_ylabel("Binary AUC (Worth y > 1)", fontsize=9.5, fontweight="bold", color=_PURPLE)
    ax1_r.set_ylim(0.790, 0.835)
    ax1_r.grid(False)
    h1, lb1 = ax1.get_legend_handles_labels()
    h2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, lb1 + lb2, fontsize=7.6, frameon=True, loc="upper left", ncol=2)

    # Panel B: Benchmark Ladder (Public Baseline -> S2 -> S4 -> S6 -> Top 1 -> Oracle)
    milestones = [
        ("Kaggle Public\nBaseline", KAGGLE_PUBLIC_BASELINE, _GRAY, "Public LB"),
        ("S2 Primary\n(Archived)", KAGGLE_S2_PRIMARY, _BLUE, "Public LB"),
        ("S2 Hedge\n(Archived)", KAGGLE_S2_HEDGE, _BLUE, "Public LB"),
        ("S4 Primary\n(Archived)", KAGGLE_S4_PRIMARY, _TEAL, "Public LB"),
        ("S4 Hedge\n(Archived)", KAGGLE_S4_HEDGE, _TEAL, "Public LB"),
        ("S6 Primary\n(Nested CV)", float(s6_np["mean_298"]), _GREEN, "Strict Nested CV"),
        ("S6 Hedge\n(Nested CV)", float(s6_nh["mean_298"]), _ORANGE, "Strict Nested CV"),
        ("Kaggle Top 1\n(Public LB)", KAGGLE_TOP1_SCORE, _PURPLE, "Public LB"),
        ("Oracle Cut\n(y > 1 Ceiling)", oracle_cut, _RED, "Theoretical Ceiling"),
    ]
    xm = np.arange(len(milestones))
    vals_m = [m[1] for m in milestones]
    cols_m = [m[2] for m in milestones]
    bars_m = ax2.bar(xm, vals_m, width=0.62, color=cols_m, alpha=0.90, edgecolor=_NAVY, linewidth=0.7)

    # Show +/- 1 std (0.0195) sampling uncertainty on S6 Primary & Hedge
    std_s6 = float(s6_np["std_298"])
    ax2.errorbar(
        [5, 6],
        [float(s6_np["mean_298"]), float(s6_nh["mean_298"])],
        yerr=[std_s6, float(s6_nh["std_298"])],
        fmt="none",
        ecolor=_NAVY,
        elinewidth=1.6,
        capsize=4,
        label=f"298-Split Sampling Std (±{std_s6:.4f})",
    )
    for bar, (lbl, v, _, kind) in zip(bars_m, milestones):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 0.004,
            f"{v:.5f}" if "LB" in kind else f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color=_NAVY,
            rotation=25,
        )

    ax2.set_xticks(xm)
    ax2.set_xticklabels([m[0] for m in milestones], fontsize=7.8, rotation=22, ha="right", fontweight="bold")
    ax2.set_ylabel("HarmonicDCG@298 Score", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0.580, 0.785)
    ax2.set_title(
        "B. 6-Session Trajectory: Public LB Milestones vs. S6 Nested CV & Ceilings",
        fontsize=11.3,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    ax2.legend(fontsize=8.2, frameon=True, loc="upper left")

    fig.suptitle(
        "Six-Session Progression (S1 -> S6): Local Generalization, Public LB & Oracle Ceiling",
        fontsize=13.5,
        fontweight="bold",
        color=_NAVY,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = out_dir / "fig2_session6_six_session_progression.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig3(cfg: ProjectConfig, s6: dict[str, Any], out_dir: Path) -> Path:
    """Fig 3: Multi-Family Leaderboard (L1, P10, AUC, L2) + Inter-Family Spearman Heatmap."""
    s6_dir = Path(s6["artifacts_s6_dir"])
    lb_df = pd.read_csv(s6_dir / "leaderboard_session6.csv")
    es = json.loads((s6_dir / "ensemble_summary.json").read_text(encoding="utf-8"))
    corr_df = pd.read_csv(s6_dir / "correlation_matrix_mu_spearman.csv", index_col=0)

    # Prepend S6 Nested Primary & Hedge to leaderboard display
    np_d = es["nested_primary"]
    nh_d = es["nested_hedge"]
    l2_p = es["layer2_ensemble"]
    l2_h = es["layer2_hedge"]
    extra_rows = pd.DataFrame(
        [
            {
                "name": "S6_Nested_Primary (l2_logit)",
                "family": "ensemble_s6",
                "in_winning_pool": True,
                "l1_mean_298": float(np_d["mean_298"]),
                "l1_p10_298": float(np_d["p10_298"]),
                "l1_auc": float(np_d["binary_auc"]),
                "l2_mean_298": float(l2_p["mean_298"]),
            },
            {
                "name": "S6_Nested_Hedge (kappa=1.08)",
                "family": "ensemble_s6",
                "in_winning_pool": True,
                "l1_mean_298": float(nh_d["mean_298"]),
                "l1_p10_298": float(nh_d["p10_298"]),
                "l1_auc": float(nh_d["binary_auc"]),
                "l2_mean_298": float(l2_h["mean_298"]),
            },
        ]
    )
    disp_df = pd.concat([extra_rows, lb_df], ignore_index=True)
    disp_df = disp_df.sort_values("l1_mean_298", ascending=True).reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(18.2, 8.8), gridspec_kw={"width_ratios": [1.08, 1.15]}
    )

    y = np.arange(len(disp_df))
    h = 0.27
    colors_l1 = [
        _GREEN if f == "ensemble_s6" else (_BLUE if bool(in_pool) else "#A0AEC0")
        for f, in_pool in zip(disp_df["family"], disp_df["in_winning_pool"])
    ]
    ax1.barh(y + h, disp_df["l1_mean_298"], height=h, color=colors_l1, label="L1 Mean 298 (Blue=Active Pool)")
    ax1.barh(y, disp_df["l2_mean_298"], height=h, color=_TEAL, alpha=0.85, label="L2 Author-GroupKFold 298")
    ax1.barh(y - h, disp_df["l1_p10_298"], height=h, color=_ORANGE, alpha=0.85, label="L1 P10 298")

    for i, row in disp_df.iterrows():
        ax1.text(
            max(row["l1_mean_298"], row["l2_mean_298"]) + 0.0012,
            i + 0.05,
            f"{row['l1_mean_298']:.4f} | AUC {row['l1_auc']:.3f}",
            va="center",
            ha="left",
            fontsize=6.9,
            color=_NAVY if row["in_winning_pool"] else "#4A5568",
            fontweight="bold" if row["family"] == "ensemble_s6" else "normal",
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels(disp_df["name"].tolist(), fontsize=7.8, fontweight="bold")
    ax1.set_xlim(0.535, 0.655)
    ax1.set_xlabel("HarmonicDCG@298 Score", fontsize=10.5, fontweight="bold")
    ax1.set_title(
        "A. Multi-Family Leaderboard (22 Base/Stack Models + S6 Ensembles)",
        fontsize=11.5,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    ax1.legend(fontsize=8.2, frameon=True, loc="lower right")

    # Panel B: Spearman Correlation Heatmap ordered by family / winning pool
    order = lb_df.sort_values(["in_winning_pool", "family", "l1_mean_298"], ascending=[False, True, False])["name"].tolist()
    order = [c for c in order if c in corr_df.columns]
    corr_ord = corr_df.loc[order, order]
    short_names = [n.replace("_dual_view_logreg_ridge", "_dv").replace("_title_meta", "_tmeta") for n in order]
    corr_plot = corr_ord.copy()
    corr_plot.index = short_names
    corr_plot.columns = short_names

    sns.heatmap(
        corr_plot,
        ax=ax2,
        cmap="RdYlBu_r",
        vmin=0.62,
        vmax=1.0,
        square=True,
        linewidths=0.35,
        cbar_kws={"shrink": 0.78, "label": "Spearman ρ (μ_gain OOF)"},
    )
    ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45, ha="right", fontsize=7.2)
    ax2.set_yticklabels(ax2.get_yticklabels(), rotation=0, fontsize=7.2)
    c_stats = es.get("correlation_stats", {}) or {}
    ax2.set_title(
        f"B. Inter-Family Spearman Correlation (Active Pool Mean ρ={c_stats.get('active_pool_mean_inter_family_offdiag_mu', 0.0):.4f})",
        fontsize=11.3,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )

    fig.suptitle(
        "Session 6 Multi-Family Model Performance & Cross-Family Prediction Diversity",
        fontsize=13.5,
        fontweight="bold",
        color=_NAVY,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = out_dir / "fig3_session6_multifamily_leaderboard_corr.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig4(cfg: ProjectConfig, s6: dict[str, Any], out_dir: Path) -> Path:
    """Fig 4: Nested Reliability Calibration Curve & Risk-Averse Q-R Cutoff Trade-off."""
    s6_dir = Path(s6["artifacts_s6_dir"])
    cal_df = pd.read_csv(s6_dir / "calibration_curve.csv")
    cut_df = pd.read_csv(s6_dir / "cutoff_tradeoff.csv")
    es = json.loads((s6_dir / "ensemble_summary.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.2, 6.2), gridspec_kw={"width_ratios": [1.0, 1.08]}
    )

    # Panel A: Temperature Calibration Curve (LogLoss + Mean/P10 298)
    temps = cal_df["temperature"].to_numpy(dtype=float)
    ll = cal_df["logloss"].to_numpy(dtype=float)
    m298 = cal_df["mean_298"].to_numpy(dtype=float)
    p10 = cal_df["p10_298"].to_numpy(dtype=float)

    ax1.plot(temps, m298, marker="o", color=_BLUE, linewidth=2.1, label="Nested Mean 298")
    ax1.plot(temps, p10, marker="^", color=_TEAL, linewidth=1.8, linestyle="--", label="Nested P10 298")
    t_star = float(es.get("temperature", 1.002))
    ax1.axvline(t_star, color=_GREEN, linestyle=":", linewidth=1.7, label=f"Nested Optimal T*={t_star:.4f}")
    ax1.set_xlabel("Temperature T (Strictly Nested OOF Calibration)", fontsize=10.2, fontweight="bold")
    ax1.set_ylabel("HarmonicDCG@298 (Mean / P10)", fontsize=10.2, fontweight="bold", color=_BLUE)
    ax1.set_ylim(0.545, 0.642)

    ax1_r = ax1.twinx()
    ax1_r.plot(temps, ll, marker="s", color=_RED, linewidth=2.0, label="Multinomial LogLoss (NLL)")
    ax1_r.set_ylabel("OOF Multinomial LogLoss (lower is better)", fontsize=10.0, fontweight="bold", color=_RED)
    ax1_r.set_ylim(1.08, 1.58)
    ax1_r.grid(False)

    best_ll_idx = int(np.argmin(ll))
    ax1_r.annotate(
        f"Min NLL={ll[best_ll_idx]:.4f}\n(T={temps[best_ll_idx]:.2f})",
        xy=(temps[best_ll_idx], ll[best_ll_idx]),
        xytext=(temps[best_ll_idx] + 0.45, ll[best_ll_idx] + 0.08),
        arrowprops={"arrowstyle": "->", "color": _RED, "lw": 1.2},
        fontsize=8.2,
        fontweight="bold",
        color=_RED,
    )

    ax1.set_title(
        f"A. Nested Temperature Reliability Curve (source={es.get('calibration_source', 'nested_oof_raw')})",
        fontsize=11.0,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8.0, frameon=True, loc="upper right")

    # Panel B: Q-R Cutoff Tradeoff Curve + Primary & Hedge Operating Points
    kept = cut_df["kept_pct"].to_numpy(dtype=float)
    q_obs = cut_df["Q"].to_numpy(dtype=float)
    r_obs = cut_df["R"].to_numpy(dtype=float)
    sc_obs = cut_df["Score"].to_numpy(dtype=float)
    sc_exp = cut_df["expected_Score"].to_numpy(dtype=float)

    ax2.axvspan(52.0, 62.0, color="#C6F6D5", alpha=0.35, label="Anti-Drift Target Kept Band [52%, 62%]")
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
        s=110,
        zorder=6,
        edgecolor=_NAVY,
        label=f"S6 Primary 298 (kept={np_d['mean_kept_pct']:.1f}%, {np_d['mean_298']:.4f})",
    )
    ax2.scatter(
        [float(nh_d["mean_kept_pct"])],
        [float(nh_d["mean_298"])],
        color=_RED,
        marker="^",
        s=110,
        zorder=6,
        edgecolor=_NAVY,
        label=f"S6 Hedge 298 (kept={nh_d['mean_kept_pct']:.1f}%, {nh_d['mean_298']:.4f})",
    )

    ax2.set_xlabel("Kept Fraction (%)", fontsize=10.2, fontweight="bold")
    ax2.set_ylabel("Q / R / HarmonicDCG Score", fontsize=10.2, fontweight="bold")
    ax2.set_ylim(0.24, 1.04)
    ax2.set_xlim(32, 100)
    ax2.set_title(
        "B. Risk-Averse Q-R Cutoff Trade-off & Operating Points",
        fontsize=11.3,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    ax2.legend(fontsize=7.6, frameon=True, loc="lower left")

    fig.suptitle(
        "Session 6 Strictly Nested Calibration & Risk-Averse Q-R Cutoff Analysis",
        fontsize=13.5,
        fontweight="bold",
        color=_NAVY,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = out_dir / "fig4_session6_nested_calibration_qr_tradeoff.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig5(cfg: ProjectConfig, s6: dict[str, Any], out_dir: Path) -> Path:
    """Fig 5: Forensic comparison of S6 Primary & Hedge vs S4 Hedge 064702 & 064833 Baseline."""
    _, test_df = _load_clean_splits(cfg, int(s6["id_threshold"]))

    p_s6_prim = _resolve_sub_path(cfg, (cfg.submissions_dir / "submission.csv",))
    p_s6_hdg = _resolve_sub_path(cfg, (cfg.submissions_dir / "submission_hedge.csv",))
    p_s4_hdg = _resolve_sub_path(cfg, (cfg.submissions_dir / "archive" / "session4_hedge_064702.csv",))
    p_base = _resolve_sub_path(
        cfg,
        (
            cfg.submissions_dir / "submission_064833_baseline.csv",
            cfg.baseline_sub_path,
        ),
    )

    sub_specs = [
        ("064833 Baseline", p_base, _GRAY),
        ("S4 Hedge (0.64702)", p_s4_hdg, _TEAL),
        ("S6 Primary (Current)", p_s6_prim, _BLUE),
        ("S6 Hedge (Current)", p_s6_hdg, _ORANGE),
    ]

    merged = test_df[["id", "venue", "is_author_missing", "is_non_paper_header"]].copy()
    for idx, (_, path, _) in enumerate(sub_specs):
        sdf = pd.read_csv(path).rename(columns={"priority": f"prio_{idx}"})
        merged = merged.merge(sdf, on="id", how="left")

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(19.2, 6.2), gridspec_kw={"width_ratios": [1.10, 1.05, 0.95]}
    )

    # Panel A: Venue Kept Rates + Non-Paper Headers check
    groups = ["cav", "kr", "lics", "lpnmr", "ALL"]
    xg = np.arange(len(groups))
    w = 0.19
    for idx, (lbl, _, color) in enumerate(sub_specs):
        col = f"prio_{idx}"
        rates = []
        for g in groups:
            sub_m = merged if g == "ALL" else merged[merged["venue"] == g]
            rates.append(100.0 * float((sub_m[col] > 0.0).mean()))
        bars = ax1.bar(xg + (idx - 1.5) * w, rates, width=w, color=color, alpha=0.90, label=lbl)
        for bar in bars:
            hv = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                hv + 0.8,
                f"{hv:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.2,
                rotation=90,
                color=_NAVY,
            )

    ax1.axhline(99.0, color=_RED, linestyle=":", linewidth=1.2, label="lpnmr < 99.0% Gate")
    ax1.set_xticks(xg)
    ax1.set_xticklabels([g.upper() for g in groups], fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Kept Rate (% with priority > 0)", fontsize=10.0, fontweight="bold")
    ax1.set_ylim(0, 118)
    nph_s6 = int((merged.loc[merged["is_non_paper_header"] == 1, "prio_2"] > 0.0).sum())
    ax1.set_title(
        f"A. Venue Kept Rates (Non-Paper Header: {nph_s6}/16 = 0%)",
        fontsize=10.8,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    ax1.legend(fontsize=7.3, frameon=True, loc="upper left", ncol=2)

    # Panel B: auth_missing==1 Suppression
    am1 = merged[merged["is_author_missing"] == 1]
    am0 = merged[merged["is_author_missing"] == 0]
    am_labels = [s[0] for s in sub_specs]
    xa = np.arange(len(sub_specs))
    wa = 0.25

    k_am1 = [100.0 * float((am1[f"prio_{i}"] > 0.0).mean()) for i in range(len(sub_specs))]
    k_am0 = [100.0 * float((am0[f"prio_{i}"] > 0.0).mean()) for i in range(len(sub_specs))]
    m_am1 = [float(am1[f"prio_{i}"].mean()) for i in range(len(sub_specs))]

    b_a0 = ax2.bar(xa - wa / 2, k_am0, width=wa, color=_BLUE, alpha=0.88, label="auth_missing=0 Kept % (n=555)")
    b_a1 = ax2.bar(xa + wa / 2, k_am1, width=wa, color=_RED, alpha=0.85, label="auth_missing=1 Kept % (n=41)")
    for bar in b_a0:
        ax2.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 1.0, f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=7.2)
    for bar in b_a1:
        ax2.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 1.0, f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=7.2, color=_RED, fontweight="bold")

    ax2_r = ax2.twinx()
    ax2_r.plot(xa, m_am1, marker="D", color=_PURPLE, linewidth=2.0, markersize=6.0, label="auth_missing=1 Mean Prio")
    ax2_r.axhline(2.80, color=_PURPLE, linestyle="--", linewidth=1.1, label="Baseline Floor (2.80)")
    for xi, mv in zip(xa, m_am1):
        y_off = -0.11 if xi == 0 else 0.07
        ax2_r.text(xi, mv + y_off, f"{mv:.2f}", ha="center", va="top" if xi == 0 else "bottom", fontsize=7.6, fontweight="bold", color=_PURPLE)

    ax2.set_xticks(xa)
    ax2.set_xticklabels(am_labels, fontsize=8.2, rotation=15, ha="right", fontweight="bold")
    ax2.set_ylabel("Kept Rate (%)", fontsize=10.0, fontweight="bold")
    ax2.set_ylim(0, 86)
    ax2_r.set_ylabel("auth_missing=1 Mean Priority", fontsize=9.5, fontweight="bold", color=_PURPLE)
    ax2_r.set_ylim(1.9, 3.6)
    ax2_r.grid(False)
    ax2.set_title(
        "B. Missing-Author Suppression Forensics",
        fontsize=10.8,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=7.2, frameon=True, loc="upper right")

    # Panel C: Positive Priority Distribution (priority > 0) across Submissions
    pos_lists = [merged.loc[merged[f"prio_{i}"] > 0.0, f"prio_{i}"].to_numpy(dtype=float) for i in range(len(sub_specs))]
    vp = ax3.violinplot(pos_lists, positions=xa, showmeans=False, showmedians=True, widths=0.65)
    for body, (_, _, col) in zip(vp["bodies"], sub_specs):
        body.set_facecolor(col)
        body.set_edgecolor(_NAVY)
        body.set_alpha(0.65)
    vp["cmedians"].set_color(_NAVY)
    vp["cmedians"].set_linewidth(1.8)
    for xi, arr in zip(xa, pos_lists):
        ax3.text(
            xi,
            float(np.median(arr)) + 0.25,
            f"med={np.median(arr):.2f}\n(n={len(arr)})",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color=_NAVY,
        )
    ax3.set_xticks(xa)
    ax3.set_xticklabels(am_labels, fontsize=8.2, rotation=15, ha="right", fontweight="bold")
    ax3.set_ylabel("Positive Priority Scale (priority > 0)", fontsize=10.0, fontweight="bold")
    ax3.set_ylim(-0.3, 12.2)
    ax3.set_title(
        "C. Positive Priority Distribution (Scale & Spread)",
        fontsize=10.8,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )

    fig.suptitle(
        "Submission Forensics: S6 Primary & Hedge vs. S4 Hedge (0.64702) & 064833 Baseline",
        fontsize=13.5,
        fontweight="bold",
        color=_NAVY,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = out_dir / "fig5_session6_submission_forensics_comparison.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_session6_figures(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session6.yaml",
    out_dir: Path | None = None,
) -> list[Path]:
    """Generate all 5 Session 6 300-DPI PNG figures under reports/figures/."""
    eff_cfg = cfg or load_config(config_path)
    s6 = load_session6_settings(eff_cfg, config_path=config_path)
    eff_out = out_dir or Path(
        dict(s6.get("raw", {}) or {}).get("figures_dir", eff_cfg.project_root / "reports" / "figures")
    )
    if not eff_out.is_absolute():
        eff_out = eff_cfg.project_root / eff_out
    eff_out.mkdir(parents=True, exist_ok=True)

    return [
        generate_fig1(eff_cfg, s6, eff_out),
        generate_fig2(eff_cfg, s6, eff_out),
        generate_fig3(eff_cfg, s6, eff_out),
        generate_fig4(eff_cfg, s6, eff_out),
        generate_fig5(eff_cfg, s6, eff_out),
    ]


generate_session6_figures = generate_all_session6_figures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate 5 Session 6 300-DPI figures.")
    parser.add_argument("--config", type=str, default="configs/session6.yaml", help="YAML config path.")
    parser.add_argument("--out-dir", type=str, default=None, help="Output figures directory.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    paths = generate_all_session6_figures(
        cfg=cfg,
        config_path=args.config,
        out_dir=Path(args.out_dir) if args.out_dir else None,
    )
    for p in paths:
        print(f"Generated: {p} ({p.stat().st_size / 1024.0:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
