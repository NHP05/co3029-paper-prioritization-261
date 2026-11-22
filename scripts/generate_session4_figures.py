"""Generate 5 publication-grade 300-DPI figures for Session 4 in reports/figures/."""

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

from src.features.doi_forensics import build_doi_forensic_features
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

PUBLIC_BASELINE_SCORE = 0.60953
PRIOR_SUB_SCORE = 0.64833
S2_HEDGE_SUB_SCORE = 0.63457
S2_PRIMARY_SUB_SCORE = 0.63234


def _resolve_s1_dir(cfg: ProjectConfig) -> Path:
    s1 = cfg.project_root / "artifacts" / "session1"
    return s1 if s1.exists() else cfg.artifacts_dir


def _resolve_s2_dir(cfg: ProjectConfig) -> Path:
    return cfg.project_root / "artifacts" / "session2"


def _resolve_s3_dir(cfg: ProjectConfig) -> Path:
    return cfg.project_root / "artifacts" / "session3"


def _resolve_s4_dir(cfg: ProjectConfig) -> Path:
    return cfg.project_root / "artifacts" / "session4"


def _resolve_figures_dir(cfg: ProjectConfig) -> Path:
    return cfg.project_root / "reports" / "figures"


def _resolve_baseline_064833_path(cfg: ProjectConfig) -> Path:
    for p in (
        cfg.project_root / "submissions" / "submission_064833_baseline.csv",
        cfg.baseline_sub_path,
        cfg.project_root / "submission" / "submission_064833_baseline.csv",
    ):
        if p.exists():
            return p
    return cfg.project_root / "submissions" / "submission_064833_baseline.csv"


def _resolve_s2_hedge_063457_path(cfg: ProjectConfig) -> Path:
    for p in (
        cfg.project_root / "submissions" / "archive" / "session2_hedge_063457.csv",
        cfg.project_root / "submissions" / "submission_hedge.csv",
    ):
        if p.exists():
            return p
    return cfg.project_root / "submissions" / "archive" / "session2_hedge_063457.csv"


def _load_clean_and_doi(
    cfg: ProjectConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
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
    """Fig 1: Venue distribution shift (id<713 vs id>=713 vs Test) & symmetric API enrichment parity."""
    tr, te, _, _ = _load_clean_and_doi(cfg)
    tr_lt = tr[tr["is_ge_713"] == 0]
    tr_ge = tr[tr["is_ge_713"] == 1]

    te_counts = te["venue"].value_counts()
    venues = sorted(
        set(tr["venue"].unique()) | set(te["venue"].unique()),
        key=lambda v: (-te_counts.get(v, 0), v),
    )

    lt_share = [100.0 * (tr_lt["venue"] == v).mean() for v in venues]
    ge_share = [100.0 * (tr_ge["venue"] == v).mean() for v in venues]
    te_share = [100.0 * (te["venue"] == v).mean() for v in venues]

    audit_path = cfg.project_root / "data" / "external" / "enrichment_audit.json"
    audit: dict[str, Any] = {}
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.8, 6.2), gridspec_kw={"width_ratios": [1.0, 1.15]}
    )

    x = np.arange(len(venues))
    w = 0.26
    b1 = ax1.bar(
        x - w,
        lt_share,
        width=w,
        label=f"Train id < {cfg.id_threshold} (n={len(tr_lt)})",
        color=_GRAY,
        alpha=0.85,
    )
    b2 = ax1.bar(
        x,
        ge_share,
        width=w,
        label=f"Train id >= {cfg.id_threshold} (n={len(tr_ge)})",
        color=_BLUE,
        alpha=0.92,
    )
    b3 = ax1.bar(
        x + w,
        te_share,
        width=w,
        label=f"Test (n={len(te)})",
        color=_ORANGE,
        alpha=0.92,
    )
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h >= 2.5:
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 0.6,
                    f"{h:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                )

    ax1.set_xticks(x)
    ax1.set_xticklabels([v.upper() for v in venues], fontsize=10, fontweight="bold")
    ax1.set_ylabel("Share of Split (%)", fontsize=10.5, fontweight="bold")
    ax1.set_title(
        "A. Venue Regime Shift Across Splits (id = 713 Boundary)",
        fontsize=11.8,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    ax1.set_ylim(0, max(lt_share + ge_share + te_share) * 1.25)
    ax1.legend(frameon=True, fontsize=8.8, loc="upper left")

    # Panel B: Enrichment Parity (Train id>=713 vs Test 596)
    tr_blk = audit.get("train_ge713", {}) or {}
    te_blk = audit.get("test", {}) or {}
    metrics_spec = [
        ("Has Abstract", "has_abstract_pct"),
        ("Has TL;DR", "has_tldr_pct"),
        ("Has Abs/TLDR", "has_abstract_or_tldr_pct"),
        ("Real Abs/TLDR", "real_has_abstract_or_tldr_pct"),
        ("Has Refs", "has_refs_pct"),
        ("Recovered Authors", "recovered_authors_pct"),
    ]
    if tr_blk and te_blk:
        m_labels = [m[0] for m in metrics_spec]
        tr_vals = [float(tr_blk.get(m[1], 0.0)) for m in metrics_spec]
        te_vals = [float(te_blk.get(m[1], 0.0)) for m in metrics_spec]
        xm = np.arange(len(m_labels))
        wm = 0.34
        bt1 = ax2.bar(
            xm - wm / 2,
            tr_vals,
            width=wm,
            color=_TEAL,
            alpha=0.90,
            label=f"Train id >= 713 (n={int(tr_blk.get('n_all', 1781))})",
        )
        bt2 = ax2.bar(
            xm + wm / 2,
            te_vals,
            width=wm,
            color=_ORANGE,
            alpha=0.90,
            label=f"Test (n={int(te_blk.get('n_all', 596))})",
        )
        for i, (b_tr, b_te) in enumerate(zip(bt1, bt2)):
            v_tr, v_te = tr_vals[i], te_vals[i]
            diff = abs(v_tr - v_te)
            top_y = max(v_tr, v_te)
            ax2.text(
                b_tr.get_x() + b_tr.get_width() / 2.0,
                v_tr + 0.8,
                f"{v_tr:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.3,
            )
            ax2.text(
                b_te.get_x() + b_te.get_width() / 2.0,
                v_te + 0.8,
                f"{v_te:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.3,
            )
            ax2.text(
                xm[i],
                top_y + 4.2,
                f"|Δ|={diff:.2f}pp",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color=_GREEN if diff <= 3.0 else _RED,
                fontweight="bold",
            )
        ax2.axhline(90.0, color=_NAVY, linestyle=":", linewidth=1.2, label="90% Parity Floor")
        ax2.set_xticks(xm)
        ax2.set_xticklabels(m_labels, fontsize=8.8, rotation=16, ha="right")
        ax2.set_ylabel("Coverage (%)", fontsize=10.5, fontweight="bold")
        ax2.set_ylim(0, 114)
        pg = audit.get("parity_gate", {}) or {}
        gate_str = "PASSED" if pg.get("passed") else "CHECK"
        ax2.set_title(
            f"B. Symmetric Scholarly Enrichment Parity (Gate: {gate_str})",
            fontsize=11.8,
            fontweight="bold",
            color=_NAVY,
            pad=10,
        )
        ax2.legend(frameon=True, fontsize=8.6, loc="lower right")
    else:
        ax2.text(
            0.5,
            0.5,
            "Awaiting data/external/enrichment_audit.json",
            ha="center",
            va="center",
            fontsize=11,
        )

    fig.suptitle(
        "Dataset Regime Shift & Symmetric Multi-Source Enrichment Parity",
        fontsize=13.8,
        fontweight="bold",
        color=_NAVY,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = out_dir / "fig1_distribution_shift_and_enrichment_parity.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _extract_multisession_rows(cfg: ProjectConfig) -> list[dict[str, Any]]:
    s1_dir = _resolve_s1_dir(cfg)
    s2_dir = _resolve_s2_dir(cfg)
    s3_dir = _resolve_s3_dir(cfg)
    s4_dir = _resolve_s4_dir(cfg)

    rows: list[dict[str, Any]] = []

    s1_p = s1_dir / "session1_summary.json"
    if s1_p.exists():
        s1 = json.loads(s1_p.read_text(encoding="utf-8"))
        d1 = s1.get("layer1_all_pillars_dense", {}) or {}
        l2 = s1.get("layer2_best", {}) or {}
        if d1:
            rows.append(
                {
                    "stage": "S1: Dense Baseline\n(6 Pillars, 268d)",
                    "mean_298": float(d1.get("mean_298", 0.0)),
                    "p10_298": float(d1.get("p10_298", 0.0)),
                    "l2_298": float(l2.get("mean_298", 0.0)),
                    "auc": float(d1.get("binary_auc", 0.5)),
                    "spearman": float(d1.get("spearman_rho", 0.0)),
                    "logloss_cal": float(d1.get("oof_logloss_cal", 0.0)),
                    "group": "S1",
                }
            )

    s2_p = s2_dir / "ensemble_summary.json"
    if s2_p.exists():
        s2 = json.loads(s2_p.read_text(encoding="utf-8"))
        np2 = s2.get("nested_primary", {}) or {}
        l2_2 = s2.get("layer2_ensemble", {}) or {}
        if np2:
            rows.append(
                {
                    "stage": "S2: 7-Fam Nested\n(Title+Meta, 272d)",
                    "mean_298": float(np2.get("mean_298", 0.0)),
                    "p10_298": float(np2.get("p10_298", 0.0)),
                    "l2_298": float(l2_2.get("mean_298", 0.0)),
                    "auc": float(np2.get("binary_auc", 0.5)),
                    "spearman": float(np2.get("spearman_rho", 0.0)),
                    "logloss_cal": float(np2.get("oof_logloss_cal", np2.get("logloss_cal", 0.0))),
                    "group": "S2",
                }
            )

    s3_p = s3_dir / "session3_gate3_summary.json"
    if s3_p.exists():
        s3 = json.loads(s3_p.read_text(encoding="utf-8"))
        g3 = s3.get("gate3_reference_blend", {}) or {}
        np3 = g3.get("nested_primary", {}) or {}
        l2_3 = g3.get("layer2_ensemble", {}) or {}
        if np3:
            rows.append(
                {
                    "stage": "S3: Gate 3 Ref Blend\n(9 Pillars, 682d)",
                    "mean_298": float(np3.get("mean_298", 0.0)),
                    "p10_298": float(np3.get("p10_298", 0.0)),
                    "l2_298": float(l2_3.get("mean_298", 0.0)),
                    "auc": float(np3.get("binary_auc", 0.5)),
                    "spearman": float(np3.get("spearman_rho", 0.0)),
                    "logloss_cal": float(np3.get("logloss_cal", 0.0)),
                    "group": "S3",
                }
            )

    s4_p = s4_dir / "ensemble_summary.json"
    opt4_p = s4_dir / "optimization_log.json"
    base4: dict[str, Any] = {}
    if opt4_p.exists():
        opt4 = json.loads(opt4_p.read_text(encoding="utf-8"))
        bg = (opt4.get("baseline", {}) or {}).get("gate_metrics", {}) or {}
        if bg:
            base4 = {
                "mean_298": bg.get("l1_mean_298", 0.0),
                "p10_298": bg.get("l1_p10_298", 0.0),
                "l2_mean_298": bg.get("l2_mean_298", 0.0),
                "binary_auc": bg.get("l1_auc", bg.get("l1_binary_auc", 0.5)),
                "spearman_rho": bg.get("l1_rho", bg.get("l1_spearman_rho", 0.0)),
                "logloss_cal": bg.get("l1_logloss_cal", 0.0),
            }
    if s4_p.exists():
        s4 = json.loads(s4_p.read_text(encoding="utf-8"))
        if not base4:
            base4 = s4.get("base_ensemble", {}) or {}
        np4 = s4.get("nested_primary", {}) or {}
        nh4 = s4.get("nested_hedge", {}) or {}
        fp4 = s4.get("full_primary", {}) or {}
        l2_4 = s4.get("layer2_ensemble", {}) or {}
        if base4 and "mean_298" in base4:
            rows.append(
                {
                    "stage": "S4: Base 8-Fam\n(Nested CV)",
                    "mean_298": float(base4.get("mean_298", 0.0)),
                    "p10_298": float(base4.get("p10_298", 0.0)),
                    "l2_298": float(base4.get("l2_mean_298", l2_4.get("mean_298", 0.0))),
                    "auc": float(base4.get("binary_auc", 0.5)),
                    "spearman": float(base4.get("spearman_rho", 0.0)),
                    "logloss_cal": float(base4.get("logloss_cal", base4.get("oof_logloss_cal", 0.0))),
                    "group": "S4",
                }
            )
        if np4 and "mean_298" in np4:
            rows.append(
                {
                    "stage": "S4: Final Nested\n(Primary)",
                    "mean_298": float(np4.get("mean_298", 0.0)),
                    "p10_298": float(np4.get("p10_298", 0.0)),
                    "l2_298": float(l2_4.get("mean_298", 0.0)),
                    "auc": float(np4.get("binary_auc", 0.5)),
                    "spearman": float(np4.get("spearman_rho", 0.0)),
                    "logloss_cal": float(np4.get("logloss_cal", np4.get("oof_logloss_cal", 0.0))),
                    "group": "S4_FINAL",
                }
            )
        if nh4 and "mean_298" in nh4:
            rows.append(
                {
                    "stage": "S4: Final Nested\n(Hedge)",
                    "mean_298": float(nh4.get("mean_298", 0.0)),
                    "p10_298": float(nh4.get("p10_298", 0.0)),
                    "l2_298": float(l2_4.get("mean_298", 0.0)),
                    "auc": float(nh4.get("binary_auc", 0.5)),
                    "spearman": float(nh4.get("spearman_rho", 0.0)),
                    "logloss_cal": float(nh4.get("logloss_cal", nh4.get("oof_logloss_cal", 0.0))),
                    "group": "S4_FINAL",
                }
            )
        if fp4 and "mean_298" in fp4:
            rows.append(
                {
                    "stage": "S4: Final Full-Fit\n(Primary)",
                    "mean_298": float(fp4.get("mean_298", 0.0)),
                    "p10_298": float(fp4.get("p10_298", 0.0)),
                    "l2_298": float(l2_4.get("mean_298", 0.0)),
                    "auc": float(fp4.get("binary_auc", 0.5)),
                    "spearman": float(fp4.get("spearman_rho", 0.0)),
                    "logloss_cal": float(fp4.get("logloss_cal", fp4.get("oof_logloss_cal", 0.0))),
                    "group": "S4_FINAL",
                }
            )
    return rows


def generate_fig2(cfg: ProjectConfig, out_dir: Path) -> Path:
    """Fig 2: Multi-session progression across Sessions 1 -> 2 -> 3 -> 4."""
    rows = _extract_multisession_rows(cfg)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.0, 6.2), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    if rows:
        df = pd.DataFrame(rows)
        x = np.arange(len(df))
        w = 0.27
        b_l1 = ax1.bar(
            x - w, df["mean_298"], width=w, color=_BLUE, alpha=0.92, label="L1 Mean 298 (5x5 CV)"
        )
        b_p10 = ax1.bar(
            x, df["p10_298"], width=w, color=_TEAL, alpha=0.88, label="L1 P10 298 (Tail Stability)"
        )
        b_l2 = ax1.bar(
            x + w,
            df["l2_298"],
            width=w,
            color=_ORANGE,
            alpha=0.88,
            label="L2 Mean 298 (Author-GroupKFold)",
        )
        for bars in (b_l1, b_p10, b_l2):
            for bar in bars:
                h = bar.get_height()
                if h > 0.4:
                    ax1.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        h + 0.0018,
                        f"{h:.4f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.0,
                        rotation=90,
                    )

        ax1.axhline(
            PUBLIC_BASELINE_SCORE,
            color=_RED,
            linestyle=":",
            linewidth=1.3,
            label=f"Public Baseline ({PUBLIC_BASELINE_SCORE:.5f})",
        )
        ax1.set_xticks(x)
        ax1.set_xticklabels(df["stage"], fontsize=7.6, rotation=16, ha="right")
        y_min = max(0.54, float(df[["mean_298", "p10_298", "l2_298"]].replace(0, np.nan).min().min()) - 0.02)
        y_max = float(df["mean_298"].max()) + 0.032
        ax1.set_ylim(y_min, y_max)
        ax1.set_ylabel("Simulated 298-Split Score", fontsize=10.5, fontweight="bold")
        ax1.set_title(
            "A. 298-Split Mean, P10 & Layer-2 Author-Group Progression",
            fontsize=11.8,
            fontweight="bold",
            color=_NAVY,
            pad=10,
        )
        ax1.legend(frameon=True, fontsize=8.0, loc="lower right")

        # Panel B: AUC, Spearman, and Calibrated LogLoss
        ax2.plot(x, df["auc"], marker="o", linewidth=2.2, color=_BLUE, label="Binary AUC (y > 1)")
        ax2.plot(
            x, df["spearman"], marker="^", linewidth=2.2, color=_GREEN, label="Spearman Rho"
        )
        for xi, (a_v, r_v) in enumerate(zip(df["auc"], df["spearman"])):
            ax2.text(xi, a_v + 0.008, f"{a_v:.4f}", ha="center", va="bottom", fontsize=7.5, color=_BLUE)
            ax2.text(xi, r_v - 0.014, f"{r_v:.4f}", ha="center", va="top", fontsize=7.5, color=_GREEN)
        ax2.set_xticks(x)
        ax2.set_xticklabels(df["stage"], fontsize=7.6, rotation=16, ha="right")
        ax2.set_ylabel("Discrimination / Rank Correlation", fontsize=10.5, fontweight="bold", color=_NAVY)
        ax2.set_ylim(0.55, max(0.90, float(df["auc"].max()) + 0.05))

        ax2_r = ax2.twinx()
        ax2_r.grid(False)
        ll_vals = df["logloss_cal"].to_numpy(dtype=float)
        ax2_r.plot(
            x, ll_vals, marker="s", linestyle="--", linewidth=2.0, color=_RED, label="Calibrated LogLoss"
        )
        for xi, lv in enumerate(ll_vals):
            if lv > 0:
                ax2_r.text(xi, lv + 0.012, f"{lv:.4f}", ha="center", va="bottom", fontsize=7.5, color=_RED)
        ll_pos = ll_vals[ll_vals > 0]
        if len(ll_pos) > 0:
            ax2_r.set_ylim(float(np.min(ll_pos)) - 0.08, float(np.max(ll_pos)) + 0.08)
        ax2_r.set_ylabel("Calibrated Multinomial NLL", fontsize=10.5, fontweight="bold", color=_RED)

        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2_r.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc="center", bbox_to_anchor=(0.72, 0.66), fontsize=8.2, frameon=True)
        ax2.set_title(
            "B. Discrimination (AUC), Rank Ordering (Rho) & Calibration (NLL)",
            fontsize=11.8,
            fontweight="bold",
            color=_NAVY,
            pad=10,
        )
    else:
        ax1.text(0.5, 0.5, "Awaiting Session 1-4 summaries", ha="center", va="center")
        ax2.text(0.5, 0.5, "Awaiting Session 1-4 summaries", ha="center", va="center")

    fig.suptitle(
        "Multi-Session Progression: Session 1 -> Session 2 -> Session 3 Gate 3 -> Session 4",
        fontsize=13.8,
        fontweight="bold",
        color=_NAVY,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = out_dir / "fig2_multisession_progression.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _load_s4_leaderboard_and_corr(
    cfg: ProjectConfig,
) -> tuple[pd.DataFrame, pd.DataFrame | None, dict[str, Any]]:
    s4_dir = _resolve_s4_dir(cfg)
    s1_dir = _resolve_s1_dir(cfg)
    ens_path = s4_dir / "ensemble_summary.json"
    ens_data: dict[str, Any] = {}
    if ens_path.exists():
        ens_data = json.loads(ens_path.read_text(encoding="utf-8"))

    lb_csv = s4_dir / "leaderboard_8families.csv"
    rows: list[dict[str, Any]] = []
    oof_mu_map: dict[str, np.ndarray] = {}

    if lb_csv.exists():
        lb = pd.read_csv(lb_csv)
        for _, r in lb.iterrows():
            name = str(r.get("name", r.get("model", "")))
            fam = str(r.get("family", "unknown"))
            rows.append(
                {
                    "name": name,
                    "family": fam,
                    "kind": "ensemble" if fam == "ensemble" else "model",
                    "mean_298": float(r.get("l1_mean_298", r.get("mean_298", 0.0))),
                    "std_298": float(r.get("l1_std_298", r.get("std_298", 0.0))),
                    "p10_298": float(r.get("l1_p10_298", r.get("p10_298", 0.0))),
                    "l2_mean_298": float(r.get("l2_mean_298", 0.0)),
                }
            )
    else:
        final_dir = s4_dir / "models_final"
        models_dir = final_dir if final_dir.exists() else (s4_dir / "models")
        if models_dir.exists():
            for jp in sorted(models_dir.glob("*.json")):
                meta = json.loads(jp.read_text(encoding="utf-8"))
                m1 = meta.get("metrics_l1", {}) or {}
                m2 = meta.get("metrics_l2", {}) or {}
                name = str(meta.get("name", jp.stem))
                rows.append(
                    {
                        "name": name,
                        "family": str(meta.get("family", "unknown")),
                        "kind": "model",
                        "mean_298": float(m1.get("mean_298", 0.0)),
                        "std_298": float(m1.get("std_298", 0.0)),
                        "p10_298": float(m1.get("p10_298", 0.0)),
                        "l2_mean_298": float(m2.get("mean_298", 0.0)),
                    }
                )
                npz_p = models_dir / f"{jp.stem}.npz"
                if npz_p.exists():
                    with np.load(npz_p) as d:
                        if "oof_mu_gain_l1" in d:
                            oof_mu_map[name] = np.asarray(d["oof_mu_gain_l1"], dtype=np.float64)

    for key, label in (
        ("nested_primary", "s4_ensemble_nested_primary"),
        ("nested_hedge", "s4_ensemble_nested_hedge"),
        ("full_primary", "s4_ensemble_full_primary"),
        ("full_hedge", "s4_ensemble_full_hedge"),
        ("layer2_ensemble", "s4_ensemble_layer2_primary"),
        ("layer2_hedge", "s4_ensemble_layer2_hedge"),
    ):
        sub = ens_data.get(key)
        if isinstance(sub, dict) and "mean_298" in sub and not any(r["name"] == label for r in rows):
            rows.append(
                {
                    "name": label,
                    "family": "ensemble",
                    "kind": "ensemble",
                    "mean_298": float(sub.get("mean_298", 0.0)),
                    "std_298": float(sub.get("std_298", 0.0)),
                    "p10_298": float(sub.get("p10_298", 0.0)),
                    "l2_mean_298": float(sub.get("l2_mean_298", 0.0)),
                }
            )

    s1_sum_p = s1_dir / "session1_summary.json"
    if s1_sum_p.exists():
        s1_sum = json.loads(s1_sum_p.read_text(encoding="utf-8"))
        d1 = s1_sum.get("layer1_all_pillars_dense", {}) or {}
        if d1 and not any(r["name"] == "s1_dense_baseline" for r in rows):
            rows.append(
                {
                    "name": "s1_dense_baseline",
                    "family": "session1_ref",
                    "kind": "baseline",
                    "mean_298": float(d1.get("mean_298", 0.0)),
                    "std_298": float(d1.get("std_298", 0.0)),
                    "p10_298": float(d1.get("p10_298", 0.0)),
                    "l2_mean_298": float(s1_sum.get("layer2_best", {}).get("mean_298", 0.0)),
                }
            )

    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = df.drop_duplicates(subset=["name"]).sort_values("mean_298", ascending=True).reset_index(drop=True)

    corr_csv = s4_dir / "correlation_matrix_mu.csv"
    corr_df: pd.DataFrame | None = None
    if corr_csv.exists():
        corr_df = pd.read_csv(corr_csv, index_col=0)
    elif len(oof_mu_map) >= 2:
        corr_df = pd.DataFrame(oof_mu_map).corr(method="pearson")

    return df, corr_df, ens_data


def generate_fig3(cfg: ProjectConfig, out_dir: Path) -> Path:
    """Fig 3: Session 4 8-Family model + ensemble leaderboard & cross-family correlation heatmap."""
    s1_dir = _resolve_s1_dir(cfg)
    lb_df, corr_df, ens_data = _load_s4_leaderboard_and_corr(cfg)

    oracle_cut = 0.7550
    s1_sum_p = s1_dir / "session1_summary.json"
    if s1_sum_p.exists():
        oracle_cut = float(
            json.loads(s1_sum_p.read_text(encoding="utf-8"))
            .get("oracle_ceiling", {})
            .get("oracle_mean_298", 0.7550)
        )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(17.2, 7.8), gridspec_kw={"width_ratios": [1.05, 1.05]}
    )

    if len(lb_df) > 0:
        y_pos = np.arange(len(lb_df))
        colors = [
            _GREEN
            if k == "ensemble"
            else (_GRAY if k == "baseline" else (_PURPLE if "ft_" in str(n) or "emb_" in str(n) else _BLUE))
            for k, n in zip(lb_df["kind"], lb_df["name"])
        ]
        ax1.barh(
            y_pos,
            lb_df["mean_298"],
            xerr=lb_df["std_298"],
            color=colors,
            alpha=0.90,
            height=0.68,
            error_kw={"ecolor": "#2D3748", "elinewidth": 1.0, "capsize": 2.2},
        )
        for idx, row in lb_df.iterrows():
            ax1.text(
                float(row["mean_298"]) + float(row["std_298"]) + 0.0022,
                idx,
                f"{row['mean_298']:.4f}",
                va="center",
                ha="left",
                fontsize=7.6,
                fontweight="bold" if row["kind"] == "ensemble" else "normal",
            )
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(lb_df["name"], fontsize=8.0)
        ax1.axvline(
            PUBLIC_BASELINE_SCORE,
            color=_RED,
            linestyle=":",
            linewidth=1.3,
            label=f"Public Baseline ({PUBLIC_BASELINE_SCORE:.5f})",
        )
        ax1.axvline(
            PRIOR_SUB_SCORE,
            color=_ORANGE,
            linestyle="--",
            linewidth=1.4,
            label=f"Prior Sub ({PRIOR_SUB_SCORE:.5f})",
        )
        ax1.axvline(
            oracle_cut,
            color=_NAVY,
            linestyle="-.",
            linewidth=1.4,
            label=f"Oracle Cut ({oracle_cut:.4f})",
        )
        min_x = max(0.50, float(lb_df["mean_298"].min() - lb_df["std_298"].max() - 0.02))
        ax1.set_xlim(min_x, oracle_cut + 0.025)
        ax1.legend(loc="lower right", fontsize=8.0, frameon=True)
    else:
        ax1.text(
            0.5,
            0.5,
            "Awaiting Session 4 models in artifacts/session4/",
            ha="center",
            va="center",
            fontsize=11,
        )

    ax1.set_xlabel("Simulated 298-Split Score (mean +- std)", fontsize=10.5, fontweight="bold")
    ax1.set_title(
        "A. Session 4 8-Family Model & Ensemble Leaderboard",
        fontsize=11.8,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )

    if corr_df is not None and len(corr_df) >= 2:
        sns.heatmap(
            corr_df.astype(float),
            ax=ax2,
            annot=True,
            fmt=".2f",
            cmap="YlGnBu",
            vmin=0.35,
            vmax=1.0,
            square=True,
            cbar_kws={"shrink": 0.78, "label": "Pearson r (OOF mu_gain)"},
            annot_kws={"size": 6.4},
        )
        ax2.tick_params(axis="x", labelsize=6.8, rotation=45)
        for lbl in ax2.get_xticklabels():
            lbl.set_horizontalalignment("right")
        ax2.tick_params(axis="y", labelsize=7.0, rotation=0)
        corr_stats = ens_data.get("correlation_stats", {}) or {}
        inter_r = ens_data.get("mean_inter_family_offdiag_corr", corr_stats.get("mean_inter_family_offdiag_mu"))
        overall_r = ens_data.get("mean_overall_offdiag_corr", corr_stats.get("mean_overall_offdiag_mu"))
        c_names = list(corr_df.columns)
        t_idx = [i for i, n in enumerate(c_names) if n.startswith(("catboost", "lgbm", "xgb", "rf_", "extratrees"))]
        nt_idx = [i for i in range(len(c_names)) if i not in t_idx]
        c_mat = corr_df.to_numpy(dtype=float)
        tree_nontree_r = float(c_mat[np.ix_(t_idx, nt_idx)].mean()) if (t_idx and nt_idx) else None
        subtitle = "B. Cross-Family OOF Correlation (mu_gain)"
        if inter_r is not None and overall_r is not None:
            if tree_nontree_r is not None:
                subtitle += f"\n(Overall={float(overall_r):.3f}, Inter-fam={float(inter_r):.3f}, Tree-vs-NonTree={tree_nontree_r:.3f})"
            else:
                subtitle += f"\n(Overall off-diag={float(overall_r):.3f}, Inter-family={float(inter_r):.3f})"
        ax2.set_title(subtitle, fontsize=10.8, fontweight="bold", color=_NAVY, pad=10)
    else:
        ax2.text(0.5, 0.5, "Awaiting correlation_matrix_mu.csv", ha="center", va="center", fontsize=11)
        ax2.set_title(
            "B. Cross-Family OOF Correlation (mu_gain)",
            fontsize=11.8,
            fontweight="bold",
            color=_NAVY,
            pad=10,
        )

    fig.suptitle(
        "Session 4 Multi-View 8-Family Diversity, Leaderboard & Ensemble Gain",
        fontsize=14.0,
        fontweight="bold",
        color=_NAVY,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = out_dir / "fig3_8family_leaderboard_and_corr_heatmap.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig4(cfg: ProjectConfig, out_dir: Path) -> Path:
    """Fig 4: Session 4 temperature calibration curve & Q/R/Harmonic cutoff tradeoff."""
    s4_dir = _resolve_s4_dir(cfg)
    cal_path = s4_dir / "calibration_curve.csv"
    cut_path = s4_dir / "cutoff_tradeoff.csv"
    ens_path = s4_dir / "ensemble_summary.json"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8))

    full_primary_score: float | None = None
    full_hedge_score: float | None = None
    if ens_path.exists():
        ens = json.loads(ens_path.read_text(encoding="utf-8"))
        if isinstance(ens.get("full_primary"), dict) and "mean_298" in ens["full_primary"]:
            full_primary_score = float(ens["full_primary"]["mean_298"])
        if isinstance(ens.get("full_hedge"), dict) and "mean_298" in ens["full_hedge"]:
            full_hedge_score = float(ens["full_hedge"]["mean_298"])

    if cal_path.exists():
        cal_df = pd.read_csv(cal_path)
        t_col = "temperature" if "temperature" in cal_df.columns else cal_df.columns[0]
        score_col = (
            "mean_298"
            if "mean_298" in cal_df.columns
            else ("score" if "score" in cal_df.columns else None)
        )
        ll_col = (
            "oof_logloss"
            if "oof_logloss" in cal_df.columns
            else ("logloss_cal" if "logloss_cal" in cal_df.columns else ("logloss" if "logloss" in cal_df.columns else None))
        )

        t_vals = cal_df[t_col].to_numpy(dtype=float)
        if score_col:
            s_vals = cal_df[score_col].to_numpy(dtype=float)
            ax1.plot(
                t_vals,
                s_vals,
                marker="o",
                color=_BLUE,
                linewidth=2.2,
                label="Prob-Derived 298-Split Score",
            )
            best_i = int(np.argmax(s_vals))
            ax1.scatter(
                [t_vals[best_i]],
                [s_vals[best_i]],
                color=_TEAL,
                s=85,
                zorder=5,
                label=f"Peak T={t_vals[best_i]:.2f} ({s_vals[best_i]:.4f})",
            )
            if full_primary_score is not None:
                ax1.axhline(
                    full_primary_score,
                    color=_GREEN,
                    linestyle="--",
                    linewidth=1.4,
                    label=f"Final Primary ({full_primary_score:.4f})",
                )
            if full_hedge_score is not None:
                ax1.axhline(
                    full_hedge_score,
                    color=_PURPLE,
                    linestyle="-.",
                    linewidth=1.2,
                    label=f"Final Hedge ({full_hedge_score:.4f})",
                )
            y_lo = float(np.min(s_vals)) - 0.012
            y_hi = max(float(np.max(s_vals)), full_primary_score or 0.0) + 0.012
            ax1.set_ylim(y_lo, y_hi)
            ax1.set_ylabel("Simulated 298-Split Score", fontsize=10.5, fontweight="bold", color=_BLUE)

        if ll_col:
            ax1_r = ax1.twinx()
            ax1_r.grid(False)
            ll_vals = cal_df[ll_col].to_numpy(dtype=float)
            ax1_r.plot(
                t_vals,
                ll_vals,
                marker="s",
                linestyle=":",
                color=_ORANGE,
                linewidth=2.0,
                label="OOF Calibrated LogLoss",
            )
            best_ll = int(np.argmin(ll_vals))
            ax1_r.scatter(
                [t_vals[best_ll]],
                [ll_vals[best_ll]],
                color=_RED,
                s=75,
                zorder=5,
                label=f"Min NLL T*={t_vals[best_ll]:.2f} ({ll_vals[best_ll]:.4f})",
            )
            ax1_r.set_ylim(float(np.min(ll_vals)) - 0.04, float(np.max(ll_vals)) + 0.08)
            ax1_r.set_ylabel(
                "OOF Multinomial NLL (LogLoss)", fontsize=10.5, fontweight="bold", color=_ORANGE
            )
            h1, l1 = ax1.get_legend_handles_labels()
            h2, l2 = ax1_r.get_legend_handles_labels()
            ax1.legend(
                h1 + h2,
                l1 + l2,
                loc="upper center",
                bbox_to_anchor=(0.55, 0.98),
                fontsize=7.8,
                frameon=True,
            )
        else:
            ax1.legend(loc="best", fontsize=8.2, frameon=True)
        ax1.set_xlabel("Temperature Parameter T", fontsize=10.5, fontweight="bold")
    else:
        ax1.text(0.5, 0.5, "Awaiting artifacts/session4/calibration_curve.csv", ha="center", va="center")

    ax1.set_title(
        "A. Temperature Calibration Sensitivity (T)",
        fontsize=11.8,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )

    if cut_path.exists():
        cut_df = pd.read_csv(cut_path)
        k_col = (
            "kept_pct"
            if "kept_pct" in cut_df.columns
            else ("kept_frac" if "kept_frac" in cut_df.columns else cut_df.columns[0])
        )
        k_vals = cut_df[k_col].to_numpy(dtype=float)
        if np.max(k_vals) <= 1.05:
            k_vals = k_vals * 100.0
        q_col = "mean_Q" if "mean_Q" in cut_df.columns else ("Q" if "Q" in cut_df.columns else "q")
        r_col = "mean_R" if "mean_R" in cut_df.columns else ("R" if "R" in cut_df.columns else "r")
        sc_col = (
            "mean_298"
            if "mean_298" in cut_df.columns
            else ("score" if "score" in cut_df.columns else "Score")
        )

        ax2.plot(k_vals, cut_df[q_col].to_numpy(dtype=float), marker="^", color=_TEAL, linewidth=1.9, label="Relevance (Q)")
        ax2.plot(k_vals, cut_df[r_col].to_numpy(dtype=float), marker="v", color=_ORANGE, linewidth=1.9, label="Coverage (R)")
        sc_arr = cut_df[sc_col].to_numpy(dtype=float)
        ax2.plot(k_vals, sc_arr, marker="o", color=_NAVY, linewidth=2.5, label="Harmonic Score 2QR/(Q+R)")

        opt_i = int(np.argmax(sc_arr))
        ax2.axvline(
            k_vals[opt_i],
            color=_GREEN,
            linestyle="--",
            linewidth=1.4,
            label=f"Peak Kept={k_vals[opt_i]:.1f}% (Score={sc_arr[opt_i]:.4f})",
        )
        ax2.scatter([k_vals[opt_i]], [sc_arr[opt_i]], color=_GREEN, s=85, zorder=5)
        ax2.set_xlabel("Recommended Papers Kept (%)", fontsize=10.5, fontweight="bold")
        ax2.set_ylabel("Metric Value", fontsize=10.5, fontweight="bold")
        ax2.set_ylim(0.30, 1.03)
        ax2.legend(loc="best", fontsize=8.3, frameon=True)
    else:
        ax2.text(0.5, 0.5, "Awaiting artifacts/session4/cutoff_tradeoff.csv", ha="center", va="center")

    ax2.set_title(
        "B. Relevance (Q), Coverage (R) & Score vs. Kept %",
        fontsize=11.8,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    fig.suptitle(
        "Session 4 Post-Processing Calibration & Bayes-Optimal Cutoff Tradeoff",
        fontsize=13.8,
        fontweight="bold",
        color=_NAVY,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = out_dir / "fig4_calibration_and_cutoff_tradeoff.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig5(cfg: ProjectConfig, out_dir: Path) -> Path:
    """Fig 5: Forensic comparison of Session 4 submission.csv vs 063457 (S2 Hedge) and 064833 Baseline."""
    _, te, _, doi_te = _load_clean_and_doi(cfg)
    base_064833_p = _resolve_baseline_064833_path(cfg)
    s2_hedge_p = _resolve_s2_hedge_063457_path(cfg)
    s4_prim_p = cfg.submissions_dir / "submission.csv"

    df = te[["id", "venue", "is_author_missing", "is_non_paper_header", "clean_title"]].copy()
    df["sub_venue"] = doi_te["sub_venue"].to_numpy()

    for col, path in (
        ("prio_064833", base_064833_p),
        ("prio_063457", s2_hedge_p),
        ("prio_s4", s4_prim_p),
    ):
        if path.exists():
            sub_df = pd.read_csv(path).rename(columns={"priority": col})
            df = df.merge(sub_df[["id", col]], on="id", how="left")
        else:
            df[col] = 0.0
        df[col] = df[col].fillna(0.0).astype(float)

    df["kept_064833"] = (df["prio_064833"] > 0.0).astype(float) * 100.0
    df["kept_063457"] = (df["prio_063457"] > 0.0).astype(float) * 100.0
    df["kept_s4"] = (df["prio_s4"] > 0.0).astype(float) * 100.0

    slices: list[tuple[str, pd.Series]] = []
    for v in sorted(df["venue"].unique()):
        slices.append((v.upper(), df["venue"] == v))
    slices.append(("Auth=Present", df["is_author_missing"] == 0))
    slices.append(("Auth=Missing", df["is_author_missing"] == 1))
    if (df["sub_venue"] == "lmcs_in_lics").any():
        slices.append(("lmcs_in_lics", df["sub_venue"] == "lmcs_in_lics"))

    s_labels, p_base, p_s2, p_s4 = [], [], [], []
    for lbl, mask in slices:
        s_labels.append(f"{lbl}\n(n={int(mask.sum())})")
        p_base.append(float(df.loc[mask, "kept_064833"].mean()))
        p_s2.append(float(df.loc[mask, "kept_063457"].mean()))
        p_s4.append(float(df.loc[mask, "kept_s4"].mean()))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.8, 6.6), gridspec_kw={"width_ratios": [1.1, 1.05]}
    )

    x = np.arange(len(s_labels))
    w = 0.27
    b1 = ax1.bar(x - w, p_base, width=w, color=_GRAY, alpha=0.85, label="064833 Baseline")
    b2 = ax1.bar(x, p_s2, width=w, color=_ORANGE, alpha=0.88, label="063457 (S2 Hedge)")
    b3 = ax1.bar(x + w, p_s4, width=w, color=_BLUE, alpha=0.92, label="Session 4 Primary")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.9,
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.0,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(s_labels, fontsize=8.4)
    ax1.set_ylabel("Recommended Kept Rate (%)", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, 114)
    ax1.set_title(
        "A. Kept % by Venue, Missing Author & lmcs_in_lics",
        fontsize=11.8,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Panel B: Rescued LICS/CAV short papers & spotlight IDs (1372, 1626)
    spot_ids = [1372, 1626]
    lics_cav_rescue = df[
        df["venue"].isin(["lics", "cav"])
        & (df["is_non_paper_header"] == 0)
        & (df["prio_s4"] > 0.0)
        & ((df["prio_063457"] == 0.0) | (df["prio_064833"] == 0.0))
    ].copy()
    lics_cav_rescue["rescue_score"] = (
        df["prio_s4"] - np.minimum(df["prio_063457"], df["prio_064833"])
    )
    lics_cav_rescue = lics_cav_rescue.sort_values("rescue_score", ascending=False)

    show_ids = list(dict.fromkeys(spot_ids + lics_cav_rescue["id"].astype(int).tolist()[:12]))
    sub_b = df[df["id"].isin(show_ids)].copy()
    sub_b["is_spot"] = sub_b["id"].isin(spot_ids).astype(int)
    sub_b["gain_vs_min"] = sub_b["prio_s4"] - np.minimum(sub_b["prio_063457"], sub_b["prio_064833"])
    sub_b = sub_b.sort_values(["is_spot", "gain_vs_min"], ascending=[False, False]).head(14)

    y_b = np.arange(len(sub_b))
    h_b = 0.27
    ax2.barh(y_b - h_b, sub_b["prio_064833"], height=h_b, color=_GRAY, alpha=0.85, label="064833 Baseline")
    ax2.barh(y_b, sub_b["prio_063457"], height=h_b, color=_ORANGE, alpha=0.88, label="063457 (S2 Hedge)")
    ax2.barh(y_b + h_b, sub_b["prio_s4"], height=h_b, color=_TEAL, alpha=0.92, label="Session 4 Primary")

    y_lbls = []
    for r in sub_b.itertuples(index=False):
        tag = "[SPOT]" if int(r.id) in spot_ids else "[RESCUED]"
        short_t = str(r.clean_title)[:28].rstrip()
        y_lbls.append(f"ID {int(r.id)} ({r.venue.upper()}) {tag}\n{short_t}...")

    ax2.set_yticks(y_b)
    ax2.set_yticklabels(y_lbls, fontsize=7.6)
    ax2.invert_yaxis()
    ax2.set_xlabel("Assigned Priority ([0, 10])", fontsize=10.5, fontweight="bold")
    ax2.set_title(
        "B. Spotlight Fixes (1372, 1626) & Rescued LICS/CAV Papers",
        fontsize=11.8,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    ax2.legend(loc="lower right", fontsize=8.5, frameon=True)

    fig.suptitle(
        "Forensic Submission Comparison: Session 4 Primary vs. 063457 (S2 Hedge) & 064833 Baseline",
        fontsize=13.6,
        fontweight="bold",
        color=_NAVY,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = out_dir / "fig5_forensic_submission_comparison.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_session4_figures(
    cfg: ProjectConfig | None = None,
    out_dir: Path | None = None,
) -> list[Path]:
    """Generate all 5 Session 4 300-DPI PNG figures."""
    cfg = cfg or load_config("configs/session4.yaml")
    fig_dir = out_dir or _resolve_figures_dir(cfg)
    fig_dir.mkdir(parents=True, exist_ok=True)
    return [
        generate_fig1(cfg, fig_dir),
        generate_fig2(cfg, fig_dir),
        generate_fig3(cfg, fig_dir),
        generate_fig4(cfg, fig_dir),
        generate_fig5(cfg, fig_dir),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Session 4 300-DPI PNG figures.")
    parser.add_argument("--config", type=str, default=None, help="YAML config path.")
    parser.add_argument("--out-dir", type=str, default=None, help="Output figures directory.")
    args = parser.parse_args(argv)

    cfg_path = args.config
    if cfg_path is None:
        cand = _PROJECT_ROOT / "configs" / "session4.yaml"
        if cand.exists():
            cfg_path = str(cand)
    cfg = load_config(cfg_path)
    paths = generate_all_session4_figures(
        cfg=cfg, out_dir=Path(args.out_dir) if args.out_dir else None
    )
    for p in paths:
        print(f"Generated figure: {p} ({p.stat().st_size / 1024.0:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
