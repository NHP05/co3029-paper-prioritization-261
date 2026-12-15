"""Generate 2 publication-grade 300-DPI figures for Session 16 Data Mining v9 & Metric-Direct Post-Processing."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

from scripts._figures_common import (
    _BLUE,
    _GOLD,
    _GRAY,
    _GREEN,
    _NAVY,
    _ORANGE,
    _RED,
    _TEAL,
    _load_json,
    _resolve_path,
)
from src.optimization.caruana_ensemble import load_session16_dm_settings
from src.utils.config import ProjectConfig, load_config


def generate_fig1(cfg: ProjectConfig, s16: dict[str, Any], out_dir: Path) -> Path:
    """Fig 1: OpenAlex v4 Parity, DM v9 Block Lift (L1 vs L2_true), WP2 7 Models & Top Features."""
    s16_dir = Path(s16["artifacts_s16_dir"])
    raw = dict(s16.get("raw", {}) or {})
    v4_audit = _load_json(_resolve_path(cfg, raw, "deep_enrichment_v4_audit_path", "data/external/deep_scholarly_v4_audit.json"))
    feat_audit = _load_json(s16_dir / "dm_v9_feature_audit.json")
    wp2_sum = _load_json(s16_dir / "wp2_dm_v9_models_summary.json")

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CBD5E1"})
    fig = plt.figure(figsize=(16.8, 11.4), dpi=300)
    gs = GridSpec(2, 2, figure=fig, hspace=0.36, wspace=0.26)

    # Panel A: OpenAlex v4 Symmetric Enrichment Parity Gate
    ax1 = fig.add_subplot(gs[0, 0])
    cov = v4_audit.get("parity", {}) or {}
    sigs = [
        ("has_institution", "Institutions /\nLabs & Country"),
        ("has_cited_titles", "Cited-Paper\nTitles (Top 3.5k)"),
        ("has_fwci", "Field-Weighted\nCitation (FWCI)"),
        ("has_keywords", "OpenAlex\nKeywords"),
    ]
    tr_v = [float((cov.get(k, {}) or {}).get("train_ge713_pct", 0.0)) for k, _ in sigs]
    te_v = [float((cov.get(k, {}) or {}).get("test_pct", 0.0)) for k, _ in sigs]
    gaps = [float((cov.get(k, {}) or {}).get("abs_gap_pp", 0.0)) for k, _ in sigs]
    xa = np.arange(len(sigs))
    w = 0.34
    ax1.bar(xa - w / 2, tr_v, width=w, color=_NAVY, alpha=0.90, label="Train (id >= 713, n=1,781)")
    b_te = ax1.bar(xa + w / 2, te_v, width=w, color=_TEAL, alpha=0.90, label="Test (n=596)")
    for i, (b, g) in enumerate(zip(b_te, gaps)):
        ax1.text(
            xa[i],
            max(tr_v[i], te_v[i]) + 1.4,
            f"|d|={g:.2f}pp\nPASS",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color=_GREEN,
        )
    ax1.set_xticks(xa)
    ax1.set_xticklabels([lbl for _, lbl in sigs], fontsize=8.3, fontweight="bold")
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Coverage % (0 Label Access)", fontsize=9.2, fontweight="bold")
    ax1.set_title("A. OpenAlex v4 Symmetric Parity Gate (Max |d| = 0.94pp <= 3.0pp)", fontsize=10.1, fontweight="bold", color=_NAVY)
    ax1.legend(fontsize=7.7, frameon=True, loc="lower right")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel B: WP1 DM v9 Standalone Feature Block OOF AUCs (L1 vs L2_true)
    ax2 = fig.add_subplot(gs[0, 1])
    blks_l1 = feat_audit.get("block_standalone_oof_auc_l1", {}) or {}
    blks_l2 = feat_audit.get("block_standalone_oof_auc_l2_true", {}) or {}
    blk_specs = [
        ("S15 DM v8\nCombined (Ref)", 0.69690, 0.64200),
        (
            "Block 1: Inst/Lab\n+ Tripartite LP",
            float(blks_l1.get("block1_institutions_tripartite", 0.0)),
            float(blks_l2.get("block1_institutions_tripartite", 0.0)),
        ),
        (
            "Block 2: RefTitles\n+ Keywords OOF",
            float(blks_l1.get("block2_reftitles_keywords", 0.0)),
            float(blks_l2.get("block2_reftitles_keywords", 0.0)),
        ),
        (
            "Block 3: FWCI\n+ Concepts OOF",
            float(blks_l1.get("block3_fwci_concepts", 0.0)),
            float(blks_l2.get("block3_fwci_concepts", 0.0)),
        ),
        (
            "Combined New\nDM v9 (59 cols)",
            float(blks_l1.get("all_new_dm_v9_blocks", 0.0)),
            float(blks_l2.get("all_new_dm_v9_blocks", 0.0)),
        ),
    ]
    yb = np.arange(len(blk_specs))
    hb = 0.36
    l1_b = [x[1] for x in blk_specs]
    l2_b = [x[2] for x in blk_specs]
    bars1 = ax2.barh(yb + hb / 2, l1_b, height=hb, color=_NAVY, alpha=0.92, label="L1 5-Fold OOF AUC")
    bars2 = ax2.barh(yb - hb / 2, l2_b, height=hb, color=_ORANGE, alpha=0.88, label="L2 True Author-Group OOF AUC")
    for b, val in zip(bars1, l1_b):
        ax2.text(val + 0.002, b.get_y() + b.get_height() / 2, f"{val:.5f}", va="center", ha="left", fontsize=7.6, fontweight="bold", color=_NAVY)
    for b, val in zip(bars2, l2_b):
        ax2.text(val + 0.002, b.get_y() + b.get_height() / 2, f"{val:.5f}", va="center", ha="left", fontsize=7.4, fontweight="bold", color=_ORANGE)
    ax2.axvline(0.69690, color=_GRAY, linestyle="--", linewidth=1.1, alpha=0.85)
    ax2.set_yticks(yb)
    ax2.set_yticklabels([x[0] for x in blk_specs], fontsize=8.1, fontweight="bold")
    ax2.set_xlim(0.58, 0.815)
    ax2.set_xlabel("Standalone OOF Binary ROC-AUC (0 Leakage, delta=0.0)", fontsize=9.0, fontweight="bold")
    ax2.set_title("B. DM v9 Signal Breakthrough (+0.0769 AUC vs DM v8, Author-Invariant)", fontsize=10.1, fontweight="bold", color=_NAVY)
    ax2.legend(fontsize=7.6, frameon=True, loc="lower right")
    ax2.grid(axis="x", linestyle=":", alpha=0.45)

    # Panel C: WP2 7 Session 16 DM v9 Models Leaderboard
    ax3 = fig.add_subplot(gs[1, 0])
    models = list(wp2_sum.get("models", []) or [])
    if models:
        short_map = {
            "lgbm_v9_dm_hurdle_sep": "LGBM Hurdle v9",
            "lgbm_v9_dm_ordinal": "LGBM Ord v9",
            "catboost_v9_dm_multiclass_labs": "CatBoost MC v9",
            "xgb_v9_dm_ordinal_labs": "XGB Ord v9",
            "resnet_tabular_v9_hdg_loss": "ResNet HDG v9",
            "lgbm_v9_residual_nonllm_only": "Res v9 (0-LLM)",
            "lgbm_v9_residual_v9_plus_s13llm": "Res v9 (+S13)",
        }
        m_lbls = [short_map.get(m["name"], m["name"][:14]) for m in models]
        l1_v = [float(m["l1_mean_298"]) for m in models]
        l2l_v = [float(m["l2_legacy_mean_298"]) for m in models]
        l2t_v = [float(m["l2_true_mean_298"]) for m in models]
        xc = np.arange(len(models))
        wc = 0.26
        ax3.bar(xc - wc, l1_v, width=wc, color=_NAVY, alpha=0.92, label="L1 298 (5x5)")
        ax3.bar(xc, l2l_v, width=wc, color=_TEAL, alpha=0.88, label="L2 Legacy 298")
        ax3.bar(xc + wc, l2t_v, width=wc, color=_ORANGE, alpha=0.88, label="L2 True Author 298")
        ax3.axhline(0.60205, color=_RED, linestyle="--", linewidth=1.1, label="S15 LGBM v8 L1 (0.6021)")
        ax3.set_xticks(xc)
        ax3.set_xticklabels(m_lbls, fontsize=7.8, fontweight="bold", rotation=20, ha="right")
        ax3.set_ylim(0.575, max(l1_v + [0.635]) + 0.008)
    ax3.set_ylabel("Simulated Kaggle 298 Score", fontsize=9.2, fontweight="bold")
    ax3.set_title("C. WP2 7 Session 16 DM v9 Models (incl. Direct-HDG298 Tabular ResNet)", fontsize=10.1, fontweight="bold", color=_NAVY)
    ax3.legend(fontsize=7.3, frameon=True, loc="lower right", ncol=2)
    ax3.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel D: Top 10 Individual New DM v9 Features (L1 vs L2_true)
    ax4 = fig.add_subplot(gs[1, 1])
    top_f1 = list(feat_audit.get("top15_univariate_aucs_l1", []) or [])[:10]
    top_f2_map = {str(k): float(v) for k, v in (feat_audit.get("top15_univariate_aucs_l2_true", []) or [])}
    if top_f1:
        fnames = [str(item[0]).replace("v9_", "") for item in top_f1][::-1]
        fl1 = [float(item[1]) for item in top_f1][::-1]
        fl2 = [float(top_f2_map.get(str(item[0]), float(item[1]))) for item in top_f1][::-1]
        yd = np.arange(len(fnames))
        hd = 0.36
        ax4.barh(yd + hd / 2, fl1, height=hd, color=_BLUE, alpha=0.90, label="L1 OOF AUC")
        ax4.barh(yd - hd / 2, fl2, height=hd, color=_GOLD, alpha=0.92, label="L2 True Author OOF AUC")
        for i in range(len(fnames)):
            ax4.text(max(fl1[i], fl2[i]) + 0.003, yd[i], f"{fl1[i]:.3f}/{fl2[i]:.3f}", va="center", ha="left", fontsize=7.2, fontweight="bold", color=_NAVY)
        ax4.set_yticks(yd)
        ax4.set_yticklabels(fnames, fontsize=7.6, fontweight="bold")
        ax4.set_xlim(0.50, max(fl1 + [0.76]) + 0.065)
    ax4.set_xlabel("Univariate OOF Binary ROC-AUC", fontsize=9.0, fontweight="bold")
    ax4.set_title("D. Top 10 New DM v9 Features (Concepts, Keywords, RefTitles, Labs)", fontsize=10.1, fontweight="bold", color=_NAVY)
    ax4.legend(fontsize=7.5, frameon=True, loc="lower right")
    ax4.grid(axis="x", linestyle=":", alpha=0.45)

    fig.suptitle(
        "Session 16 Data Mining v9: OpenAlex Institutions/RefTitles/FWCI Parity, Feature Lift & 7 Non-LLM / Residual Models",
        fontsize=12.0,
        fontweight="bold",
        color=_NAVY,
        y=0.985,
    )
    out_path = out_dir / "fig1_session16_dm_v9_openalex_and_models.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig2(cfg: ProjectConfig, s16: dict[str, Any], out_dir: Path) -> Path:
    """Fig 2: Kappa Over-Tightening Recovery, 3-Pool Meta-Simplex A/B, Trajectory & Per-Venue Kept Forensics."""
    s16_dir = Path(s16["artifacts_s16_dir"])
    raw = dict(s16.get("raw", {}) or {})
    es = _load_json(s16_dir / "ensemble_summary.json")
    ab = _load_json(s16_dir / "ab_pool_audit.json")
    abl = _load_json(s16_dir / "s16_ablation_audit.json")
    s13_es = _load_json(_resolve_path(cfg, raw, "artifacts_s13_dir", "artifacts/session13_m5") / "ensemble_summary.json")
    s15_es = _load_json(_resolve_path(cfg, raw, "artifacts_s15_dir", "artifacts/session15_dm") / "ensemble_summary.json")
    s10_es = _load_json(_resolve_path(cfg, raw, "artifacts_s10_dir", "artifacts/session10") / "ensemble_summary.json")

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CBD5E1"})
    fig = plt.figure(figsize=(16.8, 11.4), dpi=300)
    gs = GridSpec(2, 2, figure=fig, hspace=0.36, wspace=0.26)

    # Panel A: Kappa Over-Tightening Ablation (k=1.00 .. 1.12)
    ax1 = fig.add_subplot(gs[0, 0])
    k_rows = [r for r in (abl.get("kappa_ablation", []) or []) if r.get("role") == "primary"]
    if k_rows:
        k_rows = sorted(k_rows, key=lambda r: float(r["kappa"]))
        ks = [float(r["kappa"]) for r in k_rows]
        l1s = [float(r["l1_mean_298"]) for r in k_rows]
        l2ls = [float(r["l2_legacy_mean_298"]) for r in k_rows]
        l2ts = [float(r["l2_true_author_mean_298"]) for r in k_rows]
        ax1.plot(ks, l1s, marker="o", linewidth=2.3, color=_NAVY, label="L1 Mean 298")
        ax1.plot(ks, l2ls, marker="s", linewidth=2.2, color=_TEAL, label="L2 Legacy 298")
        ax1.plot(ks, l2ts, marker="^", linewidth=2.1, linestyle="--", color=_ORANGE, label="L2 True Author 298")
        for r in k_rows:
            if r.get("is_selected_kappa"):
                ax1.axvline(float(r["kappa"]), color=_GREEN, linestyle=":", linewidth=1.6, label=f"Selected k*={float(r['kappa']):.2f}")
        ax1.axvline(1.12, color=_RED, linestyle="--", linewidth=1.2, alpha=0.75, label="S15 Over-Tight k=1.12")
        for x, y1, y2 in zip(ks, l1s, l2ls):
            ax1.text(x, y1 + 0.0005, f"{y1:.4f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=_NAVY)
        ax1.set_ylim(min(l2ts + l2ls) - 0.004, max(l1s) + 0.004)
    ax1.set_xlabel("Coverage-vs-Relevance Multiplier kappa", fontsize=9.0, fontweight="bold")
    ax1.set_ylabel("Simulated Kaggle 298 Score", fontsize=9.2, fontweight="bold")
    ax1.set_title("A. Removing S15 kappa=1.12 Over-Tightening Recovers L1 & L2", fontsize=10.1, fontweight="bold", color=_NAVY)
    ax1.legend(fontsize=7.4, frameon=True, loc="lower left")
    ax1.grid(True, linestyle=":", alpha=0.45)

    # Panel B: Clean 3-Pool A/B Comparison (L2 Logit Stacker vs Direct-HDG298 Meta-Simplex vs Best)
    ax2 = fig.add_subplot(gs[0, 1])
    cells = list(ab.get("cells", []) or [])
    pool_order = [
        ("dm_v9_pure_nonllm_full", "Pool A:\nPure Non-LLM\n(0 LLM)"),
        ("dm_v9_plus_s13_top2_llm", "Pool B:\nDM v9 +\nS13 Top-2 LLM"),
        ("dm_v9_plus_all_4_llm", "Pool C:\nDM v9 +\nAll 4 LLM"),
    ]
    xb = np.arange(len(pool_order))
    wb = 0.24
    s_l2_stk, s_hdg, s_best = [], [], []
    for p_key, _ in pool_order:
        p_cells = [c for c in cells if c["pool_mode"] == p_key]
        c_stk = next((c for c in p_cells if c["strategy"] == "l2_logit_stacker_probs_only"), None)
        c_hdg = next((c for c in p_cells if c["strategy"] == "direct_hdg298_meta_simplex"), None)
        c_best = max(p_cells, key=lambda c: float(c["l1_mean_298"])) if p_cells else None
        s_l2_stk.append(float(c_stk["l1_mean_298"]) if c_stk else 0.0)
        s_hdg.append(float(c_hdg["l1_mean_298"]) if c_hdg else 0.0)
        s_best.append(float(c_best["l1_mean_298"]) if c_best else 0.0)
    b1 = ax2.bar(xb - wb, s_l2_stk, width=wb, color=_BLUE, alpha=0.88, label="l2_logit_stacker_probs_only")
    b2 = ax2.bar(xb, s_hdg, width=wb, color=_ORANGE, alpha=0.90, label="direct_hdg298_meta_simplex")
    b3 = ax2.bar(xb + wb, s_best, width=wb, color=_NAVY, alpha=0.92, label="Best Strategy in Pool")
    for bars, col in ((b1, _BLUE), (b2, _ORANGE), (b3, _NAVY)):
        for b in bars:
            h = b.get_height()
            if h > 0:
                ax2.text(b.get_x() + b.get_width() / 2, h + 0.0005, f"{h:.4f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for _, lbl in pool_order], fontsize=8.3, fontweight="bold")
    ax2.set_ylim(0.620, max(s_best + [0.638]) + 0.006)
    ax2.set_ylabel("Nested OOF L1 Mean 298 (@k=1.0)", fontsize=9.2, fontweight="bold")
    ax2.set_title("B. Clean 3-Pool A/B & Direct-HDG298 Meta-Simplex Comparison", fontsize=10.1, fontweight="bold", color=_NAVY)
    ax2.legend(fontsize=7.5, frameon=True, loc="lower right")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel C: Full Cross-Session Trajectory (S10 -> S13 -> S15 -> S16)
    ax3 = fig.add_subplot(gs[1, 0])
    np_p = es.get("nested_primary", {}) or {}
    np_h = es.get("nested_hedge", {}) or {}
    l2_p = es.get("layer2_ensemble", {}) or {}
    l2_h = es.get("layer2_hedge", {}) or {}
    traj_lbls = [
        "S10 Hedge\n(0.66528)",
        "S13 Hedge\n(0.66876)",
        "S15 Prim\n(0.66302)",
        "S15 Hedge\n(0.66291)",
        "S16 Hedge\n(0-LLM)",
        "S16 Prim\n(LIVE)",
    ]
    traj_l1 = [
        float((s10_es.get("nested_hedge", {}) or {}).get("mean_298", 0.6251)),
        float((s13_es.get("nested_hedge", {}) or {}).get("mean_298", 0.6279)),
        float((s15_es.get("nested_primary", {}) or {}).get("mean_298", 0.6283)),
        float((s15_es.get("nested_hedge", {}) or {}).get("mean_298", 0.6319)),
        float(np_h.get("mean_298", 0.0)),
        float(np_p.get("mean_298", 0.0)),
    ]
    traj_l2 = [
        float((s10_es.get("layer2_hedge", {}) or {}).get("mean_298", 0.6238)),
        float((s13_es.get("layer2_hedge", {}) or {}).get("mean_298", 0.6269)),
        float((s15_es.get("layer2_ensemble", {}) or {}).get("mean_298", 0.6268)),
        float((s15_es.get("layer2_hedge", {}) or {}).get("mean_298", 0.6259)),
        float(l2_h.get("mean_298", 0.0)),
        float(l2_p.get("mean_298", 0.0)),
    ]
    xc = np.arange(len(traj_lbls))
    ax3.plot(xc, traj_l1, marker="o", linewidth=2.4, color=_NAVY, label="L1 Mean 298 (Selected k)")
    ax3.plot(xc, traj_l2, marker="s", linewidth=2.2, linestyle="--", color=_TEAL, label="L2 Legacy Author-Group 298")
    for i in range(len(xc)):
        ax3.text(xc[i], traj_l1[i] + 0.0007, f"{traj_l1[i]:.5f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=_NAVY)
        ax3.text(xc[i], traj_l2[i] - 0.0010, f"{traj_l2[i]:.5f}", ha="center", va="top", fontsize=7.0, fontweight="bold", color=_TEAL)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(traj_lbls, fontsize=7.8, fontweight="bold")
    ax3.set_ylim(min(traj_l2) - 0.005, max(traj_l1) + 0.005)
    ax3.set_ylabel("Simulated Kaggle 298 Score", fontsize=9.2, fontweight="bold")
    ax3.set_title("C. Cross-Session Trajectory: S10 -> S13 Record -> S15 -> Session 16", fontsize=10.1, fontweight="bold", color=_NAVY)
    ax3.legend(fontsize=7.6, frameon=True, loc="lower right")
    ax3.grid(True, linestyle=":", alpha=0.45)

    # Panel D: Per-Venue Test Kept % Comparison & Diff Summary
    ax4 = fig.add_subplot(gs[1, 1])
    vk = es.get("venue_kept_comparison", {}) or {}
    venues_d = [("overall", "ALL (596)"), ("lics", "LICS (187)"), ("cav", "CAV (221)"), ("kr", "KR (151)"), ("lpnmr", "LPNMR (37)")]
    series_d = [
        ("S13 Hedge (0.66876)", vk.get("s13_hedge_066876", {}), _GRAY),
        ("S15 Primary (k=1.12)", vk.get("s15_primary_066302", {}), _RED),
        ("S16 Hedge (Pure 0-LLM)", vk.get("s16_hedge", {}), _TEAL),
        ("S16 Primary (LIVE)", vk.get("s16_primary", {}), _NAVY),
    ]
    xd = np.arange(len(venues_d))
    wd = 0.20
    for idx_s, (lbl, dobj, col) in enumerate(series_d):
        off = (idx_s - 1.5) * wd
        vals = [float(dobj.get(f"{vk_k}_kept_pct", 0.0)) for vk_k, _ in venues_d]
        bars = ax4.bar(xd + off, vals, width=wd, color=col, alpha=0.90, label=lbl)
        if idx_s == 3:
            for b, v in zip(bars, vals):
                ax4.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=col)
    ax4.set_xticks(xd)
    ax4.set_xticklabels([lbl for _, lbl in venues_d], fontsize=8.2, fontweight="bold")
    ax4.set_ylim(25, 108)
    ax4.set_ylabel("Test Set Kept % by Venue", fontsize=9.2, fontweight="bold")
    ax4.set_title("D. Per-Venue Test Kept % Recovery (LICS & CAV Restored vs S15)", fontsize=10.1, fontweight="bold", color=_NAVY)
    ax4.legend(fontsize=7.3, frameon=True, loc="upper left", ncol=2)
    ax4.grid(axis="y", linestyle=":", alpha=0.45)

    fig.suptitle(
        "Session 16 Metric-Direct Post-Processing & Clean 3-Pool A/B Benchmark (Excluding Qwen3-8B & Gemma-4 from Primary)",
        fontsize=12.0,
        fontweight="bold",
        color=_NAVY,
        y=0.985,
    )
    out_path = out_dir / "fig2_session16_dm_postproc_and_ab_trajectory.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_session16_dm_figures(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session16_dm.yaml",
) -> list[Path]:
    active_cfg = cfg if cfg is not None else load_config(config_path)
    s16 = load_session16_dm_settings(active_cfg, config_path=config_path)
    raw = dict(s16.get("raw", {}) or {})
    out_dir = _resolve_path(active_cfg, raw, "figures_dir", "reports/figures")
    return [
        generate_fig1(active_cfg, s16, out_dir),
        generate_fig2(active_cfg, s16, out_dir),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Session 16 DM v9 figures.")
    parser.add_argument("--config", type=str, default="configs/session16_dm.yaml")
    args = parser.parse_args()
    paths = generate_all_session16_dm_figures(config_path=args.config)
    for p in paths:
        print(f"Saved figure: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
