"""Generate 2 publication-grade 300-DPI figures for Session 15 Data Mining Core Breakthrough."""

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
from src.optimization.caruana_ensemble import load_session15_dm_settings
from src.utils.config import ProjectConfig, load_config


def generate_fig1(cfg: ProjectConfig, s15: dict[str, Any], out_dir: Path) -> Path:
    """Fig 1: WP0 Parquet Bugfix, WP1 DM v8 Feature Blocks, w_lt713 Ablation & WP2 Model Lift."""
    s15_dir = Path(s15["artifacts_s15_dir"])
    feat_audit = _load_json(s15_dir / "dm_v8_feature_audit.json")
    wp2_sum = _load_json(s15_dir / "wp2_dm_v8_models_summary.json")

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CBD5E1"})
    fig = plt.figure(figsize=(16.5, 11.2), dpi=300)
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.26)

    # Panel A: WP0 Forensic Bugfix Impact (Before vs After np.ndarray Fix)
    ax1 = fig.add_subplot(gs[0, 0])
    metrics_a = [
        "Parquet Authors\nNon-Empty (%)",
        "Coauthor Graph\nNodes (/100)",
        "Coauthor Graph\nEdges (/500)",
        "True Author Multi-\nPaper Rows (/20)",
    ]
    bef_a = [0.0, 64.52, 23279 / 500.0, 14 / 20.0]
    aft_a = [2300 / 2494 * 100.0, 71.85, 28075 / 500.0, 1127 / 20.0]
    xa = np.arange(len(metrics_a))
    w = 0.36
    ax1.bar(xa - w / 2, bef_a, width=w, color=_RED, alpha=0.80, label="Before WP0 Fix (np.ndarray bug)")
    bars_aft = ax1.bar(xa + w / 2, aft_a, width=w, color=_TEAL, alpha=0.92, label="After WP0 Fix + Author Entity IDs")
    raw_lbls = ["2300/2494\n(92.2%)", "7,185\n(+733)", "28,075\n(+4,796)", "1,127 rows\n(883 comps)"]
    for b, lbl in zip(bars_aft, raw_lbls):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 1.5,
            lbl,
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color=_NAVY,
        )
    ax1.set_xticks(xa)
    ax1.set_xticklabels(metrics_a, fontsize=8.3, fontweight="bold")
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Normalized Audit Scale", fontsize=9.2, fontweight="bold")
    ax1.set_title("A. WP0 Forensic Fix: Parquet np.ndarray Author Wipeout Repaired", fontsize=10.2, fontweight="bold", color=_NAVY)
    ax1.legend(fontsize=7.6, frameon=True, loc="upper right")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel B: WP1 Pure Data Mining v8 Standalone Block OOF AUCs
    ax2 = fig.add_subplot(gs[0, 1])
    blks = feat_audit.get("block_standalone_oof_auc", {}) or {}
    blk_names = [
        "Broken S1-S14\nCoauthor (Ref)",
        "Block 3: Springer\nChapter+Track",
        "Block 2: Co-Citation\n+ Citing Graph",
        "Block 1: Author\nEntity + HetPPR",
        "Combined New\nDM v8 Blocks",
    ]
    blk_vals = [
        0.62820,
        float(blks.get("block3_springer_track", 0.60636)),
        float(blks.get("block2_cocitation", 0.66286)),
        float(blks.get("block1_author_entity", 0.69046)),
        float(blks.get("all_new_dm_v8_blocks", 0.69690)),
    ]
    blk_cols = [_GRAY, _ORANGE, _BLUE, _TEAL, _NAVY]
    yb = np.arange(len(blk_names))
    bars_b = ax2.barh(yb, blk_vals, color=blk_cols, alpha=0.90, height=0.58)
    for bar, val in zip(bars_b, blk_vals):
        ax2.text(
            val + 0.002,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.5f}",
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold",
            color=_NAVY,
        )
    ax2.axvline(0.6282, color=_RED, linestyle="--", linewidth=1.1, alpha=0.8)
    ax2.set_yticks(yb)
    ax2.set_yticklabels(blk_names, fontsize=8.3, fontweight="bold")
    ax2.set_xlim(0.55, 0.74)
    ax2.set_xlabel("Standalone 5-Fold OOF Binary AUC (0 API Calls, 0 Leakage)", fontsize=9.0, fontweight="bold")
    ax2.set_title("B. WP1 Pure Data Mining v8 Signal Lift (+0.0623 Author Graph)", fontsize=10.2, fontweight="bold", color=_NAVY)
    ax2.grid(axis="x", linestyle=":", alpha=0.45)

    # Panel C: w_lt713 Domain-Clean Ablation (Overall L1 AUC vs LPNMR AUC)
    ax3 = fig.add_subplot(gs[1, 0])
    abl_rows = list(wp2_sum.get("w_lt713_ablation", []) or [])
    if abl_rows:
        ws = [float(r["w_lt713"]) for r in abl_rows]
        aucs = [float(r["l1_auc"]) for r in abl_rows]
        lp_aucs = [float((r.get("subvenue_aucs", {}) or {}).get("lpnmr_main", 0.0)) for r in abl_rows]
        l1_298s = [float(r["l1_mean_298"]) for r in abl_rows]
        xc = np.arange(len(ws))
        ax3.plot(xc, aucs, marker="o", linewidth=2.3, color=_NAVY, label="Overall L1 Binary AUC (1-repeat)")
        ax3.plot(xc, lp_aucs, marker="s", linewidth=2.3, color=_TEAL, label="lpnmr_main AUC (ICLP transfer!)")
        for i in range(len(ws)):
            ax3.text(xc[i], aucs[i] + 0.004, f"{aucs[i]:.4f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=_NAVY)
            ax3.text(xc[i], lp_aucs[i] - 0.008, f"{lp_aucs[i]:.4f}", ha="center", va="top", fontsize=7.6, fontweight="bold", color=_TEAL)
        ax3.set_xticks(xc)
        ax3.set_xticklabels([f"w={w:.2f}\n(L1={m:.4f})" for w, m in zip(ws, l1_298s)], fontsize=8.1, fontweight="bold")
        ax3.set_ylim(0.68, 0.86)
    ax3.set_ylabel("Binary ROC-AUC", fontsize=9.2, fontweight="bold")
    ax3.set_title("C. Domain Weight w_lt713 Ablation: ICLP (<713) Boosts LPNMR +12.3pp", fontsize=10.2, fontweight="bold", color=_NAVY)
    ax3.legend(fontsize=7.8, frameon=True, loc="lower right")
    ax3.grid(True, linestyle=":", alpha=0.45)

    # Panel D: WP2 8 Session 15 DM v8 Models (L1 298, L2 Legacy, L2 True Author)
    ax4 = fig.add_subplot(gs[1, 1])
    models = list(wp2_sum.get("models", []) or [])
    if models:
        short_map = {
            "lgbm_v8_dm_ordinal_ge713": "LGBM Ord v8",
            "lgbm_v8_dm_hurdle_sep": "LGBM Hurdle v8",
            "catboost_v8_dm_ordinal": "CatBoost Ord v8",
            "catboost_v8_dm_yetirank_hybrid": "CB YetiRank v8",
            "xgb_v8_dm_ordinal_ge713": "XGB Ord v8",
            "sparse_v8_fixed_authors_and_graph_linear": "Sparse FixAuth",
            "lgbm_v8_residual_nonllm_only": "Res v8 (0-LLM)",
            "lgbm_v8_residual_v8_plus_s13llm": "Res v8 (+S13)",
        }
        m_lbls = [short_map.get(m["name"], m["name"][:14]) for m in models]
        l1_v = [float(m["l1_mean_298"]) for m in models]
        l2l_v = [float(m["l2_legacy_mean_298"]) for m in models]
        l2t_v = [float(m["l2_true_mean_298"]) for m in models]
        xd = np.arange(len(models))
        wd = 0.27
        ax4.bar(xd - wd, l1_v, width=wd, color=_NAVY, alpha=0.92, label="L1 298 (5x5)")
        ax4.bar(xd, l2l_v, width=wd, color=_BLUE, alpha=0.86, label="L2 Legacy 298")
        ax4.bar(xd + wd, l2t_v, width=wd, color=_ORANGE, alpha=0.88, label="L2 True Author 298")
        ax4.axhline(0.61668, color=_GRAY, linestyle="--", linewidth=1.1, label="S10 LGBM v5 L1 (0.6167)")
        ax4.set_xticks(xd)
        ax4.set_xticklabels(m_lbls, fontsize=7.6, fontweight="bold", rotation=22, ha="right")
        ax4.set_ylim(0.57, max(l1_v + [0.635]) + 0.008)
    ax4.set_ylabel("Simulated Kaggle 298 Score", fontsize=9.2, fontweight="bold")
    ax4.set_title("D. WP2 Session 15 DM v8 Models: L1 vs L2 Legacy vs L2 True Author", fontsize=10.2, fontweight="bold", color=_NAVY)
    ax4.legend(fontsize=7.3, frameon=True, loc="lower right", ncol=2)
    ax4.grid(axis="y", linestyle=":", alpha=0.45)

    fig.suptitle(
        "Session 15 Data Mining Core Breakthrough: WP0 Bugfix, WP1 Entity/Co-Citation Graph & WP2 Pure Non-LLM Models",
        fontsize=12.2,
        fontweight="bold",
        color=_NAVY,
        y=0.985,
    )
    out_path = out_dir / "fig1_session15_dm_entity_graph_and_bugfix.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig2(cfg: ProjectConfig, s15: dict[str, Any], out_dir: Path) -> Path:
    """Fig 2: Clean 4-Pool A/B Comparison, Sub-Venue AUCs, Full S1->S15 Trajectory & Cutoff Forensics."""
    s15_dir = Path(s15["artifacts_s15_dir"])
    raw = dict(s15.get("raw", {}) or {})
    es = _load_json(s15_dir / "ensemble_summary.json")
    ab = _load_json(s15_dir / "ab_pool_audit.json")
    s13_es = _load_json(_resolve_path(cfg, raw, "artifacts_s13_dir", "artifacts/session13_m5") / "ensemble_summary.json")
    s14_5_es = _load_json(_resolve_path(cfg, raw, "artifacts_s14_5_dir", "artifacts/session14_5_m5") / "ensemble_summary.json")
    s10_es = _load_json(_resolve_path(cfg, raw, "artifacts_s10_dir", "artifacts/session10") / "ensemble_summary.json")

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CBD5E1"})
    fig = plt.figure(figsize=(16.5, 11.2), dpi=300)
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.26)

    # Panel A: Clean 4-Pool A/B Comparison (Best Strategy per Pool)
    ax1 = fig.add_subplot(gs[0, 0])
    cells = list(ab.get("cells", []) or [])
    pool_order = [
        ("dm_v8_pure_tabular_zero_neural", "Pool 1:\nPure Tabular\n(0 Neural)"),
        ("dm_v8_pure_nonllm_full", "Pool 2:\nPure Non-LLM\n(0 LLM)"),
        ("dm_v8_plus_s13_top2_llm", "Pool 3:\nDM v8 +\nS13 Top-2 LLM"),
        ("dm_v8_plus_all_4_llm", "Pool 4:\nDM v8 +\nAll 4 LLM"),
    ]
    best_per_pool = []
    for p_key, p_lbl in pool_order:
        p_cells = [c for c in cells if c["pool_mode"] == p_key]
        if p_cells:
            bc = max(p_cells, key=lambda c: float(c["l1_mean_298"]) - 0.30 * float(c["l1_cal_logloss"]))
            best_per_pool.append((p_lbl, bc))
    if best_per_pool:
        xa = np.arange(len(best_per_pool))
        w = 0.26
        l1s = [float(b["l1_mean_298"]) for _, b in best_per_pool]
        l2ls = [float(b["l2_legacy_mean_298"]) for _, b in best_per_pool]
        l2ts = [float(b["l2_true_author_mean_298"]) for _, b in best_per_pool]
        b1 = ax1.bar(xa - w, l1s, width=w, color=_NAVY, alpha=0.92, label="L1 Mean 298")
        ax1.bar(xa, l2ls, width=w, color=_TEAL, alpha=0.88, label="L2 Legacy 298")
        ax1.bar(xa + w, l2ts, width=w, color=_ORANGE, alpha=0.88, label="L2 True Author 298")
        for bar, (_, b) in zip(b1, best_per_pool):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.0012,
                f"{float(b['l1_mean_298']):.4f}\nLL={float(b['l1_cal_logloss']):.3f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold",
                color=_NAVY,
            )
        ax1.set_xticks(xa)
        ax1.set_xticklabels([lbl for lbl, _ in best_per_pool], fontsize=8.1, fontweight="bold")
        ax1.set_ylim(0.585, max(l1s + [0.635]) + 0.012)
    ax1.set_ylabel("Simulated Kaggle 298 Score (@k=1.0)", fontsize=9.2, fontweight="bold")
    ax1.set_title("A. Clean 4-Pool A/B Evaluation: Pure Tabular -> Non-LLM -> Hybrid LLM", fontsize=10.1, fontweight="bold", color=_NAVY)
    ax1.legend(fontsize=7.6, frameon=True, loc="lower right")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel B: Sub-Venue Binary AUC Breakdown across Key Milestones
    ax2 = fig.add_subplot(gs[0, 1])
    sv_keys = [("lics_main", "LICS"), ("cav_main", "CAV"), ("kr_main", "KR"), ("lpnmr_main", "LPNMR")]

    def _get_sv(es_obj: dict[str, Any], key: str) -> list[float]:
        d = es_obj.get(key, {}) or {}
        out = []
        for sk, _ in sv_keys:
            v = d.get(f"subvenue_{sk}")
            if v is None:
                v = (d.get("subvenue_aucs", {}) or {}).get(sk, 0.0)
            out.append(float(v or 0.0))
        return out

    series_b = [
        ("S13 Hedge (LB 0.66876)", _get_sv(s13_es, "nested_hedge"), _GRAY),
        ("S14.5 Primary (LB 0.66201)", _get_sv(s14_5_es, "nested_primary"), _ORANGE),
        ("S15 Hedge (Pure Non-LLM)", _get_sv(es, "nested_hedge"), _TEAL),
        ("S15 Primary (LIVE)", _get_sv(es, "nested_primary"), _NAVY),
    ]
    xb = np.arange(len(sv_keys))
    wb = 0.20
    for idx_s, (lbl, vals, col) in enumerate(series_b):
        off = (idx_s - 1.5) * wb
        bars = ax2.bar(xb + off, vals, width=wb, color=col, alpha=0.90, label=lbl)
        if idx_s >= 2:
            for b, v in zip(bars, vals):
                ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=col)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for _, lbl in sv_keys], fontsize=8.8, fontweight="bold")
    ax2.set_ylim(0.70, 0.96)
    ax2.set_ylabel("Sub-Venue Binary ROC-AUC", fontsize=9.2, fontweight="bold")
    ax2.set_title("B. Per-Venue Binary AUC: S13 Record vs S15 Pure Non-LLM & Primary", fontsize=10.1, fontweight="bold", color=_NAVY)
    ax2.legend(fontsize=7.3, frameon=True, loc="lower right")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel C: Full Project Trajectory (S10 -> S13 -> S14 -> S14.5 -> S15)
    ax3 = fig.add_subplot(gs[1, 0])
    np_p = es.get("nested_primary", {}) or {}
    np_h = es.get("nested_hedge", {}) or {}
    l2_p = es.get("layer2_ensemble", {}) or {}
    l2_h = es.get("layer2_hedge", {}) or {}
    traj_lbls = ["S10 Hedge\n(0.66528)", "S13 Hedge\n(0.66876)", "S14.5 Prim\n(0.66201)", "S15 Hedge\n(0-LLM)", "S15 Prim\n(LIVE)"]
    traj_l1 = [
        float((s10_es.get("nested_hedge", {}) or {}).get("mean_298", 0.6251)),
        float((s13_es.get("nested_hedge", {}) or {}).get("mean_298", 0.6285)),
        float((s14_5_es.get("nested_primary", {}) or {}).get("mean_298", 0.6327)),
        float(np_h.get("mean_298", 0.0)),
        float(np_p.get("mean_298", 0.0)),
    ]
    traj_l2 = [
        float((s10_es.get("layer2_hedge", {}) or {}).get("mean_298", 0.6238)),
        float((s13_es.get("layer2_hedge", {}) or {}).get("mean_298", 0.6269)),
        float((s14_5_es.get("layer2_ensemble", {}) or {}).get("mean_298", 0.6307)),
        float(l2_h.get("mean_298", 0.0)),
        float(l2_p.get("mean_298", 0.0)),
    ]
    xc = np.arange(len(traj_lbls))
    ax3.plot(xc, traj_l1, marker="o", linewidth=2.4, color=_NAVY, label="L1 Mean 298 (Selected k)")
    ax3.plot(xc, traj_l2, marker="s", linewidth=2.2, linestyle="--", color=_TEAL, label="L2 Legacy Author-Group 298")
    for i in range(len(xc)):
        ax3.text(xc[i], traj_l1[i] + 0.0008, f"{traj_l1[i]:.5f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=_NAVY)
        ax3.text(xc[i], traj_l2[i] - 0.0012, f"{traj_l2[i]:.5f}", ha="center", va="top", fontsize=7.2, fontweight="bold", color=_TEAL)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(traj_lbls, fontsize=8.1, fontweight="bold")
    ax3.set_ylim(min(traj_l2) - 0.006, max(traj_l1) + 0.005)
    ax3.set_ylabel("Simulated Kaggle 298 Score", fontsize=9.2, fontweight="bold")
    ax3.set_title("C. Cross-Session Trajectory: Pure Non-LLM Breakthrough & Primary Peak", fontsize=10.1, fontweight="bold", color=_NAVY)
    ax3.legend(fontsize=7.6, frameon=True, loc="lower right")
    ax3.grid(True, linestyle=":", alpha=0.45)

    # Panel D: Forensic Summary & S13 Hedge Diff Box
    ax4 = fig.add_subplot(gs[1, 1])
    fp = es.get("forensic_primary", {}) or {}
    fh = es.get("forensic_hedge", {}) or {}
    diff_p = (es.get("diff_vs_s13_hedge_066876", {}) or {}).get("primary", {}) or {}
    diff_h = (es.get("diff_vs_s13_hedge_066876", {}) or {}).get("hedge", {}) or {}
    l2t_p = es.get("layer2_true_author_ensemble", {}) or {}
    l2t_h = es.get("layer2_true_author_hedge", {}) or {}
    bars_lbl = ["S13 Hedge\n(0.66876)", "S14.5 Prim\n(0.66201)", "S15 Hedge\n(Pure 0-LLM)", "S15 Primary\n(LIVE)"]
    kept_vals = [
        54.53,
        float((s14_5_es.get("forensic_primary", {}) or {}).get("test_kept_pct", 55.03)),
        float(fh.get("test_kept_pct", 0.0)),
        float(fp.get("test_kept_pct", 0.0)),
    ]
    xd = np.arange(len(bars_lbl))
    bars_d = ax4.bar(xd, kept_vals, color=[_GRAY, _ORANGE, _TEAL, _NAVY], width=0.52, alpha=0.90)
    ax4.axhspan(53.8, 55.2, color=_GREEN, alpha=0.14, label="Target Kept Band [53.8%, 55.2%]")
    for b, v in zip(bars_d, kept_vals):
        ax4.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=_NAVY)
    summary_txt = (
        f"S15 Primary ({es.get('winning_pool_mode')}/{es.get('winning_strategy')}):\n"
        f"  L1={float(np_p.get('mean_298', 0)):.5f} | L2_leg={float(l2_p.get('mean_298', 0)):.5f} | L2_true={float(l2t_p.get('mean_298', 0)):.5f}\n"
        f"  vs S13 Hedge: +{int(diff_p.get('added_count', 0))} added / -{int(diff_p.get('dropped_count', 0))} dropped (net {int(diff_p.get('net_kept_diff', 0)):+d})\n"
        f"S15 Hedge ({es.get('hedge_pool_mode')}/{es.get('hedge_strategy')}):\n"
        f"  L1={float(np_h.get('mean_298', 0)):.5f} | L2_leg={float(l2_h.get('mean_298', 0)):.5f} | L2_true={float(l2t_h.get('mean_298', 0)):.5f}\n"
        f"  vs S13 Hedge: +{int(diff_h.get('added_count', 0))} added / -{int(diff_h.get('dropped_count', 0))} dropped | Gate={es.get('gate_passed')}"
    )
    ax4.text(
        0.03,
        0.06,
        summary_txt,
        transform=ax4.transAxes,
        fontsize=7.3,
        family="monospace",
        color=_NAVY,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#94A3B8", alpha=0.95),
    )
    ax4.set_xticks(xd)
    ax4.set_xticklabels(bars_lbl, fontsize=8.3, fontweight="bold")
    ax4.set_ylim(46.0, 58.0)
    ax4.set_ylabel("Test Set Kept % (out of 596)", fontsize=9.2, fontweight="bold")
    ax4.set_title("D. Precision-Tight Cutoff Calibration & Diff vs S13 Record", fontsize=10.1, fontweight="bold", color=_NAVY)
    ax4.legend(fontsize=7.6, frameon=True, loc="upper right")
    ax4.grid(axis="y", linestyle=":", alpha=0.45)

    fig.suptitle(
        "Session 15 Data Mining v8: Clean 4-Pool A/B Benchmark (Pure Non-LLM vs Hybrid LLM) & Forensic Verification",
        fontsize=12.2,
        fontweight="bold",
        color=_NAVY,
        y=0.985,
    )
    out_path = out_dir / "fig2_session15_dm_ab_pools_and_trajectory.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_session15_dm_figures(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session15_dm.yaml",
) -> list[Path]:
    active_cfg = cfg if cfg is not None else load_config(config_path)
    s15 = load_session15_dm_settings(active_cfg, config_path=config_path)
    raw = dict(s15.get("raw", {}) or {})
    out_dir = _resolve_path(active_cfg, raw, "figures_dir", "reports/figures")
    return [
        generate_fig1(active_cfg, s15, out_dir),
        generate_fig2(active_cfg, s15, out_dir),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Session 15 DM v8 figures.")
    parser.add_argument("--config", type=str, default="configs/session15_dm.yaml")
    args = parser.parse_args()
    paths = generate_all_session15_dm_figures(config_path=args.config)
    for p in paths:
        print(f"Saved figure: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
