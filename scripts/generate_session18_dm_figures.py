"""Generate 2 publication-grade 300-DPI figures for Session 18 100% Pure Non-LLM Data Mining v11."""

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
from src.optimization.caruana_ensemble import load_session18_dm_settings
from src.utils.config import ProjectConfig, load_config


def generate_fig1(cfg: ProjectConfig, s18: dict[str, Any], out_dir: Path) -> Path:
    """Fig 1: WP0 Disk Cleanup, WP1 DM v11 Blocks (Biblio/ArXiv/ID-Lag), WP2.1 3-Seed CE & WP2.2 Pure DM Models."""
    s18_dir = Path(s18["artifacts_s18_dir"])
    wp0 = _load_json(s18_dir / "wp0_cleanup_audit.json")
    feat = _load_json(s18_dir / "dm_v11_feature_audit.json")
    ce3 = _load_json(s18_dir / "wp2_rich_v4_3seed_audit.json")
    wp2 = _load_json(s18_dir / "wp2_dm_v11_models_summary.json")

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CBD5E1"})
    fig = plt.figure(figsize=(16.8, 11.4), dpi=300)
    gs = GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.28)

    # Panel A: WP1 Standalone OOF AUC of DM v11 New Blocks (L1 vs L2_true, 0 LLM)
    ax1 = fig.add_subplot(gs[0, 0])
    blk_aucs = feat.get("standalone_block_aucs", {}) or {}
    blocks = [
        ("OpenAlex v5\nBiblio/Pages\n(15 cols)", "block_biblio_pages_struct"),
        ("arXiv\nCategories\n(11 cols)", "block_arxiv_cats"),
        ("Venue-Aware\nID-Lag (lics=0)\n(9 cols)", "block_venue_aware_idlag"),
        ("All DM v11\nNew Blocks\n(37 cols)", "all_v11_new_blocks"),
    ]
    xa = np.arange(len(blocks))
    w = 0.34
    v1 = [float((blk_aucs.get(k, {}) or {}).get("l1_auc", 0.0)) for _, k in blocks]
    v2 = [float((blk_aucs.get(k, {}) or {}).get("l2_true_auc", 0.0)) for _, k in blocks]
    b1 = ax1.bar(xa - w / 2, v1, width=w, color=_NAVY, alpha=0.92, label="L1 5-Fold OOF AUC (y > 1)")
    b2 = ax1.bar(xa + w / 2, v2, width=w, color=_TEAL, alpha=0.90, label="L2 True Author-Group OOF AUC")
    for b, val in zip(b1, v1):
        ax1.text(b.get_x() + b.get_width() / 2, val + 0.004, f"{val:.4f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=_NAVY)
    for b, val in zip(b2, v2):
        ax1.text(b.get_x() + b.get_width() / 2, val + 0.004, f"{val:.4f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=_TEAL)
    ax1.set_xticks(xa)
    ax1.set_xticklabels([lbl for lbl, _ in blocks], fontsize=8.0, fontweight="bold")
    ax1.set_ylim(0.55, 0.80)
    ax1.set_ylabel("Standalone OOF ROC-AUC (delta=0.0)", fontsize=9.0, fontweight="bold")
    ax1.set_title("A. WP1 Pure Data Mining v11 Feature Blocks (0 Block A, 0 LLM)", fontsize=10.0, fontweight="bold", color=_NAVY)
    ax1.legend(fontsize=7.6, frameon=True, loc="upper left")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel B: WP2.1 1-Seed vs 3-Seed rich_v4 Cross-Encoder (<=568M, 0 LLM)
    ax2 = fig.add_subplot(gs[0, 1])
    seed_rows = ce3.get("seed_breakdown", []) or []
    m3 = ce3.get("merged_3seed", {}) or {}
    ce_bars: list[tuple[str, float, float, str]] = []
    for sr in seed_rows:
        sd = int(sr.get("seed", 0))
        ce_bars.append(
            (
                f"Seed {sd}\n({'S17 reuse' if sd == 42 else 'S18 rich_v4'})",
                float(sr.get("l1_auc", 0.0)),
                float(sr.get("l2_true_auc", 0.0)),
                _GRAY if sd == 42 else _BLUE,
            )
        )
    ce_bars.append(
        (
            "3-Seed Merged\nv11_v4_3seed",
            float(m3.get("l1_auc", 0.0)),
            float(m3.get("l2_true_auc", 0.0)),
            _GREEN,
        )
    )
    xb = np.arange(len(ce_bars))
    wb = 0.34
    c1 = ax2.bar(xb - wb / 2, [x[1] for x in ce_bars], width=wb, color=[x[3] for x in ce_bars], alpha=0.92, label="L1 5-Fold Binary AUC")
    c2 = ax2.bar(xb + wb / 2, [x[2] for x in ce_bars], width=wb, color=_ORANGE, alpha=0.86, label="L2 True Author-Group AUC")
    for b, val in zip(c1, [x[1] for x in ce_bars]):
        if val > 0:
            ax2.text(b.get_x() + b.get_width() / 2, val + 0.0012, f"{val:.5f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=_NAVY)
    for b, val in zip(c2, [x[2] for x in ce_bars]):
        if val > 0:
            ax2.text(b.get_x() + b.get_width() / 2, val + 0.0012, f"{val:.5f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=_ORANGE)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([x[0] for x in ce_bars], fontsize=8.0, fontweight="bold")
    ax2.set_ylim(0.785, 0.840)
    ax2.set_ylabel("OOF Binary Worth-Reading AUC (y > 1)", fontsize=9.0, fontweight="bold")
    ax2.set_title("B. WP2.1 Non-LLM Cross-Encoder 3-Seed Scaling (568M, 0 LLM)", fontsize=10.0, fontweight="bold", color=_NAVY)
    ax2.legend(fontsize=7.6, frameon=True, loc="lower right")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel C: WP2.2 4 Pure DM v11 GBDT & Residual Models across 3 CV Layers
    ax3 = fig.add_subplot(gs[1, 0])
    m_rows = wp2.get("models", []) or []
    m_names = [str(r["name"]) for r in m_rows]
    m_l1 = [float(r.get("l1_mean_298", 0.0)) for r in m_rows]
    m_l2l = [float(r.get("l2_legacy_mean_298", 0.0)) for r in m_rows]
    m_l2t = [float(r.get("l2_true_mean_298", 0.0)) for r in m_rows]
    yc = np.arange(len(m_names))
    hc = 0.25
    ax3.barh(yc + hc, m_l1, height=hc, color=_NAVY, alpha=0.92, label="L1 Mean 298")
    ax3.barh(yc, m_l2l, height=hc, color=_TEAL, alpha=0.88, label="L2_legacy Mean 298")
    ax3.barh(yc - hc, m_l2t, height=hc, color=_ORANGE, alpha=0.90, label="L2_true_author Mean 298")
    for i in range(len(m_names)):
        ax3.text(max(m_l1[i], m_l2l[i], m_l2t[i]) + 0.0012, yc[i], f"L1={m_l1[i]:.4f} | L2t={m_l2t[i]:.4f}", va="center", ha="left", fontsize=7.5, fontweight="bold", color=_NAVY)
    ax3.set_yticks(yc)
    ax3.set_yticklabels(m_names, fontsize=8.0, fontweight="bold")
    ax3.set_xlim(0.57, 0.675)
    ax3.set_xlabel("HarmonicDCG@298 (1,000-Trial Stratified Eval)", fontsize=9.0, fontweight="bold")
    ax3.set_title("C. WP2.2 Pure Non-LLM Data Mining v11 Models (w_lt713=0.50, 3 Seeds)", fontsize=10.0, fontweight="bold", color=_NAVY)
    ax3.legend(fontsize=7.5, frameon=True, loc="lower right")
    ax3.grid(axis="x", linestyle=":", alpha=0.45)

    # Panel D: WP0 Repository Debloat Footprint (Before vs After, 47.71 GB Freed)
    ax4 = fig.add_subplot(gs[1, 1])
    before_gb = float(wp0.get("before_total_gb", 48.6222))
    after_gb = float(wp0.get("after_total_gb", 0.9106))
    freed_gb = float(wp0.get("freed_gb", before_gb - after_gb))
    xd = np.arange(3)
    vals_d = [before_gb, after_gb, freed_gb]
    cols_d = [_RED, _GREEN, _NAVY]
    bars_d = ax4.bar(xd, vals_d, width=0.52, color=cols_d, alpha=0.90)
    for b, val in zip(bars_d, vals_d):
        ax4.text(b.get_x() + b.get_width() / 2, val + 0.8, f"{val:.2f} GB", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=_NAVY)
    ax4.set_xticks(xd)
    ax4.set_xticklabels(["Before WP0\n(With Heavy LLMs)", "After WP0\n(100% Pure DM)", "Disk Space\nFreed"], fontsize=8.5, fontweight="bold")
    ax4.set_ylim(0, max(vals_d) * 1.18)
    ax4.set_ylabel("Disk Footprint (GB)", fontsize=9.0, fontweight="bold")
    ax4.set_title("D. WP0 Full LLM & Dead-File Debloat (0 Generative LLMs Remaining)", fontsize=10.0, fontweight="bold", color=_NAVY)
    ax4.grid(axis="y", linestyle=":", alpha=0.45)

    fig.suptitle(
        "Session 18: 100% Pure Non-LLM Data Mining v11 — Feature Blocks, 3-Seed Cross-Encoder & Debloat Audit",
        fontsize=12.6,
        fontweight="bold",
        color=_NAVY,
        y=0.985,
    )
    out_p = out_dir / "fig1_session18_pure_dm_v11_features_and_models.png"
    fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_p


def generate_fig2(cfg: ProjectConfig, s18: dict[str, Any], out_dir: Path) -> Path:
    """Fig 2: 2 Collinearity-Free Pools x 6 Strategies, Gamma Label-2 Recovery Curve, Per-Venue Kept%, Cross-Session Trajectory."""
    s18_dir = Path(s18["artifacts_s18_dir"])
    raw = dict(s18.get("raw", {}) or {})
    es = _load_json(s18_dir / "ensemble_summary.json")
    ab = _load_json(s18_dir / "ab_pool_audit.json")
    gab = _load_json(s18_dir / "gamma_ab_audit.json")
    s16_es = _load_json(_resolve_path(cfg, raw, "artifacts_s16_dir", "artifacts/session16_dm") / "ensemble_summary.json")
    s17_es = _load_json(_resolve_path(cfg, raw, "artifacts_s17_dir", "artifacts/session17_dm") / "ensemble_summary.json")

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CBD5E1"})
    fig = plt.figure(figsize=(16.8, 11.4), dpi=300)
    gs = GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.26)

    cells = ab.get("cells", []) or []
    pool_order = [
        ("dm_v11_pure_nonllm_elite_9", "Pool 1: Pure Non-LLM Elite-9 (0 LLM)", _NAVY),
        ("dm_v11_pure_nonllm_stage1_only_7", "Pool 2: Stage-1 Only-7 (0 LLM)", _TEAL),
    ]
    strat_order = [
        ("caruana_logit_geom_blend", "Caruana\nLogit"),
        ("l2_logit_stacker_probs_only", "L2 Logit\nStacker"),
        ("ordinal_logit_meta_stacker", "Ordinal\nLogit"),
        ("dual_head_binary_plus_ordinal_stacker", "Dual-Head\nBin+Ord"),
        ("hybrid_ordinal_l2_50_50", "Hybrid\nOrd+L2"),
        ("hybrid_caruana_l2_logit_50_50", "Hybrid\nCar+L2"),
    ]
    cmap = {(c["pool_mode"], c["strategy"]): c for c in cells}

    # Panel A: 2 Pools x 6 Strategies Nested Meta-CV (L1 Mean 298)
    ax1 = fig.add_subplot(gs[0, 0])
    xs = np.arange(len(strat_order))
    w = 0.34
    for idx, (pk, plbl, col) in enumerate(pool_order):
        vals = [float((cmap.get((pk, sk), {}) or {}).get("l1_mean_298", 0.0)) for sk, _ in strat_order]
        bars = ax1.bar(xs + (idx - 0.5) * w, vals, width=w, color=col, alpha=0.90, label=plbl)
        for b, v in zip(bars, vals):
            if v > 0:
                ax1.text(b.get_x() + b.get_width() / 2, v + 0.0004, f"{v:.4f}", ha="center", va="bottom", fontsize=6.6, rotation=90, fontweight="bold", color=col)
    ax1.axhline(0.6335, color=_GOLD, linestyle="--", linewidth=1.2, label="Gate S18 L1 Floor (0.6335)")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for _, lbl in strat_order], fontsize=7.6, fontweight="bold")
    ax1.set_ylim(0.620, 0.646)
    ax1.set_ylabel("Nested L1 Mean HarmonicDCG@298", fontsize=9.0, fontweight="bold")
    ax1.set_title("A. 2 Collinearity-Free Pure Non-LLM Pools x 6 Strategies", fontsize=10.0, fontweight="bold", color=_NAVY)
    ax1.legend(fontsize=7.3, frameon=True, loc="lower right")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel B: Gamma Linear Selection (U = mu + gamma * p_worth) Tradeoff Curve
    ax2 = fig.add_subplot(gs[0, 1])
    p_cell = str(gab.get("primary_cell", ""))
    p_ga = (gab.get("by_cell", {}) or {}).get(p_cell, {}) or {}
    g_rows = p_ga.get("fixed_grid_rows", []) or []
    if g_rows:
        gs_x = [float(r["gamma"]) for r in g_rows]
        g_l1 = [float(r["l1_mean_298"]) for r in g_rows]
        g_l2t = [float(r["l2_true_author_mean_298"]) for r in g_rows]
        g_l2r = [float(r["label2_recall_pct"]) for r in g_rows]
        ax2.plot(gs_x, g_l1, marker="o", linewidth=2.2, color=_NAVY, label="L1 Mean 298")
        ax2.plot(gs_x, g_l2t, marker="s", linewidth=2.0, color=_TEAL, label="L2 True Author Mean 298")
        for gx, gl1 in zip(gs_x, g_l1):
            ax2.text(gx, gl1 + 0.0006, f"{gl1:.4f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=_NAVY)
        ax2_r = ax2.twinx()
        ax2_r.plot(gs_x, g_l2r, marker="^", linestyle="--", linewidth=1.8, color=_ORANGE, label="Label=2 Recall % (Right)")
        ax2_r.set_ylabel("Label=2 Recall (%)", fontsize=8.8, fontweight="bold", color=_ORANGE)
        ax2_r.tick_params(axis="y", colors=_ORANGE)
        g_star = float(gab.get("primary_selected_gamma", 0.0))
        ax2.axvline(g_star, color=_GREEN, linestyle=":", linewidth=1.6, label=f"Nested-CV gamma* = {g_star:.2f}")
        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2_r.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=7.2, frameon=True, loc="lower right")
    ax2.set_xlabel("Selection Gamma in U = mu + gamma * p_worth (Ranked by mu)", fontsize=8.8, fontweight="bold")
    ax2.set_ylabel("HarmonicDCG@298 (1,000-Trial Eval)", fontsize=9.0, fontweight="bold")
    ax2.set_title("B. WP3 Gamma Linear Label-2 Recovery vs mu_prefix (gamma=0)", fontsize=10.0, fontweight="bold", color=_NAVY)
    ax2.grid(linestyle=":", alpha=0.45)

    # Panel C: Per-Venue Test Kept % Alignment vs S13 (0.66876) & S16 (0.66810)
    ax3 = fig.add_subplot(gs[1, 0])
    vk = es.get("venue_kept_comparison", {}) or {}
    sub_specs = [
        ("s13_hedge_066876", "S13 Hedge (0.66876 LB, Ref)", _GRAY),
        ("s16_hedge_066810", "S16 Pure Non-LLM (0.66810)", _TEAL),
        ("s18_primary", f"S18 Primary (0-LLM, g*={float(es.get('primary_selection_gamma', 0.0)):.2f})", _NAVY),
        ("s18_hedge", "S18 Hedge (0-LLM, mu_prefix)", _GREEN),
    ]
    v_cols = ["overall_kept_pct", "cav_kept_pct", "kr_kept_pct", "lics_kept_pct", "lpnmr_kept_pct"]
    v_lbls = ["Overall\n(596)", "CAV\n(221)", "KR\n(151)", "LICS\n(187)", "LPNMR\n(37)"]
    xc = np.arange(len(v_cols))
    wc = 0.19
    for idx, (sk, slbl, col) in enumerate(sub_specs):
        d = vk.get(sk, {}) or {}
        vals = [float(d.get(vc, 0.0)) for vc in v_cols]
        ax3.bar(xc + (idx - 1.5) * wc, vals, width=wc, color=col, alpha=0.90, label=slbl)
    ax3.axhspan(54.2, 56.8, color=_GOLD, alpha=0.16, label="Target Kept Band [54.2, 56.8]%")
    ax3.set_xticks(xc)
    ax3.set_xticklabels(v_lbls, fontsize=8.2, fontweight="bold")
    ax3.set_ylim(0, 108)
    ax3.set_ylabel("Test Kept Rate (%)", fontsize=9.0, fontweight="bold")
    ax3.set_title("C. Per-Venue Test Kept % Alignment (LICS/CAV Label-2 Recovery)", fontsize=10.0, fontweight="bold", color=_NAVY)
    ax3.legend(fontsize=7.2, frameon=True, loc="upper left")
    ax3.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel D: Cross-Session L1 / L2_legacy / L2_true Trajectory
    ax4 = fig.add_subplot(gs[1, 1])
    np_p = es.get("nested_primary", {}) or {}
    np_h = es.get("nested_hedge", {}) or {}
    l2_p = es.get("layer2_ensemble", {}) or {}
    l2_h = es.get("layer2_hedge", {}) or {}
    l2t_p = es.get("layer2_true_author_ensemble", {}) or {}
    l2t_h = es.get("layer2_true_author_hedge", {}) or {}

    s16_h = s16_es.get("nested_hedge", {}) or {}
    s16_l2 = s16_es.get("layer2_hedge", {}) or {}
    s16_l2t = s16_es.get("layer2_true_author_hedge", {}) or {}
    s17_p = s17_es.get("nested_primary", {}) or {}
    s17_l2 = s17_es.get("layer2_ensemble", {}) or {}
    s17_l2t = s17_es.get("layer2_true_author_ensemble", {}) or {}

    prog = [
        ("S13 Hedge\n(0.66876 Ref)", 0.62903, 0.62912, 0.0),
        ("S16 Hedge\n(0.66810 0-LLM)", float(s16_h.get("mean_298", 0.0)), float(s16_l2.get("mean_298", 0.0)), float(s16_l2t.get("mean_298", 0.0))),
        ("S17 Primary\n(0.66537)", float(s17_p.get("mean_298", 0.0)), float(s17_l2.get("mean_298", 0.0)), float(s17_l2t.get("mean_298", 0.0))),
        ("S18 Primary\n(0-LLM g*)", float(np_p.get("mean_298", 0.0)), float(l2_p.get("mean_298", 0.0)), float(l2t_p.get("mean_298", 0.0))),
        ("S18 Hedge\n(0-LLM mu)", float(np_h.get("mean_298", 0.0)), float(l2_h.get("mean_298", 0.0)), float(l2t_h.get("mean_298", 0.0))),
    ]
    xd = np.arange(len(prog))
    wd = 0.25
    ax4.bar(xd - wd, [p[1] for p in prog], width=wd, color=_NAVY, alpha=0.92, label="L1 Mean 298")
    ax4.bar(xd, [p[2] for p in prog], width=wd, color=_TEAL, alpha=0.88, label="L2 Legacy Mean 298")
    ax4.bar(xd + wd, [p[3] for p in prog], width=wd, color=_ORANGE, alpha=0.90, label="L2 True Author Mean 298")
    for i, p in enumerate(prog):
        ax4.text(xd[i] - wd, p[1] + 0.0006, f"{p[1]:.4f}", ha="center", va="bottom", fontsize=6.6, rotation=90, fontweight="bold", color=_NAVY)
        if p[3] > 0:
            ax4.text(xd[i] + wd, p[3] + 0.0006, f"{p[3]:.4f}", ha="center", va="bottom", fontsize=6.6, rotation=90, fontweight="bold", color=_ORANGE)
    ax4.set_xticks(xd)
    ax4.set_xticklabels([p[0] for p in prog], fontsize=7.6, fontweight="bold")
    ax4.set_ylim(0.615, 0.650)
    ax4.set_ylabel("HarmonicDCG@298", fontsize=9.0, fontweight="bold")
    ax4.set_title("D. Cross-Session Trajectory: S13 Ref -> S16 -> S17 -> S18 (0 LLMs)", fontsize=10.0, fontweight="bold", color=_NAVY)
    ax4.legend(fontsize=7.3, frameon=True, loc="lower right")
    ax4.grid(axis="y", linestyle=":", alpha=0.45)

    fig.suptitle(
        "Session 18: 100% Pure Non-LLM Meta-CV, Gamma Linear Label-2 Recovery & Cross-Session Trajectory",
        fontsize=12.6,
        fontweight="bold",
        color=_NAVY,
        y=0.985,
    )
    out_p = out_dir / "fig2_session18_pure_dm_gamma_ab_and_trajectory.png"
    fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_p


def generate_all_session18_dm_figures(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session18_dm.yaml",
) -> list[Path]:
    eff_cfg = cfg if cfg is not None else load_config(config_path)
    s18 = load_session18_dm_settings(eff_cfg, config_path=config_path)
    out_dir = Path(s18["raw"].get("figures_dir", "reports/figures"))
    if not out_dir.is_absolute():
        out_dir = eff_cfg.project_root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        generate_fig1(eff_cfg, s18, out_dir),
        generate_fig2(eff_cfg, s18, out_dir),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Session 18 Pure DM v11 figures")
    parser.add_argument("--config", type=str, default="configs/session18_dm.yaml")
    args = parser.parse_args()
    paths = generate_all_session18_dm_figures(config_path=args.config)
    for p in paths:
        print(f"Generated figure: {p} ({p.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
