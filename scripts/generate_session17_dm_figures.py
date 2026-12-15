"""Generate 2 publication-grade 300-DPI figures for Session 17 Pure Non-LLM rich_v4 & DM v10."""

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
from src.optimization.caruana_ensemble import load_session17_dm_settings
from src.utils.config import ProjectConfig, load_config


def generate_fig1(cfg: ProjectConfig, s17: dict[str, Any], out_dir: Path) -> Path:
    """Fig 1: OpenAlex v4 Embeddings (DM v10), rich_v3 vs rich_v4 Non-LLM Encoders, WP3 Models & Top Features."""
    s17_dir = Path(s17["artifacts_s17_dir"])
    feat_audit = _load_json(s17_dir / "dm_v10_feature_audit.json")
    enc_audit = _load_json(s17_dir / "wp2_rich_v4_encoders_audit.json")
    wp3_sum = _load_json(s17_dir / "wp3_dm_v10_models_summary.json")

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CBD5E1"})
    fig = plt.figure(figsize=(16.8, 11.4), dpi=300)
    gs = GridSpec(2, 2, figure=fig, hspace=0.36, wspace=0.28)

    # Panel A: WP1 Frozen BGE-Large OpenAlex v4 Embeddings Standalone AUC (y>=4)
    ax1 = fig.add_subplot(gs[0, 0])
    l1_a = feat_audit.get("l1_audit", {}) or {}
    l2l_a = feat_audit.get("l2_legacy_audit", {}) or {}
    l2t_a = feat_audit.get("l2_true_author_audit", {}) or {}
    specs_a = [
        ("S16 DM v9\nCombined (Ref)", 0.77383, 0.77013),
        (
            "v10 Pure RefEmb\n(10 cols)",
            float(l1_a.get("standalone_pure_refemb_10_auc_ge4", 0.0)),
            float(l2t_a.get("standalone_pure_refemb_10_auc_ge4", 0.0)),
        ),
        (
            "v10 All RefEmb\n(+Contrast, 14 cols)",
            float(l1_a.get("standalone_all_14_auc_ge4", 0.0)),
            float(l2t_a.get("standalone_all_14_auc_ge4", 0.0)),
        ),
        (
            "v10 L2_legacy\nAll 14 cols",
            float(l2l_a.get("standalone_all_14_auc_ge4", 0.0)),
            float(l2t_a.get("standalone_all_14_auc_ge4", 0.0)),
        ),
    ]
    xa = np.arange(len(specs_a))
    w = 0.34
    v1 = [x[1] for x in specs_a]
    v2 = [x[2] for x in specs_a]
    b1 = ax1.bar(xa - w / 2, v1, width=w, color=_NAVY, alpha=0.92, label="L1 / L2_legacy OOF AUC (y>=4)")
    b2 = ax1.bar(xa + w / 2, v2, width=w, color=_TEAL, alpha=0.90, label="L2 True Author-Group OOF AUC (y>=4)")
    for b, val in zip(b1, v1):
        ax1.text(b.get_x() + b.get_width() / 2, val + 0.002, f"{val:.4f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=_NAVY)
    for b, val in zip(b2, v2):
        ax1.text(b.get_x() + b.get_width() / 2, val + 0.002, f"{val:.4f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=_TEAL)
    ax1.axhline(0.775, color=_GREEN, linestyle="--", linewidth=1.1, alpha=0.85, label="WP1 Target Floor (0.775)")
    ax1.set_xticks(xa)
    ax1.set_xticklabels([x[0] for x in specs_a], fontsize=8.1, fontweight="bold")
    ax1.set_ylim(0.72, 0.84)
    ax1.set_ylabel("Standalone OOF ROC-AUC (delta=0.0)", fontsize=9.0, fontweight="bold")
    ax1.set_title("A. WP1 Frozen BGE-Large OpenAlex v4 Embeddings (0 Block A, 0 LLM)", fontsize=10.0, fontweight="bold", color=_NAVY)
    ax1.legend(fontsize=7.5, frameon=True, loc="lower right")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel B: WP2 rich_v3 (S7/S10/S11) vs rich_v4 (S17) Non-LLM Encoders
    ax2 = fig.add_subplot(gs[0, 1])
    refs = enc_audit.get("reference_old_encoders", []) or []
    news = enc_audit.get("session17_rich_v4_encoders", []) or []
    enc_rows: list[tuple[str, float, float, str]] = []
    for r in refs:
        enc_rows.append((str(r["model"]).replace("ft_", ""), float(r.get("l1_auc", 0.0)), float(r.get("l2_legacy_auc", 0.0)), _GRAY))
    for r in news:
        enc_rows.append((str(r["model"]).replace("ft_", "") + "\n(S17 rich_v4)", float(r.get("l1_auc", 0.0)), float(r.get("l2_true_auc", 0.0)), _BLUE))
    yb = np.arange(len(enc_rows))
    hb = 0.36
    b_l1 = ax2.barh(yb + hb / 2, [x[1] for x in enc_rows], height=hb, color=[x[3] for x in enc_rows], alpha=0.92, label="L1 5-Fold Binary AUC")
    b_l2 = ax2.barh(yb - hb / 2, [x[2] for x in enc_rows], height=hb, color=_ORANGE, alpha=0.82, label="L2 (Legacy / S17 True-Author) AUC")
    for b, val in zip(b_l1, [x[1] for x in enc_rows]):
        ax2.text(val + 0.001, b.get_y() + b.get_height() / 2, f"{val:.5f}", va="center", ha="left", fontsize=7.5, fontweight="bold", color=_NAVY)
    for b, val in zip(b_l2, [x[2] for x in enc_rows]):
        ax2.text(val + 0.001, b.get_y() + b.get_height() / 2, f"{val:.5f}", va="center", ha="left", fontsize=7.3, fontweight="bold", color=_ORANGE)
    ax2.set_yticks(yb)
    ax2.set_yticklabels([x[0] for x in enc_rows], fontsize=7.8, fontweight="bold")
    ax2.set_xlim(0.78, 0.845)
    ax2.set_xlabel("OOF Binary Worth-Reading AUC (y > 1)", fontsize=9.0, fontweight="bold")
    ax2.set_title("B. WP2 Non-LLM Encoders: Old rich_v3 vs New OpenAlex rich_v4", fontsize=10.0, fontweight="bold", color=_NAVY)
    ax2.legend(fontsize=7.5, frameon=True, loc="lower right")
    ax2.grid(axis="x", linestyle=":", alpha=0.45)

    # Panel C: WP3 4 Stage-2 & Pure Tabular v10 Models across 3 CV Layers
    ax3 = fig.add_subplot(gs[1, 0])
    m_rows = wp3_sum.get("models", []) or []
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
        ax3.text(max(m_l1[i], m_l2l[i], m_l2t[i]) + 0.0015, yc[i], f"L1={m_l1[i]:.4f} | L2t={m_l2t[i]:.4f}", va="center", ha="left", fontsize=7.4, fontweight="bold", color=_NAVY)
    ax3.set_yticks(yc)
    ax3.set_yticklabels(m_names, fontsize=8.0, fontweight="bold")
    ax3.set_xlim(0.57, 0.675)
    ax3.set_xlabel("HarmonicDCG@298 (1,000-Trial Stratified Eval)", fontsize=9.0, fontweight="bold")
    ax3.set_title("C. WP3 Stage-2 & Pure Tabular v10 Suite (w_lt713=0.50, 3 Seeds)", fontsize=10.0, fontweight="bold", color=_NAVY)
    ax3.legend(fontsize=7.5, frameon=True, loc="lower right")
    ax3.grid(axis="x", linestyle=":", alpha=0.45)

    # Panel D: Top-10 Univariate v10_refemb Features (L1 vs L2_true, y>=4)
    ax4 = fig.add_subplot(gs[1, 1])
    top_l1 = (l1_a.get("top_univariate_ge4", []) or [])[:10]
    top_l2_map = {str(k): float(v) for k, v in (l2t_a.get("top_univariate_ge4", []) or [])}
    fn = [str(k).replace("v10_", "") for k, _ in top_l1]
    fv1 = [float(v) for _, v in top_l1]
    fv2 = [top_l2_map.get(str(k), 0.0) for k, _ in top_l1]
    yd = np.arange(len(fn))[::-1]
    hd = 0.36
    ax4.barh(yd + hd / 2, fv1, height=hd, color=_BLUE, alpha=0.90, label="L1 Univariate AUC (y>=4)")
    ax4.barh(yd - hd / 2, fv2, height=hd, color=_GREEN, alpha=0.86, label="L2_true Univariate AUC (y>=4)")
    for y_i, v_i in zip(yd, fv1):
        ax4.text(v_i + 0.001, y_i + hd / 2, f"{v_i:.4f}", va="center", ha="left", fontsize=7.2, fontweight="bold", color=_NAVY)
    ax4.set_yticks(yd)
    ax4.set_yticklabels(fn, fontsize=7.6, fontweight="bold")
    ax4.set_xlim(0.70, 0.82)
    ax4.set_xlabel("Univariate OOF ROC-AUC (y >= 4, 0 Leakage)", fontsize=9.0, fontweight="bold")
    ax4.set_title("D. Top-10 v10_refemb OpenAlex v4 Dense Features (L1 vs L2_true)", fontsize=10.0, fontweight="bold", color=_NAVY)
    ax4.legend(fontsize=7.5, frameon=True, loc="lower right")
    ax4.grid(axis="x", linestyle=":", alpha=0.45)

    fig.suptitle(
        "Session 17: Pure Non-LLM rich_v4 Encoders (<=568M) & OpenAlex v4 Dense Data Mining v10 Signals",
        fontsize=12.6,
        fontweight="bold",
        color=_NAVY,
        y=0.985,
    )
    out_p = out_dir / "fig1_session17_dm_v10_richv4_encoders_and_models.png"
    fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_p


def generate_fig2(cfg: ProjectConfig, s17: dict[str, Any], out_dir: Path) -> Path:
    """Fig 2: 3 Clean Pools x 5 Strategies, CalLL vs AUC Pareto, Sweet Spot 54.2-55.1%, Cross-Session Progression."""
    s17_dir = Path(s17["artifacts_s17_dir"])
    raw = dict(s17.get("raw", {}) or {})
    es = _load_json(s17_dir / "ensemble_summary.json")
    ab = _load_json(s17_dir / "ab_pool_audit.json")
    s16_es = _load_json(_resolve_path(cfg, raw, "artifacts_s16_dir", "artifacts/session16_dm") / "ensemble_summary.json")
    s13_es = _load_json(_resolve_path(cfg, raw, "artifacts_s13_dir", "artifacts/session13_m5") / "ensemble_summary.json")

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CBD5E1"})
    fig = plt.figure(figsize=(16.8, 11.4), dpi=300)
    gs = GridSpec(2, 2, figure=fig, hspace=0.36, wspace=0.26)

    cells = ab.get("cells", []) or []
    pool_order = [
        ("dm_v10_pure_nonllm_champion", "Pool 1: Pure Non-LLM (0 LLM)", _GREEN),
        ("dm_v10_plus_s13_top2_llm", "Pool 2: DM v10 + S13 Top-2 LLM", _NAVY),
        ("dm_v10_plus_all_4_llm", "Pool 3: DM v10 + All 4 LLMs", _RED),
    ]
    strat_order = [
        ("caruana_logit_geom_blend", "Caruana\nLogit"),
        ("l2_logit_stacker_probs_only", "L2 Logit\nStacker"),
        ("ordinal_logit_meta_stacker", "Ordinal\nLogit"),
        ("hybrid_ordinal_l2_50_50", "Hybrid\nOrd+L2"),
        ("hybrid_caruana_l2_logit_50_50", "Hybrid\nCar+L2"),
    ]
    cmap = {(c["pool_mode"], c["strategy"]): c for c in cells}

    # Panel A: 3 Pools x 5 Strategies L1 Mean 298
    ax1 = fig.add_subplot(gs[0, 0])
    xs = np.arange(len(strat_order))
    w = 0.25
    for idx, (pk, plbl, col) in enumerate(pool_order):
        vals = [float((cmap.get((pk, sk), {}) or {}).get("l1_mean_298", 0.0)) for sk, _ in strat_order]
        bars = ax1.bar(xs + (idx - 1) * w, vals, width=w, color=col, alpha=0.90, label=plbl)
        for b, v in zip(bars, vals):
            if v > 0:
                ax1.text(b.get_x() + b.get_width() / 2, v + 0.0005, f"{v:.4f}", ha="center", va="bottom", fontsize=6.4, rotation=90, fontweight="bold", color=col)
    ax1.axhline(0.6300, color=_GOLD, linestyle="--", linewidth=1.2, label="Gate S17 L1 Floor (0.6300)")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for _, lbl in strat_order], fontsize=8.0, fontweight="bold")
    ax1.set_ylim(0.620, 0.646)
    ax1.set_ylabel("Nested L1 Mean HarmonicDCG@298", fontsize=9.0, fontweight="bold")
    ax1.set_title("A. 3 Clean Pools x 5 Strategies Nested Meta-CV (L1 Mean 298)", fontsize=10.0, fontweight="bold", color=_NAVY)
    ax1.legend(fontsize=7.2, frameon=True, loc="lower right")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel B: CalLL vs L1 AUC Pareto across 15 Cells
    ax2 = fig.add_subplot(gs[0, 1])
    markers = {
        "caruana_logit_geom_blend": "o",
        "l2_logit_stacker_probs_only": "s",
        "ordinal_logit_meta_stacker": "^",
        "hybrid_ordinal_l2_50_50": "D",
        "hybrid_caruana_l2_logit_50_50": "P",
    }
    for pk, plbl, col in pool_order:
        for sk, slbl in strat_order:
            c = cmap.get((pk, sk))
            if not c:
                continue
            ax2.scatter(
                float(c["l1_cal_logloss"]),
                float(c["l1_auc"]),
                c=col,
                marker=markers.get(sk, "o"),
                s=75,
                alpha=0.88,
                edgecolors="white",
                linewidths=0.6,
            )
    # Legend proxies for pools
    for pk, plbl, col in pool_order:
        ax2.scatter([], [], c=col, s=60, label=plbl)
    ax2.axvline(1.1210, color=_RED, linestyle="--", linewidth=1.0, alpha=0.8, label="Gate Max CalLL (1.1210)")
    ax2.axhline(0.8355, color=_GOLD, linestyle="--", linewidth=1.0, alpha=0.8, label="Gate Min AUC (0.8355)")
    ax2.invert_xaxis()
    ax2.set_xlabel("Calibrated LogLoss (Lower / Right = Better)", fontsize=9.0, fontweight="bold")
    ax2.set_ylabel("L1 Binary Worth-Reading AUC (Higher = Better)", fontsize=9.0, fontweight="bold")
    ax2.set_title("B. Calibration-Discrimination Pareto across 15 (Pool x Strategy) Cells", fontsize=10.0, fontweight="bold", color=_NAVY)
    ax2.legend(fontsize=7.3, frameon=True, loc="lower left")
    ax2.grid(linestyle=":", alpha=0.45)

    # Panel C: Per-Venue Test Kept % Alignment in Golden Sweet Spot (54.2-55.1%)
    ax3 = fig.add_subplot(gs[1, 0])
    vk = es.get("venue_kept_comparison", {}) or {}
    sub_specs = [
        ("s13_hedge_066876", "S13 Hedge (0.66876 LB)", _GRAY),
        ("s16_hedge_066810", "S16 Hedge Non-LLM (0.66810)", _TEAL),
        ("s17_primary", "S17 Primary (Hybrid)", _NAVY),
        ("s17_hedge", "S17 Hedge (Pure Non-LLM)", _GREEN),
    ]
    v_cols = ["overall_kept_pct", "cav_kept_pct", "kr_kept_pct", "lics_kept_pct", "lpnmr_kept_pct"]
    v_lbls = ["Overall\n(596)", "CAV\n(221)", "KR\n(151)", "LICS\n(187)", "LPNMR\n(37)"]
    xc = np.arange(len(v_cols))
    wc = 0.19
    for idx, (sk, slbl, col) in enumerate(sub_specs):
        d = vk.get(sk, {}) or {}
        vals = [float(d.get(vc, 0.0)) for vc in v_cols]
        ax3.bar(xc + (idx - 1.5) * wc, vals, width=wc, color=col, alpha=0.90, label=slbl)
    ax3.axhspan(54.2, 55.1, color=_GOLD, alpha=0.18, label="Golden Overall Sweet Spot [54.2, 55.1]%")
    ax3.set_xticks(xc)
    ax3.set_xticklabels(v_lbls, fontsize=8.2, fontweight="bold")
    ax3.set_ylim(0, 108)
    ax3.set_ylabel("Test Kept Rate (%)", fontsize=9.0, fontweight="bold")
    ax3.set_title("C. Per-Venue Test Kept Alignment vs S13 (0.66876) & S16 (0.66810)", fontsize=10.0, fontweight="bold", color=_NAVY)
    ax3.legend(fontsize=7.2, frameon=True, loc="upper left")
    ax3.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel D: Cross-Session L1 / L2_legacy / L2_true Progression
    ax4 = fig.add_subplot(gs[1, 1])
    np_p = es.get("nested_primary", {}) or {}
    np_h = es.get("nested_hedge", {}) or {}
    l2_p = es.get("layer2_ensemble", {}) or {}
    l2_h = es.get("layer2_hedge", {}) or {}
    l2t_p = es.get("layer2_true_author_ensemble", {}) or {}
    l2t_h = es.get("layer2_true_author_hedge", {}) or {}

    s13_h = s13_es.get("nested_hedge", {}) or {}
    s13_l2 = s13_es.get("layer2_hedge", {}) or {}
    s16_h = s16_es.get("nested_hedge", {}) or {}
    s16_l2 = s16_es.get("layer2_hedge", {}) or {}
    s16_l2t = s16_es.get("layer2_true_author_hedge", {}) or {}

    prog = [
        ("S13 Hedge\n(0.66876 LB)", float(s13_h.get("mean_298", 0.0)), float(s13_l2.get("mean_298", 0.0)), 0.0),
        ("S16 Hedge\n(0.66810 0-LLM)", float(s16_h.get("mean_298", 0.0)), float(s16_l2.get("mean_298", 0.0)), float(s16_l2t.get("mean_298", 0.0))),
        ("S17 Primary\n(DM v10+S13LLM)", float(np_p.get("mean_298", 0.0)), float(l2_p.get("mean_298", 0.0)), float(l2t_p.get("mean_298", 0.0))),
        ("S17 Hedge\n(Pure 0-LLM)", float(np_h.get("mean_298", 0.0)), float(l2_h.get("mean_298", 0.0)), float(l2t_h.get("mean_298", 0.0))),
    ]
    xd = np.arange(len(prog))
    wd = 0.25
    ax4.bar(xd - wd, [x[1] for x in prog], width=wd, color=_NAVY, alpha=0.92, label="L1 Mean 298")
    ax4.bar(xd, [x[2] for x in prog], width=wd, color=_TEAL, alpha=0.88, label="L2_legacy Mean 298")
    ax4.bar(xd + wd, [x[3] for x in prog], width=wd, color=_ORANGE, alpha=0.90, label="L2_true_author Mean 298")
    for i, (_, v1, v2, v3) in enumerate(prog):
        ax4.text(i - wd, v1 + 0.0005, f"{v1:.4f}", ha="center", va="bottom", fontsize=7.0, rotation=90, fontweight="bold", color=_NAVY)
        ax4.text(i, v2 + 0.0005, f"{v2:.4f}", ha="center", va="bottom", fontsize=7.0, rotation=90, fontweight="bold", color=_TEAL)
        if v3 > 0:
            ax4.text(i + wd, v3 + 0.0005, f"{v3:.4f}", ha="center", va="bottom", fontsize=7.0, rotation=90, fontweight="bold", color=_ORANGE)
    ax4.set_xticks(xd)
    ax4.set_xticklabels([x[0] for x in prog], fontsize=8.0, fontweight="bold")
    ax4.set_ylim(0.615, 0.648)
    ax4.set_ylabel("HarmonicDCG@298", fontsize=9.0, fontweight="bold")
    ax4.set_title("D. Record Progression: S13H (0.66876) & S16H (0.66810) -> Session 17", fontsize=10.0, fontweight="bold", color=_NAVY)
    ax4.legend(fontsize=7.4, frameon=True, loc="lower right")
    ax4.grid(axis="y", linestyle=":", alpha=0.45)

    fig.suptitle(
        "Session 17 Meta-Ensemble Audit: 3 Clean Pools x 5 Strategies (incl. hybrid_ordinal_l2_50_50) & Golden 54.2-55.1% Cutoff",
        fontsize=12.2,
        fontweight="bold",
        color=_NAVY,
        y=0.985,
    )
    out_p = out_dir / "fig2_session17_dm_3pool_5strat_and_sweetspot.png"
    fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_p


def generate_all_session17_dm_figures(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session17_dm.yaml",
) -> list[Path]:
    eff_cfg = cfg or load_config(config_path)
    s17 = load_session17_dm_settings(eff_cfg, config_path=config_path)
    out_dir = eff_cfg.project_root / "reports" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    return [generate_fig1(eff_cfg, s17, out_dir), generate_fig2(eff_cfg, s17, out_dir)]


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Session 17 DM v10 figures.")
    parser.add_argument("--config", type=str, default="configs/session17_dm.yaml")
    args = parser.parse_args()
    paths = generate_all_session17_dm_figures(config_path=args.config)
    for p in paths:
        print(f"Saved: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
