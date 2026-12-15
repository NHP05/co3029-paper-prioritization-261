"""Generate 2 publication-grade 300-DPI figures for Session 19 100% Pure Non-LLM Data Mining v12."""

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
from src.optimization.caruana_ensemble import load_session19_dm_settings
from src.utils.config import ProjectConfig, load_config


def generate_fig1(cfg: ProjectConfig, s19: dict[str, Any], out_dir: Path) -> Path:
    """Fig 1: WP1 Encoders & Orthogonality Heatmap, WP2 Domain-Isolated A/B & 4 DM v12 Models."""
    s19_dir = Path(s19["artifacts_s19_dir"])
    wp1 = _load_json(s19_dir / "wp1_encoders_v12_audit.json")
    wp2 = _load_json(s19_dir / "wp2_dm_v12_models_summary.json")

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CBD5E1"})
    fig = plt.figure(figsize=(16.8, 11.4), dpi=300)
    gs = GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.28)

    # Panel A: WP1 New Encoders & Reference Non-LLM Encoders (L1 AUC & L2_true AUC + Guard Status)
    ax1 = fig.add_subplot(gs[0, 0])
    m_wp1 = wp1.get("models", []) or []
    ref_e = wp1.get("reference_encoders", {}) or {}
    bars_a: list[tuple[str, float, float, str]] = []
    for r in m_wp1:
        nm = str(r["name"])
        short = (
            "CE-RAG-1024\n2-seed (S19)"
            if "rag_exemplar" in nm
            else ("BGE-M3-1024\n(Aborted F0)" if "bge_m3" in nm else "MxBai-DeBERTa\nfp32 (Aborted F0)")
        )
        if str(r.get("status", "")).upper() == "COMPLETED":
            bars_a.append((short, float(r.get("l1_auc", 0.0)), float(r.get("l2_true_auc", 0.0)), _TEAL))
        else:
            bars_a.append((short, float(r.get("fold0_auc", 0.0)), 0.0, _RED))
    for rk, rlbl, rcol in (
        ("ft_ce_pair_persona_bgem3_v11_v4_3seed", "CE-Persona\n3-seed (S18)", _NAVY),
        ("ft_bge_large_v5_compact_swa", "BGE-Large\nSWA (S10)", _BLUE),
        ("ft_cross_encoder_persona_bge_v5", "CE-BGE-v5\n(S10)", _GRAY),
    ):
        if rk in ref_e:
            rr = ref_e[rk]
            bars_a.append((rlbl, float(rr.get("l1_auc", 0.0)), float(rr.get("l2_true_auc", 0.0)), rcol))

    xa = np.arange(len(bars_a))
    wa = 0.36
    b1 = ax1.bar(xa - wa / 2, [x[1] for x in bars_a], width=wa, color=[x[3] for x in bars_a], alpha=0.92, label="L1 AUC (or Fold-0 Guard AUC)")
    b2 = ax1.bar(xa + wa / 2, [x[2] for x in bars_a], width=wa, color=_ORANGE, alpha=0.85, label="L2 True Author-Group AUC")
    for b, val in zip(b1, [x[1] for x in bars_a]):
        if val > 0:
            ax1.text(b.get_x() + b.get_width() / 2, val + 0.002, f"{val:.4f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=_NAVY)
    for b, val in zip(b2, [x[2] for x in bars_a]):
        if val > 0:
            ax1.text(b.get_x() + b.get_width() / 2, val + 0.002, f"{val:.4f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=_ORANGE)
    ax1.axhline(0.785, color=_RED, linestyle="--", linewidth=1.1, label="Fold-0 Hard Guard (0.785)")
    ax1.set_xticks(xa)
    ax1.set_xticklabels([x[0] for x in bars_a], fontsize=7.3, fontweight="bold")
    ax1.set_ylim(0.71, 0.845)
    ax1.set_ylabel("OOF Binary Worth-Reading AUC (y > 1)", fontsize=8.8, fontweight="bold")
    ax1.set_title("A. WP1 Non-LLM Encoders (<=568M, 0 LLMs) & Fold-0 Hard Guard", fontsize=10.0, fontweight="bold", color=_NAVY)
    ax1.legend(fontsize=7.2, frameon=True, loc="lower right")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel B: Spearman Correlation Matrix of Active Non-LLM Encoders (mu_gain OOF)
    ax2 = fig.add_subplot(gs[0, 1])
    smat = wp1.get("spearman_matrix_mu", {}) or {}
    keys = list(smat.keys())
    short_map = {
        "ft_ce_rag_exemplar_bgem3_v12": "CE-RAG-1024",
        "ft_ce_pair_persona_bgem3_v11_v4_3seed": "CE-Pers-3sd",
        "ft_bge_large_v5_compact_swa": "BGE-L-SWA",
        "ft_cross_encoder_persona_bge_v5": "CE-BGE-v5",
        "ft_bge_large_v3": "BGE-L-v3",
    }
    if keys:
        arr = np.array([[float(smat[k1].get(k2, 0.0)) for k2 in keys] for k1 in keys], dtype=np.float64)
        im = ax2.imshow(arr, cmap="YlGnBu", vmin=0.80, vmax=1.00)
        for i in range(len(keys)):
            for j in range(len(keys)):
                v = arr[i, j]
                ax2.text(j, i, f"{v:.4f}", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white" if v > 0.93 else _NAVY)
        lbls = [short_map.get(k, k[:12]) for k in keys]
        ax2.set_xticks(np.arange(len(keys)))
        ax2.set_yticks(np.arange(len(keys)))
        ax2.set_xticklabels(lbls, fontsize=7.8, fontweight="bold", rotation=20, ha="right")
        ax2.set_yticklabels(lbls, fontsize=7.8, fontweight="bold")
        fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    ax2.set_title("B. Non-LLM Encoder Orthogonality (Spearman mu_gain OOF)", fontsize=10.0, fontweight="bold", color=_NAVY)

    # Panel C: WP2 Domain-Isolated w_lt713=0.0 (cav/lics) vs Shared w_lt713=0.50 Sub-Venue A/B
    ax3 = fig.add_subplot(gs[1, 0])
    dab = wp2.get("domain_isolation_ab", {}) or {}
    b_sh = dab.get("baseline_w050_shared", {}) or {}
    b_iso = dab.get("domain_isolated_w0_cl_w05_kl", {}) or {}
    sv_keys = [("l1_auc", "Overall\nAUC"), ("cav_main", "CAV\nMain"), ("lics_main", "LICS\nMain"), ("kr_main", "KR\nMain"), ("lpnmr_main", "LPNMR\nMain")]
    xc = np.arange(len(sv_keys))
    wc = 0.34
    v_sh = [float(b_sh.get(k, 0.0) or 0.0) for k, _ in sv_keys]
    v_is = [float(b_iso.get(k, 0.0) or 0.0) for k, _ in sv_keys]
    c1 = ax3.bar(xc - wc / 2, v_sh, width=wc, color=_GRAY, alpha=0.88, label="S18 Shared w_lt713=0.50 (lgbm_v11)")
    c2 = ax3.bar(xc + wc / 2, v_is, width=wc, color=_NAVY, alpha=0.92, label="S19 Domain-Routed w=0(cav/lics)/0.5(kr/lp)")
    for b, val in zip(c1, v_sh):
        ax3.text(b.get_x() + b.get_width() / 2, val + 0.002, f"{val:.4f}", ha="center", va="bottom", fontsize=7.2, color="#334155")
    for b, val in zip(c2, v_is):
        ax3.text(b.get_x() + b.get_width() / 2, val + 0.002, f"{val:.4f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=_NAVY)
    ax3.set_xticks(xc)
    ax3.set_xticklabels([lbl for _, lbl in sv_keys], fontsize=8.0, fontweight="bold")
    ax3.set_ylim(0.70, 0.90)
    ax3.set_ylabel("Pure Tabular OOF Binary AUC (0 Encoders, 0 LLMs)", fontsize=8.6, fontweight="bold")
    ax3.set_title("C. WP2 Domain-Isolated Pure Tabular A/B (cav +0.0019, kr +0.0030)", fontsize=10.0, fontweight="bold", color=_NAVY)
    ax3.legend(fontsize=7.3, frameon=True, loc="upper left")
    ax3.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel D: WP2 4 Pure DM v12 Models across 3 CV Layers
    ax4 = fig.add_subplot(gs[1, 1])
    m_rows = wp2.get("models", []) or []
    m_names = [str(r["name"]) for r in m_rows]
    m_l1 = [float(r.get("l1_mean_298", 0.0)) for r in m_rows]
    m_l2l = [float(r.get("l2_legacy_mean_298", 0.0)) for r in m_rows]
    m_l2t = [float(r.get("l2_true_mean_298", 0.0)) for r in m_rows]
    yd = np.arange(len(m_names))
    hd = 0.25
    ax4.barh(yd + hd, m_l1, height=hd, color=_NAVY, alpha=0.92, label="L1 Mean 298")
    ax4.barh(yd, m_l2l, height=hd, color=_TEAL, alpha=0.88, label="L2_legacy Mean 298")
    ax4.barh(yd - hd, m_l2t, height=hd, color=_ORANGE, alpha=0.90, label="L2_true_author Mean 298")
    for i in range(len(m_names)):
        ax4.text(max(m_l1[i], m_l2l[i], m_l2t[i]) + 0.0012, yd[i], f"L1={m_l1[i]:.4f} | AUC={m_rows[i]['l1_auc']:.4f}", va="center", ha="left", fontsize=7.4, fontweight="bold", color=_NAVY)
    ax4.set_yticks(yd)
    ax4.set_yticklabels(m_names, fontsize=7.8, fontweight="bold")
    ax4.set_xlim(0.57, 0.682)
    ax4.set_xlabel("HarmonicDCG@298 (1,000-Trial Stratified Eval)", fontsize=8.8, fontweight="bold")
    ax4.set_title("D. WP2 4 Pure Non-LLM Data Mining v12 Models (3 Seeds, 0 LLMs)", fontsize=10.0, fontweight="bold", color=_NAVY)
    ax4.legend(fontsize=7.4, frameon=True, loc="lower right")
    ax4.grid(axis="x", linestyle=":", alpha=0.45)

    fig.suptitle(
        "Session 19: 100% Pure Non-LLM Data Mining v12 — Multi-Backbone Encoders, Orthogonality & Domain-Isolated Models",
        fontsize=12.4,
        fontweight="bold",
        color=_NAVY,
        y=0.985,
    )
    out_p = out_dir / "fig1_session19_pure_dm_v12_encoders_and_models.png"
    fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_p


def generate_fig2(cfg: ProjectConfig, s19: dict[str, Any], out_dir: Path) -> Path:
    """Fig 2: 2 Anti-DC Pools (Stage-2 Cap<=0.35), LPNMR-Only Year Offset Ablation, Kappa Curve 0.92..1.08, Cross-Session Trajectory."""
    s19_dir = Path(s19["artifacts_s19_dir"])
    raw = dict(s19.get("raw", {}) or {})
    es = _load_json(s19_dir / "ensemble_summary.json")
    ab = _load_json(s19_dir / "ab_pool_audit.json")
    lp = _load_json(s19_dir / "lpnmr_year_ablation.json")
    ks = _load_json(s19_dir / "kappa_sweep_audit.json")
    s16_es = _load_json(_resolve_path(cfg, raw, "artifacts_s16_dir", "artifacts/session16_dm") / "ensemble_summary.json")
    s18_es = _load_json(_resolve_path(cfg, raw, "artifacts_s18_dir", "artifacts/session18_dm") / "ensemble_summary.json")

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CBD5E1"})
    fig = plt.figure(figsize=(16.8, 11.4), dpi=300)
    gs = GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.26)

    # Panel A: 2 Anti-DC Pure Non-LLM Pools x 6 Strategies (L1 AUC & CalLL)
    ax1 = fig.add_subplot(gs[0, 0])
    cells = ab.get("cells", []) or []
    pool_order = [
        ("dm_v12_pure_nonllm_stage1_only", "Pool 1: Stage-1 Only (0% S2)", _NAVY),
        ("dm_v12_pure_nonllm_capped_stage2", "Pool 2: Capped S2 (<=35%)", _TEAL),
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
    xs = np.arange(len(strat_order))
    w = 0.34
    for idx, (pk, plbl, col) in enumerate(pool_order):
        vals = [float((cmap.get((pk, sk), {}) or {}).get("l1_auc", 0.0)) for sk, _ in strat_order]
        bars = ax1.bar(xs + (idx - 0.5) * w, vals, width=w, color=col, alpha=0.90, label=plbl)
        for b, v in zip(bars, vals):
            if v > 0:
                ax1.text(b.get_x() + b.get_width() / 2, v + 0.00025, f"{v:.4f}", ha="center", va="bottom", fontsize=6.6, rotation=90, fontweight="bold", color=col)
    ax1.axhline(0.83424, color=_GRAY, linestyle="--", linewidth=1.1, label="S13 2-LLM Ref AUC (0.83424)")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for _, lbl in strat_order], fontsize=7.6, fontweight="bold")
    ax1.set_ylim(0.831, 0.8405)
    ax1.set_ylabel("Nested L1 Binary Worth-Reading AUC (0 LLMs)", fontsize=8.8, fontweight="bold")
    ax1.set_title("A. 2 Anti-DC Pure Non-LLM Pools x 6 Meta-Strategies (All Beat 2-LLM S13)", fontsize=9.8, fontweight="bold", color=_NAVY)
    ax1.legend(fontsize=7.2, frameon=True, loc="lower right")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel B: LPNMR-Only Bayesian Year Calibration Ablation (Before vs After, non-lpnmr diff == 0.0)
    ax2 = fig.add_subplot(gs[0, 1])
    by_cell = lp.get("by_cell", {}) or {}
    lp_keys = [
        ("dm_v12_pure_nonllm_stage1_only__caruana_logit_geom_blend", "S1/Caruana\n(Primary)"),
        ("dm_v12_pure_nonllm_stage1_only__l2_logit_stacker_probs_only", "S1/L2-Logit"),
        ("dm_v12_pure_nonllm_stage1_only__hybrid_ordinal_l2_50_50", "S1/HybOrd"),
        ("dm_v12_pure_nonllm_capped_stage2__l2_logit_stacker_probs_only", "S2Cap/L2"),
        ("dm_v12_pure_nonllm_capped_stage2__hybrid_caruana_l2_logit_50_50", "S2Cap/Hyb\n(Hedge)"),
    ]
    xb = np.arange(len(lp_keys))
    wb = 0.34
    v_bef = [float((by_cell.get(k, {}) or {}).get("lpnmr_auc_before", 0.0)) for k, _ in lp_keys]
    v_aft = [float((by_cell.get(k, {}) or {}).get("lpnmr_auc_after", 0.0)) for k, _ in lp_keys]
    l1b = ax2.bar(xb - wb / 2, v_bef, width=wb, color=_GRAY, alpha=0.88, label="Before LPNMR-Only Year Offset")
    l2b = ax2.bar(xb + wb / 2, v_aft, width=wb, color=_GREEN, alpha=0.92, label="After LPNMR-Only Year Offset (non-lpnmr diff=0)")
    for b, vb, va in zip(l2b, v_bef, v_aft):
        ax2.text(b.get_x() + b.get_width() / 2, va + 0.0012, f"+{va - vb:.4f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=_GREEN)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for _, lbl in lp_keys], fontsize=7.6, fontweight="bold")
    ax2.set_ylim(0.925, 0.968)
    ax2.set_ylabel("Nested OOF LPNMR Binary AUC (All Years)", fontsize=8.8, fontweight="bold")
    ax2.set_title("B. WP3.2 LPNMR-Only Bayesian Year Offset (+0.006 to +0.012 AUC, 12/12 Adopted)", fontsize=9.6, fontweight="bold", color=_NAVY)
    ax2.legend(fontsize=7.2, frameon=True, loc="lower right")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel C: Unclamped Kappa Cutoff Curve (0.92 -> 1.08): L1, L2_true & Test Kept %
    ax3 = fig.add_subplot(gs[1, 0])
    k_rows = ks.get("rows", []) or []
    if k_rows:
        kx = [float(r["kappa"]) for r in k_rows]
        kl1 = [float(r["l1_mean_298"]) for r in k_rows]
        kl2t = [float(r["l2_true_author_mean_298"]) for r in k_rows]
        ktk = [float(r["test_kept_pct"]) for r in k_rows]
        ax3.plot(kx, kl1, marker="o", linewidth=2.2, color=_NAVY, label="L1 Mean 298")
        ax3.plot(kx, kl2t, marker="s", linewidth=2.0, color=_TEAL, label="L2 True Author Mean 298")
        ax3_r = ax3.twinx()
        ax3_r.plot(kx, ktk, marker="^", linestyle="--", linewidth=1.8, color=_ORANGE, label="Test Kept % (Right)")
        ax3_r.set_ylabel("Test Kept %", fontsize=8.8, fontweight="bold", color=_ORANGE)
        ax3_r.tick_params(axis="y", colors=_ORANGE)
        ax3.axvline(float(es.get("q_weight_kappa", 0.98)), color=_BLUE, linestyle=":", linewidth=1.6, label=f"Primary k={float(es.get('q_weight_kappa', 0.98)):.2f}")
        ax3.axvline(float(es.get("hedge_q_weight_kappa", 0.92)), color=_GREEN, linestyle=":", linewidth=1.6, label=f"Hedge OOF-Peak k={float(es.get('hedge_q_weight_kappa', 0.92)):.2f}")
        l1h, l1l = ax3.get_legend_handles_labels()
        l2h, l2l = ax3_r.get_legend_handles_labels()
        ax3.legend(l1h + l2h, l1l + l2l, fontsize=7.0, frameon=True, loc="lower left")
    ax3.set_xlabel("Precision Weight kappa (Lower kappa = Higher Recall, Unclamped vs S18 k>=1.08)", fontsize=8.4, fontweight="bold")
    ax3.set_ylabel("HarmonicDCG@298 (1,000-Trial Eval)", fontsize=8.8, fontweight="bold")
    ax3.set_title("C. WP3.3 Unclamped Kappa Curve (0.92 -> 1.08) & OOF-Peak Verification", fontsize=9.8, fontweight="bold", color=_NAVY)
    ax3.grid(linestyle=":", alpha=0.45)

    # Panel D: Cross-Session Milestone Trajectory (S13 Ref -> S16 -> S18 -> S19 Primary & Hedge)
    ax4 = fig.add_subplot(gs[1, 1])
    np_p = es.get("nested_primary", {}) or {}
    np_h = es.get("nested_hedge", {}) or {}
    l2t_p = es.get("layer2_true_author_ensemble", {}) or {}
    l2t_h = es.get("layer2_true_author_hedge", {}) or {}
    s16_h = s16_es.get("nested_hedge", {}) or {}
    s18_p = s18_es.get("nested_primary", {}) or {}
    s18_l2t = s18_es.get("layer2_true_author_ensemble", {}) or {}
    milestones = [
        ("S13 Hedge\n(2-LLM Ref\n0.66876 LB)", 0.62903, 0.83424, 1.12430, _GRAY),
        ("S16 Hedge\n(0-LLM\n0.66810 LB)", float(s16_h.get("mean_298", 0.62583)), float(s16_h.get("binary_auc", 0.83239)), float(s16_h.get("logloss_cal", 1.12574)), _BLUE),
        ("S18 Primary\n(0-LLM\n0.66615 LB)", float(s18_p.get("mean_298", 0.63122)), float(s18_p.get("binary_auc", 0.83528)), float(s18_p.get("logloss_cal", 1.12049)), _ORANGE),
        ("S19 Primary\n(0-LLM S1-Only\n59.40%)", float(np_p.get("mean_298", 0.0)), float(np_p.get("binary_auc", 0.0)), float(np_p.get("logloss_cal", 0.0)), _NAVY),
        ("S19 Hedge\n(0-LLM OOF-Pk\n62.25%)", float(np_h.get("mean_298", 0.0)), float(np_h.get("binary_auc", 0.0)), float(np_h.get("logloss_cal", 0.0)), _GREEN),
    ]
    xd = np.arange(len(milestones))
    bars_l1 = ax4.bar(xd, [m[1] for m in milestones], width=0.52, color=[m[4] for m in milestones], alpha=0.92)
    for b, m in zip(bars_l1, milestones):
        ax4.text(
            b.get_x() + b.get_width() / 2,
            m[1] + 0.0005,
            f"298={m[1]:.5f}\nAUC={m[2]:.4f}\nLL={m[3]:.4f}",
            ha="center",
            va="bottom",
            fontsize=6.9,
            fontweight="bold",
            color=_NAVY,
        )
    ax4.axhline(0.6350, color=_GOLD, linestyle="--", linewidth=1.2, label="Gate S19 L1 Floor (0.6350)")
    ax4.set_xticks(xd)
    ax4.set_xticklabels([m[0] for m in milestones], fontsize=7.5, fontweight="bold")
    ax4.set_ylim(0.620, 0.642)
    ax4.set_ylabel("Nested L1 Mean HarmonicDCG@298", fontsize=8.8, fontweight="bold")
    ax4.set_title(
        f"D. Cross-Session Pure Non-LLM Breakthrough (S19H L2_true={float(l2t_h.get('mean_298', 0.0)):.5f} vs S18 {float(s18_l2t.get('mean_298', 0.0)):.5f})",
        fontsize=9.4,
        fontweight="bold",
        color=_NAVY,
    )
    ax4.legend(fontsize=7.3, frameon=True, loc="lower right")
    ax4.grid(axis="y", linestyle=":", alpha=0.45)

    fig.suptitle(
        "Session 19: Pure Non-LLM v12 Meta-CV, LPNMR Year Calibration, Unclamped Cutoff & Project Trajectory (0 LLMs)",
        fontsize=12.4,
        fontweight="bold",
        color=_NAVY,
        y=0.985,
    )
    out_p = out_dir / "fig2_session19_pure_dm_lpnmr_kappa_and_trajectory.png"
    fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_p


def generate_all_session19_dm_figures(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session19_dm.yaml",
) -> list[Path]:
    eff_cfg = cfg or load_config(config_path=config_path)
    s19 = load_session19_dm_settings(eff_cfg, config_path=config_path)
    out_dir = eff_cfg.project_root / "reports" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    return [generate_fig1(eff_cfg, s19, out_dir), generate_fig2(eff_cfg, s19, out_dir)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Session 19 100% Pure Non-LLM Data Mining v12 Figures.")
    parser.add_argument("--config", type=str, default="configs/session19_dm.yaml")
    args = parser.parse_args(argv)
    paths = generate_all_session19_dm_figures(config_path=args.config)
    for p in paths:
        print(f"Generated figure: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
