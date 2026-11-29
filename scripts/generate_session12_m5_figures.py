"""Generate 2 publication-grade 300-DPI figures for Method-5 / Session 12 in reports/figures/."""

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
from matplotlib.gridspec import GridSpec
import numpy as np

from src.optimization.caruana_ensemble import load_session12_m5_settings
from src.utils.config import ProjectConfig, load_config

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


def _resolve_path(cfg: ProjectConfig, raw: dict[str, Any], key: str, default_rel: str) -> Path:
    paths_cfg = dict(raw.get("paths", {}) or {})
    val = raw.get(key, paths_cfg.get(key, default_rel))
    p = Path(str(val))
    return p if p.is_absolute() else (cfg.project_root / p)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def generate_fig1(cfg: ProjectConfig, s12: dict[str, Any], out_dir: Path) -> Path:
    """Fig 1: Method-5 Open-Weight LLMs vs Method-4 Anchors, Sub-Venue AUCs & Spearman Diversity."""
    s12_dir = Path(s12["artifacts_s12_dir"])
    wp2 = _load_json(s12_dir / "wp2_llm_comparison.json")
    m5_es = _load_json(s12_dir / "ensemble_summary.json")
    s11_es = _load_json(_resolve_path(cfg, dict(s12.get("raw", {}) or {}), "artifacts_s11_dir", "artifacts/session11") / "ensemble_summary.json")

    opt = dict(s12.get("optimization_s12_m5", {}) or {})
    qf = dict(opt.get("quality_floor", {}) or {})
    min_l1_auc = float(qf.get("min_l1_auc", 0.785))
    min_llm_auc = float(qf.get("min_m5_llm_auc", 0.790))
    fold0_abort = float(
        dict(s12.get("llm_qlora_m5", {}).get("shared", {}) or {}).get("fold0_hard_abort_auc", 0.775)
    )

    m5_map = {str(r["name"]): r for r in wp2.get("m5_models", [])}
    m4_map = {str(r["name"]): r for r in wp2.get("m4_anchors", [])}
    adm_names = {str(m["name"]) for m in m5_es.get("admitted_models", [])}

    bar_specs = [
        ("llm_qwen3_reranker_4b_qlora", "M5 Qwen3-Rerank-4B\nCausal LoRA (Fold-0)", True, "ABORT"),
        ("llm_nemotron_rerank_1b_v2_venue_rag", "M5 Nemotron-1B\nVenue-RAG LoRA (Fold-0)", True, "ABORT"),
        ("llm_qwen3_4b_instruct_probe", "M5 Qwen3-4B-Instruct\nFrozen Probe (7680d)", True, "PROBE"),
        ("llm_qwen3_reranker_4b_probe", "M5 Qwen3-Reranker-4B\nFrozen Probe (7680d)", True, "PROBE"),
        ("lgbm_v7_llm4b_fusion", "M5 LGBM v7 Anti-DC\n+ 4B LLM SVD24", True, "FUSION"),
        ("llm_nemotron_rerank_1b_v2", "M5 Nemotron-Rerank-1B-v2\nBidirectional LoRA", True, "ADMIT"),
        ("ft_ce_pair_persona_bgem3_v6_3seed", "M4 S11 BGE-M3\n3-Seed Cross-Enc", False, "M4"),
        ("ft_bge_large_v5_compact_swa", "M4 S10 BGE-Large\nCompact SWA", False, "M4"),
        ("lgbm_v6_residual_bc_clean", "M4 S11 LGBM v6\nResidual-BC Clean", False, "M4"),
    ]

    fig = plt.figure(figsize=(22.5, 9.5))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.15, 1.12], height_ratios=[1.02, 1.0], wspace=0.23, hspace=0.38)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    ya = np.arange(len(bar_specs))
    h_bar = 0.36
    l1_aucs: list[float] = []
    l2_aucs: list[float] = []
    l1_cols: list[str] = []
    l2_cols: list[str] = []
    annots: list[str] = []

    for name, _lbl, is_m5, kind in bar_specs:
        rec = m5_map.get(name, {}) if is_m5 else m4_map.get(name, {})
        if kind == "ABORT":
            a1 = float(rec.get("fold0_auc", 0.0) or 0.0)
            a2 = 0.0
            l1_cols.append(_RED)
            l2_cols.append("#FEB2B2")
            annots.append(f"Fold0={a1:.4f} [ABORTED < {fold0_abort:.3f}]")
        else:
            a1 = float(rec.get("l1_auc", 0.0) or 0.0)
            a2 = float(rec.get("l2_auc", 0.0) or 0.0)
            m1 = float(rec.get("l1_mean_298", 0.0) or 0.0)
            m2 = float(rec.get("l2_mean_298", 0.0) or 0.0)
            if name in adm_names and is_m5:
                l1_cols.append(_GREEN)
                l2_cols.append("#9AE6B4")
                annots.append(f"L1={a1:.4f} (298={m1:.4f}) | L2={a2:.4f} (298={m2:.4f}) [ADMITTED]")
            elif is_m5:
                l1_cols.append(_ORANGE)
                l2_cols.append("#FBD38D")
                annots.append(f"L1={a1:.4f} (298={m1:.4f}) | L2={a2:.4f} [REJECT < {min_l1_auc:.3f}]")
            else:
                l1_cols.append(_BLUE)
                l2_cols.append("#90CDF4")
                annots.append(f"L1={a1:.4f} (298={m1:.4f}) | L2={a2:.4f} (298={m2:.4f}) [M4 REF]")
        l1_aucs.append(a1)
        l2_aucs.append(a2)

    ax_a.barh(ya + h_bar / 2.0, l1_aucs, height=h_bar, color=l1_cols, edgecolor=_NAVY, linewidth=0.6, label="L1 Binary AUC (or Fold-0 if aborted)")
    ax_a.barh(ya - h_bar / 2.0, l2_aucs, height=h_bar, color=l2_cols, edgecolor=_NAVY, linewidth=0.6, label="L2 Author-Group Binary AUC")
    ax_a.axvline(fold0_abort, color=_RED, linestyle="-.", linewidth=1.35, label=f"Fold-0 Hard Abort = {fold0_abort:.3f}")
    ax_a.axvline(min_l1_auc, color=_ORANGE, linestyle="--", linewidth=1.45, label=f"General Floor = {min_l1_auc:.3f}")
    ax_a.axvline(min_llm_auc, color=_GREEN, linestyle=":", linewidth=1.75, label=f"M5 LLM Floor = {min_llm_auc:.3f}")

    for idx, (a1, a2, txt, (_, _, is_m5, kind)) in enumerate(zip(l1_aucs, l2_aucs, annots, bar_specs)):
        ax_a.text(
            max(a1, a2) + 0.0025,
            ya[idx],
            txt,
            va="center",
            ha="left",
            fontsize=6.9,
            fontweight="bold" if (kind == "ADMIT" or not is_m5) else "normal",
            color=_RED if kind == "ABORT" else (_GREEN if kind == "ADMIT" else _NAVY),
        )

    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([lbl for _, lbl, _, _ in bar_specs], fontsize=7.9, fontweight="bold")
    ax_a.set_xlim(0.68, 0.945)
    ax_a.set_xlabel("Binary ROC-AUC (Worth y > 1)", fontsize=9.8, fontweight="bold")
    ax_a.set_title("A. Method-5 Open-Weight LLMs, Probes & Fusion vs. Method-4 Anchors", fontsize=10.8, fontweight="bold", color=_NAVY, pad=10)
    ax_a.legend(fontsize=7.3, frameon=True, loc="lower right")

    # Panel B: Sub-Venue AUCs (Method-4 S11 Primary vs Method-5 Primary vs Individual Encoders)
    subvenues = [("lics_main", "LICS Main"), ("cav_main", "CAV Main"), ("kr_main", "KR Main"), ("lpnmr_main", "LPNMR Main")]
    nem_sv = m5_map["llm_nemotron_rerank_1b_v2"].get("subvenue_aucs", {})
    ce3_sv = m4_map["ft_ce_pair_persona_bgem3_v6_3seed"].get("subvenue_aucs", {})
    s11_p = s11_es["nested_primary"]
    m5_p = m5_es["nested_primary"]

    series_b = [
        ("M5 Nemotron-1B-v2 (LoRA)", [float(nem_sv.get(k, 0.0)) for k, _ in subvenues], _TEAL),
        ("M4 S11 BGE-M3 (3-Seed CE)", [float(ce3_sv.get(k, 0.0)) for k, _ in subvenues], _BLUE),
        ("M4 S11 Primary Ensemble", [float(s11_p.get(f"subvenue_{k}", 0.0)) for k, _ in subvenues], _GRAY),
        ("M5 S12 Primary Ensemble", [float(m5_p.get(f"subvenue_{k}", 0.0)) for k, _ in subvenues], _GREEN),
    ]
    xb = np.arange(len(subvenues))
    wb = 0.19
    for s_idx, (s_lbl, vals, col) in enumerate(series_b):
        bars = ax_b.bar(xb + (s_idx - 1.5) * wb, vals, width=wb, color=col, edgecolor=_NAVY, linewidth=0.5, label=s_lbl)
        for bar in bars:
            hv = bar.get_height()
            ax_b.text(bar.get_x() + bar.get_width() / 2.0, hv + 0.003, f"{hv:.3f}", ha="center", va="bottom", fontsize=6.4, rotation=90, fontweight="bold", color=col)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl in subvenues], fontsize=8.4, fontweight="bold")
    ax_b.set_ylim(0.70, 0.995)
    ax_b.set_ylabel("Binary ROC-AUC", fontsize=9.4, fontweight="bold")
    ax_b.set_title("B. Sub-Venue AUC Comparison: Individual LLMs & Method-4 vs. Method-5 Ensembles", fontsize=10.3, fontweight="bold", color=_NAVY, pad=8)
    ax_b.legend(fontsize=7.1, frameon=True, loc="upper left", ncol=2)

    # Panel C: Spearman Diversity Matrix vs Method-4 Anchors
    sp_dict = wp2.get("spearman_vs_m4", {})
    m5_rows_hm = [
        ("llm_nemotron_rerank_1b_v2", "Nemotron-1B LoRA"),
        ("lgbm_v7_llm4b_fusion", "LGBM v7 4B Fusion"),
        ("llm_qwen3_reranker_4b_probe", "Qwen3-Rerank-4B Probe"),
        ("llm_qwen3_4b_instruct_probe", "Qwen3-Instruct-4B Probe"),
    ]
    m4_cols_hm = [
        ("ft_ce_pair_persona_bgem3_v6_3seed", "M4 BGE-M3\n3-Seed CE"),
        ("ft_arctic_embed_l_v2_v6", "M4 Arctic-L\nv2 Bi-Enc"),
        ("ft_bge_large_v5_compact_swa", "M4 BGE-L\nSWA"),
        ("lgbm_v6_residual_bc_clean", "M4 LGBM v6\nClean"),
        ("venue_specialist_routed_v6", "M4 Venue\nSpecialist"),
        ("lgbm_v5_ordinal_deepv3", "M4 LGBM v5\nDeep-v3"),
    ]
    mat = np.zeros((len(m5_rows_hm), len(m4_cols_hm)), dtype=np.float64)
    for i, (rk, _) in enumerate(m5_rows_hm):
        for j, (ck, _) in enumerate(m4_cols_hm):
            mat[i, j] = float((sp_dict.get(rk, {}).get(ck, {}) or {}).get("spearman_p_worth", 0.0))

    im = ax_c.imshow(mat, cmap="YlGnBu", vmin=0.60, vmax=0.90, aspect="auto")
    ax_c.grid(False)
    ax_c.set_xticks(np.arange(len(m4_cols_hm)))
    ax_c.set_xticklabels([lbl for _, lbl in m4_cols_hm], fontsize=7.6, fontweight="bold")
    ax_c.set_yticks(np.arange(len(m5_rows_hm)))
    ax_c.set_yticklabels([lbl for _, lbl in m5_rows_hm], fontsize=7.8, fontweight="bold")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax_c.text(j, i, f"{v:.4f}", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#FFFFFF" if v >= 0.78 else _NAVY)
    fig.colorbar(im, ax=ax_c, fraction=0.03, pad=0.02, label="Spearman rho (p_worth)")
    ax_c.set_title("C. Rank Diversity: Method-5 LLMs vs. Top Method-4 Models (Genuine Cross-Paradigm Signal)", fontsize=10.3, fontweight="bold", color=_NAVY, pad=8)

    fig.suptitle(
        "Method-5 / Session 12: Open-Weight Local LLMs (Llama-Nemotron-1B-v2 + Qwen3-4B) vs. Method-4 Ceiling",
        fontsize=13.5,
        fontweight="bold",
        color=_NAVY,
        y=0.97,
    )
    fig.subplots_adjust(left=0.14, right=0.95, top=0.90, bottom=0.07)
    out_path = out_dir / "fig1_session12_m5_llm_and_subvenue_comparison.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig2(cfg: ProjectConfig, s12: dict[str, Any], out_dir: Path) -> Path:
    """Fig 2: 12-Session Trajectory (S1..M5-S12), 24-Cell Pool x Strategy Pareto & CAV DNN Ranks."""
    raw = dict(s12.get("raw", {}) or {})
    s12_dir = Path(s12["artifacts_s12_dir"])
    s12_es = _load_json(s12_dir / "ensemble_summary.json")

    def _dir(key: str, default_rel: str) -> Path:
        return _resolve_path(cfg, raw, key, default_rel)

    s1_sum = _load_json(_dir("artifacts_dir", "artifacts/session1") / "session1_summary.json")
    s2_es = _load_json(_dir("artifacts_s2_dir", "artifacts/session2") / "ensemble_summary.json")
    s4_es = _load_json(_dir("artifacts_s4_dir", "artifacts/session4") / "ensemble_summary.json")
    s6_es = _load_json(_dir("artifacts_s6_dir", "artifacts/session6") / "ensemble_summary.json")
    s8_es = _load_json(_dir("artifacts_s8_dir", "artifacts/session8") / "ensemble_summary.json")
    s9_es = _load_json(_dir("artifacts_s9_dir", "artifacts/session9") / "ensemble_summary.json")
    s10_es = _load_json(_dir("artifacts_s10_dir", "artifacts/session10") / "ensemble_summary.json")
    s11_es = _load_json(_dir("artifacts_s11_dir", "artifacts/session11") / "ensemble_summary.json")

    milestones = [
        ("S1\nBase", float(s1_sum["layer1_best"]["mean_298"]), float(s1_sum["layer1_best"]["oof_logloss_cal"]), float(s1_sum["layer2_results"][0]["mean_298"])),
        ("S2\n(0.6346)", float(s2_es["nested_primary"]["mean_298"]), float(s2_es["nested_primary"]["logloss_cal"]), float(s2_es["layer2_ensemble"]["mean_298"])),
        ("S4\n(0.6470)", float(s4_es["nested_primary"]["mean_298"]), float(s4_es["nested_primary"]["logloss_cal"]), float(s4_es["layer2_ensemble"]["mean_298"])),
        ("S6\n(0.6502)", float(s6_es["nested_primary"]["mean_298"]), float(s6_es["nested_primary"]["logloss_cal"]), float(s6_es["layer2_ensemble"]["mean_298"])),
        ("S8H\n(0.6511)", float(s8_es["nested_hedge"]["mean_298"]), float(s8_es["nested_hedge"]["logloss_cal"]), float(s8_es["layer2_hedge"]["mean_298"])),
        ("S9P\n(0.6549)", float(s9_es["nested_primary"]["mean_298"]), float(s9_es["nested_primary"]["logloss_cal"]), float(s9_es["layer2_ensemble"]["mean_298"])),
        ("S10P\n(0.6637)", float(s10_es["nested_primary"]["mean_298"]), float(s10_es["nested_primary"]["logloss_cal"]), float(s10_es["layer2_ensemble"]["mean_298"])),
        ("S10H\n(0.6653)", float(s10_es["nested_hedge"]["mean_298"]), float(s10_es["nested_hedge"]["logloss_cal"]), float(s10_es["layer2_hedge"]["mean_298"])),
        ("S11P\nM4 End", float(s11_es["nested_primary"]["mean_298"]), float(s11_es["nested_primary"]["logloss_cal"]), float(s11_es["layer2_ensemble"]["mean_298"])),
        ("M5-S12\nPrimary", float(s12_es["nested_primary"]["mean_298"]), float(s12_es["nested_primary"]["logloss_cal"]), float(s12_es["layer2_ensemble"]["mean_298"])),
    ]

    fig = plt.figure(figsize=(22.5, 6.4))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.12, 1.05, 1.0], wspace=0.38)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    # Panel A: 12-Session Trajectory
    xm = np.arange(len(milestones))
    l1_v = [m[1] for m in milestones]
    ll_v = [m[2] for m in milestones]
    l2_v = [m[3] for m in milestones]

    ax1.plot(xm, l1_v, color=_NAVY, marker="o", linewidth=2.2, markersize=6.0, label="L1 Mean 298 (Left)")
    ax1.plot(xm, l2_v, color=_TEAL, marker="s", linewidth=2.0, markersize=5.5, label="L2 Author-Group 298 (Left)")
    ax1.set_xticks(xm)
    ax1.set_xticklabels([m[0] for m in milestones], fontsize=7.0, fontweight="bold")
    ax1.set_ylim(0.590, 0.642)
    ax1.set_ylabel("HarmonicDCG@298", fontsize=9.6, fontweight="bold")
    for xi, (v1, v2) in enumerate(zip(l1_v, l2_v)):
        if xi in (0, 2, 5, 7, 8, 9):
            ax1.text(xi, v1 + 0.0011, f"{v1:.4f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=_GREEN if xi == 9 else _NAVY)
        if xi in (8, 9):
            ax1.text(xi, v2 - 0.0014, f"{v2:.4f}", ha="center", va="top", fontsize=6.4, fontweight="bold", color=_TEAL)

    ax1_r = ax1.twinx()
    ax1_r.plot(xm, ll_v, color=_RED, marker="^", linestyle="--", linewidth=1.6, markersize=5.2, label="Cal LogLoss (Right)")
    ax1_r.set_ylim(1.110, 1.248)
    ax1_r.grid(False)
    ax1_r.set_ylabel("Calibrated LogLoss", fontsize=9.2, fontweight="bold", color=_RED)
    for xi in (7, 8, 9):
        ax1_r.text(xi, ll_v[xi] - 0.004, f"{ll_v[xi]:.4f}", ha="center", va="top", fontsize=6.4, fontweight="bold", color=_RED)
    ax1.axvspan(8.5, 9.5, color="#C6F6D5", alpha=0.35)
    ax1.set_title("A. 12-Session Trajectory: Method-4 -> Method-5 Local LLMs", fontsize=10.3, fontweight="bold", color=_NAVY, pad=10)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=6.7, frameon=True, loc="upper left")

    # Panel B: 24-cell Pool x Strategy Pareto Frontier
    grid = list(s12_es.get("pool_strategy_comparison", []) or [])
    pool_colors = {
        "m5_llm_only": _GOLD,
        "m5_llm_plus_pure_tab_v5": _ORANGE,
        "m5_llm_plus_s10_elite": _TEAL,
        "m5_llm_full_clean": _BLUE,
    }
    strat_markers = {
        "caruana_logit_geom_blend": "o",
        "l2_logit_stacker_probs_only": "s",
        "ordinal_logit_meta_stacker": "^",
        "venue_gated_logit_stacker": "D",
        "tri_meta_calibrated_blend": "P",
        "hybrid_caruana_l2_logit_50_50": "v",
    }
    plotted_p: set[str] = set()
    for row in grid:
        pm = str(row["pool_mode"])
        st = str(row["strategy"])
        col = pool_colors.get(pm, _GRAY)
        mk = strat_markers.get(st, "o")
        lbl = pm if pm not in plotted_p else None
        plotted_p.add(pm)
        ax2.scatter(float(row["l1_cal_logloss"]), float(row["l1_mean_298"]), s=62 if pm == "m5_llm_full_clean" else 48, color=col, marker=mk, edgecolor=_NAVY, linewidth=0.7, alpha=0.92, label=lbl)

    bg = dict(s12_es["benchmark_gate"])
    ax2.axvline(float(bg["max_cal_logloss"]), color=_GREEN, linestyle="--", linewidth=1.35, label=f"Gate CalLL <= {float(bg['max_cal_logloss']):.4f}")
    ax2.axhline(float(bg["min_l1_mean_298"]), color=_GREEN, linestyle=":", linewidth=1.45, label=f"Gate L1 >= {float(bg['min_l1_mean_298']):.4f}")
    ax2.scatter([float(s11_es["nested_primary"]["logloss_cal"])], [float(s11_es["nested_primary"]["mean_298"])], s=110, color=_GRAY, marker="X", edgecolor=_NAVY, linewidth=1.0, zorder=8, label="M4 S11 Primary")
    ax2.scatter([float(s12_es["nested_primary"]["logloss_cal"])], [float(s12_es["nested_primary"]["mean_298"])], s=165, color=_GOLD, marker="*", edgecolor=_RED, linewidth=1.1, zorder=9, label="M5-S12 Primary")
    ax2.scatter([float(s12_es["nested_hedge"]["logloss_cal"])], [float(s12_es["nested_hedge"]["mean_298"])], s=125, color=_RED, marker="*", edgecolor=_NAVY, linewidth=0.8, zorder=9, label="M5-S12 Hedge")
    ax2.set_xlim(1.118, 1.204)
    ax2.set_ylim(0.610, 0.635)
    ax2.set_xlabel("Calibrated LogLoss (Lower = Better)", fontsize=9.4, fontweight="bold")
    ax2.set_ylabel("L1 Mean HarmonicDCG@298", fontsize=9.4, fontweight="bold")
    ax2.set_title("B. WP3 24-Cell (4 Pools x 6 Strategies) Pareto Frontier", fontsize=10.3, fontweight="bold", color=_NAVY, pad=10)
    ax2.legend(fontsize=6.4, frameon=True, loc="lower left")

    # Panel C: CAV DNN 7 Verification Monitor Papers Rank Trajectory
    cav_tbl = list((s12_es.get("cav_dnn_rank_comparison", {}) or {}).get("table", []) or [])
    stages_cav = [
        ("S8 P", "S8_Primary_archived_rank"),
        ("S9 P", "S9_Primary_archived_rank"),
        ("S10 P", "S10_Primary_archived_rank"),
        ("S11 P", "S11_Primary_archived_rank"),
        ("M5 P", "M5_S12_Primary_rank"),
        ("M5 H", "M5_S12_Hedge_rank"),
    ]
    xc = np.arange(len(stages_cav))
    palette = [_NAVY, _BLUE, _TEAL, _GREEN, _ORANGE, _PURPLE, _RED]
    for idx_p, rec in enumerate(cav_tbl):
        pid = int(rec["id"])
        ranks = [int(rec[k]) for _, k in stages_cav]
        col = palette[idx_p % len(palette)]
        ax3.plot(xc, ranks, marker="o", linewidth=1.9, markersize=5.4, color=col, label=f"ID {pid} (M5P #{ranks[4]}, H #{ranks[5]})")
        ax3.text(xc[0] - 0.08, ranks[0], f"#{ranks[0]}", ha="right", va="center", fontsize=6.4, fontweight="bold", color=col)
        ax3.text(xc[4], ranks[4] - 1.3, f"#{ranks[4]}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=col)
        ax3.text(xc[5] + 0.08, ranks[5], f"#{ranks[5]}", ha="left", va="center", fontsize=6.4, fontweight="bold", color=col)

    max_rank_bound = int(s12["optimization_s12_m5"]["primary_policy"].get("cav_dnn_max_rank", 65))
    ax3.axhline(max_rank_bound, color=_RED, linestyle="--", linewidth=1.25, label=f"CAV DNN Max Rank <= #{max_rank_bound}")
    ax3.invert_yaxis()
    ax3.set_xticks(xc)
    ax3.set_xticklabels([lbl for lbl, _ in stages_cav], fontsize=7.6, fontweight="bold")
    ax3.set_xlim(-0.45, len(stages_cav) - 0.45)
    ax3.set_ylim(86, 4)
    ax3.set_ylabel("Submission Priority Rank (Top = #1)", fontsize=9.4, fontweight="bold")
    ax3.set_title("C. CAV DNN 7 Monitor Papers Rank Trajectory (S8 -> M5-S12)", fontsize=10.3, fontweight="bold", color=_NAVY, pad=10)
    ax3.legend(fontsize=6.4, frameon=True, loc="lower left")

    fig.suptitle(
        "Method-5 / Session 12 Trajectory, 24-Cell Nested Meta-CV Pareto & CAV DNN Monitor",
        fontsize=13.5,
        fontweight="bold",
        color=_NAVY,
        y=0.975,
    )
    fig.subplots_adjust(left=0.05, right=0.98, top=0.87, bottom=0.14)
    out_path = out_dir / "fig2_session12_m5_pool_pareto_and_trajectory.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_session12_m5_figures(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session12_m5.yaml",
    out_dir: Path | None = None,
) -> list[Path]:
    """Generate both Method-5 / Session 12 300-DPI PNG figures under reports/figures/."""
    eff_cfg = cfg or load_config(config_path)
    s12 = load_session12_m5_settings(eff_cfg, config_path=config_path)
    eff_out = out_dir or Path(
        dict(s12.get("raw", {}) or {}).get("figures_dir", eff_cfg.project_root / "reports" / "figures")
    )
    if not eff_out.is_absolute():
        eff_out = eff_cfg.project_root / eff_out
    eff_out.mkdir(parents=True, exist_ok=True)
    return [
        generate_fig1(eff_cfg, s12, eff_out),
        generate_fig2(eff_cfg, s12, eff_out),
    ]


generate_session12_m5_figures = generate_all_session12_m5_figures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate 2 Method-5 / Session 12 300-DPI figures.")
    parser.add_argument("--config", type=str, default="configs/session12_m5.yaml")
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    paths = generate_all_session12_m5_figures(
        cfg=cfg,
        config_path=args.config,
        out_dir=Path(args.out_dir) if args.out_dir else None,
    )
    for p in paths:
        print(f"Generated: {p} ({p.stat().st_size / 1024.0:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
