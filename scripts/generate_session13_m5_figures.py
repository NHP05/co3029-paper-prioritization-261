"""Generate 2 publication-grade 300-DPI figures for Method-5 / Session 13 in reports/figures/."""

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

from scripts.generate_session12_m5_figures import (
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
from src.optimization.caruana_ensemble import load_session13_m5_settings
from src.utils.config import ProjectConfig, load_config


def generate_fig1(cfg: ProjectConfig, s13: dict[str, Any], out_dir: Path) -> Path:
    """Fig 1: S13 Zero-Shot vs Fine-Tuned Vocab-Logit LLMs, Sub-Venue AUCs & Spearman Diversity."""
    s13_dir = Path(s13["artifacts_s13_dir"])
    wp2 = _load_json(s13_dir / "wp2_llm_comparison.json")
    s13_es = _load_json(s13_dir / "ensemble_summary.json")
    raw = dict(s13.get("raw", {}) or {})
    s12_5_es = _load_json(_resolve_path(cfg, raw, "artifacts_s12_5_dir", "artifacts/session12_5_m5") / "ensemble_summary.json")

    s13_rows = [r for r in (wp2.get("s13_models", []) or []) if r.get("status") == "COMPLETED" or r.get("zero_shot_auc")]
    s13_map = {str(r["name"]): r for r in wp2.get("s13_models", []) or []}
    m4_map = {str(r["name"]): r for r in wp2.get("m4_anchors", []) or []}
    s12_abort = float((wp2.get("s12_qwen3_reranker_4b_abort", {}) or {}).get("fold0_auc", 0.71450) or 0.71450)

    bar_specs: list[tuple[str, str, float | None, float, float, str]] = [
        ("S12 Qwen3-Rerank-4B (Random Head BUG)", "ABORT", None, s12_abort, 0.0, _RED),
    ]
    label_map = {
        "llm_qwen3_4b_instruct_vocab_v2": "M5-S13 Qwen3-4B-Instruct (Vocab-5Cls)",
        "llm_qwen3_reranker_4b_vocab_v2": "M5-S13 Qwen3-Rerank-4B (YN+5Cls)",
        "llm_qwen3_reranker_8b_qlora_v2": "M5-S13 Qwen3-Rerank-8B (NF4 YN+5Cls)",
        "llm_nemotron_rerank_1b_v2_2seed": "M5 Nemotron-1B-v2 (2-Seed LoRA)",
        "llm_nemotron_rerank_1b_v2": "M5 Nemotron-1B-v2 (S12 1-Seed)",
    }
    for row in s13_rows:
        nm = str(row["name"])
        if nm == "llm_nemotron_rerank_1b_v2" and "llm_nemotron_rerank_1b_v2_2seed" in s13_map and s13_map["llm_nemotron_rerank_1b_v2_2seed"].get("status") == "COMPLETED":
            continue
        if row.get("status") != "COMPLETED":
            continue
        bar_specs.append(
            (
                label_map.get(nm, nm),
                "S13",
                None if row.get("zero_shot_auc") is None else float(row["zero_shot_auc"]),
                float(row.get("l1_auc", 0.0)),
                float(row.get("l2_auc", 0.0)),
                _GREEN if "vocab" in nm or "qlora" in nm else _TEAL,
            )
        )
    for anc_nm, anc_lbl in [
        ("ft_ce_pair_persona_bgem3_v6_3seed", "M4 S11 BGE-M3 (3-Seed Cross-Enc)"),
        ("ft_bge_large_v5_compact_swa", "M4 S10 BGE-Large (Compact SWA)"),
        ("lgbm_v6_residual_bc_clean", "M4 S11 LGBM v6 (Residual-BC Clean)"),
    ]:
        if anc_nm in m4_map:
            r_a = m4_map[anc_nm]
            bar_specs.append((anc_lbl, "M4", None, float(r_a["l1_auc"]), float(r_a["l2_auc"]), _BLUE))

    fig = plt.figure(figsize=(22.5, 9.5))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.18, 1.08], height_ratios=[1.02, 1.0], wspace=0.24, hspace=0.38)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    ya = np.arange(len(bar_specs))
    h = 0.27
    for idx, (_lbl, kind, zs_a, l1_a, l2_a, col) in enumerate(bar_specs):
        ax_a.barh(ya[idx] + h, l1_a, height=h, color=col, edgecolor=_NAVY, linewidth=0.6, label="L1 Binary AUC" if idx == 1 else None)
        if l2_a > 0:
            ax_a.barh(ya[idx], l2_a, height=h, color=col, alpha=0.55, edgecolor=_NAVY, linewidth=0.5, label="L2 Author-Group AUC" if idx == 1 else None)
        if zs_a is not None:
            ax_a.barh(ya[idx] - h, zs_a, height=h, color=_GOLD, edgecolor=_NAVY, linewidth=0.5, label="Pre-Train Zero-Shot AUC" if "Instruct" in _lbl else None)
        txt = f"L1={l1_a:.4f}" + (f" | L2={l2_a:.4f}" if l2_a > 0 else "") + (f" | ZS={zs_a:.4f}" if zs_a is not None else (" [ABORTED Fold0]" if kind == "ABORT" else ""))
        ax_a.text(max(l1_a, l2_a, zs_a or 0.0) + 0.0025, ya[idx], txt, va="center", ha="left", fontsize=7.0, fontweight="bold", color=col)

    ax_a.axvline(0.785, color=_ORANGE, linestyle="--", linewidth=1.35, label="General Floor / Fold0 Guard = 0.785")
    ax_a.axvline(0.805, color=_GREEN, linestyle=":", linewidth=1.6, label="S13 LLM Floor = 0.805")
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([b[0] for b in bar_specs], fontsize=8.0, fontweight="bold")
    ax_a.set_xlim(0.58, 0.945)
    ax_a.set_xlabel("Binary ROC-AUC (Worth y > 1)", fontsize=9.6, fontweight="bold")
    ax_a.set_title("A. Zero-Shot vs Fine-Tuned Vocab-Logit LLMs vs S12 Bug & Method-4 Anchors", fontsize=10.6, fontweight="bold", color=_NAVY, pad=10)
    ax_a.legend(fontsize=7.2, frameon=True, loc="lower right")

    # Panel B: Sub-Venue AUCs
    subvenues = [("lics_main", "LICS Main"), ("cav_main", "CAV Main"), ("kr_main", "KR Main"), ("lpnmr_main", "LPNMR Main")]
    s13_p = s13_es["nested_primary"]
    s125_p = s12_5_es["nested_primary"]
    series_b: list[tuple[str, list[float], str]] = []
    for nm, lbl, col in [
        ("llm_qwen3_4b_instruct_vocab_v2", "Qwen3-4B-Instruct Vocab", _TEAL),
        ("llm_qwen3_reranker_4b_vocab_v2", "Qwen3-Rerank-4B Vocab", _ORANGE),
        ("llm_qwen3_reranker_8b_qlora_v2", "Qwen3-Rerank-8B QLoRA", _GOLD),
    ]:
        if nm in s13_map and s13_map[nm].get("status") == "COMPLETED":
            sv = s13_map[nm].get("subvenue_aucs", {})
            series_b.append((lbl, [float(sv.get(k, 0.0)) for k, _ in subvenues], col))
    series_b.append(("M5-S12.5 Primary", [float(s125_p.get(f"subvenue_{k}", 0.0)) for k, _ in subvenues], _GRAY))
    series_b.append(("M5-S13 Primary", [float(s13_p.get(f"subvenue_{k}", 0.0)) for k, _ in subvenues], _GREEN))

    xb = np.arange(len(subvenues))
    wb = 0.80 / max(1, len(series_b))
    for s_idx, (s_lbl, vals, col) in enumerate(series_b):
        offset = (s_idx - (len(series_b) - 1) / 2.0) * wb
        bars = ax_b.bar(xb + offset, vals, width=wb, color=col, edgecolor=_NAVY, linewidth=0.5, label=s_lbl)
        for bar in bars:
            hv = bar.get_height()
            ax_b.text(bar.get_x() + bar.get_width() / 2.0, hv + 0.003, f"{hv:.3f}", ha="center", va="bottom", fontsize=6.2, rotation=90, fontweight="bold", color=col)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl in subvenues], fontsize=8.4, fontweight="bold")
    ax_b.set_ylim(0.70, 0.995)
    ax_b.set_ylabel("Binary ROC-AUC", fontsize=9.4, fontweight="bold")
    ax_b.set_title("B. Sub-Venue AUC Comparison: S13 Vocab-Logit LLMs & M5-S12.5 -> M5-S13", fontsize=10.3, fontweight="bold", color=_NAVY, pad=8)
    ax_b.legend(fontsize=6.9, frameon=True, loc="upper left", ncol=2)

    # Panel C: Spearman Diversity Heatmap
    sp_dict = wp2.get("spearman_vs_m4", {}) or {}
    m5_rows_hm = [
        (nm, label_map.get(nm, nm).replace("M5-S13 ", "").replace("M5 ", ""))
        for nm in ["llm_qwen3_4b_instruct_vocab_v2", "llm_qwen3_reranker_4b_vocab_v2", "llm_qwen3_reranker_8b_qlora_v2", "llm_nemotron_rerank_1b_v2_2seed", "llm_nemotron_rerank_1b_v2"]
        if nm in sp_dict
    ]
    m4_cols_hm = [
        ("ft_ce_pair_persona_bgem3_v6_3seed", "M4 BGE-M3\n3-Seed CE"),
        ("ft_bge_large_v5_compact_swa", "M4 BGE-L\nCompact SWA"),
        ("lgbm_v6_residual_bc_clean", "M4 LGBM v6\nClean"),
        ("lgbm_v5_ordinal_deepv3", "M4 LGBM v5\nDeep-v3"),
        ("llm_nemotron_rerank_1b_v2", "M5 S12\nNemotron-1B"),
    ]
    mat = np.zeros((max(1, len(m5_rows_hm)), len(m4_cols_hm)), dtype=np.float64)
    for i, (rk, _) in enumerate(m5_rows_hm):
        for j, (ck, _) in enumerate(m4_cols_hm):
            mat[i, j] = float((sp_dict.get(rk, {}).get(ck, {}) or {}).get("spearman_p_worth", 0.0))

    im = ax_c.imshow(mat, cmap="YlGnBu", vmin=0.68, vmax=0.92, aspect="auto")
    ax_c.grid(False)
    ax_c.set_xticks(np.arange(len(m4_cols_hm)))
    ax_c.set_xticklabels([lbl for _, lbl in m4_cols_hm], fontsize=7.6, fontweight="bold")
    ax_c.set_yticks(np.arange(len(m5_rows_hm)))
    ax_c.set_yticklabels([lbl for _, lbl in m5_rows_hm] or ["none"], fontsize=7.8, fontweight="bold")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax_c.text(j, i, f"{v:.4f}", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#FFFFFF" if v >= 0.82 else _NAVY)
    fig.colorbar(im, ax=ax_c, fraction=0.03, pad=0.02, label="Spearman rho (p_worth)")
    ax_c.set_title("C. Rank Diversity: S13 Vocab-Logit LLMs vs. Method-4 & Nemotron-1B", fontsize=10.3, fontweight="bold", color=_NAVY, pad=8)

    fig.suptitle(
        "Method-5 / Session 13: CausalLM Vocab-Logit Ranker Fix (lm_head + Left-Pad + Few-Shot Analogy v5)",
        fontsize=13.4,
        fontweight="bold",
        color=_NAVY,
        y=0.97,
    )
    fig.subplots_adjust(left=0.18, right=0.95, top=0.90, bottom=0.07)
    out_path = out_dir / "fig1_session13_m5_vocab_logit_llms.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig2(cfg: ProjectConfig, s13: dict[str, Any], out_dir: Path) -> Path:
    """Fig 2: 13-Session Trajectory, 4-Pool x 4-Strategy Pareto Frontier & CAV DNN Monitor."""
    raw = dict(s13.get("raw", {}) or {})
    s13_dir = Path(s13["artifacts_s13_dir"])
    s13_es = _load_json(s13_dir / "ensemble_summary.json")

    def _dir(key: str, default_rel: str) -> Path:
        return _resolve_path(cfg, raw, key, default_rel)

    s1_sum = _load_json(_dir("artifacts_dir", "artifacts/session1") / "session1_summary.json")
    s4_es = _load_json(_dir("artifacts_s4_dir", "artifacts/session4") / "ensemble_summary.json")
    s8_es = _load_json(_dir("artifacts_s8_dir", "artifacts/session8") / "ensemble_summary.json")
    s9_es = _load_json(_dir("artifacts_s9_dir", "artifacts/session9") / "ensemble_summary.json")
    s10_es = _load_json(_dir("artifacts_s10_dir", "artifacts/session10") / "ensemble_summary.json")
    s11_es = _load_json(_dir("artifacts_s11_dir", "artifacts/session11") / "ensemble_summary.json")
    s12_5_es = _load_json(_dir("artifacts_s12_5_dir", "artifacts/session12_5_m5") / "ensemble_summary.json")

    milestones = [
        ("S1\nBase", float(s1_sum["layer1_best"]["mean_298"]), float(s1_sum["layer1_best"]["oof_logloss_cal"]), float(s1_sum["layer2_results"][0]["mean_298"])),
        ("S4\n(0.6470)", float(s4_es["nested_primary"]["mean_298"]), float(s4_es["nested_primary"]["logloss_cal"]), float(s4_es["layer2_ensemble"]["mean_298"])),
        ("S8H\n(0.6511)", float(s8_es["nested_hedge"]["mean_298"]), float(s8_es["nested_hedge"]["logloss_cal"]), float(s8_es["layer2_hedge"]["mean_298"])),
        ("S9P\n(0.6549)", float(s9_es["nested_primary"]["mean_298"]), float(s9_es["nested_primary"]["logloss_cal"]), float(s9_es["layer2_ensemble"]["mean_298"])),
        ("S10H\n(0.6653)", float(s10_es["nested_hedge"]["mean_298"]), float(s10_es["nested_hedge"]["logloss_cal"]), float(s10_es["layer2_hedge"]["mean_298"])),
        ("S11P\nM4 End", float(s11_es["nested_primary"]["mean_298"]), float(s11_es["nested_primary"]["logloss_cal"]), float(s11_es["layer2_ensemble"]["mean_298"])),
        ("M5-S12.5\nPrimary", float(s12_5_es["nested_primary"]["mean_298"]), float(s12_5_es["nested_primary"]["logloss_cal"]), float(s12_5_es["layer2_ensemble"]["mean_298"])),
        ("M5-S12.5\nHedge", float(s12_5_es["nested_hedge"]["mean_298"]), float(s12_5_es["nested_hedge"]["logloss_cal"]), float(s12_5_es["layer2_hedge"]["mean_298"])),
        ("M5-S13\nPrimary", float(s13_es["nested_primary"]["mean_298"]), float(s13_es["nested_primary"]["logloss_cal"]), float(s13_es["layer2_ensemble"]["mean_298"])),
        ("M5-S13\nHedge", float(s13_es["nested_hedge"]["mean_298"]), float(s13_es["nested_hedge"]["logloss_cal"]), float(s13_es["layer2_hedge"]["mean_298"])),
    ]

    fig = plt.figure(figsize=(22.5, 6.4))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.12, 1.05, 1.0], wspace=0.38)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    xm = np.arange(len(milestones))
    l1_v = [m[1] for m in milestones]
    ll_v = [m[2] for m in milestones]
    l2_v = [m[3] for m in milestones]

    ax1.plot(xm, l1_v, color=_NAVY, marker="o", linewidth=2.2, markersize=6.0, label="L1 Mean 298 (Left)")
    ax1.plot(xm, l2_v, color=_TEAL, marker="s", linewidth=2.0, markersize=5.5, label="L2 Author-Group 298 (Left)")
    ax1.set_xticks(xm)
    ax1.set_xticklabels([m[0] for m in milestones], fontsize=7.0, fontweight="bold")
    ax1.set_ylim(0.590, max(l1_v) + 0.008)
    ax1.set_ylabel("HarmonicDCG@298", fontsize=9.6, fontweight="bold")
    for xi, (v1, v2) in enumerate(zip(l1_v, l2_v)):
        if xi in (0, 4, 5, 6, 8, 9):
            ax1.text(xi, v1 + 0.0009, f"{v1:.4f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=_GREEN if xi >= 8 else _NAVY)
        if xi in (6, 8, 9):
            ax1.text(xi, v2 - 0.0012, f"{v2:.4f}", ha="center", va="top", fontsize=6.3, fontweight="bold", color=_TEAL)

    ax1_r = ax1.twinx()
    ax1_r.plot(xm, ll_v, color=_RED, marker="^", linestyle="--", linewidth=1.6, markersize=5.2, label="Cal LogLoss (Right)")
    ax1_r.set_ylim(min(ll_v) - 0.015, 1.245)
    ax1_r.grid(False)
    ax1_r.set_ylabel("Calibrated LogLoss", fontsize=9.2, fontweight="bold", color=_RED)
    for xi in (4, 6, 8, 9):
        ax1_r.text(xi, ll_v[xi] - 0.003, f"{ll_v[xi]:.4f}", ha="center", va="top", fontsize=6.4, fontweight="bold", color=_RED)
    ax1.axvspan(7.5, 9.5, color="#C6F6D5", alpha=0.35)
    ax1.set_title("A. 13-Session Trajectory: S10 -> M5-S12.5 -> M5-S13 Breakthrough", fontsize=10.2, fontweight="bold", color=_NAVY, pad=10)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=6.7, frameon=True, loc="upper left")

    # Panel B: 4-Pool x 4-Strategy Pareto Frontier
    grid = list(s13_es.get("pool_strategy_comparison", []) or [])
    pool_colors = {
        "m5_s13_llm_only": _GOLD,
        "m5_s13_llm_plus_pure_tab_v5": _ORANGE,
        "m5_s13_llm_plus_s10_clean": _TEAL,
        "m5_s13_llm_plus_s10_plus_v6res": _BLUE,
    }
    strat_markers = {
        "caruana_logit_geom_blend": "o",
        "l2_logit_stacker_probs_only": "s",
        "ordinal_logit_meta_stacker": "^",
        "hybrid_caruana_l2_logit_50_50": "D",
    }
    plotted_p: set[str] = set()
    for row in grid:
        pm = str(row["pool_mode"])
        st = str(row["strategy"])
        lbl = pm if pm not in plotted_p else None
        plotted_p.add(pm)
        ax2.scatter(
            float(row["l1_cal_logloss"]),
            float(row["l1_mean_298"]),
            s=65 if pm == "m5_s13_llm_plus_s10_clean" else 50,
            color=pool_colors.get(pm, _GRAY),
            marker=strat_markers.get(st, "o"),
            edgecolor=_NAVY,
            linewidth=0.7,
            alpha=0.92,
            label=lbl,
        )

    bg = dict(s13_es["benchmark_gate"])
    ax2.axvline(float(bg["max_cal_logloss"]), color=_GREEN, linestyle="--", linewidth=1.35, label=f"Gate CalLL <= {float(bg['max_cal_logloss']):.4f}")
    ax2.axhline(float(bg["min_l1_mean_298"]), color=_GREEN, linestyle=":", linewidth=1.45, label=f"Gate L1 >= {float(bg['min_l1_mean_298']):.4f}")
    ax2.scatter([float(s12_5_es["nested_primary"]["logloss_cal"])], [float(s12_5_es["nested_primary"]["mean_298"])], s=105, color=_GRAY, marker="X", edgecolor=_NAVY, linewidth=1.0, zorder=8, label="M5-S12.5 Primary")
    ax2.scatter([float(s13_es["nested_primary"]["logloss_cal"])], [float(s13_es["nested_primary"]["mean_298"])], s=175, color=_GOLD, marker="*", edgecolor=_RED, linewidth=1.1, zorder=9, label="M5-S13 Primary")
    ax2.scatter([float(s13_es["nested_hedge"]["logloss_cal"])], [float(s13_es["nested_hedge"]["mean_298"])], s=130, color=_RED, marker="*", edgecolor=_NAVY, linewidth=0.8, zorder=9, label="M5-S13 Hedge")
    ax2.set_xlabel("Calibrated LogLoss (Lower = Better)", fontsize=9.4, fontweight="bold")
    ax2.set_ylabel("L1 Mean HarmonicDCG@298", fontsize=9.4, fontweight="bold")
    ax2.set_title("B. WP3 16-Cell Clean Anti-DC Pareto Frontier (`alpha* >= 0.25`)", fontsize=10.2, fontweight="bold", color=_NAVY, pad=10)
    ax2.legend(fontsize=6.4, frameon=True, loc="lower left")

    # Panel C: CAV DNN 7 Verification Monitor
    cav_tbl = list((s13_es.get("cav_dnn_rank_comparison", {}) or {}).get("table", []) or [])
    stages_cav = [
        ("S8 P", "S8_Primary_archived_rank"),
        ("S10 P", "S10_Primary_archived_rank"),
        ("S11 P", "S11_Primary_archived_rank"),
        ("M5-S13 P", "M5_S13_Primary_rank"),
        ("M5-S13 H", "M5_S13_Hedge_rank"),
    ]
    xc = np.arange(len(stages_cav))
    palette = [_NAVY, _BLUE, _TEAL, _GREEN, _ORANGE, "#6B46C1", _RED]
    for idx_p, rec in enumerate(cav_tbl):
        pid = int(rec["id"])
        ranks = [int(rec[k]) for _, k in stages_cav]
        col = palette[idx_p % len(palette)]
        ax3.plot(xc, ranks, marker="o", linewidth=1.9, markersize=5.4, color=col, label=f"ID {pid} (S13P #{ranks[3]}, H #{ranks[4]})")
        ax3.text(xc[0] - 0.08, ranks[0], f"#{ranks[0]}", ha="right", va="center", fontsize=6.4, fontweight="bold", color=col)
        ax3.text(xc[3], ranks[3] - 1.2, f"#{ranks[3]}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=col)
        ax3.text(xc[4] + 0.08, ranks[4], f"#{ranks[4]}", ha="left", va="center", fontsize=6.4, fontweight="bold", color=col)

    max_rank_bound = int(s13["optimization_s13_m5"]["primary_policy"].get("cav_dnn_max_rank", 60))
    ax3.axhline(max_rank_bound, color=_RED, linestyle="--", linewidth=1.25, label=f"CAV DNN Max Rank <= #{max_rank_bound}")
    ax3.invert_yaxis()
    ax3.set_xticks(xc)
    ax3.set_xticklabels([lbl for lbl, _ in stages_cav], fontsize=7.6, fontweight="bold")
    ax3.set_xlim(-0.45, len(stages_cav) - 0.35)
    ax3.set_ylim(85, 4)
    ax3.set_ylabel("Submission Priority Rank (Top = #1)", fontsize=9.4, fontweight="bold")
    ax3.set_title("C. CAV DNN 7 Monitor Rank Trajectory (S8 -> M5-S13)", fontsize=10.2, fontweight="bold", color=_NAVY, pad=10)
    ax3.legend(fontsize=6.4, frameon=True, loc="lower left")

    fig.suptitle(
        "Method-5 / Session 13 Trajectory, 4-Pool Anti-DC Nested Meta-CV & CAV DNN Monitor",
        fontsize=13.4,
        fontweight="bold",
        color=_NAVY,
        y=0.975,
    )
    fig.subplots_adjust(left=0.05, right=0.98, top=0.87, bottom=0.14)
    out_path = out_dir / "fig2_session13_m5_pools_and_breakthrough.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_session13_m5_figures(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session13_m5.yaml",
    out_dir: Path | None = None,
) -> list[Path]:
    """Generate both Method-5 / Session 13 300-DPI PNG figures under reports/figures/."""
    eff_cfg = cfg or load_config(config_path)
    s13 = load_session13_m5_settings(eff_cfg, config_path=config_path)
    eff_out = out_dir or Path(
        dict(s13.get("raw", {}) or {}).get("figures_dir", eff_cfg.project_root / "reports" / "figures")
    )
    if not eff_out.is_absolute():
        eff_out = eff_cfg.project_root / eff_out
    eff_out.mkdir(parents=True, exist_ok=True)
    return [
        generate_fig1(eff_cfg, s13, eff_out),
        generate_fig2(eff_cfg, s13, eff_out),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate 2 Method-5 / Session 13 300-DPI figures.")
    parser.add_argument("--config", type=str, default="configs/session13_m5.yaml")
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    paths = generate_all_session13_m5_figures(
        cfg=cfg,
        config_path=args.config,
        out_dir=Path(args.out_dir) if args.out_dir else None,
    )
    for p in paths:
        print(f"Generated: {p} ({p.stat().st_size / 1024.0:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
