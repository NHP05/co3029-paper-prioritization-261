"""Generate 2 publication-grade 300-DPI figures for Session 9 in reports/figures/."""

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

from src.optimization.caruana_ensemble import load_session9_settings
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


def _load_rejected_s8_models(cfg: ProjectConfig, raw: dict[str, Any]) -> list[dict[str, Any]]:
    s7_models_dir = _resolve_path(cfg, raw, "models_s7_dir", "artifacts/session7/models")
    s8_models_dir = _resolve_path(cfg, raw, "models_s8_dir", "artifacts/session8/models")
    candidates = [
        ("graph_lp_v4_6layer", s8_models_dir / "graph_lp_v4_6layer.json"),
        ("ft_deberta_v3_large_v3_fixed", s7_models_dir / "ft_deberta_v3_large_v3_fixed.json"),
        ("ft_modernbert_large_long", s7_models_dir / "ft_modernbert_large_long.json"),
    ]
    rows: list[dict[str, Any]] = []
    for name, path in candidates:
        if path.exists():
            meta = _load_json(path)
            m1 = meta.get("metrics_l1", {}) or {}
            m2 = meta.get("metrics_l2", {}) or {}
            rows.append(
                {
                    "name": str(meta.get("name", name)),
                    "family": str(meta.get("family", "")),
                    "l1_binary_auc": float(m1.get("binary_auc", 0.0)),
                    "l1_mean_298": float(m1.get("mean_298", 0.0)),
                    "l2_mean_298": float(m2.get("mean_298", 0.0)),
                    "status": "S8_EXCLUDED",
                }
            )
    return rows


def generate_fig1(cfg: ProjectConfig, s9: dict[str, Any], out_dir: Path) -> Path:
    """Fig 1: Session 8 Regression Forensics, Encoder Quality-Floor Audit & CAV DNN Rank Recovery."""
    raw = dict(s9.get("raw", {}) or {})
    s9_dir = Path(s9["artifacts_s9_dir"])
    s8_dir = _resolve_path(cfg, raw, "artifacts_s8_dir", "artifacts/session8")
    s7_dir = _resolve_path(cfg, raw, "artifacts_s7_dir", "artifacts/session7")
    s6_dir = _resolve_path(cfg, raw, "artifacts_s6_dir", "artifacts/session6")

    s9_es = _load_json(s9_dir / "ensemble_summary.json")
    s8_es = _load_json(s8_dir / "ensemble_summary.json")
    s7_g7 = _load_json(s7_dir / "gate7_summary.json")
    s6_es = _load_json(s6_dir / "ensemble_summary.json")

    opt_s9 = dict(s9.get("optimization_s9", {}) or {})
    qf = dict(opt_s9.get("quality_floor", {}) or {})
    min_l1_auc = float(qf.get("min_l1_auc", 0.775))
    min_s9_auc = float(qf.get("min_s9_encoder_auc", 0.785))

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(21.2, 6.8), gridspec_kw={"width_ratios": [1.18, 1.05, 1.05]}
    )

    # Panel A: S8/S9 Encoder & Weak-Model Quality Floor Audit (AUC & L1 Mean 298)
    adm_map = {r["name"]: r for r in s9_es.get("admitted_models", [])}
    rej_map = {r["name"]: r for r in s9_es.get("rejected_models", [])}
    s8_rej_map = {r["name"]: r for r in _load_rejected_s8_models(cfg, raw)}

    audit_order = [
        ("graph_lp_v4_6layer", "S8 GraphLP v4\n(S8 Excluded)", s8_rej_map.get("graph_lp_v4_6layer"), "REJECTED"),
        ("ft_bge_reranker_large_v4", "S9 BGE-Reranker\n(S9 Rejected)", rej_map.get("ft_bge_reranker_large_v4"), "REJECTED"),
        ("ft_deberta_v3_large_v3_fixed", "S7 DeBERTa-v3\n(S8 Excluded)", s8_rej_map.get("ft_deberta_v3_large_v3_fixed"), "REJECTED"),
        ("ft_modernbert_large_long", "S7 ModernBERT\n(S8 Excluded)", s8_rej_map.get("ft_modernbert_large_long"), "REJECTED"),
        ("ft_e5_large_v3", "S7 E5-Large\n(Admitted)", adm_map.get("ft_e5_large_v3"), "ADMITTED"),
        ("ft_bge_m3_long1024_v4", "S9 BGE-M3-1024\n(S9 Admitted)", adm_map.get("ft_bge_m3_long1024_v4"), "S9_ADMITTED"),
        ("ft_rag_contrastive_bge_v3", "S7 RAG-BGE\n(Admitted)", adm_map.get("ft_rag_contrastive_bge_v3"), "ADMITTED"),
        ("ft_bge_large_full", "S5 BGE-Full\n(Admitted)", adm_map.get("ft_bge_large_full"), "ADMITTED"),
        ("ft_bge_large_v3", "S7 BGE-Large\n(Admitted)", adm_map.get("ft_bge_large_v3"), "ADMITTED"),
    ]
    audit_rows = [(lbl, rec, st) for _, lbl, rec, st in audit_order if rec is not None]
    ya = np.arange(len(audit_rows))
    aucs = [float(rec["l1_binary_auc"]) for _, rec, _ in audit_rows]
    m298s = [float(rec["l1_mean_298"]) for _, rec, _ in audit_rows]
    bar_cols = [
        _RED if st == "REJECTED" else (_GREEN if st == "S9_ADMITTED" else _BLUE)
        for _, _, st in audit_rows
    ]

    bars_a = ax1.barh(ya, aucs, height=0.62, color=bar_cols, alpha=0.90, edgecolor=_NAVY, linewidth=0.6)
    ax1.axvline(min_l1_auc, color=_ORANGE, linestyle="--", linewidth=1.5, label=f"General Min L1 AUC = {min_l1_auc:.3f}")
    ax1.axvline(min_s9_auc, color=_GREEN, linestyle=":", linewidth=1.7, label=f"S9 Encoder Min AUC = {min_s9_auc:.3f}")

    for bar, auc_v, m_v, (_, _, st) in zip(bars_a, aucs, m298s, audit_rows):
        tag = "REJ" if st == "REJECTED" else ("S9 OK" if st == "S9_ADMITTED" else "ADM")
        ax1.text(
            auc_v + 0.0025,
            bar.get_y() + bar.get_height() / 2.0,
            f"{auc_v:.5f} (298={m_v:.4f}) [{tag}]",
            va="center",
            ha="left",
            fontsize=7.0,
            fontweight="bold" if st != "ADMITTED" else "normal",
            color=_RED if st == "REJECTED" else _NAVY,
        )

    ax1.set_yticks(ya)
    ax1.set_yticklabels([lbl for lbl, _, _ in audit_rows], fontsize=8.0, fontweight="bold")
    ax1.set_xlim(0.67, 0.875)
    ax1.set_xlabel("L1 OOF Binary AUC (Worth y > 1)", fontsize=10.0, fontweight="bold")
    ax1.set_title(
        "A. Encoder & Weak-Model Quality Floor Audit (21 Admitted / 1 S9 Rejected)",
        fontsize=10.8,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    ax1.legend(fontsize=7.6, frameon=True, loc="lower right")

    # Panel B: Root-Cause Decomposition — S8 Regression vs S9 Recovery (L1 Mean 298, L2 Mean 298 & Cal LogLoss)
    s7_qb = s7_g7["quick_blends"]["pools"]["S7_quick_blend_5enc_plus_s4"]["selected"]
    bench = dict(s9_es.get("benchmark_gate", {}) or {})
    gate_l1 = float(bench.get("min_l1_mean_298", 0.6260))
    gate_ll = float(bench.get("max_cal_logloss", 1.1407))
    gate_l2 = float(bench.get("min_l2_mean_298", 0.6224))

    prog_items = [
        ("S6 Hedge\n(LB 0.65023)", s6_es["nested_hedge"]["mean_298"], s6_es["layer2_ensemble"]["mean_298"], s6_es["nested_primary"]["logloss_cal"]),
        ("S7 Quick\nBlend", s7_qb["nested_primary"]["mean_298"], s7_qb["layer2_primary"]["mean_298"], s7_qb["nested_primary"]["logloss_cal"]),
        ("S8 Primary\n(LB 0.64504)", s8_es["nested_primary"]["mean_298"], s8_es["layer2_ensemble"]["mean_298"], s8_es["nested_primary"]["logloss_cal"]),
        ("S8 Hedge\n(LB 0.65108)", s8_es["nested_hedge"]["mean_298"], s8_es["layer2_hedge"]["mean_298"], s8_es["nested_hedge"]["logloss_cal"]),
        ("S9 Primary\n(Caruana Hyb)", s9_es["nested_primary"]["mean_298"], s9_es["layer2_ensemble"]["mean_298"], s9_es["nested_primary"]["logloss_cal"]),
        ("S9 Hedge\n(Logit Stack)", s9_es["nested_hedge"]["mean_298"], s9_es["layer2_hedge"]["mean_298"], s9_es["nested_hedge"]["logloss_cal"]),
    ]
    xb = np.arange(len(prog_items))
    wb = 0.28
    l1_b = [float(r[1]) for r in prog_items]
    l2_b = [float(r[2]) for r in prog_items]
    ll_b = [float(r[3]) for r in prog_items]

    b_l1 = ax2.bar(xb - wb / 2, l1_b, width=wb, color=_BLUE, alpha=0.90, label="L1 Mean 298")
    b_l2 = ax2.bar(xb + wb / 2, l2_b, width=wb, color=_TEAL, alpha=0.88, label="L2 Author-Group 298")
    ax2.axhline(gate_l1, color=_BLUE, linestyle="--", linewidth=1.2, label=f"Gate L1 >= {gate_l1:.4f}")
    ax2.axhline(gate_l2, color=_TEAL, linestyle=":", linewidth=1.3, label=f"Gate L2 >= {gate_l2:.4f}")

    for bar in b_l1:
        hv = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0, hv + 0.0005, f"{hv:.5f}", ha="center", va="bottom", fontsize=5.9, rotation=90, color=_NAVY, fontweight="bold")
    for bar in b_l2:
        hv = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0, hv + 0.0005, f"{hv:.5f}", ha="center", va="bottom", fontsize=5.9, rotation=90, color=_TEAL)

    ax2_r = ax2.twinx()
    ax2_r.plot(xb, ll_b, color=_RED, marker="D", linewidth=2.0, markersize=5.5, label="Calibrated LogLoss (NLL)")
    ax2_r.axhline(gate_ll, color=_RED, linestyle="-.", linewidth=1.1, alpha=0.75, label=f"Gate CalLL <= {gate_ll:.4f}")
    for xi, lv in zip(xb, ll_b):
        off = 0.0022 if xi in (0, 2, 3) else (-0.0026 if xi in (1, 4) else 0.0024)
        if xi in (1, 4):
            va = "top"
        else:
            va = "bottom"
        ax2_r.text(
            xi + (0.18 if xi in (3, 5) else 0.0),
            lv + off,
            f"{lv:.4f}",
            ha="center",
            va=va,
            fontsize=6.8,
            fontweight="bold",
            color=_RED,
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.85},
        )

    ax2.set_xticks(xb)
    ax2.set_xticklabels([r[0] for r in prog_items], fontsize=7.6, fontweight="bold")
    ax2.set_ylabel("HarmonicDCG@298", fontsize=10.0, fontweight="bold")
    ax2.set_ylim(0.616, 0.6365)
    ax2_r.set_ylabel("Calibrated OOF LogLoss (Lower = Better)", fontsize=9.5, fontweight="bold", color=_RED)
    ax2_r.set_ylim(1.126, 1.168)
    ax2_r.grid(False)
    ax2.set_title(
        "B. S8 Regression Forensics vs. S9 Recovery (CalLL 1.1559 -> 1.1378)",
        fontsize=10.8,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=6.7, frameon=True, loc="upper left", ncol=2)

    # Panel C: CAV DNN Verification Paper Rank Recovery
    cav_table = list((s9_es.get("cav_dnn_rank_comparison", {}) or {}).get("table", []))
    # Sort by S9_Primary_rank ascending for clean visual progression
    cav_table = sorted(cav_table, key=lambda r: int(r["S9_Primary_rank"]))
    paper_labels = [f"ID {r['id']}" for r in cav_table]
    xc = np.arange(len(cav_table))

    s6_ranks = [int(r["S6_Hedge_rank"]) for r in cav_table]
    s8p_ranks = [int(r["S8_Primary_archived_rank"]) for r in cav_table]
    s8h_ranks = [int(r["S8_Hedge_archived_rank"]) for r in cav_table]
    s9p_ranks = [int(r["S9_Primary_rank"]) for r in cav_table]
    s9h_ranks = [int(r["S9_Hedge_rank"]) for r in cav_table]

    ax3.plot(xc, s8p_ranks, marker="X", color=_RED, linewidth=2.0, linestyle="--", markersize=7.5, label="S8 Primary (0.64504, Regressed #24-#80)")
    ax3.plot(xc, s6_ranks, marker="s", color=_GRAY, linewidth=1.6, linestyle=":", markersize=5.8, label="S6 Hedge (0.65023)")
    ax3.plot(xc, s8h_ranks, marker="^", color=_ORANGE, linewidth=1.6, linestyle="-.", markersize=6.0, label="S8 Hedge (0.65108)")
    ax3.plot(xc, s9p_ranks, marker="o", color=_GREEN, linewidth=2.3, linestyle="-", markersize=7.2, label="S9 Primary (Recovered #10-#62)")
    ax3.plot(xc, s9h_ranks, marker="D", color=_BLUE, linewidth=1.7, linestyle="-", markersize=5.2, label="S9 Hedge (#11-#62)")

    for xi, r8, r9 in zip(xc, s8p_ranks, s9p_ranks):
        ax3.annotate(
            "",
            xy=(xi, r9),
            xytext=(xi, r8),
            arrowprops={"arrowstyle": "->", "color": _GREEN, "lw": 1.2, "alpha": 0.65},
        )
        ax3.text(xi, r8 + 2.2, f"#{r8}", ha="center", va="top", fontsize=7.0, fontweight="bold", color=_RED)
        ax3.text(xi, r9 - 2.0, f"#{r9}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=_GREEN)

    ax3.invert_yaxis()
    ax3.set_ylim(88, 2)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(paper_labels, fontsize=8.4, fontweight="bold")
    ax3.set_ylabel("Test Rank (1 = Highest Priority)", fontsize=10.0, fontweight="bold")
    ax3.set_title(
        "C. CAV DNN Verification Paper Rank Recovery (7 Monitor IDs)",
        fontsize=10.8,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    ax3.legend(fontsize=7.1, frameon=True, loc="lower left")

    fig.suptitle(
        "Session 9 Regression Forensics, Quality-Floor Encoder Audit & CAV DNN Verification Recovery",
        fontsize=13.5,
        fontweight="bold",
        color=_NAVY,
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    out_path = out_dir / "fig1_session9_regression_forensics_and_encoders.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig2(cfg: ProjectConfig, s9: dict[str, Any], out_dir: Path) -> Path:
    """Fig 2: Multi-Pool x Strategy Caruana Grid, Multi-Session Progression & Test-Only Prior Alignment."""
    raw = dict(s9.get("raw", {}) or {})
    s9_dir = Path(s9["artifacts_s9_dir"])
    s8_dir = _resolve_path(cfg, raw, "artifacts_s8_dir", "artifacts/session8")
    s7_dir = _resolve_path(cfg, raw, "artifacts_s7_dir", "artifacts/session7")
    s6_dir = _resolve_path(cfg, raw, "artifacts_s6_dir", "artifacts/session6")

    s9_es = _load_json(s9_dir / "ensemble_summary.json")
    s8_es = _load_json(s8_dir / "ensemble_summary.json")
    s7_g7 = _load_json(s7_dir / "gate7_summary.json")
    s6_es = _load_json(s6_dir / "ensemble_summary.json")
    ps_df = pd.read_csv(s9_dir / "prior_shift_audit.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(21.2, 6.8), gridspec_kw={"width_ratios": [1.18, 1.08, 1.02]}
    )

    # Panel A: Multi-Pool x Strategy Nested 5-Fold Meta-CV Grid (12 combinations)
    pool_order = ["full_quality_filtered", "anti_dc_11", "anti_dc_9_tight"]
    pool_labels = ["Full QF\n(n=21)", "Anti-DC 11\n(n=11)", "Anti-DC 9\n(n=9)"]
    strat_order = [
        "caruana_prob_blend",
        "caruana_logit_geom_blend",
        "l2_logit_stacker_probs_only",
        "hybrid_caruana_logit_50_50",
    ]
    strat_labels = ["Caruana Prob", "Caruana Logit", "L2 Logit Stack", "Hybrid 50/50"]

    grid_rows = list(s9_es.get("pool_strategy_comparison", []))
    lookup = {(r["pool_mode"], r["strategy"]): r for r in grid_rows}

    mat_comp = np.zeros((len(strat_order), len(pool_order)), dtype=np.float64)
    for i, st in enumerate(strat_order):
        for j, pm in enumerate(pool_order):
            mat_comp[i, j] = float(lookup[(pm, st)]["composite_score"])

    im = ax1.imshow(mat_comp, cmap="YlGnBu", aspect="auto", vmin=mat_comp.min() - 0.001, vmax=mat_comp.max() + 0.0005)
    win_p = (s9_es.get("winning_pool_mode"), s9_es.get("winning_strategy"))
    win_h = (s9_es.get("hedge_pool_mode"), s9_es.get("hedge_strategy"))

    for i, st in enumerate(strat_order):
        for j, pm in enumerate(pool_order):
            rec = lookup[(pm, st)]
            l1m = float(rec["l1_mean_298"])
            l2m = float(rec["l2_mean_298"])
            cll = float(rec["l1_cal_logloss"])
            tag = ""
            if (pm, st) == win_p:
                tag = "\n[PRIMARY k=0.98]"
            elif (pm, st) == win_h:
                tag = "\n[HEDGE k=1.06]"
            txt = f"L1 {l1m:.5f}\nL2 {l2m:.5f}\nLL {cll:.4f}{tag}"
            is_hi = (pm, st) in (win_p, win_h)
            is_dark = mat_comp[i, j] > float(np.percentile(mat_comp, 65))
            ax1.text(
                j,
                i,
                txt,
                ha="center",
                va="center",
                fontsize=7.3 if is_hi else 7.1,
                fontweight="bold" if is_hi else "normal",
                color="#FFFFFF" if is_dark else _NAVY,
            )
            if (pm, st) == win_p:
                rect = plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor=_ORANGE, linewidth=2.6)
                ax1.add_patch(rect)
            elif (pm, st) == win_h:
                rect = plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor=_RED, linewidth=2.4, linestyle="--")
                ax1.add_patch(rect)

    ax1.set_xticks(np.arange(len(pool_order)))
    ax1.set_xticklabels(pool_labels, fontsize=8.8, fontweight="bold")
    ax1.set_yticks(np.arange(len(strat_order)))
    ax1.set_yticklabels(strat_labels, fontsize=8.6, fontweight="bold")
    ax1.grid(False)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.042, pad=0.03)
    cbar.set_label("Meta-CV Composite Score", fontsize=8.4, fontweight="bold")
    ax1.set_title(
        "A. Multi-Pool x Strategy Nested Meta-CV Grid (prob_derived, delta_oof=0)",
        fontsize=10.4,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )

    # Panel B: Multi-Session Progression (S6 Hedge -> S7 Quick Blend -> S8 Primary -> S8 Hedge -> S9 Primary -> S9 Hedge)
    s7_qb = s7_g7["quick_blends"]["pools"]["S7_quick_blend_5enc_plus_s4"]["selected"]
    bench = dict(s9_es.get("benchmark_gate", {}) or {})
    gate_l1 = float(bench.get("min_l1_mean_298", 0.6260))
    gate_l2 = float(bench.get("min_l2_mean_298", 0.6224))

    stages = [
        ("S6 Hedge\n(LB 0.65023)", s6_es["nested_hedge"]["mean_298"], s6_es["layer2_ensemble"]["mean_298"], s6_es["nested_hedge"]["p10_298"], s6_es["nested_primary"]["binary_auc"]),
        ("S7 Quick\nBlend", s7_qb["nested_primary"]["mean_298"], s7_qb["layer2_primary"]["mean_298"], s7_qb["nested_primary"]["p10_298"], s7_qb["nested_primary"]["binary_auc"]),
        ("S8 Primary\n(LB 0.64504)", s8_es["nested_primary"]["mean_298"], s8_es["layer2_ensemble"]["mean_298"], s8_es["nested_primary"]["p10_298"], s8_es["nested_primary"]["binary_auc"]),
        ("S8 Hedge\n(LB 0.65108)", s8_es["nested_hedge"]["mean_298"], s8_es["layer2_hedge"]["mean_298"], s8_es["nested_hedge"]["p10_298"], s8_es["nested_hedge"]["binary_auc"]),
        ("S9 Primary\n(Gate PASS)", s9_es["nested_primary"]["mean_298"], s9_es["layer2_ensemble"]["mean_298"], s9_es["nested_primary"]["p10_298"], s9_es["nested_primary"]["binary_auc"]),
        ("S9 Hedge\n(56.21% Kept)", s9_es["nested_hedge"]["mean_298"], s9_es["layer2_hedge"]["mean_298"], s9_es["nested_hedge"]["p10_298"], s9_es["nested_hedge"]["binary_auc"]),
    ]
    xs = np.arange(len(stages))
    ws = 0.25
    s_l1 = [float(r[1]) for r in stages]
    s_l2 = [float(r[2]) for r in stages]
    s_p10 = [float(r[3]) for r in stages]
    s_auc = [float(r[4]) for r in stages]

    b1 = ax2.bar(xs - ws, s_l1, width=ws, color=_BLUE, alpha=0.90, label="L1 Mean 298")
    b2 = ax2.bar(xs, s_l2, width=ws, color=_TEAL, alpha=0.88, label="L2 Author-Group 298")
    ax2.bar(xs + ws, s_p10, width=ws, color=_ORANGE, alpha=0.85, label="L1 P10 298")
    ax2.axhline(gate_l1, color=_BLUE, linestyle="--", linewidth=1.1, label=f"Gate 9 L1 >= {gate_l1:.4f}")
    ax2.axhline(gate_l2, color=_TEAL, linestyle=":", linewidth=1.2, label=f"Gate 9 L2 >= {gate_l2:.4f}")

    for bar in (b1[0], b1[1], b1[2], b1[3], b1[4], b1[5], b2[4], b2[5]):
        hv = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0, hv + 0.0007, f"{hv:.4f}", ha="center", va="bottom", fontsize=6.2, rotation=90, color=_NAVY, fontweight="bold")

    ax2_r = ax2.twinx()
    ax2_r.plot(xs, s_auc, color=_PURPLE, marker="D", linewidth=1.8, markersize=5.0, label="L1 Binary AUC")
    ax2_r.set_ylabel("L1 Binary AUC", fontsize=9.4, fontweight="bold", color=_PURPLE)
    ax2_r.set_ylim(0.818, 0.832)
    ax2_r.grid(False)

    ax2.set_xticks(xs)
    ax2.set_xticklabels([r[0] for r in stages], fontsize=7.6, fontweight="bold")
    ax2.set_ylabel("HarmonicDCG@298 Score", fontsize=10.0, fontweight="bold")
    ax2.set_ylim(0.586, 0.638)
    ax2.set_title(
        "B. Multi-Session Progression (S6 Hedge -> S7 -> S8 -> S9 Primary/Hedge)",
        fontsize=10.4,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=6.7, frameon=True, loc="lower right", ncol=2)

    # Panel C: Zero-Regime OOF vs Test-Only Prior Alignment (delta_oof=0.0 vs delta_test_align=-0.05341)
    pa = dict(s9_es.get("prior_alignment", {}) or {})
    venues = ["cav", "kr", "lics", "lpnmr", "ALL"]
    ps_idx = ps_df.set_index("venue")
    xv = np.arange(len(venues))
    wv = 0.25

    oof_true = [float(ps_idx.loc[v, "oof_true_worth_pct"]) for v in venues]
    exp_vy = [float(ps_idx.loc[v, "expected_test_worth_vy"]) for v in venues]
    test_aligned = [float(ps_idx.loc[v, "test_pred_worth_pct"]) for v in venues]

    c1 = ax3.bar(xv - wv, oof_true, width=wv, color=_GRAY, alpha=0.85, label="OOF True Worth % (delta_oof=0.0)")
    c2 = ax3.bar(xv, exp_vy, width=wv, color=_GREEN, alpha=0.90, label="Expected Test (v,y) Worth %")
    c3 = ax3.bar(xv + wv, test_aligned, width=wv, color=_BLUE, alpha=0.90, label="S9 Aligned Test Pred Worth %")

    for bars in (c1, c2, c3):
        for bar in bars:
            hv = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2.0, hv + 0.8, f"{hv:.1f}", ha="center", va="bottom", fontsize=6.3, rotation=90, color=_NAVY)

    ax3.text(
        0.03,
        0.97,
        (
            f"Test-Only Prior Alignment (60-iter bisection):\n"
            f"• delta_oof = {float(pa.get('delta_oof', 0.0)):.4f} (zero OOF leak)\n"
            f"• Primary delta_test_align = {float(pa.get('delta_test_align', 0.0)):.5f}\n"
            f"• Hedge delta_test_align = {float(pa.get('hedge_delta_test_align', 0.0)):.5f}\n"
            f"• Unshifted Test: {float(pa.get('unshifted_test_worth_pct', 0.0)):.2f}% -> "
            f"Aligned: {float(pa.get('aligned_test_worth_pct', 0.0)):.2f}%\n"
            f"• Expected (v,y): {float(pa.get('expected_test_worth_vy_pct', 0.0)):.2f}% "
            f"(residual = {float(pa.get('residual_pp', 0.0)):.2e} pp)"
        ),
        transform=ax3.transAxes,
        va="top",
        ha="left",
        fontsize=7.1,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F7FAFC", "edgecolor": "#CBD5E0"},
    )
    ax3.set_xticks(xv)
    ax3.set_xticklabels([v.upper() for v in venues], fontsize=8.8, fontweight="bold")
    ax3.set_ylabel("Worth Rate P(y > 1) (%)", fontsize=10.0, fontweight="bold")
    ax3.set_ylim(0, 114)
    ax3.set_title(
        "C. OOF vs. Test-Only Prior Alignment (delta_oof=0.0)",
        fontsize=10.4,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    ax3.legend(fontsize=7.0, frameon=True, loc="lower right")

    fig.suptitle(
        "Session 9 Anti-Double-Counting Caruana Pools, Multi-Session Progression & Test-Only Prior Alignment",
        fontsize=13.5,
        fontweight="bold",
        color=_NAVY,
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    out_path = out_dir / "fig2_session9_caruana_pools_and_progression.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_session9_figures(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session9.yaml",
    out_dir: Path | None = None,
) -> list[Path]:
    """Generate both Session 9 300-DPI PNG figures under reports/figures/."""
    eff_cfg = cfg or load_config(config_path)
    s9 = load_session9_settings(eff_cfg, config_path=config_path)
    eff_out = out_dir or Path(
        dict(s9.get("raw", {}) or {}).get("figures_dir", eff_cfg.project_root / "reports" / "figures")
    )
    if not eff_out.is_absolute():
        eff_out = eff_cfg.project_root / eff_out
    eff_out.mkdir(parents=True, exist_ok=True)

    return [
        generate_fig1(eff_cfg, s9, eff_out),
        generate_fig2(eff_cfg, s9, eff_out),
    ]


generate_session9_figures = generate_all_session9_figures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate 2 Session 9 300-DPI figures.")
    parser.add_argument("--config", type=str, default="configs/session9.yaml", help="YAML config path.")
    parser.add_argument("--out-dir", type=str, default=None, help="Output figures directory.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    paths = generate_all_session9_figures(
        cfg=cfg,
        config_path=args.config,
        out_dir=Path(args.out_dir) if args.out_dir else None,
    )
    for p in paths:
        print(f"Generated: {p} ({p.stat().st_size / 1024.0:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
