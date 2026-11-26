"""Generate 2 publication-grade 300-DPI figures for Session 10 in reports/figures/."""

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

from src.optimization.caruana_ensemble import load_session10_settings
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


def generate_fig1(cfg: ProjectConfig, s10: dict[str, Any], out_dir: Path) -> Path:
    """Fig 1: Pure-Tabular v5 vs S4 v2, S10 Encoders + GTE Fold-0 Audit, and Primary Caruana Weights."""
    raw = dict(s10.get("raw", {}) or {})
    s10_dir = Path(s10["artifacts_s10_dir"])
    s9_models_dir = _resolve_path(cfg, raw, "models_s9_dir", "artifacts/session9/models")

    s10_es = _load_json(s10_dir / "ensemble_summary.json")
    wp1_comp = _load_json(s10_dir / "wp1_tabular_v5_comparison.json")

    opt_s10 = dict(s10.get("optimization_s10", {}) or {})
    qf = dict(opt_s10.get("quality_floor", {}) or {})
    min_l1_auc = float(qf.get("min_l1_auc", 0.780))
    min_s10_auc = float(qf.get("min_s10_encoder_auc", 0.785))
    fold0_abort = float(
        dict(s10.get("finetuned_encoders_s10", {}).get("shared", {}) or {}).get("fold0_hard_abort_auc", 0.740)
    )

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(22.0, 7.0), gridspec_kw={"width_ratios": [1.15, 1.15, 0.98]}
    )

    # Panel A: Pure-Tabular v5 (0 Block A, 25 folds) vs S4 v2 Baselines (L1 & L2 Mean 298 + L1 CalLL)
    comps = list(wp1_comp.get("comparisons", []))
    short_names = [
        str(c["v5_model"])
        .replace("dense_v5_ord_compact_deepv3", "Dense\nOrd")
        .replace("catboost_v5_ordinal_deepv3", "CatBoost\nOrd")
        .replace("lgbm_v5_ordinal_deepv3", "LGBM\nOrd")
        .replace("lgbm_v5_hurdle_deepv3", "LGBM\nHurdle")
        .replace("xgb_v5_ordinal_deepv3", "XGB\nOrd")
        .strip()
        for c in comps
    ]
    xa = np.arange(len(comps))
    w = 0.19

    v2_l1 = [float(c["v2_l1_mean_298"]) for c in comps]
    v5_l1 = [float(c["v5_l1_mean_298"]) for c in comps]
    v2_l2 = [float(c["v2_l2_mean_298"]) for c in comps]
    v5_l2 = [float(c["v5_l2_mean_298"]) for c in comps]
    d_ll = [float(c["delta_l1_logloss_cal"]) for c in comps]
    d_auc = [float(c["delta_l1_binary_auc"]) for c in comps]

    b1 = ax1.bar(xa - 1.5 * w, v2_l1, width=w, color="#90CDF4", edgecolor=_NAVY, linewidth=0.5, label="S4 v2 L1 Mean 298")
    b2 = ax1.bar(xa - 0.5 * w, v5_l1, width=w, color=_BLUE, edgecolor=_NAVY, linewidth=0.5, label="S10 v5 L1 Mean 298")
    b3 = ax1.bar(xa + 0.5 * w, v2_l2, width=w, color="#81E6D9", edgecolor=_NAVY, linewidth=0.5, label="S4 v2 L2 Mean 298")
    b4 = ax1.bar(xa + 1.5 * w, v5_l2, width=w, color=_TEAL, edgecolor=_NAVY, linewidth=0.5, label="S10 v5 L2 Mean 298")

    for bars, col in ((b2, _NAVY), (b4, _TEAL)):
        for bar in bars:
            hv = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                hv + 0.0004,
                f"{hv:.4f}",
                ha="center",
                va="bottom",
                fontsize=6.0,
                rotation=90,
                fontweight="bold",
                color=col,
            )

    for xi, dll, dauc in zip(xa, d_ll, d_auc):
        top_y = max(v2_l1[xi], v5_l1[xi]) + 0.0052
        ax1.text(
            xi,
            top_y,
            f"ΔLL {dll:+.4f}\nΔAUC {dauc:+.4f}",
            ha="center",
            va="bottom",
            fontsize=6.2,
            color=_GREEN if dll < 0 and dauc > 0 else _NAVY,
            bbox={"boxstyle": "round,pad=0.16", "facecolor": "#F7FAFC", "edgecolor": "#CBD5E0"},
        )

    ax1.set_xticks(xa)
    ax1.set_xticklabels(short_names, fontsize=8.0, fontweight="bold")
    ax1.set_ylim(0.596, 0.632)
    ax1.set_ylabel("HarmonicDCG@298", fontsize=9.8, fontweight="bold")
    ax1.set_title(
        f"A. Pure-Tabular v5 ({wp1_comp['n_cols']} cols, {wp1_comp['n_block_a_cols']} Block A, 25 L1 / 5 L2 Folds) vs. S4 v2",
        fontsize=10.2,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    ax1.legend(fontsize=7.2, frameon=True, loc="lower left", ncol=2)

    # Panel B: S10 Non-LLM Encoders + Quality Floor & GTE Fold-0 Guard Audit
    adm_map = {r["name"]: r for r in s10_es.get("admitted_models", [])}
    rej_map = {r["name"]: r for r in s10_es.get("rejected_models", [])}
    s9_rer_path = s9_models_dir / "ft_bge_reranker_large_v4.json"
    s9_rer = _load_json(s9_rer_path) if s9_rer_path.exists() else None
    s9_rer_rec = (
        {
            "l1_binary_auc": float(s9_rer["metrics_l1"]["binary_auc"]),
            "l1_mean_298": float(s9_rer["metrics_l1"]["mean_298"]),
            "l1_logloss_cal": float(s9_rer["metrics_l1"]["logloss_cal"]),
        }
        if s9_rer is not None
        else None
    )

    enc_rows: list[tuple[str, dict[str, Any], str]] = [
        ("S10 GTE-Large-1024 v5\n(Fold-0 Guard <0.74)", rej_map["ft_gte_large_long1024_v5"], "FOLD0_ABORT"),
        ("S9 BGE-Reranker v4\n(Single-Doc Baseline)", s9_rer_rec, "S9_REF"),
        ("S7 E5-Large v3\n(S10 Rejected <0.78)", rej_map["ft_e5_large_v3"], "REJECTED"),
        ("S7 RAG-BGE v3\n(Admitted Anchor)", adm_map["ft_rag_contrastive_bge_v3"], "ADMITTED"),
        ("S5 BGE-Large Full\n(Admitted Anchor)", adm_map["ft_bge_large_full"], "ADMITTED"),
        ("S10 BGE-M3-1024 2-Seed\n(S10 Admitted)", adm_map["ft_bge_m3_long1024_v5_2seed"], "S10_ADMITTED"),
        ("S10 Cross-Enc Persona\n(Pairwise BGE-v2-M3)", adm_map["ft_cross_encoder_persona_bge_v5"], "S10_ADMITTED"),
        ("S7 BGE-Large v3\n(Admitted Anchor)", adm_map["ft_bge_large_v3"], "ADMITTED"),
        ("S10 BGE-Large Compact SWA\n(Best Enc L2=0.6169)", adm_map["ft_bge_large_v5_compact_swa"], "S10_ADMITTED"),
    ]
    enc_rows = [(lbl, rec, st) for lbl, rec, st in enc_rows if rec is not None]
    yb = np.arange(len(enc_rows))
    aucs = [float(rec["l1_binary_auc"]) for _, rec, _ in enc_rows]
    cols = [
        _RED if st in ("FOLD0_ABORT", "REJECTED") else (_GRAY if st == "S9_REF" else (_GREEN if st == "S10_ADMITTED" else _BLUE))
        for _, _, st in enc_rows
    ]

    bars_b = ax2.barh(yb, aucs, height=0.62, color=cols, alpha=0.90, edgecolor=_NAVY, linewidth=0.6)
    ax2.axvline(fold0_abort, color=_RED, linestyle="-.", linewidth=1.3, label=f"Fold-0 Hard Abort = {fold0_abort:.3f}")
    ax2.axvline(min_l1_auc, color=_ORANGE, linestyle="--", linewidth=1.5, label=f"General Min AUC = {min_l1_auc:.3f}")
    ax2.axvline(min_s10_auc, color=_GREEN, linestyle=":", linewidth=1.7, label=f"S10 Encoder Min = {min_s10_auc:.3f}")

    for bar, (_, rec, st) in zip(bars_b, enc_rows):
        auc_v = float(rec["l1_binary_auc"])
        m298_v = float(rec.get("l1_mean_298", 0.0))
        if st == "FOLD0_ABORT":
            txt = f"{auc_v:.4f} [FOLD-0 ABORTED]"
        elif st == "S9_REF":
            txt = f"{auc_v:.5f} (298={m298_v:.4f}) [S9 REF]"
        elif st == "REJECTED":
            txt = f"{auc_v:.5f} (298={m298_v:.4f}) [REJ]"
        elif st == "S10_ADMITTED":
            txt = f"{auc_v:.5f} (298={m298_v:.4f}) [S10 OK]"
        else:
            txt = f"{auc_v:.5f} (298={m298_v:.4f}) [ADM]"
        ax2.text(
            auc_v + 0.0022,
            bar.get_y() + bar.get_height() / 2.0,
            txt,
            va="center",
            ha="left",
            fontsize=6.9,
            fontweight="bold" if st in ("FOLD0_ABORT", "REJECTED", "S10_ADMITTED") else "normal",
            color=_RED if st in ("FOLD0_ABORT", "REJECTED") else _NAVY,
        )

    ax2.set_yticks(yb)
    ax2.set_yticklabels([lbl for lbl, _, _ in enc_rows], fontsize=7.6, fontweight="bold")
    ax2.set_xlim(0.70, 0.885)
    ax2.set_xlabel("L1 OOF Binary AUC (Worth y > 1)", fontsize=9.8, fontweight="bold")
    ax2.set_title(
        "B. S10 Non-LLM Encoders & Quality Floor (26 Admitted / 2 Rejected)",
        fontsize=10.2,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    ax2.legend(fontsize=7.2, frameon=True, loc="lower right")

    # Panel C: Primary Caruana Weights Breakdown (anti_dc_v5_plus_v2_anchors)
    w_logit = dict(s10_es.get("weights_caruana_logit", {}) or {})
    w_prob = dict(s10_es.get("weights_caruana_prob", {}) or {})
    nonzero_models = sorted(
        [m for m in w_logit if float(w_logit.get(m, 0.0)) > 0.0 or float(w_prob.get(m, 0.0)) > 0.0],
        key=lambda m: float(w_logit.get(m, 0.0)),
    )
    yc = np.arange(len(nonzero_models))
    hc = 0.36
    wl_vals = [100.0 * float(w_logit.get(m, 0.0)) for m in nonzero_models]
    wp_vals = [100.0 * float(w_prob.get(m, 0.0)) for m in nonzero_models]

    c_l = ax3.barh(yc + hc / 2.0, wl_vals, height=hc, color=_NAVY, alpha=0.92, label="Caruana Logit-Geom (Primary)")
    c_p = ax3.barh(yc - hc / 2.0, wp_vals, height=hc, color=_TEAL, alpha=0.82, label="Caruana Prob Blend")

    for bar, val in zip(c_l, wl_vals):
        ax3.text(val + 0.4, bar.get_y() + bar.get_height() / 2.0, f"{val:.2f}%", va="center", ha="left", fontsize=7.4, fontweight="bold", color=_NAVY)
    for bar, val in zip(c_p, wp_vals):
        ax3.text(val + 0.4, bar.get_y() + bar.get_height() / 2.0, f"{val:.2f}%", va="center", ha="left", fontsize=7.2, color=_TEAL)

    ax3.set_yticks(yc)
    ax3.set_yticklabels(nonzero_models, fontsize=8.0, fontweight="bold")
    ax3.set_xlim(0, 34.5)
    ax3.set_xlabel("Caruana Ensemble Weight (%)", fontsize=9.8, fontweight="bold")
    ax3.set_title(
        f"C. Primary Weights ({s10_es['winning_pool_mode']})",
        fontsize=10.2,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    ax3.legend(fontsize=7.4, frameon=True, loc="lower right")

    fig.suptitle(
        "Session 10 Pure-Tabular v5 (25-Fold Deep-v3), Non-LLM Encoders & Caruana Logit-Geom Allocation",
        fontsize=13.5,
        fontweight="bold",
        color=_NAVY,
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    out_path = out_dir / "fig1_session10_pure_tabular_v5_and_encoders.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig2(cfg: ProjectConfig, s10: dict[str, Any], out_dir: Path) -> Path:
    """Fig 2: 10-Session Ceiling Progression, 15-Cell Meta-CV Grid & Per-Venue Shrunk Alignment."""
    raw = dict(s10.get("raw", {}) or {})
    s10_dir = Path(s10["artifacts_s10_dir"])
    s9_dir = Path(s10["artifacts_s9_dir"])
    s8_dir = _resolve_path(cfg, raw, "artifacts_s8_dir", "artifacts/session8")
    s6_dir = _resolve_path(cfg, raw, "artifacts_s6_dir", "artifacts/session6")
    s4_dir = _resolve_path(cfg, raw, "artifacts_s4_dir", "artifacts/session4")
    s2_dir = _resolve_path(cfg, raw, "artifacts_s2_dir", "artifacts/session2")
    s1_dir = _resolve_path(cfg, raw, "artifacts_dir", "artifacts/session1")

    s10_es = _load_json(s10_dir / "ensemble_summary.json")
    s9_es = _load_json(s9_dir / "ensemble_summary.json")
    s8_es = _load_json(s8_dir / "ensemble_summary.json")
    s6_es = _load_json(s6_dir / "ensemble_summary.json")
    s4_es = _load_json(s4_dir / "ensemble_summary.json")
    s2_es = _load_json(s2_dir / "ensemble_summary.json")
    s1_sum = _load_json(s1_dir / "session1_summary.json")
    alpha_ab = _load_json(s10_dir / "per_venue_alpha_ablation.json")
    s9_ps = pd.read_csv(s9_dir / "prior_shift_audit.csv").set_index("venue")

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(22.0, 7.0), gridspec_kw={"width_ratios": [1.08, 1.18, 1.05]}
    )

    # Panel A: 10-Session Progression (S1 -> S10)
    s1_l1 = float(s1_sum["layer1_best"]["mean_298"])
    s1_ll = float(s1_sum["layer1_best"]["oof_logloss_cal"])
    s1_l2 = float(s1_sum["layer2_results"][0]["mean_298"])

    bench = dict(s10_es["benchmark_gate"])
    gate_l1 = float(bench["min_l1_mean_298"])
    gate_ll = float(bench["max_cal_logloss"])
    gate_l2 = float(bench["min_l2_mean_298"])

    stages = [
        ("S1\nDense", s1_l1, s1_l2, s1_ll),
        ("S2\n7-Fam", float(s2_es["nested_primary"]["mean_298"]), float(s2_es["layer2_ensemble"]["mean_298"]), float(s2_es["nested_primary"]["logloss_cal"])),
        ("S4\n8-Fam", float(s4_es["nested_primary"]["mean_298"]), float(s4_es["layer2_ensemble"]["mean_298"]), float(s4_es["nested_primary"]["logloss_cal"])),
        ("S6\nPrimary", float(s6_es["nested_primary"]["mean_298"]), float(s6_es["layer2_ensemble"]["mean_298"]), float(s6_es["nested_primary"]["logloss_cal"])),
        ("S8\nHedge", float(s8_es["nested_hedge"]["mean_298"]), float(s8_es["layer2_hedge"]["mean_298"]), float(s8_es["nested_hedge"]["logloss_cal"])),
        ("S9\nPrimary", float(s9_es["nested_primary"]["mean_298"]), float(s9_es["layer2_ensemble"]["mean_298"]), float(s9_es["nested_primary"]["logloss_cal"])),
        ("S10\nPrimary", float(s10_es["nested_primary"]["mean_298"]), float(s10_es["layer2_ensemble"]["mean_298"]), float(s10_es["nested_primary"]["logloss_cal"])),
        ("S10\nHedge", float(s10_es["nested_hedge"]["mean_298"]), float(s10_es["layer2_hedge"]["mean_298"]), float(s10_es["nested_hedge"]["logloss_cal"])),
    ]
    xs = np.arange(len(stages))
    ws = 0.34
    l1_vals = [r[1] for r in stages]
    l2_vals = [r[2] for r in stages]
    ll_vals = [r[3] for r in stages]

    b_l1 = ax1.bar(xs - ws / 2.0, l1_vals, width=ws, color=_BLUE, alpha=0.90, label="L1 Mean 298")
    b_l2 = ax1.bar(xs + ws / 2.0, l2_vals, width=ws, color=_TEAL, alpha=0.88, label="L2 Author-Group 298")
    ax1.axhline(gate_l1, color=_BLUE, linestyle="--", linewidth=1.1, label=f"Gate 10 L1 >= {gate_l1:.4f}")
    ax1.axhline(gate_l2, color=_TEAL, linestyle=":", linewidth=1.3, label=f"Gate 10 L2 >= {gate_l2:.4f}")

    for idx_b in (0, 3, 5, 6, 7):
        for bar, col in ((b_l1[idx_b], _NAVY), (b_l2[idx_b], _TEAL)):
            hv = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, hv + 0.0005, f"{hv:.4f}", ha="center", va="bottom", fontsize=5.9, rotation=90, fontweight="bold", color=col)

    ax1_r = ax1.twinx()
    ax1_r.plot(xs, ll_vals, color=_RED, marker="D", linewidth=2.0, markersize=5.2, label="Calibrated LogLoss")
    ax1_r.axhline(gate_ll, color=_RED, linestyle="-.", linewidth=1.1, alpha=0.75, label=f"Gate 10 CalLL <= {gate_ll:.4f}")
    for xi, lv in zip(xs, ll_vals):
        if xi in (0, 2, 5, 6, 7):
            ax1_r.text(
                xi,
                lv + (0.0035 if xi in (0, 2, 5) else -0.0045),
                f"{lv:.4f}",
                ha="center",
                va="bottom" if xi in (0, 2, 5) else "top",
                fontsize=6.5,
                fontweight="bold",
                color=_RED,
                bbox={"boxstyle": "round,pad=0.14", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.85},
            )

    ax1.set_xticks(xs)
    ax1.set_xticklabels([r[0] for r in stages], fontsize=7.6, fontweight="bold")
    ax1.set_ylabel("HarmonicDCG@298", fontsize=9.8, fontweight="bold")
    ax1.set_ylim(0.592, 0.639)
    ax1_r.set_ylabel("Calibrated OOF LogLoss (Lower = Better)", fontsize=9.4, fontweight="bold", color=_RED)
    ax1_r.set_ylim(1.115, 1.248)
    ax1_r.grid(False)
    ax1.set_title(
        "A. 10-Session Progression (S1 -> S10 Direction B Ceiling)",
        fontsize=10.2,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=6.5, frameon=True, loc="upper right", ncol=2)

    # Panel B: 15-Cell (Pool Mode x Strategy) Nested Meta-CV Heatmap
    pool_order = ["anti_dc_v5_core", "anti_dc_v5_plus_v2_anchors", "full_quality_v5"]
    pool_labels = ["Anti-DC v5\nCore (n=12)", "Anti-DC v5 +\nv2 Anchors (n=17)", "Full Quality\nv5 (n=26)"]
    strat_order = [
        "caruana_prob_blend",
        "caruana_logit_geom_blend",
        "l2_logit_stacker_probs_only",
        "ordinal_logit_meta_stacker",
        "hybrid_caruana_ordinal_logit_50_50",
    ]
    strat_labels = ["Caruana Prob", "Caruana Logit", "L2 Logit Stack", "Ordinal Logit", "Hybrid 50/50"]
    lookup = {(r["pool_mode"], r["strategy"]): r for r in s10_es["pool_strategy_comparison"]}

    mat = np.zeros((len(strat_order), len(pool_order)), dtype=np.float64)
    for i, st in enumerate(strat_order):
        for j, pm in enumerate(pool_order):
            mat[i, j] = float(lookup[(pm, st)]["composite_score"])

    im = ax2.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=mat.min() - 0.001, vmax=mat.max() + 0.0005)
    win_p = (s10_es["winning_pool_mode"], s10_es["winning_strategy"])
    win_h = (s10_es["hedge_pool_mode"], s10_es["hedge_strategy"])

    for i, st in enumerate(strat_order):
        for j, pm in enumerate(pool_order):
            rec = lookup[(pm, st)]
            tag = ""
            if (pm, st) == win_p:
                tag = f"\n[PRIMARY k={s10_es['q_weight_kappa']:.2f}]"
            elif (pm, st) == win_h:
                tag = f"\n[HEDGE k={s10_es['hedge_q_weight_kappa']:.2f}]"
            txt = f"L1 {rec['l1_mean_298']:.5f}\nL2 {rec['l2_mean_298']:.5f}\nLL {rec['l1_cal_logloss']:.4f}{tag}"
            is_hi = (pm, st) in (win_p, win_h)
            is_dark = (mat[i, j] - mat.min()) / max(mat.max() - mat.min(), 1e-9) > 0.45
            ax2.text(
                j,
                i,
                txt,
                ha="center",
                va="center",
                fontsize=6.9 if is_hi else 6.8,
                fontweight="bold" if is_hi else "normal",
                color="#FFFFFF" if is_dark else _NAVY,
            )
            if (pm, st) == win_p:
                ax2.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor=_ORANGE, linewidth=2.6))
            elif (pm, st) == win_h:
                ax2.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor=_RED, linewidth=2.4, linestyle="--"))

    ax2.set_xticks(np.arange(len(pool_order)))
    ax2.set_xticklabels(pool_labels, fontsize=8.0, fontweight="bold")
    ax2.set_yticks(np.arange(len(strat_order)))
    ax2.set_yticklabels(strat_labels, fontsize=8.0, fontweight="bold")
    ax2.grid(False)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.042, pad=0.03)
    cbar.set_label("Meta-CV Composite Score", fontsize=8.2, fontweight="bold")
    ax2.set_title(
        "B. 15-Cell (Pool x Strategy) Nested Meta-CV Grid (prob_derived)",
        fontsize=10.2,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )

    # Panel C: Per-Venue Shrunk Prior Alignment (alpha*=0.35, S9 vs S10 vs Expected)
    pa_p = dict(alpha_ab["primary"])
    venues = ["cav", "kr", "lics", "lpnmr"]
    xv = np.arange(len(venues))
    wv = 0.25

    exp_v = [float(pa_p["test_per_venue_comparison"][v]["expected_test_worth_vy_pct"]) for v in venues]
    s9_v = [float(s9_ps.loc[v, "test_pred_worth_pct"]) for v in venues]
    s10_v = [float(pa_p["test_per_venue_comparison"][v]["aligned_pred_worth_pct"]) for v in venues]

    g1 = ax3.bar(xv - wv, exp_v, width=wv, color=_GREEN, alpha=0.90, label="Expected Test (v,y) Worth %")
    g2 = ax3.bar(xv, s9_v, width=wv, color=_GRAY, alpha=0.82, label="S9 Global Shift (alpha=0.0)")
    g3 = ax3.bar(xv + wv, s10_v, width=wv, color=_BLUE, alpha=0.92, label=f"S10 Shrunk Prior (alpha*={pa_p['selected_alpha']:.2f})")

    for bars in (g1, g2, g3):
        for bar in bars:
            hv = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2.0, hv + 0.7, f"{hv:.1f}", ha="center", va="bottom", fontsize=6.4, rotation=90, color=_NAVY)

    ab_lines = [
        f"Per-Venue Shrunk Prior Alignment (delta_oof=0.0):",
        f"• Selected alpha* = {pa_p['selected_alpha']:.2f} (max drift={pa_p['test_max_venue_drift_pp']:.2f}pp)",
        "• Alpha ablation (Primary):",
    ]
    for row in pa_p["alpha_ablation"]:
        st_lbl = "OK" if row["stable_oof"] else "UNSTABLE"
        ab_lines.append(
            f"   a={row['alpha']:.2f}: max_drift={row['test_max_venue_drift_pp']:.2f}pp, "
            f"mean_abs={row['test_mean_abs_venue_drift_pp']:.2f}pp [{st_lbl}]"
        )
    ax3.text(
        0.03,
        0.97,
        "\n".join(ab_lines),
        transform=ax3.transAxes,
        va="top",
        ha="left",
        fontsize=6.8,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F7FAFC", "edgecolor": "#CBD5E0"},
    )
    ax3.set_xticks(xv)
    ax3.set_xticklabels([v.upper() for v in venues], fontsize=8.8, fontweight="bold")
    ax3.set_ylabel("Test Predicted vs. Expected Worth %", fontsize=9.8, fontweight="bold")
    ax3.set_ylim(0, 114)
    ax3.set_title(
        "C. Per-Venue Shrunk Prior Alignment (S9 vs S10 alpha*=0.35)",
        fontsize=10.2,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    ax3.legend(fontsize=7.0, frameon=True, loc="lower right")

    fig.suptitle(
        "Session 10 10-Session Direction B Ceiling, 15-Cell Meta-CV Grid & Per-Venue Shrunk Prior Alignment",
        fontsize=13.5,
        fontweight="bold",
        color=_NAVY,
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    out_path = out_dir / "fig2_session10_10session_ceiling_and_venue_alignment.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_session10_figures(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session10.yaml",
    out_dir: Path | None = None,
) -> list[Path]:
    """Generate both Session 10 300-DPI PNG figures under reports/figures/."""
    eff_cfg = cfg or load_config(config_path)
    s10 = load_session10_settings(eff_cfg, config_path=config_path)
    eff_out = out_dir or Path(
        dict(s10.get("raw", {}) or {}).get("figures_dir", eff_cfg.project_root / "reports" / "figures")
    )
    if not eff_out.is_absolute():
        eff_out = eff_cfg.project_root / eff_out
    eff_out.mkdir(parents=True, exist_ok=True)

    return [
        generate_fig1(eff_cfg, s10, eff_out),
        generate_fig2(eff_cfg, s10, eff_out),
    ]


generate_session10_figures = generate_all_session10_figures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate 2 Session 10 300-DPI figures.")
    parser.add_argument("--config", type=str, default="configs/session10.yaml", help="YAML config path.")
    parser.add_argument("--out-dir", type=str, default=None, help="Output figures directory.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    paths = generate_all_session10_figures(
        cfg=cfg,
        config_path=args.config,
        out_dir=Path(args.out_dir) if args.out_dir else None,
    )
    for p in paths:
        print(f"Generated: {p} ({p.stat().st_size / 1024.0:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
