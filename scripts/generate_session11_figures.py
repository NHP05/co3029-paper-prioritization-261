"""Generate 2 publication-grade 300-DPI figures for Session 11 in reports/figures/."""

from __future__ import annotations

import argparse
import json
import re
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

from src.optimization.caruana_ensemble import load_session11_settings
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


def _lb_from_archive_path(p: Path) -> str | None:
    m = re.search(r"_0(\d{5})\.csv$", p.name)
    if not m:
        return None
    return f"0.{m.group(1)}"


def generate_fig1(cfg: ProjectConfig, s11: dict[str, Any], out_dir: Path) -> Path:
    """Fig 1: S11 Cross-Encoder/Bi-Encoder Ablations & Clean Stage-2 Bridge v6 Sub-Venue AUCs."""
    raw = dict(s11.get("raw", {}) or {})
    s11_dir = Path(s11["artifacts_s11_dir"])
    models_s11_dir = _resolve_path(cfg, raw, "models_s11_dir", "artifacts/session11/models")

    s11_es = _load_json(s11_dir / "ensemble_summary.json")
    wp2_comp = _load_json(s11_dir / "wp2_stage2_v6_comparison.json")
    audit_v6 = _load_json(s11_dir / "stage2_full2494_v6_audit.json")

    opt_s11 = dict(s11.get("optimization_s11", {}) or {})
    qf = dict(opt_s11.get("quality_floor", {}) or {})
    min_l1_auc = float(qf.get("min_l1_auc", 0.785))
    min_s11_auc = float(qf.get("min_s11_encoder_auc", 0.790))
    fold0_abort = float(
        dict(s11.get("finetuned_encoders_s11", {}).get("shared", {}) or {}).get("fold0_hard_abort_auc", 0.750)
    )

    adm_map = {r["name"]: r for r in s11_es.get("admitted_models", [])}
    rej_map = {r["name"]: r for r in s11_es.get("rejected_models", [])}

    def _encoder_rec(name: str) -> dict[str, Any]:
        if name in adm_map:
            r = dict(adm_map[name])
            r["status_tag"] = "ADMITTED"
            return r
        if name in rej_map:
            r = dict(rej_map[name])
            r["status_tag"] = str(r.get("status", "REJECTED"))
            return r
        j_path = models_s11_dir / f"{name}.json"
        st_path = models_s11_dir / f"{name}_status.json"
        if j_path.exists():
            j = _load_json(j_path)
            m1 = j.get("metrics_l1", {}) or {}
            m2 = j.get("metrics_l2", {}) or {}
            return {
                "name": name,
                "l1_binary_auc": float(m1.get("binary_auc", 0.0)),
                "l2_binary_auc": float(m2.get("binary_auc", 0.0)),
                "l1_mean_298": float(m1.get("mean_298", 0.0)),
                "l2_mean_298": float(m2.get("mean_298", 0.0)),
                "status_tag": "SEED23_RESCUE",
            }
        if st_path.exists():
            st = _load_json(st_path)
            return {
                "name": name,
                "l1_binary_auc": float(st.get("fold0_auc", 0.0)),
                "l2_binary_auc": 0.0,
                "l1_mean_298": float(st.get("l1_mean_298", 0.0)),
                "l2_mean_298": float(st.get("l2_mean_298", 0.0)),
                "status_tag": str(st.get("status", "ABORTED_FOLD0_GUARD")),
            }
        raise KeyError(f"Missing encoder record for {name}")

    def _l2_auc_for(name: str, rec: dict[str, Any]) -> float:
        if "l2_binary_auc" in rec and float(rec["l2_binary_auc"]) > 0.0:
            return float(rec["l2_binary_auc"])
        for d in (models_s11_dir, _resolve_path(cfg, raw, "models_s10_dir", "artifacts/session10/models")):
            jp = d / f"{name}.json"
            if jp.exists():
                return float(_load_json(jp).get("metrics_l2", {}).get("binary_auc", 0.0))
        st_p = models_s11_dir / f"{name}_status.json"
        if st_p.exists():
            return float(_load_json(st_p).get("l2_auc", 0.0))
        return 0.0

    enc_specs = [
        ("ft_ce_vpersona_bge_reranker_large_v6", "S11 CE vPersona\n(bge-reranker-large)"),
        ("ft_ce_vpersona_mxbai_deberta_v6", "S11 CE vPersona\n(mxbai-rerank-large)"),
        ("ft_ce_rag_anchor_bgem3_v6", "S11 CE RAG-Anchor\n(bge-reranker-v2-m3)"),
        ("ft_ce_vpersona_bgem3_v6", "S11 CE vPersona\n(bge-reranker-v2-m3)"),
        ("ft_arctic_embed_l_v2_v6", "S11 Bi-Enc Arctic-L v2\n(rich_v3, 768)"),
        ("ft_cross_encoder_persona_bge_v5", "S10 CE Pair-Persona\n(1-Seed=42)"),
        ("ft_ce_pair_persona_bgem3_seed23_v6", "S11 CE Pair-Persona\n(Seeds 1042+2042)"),
        ("ft_ce_pair_persona_bgem3_v6_3seed", "S11 CE Pair-Persona\n(3-Seed Rescue)"),
    ]

    enc_rows: list[tuple[str, dict[str, Any], float]] = []
    for name, label in enc_specs:
        rec = _encoder_rec(name)
        l2_auc = _l2_auc_for(name, rec)
        enc_rows.append((label, rec, l2_auc))

    fig = plt.figure(figsize=(22.0, 9.4))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.12, 1.15], height_ratios=[1.05, 1.0], wspace=0.22, hspace=0.36)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b1 = fig.add_subplot(gs[0, 1])
    ax_b2 = fig.add_subplot(gs[1, 1])

    # Panel A: Encoders L1 & L2 AUC + Quality Floor lines
    ya = np.arange(len(enc_rows))
    h_bar = 0.36
    l1_aucs = [float(rec["l1_binary_auc"]) for _, rec, _ in enc_rows]
    l2_aucs = [float(l2a) for _, _, l2a in enc_rows]
    tags = [str(rec.get("status_tag", "ADMITTED")) for _, rec, _ in enc_rows]

    l1_cols = [
        _RED if ("ABORT" in t or "REJECT" in t) else (_TEAL if "SEED23" in t else (_BLUE if "v5" in enc_specs[idx][0] else _GREEN))
        for idx, t in enumerate(tags)
    ]
    l2_cols = [
        "#FEB2B2" if ("ABORT" in t or "REJECT" in t) else ("#81E6D9" if "SEED23" in t else ("#90CDF4" if "v5" in enc_specs[idx][0] else "#9AE6B4"))
        for idx, t in enumerate(tags)
    ]

    bars_l1 = ax_a.barh(ya + h_bar / 2.0, l1_aucs, height=h_bar, color=l1_cols, edgecolor=_NAVY, linewidth=0.6, label="L1 Binary AUC (Fold-0 AUC if aborted)")
    bars_l2 = ax_a.barh(ya - h_bar / 2.0, l2_aucs, height=h_bar, color=l2_cols, edgecolor=_NAVY, linewidth=0.6, label="L2 Author-Group Binary AUC")

    ax_a.axvline(fold0_abort, color=_RED, linestyle="-.", linewidth=1.35, label=f"Fold-0 Hard Abort = {fold0_abort:.3f}")
    ax_a.axvline(min_l1_auc, color=_ORANGE, linestyle="--", linewidth=1.45, label=f"General Min AUC = {min_l1_auc:.3f}")
    ax_a.axvline(min_s11_auc, color=_GREEN, linestyle=":", linewidth=1.75, label=f"S11 Encoder Floor = {min_s11_auc:.3f}")

    for idx, (b1, b2, (_, rec, l2a), tag) in enumerate(zip(bars_l1, bars_l2, enc_rows, tags)):
        a1 = float(rec["l1_binary_auc"])
        m1 = float(rec.get("l1_mean_298", 0.0))
        m2 = float(rec.get("l2_mean_298", 0.0))
        if "ABORT" in tag:
            txt = f"Fold0={a1:.4f} [ABORTED < {fold0_abort:.3f}]"
            x_txt = a1 + 0.0025
        else:
            st_short = "S11 OK" if (a1 >= min_s11_auc or "SEED23" in tag) else ("S10 REF" if "v5" in enc_specs[idx][0] else "REJ")
            txt = f"L1={a1:.4f} (298={m1:.4f}) | L2={l2a:.4f} (298={m2:.4f}) [{st_short}]"
            x_txt = max(a1, l2a) + 0.0022
        ax_a.text(
            x_txt,
            ya[idx],
            txt,
            va="center",
            ha="left",
            fontsize=6.9,
            fontweight="bold" if ("3seed" in enc_specs[idx][0] or "ABORT" in tag or "arctic" in enc_specs[idx][0]) else "normal",
            color=_RED if ("ABORT" in tag or "REJECT" in tag) else _NAVY,
        )

    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([lbl for lbl, _, _ in enc_rows], fontsize=8.0, fontweight="bold")
    ax_a.set_xlim(0.68, 0.942)
    ax_a.set_xlabel("Binary AUC (Worth y > 1)", fontsize=9.8, fontweight="bold")
    ax_a.set_title(
        "A. S11 Cross-Encoder & Bi-Encoder Ablations vs. Step 1B 3-Seed Rescue",
        fontsize=10.8,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    ax_a.legend(fontsize=7.3, frameon=True, loc="lower right")

    # Panel B1: Clean Stage-2 Bridge v6 Sub-Venue AUCs
    comps = list(wp2_comp.get("models_comparison", []))
    v6_models = [c["v6"] for c in comps]
    s8_models = [c["s8_baseline"] for c in comps]
    short_m = [
        str(m["name"])
        .replace("lgbm_v6_residual_bc_clean", "LGBM v6\nResidual-BC")
        .replace("catboost_v6_multiclass_clean", "CatBoost v6\nMulticlass")
        .replace("xgb_v6_multiclass_clean", "XGB v6\nMulticlass")
        .replace("venue_specialist_routed_v6", "Venue Specialist\nRouted v6")
        for m in v6_models
    ]
    subvenues = [("lics_main", "LICS", _PURPLE), ("cav_main", "CAV", _BLUE), ("kr_main", "KR", _TEAL), ("lpnmr_main", "LPNMR", _ORANGE)]
    xb = np.arange(len(v6_models))
    wb = 0.19
    for s_idx, (sv_key, sv_lbl, sv_col) in enumerate(subvenues):
        vals = [float(m[sv_key]) for m in v6_models]
        bars = ax_b1.bar(xb + (s_idx - 1.5) * wb, vals, width=wb, color=sv_col, edgecolor=_NAVY, linewidth=0.5, label=f"{sv_lbl} AUC")
        for bar in bars:
            hv = bar.get_height()
            ax_b1.text(
                bar.get_x() + bar.get_width() / 2.0,
                hv + 0.004,
                f"{hv:.3f}",
                ha="center",
                va="bottom",
                fontsize=6.2,
                rotation=90,
                fontweight="bold",
                color=sv_col,
            )

    ax_b1.set_xticks(xb)
    ax_b1.set_xticklabels(short_m, fontsize=8.0, fontweight="bold")
    ax_b1.set_ylim(0.70, 0.995)
    ax_b1.set_ylabel("Sub-Venue Binary AUC", fontsize=9.4, fontweight="bold")
    n_tot_cols = int(audit_v6.get("n_total_cols", 210))
    n_blk_a = int(audit_v6.get("n_block_a_cols", 45))
    ax_b1.set_title(
        f"B1. Clean Stage-2 Bridge v6 ({n_tot_cols} cols, {n_blk_a} Block A, 0 Enc < 0.785): Sub-Venue AUCs",
        fontsize=10.4,
        fontweight="bold",
        color=_NAVY,
        pad=8,
    )
    ax_b1.legend(fontsize=7.4, frameon=True, loc="upper left", ncol=4)

    # Panel B2: Stage-2 v6 vs S8 v4 Baselines (L1 Mean 298, L2 Mean 298, CalLL)
    w2 = 0.18
    v6_l1 = [float(m["l1_mean_298"]) for m in v6_models]
    s8_l1 = [float(m["l1_mean_298"]) for m in s8_models]
    v6_l2 = [float(m["l2_mean_298"]) for m in v6_models]
    s8_l2 = [float(m["l2_mean_298"]) for m in s8_models]
    v6_ll = [float(m["cal_ll"]) for m in v6_models]
    s8_ll = [float(m["cal_ll"]) for m in s8_models]

    b2_s8_1 = ax_b2.bar(xb - 1.5 * w2, s8_l1, width=w2, color="#90CDF4", edgecolor=_NAVY, linewidth=0.5, label="S8 v4 L1 Mean 298")
    b2_v6_1 = ax_b2.bar(xb - 0.5 * w2, v6_l1, width=w2, color=_BLUE, edgecolor=_NAVY, linewidth=0.5, label="S11 v6 L1 Mean 298")
    b2_s8_2 = ax_b2.bar(xb + 0.5 * w2, s8_l2, width=w2, color="#81E6D9", edgecolor=_NAVY, linewidth=0.5, label="S8 v4 L2 Mean 298")
    b2_v6_2 = ax_b2.bar(xb + 1.5 * w2, v6_l2, width=w2, color=_TEAL, edgecolor=_NAVY, linewidth=0.5, label="S11 v6 L2 Mean 298")

    for bars, col in ((b2_v6_1, _NAVY), (b2_v6_2, _TEAL)):
        for bar in bars:
            hv = bar.get_height()
            ax_b2.text(bar.get_x() + bar.get_width() / 2.0, hv + 0.0006, f"{hv:.4f}", ha="center", va="bottom", fontsize=6.1, rotation=90, fontweight="bold", color=col)

    ax_b2_r = ax_b2.twinx()
    ax_b2_r.plot(xb, v6_ll, color=_RED, marker="o", linewidth=1.8, markersize=5.0, label="S11 v6 Cal LogLoss")
    ax_b2_r.plot(xb, s8_ll, color=_GRAY, marker="s", linestyle="--", linewidth=1.4, markersize=4.5, label="S8 v4 Cal LogLoss")
    for xi, (lv6, ls8) in enumerate(zip(v6_ll, s8_ll)):
        ax_b2_r.text(
            xi,
            lv6 - 0.0045,
            f"LL={lv6:.4f}\n({lv6 - ls8:+.4f})",
            ha="center",
            va="top",
            fontsize=6.2,
            fontweight="bold",
            color=_GREEN if lv6 < ls8 else _RED,
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "#FFFFFF", "edgecolor": "#CBD5E0", "alpha": 0.90},
        )

    ax_b2.set_xticks(xb)
    ax_b2.set_xticklabels(short_m, fontsize=8.0, fontweight="bold")
    ax_b2.set_ylim(0.600, 0.639)
    ax_b2_r.set_ylim(1.132, 1.224)
    ax_b2_r.grid(False)
    ax_b2.set_ylabel("HarmonicDCG@298", fontsize=9.4, fontweight="bold")
    ax_b2_r.set_ylabel("Calibrated LogLoss", fontsize=9.0, fontweight="bold", color=_RED)
    ax_b2.set_title(
        "B2. Stage-2 v6 vs. S8 v4 Baselines (L1 & L2 Mean 298 + Cal LogLoss)",
        fontsize=10.4,
        fontweight="bold",
        color=_NAVY,
        pad=8,
    )
    h1, l1 = ax_b2.get_legend_handles_labels()
    h2, l2 = ax_b2_r.get_legend_handles_labels()
    ax_b2.legend(h1 + h2, l1 + l2, fontsize=6.4, frameon=True, loc="upper left", ncol=3)

    fig.suptitle(
        "Session 11 Cross-Encoder Family Scaling, Negative Ablations & Clean Stage-2 Bridge v6",
        fontsize=13.6,
        fontweight="bold",
        color=_NAVY,
        y=0.97,
    )
    fig.subplots_adjust(left=0.11, right=0.95, top=0.90, bottom=0.07)
    out_path = out_dir / "fig1_session11_cross_encoder_family_and_subvenue.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig2(cfg: ProjectConfig, s11: dict[str, Any], out_dir: Path) -> Path:
    """Fig 2: 11-Session Trajectory, 30-Cell Pareto Frontier & CAV DNN 7 Monitor Ranks."""
    raw = dict(s11.get("raw", {}) or {})
    s11_dir = Path(s11["artifacts_s11_dir"])
    s10_dir = _resolve_path(cfg, raw, "artifacts_s10_dir", "artifacts/session10")
    s9_dir = _resolve_path(cfg, raw, "artifacts_s9_dir", "artifacts/session9")
    s8_dir = _resolve_path(cfg, raw, "artifacts_s8_dir", "artifacts/session8")
    s6_dir = _resolve_path(cfg, raw, "artifacts_s6_dir", "artifacts/session6")
    s4_dir = _resolve_path(cfg, raw, "artifacts_s4_dir", "artifacts/session4")
    s2_dir = _resolve_path(cfg, raw, "artifacts_s2_dir", "artifacts/session2")
    s1_dir = _resolve_path(cfg, raw, "artifacts_dir", "artifacts/session1")

    s11_es = _load_json(s11_dir / "ensemble_summary.json")
    s10_es = _load_json(s10_dir / "ensemble_summary.json")
    s9_es = _load_json(s9_dir / "ensemble_summary.json")
    s8_es = _load_json(s8_dir / "ensemble_summary.json")
    s6_es = _load_json(s6_dir / "ensemble_summary.json")
    s4_es = _load_json(s4_dir / "ensemble_summary.json")
    s2_es = _load_json(s2_dir / "ensemble_summary.json")
    s1_sum = _load_json(s1_dir / "session1_summary.json")

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(23.5, 7.4), gridspec_kw={"width_ratios": [1.14, 1.15, 0.98]}
    )

    # Panel A: 11-Session Direction B Trajectory
    s1_l1 = float(s1_sum["layer1_best"]["mean_298"])
    s1_ll = float(s1_sum["layer1_best"]["oof_logloss_cal"])
    s1_l2 = float(s1_sum["layer2_results"][0]["mean_298"])

    lb_s2 = _lb_from_archive_path(_resolve_path(cfg, raw, "s2_hedge_archive_path", "submissions/archive/session2_hedge_063457.csv"))
    lb_s4 = _lb_from_archive_path(_resolve_path(cfg, raw, "s4_hedge_archive_path", "submissions/archive/session4_hedge_064702.csv"))
    lb_s6 = _lb_from_archive_path(_resolve_path(cfg, raw, "s6_hedge_archive_path", "submissions/archive/session6_hedge_065023.csv"))
    lb_s8h = _lb_from_archive_path(_resolve_path(cfg, raw, "s8_hedge_archive_path", "submissions/archive/session8_hedge_065108.csv"))
    lb_s9p = _lb_from_archive_path(_resolve_path(cfg, raw, "s9_primary_archive_path", "submissions/archive/session9_primary_065492.csv"))
    lb_s10p = _lb_from_archive_path(_resolve_path(cfg, raw, "s10_primary_archive_path", "submissions/archive/session10_primary_066370.csv"))
    lb_s10h = _lb_from_archive_path(_resolve_path(cfg, raw, "s10_hedge_archive_path", "submissions/archive/session10_hedge_066528.csv"))

    stages = [
        ("S1\nDense", s1_l1, s1_l2, s1_ll, None),
        ("S2\n7-Fam", float(s2_es["nested_primary"]["mean_298"]), float(s2_es["layer2_ensemble"]["mean_298"]), float(s2_es["nested_primary"]["logloss_cal"]), lb_s2),
        ("S4\n8-Fam", float(s4_es["nested_primary"]["mean_298"]), float(s4_es["layer2_ensemble"]["mean_298"]), float(s4_es["nested_primary"]["logloss_cal"]), lb_s4),
        ("S6\nPrimary", float(s6_es["nested_primary"]["mean_298"]), float(s6_es["layer2_ensemble"]["mean_298"]), float(s6_es["nested_primary"]["logloss_cal"]), lb_s6),
        ("S8\nHedge", float(s8_es["nested_hedge"]["mean_298"]), float(s8_es["layer2_hedge"]["mean_298"]), float(s8_es["nested_hedge"]["logloss_cal"]), lb_s8h),
        ("S9\nPrimary", float(s9_es["nested_primary"]["mean_298"]), float(s9_es["layer2_ensemble"]["mean_298"]), float(s9_es["nested_primary"]["logloss_cal"]), lb_s9p),
        ("S10\nPrimary", float(s10_es["nested_primary"]["mean_298"]), float(s10_es["layer2_ensemble"]["mean_298"]), float(s10_es["nested_primary"]["logloss_cal"]), lb_s10p),
        ("S10\nHedge", float(s10_es["nested_hedge"]["mean_298"]), float(s10_es["layer2_hedge"]["mean_298"]), float(s10_es["nested_hedge"]["logloss_cal"]), lb_s10h),
        ("S11\nPrimary", float(s11_es["nested_primary"]["mean_298"]), float(s11_es["layer2_ensemble"]["mean_298"]), float(s11_es["nested_primary"]["logloss_cal"]), None),
        ("S11\nHedge", float(s11_es["nested_hedge"]["mean_298"]), float(s11_es["layer2_hedge"]["mean_298"]), float(s11_es["nested_hedge"]["logloss_cal"]), None),
    ]

    bench = dict(s11_es["benchmark_gate"])
    gate_l1 = float(bench["min_l1_mean_298"])
    gate_ll = float(bench["max_cal_logloss"])
    gate_l2 = float(bench["min_l2_mean_298"])

    xs = np.arange(len(stages))
    ws = 0.35
    l1_vals = [r[1] for r in stages]
    l2_vals = [r[2] for r in stages]
    ll_vals = [r[3] for r in stages]

    b_l1 = ax1.bar(xs - ws / 2.0, l1_vals, width=ws, color=_BLUE, alpha=0.90, label="L1 Mean 298")
    b_l2 = ax1.bar(xs + ws / 2.0, l2_vals, width=ws, color=_TEAL, alpha=0.88, label="L2 Author-Group 298")
    ax1.axhline(gate_l1, color=_BLUE, linestyle="--", linewidth=1.05, label=f"Gate 11 L1 >= {gate_l1:.4f}")
    ax1.axhline(gate_l2, color=_TEAL, linestyle=":", linewidth=1.25, label=f"Gate 11 L2 >= {gate_l2:.4f}")

    for idx_b in (5, 6, 7, 8, 9):
        for bar, col in ((b_l1[idx_b], _NAVY), (b_l2[idx_b], _TEAL)):
            hv = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, hv + 0.0005, f"{hv:.4f}", ha="center", va="bottom", fontsize=5.8, rotation=90, fontweight="bold", color=col)

    for xi, (_, _, _, _, lb_txt) in enumerate(stages):
        if lb_txt:
            y_lb = max(l1_vals[xi], l2_vals[xi]) + (0.0050 if xi in (5, 6, 7) else 0.0018)
            ax1.text(
                xi,
                y_lb,
                f"LB\n{lb_txt}",
                ha="center",
                va="bottom",
                fontsize=5.5,
                fontweight="bold",
                color=_GOLD,
                bbox={"boxstyle": "round,pad=0.12", "facecolor": "#FFFFF0", "edgecolor": _GOLD, "alpha": 0.90},
            )

    ax1_r = ax1.twinx()
    ax1_r.plot(xs, ll_vals, color=_RED, marker="D", linewidth=2.0, markersize=4.8, label="Calibrated LogLoss")
    ax1_r.axhline(gate_ll, color=_RED, linestyle="-.", linewidth=1.05, alpha=0.75, label=f"Gate 11 CalLL <= {gate_ll:.4f}")
    for xi, lv in enumerate(ll_vals):
        if xi in (0, 2, 5, 6, 7, 8, 9):
            ax1_r.text(
                xi,
                lv + (0.0035 if xi in (0, 2, 5) else -0.0042),
                f"{lv:.4f}",
                ha="center",
                va="bottom" if xi in (0, 2, 5) else "top",
                fontsize=6.1,
                fontweight="bold",
                color=_RED,
                bbox={"boxstyle": "round,pad=0.12", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.85},
            )

    ax1.set_xticks(xs)
    ax1.set_xticklabels([r[0] for r in stages], fontsize=7.2, fontweight="bold")
    ax1.set_ylabel("HarmonicDCG@298", fontsize=9.8, fontweight="bold")
    ax1.set_ylim(0.592, 0.642)
    ax1_r.set_ylabel("Calibrated OOF LogLoss (Lower = Better)", fontsize=9.4, fontweight="bold", color=_RED)
    ax1_r.set_ylim(1.115, 1.248)
    ax1_r.grid(False)
    ax1.set_title(
        "A. 11-Session Direction B Non-LLM Trajectory (S1 -> S11)",
        fontsize=10.3,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=6.3, frameon=True, loc="upper right", ncol=2)

    # Panel B: 30-cell Nested Meta-CV Pareto Frontier (CalLL vs L2 Mean 298, colored by L1 Mean 298)
    grid = list(s11_es["pool_strategy_comparison"])
    g_cal = np.array([float(r["l1_cal_logloss"]) for r in grid], dtype=np.float64)
    g_l2 = np.array([float(r["l2_mean_298"]) for r in grid], dtype=np.float64)
    g_l1 = np.array([float(r["l1_mean_298"]) for r in grid], dtype=np.float64)

    ax2.axvspan(1.124, gate_ll, ymin=0.0, ymax=1.0, color="#E6FFFA", alpha=0.45, zorder=0)
    ax2.axvline(gate_ll, color=_RED, linestyle="-.", linewidth=1.2, label=f"Gate 11 CalLL <= {gate_ll:.4f}")
    ax2.axhline(gate_l2, color=_TEAL, linestyle=":", linewidth=1.35, label=f"Gate 11 L2 >= {gate_l2:.4f}")

    sc = ax2.scatter(g_cal, g_l2, c=g_l1, cmap="viridis", s=72, edgecolors=_NAVY, linewidths=0.7, alpha=0.92, zorder=3)
    cbar = fig.colorbar(sc, ax=ax2, fraction=0.042, pad=0.025)
    cbar.set_label("L1 Mean 298", fontsize=8.4, fontweight="bold")

    # Highlight S11 Primary, S11 Hedge, S10 Primary, S10 Hedge
    s11_p_cal = float(s11_es["nested_primary"]["logloss_cal"])
    s11_p_l2 = float(s11_es["layer2_ensemble"]["mean_298"])
    s11_p_l1 = float(s11_es["nested_primary"]["mean_298"])

    s11_h_cal = float(s11_es["nested_hedge"]["logloss_cal"])
    s11_h_l2 = float(s11_es["layer2_hedge"]["mean_298"])
    s11_h_l1 = float(s11_es["nested_hedge"]["mean_298"])

    s10_p_cal = float(s10_es["nested_primary"]["logloss_cal"])
    s10_p_l2 = float(s10_es["layer2_ensemble"]["mean_298"])
    s10_p_l1 = float(s10_es["nested_primary"]["mean_298"])

    s10_h_cal = float(s10_es["nested_hedge"]["logloss_cal"])
    s10_h_l2 = float(s10_es["layer2_hedge"]["mean_298"])
    s10_h_l1 = float(s10_es["nested_hedge"]["mean_298"])

    ax2.scatter([s11_p_cal], [s11_p_l2], marker="*", s=260, color=_ORANGE, edgecolors=_NAVY, linewidths=0.9, zorder=5, label=f"S11 Primary (L1={s11_p_l1:.5f})")
    ax2.scatter([s11_h_cal], [s11_h_l2], marker="D", s=110, color=_PURPLE, edgecolors=_NAVY, linewidths=0.9, zorder=5, label=f"S11 Hedge (L1={s11_h_l1:.5f})")
    ax2.scatter([s10_p_cal], [s10_p_l2], marker="^", s=115, color=_BLUE, edgecolors=_NAVY, linewidths=0.9, zorder=5, label=f"S10 Primary (L1={s10_p_l1:.5f})")
    ax2.scatter([s10_h_cal], [s10_h_l2], marker="s", s=100, color=_GRAY, edgecolors=_NAVY, linewidths=0.9, zorder=5, label=f"S10 Hedge (L1={s10_h_l1:.5f})")

    ax2.annotate(
        f"S11 Primary (k={s11_es['q_weight_kappa']:.2f})\n{s11_es['winning_pool_mode']}\nL1={s11_p_l1:.5f}, LL={s11_p_cal:.5f}, L2={s11_p_l2:.5f}",
        xy=(s11_p_cal, s11_p_l2),
        xytext=(s11_p_cal + 0.0022, s11_p_l2 + 0.0014),
        fontsize=6.7,
        fontweight="bold",
        color=_NAVY,
        arrowprops={"arrowstyle": "->", "color": _ORANGE, "lw": 1.2},
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFFBEB", "edgecolor": _ORANGE},
    )
    ax2.annotate(
        f"S11 Hedge (k={s11_es['hedge_q_weight_kappa']:.2f})\n{s11_es['hedge_strategy']}",
        xy=(s11_h_cal, s11_h_l2),
        xytext=(s11_h_cal + 0.0020, s11_h_l2 - 0.0010),
        fontsize=6.5,
        fontweight="bold",
        color=_PURPLE,
        arrowprops={"arrowstyle": "->", "color": _PURPLE, "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "#FAF5FF", "edgecolor": _PURPLE},
    )
    ax2.annotate(
        f"S10 Primary\n(LL={s10_p_cal:.4f}, L2={s10_p_l2:.4f})",
        xy=(s10_p_cal, s10_p_l2),
        xytext=(s10_p_cal + 0.0024, s10_p_l2 + 0.0003),
        fontsize=6.3,
        color=_BLUE,
        arrowprops={"arrowstyle": "->", "color": _BLUE, "lw": 1.0},
    )
    ax2.annotate(
        f"S10 Hedge\n(LL={s10_h_cal:.4f}, L2={s10_h_l2:.4f})",
        xy=(s10_h_cal, s10_h_l2),
        xytext=(s10_h_cal - 0.0040, s10_h_l2 + 0.0009),
        fontsize=6.3,
        color=_GRAY,
        arrowprops={"arrowstyle": "->", "color": _GRAY, "lw": 1.0},
    )

    ax2.set_xlabel("Calibrated OOF LogLoss (Lower = Better)", fontsize=9.6, fontweight="bold")
    ax2.set_ylabel("Layer 2 Author-Group Mean 298 (Higher = Better)", fontsize=9.6, fontweight="bold")
    ax2.set_xlim(1.125, 1.147)
    ax2.set_ylim(0.6240, 0.6302)
    ax2.set_title(
        "B. 30-Cell (5 Pools x 6 Strategies) Nested Meta-CV Pareto Frontier",
        fontsize=10.3,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    ax2.legend(fontsize=6.6, frameon=True, loc="lower right")

    # Panel C: CAV DNN 7 Verification Monitor Papers Rank Progression
    cav_tbl = sorted(list(s11_es["cav_dnn_rank_comparison"]["table"]), key=lambda x: int(x["S11_Primary_rank"]))
    stages_cav = [
        ("S8 Primary\n(Archived)", "S8_Primary_archived_rank"),
        ("S9 Primary\n(Archived)", "S9_Primary_archived_rank"),
        ("S10 Primary\n(Archived)", "S10_Primary_archived_rank"),
        ("S11 Primary\n(Live)", "S11_Primary_rank"),
        ("S11 Hedge\n(Live)", "S11_Hedge_rank"),
    ]
    xc = np.arange(len(stages_cav))
    palette = [_NAVY, _BLUE, _TEAL, _GREEN, _ORANGE, _PURPLE, _RED]
    for idx_p, rec in enumerate(cav_tbl):
        pid = int(rec["id"])
        ranks = [int(rec[k]) for _, k in stages_cav]
        col = palette[idx_p % len(palette)]
        ax3.plot(xc, ranks, marker="o", linewidth=2.0, markersize=5.6, color=col, label=f"ID {pid} (S11P #{ranks[3]}, H #{ranks[4]})")
        ax3.text(xc[0] - 0.08, ranks[0], f"#{ranks[0]}", ha="right", va="center", fontsize=6.6, fontweight="bold", color=col)
        ax3.text(xc[3], ranks[3] - 1.4, f"#{ranks[3]}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=col)
        ax3.text(xc[4] + 0.08, ranks[4], f"#{ranks[4]}", ha="left", va="center", fontsize=6.6, fontweight="bold", color=col)

    max_rank_bound = int(s11["optimization_s11"]["primary_policy"].get("cav_dnn_max_rank", 65))
    ax3.axhline(max_rank_bound, color=_RED, linestyle="--", linewidth=1.25, label=f"CAV DNN Max Rank <= #{max_rank_bound}")
    ax3.invert_yaxis()
    ax3.set_xticks(xc)
    ax3.set_xticklabels([lbl for lbl, _ in stages_cav], fontsize=7.6, fontweight="bold")
    ax3.set_xlim(-0.45, len(stages_cav) - 0.45)
    ax3.set_ylim(86, 4)
    ax3.set_ylabel("Submission Priority Rank (Top = #1)", fontsize=9.6, fontweight="bold")
    ax3.set_title(
        "C. CAV DNN 7 Verification Monitor Papers Rank Trajectory",
        fontsize=10.3,
        fontweight="bold",
        color=_NAVY,
        pad=10,
    )
    ax3.legend(fontsize=6.7, frameon=True, loc="lower left", ncol=1)

    fig.suptitle(
        "Session 11 11-Session Direction B Trajectory, 30-Cell Pareto Frontier & CAV DNN Monitor Recovery",
        fontsize=13.6,
        fontweight="bold",
        color=_NAVY,
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    out_path = out_dir / "fig2_session11_11session_trajectory_and_venue_meta.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_session11_figures(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session11.yaml",
    out_dir: Path | None = None,
) -> list[Path]:
    """Generate both Session 11 300-DPI PNG figures under reports/figures/."""
    eff_cfg = cfg or load_config(config_path)
    s11 = load_session11_settings(eff_cfg, config_path=config_path)
    eff_out = out_dir or Path(
        dict(s11.get("raw", {}) or {}).get("figures_dir", eff_cfg.project_root / "reports" / "figures")
    )
    if not eff_out.is_absolute():
        eff_out = eff_cfg.project_root / eff_out
    eff_out.mkdir(parents=True, exist_ok=True)

    return [
        generate_fig1(eff_cfg, s11, eff_out),
        generate_fig2(eff_cfg, s11, eff_out),
    ]


generate_session11_figures = generate_all_session11_figures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate 2 Session 11 300-DPI figures.")
    parser.add_argument("--config", type=str, default="configs/session11.yaml", help="YAML config path.")
    parser.add_argument("--out-dir", type=str, default=None, help="Output figures directory.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    paths = generate_all_session11_figures(
        cfg=cfg,
        config_path=args.config,
        out_dir=Path(args.out_dir) if args.out_dir else None,
    )
    for p in paths:
        print(f"Generated: {p} ({p.stat().st_size / 1024.0:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
