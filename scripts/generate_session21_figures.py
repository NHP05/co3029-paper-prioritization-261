"""Generate 2 publication-grade 300-DPI figures for Session 21 (Pure Non-LLM + TabICL v2 Fusion)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.models.s21_tabicl_fusion_models import load_session21_dm_settings
from src.utils.config import ProjectConfig, load_config


def generate_all_session21_figures(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session21_dm.yaml",
) -> list[Path]:
    eff_cfg = cfg if cfg is not None else load_config()
    s21 = load_session21_dm_settings(eff_cfg, config_path=config_path)
    s21_dir = Path(s21["artifacts_s21_dir"])
    fig_dir = eff_cfg.project_root / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    wp1 = json.loads((s21_dir / "wp1_tabicl_models_summary.json").read_text(encoding="utf-8"))
    ens = json.loads((s21_dir / "ensemble_summary.json").read_text(encoding="utf-8"))

    # -----------------------------------------------------------------------
    # Figure 1: WP1 TabICL v2 vs S19 GBDT (L1 & L2_true) + WP2 2 Pools x 5 Strategies
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.5), dpi=300)

    # Panel A: TabICL v2 vs S19 GBDT baselines (L2_true 298 & L2_true AUC highlight)
    ax = axes[0]
    m_pure = wp1["models"][0]
    m_s2 = wp1["models"][1]
    b_pure = wp1["s19_baselines_for_table1"]["lgbm_v12_domain_routed_tabular"]
    b_s2 = wp1["s19_baselines_for_table1"]["lgbm_v12_residual_nonllm"]

    labels = [
        "LGBM v12\nPure Tabular",
        "TabICL v2\nPure DM v12",
        "LGBM v12\nStage-2 Resid",
        "TabICL v2\nStage-2 NonLLM",
    ]
    x = np.arange(len(labels))
    w = 0.25
    l1_aucs = [b_pure["l1_auc"], m_pure["l1_auc"], b_s2["l1_auc"], m_s2["l1_auc"]]
    l2t_aucs = [b_pure["l2_true_auc"], m_pure["l2_true_auc"], b_s2["l2_true_auc"], m_s2["l2_true_auc"]]
    l2t_298 = [b_pure["l2_true_mean_298"], m_pure["l2_true_mean_298"], b_s2["l2_true_mean_298"], m_s2["l2_true_mean_298"]]

    b1 = ax.bar(x - w, l1_aucs, w, label="L1 AUC", color="#1f4e78")
    b2 = ax.bar(x, l2t_aucs, w, label="L2_true AUC (Unseen Authors)", color="#2e7d32")
    b3 = ax.bar(x + w, l2t_298, w, label="L2_true Mean 298", color="#d97706")
    for bars in (b1, b2, b3):
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 0.004, f"{hv:.4f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0.54, 0.89)
    ax.set_ylabel("Score / AUC", fontsize=10)
    ax.set_title("A. WP1 TabICL v2 (0 Training, LOO-Free) vs S19 GBDT Peers", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.5, loc="lower right")
    ax.grid(axis="y", alpha=0.3)

    # Panel B: 2 Pools x 5 Strategies (AUC & L2_true @ k=1.00 vs S19 Hedge)
    ax2 = axes[1]
    strats = [
        "caruana_logit_geom_blend",
        "l2_logit_stacker_probs_only",
        "ordinal_logit_meta_stacker",
        "hybrid_ordinal_l2_50_50",
        "hybrid_caruana_l2_logit_50_50",
    ]
    short_st = ["Caruana\nLogit", "L2 Logit\nStacker", "Ordinal\nLogit", "Hybrid\nOrd+L2", "Hybrid\nCar+L2"]
    p1_cells = ens["pools"]["dm_v13_pure_nonllm_stage1_plus_tabicl"]["cells"]
    p2_cells = ens["pools"]["dm_v13_pure_nonllm_elite_capped_s2"]["cells"]
    p1_aucs = [p1_cells[s]["l1_at_k1"]["binary_auc"] for s in strats]
    p2_aucs = [p2_cells[s]["l1_at_k1"]["binary_auc"] for s in strats]
    p1_ll = [p1_cells[s]["l1_at_k1"]["cal_ll"] for s in strats]
    p2_ll = [p2_cells[s]["l1_at_k1"]["cal_ll"] for s in strats]

    xs = np.arange(len(strats))
    ax2.bar(xs - 0.19, p1_aucs, 0.36, label="Pool 1 (Stage-1 + TabICL, 0% S2)", color="#4a90d9")
    ax2.bar(xs + 0.19, p2_aucs, 0.36, label="Pool 2 (Elite Capped S2 <= 35%)", color="#0f766e")
    s19_auc = float((ens.get("s19_vs_s21_tabicl_lift") or {}).get("s19_hedge_auc", 0.83649))
    ax2.axhline(s19_auc, color="#b91c1c", linestyle="--", linewidth=1.4, label=f"S19 Hedge AUC ({s19_auc:.5f})")
    for i in range(len(strats)):
        ax2.text(xs[i] - 0.19, p1_aucs[i] + 0.0005, f"{p1_aucs[i]:.4f}\nLL:{p1_ll[i]:.3f}", ha="center", va="bottom", fontsize=7.0)
        ax2.text(xs[i] + 0.19, p2_aucs[i] + 0.0005, f"{p2_aucs[i]:.4f}\nLL:{p2_ll[i]:.3f}", ha="center", va="bottom", fontsize=7.0)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(short_st, fontsize=9)
    ymin = min(min(p1_aucs), min(p2_aucs), s19_auc) - 0.008
    ymax = max(max(p1_aucs), max(p2_aucs), s19_auc) + 0.009
    ax2.set_ylim(ymin, ymax)
    ax2.set_ylabel("Nested 5-Fold OOF AUC", fontsize=10)
    ax2.set_title("B. WP2 Fusion Matrix: 2 Pure Non-LLM Pools x 5 Strategies", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8.0, loc="lower right")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    f1 = fig_dir / "fig1_session21_tabicl_fusion_and_pools.png"
    fig.savefig(f1, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Figure 2: Golden Precision-Tight Cutoff Curve + Venue Kept & CAV DNN Ranks
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.4), dpi=300)

    # Panel A: Kappa / Kept% sweep showing Golden Band (54.0-55.2%) & High-Precision Band (51.8-53.5%)
    ax = axes[0]
    p_sub = ens["primary_submission"]
    h_sub = ens["hedge_submission"]
    sw_p = [r for r in p_sub["sweep_table"] if abs(r["gamma"] - p_sub["selected_gamma"]) < 1e-9]
    sw_h = [r for r in h_sub["sweep_table"] if abs(r["gamma"] - h_sub["selected_gamma"]) < 1e-9]

    ax.axvspan(54.0, 55.2, color="#dcfce7", alpha=0.75, label="Primary Golden Band (54.0%-55.2%)")
    ax.axvspan(51.8, 53.5, color="#fef3c7", alpha=0.75, label="Hedge High-Prec Band (51.8%-53.5%)")

    ks_p = [r["kept_pct"] for r in sw_p if r["l1_298"] is not None]
    l1_p = [r["l1_298"] for r in sw_p if r["l1_298"] is not None]
    l2_p = [r["l2_true_298"] for r in sw_p if r["l2_true_298"] is not None]
    ks_h = [r["kept_pct"] for r in sw_h if r["l1_298"] is not None]
    l1_h = [r["l1_298"] for r in sw_h if r["l1_298"] is not None]
    l2_h = [r["l2_true_298"] for r in sw_h if r["l2_true_298"] is not None]

    if ks_p:
        ax.plot(ks_p, l1_p, "o-", color="#1d4ed8", linewidth=2.0, label="Primary L1 298")
        ax.plot(ks_p, l2_p, "s--", color="#15803d", linewidth=1.8, label="Primary L2_true 298")
    if ks_h:
        ax.plot(ks_h, l1_h, "^-", color="#b45309", linewidth=2.0, label="Hedge L1 298")
        ax.plot(ks_h, l2_h, "v--", color="#7c2d12", linewidth=1.8, label="Hedge L2_true 298")

    ax.scatter([p_sub["forensics"]["kept_pct"]], [p_sub["l1_final"]["mean_298"]], s=110, color="#1d4ed8", edgecolor="black", zorder=6)
    ax.annotate(
        f"S21 Primary\n{p_sub['forensics']['kept_pct']:.2f}% (k={p_sub['selected_kappa']:.2f})\nL1={p_sub['l1_final']['mean_298']:.5f}",
        xy=(p_sub["forensics"]["kept_pct"], p_sub["l1_final"]["mean_298"]),
        xytext=(p_sub["forensics"]["kept_pct"] - 0.4, p_sub["l1_final"]["mean_298"] + 0.0020),
        fontsize=8.0, fontweight="bold",
    )
    ax.scatter([h_sub["forensics"]["kept_pct"]], [h_sub["l1_final"]["mean_298"]], s=110, color="#b45309", edgecolor="black", zorder=6)
    ax.annotate(
        f"S21 Hedge\n{h_sub['forensics']['kept_pct']:.2f}% (k={h_sub['selected_kappa']:.2f})\nL1={h_sub['l1_final']['mean_298']:.5f}",
        xy=(h_sub["forensics"]["kept_pct"], h_sub["l1_final"]["mean_298"]),
        xytext=(h_sub["forensics"]["kept_pct"] + 0.15, h_sub["l1_final"]["mean_298"] - 0.0032),
        fontsize=8.0, fontweight="bold",
    )
    ax.set_xlabel("Test Kept % (596 Papers)", fontsize=10)
    ax.set_ylabel("HarmonicDCG@298", fontsize=10)
    ax.set_title("A. Precision-Tight Golden Cutoff Sweep (51.8%-55.2%)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7.8, loc="lower left")
    ax.grid(alpha=0.3)

    # Panel B: Per-Venue Test Kept % + CAV DNN 7 IDs max rank comparison
    ax2 = axes[1]
    venues = ["cav", "kr", "lics", "lpnmr", "ALL"]
    vp_prim = [p_sub["forensics"]["venue_kept_pct"][v] for v in venues[:4]] + [p_sub["forensics"]["kept_pct"]]
    vp_hedg = [h_sub["forensics"]["venue_kept_pct"][v] for v in venues[:4]] + [h_sub["forensics"]["kept_pct"]]
    xv = np.arange(len(venues))
    b1 = ax2.bar(xv - 0.19, vp_prim, 0.36, label=f"S21 Primary ({p_sub['forensics']['kept_count']}/596)", color="#1f4e78")
    b2 = ax2.bar(xv + 0.19, vp_hedg, 0.36, label=f"S21 High-Prec Hedge ({h_sub['forensics']['kept_count']}/596)", color="#d97706")
    for bars in (b1, b2):
        for bar in bars:
            hv = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, hv + 1.0, f"{hv:.1f}%", ha="center", va="bottom", fontsize=8.0)
    ax2.axhline(97.5, color="#dc2626", linestyle=":", linewidth=1.2, label="LPNMR Guard (< 97.5%)")
    ax2.set_xticks(xv)
    ax2.set_xticklabels(["CAV\n(221)", "KR\n(151)", "LICS\n(187)", "LPNMR\n(37)", "ALL\n(596)"], fontsize=9)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Test Kept %", fontsize=10)
    ax2.set_title("B. Per-Venue Test Kept % (S21 Primary vs High-Precision Hedge)", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8.2, loc="upper left")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    f2 = fig_dir / "fig2_session21_golden_cutoff_and_venues.png"
    fig.savefig(f2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return [f1, f2]


if __name__ == "__main__":
    paths = generate_all_session21_figures()
    print("Generated Session 21 figures:", [str(p) for p in paths])
