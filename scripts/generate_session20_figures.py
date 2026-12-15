"""Generate 2 publication-grade 300-DPI figures for Session 20 (Zero-FT Clean 10-Fold DM)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.features.s20_clean10f_pipeline import load_session20_settings
from src.utils.config import ProjectConfig, load_config


def generate_all_session20_figures(
    cfg: ProjectConfig | None = None,
    config_path: str | Path | None = None,
) -> list[Path]:
    eff_cfg = cfg if cfg is not None else load_config()
    s20 = load_session20_settings(eff_cfg, config_path=config_path)
    s20_dir = Path(s20["artifacts_s20_dir"])
    fig_dir = eff_cfg.project_root / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    wp1 = json.loads((s20_dir / "wp1_signals_audit.json").read_text(encoding="utf-8"))
    wp2 = json.loads((s20_dir / "wp2_s20_models_summary.json").read_text(encoding="utf-8"))
    ens = json.loads((s20_dir / "ensemble_summary.json").read_text(encoding="utf-8"))

    # -----------------------------------------------------------------------
    # Figure 1: WP1 New Zero-GPU Signals (per-venue AUC) + WP2 6 Zero-FT Models
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=300)

    # Panel A: Per-venue standalone 10-fold AUC of DBLP Sub-Block & Multi-Graph layers
    ax = axes[0]
    venues = ["ALL", "cav", "kr", "lics", "lpnmr"]
    x = np.arange(len(venues))
    w = 0.20
    sb_a = [wp1["l1_10fold_signals"]["subblock_standalone_auc"][v] for v in venues]
    mg_c = [wp1["l1_10fold_signals"]["multigraph_standalone_auc"]["comb_a35"][v] for v in venues]
    mg_e = [wp1["l1_10fold_signals"]["multigraph_standalone_auc"]["emb_knn"][v] for v in venues]
    mg_cit = [wp1["l1_10fold_signals"]["multigraph_standalone_auc"]["cit"][v] for v in venues]

    ax.bar(x - 1.5 * w, sb_a, w, label="DBLP Sub-Block TE (m=3)", color="#2E86AB")
    ax.bar(x - 0.5 * w, mg_c, w, label="4-Layer Graph PPR (comb)", color="#F18F01")
    ax.bar(x + 0.5 * w, mg_e, w, label="Frozen Emb Top-15 kNN", color="#2CA02C")
    ax.bar(x + 1.5 * w, mg_cit, w, label="Co-Cit + Bib-Coupling", color="#9467BD")
    ax.axhline(0.50, color="#888888", ls="--", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([v.upper() for v in venues], fontsize=10, fontweight="bold")
    ax.set_ylim(0.40, 0.84)
    ax.set_ylabel("Standalone Clean 10-Fold AUC", fontsize=10)
    ax.set_title("A. Zero-GPU New Signals by Venue (delta == 0.0)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper left")

    # Panel B: 6 Zero-FT Models (10-Fold AUC vs L2_true AUC)
    ax2 = axes[1]
    models = wp2["models"]
    short_names = [
        "TabICL v2\n(In-Context)",
        "CatBoost v20\n(Cat+Text)",
        "LightGBM v20\n(Hurdle+Rank)",
        "Full-Dim Kernel\n(6656d+TFIDF)",
        "Gated MLP\n(HDG298 Loss)",
        "Multi-Graph\nPPR Direct",
    ]
    order_idx = np.argsort([-m["l1_10f_auc"] for m in models])
    m_sorted = [models[i] for i in order_idx]
    lbl_map = {
        "tabicl_v2_s20": "TabICL v2\n(In-Context)",
        "catboost_v20_clean10f": "CatBoost v20\n(Cat+Text)",
        "lgbm_v20_domain_hurdle_and_lambdarank": "LightGBM v20\n(Hurdle+Rank)",
        "full_dim_multi_emb_kernel_s20": "Full-Dim Kernel\n(6656d+TFIDF)",
        "mlp_direct_hdg298_s20": "Gated MLP\n(HDG298 Loss)",
        "multigraph_ppr_direct_s20": "Multi-Graph\nPPR Direct",
    }
    labels_b = [lbl_map.get(m["name"], m["name"]) for m in m_sorted]
    auc10 = [m["l1_10f_auc"] for m in m_sorted]
    aucl2 = [m["l2_true_auc"] for m in m_sorted]
    y_pos = np.arange(len(m_sorted))
    h = 0.36
    b1 = ax2.barh(y_pos - h / 2, auc10, h, label="Clean 10-Fold AUC", color="#1F77B4")
    b2 = ax2.barh(y_pos + h / 2, aucl2, h, label="L2 True Author AUC", color="#FF7F0E")
    ax2.axvline(0.76902, color="#D62728", ls="--", lw=1.2, label="S18 Pure-Tab L2_true (0.7690)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels_b, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlim(0.68, 0.82)
    ax2.set_xlabel("ROC-AUC (Worthwhile y > 1)", fontsize=10)
    ax2.set_title("B. 6 Zero-Fine-Tuning Models on Clean 10-Fold vs L2_true", fontsize=11, fontweight="bold")
    for bar in b1:
        ax2.text(bar.get_width() + 0.0015, bar.get_y() + bar.get_height() / 2, f"{bar.get_width():.4f}", va="center", fontsize=8)
    for bar in b2:
        ax2.text(bar.get_width() + 0.0015, bar.get_y() + bar.get_height() / 2, f"{bar.get_width():.4f}", va="center", fontsize=8)
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(fontsize=8, loc="lower right")

    fig.suptitle("Session 20 (Zero-LLM, Zero-Fine-Tuning): New Graph/Sub-Block Signals & 6 Model Families", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    f1 = fig_dir / "fig1_session20_signals_and_6models.png"
    fig.savefig(f1, dpi=300)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Figure 2: Pure Zero-FT vs Hybrid (+S18 CE), Kappa Curve & Orthogonality
    # -----------------------------------------------------------------------
    fig2, axes2 = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=300)

    # Panel A: Kappa sweep (OOF Mean 298 vs Test Kept %) for Primary & Pure Zero-FT Hedge
    ax = axes2[0]
    kp = ens["primary_submission"]["kappa_sweep"]
    kh = ens["pure_zero_ft_branch"]["kappa_sweep"]
    ax.plot([r["test_kept_pct"] for r in kp], [r["oof_mean_298"] for r in kp], "o-", color="#1F77B4", lw=2.0, label="S20 Primary (Hybrid + 1 S18 CE)")
    ax.plot([r["test_kept_pct"] for r in kh], [r["oof_mean_298"] for r in kh], "s--", color="#2CA02C", lw=2.0, label="S20 Hedge (100% Pure Zero-FT)")
    ax.axvspan(54.5, 56.5, color="#1F77B4", alpha=0.10, label="Primary Gold Band (54.5-56.5%)")
    ax.scatter(
        [ens["primary_submission"]["forensics"]["kept_pct"]],
        [ens["primary_submission"]["l1_10f"]["mean_298"]],
        color="#D62728", s=90, zorder=5, label=f"Selected Primary ({ens['primary_submission']['forensics']['kept_pct']:.2f}%)",
    )
    ax.scatter(
        [ens["hedge_submission"]["forensics"]["kept_pct"]],
        [ens["hedge_submission"]["l1_10f"]["mean_298"]],
        color="#FF7F0E", s=90, marker="D", zorder=5, label=f"Selected Pure Hedge ({ens['hedge_submission']['forensics']['kept_pct']:.2f}%)",
    )
    ax.set_xlabel("Test Kept % (out of 596 papers)", fontsize=10)
    ax.set_ylabel("Clean 10-Fold Mean HarmonicDCG@298", fontsize=10)
    ax.set_title("A. Clean 10-Fold Cutoff Curve: Hybrid Primary vs Pure Zero-FT", fontsize=11, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")

    # Panel B: Orthogonality (Spearman r) & Clean 10-Fold AUC Ceiling Diagnosis
    ax2 = axes2[1]
    ortho = ens["orthogonality"]
    pairs = [
        "Pure Zero-FT\nvs S16H (0.6681)",
        "Pure Zero-FT\nvs S13H (0.6688)",
        "Pure Zero-FT\nvs S19H (0.6665)",
        "S20 Primary\nvs S16H (0.6681)",
        "S20 Primary\nvs S13H (0.6688)",
    ]
    rhos = [
        ortho["pure_zero_ft_vs_s16_066810"]["spearman_all_596"],
        ortho["pure_zero_ft_vs_s13_066876"]["spearman_all_596"],
        ortho["pure_zero_ft_vs_s19_066650"]["spearman_all_596"],
        ortho["primary_vs_s16_066810"]["spearman_all_596"],
        ortho["primary_vs_s13_066876"]["spearman_all_596"],
    ]
    diffs = [
        ortho["pure_zero_ft_vs_s16_066810"]["total_membership_diff"],
        ortho["pure_zero_ft_vs_s13_066876"]["total_membership_diff"],
        ortho["pure_zero_ft_vs_s19_066650"]["total_membership_diff"],
        ortho["primary_vs_s16_066810"]["total_membership_diff"],
        ortho["primary_vs_s13_066876"]["total_membership_diff"],
    ]
    colors = ["#2CA02C", "#2CA02C", "#2CA02C", "#1F77B4", "#1F77B4"]
    x2 = np.arange(len(pairs))
    bars = ax2.bar(x2, rhos, 0.55, color=colors)
    ax2.axhline(0.995, color="#D62728", ls="--", lw=1.1, label="Prior S18/S16 Plateau (r=0.995)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(pairs, fontsize=8.5)
    ax2.set_ylim(0.80, 1.02)
    ax2.set_ylabel("Test Spearman r (596 Papers)", fontsize=10)
    ax2.set_title("B. Genuine Test Orthogonality & Membership Diff", fontsize=11, fontweight="bold")
    for bar, df_n in zip(bars, diffs):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.006,
            f"r={bar.get_height():.3f}\n({df_n} diff)",
            ha="center", va="bottom", fontsize=8,
        )
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8.5, loc="lower right")

    fig2.suptitle("Session 20 Clean 10-Fold Ensemble, Cutoff Control & Orthogonality vs Historical Records", fontsize=12.5, fontweight="bold")
    fig2.tight_layout(rect=[0, 0, 1, 0.94])
    f2 = fig_dir / "fig2_session20_ensemble_orthogonality_and_ceiling.png"
    fig2.savefig(f2, dpi=300)
    plt.close(fig2)

    return [f1, f2]


if __name__ == "__main__":
    paths = generate_all_session20_figures()
    print("Generated figures:", [str(p) for p in paths])
