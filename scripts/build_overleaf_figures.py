"""Generate 4 publication-grade 300-DPI PNG figures for the CO3029 Overleaf LaTeX final report.

Includes full post-competition Public vs Private LB trajectory, shake-up correlation
diagnostic (L2_true rho=0.576 vs Public rho=0.192), per-venue AUC, orthogonality,
OOF error anatomy, and prior-shift calibration. Zero fabricated values, zero hardcoded paths.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from src.optimization.caruana_ensemble import (
    _compute_vy_expected_worth_for_sample,
    apply_per_venue_prior_shift_logit_adjustment,
)
from src.utils.config import load_config, resolve_project_root
from src.utils.io_cleaner import clean_dataframe, load_raw_datasets

NAVY = "#0B2545"
BLUE = "#2B6CB0"
TEAL = "#0F766E"
AMBER = "#D97706"
CRIMSON = "#B91C1C"
SLATE = "#64748B"
LIGHT_GRID = "#E2E8F0"
PALETTE_5 = ["#94A3B8", "#93C5FD", "#3B82F6", "#0D9488", "#0B2545"]


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9.8,
            "ytick.labelsize": 9.8,
            "legend.fontsize": 9.0,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


def _style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color=LIGHT_GRID, linestyle="--", linewidth=0.7, alpha=0.9)
    ax.set_axisbelow(True)


def build_fig1_eda_regime_shift(root: Path, out_dir: Path) -> None:
    cfg = load_config(root / "configs/session1.yaml")
    raw_tr, raw_te, _ = load_raw_datasets(cfg)
    tr_df = clean_dataframe(raw_tr, is_train=True, id_threshold=713)
    te_df = clean_dataframe(raw_te, is_train=False, id_threshold=713)
    lt_df = tr_df[tr_df["id"] < 713]
    ge_df = tr_df[tr_df["id"] >= 713]

    groups = [
        ("id < 713\n(n=713)", lt_df),
        ("id >= 713\n(n=1,781)", ge_df),
        ("CAV\n(n=657)", ge_df[ge_df["venue"] == "cav"]),
        ("KR\n(n=404)", ge_df[ge_df["venue"] == "kr"]),
        ("LICS\n(n=604)", ge_df[ge_df["venue"] == "lics"]),
        ("LPNMR\n(n=116)", ge_df[ge_df["venue"] == "lpnmr"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.08, 1.0]})

    x = np.arange(len(groups))
    bottom = np.zeros(len(groups))
    for lbl_idx, lbl in enumerate([1, 2, 3, 4, 5]):
        vals = np.array([100.0 * float((g["Label"] == lbl).mean()) for _, g in groups])
        ax1.bar(x, vals, bottom=bottom, width=0.58, color=PALETTE_5[lbl_idx], edgecolor="white", linewidth=0.6, label=f"Nhãn {lbl}")
        bottom += vals

    for i, (_, g) in enumerate(groups):
        wr = 100.0 * float((g["Label"] > 1).mean())
        ax1.text(i, 102.2, f"y>1:\n{wr:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=NAVY)

    ax1.axvline(1.5, color=SLATE, linestyle=":", linewidth=1.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels([g[0] for g in groups], fontsize=9.2)
    ax1.set_ylim(0, 120)
    ax1.set_ylabel("Tỷ lệ phân bố nhãn (%)")
    ax1.set_title("(a) Phân bố nhãn 1–5 và tỷ lệ bài đáng đọc (y > 1)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=5, frameon=False)
    _style_ax(ax1, "y")

    e2 = json.loads((root / "data/external/enrichment_audit.json").read_text(encoding="utf-8"))
    e3 = json.loads((root / "data/external/deep_enrichment_v3_audit.json").read_text(encoding="utf-8"))
    e4 = json.loads((root / "data/external/deep_scholarly_v4_audit.json").read_text(encoding="utf-8"))
    toc = pd.read_parquet(root / "data/external/dblp_official_tracks_v22.parquet")
    ge_ids = set(ge_df["id"].tolist())
    te_ids = set(te_df["id"].tolist())
    toc_ge = 100.0 * float(toc[toc["id"].isin(ge_ids)]["has_official_toc"].mean())
    toc_te = 100.0 * float(toc[toc["id"].isin(te_ids)]["has_official_toc"].mean())

    metrics_parity = [
        ("Hồ sơ tác giả (v3)", e3["parity_coverage"]["overall"]["has_author_profile"]["train_ge713"], e3["parity_coverage"]["overall"]["has_author_profile"]["test"]),
        ("Tóm tắt / TLDR (v2)", e2["train_ge713"]["has_abstract_or_tldr_pct"], e2["test"]["has_abstract_or_tldr_pct"]),
        ("Danh sách trích dẫn (v2)", e2["train_ge713"]["has_refs_pct"], e2["test"]["has_refs_pct"]),
        ("Từ khóa OpenAlex (v4)", e4["parity"]["has_keywords"]["train_ge713_pct"], e4["parity"]["has_keywords"]["test_pct"]),
        ("Phòng lab / Trường (v4)", e4["parity"]["has_institution"]["train_ge713_pct"], e4["parity"]["has_institution"]["test_pct"]),
        ("Tiêu đề tài liệu trích dẫn", e4["parity"]["has_cited_titles"]["train_ge713_pct"], e4["parity"]["has_cited_titles"]["test_pct"]),
        ("Mục lục chính thức TOC", toc_ge, toc_te),
    ]
    y_pos = np.arange(len(metrics_parity))
    tr_vals = [m[1] for m in metrics_parity]
    te_vals = [m[2] for m in metrics_parity]
    h = 0.36
    ax2.barh(y_pos - h / 2, tr_vals, height=h, color=BLUE, label="Train id>=713 (n=1,781)")
    ax2.barh(y_pos + h / 2, te_vals, height=h, color=TEAL, label="Test (n=596)")
    for i, (tr_v, te_v) in enumerate(zip(tr_vals, te_vals)):
        gap = abs(tr_v - te_v)
        ax2.text(max(tr_v, te_v) + 1.2, i, f"|Δ|={gap:.2f}pp", va="center", fontsize=8.8, color=NAVY, fontweight="bold")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([m[0] for m in metrics_parity], fontsize=9.4)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 122)
    ax2.set_xlabel("Độ phủ dữ liệu làm giàu đối xứng (%)")
    ax2.set_title("(b) Kiểm định đối xứng làm giàu Train vs Test (mọi |Δ| ≤ 2.4pp)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    _style_ax(ax2, "x")

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_eda_regime_shift.png", dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def build_fig2_public_private_shakeup(root: Path, out_dir: Path) -> None:
    """Upgraded 2-panel Public vs Private LB trajectory (S2->S27) and L2_true Shake-Up diagnostic."""
    pack = json.loads((root / "reports/report_evidence_pack.json").read_text(encoding="utf-8"))
    audit = pack["official_private_lb_audit"]
    ms = audit["milestones_41"]
    stats = audit["shakeup_statistics"]

    # Pick representative chronological milestones (1 per session, preferring primary/selected/notable)
    rep_names = [
        "S2 Hedge", "S4 Hedge", "S6 Hedge", "S8 Hedge", "S9 Primary",
        "S10 Primary", "S11 Primary", "S12.5 Hedge", "S13 Hedge",
        "S14 Hedge", "S14.5 Primary", "S15 Primary", "S16 Hedge",
        "S17 Primary", "S18 Primary", "S19 Primary", "S20 Primary",
        "S21 Primary", "S22 API", "S23 LD1", "S24 LD2",
        "S25 LD3", "S26 LD4", "S27 LD5",
    ]
    by_name = {m["session"]: m for m in ms}
    rep = [by_name[n] for n in rep_names]
    xs = np.arange(len(rep))
    pubs = np.array([m["pub"] for m in rep])
    prvs = np.array([m["priv"] for m in rep])
    short_lbl = [
        n.replace(" Primary", "P").replace(" Hedge", "H").replace(" LD", "\nLD").replace(" API", "\nAPI")
        for n in rep_names
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.6), gridspec_kw={"width_ratios": [1.45, 0.95]})

    # Left panel: Dual Public vs Private curves + shaded gap
    ax1.fill_between(xs, prvs, pubs, color="#CBD5E1", alpha=0.32, label=f"Chênh lệch Pub−Priv (TB +{stats['mean_gap_pub_minus_priv']:.4f})")
    ax1.plot(xs, pubs, color=BLUE, linewidth=2.0, marker="o", markersize=4.5, label="Public LB (298 bài)")
    ax1.plot(xs, prvs, color=TEAL, linewidth=2.1, marker="s", markersize=4.5, label="Private LB (298 bài)")

    # Highlight 3 selected slots + best unselected overall + best unselected 0-LLM + S25 dip
    idx_s13 = rep_names.index("S13 Hedge")
    idx_s14 = rep_names.index("S14 Hedge")
    idx_s16 = rep_names.index("S16 Hedge")
    idx_s18 = rep_names.index("S18 Primary")
    idx_s23 = rep_names.index("S23 LD1")
    idx_s25 = rep_names.index("S25 LD3")

    ax1.scatter([idx_s13], [prvs[idx_s13]], color=AMBER, edgecolor=NAVY, marker="*", s=230, zorder=6, label="Chốt #1 S13H (Hạng #18: 0.64226)")
    ax1.scatter([idx_s16], [prvs[idx_s16]], color=TEAL, edgecolor=NAVY, marker="*", s=210, zorder=6, label="Chốt #2 S16H (0-LLM: 0.63971)")
    ax1.scatter([idx_s23], [prvs[idx_s23]], color=BLUE, edgecolor=NAVY, marker="*", s=210, zorder=6, label="Chốt #3 S23 (0-LLM: 0.63549)")
    ax1.scatter([idx_s14, idx_s18], [prvs[idx_s14], prvs[idx_s18]], facecolors="none", edgecolors=NAVY, marker="D", s=72, linewidths=1.7, zorder=6, label="Đỉnh Private chưa chọn (S14H/S18P)")
    ax1.scatter([idx_s25], [prvs[idx_s25]], color=CRIMSON, marker="X", s=85, zorder=6)

    annots = [
        (idx_s13, pubs[idx_s13], "S13H Pub\n0.66876", (-26, 8), NAVY),
        (idx_s14, prvs[idx_s14], "S14H (4-LLM)\n0.64790", (-18, 12), NAVY),
        (idx_s16, prvs[idx_s16], "S16H\n0.63971", (-18, -26), TEAL),
        (idx_s18, prvs[idx_s18], "S18P (0-LLM)\n0.64335", (4, 11), NAVY),
        (idx_s23, pubs[idx_s23], "S23 Pub\n0.66842", (-24, 8), BLUE),
        (idx_s23, prvs[idx_s23], "S23 Priv\n0.63549", (-24, -25), BLUE),
        (idx_s25, prvs[idx_s25], "S25 SPECTER2\n0.62899", (-34, -23), CRIMSON),
    ]
    for xi, yi, txt, off, col in annots:
        ax1.annotate(
            txt, (xi, yi), xytext=off, textcoords="offset points",
            fontsize=7.9, fontweight="bold", color=col,
            arrowprops={"arrowstyle": "-", "color": SLATE, "lw": 0.7},
        )

    ax1.set_xticks(xs[::2])
    ax1.set_xticklabels([short_lbl[i] for i in xs[::2]], rotation=35, ha="right", fontsize=8.3)
    ax1.set_ylim(0.618, 0.677)
    ax1.set_ylabel("HarmonicDCG@298 (Public & Private LB)")
    ax1.set_title("(a) Quỹ đạo Public vs Private LB (S2 → S27, 89 lượt nộp, Hạng #18)")
    ax1.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.94, edgecolor=LIGHT_GRID, fontsize=7.6)
    _style_ax(ax1, "y")

    # Right panel: High-tier (Public >= 0.660) Generalization Correlation Proof
    corr_labels = [
        "CV L1\n(5x5 lặp)\n(n=22)",
        "Public LB\n(298 bài)\n(n=29)",
        "CV L2_true\n(tách tác giả)\n(n=17)",
    ]
    corr_vals = [
        float(stats["spearman_cv_l1_priv_n22"]),
        float(stats["spearman_high_tier_pub_priv"]),
        float(stats["spearman_cv_l2_true_priv_n17"]),
    ]
    colors_c = ["#94A3B8", AMBER, TEAL]
    x_c = np.arange(len(corr_labels))
    bars = ax2.bar(x_c, corr_vals, width=0.52, color=colors_c, edgecolor=NAVY, linewidth=0.9)

    for b, v in zip(bars, corr_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.018, f"ρ = {v:.4f}", ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=NAVY)

    ax2.annotate(
        "Gấp 3,0× Public LB\n(tổng quát hóa tác giả mới)",
        xy=(2, corr_vals[2]), xytext=(0.45, 0.56),
        fontsize=9.0, fontweight="bold", color=TEAL,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F0FDFA", "edgecolor": TEAL},
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.3},
    )
    ax2.text(
        0.50, 0.87,
        f"Tầng cao (Public ≥ 0.660, n=29)\nChênh lệch TB: +{stats['mean_gap_pub_minus_priv']:.4f} (±{stats['std_gap']:.4f})\nTương quan toàn cục (n=41): ρ = {stats['spearman_all_pub_priv']:.4f}",
        transform=ax2.transAxes, ha="center", va="top", fontsize=8.6, color=NAVY,
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )
    ax2.set_xticks(x_c)
    ax2.set_xticklabels(corr_labels, fontsize=9.4, fontweight="bold")
    ax2.set_ylim(0.0, 0.78)
    ax2.set_ylabel("Tương quan Spearman ρ với Private LB")
    ax2.set_title("(b) Kiểm định Shake-Up: L2_true dự báo Private tốt hơn 3×")
    _style_ax(ax2, "y")

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_s1_to_s27_trajectory.png", dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def build_fig3_orthogonality_and_venues(root: Path, out_dir: Path) -> None:
    pack = json.loads((root / "reports/report_evidence_pack.json").read_text(encoding="utf-8"))
    s23_c = pack["error_analysis_and_ablations"]["s23_component_metrics"]["strict10f_unified"]
    s23_m = pack["error_analysis_and_ablations"]["s23_component_metrics"]["mixed_unified_winner"]

    with np.load(root / "artifacts/session25_ld3/hedge.npz") as h, np.load(root / "artifacts/session23_ld1/oof_and_test_predictions_s23.npz") as z23:
        oof16 = h["reference"][:1781]
        y_ge = z23["y_ge"]
        v_ge = z23["venue_ge"]
        fzm_te = z23["force_zero_test"]
        s16_vauc = {v: float(roc_auc_score(y_ge[v_ge == v] > 1, oof16[v_ge == v, 0])) for v in ("cav", "kr", "lics", "lpnmr")}
        s16_all = float(roc_auc_score(y_ge > 1, oof16[:, 0]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.3), gridspec_kw={"width_ratios": [1.06, 1.0]})

    venues = ["CAV", "KR", "LICS", "LPNMR", "Tổng thể"]
    vkeys = ["cav", "kr", "lics", "lpnmr"]
    v_strict = [s23_c["venue_auc"][k] for k in vkeys] + [s23_c["auc"]]
    v_mixed = [s23_m["venue_auc"][k] for k in vkeys] + [s23_m["auc"]]
    v_s16h = [s16_vauc[k] for k in vkeys] + [s16_all]

    x = np.arange(len(venues))
    w = 0.25
    b1 = ax1.bar(x - w, v_strict, width=w, color="#94A3B8", label="S23 Strict 10-Fold")
    b2 = ax1.bar(x, v_mixed, width=w, color=TEAL, label="S23 Mixed Unified (Priv 0.63549)")
    b3 = ax1.bar(x + w, v_s16h, width=w, color=AMBER, label="S16 Hedge 0-LLM (Priv 0.63971)")

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.007, f"{val:.3f}", ha="center", va="bottom", fontsize=7.6, rotation=90, color=NAVY)

    ax1.set_xticks(x)
    ax1.set_xticklabels(venues, fontweight="bold")
    ax1.set_ylim(0.60, 1.04)
    ax1.set_ylabel("Binary ROC-AUC (y > 1)")
    ax1.set_title("(a) So sánh Binary AUC theo từng hội nghị (id >= 713)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.93, edgecolor=LIGHT_GRID, fontsize=8.4)
    _style_ax(ax1, "y")

    df23 = pd.read_csv(root / "submissions/archive/session23_ld1_066842.csv")
    df16 = pd.read_csv(root / "submissions/archive/session16_hedge_066810.csv")
    p23 = df23["priority"].to_numpy()
    p16 = df16["priority"].to_numpy()
    m_hdr = fzm_te.astype(bool)
    m_both = (p23 > 0) & (p16 > 0)
    m_s23_only = (p23 > 0) & (p16 == 0)
    m_s16_only = (p23 == 0) & (p16 > 0)
    m_drop = (p23 == 0) & (p16 == 0) & (~m_hdr)

    ax2.scatter(p23[m_both], p16[m_both], color=TEAL, alpha=0.68, s=26, label=f"Cùng giữ ({int(m_both.sum())})")
    ax2.scatter(p23[m_s23_only], p16[m_s23_only], color=BLUE, marker="^", s=46, edgecolor="white", linewidth=0.5, zorder=4, label=f"Chỉ S23 giữ ({int(m_s23_only.sum())})")
    ax2.scatter(p23[m_s16_only], p16[m_s16_only], color=AMBER, marker="v", s=46, edgecolor="white", linewidth=0.5, zorder=4, label=f"Chỉ S16H giữ ({int(m_s16_only.sum())})")
    ax2.scatter(p23[m_drop], p16[m_drop], color="#CBD5E1", s=24, alpha=0.8, label=f"Cùng loại ({int(m_drop.sum())})")
    ax2.scatter(p23[m_hdr], p16[m_hdr], color=CRIMSON, marker="X", s=68, zorder=5, label=f"Tiêu đề đầu mục = 0 ({int(m_hdr.sum())})")

    lim = max(p23.max(), p16.max()) * 1.05
    ax2.plot([0, lim], [0, lim], color=SLATE, linestyle="--", linewidth=0.9, alpha=0.7)
    r_all = float(spearmanr(p23, p16).statistic)
    r_sh = float(spearmanr(p23[m_both], p16[m_both]).statistic)
    ax2.text(
        0.04, 0.94,
        f"41 bài đảo biên trực giao\nSpearman (596): {r_all:.4f}\nSpearman (309 chung): {r_sh:.4f}",
        transform=ax2.transAxes, va="top", ha="left", fontsize=8.8, color=NAVY,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )
    ax2.set_xlim(-0.35, lim)
    ax2.set_ylim(-0.35, lim)
    ax2.set_xlabel("Điểm ưu tiên S23 LD1 (Pub 0.66842 | Priv 0.63549)")
    ax2.set_ylabel("Điểm ưu tiên S16 Hedge (Pub 0.66810 | Priv 0.63971)")
    ax2.set_title("(b) Tính trực giao giữa 2 nhánh 0-LLM tái lập (n = 596)")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.93, edgecolor=LIGHT_GRID, fontsize=8.3)
    _style_ax(ax2, "both")

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_final_pair_orthogonality_and_venues.png", dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def build_fig4_error_and_calibration(root: Path, out_dir: Path) -> None:
    with np.load(root / "artifacts/session23_ld1/oof_and_test_predictions_s23.npz") as z23:
        oof23 = z23["mixed_unified"]
        y_ge = z23["y_ge"]
        p_w = oof23[:, 0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.3), gridspec_kw={"width_ratios": [1.08, 1.0]})

    data_by_lbl = [p_w[y_ge == lbl] for lbl in [1, 2, 3, 4, 5]]
    bp = ax1.boxplot(
        data_by_lbl,
        positions=[1, 2, 3, 4, 5],
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "white", "linewidth": 1.8},
        whiskerprops={"color": SLATE, "linewidth": 1.1},
        capprops={"color": SLATE, "linewidth": 1.1},
    )
    for patch, col in zip(bp["boxes"], PALETTE_5):
        patch.set_facecolor(col)
        patch.set_alpha(0.86)
        patch.set_edgecolor(NAVY)

    rng = np.random.default_rng(42)
    fp_tail = p_w[(y_ge == 1) & (p_w > 0.85)]
    fn4_tail = p_w[(y_ge == 4) & (p_w < 0.45)]
    fn5_tail = p_w[(y_ge == 5) & (p_w < 0.55)]
    ax1.scatter(1 + rng.uniform(-0.14, 0.14, len(fp_tail)), fp_tail, color=CRIMSON, s=20, alpha=0.85, zorder=5, label=f"Đuôi FP tự tin cao (y=1, P>0.85: n={len(fp_tail)})")
    ax1.scatter(4 + rng.uniform(-0.14, 0.14, len(fn4_tail)), fn4_tail, color=AMBER, marker="v", s=26, alpha=0.9, zorder=5, label=f"Đuôi FN giá trị cao (y=4, P<0.45: n={len(fn4_tail)})")
    ax1.scatter(5 + rng.uniform(-0.14, 0.14, len(fn5_tail)), fn5_tail, color=AMBER, marker="v", s=26, alpha=0.9, zorder=5)

    ax1.axhline(0.50, color=SLATE, linestyle="--", linewidth=0.9)
    ax1.set_xticks([1, 2, 3, 4, 5])
    ax1.set_xticklabels([f"Nhãn {i}\n(n={int((y_ge==i).sum())})" for i in [1, 2, 3, 4, 5]])
    ax1.set_ylim(-0.02, 1.04)
    ax1.set_ylabel("Xác suất dự đoán P(y > 1) ngoài mẫu (OOF)")
    ax1.set_title("(a) Giải phẫu sai số OOF của S23 theo nhãn thực")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.93, edgecolor=LIGHT_GRID, fontsize=8.3)
    _style_ax(ax1, "y")

    cfg = load_config(root / "configs/session16_dm.yaml")
    raw_tr, raw_te, _ = load_raw_datasets(cfg)
    tr_df = clean_dataframe(raw_tr, is_train=True, id_threshold=713)
    te_df = clean_dataframe(raw_te, is_train=False, id_threshold=713)
    ge_df = tr_df[tr_df["id"] >= 713].reset_index(drop=True)
    v_ge = ge_df["venue"].astype(str).to_numpy()
    yr_ge = ge_df["year"].to_numpy()
    v_te = te_df["venue"].astype(str).to_numpy()
    yr_te = te_df["year"].to_numpy()

    _, targets = _compute_vy_expected_worth_for_sample(v_ge, yr_ge, ge_df["Label"].to_numpy() > 1, v_te, yr_te, ("cav", "kr", "lics", "lpnmr"))
    s16_sum = json.loads((root / "artifacts/session16_dm/ensemble_summary.json").read_text(encoding="utf-8"))
    delta = s16_sum["per_venue_alpha_ablation"]["hedge"]["selected_delta_by_venue"]
    with np.load(root / "artifacts/session25_ld3/hedge.npz") as h:
        c_raw = h["reference"][-596:, 2:]
    c_aln = apply_per_venue_prior_shift_logit_adjustment(c_raw, v_te, delta)

    vkeys = ["cav", "kr", "lics", "lpnmr"]
    vlabels = ["CAV\n(n=221)", "KR\n(n=151)", "LICS\n(n=187)", "LPNMR\n(n=37)"]
    t_pct = [100.0 * targets[k] for k in vkeys]
    r_pct = [100.0 * float((1.0 - c_raw[v_te == k, 0]).mean()) for k in vkeys]
    a_pct = [100.0 * float((1.0 - c_aln[v_te == k, 0]).mean()) for k in vkeys]

    x = np.arange(len(vkeys))
    w = 0.25
    ax2.bar(x - w, t_pct, width=w, color=NAVY, label="Kỳ vọng (venue, year) từ Train")
    ax2.bar(x, r_pct, width=w, color="#94A3B8", label="Dự đoán gốc chưa căn chỉnh")
    ax2.bar(x + w, a_pct, width=w, color=TEAL, label="Sau căn chỉnh co cụm (α=0.50)")

    for i in range(len(vkeys)):
        drift = a_pct[i] - t_pct[i]
        ax2.text(i + w, a_pct[i] + 1.4, f"{drift:+.2f}pp", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=TEAL)
        ax2.text(i - w, t_pct[i] + 1.4, f"{t_pct[i]:.1f}%", ha="center", va="bottom", fontsize=7.8, color=NAVY)

    ax2.set_xticks(x)
    ax2.set_xticklabels(vlabels, fontweight="bold")
    ax2.set_ylim(0, 104)
    ax2.set_ylabel("Tỷ lệ kỳ vọng bài đáng đọc trên Test (%)")
    ax2.set_title("(b) Kiểm soát dịch chuyển tiên nghiệm theo hội nghị (max |Δ| = 0.79pp)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.93, edgecolor=LIGHT_GRID, fontsize=8.3)
    _style_ax(ax2, "y")

    fig.tight_layout()
    fig.savefig(out_dir / "fig4_error_analysis_and_calibration.png", dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def main() -> None:
    _configure_style()
    root = resolve_project_root()
    overleaf_dir = root / "reports/overleaf"
    fig_dir = overleaf_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    logo_src = root / "reports/hcmut.png"
    if not logo_src.exists():
        logo_src = root / "hcmut.png"
    shutil.copy2(logo_src, overleaf_dir / "hcmut.png")

    build_fig1_eda_regime_shift(root, fig_dir)
    build_fig2_public_private_shakeup(root, fig_dir)
    build_fig3_orthogonality_and_venues(root, fig_dir)
    build_fig4_error_and_calibration(root, fig_dir)

    from PIL import Image
    for p in sorted(fig_dir.glob("*.png")):
        with Image.open(p) as im:
            print(f"Generated {p.relative_to(root)} | {im.size[0]}x{im.size[1]}px | dpi={im.info.get('dpi')} | {p.stat().st_size / 1024:.1f} KB")
    print(f"Logo intact -> {(overleaf_dir / 'hcmut.png').relative_to(root)}")


if __name__ == "__main__":
    main()
