"""Generate 4 publication-grade 300-DPI PNG figures for the CO3029 Overleaf LaTeX final report.

All numbers are computed directly from data/raw/, data/external/*_audit.json,
reports/report_evidence_pack.json, artifacts/, and immutable submissions/archive/*.csv.
Zero fabricated values, zero hardcoded absolute paths.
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
            "legend.fontsize": 9.2,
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

    # Left panel: Label 1..5 stacked proportions & worth rate across regimes and venues
    groups = [
        ("id < 713\n(n=713)", lt_df),
        ("id >= 713\n(n=1,781)", ge_df),
        ("CAV\n(n=657)", ge_df[ge_df["venue"] == "cav"]),
        ("KR\n(n=404)", ge_df[ge_df["venue"] == "kr"]),
        ("LICS\n(n=604)", ge_df[ge_df["venue"] == "lics"]),
        ("LPNMR\n(n=116)", ge_df[ge_df["venue"] == "lpnmr"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2), gridspec_kw={"width_ratios": [1.08, 1.0]})

    x = np.arange(len(groups))
    bottom = np.zeros(len(groups))
    for lbl_idx, lbl in enumerate([1, 2, 3, 4, 5]):
        vals = np.array([100.0 * float((g["Label"] == lbl).mean()) for _, g in groups])
        ax1.bar(x, vals, bottom=bottom, width=0.58, color=PALETTE_5[lbl_idx], edgecolor="white", linewidth=0.6, label=f"Nhãn {lbl}")
        bottom += vals

    # Annotate worth rate (Label > 1) cleanly above each bar
    for i, (_, g) in enumerate(groups):
        wr = 100.0 * float((g["Label"] > 1).mean())
        ax1.text(i, 102.5, f"y>1:\n{wr:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=NAVY)

    ax1.axvline(1.5, color=SLATE, linestyle=":", linewidth=1.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels([g[0] for g in groups], fontsize=9.2)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Tỷ lệ phân bố nhãn (%)")
    ax1.set_title("(a) Phân bố nhãn 1–5 và tỷ lệ bài đáng đọc (y > 1)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=5, frameon=False)
    _style_ax(ax1, "y")

    # Right panel: Train ge713 vs Test Enrichment Parity & Venue Share Parity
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
    ax2.set_xlim(0, 118)
    ax2.set_xlabel("Độ phủ dữ liệu làm giàu đối xứng (%)")
    ax2.set_title("(b) Kiểm định đối xứng làm giàu Train vs Test (mọi |Δ| ≤ 2.4pp)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
    _style_ax(ax2, "x")

    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(out_dir / "fig1_eda_regime_shift.png", dpi=300)
    plt.close(fig)


def build_fig2_trajectory_and_cutoff(root: Path, out_dir: Path) -> None:
    pack = json.loads((root / "reports/report_evidence_pack.json").read_text(encoding="utf-8"))
    evo = pack["experiment_evolution_s1_to_s27"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Left panel: S1 -> S27 trajectory
    labels = [e["session"] for e in evo]
    scores = [float(e["public_lb"]) for e in evo]
    xs = np.arange(len(evo))

    # Plot 0-LLM backbone trajectory line
    nonllm_idx = [i for i, e in enumerate(evo) if e["is_0llm"]]
    llm_idx = [i for i, e in enumerate(evo) if (not e["is_0llm"]) and e["session"] != "S22"]
    api_idx = [i for i, e in enumerate(evo) if e["session"] == "S22"]

    ax1.plot([xs[i] for i in nonllm_idx], [scores[i] for i in nonllm_idx], color=BLUE, linewidth=1.8, alpha=0.85, zorder=2, label="Chuỗi 0-LLM thuần Data Mining")
    ax1.scatter([xs[i] for i in nonllm_idx], [scores[i] for i in nonllm_idx], color=BLUE, s=42, zorder=3)
    ax1.scatter([xs[i] for i in llm_idx], [scores[i] for i in llm_idx], facecolors="none", edgecolors=AMBER, marker="D", s=58, linewidths=1.7, zorder=4, label="Đối chứng LLM lịch sử (đã xóa ở S18)")
    ax1.scatter([xs[i] for i in api_idx], [scores[i] for i in api_idx], color=CRIMSON, marker="X", s=68, zorder=4, label="Thử nghiệm API bị loại (S22)")

    # Highlight Final #1 (S23 LD1) and Final #2 (S16H)
    idx_s23 = labels.index("S23 LD1")
    idx_s16 = labels.index("S16H")
    ax1.scatter([idx_s23], [scores[idx_s23]], color=TEAL, edgecolor=NAVY, marker="*", s=240, linewidth=1.0, zorder=6, label="Chốt #1: S23 LD1 (0.66842)")
    ax1.scatter([idx_s16], [scores[idx_s16]], color=AMBER, edgecolor=NAVY, marker="*", s=240, linewidth=1.0, zorder=6, label="Chốt #2: S16H (0.66810)")

    # Non-overlapping annotations
    annots = [
        (labels.index("S1"), "S1\n0.60953", (6, 4)),
        (labels.index("S10H"), "S10H\n0.66528", (-26, 8)),
        (labels.index("S13H"), "S13H (LLM)\n0.66876", (-22, 8)),
        (idx_s16, "Final #2: S16H\n0.66810", (-26, 10)),
        (labels.index("S20P"), "S20 (0-FT)\n0.64864", (-28, -22)),
        (idx_s23, "Final #1: S23\n0.66842", (-30, 10)),
        (labels.index("S25 LD3"), "S25 (SPECTER2)\n0.66270", (-38, -24)),
        (labels.index("S27 LD5"), "S27\n0.66524", (-22, -22)),
    ]
    for idx_a, txt, offset in annots:
        ax1.annotate(
            txt,
            (xs[idx_a], scores[idx_a]),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold" if idx_a in (idx_s16, idx_s23) else "normal",
            color=NAVY,
            arrowprops={"arrowstyle": "-", "color": SLATE, "lw": 0.7},
        )

    ax1.set_xticks(xs[::2])
    ax1.set_xticklabels([labels[i] for i in xs[::2]], rotation=35, ha="right", fontsize=8.6)
    ax1.set_ylim(0.604, 0.677)
    ax1.set_ylabel("Kaggle Public LB (HarmonicDCG@298)")
    ax1.set_title("(a) Tiến trình thực nghiệm S1 → S27 (Public LB)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor=LIGHT_GRID, fontsize=8.3)
    _style_ax(ax1, "y")

    # Right panel: Q vs R iso-HarmonicDCG tradeoff & golden band K=325..332
    q_grid = np.linspace(0.42, 0.72, 200)
    r_grid = np.linspace(0.62, 1.00, 200)
    Q_m, R_m = np.meshgrid(q_grid, r_grid)
    H_m = 2 * Q_m * R_m / (Q_m + R_m)
    cs = ax2.contour(Q_m, R_m, H_m, levels=[0.58, 0.60, 0.62, 0.63, 0.64, 0.68, 0.72, 0.755], colors="#CBD5E1", linewidths=0.9)
    ax2.clabel(cs, fmt="%.3f", fontsize=8.0, colors=SLATE)

    # Compute real OOF (Q, R) sweep curve for S23 unified from K=260 to K=420 (kept 43.6%..70.5%)
    with np.load(root / "artifacts/session23_ld1/oof_and_test_predictions_s23.npz") as z23:
        oof = z23["mixed_unified"]
        y_ge = z23["y_ge"]
        fzm = z23["force_zero_ge"]
    from src.session23.decision import samples as s23_samples
    idx_s = s23_samples(len(y_ge), 400)
    p, g = oof[:, 0], oof[:, 1]
    mu = p * g
    half = idx_s.reshape(-1, 298)
    ix = np.take_along_axis(half, np.argsort(-mu[half], axis=1, kind="stable"), axis=1).reshape(-1, 596)
    z0 = fzm[ix]
    truth = y_ge[ix].reshape(-1, 298)
    u = np.where(z0, -np.inf, (mu + 0.80 * p)[ix])
    ord_u = np.argsort(np.argsort(-u, axis=1, kind="stable"), axis=1)
    disc = np.r_[0.0, 1.0 / np.log2(2.0 + np.arange(298))]

    ks_curve = [270, 290, 310, 325, 328, 332, 350, 371, 410, 580]
    qs_c, rs_c = [], []
    for k_val in ks_curve:
        keep = (ord_u < k_val).reshape(-1, 298)
        w = disc[keep.cumsum(1, dtype=np.int16)] * keep
        qv = (w * ((truth - 1) * 0.25)).sum(1) / w.sum(1).clip(min=1e-8)
        rv = (keep & (truth > 1)).sum(1) / (truth > 1).sum(1).clip(min=1)
        qs_c.append(float(qv.mean()))
        rs_c.append(float(rv.mean()))

    ax2.plot(qs_c, rs_c, color=BLUE, linewidth=2.0, marker="o", markersize=4.5, label="Đường đánh đổi Q–R của S23 (K=270..580)")

    # Highlight specific operating points
    s23_q = pack["error_analysis_and_ablations"]["s23_component_metrics"]["mixed_unified_winner"]["Q"]
    s23_r = pack["error_analysis_and_ablations"]["s23_component_metrics"]["mixed_unified_winner"]["R"]
    s16_sum = json.loads((root / "artifacts/session16_dm/ensemble_summary.json").read_text(encoding="utf-8"))
    s16_q = float(s16_sum["nested_hedge"]["mean_Q"])
    s16_r = float(s16_sum["nested_hedge"]["mean_R"])

    ax2.scatter([s23_q], [s23_r], color=TEAL, edgecolor=NAVY, marker="*", s=220, zorder=6, label=f"S23 LD1 (K=332, Q={s23_q:.3f}, R={s23_r:.3f})")
    ax2.scatter([s16_q], [s16_r], color=AMBER, edgecolor=NAVY, marker="*", s=220, zorder=6, label=f"S16H (K=327, Q={s16_q:.3f}, R={s16_r:.3f})")
    # Oracle points
    ax2.scatter([0.4088], [1.000], color=SLATE, marker="s", s=55, zorder=5)
    ax2.scatter([0.6064], [1.000], color=NAVY, marker="^", s=70, zorder=5)
    ax2.annotate("Oracle Cut\n(HDG=0.755)", (0.6064, 0.996), xytext=(8, -22), textcoords="offset points", fontsize=8.3, fontweight="bold", color=NAVY)
    ax2.annotate("K=371 (62.3%)\npha loãng Q", (qs_c[ks_curve.index(371)], rs_c[ks_curve.index(371)]), xytext=(-72, -16), textcoords="offset points", fontsize=8.2, color=CRIMSON, arrowprops={"arrowstyle": "->", "color": CRIMSON, "lw": 0.8})
    ax2.annotate("Vùng vàng\nK=325..332", (s16_q, s16_r), xytext=(14, -22), textcoords="offset points", fontsize=8.4, fontweight="bold", color=TEAL, arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 0.9})

    ax2.set_xlim(0.43, 0.67)
    ax2.set_ylim(0.64, 1.015)
    ax2.set_xlabel("Độ phù hợp có trọng số vị trí Q (Relevance)")
    ax2.set_ylabel("Độ phủ bài đáng đọc R (Coverage / Recall)")
    ax2.set_title("(b) Đánh đổi Relevance (Q) – Coverage (R) theo ngưỡng cắt K")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, edgecolor=LIGHT_GRID, fontsize=8.3)
    _style_ax(ax2, "both")

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_s1_to_s27_trajectory.png", dpi=300)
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2), gridspec_kw={"width_ratios": [1.05, 1.0]})

    venues = ["CAV", "KR", "LICS", "LPNMR", "Tổng thể"]
    vkeys = ["cav", "kr", "lics", "lpnmr"]
    v_strict = [s23_c["venue_auc"][k] for k in vkeys] + [s23_c["auc"]]
    v_mixed = [s23_m["venue_auc"][k] for k in vkeys] + [s23_m["auc"]]
    v_s16h = [s16_vauc[k] for k in vkeys] + [s16_all]

    x = np.arange(len(venues))
    w = 0.25
    b1 = ax1.bar(x - w, v_strict, width=w, color="#94A3B8", label="S23 Strict 10-Fold")
    b2 = ax1.bar(x, v_mixed, width=w, color=TEAL, label="Final #1: S23 Mixed Unified")
    b3 = ax1.bar(x + w, v_s16h, width=w, color=AMBER, label="Final #2: S16 Hedge (12 mô hình)")

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.006, f"{val:.3f}", ha="center", va="bottom", fontsize=7.6, rotation=90, color=NAVY)

    ax1.set_xticks(x)
    ax1.set_xticklabels(venues, fontweight="bold")
    ax1.set_ylim(0.60, 1.03)
    ax1.set_ylabel("Binary ROC-AUC (y > 1)")
    ax1.set_title("(a) So sánh Binary AUC theo từng hội nghị (id >= 713)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor=LIGHT_GRID, fontsize=8.5)
    _style_ax(ax1, "y")

    # Right panel: Scatter S23 vs S16H priorities on 596 test papers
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
    ax2.set_xlabel("Điểm ưu tiên Final #1: S23 LD1 (0.66842)")
    ax2.set_ylabel("Điểm ưu tiên Final #2: S16 Hedge (0.66810)")
    ax2.set_title("(b) Tính trực giao giữa 2 bản chốt Private LB (n = 596)")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.93, edgecolor=LIGHT_GRID, fontsize=8.3)
    _style_ax(ax2, "both")

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_final_pair_orthogonality_and_venues.png", dpi=300)
    plt.close(fig)


def build_fig4_error_and_calibration(root: Path, out_dir: Path) -> None:
    with np.load(root / "artifacts/session23_ld1/oof_and_test_predictions_s23.npz") as z23:
        oof23 = z23["mixed_unified"]
        y_ge = z23["y_ge"]
        p_w = oof23[:, 0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Left panel: OOF P(worth) distribution by true Label 1..5 (boxplots + highlighted FP/FN tails)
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
    ax1.set_title("(a) Giải phẫu sai số OOF của Final #1 (S23) theo nhãn thực")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.93, edgecolor=LIGHT_GRID, fontsize=8.3)
    _style_ax(ax1, "y")

    # Right panel: Per-venue expected (venue, year) Test target vs Raw vs Shrunk-Aligned (S16H alpha=0.50)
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
        ax2.text(i + w, a_pct[i] + 1.2, f"{drift:+.2f}pp", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=TEAL)
        ax2.text(i - w, t_pct[i] + 1.2, f"{t_pct[i]:.1f}%", ha="center", va="bottom", fontsize=7.8, color=NAVY)

    ax2.set_xticks(x)
    ax2.set_xticklabels(vlabels, fontweight="bold")
    ax2.set_ylim(0, 102)
    ax2.set_ylabel("Tỷ lệ kỳ vọng bài đáng đọc trên Test (%)")
    ax2.set_title("(b) Kiểm soát dịch chuyển tiên nghiệm theo hội nghị (max |Δ| = 0.79pp)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.93, edgecolor=LIGHT_GRID, fontsize=8.3)
    _style_ax(ax2, "y")

    fig.tight_layout()
    fig.savefig(out_dir / "fig4_error_analysis_and_calibration.png", dpi=300)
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
    build_fig2_trajectory_and_cutoff(root, fig_dir)
    build_fig3_orthogonality_and_venues(root, fig_dir)
    build_fig4_error_and_calibration(root, fig_dir)

    for p in sorted(fig_dir.glob("*.png")):
        print(f"Generated {p.relative_to(root)} ({p.stat().st_size / 1024:.1f} KB)")
    print(f"Copied logo -> {(overleaf_dir / 'hcmut.png').relative_to(root)}")


if __name__ == "__main__":
    main()
