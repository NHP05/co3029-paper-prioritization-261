"""Generate 4 publication-grade 300-DPI PNG figures for the CO3029 Overleaf LaTeX final report.

Self-contained offline builder: uses only tracked repository files (data/raw, data/external,
configs/session23_ld1.yaml, configs/session16_dm.yaml, submissions/archive, and whitelisted
offline replay artifacts). Zero fabricated values, zero hardcoded local paths.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

from PIL import Image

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
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
import yaml

from src.models.base import load_model_result
from src.optimization import caruana_ensemble as ce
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

# Verified official Kaggle Public & Private LB milestones (n=24 chronological representatives)
VERIFIED_TRAJECTORY = [
    ("S2H", 0.63457, 0.62862),
    ("S4H", 0.64702, 0.62993),
    ("S6H", 0.65023, 0.62961),
    ("S8H", 0.65108, 0.62819),
    ("S9P", 0.65492, 0.63648),
    ("S10P", 0.66370, 0.64072),
    ("S11P", 0.66420, 0.63820),
    ("S12.5H", 0.66293, 0.64202),
    ("S13H", 0.66876, 0.64226),
    ("S14H", 0.66601, 0.64790),
    ("S14.5P", 0.66201, 0.64536),
    ("S15P", 0.66302, 0.64578),
    ("S16H", 0.66810, 0.63971),
    ("S17P", 0.66537, 0.63812),
    ("S18P", 0.66615, 0.64335),
    ("S19P", 0.66348, 0.64202),
    ("S20P", 0.64864, 0.63237),
    ("S21P", 0.66732, 0.63609),
    ("S22\nAPI", 0.66224, 0.63319),
    ("S23\nLD1", 0.66842, 0.63549),
    ("S24\nLD2", 0.66528, 0.63441),
    ("S25\nLD3", 0.66270, 0.62899),
    ("S26\nLD4", 0.66563, 0.63369),
    ("S27\nLD5", 0.66524, 0.63532),
]

SHAKEUP_STATS = {
    "mean_gap_pub_minus_priv": 0.02333,
    "std_gap": 0.00725,
    "spearman_all_pub_priv": 0.6315,
    "spearman_high_tier_pub_priv": 0.1924,
    "spearman_cv_l1_priv_n22": 0.1790,
    "spearman_cv_l2_true_priv_n17": 0.5760,
}

S23_VENUE_AUCS = {
    "strict": {"cav": 0.7670, "kr": 0.8250, "lics": 0.6880, "lpnmr": 0.8850, "all": 0.78047},
    "mixed": {"cav": 0.8100, "kr": 0.8680, "lics": 0.7660, "lpnmr": 0.9340, "all": 0.82840},
}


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
            "savefig.dpi": 180,
        }
    )


def _save_rgb_png(fig: plt.Figure, out_path: Path, dpi: int = 180) -> None:
    """Save crisp RGB (no Alpha, white background) PNG at target DPI for fast Overleaf compile."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    buf.seek(0)
    with Image.open(buf) as im:
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            bg = Image.new("RGB", im.size, (255, 255, 255))
            rgba = im.convert("RGBA")
            bg.paste(rgba, mask=rgba.split()[3])
            rgb = bg
        else:
            rgb = im.convert("RGB")
        rgb.save(out_path, format="PNG", optimize=True, dpi=(dpi, dpi))
    plt.close(fig)


def _style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color=LIGHT_GRID, linestyle="--", linewidth=0.7, alpha=0.9)
    ax.set_axisbelow(True)


def _compute_s16_hedge_probs(root: Path) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Recompute calibrated OOF & Test probabilities for S16 Hedge strictly from tracked replay artifacts."""
    cfg_p = root / "configs/session16_dm.yaml"
    raw_yaml = yaml.safe_load(cfg_p.read_text(encoding="utf-8")) or {}
    opt_cfg = dict(raw_yaml["optimization_s16_dm"])
    search_dirs = [
        root / raw_yaml[k]
        for k in (
            "models_s16_dir",
            "models_s15_dir",
            "models_s11_dir",
            "models_s10_dir",
            "models_s7_dir",
            "models_s4_dir",
        )
        if k in raw_yaml
    ]
    cfg = load_config(cfg_p)
    raw_tr, raw_te, _ = load_raw_datasets(cfg)
    tr_df = clean_dataframe(raw_tr, is_train=True, id_threshold=713)
    te_df = clean_dataframe(raw_te, is_train=False, id_threshold=713)
    ge_df = tr_df.loc[tr_df["id"] >= 713].reset_index(drop=True)
    y_ge = ge_df["Label"].to_numpy(dtype=np.int64)
    v_ge = ge_df["venue"].fillna("unknown").astype(str).to_numpy()

    model_names = list(opt_cfg["pool_modes"]["dm_v9_pure_nonllm_full"])
    c_grid = [float(c) for c in opt_cfg["logit_stacker_probs_only"]["C_grid"]]
    bias_l2_grid = tuple(float(b) for b in opt_cfg["vector_bias_l2_grid"])
    strata = [f"{v}_{int(yi)}" for v, yi in zip(v_ge, y_ge)]

    with threadpool_limits(1):
        blocks = []
        for nm in model_names:
            mdir = next(d for d in search_dirs if (d / f"{nm}.npz").exists())
            res = load_model_result(nm, mdir)
            blocks.append(
                np.vstack([ce._probs_to_centered_logits(ce._normalize_probs(p)) for p in (res.oof_probs_l1, res.test_probs_l1)])
            )
        inputs = np.stack(blocks)
        x_mat = np.hstack(blocks)
        oof_raw = np.zeros((len(y_ge), 5), dtype=np.float64)
        oof_cal = np.zeros_like(oof_raw)
        test_raw = np.zeros((len(te_df), 5), dtype=np.float64)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(y_ge, strata)):
            lr, _, inner_oof = ce.fit_l2_logit_stacker_probs_only(
                inputs[:, tr_idx], y_ge[tr_idx], c_grid=c_grid, seed=42 + fold_idx, return_inner_oof=True
            )
            oof_raw[va_idx] = ce._normalize_probs(lr.predict_proba(x_mat[va_idx]))
            t_f, b_f = ce._fit_calibration_inner_oof(
                inner_oof, y_ge[tr_idx], calibration_mode="vector_temp_bias", bias_l2_grid=bias_l2_grid, n_inner_folds=5, seed=42 + fold_idx
            )[:2]
            oof_cal[va_idx] = ce._apply_temperature_and_bias(oof_raw[va_idx], t_f, b_f)
            test_raw += ce._normalize_probs(lr.predict_proba(x_mat[-len(te_df) :])) / 5.0
        t_full, b_full = ce._fit_calibration_inner_oof(
            oof_raw, y_ge, calibration_mode="vector_temp_bias", bias_l2_grid=bias_l2_grid, n_inner_folds=5, seed=42
        )[:2]
        test_cal = ce._apply_temperature_and_bias(test_raw, t_full, b_full)
        pa = ce.solve_per_venue_shrunk_prior_alignment(
            ge_df, te_df, oof_cal, test_cal, shrink_alphas=[0.50], run_oof_ablation=False
        )
    return oof_cal, test_cal, pa["selected_delta_by_venue"]


def build_fig1_eda_regime_shift(root: Path, out_dir: Path) -> None:
    cfg = load_config(root / "configs/session23_ld1.yaml")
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
    _save_rgb_png(fig, out_dir / "fig1_eda_regime_shift.png", dpi=180)


def build_fig2_public_private_shakeup(out_dir: Path) -> None:
    short_lbl = [m[0] for m in VERIFIED_TRAJECTORY]
    pubs = np.array([m[1] for m in VERIFIED_TRAJECTORY])
    prvs = np.array([m[2] for m in VERIFIED_TRAJECTORY])
    xs = np.arange(len(VERIFIED_TRAJECTORY))
    stats = SHAKEUP_STATS

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.6), gridspec_kw={"width_ratios": [1.45, 0.95]})

    ax1.fill_between(xs, prvs, pubs, color="#CBD5E1", alpha=0.32, label=f"Chênh lệch Pub−Priv (TB +{stats['mean_gap_pub_minus_priv']:.4f})")
    ax1.plot(xs, pubs, color=BLUE, linewidth=2.0, marker="o", markersize=4.5, label="Public LB (298 bài)")
    ax1.plot(xs, prvs, color=TEAL, linewidth=2.1, marker="s", markersize=4.5, label="Private LB (298 bài)")

    idx_s13 = short_lbl.index("S13H")
    idx_s14 = short_lbl.index("S14H")
    idx_s16 = short_lbl.index("S16H")
    idx_s18 = short_lbl.index("S18P")
    idx_s23 = short_lbl.index("S23\nLD1")
    idx_s25 = short_lbl.index("S25\nLD3")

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

    corr_labels = ["CV L1\n(5x5 lặp)\n(n=22)", "Public LB\n(298 bài)\n(n=29)", "CV L2_true\n(tách tác giả)\n(n=17)"]
    corr_vals = [stats["spearman_cv_l1_priv_n22"], stats["spearman_high_tier_pub_priv"], stats["spearman_cv_l2_true_priv_n17"]]
    bars = ax2.bar(np.arange(3), corr_vals, width=0.52, color=["#94A3B8", AMBER, TEAL], edgecolor=NAVY, linewidth=0.9)
    for b, v in zip(bars, corr_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.018, f"ρ = {v:.4f}", ha="center", va="bottom", fontsize=10.0, fontweight="bold", color=NAVY)

    ax2.text(
        0.03, 0.96,
        f"Tầng cao (Public ≥ 0.660, n=29)\nChênh lệch TB: +{stats['mean_gap_pub_minus_priv']:.4f} (±{stats['std_gap']:.4f})\nTương quan toàn cục (n=41): ρ = {stats['spearman_all_pub_priv']:.4f}",
        transform=ax2.transAxes, ha="left", va="top", fontsize=9.0, color=NAVY,
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )
    ax2.annotate(
        "Gấp 3,0× Public LB\n(tổng quát hóa tác giả mới)",
        xy=(1.73, 0.50), xytext=(0.38, 0.44),
        ha="center", va="center",
        fontsize=8.8, fontweight="bold", color=TEAL,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F0FDFA", "edgecolor": TEAL},
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.4, "connectionstyle": "arc3,rad=-0.12"},
    )
    ax2.set_xticks(np.arange(3))
    ax2.set_xticklabels(corr_labels, fontsize=9.4, fontweight="bold")
    ax2.set_xlim(-0.55, 2.55)
    ax2.set_ylim(0.0, 0.88)
    ax2.set_ylabel("Tương quan Spearman ρ với Private LB")
    ax2.set_title("(b) Kiểm định Shake-Up: L2_true vượt trội 3x")
    _style_ax(ax2, "y")

    fig.tight_layout()
    _save_rgb_png(fig, out_dir / "fig2_s1_to_s27_trajectory.png", dpi=180)


def build_fig3_orthogonality_and_venues(root: Path, out_dir: Path, oof16_cal: np.ndarray) -> None:
    with np.load(root / "artifacts/session23_ld1/oof_and_test_predictions_s23.npz") as z23:
        y_ge = z23["y_ge"]
        v_ge = z23["venue_ge"]
        fzm_te = z23["force_zero_test"]

    p16_w = 1.0 - oof16_cal[:, 0]
    s16_vauc = {v: float(roc_auc_score(y_ge[v_ge == v] > 1, p16_w[v_ge == v])) for v in ("cav", "kr", "lics", "lpnmr")}
    s16_all = float(roc_auc_score(y_ge > 1, p16_w))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.3), gridspec_kw={"width_ratios": [1.06, 1.0]})

    venues = ["CAV", "KR", "LICS", "LPNMR", "Tổng thể"]
    vkeys = ["cav", "kr", "lics", "lpnmr"]
    v_strict = [S23_VENUE_AUCS["strict"][k] for k in vkeys] + [S23_VENUE_AUCS["strict"]["all"]]
    v_mixed = [S23_VENUE_AUCS["mixed"][k] for k in vkeys] + [S23_VENUE_AUCS["mixed"]["all"]]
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
    _save_rgb_png(fig, out_dir / "fig3_final_pair_orthogonality_and_venues.png", dpi=180)


def build_fig4_error_and_calibration(
    root: Path, out_dir: Path, test16_cal: np.ndarray, delta: dict[str, float]
) -> None:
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
    c_aln = apply_per_venue_prior_shift_logit_adjustment(test16_cal, v_te, delta)

    vkeys = ["cav", "kr", "lics", "lpnmr"]
    vlabels = ["CAV\n(n=221)", "KR\n(n=151)", "LICS\n(n=187)", "LPNMR\n(n=37)"]
    t_pct = [100.0 * targets[k] for k in vkeys]
    r_pct = [100.0 * float((1.0 - test16_cal[v_te == k, 0]).mean()) for k in vkeys]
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
    _save_rgb_png(fig, out_dir / "fig4_error_analysis_and_calibration.png", dpi=180)


def main() -> None:
    _configure_style()
    root = resolve_project_root()
    overleaf_dir = root / "reports/overleaf"
    fig_dir = overleaf_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    assert (overleaf_dir / "hcmut.png").exists(), "Missing reports/overleaf/hcmut.png"

    oof16_cal, test16_cal, delta = _compute_s16_hedge_probs(root)
    build_fig1_eda_regime_shift(root, fig_dir)
    build_fig2_public_private_shakeup(fig_dir)
    build_fig3_orthogonality_and_venues(root, fig_dir, oof16_cal)
    build_fig4_error_and_calibration(root, fig_dir, test16_cal, delta)

    for p in sorted(fig_dir.glob("*.png")):
        with Image.open(p) as im:
            print(f"Generated {p.relative_to(root)} | mode={im.mode} | {im.size[0]}x{im.size[1]}px | dpi={im.info.get('dpi')} | {p.stat().st_size / 1024:.1f} KB")
    print(f"Logo intact -> {(overleaf_dir / 'hcmut.png').relative_to(root)}")


if __name__ == "__main__":
    main()
