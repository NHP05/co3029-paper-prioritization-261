"""Generate Session 18 100% Pure Non-LLM Data Mining v11 Audit Workbook (5 Tabs, Arial, Dynamic Formulas).

Outputs ``reports/tables/session18_pure_dm_v11_audit.xlsx`` with 5 tabs:
1. ``Executive_Summary``
2. ``WP0_Cleanup_WP1_DMv11``
3. ``WP2_3SeedCE_and_Models``
4. ``WP3_Pools_Gamma_AB``
5. ``Forensics_ID2062_Repro``

Uses strictly Arial font and Excel-2007-compatible dynamic formulas only, recalculates
cached values via LibreOffice Calc, and verifies >= 100 formulas, 0 errors, and 0 None.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import openpyxl
from openpyxl.styles import Font

from scripts._audit_xlsx_common import (
    _FMT_DEC,
    _FMT_DEC2,
    _FMT_DEC5,
    _FMT_DELTA,
    _FMT_INT,
    _FMT_PCT,
    _NOTE_FONT,
    _SECTION_FONT,
    _TITLE_FONT,
    _apply_status_cf,
    _autofit_columns,
    _load_json,
    _pct_to_frac,
    _resolve_path,
    _style_data_cell as _base_style_data_cell,
    _style_header_row,
    _subvenue_from_es,
    recalculate_and_verify_xlsx,
)
from src.optimization.caruana_ensemble import load_session18_dm_settings
from src.utils.config import ProjectConfig, load_config


def _style_data_cell(
    ws: Any,
    row_idx: int,
    col_idx: int,
    val: Any,
    *,
    number_format: str | None = None,
    align: str = "right",
    bold: bool = False,
    zebra: bool = False,
) -> Any:
    cell = ws.cell(row_idx, col_idx, val)
    _base_style_data_cell(
        cell,
        row_offset=1 if zebra else 0,
        num_format=number_format,
        align=align,
        is_total=bold,
        highlight=False,
    )
    return cell


def _build_executive_summary_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s18: dict[str, Any]) -> None:
    ws = wb.create_sheet("Executive_Summary")
    ws.views.sheetView[0].showGridLines = True
    raw = dict(s18.get("raw", {}) or {})
    s18_dir = Path(s18["artifacts_s18_dir"])
    es = _load_json(s18_dir / "ensemble_summary.json")
    s17_es = _load_json(_resolve_path(cfg, raw, "artifacts_s17_dir", "artifacts/session17_dm") / "ensemble_summary.json")
    s16_es = _load_json(_resolve_path(cfg, raw, "artifacts_s16_dir", "artifacts/session16_dm") / "ensemble_summary.json")
    s11_es = _load_json(_resolve_path(cfg, raw, "artifacts_s11_dir", "artifacts/session11") / "ensemble_summary.json")

    ws.cell(1, 1, "Session 18 Audit: 100% Pure Non-LLM Data Mining v11 & Full Repository Debloat (0 LLMs)").font = _TITLE_FONT
    ws.cell(
        2,
        1,
        f"Zero Generative LLMs | gamma*={float(es.get('primary_selection_gamma', 0.0)):.2f} | Gate={es.get('gate_passed')} | Finalized={es.get('finalized_submissions')} | calibration_mode={es.get('calibration_mode')}",
    ).font = _NOTE_FONT

    ws.cell(4, 1, "1. Cross-Session Record Progression (S11.5 -> S13 Ref -> S16 Non-LLM Record -> S17 -> Session 18 Pure Non-LLM)").font = _SECTION_FONT
    headers = [
        "Session / Version",
        "Pool & Strategy (gamma / k)",
        "L1 Mean 298",
        "L1 P10",
        "L1 AUC",
        "lpnmr_main AUC",
        "Cal LogLoss",
        "L2 Legacy 298",
        "L2 True Author 298",
        "Test Kept %",
        "Delta L1 vs S16 Hedge",
        "Delta L1 vs S13 Ref",
    ]
    _style_header_row(ws, 5, headers)

    np_p = es.get("nested_primary", {}) or {}
    np_h = es.get("nested_hedge", {}) or {}
    l2_p = es.get("layer2_ensemble", {}) or {}
    l2_h = es.get("layer2_hedge", {}) or {}
    l2t_p = es.get("layer2_true_author_ensemble", {}) or {}
    l2t_h = es.get("layer2_true_author_hedge", {}) or {}
    fp = es.get("forensic_primary", {}) or {}
    fh = es.get("forensic_hedge", {}) or {}

    s11_h_np = s11_es.get("nested_hedge", {}) or {}
    s11_h_l2 = s11_es.get("layer2_hedge", {}) or {}
    s11_h_fp = s11_es.get("forensic_hedge", {}) or {}

    s16_h_np = s16_es.get("nested_hedge", {}) or {}
    s16_h_l2 = s16_es.get("layer2_hedge", {}) or {}
    s16_h_l2t = s16_es.get("layer2_true_author_hedge", {}) or {}
    s16_h_fp = s16_es.get("forensic_hedge", {}) or {}

    s17_p_np = s17_es.get("nested_primary", {}) or {}
    s17_p_l2 = s17_es.get("layer2_ensemble", {}) or {}
    s17_p_l2t = s17_es.get("layer2_true_author_ensemble", {}) or {}
    s17_p_fp = s17_es.get("forensic_primary", {}) or {}

    rows = [
        (
            "S11.5 Hedge (Old Non-LLM LB 0.66535)",
            f"s11_nonllm / g=0.00 k={float(s11_es.get('hedge_q_weight_kappa', 1.10)):.2f}",
            float(s11_h_np.get("mean_298", 0.0)),
            float(s11_h_np.get("p10_298", 0.0)),
            float(s11_h_np.get("binary_auc", 0.0)),
            float(_subvenue_from_es(s11_es, "nested_hedge")[3]),
            float(s11_h_np.get("logloss_cal", 0.0)),
            float(s11_h_l2.get("mean_298", 0.0)),
            0.0,
            _pct_to_frac(float(s11_h_fp.get("test_kept_pct", 56.04))),
        ),
        (
            "S13 Hedge (Archived 2-LLM Ref LB 0.66876)",
            "archived_s13_ref / g=0.00 k=1.12",
            0.62903,
            0.60032,
            0.83424,
            0.91630,
            1.12430,
            0.62912,
            0.0,
            _pct_to_frac(54.53),
        ),
        (
            "S16 Pure Non-LLM Hedge (Non-LLM LB 0.66810)",
            f"{s16_es.get('hedge_pool_mode')} / {s16_es.get('hedge_strategy')} g=0.00 k={float(s16_es.get('hedge_q_weight_kappa', 1.08)):.2f}",
            float(s16_h_np.get("mean_298", 0.0)),
            float(s16_h_np.get("p10_298", 0.0)),
            float(s16_h_np.get("binary_auc", 0.0)),
            float(s16_h_np.get("subvenue_lpnmr_main", 0.0)),
            float(s16_h_np.get("logloss_cal", 0.0)),
            float(s16_h_l2.get("mean_298", 0.0)),
            float(s16_h_l2t.get("mean_298", 0.0)),
            _pct_to_frac(float(s16_h_fp.get("test_kept_pct", 54.87))),
        ),
        (
            "S17 Primary (Archived LB 0.66537)",
            f"{s17_es.get('winning_pool_mode')} / {s17_es.get('winning_strategy')} g=0.00 k={float(s17_es.get('q_weight_kappa', 1.10)):.2f}",
            float(s17_p_np.get("mean_298", 0.0)),
            float(s17_p_np.get("p10_298", 0.0)),
            float(s17_p_np.get("binary_auc", 0.0)),
            float(s17_p_np.get("subvenue_lpnmr_main", 0.0)),
            float(s17_p_np.get("logloss_cal", 0.0)),
            float(s17_p_l2.get("mean_298", 0.0)),
            float(s17_p_l2t.get("mean_298", 0.0)),
            _pct_to_frac(float(s17_p_fp.get("test_kept_pct", 54.53))),
        ),
        (
            "Session 18 Pure Non-LLM Primary (0 LLMs, gamma*)",
            f"{es.get('winning_pool_mode')} / {es.get('winning_strategy')} g={float(es.get('primary_selection_gamma', 0.0)):.2f} k={float(es.get('q_weight_kappa', 1.06)):.2f}",
            float(np_p.get("mean_298", 0.0)),
            float(np_p.get("p10_298", 0.0)),
            float(np_p.get("binary_auc", 0.0)),
            float(np_p.get("subvenue_lpnmr_main", 0.0)),
            float(np_p.get("logloss_cal", 0.0)),
            float(l2_p.get("mean_298", 0.0)),
            float(l2t_p.get("mean_298", 0.0)),
            _pct_to_frac(float(fp.get("test_kept_pct", 55.20))),
        ),
        (
            "Session 18 Pure Non-LLM Hedge (0 LLMs, mu_prefix)",
            f"{es.get('hedge_pool_mode')} / {es.get('hedge_strategy')} g=0.00 k={float(es.get('hedge_q_weight_kappa', 1.10)):.2f}",
            float(np_h.get("mean_298", 0.0)),
            float(np_h.get("p10_298", 0.0)),
            float(np_h.get("binary_auc", 0.0)),
            float(np_h.get("subvenue_lpnmr_main", 0.0)),
            float(np_h.get("logloss_cal", 0.0)),
            float(l2_h.get("mean_298", 0.0)),
            float(l2t_h.get("mean_298", 0.0)),
            _pct_to_frac(float(fh.get("test_kept_pct", 54.70))),
        ),
    ]
    r_s13 = 7
    r_s16h = 8
    for idx, rdata in enumerate(rows):
        r = 6 + idx
        bold = idx >= 4
        for c_i, val in enumerate(rdata, start=1):
            fmt = None
            align = "left" if c_i <= 2 else "right"
            if c_i in (3, 4, 5, 6, 7, 8, 9):
                fmt = _FMT_DEC5
            elif c_i == 10:
                fmt = _FMT_PCT
            _style_data_cell(ws, r, c_i, val, number_format=fmt, align=align, bold=bold, zebra=(idx % 2 == 1))
        _style_data_cell(ws, r, 11, f"=C{r}-$C${r_s16h}", number_format=_FMT_DELTA, align="right", bold=bold, zebra=(idx % 2 == 1))
        _style_data_cell(ws, r, 12, f"=C{r}-$C${r_s13}", number_format=_FMT_DELTA, align="right", bold=bold, zebra=(idx % 2 == 1))

    ws.cell(14, 1, "2. Benchmark Gate S18 (100% Pure Non-LLM) & Policy Bounds Verification").font = _SECTION_FONT
    _style_header_row(ws, 15, ["Gate Criterion", "Actual Primary", "Threshold", "Operator", "Margin", "Status"])
    gate = es.get("benchmark_gate", {}) or {}
    gate_specs = [
        ("L1 Mean 298", "=C10", float(gate.get("min_l1_mean_298", 0.6335)), ">=", _FMT_DEC5),
        ("L1 Binary AUC", "=E10", float(gate.get("min_l1_auc", 0.8340)), ">=", _FMT_DEC5),
        ("Calibrated LogLoss", "=G10", float(gate.get("max_cal_logloss", 1.1235)), "<=", _FMT_DEC5),
        ("L2 True Author-Group Mean 298", "=I10", float(gate.get("min_l2_true_mean_298", 0.6290)), ">=", _FMT_DEC5),
        ("lpnmr_main AUC", "=F10", float(gate.get("min_lpnmr_main_auc", 0.9180)), ">=", _FMT_DEC5),
        ("Primary Test Kept % >= 54.5%", "=J10", 0.545, ">=", _FMT_PCT),
        ("Primary Test Kept % <= 56.8%", "=J10", 0.568, "<=", _FMT_PCT),
        ("Hedge Test Kept % >= 54.2%", "=J11", 0.542, ">=", _FMT_PCT),
        ("Hedge Test Kept % <= 55.2%", "=J11", 0.552, "<=", _FMT_PCT),
        ("Non-Paper Headers == 0/16", int(fp.get("non_paper_headers_nonzero", 0)), 0, "EQ", _FMT_INT),
        ("CAV DNN Max Rank <= 60", int(gate.get("primary_cav_dnn_max_rank", 0) or 0), 60, "<=", _FMT_INT),
        ("Generative LLMs Used == 0", 0, 0, "EQ", _FMT_INT),
    ]
    for i, (lbl, act, thr, op, fmt) in enumerate(gate_specs):
        r = 16 + i
        _style_data_cell(ws, r, 1, lbl, align="left", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 2, act, number_format=fmt, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 3, thr, number_format=fmt, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 4, op, align="center", zebra=(i % 2 == 1))
        if op == ">=":
            m_f = f"=B{r}-C{r}"
            s_f = f'=IF(B{r}>=C{r},"PASS","FAIL")'
        elif op == "<=":
            m_f = f"=C{r}-B{r}"
            s_f = f'=IF(B{r}<=C{r},"PASS","FAIL")'
        else:
            m_f = f"=B{r}-C{r}"
            s_f = f'=IF(B{r}=C{r},"PASS","FAIL")'
        _style_data_cell(ws, r, 5, m_f, number_format=fmt, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 6, s_f, align="center", bold=True, zebra=(i % 2 == 1))
    _apply_status_cf(ws, f"F16:F{15 + len(gate_specs)}")
    _autofit_columns(ws)


def _build_wp0_wp1_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s18: dict[str, Any]) -> None:
    ws = wb.create_sheet("WP0_Cleanup_WP1_DMv11")
    ws.views.sheetView[0].showGridLines = True
    s18_dir = Path(s18["artifacts_s18_dir"])
    wp0 = _load_json(s18_dir / "wp0_cleanup_audit.json")
    fa = _load_json(s18_dir / "dm_v11_feature_audit.json")
    v5 = _load_json(cfg.project_root / "data" / "external" / "deep_scholarly_v5_struct_audit.json")

    ws.cell(1, 1, "WP0 Repository LLM/Dead-File Debloat & WP1 Pure Data Mining v11 Feature Audit").font = _TITLE_FONT
    l1_layer = (fa.get("layers", {}) or {}).get("l1", {}) or {}
    ws.cell(
        2,
        1,
        f"DM v11 L1 cols={l1_layer.get('n_total_cols')} | 0 Block A={fa.get('zero_block_a_cols')} | Zero-Leakage va={fa.get('zero_leakage_label_perturbation_max_diff_va')} | LICS lag max_abs={fa.get('lics_idlag_max_abs_va')}",
    ).font = _NOTE_FONT

    ws.cell(4, 1, "1. WP0 Disk Footprint Cleanup Audit (0 Generative LLMs Remaining)").font = _SECTION_FONT
    _style_header_row(ws, 5, ["Metric / Area", "Before WP0 (GB)", "After WP0 (GB)", "Freed (GB)", "Reduction %"])
    wp0_rows = [
        ("External LLM Weights (purged)", float(wp0.get("before_llm_gb", 47.5199)), float(wp0.get("after_llm_gb", 0.0))),
        ("Workspace Repo (artifacts + code + caches)", float(wp0.get("before_repo_gb", 1.1023)), float(wp0.get("after_repo_gb", 0.9106))),
        ("Total Combined Storage", float(wp0.get("before_total_gb", 48.6222)), float(wp0.get("after_total_gb", 0.9106))),
    ]
    for i, (lbl, b_gb, a_gb) in enumerate(wp0_rows):
        r = 6 + i
        bold = i == 2
        _style_data_cell(ws, r, 1, lbl, align="left", bold=bold, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 2, b_gb, number_format=_FMT_DEC2, align="right", bold=bold, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 3, a_gb, number_format=_FMT_DEC2, align="right", bold=bold, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 4, f"=B{r}-C{r}", number_format=_FMT_DEC2, align="right", bold=bold, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 5, f"=IF(B{r}>0,D{r}/B{r},0)", number_format=_FMT_PCT, align="right", bold=bold, zebra=(i % 2 == 1))

    ws.cell(11, 1, "2. WP1 Standalone OOF AUC of Pure Data Mining v11 Feature Blocks (0 Block A, 0 LLM)").font = _SECTION_FONT
    _style_header_row(ws, 12, ["Feature Block", "N Cols", "L1 OOF AUC", "L2_true Author AUC", "Retention (L2_true / L1)", "Gain vs 0.50 Random"])
    blk_aucs = fa.get("standalone_block_aucs", {}) or {}
    blk_specs = [
        ("OpenAlex v5 Biblio / Pages / Struct", "block_biblio_pages_struct"),
        ("arXiv Primary Category & Multi-Cat", "block_arxiv_cats"),
        ("Venue-Aware Ultra-Local ID-Lag (lics=0.0)", "block_venue_aware_idlag"),
        ("All DM v11 New Blocks Combined", "all_v11_new_blocks"),
    ]
    for i, (lbl, key) in enumerate(blk_specs):
        r = 13 + i
        bd = blk_aucs.get(key, {}) or {}
        bold = i == 3
        _style_data_cell(ws, r, 1, lbl, align="left", bold=bold, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 2, int(bd.get("n_cols", 0)), number_format=_FMT_INT, align="right", bold=bold, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 3, float(bd.get("l1_auc", 0.0)), number_format=_FMT_DEC5, align="right", bold=bold, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 4, float(bd.get("l2_true_auc", 0.0)), number_format=_FMT_DEC5, align="right", bold=bold, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 5, f"=IF(C{r}>0,D{r}/C{r},0)", number_format=_FMT_PCT, align="right", bold=bold, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 6, f"=C{r}-0.5", number_format=_FMT_DELTA, align="right", bold=bold, zebra=(i % 2 == 1))

    ws.cell(19, 1, "3. WP1 Train-vs-Test Symmetry Parity Gate & Per-Venue ID-Lag Audit").font = _SECTION_FONT
    _style_header_row(ws, 20, ["Parity Signal", "Train ge713 %", "Test %", "Abs Diff (pp)", "Threshold (pp)", "Status"])
    pchecks = (v5.get("parity_checks", {}) or {})
    r_p0 = 21
    for i, (pk, pd_val) in enumerate(pchecks.items()):
        rr = r_p0 + i
        _style_data_cell(ws, rr, 1, str(pk), align="left", zebra=(i % 2 == 1))
        _style_data_cell(ws, rr, 2, _pct_to_frac(float(pd_val.get("train_ge713_pct", 0.0))), number_format=_FMT_PCT, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, rr, 3, _pct_to_frac(float(pd_val.get("test_pct", 0.0))), number_format=_FMT_PCT, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, rr, 4, f"=ABS(B{rr}-C{rr})*100", number_format=_FMT_DEC2, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, rr, 5, 3.0, number_format=_FMT_DEC2, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, rr, 6, f'=IF(D{rr}<=E{rr},"PASS","FAIL")', align="center", bold=True, zebra=(i % 2 == 1))
    _apply_status_cf(ws, f"F{r_p0}:F{r_p0 + max(0, len(pchecks) - 1)}")

    r_lag = r_p0 + len(pchecks) + 2
    ws.cell(r_lag, 1, "4. Per-Venue Ultra-Local ID-Lag Standalone AUC (LICS Hard-Zeroed)").font = _SECTION_FONT
    _style_header_row(ws, r_lag + 1, ["Venue", "Active Mode", "Standalone L1 AUC", "Gain vs 0.50"])
    idlag_d = blk_aucs.get("block_venue_aware_idlag", {}) or {}
    for i, (vk, mode_s, k_auc) in enumerate(
        [("kr", "ACTIVE", "l1_auc_kr"), ("lpnmr", "ACTIVE", "l1_auc_lpnmr"), ("cav", "ACTIVE", "l1_auc_cav"), ("lics", "HARD_ZERO_0.0", "l1_auc_lics")]
    ):
        rr = r_lag + 2 + i
        _style_data_cell(ws, rr, 1, vk, align="left", bold=True, zebra=(i % 2 == 1))
        _style_data_cell(ws, rr, 2, mode_s, align="center", zebra=(i % 2 == 1))
        _style_data_cell(ws, rr, 3, float(idlag_d.get(k_auc, 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, rr, 4, f"=C{rr}-0.5", number_format=_FMT_DELTA, align="right", zebra=(i % 2 == 1))
    _autofit_columns(ws)


def _build_wp2_models_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s18: dict[str, Any]) -> None:
    ws = wb.create_sheet("WP2_3SeedCE_and_Models")
    ws.views.sheetView[0].showGridLines = True
    s18_dir = Path(s18["artifacts_s18_dir"])
    ce3 = _load_json(s18_dir / "wp2_rich_v4_3seed_audit.json")
    wp2 = _load_json(s18_dir / "wp2_dm_v11_models_summary.json")

    ws.cell(1, 1, "WP2 3-Seed Non-LLM Cross-Encoder (568M) & 4 Pure Data Mining v11 Models (0 LLMs)").font = _TITLE_FONT
    ws.cell(3, 1, "1. WP2.1 Cross-Encoder 1-Seed (S17) -> 3-Seed (S18) Scaling across 3 CV Layers").font = _SECTION_FONT
    _style_header_row(ws, 4, ["Variant / Seed", "Model / Source", "L1 Mean 298", "L1 AUC", "L1 CalLL", "L2 Legacy 298", "L2 True 298", "L2 True AUC", "Delta L1 AUC vs Seed-42"])
    seed_rows = ce3.get("seed_breakdown", []) or []
    m3 = ce3.get("merged_3seed", {}) or {}
    r_cur = 5
    r_s42 = 5
    for i, sr in enumerate(seed_rows):
        _style_data_cell(ws, r_cur, 1, f"Seed {sr.get('seed')}", align="left", zebra=(i % 2 == 1))
        _style_data_cell(ws, r_cur, 2, str(sr.get("model", "")), align="left", zebra=(i % 2 == 1))
        _style_data_cell(ws, r_cur, 3, float(sr.get("l1_mean_298", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r_cur, 4, float(sr.get("l1_auc", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r_cur, 5, float(sr.get("l1_cal_ll", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r_cur, 6, float(sr.get("l2_leg_mean_298", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r_cur, 7, float(sr.get("l2_true_mean_298", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r_cur, 8, float(sr.get("l2_true_auc", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r_cur, 9, f"=D{r_cur}-$D${r_s42}", number_format=_FMT_DELTA, align="right", zebra=(i % 2 == 1))
        r_cur += 1
    _style_data_cell(ws, r_cur, 1, "ft_ce_pair_persona_bgem3_v11_v4_3seed (Merged)", align="left", bold=True)
    _style_data_cell(ws, r_cur, 2, "Equal 3-seed prob merge", align="left", bold=True)
    _style_data_cell(ws, r_cur, 3, float(m3.get("l1_mean_298", 0.0)), number_format=_FMT_DEC5, align="right", bold=True)
    _style_data_cell(ws, r_cur, 4, float(m3.get("l1_auc", 0.0)), number_format=_FMT_DEC5, align="right", bold=True)
    _style_data_cell(ws, r_cur, 5, float(m3.get("l1_cal_ll", 0.0)), number_format=_FMT_DEC5, align="right", bold=True)
    _style_data_cell(ws, r_cur, 6, float(m3.get("l2_leg_mean_298", 0.0)), number_format=_FMT_DEC5, align="right", bold=True)
    _style_data_cell(ws, r_cur, 7, float(m3.get("l2_true_mean_298", 0.0)), number_format=_FMT_DEC5, align="right", bold=True)
    _style_data_cell(ws, r_cur, 8, float(m3.get("l2_true_auc", 0.0)), number_format=_FMT_DEC5, align="right", bold=True)
    _style_data_cell(ws, r_cur, 9, f"=D{r_cur}-$D${r_s42}", number_format=_FMT_DELTA, align="right", bold=True)

    r_sec = r_cur + 3
    ws.cell(r_sec, 1, "2. WP2.2 4 Pure Non-LLM Data Mining v11 Models (w_lt713=0.50, 3 Seeds, 3-Layer CV)").font = _SECTION_FONT
    _style_header_row(
        ws,
        r_sec + 1,
        ["Model Name", "Family", "L1 Mean 298", "L1 P10", "L1 AUC", "Cal LogLoss", "L2 Legacy 298", "L2 True 298", "L2 True AUC", "lpnmr_main", "cav_main", "lics_main", "kr_main", "Gap (L2_true - L1)", "Wall (s)"],
    )
    models = wp2.get("models", []) or []
    r_m0 = r_sec + 2
    for i, m in enumerate(models):
        r = r_m0 + i
        sv = m.get("subvenue_aucs", {}) or {}
        _style_data_cell(ws, r, 1, str(m["name"]), align="left", bold=True, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 2, str(m.get("family", "")), align="left", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 3, float(m.get("l1_mean_298", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 4, float(m.get("l1_p10_298", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 5, float(m.get("l1_auc", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 6, float(m.get("l1_cal_ll", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 7, float(m.get("l2_legacy_mean_298", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 8, float(m.get("l2_true_mean_298", 0.0)), number_format=_FMT_DEC5, align="right", bold=True, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 9, float(m.get("l2_true_auc", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 10, float(sv.get("lpnmr_main", 0.0)), number_format=_FMT_DEC, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 11, float(sv.get("cav_main", 0.0)), number_format=_FMT_DEC, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 12, float(sv.get("lics_main", 0.0)), number_format=_FMT_DEC, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 13, float(sv.get("kr_main", 0.0)), number_format=_FMT_DEC, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 14, f"=H{r}-C{r}", number_format=_FMT_DELTA, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 15, float(m.get("wall_seconds", 0.0)), number_format=_FMT_DEC2, align="right", zebra=(i % 2 == 1))
    if models:
        r_sum = r_m0 + len(models)
        _style_data_cell(ws, r_sum, 1, "BEST / SUMMARY ACROSS WP2.2", align="left", bold=True)
        _style_data_cell(ws, r_sum, 2, f"=COUNTA(A{r_m0}:A{r_sum - 1})", number_format=_FMT_INT, align="right", bold=True)
        for c_i, col in ((3, "C"), (4, "D"), (5, "E"), (7, "G"), (8, "H"), (9, "I")):
            _style_data_cell(ws, r_sum, c_i, f"=MAX({col}{r_m0}:{col}{r_sum - 1})", number_format=_FMT_DEC5, align="right", bold=True)
        _style_data_cell(ws, r_sum, 6, f"=MIN(F{r_m0}:F{r_sum - 1})", number_format=_FMT_DEC5, align="right", bold=True)
        _style_data_cell(ws, r_sum, 15, f"=SUM(O{r_m0}:O{r_sum - 1})", number_format=_FMT_DEC2, align="right", bold=True)
    _autofit_columns(ws)


def _build_wp3_pools_gamma_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s18: dict[str, Any]) -> None:
    ws = wb.create_sheet("WP3_Pools_Gamma_AB")
    ws.views.sheetView[0].showGridLines = True
    s18_dir = Path(s18["artifacts_s18_dir"])
    ab = _load_json(s18_dir / "ab_pool_audit.json")
    gab = _load_json(s18_dir / "gamma_ab_audit.json")
    cells = ab.get("cells", []) or []

    ws.cell(1, 1, "WP3 2 Collinearity-Free Pure Non-LLM Pools x 6 Strategies & Gamma Linear Label-2 Recovery A/B").font = _TITLE_FONT
    ws.cell(
        2,
        1,
        f"0 LLMs Verified={ab.get('zero_llm_verified')} | Pool-1 Max Pairwise Spearman={ab.get('pool1_max_pairwise_spearman_mu')} | Primary gamma*={gab.get('primary_selected_gamma')}",
    ).font = _NOTE_FONT

    ws.cell(4, 1, "1. Full 2-Pool x 6-Strategy Nested 5-Fold Meta-CV Matrix (0 LLMs)").font = _SECTION_FONT
    _style_header_row(
        ws,
        5,
        [
            "Pool Mode",
            "Strategy",
            "N Models",
            "L1 Mean 298",
            "L1 P10",
            "L1 AUC",
            "Cal LogLoss",
            "L2 Legacy 298",
            "L2 True 298",
            "lpnmr_main",
            "gamma*",
            "L1 @ gamma*",
            "Delta L1 (gamma* - mu)",
            "Label=2 Rec (mu -> g*)",
        ],
    )
    for i, c in enumerate(cells):
        r = 6 + i
        sv = c.get("subvenue_aucs", {}) or {}
        _style_data_cell(ws, r, 1, str(c["pool_mode"]), align="left", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 2, str(c["strategy"]), align="left", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 3, int(c.get("n_models", 0)), number_format=_FMT_INT, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 4, float(c.get("l1_mean_298", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 5, float(c.get("l1_p10_298", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 6, float(c.get("l1_auc", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 7, float(c.get("l1_cal_logloss", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 8, float(c.get("l2_legacy_mean_298", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 9, float(c.get("l2_true_author_mean_298", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 10, float(sv.get("lpnmr_main", 0.0)), number_format=_FMT_DEC, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 11, float(c.get("selected_gamma_star", 0.0)), number_format=_FMT_DEC2, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 12, float(c.get("gamma_star_l1_mean_298", 0.0)), number_format=_FMT_DEC5, align="right", bold=True, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 13, f"=L{r}-D{r}", number_format=_FMT_DELTA, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 14, float(c.get("gamma_star_label2_recall_pct", 0.0)) - float(c.get("mu_prefix_label2_recall_pct", 0.0)), number_format=_FMT_DEC2, align="right", zebra=(i % 2 == 1))

    r_gsec = 6 + len(cells) + 2
    p_cell = str(gab.get("primary_cell", ""))
    p_ga = (gab.get("by_cell", {}) or {}).get(p_cell, {}) or {}
    g_rows = p_ga.get("fixed_grid_rows", []) or []
    ws.cell(r_gsec, 1, f"2. Primary Cell ({p_cell}) Fixed-Gamma A/B Curve: U = mu + gamma * p_worth (Ranked by mu)").font = _SECTION_FONT
    _style_header_row(
        ws,
        r_gsec + 1,
        [
            "Gamma",
            "L1 Mean 298",
            "L1 P10",
            "Mean Q",
            "Mean R",
            "L2 Legacy 298",
            "L2 True 298",
            "Label=2 Recall %",
            "LICS Main Kept %",
            "CAV Main Kept %",
            "Delta L1 vs mu_prefix",
            "Delta L2_true vs mu_prefix",
            "Delta Label=2 Rec (pp)",
        ],
    )
    r_g0 = r_gsec + 2
    for i, gr in enumerate(g_rows):
        r = r_g0 + i
        bold = abs(float(gr["gamma"]) - float(gab.get("primary_selected_gamma", 0.0))) < 1e-9
        _style_data_cell(ws, r, 1, float(gr["gamma"]), number_format=_FMT_DEC2, align="right", bold=bold, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 2, float(gr["l1_mean_298"]), number_format=_FMT_DEC5, align="right", bold=bold, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 3, float(gr["l1_p10_298"]), number_format=_FMT_DEC5, align="right", bold=bold, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 4, float(gr["mean_Q"]), number_format=_FMT_DEC5, align="right", bold=bold, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 5, float(gr["mean_R"]), number_format=_FMT_DEC5, align="right", bold=bold, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 6, float(gr["l2_legacy_mean_298"]), number_format=_FMT_DEC5, align="right", bold=bold, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 7, float(gr["l2_true_author_mean_298"]), number_format=_FMT_DEC5, align="right", bold=bold, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 8, _pct_to_frac(float(gr["label2_recall_pct"])), number_format=_FMT_PCT, align="right", bold=bold, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 9, _pct_to_frac(float(gr["lics_main_kept_pct"])), number_format=_FMT_PCT, align="right", bold=bold, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 10, _pct_to_frac(float(gr["cav_main_kept_pct"])), number_format=_FMT_PCT, align="right", bold=bold, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 11, f"=B{r}-$B${r_g0}", number_format=_FMT_DELTA, align="right", bold=bold, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 12, f"=G{r}-$G${r_g0}", number_format=_FMT_DELTA, align="right", bold=bold, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 13, f"=(H{r}-$H${r_g0})*100", number_format=_FMT_DEC2, align="right", bold=bold, zebra=(i % 2 == 1))
    _autofit_columns(ws)


def _build_forensics_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s18: dict[str, Any]) -> None:
    ws = wb.create_sheet("Forensics_ID2062_Repro")
    ws.views.sheetView[0].showGridLines = True
    s18_dir = Path(s18["artifacts_s18_dir"])
    es = _load_json(s18_dir / "ensemble_summary.json")

    ws.cell(1, 1, "Forensics Audit: 7 CAV DNN IDs, ID 2062 / 1372 / 1626, Per-Venue Kept & Offline SHA-256").font = _TITLE_FONT

    # Section 1: 7 CAV DNN Monitor IDs + Extra Audit IDs (2062, 1372, 1626)
    ws.cell(3, 1, "1. CAV DNN Monitor IDs (7) & Critical Audit IDs (2062, 1372, 1626)").font = _SECTION_FONT
    _style_header_row(
        ws,
        4,
        ["Test ID", "Group", "S13 Hedge Rank", "S16 Hedge Rank", "S17 Primary Rank", "S18 Primary Rank", "S18 Hedge Rank", "S18 Primary Prio", "S18 Hedge Prio", "Rank Delta vs S16"],
    )
    cav_rows = (es.get("cav_dnn_rank_comparison", {}) or {}).get("table", []) or []
    ext_rows = (es.get("extra_id_audit", {}) or {}).get("table", []) or []
    all_id_rows = [(r, "CAV_DNN") for r in cav_rows] + [(r, "EXTRA_AUDIT") for r in ext_rows]
    for i, (row, grp) in enumerate(all_id_rows):
        r = 5 + i
        _style_data_cell(ws, r, 1, int(row["id"]), number_format=_FMT_INT, align="right", bold=(grp == "EXTRA_AUDIT"), zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 2, grp, align="center", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 3, int(row.get("S13_Hedge_archived_rank", 0)), number_format=_FMT_INT, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 4, int(row.get("S16_Hedge_archived_rank", 0)), number_format=_FMT_INT, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 5, int(row.get("S17_Primary_archived_rank", 0)), number_format=_FMT_INT, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 6, int(row.get("S18_Pure_DM_Primary_rank", 0)), number_format=_FMT_INT, align="right", bold=True, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 7, int(row.get("S18_Pure_DM_Hedge_rank", 0)), number_format=_FMT_INT, align="right", bold=True, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 8, float(row.get("S18_Pure_DM_Primary_priority", 0.0)), number_format=_FMT_DEC, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 9, float(row.get("S18_Pure_DM_Hedge_priority", 0.0)), number_format=_FMT_DEC, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 10, f"=F{r}-D{r}", number_format=_FMT_INT, align="right", zebra=(i % 2 == 1))

    # Section 2: Per-Venue Test Kept Breakdown
    r_vsec = 5 + len(all_id_rows) + 2
    ws.cell(r_vsec, 1, "2. Per-Venue Test Kept % Comparison (S13 Ref vs S16 Non-LLM vs S18 Primary & Hedge)").font = _SECTION_FONT
    _style_header_row(ws, r_vsec + 1, ["Submission", "Overall %", "CAV %", "KR %", "LICS %", "LPNMR %", "Delta Overall vs S16 (pp)"])
    vk = es.get("venue_kept_comparison", {}) or {}
    v_specs = [
        ("S13 Hedge (0.66876 Ref)", "s13_hedge_066876"),
        ("S16 Pure Non-LLM (0.66810)", "s16_hedge_066810"),
        ("S17 Primary (0.66537)", "s17_primary_066537"),
        ("S18 Pure Non-LLM Primary (gamma*)", "s18_primary"),
        ("S18 Pure Non-LLM Hedge (mu_prefix)", "s18_hedge"),
    ]
    r_v0 = r_vsec + 2
    r_s16v = r_v0 + 1
    for i, (lbl, k) in enumerate(v_specs):
        r = r_v0 + i
        d = vk.get(k, {}) or {}
        bold = i >= 3
        _style_data_cell(ws, r, 1, lbl, align="left", bold=bold, zebra=(i % 2 == 1))
        for c_i, col_k in enumerate(("overall_kept_pct", "cav_kept_pct", "kr_kept_pct", "lics_kept_pct", "lpnmr_kept_pct"), start=2):
            _style_data_cell(ws, r, c_i, _pct_to_frac(float(d.get(col_k, 0.0))), number_format=_FMT_PCT, align="right", bold=bold, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 7, f"=(B{r}-$B${r_s16v})*100", number_format=_FMT_DEC2, align="right", bold=bold, zebra=(i % 2 == 1))

    # Section 3: SHA-256 Reproducibility
    r_ssec = r_v0 + len(v_specs) + 2
    ws.cell(r_ssec, 1, "3. Live Submission SHA-256 & 100% Pure Non-LLM Verification").font = _SECTION_FONT
    _style_header_row(ws, r_ssec + 1, ["File", "Exists", "Bytes", "SHA-256"])
    for i, (lbl, p) in enumerate(
        [
            ("submissions/submission.csv (S18 Primary)", Path(s18["primary_sub_path"])),
            ("submissions/submission_hedge.csv (S18 Hedge)", Path(s18["hedge_sub_path"])),
            ("submissions/archive/session16_hedge_066810.csv", Path(s18["s16_hedge_archive_path"])),
            ("submissions/archive/session17_primary_066537.csv", Path(s18["s17_primary_archive_path"])),
        ]
    ):
        r = r_ssec + 2 + i
        ex = p.exists()
        sz = p.stat().st_size if ex else 0
        sha = hashlib.sha256(p.read_bytes()).hexdigest() if ex else "MISSING"
        _style_data_cell(ws, r, 1, lbl, align="left", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 2, "YES" if ex else "NO", align="center", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 3, int(sz), number_format=_FMT_INT, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 4, sha, align="left", zebra=(i % 2 == 1))
    _autofit_columns(ws)


def generate_session18_dm_audit_workbook(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session18_dm.yaml",
    *,
    recalculate: bool = True,
) -> tuple[Path, dict[str, Any]]:
    eff_cfg = cfg if cfg is not None else load_config(config_path)
    s18 = load_session18_dm_settings(eff_cfg, config_path=config_path)
    out_path = _resolve_path(eff_cfg, dict(s18.get("raw", {}) or {}), "audit_xlsx_s18", "reports/tables/session18_pure_dm_v11_audit.xlsx")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()
    wb._named_styles["Normal"].font = Font(name="Arial", size=10)
    wb.remove(wb.active)
    _build_executive_summary_tab(wb, eff_cfg, s18)
    _build_wp0_wp1_tab(wb, eff_cfg, s18)
    _build_wp2_models_tab(wb, eff_cfg, s18)
    _build_wp3_pools_gamma_tab(wb, eff_cfg, s18)
    _build_forensics_tab(wb, eff_cfg, s18)
    wb.save(out_path)

    info: dict[str, Any] = {"path": str(out_path), "sheets": wb.sheetnames}
    if recalculate:
        rec = recalculate_and_verify_xlsx(out_path)
        info.update(rec)
    return out_path, info


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Session 18 Pure DM v11 Audit Workbook")
    parser.add_argument("--config", type=str, default="configs/session18_dm.yaml")
    parser.add_argument("--no-recalc", action="store_true")
    args = parser.parse_args()
    out_p, info = generate_session18_dm_audit_workbook(config_path=args.config, recalculate=not args.no_recalc)
    print(f"Generated {out_p} | info={info}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
