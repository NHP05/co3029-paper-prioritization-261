"""Generate Session 17 Pure Non-LLM rich_v4 & Data Mining v10 Audit Workbook (5 Tabs, Arial, Dynamic Formulas).

Outputs ``reports/tables/session17_dm_v10_audit.xlsx`` with 5 tabs:
1. ``Executive_Summary``
2. ``WP1_WP2_RefEmb_RichV4``
3. ``WP3_DMv10_Models``
4. ``WP3_3Pool_5Strat_AB``
5. ``Forensics_CAV_DNN_Repro``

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

from scripts._audit_xlsx_common import (
    _FMT_DEC,
    _FMT_DEC2,
    _FMT_DEC5,
    _FMT_DELTA,
    _FMT_INT,
    _FMT_PCT,
    _FMT_PP,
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
from src.optimization.caruana_ensemble import load_session17_dm_settings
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


def _build_executive_summary_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s17: dict[str, Any]) -> None:
    ws = wb.create_sheet("Executive_Summary")
    ws.views.sheetView[0].showGridLines = True
    raw = dict(s17.get("raw", {}) or {})
    s17_dir = Path(s17["artifacts_s17_dir"])
    es = _load_json(s17_dir / "ensemble_summary.json")
    s16_es = _load_json(_resolve_path(cfg, raw, "artifacts_s16_dir", "artifacts/session16_dm") / "ensemble_summary.json")
    s13_es = _load_json(_resolve_path(cfg, raw, "artifacts_s13_dir", "artifacts/session13_m5") / "ensemble_summary.json")
    s11_es = _load_json(_resolve_path(cfg, raw, "artifacts_s11_dir", "artifacts/session11") / "ensemble_summary.json")

    ws.cell(1, 1, "Session 17 Audit: Pure Non-LLM rich_v4 Encoders (<=568M) & Data Mining v10 Breakthrough").font = _TITLE_FONT
    ws.cell(
        2,
        1,
        f"0 LLM Training Hours | Gate={es.get('gate_passed')} | Finalized={es.get('finalized_submissions')} | calibration_mode={es.get('calibration_mode')} | decoupled={es.get('decoupled')}",
    ).font = _NOTE_FONT

    ws.cell(4, 1, "1. Cross-Session Record Progression (S11.5 -> S13 LB Record -> S16 Non-LLM Record -> Session 17 Primary & Pure Non-LLM Hedge)").font = _SECTION_FONT
    headers = [
        "Session / Version",
        "Pool & Strategy (k)",
        "L1 Mean 298",
        "L1 P10",
        "L1 AUC",
        "lpnmr_main AUC",
        "Cal LogLoss",
        "L2 Legacy 298",
        "L2 True Author 298",
        "Test Kept %",
        "Delta L1 vs S13 Hedge",
        "Delta L1 vs S16 Hedge",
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

    s13_h_np = s13_es.get("nested_hedge", {}) or {}
    s13_h_l2 = s13_es.get("layer2_hedge", {}) or {}
    s13_h_fp = s13_es.get("forensic_hedge", {}) or {}

    s16_p_np = s16_es.get("nested_primary", {}) or {}
    s16_p_l2 = s16_es.get("layer2_ensemble", {}) or {}
    s16_p_l2t = s16_es.get("layer2_true_author_ensemble", {}) or {}
    s16_p_fp = s16_es.get("forensic_primary", {}) or {}

    s16_h_np = s16_es.get("nested_hedge", {}) or {}
    s16_h_l2 = s16_es.get("layer2_hedge", {}) or {}
    s16_h_l2t = s16_es.get("layer2_true_author_hedge", {}) or {}
    s16_h_fp = s16_es.get("forensic_hedge", {}) or {}

    rows = [
        (
            "S11.5 Hedge (Old Non-LLM LB 0.66535)",
            f"s11_nonllm / k={float(s11_es.get('hedge_q_weight_kappa', 1.10)):.2f}",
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
            "M5-S13 Hedge (Overall LB Record 0.66876)",
            f"s13_plus_v6res / l2_logit k={float(s13_es.get('hedge_q_weight_kappa', 1.12)):.2f}",
            float(s13_h_np.get("mean_298", 0.0)),
            float(s13_h_np.get("p10_298", 0.0)),
            float(s13_h_np.get("binary_auc", 0.0)),
            float(_subvenue_from_es(s13_es, "nested_hedge")[3]),
            float(s13_h_np.get("logloss_cal", 0.0)),
            float(s13_h_l2.get("mean_298", 0.0)),
            0.0,
            _pct_to_frac(float(s13_h_fp.get("test_kept_pct", 54.53))),
        ),
        (
            "S16 Primary (LB 0.66574)",
            f"{s16_es.get('winning_pool_mode')} / {s16_es.get('winning_strategy')} k={float(s16_es.get('q_weight_kappa', 1.06)):.2f}",
            float(s16_p_np.get("mean_298", 0.0)),
            float(s16_p_np.get("p10_298", 0.0)),
            float(s16_p_np.get("binary_auc", 0.0)),
            float(s16_p_np.get("subvenue_lpnmr_main", 0.0)),
            float(s16_p_np.get("logloss_cal", 0.0)),
            float(s16_p_l2.get("mean_298", 0.0)),
            float(s16_p_l2t.get("mean_298", 0.0)),
            _pct_to_frac(float(s16_p_fp.get("test_kept_pct", 56.21))),
        ),
        (
            "S16 Pure Non-LLM Hedge (Non-LLM Record 0.66810)",
            f"{s16_es.get('hedge_pool_mode')} / {s16_es.get('hedge_strategy')} k={float(s16_es.get('hedge_q_weight_kappa', 1.08)):.2f}",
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
            "Session 17 Primary (DM v10 + rich_v4 + S13 LLM)",
            f"{es.get('winning_pool_mode')} / {es.get('winning_strategy')} k={float(es.get('q_weight_kappa', 1.10)):.2f}",
            float(np_p.get("mean_298", 0.0)),
            float(np_p.get("p10_298", 0.0)),
            float(np_p.get("binary_auc", 0.0)),
            float(np_p.get("subvenue_lpnmr_main", 0.0)),
            float(np_p.get("logloss_cal", 0.0)),
            float(l2_p.get("mean_298", 0.0)),
            float(l2t_p.get("mean_298", 0.0)),
            _pct_to_frac(float(fp.get("test_kept_pct", 54.53))),
        ),
        (
            "Session 17 Pure Non-LLM Champion Hedge (0 LLM)",
            f"{es.get('hedge_pool_mode')} / {es.get('hedge_strategy')} k={float(es.get('hedge_q_weight_kappa', 1.10)):.2f}",
            float(np_h.get("mean_298", 0.0)),
            float(np_h.get("p10_298", 0.0)),
            float(np_h.get("binary_auc", 0.0)),
            float(np_h.get("subvenue_lpnmr_main", 0.0)),
            float(np_h.get("logloss_cal", 0.0)),
            float(l2_h.get("mean_298", 0.0)),
            float(l2t_h.get("mean_298", 0.0)),
            _pct_to_frac(float(fh.get("test_kept_pct", 54.53))),
        ),
    ]
    r_s13 = 7
    r_s16h = 9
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
        _style_data_cell(ws, r, 11, f"=C{r}-$C${r_s13}", number_format=_FMT_DELTA, align="right", bold=bold, zebra=(idx % 2 == 1))
        _style_data_cell(ws, r, 12, f"=C{r}-$C${r_s16h}", number_format=_FMT_DELTA, align="right", bold=bold, zebra=(idx % 2 == 1))

    ws.cell(14, 1, "2. Benchmark Gate S17 & Golden Sweet Spot Verification (Dynamic Formulas)").font = _SECTION_FONT
    _style_header_row(ws, 15, ["Gate Criterion", "Actual Primary", "Threshold", "Operator", "Margin", "Status"])
    gate = es.get("benchmark_gate", {}) or {}
    gate_specs = [
        ("L1 Mean 298", "=C10", float(gate.get("min_l1_mean_298", 0.6300)), ">=", _FMT_DEC5),
        ("L1 Binary AUC", "=E10", float(gate.get("min_l1_auc", 0.8355)), ">=", _FMT_DEC5),
        ("Calibrated LogLoss", "=G10", float(gate.get("max_cal_logloss", 1.1210)), "<=", _FMT_DEC5),
        ("L2 True Author-Group Mean 298", "=I10", float(gate.get("min_l2_true_mean_298", 0.6290)), ">=", _FMT_DEC5),
        ("lpnmr_main AUC", "=F10", float(gate.get("min_lpnmr_main_auc", 0.9150)), ">=", _FMT_DEC5),
        ("Primary Test Kept % >= 54.2%", "=J10", 0.542, ">=", _FMT_PCT),
        ("Primary Test Kept % <= 55.1%", "=J10", 0.551, "<=", _FMT_PCT),
        ("Hedge Test Kept % >= 54.2%", "=J11", 0.542, ">=", _FMT_PCT),
        ("Hedge Test Kept % <= 55.1%", "=J11", 0.551, "<=", _FMT_PCT),
        ("Non-Paper Headers == 0/16", int(fp.get("non_paper_headers_nonzero", 0)), 0, "EQ", _FMT_INT),
        ("CAV DNN Max Rank <= 60", int(gate.get("primary_cav_dnn_max_rank", 0) or 0), 60, "<=", _FMT_INT),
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


def _build_wp1_wp2_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s17: dict[str, Any]) -> None:
    ws = wb.create_sheet("WP1_WP2_RefEmb_RichV4")
    ws.views.sheetView[0].showGridLines = True
    s17_dir = Path(s17["artifacts_s17_dir"])
    fa = _load_json(s17_dir / "dm_v10_feature_audit.json")
    ea = _load_json(s17_dir / "wp2_rich_v4_encoders_audit.json")

    ws.cell(1, 1, "WP1 Frozen OpenAlex v4 Embeddings (DM v10) & WP2 rich_v4 Non-LLM Encoders Audit").font = _TITLE_FONT
    ws.cell(
        2,
        1,
        f"DM v10 L1 cols={fa.get('n_l1_total_cols')} | 0 Block A={fa.get('zero_block_a_cols')} | Zero-Leakage va={fa.get('zero_leakage_label_perturbation_max_diff_va')} te={fa.get('zero_leakage_label_perturbation_max_diff_te')}",
    ).font = _NOTE_FONT

    ws.cell(4, 1, "1. WP1 Standalone OOF AUC of v10_refemb OpenAlex v4 Dense Embeddings across 3 CV Layers").font = _SECTION_FONT
    _style_header_row(ws, 5, ["CV Layer", "Pure RefEmb (10 cols) AUC (y>=4)", "All 14 cols AUC (y>=4)", "Pure RefEmb AUC (y>1)", "All 14 cols AUC (y>1)", "Delta vs S16 DM v9 (0.77383)"])
    for i, (lbl, key) in enumerate(
        [("L1 5-Fold", "l1_audit"), ("L2 Legacy Author-Group", "l2_legacy_audit"), ("L2 True Author-Group", "l2_true_author_audit")]
    ):
        r = 6 + i
        d = fa.get(key, {}) or {}
        _style_data_cell(ws, r, 1, lbl, align="left", bold=(i == 0), zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 2, float(d.get("standalone_pure_refemb_10_auc_ge4", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 3, float(d.get("standalone_all_14_auc_ge4", 0.0)), number_format=_FMT_DEC5, align="right", bold=True, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 4, float(d.get("standalone_pure_refemb_10_auc_worth", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 5, float(d.get("standalone_all_14_auc_worth", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 6, f"=C{r}-0.77383", number_format=_FMT_DELTA, align="right", bold=True, zebra=(i % 2 == 1))

    ws.cell(11, 1, "2. WP2 Non-LLM Encoders: Old rich_v3 (S7/S10/S11) vs New OpenAlex rich_v4 (Session 17)").font = _SECTION_FONT
    _style_header_row(
        ws,
        12,
        ["Model", "Prompt / Source", "L1 Mean 298", "L1 AUC", "L1 CalLL", "L2 Legacy 298", "L2 Legacy AUC", "L2 True 298", "L2 True AUC", "Delta L1 AUC vs Best Old"],
    )
    refs = ea.get("reference_old_encoders", []) or []
    news = ea.get("session17_rich_v4_encoders", []) or []
    r_cur = 13
    ref_start = r_cur
    for i, rd in enumerate(refs):
        _style_data_cell(ws, r_cur, 1, str(rd["model"]), align="left", zebra=(i % 2 == 1))
        _style_data_cell(ws, r_cur, 2, "Old rich_v3/compact_v3", align="left", zebra=(i % 2 == 1))
        _style_data_cell(ws, r_cur, 3, float(rd.get("l1_mean_298", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r_cur, 4, float(rd.get("l1_auc", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r_cur, 5, float(rd.get("l1_cal_ll", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r_cur, 6, float(rd.get("l2_legacy_mean_298", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r_cur, 7, float(rd.get("l2_legacy_auc", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r_cur, 8, 0.0, number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r_cur, 9, 0.0, number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r_cur, 10, f"=D{r_cur}-MAX($D${ref_start}:$D${ref_start + max(0, len(refs) - 1)})", number_format=_FMT_DELTA, align="right", zebra=(i % 2 == 1))
        r_cur += 1
    ref_end = r_cur - 1
    for i, nd in enumerate(news):
        _style_data_cell(ws, r_cur, 1, str(nd["model"]), align="left", bold=True, zebra=(i % 2 == 1))
        _style_data_cell(ws, r_cur, 2, f"S17 {nd.get('prompt_mode')} (len={nd.get('max_length')})", align="left", bold=True, zebra=(i % 2 == 1))
        _style_data_cell(ws, r_cur, 3, float(nd.get("l1_mean_298", 0.0)), number_format=_FMT_DEC5, align="right", bold=True, zebra=(i % 2 == 1))
        _style_data_cell(ws, r_cur, 4, float(nd.get("l1_auc", 0.0)), number_format=_FMT_DEC5, align="right", bold=True, zebra=(i % 2 == 1))
        _style_data_cell(ws, r_cur, 5, float(nd.get("l1_cal_ll", 0.0)), number_format=_FMT_DEC5, align="right", bold=True, zebra=(i % 2 == 1))
        _style_data_cell(ws, r_cur, 6, float(nd.get("l2_legacy_mean_298", 0.0)), number_format=_FMT_DEC5, align="right", bold=True, zebra=(i % 2 == 1))
        _style_data_cell(ws, r_cur, 7, float(nd.get("l2_legacy_auc", 0.0)), number_format=_FMT_DEC5, align="right", bold=True, zebra=(i % 2 == 1))
        _style_data_cell(ws, r_cur, 8, float(nd.get("l2_true_mean_298", 0.0)), number_format=_FMT_DEC5, align="right", bold=True, zebra=(i % 2 == 1))
        _style_data_cell(ws, r_cur, 9, float(nd.get("l2_true_auc", 0.0)), number_format=_FMT_DEC5, align="right", bold=True, zebra=(i % 2 == 1))
        _style_data_cell(ws, r_cur, 10, f"=D{r_cur}-MAX($D${ref_start}:$D${ref_end})", number_format=_FMT_DELTA, align="right", bold=True, zebra=(i % 2 == 1))
        r_cur += 1

    # Section 3: Top-10 Univariate v10_refemb Features
    r_sec = r_cur + 2
    ws.cell(r_sec, 1, "3. Top-10 Univariate v10_refemb Features (L1 vs L2_true, y>=4)").font = _SECTION_FONT
    _style_header_row(ws, r_sec + 1, ["Feature Name", "L1 AUC (y>=4)", "L2_true AUC (y>=4)", "Generalization Retention (L2_true / L1)"])
    top1 = (fa.get("l1_audit", {}) or {}).get("top_univariate_ge4", []) or []
    top2_map = {str(k): float(v) for k, v in ((fa.get("l2_true_author_audit", {}) or {}).get("top_univariate_ge4", []) or [])}
    for i, (fn, v1) in enumerate(top1[:10]):
        rr = r_sec + 2 + i
        _style_data_cell(ws, rr, 1, str(fn), align="left", zebra=(i % 2 == 1))
        _style_data_cell(ws, rr, 2, float(v1), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, rr, 3, float(top2_map.get(str(fn), 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, rr, 4, f"=IF(B{rr}>0,C{rr}/B{rr},0)", number_format=_FMT_PCT, align="right", zebra=(i % 2 == 1))
    _autofit_columns(ws)


def _build_wp3_models_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s17: dict[str, Any]) -> None:
    ws = wb.create_sheet("WP3_DMv10_Models")
    ws.views.sheetView[0].showGridLines = True
    s17_dir = Path(s17["artifacts_s17_dir"])
    wp3 = _load_json(s17_dir / "wp3_dm_v10_models_summary.json")
    models = wp3.get("models", []) or []

    ws.cell(1, 1, "WP3.1 Stage-2 & Pure Tabular Data Mining v10 Models (w_lt713=0.50, 3 Seeds, 3-Layer CV)").font = _TITLE_FONT
    _style_header_row(
        ws,
        4,
        [
            "Model Name",
            "Family",
            "L1 Mean 298",
            "L1 P10",
            "L1 AUC",
            "Cal LogLoss",
            "L2 Legacy 298",
            "L2 True 298",
            "L2 True AUC",
            "lpnmr_main",
            "cav_main",
            "lics_main",
            "kr_main",
            "Gap (L2_true - L1)",
            "Wall (s)",
        ],
    )
    for i, m in enumerate(models):
        r = 5 + i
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
        r_sum = 5 + len(models)
        _style_data_cell(ws, r_sum, 1, "MAX / BEST ACROSS WP3.1", align="left", bold=True)
        _style_data_cell(ws, r_sum, 2, f"=COUNTA(A5:A{r_sum - 1})", number_format=_FMT_INT, align="right", bold=True)
        for c_i, col in ((3, "C"), (4, "D"), (5, "E"), (7, "G"), (8, "H"), (9, "I")):
            _style_data_cell(ws, r_sum, c_i, f"=MAX({col}5:{col}{r_sum - 1})", number_format=_FMT_DEC5, align="right", bold=True)
        _style_data_cell(ws, r_sum, 6, f"=MIN(F5:F{r_sum - 1})", number_format=_FMT_DEC5, align="right", bold=True)
        _style_data_cell(ws, r_sum, 15, f"=SUM(O5:O{r_sum - 1})", number_format=_FMT_DEC2, align="right", bold=True)
    _autofit_columns(ws)


def _build_ab_matrix_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s17: dict[str, Any]) -> None:
    ws = wb.create_sheet("WP3_3Pool_5Strat_AB")
    ws.views.sheetView[0].showGridLines = True
    s17_dir = Path(s17["artifacts_s17_dir"])
    ab = _load_json(s17_dir / "ab_pool_audit.json")
    cells = ab.get("cells", []) or []

    ws.cell(1, 1, "WP3.2 3 Clean Pools x 5 Strategies Nested Meta-CV Audit (incl. hybrid_ordinal_l2_50_50 & 1-DOF LPNMR Routing)").font = _TITLE_FONT
    _style_header_row(
        ws,
        4,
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
            "beta* LPNMR",
            "Tabular Share",
            "SelScore (L1+0.5P10+0.6L2t-0.45LL)",
            "Gate",
        ],
    )
    for i, c in enumerate(cells):
        r = 5 + i
        sv = c.get("subvenue_aucs", {}) or {}
        _style_data_cell(ws, r, 1, str(c["pool_mode"]), align="left", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 2, str(c["strategy"]), align="left", bold=("hybrid_ordinal" in str(c["strategy"])), zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 3, int(c.get("n_models", 0)), number_format=_FMT_INT, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 4, float(c.get("l1_mean_298", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 5, float(c.get("l1_p10_298", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 6, float(c.get("l1_auc", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 7, float(c.get("l1_cal_logloss", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 8, float(c.get("l2_legacy_mean_298", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 9, float(c.get("l2_true_author_mean_298", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 10, float(sv.get("lpnmr_main", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 11, float(c.get("lpnmr_routing_mean_beta", 0.0)), number_format=_FMT_DEC2, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 12, float(c.get("tabular_gbdt_linear_weight_share", 0.0)), number_format=_FMT_PCT, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 13, f"=D{r}+0.5*E{r}+0.6*I{r}-0.45*G{r}", number_format=_FMT_DEC5, align="right", bold=True, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 14, f'=IF(AND(D{r}>=0.63,F{r}>=0.8355,G{r}<=1.121,I{r}>=0.629,J{r}>=0.915),"PASS","CHECK")', align="center", bold=True, zebra=(i % 2 == 1))

    if cells:
        r_end = 4 + len(cells)
        r_sum = r_end + 1
        _style_data_cell(ws, r_sum, 1, "BEST ACROSS 15 CELLS", align="left", bold=True)
        _style_data_cell(ws, r_sum, 2, f'=COUNTIF(N5:N{r_end},"PASS")', number_format=_FMT_INT, align="right", bold=True)
        for ci, col in ((4, "D"), (5, "E"), (6, "F"), (8, "H"), (9, "I"), (10, "J"), (13, "M")):
            _style_data_cell(ws, r_sum, ci, f"=MAX({col}5:{col}{r_end})", number_format=_FMT_DEC5, align="right", bold=True)
        _style_data_cell(ws, r_sum, 7, f"=MIN(G5:G{r_end})", number_format=_FMT_DEC5, align="right", bold=True)
        _apply_status_cf(ws, f"N5:N{r_end}")
    _autofit_columns(ws)


def _build_forensics_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s17: dict[str, Any]) -> None:
    ws = wb.create_sheet("Forensics_CAV_DNN_Repro")
    ws.views.sheetView[0].showGridLines = True
    s17_dir = Path(s17["artifacts_s17_dir"])
    es = _load_json(s17_dir / "ensemble_summary.json")

    ws.cell(1, 1, "Session 17 Forensics: 7 CAV DNN Papers, Diff vs S13H/S16H & Offline Laptop SHA-256 Checksums").font = _TITLE_FONT
    ws.cell(3, 1, "1. 7 CAV DNN Verification Monitor Papers (Target: All 7 in Top #1..#60)").font = _SECTION_FONT
    _style_header_row(ws, 4, ["Paper ID", "S13 Hedge Rank", "S16 Hedge Rank", "S17 Primary Rank", "S17 Hedge Rank", "Delta S17P vs S16H", "Top-60 Guard"])
    tbl = (es.get("cav_dnn_rank_comparison", {}) or {}).get("table", []) or []
    for i, row in enumerate(tbl):
        r = 5 + i
        _style_data_cell(ws, r, 1, int(row["id"]), number_format=_FMT_INT, align="right", bold=True, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 2, int(row.get("S13_Hedge_archived_rank", 0)), number_format=_FMT_INT, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 3, int(row.get("S16_Hedge_archived_rank", 0)), number_format=_FMT_INT, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 4, int(row.get("S17_DM_Primary_rank", 0)), number_format=_FMT_INT, align="right", bold=True, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 5, int(row.get("S17_DM_Hedge_rank", 0)), number_format=_FMT_INT, align="right", bold=True, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 6, f"=D{r}-C{r}", number_format=_FMT_INT, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 7, f'=IF(AND(D{r}<=60,E{r}<=60),"PASS","FAIL")', align="center", bold=True, zebra=(i % 2 == 1))
    if tbl:
        _apply_status_cf(ws, f"G5:G{4 + len(tbl)}")

    r2 = 7 + len(tbl)
    ws.cell(r2, 1, "2. Submission Diff & Spearman Rank Correlation vs Historical Champions").font = _SECTION_FONT
    _style_header_row(ws, r2 + 1, ["Comparison Pair", "Kept Count", "Ref Kept", "Added", "Dropped", "Total Diff", "Spearman (All 596)", "Spearman (Both Kept)"])
    diff_rows = []
    for ref_lbl, d_key in (
        ("vs S13 Hedge (0.66876 LB)", "diff_vs_s13_hedge_066876"),
        ("vs S16 Hedge Non-LLM (0.66810 LB)", "diff_vs_s16_hedge_066810"),
        ("vs S11.5 Hedge (0.66535 LB)", "diff_vs_s11_5_hedge_066535"),
    ):
        d = es.get(d_key, {}) or {}
        for role_lbl, rk in (("S17 Primary", "primary"), ("S17 Pure Non-LLM Hedge", "hedge")):
            sub = d.get(rk, {}) or {}
            if sub:
                diff_rows.append((f"{role_lbl} {ref_lbl}", sub))
    for i, (lbl, sub) in enumerate(diff_rows):
        rr = r2 + 2 + i
        _style_data_cell(ws, rr, 1, lbl, align="left", bold=(i < 4), zebra=(i % 2 == 1))
        _style_data_cell(ws, rr, 2, int(sub.get("kept_count", 0)), number_format=_FMT_INT, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, rr, 3, int(sub.get("ref_kept_count", 0)), number_format=_FMT_INT, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, rr, 4, int(sub.get("added_count", 0)), number_format=_FMT_INT, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, rr, 5, int(sub.get("dropped_count", 0)), number_format=_FMT_INT, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, rr, 6, f"=D{rr}+E{rr}", number_format=_FMT_INT, align="right", bold=True, zebra=(i % 2 == 1))
        _style_data_cell(ws, rr, 7, float(sub.get("spearman_all", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, rr, 8, float(sub.get("spearman_both_kept", 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))

    r3 = r2 + 4 + len(diff_rows)
    ws.cell(r3, 1, "3. Live & Immutable Archive SHA-256 Checksums").font = _SECTION_FONT
    _style_header_row(ws, r3 + 1, ["Artifact", "Relative Path", "Size (Bytes)", "SHA-256 Digest"])
    sub_files = [
        ("S17 Primary Live", "submissions/submission.csv"),
        ("S17 Pure Non-LLM Hedge Live", "submissions/submission_hedge.csv"),
        ("S16 Primary Archive (0.66574)", "submissions/archive/session16_primary_066574.csv"),
        ("S16 Hedge Archive (0.66810)", "submissions/archive/session16_hedge_066810.csv"),
        ("S13 Hedge Archive (0.66876)", "submissions/archive/session13_hedge_066876.csv"),
    ]
    for i, (lbl, rel) in enumerate(sub_files):
        rr = r3 + 2 + i
        fp = cfg.project_root / rel
        sz = fp.stat().st_size if fp.exists() else 0
        sha = hashlib.sha256(fp.read_bytes()).hexdigest() if fp.exists() else "MISSING"
        _style_data_cell(ws, rr, 1, lbl, align="left", bold=(i < 2), zebra=(i % 2 == 1))
        _style_data_cell(ws, rr, 2, rel, align="left", zebra=(i % 2 == 1))
        _style_data_cell(ws, rr, 3, int(sz), number_format=_FMT_INT, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, rr, 4, sha, align="left", zebra=(i % 2 == 1))
    _autofit_columns(ws)


def generate_session17_dm_audit_workbook(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session17_dm.yaml",
    *,
    recalculate: bool = True,
) -> tuple[Path, dict[str, Any]]:
    eff_cfg = cfg or load_config(config_path)
    s17 = load_session17_dm_settings(eff_cfg, config_path=config_path)
    out_path = _resolve_path(eff_cfg, s17["raw"], "audit_xlsx_s17", "reports/tables/session17_dm_v10_audit.xlsx")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    _build_executive_summary_tab(wb, eff_cfg, s17)
    _build_wp1_wp2_tab(wb, eff_cfg, s17)
    _build_wp3_models_tab(wb, eff_cfg, s17)
    _build_ab_matrix_tab(wb, eff_cfg, s17)
    _build_forensics_tab(wb, eff_cfg, s17)
    wb.save(out_path)

    if recalculate:
        info = recalculate_and_verify_xlsx(out_path)
    else:
        info = {"formula_count": 0, "error_count": 0, "none_cached_count": 0}
    return out_path, info


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Session 17 DM v10 Audit Workbook.")
    parser.add_argument("--config", type=str, default="configs/session17_dm.yaml")
    parser.add_argument("--no-recalc", action="store_true")
    args = parser.parse_args()
    p, info = generate_session17_dm_audit_workbook(config_path=args.config, recalculate=not args.no_recalc)
    print(f"Saved: {p} | info={info}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
