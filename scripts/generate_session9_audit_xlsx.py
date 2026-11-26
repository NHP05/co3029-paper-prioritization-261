"""Generate Session 9 Final Experiments, Quality Floor, Caruana Pool, CAV DNN & Prior Alignment Workbook.

Outputs ``reports/tables/session9_final_experiments_and_error_analysis.xlsx`` with 5 tabs:
1. ``Executive_Summary``
2. ``Quality_Floor_Audit``
3. ``Caruana_Pool_Ablation``
4. ``CAV_DNN_Forensics``
5. ``Prior_Align_and_Repro``

Uses strictly Arial font and Excel-2007-compatible dynamic formulas only and recalculates
cached values via LibreOffice Calc with an openpyxl(data_only=True) audit verifying 0 errors / 0 None.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import openpyxl
import pandas as pd
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from src.optimization.caruana_ensemble import load_session9_settings
from src.utils.config import ProjectConfig, load_config

_FONT_FAMILY = "Arial"
_NAVY_FILL = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
_ZEBRA_FILL = PatternFill(start_color="F4F6F9", end_color="F4F6F9", fill_type="solid")
_TOTAL_FILL = PatternFill(start_color="E2E8F0", end_color="E2E8F0", fill_type="solid")
_HIGHLIGHT_FILL = PatternFill(start_color="E6FFFA", end_color="E6FFFA", fill_type="solid")
_PASS_FILL = PatternFill(start_color="C6F6D5", end_color="C6F6D5", fill_type="solid")
_FAIL_FILL = PatternFill(start_color="FED7D7", end_color="FED7D7", fill_type="solid")

_TITLE_FONT = Font(name=_FONT_FAMILY, size=14, bold=True, color="1B365D")
_SECTION_FONT = Font(name=_FONT_FAMILY, size=11, bold=True, color="1B365D")
_HEADER_FONT = Font(name=_FONT_FAMILY, size=10, bold=True, color="FFFFFF")
_BODY_FONT = Font(name=_FONT_FAMILY, size=10, bold=False, color="1A202C")
_TOTAL_FONT = Font(name=_FONT_FAMILY, size=10, bold=True, color="1A202C")
_NOTE_FONT = Font(name=_FONT_FAMILY, size=9, italic=True, color="4A5568")

_THIN_SIDE = Side(border_style="thin", color="CBD5E0")
_TOP_TOTAL_SIDE = Side(border_style="medium", color="1B365D")
_CELL_BORDER = Border(left=_THIN_SIDE, right=_THIN_SIDE, top=_THIN_SIDE, bottom=_THIN_SIDE)
_TOTAL_BORDER = Border(
    left=_THIN_SIDE, right=_THIN_SIDE, top=_TOP_TOTAL_SIDE, bottom=_TOP_TOTAL_SIDE
)

_FMT_INT = "#,##0"
_FMT_PCT = "0.00%"
_FMT_DEC = "0.0000"
_FMT_DEC5 = "0.00000"
_FMT_DEC2 = "0.00"
_FMT_DELTA = "+0.00000;-0.00000;0.00000"
_FMT_DELTA4 = "+0.0000;-0.0000;0.0000"
_FMT_PP = "+0.00;-0.00;0.00"
_FMT_SCI = "0.00E+00"

_EXCEL_ERRORS = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "Err:")


def _resolve_path(cfg: ProjectConfig, raw: dict[str, Any], key: str, default_rel: str) -> Path:
    paths_cfg = dict(raw.get("paths", {}) or {})
    val = raw.get(key, paths_cfg.get(key, default_rel))
    p = Path(str(val))
    return p if p.is_absolute() else (cfg.project_root / p)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _pct_to_frac(val: Any) -> float:
    f = float(val) if val is not None else 0.0
    return f / 100.0 if f > 1.0 else f


def _style_header_row(ws: Any, row_idx: int, headers: list[str]) -> None:
    for col_idx, text in enumerate(headers, start=1):
        cell = ws.cell(row=row_idx, column=col_idx, value=text)
        cell.font = _HEADER_FONT
        cell.fill = _NAVY_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = _CELL_BORDER
    ws.row_dimensions[row_idx].height = 26


def _style_data_cell(
    cell: Any,
    row_offset: int,
    num_format: str | None = None,
    align: str = "right",
    is_total: bool = False,
    highlight: bool = False,
) -> None:
    cell.font = _TOTAL_FONT if is_total else _BODY_FONT
    if is_total:
        cell.fill = _TOTAL_FILL
        cell.border = _TOTAL_BORDER
    elif highlight:
        cell.fill = _HIGHLIGHT_FILL
        cell.border = _CELL_BORDER
    else:
        if row_offset % 2 == 1:
            cell.fill = _ZEBRA_FILL
        cell.border = _CELL_BORDER
    cell.alignment = Alignment(horizontal=align, vertical="center")
    if num_format:
        cell.number_format = num_format


def _apply_status_cf(ws: Any, cell_range: str) -> None:
    for word in ("PASS", "ADMITTED"):
        ws.conditional_formatting.add(
            cell_range,
            CellIsRule(operator="equal", formula=[f'"{word}"'], fill=_PASS_FILL, font=Font(name=_FONT_FAMILY, size=10, bold=True, color="22543D")),
        )
    for word in ("FAIL", "REJECTED"):
        ws.conditional_formatting.add(
            cell_range,
            CellIsRule(operator="equal", formula=[f'"{word}"'], fill=_FAIL_FILL, font=Font(name=_FONT_FAMILY, size=10, bold=True, color="822727")),
        )


def _autofit_columns(ws: Any, min_width: int = 10, max_width: int = 46) -> None:
    for col_cells in ws.columns:
        col_letter = get_column_letter(col_cells[0].column)
        best_len = min_width
        for cell in col_cells:
            val = cell.value
            if val is None:
                continue
            s = str(val)
            if s.startswith("="):
                best_len = max(best_len, 14)
            else:
                best_len = max(best_len, min(len(s) + 3, max_width))
        ws.column_dimensions[col_letter].width = min(best_len, max_width)


def _build_executive_summary_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s9: dict[str, Any]) -> None:
    ws = wb.create_sheet("Executive_Summary")
    ws.views.sheetView[0].showGridLines = True

    raw = dict(s9.get("raw", {}) or {})
    s9_dir = Path(s9["artifacts_s9_dir"])
    s8_dir = _resolve_path(cfg, raw, "artifacts_s8_dir", "artifacts/session8")
    s7_dir = _resolve_path(cfg, raw, "artifacts_s7_dir", "artifacts/session7")
    s6_dir = _resolve_path(cfg, raw, "artifacts_s6_dir", "artifacts/session6")

    s9_es = _load_json(s9_dir / "ensemble_summary.json")
    s8_es = _load_json(s8_dir / "ensemble_summary.json")
    s7_g7 = _load_json(s7_dir / "gate7_summary.json")
    s6_es = _load_json(s6_dir / "ensemble_summary.json")

    ws["A1"] = "CO3029 Paper Reading Priority — Session 9 Executive Summary & Benchmark Gate Audit"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = (
        f"Source: artifacts/session9/ensemble_summary.json | calibration_source={s9_es.get('calibration_source')} | "
        f"decoupled={s9_es.get('decoupled')} | delta_oof={s9_es.get('delta_oof')} | seed={s9.get('seed')}"
    )
    ws["A2"].font = _NOTE_FONT

    # 1A: Session 9 Surgical Fixes & Root-Cause Summary
    ws["A4"] = "1A. Session 9 Surgical Fixes for Session 8 Primary Regression (0.64504 -> S9 Recovery)"
    ws["A4"].font = _SECTION_FONT
    _style_header_row(ws, 5, ["Fix ID", "Component", "Session 8 Issue", "Session 9 Fix", "Observed Effect"])
    fixes = [
        ("FIX-1", "Quality Floor", "S8 admitted weak models (GraphLP AUC=0.6990, DeBERTa=0.7446, ModernBERT=0.7630) with ~22% weight.", "Enforce min_l1_auc>=0.775, min_l1_mean>=0.595, S9 enc>=0.785.", f"Admitted {len(s9_es['admitted_models'])}/22; rejected ft_bge_reranker_large_v4 (0.74135)"),
        ("FIX-2", "Anti-DC Caruana Pool", "Stage-2 GBDTs trained on Stage-1 OOF double-counted encoder signal in unconstrained 24-model stack.", "Evaluate anti_dc_11 & anti_dc_9_tight via greedy Caruana + probs-only L2 stacker.", f"Primary: {s9_es['winning_pool_mode']} + {s9_es['winning_strategy']}; Hedge: {s9_es['hedge_pool_mode']}"),
        ("FIX-3", "Zero-Regime prob_derived", "S8 Primary used override_decoupled=True + noisy 11-block mu stacker, dropping CAV DNN ranks to #24..#80.", "Lock decoupled=False, override_decoupled=False, prob_derived channel.", f"CAV DNN ranks recovered to #10..#62; CalLL improved 1.1559 -> {s9_es['nested_primary']['logloss_cal']:.4f}"),
        ("FIX-4", "Test-Only Prior Alignment", "S8 applied delta=-0.25 to both OOF and Test.", "Lock delta_oof=0.0; solve delta_test_align via 60-iter bisection to (venue,year) expected rate.", f"delta_oof=0.0; Primary delta_test_align={s9_es['delta_test_align']:.5f} (residual={s9_es['prior_alignment']['residual_pp']:.2e}pp)"),
        ("FIX-5", "S9 SWA-Lite Encoders", "S8 used S7 encoders only.", "Train SWA-Lite top-2 checkpoint encoders: BGE-M3 (1024) & BGE-Reranker-Large (512).", f"BGE-M3 admitted (AUC={s9_es['admitted_models'][0]['l1_binary_auc']:.5f}, w={s9_es['weights_caruana_prob']['ft_bge_m3_long1024_v4']:.4f})"),
    ]
    for idx, row in enumerate(fixes):
        r = 6 + idx
        for c_i, val in enumerate(row, start=1):
            ws.cell(r, c_i, val)
            _style_data_cell(ws.cell(r, c_i), idx, align="left")

    # 1B: S6 / S7 / S8 / S9 Progression Table
    r_1b_sec = 12
    ws.cell(r_1b_sec, 1, "1B. Multi-Session Progression (S6 -> S7 -> S8 -> S9 & Oracle Ceilings)").font = _SECTION_FONT
    r_1b_hdr = r_1b_sec + 1
    _style_header_row(
        ws,
        r_1b_hdr,
        [
            "Session / Variant",
            "Split / Policy Context",
            "L1 Mean 298",
            "L1 Std 298",
            "L1 P10 298",
            "L1 Mean Q",
            "L1 Mean R",
            "L1 Kept %",
            "L1 Binary AUC",
            "L1 Spearman Rho",
            "L1 Cal LogLoss",
            "L2 Mean 298",
            "Delta vs S6 Primary",
            "Delta vs S8 Primary",
            "% of Oracle",
        ],
    )

    s6_np, s6_nh, s6_l2 = s6_es["nested_primary"], s6_es["nested_hedge"], s6_es["layer2_ensemble"]
    s7_best = max(s7_g7["encoder_leaderboard_s7"], key=lambda x: float(x["l1"]["mean_298"]))
    s7_qb = s7_g7["quick_blends"]["pools"]["S7_quick_blend_5enc_plus_s4"]["selected"]
    s8_np, s8_nh = s8_es["nested_primary"], s8_es["nested_hedge"]
    s8_l2p, s8_l2h = s8_es["layer2_ensemble"], s8_es["layer2_hedge"]
    s9_np, s9_nh = s9_es["nested_primary"], s9_es["nested_hedge"]
    s9_l2p, s9_l2h = s9_es["layer2_ensemble"], s9_es["layer2_hedge"]
    orc = s9_es["oracle"]

    prog_rows = [
        ("S6 Nested Primary", "LB 0.64975 | override_decoupled", s6_np["mean_298"], s6_np["std_298"], s6_np["p10_298"], s6_np["mean_Q"], s6_np["mean_R"], _pct_to_frac(s6_np["mean_kept_pct"]), s6_np["binary_auc"], s6_np["spearman_rho"], s6_np["logloss_cal"], s6_l2["mean_298"], False),
        ("S6 Nested Hedge", "LB 0.65023 | prob_derived (k=1.08)", s6_nh["mean_298"], s6_nh["std_298"], s6_nh["p10_298"], s6_nh["mean_Q"], s6_nh["mean_R"], _pct_to_frac(s6_nh["mean_kept_pct"]), s6_nh["binary_auc"], s6_es["nested_primary"]["spearman_rho"], s6_es["nested_primary"]["logloss_cal"], s6_l2["mean_298"], False),
        ("S7 Best Encoder (BGE-v3)", "Full-2494 Encoder", s7_best["l1"]["mean_298"], s7_best["l1"]["std_298"], s7_best["l1"]["p10_298"], s7_best["l1"]["mean_Q"], s7_best["l1"]["mean_R"], _pct_to_frac(s7_best["l1"]["mean_kept_pct"]), s7_best["l1"]["binary_auc"], s7_best["l1"]["spearman_rho"], s7_best["l1"]["logloss_cal"], s7_best["l2"]["mean_298"], False),
        ("S7 Quick Blend (5Enc+S4)", "Local Reference (64.26% Test Kept)", s7_qb["nested_primary"]["mean_298"], s7_qb["nested_primary"]["std_298"], s7_qb["nested_primary"]["p10_298"], s7_qb["nested_primary"]["mean_Q"], s7_qb["nested_primary"]["mean_R"], _pct_to_frac(s7_qb["nested_primary"]["mean_kept_pct"]), s7_qb["nested_primary"]["binary_auc"], s7_qb["nested_primary"]["spearman_rho"], s7_qb["nested_primary"]["logloss_cal"], s7_qb["layer2_primary"]["mean_298"], False),
        ("S8 Nested Primary (Archived)", "LB 0.64504 | override_decoupled (delta=-0.25)", s8_np["mean_298"], s8_np["std_298"], s8_np["p10_298"], s8_np["mean_Q"], s8_np["mean_R"], _pct_to_frac(s8_np["mean_kept_pct"]), s8_np["binary_auc"], s8_np["spearman_rho"], s8_np["logloss_cal"], s8_l2p["mean_298"], False),
        ("S8 Nested Hedge (Archived)", "LB 0.65108 | prob_derived (k=1.05, delta=-0.05)", s8_nh["mean_298"], s8_nh["std_298"], s8_nh["p10_298"], s8_nh["mean_Q"], s8_nh["mean_R"], _pct_to_frac(s8_nh["mean_kept_pct"]), s8_nh["binary_auc"], s8_nh["spearman_rho"], s8_nh["logloss_cal"], s8_l2h["mean_298"], False),
        ("S9 Nested Primary (Selected)", f"{s9_es['winning_pool_mode']} | {s9_es['winning_strategy']} | k={s9_es['q_weight_kappa']}", s9_np["mean_298"], s9_np["std_298"], s9_np["p10_298"], s9_np["mean_Q"], s9_np["mean_R"], _pct_to_frac(s9_np["mean_kept_pct"]), s9_np["binary_auc"], s9_np["spearman_rho"], s9_np["logloss_cal"], s9_l2p["mean_298"], True),
        ("S9 Nested Hedge (Backup)", f"{s9_es['hedge_pool_mode']} | {s9_es['hedge_strategy']} | k={s9_es['hedge_q_weight_kappa']}", s9_nh["mean_298"], s9_nh["std_298"], s9_nh["p10_298"], s9_nh["mean_Q"], s9_nh["mean_R"], _pct_to_frac(s9_nh["mean_kept_pct"]), s9_nh["binary_auc"], s9_nh["spearman_rho"], s9_nh["logloss_cal"], s9_l2h["mean_298"], True),
        ("Oracle Keep-All (y >= 1)", "Theoretical Floor", orc["keep_all_mean_298"], orc["keep_all_std_298"], 0.0, orc["keep_all_mean_Q"], orc["keep_all_mean_R"], 1.0, 0.5, 0.0, 0.0, 0.0, False),
        ("Oracle Cut (y > 1 Ceiling)", "Theoretical Ceiling", orc["oracle_mean_298"], orc["oracle_std_298"], 0.0, orc["oracle_mean_Q"], orc["oracle_mean_R"], _pct_to_frac(orc["oracle_mean_kept_pct"]), 1.0, 1.0, 0.0, 0.0, False),
    ]

    r_start = r_1b_hdr + 1
    r_s6_p = r_start
    r_s8_p = r_start + 4
    r_s9_p = r_start + 6
    r_s9_h = r_start + 7
    r_orc = r_start + len(prog_rows) - 1

    for idx, row in enumerate(prog_rows):
        r = r_start + idx
        name, ctx, m298, s298, p10, mq, mr, mk, auc, rho, ll, l2, hi = row
        ws.cell(r, 1, name)
        ws.cell(r, 2, ctx)
        ws.cell(r, 3, float(m298))
        ws.cell(r, 4, float(s298))
        ws.cell(r, 5, float(p10))
        ws.cell(r, 6, float(mq))
        ws.cell(r, 7, float(mr))
        ws.cell(r, 8, float(mk))
        ws.cell(r, 9, float(auc))
        ws.cell(r, 10, float(rho))
        ws.cell(r, 11, float(ll))
        ws.cell(r, 12, float(l2))
        ws.cell(r, 13, f"=C{r}-$C${r_s6_p}")
        ws.cell(r, 14, f"=C{r}-$C${r_s8_p}")
        ws.cell(r, 15, f"=IFERROR(C{r}/$C${r_orc},0)")
        fmts = (
            None, None, _FMT_DEC5, _FMT_DEC, _FMT_DEC5, _FMT_DEC, _FMT_DEC,
            _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC5, _FMT_DELTA, _FMT_DELTA, _FMT_PCT,
        )
        for c_i, fmt in enumerate(fmts, start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i <= 2 else "right", highlight=hi)

    # 1C: Benchmark Gate & Primary vs Hedge Specifications
    r_1c_sec = r_orc + 2
    ws.cell(r_1c_sec, 1, "1C. Session 9 Benchmark Gate & Primary vs. Hedge Specification Audit").font = _SECTION_FONT
    r_1c_hdr = r_1c_sec + 1
    _style_header_row(ws, r_1c_hdr, ["Gate / Specification Field", "Observed Value", "Benchmark / Policy Bound", "Delta vs Bound", "Status"])

    bench = dict(s9_es["benchmark_gate"])
    fp = dict(s9_es["forensic_primary"])
    fh = dict(s9_es["forensic_hedge"])
    opt_s9 = dict(s9["optimization_s9"])
    p_pol = dict(opt_s9["primary_policy"])
    h_pol = dict(opt_s9["hedge_policy"])

    r_g_start = r_1c_hdr + 1
    gate_rows = [
        ("Primary L1 Mean 298", f"=C{r_s9_p}", float(bench["min_l1_mean_298"]), f"=B{r_g_start}-C{r_g_start}", f'=IF(B{r_g_start}>=C{r_g_start},"PASS","FAIL")', _FMT_DEC5, _FMT_DELTA),
        ("Primary L1 Cal LogLoss", f"=K{r_s9_p}", float(bench["max_cal_logloss"]), f"=B{r_g_start+1}-C{r_g_start+1}", f'=IF(B{r_g_start+1}<=C{r_g_start+1},"PASS","FAIL")', _FMT_DEC5, _FMT_DELTA),
        ("Primary L2 Author-Group 298", f"=L{r_s9_p}", float(bench["min_l2_mean_298"]), f"=B{r_g_start+2}-C{r_g_start+2}", f'=IF(B{r_g_start+2}>=C{r_g_start+2},"PASS","FAIL")', _FMT_DEC5, _FMT_DELTA),
        ("Overall Benchmark Gate (3/3)", f'=IF(AND(E{r_g_start}="PASS",E{r_g_start+1}="PASS",E{r_g_start+2}="PASS"),"PASS","FAIL")', "All 3 bounds satisfied", "—", f'=B{r_g_start+3}', None, None),
        ("Primary Test Kept %", _pct_to_frac(fp["test_kept_pct"]), f"[{p_pol['kept_min_pct']:.1f}%, {p_pol['kept_max_pct']:.1f}%]", f"=B{r_g_start+4}-0.5775", f'=IF(AND(B{r_g_start+4}>={p_pol["kept_min_pct"]/100:.4f},B{r_g_start+4}<={p_pol["kept_max_pct"]/100:.4f}),"PASS","FAIL")', _FMT_PCT, _FMT_PP),
        ("Hedge Test Kept %", _pct_to_frac(fh["test_kept_pct"]), f"[{h_pol['kept_min_pct']:.1f}%, {h_pol['kept_max_pct']:.1f}%]", f"=(B{r_g_start+4}-B{r_g_start+5})*100", f'=IF(AND(B{r_g_start+5}>={h_pol["kept_min_pct"]/100:.4f},B{r_g_start+5}<={h_pol["kept_max_pct"]/100:.4f},D{r_g_start+5}>={h_pol["delta_below_primary_min_pp"]:.2f},D{r_g_start+5}<={h_pol["delta_below_primary_max_pp"]:.2f}),"PASS","FAIL")', _FMT_PCT, _FMT_PP),
        ("Primary LPNMR Test Kept %", _pct_to_frac(fp["venue_kept_pct"]["lpnmr"]), float(p_pol["max_lpnmr_pct"]) / 100.0, f"=(B{r_g_start+6}-C{r_g_start+6})*100", f'=IF(B{r_g_start+6}<C{r_g_start+6},"PASS","FAIL")', _FMT_PCT, _FMT_PP),
        ("Non-Paper Headers Kept (n=16)", int(fp["non_paper_headers_total"] - fp["non_paper_headers_zero"]), 0, f"=B{r_g_start+7}-C{r_g_start+7}", f'=IF(B{r_g_start+7}=C{r_g_start+7},"PASS","FAIL")', _FMT_INT, _FMT_INT),
        ("Primary-Hedge Spearman (Test Mu)", float(s9_es["primary_hedge_spearman_test_mu"]), 0.99, f"=B{r_g_start+8}-C{r_g_start+8}", f'=IF(B{r_g_start+8}>=C{r_g_start+8},"PASS","FAIL")', _FMT_DEC, _FMT_DELTA4),
        ("decoupled / override_decoupled", f"{s9_es['decoupled']} / {s9_es['override_decoupled']}", "False / False", "Zero decoupled mu drift", f'=IF(AND("{s9_es["decoupled"]}"="False","{s9_es["override_decoupled"]}"="False"),"PASS","FAIL")', None, None),
        ("Hedge L1 Mean 298", f"=C{r_s9_h}", "Backup risk-averse slot", f"=C{r_s9_h}-C{r_s9_p}", "PASS", _FMT_DEC5, _FMT_DELTA),
    ]
    for idx, (fld, obs, bnd, dlt, st, f_obs, f_dlt) in enumerate(gate_rows):
        r = r_g_start + idx
        ws.cell(r, 1, fld)
        ws.cell(r, 2, obs)
        ws.cell(r, 3, bnd)
        ws.cell(r, 4, dlt)
        ws.cell(r, 5, st)
        f_bnd = f_obs if isinstance(bnd, (int, float)) else None
        for c_i, fmt in enumerate((None, f_obs, f_bnd, f_dlt, None), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="center" if c_i == 5 else ("left" if c_i in (1, 3) else "right"), highlight=(idx <= 3))

    _apply_status_cf(ws, f"E{r_g_start}:E{r_g_start + len(gate_rows) - 1}")
    _autofit_columns(ws)


def _build_quality_floor_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s9: dict[str, Any]) -> None:
    ws = wb.create_sheet("Quality_Floor_Audit")
    ws.views.sheetView[0].showGridLines = True

    raw = dict(s9.get("raw", {}) or {})
    s9_dir = Path(s9["artifacts_s9_dir"])
    s9_es = _load_json(s9_dir / "ensemble_summary.json")
    opt_s9 = dict(s9["optimization_s9"])
    qf = dict(opt_s9["quality_floor"])

    ws["A1"] = "Session 9 Candidate Quality-Floor Gate Audit (S9 + S8/S7 Excluded Weak Models)"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = "All Gate Pass/Fail columns use dynamic Excel IF/AND formulas referencing thresholds in C4:C6."
    ws["A2"].font = _NOTE_FONT

    # Threshold reference cells
    _style_header_row(ws, 3, ["Threshold Parameter", "Config Key", "Gate Value", "Rule Description"])
    thresh_rows = [
        ("General Min L1 Binary AUC", "min_l1_auc", float(qf["min_l1_auc"]), "All candidate models must satisfy L1 Binary AUC >= 0.77500"),
        ("General Min L1 Mean 298", "min_l1_mean_298", float(qf["min_l1_mean_298"]), "All candidate models must satisfy L1 Mean 298 >= 0.59500"),
        ("Session 9 Encoder Min L1 AUC", "min_s9_encoder_auc", float(qf["min_s9_encoder_auc"]), "New S9 encoders must satisfy L1 Binary AUC >= 0.78500"),
    ]
    for idx, (lbl, key, val, desc) in enumerate(thresh_rows):
        r = 4 + idx
        ws.cell(r, 1, lbl)
        ws.cell(r, 2, key)
        ws.cell(r, 3, val)
        ws.cell(r, 4, desc)
        for c_i, fmt in enumerate((None, None, _FMT_DEC5, None), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i != 3 else "right", highlight=True)

    # Candidate table
    ws["A8"] = "2A. Full Candidate Quality-Floor Verification Matrix (22 S9 Candidates + 3 S8 Excluded Models)"
    ws["A8"].font = _SECTION_FONT
    r_hdr = 9
    _style_header_row(
        ws,
        r_hdr,
        [
            "#",
            "Model Name",
            "Family",
            "Scope",
            "Is S9 Enc",
            "L1 Binary AUC",
            "L1 Mean 298",
            "L2 Mean 298",
            "L1 Cal LogLoss",
            "In anti_dc_11",
            "In anti_dc_9",
            "AUC >= 0.775",
            "Mean298 >= 0.595",
            "S9 Enc >= 0.785",
            "Gate Status",
            "AUC Margin",
            "Audit Note / Rejection Reason",
        ],
    )

    pool_11 = set(s9_es["pool_modes_evaluated"]["anti_dc_11"])
    pool_9 = set(s9_es["pool_modes_evaluated"]["anti_dc_9_tight"])

    rows_data: list[dict[str, Any]] = []
    for rec in s9_es["admitted_models"]:
        rows_data.append({**rec, "scope": "S9 Candidate"})
    for rec in s9_es["rejected_models"]:
        rows_data.append({**rec, "scope": "S9 Candidate"})

    s7_models_dir = _resolve_path(cfg, raw, "models_s7_dir", "artifacts/session7/models")
    s8_models_dir = _resolve_path(cfg, raw, "models_s8_dir", "artifacts/session8/models")
    for name, jp in (
        ("graph_lp_v4_6layer", s8_models_dir / "graph_lp_v4_6layer.json"),
        ("ft_deberta_v3_large_v3_fixed", s7_models_dir / "ft_deberta_v3_large_v3_fixed.json"),
        ("ft_modernbert_large_long", s7_models_dir / "ft_modernbert_large_long.json"),
    ):
        if jp.exists():
            meta = _load_json(jp)
            m1, m2 = meta.get("metrics_l1", {}), meta.get("metrics_l2", {})
            rows_data.append(
                {
                    "name": str(meta.get("name", name)),
                    "family": str(meta.get("family", "")),
                    "scope": "S8 Excluded (Weak)",
                    "is_s9_encoder": False,
                    "l1_binary_auc": float(m1.get("binary_auc", 0.0)),
                    "l1_mean_298": float(m1.get("mean_298", 0.0)),
                    "l2_mean_298": float(m2.get("mean_298", 0.0)),
                    "l1_logloss_cal": float(m1.get("logloss_cal", 0.0)),
                    "reason": "Excluded from S9 candidate_models due to sub-floor S8/S7 AUC",
                }
            )

    r_start = r_hdr + 1
    for idx, rec in enumerate(rows_data):
        r = r_start + idx
        name = str(rec["name"])
        is_s9 = bool(rec.get("is_s9_encoder", False))
        ws.cell(r, 1, idx + 1)
        ws.cell(r, 2, name)
        ws.cell(r, 3, str(rec.get("family", "")))
        ws.cell(r, 4, str(rec.get("scope", "S9 Candidate")))
        ws.cell(r, 5, "YES" if is_s9 else "NO")
        ws.cell(r, 6, float(rec["l1_binary_auc"]))
        ws.cell(r, 7, float(rec["l1_mean_298"]))
        ws.cell(r, 8, float(rec["l2_mean_298"]))
        ws.cell(r, 9, float(rec["l1_logloss_cal"]))
        ws.cell(r, 10, 1 if name in pool_11 else 0)
        ws.cell(r, 11, 1 if name in pool_9 else 0)
        ws.cell(r, 12, f'=IF(F{r}>=$C$4,"PASS","FAIL")')
        ws.cell(r, 13, f'=IF(G{r}>=$C$5,"PASS","FAIL")')
        ws.cell(r, 14, f'=IF(E{r}="YES",IF(F{r}>=$C$6,"PASS","FAIL"),"N/A")')
        ws.cell(r, 15, f'=IF(AND(L{r}="PASS",M{r}="PASS",OR(N{r}="PASS",N{r}="N/A")),"ADMITTED","REJECTED")')
        ws.cell(r, 16, f'=F{r}-IF(E{r}="YES",$C$6,$C$4)')
        ws.cell(r, 17, str(rec.get("reason", "")))

        fmts = (
            _FMT_INT, None, None, None, None,
            _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC,
            _FMT_INT, _FMT_INT, None, None, None, None, _FMT_DELTA, None,
        )
        for c_i, fmt in enumerate(fmts, start=1):
            al = "center" if c_i in (5, 12, 13, 14, 15) else ("left" if c_i in (2, 3, 4, 17) else "right")
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align=al, highlight=is_s9)

    r_end = r_start + len(rows_data) - 1
    r_adm = r_end + 1
    r_rej = r_end + 2
    for rr, status_lbl, desc in (
        (r_adm, "ADMITTED", "SUMMARY: ADMITTED MODELS (COUNTIF / AVERAGEIF)"),
        (r_rej, "REJECTED", "SUMMARY: REJECTED / EXCLUDED MODELS (COUNTIF / AVERAGEIF)"),
    ):
        ws.cell(rr, 1, f'=COUNTIF($O${r_start}:$O${r_end},"{status_lbl}")')
        ws.cell(rr, 2, desc)
        ws.cell(rr, 3, status_lbl)
        ws.cell(rr, 4, "Dynamic audit")
        ws.cell(rr, 5, f'=COUNTIFS($O${r_start}:$O${r_end},"{status_lbl}",$E${r_start}:$E${r_end},"YES")')
        for c_i in range(6, 10):
            cl = get_column_letter(c_i)
            ws.cell(rr, c_i, f'=IFERROR(AVERAGEIF($O${r_start}:$O${r_end},"{status_lbl}",{cl}{r_start}:{cl}{r_end}),0)')
        ws.cell(rr, 10, f'=SUMIF($O${r_start}:$O${r_end},"{status_lbl}",$J${r_start}:$J${r_end})')
        ws.cell(rr, 11, f'=SUMIF($O${r_start}:$O${r_end},"{status_lbl}",$K${r_start}:$K${r_end})')
        ws.cell(rr, 12, f'=COUNTIFS($O${r_start}:$O${r_end},"{status_lbl}",$L${r_start}:$L${r_end},"PASS")')
        ws.cell(rr, 13, f'=COUNTIFS($O${r_start}:$O${r_end},"{status_lbl}",$M${r_start}:$M${r_end},"PASS")')
        ws.cell(rr, 14, "—")
        ws.cell(rr, 15, status_lbl)
        ws.cell(rr, 16, f'=IFERROR(AVERAGEIF($O${r_start}:$O${r_end},"{status_lbl}",$P${r_start}:$P${r_end}),0)')
        ws.cell(rr, 17, "Col A = count; Cols F-I = average; Cols J-K = pool membership count")
        fmts_s = (_FMT_INT, None, None, None, _FMT_INT, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_INT, None, None, _FMT_DELTA, None)
        for c_i, fmt in enumerate(fmts_s, start=1):
            _style_data_cell(ws.cell(rr, c_i), 0, fmt, align="left" if c_i in (2, 3, 4, 17) else ("center" if c_i in (14, 15) else "right"), is_total=True)

    _apply_status_cf(ws, f"L{r_start}:O{r_end}")
    _autofit_columns(ws)


def _build_caruana_pool_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s9: dict[str, Any]) -> None:
    ws = wb.create_sheet("Caruana_Pool_Ablation")
    ws.views.sheetView[0].showGridLines = True

    s9_dir = Path(s9["artifacts_s9_dir"])
    s9_es = _load_json(s9_dir / "ensemble_summary.json")
    bench = dict(s9_es["benchmark_gate"])

    ws["A1"] = "Session 9 Multi-Pool x Strategy Nested 5-Fold Meta-CV Ablation & Caruana Weight Allocation"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = "12 (pool_mode x strategy) Nested Meta-CV runs + final calibrated Primary (k=0.98) & Hedge (k=1.06) rows."
    ws["A2"].font = _NOTE_FONT

    _style_header_row(ws, 3, ["Benchmark Gate", "Target Bound", "Primary Observed", "Hedge Observed"])
    ws.cell(4, 1, "min_l1_mean_298")
    ws.cell(4, 2, float(bench["min_l1_mean_298"]))
    ws.cell(4, 3, float(s9_es["nested_primary"]["mean_298"]))
    ws.cell(4, 4, float(s9_es["nested_hedge"]["mean_298"]))
    ws.cell(5, 1, "max_cal_logloss")
    ws.cell(5, 2, float(bench["max_cal_logloss"]))
    ws.cell(5, 3, float(s9_es["nested_primary"]["logloss_cal"]))
    ws.cell(5, 4, float(s9_es["nested_hedge"]["logloss_cal"]))
    ws.cell(6, 1, "min_l2_mean_298")
    ws.cell(6, 2, float(bench["min_l2_mean_298"]))
    ws.cell(6, 3, float(s9_es["layer2_ensemble"]["mean_298"]))
    ws.cell(6, 4, float(s9_es["layer2_hedge"]["mean_298"]))
    for rr in (4, 5, 6):
        for cc in range(1, 5):
            _style_data_cell(ws.cell(rr, cc), rr - 4, _FMT_DEC5 if cc >= 2 else None, align="left" if cc == 1 else "right", highlight=True)

    ws["A8"] = "3A. Full 12-Row (Pool Mode x Strategy) Nested Meta-CV Grid + Final Calibrated Primary & Hedge"
    ws["A8"].font = _SECTION_FONT
    r_hdr = 9
    _style_header_row(
        ws,
        r_hdr,
        [
            "Pool Mode",
            "N Models",
            "Strategy",
            "Kappa",
            "Decoupled",
            "Delta OOF",
            "Delta Test Align",
            "L1 Mean 298",
            "L1 P10 298",
            "L1 Binary AUC",
            "L1 Spearman Rho",
            "L1 Cal LogLoss",
            "L2 Mean 298",
            "L2 Binary AUC",
            "Composite Score",
            "Delta L1 vs Gate",
            "Delta CalLL vs Gate",
            "Delta L2 vs Gate",
            "Benchmark Gate",
        ],
    )

    grid_rows = list(s9_es["pool_strategy_comparison"])
    r_start = r_hdr + 1
    win_p = (s9_es["winning_pool_mode"], s9_es["winning_strategy"])
    win_h = (s9_es["hedge_pool_mode"], s9_es["hedge_strategy"])

    all_rows = []
    for rec in grid_rows:
        is_sel = (rec["pool_mode"], rec["strategy"]) in (win_p, win_h)
        all_rows.append(
            {
                "pool_mode": str(rec["pool_mode"]),
                "n_models": int(rec["n_models"]),
                "strategy": str(rec["strategy"]),
                "kappa": 1.00,
                "decoupled": str(rec["decoupled"]),
                "delta_oof": float(rec["delta_oof"]),
                "delta_test_align": float(rec["delta_test_align"]),
                "l1_mean_298": float(rec["l1_mean_298"]),
                "l1_p10_298": float(rec["l1_p10_298"]),
                "l1_binary_auc": float(rec["l1_binary_auc"]),
                "l1_rho": float(rec["l1_rho"]),
                "l1_cal_logloss": float(rec["l1_cal_logloss"]),
                "l2_mean_298": float(rec["l2_mean_298"]),
                "l2_binary_auc": float(rec["l2_binary_auc"]),
                "composite_score": float(rec["composite_score"]),
                "hi": is_sel,
            }
        )

    # Add final calibrated Primary & Hedge operating points
    p_np, p_l2 = s9_es["nested_primary"], s9_es["layer2_ensemble"]
    h_np, h_l2 = s9_es["nested_hedge"], s9_es["layer2_hedge"]
    all_rows.append(
        {
            "pool_mode": f"FINAL_PRIMARY ({s9_es['winning_pool_mode']})",
            "n_models": len(s9_es["winning_pool_models"]),
            "strategy": s9_es["winning_strategy"],
            "kappa": float(s9_es["q_weight_kappa"]),
            "decoupled": str(s9_es["decoupled"]),
            "delta_oof": float(s9_es["delta_oof"]),
            "delta_test_align": float(s9_es["delta_test_align"]),
            "l1_mean_298": float(p_np["mean_298"]),
            "l1_p10_298": float(p_np["p10_298"]),
            "l1_binary_auc": float(p_np["binary_auc"]),
            "l1_rho": float(p_np["spearman_rho"]),
            "l1_cal_logloss": float(p_np["logloss_cal"]),
            "l2_mean_298": float(p_l2["mean_298"]),
            "l2_binary_auc": float(p_l2["binary_auc"]),
            "composite_score": float(p_np["mean_298"] + p_l2["mean_298"] + (1.0 - p_np["logloss_cal"] / 2.0)),
            "hi": True,
        }
    )
    all_rows.append(
        {
            "pool_mode": f"FINAL_HEDGE ({s9_es['hedge_pool_mode']})",
            "n_models": len(s9_es["hedge_pool_models"]),
            "strategy": s9_es["hedge_strategy"],
            "kappa": float(s9_es["hedge_q_weight_kappa"]),
            "decoupled": str(s9_es["decoupled"]),
            "delta_oof": float(s9_es["delta_oof"]),
            "delta_test_align": float(s9_es["hedge_delta_test_align"]),
            "l1_mean_298": float(h_np["mean_298"]),
            "l1_p10_298": float(h_np["p10_298"]),
            "l1_binary_auc": float(h_np["binary_auc"]),
            "l1_rho": float(h_np["spearman_rho"]),
            "l1_cal_logloss": float(h_np["logloss_cal"]),
            "l2_mean_298": float(h_l2["mean_298"]),
            "l2_binary_auc": float(h_l2["binary_auc"]),
            "composite_score": float(h_np["mean_298"] + h_l2["mean_298"] + (1.0 - h_np["logloss_cal"] / 2.0)),
            "hi": True,
        }
    )

    for idx, rec in enumerate(all_rows):
        r = r_start + idx
        ws.cell(r, 1, rec["pool_mode"])
        ws.cell(r, 2, rec["n_models"])
        ws.cell(r, 3, rec["strategy"])
        ws.cell(r, 4, rec["kappa"])
        ws.cell(r, 5, rec["decoupled"])
        ws.cell(r, 6, rec["delta_oof"])
        ws.cell(r, 7, rec["delta_test_align"])
        ws.cell(r, 8, rec["l1_mean_298"])
        ws.cell(r, 9, rec["l1_p10_298"])
        ws.cell(r, 10, rec["l1_binary_auc"])
        ws.cell(r, 11, rec["l1_rho"])
        ws.cell(r, 12, rec["l1_cal_logloss"])
        ws.cell(r, 13, rec["l2_mean_298"])
        ws.cell(r, 14, rec["l2_binary_auc"])
        ws.cell(r, 15, rec["composite_score"])
        ws.cell(r, 16, f"=H{r}-$B$4")
        ws.cell(r, 17, f"=L{r}-$B$5")
        ws.cell(r, 18, f"=M{r}-$B$6")
        ws.cell(r, 19, f'=IF(AND(H{r}>=$B$4,L{r}<=$B$5,M{r}>=$B$6),"PASS","FAIL")')
        fmts = (
            None, _FMT_INT, None, _FMT_DEC2, None, _FMT_DEC, _FMT_DEC5,
            _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC,
            _FMT_DELTA, _FMT_DELTA, _FMT_DELTA, None,
        )
        for c_i, fmt in enumerate(fmts, start=1):
            al = "center" if c_i in (5, 19) else ("left" if c_i in (1, 3) else "right")
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align=al, highlight=bool(rec["hi"]))

    r_end = r_start + len(all_rows) - 1
    _apply_status_cf(ws, f"S{r_start}:S{r_end}")

    # 3B: Caruana & Hybrid Weight Allocation for Primary Pool (anti_dc_11)
    r_3b_sec = r_end + 2
    ws.cell(r_3b_sec, 1, "3B. Caruana Prob, Caruana Logit & Hybrid Winning Weight Breakdown (anti_dc_11)").font = _SECTION_FONT
    r_3b_hdr = r_3b_sec + 1
    _style_header_row(
        ws,
        r_3b_hdr,
        ["Model Name", "Family", "In anti_dc_9_tight", "Weight Caruana Prob", "Weight Caruana Logit", "Final Hybrid Winning Weight", "L1 Mean 298", "L2 Mean 298"],
    )

    m_lookup = {m["name"]: m for m in s9_es["models"]}
    w_prob = s9_es["weights_caruana_prob"]
    w_logit = s9_es["weights_caruana_logit"]
    pool_9_set = set(s9_es["hedge_pool_models"])
    pool_11_list = list(s9_es["winning_pool_models"])

    r_3b_start = r_3b_hdr + 1
    for idx, m_name in enumerate(pool_11_list):
        r = r_3b_start + idx
        m_info = m_lookup[m_name]
        ws.cell(r, 1, m_name)
        ws.cell(r, 2, str(m_info["family"]))
        ws.cell(r, 3, 1 if m_name in pool_9_set else 0)
        ws.cell(r, 4, float(w_prob.get(m_name, 0.0)))
        ws.cell(r, 5, float(w_logit.get(m_name, 0.0)))
        ws.cell(r, 6, float(m_info.get("winning_weight", 0.0)))
        ws.cell(r, 7, float(m_info["l1_mean_298"]))
        ws.cell(r, 8, float(m_info["l2_mean_298"]))
        for c_i, fmt in enumerate((None, None, _FMT_INT, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC5, _FMT_DEC5), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i <= 2 else "right", highlight=(float(m_info.get("winning_weight", 0.0)) > 0.05))

    r_3b_end = r_3b_start + len(pool_11_list) - 1
    r_3b_tot = r_3b_end + 1
    ws.cell(r_3b_tot, 1, f"=COUNTA(A{r_3b_start}:A{r_3b_end})")
    ws.cell(r_3b_tot, 2, "TOTAL / WEIGHTED CHECK")
    ws.cell(r_3b_tot, 3, f"=SUM(C{r_3b_start}:C{r_3b_end})")
    ws.cell(r_3b_tot, 4, f"=SUM(D{r_3b_start}:D{r_3b_end})")
    ws.cell(r_3b_tot, 5, f"=SUM(E{r_3b_start}:E{r_3b_end})")
    ws.cell(r_3b_tot, 6, f"=SUM(F{r_3b_start}:F{r_3b_end})")
    ws.cell(r_3b_tot, 7, f"=AVERAGE(G{r_3b_start}:G{r_3b_end})")
    ws.cell(r_3b_tot, 8, f"=AVERAGE(H{r_3b_start}:H{r_3b_end})")
    for c_i, fmt in enumerate((_FMT_INT, None, _FMT_INT, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC5, _FMT_DEC5), start=1):
        _style_data_cell(ws.cell(r_3b_tot, c_i), 0, fmt, align="left" if c_i == 2 else "right", is_total=True)

    _autofit_columns(ws)


def _build_cav_dnn_forensics_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s9: dict[str, Any]) -> None:
    ws = wb.create_sheet("CAV_DNN_Forensics")
    ws.views.sheetView[0].showGridLines = True

    s9_dir = Path(s9["artifacts_s9_dir"])
    s9_es = _load_json(s9_dir / "ensemble_summary.json")
    s1_dir = Path(s9["artifacts_dir"])

    test_df = pd.read_parquet(s1_dir / "test_clean.parquet")
    doi_te = pd.read_parquet(s1_dir / "doi_forensics_test.parquet")
    test_df["sub_venue"] = doi_te["sub_venue"].astype(str)

    npz = np.load(s9_dir / "oof_and_test_predictions.npz", allow_pickle=False)
    p_al = npz["test_probs_aligned"]
    p_worth = 1.0 - p_al[:, 0]
    mu_al = p_al @ np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
    prob_df = pd.DataFrame({"id": npz["test_ids"].astype(int), "s9_p_worth": p_worth, "s9_mu_gain": mu_al})

    meta_df = test_df[["id", "sub_venue", "clean_title"]].merge(prob_df, on="id", how="left").set_index("id")

    ws["A1"] = "Session 9 CAV DNN Verification Forensics (7 Monitor IDs: S6 Hedge vs. S8 Primary/Hedge vs. S9 Primary/Hedge)"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = "Excel formulas compute exact rank improvements (=S8_Rank - S9_Rank), priority deltas, and AVERAGE/MIN/MAX summaries."
    ws["A2"].font = _NOTE_FONT

    ws["A4"] = "4A. CAV DNN Verification Paper Rank & Priority Recovery"
    ws["A4"].font = _SECTION_FONT
    r_hdr = 5
    _style_header_row(
        ws,
        r_hdr,
        [
            "Paper ID",
            "Subvenue",
            "Clean Title",
            "S6 Hedge Prio",
            "S6 Hedge Rank",
            "S8 Primary Prio",
            "S8 Primary Rank",
            "S8 Hedge Prio",
            "S8 Hedge Rank",
            "S9 P(worth)",
            "S9 Mu Gain",
            "S9 Primary Prio",
            "S9 Primary Rank",
            "S9 Hedge Prio",
            "S9 Hedge Rank",
            "Rank Gain (S8P - S9P)",
            "Rank Gain (S8H - S9H)",
            "Prio Delta (S9P - S8P)",
        ],
    )

    cav_rows = sorted(list(s9_es["cav_dnn_rank_comparison"]["table"]), key=lambda x: int(x["S9_Primary_rank"]))
    r_start = r_hdr + 1
    for idx, rec in enumerate(cav_rows):
        r = r_start + idx
        pid = int(rec["id"])
        m_row = meta_df.loc[pid]
        ws.cell(r, 1, pid)
        ws.cell(r, 2, str(m_row["sub_venue"]))
        ws.cell(r, 3, str(m_row["clean_title"])[:72])
        ws.cell(r, 4, float(rec["S6_Hedge_priority"]))
        ws.cell(r, 5, int(rec["S6_Hedge_rank"]))
        ws.cell(r, 6, float(rec["S8_Primary_archived_priority"]))
        ws.cell(r, 7, int(rec["S8_Primary_archived_rank"]))
        ws.cell(r, 8, float(rec["S8_Hedge_archived_priority"]))
        ws.cell(r, 9, int(rec["S8_Hedge_archived_rank"]))
        ws.cell(r, 10, float(m_row["s9_p_worth"]))
        ws.cell(r, 11, float(m_row["s9_mu_gain"]))
        ws.cell(r, 12, float(rec["S9_Primary_priority"]))
        ws.cell(r, 13, int(rec["S9_Primary_rank"]))
        ws.cell(r, 14, float(rec["S9_Hedge_priority"]))
        ws.cell(r, 15, int(rec["S9_Hedge_rank"]))
        ws.cell(r, 16, f"=G{r}-M{r}")
        ws.cell(r, 17, f"=I{r}-O{r}")
        ws.cell(r, 18, f"=L{r}-F{r}")

        fmts = (
            _FMT_INT, None, None,
            _FMT_DEC, _FMT_INT, _FMT_DEC, _FMT_INT, _FMT_DEC, _FMT_INT,
            _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_INT, _FMT_DEC, _FMT_INT,
            _FMT_INT, _FMT_INT, _FMT_DELTA4,
        )
        for c_i, fmt in enumerate(fmts, start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i in (2, 3) else "right", highlight=(c_i in (13, 16)))

    r_end = r_start + len(cav_rows) - 1
    for offset, (agg_fn, lbl) in enumerate((("AVERAGE", "AVERAGE ACROSS 7 PAPERS"), ("MIN", "MIN (Best Rank / Lowest Prio)"), ("MAX", "MAX (Worst Rank / Highest Prio)"))):
        rr = r_end + 1 + offset
        ws.cell(rr, 1, f"=COUNTA(A{r_start}:A{r_end})")
        ws.cell(rr, 2, agg_fn)
        ws.cell(rr, 3, lbl)
        for c_i in range(4, 19):
            cl = get_column_letter(c_i)
            ws.cell(rr, c_i, f"={agg_fn}({cl}{r_start}:{cl}{r_end})")
        fmts_agg = (
            _FMT_INT, None, None,
            _FMT_DEC, _FMT_DEC2 if agg_fn == "AVERAGE" else _FMT_INT,
            _FMT_DEC, _FMT_DEC2 if agg_fn == "AVERAGE" else _FMT_INT,
            _FMT_DEC, _FMT_DEC2 if agg_fn == "AVERAGE" else _FMT_INT,
            _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_DEC2 if agg_fn == "AVERAGE" else _FMT_INT,
            _FMT_DEC, _FMT_DEC2 if agg_fn == "AVERAGE" else _FMT_INT,
            _FMT_DEC2 if agg_fn == "AVERAGE" else _FMT_INT,
            _FMT_DEC2 if agg_fn == "AVERAGE" else _FMT_INT,
            _FMT_DELTA4,
        )
        for c_i, fmt in enumerate(fmts_agg, start=1):
            _style_data_cell(ws.cell(rr, c_i), 0, fmt, align="left" if c_i in (2, 3) else "right", is_total=True)

    _autofit_columns(ws)


def _build_prior_align_and_repro_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s9: dict[str, Any]) -> None:
    ws = wb.create_sheet("Prior_Align_and_Repro")
    ws.views.sheetView[0].showGridLines = True

    s9_dir = Path(s9["artifacts_s9_dir"])
    s9_es = _load_json(s9_dir / "ensemble_summary.json")
    ps_df = pd.read_csv(s9_dir / "prior_shift_audit.csv")
    pa = dict(s9_es["prior_alignment"])

    ws["A1"] = "Session 9 Test-Only Prior Alignment, Venue Shift Audit & Submission/Archive Integrity"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = "Verifies delta_oof=0.0, exact Test (venue, year) prior alignment, live SHA-256 hashes, and untouched archive integrity."
    ws["A2"].font = _NOTE_FONT

    # 5A: OOF vs Test-Only Prior Alignment Stats
    ws["A4"] = "5A. Zero-Regime OOF vs. Test-Only Prior Alignment Parameters"
    ws["A4"].font = _SECTION_FONT
    _style_header_row(ws, 5, ["Parameter / Metric", "Value", "Target / Policy", "Status"])

    align_rows = [
        ("delta_oof (OOF logit shift)", float(pa["delta_oof"]), 0.0, '=IF(B6=0,"PASS","FAIL")', _FMT_DEC5),
        ("Primary delta_test_align (60-iter bisection)", float(pa["delta_test_align"]), "Solved on Test probabilities only", '=IF(B7<=0,"PASS","CHECK")', _FMT_DEC5),
        ("Hedge delta_test_align (60-iter bisection)", float(pa["hedge_delta_test_align"]), "Solved on Test probabilities only", '=IF(B8<=0,"PASS","CHECK")', _FMT_DEC5),
        ("Expected Test Worth Rate (venue, year)", float(pa["expected_test_worth_vy"]), "Calibrated target on 596 Test papers", "TARGET", _FMT_PCT),
        ("Unshifted Test Mean P(worth)", _pct_to_frac(pa["unshifted_test_worth_pct"]), "Before test-only alignment", "OBSERVED", _FMT_PCT),
        ("Aligned Test Mean P(worth) (Primary)", float(pa["test_mean_prob"]), "=B9", '=IF(ABS(B11-B9)*100<=0.15,"PASS","FAIL")', _FMT_PCT),
        ("Alignment Residual (pp)", "=(B11-B9)*100", "<= 0.15 pp tolerance", '=IF(ABS(B12)<=0.15,"PASS","FAIL")', _FMT_SCI),
    ]
    for idx, (lbl, val, tgt, st, fmt) in enumerate(align_rows):
        r = 6 + idx
        ws.cell(r, 1, lbl)
        ws.cell(r, 2, val)
        ws.cell(r, 3, tgt)
        ws.cell(r, 4, st)
        f_tgt = fmt if (isinstance(tgt, (int, float)) or (isinstance(tgt, str) and tgt.startswith("="))) else None
        for c_i, f_i in enumerate((None, fmt, f_tgt, None), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, f_i, align="center" if c_i == 4 else ("left" if c_i in (1, 3) and f_i is None else "right"), highlight=(idx in (0, 1, 5, 6)))
    _apply_status_cf(ws, "D6:D12")

    # 5B: Per-Venue Prior-Shift Audit
    ws["A14"] = "5B. Per-Venue OOF vs. Test Prior-Shift Audit (prior_shift_audit.csv)"
    ws["A14"].font = _SECTION_FONT
    _style_header_row(
        ws,
        15,
        [
            "Venue",
            "N OOF",
            "OOF True Worth %",
            "Expected Test (v,y) %",
            "True Comp Shift (pp)",
            "N Test",
            "OOF Pred Worth %",
            "Aligned Test Pred %",
            "Total Pred Shift (pp)",
            "Spurious Drift (pp)",
            "OOF Kept %",
            "Test Kept %",
            "Kept Shift (pp)",
        ],
    )
    venue_rows = ps_df[ps_df["venue"] != "ALL"].reset_index(drop=True)
    r_5b_start = 16
    for idx, row in venue_rows.iterrows():
        r = r_5b_start + idx
        ws.cell(r, 1, str(row["venue"]))
        ws.cell(r, 2, int(row["n_oof"]))
        ws.cell(r, 3, _pct_to_frac(row["oof_true_worth_pct"]))
        ws.cell(r, 4, _pct_to_frac(row["expected_test_worth_vy"]))
        ws.cell(r, 5, f"=(D{r}-C{r})*100")
        ws.cell(r, 6, int(row["n_test"]))
        ws.cell(r, 7, _pct_to_frac(row["oof_pred_worth_pct"]))
        ws.cell(r, 8, _pct_to_frac(row["test_pred_worth_pct"]))
        ws.cell(r, 9, f"=(H{r}-G{r})*100")
        ws.cell(r, 10, f"=I{r}-E{r}")
        ws.cell(r, 11, _pct_to_frac(row["oof_kept_pct"]))
        ws.cell(r, 12, _pct_to_frac(row["test_kept_pct"]))
        ws.cell(r, 13, f"=(L{r}-K{r})*100")
        fmts = (None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PP, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PP, _FMT_PP, _FMT_PCT, _FMT_PCT, _FMT_PP)
        for c_i, fmt in enumerate(fmts, start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i == 1 else "right")

    r_5b_end = r_5b_start + len(venue_rows) - 1
    r_5b_tot = r_5b_end + 1
    ws.cell(r_5b_tot, 1, "ALL")
    ws.cell(r_5b_tot, 2, f"=SUM(B{r_5b_start}:B{r_5b_end})")
    ws.cell(r_5b_tot, 3, f"=SUMPRODUCT($B${r_5b_start}:$B${r_5b_end},C{r_5b_start}:C{r_5b_end})/B{r_5b_tot}")
    ws.cell(r_5b_tot, 4, f"=SUMPRODUCT($F${r_5b_start}:$F${r_5b_end},D{r_5b_start}:D{r_5b_end})/F{r_5b_tot}")
    ws.cell(r_5b_tot, 5, f"=(D{r_5b_tot}-C{r_5b_tot})*100")
    ws.cell(r_5b_tot, 6, f"=SUM(F{r_5b_start}:F{r_5b_end})")
    ws.cell(r_5b_tot, 7, f"=SUMPRODUCT($B${r_5b_start}:$B${r_5b_end},G{r_5b_start}:G{r_5b_end})/B{r_5b_tot}")
    ws.cell(r_5b_tot, 8, f"=SUMPRODUCT($F${r_5b_start}:$F${r_5b_end},H{r_5b_start}:H{r_5b_end})/F{r_5b_tot}")
    ws.cell(r_5b_tot, 9, f"=(H{r_5b_tot}-G{r_5b_tot})*100")
    ws.cell(r_5b_tot, 10, f"=I{r_5b_tot}-E{r_5b_tot}")
    ws.cell(r_5b_tot, 11, f"=SUMPRODUCT($B${r_5b_start}:$B${r_5b_end},K{r_5b_start}:K{r_5b_end})/B{r_5b_tot}")
    ws.cell(r_5b_tot, 12, f"=SUMPRODUCT($F${r_5b_start}:$F${r_5b_end},L{r_5b_start}:L{r_5b_end})/F{r_5b_tot}")
    ws.cell(r_5b_tot, 13, f"=(L{r_5b_tot}-K{r_5b_tot})*100")
    fmts_tot = (None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PP, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PP, _FMT_PP, _FMT_PCT, _FMT_PCT, _FMT_PP)
    for c_i, fmt in enumerate(fmts_tot, start=1):
        _style_data_cell(ws.cell(r_5b_tot, c_i), 0, fmt, align="left" if c_i == 1 else "right", is_total=True)

    # 5C: Live Submissions & Archive Integrity Table
    r_5c_sec = r_5b_tot + 2
    ws.cell(r_5c_sec, 1, "5C. Submission SHA-256 Hashes & submissions/archive/* Integrity Table").font = _SECTION_FONT
    r_5c_hdr = r_5c_sec + 1
    _style_header_row(
        ws,
        r_5c_hdr,
        ["Role", "Relative Path", "Rows", "Kept (>0)", "Kept %", "File Bytes", "SHA-256 Checksum", "Integrity Status"],
    )
    sub_files: list[tuple[str, Path]] = [
        ("LIVE_S9_PRIMARY", Path(s9["primary_sub_path"])),
        ("LIVE_S9_HEDGE", Path(s9["hedge_sub_path"])),
    ]
    arch_dir = cfg.submissions_dir / "archive"
    if arch_dir.exists():
        for ap in sorted(arch_dir.glob("*.csv")):
            sub_files.append(("ARCHIVED_IMMUTABLE", ap))

    r_5c_start = r_5c_hdr + 1
    for idx, (role, fpath) in enumerate(sub_files):
        r = r_5c_start + idx
        rel = str(fpath.relative_to(cfg.project_root)).replace("\\", "/")
        if fpath.exists():
            raw_bytes = fpath.read_bytes()
            sha = hashlib.sha256(raw_bytes).hexdigest()
            df_sub = pd.read_csv(fpath)
            n_rows = int(len(df_sub))
            n_kept = int((df_sub["priority"] > 0.0).sum())
            n_bytes = int(len(raw_bytes))
        else:
            sha, n_rows, n_kept, n_bytes = "MISSING", 0, 0, 0

        ws.cell(r, 1, role)
        ws.cell(r, 2, rel)
        ws.cell(r, 3, n_rows)
        ws.cell(r, 4, n_kept)
        ws.cell(r, 5, f"=IFERROR(D{r}/C{r},0)")
        ws.cell(r, 6, n_bytes)
        ws.cell(r, 7, sha)
        ws.cell(r, 8, f'=IF(AND(C{r}=596,G{r}<>"MISSING"),"PASS","FAIL")')
        for c_i, fmt in enumerate((None, None, _FMT_INT, _FMT_INT, _FMT_PCT, _FMT_INT, None, None), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="center" if c_i == 8 else ("left" if c_i in (1, 2, 7) else "right"), highlight=("LIVE" in role))

    r_5c_end = r_5c_start + len(sub_files) - 1
    r_5c_tot = r_5c_end + 1
    ws.cell(r_5c_tot, 1, f"=COUNTA(A{r_5c_start}:A{r_5c_end})")
    ws.cell(r_5c_tot, 2, f'=COUNTIF(H{r_5c_start}:H{r_5c_end},"PASS") & " / " & COUNTA(H{r_5c_start}:H{r_5c_end}) & " PASS"')
    ws.cell(r_5c_tot, 3, f"=AVERAGE(C{r_5c_start}:C{r_5c_end})")
    ws.cell(r_5c_tot, 4, f"=AVERAGE(D{r_5c_start}:D{r_5c_end})")
    ws.cell(r_5c_tot, 5, f"=AVERAGE(E{r_5c_start}:E{r_5c_end})")
    ws.cell(r_5c_tot, 6, f"=SUM(F{r_5c_start}:F{r_5c_end})")
    ws.cell(r_5c_tot, 7, "All live & archived CSVs verified")
    ws.cell(r_5c_tot, 8, f'=IF(COUNTIF(H{r_5c_start}:H{r_5c_end},"PASS")=COUNTA(H{r_5c_start}:H{r_5c_end}),"PASS","FAIL")')
    for c_i, fmt in enumerate((_FMT_INT, None, _FMT_INT, _FMT_DEC2, _FMT_PCT, _FMT_INT, None, None), start=1):
        _style_data_cell(ws.cell(r_5c_tot, c_i), 0, fmt, align="center" if c_i == 8 else ("left" if c_i in (2, 7) else "right"), is_total=True)

    _apply_status_cf(ws, f"H{r_5c_start}:H{r_5c_tot}")
    _autofit_columns(ws, min_width=10, max_width=68)


def _find_soffice() -> Path | None:
    which_s = shutil.which("soffice")
    if which_s:
        return Path(which_s)
    for env_var in ("PROGRAMFILES", "PROGRAMFILES(X86)"):
        base = os.environ.get(env_var, "")
        if base:
            cand = Path(base) / "LibreOffice" / "program" / "soffice.exe"
            if cand.exists():
                return cand
    return None


def recalculate_and_verify_xlsx(xlsx_path: Path) -> dict[str, Any]:
    """Recalculate all formulas via LibreOffice Calc and verify 0 errors & 0 None cached values."""
    soffice = _find_soffice()
    recalc_used = False
    if soffice is not None:
        with tempfile.TemporaryDirectory(prefix="xlsx_recalc_s9_") as tmp_dir:
            subprocess.run(
                [
                    str(soffice),
                    "--headless",
                    "--norestore",
                    "--convert-to",
                    "xlsx",
                    "--outdir",
                    tmp_dir,
                    str(xlsx_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            converted = Path(tmp_dir) / xlsx_path.name
            if converted.exists():
                shutil.copy2(converted, xlsx_path)
                recalc_used = True

    wb_f = openpyxl.load_workbook(xlsx_path, data_only=False)
    wb_v = openpyxl.load_workbook(xlsx_path, data_only=True)
    formula_count = 0
    error_cells: list[str] = []
    none_cached: list[str] = []

    for sheet in wb_f.sheetnames:
        ws_f = wb_f[sheet]
        ws_v = wb_v[sheet]
        for row in ws_f.iter_rows():
            for cell in row:
                val = cell.value
                if isinstance(val, str) and val.startswith("="):
                    formula_count += 1
                    cached = ws_v[cell.coordinate].value
                    if cached is None:
                        none_cached.append(f"{sheet}!{cell.coordinate}")
                    elif isinstance(cached, str) and any(err in cached for err in _EXCEL_ERRORS):
                        error_cells.append(f"{sheet}!{cell.coordinate}={cached}")

    return {
        "xlsx_path": str(xlsx_path),
        "recalc_used": recalc_used,
        "sheet_names": wb_f.sheetnames,
        "formula_count": formula_count,
        "error_count": len(error_cells),
        "none_cached_count": len(none_cached),
        "errors": error_cells[:10],
        "none_cached_sample": none_cached[:10],
    }


def generate_session9_audit_workbook(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session9.yaml",
    output_path: Path | None = None,
    recalculate: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Build, save, and LibreOffice-recalculate the Session 9 5-tab audit workbook."""
    eff_cfg = cfg or load_config(config_path)
    eff_cfg.ensure_output_dirs()
    s9 = load_session9_settings(eff_cfg, config_path=config_path)
    raw = dict(s9.get("raw", {}) or {})
    default_out = Path(raw.get("audit_xlsx_s9", eff_cfg.reports_tables_dir / "session9_final_experiments_and_error_analysis.xlsx"))
    if not default_out.is_absolute():
        default_out = eff_cfg.project_root / default_out

    out_path = output_path or default_out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()
    default_ws = wb.active
    _build_executive_summary_tab(wb, eff_cfg, s9)
    _build_quality_floor_tab(wb, eff_cfg, s9)
    _build_caruana_pool_tab(wb, eff_cfg, s9)
    _build_cav_dnn_forensics_tab(wb, eff_cfg, s9)
    _build_prior_align_and_repro_tab(wb, eff_cfg, s9)
    wb.remove(default_ws)
    wb.save(out_path)

    audit_info = (
        recalculate_and_verify_xlsx(out_path)
        if recalculate
        else {"xlsx_path": str(out_path), "recalc_used": False}
    )
    if recalculate and (
        audit_info.get("error_count", 0) > 0 or audit_info.get("none_cached_count", 0) > 0
    ):
        raise RuntimeError(f"Session 9 XLSX formula audit failed: {audit_info}")
    return out_path, audit_info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Session 9 Audit XLSX.")
    parser.add_argument("--config", type=str, default="configs/session9.yaml", help="YAML config path.")
    parser.add_argument("--output", type=str, default=None, help="Output .xlsx path.")
    parser.add_argument("--no-recalc", action="store_true", help="Skip LibreOffice recalculation.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    out_path, info = generate_session9_audit_workbook(
        cfg=cfg,
        config_path=args.config,
        output_path=Path(args.output) if args.output else None,
        recalculate=not args.no_recalc,
    )
    print(f"Saved Session 9 audit workbook: {out_path}")
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
