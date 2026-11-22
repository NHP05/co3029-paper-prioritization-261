"""Generate Session 3 Enrichment, 9-Pillar Ablation, Calibration Fix & Prior-Shift Audit Workbook.

Outputs ``reports/tables/session3_enrichment_and_new_pillars_audit.xlsx`` with 3 tabs:
1. ``Coverage_Parity_Audit``
2. ``Session3_9Pillar_Ablation``
3. ``Postprocess_Fix_And_PriorShift``

Uses Excel-2007-compatible dynamic formulas only (SUM, AVERAGE, MAX, MIN, IF, AND,
IFERROR, ABS) and recalculates cached values via LibreOffice Calc.
"""

from __future__ import annotations

import argparse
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

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd

from src.utils.config import ProjectConfig, load_config

_FONT_FAMILY = "Arial"
_NAVY_FILL = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
_ZEBRA_FILL = PatternFill(start_color="F4F6F9", end_color="F4F6F9", fill_type="solid")
_TOTAL_FILL = PatternFill(start_color="E2E8F0", end_color="E2E8F0", fill_type="solid")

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
_FMT_PP = "+0.00;-0.00;0.00"
_FMT_DELTA = "+0.0000;-0.0000;0.0000"

_EXCEL_ERRORS = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "Err:")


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
) -> None:
    cell.font = _TOTAL_FONT if is_total else _BODY_FONT
    if is_total:
        cell.fill = _TOTAL_FILL
        cell.border = _TOTAL_BORDER
    else:
        if row_offset % 2 == 1:
            cell.fill = _ZEBRA_FILL
        cell.border = _CELL_BORDER
    cell.alignment = Alignment(horizontal=align, vertical="center")
    if num_format:
        cell.number_format = num_format


def _autofit_columns(ws: Any, min_width: int = 10, max_width: int = 44) -> None:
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
                best_len = max(best_len, len(s) + 3)
        ws.column_dimensions[col_letter].width = min(max_width, best_len)


def _pct_frac(val: Any) -> float:
    v = float(val or 0.0)
    return v / 100.0 if v > 1.0 else v


def _build_coverage_parity_tab(
    wb: openpyxl.Workbook, audit: dict[str, Any]
) -> None:
    ws = wb.create_sheet(title="Coverage_Parity_Audit")
    ws.views.sheetView[0].showGridLines = True

    ws["A1"] = "Session 3 Symmetric Multi-Source Scholarly Enrichment & Parity Audit"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = (
        f"Source: data/external/enrichment_audit.json | Fetched UTC: {audit.get('fetched_utc', 'N/A')} | "
        f"Total Rows: {int(audit.get('total_rows', 0)):,}"
    )
    ws["A2"].font = _NOTE_FONT

    # --- 1A: Overall & Split Parity Summary ---
    ws["A4"] = "1A. Split-Level Coverage & Parity Gate Checks"
    ws["A4"].font = _SECTION_FONT
    _style_header_row(
        ws,
        5,
        [
            "Split",
            "N_All",
            "N_Real_Papers",
            "Has_Abstract",
            "Has_TLDR",
            "Has_Abs_or_TLDR",
            "Has_Refs",
            "Real_Abs_or_TLDR",
            "Real_Refs",
            "Recovered_Authors",
        ],
    )
    split_keys = (
        ("overall", "Overall (Train+Test)"),
        ("train_all", "Train All (id >= 1)"),
        ("train_ge713", "Train Eval (id >= 713)"),
        ("test", "Test (596)"),
    )
    start_1a = 6
    for idx, (k, label) in enumerate(split_keys):
        r = start_1a + idx
        blk = audit.get(k, {}) or {}
        ws.cell(r, 1, label)
        ws.cell(r, 2, int(blk.get("n_all", 0)))
        ws.cell(r, 3, int(blk.get("n_real_papers", 0)))
        ws.cell(r, 4, _pct_frac(blk.get("has_abstract_pct", 0.0)))
        ws.cell(r, 5, _pct_frac(blk.get("has_tldr_pct", 0.0)))
        ws.cell(r, 6, _pct_frac(blk.get("has_abstract_or_tldr_pct", 0.0)))
        ws.cell(r, 7, _pct_frac(blk.get("has_refs_pct", 0.0)))
        ws.cell(r, 8, _pct_frac(blk.get("real_has_abstract_or_tldr_pct", 0.0)))
        ws.cell(r, 9, _pct_frac(blk.get("real_has_refs_pct", 0.0)))
        ws.cell(r, 10, _pct_frac(blk.get("recovered_authors_pct", 0.0)))
        fmts = [None, _FMT_INT, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT]
        for c, fmt in enumerate(fmts, start=1):
            _style_data_cell(ws.cell(r, c), idx, fmt, align="left" if c == 1 else "right")

    # Parity Gate Formula Row (Train ge713 row 8 vs Test row 9)
    r_gate = start_1a + len(split_keys)
    ws.cell(r_gate, 1, "Parity Diff |Train_ge713 - Test|")
    ws.cell(r_gate, 2, "=B8+B9")
    ws.cell(r_gate, 3, "=C8+C9")
    ws.cell(r_gate, 4, "=ABS(D8-D9)")
    ws.cell(r_gate, 5, "=ABS(E8-E9)")
    ws.cell(r_gate, 6, "=ABS(F8-F9)")
    ws.cell(r_gate, 7, "=ABS(G8-G9)")
    ws.cell(r_gate, 8, "=ABS(H8-H9)")
    ws.cell(r_gate, 9, "=ABS(I8-I9)")
    ws.cell(r_gate, 10, '=IF(AND(F8>=0.9,F9>=0.9,ABS(F8-F9)<=0.03,G8>=0.85,G9>=0.85),"PASS","FAIL")')
    for c, fmt in enumerate([None, _FMT_INT, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT, None], start=1):
        _style_data_cell(ws.cell(r_gate, c), 0, fmt, align="left" if c == 1 else ("center" if c == 10 else "right"), is_total=True)

    # --- 1B: Per-Venue Train>=713 vs Test Parity ---
    sec_1b = r_gate + 2
    ws.cell(sec_1b, 1, "1B. Per-Venue Parity Audit (Train id >= 713 vs Test 596)").font = _SECTION_FONT
    _style_header_row(
        ws,
        sec_1b + 1,
        [
            "Venue",
            "Train_N",
            "Test_N",
            "Train_AbsTLDR",
            "Test_AbsTLDR",
            "AbsDiff_AbsTLDR",
            "Train_Refs",
            "Test_Refs",
            "AbsDiff_Refs",
            "Train_Real_AbsTLDR",
            "Test_Real_AbsTLDR",
            "AbsDiff_Real",
        ],
    )
    pv_tr = (audit.get("per_venue", {}) or {}).get("train_ge713", {}) or {}
    pv_te = (audit.get("per_venue", {}) or {}).get("test", {}) or {}
    start_1b = sec_1b + 2
    venues = ("cav", "kr", "lics", "lpnmr")
    for idx, v in enumerate(venues):
        r = start_1b + idx
        d_tr = pv_tr.get(v, {}) or {}
        d_te = pv_te.get(v, {}) or {}
        ws.cell(r, 1, v.upper())
        ws.cell(r, 2, int(d_tr.get("n_all", 0)))
        ws.cell(r, 3, int(d_te.get("n_all", 0)))
        ws.cell(r, 4, _pct_frac(d_tr.get("has_abstract_or_tldr_pct", 0.0)))
        ws.cell(r, 5, _pct_frac(d_te.get("has_abstract_or_tldr_pct", 0.0)))
        ws.cell(r, 6, f"=ABS(D{r}-E{r})")
        ws.cell(r, 7, _pct_frac(d_tr.get("has_refs_pct", 0.0)))
        ws.cell(r, 8, _pct_frac(d_te.get("has_refs_pct", 0.0)))
        ws.cell(r, 9, f"=ABS(G{r}-H{r})")
        ws.cell(r, 10, _pct_frac(d_tr.get("real_has_abstract_or_tldr_pct", 0.0)))
        ws.cell(r, 11, _pct_frac(d_te.get("real_has_abstract_or_tldr_pct", 0.0)))
        ws.cell(r, 12, f"=ABS(J{r}-K{r})")
        fmts_1b = [None, _FMT_INT, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT]
        for c, fmt in enumerate(fmts_1b, start=1):
            _style_data_cell(ws.cell(r, c), idx, fmt, align="left" if c == 1 else "right")

    end_1b = start_1b + len(venues) - 1
    r_tot_1b = end_1b + 1
    ws.cell(r_tot_1b, 1, "ALL (Sum N / Mean Rates)")
    ws.cell(r_tot_1b, 2, f"=SUM(B{start_1b}:B{end_1b})")
    ws.cell(r_tot_1b, 3, f"=SUM(C{start_1b}:C{end_1b})")
    ws.cell(r_tot_1b, 4, f"=IFERROR(SUMPRODUCT(B{start_1b}:B{end_1b},D{start_1b}:D{end_1b})/B{r_tot_1b},0)")
    ws.cell(r_tot_1b, 5, f"=IFERROR(SUMPRODUCT(C{start_1b}:C{end_1b},E{start_1b}:E{end_1b})/C{r_tot_1b},0)")
    ws.cell(r_tot_1b, 6, f"=ABS(D{r_tot_1b}-E{r_tot_1b})")
    ws.cell(r_tot_1b, 7, f"=IFERROR(SUMPRODUCT(B{start_1b}:B{end_1b},G{start_1b}:G{end_1b})/B{r_tot_1b},0)")
    ws.cell(r_tot_1b, 8, f"=IFERROR(SUMPRODUCT(C{start_1b}:C{end_1b},H{start_1b}:H{end_1b})/C{r_tot_1b},0)")
    ws.cell(r_tot_1b, 9, f"=ABS(G{r_tot_1b}-H{r_tot_1b})")
    ws.cell(r_tot_1b, 10, f"=AVERAGE(J{start_1b}:J{end_1b})")
    ws.cell(r_tot_1b, 11, f"=AVERAGE(K{start_1b}:K{end_1b})")
    ws.cell(r_tot_1b, 12, f"=MAX(L{start_1b}:L{end_1b})")
    for c, fmt in enumerate([None, _FMT_INT, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT], start=1):
        _style_data_cell(ws.cell(r_tot_1b, c), 0, fmt, align="left" if c == 1 else "right", is_total=True)

    # --- 1C: Abstract Source Counts ---
    sec_1c = r_tot_1b + 2
    ws.cell(sec_1c, 1, "1C. Abstract / TL;DR Source Breakdown (3,090 Rows)").font = _SECTION_FONT
    _style_header_row(ws, sec_1c + 1, ["Source", "Row_Count", "Share_of_Total"])
    src_counts = audit.get("abstract_source_counts", {}) or {}
    src_items = list(src_counts.items())
    start_1c = sec_1c + 2
    end_1c = start_1c + len(src_items) - 1
    r_tot_1c = end_1c + 1
    for idx, (src_name, cnt) in enumerate(src_items):
        r = start_1c + idx
        ws.cell(r, 1, str(src_name))
        ws.cell(r, 2, int(cnt))
        ws.cell(r, 3, f"=IFERROR(B{r}/B${r_tot_1c},0)")
        _style_data_cell(ws.cell(r, 1), idx, None, align="left")
        _style_data_cell(ws.cell(r, 2), idx, _FMT_INT, align="right")
        _style_data_cell(ws.cell(r, 3), idx, _FMT_PCT, align="right")

    ws.cell(r_tot_1c, 1, "TOTAL")
    ws.cell(r_tot_1c, 2, f"=SUM(B{start_1c}:B{end_1c})")
    ws.cell(r_tot_1c, 3, f"=SUM(C{start_1c}:C{end_1c})")
    _style_data_cell(ws.cell(r_tot_1c, 1), 0, None, align="left", is_total=True)
    _style_data_cell(ws.cell(r_tot_1c, 2), 0, _FMT_INT, align="right", is_total=True)
    _style_data_cell(ws.cell(r_tot_1c, 3), 0, _FMT_PCT, align="right", is_total=True)

    _autofit_columns(ws)


def _build_ablation_tab(
    wb: openpyxl.Workbook,
    summary: dict[str, Any],
) -> None:
    ws = wb.create_sheet(title="Session3_9Pillar_Ablation")
    ws.views.sheetView[0].showGridLines = True

    ws["A1"] = "Session 3 9-Pillar Stepwise Ablation, Multi-Field Sparse & Gate 3 Reference Blend"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = (
        "Evaluated strictly on Layer 1 (5x5 Repeated StratifiedGroupKFold, id>=713, 1000x298-split) "
        "and Layer 2 (Author-GroupKFold). Deltas referenced against Session 2 Final Primary."
    )
    ws["A2"].font = _NOTE_FONT

    # Reference baseline row in Row 4-5 so every table formula references real cells
    ws["A4"] = "Session 2 Benchmark Reference (used by formula deltas)"
    ws["A4"].font = _SECTION_FONT
    _style_header_row(
        ws,
        5,
        ["Reference_Name", "Ref_L1_Mean298", "Ref_L1_AUC", "Ref_L1_LogLossCal", "Ref_Sparse_298", "Ref_Sparse_AUC"],
    )
    ws.cell(6, 1, "Session 2 Nested Primary / Sparse Baseline")
    ws.cell(6, 2, 0.6201)
    ws.cell(6, 3, 0.8108)
    ws.cell(6, 4, 1.1939)
    ws.cell(6, 5, 0.5927)
    ws.cell(6, 6, 0.7607)
    for c, fmt in enumerate([None, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC], start=1):
        _style_data_cell(ws.cell(6, c), 0, fmt, align="left" if c == 1 else "right")

    # --- 2A: 9-Pillar Stepwise & Standalone Ablation ---
    ws["A8"] = "2A. 9-Pillar Stepwise & Standalone Ablation (Ordinal LogReg & Conservative LightGBM)"
    ws["A8"].font = _SECTION_FONT
    _style_header_row(
        ws,
        9,
        [
            "Stage",
            "Model_Type",
            "N_Cols",
            "L1_Mean_298",
            "Delta_vs_S2_298",
            "L1_P10_298",
            "L1_Mean_Q",
            "L1_Mean_R",
            "L1_Kept_Pct",
            "L1_AUC",
            "Delta_vs_S2_AUC",
            "L1_Spearman",
            "L1_LogLoss_Cal",
            "Delta_vs_S2_LL",
            "L2_Mean_298",
            "L2_AUC",
        ],
    )

    abl_rows = list(summary.get("ablation_9pillars", []) or [])
    start_2a = 10
    for idx, row in enumerate(abl_rows):
        r = start_2a + idx
        ws.cell(r, 1, str(row.get("stage", "")))
        ws.cell(r, 2, str(row.get("model_type", "")))
        ws.cell(r, 3, int(row.get("n_features", 0)))
        ws.cell(r, 4, float(row.get("l1_mean_298", 0.0)))
        ws.cell(r, 5, f"=D{r}-$B$6")
        ws.cell(r, 6, float(row.get("l1_p10_298", 0.0)))
        ws.cell(r, 7, float(row.get("l1_mean_Q", 0.0)))
        ws.cell(r, 8, float(row.get("l1_mean_R", 0.0)))
        ws.cell(r, 9, _pct_frac(row.get("l1_kept_pct", 0.0)))
        ws.cell(r, 10, float(row.get("l1_binary_auc", 0.0)))
        ws.cell(r, 11, f"=J{r}-$C$6")
        ws.cell(r, 12, float(row.get("l1_spearman_rho", 0.0)))
        ws.cell(r, 13, float(row.get("l1_logloss_cal", 0.0)))
        ws.cell(r, 14, f"=M{r}-$D$6")
        ws.cell(r, 15, float(row.get("l2_mean_298", 0.0)))
        ws.cell(r, 16, float(row.get("l2_binary_auc", 0.0)))
        fmts = [
            None, None, _FMT_INT, _FMT_DEC, _FMT_DELTA, _FMT_DEC,
            _FMT_DEC, _FMT_DEC, _FMT_PCT, _FMT_DEC, _FMT_DELTA,
            _FMT_DEC, _FMT_DEC, _FMT_DELTA, _FMT_DEC, _FMT_DEC,
        ]
        for c, fmt in enumerate(fmts, start=1):
            _style_data_cell(ws.cell(r, c), idx, fmt, align="left" if c <= 2 else "right")

    end_2a = start_2a + max(0, len(abl_rows) - 1)
    r_tot_2a = end_2a + 1
    ws.cell(r_tot_2a, 1, "Best / Summary")
    ws.cell(r_tot_2a, 2, "MAX/MIN")
    ws.cell(r_tot_2a, 3, f"=MAX(C{start_2a}:C{end_2a})")
    ws.cell(r_tot_2a, 4, f"=MAX(D{start_2a}:D{end_2a})")
    ws.cell(r_tot_2a, 5, f"=MAX(E{start_2a}:E{end_2a})")
    ws.cell(r_tot_2a, 6, f"=MAX(F{start_2a}:F{end_2a})")
    ws.cell(r_tot_2a, 7, f"=MAX(G{start_2a}:G{end_2a})")
    ws.cell(r_tot_2a, 8, f"=MAX(H{start_2a}:H{end_2a})")
    ws.cell(r_tot_2a, 9, f"=AVERAGE(I{start_2a}:I{end_2a})")
    ws.cell(r_tot_2a, 10, f"=MAX(J{start_2a}:J{end_2a})")
    ws.cell(r_tot_2a, 11, f"=MAX(K{start_2a}:K{end_2a})")
    ws.cell(r_tot_2a, 12, f"=MAX(L{start_2a}:L{end_2a})")
    ws.cell(r_tot_2a, 13, f"=MIN(M{start_2a}:M{end_2a})")
    ws.cell(r_tot_2a, 14, f"=MIN(N{start_2a}:N{end_2a})")
    ws.cell(r_tot_2a, 15, f"=MAX(O{start_2a}:O{end_2a})")
    ws.cell(r_tot_2a, 16, f"=MAX(P{start_2a}:P{end_2a})")
    for c, fmt in enumerate(
        [None, None, _FMT_INT, _FMT_DEC, _FMT_DELTA, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_PCT, _FMT_DEC, _FMT_DELTA, _FMT_DEC, _FMT_DEC, _FMT_DELTA, _FMT_DEC, _FMT_DEC],
        start=1,
    ):
        _style_data_cell(ws.cell(r_tot_2a, c), 0, fmt, align="left" if c <= 2 else "right", is_total=True)

    # --- 2B: Multi-Field Sparse Linear Remediation (Bug 2) ---
    sec_2b = r_tot_2a + 2
    ws.cell(sec_2b, 1, "2B. Multi-Field Sparse Linear Remediation (Bug 2: Independent L2 Blocks & CV Weights)").font = _SECTION_FONT
    _style_header_row(
        ws,
        sec_2b + 1,
        ["Sparse_Variant", "N_Sparse_Cols", "L1_Mean_298", "Delta_vs_S2_Sparse", "L1_AUC", "Delta_AUC", "L1_Spearman", "L1_LogLoss_Cal", "L2_Mean_298"],
    )
    sp_rows = list(summary.get("sparse_comparison", []) or [])
    start_2b = sec_2b + 2
    for idx, row in enumerate(sp_rows):
        r = start_2b + idx
        ws.cell(r, 1, str(row.get("variant", "")))
        ws.cell(r, 2, int(row.get("n_cols", 0)))
        ws.cell(r, 3, float(row.get("l1_mean_298", 0.0)))
        ws.cell(r, 4, f"=C{r}-$E$6")
        ws.cell(r, 5, float(row.get("l1_binary_auc", 0.0)))
        ws.cell(r, 6, f"=E{r}-$F$6")
        ws.cell(r, 7, float(row.get("l1_spearman_rho", 0.0)))
        ws.cell(r, 8, float(row.get("l1_logloss_cal", 0.0)))
        ws.cell(r, 9, float(row.get("l2_mean_298", 0.0)))
        for c, fmt in enumerate([None, _FMT_INT, _FMT_DEC, _FMT_DELTA, _FMT_DEC, _FMT_DELTA, _FMT_DEC, _FMT_DEC, _FMT_DEC], start=1):
            _style_data_cell(ws.cell(r, c), idx, fmt, align="left" if c == 1 else "right")

    end_2b = start_2b + max(0, len(sp_rows) - 1)
    r_tot_2b = end_2b + 1
    ws.cell(r_tot_2b, 1, "Best Multi-Field Sparse")
    ws.cell(r_tot_2b, 2, f"=MAX(B{start_2b}:B{end_2b})")
    ws.cell(r_tot_2b, 3, f"=MAX(C{start_2b}:C{end_2b})")
    ws.cell(r_tot_2b, 4, f"=MAX(D{start_2b}:D{end_2b})")
    ws.cell(r_tot_2b, 5, f"=MAX(E{start_2b}:E{end_2b})")
    ws.cell(r_tot_2b, 6, f"=MAX(F{start_2b}:F{end_2b})")
    ws.cell(r_tot_2b, 7, f"=MAX(G{start_2b}:G{end_2b})")
    ws.cell(r_tot_2b, 8, f"=MIN(H{start_2b}:H{end_2b})")
    ws.cell(r_tot_2b, 9, f"=MAX(I{start_2b}:I{end_2b})")
    for c, fmt in enumerate([None, _FMT_INT, _FMT_DEC, _FMT_DELTA, _FMT_DEC, _FMT_DELTA, _FMT_DEC, _FMT_DEC, _FMT_DEC], start=1):
        _style_data_cell(ws.cell(r_tot_2b, c), 0, fmt, align="left" if c == 1 else "right", is_total=True)

    # --- 2C: Gate 3 Reference Blend Summary ---
    sec_2c = r_tot_2b + 2
    ws.cell(sec_2c, 1, "2C. Gate 3 Reference Blend Summary (Nested 5-Fold Meta-CV vs Session 2 Final)").font = _SECTION_FONT
    _style_header_row(
        ws,
        sec_2c + 1,
        ["Blend_View", "Mean_298", "Delta_vs_S2_298", "P10_298", "Mean_Q", "Mean_R", "Kept_Pct", "Binary_AUC", "Delta_vs_S2_AUC", "Cal_LogLoss", "Delta_vs_S2_LL", "Spearman_Rho"],
    )
    g3 = summary.get("gate3_reference_blend", {}) or {}
    blend_views = (
        ("Gate3 Nested Primary (override_decoupled)", g3.get("nested_primary", {})),
        ("Gate3 Nested Hedge (Pure mu-prefix)", g3.get("nested_hedge", {})),
        ("Gate3 Full-Fit Primary", g3.get("full_primary", {})),
        ("Gate3 Layer 2 Author-GroupKFold", g3.get("layer2_ensemble", {})),
    )
    start_2c = sec_2c + 2
    for idx, (label, d) in enumerate(blend_views):
        r = start_2c + idx
        ws.cell(r, 1, label)
        ws.cell(r, 2, float(d.get("mean_298", 0.0)))
        ws.cell(r, 3, f"=B{r}-$B$6")
        ws.cell(r, 4, float(d.get("p10_298", 0.0)))
        ws.cell(r, 5, float(d.get("mean_Q", 0.0)))
        ws.cell(r, 6, float(d.get("mean_R", 0.0)))
        ws.cell(r, 7, _pct_frac(d.get("mean_kept_pct", 0.0)))
        ws.cell(r, 8, float(d.get("binary_auc", 0.0)))
        ws.cell(r, 9, f"=H{r}-$C$6")
        ws.cell(r, 10, float(d.get("logloss_cal", 0.0)))
        ws.cell(r, 11, f"=J{r}-$D$6")
        ws.cell(r, 12, float(d.get("spearman_rho", 0.0)))
        for c, fmt in enumerate(
            [None, _FMT_DEC, _FMT_DELTA, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_PCT, _FMT_DEC, _FMT_DELTA, _FMT_DEC, _FMT_DELTA, _FMT_DEC],
            start=1,
        ):
            _style_data_cell(ws.cell(r, c), idx, fmt, align="left" if c == 1 else "right")

    _autofit_columns(ws)


def _build_postprocess_prior_tab(
    wb: openpyxl.Workbook,
    summary: dict[str, Any],
) -> None:
    ws = wb.create_sheet(title="Postprocess_Fix_And_PriorShift")
    ws.views.sheetView[0].showGridLines = True

    ws["A1"] = "Session 3 Post-Processing Calibration Fix & Train-vs-Test Prior Shift Audit"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = "Bug 1 (Platt+Affine+Logit-T fallback + Pure mu-prefix Hedge) & Bug 3 (Venue Prior-Shift Diagnostic)."
    ws["A2"].font = _NOTE_FONT

    # --- 3A: Postprocess Fix Comparison ---
    ws["A4"] = "3A. Postprocess Calibration Fix Comparison (Session 2 & Session 3)"
    ws["A4"].font = _SECTION_FONT
    _style_header_row(
        ws,
        5,
        [
            "Ensemble_Variant",
            "Postprocess_Mode",
            "Mean_298",
            "Std_298",
            "P10_298",
            "Mean_Q",
            "Mean_R",
            "Harmonic_Check",
            "Kept_Pct",
            "Binary_AUC",
            "Binary_LogLoss",
            "Cal_LogLoss_5C",
            "L2_Mean_298",
        ],
    )
    pp_rows = list(summary.get("postprocess_fix_comparison", []) or [])
    start_3a = 6
    for idx, row in enumerate(pp_rows):
        r = start_3a + idx
        ws.cell(r, 1, str(row.get("ensemble", "")))
        ws.cell(r, 2, str(row.get("mode", "")))
        ws.cell(r, 3, float(row.get("mean_298", 0.0)))
        ws.cell(r, 4, float(row.get("std_298", 0.0)))
        ws.cell(r, 5, float(row.get("p10_298", 0.0)))
        ws.cell(r, 6, float(row.get("mean_Q", 0.0)))
        ws.cell(r, 7, float(row.get("mean_R", 0.0)))
        ws.cell(r, 8, f"=IFERROR(2*F{r}*G{r}/(F{r}+G{r}),0)")
        ws.cell(r, 9, _pct_frac(row.get("mean_kept_pct", 0.0)))
        ws.cell(r, 10, float(row.get("binary_auc", 0.0)))
        ws.cell(r, 11, float(row.get("binary_logloss", 0.0)))
        ws.cell(r, 12, float(row.get("logloss_cal", 0.0)))
        ws.cell(r, 13, float(row.get("l2_mean_298", 0.0)))
        fmts = [None, None, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC]
        for c, fmt in enumerate(fmts, start=1):
            _style_data_cell(ws.cell(r, c), idx, fmt, align="left" if c <= 2 else "right")

    end_3a = start_3a + max(0, len(pp_rows) - 1)

    # --- 3B: Train-vs-Test Prior Shift Audit ---
    sec_3b = end_3a + 2
    ws.cell(sec_3b, 1, "3B. Train (OOF id>=713) vs Test (596) Prior Shift Audit (In-Memory Gate 3 Blend)").font = _SECTION_FONT
    _style_header_row(
        ws,
        sec_3b + 1,
        [
            "Venue",
            "N_OOF",
            "OOF_True_Worth_Pct",
            "OOF_Pred_Worth_Pct",
            "OOF_Cal_Gap_pp",
            "OOF_Kept_Pct",
            "N_Test",
            "Test_Pred_Worth_Pct",
            "Test_Kept_Pct",
            "Pred_Worth_Shift_pp",
            "Kept_Shift_pp",
        ],
    )
    ps_rows = list(summary.get("prior_shift_audit", []) or [])
    start_3b = sec_3b + 2
    for idx, row in enumerate(ps_rows):
        r = start_3b + idx
        is_all = str(row.get("venue", "")).upper() == "ALL"
        ws.cell(r, 1, str(row.get("venue", "")))
        ws.cell(r, 2, int(row.get("n_oof", 0)))
        ws.cell(r, 3, float(row.get("oof_true_worth_pct", 0.0)))
        ws.cell(r, 4, float(row.get("oof_pred_worth_pct", 0.0)))
        ws.cell(r, 5, f"=D{r}-C{r}")
        ws.cell(r, 6, float(row.get("oof_kept_pct", 0.0)))
        ws.cell(r, 7, int(row.get("n_test", 0)))
        ws.cell(r, 8, float(row.get("test_pred_worth_pct", 0.0)))
        ws.cell(r, 9, float(row.get("test_kept_pct", 0.0)))
        ws.cell(r, 10, f"=H{r}-D{r}")
        ws.cell(r, 11, f"=I{r}-F{r}")
        fmts_3b = [None, _FMT_INT, "0.00", "0.00", _FMT_PP, "0.00", _FMT_INT, "0.00", "0.00", _FMT_PP, _FMT_PP]
        for c, fmt in enumerate(fmts_3b, start=1):
            _style_data_cell(ws.cell(r, c), idx, fmt, align="left" if c == 1 else "right", is_total=is_all)

    end_3b = start_3b + max(0, len(ps_rows) - 1)

    # --- 3C: Gate 3 Calibration & Simplex Weights ---
    sec_3c = end_3b + 2
    ws.cell(sec_3c, 1, "3C. Gate 3 Calibration Parameters & Simplex Ensemble Weights").font = _SECTION_FONT
    _style_header_row(
        ws,
        sec_3c + 1,
        ["Model_Name", "Weight_Probs", "Weight_p_worth", "Weight_mu_gain"],
    )
    g3 = summary.get("gate3_reference_blend", {}) or {}
    wp = g3.get("weights_probs", {}) or {}
    wpw = g3.get("weights_p", {}) or {}
    wmu = g3.get("weights_mu", {}) or {}
    models = list(wp.keys())
    start_3c = sec_3c + 2
    for idx, m in enumerate(models):
        r = start_3c + idx
        ws.cell(r, 1, str(m))
        ws.cell(r, 2, float(wp.get(m, 0.0)))
        ws.cell(r, 3, float(wpw.get(m, 0.0)))
        ws.cell(r, 4, float(wmu.get(m, 0.0)))
        for c, fmt in enumerate([None, _FMT_DEC, _FMT_DEC, _FMT_DEC], start=1):
            _style_data_cell(ws.cell(r, c), idx, fmt, align="left" if c == 1 else "right")

    end_3c = start_3c + max(0, len(models) - 1)
    r_tot_3c = end_3c + 1
    ws.cell(r_tot_3c, 1, "Simplex Weight Sum")
    ws.cell(r_tot_3c, 2, f"=SUM(B{start_3c}:B{end_3c})")
    ws.cell(r_tot_3c, 3, f"=SUM(C{start_3c}:C{end_3c})")
    ws.cell(r_tot_3c, 4, f"=SUM(D{start_3c}:D{end_3c})")
    for c, fmt in enumerate([None, _FMT_DEC, _FMT_DEC, _FMT_DEC], start=1):
        _style_data_cell(ws.cell(r_tot_3c, c), 0, fmt, align="left" if c == 1 else "right", is_total=True)

    # Calibration scalars next to simplex table
    r_cal_hdr = sec_3c + 1
    ws.cell(r_cal_hdr, 6, "Calibration_Param").font = _HEADER_FONT
    ws.cell(r_cal_hdr, 6).fill = _NAVY_FILL
    ws.cell(r_cal_hdr, 6).alignment = Alignment(horizontal="center", vertical="center")
    ws.cell(r_cal_hdr, 6).border = _CELL_BORDER
    ws.cell(r_cal_hdr, 7, "Fitted_Value").font = _HEADER_FONT
    ws.cell(r_cal_hdr, 7).fill = _NAVY_FILL
    ws.cell(r_cal_hdr, 7).alignment = Alignment(horizontal="center", vertical="center")
    ws.cell(r_cal_hdr, 7).border = _CELL_BORDER

    platt = g3.get("platt_p", {}) or {}
    aff = g3.get("affine_mu", {}) or {}
    cal_items = [
        ("temperature_probs", float(g3.get("temperature", 1.0))),
        ("platt_a_p", float(platt.get("a", 1.0))),
        ("platt_b_p", float(platt.get("b", 0.0))),
        ("affine_a_mu", float(aff.get("a", 1.0))),
        ("affine_b_mu", float(aff.get("b", 0.0))),
    ]
    for idx, (cname, cval) in enumerate(cal_items):
        r = start_3c + idx
        ws.cell(r, 6, cname)
        ws.cell(r, 7, cval)
        _style_data_cell(ws.cell(r, 6), idx, None, align="left")
        _style_data_cell(ws.cell(r, 7), idx, _FMT_DEC, align="right")

    _autofit_columns(ws)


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
        with tempfile.TemporaryDirectory(prefix="xlsx_s3_recalc_") as tmp_dir:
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
        "formula_count": formula_count,
        "error_count": len(error_cells),
        "none_cached_count": len(none_cached),
        "errors": error_cells[:10],
        "none_cached_sample": none_cached[:10],
    }


def generate_session3_audit_workbook(
    cfg: ProjectConfig | None = None,
    output_path: Path | None = None,
    recalculate: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Build, save, and recalculate the Session 3 audit workbook."""
    cfg = cfg or load_config("configs/session3.yaml")
    cfg.ensure_output_dirs()
    root = cfg.project_root

    audit_path = root / "data" / "external" / "enrichment_audit.json"
    summary_path = root / "artifacts" / "session3" / "session3_gate3_summary.json"
    if not audit_path.exists():
        raise FileNotFoundError(f"Missing enrichment audit JSON: {audit_path}")
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing Session 3 Gate 3 summary JSON: {summary_path}")

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    out_path = output_path or (
        cfg.reports_tables_dir / "session3_enrichment_and_new_pillars_audit.xlsx"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()
    default_ws = wb.active
    _build_coverage_parity_tab(wb, audit)
    _build_ablation_tab(wb, summary)
    _build_postprocess_prior_tab(wb, summary)
    wb.remove(default_ws)
    wb.save(out_path)

    audit_info = (
        recalculate_and_verify_xlsx(out_path)
        if recalculate
        else {"xlsx_path": str(out_path), "recalc_used": False}
    )
    return out_path, audit_info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Session 3 Audit XLSX.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--no-recalc", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config or "configs/session3.yaml")
    out_path, info = generate_session3_audit_workbook(
        cfg=cfg,
        output_path=Path(args.output) if args.output else None,
        recalculate=not args.no_recalc,
    )
    print(f"Saved Session 3 audit workbook: {out_path}")
    print(json.dumps(info, indent=2))
    if info.get("recalc_used") and (info.get("error_count", 0) > 0 or info.get("none_cached_count", 0) > 0):
        raise RuntimeError(f"XLSX formula audit failed: {info}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
