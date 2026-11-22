"""Generate the Session 1 EDA, Baseline Forensics, and Feature Ablation Audit Workbook.

Outputs ``reports/tables/session1_eda_and_feature_audit.xlsx`` with three tabs:
1. ``Distribution_Shift``
2. ``Baseline_064833_Forensics``
3. ``Feature_Inventory_Ablation``

Uses Excel-2007-compatible dynamic formulas only (SUM, AVERAGE, COUNTIF, SUMIF,
AVERAGEIF, IFERROR, MAX, MIN, SUMPRODUCT) for clean LibreOffice recalculation.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd

from src.features.doi_forensics import build_doi_forensic_features
from src.optimization.metrics import compute_oracle_ceiling
from src.utils.config import ProjectConfig, load_config
from src.utils.io_cleaner import clean_dataframe, load_raw_datasets

# Consistent palette & styles (Arial throughout)
_FONT_FAMILY = "Arial"
_NAVY_FILL = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
_SUBHEADER_FILL = PatternFill(start_color="2C5282", end_color="2C5282", fill_type="solid")
_ZEBRA_FILL = PatternFill(start_color="F4F6F9", end_color="F4F6F9", fill_type="solid")
_TOTAL_FILL = PatternFill(start_color="E2E8F0", end_color="E2E8F0", fill_type="solid")
_META_FILL = PatternFill(start_color="EDF2F7", end_color="EDF2F7", fill_type="solid")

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
                # Approximate formatted width for formulas
                best_len = max(best_len, 14)
            else:
                best_len = max(best_len, len(s) + 3)
        ws.column_dimensions[col_letter].width = min(max_width, best_len)


def _build_distribution_shift_tab(
    wb: openpyxl.Workbook,
    tr: pd.DataFrame,
    te: pd.DataFrame,
    doi_tr: pd.DataFrame,
    doi_te: pd.DataFrame,
    cfg: ProjectConfig,
) -> None:
    ws = wb.create_sheet(title="Distribution_Shift")
    ws.views.sheetView[0].showGridLines = True

    ws["A1"] = "Session 1 Distribution Shift & Data Forensic Audit"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = (
        f"ID Threshold = {cfg.id_threshold} | Train N = {len(tr):,} | Test N = {len(te):,} | "
        f"Generated UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')}"
    )
    ws["A2"].font = _NOTE_FONT

    # --- Table 1A: Regime Overview ---
    ws["A4"] = "1A. Regime Comparison (Train id < 713 vs Train id >= 713 vs Test)"
    ws["A4"].font = _SECTION_FONT
    headers_1a = [
        "Regime",
        "Total_Papers",
        "Train_Share",
        "Worthwhile_gt1",
        "Worthwhile_Rate",
        "Label_1_Count",
        "Label_5_Count",
        "Sum_Labels",
        "Mean_Label",
        "Missing_Author_N",
        "Missing_Author_Rate",
        "Non_Paper_Header_N",
        "Corrupted_CEUR_N",
    ]
    _style_header_row(ws, 5, headers_1a)

    tr_lt = tr[tr["is_ge_713"] == 0]
    tr_ge = tr[tr["is_ge_713"] == 1]

    def _regime_vals(df_sub: pd.DataFrame, is_train_sub: bool) -> list[Any]:
        n = int(len(df_sub))
        worth = int((df_sub["Label"] > 1).sum()) if is_train_sub else 0
        l1 = int((df_sub["Label"] == 1).sum()) if is_train_sub else 0
        l5 = int((df_sub["Label"] == 5).sum()) if is_train_sub else 0
        sum_lbl = int(df_sub["Label"].sum()) if is_train_sub else 0
        miss_a = int(df_sub["is_author_missing"].sum())
        non_p = int(df_sub["is_non_paper_header"].sum())
        ceur = int(df_sub["is_corrupted_ceur_url"].sum())
        return [n, worth, l1, l5, sum_lbl, miss_a, non_p, ceur]

    lt_vals = _regime_vals(tr_lt, True)
    ge_vals = _regime_vals(tr_ge, True)
    te_vals = _regime_vals(te, False)

    # Row 6: Train < 713, Row 7: Train >= 713, Row 8: Train Total, Row 9: Test
    regime_rows = [
        (6, f"Train (id < {cfg.id_threshold})", lt_vals, True),
        (7, f"Train (id >= {cfg.id_threshold})", ge_vals, True),
    ]
    for idx, (r, name, vals, has_lbl) in enumerate(regime_rows):
        n, worth, l1, l5, sum_lbl, miss_a, non_p, ceur = vals
        ws.cell(r, 1, name)
        ws.cell(r, 2, n)
        ws.cell(r, 3, f"=IFERROR(B{r}/$B$8, 0)")
        ws.cell(r, 4, worth)
        ws.cell(r, 5, f"=IFERROR(D{r}/B{r}, 0)")
        ws.cell(r, 6, l1)
        ws.cell(r, 7, l5)
        ws.cell(r, 8, sum_lbl)
        ws.cell(r, 9, f"=IFERROR(H{r}/B{r}, 0)")
        ws.cell(r, 10, miss_a)
        ws.cell(r, 11, f"=IFERROR(J{r}/B{r}, 0)")
        ws.cell(r, 12, non_p)
        ws.cell(r, 13, ceur)

        fmts = [None, _FMT_INT, _FMT_PCT, _FMT_INT, _FMT_PCT, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_DEC, _FMT_INT, _FMT_PCT, _FMT_INT, _FMT_INT]
        for c in range(1, 14):
            _style_data_cell(ws.cell(r, c), idx, fmts[c - 1], align="left" if c == 1 else "right")

    # Row 8: Train All (Total via formulas)
    ws.cell(8, 1, "Train All (Combined)")
    ws.cell(8, 2, "=SUM(B6:B7)")
    ws.cell(8, 3, "=IFERROR(B8/$B$8, 0)")
    ws.cell(8, 4, "=SUM(D6:D7)")
    ws.cell(8, 5, "=IFERROR(D8/B8, 0)")
    ws.cell(8, 6, "=SUM(F6:F7)")
    ws.cell(8, 7, "=SUM(G6:G7)")
    ws.cell(8, 8, "=SUM(H6:H7)")
    ws.cell(8, 9, "=IFERROR(H8/B8, 0)")
    ws.cell(8, 10, "=SUM(J6:J7)")
    ws.cell(8, 11, "=IFERROR(J8/B8, 0)")
    ws.cell(8, 12, "=SUM(L6:L7)")
    ws.cell(8, 13, "=SUM(M6:M7)")
    fmts_1a = [None, _FMT_INT, _FMT_PCT, _FMT_INT, _FMT_PCT, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_DEC, _FMT_INT, _FMT_PCT, _FMT_INT, _FMT_INT]
    for c in range(1, 14):
        _style_data_cell(ws.cell(8, c), 0, fmts_1a[c - 1], align="left" if c == 1 else "right", is_total=True)

    # Row 9: Test (unlabeled)
    n, _, _, _, _, miss_a, non_p, ceur = te_vals
    ws.cell(9, 1, f"Test (id >= {cfg.id_threshold}, unlabeled)")
    ws.cell(9, 2, n)
    ws.cell(9, 3, 0.0)
    ws.cell(9, 4, 0)
    ws.cell(9, 5, 0.0)
    ws.cell(9, 6, 0)
    ws.cell(9, 7, 0)
    ws.cell(9, 8, 0)
    ws.cell(9, 9, 0.0)
    ws.cell(9, 10, miss_a)
    ws.cell(9, 11, f"=IFERROR(J9/B9, 0)")
    ws.cell(9, 12, non_p)
    ws.cell(9, 13, ceur)
    for c in range(1, 14):
        _style_data_cell(ws.cell(9, c), 1, fmts_1a[c - 1], align="left" if c == 1 else "right")

    # --- Table 1B: Venue x Regime Shift ---
    ws["A11"] = "1B. Venue Distribution Shift (Train < 713 vs Train >= 713 vs Test)"
    ws["A11"].font = _SECTION_FONT
    headers_1b = [
        "Venue",
        "Train_lt713_N",
        "Train_ge713_N",
        "Train_All_N",
        "Test_N",
        "Train_lt713_Share",
        "Train_ge713_Share",
        "Test_Share",
        "Shift_Test_vs_ge713",
        "ge713_Worthwhile_N",
        "ge713_Worthwhile_Rate",
        "ge713_Sum_Labels",
        "ge713_Mean_Label",
    ]
    _style_header_row(ws, 12, headers_1b)

    venues = sorted(set(tr["venue"].unique()) | set(te["venue"].unique()))
    start_1b = 13
    total_1b = start_1b + len(venues)

    for i, v in enumerate(venues):
        r = start_1b + i
        lt_n = int((tr_lt["venue"] == v).sum())
        ge_sub = tr_ge[tr_ge["venue"] == v]
        ge_n = int(len(ge_sub))
        te_n = int((te["venue"] == v).sum())
        ge_worth = int((ge_sub["Label"] > 1).sum())
        ge_sum_lbl = int(ge_sub["Label"].sum())

        ws.cell(r, 1, v)
        ws.cell(r, 2, lt_n)
        ws.cell(r, 3, ge_n)
        ws.cell(r, 4, f"=B{r}+C{r}")
        ws.cell(r, 5, te_n)
        ws.cell(r, 6, f"=IFERROR(B{r}/$B${total_1b}, 0)")
        ws.cell(r, 7, f"=IFERROR(C{r}/$C${total_1b}, 0)")
        ws.cell(r, 8, f"=IFERROR(E{r}/$E${total_1b}, 0)")
        ws.cell(r, 9, f"=H{r}-G{r}")
        ws.cell(r, 10, ge_worth)
        ws.cell(r, 11, f"=IFERROR(J{r}/C{r}, 0)")
        ws.cell(r, 12, ge_sum_lbl)
        ws.cell(r, 13, f"=IFERROR(L{r}/C{r}, 0)")

        fmts_1b = [None, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_INT, _FMT_PCT, _FMT_INT, _FMT_DEC]
        for c in range(1, 14):
            _style_data_cell(ws.cell(r, c), i, fmts_1b[c - 1], align="left" if c == 1 else "right")

    ws.cell(total_1b, 1, "Total")
    ws.cell(total_1b, 2, f"=SUM(B{start_1b}:B{total_1b - 1})")
    ws.cell(total_1b, 3, f"=SUM(C{start_1b}:C{total_1b - 1})")
    ws.cell(total_1b, 4, f"=SUM(D{start_1b}:D{total_1b - 1})")
    ws.cell(total_1b, 5, f"=SUM(E{start_1b}:E{total_1b - 1})")
    ws.cell(total_1b, 6, f"=SUM(F{start_1b}:F{total_1b - 1})")
    ws.cell(total_1b, 7, f"=SUM(G{start_1b}:G{total_1b - 1})")
    ws.cell(total_1b, 8, f"=SUM(H{start_1b}:H{total_1b - 1})")
    ws.cell(total_1b, 9, f"=H{total_1b}-G{total_1b}")
    ws.cell(total_1b, 10, f"=SUM(J{start_1b}:J{total_1b - 1})")
    ws.cell(total_1b, 11, f"=IFERROR(J{total_1b}/C{total_1b}, 0)")
    ws.cell(total_1b, 12, f"=SUM(L{start_1b}:L{total_1b - 1})")
    ws.cell(total_1b, 13, f"=IFERROR(L{total_1b}/C{total_1b}, 0)")
    fmts_1b = [None, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_INT, _FMT_PCT, _FMT_INT, _FMT_DEC]
    for c in range(1, 14):
        _style_data_cell(ws.cell(total_1b, c), 0, fmts_1b[c - 1], align="left" if c == 1 else "right", is_total=True)

    # --- Table 1C: Sub-Venue Breakdown ---
    sec_1c_row = total_1b + 2
    ws.cell(sec_1c_row, 1, "1C. Sub-Venue Forensic Breakdown (Train id >= 713 vs Test)").font = _SECTION_FONT
    headers_1c = [
        "Sub_Venue",
        "Train_ge713_N",
        "Test_N",
        "Combined_ge713_Test_N",
        "Train_ge713_Share",
        "Test_Share",
        "ge713_Worthwhile_N",
        "ge713_Worthwhile_Rate",
        "ge713_Sum_Labels",
        "ge713_Mean_Label",
    ]
    _style_header_row(ws, sec_1c_row + 1, headers_1c)

    tr_ge_sv = doi_tr.loc[tr["is_ge_713"] == 1, "sub_venue"]
    te_sv = doi_te["sub_venue"]
    sub_venues = sorted(set(tr_ge_sv.unique()) | set(te_sv.unique()))
    start_1c = sec_1c_row + 2
    total_1c = start_1c + len(sub_venues)

    for i, sv in enumerate(sub_venues):
        r = start_1c + i
        mask_tr = (tr["is_ge_713"] == 1) & (doi_tr["sub_venue"] == sv)
        ge_sub = tr.loc[mask_tr]
        ge_n = int(len(ge_sub))
        te_n = int((te_sv == sv).sum())
        ge_worth = int((ge_sub["Label"] > 1).sum())
        ge_sum_lbl = int(ge_sub["Label"].sum())

        ws.cell(r, 1, sv)
        ws.cell(r, 2, ge_n)
        ws.cell(r, 3, te_n)
        ws.cell(r, 4, f"=B{r}+C{r}")
        ws.cell(r, 5, f"=IFERROR(B{r}/$B${total_1c}, 0)")
        ws.cell(r, 6, f"=IFERROR(C{r}/$C${total_1c}, 0)")
        ws.cell(r, 7, ge_worth)
        ws.cell(r, 8, f"=IFERROR(G{r}/B{r}, 0)")
        ws.cell(r, 9, ge_sum_lbl)
        ws.cell(r, 10, f"=IFERROR(I{r}/B{r}, 0)")

        fmts_1c = [None, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_INT, _FMT_PCT, _FMT_INT, _FMT_DEC]
        for c in range(1, 11):
            _style_data_cell(ws.cell(r, c), i, fmts_1c[c - 1], align="left" if c == 1 else "right")

    ws.cell(total_1c, 1, "Total")
    ws.cell(total_1c, 2, f"=SUM(B{start_1c}:B{total_1c - 1})")
    ws.cell(total_1c, 3, f"=SUM(C{start_1c}:C{total_1c - 1})")
    ws.cell(total_1c, 4, f"=SUM(D{start_1c}:D{total_1c - 1})")
    ws.cell(total_1c, 5, f"=SUM(E{start_1c}:E{total_1c - 1})")
    ws.cell(total_1c, 6, f"=SUM(F{start_1c}:F{total_1c - 1})")
    ws.cell(total_1c, 7, f"=SUM(G{start_1c}:G{total_1c - 1})")
    ws.cell(total_1c, 8, f"=IFERROR(G{total_1c}/B{total_1c}, 0)")
    ws.cell(total_1c, 9, f"=SUM(I{start_1c}:I{total_1c - 1})")
    ws.cell(total_1c, 10, f"=IFERROR(I{total_1c}/B{total_1c}, 0)")
    fmts_1c = [None, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_INT, _FMT_PCT, _FMT_INT, _FMT_DEC]
    for c in range(1, 11):
        _style_data_cell(ws.cell(total_1c, c), 0, fmts_1c[c - 1], align="left" if c == 1 else "right", is_total=True)

    _autofit_columns(ws)


def _build_baseline_forensics_tab(
    wb: openpyxl.Workbook,
    tr: pd.DataFrame,
    te: pd.DataFrame,
    doi_te: pd.DataFrame,
    cfg: ProjectConfig,
) -> None:
    ws = wb.create_sheet(title="Baseline_064833_Forensics")
    ws.views.sheetView[0].showGridLines = True

    ws["A1"] = "Baseline Submission (0.64833) Forensics on Test Set (596 Papers)"
    ws["A1"].font = _TITLE_FONT

    if cfg.baseline_sub_path.exists():
        base_df = pd.read_csv(cfg.baseline_sub_path)
        source_label = cfg.baseline_sub_path.name
    else:
        base_df = pd.DataFrame({"id": te["id"], "priority": np.zeros(len(te))})
        source_label = "missing_baseline_placeholder"

    merged = te[["id", "venue", "year", "is_author_missing", "is_non_paper_header", "is_corrupted_ceur_url", "clean_title"]].copy()
    merged["sub_venue"] = doi_te["sub_venue"].to_numpy()
    merged["doi_prefix"] = doi_te["doi_prefix"].to_numpy()
    merged = merged.merge(base_df[["id", "priority"]], on="id", how="left")
    merged["priority"] = merged["priority"].fillna(0.0).astype(float)
    merged["is_positive"] = (merged["priority"] > 0.0).astype(int)
    merged["is_zero"] = (merged["priority"] == 0.0).astype(int)

    ws["A2"] = f"Baseline file: {source_label} | Summary tables 2A-2D dynamically query Table 2G via COUNTIF/SUMIF/AVERAGEIF."
    ws["A2"].font = _NOTE_FONT

    venues = sorted(merged["venue"].unique())
    sub_venues = sorted(merged["sub_venue"].unique())
    buckets = [
        ("Zero (== 0.0)", "= 0.0"),
        ("(0.0, 1.0]", "> 0.0 to 1.0"),
        ("(1.0, 3.0]", "> 1.0 to 3.0"),
        ("(3.0, 6.0]", "> 3.0 to 6.0"),
        ("(6.0, 10.0]", "> 6.0 to 10.0"),
    ]
    rescue_df = merged[(merged["priority"] > 0.0) & (merged["priority"] < 1.5)].sort_values("priority")
    spotlight_ids = [796, 1032, 1182, 1372, 1626, 3077]
    spotlight_notes = {
        796: "KR main paper positive baseline priority",
        1032: "Non-paper header ('Introduction.') correctly zeroed",
        1182: "Non-paper header ('Krypto-Tag') + missing author zeroed",
        1372: "LPNMR MDP paper zeroed by baseline (false negative)",
        1626: "CAV 'Vehicle Tutorial' (must stay cav_main, NOT cavs)",
        3077: "LICS category-theory paper low positive priority",
    }
    spot_df = merged[merged["id"].isin(spotlight_ids)].sort_values("id")

    # Layout row indices cleanly upfront
    row_2a_hdr = 5
    row_2a_start = 6
    row_2a_total = row_2a_start + len(venues)

    row_2b_sec = row_2a_total + 2
    row_2b_hdr = row_2b_sec + 1
    row_2b_start = row_2b_hdr + 1
    row_2b_total = row_2b_start + len(sub_venues)

    row_2c_sec = row_2b_total + 2
    row_2c_hdr = row_2c_sec + 1
    row_2c_start = row_2c_hdr + 1
    row_2c_total = row_2c_start + len(buckets)

    row_2d_sec = row_2c_total + 2
    row_2d_hdr = row_2d_sec + 1
    row_2d_start = row_2d_hdr + 1
    row_2d_diff = row_2d_start + 2

    row_2e_sec = row_2d_diff + 2
    row_2e_hdr = row_2e_sec + 1
    row_2e_start = row_2e_hdr + 1
    row_2e_end = row_2e_start + max(1, len(rescue_df)) - 1

    row_2f_sec = row_2e_end + 2
    row_2f_hdr = row_2f_sec + 1
    row_2f_start = row_2f_hdr + 1
    row_2f_end = row_2f_start + max(1, len(spot_df)) - 1

    row_2g_sec = row_2f_end + 2
    row_2g_hdr = row_2g_sec + 1
    row_2g_start = row_2g_hdr + 1
    row_2g_end = row_2g_start + len(merged) - 1

    # --- Write Table 2G first (596 test rows) so range coordinates are exact ---
    ws.cell(row_2g_sec, 1, "2G. Complete 596-Row Test Set Forensics & Baseline Priorities").font = _SECTION_FONT
    headers_2g = [
        "id",
        "venue",
        "sub_venue",
        "year",
        "doi_prefix",
        "priority",
        "is_positive",
        "is_zero",
        "is_author_missing",
        "is_non_paper_header",
        "priority_bucket",
        "clean_title",
    ]
    _style_header_row(ws, row_2g_hdr, headers_2g)

    for idx, rec in enumerate(merged.itertuples(index=False)):
        r = row_2g_start + idx
        ws.cell(r, 1, int(rec.id))
        ws.cell(r, 2, str(rec.venue))
        ws.cell(r, 3, str(rec.sub_venue))
        ws.cell(r, 4, int(rec.year))
        ws.cell(r, 5, str(rec.doi_prefix))
        ws.cell(r, 6, float(rec.priority))
        ws.cell(r, 7, f"=IF(F{r}>0, 1, 0)")
        ws.cell(r, 8, f"=IF(F{r}=0, 1, 0)")
        ws.cell(r, 9, int(rec.is_author_missing))
        ws.cell(r, 10, int(rec.is_non_paper_header))
        ws.cell(
            r,
            11,
            f'=IF(F{r}=0,"Zero (== 0.0)",IF(F{r}<=1,"(0.0, 1.0]",IF(F{r}<=3,"(1.0, 3.0]",IF(F{r}<=6,"(3.0, 6.0]","(6.0, 10.0]"))))',
        )
        ws.cell(r, 12, str(rec.clean_title)[:120])

        fmts_2g = [_FMT_INT, None, None, "0", None, _FMT_DEC, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_INT, None, None]
        aligns_2g = ["right", "left", "left", "center", "left", "right", "right", "right", "right", "right", "left", "left"]
        for c in range(1, 13):
            _style_data_cell(ws.cell(r, c), idx, fmts_2g[c - 1], align=aligns_2g[c - 1])

    # Absolute references for Table 2G columns
    rng_v = f"$B${row_2g_start}:$B${row_2g_end}"
    rng_sv = f"$C${row_2g_start}:$C${row_2g_end}"
    rng_prio = f"$F${row_2g_start}:$F${row_2g_end}"
    rng_pos = f"$G${row_2g_start}:$G${row_2g_end}"
    rng_zero = f"$H${row_2g_start}:$H${row_2g_end}"
    rng_amiss = f"$I${row_2g_start}:$I${row_2g_end}"
    rng_nph = f"$J${row_2g_start}:$J${row_2g_end}"
    rng_bkt = f"$K${row_2g_start}:$K${row_2g_end}"

    # --- Table 2A: Venue Forensics ---
    ws.cell(4, 1, "2A. Baseline Forensics by Venue").font = _SECTION_FONT
    headers_2a = [
        "Venue",
        "Total_Papers",
        "Recommended_gt0",
        "Zeroed_Count",
        "Zeroed_Rate",
        "Kept_Rate",
        "Mean_Priority_All",
        "Mean_Priority_Positive",
        "Non_Paper_Headers",
    ]
    _style_header_row(ws, row_2a_hdr, headers_2a)
    for idx, v in enumerate(venues):
        r = row_2a_start + idx
        ws.cell(r, 1, v)
        ws.cell(r, 2, f"=COUNTIF({rng_v}, A{r})")
        ws.cell(r, 3, f"=SUMIF({rng_v}, A{r}, {rng_pos})")
        ws.cell(r, 4, f"=SUMIF({rng_v}, A{r}, {rng_zero})")
        ws.cell(r, 5, f"=IFERROR(D{r}/B{r}, 0)")
        ws.cell(r, 6, f"=IFERROR(C{r}/B{r}, 0)")
        ws.cell(r, 7, f"=IFERROR(AVERAGEIF({rng_v}, A{r}, {rng_prio}), 0)")
        ws.cell(r, 8, f"=IFERROR(SUMIF({rng_v}, A{r}, {rng_prio})/C{r}, 0)")
        ws.cell(r, 9, f"=SUMIF({rng_v}, A{r}, {rng_nph})")
        fmts_2a = [None, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_INT]
        for c in range(1, 10):
            _style_data_cell(ws.cell(r, c), idx, fmts_2a[c - 1], align="left" if c == 1 else "right")

    ws.cell(row_2a_total, 1, "Total / Overall")
    ws.cell(row_2a_total, 2, f"=SUM(B{row_2a_start}:B{row_2a_total - 1})")
    ws.cell(row_2a_total, 3, f"=SUM(C{row_2a_start}:C{row_2a_total - 1})")
    ws.cell(row_2a_total, 4, f"=SUM(D{row_2a_start}:D{row_2a_total - 1})")
    ws.cell(row_2a_total, 5, f"=IFERROR(D{row_2a_total}/B{row_2a_total}, 0)")
    ws.cell(row_2a_total, 6, f"=IFERROR(C{row_2a_total}/B{row_2a_total}, 0)")
    ws.cell(row_2a_total, 7, f"=AVERAGE({rng_prio})")
    ws.cell(row_2a_total, 8, f"=IFERROR(SUM({rng_prio})/C{row_2a_total}, 0)")
    ws.cell(row_2a_total, 9, f"=SUM(I{row_2a_start}:I{row_2a_total - 1})")
    fmts_2a = [None, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_INT]
    for c in range(1, 10):
        _style_data_cell(ws.cell(row_2a_total, c), 0, fmts_2a[c - 1], align="left" if c == 1 else "right", is_total=True)

    # --- Table 2B: Sub-Venue Forensics ---
    ws.cell(row_2b_sec, 1, "2B. Baseline Forensics by Sub-Venue").font = _SECTION_FONT
    headers_2b = [
        "Sub_Venue",
        "Total_Papers",
        "Recommended_gt0",
        "Zeroed_Count",
        "Zeroed_Rate",
        "Kept_Rate",
        "Mean_Priority_All",
        "Mean_Priority_Positive",
        "Non_Paper_Headers",
    ]
    _style_header_row(ws, row_2b_hdr, headers_2b)
    for idx, sv in enumerate(sub_venues):
        r = row_2b_start + idx
        ws.cell(r, 1, sv)
        ws.cell(r, 2, f"=COUNTIF({rng_sv}, A{r})")
        ws.cell(r, 3, f"=SUMIF({rng_sv}, A{r}, {rng_pos})")
        ws.cell(r, 4, f"=SUMIF({rng_sv}, A{r}, {rng_zero})")
        ws.cell(r, 5, f"=IFERROR(D{r}/B{r}, 0)")
        ws.cell(r, 6, f"=IFERROR(C{r}/B{r}, 0)")
        ws.cell(r, 7, f"=IFERROR(AVERAGEIF({rng_sv}, A{r}, {rng_prio}), 0)")
        ws.cell(r, 8, f"=IFERROR(SUMIF({rng_sv}, A{r}, {rng_prio})/C{r}, 0)")
        ws.cell(r, 9, f"=SUMIF({rng_sv}, A{r}, {rng_nph})")
        for c in range(1, 10):
            _style_data_cell(ws.cell(r, c), idx, fmts_2a[c - 1], align="left" if c == 1 else "right")

    ws.cell(row_2b_total, 1, "Total / Overall")
    ws.cell(row_2b_total, 2, f"=SUM(B{row_2b_start}:B{row_2b_total - 1})")
    ws.cell(row_2b_total, 3, f"=SUM(C{row_2b_start}:C{row_2b_total - 1})")
    ws.cell(row_2b_total, 4, f"=SUM(D{row_2b_start}:D{row_2b_total - 1})")
    ws.cell(row_2b_total, 5, f"=IFERROR(D{row_2b_total}/B{row_2b_total}, 0)")
    ws.cell(row_2b_total, 6, f"=IFERROR(C{row_2b_total}/B{row_2b_total}, 0)")
    ws.cell(row_2b_total, 7, f"=AVERAGE({rng_prio})")
    ws.cell(row_2b_total, 8, f"=IFERROR(SUM({rng_prio})/C{row_2b_total}, 0)")
    ws.cell(row_2b_total, 9, f"=SUM(I{row_2b_start}:I{row_2b_total - 1})")
    for c in range(1, 10):
        _style_data_cell(ws.cell(row_2b_total, c), 0, fmts_2a[c - 1], align="left" if c == 1 else "right", is_total=True)

    # --- Table 2C: Priority Bucket Distribution ---
    ws.cell(row_2c_sec, 1, "2C. Baseline Priority Bucket Distribution").font = _SECTION_FONT
    _style_header_row(ws, row_2c_hdr, ["Priority_Bucket", "Rule", "Paper_Count", "Share_of_Test", "Mean_Priority"])
    for idx, (b_name, b_rule) in enumerate(buckets):
        r = row_2c_start + idx
        ws.cell(r, 1, b_name)
        ws.cell(r, 2, b_rule)
        ws.cell(r, 3, f"=COUNTIF({rng_bkt}, A{r})")
        ws.cell(r, 4, f"=IFERROR(C{r}/$C${row_2c_total}, 0)")
        ws.cell(r, 5, f"=IFERROR(AVERAGEIF({rng_bkt}, A{r}, {rng_prio}), 0)")
        fmts_2c = [None, None, _FMT_INT, _FMT_PCT, _FMT_DEC]
        for c in range(1, 6):
            _style_data_cell(ws.cell(r, c), idx, fmts_2c[c - 1], align="left" if c <= 2 else "right")

    ws.cell(row_2c_total, 1, "Total")
    ws.cell(row_2c_total, 2, "All 596 test rows")
    ws.cell(row_2c_total, 3, f"=SUM(C{row_2c_start}:C{row_2c_total - 1})")
    ws.cell(row_2c_total, 4, f"=SUM(D{row_2c_start}:D{row_2c_total - 1})")
    ws.cell(row_2c_total, 5, f"=AVERAGE({rng_prio})")
    for c in range(1, 6):
        _style_data_cell(ws.cell(row_2c_total, c), 0, [None, None, _FMT_INT, _FMT_PCT, _FMT_DEC][c - 1], align="left" if c <= 2 else "right", is_total=True)

    # --- Table 2D: auth_missing Forensics vs Train ge713 Worth Rate ---
    ws.cell(row_2d_sec, 1, "2D. Missing-Author Forensics (Baseline Test Priority vs Train id >= 713 True Worth Rate)").font = _SECTION_FONT
    _style_header_row(
        ws,
        row_2d_hdr,
        [
            "is_author_missing",
            "Group_Label",
            "Test_N",
            "Test_Zeroed_N",
            "Test_Zeroed_Rate",
            "Test_Mean_Priority",
            "Train_ge713_N",
            "Train_ge713_Worth_N",
            "Train_ge713_Worth_Rate",
        ],
    )
    tr_ge = tr[tr["is_ge_713"] == 1]
    for idx, (flag_val, label_txt) in enumerate([(0, "Authors Present (=0)"), (1, "Authors Missing (=1)")]):
        r = row_2d_start + idx
        tr_sub = tr_ge[tr_ge["is_author_missing"] == flag_val]
        ws.cell(r, 1, flag_val)
        ws.cell(r, 2, label_txt)
        ws.cell(r, 3, f"=COUNTIF({rng_amiss}, A{r})")
        ws.cell(r, 4, f"=SUMIF({rng_amiss}, A{r}, {rng_zero})")
        ws.cell(r, 5, f"=IFERROR(D{r}/C{r}, 0)")
        ws.cell(r, 6, f"=IFERROR(AVERAGEIF({rng_amiss}, A{r}, {rng_prio}), 0)")
        ws.cell(r, 7, int(len(tr_sub)))
        ws.cell(r, 8, int((tr_sub["Label"] > 1).sum()))
        ws.cell(r, 9, f"=IFERROR(H{r}/G{r}, 0)")
        fmts_2d_sum = [_FMT_INT, None, _FMT_INT, _FMT_INT, _FMT_PCT, _FMT_DEC, _FMT_INT, _FMT_INT, _FMT_PCT]
        for c in range(1, 10):
            _style_data_cell(ws.cell(r, c), idx, fmts_2d_sum[c - 1], align="left" if c == 2 else "right")

    ws.cell(row_2d_diff, 1, "Delta")
    ws.cell(row_2d_diff, 2, "Missing (=1) minus Present (=0)")
    ws.cell(row_2d_diff, 3, f"=C{row_2d_start + 1}-C{row_2d_start}")
    ws.cell(row_2d_diff, 4, f"=D{row_2d_start + 1}-D{row_2d_start}")
    ws.cell(row_2d_diff, 5, f"=E{row_2d_start + 1}-E{row_2d_start}")
    ws.cell(row_2d_diff, 6, f"=F{row_2d_start + 1}-F{row_2d_start}")
    ws.cell(row_2d_diff, 7, f"=G{row_2d_start + 1}-G{row_2d_start}")
    ws.cell(row_2d_diff, 8, f"=H{row_2d_start + 1}-H{row_2d_start}")
    ws.cell(row_2d_diff, 9, f"=I{row_2d_start + 1}-I{row_2d_start}")
    fmts_2d_sum = [None, None, _FMT_INT, _FMT_INT, _FMT_PCT, _FMT_DEC, _FMT_INT, _FMT_INT, _FMT_PCT]
    for c in range(1, 10):
        _style_data_cell(ws.cell(row_2d_diff, c), 0, fmts_2d_sum[c - 1], align="left" if c <= 2 else "right", is_total=True)

    # --- Table 2E: Linearly-Spaced KR/LPNMR Rescue Rows (0 < priority < 1.5) ---
    ws.cell(row_2e_sec, 1, "2E. Linearly-Spaced KR/LPNMR Rescue Rows (0 < priority < 1.5, Constant ~0.0864 Step)").font = _SECTION_FONT
    _style_header_row(
        ws,
        row_2e_hdr,
        ["id", "venue", "sub_venue", "priority", "Step_vs_Prev", "is_author_missing", "clean_title"],
    )
    if len(rescue_df) > 0:
        for idx, rec in enumerate(rescue_df.itertuples(index=False)):
            r = row_2e_start + idx
            ws.cell(r, 1, int(rec.id))
            ws.cell(r, 2, str(rec.venue))
            ws.cell(r, 3, str(rec.sub_venue))
            ws.cell(r, 4, float(rec.priority))
            ws.cell(r, 5, 0.0 if idx == 0 else f"=D{r}-D{r - 1}")
            ws.cell(r, 6, int(rec.is_author_missing))
            ws.cell(r, 7, str(rec.clean_title)[:100])
            fmts_2e = [_FMT_INT, None, None, _FMT_DEC, _FMT_DEC, _FMT_INT, None]
            aligns_2e = ["right", "left", "left", "right", "right", "right", "left"]
            for c in range(1, 8):
                _style_data_cell(ws.cell(r, c), idx, fmts_2e[c - 1], align=aligns_2e[c - 1])
    else:
        ws.cell(row_2e_start, 1, 0)
        ws.cell(row_2e_start, 2, "none")

    # --- Table 2F: Spotlight Forensic IDs ---
    ws.cell(row_2f_sec, 1, "2F. Spotlight Forensic Test IDs (796, 1032, 1182, 1372, 1626, 3077)").font = _SECTION_FONT
    _style_header_row(
        ws,
        row_2f_hdr,
        ["id", "venue", "sub_venue", "year", "is_author_missing", "is_non_paper_header", "priority", "Forensic_Note", "clean_title"],
    )
    if len(spot_df) > 0:
        for idx, rec in enumerate(spot_df.itertuples(index=False)):
            r = row_2f_start + idx
            ws.cell(r, 1, int(rec.id))
            ws.cell(r, 2, str(rec.venue))
            ws.cell(r, 3, str(rec.sub_venue))
            ws.cell(r, 4, int(rec.year))
            ws.cell(r, 5, int(rec.is_author_missing))
            ws.cell(r, 6, int(rec.is_non_paper_header))
            ws.cell(r, 7, float(rec.priority))
            ws.cell(r, 8, spotlight_notes.get(int(rec.id), ""))
            ws.cell(r, 9, str(rec.clean_title)[:100])
            fmts_2f = [_FMT_INT, None, None, "0", _FMT_INT, _FMT_INT, _FMT_DEC, None, None]
            aligns_2f = ["right", "left", "left", "center", "right", "right", "right", "left", "left"]
            for c in range(1, 10):
                _style_data_cell(ws.cell(r, c), idx, fmts_2f[c - 1], align=aligns_2f[c - 1])
    else:
        ws.cell(row_2f_start, 1, 0)
        ws.cell(row_2f_start, 2, "none")

    _autofit_columns(ws)


def _build_feature_ablation_tab(
    wb: openpyxl.Workbook,
    tr: pd.DataFrame,
    cfg: ProjectConfig,
) -> None:
    ws = wb.create_sheet(title="Feature_Inventory_Ablation")
    ws.views.sheetView[0].showGridLines = True

    ablation_path = cfg.artifacts_dir / "ablation_results.csv"
    layer2_path = cfg.artifacts_dir / "layer2_eval_results.csv"
    inventory_path = cfg.artifacts_dir / "feature_inventory.csv"
    summary_path = cfg.artifacts_dir / "session1_summary.json"

    has_ablation = ablation_path.exists()
    has_layer2 = layer2_path.exists()
    has_inventory = inventory_path.exists()
    has_summary = summary_path.exists()

    ws["A1"] = "Session 1 Feature Inventory & Incremental Ablation Audit"
    ws["A1"].font = _TITLE_FONT
    status_str = (
        "Loaded Phase 2 artifacts"
        if (has_ablation and has_inventory)
        else "Phase 1 Standalone Audit (awaiting Phase 2 main.py artifacts)"
    )
    ws["A2"] = f"Artifact status: {status_str} | Artifacts dir: {cfg.artifacts_dir.name}"
    ws["A2"].font = _NOTE_FONT

    # --- Table 3A: Incremental Ablation Results ---
    ws["A4"] = "3A. Incremental Feature Pillar Ablation (SparseOrdinalLinearBaseline, 298-Split Simulation)"
    ws["A4"].font = _SECTION_FONT
    headers_3a = [
        "Stage_Feature_Set",
        "N_Features",
        "Mean_298",
        "Std_298",
        "P10_298",
        "Delta_vs_First_298",
        "Mean_Q",
        "Mean_R",
        "Q_minus_R",
        "Mean_Kept_Pct",
        "P90_Pub_Priv_Gap",
        "Binary_AUC",
        "Spearman_Rho",
        "OOF_LogLoss_Cal",
        "Temperature",
    ]
    _style_header_row(ws, 5, headers_3a)

    if has_ablation:
        abl_df = pd.read_csv(ablation_path)
    else:
        abl_df = pd.DataFrame(
            [
                {
                    "feature_name": "pending_phase2_main_run",
                    "n_features": 0,
                    "mean_298": 0.0,
                    "std_298": 0.0,
                    "p10_298": 0.0,
                    "mean_Q": 0.0,
                    "mean_R": 0.0,
                    "mean_kept_pct": 0.0,
                    "p90_pub_priv_gap": 0.0,
                    "binary_auc": 0.0,
                    "spearman_rho": 0.0,
                    "oof_logloss_cal": 0.0,
                    "temperature": 1.0,
                }
            ]
        )

    start_3a = 6
    end_3a = start_3a + len(abl_df) - 1
    for idx, row in enumerate(abl_df.to_dict(orient="records")):
        r = start_3a + idx
        ws.cell(r, 1, str(row.get("feature_name", f"stage_{idx}")))
        ws.cell(r, 2, int(row.get("n_features", 0)))
        ws.cell(r, 3, float(row.get("mean_298", 0.0)))
        ws.cell(r, 4, float(row.get("std_298", 0.0)))
        ws.cell(r, 5, float(row.get("p10_298", 0.0)))
        ws.cell(r, 6, f"=C{r}-$C${start_3a}")
        ws.cell(r, 7, float(row.get("mean_Q", 0.0)))
        ws.cell(r, 8, float(row.get("mean_R", 0.0)))
        ws.cell(r, 9, f"=G{r}-H{r}")
        kept_val = float(row.get("mean_kept_pct", 0.0))
        ws.cell(r, 10, kept_val / 100.0 if kept_val > 1.0 else kept_val)
        ws.cell(r, 11, float(row.get("p90_pub_priv_gap", 0.0)))
        ws.cell(r, 12, float(row.get("binary_auc", 0.0)))
        ws.cell(r, 13, float(row.get("spearman_rho", 0.0)))
        ws.cell(r, 14, float(row.get("oof_logloss_cal", 0.0)))
        ws.cell(r, 15, float(row.get("temperature", 1.0)))

        fmts_3a = [
            None, _FMT_INT, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC,
            _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC,
        ]
        for c in range(1, 16):
            _style_data_cell(ws.cell(r, c), idx, fmts_3a[c - 1], align="left" if c == 1 else "right")

    best_3a = end_3a + 1
    ws.cell(best_3a, 1, "Best across stages (MAX / MIN)")
    ws.cell(best_3a, 2, f"=MAX(B{start_3a}:B{end_3a})")
    ws.cell(best_3a, 3, f"=MAX(C{start_3a}:C{end_3a})")
    ws.cell(best_3a, 4, f"=MIN(D{start_3a}:D{end_3a})")
    ws.cell(best_3a, 5, f"=MAX(E{start_3a}:E{end_3a})")
    ws.cell(best_3a, 6, f"=MAX(F{start_3a}:F{end_3a})")
    ws.cell(best_3a, 7, f"=MAX(G{start_3a}:G{end_3a})")
    ws.cell(best_3a, 8, f"=MAX(H{start_3a}:H{end_3a})")
    ws.cell(best_3a, 9, f"=AVERAGE(I{start_3a}:I{end_3a})")
    ws.cell(best_3a, 10, f"=AVERAGE(J{start_3a}:J{end_3a})")
    ws.cell(best_3a, 11, f"=MIN(K{start_3a}:K{end_3a})")
    ws.cell(best_3a, 12, f"=MAX(L{start_3a}:L{end_3a})")
    ws.cell(best_3a, 13, f"=MAX(M{start_3a}:M{end_3a})")
    ws.cell(best_3a, 14, f"=MIN(N{start_3a}:N{end_3a})")
    ws.cell(best_3a, 15, f"=AVERAGE(O{start_3a}:O{end_3a})")
    fmts_3a = [
        None, _FMT_INT, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC,
        _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC,
    ]
    for c in range(1, 16):
        _style_data_cell(ws.cell(best_3a, c), 0, fmts_3a[c - 1], align="left" if c == 1 else "right", is_total=True)

    # --- Table 3B: Oracle Ceiling & Session 1 Summary ---
    row_3b_sec = best_3a + 2
    ws.cell(row_3b_sec, 1, "3B. Oracle Ceiling vs Keep-All Reference (Train id >= 713, 298-Split)").font = _SECTION_FONT
    _style_header_row(ws, row_3b_sec + 1, ["Reference_Benchmark", "Mean_298", "Std_298", "Mean_Q", "Mean_R", "Mean_Kept_Pct", "Gain_vs_KeepAll"])

    if has_summary:
        summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
        oracle = summary_data.get("oracle_ceiling", {})
    else:
        oracle = {}

    if not oracle:
        ge = tr[tr["is_ge_713"] == 1]
        oracle = compute_oracle_ceiling(
            ids=ge["id"].to_numpy(),
            y_true=ge["Label"].to_numpy(),
            n_trials=200,
            seed=cfg.seed,
        )

    r_keep = row_3b_sec + 2
    r_orac = row_3b_sec + 3
    ws.cell(r_keep, 1, "Oracle Keep-All (Perfect Ordering, No y==1 Cut)")
    ws.cell(r_keep, 2, float(oracle.get("keep_all_mean_298", 0.0)))
    ws.cell(r_keep, 3, float(oracle.get("keep_all_std_298", 0.0)))
    ws.cell(r_keep, 4, float(oracle.get("keep_all_mean_Q", 0.0)))
    ws.cell(r_keep, 5, float(oracle.get("keep_all_mean_R", 0.0)))
    ws.cell(r_keep, 6, 1.0)
    ws.cell(r_keep, 7, f"=B{r_keep}-B{r_keep}")

    ws.cell(r_orac, 1, "Oracle Cut (Perfect Ordering + Exact y==1 Exclusion)")
    ws.cell(r_orac, 2, float(oracle.get("oracle_mean_298", 0.0)))
    ws.cell(r_orac, 3, float(oracle.get("oracle_std_298", 0.0)))
    ws.cell(r_orac, 4, float(oracle.get("oracle_mean_Q", 0.0)))
    ws.cell(r_orac, 5, float(oracle.get("oracle_mean_R", 0.0)))
    orac_kept = float(oracle.get("oracle_mean_kept_pct", 0.0))
    ws.cell(r_orac, 6, orac_kept / 100.0 if orac_kept > 1.0 else orac_kept)
    ws.cell(r_orac, 7, f"=B{r_orac}-B{r_keep}")

    fmts_3b = [None, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_PCT, _FMT_DEC]
    for idx_r, rr in enumerate((r_keep, r_orac)):
        for c in range(1, 8):
            _style_data_cell(ws.cell(rr, c), idx_r, fmts_3b[c - 1], align="left" if c == 1 else "right")

    # --- Table 3C: Feature Inventory & Pillar Summary ---
    row_3c_sec = r_orac + 2
    ws.cell(row_3c_sec, 1, "3C. Feature Pillar Summary (Dynamic COUNTIF over Feature Inventory)").font = _SECTION_FONT

    if has_inventory:
        inv_df = pd.read_csv(inventory_path)
    else:
        inv_df = pd.DataFrame(
            [
                {"pillar": "text_mining", "feature_name": "pending_text_features", "dtype": "float32", "leakage_scope": "unsupervised_transductive", "non_null_rate": 1.0, "train_mean": 0.0, "train_std": 0.0, "univariate_auc_ge713": 0.5, "spearman_rho_ge713": 0.0},
                {"pillar": "oof_text_meta", "feature_name": "pending_oof_text_meta", "dtype": "float32", "leakage_scope": "strict_oof_cv", "non_null_rate": 1.0, "train_mean": 0.0, "train_std": 0.0, "univariate_auc_ge713": 0.5, "spearman_rho_ge713": 0.0},
                {"pillar": "itemset_rules", "feature_name": "pending_car_features", "dtype": "float32", "leakage_scope": "strict_oof_cv", "non_null_rate": 1.0, "train_mean": 0.0, "train_std": 0.0, "univariate_auc_ge713": 0.5, "spearman_rho_ge713": 0.0},
                {"pillar": "doi_forensics", "feature_name": "pending_doi_forensics", "dtype": "float32", "leakage_scope": "unlabeled_deterministic", "non_null_rate": 1.0, "train_mean": 0.0, "train_std": 0.0, "univariate_auc_ge713": 0.5, "spearman_rho_ge713": 0.0},
                {"pillar": "coauthor_graph", "feature_name": "pending_graph_features", "dtype": "float32", "leakage_scope": "strict_oof_cv_and_unlabeled_topology", "non_null_rate": 1.0, "train_mean": 0.0, "train_std": 0.0, "univariate_auc_ge713": 0.5, "spearman_rho_ge713": 0.0},
                {"pillar": "temporal_block", "feature_name": "pending_temporal_block", "dtype": "float32", "leakage_scope": "strict_oof_cv_and_unlabeled_block", "non_null_rate": 1.0, "train_mean": 0.0, "train_std": 0.0, "univariate_auc_ge713": 0.5, "spearman_rho_ge713": 0.0},
            ]
        )

    pillar_col = "pillar" if "pillar" in inv_df.columns else inv_df.columns[0]
    pillars = sorted(inv_df[pillar_col].astype(str).unique())

    row_3c_hdr = row_3c_sec + 1
    _style_header_row(ws, row_3c_hdr, ["Pillar", "Feature_Count", "Share_of_Features", "Mean_Non_Null_Rate", "Mean_Univariate_AUC_ge713"])
    start_3c = row_3c_hdr + 1
    total_3c = start_3c + len(pillars)

    # --- Table 3E: Layer 2 Author-GroupKFold Diagnostic (placed cleanly above 3D) ---
    row_3e_sec = total_3c + 2
    ws.cell(row_3e_sec, 1, "3E. Layer 2 Author-GroupKFold Diagnostic (0% First/Last Author Overlap)").font = _SECTION_FONT
    row_3e_hdr = row_3e_sec + 1
    _style_header_row(
        ws,
        row_3e_hdr,
        [
            "Layer2_Feature_Set",
            "N_Features",
            "Mean_298",
            "Std_298",
            "Delta_vs_Best_Layer1",
            "Mean_Q",
            "Mean_R",
            "Q_minus_R",
            "Mean_Kept_Pct",
            "Binary_AUC",
            "Spearman_Rho",
            "OOF_LogLoss_Cal",
        ],
    )
    if has_layer2:
        l2_df = pd.read_csv(layer2_path)
    else:
        l2_df = pd.DataFrame(
            [
                {
                    "feature_name": "pending_layer2_eval",
                    "n_features": 0,
                    "mean_298": 0.0,
                    "std_298": 0.0,
                    "mean_Q": 0.0,
                    "mean_R": 0.0,
                    "mean_kept_pct": 0.0,
                    "binary_auc": 0.0,
                    "spearman_rho": 0.0,
                    "oof_logloss_cal": 0.0,
                }
            ]
        )
    row_3e_start = row_3e_hdr + 1
    row_3e_end = row_3e_start + len(l2_df) - 1
    for idx, rec in enumerate(l2_df.to_dict(orient="records")):
        r = row_3e_start + idx
        ws.cell(r, 1, str(rec.get("feature_name", f"layer2_{idx}")))
        ws.cell(r, 2, int(rec.get("n_features", 0)))
        ws.cell(r, 3, float(rec.get("mean_298", 0.0)))
        ws.cell(r, 4, float(rec.get("std_298", 0.0)))
        ws.cell(r, 5, f"=C{r}-$C${best_3a}")
        ws.cell(r, 6, float(rec.get("mean_Q", 0.0)))
        ws.cell(r, 7, float(rec.get("mean_R", 0.0)))
        ws.cell(r, 8, f"=F{r}-G{r}")
        kept_val = float(rec.get("mean_kept_pct", 0.0))
        ws.cell(r, 9, kept_val / 100.0 if kept_val > 1.0 else kept_val)
        ws.cell(r, 10, float(rec.get("binary_auc", 0.0)))
        ws.cell(r, 11, float(rec.get("spearman_rho", 0.0)))
        ws.cell(r, 12, float(rec.get("oof_logloss_cal", 0.0)))
        fmts_3e = [None, _FMT_INT, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_DEC]
        for c in range(1, 13):
            _style_data_cell(ws.cell(r, c), idx, fmts_3e[c - 1], align="left" if c == 1 else "right")

    row_3d_sec = row_3e_end + 2
    row_3d_hdr = row_3d_sec + 1
    row_3d_start = row_3d_hdr + 1
    row_3d_end = row_3d_start + len(inv_df) - 1

    # Write 3D Feature Inventory Detail Table
    ws.cell(row_3d_sec, 1, "3D. Detailed Feature Inventory").font = _SECTION_FONT
    _style_header_row(
        ws,
        row_3d_hdr,
        [
            "Pillar",
            "Feature_Name",
            "Dtype",
            "Leakage_Scope",
            "Non_Null_Rate",
            "Train_Mean",
            "Train_Std",
            "Univariate_AUC_ge713",
            "Spearman_Rho_ge713",
        ],
    )
    for idx, rec in enumerate(inv_df.to_dict(orient="records")):
        r = row_3d_start + idx
        auc_val = rec.get("univariate_auc_ge713", 0.5)
        rho_val = rec.get("spearman_rho_ge713", 0.0)
        ws.cell(r, 1, str(rec.get(pillar_col, "unknown")))
        ws.cell(r, 2, str(rec.get("feature_name", f"f_{idx}")))
        ws.cell(r, 3, str(rec.get("dtype", "float32")))
        ws.cell(r, 4, str(rec.get("leakage_scope", "unknown")))
        ws.cell(r, 5, float(rec.get("non_null_rate", 1.0)))
        ws.cell(r, 6, float(rec.get("train_mean", 0.0)))
        ws.cell(r, 7, float(rec.get("train_std", 0.0)))
        ws.cell(r, 8, 0.5 if pd.isna(auc_val) else float(auc_val))
        ws.cell(r, 9, 0.0 if pd.isna(rho_val) else float(rho_val))
        fmts_3d = [None, None, None, None, _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC]
        for c in range(1, 10):
            _style_data_cell(ws.cell(r, c), idx, fmts_3d[c - 1], align="left" if c <= 4 else "right")

    rng_pil = f"$A${row_3d_start}:$A${row_3d_end}"
    rng_nnr = f"$E${row_3d_start}:$E${row_3d_end}"
    rng_uauc = f"$H${row_3d_start}:$H${row_3d_end}"

    for idx, p_name in enumerate(pillars):
        r = start_3c + idx
        ws.cell(r, 1, p_name)
        ws.cell(r, 2, f"=COUNTIF({rng_pil}, A{r})")
        ws.cell(r, 3, f"=IFERROR(B{r}/$B${total_3c}, 0)")
        ws.cell(r, 4, f"=IFERROR(AVERAGEIF({rng_pil}, A{r}, {rng_nnr}), 0)")
        ws.cell(r, 5, f"=IFERROR(AVERAGEIF({rng_pil}, A{r}, {rng_uauc}), 0)")
        for c, fmt in enumerate((None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_DEC), start=1):
            _style_data_cell(ws.cell(r, c), idx, fmt, align="left" if c == 1 else "right")

    ws.cell(total_3c, 1, "Total Features")
    ws.cell(total_3c, 2, f"=SUM(B{start_3c}:B{total_3c - 1})")
    ws.cell(total_3c, 3, f"=SUM(C{start_3c}:C{total_3c - 1})")
    ws.cell(total_3c, 4, f"=AVERAGE({rng_nnr})")
    ws.cell(total_3c, 5, f"=AVERAGE({rng_uauc})")
    for c, fmt in enumerate((None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_DEC), start=1):
        _style_data_cell(ws.cell(total_3c, c), 0, fmt, align="left" if c == 1 else "right", is_total=True)

    _autofit_columns(ws)


def generate_audit_workbook(
    cfg: ProjectConfig | None = None,
    output_path: Path | None = None,
) -> Path:
    """Build and save the Session 1 EDA and Feature Audit Excel workbook."""
    cfg = cfg or load_config()
    cfg.ensure_output_dirs()
    out_path = output_path or (cfg.reports_tables_dir / "session1_eda_and_feature_audit.xlsx")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tr_raw, te_raw, _ = load_raw_datasets(cfg)
    tr = clean_dataframe(tr_raw, is_train=True, id_threshold=cfg.id_threshold)
    te = clean_dataframe(te_raw, is_train=False, id_threshold=cfg.id_threshold)
    doi_tr, doi_te = build_doi_forensic_features(tr, te, cfg)

    wb = openpyxl.Workbook()
    # Remove default sheet after creating custom tabs
    default_ws = wb.active

    _build_distribution_shift_tab(wb, tr, te, doi_tr, doi_te, cfg)
    _build_baseline_forensics_tab(wb, tr, te, doi_te, cfg)
    _build_feature_ablation_tab(wb, tr, cfg)

    wb.remove(default_ws)
    wb.save(out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Session 1 EDA & Feature Audit XLSX.")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config path.")
    parser.add_argument("--output", type=str, default=None, help="Optional output .xlsx path.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out = Path(args.output) if args.output else None
    saved_path = generate_audit_workbook(cfg=cfg, output_path=out)
    print(f"Saved audit workbook to: {saved_path}")


if __name__ == "__main__":
    main()
