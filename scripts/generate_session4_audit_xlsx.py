"""Generate Session 4 Final Experiments, Diversity, Calibration, Optimization & Forensic Audit Workbook.

Outputs ``reports/tables/session4_final_experiments_and_error_analysis.xlsx`` with 5 tabs:
1. ``8Family_Leaderboard``
2. ``Correlation_Matrix``
3. ``Calibration_And_PriorShift``
4. ``5Round_Optimization_Log``
5. ``Forensic_vs_063457_064833``

Uses Arial font and Excel-2007-compatible dynamic formulas only (SUM, AVERAGE, MAX, MIN,
COUNTIF, COUNTA, SUMIF, AVERAGEIF, IFERROR, IF, ABS) and recalculates cached values via
LibreOffice Calc with an openpyxl data_only=True self-audit verifying 0 errors / 0 None.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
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
from src.utils.config import ProjectConfig, load_config
from src.utils.io_cleaner import clean_dataframe, load_raw_datasets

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
_FMT_DEC2 = "0.00"
_FMT_DELTA = "+0.0000;-0.0000;0.0000"
_FMT_PP = "+0.00;-0.00;0.00"

_EXCEL_ERRORS = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "Err:")


def _resolve_s1_dir(cfg: ProjectConfig) -> Path:
    s1 = cfg.project_root / "artifacts" / "session1"
    return s1 if s1.exists() else cfg.artifacts_dir


def _resolve_s2_dir(cfg: ProjectConfig) -> Path:
    return cfg.project_root / "artifacts" / "session2"


def _resolve_s3_dir(cfg: ProjectConfig) -> Path:
    return cfg.project_root / "artifacts" / "session3"


def _resolve_s4_dir(cfg: ProjectConfig) -> Path:
    return cfg.project_root / "artifacts" / "session4"


def _resolve_baseline_064833_path(cfg: ProjectConfig) -> Path:
    for p in (
        cfg.project_root / "submissions" / "submission_064833_baseline.csv",
        cfg.baseline_sub_path,
        cfg.project_root / "submission" / "submission_064833_baseline.csv",
    ):
        if p.exists():
            return p
    return cfg.project_root / "submissions" / "submission_064833_baseline.csv"


def _resolve_s2_hedge_063457_path(cfg: ProjectConfig) -> Path:
    for p in (
        cfg.project_root / "submissions" / "archive" / "session2_hedge_063457.csv",
        cfg.project_root / "submissions" / "submission_hedge.csv",
    ):
        if p.exists():
            return p
    return cfg.project_root / "submissions" / "archive" / "session2_hedge_063457.csv"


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


def _pct_as_fraction(val: Any) -> float:
    v = float(val or 0.0)
    return v / 100.0 if v > 1.0 else v


def _load_s4_model_rows(cfg: ProjectConfig) -> list[dict[str, Any]]:
    s4_dir = _resolve_s4_dir(cfg)
    s1_dir = _resolve_s1_dir(cfg)
    final_dir = s4_dir / "models_final"
    models_dir = final_dir if final_dir.exists() else (s4_dir / "models")
    rows: list[dict[str, Any]] = []

    lb_csv = s4_dir / "leaderboard_8families.csv"
    if lb_csv.exists():
        lb_df = pd.read_csv(lb_csv)
        for _, r in lb_df.iterrows():
            rows.append(
                {
                    "name": str(r.get("name", r.get("model", ""))),
                    "family": str(r.get("family", "unknown")),
                    "formulation": str(r.get("formulation", "unknown")),
                    "mean_298": float(r.get("l1_mean_298", r.get("mean_298", 0.0))),
                    "std_298": float(r.get("l1_std_298", r.get("std_298", 0.0))),
                    "p10_298": float(r.get("l1_p10_298", r.get("p10_298", 0.0))),
                    "mean_Q": float(r.get("l1_mean_Q", r.get("mean_Q", 0.0))),
                    "mean_R": float(r.get("l1_mean_R", r.get("mean_R", 0.0))),
                    "kept_frac": _pct_as_fraction(r.get("l1_kept_pct", r.get("mean_kept_pct", 0.0))),
                    "binary_auc": float(r.get("l1_auc", r.get("l1_binary_auc", r.get("binary_auc", 0.5)))),
                    "spearman_rho": float(r.get("l1_rho", r.get("l1_spearman_rho", r.get("spearman_rho", 0.0)))),
                    "logloss_cal": float(r.get("l1_logloss_cal", r.get("oof_logloss_cal", 0.0))),
                    "temperature": float(r.get("temperature", 1.0)),
                    "l2_mean_298": float(r.get("l2_mean_298", 0.0)),
                    "wall_seconds": float(r.get("wall_seconds", 0.0)),
                    "peak_rss_mb": float(r.get("peak_rss_mb", 0.0)),
                }
            )
    elif models_dir.exists():
        for jp in sorted(models_dir.glob("*.json")):
            meta = json.loads(jp.read_text(encoding="utf-8"))
            m1 = meta.get("metrics_l1", {}) or {}
            m2 = meta.get("metrics_l2", {}) or {}
            rows.append(
                {
                    "name": str(meta.get("name", jp.stem)),
                    "family": str(meta.get("family", "unknown")),
                    "formulation": str(meta.get("formulation", "unknown")),
                    "mean_298": float(m1.get("mean_298", 0.0)),
                    "std_298": float(m1.get("std_298", 0.0)),
                    "p10_298": float(m1.get("p10_298", 0.0)),
                    "mean_Q": float(m1.get("mean_Q", 0.0)),
                    "mean_R": float(m1.get("mean_R", 0.0)),
                    "kept_frac": _pct_as_fraction(m1.get("mean_kept_pct", 0.0)),
                    "binary_auc": float(m1.get("binary_auc", 0.5)),
                    "spearman_rho": float(m1.get("spearman_rho", 0.0)),
                    "logloss_cal": float(m1.get("oof_logloss_cal", 0.0)),
                    "temperature": float(m1.get("temperature", 1.0)),
                    "l2_mean_298": float(m2.get("mean_298", 0.0)),
                    "wall_seconds": float(meta.get("wall_seconds", 0.0)),
                    "peak_rss_mb": float(meta.get("peak_rss_mb", 0.0)),
                }
            )

    ens_path = s4_dir / "ensemble_summary.json"
    if ens_path.exists():
        ens = json.loads(ens_path.read_text(encoding="utf-8"))
        l2_ens = ens.get("layer2_ensemble", {}) or {}
        for key, label in (
            ("base_ensemble", "s4_ensemble_base_8fam"),
            ("nested_primary", "s4_ensemble_nested_primary"),
            ("nested_hedge", "s4_ensemble_nested_hedge"),
            ("full_primary", "s4_ensemble_full_primary"),
            ("full_hedge", "s4_ensemble_full_hedge"),
            ("layer2_ensemble", "s4_ensemble_layer2_primary"),
            ("layer2_hedge", "s4_ensemble_layer2_hedge"),
        ):
            sub = ens.get(key)
            if isinstance(sub, dict) and "mean_298" in sub and not any(r["name"] == label for r in rows):
                rows.append(
                    {
                        "name": label,
                        "family": "ensemble",
                        "formulation": str(sub.get("formulation", key)),
                        "mean_298": float(sub.get("mean_298", 0.0)),
                        "std_298": float(sub.get("std_298", 0.0)),
                        "p10_298": float(sub.get("p10_298", 0.0)),
                        "mean_Q": float(sub.get("mean_Q", 0.0)),
                        "mean_R": float(sub.get("mean_R", 0.0)),
                        "kept_frac": _pct_as_fraction(sub.get("mean_kept_pct", 0.0)),
                        "binary_auc": float(sub.get("binary_auc", 0.5)),
                        "spearman_rho": float(sub.get("spearman_rho", 0.0)),
                        "logloss_cal": float(sub.get("logloss_cal", sub.get("oof_logloss_cal", 0.0))),
                        "temperature": float(sub.get("temperature", ens.get("temperature", 1.0))),
                        "l2_mean_298": float(sub.get("l2_mean_298", l2_ens.get("mean_298", 0.0))),
                        "wall_seconds": 0.0,
                        "peak_rss_mb": 0.0,
                    }
                )

    s1_path = s1_dir / "session1_summary.json"
    if s1_path.exists():
        s1 = json.loads(s1_path.read_text(encoding="utf-8"))
        l1_d = s1.get("layer1_all_pillars_dense", {})
        l2_b = s1.get("layer2_best", {})
        if l1_d and not any(r["name"] == "s1_dense_ordinal_baseline" for r in rows):
            rows.append(
                {
                    "name": "s1_dense_ordinal_baseline",
                    "family": "session1_ref",
                    "formulation": "ordinal_4th",
                    "mean_298": float(l1_d.get("mean_298", 0.0)),
                    "std_298": float(l1_d.get("std_298", 0.0)),
                    "p10_298": float(l1_d.get("p10_298", 0.0)),
                    "mean_Q": float(l1_d.get("mean_Q", 0.0)),
                    "mean_R": float(l1_d.get("mean_R", 0.0)),
                    "kept_frac": _pct_as_fraction(l1_d.get("mean_kept_pct", 0.0)),
                    "binary_auc": float(l1_d.get("binary_auc", 0.5)),
                    "spearman_rho": float(l1_d.get("spearman_rho", 0.0)),
                    "logloss_cal": float(l1_d.get("oof_logloss_cal", 0.0)),
                    "temperature": float(l1_d.get("temperature", 1.0)),
                    "l2_mean_298": float(l2_b.get("mean_298", 0.0)),
                    "wall_seconds": float(s1.get("resources", {}).get("total_wall_seconds", 0.0)),
                    "peak_rss_mb": float(s1.get("resources", {}).get("peak_rss_mb", 0.0)),
                }
            )

    if not rows:
        rows.append(
            {
                "name": "pending_session4_models",
                "family": "pending",
                "formulation": "pending",
                "mean_298": 0.0,
                "std_298": 0.0,
                "p10_298": 0.0,
                "mean_Q": 0.0,
                "mean_R": 0.0,
                "kept_frac": 0.0,
                "binary_auc": 0.5,
                "spearman_rho": 0.0,
                "logloss_cal": 0.0,
                "temperature": 1.0,
                "l2_mean_298": 0.0,
                "wall_seconds": 0.0,
                "peak_rss_mb": 0.0,
            }
        )

    rows.sort(key=lambda r: r["mean_298"], reverse=True)
    return rows


def _build_leaderboard_tab(wb: openpyxl.Workbook, cfg: ProjectConfig) -> None:
    ws = wb.create_sheet(title="8Family_Leaderboard")
    ws.views.sheetView[0].showGridLines = True

    ws["A1"] = "Session 4 Multi-View 8-Family Model & Ensemble Leaderboard (Layer 1 & Layer 2)"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = (
        f"Benchmarks: Kaggle Public Baseline = 0.60953 | Prior Sub = 0.64833 | "
        f"S2 Hedge Sub = 0.63457 | Generated UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')}"
    )
    ws["A2"].font = _NOTE_FONT

    ws["A4"] = "1A. Full 8-Family Model & Ensemble Leaderboard (Sorted Descending by Layer 1 Mean 298)"
    ws["A4"].font = _SECTION_FONT
    headers = [
        "Model_Name",
        "Family",
        "Formulation",
        "L1_Mean_298",
        "L1_Std_298",
        "L1_P10_298",
        "L1_Mean_Q",
        "L1_Mean_R",
        "L1_Kept_Pct",
        "L1_Binary_AUC",
        "L1_Spearman_Rho",
        "L1_Cal_LogLoss",
        "Temperature",
        "L2_Mean_298",
        "L2_Minus_L1",
        "Delta_vs_S1_06139",
        "Wall_Seconds",
        "Peak_RSS_MB",
    ]
    _style_header_row(ws, 5, headers)

    rows = _load_s4_model_rows(cfg)
    start_r = 6
    end_r = start_r + len(rows) - 1
    for idx, rec in enumerate(rows):
        r = start_r + idx
        ws.cell(r, 1, rec["name"])
        ws.cell(r, 2, rec["family"])
        ws.cell(r, 3, rec["formulation"])
        ws.cell(r, 4, rec["mean_298"])
        ws.cell(r, 5, rec["std_298"])
        ws.cell(r, 6, rec["p10_298"])
        ws.cell(r, 7, rec["mean_Q"])
        ws.cell(r, 8, rec["mean_R"])
        ws.cell(r, 9, rec["kept_frac"])
        ws.cell(r, 10, rec["binary_auc"])
        ws.cell(r, 11, rec["spearman_rho"])
        ws.cell(r, 12, rec["logloss_cal"])
        ws.cell(r, 13, rec["temperature"])
        ws.cell(r, 14, rec["l2_mean_298"])
        ws.cell(r, 15, f"=IF(N{r}>0,N{r}-D{r},0)")
        ws.cell(r, 16, f"=D{r}-0.6139")
        ws.cell(r, 17, rec["wall_seconds"])
        ws.cell(r, 18, rec["peak_rss_mb"])

        fmts = [
            None, None, None, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC,
            _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DELTA,
            _FMT_DELTA, _FMT_DEC2, _FMT_DEC2,
        ]
        for c in range(1, 19):
            _style_data_cell(ws.cell(r, c), idx, fmts[c - 1], align="left" if c <= 3 else "right")

    best_r = end_r + 1
    ws.cell(best_r, 1, "Summary (MAX / MIN / AVERAGE)")
    ws.cell(best_r, 2, f'=COUNTIF(A{start_r}:A{end_r}, "*")')
    ws.cell(best_r, 3, "All Entries")
    ws.cell(best_r, 4, f"=MAX(D{start_r}:D{end_r})")
    ws.cell(best_r, 5, f"=MIN(E{start_r}:E{end_r})")
    ws.cell(best_r, 6, f"=MAX(F{start_r}:F{end_r})")
    ws.cell(best_r, 7, f"=MAX(G{start_r}:G{end_r})")
    ws.cell(best_r, 8, f"=MAX(H{start_r}:H{end_r})")
    ws.cell(best_r, 9, f"=AVERAGE(I{start_r}:I{end_r})")
    ws.cell(best_r, 10, f"=MAX(J{start_r}:J{end_r})")
    ws.cell(best_r, 11, f"=MAX(K{start_r}:K{end_r})")
    ws.cell(best_r, 12, f"=MIN(L{start_r}:L{end_r})")
    ws.cell(best_r, 13, f"=AVERAGE(M{start_r}:M{end_r})")
    ws.cell(best_r, 14, f"=MAX(N{start_r}:N{end_r})")
    ws.cell(best_r, 15, f"=AVERAGE(O{start_r}:O{end_r})")
    ws.cell(best_r, 16, f"=MAX(P{start_r}:P{end_r})")
    ws.cell(best_r, 17, f"=SUM(Q{start_r}:Q{end_r})")
    ws.cell(best_r, 18, f"=MAX(R{start_r}:R{end_r})")
    fmts_sum = [
        None, _FMT_INT, None, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC,
        _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DELTA,
        _FMT_DELTA, _FMT_DEC2, _FMT_DEC2,
    ]
    for c in range(1, 19):
        _style_data_cell(
            ws.cell(best_r, c),
            0,
            fmts_sum[c - 1],
            align="left" if c in (1, 3) else "right",
            is_total=True,
        )

    sec_1b = best_r + 2
    ws.cell(sec_1b, 1, "1B. Family-Level Summary (Dynamic COUNTIF & AVERAGEIF)").font = _SECTION_FONT
    _style_header_row(
        ws,
        sec_1b + 1,
        [
            "Family",
            "Model_Count",
            "Avg_L1_Mean_298",
            "Avg_L1_AUC",
            "Avg_L1_Spearman",
            "Avg_L2_Mean_298",
            "Total_Wall_Seconds",
        ],
    )
    families = sorted(set(r["family"] for r in rows))
    f_start = sec_1b + 2
    f_total = f_start + len(families)
    rng_fam = f"$B${start_r}:$B${end_r}"
    rng_m298 = f"$D${start_r}:$D${end_r}"
    rng_auc = f"$J${start_r}:$J${end_r}"
    rng_rho = f"$K${start_r}:$K${end_r}"
    rng_l2 = f"$N${start_r}:$N${end_r}"
    rng_wall = f"$Q${start_r}:$Q${end_r}"

    for idx, fam in enumerate(families):
        r = f_start + idx
        ws.cell(r, 1, fam)
        ws.cell(r, 2, f"=COUNTIF({rng_fam}, A{r})")
        ws.cell(r, 3, f"=IFERROR(AVERAGEIF({rng_fam}, A{r}, {rng_m298}), 0)")
        ws.cell(r, 4, f"=IFERROR(AVERAGEIF({rng_fam}, A{r}, {rng_auc}), 0)")
        ws.cell(r, 5, f"=IFERROR(AVERAGEIF({rng_fam}, A{r}, {rng_rho}), 0)")
        ws.cell(r, 6, f"=IFERROR(AVERAGEIF({rng_fam}, A{r}, {rng_l2}), 0)")
        ws.cell(r, 7, f"=SUMIF({rng_fam}, A{r}, {rng_wall})")
        for c, fmt in enumerate((None, _FMT_INT, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC2), start=1):
            _style_data_cell(ws.cell(r, c), idx, fmt, align="left" if c == 1 else "right")

    ws.cell(f_total, 1, "Total / Overall")
    ws.cell(f_total, 2, f"=SUM(B{f_start}:B{f_total - 1})")
    ws.cell(f_total, 3, f"=AVERAGE({rng_m298})")
    ws.cell(f_total, 4, f"=AVERAGE({rng_auc})")
    ws.cell(f_total, 5, f"=AVERAGE({rng_rho})")
    ws.cell(f_total, 6, f"=AVERAGE({rng_l2})")
    ws.cell(f_total, 7, f"=SUM(G{f_start}:G{f_total - 1})")
    for c, fmt in enumerate((None, _FMT_INT, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC2), start=1):
        _style_data_cell(
            ws.cell(f_total, c), 0, fmt, align="left" if c == 1 else "right", is_total=True
        )

    _autofit_columns(ws)


def _load_or_compute_corr_df(cfg: ProjectConfig, channel: str) -> pd.DataFrame:
    s4_dir = _resolve_s4_dir(cfg)
    csv_path = s4_dir / ("correlation_matrix_mu.csv" if channel == "mu" else "correlation_matrix_p.csv")
    if csv_path.exists():
        return pd.read_csv(csv_path, index_col=0)

    final_dir = s4_dir / "models_final"
    models_dir = final_dir if final_dir.exists() else (s4_dir / "models")
    key = "oof_mu_gain_l1" if channel == "mu" else "oof_p_worth_l1"
    data_map: dict[str, np.ndarray] = {}
    if models_dir.exists():
        for npz_p in sorted(models_dir.glob("*.npz")):
            with np.load(npz_p) as d:
                if key in d:
                    data_map[npz_p.stem] = np.asarray(d[key], dtype=np.float64)
    if len(data_map) >= 2:
        return pd.DataFrame(data_map).corr(method="pearson")
    return pd.DataFrame({"pending_model_1": [1.0]}, index=["pending_model_1"])


def _write_corr_table(ws: Any, sec_row: int, title: str, corr_df: pd.DataFrame) -> int:
    ws.cell(sec_row, 1, title).font = _SECTION_FONT
    names = [str(c) for c in corr_df.columns]
    n = len(names)
    hdr_row = sec_row + 1
    headers = ["Model"] + names + ["Mean_Corr_Incl_Self", "Min_Corr_Pair"]
    _style_header_row(ws, hdr_row, headers)

    start_r = hdr_row + 1
    end_r = start_r + n - 1
    last_mat_col = get_column_letter(1 + n)
    for i, row_name in enumerate(names):
        r = start_r + i
        ws.cell(r, 1, row_name)
        _style_data_cell(ws.cell(r, 1), i, None, align="left")
        for j in range(n):
            c = 2 + j
            val = float(corr_df.iloc[i, j])
            ws.cell(r, c, val)
            _style_data_cell(ws.cell(r, c), i, _FMT_DEC, align="right")
        ws.cell(r, 2 + n, f"=AVERAGE(B{r}:{last_mat_col}{r})")
        ws.cell(r, 3 + n, f"=MIN(B{r}:{last_mat_col}{r})")
        _style_data_cell(ws.cell(r, 2 + n), i, _FMT_DEC, align="right")
        _style_data_cell(ws.cell(r, 3 + n), i, _FMT_DEC, align="right")

    avg_r = end_r + 1
    ws.cell(avg_r, 1, "Average Across Models")
    _style_data_cell(ws.cell(avg_r, 1), 0, None, align="left", is_total=True)
    for j in range(n):
        col_let = get_column_letter(2 + j)
        ws.cell(avg_r, 2 + j, f"=AVERAGE({col_let}{start_r}:{col_let}{end_r})")
        _style_data_cell(ws.cell(avg_r, 2 + j), 0, _FMT_DEC, align="right", is_total=True)
    col_mean = get_column_letter(2 + n)
    col_min = get_column_letter(3 + n)
    ws.cell(avg_r, 2 + n, f"=AVERAGE({col_mean}{start_r}:{col_mean}{end_r})")
    ws.cell(avg_r, 3 + n, f"=MIN({col_min}{start_r}:{col_min}{end_r})")
    _style_data_cell(ws.cell(avg_r, 2 + n), 0, _FMT_DEC, align="right", is_total=True)
    _style_data_cell(ws.cell(avg_r, 3 + n), 0, _FMT_DEC, align="right", is_total=True)
    return avg_r


def _build_correlation_tab(wb: openpyxl.Workbook, cfg: ProjectConfig) -> None:
    ws = wb.create_sheet(title="Correlation_Matrix")
    ws.views.sheetView[0].showGridLines = True
    s4_dir = _resolve_s4_dir(cfg)
    ens_path = s4_dir / "ensemble_summary.json"
    note_extra = ""
    if ens_path.exists():
        ens = json.loads(ens_path.read_text(encoding="utf-8"))
        corr_stats = ens.get("correlation_stats", {}) or {}
        ov = ens.get("mean_overall_offdiag_corr", corr_stats.get("mean_overall_offdiag_mu"))
        it = ens.get("mean_inter_family_offdiag_corr", corr_stats.get("mean_inter_family_offdiag_mu"))
        if ov is not None and it is not None:
            note_extra = f" | Overall off-diag r = {float(ov):.4f} | Inter-family off-diag r = {float(it):.4f}"

    ws["A1"] = "Session 4 Cross-Family Prediction Correlation Matrices (8-Family Diversity Audit)"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = f"Pearson correlations on Layer 1 OOF predictions (mu_gain and p_worth){note_extra}."
    ws["A2"].font = _NOTE_FONT

    corr_mu = _load_or_compute_corr_df(cfg, "mu")
    corr_p = _load_or_compute_corr_df(cfg, "p")

    if len(corr_mu) >= 2:
        c_names = list(corr_mu.columns)
        t_idx = [i for i, n in enumerate(c_names) if n.startswith(("catboost", "lgbm", "xgb", "rf_", "extratrees"))]
        nt_idx = [i for i in range(len(c_names)) if i not in t_idx]
        c_mat = corr_mu.to_numpy(dtype=float)
        if t_idx and nt_idx:
            t_v_nt = float(c_mat[np.ix_(t_idx, nt_idx)].mean())
            w_t = float(c_mat[np.ix_(t_idx, t_idx)][~np.eye(len(t_idx), dtype=bool)].mean()) if len(t_idx) > 1 else 1.0
            w_nt = float(c_mat[np.ix_(nt_idx, nt_idx)][~np.eye(len(nt_idx), dtype=bool)].mean()) if len(nt_idx) > 1 else 1.0
            ws["A2"] = (
                f"Pearson correlations on Layer 1 OOF predictions (mu_gain and p_worth){note_extra} | "
                f"Tree-vs-NonTree r = {t_v_nt:.4f} | Within-Tree r = {w_t:.4f} | Within-NonTree r = {w_nt:.4f}."
            )

    end_2a = _write_corr_table(
        ws, 4, "2A. OOF Expected Gain (mu_gain) Pearson Correlation Matrix", corr_mu
    )
    _write_corr_table(
        ws, end_2a + 2, "2B. OOF Worth-Reading Probability (p_worth) Pearson Correlation Matrix", corr_p
    )
    _autofit_columns(ws)


def _build_calibration_and_priorshift_tab(wb: openpyxl.Workbook, cfg: ProjectConfig) -> None:
    ws = wb.create_sheet(title="Calibration_And_PriorShift")
    ws.views.sheetView[0].showGridLines = True
    s4_dir = _resolve_s4_dir(cfg)

    ws["A1"] = "Session 4 Temperature Calibration, Cutoff Tradeoff & Train-vs-Test Prior-Shift Audit"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = (
        "Evaluated strictly on OOF id >= 713 predictions using OptimalPriorityPostProcessor "
        "(Platt + Affine + T) and Test 596 prior-shift checks."
    )
    ws["A2"].font = _NOTE_FONT

    # --- 3A: Temperature Sensitivity ---
    ws["A4"] = "3A. Temperature Scaling (T) Sensitivity Curve"
    ws["A4"].font = _SECTION_FONT
    cal_path = s4_dir / "calibration_curve.csv"
    if cal_path.exists():
        cal_df = pd.read_csv(cal_path)
    else:
        cal_df = pd.DataFrame(
            [{"temperature": 1.0, "oof_logloss": 0.0, "mean_298": 0.0, "mean_Q": 0.0, "mean_R": 0.0, "mean_kept_pct": 0.0}]
        )

    _style_header_row(
        ws,
        5,
        ["Temperature", "OOF_LogLoss", "Mean_298", "Delta_vs_First_298", "Mean_Q", "Mean_R", "Mean_Kept_Pct"],
    )
    t_start = 6
    t_end = t_start + len(cal_df) - 1
    for idx, row in enumerate(cal_df.to_dict(orient="records")):
        r = t_start + idx
        ws.cell(r, 1, float(row.get("temperature", row.get("temp", 1.0))))
        ws.cell(r, 2, float(row.get("oof_logloss", row.get("logloss_cal", row.get("logloss", 0.0)))))
        ws.cell(r, 3, float(row.get("mean_298", row.get("score", 0.0))))
        ws.cell(r, 4, f"=C{r}-$C${t_start}")
        ws.cell(r, 5, float(row.get("mean_Q", row.get("Q", 0.0))))
        ws.cell(r, 6, float(row.get("mean_R", row.get("R", 0.0))))
        ws.cell(r, 7, _pct_as_fraction(row.get("mean_kept_pct", row.get("kept_pct", 0.0))))
        for c, fmt in enumerate((_FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DELTA, _FMT_DEC, _FMT_DEC, _FMT_PCT), start=1):
            _style_data_cell(ws.cell(r, c), idx, fmt, align="right")

    t_best = t_end + 1
    ws.cell(t_best, 1, "Optimal (MIN NLL / MAX 298)")
    ws.cell(t_best, 2, f"=MIN(B{t_start}:B{t_end})")
    ws.cell(t_best, 3, f"=MAX(C{t_start}:C{t_end})")
    ws.cell(t_best, 4, f"=MAX(D{t_start}:D{t_end})")
    ws.cell(t_best, 5, f"=MAX(E{t_start}:E{t_end})")
    ws.cell(t_best, 6, f"=MAX(F{t_start}:F{t_end})")
    ws.cell(t_best, 7, f"=AVERAGE(G{t_start}:G{t_end})")
    for c, fmt in enumerate((None, _FMT_DEC, _FMT_DEC, _FMT_DELTA, _FMT_DEC, _FMT_DEC, _FMT_PCT), start=1):
        _style_data_cell(ws.cell(t_best, c), 0, fmt, align="left" if c == 1 else "right", is_total=True)

    # --- 3B: Cutoff Tradeoff ---
    sec_3b = t_best + 2
    ws.cell(sec_3b, 1, "3B. Relevance (Q), Coverage (R) & Harmonic Score Tradeoff Across Kept %").font = _SECTION_FONT
    cut_path = s4_dir / "cutoff_tradeoff.csv"
    if cut_path.exists():
        cut_df = pd.read_csv(cut_path)
    else:
        cut_df = pd.DataFrame([{"kept_pct": 0.58, "mean_Q": 0.0, "mean_R": 0.0, "mean_298": 0.0}])

    _style_header_row(
        ws,
        sec_3b + 1,
        ["Target_Kept_Pct", "Mean_Q", "Mean_R", "Harmonic_Score", "Formula_Score_Check", "Q_minus_R"],
    )
    c_start = sec_3b + 2
    c_end = c_start + len(cut_df) - 1
    for idx, row in enumerate(cut_df.to_dict(orient="records")):
        r = c_start + idx
        ws.cell(r, 1, _pct_as_fraction(row.get("kept_pct", row.get("kept_frac", 0.0))))
        ws.cell(r, 2, float(row.get("mean_Q", row.get("Q", row.get("q", 0.0)))))
        ws.cell(r, 3, float(row.get("mean_R", row.get("R", row.get("r", 0.0)))))
        ws.cell(r, 4, float(row.get("mean_298", row.get("score", row.get("Score", 0.0)))))
        ws.cell(r, 5, f"=IFERROR(2*B{r}*C{r}/(B{r}+C{r}), 0)")
        ws.cell(r, 6, f"=B{r}-C{r}")
        for c, fmt in enumerate((_FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DELTA), start=1):
            _style_data_cell(ws.cell(r, c), idx, fmt, align="right")

    c_best = c_end + 1
    ws.cell(c_best, 1, "Peak / Range")
    ws.cell(c_best, 2, f"=MAX(B{c_start}:B{c_end})")
    ws.cell(c_best, 3, f"=MAX(C{c_start}:C{c_end})")
    ws.cell(c_best, 4, f"=MAX(D{c_start}:D{c_end})")
    ws.cell(c_best, 5, f"=MAX(E{c_start}:E{c_end})")
    ws.cell(c_best, 6, f"=AVERAGE(F{c_start}:F{c_end})")
    for c, fmt in enumerate((None, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DELTA), start=1):
        _style_data_cell(ws.cell(c_best, c), 0, fmt, align="left" if c == 1 else "right", is_total=True)

    # --- 3C: Ensemble Variants ---
    sec_3c = c_best + 2
    ws.cell(sec_3c, 1, "3C. Final Ensemble Comparison (Primary vs Hedge vs Stacker vs Layer 2)").font = _SECTION_FONT
    _style_header_row(
        ws,
        sec_3c + 1,
        ["Variant", "Mean_298", "Std_298", "P10_298", "Mean_Q", "Mean_R", "Kept_Pct", "Binary_AUC", "Cal_LogLoss"],
    )
    ens_path = s4_dir / "ensemble_summary.json"
    ens_rows: list[tuple[str, dict[str, Any]]] = []
    if ens_path.exists():
        ens = json.loads(ens_path.read_text(encoding="utf-8"))
        msc = ens.get("meta_strategy_comparison", {}) or {}
        for key, label in (
            ("base_ensemble", "Base 8-Family Ensemble"),
            ("nested_primary", "Final Nested Meta-CV (Primary)"),
            ("nested_hedge", "Final Nested Meta-CV (Hedge)"),
            ("nested_prob_derived", "Final Nested Meta-CV (Prob-Derived)"),
            ("nested_override_decoupled", "Final Nested Meta-CV (Override-Decoupled)"),
            ("full_primary", "Final Full-Fit Primary"),
            ("full_hedge", "Final Full-Fit Hedge"),
            ("layer2_ensemble", "Final Layer 2 Primary (Author-GroupKFold)"),
            ("layer2_hedge", "Final Layer 2 Hedge (Author-GroupKFold)"),
        ):
            sub = ens.get(key)
            if isinstance(sub, dict) and "mean_298" in sub:
                ens_rows.append((label, sub))
        for m_key, m_label in (
            ("l1_simplex", "Meta Strategy: Level 1 Simplex"),
            ("l2_logit_stacker", "Meta Strategy: Level 2 LogitSpaceStacker"),
            ("meta_hybrid_50_50", "Meta Strategy: 50/50 Meta-Hybrid"),
        ):
            sub = msc.get(m_key)
            if isinstance(sub, dict) and "mean_298" in sub:
                ens_rows.append((m_label, sub))
    if not ens_rows:
        ens_rows.append(("pending_ensemble_summary", {}))

    e_start = sec_3c + 2
    for idx, (label, sub) in enumerate(ens_rows):
        r = e_start + idx
        ws.cell(r, 1, label)
        ws.cell(r, 2, float(sub.get("mean_298", 0.0)))
        ws.cell(r, 3, float(sub.get("std_298", 0.0)))
        ws.cell(r, 4, float(sub.get("p10_298", 0.0)))
        ws.cell(r, 5, float(sub.get("mean_Q", 0.0)))
        ws.cell(r, 6, float(sub.get("mean_R", 0.0)))
        ws.cell(r, 7, _pct_as_fraction(sub.get("mean_kept_pct", 0.0)))
        ws.cell(r, 8, float(sub.get("binary_auc", 0.5)))
        ws.cell(r, 9, float(sub.get("logloss_cal", sub.get("oof_logloss_cal", 0.0))))
        for c, fmt in enumerate((None, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_PCT, _FMT_DEC, _FMT_DEC), start=1):
            _style_data_cell(ws.cell(r, c), idx, fmt, align="left" if c == 1 else "right")

    # --- 3D: Train vs Test Prior-Shift Audit ---
    sec_3d = e_start + len(ens_rows) + 1
    ws.cell(sec_3d, 1, "3D. Train (id >= 713) vs Test (596) Prior-Shift Audit by Venue").font = _SECTION_FONT
    _style_header_row(
        ws,
        sec_3d + 1,
        [
            "Venue",
            "N_OOF",
            "OOF_True_Worth_Pct",
            "OOF_Pred_Worth_Pct",
            "OOF_Kept_Pct",
            "N_Test",
            "Test_Pred_Worth_Pct",
            "Test_Kept_Pct",
            "Worth_Shift_pp",
            "Kept_Shift_pp",
        ],
    )
    ps_path = s4_dir / "prior_shift_audit.csv"
    if ps_path.exists():
        ps_df = pd.read_csv(ps_path)
    else:
        ps_df = pd.DataFrame(
            [
                {
                    "venue": "ALL",
                    "n_oof": 1781,
                    "oof_true_worth_pct": 0.0,
                    "oof_pred_worth_pct": 0.0,
                    "oof_kept_pct": 0.0,
                    "n_test": 596,
                    "test_pred_worth_pct": 0.0,
                    "test_kept_pct": 0.0,
                }
            ]
        )
    p_start = sec_3d + 2
    for idx, row in enumerate(ps_df.to_dict(orient="records")):
        r = p_start + idx
        is_all = str(row.get("venue", "")).upper() == "ALL"
        ws.cell(r, 1, str(row.get("venue", "-")))
        ws.cell(r, 2, int(row.get("n_oof", 0)))
        ws.cell(r, 3, _pct_as_fraction(row.get("oof_true_worth_pct", 0.0)))
        ws.cell(r, 4, _pct_as_fraction(row.get("oof_pred_worth_pct", 0.0)))
        ws.cell(r, 5, _pct_as_fraction(row.get("oof_kept_pct", 0.0)))
        ws.cell(r, 6, int(row.get("n_test", 0)))
        ws.cell(r, 7, _pct_as_fraction(row.get("test_pred_worth_pct", 0.0)))
        ws.cell(r, 8, _pct_as_fraction(row.get("test_kept_pct", 0.0)))
        ws.cell(r, 9, f"=(G{r}-D{r})*100")
        ws.cell(r, 10, f"=(H{r}-E{r})*100")
        fmts = [None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PP, _FMT_PP]
        for c, fmt in enumerate(fmts, start=1):
            _style_data_cell(ws.cell(r, c), idx, fmt, align="left" if c == 1 else "right", is_total=is_all)

    _autofit_columns(ws)


def _build_optimization_log_tab(wb: openpyxl.Workbook, cfg: ProjectConfig) -> None:
    ws = wb.create_sheet(title="5Round_Optimization_Log")
    ws.views.sheetView[0].showGridLines = True
    s4_dir = _resolve_s4_dir(cfg)

    ws["A1"] = "Session 4 Autonomous 5-Round Optimization Log & Ensemble Weights"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = "Rounds 0–5 evaluated with strict Nested L1 Mean 298 + P10 298 + L2 Author-GroupKFold Accept/Reject Gate."
    ws["A2"].font = _NOTE_FONT

    ws["A4"] = "4A. Iterative Optimization Rounds (Rounds 0 – 5)"
    ws["A4"].font = _SECTION_FONT
    _style_header_row(
        ws,
        5,
        [
            "Round",
            "Description",
            "Baseline_L1_298",
            "Candidate_L1_298",
            "Delta_L1_298",
            "Candidate_P10",
            "Candidate_L2_298",
            "Decision",
            "Rationale_Details",
        ],
    )

    log_path = s4_dir / "optimization_log.json"
    rounds: list[dict[str, Any]] = []
    base_gate: dict[str, Any] = {}
    if log_path.exists():
        raw = json.loads(log_path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            rounds = raw
        elif isinstance(raw, dict):
            rounds = list(raw.get("rounds", raw.get("history", [])))
            base_gate = dict((raw.get("baseline", {}) or {}).get("gate_metrics", {}) or {})
    if not rounds:
        rounds = [
            {
                "round": "pending",
                "name": "Awaiting run_session4_autonomous_optimization",
                "status": "REJECTED",
                "reason": "Pending Wave 2",
            }
        ]

    start_4a = 6
    end_4a = start_4a + len(rounds) - 1
    cur_base_s = float(base_gate.get("l1_mean_298", 0.0))
    for idx, rd in enumerate(rounds):
        r = start_4a + idx
        decision = str(
            rd.get("status", rd.get("decision", "ACCEPTED" if rd.get("accepted") else "REJECTED"))
        ).upper()
        cg = rd.get("candidate_gate", {}) or {}
        if cg and "l1_mean_298" in cg:
            cand_s = float(cg["l1_mean_298"])
            p10_s = float(cg.get("l1_p10_298", 0.0))
            l2_s = float(cg.get("l2_mean_298", 0.0))
        elif isinstance(rd.get("subset_trials"), list) and rd["subset_trials"]:
            best_sub = max(rd["subset_trials"], key=lambda s: float(s.get("l1_mean_298", 0.0)))
            cand_s = float(best_sub.get("l1_mean_298", 0.0))
            p10_s = float(best_sub.get("l1_p10_298", 0.0))
            l2_s = float(best_sub.get("l2_mean_298", 0.0))
        elif isinstance(rd.get("inner_validation"), list) and rd["inner_validation"]:
            best_iv = max(rd["inner_validation"], key=lambda s: float(s.get("pseudo_mean_298", 0.0)))
            cand_s = float(best_iv.get("pseudo_mean_298", 0.0))
            p10_s = float(rd.get("candidate_p10_298", 0.0))
            l2_s = float(rd.get("candidate_l2_298", 0.0))
        elif isinstance(rd.get("inner_validation"), dict) and "pseudo_mean_298" in rd["inner_validation"]:
            cand_s = float(rd["inner_validation"]["pseudo_mean_298"])
            p10_s = float(rd.get("candidate_p10_298", 0.0))
            l2_s = float(rd.get("candidate_l2_298", 0.0))
        else:
            cand_s = float(rd.get("candidate_mean_298", rd.get("l1_mean_298", 0.0)))
            p10_s = float(rd.get("candidate_p10_298", rd.get("l1_p10_298", 0.0)))
            l2_s = float(rd.get("candidate_l2_298", rd.get("l2_mean_298", 0.0)))

        base_s = float(rd.get("baseline_mean_298", cur_base_s))
        ws.cell(r, 1, str(rd.get("round", f"Round_{idx}")))
        ws.cell(r, 2, str(rd.get("description", rd.get("name", rd.get("title", "")))))
        ws.cell(r, 3, base_s)
        ws.cell(r, 4, cand_s)
        ws.cell(r, 5, f"=D{r}-C{r}")
        ws.cell(r, 6, p10_s)
        ws.cell(r, 7, l2_s)
        ws.cell(r, 8, decision)
        ws.cell(r, 9, str(rd.get("reason", rd.get("notes", "")))[:180])

        fmts = [None, None, _FMT_DEC, _FMT_DEC, _FMT_DELTA, _FMT_DEC, _FMT_DEC, None, None]
        aligns = ["left", "left", "right", "right", "right", "right", "right", "center", "left"]
        for c in range(1, 10):
            _style_data_cell(ws.cell(r, c), idx, fmts[c - 1], align=aligns[c - 1])
        if decision == "ACCEPTED" and cand_s > 0.0:
            cur_base_s = cand_s

    sum_4a = end_4a + 1
    ws.cell(sum_4a, 1, "Summary")
    ws.cell(sum_4a, 2, f'=COUNTA(A{start_4a}:A{end_4a}) & " Rounds"')
    ws.cell(sum_4a, 3, f"=MIN(C{start_4a}:C{end_4a})")
    ws.cell(sum_4a, 4, f"=MAX(D{start_4a}:D{end_4a})")
    ws.cell(sum_4a, 5, f"=MAX(E{start_4a}:E{end_4a})")
    ws.cell(sum_4a, 6, f"=MAX(F{start_4a}:F{end_4a})")
    ws.cell(sum_4a, 7, f"=MAX(G{start_4a}:G{end_4a})")
    ws.cell(sum_4a, 8, f'=COUNTIF(H{start_4a}:H{end_4a}, "ACCEPTED")')
    ws.cell(sum_4a, 9, "Count of ACCEPTED rounds in col H")
    for c, fmt in enumerate(
        (None, None, _FMT_DEC, _FMT_DEC, _FMT_DELTA, _FMT_DEC, _FMT_DEC, _FMT_INT, None), start=1
    ):
        _style_data_cell(
            ws.cell(sum_4a, c),
            0,
            fmt,
            align="left" if c in (1, 2, 9) else "right",
            is_total=True,
        )

    sec_4b = sum_4a + 2
    ws.cell(sec_4b, 1, "4B. Final Dirichlet Simplex Ensemble Weights").font = _SECTION_FONT
    _style_header_row(ws, sec_4b + 1, ["Model_Name", "Weight_Probs", "Weight_p_worth", "Weight_mu_gain"])

    ens_path = s4_dir / "ensemble_summary.json"
    weight_rows: list[dict[str, Any]] = []
    if ens_path.exists():
        ens = json.loads(ens_path.read_text(encoding="utf-8"))
        wp_dict = ens.get("weights_probs", {})
        wpw_dict = ens.get("weights_p", {})
        wmu_dict = ens.get("weights_mu", {})
        if isinstance(wp_dict, dict) and wp_dict:
            for m in wp_dict.keys():
                weight_rows.append(
                    {
                        "model": m,
                        "w_probs": float(wp_dict.get(m, 0.0)),
                        "w_p": float(wpw_dict.get(m, 0.0)) if isinstance(wpw_dict, dict) else 0.0,
                        "w_mu": float(wmu_dict.get(m, 0.0)) if isinstance(wmu_dict, dict) else 0.0,
                    }
                )
        elif isinstance(ens.get("models"), list) and ens["models"]:
            for m_rec in ens["models"]:
                weight_rows.append(
                    {
                        "model": m_rec.get("name", "-"),
                        "w_probs": float(m_rec.get("weight_probs", 0.0)),
                        "w_p": float(m_rec.get("weight_p", 0.0)),
                        "w_mu": float(m_rec.get("weight_mu", 0.0)),
                    }
                )
    if not weight_rows:
        weight_rows.append({"model": "pending_weights", "w_probs": 1.0, "w_p": 1.0, "w_mu": 1.0})

    w_start = sec_4b + 2
    w_end = w_start + len(weight_rows) - 1
    for idx, wr in enumerate(weight_rows):
        r = w_start + idx
        ws.cell(r, 1, str(wr["model"]))
        ws.cell(r, 2, float(wr["w_probs"]))
        ws.cell(r, 3, float(wr["w_p"]))
        ws.cell(r, 4, float(wr["w_mu"]))
        for c, fmt in enumerate((None, _FMT_DEC, _FMT_DEC, _FMT_DEC), start=1):
            _style_data_cell(ws.cell(r, c), idx, fmt, align="left" if c == 1 else "right")

    w_tot = w_end + 1
    ws.cell(w_tot, 1, "Simplex Sum Check (= 1.0000)")
    ws.cell(w_tot, 2, f"=SUM(B{w_start}:B{w_end})")
    ws.cell(w_tot, 3, f"=SUM(C{w_start}:C{w_end})")
    ws.cell(w_tot, 4, f"=SUM(D{w_start}:D{w_end})")
    for c, fmt in enumerate((None, _FMT_DEC, _FMT_DEC, _FMT_DEC), start=1):
        _style_data_cell(ws.cell(w_tot, c), 0, fmt, align="left" if c == 1 else "right", is_total=True)

    _autofit_columns(ws)


def _build_forensic_tab(wb: openpyxl.Workbook, cfg: ProjectConfig) -> None:
    ws = wb.create_sheet(title="Forensic_vs_063457_064833")
    ws.views.sheetView[0].showGridLines = True
    s4_dir = _resolve_s4_dir(cfg)
    s1_dir = _resolve_s1_dir(cfg)

    te_p = s1_dir / "test_clean.parquet"
    doi_te_p = s1_dir / "doi_forensics_test.parquet"
    if te_p.exists() and doi_te_p.exists():
        te = pd.read_parquet(te_p)
        doi_te = pd.read_parquet(doi_te_p)
    else:
        tr_raw, te_raw, _ = load_raw_datasets(cfg)
        tr = clean_dataframe(tr_raw, is_train=True, id_threshold=cfg.id_threshold)
        te = clean_dataframe(te_raw, is_train=False, id_threshold=cfg.id_threshold)
        _, doi_te = build_doi_forensic_features(tr, te, cfg)

    base_064833_p = _resolve_baseline_064833_path(cfg)
    s2_hedge_p = _resolve_s2_hedge_063457_path(cfg)
    s4_prim_p = cfg.submissions_dir / "submission.csv"
    s4_hedge_p = cfg.submissions_dir / "submission_hedge.csv"

    merged = te[["id", "venue", "year", "is_author_missing", "is_non_paper_header", "clean_title"]].copy()
    merged["sub_venue"] = doi_te["sub_venue"].to_numpy()
    for col, path in (
        ("prio_064833", base_064833_p),
        ("prio_063457", s2_hedge_p),
        ("prio_s4_primary", s4_prim_p),
        ("prio_s4_hedge", s4_hedge_p),
    ):
        if path.exists():
            sub_df = pd.read_csv(path).rename(columns={"priority": col})
            merged = merged.merge(sub_df[["id", col]], on="id", how="left")
        else:
            merged[col] = 0.0
        merged[col] = merged[col].fillna(0.0).astype(float)

    ws["A1"] = "Session 4 Forensic Submission Analysis vs. 063457 (S2 Hedge) & 064833 Baseline (596 Test Papers)"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = "Tables 5A–5B dynamically query Table 5E (596 test papers) using COUNTIF, SUMIF, and AVERAGEIF."
    ws["A2"].font = _NOTE_FONT

    venues = sorted(merged["venue"].unique())
    oof_err_p = s4_dir / "oof_error_analysis.csv"
    if oof_err_p.exists():
        raw_err = pd.read_csv(oof_err_p)
        if "record_type" in raw_err.columns:
            fp_fn = raw_err[raw_err["record_type"].isin(["top_fp", "top_fn"])].copy()
            keep_cols = [
                c
                for c in [
                    "id",
                    "error_type",
                    "venue",
                    "sub_venue",
                    "is_author_missing",
                    "y_true",
                    "pred_priority",
                    "pred_p_worth",
                    "pred_mu_gain",
                    "title",
                ]
                if c in fp_fn.columns
            ]
            oof_err_df = fp_fn[keep_cols].head(20) if len(fp_fn) > 0 else raw_err.head(20)
        else:
            oof_err_df = raw_err.head(20)
    else:
        oof_err_df = pd.DataFrame(
            [
                {
                    "id": 0,
                    "error_type": "pending",
                    "venue": "-",
                    "y_true": 0,
                    "pred_mu_gain": 0.0,
                    "pred_p_worth": 0.0,
                    "title": "Awaiting artifacts/session4/oof_error_analysis.csv",
                }
            ]
        )

    spotlight_ids = [796, 1032, 1182, 1372, 1626, 3077]
    rescued = merged[
        merged["venue"].isin(["lics", "cav"])
        & (merged["is_non_paper_header"] == 0)
        & (merged["prio_s4_primary"] > 0.0)
        & ((merged["prio_063457"] == 0.0) | (merged["prio_064833"] == 0.0))
    ].copy()
    rescued["rescue_gain"] = rescued["prio_s4_primary"] - np.minimum(
        rescued["prio_063457"], rescued["prio_064833"]
    )
    rescued = rescued.sort_values("rescue_gain", ascending=False)
    spot_and_rescued_ids = list(
        dict.fromkeys(spotlight_ids + rescued["id"].astype(int).tolist()[:10])
    )
    spot_df = merged[merged["id"].isin(spot_and_rescued_ids)].copy()
    spot_df["is_spot"] = spot_df["id"].isin(spotlight_ids).astype(int)
    spot_df = spot_df.sort_values(["is_spot", "id"], ascending=[False, True])

    r_5a_sec = 4
    r_5a_hdr = 5
    r_5a_start = 6
    r_5a_tot = r_5a_start + len(venues)

    r_5b_sec = r_5a_tot + 2
    r_5b_hdr = r_5b_sec + 1
    r_5b_start = r_5b_hdr + 1
    r_5b_diff = r_5b_start + 2

    r_5c_sec = r_5b_diff + 2
    r_5c_hdr = r_5c_sec + 1
    r_5c_start = r_5c_hdr + 1
    r_5c_end = r_5c_start + max(1, len(spot_df)) - 1

    r_5d_sec = r_5c_end + 2
    r_5d_hdr = r_5d_sec + 1
    r_5d_start = r_5d_hdr + 1
    r_5d_end = r_5d_start + len(oof_err_df) - 1

    r_5e_sec = r_5d_end + 2
    r_5e_hdr = r_5e_sec + 1
    r_5e_start = r_5e_hdr + 1
    r_5e_end = r_5e_start + len(merged) - 1

    # --- Write 5E first (596 rows) ---
    ws.cell(
        r_5e_sec,
        1,
        "5E. Complete 596-Row Test Comparison (064833 Baseline vs. 063457 S2 Hedge vs. Session 4 Primary & Hedge)",
    ).font = _SECTION_FONT
    _style_header_row(
        ws,
        r_5e_hdr,
        [
            "id",
            "venue",
            "sub_venue",
            "is_author_missing",
            "is_non_paper_header",
            "Prio_064833",
            "Prio_063457",
            "Prio_S4_Primary",
            "Prio_S4_Hedge",
            "Delta_S4_vs_064833",
            "Delta_S4_vs_063457",
            "Kept_064833",
            "Kept_063457",
            "Kept_S4_Primary",
            "clean_title",
        ],
    )
    for idx, rec in enumerate(merged.itertuples(index=False)):
        r = r_5e_start + idx
        ws.cell(r, 1, int(rec.id))
        ws.cell(r, 2, str(rec.venue))
        ws.cell(r, 3, str(rec.sub_venue))
        ws.cell(r, 4, int(rec.is_author_missing))
        ws.cell(r, 5, int(rec.is_non_paper_header))
        ws.cell(r, 6, float(rec.prio_064833))
        ws.cell(r, 7, float(rec.prio_063457))
        ws.cell(r, 8, float(rec.prio_s4_primary))
        ws.cell(r, 9, float(rec.prio_s4_hedge))
        ws.cell(r, 10, f"=H{r}-F{r}")
        ws.cell(r, 11, f"=H{r}-G{r}")
        ws.cell(r, 12, f"=IF(F{r}>0, 1, 0)")
        ws.cell(r, 13, f"=IF(G{r}>0, 1, 0)")
        ws.cell(r, 14, f"=IF(H{r}>0, 1, 0)")
        ws.cell(r, 15, str(rec.clean_title)[:110])
        fmts = [
            _FMT_INT, None, None, _FMT_INT, _FMT_INT,
            _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC,
            _FMT_DELTA, _FMT_DELTA,
            _FMT_INT, _FMT_INT, _FMT_INT, None,
        ]
        for c in range(1, 16):
            _style_data_cell(
                ws.cell(r, c), idx, fmts[c - 1], align="left" if c in (2, 3, 15) else "right"
            )

    rng_v = f"$B${r_5e_start}:$B${r_5e_end}"
    rng_am = f"$D${r_5e_start}:$D${r_5e_end}"
    rng_p0 = f"$F${r_5e_start}:$F${r_5e_end}"
    rng_p1 = f"$G${r_5e_start}:$G${r_5e_end}"
    rng_p2 = f"$H${r_5e_start}:$H${r_5e_end}"
    rng_k0 = f"$L${r_5e_start}:$L${r_5e_end}"
    rng_k1 = f"$M${r_5e_start}:$M${r_5e_end}"
    rng_k2 = f"$N${r_5e_start}:$N${r_5e_end}"

    # --- 5A: Venue comparison ---
    ws.cell(r_5a_sec, 1, "5A. Venue-Level Kept % & Mean Priority Comparison").font = _SECTION_FONT
    _style_header_row(
        ws,
        r_5a_hdr,
        [
            "Venue",
            "Test_N",
            "Kept_064833_Rate",
            "Kept_063457_Rate",
            "Kept_S4_Primary_Rate",
            "Delta_Kept_vs_063457",
            "Mean_Prio_064833",
            "Mean_Prio_063457",
            "Mean_Prio_S4_Primary",
        ],
    )
    for idx, v in enumerate(venues):
        r = r_5a_start + idx
        ws.cell(r, 1, v)
        ws.cell(r, 2, f"=COUNTIF({rng_v}, A{r})")
        ws.cell(r, 3, f"=IFERROR(SUMIF({rng_v}, A{r}, {rng_k0})/B{r}, 0)")
        ws.cell(r, 4, f"=IFERROR(SUMIF({rng_v}, A{r}, {rng_k1})/B{r}, 0)")
        ws.cell(r, 5, f"=IFERROR(SUMIF({rng_v}, A{r}, {rng_k2})/B{r}, 0)")
        ws.cell(r, 6, f"=E{r}-D{r}")
        ws.cell(r, 7, f"=IFERROR(AVERAGEIF({rng_v}, A{r}, {rng_p0}), 0)")
        ws.cell(r, 8, f"=IFERROR(AVERAGEIF({rng_v}, A{r}, {rng_p1}), 0)")
        ws.cell(r, 9, f"=IFERROR(AVERAGEIF({rng_v}, A{r}, {rng_p2}), 0)")
        for c, fmt in enumerate(
            (None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_DEC),
            start=1,
        ):
            _style_data_cell(ws.cell(r, c), idx, fmt, align="left" if c == 1 else "right")

    ws.cell(r_5a_tot, 1, "Total / Overall")
    ws.cell(r_5a_tot, 2, f"=SUM(B{r_5a_start}:B{r_5a_tot - 1})")
    ws.cell(r_5a_tot, 3, f"=IFERROR(SUM({rng_k0})/B{r_5a_tot}, 0)")
    ws.cell(r_5a_tot, 4, f"=IFERROR(SUM({rng_k1})/B{r_5a_tot}, 0)")
    ws.cell(r_5a_tot, 5, f"=IFERROR(SUM({rng_k2})/B{r_5a_tot}, 0)")
    ws.cell(r_5a_tot, 6, f"=E{r_5a_tot}-D{r_5a_tot}")
    ws.cell(r_5a_tot, 7, f"=AVERAGE({rng_p0})")
    ws.cell(r_5a_tot, 8, f"=AVERAGE({rng_p1})")
    ws.cell(r_5a_tot, 9, f"=AVERAGE({rng_p2})")
    for c, fmt in enumerate(
        (None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_DEC),
        start=1,
    ):
        _style_data_cell(
            ws.cell(r_5a_tot, c), 0, fmt, align="left" if c == 1 else "right", is_total=True
        )

    # --- 5B: auth_missing comparison ---
    ws.cell(r_5b_sec, 1, "5B. Missing-Author Slice Comparison (0 vs 1)").font = _SECTION_FONT
    _style_header_row(
        ws,
        r_5b_hdr,
        [
            "is_author_missing",
            "Group",
            "Test_N",
            "Kept_064833_Rate",
            "Kept_063457_Rate",
            "Kept_S4_Primary_Rate",
            "Mean_Prio_064833",
            "Mean_Prio_063457",
            "Mean_Prio_S4_Primary",
        ],
    )
    for idx, (flag, lbl) in enumerate(((0, "Authors Present (=0)"), (1, "Authors Missing (=1)"))):
        r = r_5b_start + idx
        ws.cell(r, 1, flag)
        ws.cell(r, 2, lbl)
        ws.cell(r, 3, f"=COUNTIF({rng_am}, A{r})")
        ws.cell(r, 4, f"=IFERROR(SUMIF({rng_am}, A{r}, {rng_k0})/C{r}, 0)")
        ws.cell(r, 5, f"=IFERROR(SUMIF({rng_am}, A{r}, {rng_k1})/C{r}, 0)")
        ws.cell(r, 6, f"=IFERROR(SUMIF({rng_am}, A{r}, {rng_k2})/C{r}, 0)")
        ws.cell(r, 7, f"=IFERROR(AVERAGEIF({rng_am}, A{r}, {rng_p0}), 0)")
        ws.cell(r, 8, f"=IFERROR(AVERAGEIF({rng_am}, A{r}, {rng_p1}), 0)")
        ws.cell(r, 9, f"=IFERROR(AVERAGEIF({rng_am}, A{r}, {rng_p2}), 0)")
        for c, fmt in enumerate(
            (_FMT_INT, None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_DEC),
            start=1,
        ):
            _style_data_cell(ws.cell(r, c), idx, fmt, align="left" if c == 2 else "right")

    ws.cell(r_5b_diff, 1, "Delta")
    ws.cell(r_5b_diff, 2, "Missing (=1) minus Present (=0)")
    for col_i, fmt in zip(
        range(3, 10), (_FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_DEC)
    ):
        cl = get_column_letter(col_i)
        ws.cell(r_5b_diff, col_i, f"={cl}{r_5b_start + 1}-{cl}{r_5b_start}")
        _style_data_cell(ws.cell(r_5b_diff, col_i), 0, fmt, align="right", is_total=True)
    _style_data_cell(ws.cell(r_5b_diff, 1), 0, None, align="left", is_total=True)
    _style_data_cell(ws.cell(r_5b_diff, 2), 0, None, align="left", is_total=True)

    # --- 5C: Spotlight + Rescued LICS/CAV Short Papers ---
    ws.cell(
        r_5c_sec,
        1,
        "5C. Spotlight Forensic Test IDs (796, 1032, 1182, 1372, 1626, 3077) & Rescued LICS/CAV Papers",
    ).font = _SECTION_FONT
    _style_header_row(
        ws,
        r_5c_hdr,
        [
            "id",
            "venue",
            "sub_venue",
            "is_non_paper_header",
            "Prio_064833",
            "Prio_063457",
            "Prio_S4_Primary",
            "Delta_S4_vs_063457",
            "clean_title",
        ],
    )
    for idx, rec in enumerate(spot_df.itertuples(index=False)):
        r = r_5c_start + idx
        ws.cell(r, 1, int(rec.id))
        ws.cell(r, 2, str(rec.venue))
        ws.cell(r, 3, str(rec.sub_venue))
        ws.cell(r, 4, int(rec.is_non_paper_header))
        ws.cell(r, 5, float(rec.prio_064833))
        ws.cell(r, 6, float(rec.prio_063457))
        ws.cell(r, 7, float(rec.prio_s4_primary))
        ws.cell(r, 8, f"=G{r}-F{r}")
        ws.cell(r, 9, str(rec.clean_title)[:100])
        for c, fmt in enumerate(
            (_FMT_INT, None, None, _FMT_INT, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DELTA, None),
            start=1,
        ):
            _style_data_cell(
                ws.cell(r, c), idx, fmt, align="left" if c in (2, 3, 9) else "right"
            )

    # --- 5D: Top OOF Error Cases ---
    ws.cell(
        r_5d_sec, 1, "5D. Top Out-Of-Fold Error Cases (False Positives & False Negatives on id >= 713)"
    ).font = _SECTION_FONT
    err_cols = list(oof_err_df.columns)[:9]
    _style_header_row(ws, r_5d_hdr, err_cols)
    for idx, row_dict in enumerate(oof_err_df[err_cols].to_dict(orient="records")):
        r = r_5d_start + idx
        for c_idx, col_name in enumerate(err_cols, start=1):
            val = row_dict[col_name]
            if isinstance(val, (int, np.integer)):
                ws.cell(r, c_idx, int(val))
                _style_data_cell(ws.cell(r, c_idx), idx, _FMT_INT, align="right")
            elif isinstance(val, (float, np.floating)):
                ws.cell(r, c_idx, 0.0 if pd.isna(val) else float(val))
                _style_data_cell(ws.cell(r, c_idx), idx, _FMT_DEC, align="right")
            else:
                ws.cell(r, c_idx, str(val)[:100])
                _style_data_cell(ws.cell(r, c_idx), idx, None, align="left")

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
        with tempfile.TemporaryDirectory(prefix="xlsx_recalc_") as tmp_dir:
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


def generate_session4_audit_workbook(
    cfg: ProjectConfig | None = None,
    output_path: Path | None = None,
    recalculate: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Build, save, and LibreOffice-recalculate the Session 4 audit workbook."""
    cfg = cfg or load_config("configs/session4.yaml")
    cfg.ensure_output_dirs()
    out_path = output_path or (
        cfg.reports_tables_dir / "session4_final_experiments_and_error_analysis.xlsx"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()
    default_ws = wb.active
    _build_leaderboard_tab(wb, cfg)
    _build_correlation_tab(wb, cfg)
    _build_calibration_and_priorshift_tab(wb, cfg)
    _build_optimization_log_tab(wb, cfg)
    _build_forensic_tab(wb, cfg)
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
        raise RuntimeError(f"Session 4 XLSX formula audit failed: {audit_info}")
    return out_path, audit_info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Session 4 Audit XLSX.")
    parser.add_argument("--config", type=str, default=None, help="YAML config path.")
    parser.add_argument("--output", type=str, default=None, help="Output .xlsx path.")
    parser.add_argument("--no-recalc", action="store_true", help="Skip LibreOffice recalculation.")
    args = parser.parse_args(argv)

    cfg_path = args.config
    if cfg_path is None:
        cand = _PROJECT_ROOT / "configs" / "session4.yaml"
        if cand.exists():
            cfg_path = str(cand)
    cfg = load_config(cfg_path)
    out_path, info = generate_session4_audit_workbook(
        cfg=cfg,
        output_path=Path(args.output) if args.output else None,
        recalculate=not args.no_recalc,
    )
    print(f"Saved Session 4 audit workbook: {out_path}")
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
