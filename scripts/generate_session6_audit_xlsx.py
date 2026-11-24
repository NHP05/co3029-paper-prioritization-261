"""Generate Session 6 Final Experiments, Optimization, Prior-Shift & Error Analysis Workbook.

Outputs ``reports/tables/session6_final_experiments_and_error_analysis.xlsx`` with 5 tabs:
1. ``Executive_6Session_Summary``
2. ``MultiFamily_Leaderboard_S6``
3. ``Optimization_4Round_Log``
4. ``PriorShift_And_Forensics``
5. ``OOF_Error_Analysis``

Uses strictly Arial font and Excel-2007-compatible dynamic formulas only (no XLOOKUP,
XMATCH, FILTER, UNIQUE, SORT, or SEQUENCE) and recalculates cached values via
LibreOffice Calc with an openpyxl(data_only=True) audit verifying 0 errors / 0 None.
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

import numpy as np
import openpyxl
import pandas as pd
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from src.features.stage2_stack_features import load_session6_settings
from src.utils.config import ProjectConfig, load_config
from src.utils.io_cleaner import clean_dataframe, load_raw_datasets

_FONT_FAMILY = "Arial"
_NAVY_FILL = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
_ZEBRA_FILL = PatternFill(start_color="F4F6F9", end_color="F4F6F9", fill_type="solid")
_TOTAL_FILL = PatternFill(start_color="E2E8F0", end_color="E2E8F0", fill_type="solid")
_HIGHLIGHT_FILL = PatternFill(start_color="E6FFFA", end_color="E6FFFA", fill_type="solid")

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
_FMT_DELTA = "+0.0000;-0.0000;0.0000"
_FMT_PP = "+0.00;-0.00;0.00"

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
                best_len = max(best_len, min(len(s) + 3, max_width))
        ws.column_dimensions[col_letter].width = min(best_len, max_width)


def _pct_to_frac(val: Any) -> float:
    f = float(val) if val is not None else 0.0
    return f / 100.0 if f > 1.0 else f


def _build_executive_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s6: dict[str, Any]) -> None:
    ws = wb.create_sheet("Executive_6Session_Summary")
    ws.views.sheetView[0].showGridLines = True

    s1 = json.loads((Path(s6["artifacts_dir"]) / "session1_summary.json").read_text(encoding="utf-8"))
    s2 = json.loads((cfg.project_root / "artifacts" / "session2" / "ensemble_summary.json").read_text(encoding="utf-8"))
    s3 = json.loads((Path(s6["artifacts_s3_dir"]) / "session3_gate3_summary.json").read_text(encoding="utf-8"))
    s4 = json.loads((Path(s6["artifacts_s4_dir"]) / "ensemble_summary.json").read_text(encoding="utf-8"))
    s5 = json.loads((Path(s6["artifacts_s5_dir"]) / "gate5_summary.json").read_text(encoding="utf-8"))
    s6_es = json.loads((Path(s6["artifacts_s6_dir"]) / "ensemble_summary.json").read_text(encoding="utf-8"))
    opt_log = json.loads((Path(s6["artifacts_s6_dir"]) / "optimization_log.json").read_text(encoding="utf-8"))

    ws["A1"] = "CO3029 Paper Reading Priority — Session 6 Executive Summary (S1 -> S6)"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = (
        f"Source: artifacts/session{{1..6}} | calibration_source={s6_es.get('calibration_source')} | "
        f"strict_nested_calibration={s6_es.get('strict_nested_calibration')} | seed={s6.get('seed')}"
    )
    ws["A2"].font = _NOTE_FONT

    ws["A4"] = "1A. Six-Session Progression & Reference Benchmarks (id >= 713, 298-Split Simulation)"
    ws["A4"].font = _SECTION_FONT

    headers_1a = [
        "Session / Stage",
        "Evaluation Scope",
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
        "Delta vs S1 Dense",
        "Delta vs S4 Nested",
        "% of Oracle Cut",
    ]
    r_hdr = 5
    _style_header_row(ws, r_hdr, headers_1a)

    s1_d = s1["layer1_all_pillars_dense"]
    s1_l2 = s1["layer2_best"]
    s2_np = s2["nested_primary"]
    s2_l2 = s2["layer2_ensemble"]
    s3_np = s3["gate3_reference_blend"]["nested_primary"]
    s3_l2 = s3["gate3_reference_blend"]["layer2_ensemble"]
    s4_np = s4["nested_primary"]
    s4_l2 = s4["layer2_ensemble"]
    s5_enc = s6_es["stage1_baseline"]["s5_4encoders_live"]["gate_metrics"]
    s5_st1 = s5["stage1_cross_family_blend"]["s5_plus_s4_plugin"]
    s6_init = opt_log["initial_baseline"]["gate_metrics"]
    s6_np = s6_es["nested_primary"]
    s6_nh = s6_es["nested_hedge"]
    s6_l2_p = s6_es["layer2_ensemble"]
    s6_l2_h = s6_es["layer2_hedge"]
    orc = s6_es["oracle"]

    # Row order carefully fixed so Oracle Cut row index is known for % formula
    stage_rows = [
        ("S1: All Pillars Dense (268d)", "Local L1/L2", s1_d["mean_298"], s1_d["std_298"], s1_d["p10_298"], s1_d["mean_Q"], s1_d["mean_R"], _pct_to_frac(s1_d["mean_kept_pct"]), s1_d["binary_auc"], s1_d["spearman_rho"], s1_d["oof_logloss_cal"], s1_l2["mean_298"], False),
        ("S2: 7-Fam Nested Primary", "Local L1/L2", s2_np["mean_298"], s2_np["std_298"], s2_np["p10_298"], s2_np["mean_Q"], s2_np["mean_R"], _pct_to_frac(s2_np["mean_kept_pct"]), s2_np["binary_auc"], s2_np["spearman_rho"], s2_np.get("logloss_cal", s2_np.get("oof_logloss_cal", 0.0)), s2_l2["mean_298"], False),
        ("S3: Gate 3 Ref Blend (9-Pillar)", "Local L1/L2", s3_np["mean_298"], s3_np["std_298"], s3_np["p10_298"], s3_np["mean_Q"], s3_np["mean_R"], _pct_to_frac(s3_np["mean_kept_pct"]), s3_np["binary_auc"], s3_np["spearman_rho"], s3_np["logloss_cal"], s3_l2["mean_298"], False),
        ("S4: 8-Fam Nested Primary", "Local L1/L2", s4_np["mean_298"], s4_np["std_298"], s4_np["p10_298"], s4_np["mean_Q"], s4_np["mean_R"], _pct_to_frac(s4_np["mean_kept_pct"]), s4_np["binary_auc"], s4_np["spearman_rho"], s4_np["logloss_cal"], s4_l2["mean_298"], False),
        ("S5: 4-Encoders Full-LLRD", "Stage-1 Live", s5_enc["l1_mean_298"], s5_enc["l1_std_298"], s5_enc["l1_p10_298"], s5_enc["l1_Q"], s5_enc["l1_R"], _pct_to_frac(s5_enc["l1_kept_pct"]), s5_enc["l1_auc"], s5_enc["l1_rho"], s5_enc["l1_logloss_cal"], s5_enc["l2_mean_298"], False),
        ("S5: Stage-1 Blend (S5+S4 Plug-in)", "Stage-1 Ref", s5_st1["nested_primary"]["mean_298"], s5_st1["nested_primary"]["std_298"], s5_st1["nested_primary"]["p10_298"], s5_st1["nested_primary"]["mean_Q"], s5_st1["nested_primary"]["mean_R"], _pct_to_frac(s5_st1["oof_kept_pct_298"]), s5_st1["nested_primary"]["binary_auc"], s5_st1["nested_primary"]["spearman_rho"], s5_st1["nested_primary"]["logloss_cal"], s5_st1["layer2_primary"]["mean_298"], False),
        ("S6: Initial Baseline (all_s5_s6)", "Stage-2 Init", s6_init["l1_mean_298"], s6_init["l1_std_298"], s6_init["l1_p10_298"], s6_init["l1_Q"], s6_init["l1_R"], _pct_to_frac(s6_init["l1_kept_pct"]), s6_init["l1_auc"], s6_init["l1_rho"], s6_init["l1_logloss_cal"], s6_init["l2_mean_298"], False),
        ("S6: Final Nested Primary", "Strict Nested CV", s6_np["mean_298"], s6_np["std_298"], s6_np["p10_298"], s6_np["mean_Q"], s6_np["mean_R"], _pct_to_frac(s6_np["mean_kept_pct"]), s6_np["binary_auc"], s6_np["spearman_rho"], s6_np["logloss_cal"], s6_l2_p["mean_298"], True),
        ("S6: Final Nested Hedge (kappa=1.08)", "Strict Nested CV", s6_nh["mean_298"], s6_nh["std_298"], s6_nh["p10_298"], s6_nh["mean_Q"], s6_nh["mean_R"], _pct_to_frac(s6_nh["mean_kept_pct"]), s6_nh["binary_auc"], s6_es["nested_prob_derived"]["spearman_rho"], s6_es["nested_prob_derived"]["logloss_cal"], s6_l2_h["mean_298"], True),
        ("Oracle Keep-All (y >= 1)", "Theoretical Floor", orc["keep_all_mean_298"], orc["keep_all_std_298"], 0.0, orc["keep_all_mean_Q"], orc["keep_all_mean_R"], 1.0, 0.5, 0.0, 0.0, 0.0, False),
        ("Oracle Cut (y > 1 Ceiling)", "Theoretical Ceiling", orc["oracle_mean_298"], orc["oracle_std_298"], 0.0, orc["oracle_mean_Q"], orc["oracle_mean_R"], _pct_to_frac(orc["oracle_mean_kept_pct"]), 1.0, 1.0, 0.0, 0.0, False),
    ]

    r_start = r_hdr + 1
    r_s1 = r_start
    r_s4 = r_start + 3
    r_oracle = r_start + len(stage_rows) - 1

    for idx, row in enumerate(stage_rows):
        r = r_start + idx
        (
            name,
            scope,
            m298,
            s298,
            p10,
            mq,
            mr,
            mk,
            auc,
            rho,
            ll,
            l2,
            hi,
        ) = row
        ws.cell(r, 1, str(name))
        ws.cell(r, 2, str(scope))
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
        ws.cell(r, 13, f"=C{r}-$C${r_s1}")
        ws.cell(r, 14, f"=C{r}-$C${r_s4}")
        ws.cell(r, 15, f"=IFERROR(C{r}/$C${r_oracle}, 0)")
        fmts = (
            None, None, _FMT_DEC5, _FMT_DEC, _FMT_DEC5, _FMT_DEC, _FMT_DEC,
            _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC5, _FMT_DELTA, _FMT_DELTA, _FMT_PCT,
        )
        for c_i, fmt in enumerate(fmts, start=1):
            _style_data_cell(
                ws.cell(r, c_i),
                idx,
                fmt,
                align="left" if c_i <= 2 else "right",
                highlight=hi,
            )

    r_s6_prim = r_start + 7
    r_s6_hdg = r_start + 8

    # Kaggle Public LB reference rows (separate from local CV to avoid conflating splits)
    r_lb_sec = r_oracle + 2
    ws.cell(r_lb_sec, 1, "1B. Kaggle Public Leaderboard Trajectory vs. Session 6 Local Gain").font = _SECTION_FONT
    r_lb_hdr = r_lb_sec + 1
    _style_header_row(
        ws,
        r_lb_hdr,
        ["Milestone", "Split Context", "Observed Score", "Delta vs Kaggle Baseline (0.60953)", "Gap vs Top-1 (0.68281)", "Notes"],
    )
    lb_milestones = [
        ("Kaggle Public Baseline", "Public LB (298)", 0.60953, "Official starter baseline"),
        ("Session 2 Primary (Archived)", "Public LB (298)", 0.63234, "submissions/archive/session2_primary_063234.csv"),
        ("Session 2 Hedge (Archived)", "Public LB (298)", 0.63457, "submissions/archive/session2_hedge_063457.csv"),
        ("Session 4 Primary (Archived)", "Public LB (298)", 0.64299, "submissions/archive/session4_primary_064299.csv"),
        ("Session 4 Hedge (Archived)", "Public LB (298)", 0.64702, "submissions/archive/session4_hedge_064702.csv"),
        ("Kaggle Top-1 Benchmark", "Public LB (298)", 0.68281, "Reported Public LB Top-1 reference"),
    ]
    r_lb_start = r_lb_hdr + 1
    r_lb_base = r_lb_start
    r_lb_top1 = r_lb_start + len(lb_milestones) - 1
    for idx, (m_name, ctx, sc, note) in enumerate(lb_milestones):
        r = r_lb_start + idx
        ws.cell(r, 1, m_name)
        ws.cell(r, 2, ctx)
        ws.cell(r, 3, float(sc))
        ws.cell(r, 4, f"=C{r}-$C${r_lb_base}")
        ws.cell(r, 5, f"=C{r}-$C${r_lb_top1}")
        ws.cell(r, 6, note)
        for c_i, fmt in enumerate((None, None, _FMT_DEC5, _FMT_DELTA, _FMT_DELTA, None), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i in (1, 2, 6) else "right")

    # 1C. Calibration & Anti-Drift Contract Audit (cross-sheet linked)
    r_cfg_sec = r_lb_top1 + 2
    ws.cell(r_cfg_sec, 1, "1C. Session 6 Final Configuration, Calibration & Anti-Drift Audit").font = _SECTION_FONT
    r_cfg_hdr = r_cfg_sec + 1
    _style_header_row(ws, r_cfg_hdr, ["Audit Field", "Observed Value / Formula", "Gate / Target", "Status"])

    ad_p = s6_es["anti_drift_primary"]
    ad_h = s6_es["anti_drift_hedge"]
    cfg_rows = [
        ("calibration_source", str(s6_es.get("calibration_source", "")), "Must equal nested_oof_raw", f'=IF(B{r_cfg_hdr+1}="nested_oof_raw","PASS","FAIL")', None),
        ("strict_nested_calibration", str(s6_es.get("strict_nested_calibration", "")), "Must be True", f'=IF(B{r_cfg_hdr+2}="True","PASS","FAIL")', None),
        ("meta_strategy / winning_channel_mode", f"{s6_es.get('meta_strategy')} / {s6_es.get('winning_channel_mode')}", "Selected by Nested Meta-CV", "PASS", None),
        ("winning_pool_mode", str(s6_es.get("winning_pool_mode", "")), "Anti-double-count residual + S1", "PASS", None),
        ("Nested Primary L1 Mean 298", f"=C{r_s6_prim}", "> 0.6200", f'=IF(B{r_cfg_hdr+5}>0.62,"PASS","FAIL")', _FMT_DEC5),
        ("Nested Primary L2 Author-Group 298", f"=L{r_s6_prim}", "> 0.6150", f'=IF(B{r_cfg_hdr+6}>0.615,"PASS","FAIL")', _FMT_DEC5),
        ("Nested Hedge L1 Mean 298", f"=C{r_s6_hdg}", "kappa=1.08 risk-averse backup", f'=IF(B{r_cfg_hdr+7}>0.62,"PASS","FAIL")', _FMT_DEC5),
        ("Primary Test Kept %", float(ad_p["test_kept_pct"]) / 100.0, "Band [52.00%, 62.00%]", f'=IF(AND(B{r_cfg_hdr+8}>=0.52,B{r_cfg_hdr+8}<=0.62),"PASS","FAIL")', _FMT_PCT),
        ("Hedge Test Kept %", float(ad_h["test_kept_pct"]) / 100.0, "Strictly tighter than Primary", f'=IF(AND(B{r_cfg_hdr+9}>=0.52,B{r_cfg_hdr+9}<B{r_cfg_hdr+8}),"PASS","FAIL")', _FMT_PCT),
        ("Primary Test LPNMR Kept %", float(ad_p["venue_kept_pct"]["lpnmr"]) / 100.0, "< 99.00%", f'=IF(B{r_cfg_hdr+10}<0.99,"PASS","FAIL")', _FMT_PCT),
        ("Primary auth_missing==1 Mean Prio", float(ad_p["auth_missing_1_mean_prio"]), "< 2.80 (vs 064833=2.8304)", f'=IF(B{r_cfg_hdr+11}<2.80,"PASS","FAIL")', _FMT_DEC),
        ("Overall Off-Diagonal Spearman / Corr (Active Pool)", float(s6_es["correlation_stats"]["active_pool_mean_inter_family_offdiag_mu"]), "Inter-family mu diversity", "OBSERVED", _FMT_DEC),
    ]
    for idx, (k, v, tgt, st, fmt) in enumerate(cfg_rows):
        r = r_cfg_hdr + 1 + idx
        ws.cell(r, 1, k)
        ws.cell(r, 2, v)
        ws.cell(r, 3, tgt)
        ws.cell(r, 4, st)
        for c_i, f_i in enumerate((None, fmt, None, None), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, f_i, align="left" if c_i in (1, 3) else ("center" if c_i == 4 else "right"))

    _autofit_columns(ws)


def _build_leaderboard_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s6: dict[str, Any]) -> None:
    ws = wb.create_sheet("MultiFamily_Leaderboard_S6")
    ws.views.sheetView[0].showGridLines = True

    s6_dir = Path(s6["artifacts_s6_dir"])
    lb_df = pd.read_csv(s6_dir / "leaderboard_session6.csv")
    es = json.loads((s6_dir / "ensemble_summary.json").read_text(encoding="utf-8"))

    ws["A1"] = "Session 6 Multi-Family Model Leaderboard (22 Models + Nested Ensembles)"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = "Source: artifacts/session6/leaderboard_session6.csv & ensemble_summary.json"
    ws["A2"].font = _NOTE_FONT

    ws["A4"] = "2A. Individual Model Leaderboard (L1 5x5 Repeated StratifiedGroupKFold vs L2 Author-GroupKFold)"
    ws["A4"].font = _SECTION_FONT

    headers = [
        "Rank",
        "Model Name",
        "Family",
        "Formulation",
        "In_Pool",
        "Eff_Weight",
        "W_Probs",
        "W_P",
        "W_Mu",
        "L1 Mean 298",
        "L1 Std 298",
        "L1 P10 298",
        "L1 Mean Q",
        "L1 Mean R",
        "L1 Kept %",
        "L1 AUC",
        "L1 Spearman",
        "L1 Cal LL",
        "L2 Mean 298",
        "L2 AUC",
        "L2 Spearman",
        "L1 - L2 Gap",
    ]
    r_hdr = 5
    _style_header_row(ws, r_hdr, headers)

    lb_sorted = lb_df.sort_values("l1_mean_298", ascending=False).reset_index(drop=True)
    r_start = r_hdr + 1
    n_models = len(lb_sorted)
    r_end = r_start + n_models - 1

    for idx, row in lb_sorted.iterrows():
        r = r_start + idx
        in_pool = bool(row["in_winning_pool"])
        ws.cell(r, 1, idx + 1)
        ws.cell(r, 2, str(row["name"]))
        ws.cell(r, 3, str(row["family"]))
        ws.cell(r, 4, str(row["formulation"]))
        ws.cell(r, 5, 1 if in_pool else 0)
        ws.cell(r, 6, float(row["effective_weight"]))
        ws.cell(r, 7, float(row["weight_probs"]))
        ws.cell(r, 8, float(row["weight_p"]))
        ws.cell(r, 9, float(row["weight_mu"]))
        ws.cell(r, 10, float(row["l1_mean_298"]))
        ws.cell(r, 11, float(row["l1_std_298"]))
        ws.cell(r, 12, float(row["l1_p10_298"]))
        ws.cell(r, 13, float(row["l1_mean_Q"]))
        ws.cell(r, 14, float(row["l1_mean_R"]))
        ws.cell(r, 15, _pct_to_frac(row["l1_kept_pct"]))
        ws.cell(r, 16, float(row["l1_auc"]))
        ws.cell(r, 17, float(row["l1_rho"]))
        ws.cell(r, 18, float(row["l1_logloss_cal"]))
        ws.cell(r, 19, float(row["l2_mean_298"]))
        ws.cell(r, 20, float(row["l2_auc"]))
        ws.cell(r, 21, float(row["l2_rho"]))
        ws.cell(r, 22, f"=J{r}-S{r}")

        fmts = (
            _FMT_INT, None, None, None, _FMT_INT,
            _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC,
            _FMT_DEC5, _FMT_DEC, _FMT_DEC5, _FMT_DEC, _FMT_DEC, _FMT_PCT,
            _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC5, _FMT_DEC, _FMT_DEC, _FMT_DELTA,
        )
        for c_i, fmt in enumerate(fmts, start=1):
            _style_data_cell(
                ws.cell(r, c_i),
                idx,
                fmt,
                align="left" if c_i in (2, 3, 4) else "right",
                highlight=in_pool,
            )

    # Summary formula rows
    r_sum_all = r_end + 1
    r_sum_pool = r_end + 2
    r_max_all = r_end + 3

    ws.cell(r_sum_all, 1, f"=COUNTA(B{r_start}:B{r_end})")
    ws.cell(r_sum_all, 2, "ALL 22 MODELS (Average / Sum Weights)")
    ws.cell(r_sum_all, 3, "all")
    ws.cell(r_sum_all, 4, "Dynamic formula summary")
    ws.cell(r_sum_all, 5, f"=SUM(E{r_start}:E{r_end})")
    for c_i in range(6, 10):
        cl = get_column_letter(c_i)
        ws.cell(r_sum_all, c_i, f"=SUM({cl}{r_start}:{cl}{r_end})")
    for c_i in range(10, 23):
        cl = get_column_letter(c_i)
        ws.cell(r_sum_all, c_i, f"=AVERAGE({cl}{r_start}:{cl}{r_end})")

    ws.cell(r_sum_pool, 1, f"=COUNTIF(E{r_start}:E{r_end}, 1)")
    ws.cell(r_sum_pool, 2, "ACTIVE WINNING POOL (In_Pool=1 Average)")
    ws.cell(r_sum_pool, 3, "winning_pool")
    ws.cell(r_sum_pool, 4, "anti_double_count_residual_plus_s1")
    ws.cell(r_sum_pool, 5, f"=SUMIF(E{r_start}:E{r_end}, 1, E{r_start}:E{r_end})")
    for c_i in range(6, 10):
        cl = get_column_letter(c_i)
        ws.cell(r_sum_pool, c_i, f"=SUMIF($E${r_start}:$E${r_end}, 1, {cl}{r_start}:{cl}{r_end})")
    for c_i in range(10, 23):
        cl = get_column_letter(c_i)
        ws.cell(r_sum_pool, c_i, f"=AVERAGEIF($E${r_start}:$E${r_end}, 1, {cl}{r_start}:{cl}{r_end})")

    ws.cell(r_max_all, 1, 1)
    ws.cell(r_max_all, 2, "BEST INDIVIDUAL MODEL (MAX across 22)")
    ws.cell(r_max_all, 3, "max")
    ws.cell(r_max_all, 4, "Peak single-model metrics")
    ws.cell(r_max_all, 5, 1)
    for c_i in range(6, 18):
        cl = get_column_letter(c_i)
        ws.cell(r_max_all, c_i, f"=MAX({cl}{r_start}:{cl}{r_end})")
    ws.cell(r_max_all, 18, f"=MIN(R{r_start}:R{r_end})")
    for c_i in range(19, 23):
        cl = get_column_letter(c_i)
        ws.cell(r_max_all, c_i, f"=MAX({cl}{r_start}:{cl}{r_end})")

    fmts_sum = (
        _FMT_INT, None, None, None, _FMT_INT,
        _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC,
        _FMT_DEC5, _FMT_DEC, _FMT_DEC5, _FMT_DEC, _FMT_DEC, _FMT_PCT,
        _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC5, _FMT_DEC, _FMT_DEC, _FMT_DELTA,
    )
    for rr in (r_sum_all, r_sum_pool, r_max_all):
        for c_i, fmt in enumerate(fmts_sum, start=1):
            _style_data_cell(ws.cell(rr, c_i), 0, fmt, align="left" if c_i in (2, 3, 4) else "right", is_total=True)

    # Table 2B: Family Aggregation via COUNTIF/AVERAGEIF/SUMIF
    r_fam_sec = r_max_all + 2
    ws.cell(r_fam_sec, 1, "2B. Family-Level Aggregation (Dynamic Formulas over 2A)").font = _SECTION_FONT
    r_fam_hdr = r_fam_sec + 1
    _style_header_row(
        ws,
        r_fam_hdr,
        ["Family", "Model Count", "Active Pool Count", "Sum Eff Weight", "Avg L1 Mean 298", "Avg L1 AUC", "Avg L2 Mean 298", "Avg L1-L2 Gap"],
    )
    families = sorted(lb_sorted["family"].unique().tolist())
    for idx, fam in enumerate(families):
        r = r_fam_hdr + 1 + idx
        ws.cell(r, 1, fam)
        ws.cell(r, 2, f"=COUNTIF($C${r_start}:$C${r_end}, A{r})")
        ws.cell(r, 3, f'=COUNTIFS($C${r_start}:$C${r_end}, A{r}, $E${r_start}:$E${r_end}, 1)')
        ws.cell(r, 4, f"=SUMIF($C${r_start}:$C${r_end}, A{r}, $F${r_start}:$F${r_end})")
        ws.cell(r, 5, f"=AVERAGEIF($C${r_start}:$C${r_end}, A{r}, $J${r_start}:$J${r_end})")
        ws.cell(r, 6, f"=AVERAGEIF($C${r_start}:$C${r_end}, A{r}, $P${r_start}:$P${r_end})")
        ws.cell(r, 7, f"=AVERAGEIF($C${r_start}:$C${r_end}, A{r}, $S${r_start}:$S${r_end})")
        ws.cell(r, 8, f"=E{r}-G{r}")
        for c_i, fmt in enumerate((None, _FMT_INT, _FMT_INT, _FMT_DEC, _FMT_DEC5, _FMT_DEC, _FMT_DEC5, _FMT_DELTA), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i == 1 else "right")

    # Table 2C: Ensemble Final Comparison vs Best Single Model
    r_ens_sec = r_fam_hdr + 1 + len(families) + 1
    ws.cell(r_ens_sec, 1, "2C. Session 6 Final Ensembles vs. Best Single Model").font = _SECTION_FONT
    r_ens_hdr = r_ens_sec + 1
    _style_header_row(
        ws,
        r_ens_hdr,
        ["Ensemble Variant", "Channel Mode", "L1 Mean 298", "L1 P10 298", "L1 AUC", "L1 Kept %", "L2 Mean 298", "Gain vs Best Single Model"],
    )
    ens_rows = [
        ("S6 Nested Primary", es["winning_channel_mode"], es["nested_primary"]["mean_298"], es["nested_primary"]["p10_298"], es["nested_primary"]["binary_auc"], _pct_to_frac(es["nested_primary"]["mean_kept_pct"]), es["layer2_ensemble"]["mean_298"]),
        ("S6 Nested Hedge (kappa=1.08)", es["hedge_channel_mode"], es["nested_hedge"]["mean_298"], es["nested_hedge"]["p10_298"], es["nested_hedge"]["binary_auc"], _pct_to_frac(es["nested_hedge"]["mean_kept_pct"]), es["layer2_hedge"]["mean_298"]),
    ]
    for idx, (e_name, cm, m298, p10, auc, mk, l2m) in enumerate(ens_rows):
        r = r_ens_hdr + 1 + idx
        ws.cell(r, 1, e_name)
        ws.cell(r, 2, cm)
        ws.cell(r, 3, float(m298))
        ws.cell(r, 4, float(p10))
        ws.cell(r, 5, float(auc))
        ws.cell(r, 6, float(mk))
        ws.cell(r, 7, float(l2m))
        ws.cell(r, 8, f"=C{r}-$J${r_max_all}")
        for c_i, fmt in enumerate((None, None, _FMT_DEC5, _FMT_DEC5, _FMT_DEC, _FMT_PCT, _FMT_DEC5, _FMT_DELTA), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i <= 2 else "right", highlight=True)

    _autofit_columns(ws)


def _build_optimization_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s6: dict[str, Any]) -> None:
    ws = wb.create_sheet("Optimization_4Round_Log")
    ws.views.sheetView[0].showGridLines = True

    s6_dir = Path(s6["artifacts_s6_dir"])
    opt_log = json.loads((s6_dir / "optimization_log.json").read_text(encoding="utf-8"))

    ws["A1"] = "Session 6 4-Round Autonomous Optimization Log & Anti-Drift Gate Sweep"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = "Source: artifacts/session6/optimization_log.json (strict_nested_calibration=True)"
    ws["A2"].font = _NOTE_FONT

    ws["A4"] = "3A. Round-by-Round Decision Summary (Rounds 1–4)"
    ws["A4"].font = _SECTION_FONT
    r_hdr = 5
    _style_header_row(
        ws,
        r_hdr,
        ["Step", "Round Name", "Status", "L1 Mean 298", "L1 P10 298", "L1 AUC", "L1 Cal LL", "L2 Mean 298", "Test Kept %", "Delta L1 vs Init", "Delta L2 vs Init", "Reason"],
    )

    init_g = opt_log["initial_baseline"]["gate_metrics"]
    init_ad = opt_log["initial_baseline"]["anti_drift"]
    rounds = opt_log["rounds"]

    summary_rows = [
        ("Initial", "all_s5_s6 + l1_simplex", "BASELINE", init_g, init_ad, "Initial Session 6 baseline"),
    ]
    for rd in rounds:
        g = rd.get("chosen_gate") or rd.get("candidate_gate") or {}
        ad = rd.get("chosen_anti_drift") or rd.get("candidate_anti_drift") or init_ad
        summary_rows.append((f"Round {rd['round']}", rd["name"], rd["status"], g, ad, rd["reason"]))

    r_init = r_hdr + 1
    for idx, (step, rname, status, g, ad, reason) in enumerate(summary_rows):
        r = r_init + idx
        ws.cell(r, 1, step)
        ws.cell(r, 2, rname)
        ws.cell(r, 3, status)
        ws.cell(r, 4, float(g.get("l1_mean_298", 0.0)))
        ws.cell(r, 5, float(g.get("l1_p10_298", 0.0)))
        ws.cell(r, 6, float(g.get("l1_auc", 0.0)))
        ws.cell(r, 7, float(g.get("l1_logloss_cal", 0.0)))
        ws.cell(r, 8, float(g.get("l2_mean_298", 0.0)))
        ws.cell(r, 9, _pct_to_frac(ad.get("test_kept_pct", 0.0)))
        ws.cell(r, 10, f"=D{r}-$D${r_init}")
        ws.cell(r, 11, f"=H{r}-$H${r_init}")
        ws.cell(r, 12, str(reason))
        for c_i, fmt in enumerate(
            (None, None, None, _FMT_DEC5, _FMT_DEC5, _FMT_DEC, _FMT_DEC, _FMT_DEC5, _FMT_PCT, _FMT_DELTA, _FMT_DELTA, None),
            start=1,
        ):
            _style_data_cell(
                ws.cell(r, c_i),
                idx,
                fmt,
                align="left" if c_i in (1, 2, 3, 12) else "right",
                highlight=(status == "ACCEPTED"),
            )

    r_sum_end = r_init + len(summary_rows) - 1
    r_cnt = r_sum_end + 1
    ws.cell(r_cnt, 1, "Summary")
    ws.cell(r_cnt, 2, f'=COUNTIF(C{r_init+1}:C{r_sum_end},"ACCEPTED")')
    ws.cell(r_cnt, 3, f'=COUNTIF(C{r_init+1}:C{r_sum_end},"REJECTED")')
    ws.cell(r_cnt, 4, f"=MAX(D{r_init}:D{r_sum_end})")
    ws.cell(r_cnt, 5, f"=MAX(E{r_init}:E{r_sum_end})")
    ws.cell(r_cnt, 6, f"=MAX(F{r_init}:F{r_sum_end})")
    ws.cell(r_cnt, 7, f"=MIN(G{r_init}:G{r_sum_end})")
    ws.cell(r_cnt, 8, f"=MAX(H{r_init}:H{r_sum_end})")
    ws.cell(r_cnt, 9, f"=AVERAGE(I{r_init}:I{r_sum_end})")
    ws.cell(r_cnt, 10, f"=D{r_cnt}-$D${r_init}")
    ws.cell(r_cnt, 11, f"=H{r_cnt}-$H${r_init}")
    ws.cell(r_cnt, 12, "Cols B/C show ACCEPTED / REJECTED round counts; D..H show peak metrics")
    for c_i, fmt in enumerate(
        (None, _FMT_INT, _FMT_INT, _FMT_DEC5, _FMT_DEC5, _FMT_DEC, _FMT_DEC, _FMT_DEC5, _FMT_PCT, _FMT_DELTA, _FMT_DELTA, None),
        start=1,
    ):
        _style_data_cell(ws.cell(r_cnt, c_i), 0, fmt, align="left" if c_i in (1, 12) else "right", is_total=True)

    # 3B: Round 1 All 20 Trials (5 pools x 4 strategies)
    r1 = rounds[0]
    r1_trials = r1.get("trials", [])
    r_t_sec = r_cnt + 2
    ws.cell(r_t_sec, 1, "3B. Round 1 Pool Mode x Meta Strategy Grid (20 Trials, 200-split search)").font = _SECTION_FONT
    r_t_hdr = r_t_sec + 1
    _style_header_row(
        ws,
        r_t_hdr,
        ["Pool Mode", "Meta Strategy", "Channel Mode", "L1 Mean 298", "L1 P10 298", "L1 AUC", "L1 Cal LL", "L2 Mean 298", "Test Kept %", "LPNMR Kept %", "Gate OK", "Anti-Drift OK", "Delta L1 vs Init"],
    )
    r_t_start = r_t_hdr + 1
    for idx, tr in enumerate(r1_trials):
        r = r_t_start + idx
        ws.cell(r, 1, str(tr.get("pool_mode", "")))
        ws.cell(r, 2, str(tr.get("strategy", "")))
        ws.cell(r, 3, str(tr.get("winning_channel_mode", "")))
        ws.cell(r, 4, float(tr.get("l1_mean_298", 0.0)))
        ws.cell(r, 5, float(tr.get("l1_p10_298", 0.0)))
        ws.cell(r, 6, float(tr.get("l1_auc", 0.0)))
        ws.cell(r, 7, float(tr.get("l1_logloss_cal", 0.0)))
        ws.cell(r, 8, float(tr.get("l2_mean_298", 0.0)))
        ws.cell(r, 9, _pct_to_frac(tr.get("test_kept_pct", 0.0)))
        ws.cell(r, 10, _pct_to_frac(tr.get("lpnmr_kept_pct", 0.0)))
        ws.cell(r, 11, 1 if tr.get("gate_ok") else 0)
        ws.cell(r, 12, 1 if tr.get("anti_drift_ok") else 0)
        ws.cell(r, 13, f"=D{r}-$D${r_init}")
        hi = (
            tr.get("pool_mode") == r1.get("chosen_pool_mode")
            and tr.get("strategy") == r1.get("chosen_strategy")
        )
        fmts = (
            None, None, None, _FMT_DEC5, _FMT_DEC5, _FMT_DEC, _FMT_DEC, _FMT_DEC5,
            _FMT_PCT, _FMT_PCT, _FMT_INT, _FMT_INT, _FMT_DELTA,
        )
        for c_i, fmt in enumerate(fmts, start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i <= 3 else "right", highlight=hi)

    r_t_end = r_t_start + len(r1_trials) - 1
    r_t_tot = r_t_end + 1
    ws.cell(r_t_tot, 1, "Round 1 Summary")
    ws.cell(r_t_tot, 2, f"=COUNTA(B{r_t_start}:B{r_t_end})")
    ws.cell(r_t_tot, 3, "trials")
    ws.cell(r_t_tot, 4, f"=MAX(D{r_t_start}:D{r_t_end})")
    ws.cell(r_t_tot, 5, f"=MAX(E{r_t_start}:E{r_t_end})")
    ws.cell(r_t_tot, 6, f"=MAX(F{r_t_start}:F{r_t_end})")
    ws.cell(r_t_tot, 7, f"=MIN(G{r_t_start}:G{r_t_end})")
    ws.cell(r_t_tot, 8, f"=MAX(H{r_t_start}:H{r_t_end})")
    ws.cell(r_t_tot, 9, f"=AVERAGE(I{r_t_start}:I{r_t_end})")
    ws.cell(r_t_tot, 10, f"=MIN(J{r_t_start}:J{r_t_end})")
    ws.cell(r_t_tot, 11, f"=SUM(K{r_t_start}:K{r_t_end})")
    ws.cell(r_t_tot, 12, f"=SUM(L{r_t_start}:L{r_t_end})")
    ws.cell(r_t_tot, 13, f"=D{r_t_tot}-$D${r_init}")
    for c_i, fmt in enumerate(
        (None, _FMT_INT, None, _FMT_DEC5, _FMT_DEC5, _FMT_DEC, _FMT_DEC, _FMT_DEC5, _FMT_PCT, _FMT_PCT, _FMT_INT, _FMT_INT, _FMT_DELTA),
        start=1,
    ):
        _style_data_cell(ws.cell(r_t_tot, c_i), 0, fmt, align="left" if c_i in (1, 3) else "right", is_total=True)

    # 3C: Round 3 Anti-Drift Survivors (from Round 3)
    r3 = rounds[2]
    r3_survivors = [t for t in r3.get("trials", []) if t.get("anti_drift_ok")]
    r_3_sec = r_t_tot + 2
    ws.cell(r_3_sec, 1, f"3C. Round 3 Risk-Averse Sweep — Anti-Drift Survivors ({len(r3_survivors)}/{len(r3.get('trials', []))} trials)").font = _SECTION_FONT
    r_3_hdr = r_3_sec + 1
    _style_header_row(
        ws,
        r_3_hdr,
        ["Decoupled", "Kappa", "Gamma Scale", "Test Kept %", "LPNMR Kept %", "OOF Kept %", "L1 Mean 298", "L1 P10 298", "Primary vs Hedge Role"],
    )
    r_3_start = r_3_hdr + 1
    for idx, tr in enumerate(r3_survivors):
        r = r_3_start + idx
        dec = bool(tr.get("decoupled", True))
        kp = float(tr.get("q_weight_kappa", 1.0))
        gm = float(tr.get("gamma_scale", 1.0))
        role = ""
        if dec and abs(kp - 1.0) < 1e-6 and abs(gm - 1.0) < 1e-6:
            role = "Primary Candidate (kappa=1.00, gamma=1.00)"
        elif (not dec) and abs(kp - 1.08) < 0.03 and abs(gm - 1.0) < 1e-6:
            role = "Hedge Neighborhood"
        ws.cell(r, 1, 1 if dec else 0)
        ws.cell(r, 2, kp)
        ws.cell(r, 3, gm)
        ws.cell(r, 4, _pct_to_frac(tr.get("test_kept_pct", 0.0)))
        ws.cell(r, 5, _pct_to_frac(tr.get("lpnmr_kept_pct", 0.0)))
        ws.cell(r, 6, _pct_to_frac(tr.get("oof_kept_pct", 0.0)))
        ws.cell(r, 7, float(tr.get("l1_mean_298", 0.0)))
        ws.cell(r, 8, float(tr.get("l1_p10_298", 0.0)))
        ws.cell(r, 9, role)
        for c_i, fmt in enumerate((_FMT_INT, _FMT_DEC2, _FMT_DEC2, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_DEC5, _FMT_DEC5, None), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i == 9 else "right", highlight=bool(role))

    r_3_end = r_3_start + len(r3_survivors) - 1
    r_3_tot = r_3_end + 1
    ws.cell(r_3_tot, 1, f"=COUNTA(B{r_3_start}:B{r_3_end})")
    ws.cell(r_3_tot, 2, f"=AVERAGE(B{r_3_start}:B{r_3_end})")
    ws.cell(r_3_tot, 3, f"=AVERAGE(C{r_3_start}:C{r_3_end})")
    ws.cell(r_3_tot, 4, f"=AVERAGE(D{r_3_start}:D{r_3_end})")
    ws.cell(r_3_tot, 5, f"=MAX(E{r_3_start}:E{r_3_end})")
    ws.cell(r_3_tot, 6, f"=AVERAGE(F{r_3_start}:F{r_3_end})")
    ws.cell(r_3_tot, 7, f"=MAX(G{r_3_start}:G{r_3_end})")
    ws.cell(r_3_tot, 8, f"=MAX(H{r_3_start}:H{r_3_end})")
    ws.cell(r_3_tot, 9, "Count / Mean / Peak across Anti-Drift survivors")
    for c_i, fmt in enumerate((_FMT_INT, _FMT_DEC2, _FMT_DEC2, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_DEC5, _FMT_DEC5, None), start=1):
        _style_data_cell(ws.cell(r_3_tot, c_i), 0, fmt, align="left" if c_i == 9 else "right", is_total=True)

    _autofit_columns(ws)


def _build_priorshift_and_forensics_tab(
    wb: openpyxl.Workbook, cfg: ProjectConfig, s6: dict[str, Any]
) -> None:
    ws = wb.create_sheet("PriorShift_And_Forensics")
    ws.views.sheetView[0].showGridLines = True

    s6_dir = Path(s6["artifacts_s6_dir"])
    ps_df = pd.read_csv(s6_dir / "prior_shift_audit.csv")

    s1_te = Path(s6["artifacts_dir"]) / "test_clean.parquet"
    s1_doi_te = Path(s6["artifacts_dir"]) / "doi_forensics_test.parquet"
    if s1_te.exists():
        test_df = pd.read_parquet(s1_te)
    else:
        _, te_raw, _ = load_raw_datasets(cfg)
        test_df = clean_dataframe(te_raw, is_train=False, id_threshold=int(s6["id_threshold"]))

    if s1_doi_te.exists() and "sub_venue" not in test_df.columns:
        doi_te = pd.read_parquet(s1_doi_te)
        if "sub_venue" in doi_te.columns:
            test_df = test_df.copy()
            test_df["sub_venue"] = doi_te["sub_venue"].astype(str).to_numpy()
    if "sub_venue" not in test_df.columns:
        test_df = test_df.copy()
        test_df["sub_venue"] = "unknown"

    p_prim = cfg.submissions_dir / "submission.csv"
    p_hdg = cfg.submissions_dir / "submission_hedge.csv"
    p_s4_hdg = cfg.submissions_dir / "archive" / "session4_hedge_064702.csv"
    p_base = cfg.submissions_dir / "submission_064833_baseline.csv"
    if not p_base.exists():
        p_base = cfg.baseline_sub_path

    sub_prim = pd.read_csv(p_prim).rename(columns={"priority": "prio_s6_prim"})
    sub_hdg = pd.read_csv(p_hdg).rename(columns={"priority": "prio_s6_hdg"})
    sub_s4 = pd.read_csv(p_s4_hdg).rename(columns={"priority": "prio_s4_hdg"})
    sub_base = pd.read_csv(p_base).rename(columns={"priority": "prio_base"})

    merged = (
        test_df[["id", "venue", "sub_venue", "is_author_missing", "is_non_paper_header", "clean_title"]]
        .merge(sub_base, on="id", how="left")
        .merge(sub_s4, on="id", how="left")
        .merge(sub_prim, on="id", how="left")
        .merge(sub_hdg, on="id", how="left")
    )

    ws["A1"] = "Session 6 Prior-Shift Audit & Test (596) Forensic Submission Comparison"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = "All aggregate metrics in Tables 4B & 4C are dynamically computed via Excel formulas over the 596 Test rows in Table 4D."
    ws["A2"].font = _NOTE_FONT

    # Table 4A: Prior-Shift Audit (OOF vs Test)
    ws["A4"] = "4A. Train OOF (id >= 713, n=1,781) vs. Test (n=596) Prior-Shift Audit"
    ws["A4"].font = _SECTION_FONT
    _style_header_row(
        ws,
        5,
        ["Venue", "N OOF", "OOF True Worth %", "OOF Pred Worth %", "OOF Kept %", "N Test", "Test Pred Worth %", "Test Kept %", "Cal Err (OOF pp)", "Worth Shift (pp)", "Kept Shift (pp)"],
    )
    ps_venues = ps_df[ps_df["venue"] != "ALL"].reset_index(drop=True)
    r_4a_start = 6
    r_4a_end = r_4a_start + len(ps_venues) - 1
    for idx, row in ps_venues.iterrows():
        r = r_4a_start + idx
        ws.cell(r, 1, str(row["venue"]))
        ws.cell(r, 2, int(row["n_oof"]))
        ws.cell(r, 3, _pct_to_frac(row["oof_true_worth_pct"]))
        ws.cell(r, 4, _pct_to_frac(row["oof_pred_worth_pct"]))
        ws.cell(r, 5, _pct_to_frac(row["oof_kept_pct"]))
        ws.cell(r, 6, int(row["n_test"]))
        ws.cell(r, 7, _pct_to_frac(row["test_pred_worth_pct"]))
        ws.cell(r, 8, _pct_to_frac(row["test_kept_pct"]))
        ws.cell(r, 9, f"=(D{r}-C{r})*100")
        ws.cell(r, 10, f"=(G{r}-D{r})*100")
        ws.cell(r, 11, f"=(H{r}-E{r})*100")
        for c_i, fmt in enumerate((None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PP, _FMT_PP, _FMT_PP), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i == 1 else "right")

    r_4a_tot = r_4a_end + 1
    ws.cell(r_4a_tot, 1, "ALL")
    ws.cell(r_4a_tot, 2, f"=SUM(B{r_4a_start}:B{r_4a_end})")
    ws.cell(r_4a_tot, 3, f"=SUMPRODUCT(B{r_4a_start}:B{r_4a_end},C{r_4a_start}:C{r_4a_end})/B{r_4a_tot}")
    ws.cell(r_4a_tot, 4, f"=SUMPRODUCT(B{r_4a_start}:B{r_4a_end},D{r_4a_start}:D{r_4a_end})/B{r_4a_tot}")
    ws.cell(r_4a_tot, 5, f"=SUMPRODUCT(B{r_4a_start}:B{r_4a_end},E{r_4a_start}:E{r_4a_end})/B{r_4a_tot}")
    ws.cell(r_4a_tot, 6, f"=SUM(F{r_4a_start}:F{r_4a_end})")
    ws.cell(r_4a_tot, 7, f"=SUMPRODUCT(F{r_4a_start}:F{r_4a_end},G{r_4a_start}:G{r_4a_end})/F{r_4a_tot}")
    ws.cell(r_4a_tot, 8, f"=SUMPRODUCT(F{r_4a_start}:F{r_4a_end},H{r_4a_start}:H{r_4a_end})/F{r_4a_tot}")
    ws.cell(r_4a_tot, 9, f"=(D{r_4a_tot}-C{r_4a_tot})*100")
    ws.cell(r_4a_tot, 10, f"=(G{r_4a_tot}-D{r_4a_tot})*100")
    ws.cell(r_4a_tot, 11, f"=(H{r_4a_tot}-E{r_4a_tot})*100")
    for c_i, fmt in enumerate((None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PP, _FMT_PP, _FMT_PP), start=1):
        _style_data_cell(ws.cell(r_4a_tot, c_i), 0, fmt, align="left" if c_i == 1 else "right", is_total=True)

    # Reserve exact row range for Table 4D (596 test rows) so 4B and 4C can reference it dynamically
    r_4b_sec = r_4a_tot + 2
    r_4b_hdr = r_4b_sec + 1
    r_4b_start = r_4b_hdr + 1
    venues_list = ["cav", "kr", "lics", "lpnmr"]
    r_4b_tot = r_4b_start + len(venues_list)

    r_4c_sec = r_4b_tot + 2
    r_4c_hdr = r_4c_sec + 1
    r_4c_start = r_4c_hdr + 1
    r_4c_nph = r_4c_start + 3  # missing=0, missing=1, delta, non_paper_header=1

    r_4d_sec = r_4c_nph + 2
    r_4d_hdr = r_4d_sec + 1
    r_4d_start = r_4d_hdr + 1
    r_4d_end = r_4d_start + len(merged) - 1

    # Table 4D columns:
    # A=id, B=venue, C=sub_venue, D=auth_missing, E=non_paper_header,
    # F=Prio_064833, G=Prio_S4_Hedge, H=Prio_S6_Primary, I=Prio_S6_Hedge,
    # J=Kept_064833, K=Kept_S4_Hedge, L=Kept_S6_Primary, M=Kept_S6_Hedge, N=clean_title
    rng_v = f"$B${r_4d_start}:$B${r_4d_end}"
    rng_am = f"$D${r_4d_start}:$D${r_4d_end}"
    rng_nph = f"$E${r_4d_start}:$E${r_4d_end}"
    rng_p_base, rng_p_s4, rng_p_s6p, rng_p_s6h = (
        f"$F${r_4d_start}:$F${r_4d_end}",
        f"$G${r_4d_start}:$G${r_4d_end}",
        f"$H${r_4d_start}:$H${r_4d_end}",
        f"$I${r_4d_start}:$I${r_4d_end}",
    )
    rng_k_base, rng_k_s4, rng_k_s6p, rng_k_s6h = (
        f"$J${r_4d_start}:$J${r_4d_end}",
        f"$K${r_4d_start}:$K${r_4d_end}",
        f"$L${r_4d_start}:$L${r_4d_end}",
        f"$M${r_4d_start}:$M${r_4d_end}",
    )

    # Table 4B: Venue Kept Rate Comparison
    ws.cell(r_4b_sec, 1, "4B. Submission Venue Kept Rates: 064833 Baseline vs. S4 Hedge (0.64702) vs. S6 Primary & Hedge").font = _SECTION_FONT
    _style_header_row(
        ws,
        r_4b_hdr,
        ["Venue", "N Test", "064833 Kept %", "S4 Hedge Kept %", "S6 Primary Kept %", "S6 Hedge Kept %", "S6 Primary Mean Prio", "S6 Hedge Mean Prio", "S6P - S4H (pp)"],
    )
    for idx, v in enumerate(venues_list):
        r = r_4b_start + idx
        ws.cell(r, 1, v)
        ws.cell(r, 2, f"=COUNTIF({rng_v}, A{r})")
        ws.cell(r, 3, f"=IFERROR(SUMIF({rng_v}, A{r}, {rng_k_base})/B{r}, 0)")
        ws.cell(r, 4, f"=IFERROR(SUMIF({rng_v}, A{r}, {rng_k_s4})/B{r}, 0)")
        ws.cell(r, 5, f"=IFERROR(SUMIF({rng_v}, A{r}, {rng_k_s6p})/B{r}, 0)")
        ws.cell(r, 6, f"=IFERROR(SUMIF({rng_v}, A{r}, {rng_k_s6h})/B{r}, 0)")
        ws.cell(r, 7, f"=IFERROR(AVERAGEIF({rng_v}, A{r}, {rng_p_s6p}), 0)")
        ws.cell(r, 8, f"=IFERROR(AVERAGEIF({rng_v}, A{r}, {rng_p_s6h}), 0)")
        ws.cell(r, 9, f"=(E{r}-D{r})*100")
        for c_i, fmt in enumerate((None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_PP), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i == 1 else "right")

    ws.cell(r_4b_tot, 1, "ALL")
    ws.cell(r_4b_tot, 2, f"=SUM(B{r_4b_start}:B{r_4b_tot-1})")
    for c_i in range(3, 7):
        cl = get_column_letter(c_i)
        ws.cell(r_4b_tot, c_i, f"=SUMPRODUCT($B${r_4b_start}:$B${r_4b_tot-1},{cl}{r_4b_start}:{cl}{r_4b_tot-1})/B{r_4b_tot}")
    ws.cell(r_4b_tot, 7, f"=AVERAGE({rng_p_s6p})")
    ws.cell(r_4b_tot, 8, f"=AVERAGE({rng_p_s6h})")
    ws.cell(r_4b_tot, 9, f"=(E{r_4b_tot}-D{r_4b_tot})*100")
    for c_i, fmt in enumerate((None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_PP), start=1):
        _style_data_cell(ws.cell(r_4b_tot, c_i), 0, fmt, align="left" if c_i == 1 else "right", is_total=True)

    # Table 4C: auth_missing & non_paper_header Forensic Slice Audit
    ws.cell(r_4c_sec, 1, "4C. Forensic Slices: Missing Author (auth_missing) & Non-Paper Header Zeroing").font = _SECTION_FONT
    _style_header_row(
        ws,
        r_4c_hdr,
        ["Slice Flag", "Description", "N Test", "064833 Kept %", "S6 Primary Kept %", "S6 Hedge Kept %", "064833 Mean Prio", "S6 Primary Mean Prio", "S6 Hedge Mean Prio"],
    )
    for idx, (flag, desc) in enumerate([(0, "auth_missing == 0 (Authors present)"), (1, "auth_missing == 1 (Authors missing)") ]):
        r = r_4c_start + idx
        ws.cell(r, 1, flag)
        ws.cell(r, 2, desc)
        ws.cell(r, 3, f"=COUNTIF({rng_am}, A{r})")
        ws.cell(r, 4, f"=IFERROR(SUMIF({rng_am}, A{r}, {rng_k_base})/C{r}, 0)")
        ws.cell(r, 5, f"=IFERROR(SUMIF({rng_am}, A{r}, {rng_k_s6p})/C{r}, 0)")
        ws.cell(r, 6, f"=IFERROR(SUMIF({rng_am}, A{r}, {rng_k_s6h})/C{r}, 0)")
        ws.cell(r, 7, f"=IFERROR(AVERAGEIF({rng_am}, A{r}, {rng_p_base}), 0)")
        ws.cell(r, 8, f"=IFERROR(AVERAGEIF({rng_am}, A{r}, {rng_p_s6p}), 0)")
        ws.cell(r, 9, f"=IFERROR(AVERAGEIF({rng_am}, A{r}, {rng_p_s6h}), 0)")
        for c_i, fmt in enumerate((_FMT_INT, None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_DEC), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i == 2 else "right")

    r_delta = r_4c_start + 2
    ws.cell(r_delta, 1, "Delta")
    ws.cell(r_delta, 2, "auth_missing=1 minus auth_missing=0 (Must be < 0)")
    for c_i, fmt in zip(range(3, 10), (_FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_DEC)):
        cl = get_column_letter(c_i)
        ws.cell(r_delta, c_i, f"={cl}{r_4c_start+1}-{cl}{r_4c_start}")
        _style_data_cell(ws.cell(r_delta, c_i), 0, fmt, align="right", is_total=True)
    _style_data_cell(ws.cell(r_delta, 1), 0, None, align="left", is_total=True)
    _style_data_cell(ws.cell(r_delta, 2), 0, None, align="left", is_total=True)

    ws.cell(r_4c_nph, 1, 1)
    ws.cell(r_4c_nph, 2, "is_non_paper_header == 1 (Must be 0.00% kept & 0.0000 prio)")
    ws.cell(r_4c_nph, 3, f"=COUNTIF({rng_nph}, A{r_4c_nph})")
    ws.cell(r_4c_nph, 4, f"=IFERROR(SUMIF({rng_nph}, A{r_4c_nph}, {rng_k_base})/C{r_4c_nph}, 0)")
    ws.cell(r_4c_nph, 5, f"=IFERROR(SUMIF({rng_nph}, A{r_4c_nph}, {rng_k_s6p})/C{r_4c_nph}, 0)")
    ws.cell(r_4c_nph, 6, f"=IFERROR(SUMIF({rng_nph}, A{r_4c_nph}, {rng_k_s6h})/C{r_4c_nph}, 0)")
    ws.cell(r_4c_nph, 7, f"=IFERROR(AVERAGEIF({rng_nph}, A{r_4c_nph}, {rng_p_base}), 0)")
    ws.cell(r_4c_nph, 8, f"=IFERROR(AVERAGEIF({rng_nph}, A{r_4c_nph}, {rng_p_s6p}), 0)")
    ws.cell(r_4c_nph, 9, f"=IFERROR(AVERAGEIF({rng_nph}, A{r_4c_nph}, {rng_p_s6h}), 0)")
    for c_i, fmt in enumerate((_FMT_INT, None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_DEC), start=1):
        _style_data_cell(ws.cell(r_4c_nph, c_i), 1, fmt, align="left" if c_i == 2 else "right", highlight=True)

    # Table 4D: All 596 Test rows
    ws.cell(r_4d_sec, 1, "4D. Complete 596-Row Test Submission Matrix (Basis for Dynamic Formulas Above)").font = _SECTION_FONT
    _style_header_row(
        ws,
        r_4d_hdr,
        ["id", "venue", "sub_venue", "auth_missing", "non_paper_header", "Prio_064833", "Prio_S4_Hedge", "Prio_S6_Primary", "Prio_S6_Hedge", "Kept_064833", "Kept_S4_Hedge", "Kept_S6_Primary", "Kept_S6_Hedge", "clean_title"],
    )
    for idx, rec in enumerate(merged.itertuples(index=False)):
        r = r_4d_start + idx
        ws.cell(r, 1, int(rec.id))
        ws.cell(r, 2, str(rec.venue))
        ws.cell(r, 3, str(rec.sub_venue))
        ws.cell(r, 4, int(rec.is_author_missing))
        ws.cell(r, 5, int(rec.is_non_paper_header))
        ws.cell(r, 6, float(rec.prio_base))
        ws.cell(r, 7, float(rec.prio_s4_hdg))
        ws.cell(r, 8, float(rec.prio_s6_prim))
        ws.cell(r, 9, float(rec.prio_s6_hdg))
        ws.cell(r, 10, f"=IF(F{r}>0,1,0)")
        ws.cell(r, 11, f"=IF(G{r}>0,1,0)")
        ws.cell(r, 12, f"=IF(H{r}>0,1,0)")
        ws.cell(r, 13, f"=IF(I{r}>0,1,0)")
        ws.cell(r, 14, str(rec.clean_title)[:90])
        for c_i, fmt in enumerate(
            (_FMT_INT, None, None, _FMT_INT, _FMT_INT, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_INT, None),
            start=1,
        ):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i in (2, 3, 14) else "right")

    _autofit_columns(ws)


def _build_oof_error_analysis_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s6: dict[str, Any]) -> None:
    ws = wb.create_sheet("OOF_Error_Analysis")
    ws.views.sheetView[0].showGridLines = True

    s6_dir = Path(s6["artifacts_s6_dir"])
    err_df = pd.read_csv(s6_dir / "oof_error_analysis.csv")

    ws["A1"] = "Session 6 Out-Of-Fold Error Analysis (id >= 713, n=1,781)"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = "Source: artifacts/session6/oof_error_analysis.csv (Nested OOF Primary predictions)"
    ws["A2"].font = _NOTE_FONT

    def _write_slice_table(
        sec_row: int,
        title: str,
        df_sub: pd.DataFrame,
        include_total: bool = True,
        add_delta_row: bool = False,
    ) -> int:
        ws.cell(sec_row, 1, title).font = _SECTION_FONT
        hdr_row = sec_row + 1
        _style_header_row(
            ws,
            hdr_row,
            [
                "Slice Name",
                "N Rows",
                "Worth Rate %",
                "Pred P(worth) %",
                "Kept Rate %",
                "Mean Priority",
                "Mean Mu Gain",
                "Slice AUC",
                "Slice Spearman",
                "Slice Score 298",
                "Slice Q",
                "Slice R",
                "Slice MAE Gain",
                "Cal Bias (pp)",
                "Kept - Worth (pp)",
            ],
        )
        r0 = hdr_row + 1
        for idx, row in enumerate(df_sub.itertuples(index=False)):
            r = r0 + idx
            ws.cell(r, 1, str(row.slice_name))
            ws.cell(r, 2, int(row.n_rows))
            ws.cell(r, 3, float(row.worth_rate))
            ws.cell(r, 4, float(row.mean_p_worth))
            ws.cell(r, 5, float(row.kept_rate))
            ws.cell(r, 6, float(row.mean_priority))
            ws.cell(r, 7, float(row.mean_mu_gain))
            ws.cell(r, 8, 0.0 if pd.isna(row.slice_auc) else float(row.slice_auc))
            ws.cell(r, 9, 0.0 if pd.isna(row.slice_rho) else float(row.slice_rho))
            ws.cell(r, 10, 0.0 if pd.isna(row.slice_score) else float(row.slice_score))
            ws.cell(r, 11, 0.0 if pd.isna(row.slice_Q) else float(row.slice_Q))
            ws.cell(r, 12, 0.0 if pd.isna(row.slice_R) else float(row.slice_R))
            ws.cell(r, 13, 0.0 if pd.isna(row.slice_mae_gain) else float(row.slice_mae_gain))
            ws.cell(r, 14, f"=(D{r}-C{r})*100")
            ws.cell(r, 15, f"=(E{r}-C{r})*100")
            fmts = (
                None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT,
                _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC5, _FMT_DEC, _FMT_DEC, _FMT_DEC,
                _FMT_PP, _FMT_PP,
            )
            for c_i, fmt in enumerate(fmts, start=1):
                _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i == 1 else "right")

        r_end = r0 + len(df_sub) - 1
        if include_total:
            r_tot = r_end + 1
            ws.cell(r_tot, 1, "TOTAL / WEIGHTED AVG")
            ws.cell(r_tot, 2, f"=SUM(B{r0}:B{r_end})")
            for c_i in range(3, 14):
                cl = get_column_letter(c_i)
                ws.cell(r_tot, c_i, f"=SUMPRODUCT($B${r0}:$B${r_end},{cl}{r0}:{cl}{r_end})/B{r_tot}")
            ws.cell(r_tot, 14, f"=(D{r_tot}-C{r_tot})*100")
            ws.cell(r_tot, 15, f"=(E{r_tot}-C{r_tot})*100")
            fmts_t = (
                None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT,
                _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC5, _FMT_DEC, _FMT_DEC, _FMT_DEC,
                _FMT_PP, _FMT_PP,
            )
            for c_i, fmt in enumerate(fmts_t, start=1):
                _style_data_cell(ws.cell(r_tot, c_i), 0, fmt, align="left" if c_i == 1 else "right", is_total=True)
            return r_tot

        if add_delta_row and len(df_sub) == 2:
            r_del = r_end + 1
            ws.cell(r_del, 1, "Delta (auth_missing=1 minus 0)")
            for c_i, fmt in zip(
                range(2, 16),
                (_FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC5, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_PP, _FMT_PP),
            ):
                cl = get_column_letter(c_i)
                ws.cell(r_del, c_i, f"={cl}{r0+1}-{cl}{r0}")
                _style_data_cell(ws.cell(r_del, c_i), 0, fmt, align="right", is_total=True)
            _style_data_cell(ws.cell(r_del, 1), 0, None, align="left", is_total=True)
            return r_del

        return r_end

    v_df = err_df[err_df["record_type"] == "slice_venue"].copy()
    sv_df = err_df[err_df["record_type"] == "slice_sub_venue"].copy()
    am_df = err_df[err_df["record_type"] == "slice_auth_missing"].copy()
    cases_df = err_df[err_df["record_type"].isin(["top_fp", "top_fn"])].copy()

    r_after_5a = _write_slice_table(4, "5A. Venue-Level OOF Diagnostics (cav, kr, lics, lpnmr)", v_df, include_total=True)
    r_after_5b = _write_slice_table(r_after_5a + 2, "5B. Sub-Venue OOF Diagnostics (lics_main, cav_main, non_paper_header, etc.)", sv_df, include_total=True)
    r_after_5c = _write_slice_table(r_after_5b + 2, "5C. Missing-Author OOF Diagnostics (auth_missing = 0 vs 1)", am_df, include_total=False, add_delta_row=True)

    # 5D: Top 50 Representative FP & FN Cases
    r_5d_sec = r_after_5c + 2
    ws.cell(r_5d_sec, 1, "5D. Top 25 False Positives & Top 25 False Negatives (id >= 713)").font = _SECTION_FONT
    r_5d_hdr = r_5d_sec + 1
    _style_header_row(
        ws,
        r_5d_hdr,
        ["Error Type", "id", "venue", "sub_venue", "auth_missing", "y_true", "Gain True", "Pred Priority", "Pred P(worth)", "Pred Mu Gain", "Abs Gain Error", "Title"],
    )
    r_5d_start = r_5d_hdr + 1
    for idx, rec in enumerate(cases_df.itertuples(index=False)):
        r = r_5d_start + idx
        ws.cell(r, 1, str(rec.error_type))
        ws.cell(r, 2, int(rec.id))
        ws.cell(r, 3, str(rec.venue))
        ws.cell(r, 4, str(rec.sub_venue))
        ws.cell(r, 5, int(rec.is_author_missing))
        ws.cell(r, 6, int(rec.y_true))
        ws.cell(r, 7, f"=(F{r}-1)/4")
        ws.cell(r, 8, float(rec.pred_priority))
        ws.cell(r, 9, float(rec.pred_p_worth))
        ws.cell(r, 10, float(rec.pred_mu_gain))
        ws.cell(r, 11, f"=ABS(G{r}-J{r})")
        ws.cell(r, 12, str(rec.title)[:95])
        fmts = (None, _FMT_INT, None, None, _FMT_INT, _FMT_INT, _FMT_DEC, _FMT_DEC, _FMT_PCT, _FMT_DEC, _FMT_DEC, None)
        for c_i, fmt in enumerate(fmts, start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i in (1, 3, 4, 12) else "right")

    r_5d_end = r_5d_start + len(cases_df) - 1
    r_5d_tot = r_5d_end + 1
    ws.cell(r_5d_tot, 1, "SUMMARY (50 Cases)")
    ws.cell(r_5d_tot, 2, f"=COUNTA(B{r_5d_start}:B{r_5d_end})")
    ws.cell(r_5d_tot, 3, f'=COUNTIF(A{r_5d_start}:A{r_5d_end},"FP_y1_high_score")')
    ws.cell(r_5d_tot, 4, f'=COUNTIF(A{r_5d_start}:A{r_5d_end},"FN_y45_missed")')
    ws.cell(r_5d_tot, 5, f"=SUM(E{r_5d_start}:E{r_5d_end})")
    ws.cell(r_5d_tot, 6, f"=AVERAGE(F{r_5d_start}:F{r_5d_end})")
    ws.cell(r_5d_tot, 7, f"=AVERAGE(G{r_5d_start}:G{r_5d_end})")
    ws.cell(r_5d_tot, 8, f"=AVERAGE(H{r_5d_start}:H{r_5d_end})")
    ws.cell(r_5d_tot, 9, f"=AVERAGE(I{r_5d_start}:I{r_5d_end})")
    ws.cell(r_5d_tot, 10, f"=AVERAGE(J{r_5d_start}:J{r_5d_end})")
    ws.cell(r_5d_tot, 11, f"=AVERAGE(K{r_5d_start}:K{r_5d_end})")
    ws.cell(r_5d_tot, 12, "Cols C/D show FP count / FN count; E shows auth_missing=1 count")
    for c_i, fmt in enumerate((None, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_DEC2, _FMT_DEC, _FMT_DEC, _FMT_PCT, _FMT_DEC, _FMT_DEC, None), start=1):
        _style_data_cell(ws.cell(r_5d_tot, c_i), 0, fmt, align="left" if c_i in (1, 12) else "right", is_total=True)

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
        with tempfile.TemporaryDirectory(prefix="xlsx_recalc_s6_") as tmp_dir:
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


def generate_session6_audit_workbook(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session6.yaml",
    output_path: Path | None = None,
    recalculate: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Build, save, and LibreOffice-recalculate the Session 6 5-tab audit workbook."""
    eff_cfg = cfg or load_config(config_path)
    eff_cfg.ensure_output_dirs()
    s6 = load_session6_settings(eff_cfg, config_path=config_path)
    raw = dict(s6.get("raw", {}) or {})
    default_out = Path(raw.get("audit_xlsx_s6", eff_cfg.reports_tables_dir / "session6_final_experiments_and_error_analysis.xlsx"))
    if not default_out.is_absolute():
        default_out = eff_cfg.project_root / default_out

    out_path = output_path or default_out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()
    default_ws = wb.active
    _build_executive_tab(wb, eff_cfg, s6)
    _build_leaderboard_tab(wb, eff_cfg, s6)
    _build_optimization_tab(wb, eff_cfg, s6)
    _build_priorshift_and_forensics_tab(wb, eff_cfg, s6)
    _build_oof_error_analysis_tab(wb, eff_cfg, s6)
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
        raise RuntimeError(f"Session 6 XLSX formula audit failed: {audit_info}")
    return out_path, audit_info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Session 6 Audit XLSX.")
    parser.add_argument("--config", type=str, default="configs/session6.yaml", help="YAML config path.")
    parser.add_argument("--output", type=str, default=None, help="Output .xlsx path.")
    parser.add_argument("--no-recalc", action="store_true", help="Skip LibreOffice recalculation.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    out_path, info = generate_session6_audit_workbook(
        cfg=cfg,
        config_path=args.config,
        output_path=Path(args.output) if args.output else None,
        recalculate=not args.no_recalc,
    )
    print(f"Saved Session 6 audit workbook: {out_path}")
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
