"""Generate Session 8 Final Experiments, Prior-Shift, Subvenue Lift & Error Analysis Workbook.

Outputs ``reports/tables/session8_final_experiments_and_error_analysis.xlsx`` with 5 tabs:
1. ``Executive_8Session_Summary``
2. ``MultiFamily_Leaderboard_S8``
3. ``PriorShift_And_DualSlot``
4. ``Subvenue_LicCav_Lift``
5. ``OOF_Error_Analysis_S8``

Uses strictly Arial font and Excel-2007-compatible dynamic formulas only and recalculates
cached values via LibreOffice Calc with an openpyxl(data_only=True) audit verifying 0 errors / 0 None.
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

from src.features.stage2_full2494_bridge import load_session8_settings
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


def _resolve_path(cfg: ProjectConfig, raw: dict[str, Any], key: str, default_rel: str) -> Path:
    paths_cfg = dict(raw.get("paths", {}) or {})
    val = raw.get(key, paths_cfg.get(key, default_rel))
    p = Path(str(val))
    return p if p.is_absolute() else (cfg.project_root / p)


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


def _build_executive_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s8: dict[str, Any]) -> None:
    ws = wb.create_sheet("Executive_8Session_Summary")
    ws.views.sheetView[0].showGridLines = True

    raw = dict(s8.get("raw", {}) or {})
    s1 = json.loads((Path(s8["artifacts_dir"]) / "session1_summary.json").read_text(encoding="utf-8"))
    s2 = json.loads((_resolve_path(cfg, raw, "artifacts_s2_dir", "artifacts/session2") / "ensemble_summary.json").read_text(encoding="utf-8"))
    s3 = json.loads((_resolve_path(cfg, raw, "artifacts_s3_dir", "artifacts/session3") / "session3_gate3_summary.json").read_text(encoding="utf-8"))
    s4 = json.loads((_resolve_path(cfg, raw, "artifacts_s4_dir", "artifacts/session4") / "ensemble_summary.json").read_text(encoding="utf-8"))
    s5 = json.loads((_resolve_path(cfg, raw, "artifacts_s5_dir", "artifacts/session5") / "gate5_summary.json").read_text(encoding="utf-8"))
    s6 = json.loads((_resolve_path(cfg, raw, "artifacts_s6_dir", "artifacts/session6") / "ensemble_summary.json").read_text(encoding="utf-8"))
    s7 = json.loads((Path(s8["artifacts_s7_dir"]) / "gate7_summary.json").read_text(encoding="utf-8"))
    s8_es = json.loads((Path(s8["artifacts_s8_dir"]) / "ensemble_summary.json").read_text(encoding="utf-8"))

    ws["A1"] = "CO3029 Paper Reading Priority — Session 8 Final Executive Summary (S1 -> S8)"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = (
        f"Source: artifacts/session{{1..8}} | calibration_source={s8_es.get('calibration_source')} | "
        f"strict_nested_calibration={s8_es.get('strict_nested_calibration')} | seed={s8.get('seed')}"
    )
    ws["A2"].font = _NOTE_FONT

    ws["A4"] = "1A. Eight-Session Progression & Oracle Floor/Ceiling (id >= 713, 298-Split Simulation)"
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
        "Delta vs S1",
        "Delta vs S6",
        "% of Oracle",
    ]
    r_hdr = 5
    _style_header_row(ws, r_hdr, headers_1a)

    s1_d = s1["layer1_all_pillars_dense"]
    s1_l2 = s1["layer2_best"]
    s2_np, s2_l2 = s2["nested_primary"], s2["layer2_ensemble"]
    s3_np, s3_l2 = s3["gate3_reference_blend"]["nested_primary"], s3["gate3_reference_blend"]["layer2_ensemble"]
    s4_np, s4_l2 = s4["nested_primary"], s4["layer2_ensemble"]
    s5_st1 = s5["stage1_cross_family_blend"]["s5_plus_s4_plugin"]
    s6_np, s6_l2 = s6["nested_primary"], s6["layer2_ensemble"]
    s7_best = max(s7["encoder_leaderboard_s7"], key=lambda r: float(r["l1"]["mean_298"]))
    s8_np, s8_nh = s8_es["nested_primary"], s8_es["nested_hedge"]
    s8_l2_p, s8_l2_h = s8_es["layer2_ensemble"], s8_es["layer2_hedge"]
    orc = s8_es["oracle"]

    stage_rows = [
        ("S1: All Pillars Dense (268d)", "Local L1/L2", s1_d["mean_298"], s1_d["std_298"], s1_d["p10_298"], s1_d["mean_Q"], s1_d["mean_R"], _pct_to_frac(s1_d["mean_kept_pct"]), s1_d["binary_auc"], s1_d["spearman_rho"], s1_d["oof_logloss_cal"], s1_l2["mean_298"], False),
        ("S2: 7-Fam Nested Primary", "Local L1/L2", s2_np["mean_298"], s2_np["std_298"], s2_np["p10_298"], s2_np["mean_Q"], s2_np["mean_R"], _pct_to_frac(s2_np["mean_kept_pct"]), s2_np["binary_auc"], s2_np["spearman_rho"], s2_np.get("logloss_cal", 0.0), s2_l2["mean_298"], False),
        ("S3: Gate 3 Ref Blend (9-Pillar)", "Local L1/L2", s3_np["mean_298"], s3_np["std_298"], s3_np["p10_298"], s3_np["mean_Q"], s3_np["mean_R"], _pct_to_frac(s3_np["mean_kept_pct"]), s3_np["binary_auc"], s3_np["spearman_rho"], s3_np["logloss_cal"], s3_l2["mean_298"], False),
        ("S4: 8-Fam Nested Primary", "Local L1/L2", s4_np["mean_298"], s4_np["std_298"], s4_np["p10_298"], s4_np["mean_Q"], s4_np["mean_R"], _pct_to_frac(s4_np["mean_kept_pct"]), s4_np["binary_auc"], s4_np["spearman_rho"], s4_np["logloss_cal"], s4_l2["mean_298"], False),
        ("S5: Stage-1 Blend (S5+S4 Plug-in)", "Stage-1 Ref", s5_st1["nested_primary"]["mean_298"], s5_st1["nested_primary"]["std_298"], s5_st1["nested_primary"]["p10_298"], s5_st1["nested_primary"]["mean_Q"], s5_st1["nested_primary"]["mean_R"], _pct_to_frac(s5_st1["oof_kept_pct_298"]), s5_st1["nested_primary"]["binary_auc"], s5_st1["nested_primary"]["spearman_rho"], s5_st1["nested_primary"]["logloss_cal"], s5_st1["layer2_primary"]["mean_298"], False),
        ("S6: Final Nested Primary", "Strict Nested CV", s6_np["mean_298"], s6_np["std_298"], s6_np["p10_298"], s6_np["mean_Q"], s6_np["mean_R"], _pct_to_frac(s6_np["mean_kept_pct"]), s6_np["binary_auc"], s6_np["spearman_rho"], s6_np["logloss_cal"], s6_l2["mean_298"], False),
        ("S7: Best Encoder v3 (ft_bge_large_v3)", "Full-2494 Enc", s7_best["l1"]["mean_298"], s7_best["l1"]["std_298"], s7_best["l1"]["p10_298"], s7_best["l1"]["mean_Q"], s7_best["l1"]["mean_R"], _pct_to_frac(s7_best["l1"]["mean_kept_pct"]), s7_best["l1"]["binary_auc"], s7_best["l1"]["spearman_rho"], s7_best["l1"]["logloss_cal"], s7_best["l2"]["mean_298"], False),
        ("S8: Final Nested Primary (delta=-0.25)", "Strict Nested CV", s8_np["mean_298"], s8_np["std_298"], s8_np["p10_298"], s8_np["mean_Q"], s8_np["mean_R"], _pct_to_frac(s8_np["mean_kept_pct"]), s8_np["binary_auc"], s8_np["spearman_rho"], s8_np["logloss_cal"], s8_l2_p["mean_298"], True),
        ("S8: Final Nested Hedge (kappa=1.05, delta=-0.05)", "Strict Nested CV", s8_nh["mean_298"], s8_nh["std_298"], s8_nh["p10_298"], s8_nh["mean_Q"], s8_nh["mean_R"], _pct_to_frac(s8_nh["mean_kept_pct"]), s8_nh["binary_auc"], s8_nh["spearman_rho"], s8_nh["logloss_cal"], s8_l2_h["mean_298"], True),
        ("Oracle Keep-All (y >= 1)", "Theoretical Floor", orc["keep_all_mean_298"], orc["keep_all_std_298"], 0.0, orc["keep_all_mean_Q"], orc["keep_all_mean_R"], 1.0, 0.5, 0.0, 0.0, 0.0, False),
        ("Oracle Cut (y > 1 Ceiling)", "Theoretical Ceiling", orc["oracle_mean_298"], orc["oracle_std_298"], 0.0, orc["oracle_mean_Q"], orc["oracle_mean_R"], _pct_to_frac(orc["oracle_mean_kept_pct"]), 1.0, 1.0, 0.0, 0.0, False),
    ]

    r_start = r_hdr + 1
    r_s1 = r_start
    r_s6 = r_start + 5
    r_s8_prim = r_start + 7
    r_s8_hdg = r_start + 8
    r_oracle = r_start + len(stage_rows) - 1

    for idx, row in enumerate(stage_rows):
        r = r_start + idx
        name, scope, m298, s298, p10, mq, mr, mk, auc, rho, ll, l2, hi = row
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
        ws.cell(r, 14, f"=C{r}-$C${r_s6}")
        ws.cell(r, 15, f"=IFERROR(C{r}/$C${r_oracle}, 0)")
        fmts = (
            None, None, _FMT_DEC5, _FMT_DEC, _FMT_DEC5, _FMT_DEC, _FMT_DEC,
            _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC5, _FMT_DELTA, _FMT_DELTA, _FMT_PCT,
        )
        for c_i, fmt in enumerate(fmts, start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i <= 2 else "right", highlight=hi)

    # 1B: Historical Kaggle Public Leaderboard Trajectory
    r_lb_sec = r_oracle + 2
    ws.cell(r_lb_sec, 1, "1B. Historical Kaggle Public Leaderboard Trajectory (Unobserved S8 Kaggle Score NOT Fabricated)").font = _SECTION_FONT
    r_lb_hdr = r_lb_sec + 1
    _style_header_row(
        ws,
        r_lb_hdr,
        ["Milestone", "Split Context", "Observed Score", "Delta vs Kaggle Baseline (0.60953)", "Gap vs Top-1 (0.68281)", "Notes"],
    )
    lb_milestones = [
        ("Kaggle Public Baseline", "Historical Public LB (298)", 0.60953, "Official starter baseline"),
        ("Session 2 Primary (Archived)", "Historical Public LB (298)", 0.63234, "submissions/archive/session2_primary_063234.csv"),
        ("Session 2 Hedge (Archived)", "Historical Public LB (298)", 0.63457, "submissions/archive/session2_hedge_063457.csv"),
        ("Session 4 Primary (Archived)", "Historical Public LB (298)", 0.64299, "submissions/archive/session4_primary_064299.csv"),
        ("Session 4 Hedge (Archived)", "Historical Public LB (298)", 0.64702, "submissions/archive/session4_hedge_064702.csv"),
        ("Session 6 Primary (Archived)", "Historical Public LB (298)", 0.64975, "submissions/archive/session6_primary_064975.csv"),
        ("Session 6 Hedge (Archived)", "Historical Public LB (298)", 0.65023, "submissions/archive/session6_hedge_065023.csv"),
        ("Kaggle Top-1 Benchmark", "Historical Public LB (298)", 0.68281, "Reported Public LB Top-1 reference"),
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

    # 1C: Session 8 Calibration, Pool & Anti-Drift Audit
    r_cfg_sec = r_lb_top1 + 2
    ws.cell(r_cfg_sec, 1, "1C. Session 8 Final Configuration, Calibration & Anti-Drift Audit").font = _SECTION_FONT
    r_cfg_hdr = r_cfg_sec + 1
    _style_header_row(ws, r_cfg_hdr, ["Audit Field", "Observed Value / Formula", "Gate / Target", "Status"])

    ad_p = s8_es["anti_drift_primary"]
    ad_h = s8_es["anti_drift_hedge"]
    prim_cfg = s8["optimization_s8"]["primary_anti_drift"]
    hdg_cfg = s8["optimization_s8"]["hedge_anti_drift"]
    cfg_rows = [
        ("calibration_source", str(s8_es.get("calibration_source", "")), "Must equal nested_oof_raw", f'=IF(B{r_cfg_hdr+1}="nested_oof_raw","PASS","FAIL")', None),
        ("strict_nested_calibration", str(s8_es.get("strict_nested_calibration", "")), "Must be True", f'=IF(B{r_cfg_hdr+2}="True","PASS","FAIL")', None),
        ("meta_strategy / winning_channel_mode", f"{s8_es.get('meta_strategy')} / {s8_es.get('winning_channel_mode')}", "Selected by Nested Meta-CV", "PASS", None),
        ("winning_pool_mode", f"{s8_es.get('winning_pool_mode')} ({len(s8_es.get('winning_pool_models', []))} models)", "Top-pruned cross-family pool", "PASS", None),
        ("Nested Primary L1 Mean 298", f"=C{r_s8_prim}", "> 0.6250", f'=IF(B{r_cfg_hdr+5}>0.625,"PASS","FAIL")', _FMT_DEC5),
        ("Nested Primary L2 Author-Group 298", f"=L{r_s8_prim}", "> 0.6220", f'=IF(B{r_cfg_hdr+6}>0.622,"PASS","FAIL")', _FMT_DEC5),
        ("Nested Hedge L1 Mean 298", f"=C{r_s8_hdg}", "kappa=1.05, delta=-0.05 backup", f'=IF(B{r_cfg_hdr+7}>0.623,"PASS","FAIL")', _FMT_DEC5),
        ("Primary Test Kept %", float(ad_p["test_kept_pct"]) / 100.0, f"Band [{prim_cfg['kept_min_pct']:.1f}%, {prim_cfg['kept_max_pct']:.1f}%]", f'=IF(AND(B{r_cfg_hdr+8}>={prim_cfg["kept_min_pct"]/100:.4f},B{r_cfg_hdr+8}<={prim_cfg["kept_max_pct"]/100:.4f}),"PASS","FAIL")', _FMT_PCT),
        ("Hedge Test Kept %", float(ad_h["test_kept_pct"]) / 100.0, f"Band [{hdg_cfg['kept_min_pct']:.1f}%, {hdg_cfg['kept_max_pct']:.1f}%] & 1.5-2.5pp < Primary", f'=IF(AND(B{r_cfg_hdr+9}>={hdg_cfg["kept_min_pct"]/100:.4f},B{r_cfg_hdr+9}<={hdg_cfg["kept_max_pct"]/100:.4f},B{r_cfg_hdr+9}<B{r_cfg_hdr+8}),"PASS","FAIL")', _FMT_PCT),
        ("Primary Test LPNMR Kept %", float(ad_p["venue_kept_pct"]["lpnmr"]) / 100.0, f"< {prim_cfg['max_lpnmr_pct']:.1f}%", f'=IF(B{r_cfg_hdr+10}<{prim_cfg["max_lpnmr_pct"]/100:.4f},"PASS","FAIL")', _FMT_PCT),
        ("Primary auth_missing==1 Mean Prio", float(ad_p["auth_missing_1_mean_prio"]), f"< {prim_cfg['max_mean_prio']:.2f}", f'=IF(B{r_cfg_hdr+11}<{prim_cfg["max_mean_prio"]},"PASS","FAIL")', _FMT_DEC),
        ("Active Pool Inter-Family Corr (mu)", float(s8_es["correlation_stats"]["active_pool_mean_inter_family_offdiag_mu"]), "Cross-family mu diversity", "OBSERVED", _FMT_DEC),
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


def _build_leaderboard_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s8: dict[str, Any]) -> None:
    ws = wb.create_sheet("MultiFamily_Leaderboard_S8")
    ws.views.sheetView[0].showGridLines = True

    s8_dir = Path(s8["artifacts_s8_dir"])
    lb_df = pd.read_csv(s8_dir / "leaderboard_session8.csv")
    es = json.loads((s8_dir / "ensemble_summary.json").read_text(encoding="utf-8"))

    ws["A1"] = f"Session 8 Multi-Family Model Leaderboard ({len(lb_df)} Entries)"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = "Source: artifacts/session8/leaderboard_session8.csv & ensemble_summary.json"
    ws["A2"].font = _NOTE_FONT

    ws["A4"] = "2A. Full Multi-Family Leaderboard (L1 5x5 Repeated StratifiedGroupKFold vs L2 Author-GroupKFold)"
    ws["A4"].font = _SECTION_FONT

    headers = [
        "Rank",
        "Model Name",
        "Family",
        "Formulation",
        "In_Pool",
        "Meta_Weight",
        "W_Probs",
        "W_P",
        "W_Mu",
        "L1 Mean 298",
        "L1 Std 298",
        "L1 P10 298",
        "L1 AUC",
        "lics_main",
        "cav_main",
        "L1 Cal LL",
        "L2 Mean 298",
        "L2 AUC",
        "L1 - L2 Gap",
    ]
    r_hdr = 5
    _style_header_row(ws, r_hdr, headers)

    base_df = lb_df[lb_df["family"] != "ensemble_s8"].sort_values("l1_mean_298", ascending=False).reset_index(drop=True)
    r_start = r_hdr + 1
    n_models = len(base_df)
    r_end = r_start + n_models - 1

    for idx, row in base_df.iterrows():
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
        ws.cell(r, 13, float(row["l1_auc"]))
        ws.cell(r, 14, float(row["lics_main"]))
        ws.cell(r, 15, float(row["cav_main"]))
        ws.cell(r, 16, float(row["l1_logloss_cal"]))
        ws.cell(r, 17, float(row["l2_mean_298"]))
        ws.cell(r, 18, float(row["l2_auc"]))
        ws.cell(r, 19, f"=J{r}-Q{r}")

        fmts = (
            _FMT_INT, None, None, None, _FMT_INT,
            _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC,
            _FMT_DEC5, _FMT_DEC, _FMT_DEC5, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC5, _FMT_DEC, _FMT_DELTA,
        )
        for c_i, fmt in enumerate(fmts, start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i in (2, 3, 4) else "right", highlight=in_pool)

    r_sum_all = r_end + 1
    r_sum_pool = r_end + 2
    r_max_all = r_end + 3

    ws.cell(r_sum_all, 1, f"=COUNTA(B{r_start}:B{r_end})")
    ws.cell(r_sum_all, 2, f"ALL {n_models} BASE MODELS (Average / Sum Weights)")
    ws.cell(r_sum_all, 3, "all")
    ws.cell(r_sum_all, 4, "Dynamic formula summary")
    ws.cell(r_sum_all, 5, f"=SUM(E{r_start}:E{r_end})")
    for c_i in range(6, 10):
        cl = get_column_letter(c_i)
        ws.cell(r_sum_all, c_i, f"=SUM({cl}{r_start}:{cl}{r_end})")
    for c_i in range(10, 20):
        cl = get_column_letter(c_i)
        ws.cell(r_sum_all, c_i, f"=AVERAGE({cl}{r_start}:{cl}{r_end})")

    ws.cell(r_sum_pool, 1, f"=COUNTIF(E{r_start}:E{r_end}, 1)")
    ws.cell(r_sum_pool, 2, "ACTIVE WINNING POOL (In_Pool=1 Average)")
    ws.cell(r_sum_pool, 3, "winning_pool")
    ws.cell(r_sum_pool, 4, str(es.get("winning_pool_mode", "top_pruned_cross_family")))
    ws.cell(r_sum_pool, 5, f"=SUMIF(E{r_start}:E{r_end}, 1, E{r_start}:E{r_end})")
    for c_i in range(6, 10):
        cl = get_column_letter(c_i)
        ws.cell(r_sum_pool, c_i, f"=SUMIF($E${r_start}:$E${r_end}, 1, {cl}{r_start}:{cl}{r_end})")
    for c_i in range(10, 20):
        cl = get_column_letter(c_i)
        ws.cell(r_sum_pool, c_i, f"=AVERAGEIF($E${r_start}:$E${r_end}, 1, {cl}{r_start}:{cl}{r_end})")

    ws.cell(r_max_all, 1, 1)
    ws.cell(r_max_all, 2, f"BEST SINGLE MODEL (MAX across {n_models})")
    ws.cell(r_max_all, 3, "max")
    ws.cell(r_max_all, 4, "Peak single-model metrics")
    ws.cell(r_max_all, 5, 1)
    for c_i in range(6, 16):
        cl = get_column_letter(c_i)
        ws.cell(r_max_all, c_i, f"=MAX({cl}{r_start}:{cl}{r_end})")
    ws.cell(r_max_all, 16, f"=MIN(P{r_start}:P{r_end})")
    for c_i in range(17, 20):
        cl = get_column_letter(c_i)
        ws.cell(r_max_all, c_i, f"=MAX({cl}{r_start}:{cl}{r_end})")

    fmts_sum = (
        _FMT_INT, None, None, None, _FMT_INT,
        _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC,
        _FMT_DEC5, _FMT_DEC, _FMT_DEC5, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC5, _FMT_DEC, _FMT_DELTA,
    )
    for rr in (r_sum_all, r_sum_pool, r_max_all):
        for c_i, fmt in enumerate(fmts_sum, start=1):
            _style_data_cell(ws.cell(rr, c_i), 0, fmt, align="left" if c_i in (2, 3, 4) else "right", is_total=True)

    # 2B: Family Aggregation via COUNTIF/AVERAGEIF/SUMIF
    r_fam_sec = r_max_all + 2
    ws.cell(r_fam_sec, 1, "2B. Family-Level Aggregation (Dynamic Formulas over 2A)").font = _SECTION_FONT
    r_fam_hdr = r_fam_sec + 1
    _style_header_row(
        ws,
        r_fam_hdr,
        ["Family", "Model Count", "Active Pool Count", "Sum Meta Weight", "Avg L1 Mean 298", "Avg L1 AUC", "Avg lics_main", "Avg cav_main", "Avg L2 Mean 298"],
    )
    families = sorted(base_df["family"].unique().tolist())
    for idx, fam in enumerate(families):
        r = r_fam_hdr + 1 + idx
        ws.cell(r, 1, fam)
        ws.cell(r, 2, f"=COUNTIF($C${r_start}:$C${r_end}, A{r})")
        ws.cell(r, 3, f'=COUNTIFS($C${r_start}:$C${r_end}, A{r}, $E${r_start}:$E${r_end}, 1)')
        ws.cell(r, 4, f"=SUMIF($C${r_start}:$C${r_end}, A{r}, $F${r_start}:$F${r_end})")
        ws.cell(r, 5, f"=AVERAGEIF($C${r_start}:$C${r_end}, A{r}, $J${r_start}:$J${r_end})")
        ws.cell(r, 6, f"=AVERAGEIF($C${r_start}:$C${r_end}, A{r}, $M${r_start}:$M${r_end})")
        ws.cell(r, 7, f"=AVERAGEIF($C${r_start}:$C${r_end}, A{r}, $N${r_start}:$N${r_end})")
        ws.cell(r, 8, f"=AVERAGEIF($C${r_start}:$C${r_end}, A{r}, $O${r_start}:$O${r_end})")
        ws.cell(r, 9, f"=AVERAGEIF($C${r_start}:$C${r_end}, A{r}, $Q${r_start}:$Q${r_end})")
        for c_i, fmt in enumerate((None, _FMT_INT, _FMT_INT, _FMT_DEC, _FMT_DEC5, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC5), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i == 1 else "right")

    # 2C: Ensemble Final Comparison vs Best Single Model
    r_ens_sec = r_fam_hdr + 1 + len(families) + 1
    ws.cell(r_ens_sec, 1, "2C. Session 8 Final Ensembles vs. Best Single Model").font = _SECTION_FONT
    r_ens_hdr = r_ens_sec + 1
    _style_header_row(
        ws,
        r_ens_hdr,
        ["Ensemble Variant", "Policy", "L1 Mean 298", "L1 P10 298", "L1 AUC", "lics_main", "cav_main", "L1 Cal LL", "L2 Mean 298", "Gain vs Best Single"],
    )
    sv_p = es["canonical_subvenue_aucs"]["primary"]
    sv_h = es["canonical_subvenue_aucs"]["hedge"]
    ens_rows = [
        ("ENSEMBLE_S8_PRIMARY", f"{es['meta_strategy']}|{es['winning_channel_mode']}|delta={es['prior_shift_delta']}", es["nested_primary"]["mean_298"], es["nested_primary"]["p10_298"], es["nested_primary"]["binary_auc"], sv_p["lics_main"], sv_p["cav_main"], es["nested_primary"]["logloss_cal"], es["layer2_ensemble"]["mean_298"]),
        ("ENSEMBLE_S8_HEDGE", f"{es['hedge_strategy']}|{es['hedge_channel_mode']}|kappa={es['hedge_q_weight_kappa']}|delta={es['hedge_prior_shift_delta']}", es["nested_hedge"]["mean_298"], es["nested_hedge"]["p10_298"], es["nested_hedge"]["binary_auc"], sv_h["lics_main"], sv_h["cav_main"], es["nested_hedge"]["logloss_cal"], es["layer2_hedge"]["mean_298"]),
    ]
    for idx, (e_name, pol, m298, p10, auc, lic, cav, ll, l2m) in enumerate(ens_rows):
        r = r_ens_hdr + 1 + idx
        ws.cell(r, 1, e_name)
        ws.cell(r, 2, pol)
        ws.cell(r, 3, float(m298))
        ws.cell(r, 4, float(p10))
        ws.cell(r, 5, float(auc))
        ws.cell(r, 6, float(lic))
        ws.cell(r, 7, float(cav))
        ws.cell(r, 8, float(ll))
        ws.cell(r, 9, float(l2m))
        ws.cell(r, 10, f"=C{r}-$J${r_max_all}")
        for c_i, fmt in enumerate((None, None, _FMT_DEC5, _FMT_DEC5, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC5, _FMT_DELTA), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i <= 2 else "right", highlight=True)

    _autofit_columns(ws)


def _build_priorshift_and_dualslot_tab(
    wb: openpyxl.Workbook, cfg: ProjectConfig, s8: dict[str, Any]
) -> None:
    ws = wb.create_sheet("PriorShift_And_DualSlot")
    ws.views.sheetView[0].showGridLines = True

    raw = dict(s8.get("raw", {}) or {})
    s8_dir = Path(s8["artifacts_s8_dir"])
    es = json.loads((s8_dir / "ensemble_summary.json").read_text(encoding="utf-8"))
    opt_s8 = dict(s8.get("optimization_s8", {}) or {})
    prim_cfg = dict(opt_s8.get("primary_anti_drift", {}) or {})
    hdg_cfg = dict(opt_s8.get("hedge_anti_drift", {}) or {})

    s1_te = Path(s8["artifacts_dir"]) / "test_clean.parquet"
    s1_doi_te = Path(s8["artifacts_dir"]) / "doi_forensics_test.parquet"
    if s1_te.exists():
        test_df = pd.read_parquet(s1_te)
    else:
        _, te_raw, _ = load_raw_datasets(cfg)
        test_df = clean_dataframe(te_raw, is_train=False, id_threshold=int(s8["id_threshold"]))
    if s1_doi_te.exists() and "sub_venue" not in test_df.columns:
        doi_te = pd.read_parquet(s1_doi_te)
        if "sub_venue" in doi_te.columns:
            test_df = test_df.copy()
            test_df["sub_venue"] = doi_te["sub_venue"].astype(str).to_numpy()

    p_prim = _resolve_path(cfg, raw, "primary_sub_path", "submissions/submission.csv")
    p_hdg = _resolve_path(cfg, raw, "hedge_sub_path", "submissions/submission_hedge.csv")
    p_s6_hdg = _resolve_path(cfg, raw, "s6_hedge_archive_path", "submissions/archive/session6_hedge_065023.csv")
    p_base = cfg.submissions_dir / "submission_064833_baseline.csv"
    if not p_base.exists():
        p_base = cfg.baseline_sub_path

    merged = (
        test_df[["id", "venue", "sub_venue", "is_author_missing", "is_non_paper_header", "clean_title"]]
        .merge(pd.read_csv(p_base).rename(columns={"priority": "prio_base"}), on="id", how="left")
        .merge(pd.read_csv(p_s6_hdg).rename(columns={"priority": "prio_s6_hdg"}), on="id", how="left")
        .merge(pd.read_csv(p_prim).rename(columns={"priority": "prio_s8_prim"}), on="id", how="left")
        .merge(pd.read_csv(p_hdg).rename(columns={"priority": "prio_s8_hdg"}), on="id", how="left")
    )

    ws["A1"] = "Session 8 (venue, year) Prior-Shift Decomposition & Dual-Slot Anti-Drift Compliance"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = "Tables 3B & 3C compute all Test (596) compliance gates dynamically via Excel formulas over Table 3D."
    ws["A2"].font = _NOTE_FONT

    # Table 3A: Prior-Shift Decomposition (Unshifted vs Primary Shifted)
    ws["A4"] = "3A. (venue, year) Prior-Shift Decomposition: Unshifted vs. Primary Shifted (delta=-0.25)"
    ws["A4"].font = _SECTION_FONT
    _style_header_row(
        ws,
        5,
        [
            "Regime / Venue",
            "N OOF",
            "OOF True Worth %",
            "Expected Test (v,y) %",
            "True Comp Shift (pp)",
            "N Test",
            "OOF Pred Worth %",
            "Test Pred Worth %",
            "Total Pred Shift (pp)",
            "Spurious Drift (pp)",
            "OOF Kept %",
            "Test Kept %",
            "Kept Shift (pp)",
        ],
    )
    ps_decomp = es["prior_shift_decomposition"]
    r_3a = 6
    row_idx = 0
    for regime_key, regime_lbl in (("unshifted_baseline", "Unshifted"), ("primary_shifted", "Shifted (delta=-0.25)")):
        by_v = ps_decomp[regime_key]["by_venue"]
        v_list = ["cav", "kr", "lics", "lpnmr"]
        r_block_start = r_3a + row_idx
        for v in v_list:
            d = by_v[v]
            r = r_3a + row_idx
            ws.cell(r, 1, f"{regime_lbl} | {v}")
            ws.cell(r, 2, int(d["n_oof"]))
            ws.cell(r, 3, _pct_to_frac(d["oof_true_worth_pct"]))
            ws.cell(r, 4, _pct_to_frac(d["expected_test_worth_vy"]))
            ws.cell(r, 5, f"=(D{r}-C{r})*100")
            ws.cell(r, 6, int(d["n_test"]))
            ws.cell(r, 7, _pct_to_frac(d["oof_pred_worth_pct"]))
            ws.cell(r, 8, _pct_to_frac(d["test_pred_worth_pct"]))
            ws.cell(r, 9, f"=(H{r}-G{r})*100")
            ws.cell(r, 10, f"=I{r}-E{r}")
            ws.cell(r, 11, _pct_to_frac(d["oof_kept_pct"]))
            ws.cell(r, 12, _pct_to_frac(d["test_kept_pct"]))
            ws.cell(r, 13, f"=(L{r}-K{r})*100")
            fmts = (None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PP, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PP, _FMT_PP, _FMT_PCT, _FMT_PCT, _FMT_PP)
            for c_i, fmt in enumerate(fmts, start=1):
                _style_data_cell(ws.cell(r, c_i), row_idx, fmt, align="left" if c_i == 1 else "right")
            row_idx += 1

        r_block_end = r_3a + row_idx - 1
        r_tot = r_3a + row_idx
        ws.cell(r_tot, 1, f"{regime_lbl} | ALL")
        ws.cell(r_tot, 2, f"=SUM(B{r_block_start}:B{r_block_end})")
        ws.cell(r_tot, 3, f"=SUMPRODUCT($B${r_block_start}:$B${r_block_end},C{r_block_start}:C{r_block_end})/B{r_tot}")
        ws.cell(r_tot, 4, f"=SUMPRODUCT($F${r_block_start}:$F${r_block_end},D{r_block_start}:D{r_block_end})/F{r_tot}")
        ws.cell(r_tot, 5, f"=(D{r_tot}-C{r_tot})*100")
        ws.cell(r_tot, 6, f"=SUM(F{r_block_start}:F{r_block_end})")
        ws.cell(r_tot, 7, f"=SUMPRODUCT($B${r_block_start}:$B${r_block_end},G{r_block_start}:G{r_block_end})/B{r_tot}")
        ws.cell(r_tot, 8, f"=SUMPRODUCT($F${r_block_start}:$F${r_block_end},H{r_block_start}:H{r_block_end})/F{r_tot}")
        ws.cell(r_tot, 9, f"=(H{r_tot}-G{r_tot})*100")
        ws.cell(r_tot, 10, f"=I{r_tot}-E{r_tot}")
        ws.cell(r_tot, 11, f"=SUMPRODUCT($B${r_block_start}:$B${r_block_end},K{r_block_start}:K{r_block_end})/B{r_tot}")
        ws.cell(r_tot, 12, f"=SUMPRODUCT($F${r_block_start}:$F${r_block_end},L{r_block_start}:L{r_block_end})/F{r_tot}")
        ws.cell(r_tot, 13, f"=(L{r_tot}-K{r_tot})*100")
        fmts = (None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PP, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PP, _FMT_PP, _FMT_PCT, _FMT_PCT, _FMT_PP)
        for c_i, fmt in enumerate(fmts, start=1):
            _style_data_cell(ws.cell(r_tot, c_i), 0, fmt, align="left" if c_i == 1 else "right", is_total=True)
        row_idx += 1

    r_3a_end = r_3a + row_idx - 1

    # Reserve rows for 3B (Venue Kept Rates), 3C (Dual-Slot Anti-Drift Compliance), 3D (596 Test rows)
    r_3b_sec = r_3a_end + 2
    r_3b_hdr = r_3b_sec + 1
    r_3b_start = r_3b_hdr + 1
    venues_list = ["cav", "kr", "lics", "lpnmr"]
    r_3b_tot = r_3b_start + len(venues_list)

    r_3c_sec = r_3b_tot + 2
    r_3c_hdr = r_3c_sec + 1
    r_3c_start = r_3c_hdr + 1
    r_3c_end = r_3c_start + 8  # 9 compliance rows

    r_3d_sec = r_3c_end + 2
    r_3d_hdr = r_3d_sec + 1
    r_3d_start = r_3d_hdr + 1
    r_3d_end = r_3d_start + len(merged) - 1

    rng_v = f"$B${r_3d_start}:$B${r_3d_end}"
    rng_am = f"$D${r_3d_start}:$D${r_3d_end}"
    rng_nph = f"$E${r_3d_start}:$E${r_3d_end}"
    rng_p_base, rng_p_s6h, rng_p_s8p, rng_p_s8h = (
        f"$F${r_3d_start}:$F${r_3d_end}",
        f"$G${r_3d_start}:$G${r_3d_end}",
        f"$H${r_3d_start}:$H${r_3d_end}",
        f"$I${r_3d_start}:$I${r_3d_end}",
    )
    rng_k_base, rng_k_s6h, rng_k_s8p, rng_k_s8h = (
        f"$J${r_3d_start}:$J${r_3d_end}",
        f"$K${r_3d_start}:$K${r_3d_end}",
        f"$L${r_3d_start}:$L${r_3d_end}",
        f"$M${r_3d_start}:$M${r_3d_end}",
    )

    # 3B: Venue Kept Rate Comparison
    ws.cell(r_3b_sec, 1, "3B. Test (596) Venue Kept Rates: 064833 vs. S6 Hedge (0.65023) vs. S8 Primary & Hedge").font = _SECTION_FONT
    _style_header_row(
        ws,
        r_3b_hdr,
        ["Venue", "N Test", "064833 Kept %", "S6 Hedge Kept %", "S8 Primary Kept %", "S8 Hedge Kept %", "S8 Prim Mean Prio", "S8 Hedge Mean Prio", "S8P - S8H (pp)"],
    )
    for idx, v in enumerate(venues_list):
        r = r_3b_start + idx
        ws.cell(r, 1, v)
        ws.cell(r, 2, f"=COUNTIF({rng_v}, A{r})")
        ws.cell(r, 3, f"=IFERROR(SUMIF({rng_v}, A{r}, {rng_k_base})/B{r}, 0)")
        ws.cell(r, 4, f"=IFERROR(SUMIF({rng_v}, A{r}, {rng_k_s6h})/B{r}, 0)")
        ws.cell(r, 5, f"=IFERROR(SUMIF({rng_v}, A{r}, {rng_k_s8p})/B{r}, 0)")
        ws.cell(r, 6, f"=IFERROR(SUMIF({rng_v}, A{r}, {rng_k_s8h})/B{r}, 0)")
        ws.cell(r, 7, f"=IFERROR(AVERAGEIF({rng_v}, A{r}, {rng_p_s8p}), 0)")
        ws.cell(r, 8, f"=IFERROR(AVERAGEIF({rng_v}, A{r}, {rng_p_s8h}), 0)")
        ws.cell(r, 9, f"=(E{r}-F{r})*100")
        for c_i, fmt in enumerate((None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_PP), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i == 1 else "right")

    ws.cell(r_3b_tot, 1, "ALL")
    ws.cell(r_3b_tot, 2, f"=SUM(B{r_3b_start}:B{r_3b_tot-1})")
    for c_i in range(3, 7):
        cl = get_column_letter(c_i)
        ws.cell(r_3b_tot, c_i, f"=SUMPRODUCT($B${r_3b_start}:$B${r_3b_tot-1},{cl}{r_3b_start}:{cl}{r_3b_tot-1})/B{r_3b_tot}")
    ws.cell(r_3b_tot, 7, f"=AVERAGE({rng_p_s8p})")
    ws.cell(r_3b_tot, 8, f"=AVERAGE({rng_p_s8h})")
    ws.cell(r_3b_tot, 9, f"=(E{r_3b_tot}-F{r_3b_tot})*100")
    for c_i, fmt in enumerate((None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_PP), start=1):
        _style_data_cell(ws.cell(r_3b_tot, c_i), 0, fmt, align="left" if c_i == 1 else "right", is_total=True)

    # 3C: Dual-Slot Anti-Drift Compliance Table (PASS/FAIL dynamic formulas)
    ws.cell(r_3c_sec, 1, "3C. Dual-Slot Anti-Drift Gate Compliance (Primary vs. Hedge)").font = _SECTION_FONT
    _style_header_row(
        ws,
        r_3c_hdr,
        ["Compliance Check", "S8 Primary", "S8 Hedge", "Primary Bound", "Hedge Bound", "Primary Status", "Hedge Status"],
    )
    # Locate exact rows in 3B for lics (idx 2 -> r_3b_start+2) and lpnmr (idx 3 -> r_3b_start+3)
    r_lics = r_3b_start + 2
    r_lpnmr = r_3b_start + 3
    c_rows = [
        ("Overall Test Kept %", f"=E{r_3b_tot}", f"=F{r_3b_tot}", f"[{prim_cfg['kept_min_pct']:.1f}%, {prim_cfg['kept_max_pct']:.1f}%]", f"[{hdg_cfg['kept_min_pct']:.1f}%, {hdg_cfg['kept_max_pct']:.1f}%]", f'=IF(AND(B{r_3c_start}>={prim_cfg["kept_min_pct"]/100:.4f},B{r_3c_start}<={prim_cfg["kept_max_pct"]/100:.4f}),"PASS","FAIL")', f'=IF(AND(C{r_3c_start}>={hdg_cfg["kept_min_pct"]/100:.4f},C{r_3c_start}<={hdg_cfg["kept_max_pct"]/100:.4f}),"PASS","FAIL")', _FMT_PCT),
        ("Hedge Delta Below Primary (pp)", 0.0, f"=(B{r_3c_start}-C{r_3c_start})*100", "Reference slot", f"[{hdg_cfg['delta_below_primary_min_pp']:.2f}, {hdg_cfg['delta_below_primary_max_pp']:.2f}] pp", "PRIMARY", f'=IF(AND(C{r_3c_start+1}>={hdg_cfg["delta_below_primary_min_pp"]:.4f},C{r_3c_start+1}<={hdg_cfg["delta_below_primary_max_pp"]:.4f}),"PASS","FAIL")', _FMT_PP),
        ("LICS Test Kept %", f"=E{r_lics}", f"=F{r_lics}", f"[{prim_cfg['lics_min_pct']:.1f}%, {prim_cfg['lics_max_pct']:.1f}%]", "Informative", f'=IF(AND(B{r_3c_start+2}>={prim_cfg["lics_min_pct"]/100:.4f},B{r_3c_start+2}<={prim_cfg["lics_max_pct"]/100:.4f}),"PASS","FAIL")', "OBSERVED", _FMT_PCT),
        ("LPNMR Test Kept %", f"=E{r_lpnmr}", f"=F{r_lpnmr}", f"< {prim_cfg['max_lpnmr_pct']:.1f}%", f"< {hdg_cfg['max_lpnmr_pct']:.1f}%", f'=IF(B{r_3c_start+3}<{prim_cfg["max_lpnmr_pct"]/100:.4f},"PASS","FAIL")', f'=IF(C{r_3c_start+3}<{hdg_cfg["max_lpnmr_pct"]/100:.4f},"PASS","FAIL")', _FMT_PCT),
        ("Overall Mean Priority", f"=G{r_3b_tot}", f"=H{r_3b_tot}", f"< {prim_cfg['max_mean_prio']:.2f}", f"< {hdg_cfg['max_mean_prio']:.2f}", f'=IF(B{r_3c_start+4}<{prim_cfg["max_mean_prio"]},"PASS","FAIL")', f'=IF(C{r_3c_start+4}<{hdg_cfg["max_mean_prio"]},"PASS","FAIL")', _FMT_DEC),
        ("auth_missing=1 Kept %", f"=IFERROR(SUMIF({rng_am},1,{rng_k_s8p})/COUNTIF({rng_am},1),0)", f"=IFERROR(SUMIF({rng_am},1,{rng_k_s8h})/COUNTIF({rng_am},1),0)", "< auth_missing=0", "< auth_missing=0", f'=IF(B{r_3c_start+5}<SUMIF({rng_am},0,{rng_k_s8p})/COUNTIF({rng_am},0),"PASS","FAIL")', f'=IF(C{r_3c_start+5}<SUMIF({rng_am},0,{rng_k_s8h})/COUNTIF({rng_am},0),"PASS","FAIL")', _FMT_PCT),
        ("auth_missing=1 Mean Priority", f"=IFERROR(AVERAGEIF({rng_am},1,{rng_p_s8p}),0)", f"=IFERROR(AVERAGEIF({rng_am},1,{rng_p_s8h}),0)", f"< {prim_cfg['max_mean_prio']:.2f}", f"< {hdg_cfg['max_mean_prio']:.2f}", f'=IF(B{r_3c_start+6}<{prim_cfg["max_mean_prio"]},"PASS","FAIL")', f'=IF(C{r_3c_start+6}<{hdg_cfg["max_mean_prio"]},"PASS","FAIL")', _FMT_DEC),
        ("Non-Paper Headers Kept (n=16)", f"=SUMIF({rng_nph},1,{rng_k_s8p})", f"=SUMIF({rng_nph},1,{rng_k_s8h})", "= 0", "= 0", f'=IF(B{r_3c_start+7}=0,"PASS","FAIL")', f'=IF(C{r_3c_start+7}=0,"PASS","FAIL")', _FMT_INT),
        ("ID 1372 & ID 1626 Positive", f"=MIN(SUMIF($A${r_3d_start}:$A${r_3d_end},1372,{rng_p_s8p}),SUMIF($A${r_3d_start}:$A${r_3d_end},1626,{rng_p_s8p}))", f"=MIN(SUMIF($A${r_3d_start}:$A${r_3d_end},1372,{rng_p_s8h}),SUMIF($A${r_3d_start}:$A${r_3d_end},1626,{rng_p_s8h}))", "> 0.0", "> 0.0", f'=IF(B{r_3c_start+8}>0,"PASS","FAIL")', f'=IF(C{r_3c_start+8}>0,"PASS","FAIL")', _FMT_DEC),
    ]
    for idx, (lbl, v_p, v_h, b_p, b_h, st_p, st_h, fmt) in enumerate(c_rows):
        r = r_3c_start + idx
        ws.cell(r, 1, lbl)
        ws.cell(r, 2, v_p)
        ws.cell(r, 3, v_h)
        ws.cell(r, 4, b_p)
        ws.cell(r, 5, b_h)
        ws.cell(r, 6, st_p)
        ws.cell(r, 7, st_h)
        for c_i, f_i in enumerate((None, fmt, fmt, None, None, None, None), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, f_i, align="center" if c_i >= 6 else ("left" if c_i in (1, 4, 5) else "right"), highlight=True)

    # 3D: Complete 596 Test rows
    ws.cell(r_3d_sec, 1, "3D. Complete 596-Row Test Submission Matrix (Basis for Dynamic Compliance Formulas)").font = _SECTION_FONT
    _style_header_row(
        ws,
        r_3d_hdr,
        ["id", "venue", "sub_venue", "auth_missing", "non_paper_header", "Prio_064833", "Prio_S6_Hedge", "Prio_S8_Primary", "Prio_S8_Hedge", "Kept_064833", "Kept_S6_Hedge", "Kept_S8_Primary", "Kept_S8_Hedge", "clean_title"],
    )
    for idx, rec in enumerate(merged.itertuples(index=False)):
        r = r_3d_start + idx
        ws.cell(r, 1, int(rec.id))
        ws.cell(r, 2, str(rec.venue))
        ws.cell(r, 3, str(rec.sub_venue))
        ws.cell(r, 4, int(rec.is_author_missing))
        ws.cell(r, 5, int(rec.is_non_paper_header))
        ws.cell(r, 6, float(rec.prio_base))
        ws.cell(r, 7, float(rec.prio_s6_hdg))
        ws.cell(r, 8, float(rec.prio_s8_prim))
        ws.cell(r, 9, float(rec.prio_s8_hdg))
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


def _build_subvenue_lift_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s8: dict[str, Any]) -> None:
    ws = wb.create_sheet("Subvenue_LicCav_Lift")
    ws.views.sheetView[0].showGridLines = True

    s8_dir = Path(s8["artifacts_s8_dir"])
    s7_dir = Path(s8["artifacts_s7_dir"])
    es = json.loads((s8_dir / "ensemble_summary.json").read_text(encoding="utf-8"))
    g7 = json.loads((s7_dir / "gate7_summary.json").read_text(encoding="utf-8"))
    vs = json.loads((Path(s8["models_s8_dir"]) / "venue_specialist_routed_v4.json").read_text(encoding="utf-8"))
    lb_df = pd.read_csv(s8_dir / "leaderboard_session8.csv")

    ws["A1"] = "Session 8 Subvenue AUC Progression (lics_main, cav_main, kr_main, lpnmr_main)"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = "Tracks progression from S6 Primary -> S7 Best Encoder -> S8 Venue Specialist v4 -> S8 Primary & Hedge."
    ws["A2"].font = _NOTE_FONT

    ws["A4"] = "4A. Subvenue AUC Progression & Dynamic Lift vs. Session 6 Primary"
    ws["A4"].font = _SECTION_FONT
    _style_header_row(
        ws,
        5,
        [
            "Subvenue Slice",
            "N (id>=713)",
            "S6 Primary AUC",
            "S7 Best Enc (BGE-v3)",
            "S8 Venue Spec v4",
            "S8 Primary",
            "S8 Hedge",
            "Lift S7 vs S6",
            "Lift Spec vs S6",
            "Lift S8P vs S6",
            "Lift S8H vs S6",
        ],
    )
    s6_sv = g7["s6_primary_reference"]["subvenue_auc"]
    s7_best = max(g7["encoder_leaderboard_s7"], key=lambda r: float(r["l1"]["mean_298"]))["subvenue_auc_l1"]
    vs_sv = {
        "lics_main": float(vs["params"]["lics_main"]),
        "cav_main": float(vs["params"]["cav_main"]),
        "kr_main": float(vs["params"]["kr_main"]),
        "lpnmr_main": float(vs["params"]["lpnmr_main"]),
        "overall": float(vs["metrics_l1"]["binary_auc"]),
    }
    s8p_sv = es["canonical_subvenue_aucs"]["primary"]
    s8h_sv = es["canonical_subvenue_aucs"]["hedge"]

    slices = [
        ("lics_main", 579),
        ("cav_main", 573),
        ("kr_main", 371),
        ("lpnmr_main", 110),
        ("overall", 1781),
    ]
    for idx, (sv, n_rows) in enumerate(slices):
        r = 6 + idx
        ws.cell(r, 1, sv)
        ws.cell(r, 2, n_rows)
        ws.cell(r, 3, float(s6_sv[sv]))
        ws.cell(r, 4, float(s7_best[sv]))
        ws.cell(r, 5, float(vs_sv[sv]))
        ws.cell(r, 6, float(s8p_sv[sv]))
        ws.cell(r, 7, float(s8h_sv[sv]))
        ws.cell(r, 8, f"=D{r}-C{r}")
        ws.cell(r, 9, f"=E{r}-C{r}")
        ws.cell(r, 10, f"=F{r}-C{r}")
        ws.cell(r, 11, f"=G{r}-C{r}")
        for c_i, fmt in enumerate((None, _FMT_INT, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DELTA, _FMT_DELTA, _FMT_DELTA, _FMT_DELTA), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i == 1 else "right", highlight=(sv in ("lics_main", "cav_main")))

    # 4B: Full Per-Model Subvenue AUC Breakdown
    r_4b_sec = 13
    ws.cell(r_4b_sec, 1, "4B. Per-Model Subvenue AUC Breakdown (All Session 8 Leaderboard Entries)").font = _SECTION_FONT
    r_4b_hdr = r_4b_sec + 1
    _style_header_row(
        ws,
        r_4b_hdr,
        ["Model Name", "Family", "In_Pool", "Overall AUC", "lics_main AUC", "cav_main AUC", "kr_main AUC", "lpnmr_main AUC", "lics - S6", "cav - S6"],
    )
    r_4b_start = r_4b_hdr + 1
    lb_sorted = lb_df.sort_values("lics_main", ascending=False).reset_index(drop=True)
    for idx, row in lb_sorted.iterrows():
        r = r_4b_start + idx
        ws.cell(r, 1, str(row["name"]))
        ws.cell(r, 2, str(row["family"]))
        ws.cell(r, 3, 1 if bool(row["in_winning_pool"]) else 0)
        ws.cell(r, 4, float(row["l1_auc"]))
        ws.cell(r, 5, float(row["lics_main"]))
        ws.cell(r, 6, float(row["cav_main"]))
        ws.cell(r, 7, float(row["kr_main"]))
        ws.cell(r, 8, float(row["lpnmr_main"]))
        ws.cell(r, 9, f"=E{r}-$C$6")
        ws.cell(r, 10, f"=F{r}-$C$7")
        for c_i, fmt in enumerate((None, None, _FMT_INT, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DELTA, _FMT_DELTA), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i <= 2 else "right", highlight=(str(row["family"]) in ("ensemble_s8", "venue_specialists_v4")))

    r_4b_end = r_4b_start + len(lb_sorted) - 1
    r_4b_max = r_4b_end + 1
    ws.cell(r_4b_max, 1, "MAX ACROSS ALL MODELS")
    ws.cell(r_4b_max, 2, "peak")
    ws.cell(r_4b_max, 3, f"=SUM(C{r_4b_start}:C{r_4b_end})")
    for c_i in range(4, 11):
        cl = get_column_letter(c_i)
        ws.cell(r_4b_max, c_i, f"=MAX({cl}{r_4b_start}:{cl}{r_4b_end})")
    for c_i, fmt in enumerate((None, None, _FMT_INT, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DELTA, _FMT_DELTA), start=1):
        _style_data_cell(ws.cell(r_4b_max, c_i), 0, fmt, align="left" if c_i <= 2 else "right", is_total=True)

    _autofit_columns(ws)


def _build_oof_error_analysis_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s8: dict[str, Any]) -> None:
    ws = wb.create_sheet("OOF_Error_Analysis_S8")
    ws.views.sheetView[0].showGridLines = True

    raw = dict(s8.get("raw", {}) or {})
    s8_dir = Path(s8["artifacts_s8_dir"])
    s6_dir = _resolve_path(cfg, raw, "artifacts_s6_dir", "artifacts/session6")
    err_df = pd.read_csv(s8_dir / "oof_error_analysis.csv")

    ws["A1"] = "Session 8 Out-Of-Fold Error Analysis & S6-vs-S8 Error Reductions (id >= 713, n=1,781)"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = "Source: artifacts/session8/oof_error_analysis.csv & oof_and_test_predictions.npz vs. Session 6"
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
            fmts = (None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC5, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_PP, _FMT_PP)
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
            fmts_t = (None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC5, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_PP, _FMT_PP)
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

    # 5D: Top 25 FP & Top 25 FN in S8 + COUNTIF/AVERAGEIF summary
    r_5d_sec = r_after_5c + 2
    ws.cell(r_5d_sec, 1, "5D. Top 25 S8 Confident False Positives & Top 25 False Negatives (id >= 713)").font = _SECTION_FONT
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
    r_5d_fp = r_5d_end + 1
    r_5d_fn = r_5d_end + 2
    for rr, etype, desc in (
        (r_5d_fp, "FP_y1_high_score", "FP SUMMARY (COUNTIF / AVERAGEIF)"),
        (r_5d_fn, "FN_y45_missed", "FN SUMMARY (COUNTIF / AVERAGEIF)"),
    ):
        ws.cell(rr, 1, desc)
        ws.cell(rr, 2, f'=COUNTIF($A${r_5d_start}:$A${r_5d_end}, "{etype}")')
        ws.cell(rr, 3, f'=COUNTIFS($A${r_5d_start}:$A${r_5d_end}, "{etype}", $C${r_5d_start}:$C${r_5d_end}, "lics")')
        ws.cell(rr, 4, f'=COUNTIFS($A${r_5d_start}:$A${r_5d_end}, "{etype}", $C${r_5d_start}:$C${r_5d_end}, "cav")')
        ws.cell(rr, 5, f'=SUMIF($A${r_5d_start}:$A${r_5d_end}, "{etype}", $E${r_5d_start}:$E${r_5d_end})')
        ws.cell(rr, 6, f'=AVERAGEIF($A${r_5d_start}:$A${r_5d_end}, "{etype}", $F${r_5d_start}:$F${r_5d_end})')
        ws.cell(rr, 7, f'=AVERAGEIF($A${r_5d_start}:$A${r_5d_end}, "{etype}", $G${r_5d_start}:$G${r_5d_end})')
        ws.cell(rr, 8, f'=AVERAGEIF($A${r_5d_start}:$A${r_5d_end}, "{etype}", $H${r_5d_start}:$H${r_5d_end})')
        ws.cell(rr, 9, f'=AVERAGEIF($A${r_5d_start}:$A${r_5d_end}, "{etype}", $I${r_5d_start}:$I${r_5d_end})')
        ws.cell(rr, 10, f'=AVERAGEIF($A${r_5d_start}:$A${r_5d_end}, "{etype}", $J${r_5d_start}:$J${r_5d_end})')
        ws.cell(rr, 11, f'=AVERAGEIF($A${r_5d_start}:$A${r_5d_end}, "{etype}", $K${r_5d_start}:$K${r_5d_end})')
        ws.cell(rr, 12, "Cols B/C/D = total / lics / cav count; F..K = AVERAGEIF")
        for c_i, fmt in enumerate((None, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_DEC2, _FMT_DEC, _FMT_DEC, _FMT_PCT, _FMT_DEC, _FMT_DEC, None), start=1):
            _style_data_cell(ws.cell(rr, c_i), 0, fmt, align="left" if c_i in (1, 12) else "right", is_total=True)

    # 5E: S6 Fixed vs S8 & S8 Rescued FN rows (from oof_and_test_predictions.npz)
    s6_npz = np.load(s6_dir / "oof_and_test_predictions.npz", allow_pickle=False)
    s8_npz = np.load(s8_dir / "oof_and_test_predictions.npz", allow_pickle=False)
    tr_clean = pd.read_parquet(Path(s8["artifacts_dir"]) / "train_clean.parquet")
    doi_tr = pd.read_parquet(Path(s8["artifacts_dir"]) / "doi_forensics_train.parquet")
    tr_clean["sub_venue"] = doi_tr["sub_venue"].astype(str)
    tr_ge = tr_clean[tr_clean["id"].to_numpy(dtype=np.int64) >= int(s8["id_threshold"])].reset_index(drop=True)

    comp = pd.DataFrame({
        "id": s8_npz["ids_ge"],
        "venue": tr_ge["venue"].astype(str).to_numpy(),
        "sub_venue": tr_ge["sub_venue"].astype(str).to_numpy(),
        "y_true": s8_npz["y_ge"],
        "s6_prio": s6_npz["nested_oof_prios_primary"],
        "s8_prio": s8_npz["nested_oof_prios_primary"],
        "title": tr_ge["clean_title"].astype(str).to_numpy(),
    })
    fp_fixed = comp[(comp["y_true"] == 1) & (comp["s6_prio"] > 0.0) & (comp["s8_prio"] == 0.0)].sort_values("s6_prio", ascending=False).head(15).copy()
    fp_fixed["change_type"] = "S6_FP_FIXED_BY_S8"
    fn_rescued = comp[(comp["y_true"] >= 3) & (comp["s6_prio"] == 0.0) & (comp["s8_prio"] > 0.0)].sort_values(["y_true", "s8_prio"], ascending=[False, False]).head(12).copy()
    fn_rescued["change_type"] = "S6_FN_RESCUED_BY_S8"
    chg_df = pd.concat([fp_fixed, fn_rescued], ignore_index=True)

    r_5e_sec = r_5d_fn + 2
    ws.cell(r_5e_sec, 1, "5E. Session 6 vs. Session 8 OOF Error Reductions (FPs Dropped & FNs Rescued)").font = _SECTION_FONT
    r_5e_hdr = r_5e_sec + 1
    _style_header_row(
        ws,
        r_5e_hdr,
        ["Change Type", "id", "venue", "sub_venue", "y_true", "S6 Priority", "S8 Priority", "S8 - S6 Prio", "Title"],
    )
    r_5e_start = r_5e_hdr + 1
    for idx, rec in enumerate(chg_df.itertuples(index=False)):
        r = r_5e_start + idx
        ws.cell(r, 1, str(rec.change_type))
        ws.cell(r, 2, int(rec.id))
        ws.cell(r, 3, str(rec.venue))
        ws.cell(r, 4, str(rec.sub_venue))
        ws.cell(r, 5, int(rec.y_true))
        ws.cell(r, 6, float(rec.s6_prio))
        ws.cell(r, 7, float(rec.s8_prio))
        ws.cell(r, 8, f"=G{r}-F{r}")
        ws.cell(r, 9, str(rec.title)[:95])
        for c_i, fmt in enumerate((None, _FMT_INT, None, None, _FMT_INT, _FMT_DEC, _FMT_DEC, _FMT_DELTA, None), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i in (1, 3, 4, 9) else "right", highlight=(str(rec.change_type) == "S6_FN_RESCUED_BY_S8"))

    r_5e_end = r_5e_start + len(chg_df) - 1
    r_5e_tot = r_5e_end + 1
    ws.cell(r_5e_tot, 1, "REDUCTION SUMMARY")
    ws.cell(r_5e_tot, 2, f'=COUNTIF($A${r_5e_start}:$A${r_5e_end}, "S6_FP_FIXED_BY_S8")')
    ws.cell(r_5e_tot, 3, f'=COUNTIF($A${r_5e_start}:$A${r_5e_end}, "S6_FN_RESCUED_BY_S8")')
    ws.cell(r_5e_tot, 4, "counts")
    ws.cell(r_5e_tot, 5, f"=AVERAGE(E{r_5e_start}:E{r_5e_end})")
    ws.cell(r_5e_tot, 6, f'=AVERAGEIF($A${r_5e_start}:$A${r_5e_end}, "S6_FP_FIXED_BY_S8", $F${r_5e_start}:$F${r_5e_end})')
    ws.cell(r_5e_tot, 7, f'=AVERAGEIF($A${r_5e_start}:$A${r_5e_end}, "S6_FN_RESCUED_BY_S8", $G${r_5e_start}:$G${r_5e_end})')
    ws.cell(r_5e_tot, 8, f"=AVERAGE(H{r_5e_start}:H{r_5e_end})")
    ws.cell(r_5e_tot, 9, "Col B=FPs dropped (top 15 of 36), Col C=FNs rescued (12), Col F/G=avg S6 FP/S8 FN prio")
    for c_i, fmt in enumerate((None, _FMT_INT, _FMT_INT, None, _FMT_DEC2, _FMT_DEC, _FMT_DEC, _FMT_DELTA, None), start=1):
        _style_data_cell(ws.cell(r_5e_tot, c_i), 0, fmt, align="left" if c_i in (1, 4, 9) else "right", is_total=True)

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
        with tempfile.TemporaryDirectory(prefix="xlsx_recalc_s8_") as tmp_dir:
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


def generate_session8_audit_workbook(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session8.yaml",
    output_path: Path | None = None,
    recalculate: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Build, save, and LibreOffice-recalculate the Session 8 5-tab audit workbook."""
    eff_cfg = cfg or load_config(config_path)
    eff_cfg.ensure_output_dirs()
    s8 = load_session8_settings(eff_cfg, config_path=config_path)
    raw = dict(s8.get("raw", {}) or {})
    default_out = Path(raw.get("audit_xlsx_s8", eff_cfg.reports_tables_dir / "session8_final_experiments_and_error_analysis.xlsx"))
    if not default_out.is_absolute():
        default_out = eff_cfg.project_root / default_out

    out_path = output_path or default_out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()
    default_ws = wb.active
    _build_executive_tab(wb, eff_cfg, s8)
    _build_leaderboard_tab(wb, eff_cfg, s8)
    _build_priorshift_and_dualslot_tab(wb, eff_cfg, s8)
    _build_subvenue_lift_tab(wb, eff_cfg, s8)
    _build_oof_error_analysis_tab(wb, eff_cfg, s8)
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
        raise RuntimeError(f"Session 8 XLSX formula audit failed: {audit_info}")
    return out_path, audit_info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Session 8 Audit XLSX.")
    parser.add_argument("--config", type=str, default="configs/session8.yaml", help="YAML config path.")
    parser.add_argument("--output", type=str, default=None, help="Output .xlsx path.")
    parser.add_argument("--no-recalc", action="store_true", help="Skip LibreOffice recalculation.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    out_path, info = generate_session8_audit_workbook(
        cfg=cfg,
        config_path=args.config,
        output_path=Path(args.output) if args.output else None,
        recalculate=not args.no_recalc,
    )
    print(f"Saved Session 8 audit workbook: {out_path}")
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
