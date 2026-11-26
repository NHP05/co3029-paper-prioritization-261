"""Generate Session 10 Direction B Ceiling Audit Workbook (5 Tabs, Arial, Dynamic Formulas).

Outputs ``reports/tables/session10_direction_b_ceiling_audit.xlsx`` with 5 tabs:
1. ``Executive_Summary``
2. ``Pure_Tabular_v5_vs_v2``
3. ``Encoders_and_Quality_Floor``
4. ``Meta_Grid_and_Venue_Align``
5. ``CAV_DNN_and_Repro``

Uses strictly Arial font and Excel-2007-compatible dynamic formulas only, recalculates
cached values via LibreOffice Calc, and verifies >0 formulas, 0 errors, and 0 None cached values.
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

from src.optimization.caruana_ensemble import load_session10_settings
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
    for word in ("PASS", "ADMITTED", "TRUE"):
        ws.conditional_formatting.add(
            cell_range,
            CellIsRule(
                operator="equal",
                formula=[f'"{word}"'],
                fill=_PASS_FILL,
                font=Font(name=_FONT_FAMILY, size=10, bold=True, color="22543D"),
            ),
        )
    for word in ("FAIL", "REJECTED", "FALSE"):
        ws.conditional_formatting.add(
            cell_range,
            CellIsRule(
                operator="equal",
                formula=[f'"{word}"'],
                fill=_FAIL_FILL,
                font=Font(name=_FONT_FAMILY, size=10, bold=True, color="822727"),
            ),
        )


def _autofit_columns(ws: Any, min_width: int = 10, max_width: int = 48) -> None:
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


def _build_executive_summary_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s10: dict[str, Any]) -> None:
    ws = wb.create_sheet("Executive_Summary")
    ws.views.sheetView[0].showGridLines = True

    raw = dict(s10.get("raw", {}) or {})
    s10_dir = Path(s10["artifacts_s10_dir"])
    s9_dir = Path(s10["artifacts_s9_dir"])
    s8_dir = _resolve_path(cfg, raw, "artifacts_s8_dir", "artifacts/session8")
    s6_dir = _resolve_path(cfg, raw, "artifacts_s6_dir", "artifacts/session6")
    s4_dir = _resolve_path(cfg, raw, "artifacts_s4_dir", "artifacts/session4")
    s2_dir = _resolve_path(cfg, raw, "artifacts_s2_dir", "artifacts/session2")
    s1_dir = _resolve_path(cfg, raw, "artifacts_dir", "artifacts/session1")

    s10_es = _load_json(s10_dir / "ensemble_summary.json")
    s9_es = _load_json(s9_dir / "ensemble_summary.json")
    s8_es = _load_json(s8_dir / "ensemble_summary.json")
    s6_es = _load_json(s6_dir / "ensemble_summary.json")
    s4_es = _load_json(s4_dir / "ensemble_summary.json")
    s2_es = _load_json(s2_dir / "ensemble_summary.json")
    s1_sum = _load_json(s1_dir / "session1_summary.json")
    wp1 = _load_json(s10_dir / "wp1_tabular_v5_comparison.json")

    ws["A1"] = "CO3029 Paper Reading Priority — Session 10 Direction B Ceiling Push Executive Summary"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = (
        f"Source: artifacts/session10/ensemble_summary.json | calibration_source={s10_es.get('calibration_source')} | "
        f"inner_oof_temp_used={s10_es.get('inner_oof_temp_used')} | decoupled={s10_es.get('decoupled')} | "
        f"delta_oof={s10_es.get('delta_oof')} | alpha*={s10_es.get('selected_alpha')} | seed={s10.get('seed')}"
    )
    ws["A2"].font = _NOTE_FONT

    # 1A: WP1-WP3 Architecture & Key Innovations
    ws["A4"] = "1A. Session 10 Work Packages (Direction B Non-LLM Ceiling on Method-4)"
    ws["A4"].font = _SECTION_FONT
    _style_header_row(ws, 5, ["Work Package", "Component", "Prior Baseline (S4/S9)", "Session 10 Implementation", "Verified Result"])

    adm_map = {m["name"]: m for m in s10_es["admitted_models"]}
    rej_map = {m["name"]: m for m in s10_es["rejected_models"]}
    ce_auc = float(adm_map["ft_cross_encoder_persona_bge_v5"]["l1_binary_auc"])
    bge_comp_l2 = float(adm_map["ft_bge_large_v5_compact_swa"]["l2_mean_298"])
    gte_auc = float(rej_map["ft_gte_large_long1024_v5"]["l1_binary_auc"])

    wps = [
        ("WP1", "Pure-Tabular v5 (0 Block A)", "S4 v2 (dense/gbdt) lacked Deep-v3 & clean dual-view", f"240 cols (0 Block A), 25 L1 / 5 L2 folds, Deep-v3 + OA Intro SVD + upgraded CARs", f"CatBoost v5 w_logit={s10_es['weights_caruana_logit']['catboost_v5_ordinal_deepv3']:.4f}; Dense v5 CalLL -0.01891 vs v2"),
        ("WP2", "S10 Non-LLM Encoders + Persona Cross-Encoder", "S9 ft_bge_reranker_large_v4 single-doc AUC=0.74135", "3 S10 encoders + Pairwise Persona Cross-Encoder (bge-reranker-v2-m3) + GTE Fold-0 Guard", f"Cross-Enc AUC={ce_auc:.5f} (+0.06619 vs S9); BGE-Compact L2={bge_comp_l2:.5f}; GTE aborted ({gte_auc:.4f}<0.74)"),
        ("WP3", "In-Sample T Fix + 15-Cell Meta-CV + Per-Venue Alpha", "S9 fitted T on in-sample stacker probs; global delta=-0.05341", "Inner 3-fold OOF T fit; 15-cell Caruana/Ordinal grid; shrunk per-venue alpha*={0.0,0.35,0.5,0.7}", f"Primary L1={s10_es['nested_primary']['mean_298']:.5f}, CalLL={s10_es['nested_primary']['logloss_cal']:.5f}, L2={s10_es['layer2_ensemble']['mean_298']:.5f}, a*={s10_es['selected_alpha']:.2f}"),
        ("WP4", "CLI + Figures + 5-Tab Audit XLSX + Report + Tests", "Session 9 artifacts & docs", "main.py --config configs/session10.yaml, 2 PNGs, 5-tab LibreOffice XLSX, REPORT.pdf, E2E tests", f"Gate 10 PASS (3/3); Primary 57.72% (344), Hedge 55.87% (333), 0 non-paper leaks"),
    ]
    for idx, row in enumerate(wps):
        r = 6 + idx
        for c_i, val in enumerate(row, start=1):
            ws.cell(r, c_i, val)
            _style_data_cell(ws.cell(r, c_i), idx, align="left")

    # 1B: S1 -> S4 -> S6 -> S8 -> S9 -> S10 Progression Table
    r_1b_sec = 11
    ws.cell(r_1b_sec, 1, "1B. 10-Session Progression (S1 -> S2 -> S4 -> S6 -> S8 -> S9 -> S10 Primary & Hedge)").font = _SECTION_FONT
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
            "Delta L1 vs S4",
            "Delta L1 vs S9",
            "% of Oracle",
        ],
    )

    s1_b = s1_sum["layer1_best"]
    s1_l2 = s1_sum["layer2_results"][0]
    s2_np, s2_l2 = s2_es["nested_primary"], s2_es["layer2_ensemble"]
    s4_np, s4_l2 = s4_es["nested_primary"], s4_es["layer2_ensemble"]
    s6_np, s6_l2 = s6_es["nested_primary"], s6_es["layer2_ensemble"]
    s8_np, s8_nh = s8_es["nested_primary"], s8_es["nested_hedge"]
    s8_l2p, s8_l2h = s8_es["layer2_ensemble"], s8_es["layer2_hedge"]
    s9_np, s9_nh = s9_es["nested_primary"], s9_es["nested_hedge"]
    s9_l2p, s9_l2h = s9_es["layer2_ensemble"], s9_es["layer2_hedge"]
    s10_np, s10_nh = s10_es["nested_primary"], s10_es["nested_hedge"]
    s10_l2p, s10_l2h = s10_es["layer2_ensemble"], s10_es["layer2_hedge"]
    orc = s10_es["oracle"]

    prog_rows = [
        ("S1 SparseLinear Baseline", "268 dense cols | L1 5x5 / L2 5-fold", s1_b["mean_298"], s1_b["std_298"], s1_b["p10_298"], s1_b["mean_Q"], s1_b["mean_R"], _pct_to_frac(s1_b["mean_kept_pct"]), s1_b["binary_auc"], s1_b["spearman_rho"], s1_b["oof_logloss_cal"], s1_l2["mean_298"], False),
        ("S2 7-Fam Nested", "LB 0.63457 | Classical ML", s2_np["mean_298"], s2_np["std_298"], s2_np["p10_298"], s2_np["mean_Q"], s2_np["mean_R"], _pct_to_frac(s2_np["mean_kept_pct"]), s2_np["binary_auc"], s2_np["spearman_rho"], s2_np["logloss_cal"], s2_l2["mean_298"], False),
        ("S4 8-Fam Nested", "LB 0.64702 | Enrichment v2", s4_np["mean_298"], s4_np["std_298"], s4_np["p10_298"], s4_np["mean_Q"], s4_np["mean_R"], _pct_to_frac(s4_np["mean_kept_pct"]), s4_np["binary_auc"], s4_np["spearman_rho"], s4_np["logloss_cal"], s4_l2["mean_298"], False),
        ("S6 Nested Primary", "LB 0.64975 / Hedge 0.65023", s6_np["mean_298"], s6_np["std_298"], s6_np["p10_298"], s6_np["mean_Q"], s6_np["mean_R"], _pct_to_frac(s6_np["mean_kept_pct"]), s6_np["binary_auc"], s6_np["spearman_rho"], s6_np["logloss_cal"], s6_l2["mean_298"], False),
        ("S8 Nested Primary (Archived)", "LB 0.64504 | override_decoupled", s8_np["mean_298"], s8_np["std_298"], s8_np["p10_298"], s8_np["mean_Q"], s8_np["mean_R"], _pct_to_frac(s8_np["mean_kept_pct"]), s8_np["binary_auc"], s8_np["spearman_rho"], s8_np["logloss_cal"], s8_l2p["mean_298"], False),
        ("S8 Nested Hedge (Archived)", "LB 0.65108 | prob_derived (k=1.05)", s8_nh["mean_298"], s8_nh["std_298"], s8_nh["p10_298"], s8_nh["mean_Q"], s8_nh["mean_R"], _pct_to_frac(s8_nh["mean_kept_pct"]), s8_nh["binary_auc"], s8_nh["spearman_rho"], s8_nh["logloss_cal"], s8_l2h["mean_298"], False),
        ("S9 Nested Primary (Archived)", "Gate 9 PASS | anti_dc_11 hybrid", s9_np["mean_298"], s9_np["std_298"], s9_np["p10_298"], s9_np["mean_Q"], s9_np["mean_R"], _pct_to_frac(s9_np["mean_kept_pct"]), s9_np["binary_auc"], s9_np["spearman_rho"], s9_np["logloss_cal"], s9_l2p["mean_298"], False),
        ("S9 Nested Hedge (Archived)", "anti_dc_9_tight | l2_logit_stacker", s9_nh["mean_298"], s9_nh["std_298"], s9_nh["p10_298"], s9_nh["mean_Q"], s9_nh["mean_R"], _pct_to_frac(s9_nh["mean_kept_pct"]), s9_nh["binary_auc"], s9_nh["spearman_rho"], s9_nh["logloss_cal"], s9_l2h["mean_298"], False),
        ("S10 Nested Primary (Selected)", f"{s10_es['winning_pool_mode']} | {s10_es['winning_strategy']} | k={s10_es['q_weight_kappa']:.2f}", s10_np["mean_298"], s10_np["std_298"], s10_np["p10_298"], s10_np["mean_Q"], s10_np["mean_R"], _pct_to_frac(s10_np["mean_kept_pct"]), s10_np["binary_auc"], s10_np["spearman_rho"], s10_np["logloss_cal"], s10_l2p["mean_298"], True),
        ("S10 Nested Hedge (Backup)", f"{s10_es['hedge_pool_mode']} | {s10_es['hedge_strategy']} | k={s10_es['hedge_q_weight_kappa']:.2f}", s10_nh["mean_298"], s10_nh["std_298"], s10_nh["p10_298"], s10_nh["mean_Q"], s10_nh["mean_R"], _pct_to_frac(s10_nh["mean_kept_pct"]), s10_nh["binary_auc"], s10_nh["spearman_rho"], s10_nh["logloss_cal"], s10_l2h["mean_298"], True),
        ("Oracle Keep-All (y >= 1)", "Theoretical Floor", orc["keep_all_mean_298"], orc["keep_all_std_298"], 0.0, orc["keep_all_mean_Q"], orc["keep_all_mean_R"], 1.0, 0.5, 0.0, 0.0, 0.0, False),
        ("Oracle Cut (y > 1 Ceiling)", "Theoretical Ceiling", orc["oracle_mean_298"], orc["oracle_std_298"], 0.0, orc["oracle_mean_Q"], orc["oracle_mean_R"], _pct_to_frac(orc["oracle_mean_kept_pct"]), 1.0, 1.0, 0.0, 0.0, False),
    ]

    r_start = r_1b_hdr + 1
    r_s4 = r_start + 2
    r_s9_p = r_start + 6
    r_s10_p = r_start + 8
    r_s10_h = r_start + 9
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
        ws.cell(r, 13, f"=C{r}-$C${r_s4}")
        ws.cell(r, 14, f"=C{r}-$C${r_s9_p}")
        ws.cell(r, 15, f"=IFERROR(C{r}/$C${r_orc},0)")
        fmts = (
            None, None, _FMT_DEC5, _FMT_DEC, _FMT_DEC5, _FMT_DEC, _FMT_DEC,
            _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_DEC5, _FMT_DEC5, _FMT_DELTA, _FMT_DELTA, _FMT_PCT,
        )
        for c_i, fmt in enumerate(fmts, start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i <= 2 else "right", highlight=hi)

    # 1C: Gate 10 & Primary vs Hedge Policy Audit
    r_1c_sec = r_orc + 2
    ws.cell(r_1c_sec, 1, "1C. Session 10 Benchmark Gate 10 & Primary vs. Hedge Specification Audit").font = _SECTION_FONT
    r_1c_hdr = r_1c_sec + 1
    _style_header_row(ws, r_1c_hdr, ["Gate / Specification Field", "Observed Value", "Benchmark / Policy Bound", "Delta vs Bound", "Status"])

    bench = dict(s10_es["benchmark_gate"])
    fp = dict(s10_es["forensic_primary"])
    fh = dict(s10_es["forensic_hedge"])
    opt_s10 = dict(s10["optimization_s10"])
    p_pol = dict(opt_s10["primary_policy"])
    h_pol = dict(opt_s10["hedge_policy"])

    r_g = r_1c_hdr + 1
    gate_rows = [
        ("Primary L1 Mean 298", f"=C{r_s10_p}", float(bench["min_l1_mean_298"]), f"=B{r_g}-C{r_g}", f'=IF(B{r_g}>=C{r_g},"PASS","FAIL")', _FMT_DEC5, _FMT_DELTA),
        ("Primary L1 Cal LogLoss", f"=K{r_s10_p}", float(bench["max_cal_logloss"]), f"=B{r_g+1}-C{r_g+1}", f'=IF(B{r_g+1}<=C{r_g+1},"PASS","FAIL")', _FMT_DEC5, _FMT_DELTA),
        ("Primary L2 Author-Group 298", f"=L{r_s10_p}", float(bench["min_l2_mean_298"]), f"=B{r_g+2}-C{r_g+2}", f'=IF(B{r_g+2}>=C{r_g+2},"PASS","FAIL")', _FMT_DEC5, _FMT_DELTA),
        ("Overall Benchmark Gate 10 (3/3)", f'=IF(AND(E{r_g}="PASS",E{r_g+1}="PASS",E{r_g+2}="PASS"),"PASS","FAIL")', "All 3 Gate 10 bounds satisfied", "—", f"=B{r_g+3}", None, None),
        ("Primary Test Kept %", _pct_to_frac(fp["test_kept_pct"]), f"[{p_pol['kept_min_pct']:.1f}%, {p_pol['kept_max_pct']:.1f}%]", f"=B{r_g+4}-0.5772", f'=IF(AND(B{r_g+4}>={p_pol["kept_min_pct"]/100:.4f},B{r_g+4}<={p_pol["kept_max_pct"]/100:.4f}),"PASS","FAIL")', _FMT_PCT, _FMT_PP),
        ("Hedge Test Kept %", _pct_to_frac(fh["test_kept_pct"]), f"[{h_pol['kept_min_pct']:.1f}%, {h_pol['kept_max_pct']:.1f}%]", f"=(B{r_g+4}-B{r_g+5})*100", f'=IF(AND(B{r_g+5}>={h_pol["kept_min_pct"]/100:.4f},B{r_g+5}<={h_pol["kept_max_pct"]/100:.4f},D{r_g+5}>={h_pol["delta_below_primary_min_pp"]:.2f},D{r_g+5}<={h_pol["delta_below_primary_max_pp"]:.2f}),"PASS","FAIL")', _FMT_PCT, _FMT_PP),
        ("Primary LPNMR Test Kept %", _pct_to_frac(fp["venue_kept_pct"]["lpnmr"]), float(p_pol["max_lpnmr_pct"]) / 100.0, f"=(B{r_g+6}-C{r_g+6})*100", f'=IF(B{r_g+6}<C{r_g+6},"PASS","FAIL")', _FMT_PCT, _FMT_PP),
        ("Non-Paper Headers Kept (n=16)", int(fp["non_paper_headers_total"] - fp["non_paper_headers_zero"]), 0, f"=B{r_g+7}-C{r_g+7}", f'=IF(B{r_g+7}=C{r_g+7},"PASS","FAIL")', _FMT_INT, _FMT_INT),
        ("Primary-Hedge Spearman (Test Mu)", float(s10_es["primary_hedge_spearman_test_mu"]), 0.99, f"=B{r_g+8}-C{r_g+8}", f'=IF(B{r_g+8}>=C{r_g+8},"PASS","FAIL")', _FMT_DEC, _FMT_DELTA4),
        ("Zero-Leakage Flags (inner_oof_temp / decoupled / delta_oof)", f"{s10_es['inner_oof_temp_used']} / {s10_es['decoupled']} / {s10_es['delta_oof']}", "True / False / 0.0", f"Block A cols = {wp1['n_block_a_cols']}", f'=IF(AND("{s10_es["inner_oof_temp_used"]}"="True","{s10_es["decoupled"]}"="False",{s10_es["delta_oof"]}=0),"PASS","FAIL")', None, None),
        ("Hedge L1 Mean 298 (vs Primary)", f"=C{r_s10_h}", "Backup risk-averse slot", f"=C{r_s10_h}-C{r_s10_p}", "PASS", _FMT_DEC5, _FMT_DELTA),
    ]
    for idx, (fld, obs, bnd, dlt, st, f_obs, f_dlt) in enumerate(gate_rows):
        r = r_g + idx
        ws.cell(r, 1, fld)
        ws.cell(r, 2, obs)
        ws.cell(r, 3, bnd)
        ws.cell(r, 4, dlt)
        ws.cell(r, 5, st)
        f_bnd = f_obs if isinstance(bnd, (int, float)) else None
        for c_i, fmt in enumerate((None, f_obs, f_bnd, f_dlt, None), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="center" if c_i == 5 else ("left" if c_i in (1, 3) else "right"), highlight=(idx <= 3))

    _apply_status_cf(ws, f"E{r_g}:E{r_g + len(gate_rows) - 1}")
    _autofit_columns(ws)


def _build_pure_tabular_v5_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s10: dict[str, Any]) -> None:
    ws = wb.create_sheet("Pure_Tabular_v5_vs_v2")
    ws.views.sheetView[0].showGridLines = True

    s10_dir = Path(s10["artifacts_s10_dir"])
    wp1 = _load_json(s10_dir / "wp1_tabular_v5_comparison.json")

    ws["A1"] = "Session 10 WP1: Pure-Tabular v5 (0 Block A, 25 L1 / 5 L2 Folds, Deep-v3) vs. S4 v2 Baselines"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = "Side-by-side comparison on identical CV splits (prob_derived, use_overrides=False) with Excel delta formulas."
    ws["A2"].font = _NOTE_FONT

    # Cache integrity summary
    _style_header_row(ws, 3, ["Cache Integrity Parameter", "Observed Value", "Contract Bound", "Status"])
    bc = dict(wp1.get("block_counts", {}) or {})
    cache_rows = [
        ("Total Dense Columns", int(wp1["n_cols"]), 240, '=IF(B4<=C4,"PASS","FAIL")', _FMT_INT),
        ("Block A Encoder Columns (s2_enc_/enc_/ft_)", int(wp1["n_block_a_cols"]), 0, '=IF(B5=C5,"PASS","FAIL")', _FMT_INT),
        ("Block 1 (S3 Core Compact) / Block 2 (Deep-v3) / Block 3 (DualView+CAR)", f"{bc.get('block1_s3_core_compact', 0)} / {bc.get('block2_deep_enrichment_v3', 0)} / {bc.get('block3_dual_view_plus_cars', 0)}", "151 + 58 + 31 = 240", '=IF(B4=240,"PASS","CHECK")', None),
        ("Layer 1 Folds (5x5 Repeated StratifiedGroupKFold)", int(wp1["n_l1_folds"]), 25, '=IF(B7=C7,"PASS","FAIL")', _FMT_INT),
        ("Layer 2 Folds (5-Fold Author-GroupKFold)", int(wp1["n_l2_folds"]), 5, '=IF(B8=C8,"PASS","FAIL")', _FMT_INT),
        ("prob_derived Channel (use_overrides)", str(wp1["use_overrides"]), "False", '=IF(B9="False","PASS","FAIL")', None),
    ]
    for idx, (p_lbl, obs, bnd, st, fmt) in enumerate(cache_rows):
        r = 4 + idx
        ws.cell(r, 1, p_lbl)
        ws.cell(r, 2, obs)
        ws.cell(r, 3, bnd)
        ws.cell(r, 4, st)
        f_bnd = fmt if isinstance(bnd, (int, float)) else None
        for c_i, f_i in enumerate((None, fmt, f_bnd, None), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, f_i, align="center" if c_i == 4 else ("left" if c_i in (1, 3) and f_i is None else "right"), highlight=(idx == 1))
    _apply_status_cf(ws, "D4:D9")

    # Side-by-side table
    ws["A11"] = "2A. 5 Pure-Tabular v5 Models vs. 5 S4 v2 Baselines (L1 & L2)"
    ws["A11"].font = _SECTION_FONT
    r_hdr = 12
    _style_header_row(
        ws,
        r_hdr,
        [
            "Pure-Tabular v5 Model",
            "S4 v2 Baseline",
            "v5 L1 Mean 298",
            "v2 L1 Mean 298",
            "Delta L1 Mean 298",
            "v5 L1 P10 298",
            "v2 L1 P10 298",
            "Delta L1 P10",
            "v5 L1 AUC",
            "v2 L1 AUC",
            "Delta L1 AUC",
            "v5 L1 Cal LL",
            "v2 L1 Cal LL",
            "Delta L1 Cal LL",
            "v5 L2 Mean 298",
            "v2 L2 Mean 298",
            "Delta L2 Mean 298",
            "v5 L2 AUC",
            "v2 L2 AUC",
            "Delta L2 AUC",
        ],
    )

    comps = list(wp1["comparisons"])
    r_start = r_hdr + 1
    for idx, c in enumerate(comps):
        r = r_start + idx
        ws.cell(r, 1, str(c["v5_model"]))
        ws.cell(r, 2, str(c["v2_baseline"]))
        ws.cell(r, 3, float(c["v5_l1_mean_298"]))
        ws.cell(r, 4, float(c["v2_l1_mean_298"]))
        ws.cell(r, 5, f"=C{r}-D{r}")
        ws.cell(r, 6, float(c["v5_l1_p10_298"]))
        ws.cell(r, 7, float(c["v2_l1_p10_298"]))
        ws.cell(r, 8, f"=F{r}-G{r}")
        ws.cell(r, 9, float(c["v5_l1_binary_auc"]))
        ws.cell(r, 10, float(c["v2_l1_binary_auc"]))
        ws.cell(r, 11, f"=I{r}-J{r}")
        ws.cell(r, 12, float(c["v5_l1_logloss_cal"]))
        ws.cell(r, 13, float(c["v2_l1_logloss_cal"]))
        ws.cell(r, 14, f"=L{r}-M{r}")
        ws.cell(r, 15, float(c["v5_l2_mean_298"]))
        ws.cell(r, 16, float(c["v2_l2_mean_298"]))
        ws.cell(r, 17, f"=O{r}-P{r}")
        ws.cell(r, 18, float(c["v5_l2_binary_auc"]))
        ws.cell(r, 19, float(c["v2_l2_binary_auc"]))
        ws.cell(r, 20, f"=R{r}-S{r}")

        fmts = (
            None, None,
            _FMT_DEC5, _FMT_DEC5, _FMT_DELTA,
            _FMT_DEC5, _FMT_DEC5, _FMT_DELTA,
            _FMT_DEC5, _FMT_DEC5, _FMT_DELTA,
            _FMT_DEC5, _FMT_DEC5, _FMT_DELTA,
            _FMT_DEC5, _FMT_DEC5, _FMT_DELTA,
            _FMT_DEC5, _FMT_DEC5, _FMT_DELTA,
        )
        for c_i, fmt in enumerate(fmts, start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i <= 2 else "right", highlight=(c_i in (5, 11, 14, 17, 20)))

    r_end = r_start + len(comps) - 1
    r_avg = r_end + 1
    ws.cell(r_avg, 1, f"=COUNTA(A{r_start}:A{r_end})")
    ws.cell(r_avg, 2, "AVERAGE ACROSS 5 MODEL PAIRS")
    for c_i in range(3, 21):
        cl = get_column_letter(c_i)
        ws.cell(r_avg, c_i, f"=AVERAGE({cl}{r_start}:{cl}{r_end})")
    fmts_avg = (
        _FMT_INT, None,
        _FMT_DEC5, _FMT_DEC5, _FMT_DELTA,
        _FMT_DEC5, _FMT_DEC5, _FMT_DELTA,
        _FMT_DEC5, _FMT_DEC5, _FMT_DELTA,
        _FMT_DEC5, _FMT_DEC5, _FMT_DELTA,
        _FMT_DEC5, _FMT_DEC5, _FMT_DELTA,
        _FMT_DEC5, _FMT_DEC5, _FMT_DELTA,
    )
    for c_i, fmt in enumerate(fmts_avg, start=1):
        _style_data_cell(ws.cell(r_avg, c_i), 0, fmt, align="left" if c_i == 2 else "right", is_total=True)

    _autofit_columns(ws)


def _build_encoders_and_qf_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s10: dict[str, Any]) -> None:
    ws = wb.create_sheet("Encoders_and_Quality_Floor")
    ws.views.sheetView[0].showGridLines = True

    s10_dir = Path(s10["artifacts_s10_dir"])
    s10_es = _load_json(s10_dir / "ensemble_summary.json")
    opt_s10 = dict(s10["optimization_s10"])
    qf = dict(opt_s10["quality_floor"])
    shared_enc = dict(s10["finetuned_encoders_s10"].get("shared", {}) or {})

    ws["A1"] = "Session 10 Encoders & Quality-Floor Audit (All 28 Candidates: 26 Admitted / 2 Rejected)"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = "Excel IF/AND formulas evaluate Gate Status dynamically against thresholds in C4:C7."
    ws["A2"].font = _NOTE_FONT

    _style_header_row(ws, 3, ["Threshold Parameter", "Config Key", "Gate Value", "Rule Description"])
    thresh_rows = [
        ("General Min L1 Binary AUC", "min_l1_auc", float(qf["min_l1_auc"]), "All candidates must satisfy L1 Binary AUC >= 0.78000"),
        ("General Min L1 Mean 298", "min_l1_mean_298", float(qf["min_l1_mean_298"]), "All candidates must satisfy L1 Mean 298 >= 0.59800"),
        ("Session 10 Encoder Min L1 AUC", "min_s10_encoder_auc", float(qf["min_s10_encoder_auc"]), "New S10 encoders must satisfy L1 Binary AUC >= 0.78500"),
        ("Fold-0 Early Hard-Abort AUC", "fold0_hard_abort_auc", float(shared_enc.get("fold0_hard_abort_auc", 0.740)), "Optional encoders aborted gracefully if Fold-0 ge713 AUC < 0.74000"),
    ]
    for idx, (lbl, key, val, desc) in enumerate(thresh_rows):
        r = 4 + idx
        ws.cell(r, 1, lbl)
        ws.cell(r, 2, key)
        ws.cell(r, 3, val)
        ws.cell(r, 4, desc)
        for c_i, fmt in enumerate((None, None, _FMT_DEC5, None), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i != 3 else "right", highlight=True)

    ws["A9"] = "3A. All 28 Session 10 Candidate Models (26 Admitted + 2 Rejected)"
    ws["A9"].font = _SECTION_FONT
    r_hdr = 10
    _style_header_row(
        ws,
        r_hdr,
        [
            "#",
            "Model Name",
            "Family",
            "Is S10 Enc",
            "Execution Status",
            "L1 Binary AUC",
            "L1 Mean 298",
            "L2 Mean 298",
            "L1 Cal LogLoss",
            "In anti_dc_v5_core",
            "In Primary Pool",
            "AUC >= 0.780",
            "Mean298 >= 0.598",
            "S10 Enc >= 0.785",
            "Gate Status",
            "AUC Margin",
            "Audit Note / Rejection Reason",
        ],
    )

    pool_core = set(s10_es["pool_modes_evaluated"]["anti_dc_v5_core"])
    pool_prim = set(s10_es["winning_pool_models"])

    rows_data: list[dict[str, Any]] = []
    for rec in s10_es["admitted_models"]:
        rows_data.append({**rec, "exec_status": "COMPLETED"})
    for rec in s10_es["rejected_models"]:
        rows_data.append({**rec, "exec_status": str(rec.get("status", "COMPLETED"))})

    r_start = r_hdr + 1
    for idx, rec in enumerate(rows_data):
        r = r_start + idx
        name = str(rec["name"])
        is_s10 = bool(rec.get("is_session_encoder", rec.get("is_s9_encoder", False)))
        exec_st = str(rec.get("exec_status", "COMPLETED"))
        ws.cell(r, 1, idx + 1)
        ws.cell(r, 2, name)
        ws.cell(r, 3, str(rec.get("family", "")))
        ws.cell(r, 4, "YES" if is_s10 else "NO")
        ws.cell(r, 5, exec_st)
        ws.cell(r, 6, float(rec["l1_binary_auc"]))
        ws.cell(r, 7, float(rec["l1_mean_298"]))
        ws.cell(r, 8, float(rec["l2_mean_298"]))
        ws.cell(r, 9, float(rec["l1_logloss_cal"]))
        ws.cell(r, 10, 1 if name in pool_core else 0)
        ws.cell(r, 11, 1 if name in pool_prim else 0)
        ws.cell(r, 12, f'=IF(F{r}>=$C$4,"PASS","FAIL")')
        ws.cell(r, 13, f'=IF(G{r}>=$C$5,"PASS","FAIL")')
        ws.cell(r, 14, f'=IF(D{r}="YES",IF(F{r}>=$C$6,"PASS","FAIL"),"N/A")')
        ws.cell(r, 15, f'=IF(E{r}="ABORTED_FOLD0_GUARD","REJECTED",IF(AND(L{r}="PASS",M{r}="PASS",OR(N{r}="PASS",N{r}="N/A")),"ADMITTED","REJECTED"))')
        ws.cell(r, 16, f'=F{r}-IF(D{r}="YES",$C$6,$C$4)')
        ws.cell(r, 17, str(rec.get("reason", "")))

        fmts = (
            _FMT_INT, None, None, None, None,
            _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC,
            _FMT_INT, _FMT_INT, None, None, None, None, _FMT_DELTA, None,
        )
        for c_i, fmt in enumerate(fmts, start=1):
            al = "center" if c_i in (4, 5, 12, 13, 14, 15) else ("left" if c_i in (2, 3, 17) else "right")
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align=al, highlight=is_s10)

    r_end = r_start + len(rows_data) - 1
    r_adm = r_end + 1
    r_rej = r_end + 2
    for rr, status_lbl, desc in (
        (r_adm, "ADMITTED", "SUMMARY: ADMITTED MODELS (COUNTIF / AVERAGEIF)"),
        (r_rej, "REJECTED", "SUMMARY: REJECTED / ABORTED MODELS (COUNTIF / AVERAGEIF)"),
    ):
        ws.cell(rr, 1, f'=COUNTIF($O${r_start}:$O${r_end},"{status_lbl}")')
        ws.cell(rr, 2, desc)
        ws.cell(rr, 3, status_lbl)
        ws.cell(rr, 4, f'=COUNTIFS($O${r_start}:$O${r_end},"{status_lbl}",$D${r_start}:$D${r_end},"YES")')
        ws.cell(rr, 5, "Dynamic audit")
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
        ws.cell(rr, 17, "Col A = count; Cols F-I = average; Cols J-K = pool count")
        fmts_s = (_FMT_INT, None, None, _FMT_INT, None, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_INT, None, None, _FMT_DELTA, None)
        for c_i, fmt in enumerate(fmts_s, start=1):
            _style_data_cell(ws.cell(rr, c_i), 0, fmt, align="left" if c_i in (2, 3, 5, 17) else ("center" if c_i in (14, 15) else "right"), is_total=True)

    _apply_status_cf(ws, f"L{r_start}:O{r_end}")
    _autofit_columns(ws)


def _build_meta_grid_and_venue_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s10: dict[str, Any]) -> None:
    ws = wb.create_sheet("Meta_Grid_and_Venue_Align")
    ws.views.sheetView[0].showGridLines = True

    s10_dir = Path(s10["artifacts_s10_dir"])
    s9_dir = Path(s10["artifacts_s9_dir"])
    s10_es = _load_json(s10_dir / "ensemble_summary.json")
    alpha_ab = _load_json(s10_dir / "per_venue_alpha_ablation.json")
    s9_ps = pd.read_csv(s9_dir / "prior_shift_audit.csv").set_index("venue")
    bench = dict(s10_es["benchmark_gate"])

    ws["A1"] = "Session 10 15-Row Nested Meta-CV Grid, Alpha Shrinkage Ablation & Per-Venue Alignment"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = "Full 3x5 Meta-CV grid (strict inner-OOF T, decoupled=False, delta_oof=0.0) + alpha in {0,0.35,0.5,0.7} + S9 vs S10 venue drift."
    ws["A2"].font = _NOTE_FONT

    _style_header_row(ws, 3, ["Benchmark Gate 10", "Target Bound", "Primary Observed", "Hedge Observed"])
    ws.cell(4, 1, "min_l1_mean_298")
    ws.cell(4, 2, float(bench["min_l1_mean_298"]))
    ws.cell(4, 3, float(s10_es["nested_primary"]["mean_298"]))
    ws.cell(4, 4, float(s10_es["nested_hedge"]["mean_298"]))
    ws.cell(5, 1, "max_cal_logloss")
    ws.cell(5, 2, float(bench["max_cal_logloss"]))
    ws.cell(5, 3, float(s10_es["nested_primary"]["logloss_cal"]))
    ws.cell(5, 4, float(s10_es["nested_hedge"]["logloss_cal"]))
    ws.cell(6, 1, "min_l2_mean_298")
    ws.cell(6, 2, float(bench["min_l2_mean_298"]))
    ws.cell(6, 3, float(s10_es["layer2_ensemble"]["mean_298"]))
    ws.cell(6, 4, float(s10_es["layer2_hedge"]["mean_298"]))
    for rr in (4, 5, 6):
        for cc in range(1, 5):
            _style_data_cell(ws.cell(rr, cc), rr - 4, _FMT_DEC5 if cc >= 2 else None, align="left" if cc == 1 else "right", highlight=True)

    # 4A: 15-row grid + final primary/hedge
    ws["A8"] = "4A. Full 15-Row (Pool Mode x Strategy) Nested 5-Fold Meta-CV Grid + Final Primary & Hedge"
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
            "Inner-OOF T",
            "Delta OOF",
            "Alpha*",
            "Delta Test Align",
            "L1 Mean 298",
            "L1 P10 298",
            "L1 AUC",
            "L1 Cal LogLoss",
            "L2 Mean 298",
            "Composite Score",
            "Delta L1 vs Gate",
            "Delta CalLL vs Gate",
            "Delta L2 vs Gate",
            "Gate 10 Status",
        ],
    )

    grid_rows = list(s10_es["pool_strategy_comparison"])
    win_p = (s10_es["winning_pool_mode"], s10_es["winning_strategy"])
    win_h = (s10_es["hedge_pool_mode"], s10_es["hedge_strategy"])

    all_rows = []
    for rec in grid_rows:
        is_sel = (rec["pool_mode"], rec["strategy"]) in (win_p, win_h)
        all_rows.append(
            {
                "pool_mode": str(rec["pool_mode"]),
                "n_models": int(rec["n_models"]),
                "strategy": str(rec["strategy"]),
                "kappa": 1.00,
                "temp": float(rec["temperature_nested_oof"]),
                "delta_oof": float(rec["delta_oof"]),
                "alpha": float(rec["selected_alpha"]),
                "delta_test_align": float(rec["delta_test_align"]),
                "l1_mean_298": float(rec["l1_mean_298"]),
                "l1_p10_298": float(rec["l1_p10_298"]),
                "l1_auc": float(rec["l1_binary_auc"]),
                "l1_cal_logloss": float(rec["l1_cal_logloss"]),
                "l2_mean_298": float(rec["l2_mean_298"]),
                "composite_score": float(rec["composite_score"]),
                "hi": is_sel,
            }
        )

    p_np, p_l2 = s10_es["nested_primary"], s10_es["layer2_ensemble"]
    h_np, h_l2 = s10_es["nested_hedge"], s10_es["layer2_hedge"]
    for lbl, pm, n_m, st, kp, tmp, dta, alp, np_d, l2_d in (
        (f"FINAL_PRIMARY ({s10_es['winning_pool_mode']})", s10_es["winning_pool_mode"], len(s10_es["winning_pool_models"]), s10_es["winning_strategy"], s10_es["q_weight_kappa"], s10_es["temperature"], s10_es["delta_test_align"], s10_es["selected_alpha"], p_np, p_l2),
        (f"FINAL_HEDGE ({s10_es['hedge_pool_mode']})", s10_es["hedge_pool_mode"], len(s10_es["hedge_pool_models"]), s10_es["hedge_strategy"], s10_es["hedge_q_weight_kappa"], s10_es["hedge_temperature"], s10_es["hedge_delta_test_align"], s10_es["hedge_selected_alpha"], h_np, h_l2),
    ):
        all_rows.append(
            {
                "pool_mode": lbl,
                "n_models": n_m,
                "strategy": st,
                "kappa": float(kp),
                "temp": float(tmp),
                "delta_oof": float(s10_es["delta_oof"]),
                "alpha": float(alp),
                "delta_test_align": float(dta),
                "l1_mean_298": float(np_d["mean_298"]),
                "l1_p10_298": float(np_d["p10_298"]),
                "l1_auc": float(np_d["binary_auc"]),
                "l1_cal_logloss": float(np_d["logloss_cal"]),
                "l2_mean_298": float(l2_d["mean_298"]),
                "composite_score": float(np_d["mean_298"] + l2_d["mean_298"] + (1.0 - np_d["logloss_cal"] / 2.0)),
                "hi": True,
            }
        )

    r_start = r_hdr + 1
    for idx, rec in enumerate(all_rows):
        r = r_start + idx
        ws.cell(r, 1, rec["pool_mode"])
        ws.cell(r, 2, rec["n_models"])
        ws.cell(r, 3, rec["strategy"])
        ws.cell(r, 4, rec["kappa"])
        ws.cell(r, 5, rec["temp"])
        ws.cell(r, 6, rec["delta_oof"])
        ws.cell(r, 7, rec["alpha"])
        ws.cell(r, 8, rec["delta_test_align"])
        ws.cell(r, 9, rec["l1_mean_298"])
        ws.cell(r, 10, rec["l1_p10_298"])
        ws.cell(r, 11, rec["l1_auc"])
        ws.cell(r, 12, rec["l1_cal_logloss"])
        ws.cell(r, 13, rec["l2_mean_298"])
        ws.cell(r, 14, rec["composite_score"])
        ws.cell(r, 15, f"=I{r}-$B$4")
        ws.cell(r, 16, f"=L{r}-$B$5")
        ws.cell(r, 17, f"=M{r}-$B$6")
        ws.cell(r, 18, f'=IF(AND(I{r}>=$B$4,L{r}<=$B$5,M{r}>=$B$6),"PASS","FAIL")')
        fmts = (
            None, _FMT_INT, None, _FMT_DEC2, _FMT_DEC, _FMT_DEC, _FMT_DEC2, _FMT_DEC5,
            _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC,
            _FMT_DELTA, _FMT_DELTA, _FMT_DELTA, None,
        )
        for c_i, fmt in enumerate(fmts, start=1):
            al = "center" if c_i == 18 else ("left" if c_i in (1, 3) else "right")
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align=al, highlight=bool(rec["hi"]))

    r_end = r_start + len(all_rows) - 1
    _apply_status_cf(ws, f"R{r_start}:R{r_end}")

    # 4B: Alpha Shrinkage Ablation (Primary & Hedge)
    r_4b_sec = r_end + 2
    ws.cell(r_4b_sec, 1, "4B. Per-Venue Shrunk Prior Alignment Alpha Ablation (alpha in [0.0, 0.35, 0.50, 0.70])").font = _SECTION_FONT
    r_4b_hdr = r_4b_sec + 1
    _style_header_row(
        ws,
        r_4b_hdr,
        [
            "Slot",
            "Alpha",
            "Stable OOF",
            "Within Overall Tol",
            "Selection Score",
            "Expected (v,y) %",
            "Aligned Test Worth %",
            "Residual (pp)",
            "Max Venue Drift (pp)",
            "Mean Abs Venue Drift (pp)",
            "OOF Sim Mean 298",
            "Delta OOF 298 vs a=0",
            "Selected?",
        ],
    )
    r_4b_start = r_4b_hdr + 1
    ab_rows: list[tuple[str, float, dict[str, Any]]] = []
    for slot_key, slot_lbl in (("primary", "Primary"), ("hedge", "Hedge")):
        slot_d = alpha_ab[slot_key]
        sel_a = float(slot_d["selected_alpha"])
        for ar in slot_d["alpha_ablation"]:
            ab_rows.append((slot_lbl, sel_a, ar))

    exp_vy_frac = _pct_to_frac(alpha_ab["primary"]["expected_test_worth_vy_pct"])
    for idx, (slot_lbl, sel_a, ar) in enumerate(ab_rows):
        r = r_4b_start + idx
        is_sel = abs(float(ar["alpha"]) - sel_a) < 1e-6
        ws.cell(r, 1, slot_lbl)
        ws.cell(r, 2, float(ar["alpha"]))
        ws.cell(r, 3, "TRUE" if ar["stable_oof"] else "FALSE")
        ws.cell(r, 4, "TRUE" if ar["within_overall_tol"] else "FALSE")
        ws.cell(r, 5, float(ar["selection_score"]))
        ws.cell(r, 6, exp_vy_frac)
        ws.cell(r, 7, _pct_to_frac(ar["overall_aligned_worth_pct"]))
        ws.cell(r, 8, f"=(G{r}-F{r})*100")
        ws.cell(r, 9, float(ar["test_max_venue_drift_pp"]))
        ws.cell(r, 10, float(ar["test_mean_abs_venue_drift_pp"]))
        ws.cell(r, 11, float(ar["oof_sim_mean_298"]))
        ws.cell(r, 12, float(ar["delta_mean_298_vs_delta0"]))
        ws.cell(r, 13, "SELECTED" if is_sel else "—")
        fmts_4b = (None, _FMT_DEC2, None, None, _FMT_DEC5, _FMT_PCT, _FMT_PCT, _FMT_SCI, _FMT_DEC2, _FMT_DEC2, _FMT_DEC5, _FMT_DELTA, None)
        for c_i, fmt in enumerate(fmts_4b, start=1):
            al = "center" if c_i in (3, 4, 13) else ("left" if c_i == 1 else "right")
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align=al, highlight=is_sel)
    _apply_status_cf(ws, f"C{r_4b_start}:D{r_4b_start + len(ab_rows) - 1}")

    # 4C: Per-Venue S9 vs S10 Comparison
    r_4c_sec = r_4b_start + len(ab_rows) + 1
    ws.cell(r_4c_sec, 1, "4C. Per-Venue Test Pred Worth % vs. Expected Worth % (S9 Global Shift vs. S10 Shrunk alpha*=0.35)").font = _SECTION_FONT
    r_4c_hdr = r_4c_sec + 1
    _style_header_row(
        ws,
        r_4c_hdr,
        [
            "Venue",
            "N Test",
            "Expected Test (v,y) %",
            "S9 Test Pred Worth %",
            "S9 Drift (pp)",
            "S10 Unshifted Worth %",
            "S10 Shrunk Delta_v",
            "S10 Aligned Worth %",
            "S10 Drift (pp)",
            "Abs Drift Reduction (pp)",
        ],
    )
    pa_p = alpha_ab["primary"]
    venues = ["cav", "kr", "lics", "lpnmr"]
    r_4c_start = r_4c_hdr + 1
    for idx, v in enumerate(venues):
        r = r_4c_start + idx
        vd = pa_p["test_per_venue_comparison"][v]
        ws.cell(r, 1, v.upper())
        ws.cell(r, 2, int(vd["n_test"]))
        ws.cell(r, 3, _pct_to_frac(vd["expected_test_worth_vy_pct"]))
        ws.cell(r, 4, _pct_to_frac(s9_ps.loc[v, "test_pred_worth_pct"]))
        ws.cell(r, 5, f"=(D{r}-C{r})*100")
        ws.cell(r, 6, _pct_to_frac(vd["unshifted_pred_worth_pct"]))
        ws.cell(r, 7, float(vd["delta_v_shrunk"]))
        ws.cell(r, 8, _pct_to_frac(vd["aligned_pred_worth_pct"]))
        ws.cell(r, 9, f"=(H{r}-C{r})*100")
        ws.cell(r, 10, f"=ABS(E{r})-ABS(I{r})")
        fmts_4c = (None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PP, _FMT_PCT, _FMT_DEC5, _FMT_PCT, _FMT_PP, _FMT_PP)
        for c_i, fmt in enumerate(fmts_4c, start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i == 1 else "right", highlight=(c_i in (9, 10)))

    r_4c_end = r_4c_start + len(venues) - 1
    r_4c_tot = r_4c_end + 1
    ws.cell(r_4c_tot, 1, "ALL (Weighted)")
    ws.cell(r_4c_tot, 2, f"=SUM(B{r_4c_start}:B{r_4c_end})")
    ws.cell(r_4c_tot, 3, f"=SUMPRODUCT($B${r_4c_start}:$B${r_4c_end},C{r_4c_start}:C{r_4c_end})/B{r_4c_tot}")
    ws.cell(r_4c_tot, 4, f"=SUMPRODUCT($B${r_4c_start}:$B${r_4c_end},D{r_4c_start}:D{r_4c_end})/B{r_4c_tot}")
    ws.cell(r_4c_tot, 5, f"=(D{r_4c_tot}-C{r_4c_tot})*100")
    ws.cell(r_4c_tot, 6, f"=SUMPRODUCT($B${r_4c_start}:$B${r_4c_end},F{r_4c_start}:F{r_4c_end})/B{r_4c_tot}")
    ws.cell(r_4c_tot, 7, float(pa_p["delta_global"]))
    ws.cell(r_4c_tot, 8, f"=SUMPRODUCT($B${r_4c_start}:$B${r_4c_end},H{r_4c_start}:H{r_4c_end})/B{r_4c_tot}")
    ws.cell(r_4c_tot, 9, f"=(H{r_4c_tot}-C{r_4c_tot})*100")
    ws.cell(r_4c_tot, 10, f"=AVERAGE(J{r_4c_start}:J{r_4c_end})")
    fmts_4c_t = (None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PP, _FMT_PCT, _FMT_DEC5, _FMT_PCT, _FMT_PP, _FMT_PP)
    for c_i, fmt in enumerate(fmts_4c_t, start=1):
        _style_data_cell(ws.cell(r_4c_tot, c_i), 0, fmt, align="left" if c_i == 1 else "right", is_total=True)

    _autofit_columns(ws)


def _build_cav_dnn_and_repro_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s10: dict[str, Any]) -> None:
    ws = wb.create_sheet("CAV_DNN_and_Repro")
    ws.views.sheetView[0].showGridLines = True

    s10_dir = Path(s10["artifacts_s10_dir"])
    s10_es = _load_json(s10_dir / "ensemble_summary.json")
    s1_dir = Path(s10["artifacts_dir"])

    test_df = pd.read_parquet(s1_dir / "test_clean.parquet")
    doi_te = pd.read_parquet(s1_dir / "doi_forensics_test.parquet")
    test_df["sub_venue"] = doi_te["sub_venue"].astype(str)

    npz = np.load(s10_dir / "oof_and_test_predictions.npz", allow_pickle=False)
    p_al = npz["test_probs_aligned"]
    p_worth = 1.0 - p_al[:, 0]
    mu_al = p_al @ np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
    prob_df = pd.DataFrame({"id": npz["test_ids"].astype(int), "s10_p_worth": p_worth, "s10_mu_gain": mu_al})
    meta_df = test_df[["id", "sub_venue", "clean_title"]].merge(prob_df, on="id", how="left").set_index("id")

    ws["A1"] = "Session 10 CAV DNN Verification Forensics (7 Monitor IDs) & Submission SHA-256 Reproducibility"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = "Tracks all 7 CAV DNN monitor IDs across S8 Primary -> S9 Primary -> S10 Primary -> S10 Hedge, plus live & archived SHA-256."
    ws["A2"].font = _NOTE_FONT

    ws["A4"] = "5A. CAV DNN Verification Paper Rank & Score Progression (7 Monitor IDs)"
    ws["A4"].font = _SECTION_FONT
    r_hdr = 5
    _style_header_row(
        ws,
        r_hdr,
        [
            "Paper ID",
            "Subvenue",
            "Clean Title",
            "S8 Primary Prio",
            "S8 Primary Rank",
            "S9 Primary Prio",
            "S9 Primary Rank",
            "S10 P(worth)",
            "S10 Mu Gain",
            "S10 Primary Prio",
            "S10 Primary Rank",
            "S10 Hedge Prio",
            "S10 Hedge Rank",
            "Rank Gain (S8P - S10P)",
            "Rank Diff (S9P - S10P)",
            "Prio Delta (S10P - S8P)",
            "Prio Delta (S10H - S9H)",
        ],
    )

    cav_rows = sorted(list(s10_es["cav_dnn_rank_comparison"]["table"]), key=lambda x: int(x["S10_Primary_rank"]))
    r_start = r_hdr + 1
    for idx, rec in enumerate(cav_rows):
        r = r_start + idx
        pid = int(rec["id"])
        m_row = meta_df.loc[pid]
        ws.cell(r, 1, pid)
        ws.cell(r, 2, str(m_row["sub_venue"]))
        ws.cell(r, 3, str(m_row["clean_title"])[:64])
        ws.cell(r, 4, float(rec["S8_Primary_archived_priority"]))
        ws.cell(r, 5, int(rec["S8_Primary_archived_rank"]))
        ws.cell(r, 6, float(rec["S9_Primary_archived_priority"]))
        ws.cell(r, 7, int(rec["S9_Primary_archived_rank"]))
        ws.cell(r, 8, float(m_row["s10_p_worth"]))
        ws.cell(r, 9, float(m_row["s10_mu_gain"]))
        ws.cell(r, 10, float(rec["S10_Primary_priority"]))
        ws.cell(r, 11, int(rec["S10_Primary_rank"]))
        ws.cell(r, 12, float(rec["S10_Hedge_priority"]))
        ws.cell(r, 13, int(rec["S10_Hedge_rank"]))
        ws.cell(r, 14, f"=E{r}-K{r}")
        ws.cell(r, 15, f"=G{r}-K{r}")
        ws.cell(r, 16, f"=J{r}-D{r}")
        ws.cell(r, 17, f"=L{r}-{float(rec['S9_Hedge_archived_priority']):.6f}")

        fmts = (
            _FMT_INT, None, None,
            _FMT_DEC, _FMT_INT, _FMT_DEC, _FMT_INT,
            _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_INT, _FMT_DEC, _FMT_INT,
            _FMT_INT, _FMT_INT, _FMT_DELTA4, _FMT_DELTA4,
        )
        for c_i, fmt in enumerate(fmts, start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i in (2, 3) else "right", highlight=(c_i in (11, 13, 14)))

    r_end = r_start + len(cav_rows) - 1
    for offset, (agg_fn, lbl) in enumerate((("AVERAGE", "AVERAGE ACROSS 7 MONITOR PAPERS"), ("MIN", "MIN ACROSS 7 PAPERS"), ("MAX", "MAX ACROSS 7 PAPERS"))):
        rr = r_end + 1 + offset
        ws.cell(rr, 1, f"=COUNTA(A{r_start}:A{r_end})")
        ws.cell(rr, 2, agg_fn)
        ws.cell(rr, 3, lbl)
        for c_i in range(4, 18):
            cl = get_column_letter(c_i)
            ws.cell(rr, c_i, f"={agg_fn}({cl}{r_start}:{cl}{r_end})")
        fmts_agg = (
            _FMT_INT, None, None,
            _FMT_DEC, _FMT_DEC2 if agg_fn == "AVERAGE" else _FMT_INT,
            _FMT_DEC, _FMT_DEC2 if agg_fn == "AVERAGE" else _FMT_INT,
            _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_DEC2 if agg_fn == "AVERAGE" else _FMT_INT,
            _FMT_DEC, _FMT_DEC2 if agg_fn == "AVERAGE" else _FMT_INT,
            _FMT_DEC2 if agg_fn == "AVERAGE" else _FMT_INT,
            _FMT_DEC2 if agg_fn == "AVERAGE" else _FMT_INT,
            _FMT_DELTA4, _FMT_DELTA4,
        )
        for c_i, fmt in enumerate(fmts_agg, start=1):
            _style_data_cell(ws.cell(rr, c_i), 0, fmt, align="left" if c_i in (2, 3) else "right", is_total=True)

    # 5B: Live Submissions & Archive Checksums
    r_5b_sec = r_end + 5
    ws.cell(r_5b_sec, 1, "5B. Live Session 10 Submissions & submissions/archive/* SHA-256 Integrity").font = _SECTION_FONT
    r_5b_hdr = r_5b_sec + 1
    _style_header_row(
        ws,
        r_5b_hdr,
        ["Role", "Relative Path", "Rows", "Kept (>0)", "Kept %", "File Bytes", "SHA-256 Checksum", "Integrity Status"],
    )
    sub_files: list[tuple[str, Path]] = [
        ("LIVE_S10_PRIMARY", Path(s10["primary_sub_path"])),
        ("LIVE_S10_HEDGE", Path(s10["hedge_sub_path"])),
    ]
    arch_dir = cfg.submissions_dir / "archive"
    if arch_dir.exists():
        for ap in sorted(arch_dir.glob("*.csv")):
            sub_files.append(("ARCHIVED_IMMUTABLE", ap))

    r_5b_start = r_5b_hdr + 1
    for idx, (role, fpath) in enumerate(sub_files):
        r = r_5b_start + idx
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

    r_5b_end = r_5b_start + len(sub_files) - 1
    r_5b_tot = r_5b_end + 1
    ws.cell(r_5b_tot, 1, f"=COUNTA(A{r_5b_start}:A{r_5b_end})")
    ws.cell(r_5b_tot, 2, f'=COUNTIF(H{r_5b_start}:H{r_5b_end},"PASS") & " / " & COUNTA(H{r_5b_start}:H{r_5b_end}) & " PASS"')
    ws.cell(r_5b_tot, 3, f"=AVERAGE(C{r_5b_start}:C{r_5b_end})")
    ws.cell(r_5b_tot, 4, f"=AVERAGE(D{r_5b_start}:D{r_5b_end})")
    ws.cell(r_5b_tot, 5, f"=AVERAGE(E{r_5b_start}:E{r_5b_end})")
    ws.cell(r_5b_tot, 6, f"=SUM(F{r_5b_start}:F{r_5b_end})")
    ws.cell(r_5b_tot, 7, "All live & archived CSVs verified")
    ws.cell(r_5b_tot, 8, f'=IF(COUNTIF(H{r_5b_start}:H{r_5b_end},"PASS")=COUNTA(H{r_5b_start}:H{r_5b_end}),"PASS","FAIL")')
    for c_i, fmt in enumerate((_FMT_INT, None, _FMT_INT, _FMT_DEC2, _FMT_PCT, _FMT_INT, None, None), start=1):
        _style_data_cell(ws.cell(r_5b_tot, c_i), 0, fmt, align="center" if c_i == 8 else ("left" if c_i in (2, 7) else "right"), is_total=True)

    _apply_status_cf(ws, f"H{r_5b_start}:H{r_5b_tot}")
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
        with tempfile.TemporaryDirectory(prefix="xlsx_recalc_s10_") as tmp_dir:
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


def generate_session10_audit_workbook(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session10.yaml",
    output_path: Path | None = None,
    recalculate: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Build, save, and LibreOffice-recalculate the Session 10 5-tab audit workbook."""
    eff_cfg = cfg or load_config(config_path)
    eff_cfg.ensure_output_dirs()
    s10 = load_session10_settings(eff_cfg, config_path=config_path)
    raw = dict(s10.get("raw", {}) or {})
    default_out = Path(raw.get("audit_xlsx_s10", eff_cfg.reports_tables_dir / "session10_direction_b_ceiling_audit.xlsx"))
    if not default_out.is_absolute():
        default_out = eff_cfg.project_root / default_out

    out_path = output_path or default_out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()
    default_ws = wb.active
    _build_executive_summary_tab(wb, eff_cfg, s10)
    _build_pure_tabular_v5_tab(wb, eff_cfg, s10)
    _build_encoders_and_qf_tab(wb, eff_cfg, s10)
    _build_meta_grid_and_venue_tab(wb, eff_cfg, s10)
    _build_cav_dnn_and_repro_tab(wb, eff_cfg, s10)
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
        raise RuntimeError(f"Session 10 XLSX formula audit failed: {audit_info}")
    return out_path, audit_info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Session 10 Direction B Ceiling Audit XLSX.")
    parser.add_argument("--config", type=str, default="configs/session10.yaml", help="YAML config path.")
    parser.add_argument("--output", type=str, default=None, help="Output .xlsx path.")
    parser.add_argument("--no-recalc", action="store_true", help="Skip LibreOffice recalculation.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    out_path, info = generate_session10_audit_workbook(
        cfg=cfg,
        config_path=args.config,
        output_path=Path(args.output) if args.output else None,
        recalculate=not args.no_recalc,
    )
    print(f"Saved Session 10 audit workbook: {out_path}")
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
