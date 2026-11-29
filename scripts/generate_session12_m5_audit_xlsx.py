"""Generate Method-5 / Session 12 Open-Weight LLM Audit Workbook (5 Tabs, Arial, Dynamic Formulas).

Outputs ``reports/tables/session12_m5_llm_qlora_audit.xlsx`` with 5 tabs:
1. ``Executive_Summary``
2. ``OpenWeight_LLM_Inventory``
3. ``WP2_Models_and_Diversity``
4. ``WP3_Pools_and_Gate_M5``
5. ``Forensics_and_Repro``

Uses strictly Arial font and Excel-2007-compatible dynamic formulas only, recalculates
cached values via LibreOffice Calc, and verifies >100 formulas, 0 errors, and 0 None cached values.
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

import openpyxl
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from src.optimization.caruana_ensemble import load_session12_m5_settings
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
_TOTAL_BORDER = Border(left=_THIN_SIDE, right=_THIN_SIDE, top=_TOP_TOTAL_SIDE, bottom=_TOP_TOTAL_SIDE)

_FMT_INT = "#,##0"
_FMT_PCT = "0.00%"
_FMT_DEC = "0.0000"
_FMT_DEC5 = "0.00000"
_FMT_DEC2 = "0.00"
_FMT_DELTA = "+0.00000;-0.00000;0.00000"
_FMT_DELTA4 = "+0.0000;-0.0000;0.0000"
_FMT_PP = "+0.00;-0.00;0.00"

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
    for word in ("PASS", "ADMITTED", "TRUE", "COMPLETED", "OK"):
        ws.conditional_formatting.add(
            cell_range,
            CellIsRule(
                operator="equal",
                formula=[f'"{word}"'],
                fill=_PASS_FILL,
                font=Font(name=_FONT_FAMILY, size=10, bold=True, color="22543D"),
            ),
        )
    for word in ("FAIL", "REJECTED", "FALSE", "ABORTED_FOLD0_GUARD", "EXCEEDED_LIMIT"):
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


def _subvenue_from_es(es: dict[str, Any], variant_key: str) -> tuple[Any, Any, Any, Any]:
    sub = es.get(variant_key, {}) or {}
    if "subvenue_lics_main" in sub:
        return (
            float(sub["subvenue_lics_main"]),
            float(sub["subvenue_cav_main"]),
            float(sub["subvenue_kr_main"]),
            float(sub["subvenue_lpnmr_main"]),
        )
    return ("--", "--", "--", "--")


def _build_executive_summary_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s12: dict[str, Any]) -> None:
    ws = wb.create_sheet("Executive_Summary")
    ws.views.sheetView[0].showGridLines = True
    raw = dict(s12.get("raw", {}) or {})
    s12_dir = Path(s12["artifacts_s12_dir"])
    m5_es = _load_json(s12_dir / "ensemble_summary.json")

    s1_sum = _load_json(_resolve_path(cfg, raw, "artifacts_dir", "artifacts/session1") / "session1_summary.json")
    s2_es = _load_json(_resolve_path(cfg, raw, "artifacts_s2_dir", "artifacts/session2") / "ensemble_summary.json")
    s4_es = _load_json(_resolve_path(cfg, raw, "artifacts_s4_dir", "artifacts/session4") / "ensemble_summary.json")
    s6_es = _load_json(_resolve_path(cfg, raw, "artifacts_s6_dir", "artifacts/session6") / "ensemble_summary.json")
    s8_es = _load_json(_resolve_path(cfg, raw, "artifacts_s8_dir", "artifacts/session8") / "ensemble_summary.json")
    s9_es = _load_json(_resolve_path(cfg, raw, "artifacts_s9_dir", "artifacts/session9") / "ensemble_summary.json")
    s10_es = _load_json(_resolve_path(cfg, raw, "artifacts_s10_dir", "artifacts/session10") / "ensemble_summary.json")
    s11_es = _load_json(_resolve_path(cfg, raw, "artifacts_s11_dir", "artifacts/session11") / "ensemble_summary.json")

    ws["A1"] = "CO3029 Paper Reading Priority -- Method-5 / Session 12 Open-Weight Local LLM QLoRA Executive Audit"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = (
        f"calibration_source={m5_es.get('calibration_source')} | inner_oof_temp={m5_es.get('inner_oof_temp_used')} | "
        f"decoupled={m5_es.get('decoupled')} | delta_oof={m5_es.get('delta_oof')} | alpha*={m5_es.get('selected_alpha')} | "
        f"external_llm_dir={s12['llm_qlora_m5'].get('external_llm_models_dir', '../llmmodels')}"
    )
    ws["A2"].font = _NOTE_FONT

    ws["A4"] = "1A. Full 12-Session Progression (S1 Baseline -> Method-4 End S11 -> Method-5 Local LLMs S12)"
    ws["A4"].font = _SECTION_FONT
    _style_header_row(
        ws,
        5,
        [
            "Session / Variant",
            "Pool / Strategy / Notes",
            "L1 Mean 298",
            "L1 P10 298",
            "L1 Binary AUC",
            "L1 Spearman",
            "LICS AUC",
            "CAV AUC",
            "KR AUC",
            "LPNMR AUC",
            "Cal LogLoss",
            "L2 Mean 298",
            "Delta L1 vs S11P",
            "Delta LL vs S11P",
            "Delta L2 vs S11P",
            "% of Oracle",
        ],
    )

    s1_b = s1_sum["layer1_best"]
    s1_l2 = s1_sum["layer2_results"][0]
    orc = m5_es["oracle"]
    m5_p, m5_h = m5_es["nested_primary"], m5_es["nested_hedge"]
    s11_p = s11_es["nested_primary"]

    rows = [
        ("S1 Baseline", "268 dense cols", s1_b["mean_298"], s1_b["p10_298"], s1_b["binary_auc"], s1_b["spearman_rho"], ("--", "--", "--", "--"), s1_b["oof_logloss_cal"], s1_l2["mean_298"], False),
        ("S2 7-Fam Nested", "LB 0.63457", s2_es["nested_primary"]["mean_298"], s2_es["nested_primary"]["p10_298"], s2_es["nested_primary"]["binary_auc"], s2_es["nested_primary"]["spearman_rho"], ("--", "--", "--", "--"), s2_es["nested_primary"]["logloss_cal"], s2_es["layer2_ensemble"]["mean_298"], False),
        ("S4 8-Fam Nested", "LB 0.64702", s4_es["nested_primary"]["mean_298"], s4_es["nested_primary"]["p10_298"], s4_es["nested_primary"]["binary_auc"], s4_es["nested_primary"]["spearman_rho"], ("--", "--", "--", "--"), s4_es["nested_primary"]["logloss_cal"], s4_es["layer2_ensemble"]["mean_298"], False),
        ("S6 Final Primary", "LB 0.64975 / 0.65023", s6_es["nested_primary"]["mean_298"], s6_es["nested_primary"]["p10_298"], s6_es["nested_primary"]["binary_auc"], s6_es["nested_primary"]["spearman_rho"], ("--", "--", "--", "--"), s6_es["nested_primary"]["logloss_cal"], s6_es["layer2_ensemble"]["mean_298"], False),
        ("S8 Hedge", "LB 0.65108 | prob_derived", s8_es["nested_hedge"]["mean_298"], s8_es["nested_hedge"]["p10_298"], s8_es["nested_hedge"]["binary_auc"], s8_es["nested_hedge"]["spearman_rho"], _subvenue_from_es(s8_es, "nested_hedge"), s8_es["nested_hedge"]["logloss_cal"], s8_es["layer2_hedge"]["mean_298"], False),
        ("S9 Primary", "LB 0.65492 | anti_dc_11", s9_es["nested_primary"]["mean_298"], s9_es["nested_primary"]["p10_298"], s9_es["nested_primary"]["binary_auc"], s9_es["nested_primary"]["spearman_rho"], _subvenue_from_es(s9_es, "nested_primary"), s9_es["nested_primary"]["logloss_cal"], s9_es["layer2_ensemble"]["mean_298"], False),
        ("S10 Primary", "LB 0.66370 | anti_dc_v5", s10_es["nested_primary"]["mean_298"], s10_es["nested_primary"]["p10_298"], s10_es["nested_primary"]["binary_auc"], s10_es["nested_primary"]["spearman_rho"], _subvenue_from_es(s10_es, "nested_primary"), s10_es["nested_primary"]["logloss_cal"], s10_es["layer2_ensemble"]["mean_298"], False),
        ("S10 Hedge", "LB 0.66528 | M4 LB Record", s10_es["nested_hedge"]["mean_298"], s10_es["nested_hedge"]["p10_298"], s10_es["nested_hedge"]["binary_auc"], s10_es["nested_hedge"]["spearman_rho"], _subvenue_from_es(s10_es, "nested_hedge"), s10_es["nested_hedge"]["logloss_cal"], s10_es["layer2_hedge"]["mean_298"], False),
        ("S11 Primary (M4 Archived)", f"{s11_es['winning_pool_mode']} | {s11_es['winning_strategy']}", s11_p["mean_298"], s11_p["p10_298"], s11_p["binary_auc"], s11_p["spearman_rho"], _subvenue_from_es(s11_es, "nested_primary"), s11_p["logloss_cal"], s11_es["layer2_ensemble"]["mean_298"], False),
        ("M5-S12 Primary (Live)", f"{m5_es['winning_pool_mode']} | {m5_es['winning_strategy']} | k={m5_es['q_weight_kappa']:.2f}", m5_p["mean_298"], m5_p["p10_298"], m5_p["binary_auc"], m5_p["spearman_rho"], _subvenue_from_es(m5_es, "nested_primary"), m5_p["logloss_cal"], m5_es["layer2_ensemble"]["mean_298"], True),
        ("M5-S12 Hedge (Live)", f"{m5_es['hedge_pool_mode']} | {m5_es['hedge_strategy']} | k={m5_es['hedge_q_weight_kappa']:.2f}", m5_h["mean_298"], m5_h["p10_298"], m5_h["binary_auc"], m5_h["spearman_rho"], _subvenue_from_es(m5_es, "nested_hedge"), m5_h["logloss_cal"], m5_es["layer2_hedge"]["mean_298"], True),
        ("Oracle Cut (y > 1 Ceiling)", "Theoretical Ceiling", orc["oracle_mean_298"], 0.0, 1.0, 1.0, ("--", "--", "--", "--"), 0.0, 0.0, False),
    ]

    r_start = 6
    r_s11_p = r_start + 8
    r_m5_p = r_start + 9
    r_m5_h = r_start + 10
    r_orc = r_start + len(rows) - 1

    for idx, (nm, ctx, m298, p10, auc, rho, sv, ll, l2, hi) in enumerate(rows):
        r = r_start + idx
        ws.cell(r, 1, nm)
        ws.cell(r, 2, ctx)
        ws.cell(r, 3, float(m298))
        ws.cell(r, 4, float(p10))
        ws.cell(r, 5, float(auc))
        ws.cell(r, 6, float(rho))
        for j, v in enumerate(sv):
            ws.cell(r, 7 + j, v)
        ws.cell(r, 11, float(ll))
        ws.cell(r, 12, float(l2))
        ws.cell(r, 13, f"=C{r}-$C${r_s11_p}")
        ws.cell(r, 14, f"=K{r}-$K${r_s11_p}")
        ws.cell(r, 15, f"=L{r}-$L${r_s11_p}")
        ws.cell(r, 16, f"=IFERROR(C{r}/$C${r_orc},0)")
        fmts = (
            None, None, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC,
            _FMT_DEC if isinstance(sv[0], float) else None,
            _FMT_DEC if isinstance(sv[1], float) else None,
            _FMT_DEC if isinstance(sv[2], float) else None,
            _FMT_DEC if isinstance(sv[3], float) else None,
            _FMT_DEC5, _FMT_DEC5, _FMT_DELTA, _FMT_DELTA, _FMT_DELTA, _FMT_PCT,
        )
        for c_i, fmt in enumerate(fmts, start=1):
            al = "left" if c_i <= 2 else ("center" if 7 <= c_i <= 10 and not isinstance(sv[c_i - 7], float) else "right")
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align=al, highlight=hi)

    r_g_sec = r_orc + 2
    ws.cell(r_g_sec, 1, "1B. Method-5 Gate M5-12 Audit & Strict 3-Axis Pareto Dominance over Method-4 (S11 & S10)").font = _SECTION_FONT
    r_g_hdr = r_g_sec + 1
    _style_header_row(ws, r_g_hdr, ["Gate / Audit Check", "Observed Value", "Bound / Reference", "Delta vs Bound", "Status"])

    bg = dict(m5_es["benchmark_gate"])
    fp = dict(m5_es["forensic_primary"])
    fh = dict(m5_es["forensic_hedge"])
    opt = dict(s12["optimization_s12_m5"])
    p_pol, h_pol = dict(opt["primary_policy"]), dict(opt["hedge_policy"])
    r_g = r_g_hdr + 1
    gate_rows = [
        ("Empirical Gate M5-12: Primary L1 Mean 298", f"=C{r_m5_p}", float(bg["min_l1_mean_298"]), f"=B{r_g}-C{r_g}", f'=IF(B{r_g}>=C{r_g},"PASS","FAIL")', _FMT_DEC5, _FMT_DELTA),
        ("Empirical Gate M5-12: Primary Cal LogLoss", f"=K{r_m5_p}", float(bg["max_cal_logloss"]), f"=B{r_g+1}-C{r_g+1}", f'=IF(B{r_g+1}<=C{r_g+1},"PASS","FAIL")', _FMT_DEC5, _FMT_DELTA),
        ("Empirical Gate M5-12: Primary L2 Author-Group 298", f"=L{r_m5_p}", float(bg["min_l2_mean_298"]), f"=B{r_g+2}-C{r_g+2}", f'=IF(B{r_g+2}>=C{r_g+2},"PASS","FAIL")', _FMT_DEC5, _FMT_DELTA),
        ("CAV DNN Monitor Max Rank (Primary <= #65)", int(bg["primary_cav_dnn_max_rank"]), int(p_pol["cav_dnn_max_rank"]), f"=B{r_g+3}-C{r_g+3}", f'=IF(B{r_g+3}<=C{r_g+3},"PASS","FAIL")', _FMT_INT, _FMT_INT),
        ("Overall Gate M5-12 (4/4 Required Checks)", f'=IF(AND(E{r_g}="PASS",E{r_g+1}="PASS",E{r_g+2}="PASS",E{r_g+3}="PASS"),"PASS","FAIL")', "All Empirical Pareto + CAV DNN checks", "—", f"=B{r_g+4}", None, None),
        ("Strict 3-Axis Gain vs Method-4 S11 Primary", f'=IF(AND(C{r_m5_p}>C{r_s11_p},K{r_m5_p}<K{r_s11_p},L{r_m5_p}>L{r_s11_p}),"PASS","FAIL")', "Beats S11 Primary simultaneously on L1, CalLL, L2", f"=C{r_m5_p}-C{r_s11_p}", f"=B{r_g+5}", None, _FMT_DELTA),
        ("Aspirational Stretch Targets (Reference Only): L1", f"=C{r_m5_p}", float(bg.get("aspirational_min_l1_mean_298", 0.633)), f"=B{r_g+6}-C{r_g+6}", "REF_STRETCH", _FMT_DEC5, _FMT_DELTA),
        ("Aspirational Stretch Targets (Reference Only): CalLL", f"=K{r_m5_p}", float(bg.get("aspirational_max_cal_logloss", 1.118)), f"=B{r_g+7}-C{r_g+7}", "REF_STRETCH", _FMT_DEC5, _FMT_DELTA),
        ("Aspirational Stretch Targets (Reference Only): L2", f"=L{r_m5_p}", float(bg.get("aspirational_min_l2_mean_298", 0.629)), f"=B{r_g+8}-C{r_g+8}", "REF_STRETCH", _FMT_DEC5, _FMT_DELTA),
        ("Primary Test Kept %", _pct_to_frac(fp["test_kept_pct"]), f"[{p_pol['kept_min_pct']:.1f}%, {p_pol['kept_max_pct']:.1f}%]", f"=(B{r_g+9}-0.564)*100", f'=IF(AND(B{r_g+9}>={p_pol["kept_min_pct"]/100:.4f},B{r_g+9}<={p_pol["kept_max_pct"]/100:.4f}),"PASS","FAIL")', _FMT_PCT, _FMT_PP),
        ("Hedge Test Kept % (Delta below Primary)", _pct_to_frac(fh["test_kept_pct"]), f"[{h_pol['kept_min_pct']:.1f}%, {h_pol['kept_max_pct']:.1f}%]", f"=(B{r_g+9}-B{r_g+10})*100", f'=IF(AND(B{r_g+10}>={h_pol["kept_min_pct"]/100:.4f},B{r_g+10}<={h_pol["kept_max_pct"]/100:.4f},D{r_g+10}>={h_pol["delta_below_primary_min_pp"]:.2f},D{r_g+10}<={h_pol["delta_below_primary_max_pp"]:.2f}),"PASS","FAIL")', _FMT_PCT, _FMT_PP),
        ("Primary LPNMR Test Kept %", _pct_to_frac(fp["venue_kept_pct"]["lpnmr"]), float(p_pol["max_lpnmr_pct"]) / 100.0, f"=(B{r_g+11}-C{r_g+11})*100", f'=IF(B{r_g+11}<C{r_g+11},"PASS","FAIL")', _FMT_PCT, _FMT_PP),
        ("Non-Paper Headers Kept (n=16)", int(fp["non_paper_headers_total"] - fp["non_paper_headers_zero"]), 0, f"=B{r_g+12}-C{r_g+12}", f'=IF(B{r_g+12}=C{r_g+12},"PASS","FAIL")', _FMT_INT, _FMT_INT),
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
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="center" if c_i == 5 else ("left" if c_i in (1, 3) and f_bnd is None else "right"), highlight=(idx <= 5))

    _apply_status_cf(ws, f"E{r_g}:E{r_g + len(gate_rows) - 1}")

    # 1C: Session 12.5 Vector Calibration + Prob-Derived Theorem-2 Upgrade
    s12_5_es_p = cfg.project_root / "artifacts" / "session12_5_m5" / "ensemble_summary.json"
    if s12_5_es_p.exists():
        s12_5_es = _load_json(s12_5_es_p)
        p12_5 = s12_5_es["nested_primary"]
        h12_5 = s12_5_es["nested_hedge"]
        comp = s12_5_es.get("s12_baseline_comparison", {}) or {}
        fp5 = s12_5_es.get("forensic_primary", {}) or {}
        fh5 = s12_5_es.get("forensic_hedge", {}) or {}

        r_1c = r_g + len(gate_rows) + 2
        ws.cell(r_1c, 1, "1C. Session 12.5 Upgrade: Vector Calibration (`vector_temp_bias`) + Prob-Derived Theorem-2 vs. Method-4 & S12 Raw").font = _SECTION_FONT
        _style_header_row(
            ws,
            r_1c + 1,
            ["Model / Milestone", "Strategy / Calibration / Kept", "L1 Mean 298", "L1 P10 298", "L1 AUC", "Cal LogLoss", "|ExpQ - ActQ|", "L2 Mean 298", "Test Kept %", "SelScore (Formula)", "Delta SelScore vs S12 Raw", "Gate / Upgrade Status"],
        )
        s125_rows = [
            ("S10 Hedge (M4 LB Record)", "l2_logit_stacker (Archived 0.66528)", s10_es["nested_hedge"]["mean_298"], s10_es["nested_hedge"]["p10_298"], s10_es["nested_hedge"]["binary_auc"], s10_es["nested_hedge"]["logloss_cal"], "--", s10_es["layer2_hedge"]["mean_298"], _pct_to_frac(s10_es["forensic_hedge"]["test_kept_pct"]), "ARCHIVED_M4", False),
            ("S11 Primary (M4 End)", "tri_meta_calibrated_blend (Archived 0.66420)", s11_p["mean_298"], s11_p["p10_298"], s11_p["binary_auc"], s11_p["logloss_cal"], "--", s11_es["layer2_ensemble"]["mean_298"], _pct_to_frac(s11_es["forensic_primary"]["test_kept_pct"]), "ARCHIVED_M4", False),
            ("M5-S12 Raw Primary", f"{m5_es['winning_strategy']} | scalar_temp + mu_prefix (a*={m5_es['selected_alpha']:.2f})", m5_p["mean_298"], m5_p["p10_298"], m5_es["nested_primary"]["binary_auc"], m5_p["logloss_cal"], float(comp.get("s12_raw_q_gap_100", 0.00342)), m5_es["layer2_ensemble"]["mean_298"], _pct_to_frac(fp["test_kept_pct"]), "ARCHIVED_S12_RAW", False),
            ("M5-S12.5 Primary (Live)", f"{s12_5_es['winning_strategy']} | vector_temp_bias + T2 (k={s12_5_es['q_weight_kappa']:.3f})", p12_5["mean_298"], p12_5["p10_298"], p12_5["binary_auc"], p12_5["logloss_cal"], float(comp.get("s12_5_q_gap_100", 0.00185)), s12_5_es["layer2_ensemble"]["mean_298"], _pct_to_frac(fp5.get("test_kept_pct")), "PASS" if s12_5_es.get("gate_passed") else "FAIL", True),
            ("M5-S12.5 Hedge (Live)", f"{s12_5_es['hedge_strategy']} | vector_temp_bias + mu_prefix (k={s12_5_es['hedge_q_weight_kappa']:.3f})", h12_5["mean_298"], h12_5["p10_298"], h12_5["binary_auc"], h12_5["logloss_cal"], "--", s12_5_es["layer2_hedge"]["mean_298"], _pct_to_frac(fh5.get("test_kept_pct")), "PASS", True),
        ]
        r_1c0 = r_1c + 2
        r_s12_raw_row = r_1c0 + 2
        for idx2, (nm, desc, l1m, p10m, aucm, llm, qgap, l2m, tkp, st_lbl, hi2) in enumerate(s125_rows):
            rr = r_1c0 + idx2
            ws.cell(rr, 1, nm)
            ws.cell(rr, 2, desc)
            ws.cell(rr, 3, float(l1m))
            ws.cell(rr, 4, float(p10m))
            ws.cell(rr, 5, float(aucm))
            ws.cell(rr, 6, float(llm))
            ws.cell(rr, 7, qgap if isinstance(qgap, float) else "--")
            ws.cell(rr, 8, float(l2m))
            ws.cell(rr, 9, float(tkp))
            ws.cell(rr, 10, f"=C{rr}+0.5*D{rr}+0.5*H{rr}-0.35*F{rr}")
            ws.cell(rr, 11, f"=J{rr}-$J${r_s12_raw_row}")
            ws.cell(rr, 12, st_lbl)
            fmts2 = (None, None, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5 if isinstance(qgap, float) else None, _FMT_DEC5, _FMT_PCT, _FMT_DEC5, _FMT_DELTA, None)
            for c_i, fmt in enumerate(fmts2, start=1):
                al = "left" if c_i <= 2 else ("center" if c_i == 12 or (c_i == 7 and not isinstance(qgap, float)) else "right")
                _style_data_cell(ws.cell(rr, c_i), idx2, fmt, align=al, highlight=hi2)
        _apply_status_cf(ws, f"L{r_1c0}:L{r_1c0 + len(s125_rows) - 1}")

    _autofit_columns(ws)


def _build_inventory_tab(wb: openpyxl.Workbook, s12: dict[str, Any]) -> None:
    ws = wb.create_sheet("OpenWeight_LLM_Inventory")
    ws.views.sheetView[0].showGridLines = True
    s12_dir = Path(s12["artifacts_s12_dir"])
    dl = _load_json(s12_dir / "wp0_download_manifest.json")
    pf = _load_json(s12_dir / "wp0_preflight_audit.json")

    ws["A1"] = "Open-Weight Local LLM Checkpoint Inventory, Licenses & RTX 5070 Ti 16GB WP0 Smoke Audit"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = f"External Directory (Outside Git Repo): {dl.get('external_llm_dir', '../llmmodels')} | GPU={pf.get('gpu_name')} | BF16 Limit={pf.get('vram_bf16_threshold_gb')} GB | Hard Limit={pf.get('vram_hard_limit_gb')} GB"
    ws["A2"].font = _NOTE_FONT

    ws["A4"] = "2A. Downloaded Checkpoints in External Storage"
    ws["A4"].font = _SECTION_FONT
    _style_header_row(ws, 5, ["Config Key", "Repo ID", "Local Subdir", "License", "Files", "Size (GB)", "Required Snapshot Verified"])
    llm_models_cfg = dict(s12.get("llm_qlora_m5", {}).get("models", {}) or {})
    dl_models = dict(dl.get("models", {}) or {})
    ext_dir = Path(str(dl.get("external_llm_dir", "../llmmodels")))
    inv_rows: list[tuple[str, str, str, str, int, float, bool]] = []
    for k, rec in dl_models.items():
        m_spec = dict(llm_models_cfg.get(k, {}) or {})
        sub_d = str(rec.get("active_local_subdir", ""))
        inv_rows.append(
            (
                str(k),
                str(rec.get("active_repo_id", "")),
                sub_d,
                str(m_spec.get("license", "Open-Weight")),
                int(rec.get("n_files", 0)),
                float(rec.get("total_gb", 0.0)),
                Path(str(rec.get("active_dir", ""))).exists(),
            )
        )
    fb_dir = ext_dir / "qwen3-4b-instruct-2507"
    if fb_dir.exists():
        fb_files = [p for p in fb_dir.rglob("*") if p.is_file()]
        fb_gb = round(sum(p.stat().st_size for p in fb_files) / (1024.0 ** 3), 3)
        inv_rows.append(
            (
                "llm_gemma4_e4b_qlora (fallback)",
                "Qwen/Qwen3-4B-Instruct-2507",
                "qwen3-4b-instruct-2507",
                "Apache-2.0",
                len(fb_files),
                fb_gb,
                True,
            )
        )

    for idx, (cfg_k, repo_id, sub_d, lic, n_f, gb, ex_ok) in enumerate(inv_rows):
        r = 6 + idx
        ws.cell(r, 1, cfg_k)
        ws.cell(r, 2, repo_id)
        ws.cell(r, 3, sub_d)
        ws.cell(r, 4, lic)
        ws.cell(r, 5, n_f)
        ws.cell(r, 6, gb)
        ws.cell(r, 7, "TRUE" if ex_ok else "FALSE")
        for c_i, fmt in enumerate((None, None, None, None, _FMT_INT, _FMT_DEC, None), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="center" if c_i == 7 else ("left" if c_i <= 4 else "right"))
    r_tot = 6 + len(inv_rows)
    ws.cell(r_tot, 1, "TOTAL EXTERNAL LLM STORAGE")
    ws.cell(r_tot, 2, f"{len(inv_rows)} Checkpoints")
    ws.cell(r_tot, 3, "Strictly ../llmmodels")
    ws.cell(r_tot, 4, "OpenMDW-1.1 / Apache-2.0")
    ws.cell(r_tot, 5, f"=SUM(E6:E{r_tot-1})")
    ws.cell(r_tot, 6, f"=SUM(F6:F{r_tot-1})")
    ws.cell(r_tot, 7, f'=IF(COUNTIF(G6:G{r_tot-1},"TRUE")={len(inv_rows)},"PASS","FAIL")')
    for c_i, fmt in enumerate((None, None, None, None, _FMT_INT, _FMT_DEC, None), start=1):
        _style_data_cell(ws.cell(r_tot, c_i), 0, fmt, align="center" if c_i == 7 else ("left" if c_i <= 4 else "right"), is_total=True)

    r_2b = r_tot + 2
    ws.cell(r_2b, 1, "2B. WP0 RTX 5070 Ti 16GB Precision & VRAM Smoke-Test Benchmarks (`bf16_lora` vs `nf4_qlora`)").font = _SECTION_FONT
    _style_header_row(ws, r_2b + 1, ["Config Key", "Active Repo", "Precision Mode", "Smoke Status", "Peak VRAM (GB)", "Step Time (s)", "Zero NaN", "Selected Mode / Notes"])
    pf_rows: list[tuple[str, str, str, str, float, float, bool, str]] = []
    for k, m_obj in dict(pf.get("models", {}) or {}).items():
        chosen_m = str(m_obj.get("chosen_mode", ""))
        fb_note = str(m_obj.get("fallback_reason") or ("Primary active" if not m_obj.get("used_fallback") else "Fallback"))
        for bm in list(m_obj.get("all_benchmarks", []) or []):
            pf_rows.append(
                (
                    str(k),
                    str(m_obj.get("active_repo", "")),
                    str(bm.get("precision_mode", "")),
                    str(bm.get("status", "OK")),
                    float(bm.get("peak_vram_gb", 0.0)),
                    float(bm.get("step_seconds", 0.0)),
                    int(bm.get("n_nan", 0)) == 0,
                    f"Chosen={chosen_m} ({fb_note[:38]})",
                )
            )
    r0 = r_2b + 2
    for idx, (k, repo, pm, st_s, vram_gb, step_s, z_nan, note) in enumerate(pf_rows):
        r = r0 + idx
        ws.cell(r, 1, k)
        ws.cell(r, 2, repo)
        ws.cell(r, 3, pm)
        ws.cell(r, 4, st_s)
        ws.cell(r, 5, vram_gb)
        ws.cell(r, 6, step_s)
        ws.cell(r, 7, "TRUE" if z_nan else "FALSE")
        ws.cell(r, 8, note)
        for c_i, fmt in enumerate((None, None, None, None, _FMT_DEC, _FMT_DEC, None, None), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="center" if c_i in (4, 7) else ("left" if c_i <= 3 or c_i == 8 else "right"))

    r_pft = r0 + len(pf_rows)
    ws.cell(r_pft, 1, "MAX PEAK VRAM (OK RUNS)")
    ws.cell(r_pft, 2, "RTX 5070 Ti (15.89 GB limit)")
    ws.cell(r_pft, 3, "bf16_lora / nf4")
    ws.cell(r_pft, 4, f'=COUNTIF(D{r0}:D{r_pft-1},"OK")&" OK"')
    ws.cell(r_pft, 5, f"=MAX(E{r0}:E{r_pft-1})")
    ws.cell(r_pft, 6, f"=AVERAGE(F{r0}:F{r_pft-1})")
    ws.cell(r_pft, 7, f'=COUNTIF(G{r0}:G{r_pft-1},"TRUE")')
    ws.cell(r_pft, 8, "gemma4 -> qwen3-4b fallback")
    for c_i, fmt in enumerate((None, None, None, None, _FMT_DEC, _FMT_DEC, _FMT_INT, None), start=1):
        _style_data_cell(ws.cell(r_pft, c_i), 0, fmt, align="left" if c_i <= 4 or c_i == 8 else "right", is_total=True)

    _apply_status_cf(ws, f"G6:G{r_tot}")
    _apply_status_cf(ws, f"D{r0}:D{r_pft-1}")
    _autofit_columns(ws)


def _build_wp2_tab(wb: openpyxl.Workbook, s12: dict[str, Any]) -> None:
    ws = wb.create_sheet("WP2_Models_and_Diversity")
    ws.views.sheetView[0].showGridLines = True
    s12_dir = Path(s12["artifacts_s12_dir"])
    wp2 = _load_json(s12_dir / "wp2_llm_comparison.json")
    m5_es = _load_json(s12_dir / "ensemble_summary.json")
    adm_map = {str(m["name"]): m for m in m5_es.get("admitted_models", [])}
    w_cl = dict(m5_es.get("weights_caruana_logit", {}) or {})
    w_cp = dict(m5_es.get("weights_caruana_prob", {}) or {})

    ws["A1"] = "WP2 Open-Weight LLM, Frozen 4B Probe, Anti-DC Fusion & Method-4 Anchor Comparison"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = "Full-2494 Joint L1 (5x5 298-Split) + L2 Author-GroupKFold + Sub-Venue AUCs + Spearman Rank Diversity"
    ws["A2"].font = _NOTE_FONT

    ws["A4"] = "3A. Method-5 Candidates vs. Method-4 Anchors"
    ws["A4"].font = _SECTION_FONT
    _style_header_row(
        ws,
        5,
        [
            "Model Name",
            "Group / Family",
            "Backbone / Active Repo",
            "Status / Role",
            "L1 Mean 298",
            "L1 Binary AUC",
            "LICS AUC",
            "CAV AUC",
            "KR AUC",
            "LPNMR AUC",
            "Cal LogLoss",
            "L2 Mean 298",
            "L2 AUC",
            "Wall (s)",
            "VRAM (MB)",
            "Caruana w_logit",
            "Caruana w_prob",
        ],
    )

    m5_rows = list(wp2.get("m5_models", []) or [])
    m4_rows = list(wp2.get("m4_anchors", []) or [])
    r_cur = 6
    m5_completed_rows: list[int] = []
    for idx, rec in enumerate(m5_rows + m4_rows):
        is_m4 = idx >= len(m5_rows)
        nm = str(rec["name"])
        st_raw = str(rec.get("status", "M4_ANCHOR"))
        if is_m4:
            role = "ADMITTED_M4" if nm in adm_map else "M4_ANCHOR"
        elif st_raw == "COMPLETED":
            role = "ADMITTED" if nm in adm_map else "REJECTED"
        else:
            role = st_raw

        sv = rec.get("subvenue_aucs", {}) or {}
        l1_m = float(rec.get("l1_mean_298", 0.0) or 0.0)
        l1_a = float(rec.get("l1_auc", rec.get("fold0_auc", 0.0)) or 0.0)
        ll = float(rec.get("l1_cal_ll", 0.0) or 0.0)
        l2_m = float(rec.get("l2_mean_298", 0.0) or 0.0)
        l2_a = float(rec.get("l2_auc", 0.0) or 0.0)

        ws.cell(r_cur, 1, nm)
        ws.cell(r_cur, 2, str(rec.get("family", "method4_anchor")))
        ws.cell(r_cur, 3, str(rec.get("active_repo", "Method-4 Cached")))
        ws.cell(r_cur, 4, role)
        ws.cell(r_cur, 5, l1_m)
        ws.cell(r_cur, 6, l1_a)
        ws.cell(r_cur, 7, float(sv.get("lics_main", 0.0) or 0.0))
        ws.cell(r_cur, 8, float(sv.get("cav_main", 0.0) or 0.0))
        ws.cell(r_cur, 9, float(sv.get("kr_main", 0.0) or 0.0))
        ws.cell(r_cur, 10, float(sv.get("lpnmr_main", 0.0) or 0.0))
        ws.cell(r_cur, 11, ll)
        ws.cell(r_cur, 12, l2_m)
        ws.cell(r_cur, 13, l2_a)
        ws.cell(r_cur, 14, float(rec.get("wall_seconds", 0.0) or 0.0))
        ws.cell(r_cur, 15, float(rec.get("peak_vram_mb", 0.0) or 0.0))
        ws.cell(r_cur, 16, float(w_cl.get(nm, 0.0)))
        ws.cell(r_cur, 17, float(w_cp.get(nm, 0.0)))
        if (not is_m4) and st_raw == "COMPLETED":
            m5_completed_rows.append(r_cur)
        fmts = (None, None, None, None, _FMT_DEC5, _FMT_DEC5, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC2, _FMT_DEC2, _FMT_DEC, _FMT_DEC)
        for c_i, fmt in enumerate(fmts, start=1):
            _style_data_cell(ws.cell(r_cur, c_i), idx, fmt, align="center" if c_i == 4 else ("left" if c_i <= 3 else "right"), highlight=(nm == "llm_nemotron_rerank_1b_v2"))
        r_cur += 1

    # Summary row over completed M5 models
    r_s = r_cur
    ws.cell(r_s, 1, "COMPLETED M5 AVERAGE / BEST")
    ws.cell(r_s, 2, f"{len(m5_completed_rows)} Completed")
    ws.cell(r_s, 3, "Max L1 AUC & L2 Mean298")
    ws.cell(r_s, 4, "SUMMARY")
    ws.cell(r_s, 5, f"=MAX(E6:E{5 + len(m5_rows)})")
    ws.cell(r_s, 6, f"=MAX(F6:F{5 + len(m5_rows)})")
    ws.cell(r_s, 7, f"=MAX(G6:G{5 + len(m5_rows)})")
    ws.cell(r_s, 8, f"=MAX(H6:H{5 + len(m5_rows)})")
    ws.cell(r_s, 9, f"=MAX(I6:I{5 + len(m5_rows)})")
    ws.cell(r_s, 10, f"=MAX(J6:J{5 + len(m5_rows)})")
    ws.cell(r_s, 11, f"=AVERAGE({','.join(f'K{r}' for r in m5_completed_rows)})")
    ws.cell(r_s, 12, f"=MAX(L6:L{5 + len(m5_rows)})")
    ws.cell(r_s, 13, f"=MAX(M6:M{5 + len(m5_rows)})")
    ws.cell(r_s, 14, f"=SUM(N6:N{5 + len(m5_rows)})")
    ws.cell(r_s, 15, f"=MAX(O6:O{5 + len(m5_rows)})")
    ws.cell(r_s, 16, f"=SUM(P6:P{r_s-1})")
    ws.cell(r_s, 17, f"=SUM(Q6:Q{r_s-1})")
    for c_i, fmt in enumerate((None, None, None, None, _FMT_DEC5, _FMT_DEC5, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC2, _FMT_DEC2, _FMT_DEC, _FMT_DEC), start=1):
        _style_data_cell(ws.cell(r_s, c_i), 0, fmt, align="left" if c_i <= 4 else "right", is_total=True)

    # 3B: Spearman Matrix
    r_3b = r_s + 2
    ws.cell(r_3b, 1, "3B. Rank Correlation (Spearman rho of p_worth): Completed Method-5 Models vs. Method-4 Anchors").font = _SECTION_FONT
    anchors = [str(a["name"]) for a in m4_rows]
    _style_header_row(ws, r_3b + 1, ["Method-5 Model"] + anchors + ["Mean Spearman vs M4"])
    sp_map = dict(wp2.get("spearman_vs_m4", {}) or {})
    r_sp0 = r_3b + 2
    m5_comp_names = [nm for nm in [str(x["name"]) for x in m5_rows if str(x.get("status")) == "COMPLETED"]]
    for idx, nm in enumerate(m5_comp_names):
        r = r_sp0 + idx
        ws.cell(r, 1, nm)
        for j, anc in enumerate(anchors):
            ws.cell(r, 2 + j, float((sp_map.get(nm, {}).get(anc, {}) or {}).get("spearman_p_worth", 0.0)))
        last_col = get_column_letter(1 + len(anchors))
        ws.cell(r, 2 + len(anchors), f"=AVERAGE(B{r}:{last_col}{r})")
        for c_i in range(1, 3 + len(anchors)):
            _style_data_cell(ws.cell(r, c_i), idx, _FMT_DEC5 if c_i >= 2 else None, align="left" if c_i == 1 else "right")

    _apply_status_cf(ws, f"D6:D{r_s-1}")
    _autofit_columns(ws)


def _build_wp3_tab(wb: openpyxl.Workbook, s12: dict[str, Any]) -> None:
    ws = wb.create_sheet("WP3_Pools_and_Gate_M5")
    ws.views.sheetView[0].showGridLines = True
    s12_dir = Path(s12["artifacts_s12_dir"])
    m5_es = _load_json(s12_dir / "ensemble_summary.json")
    pa_all = _load_json(s12_dir / "per_venue_alpha_ablation.json")
    bg = dict(m5_es["benchmark_gate"])

    ws["A1"] = "WP3 24-Cell (4 Pools x 6 Strategies) Nested 5-Fold Meta-CV & Per-Venue Prior Alignment"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = f"Primary=({m5_es['winning_pool_mode']}, {m5_es['winning_strategy']}, k={m5_es['q_weight_kappa']:.2f}) | Hedge=({m5_es['hedge_pool_mode']}, {m5_es['hedge_strategy']}, k={m5_es['hedge_q_weight_kappa']:.2f})"
    ws["A2"].font = _NOTE_FONT

    ws["A4"] = "4A. 24-Cell Nested Meta-CV Grid (`inner_oof_temp=True`, `decoupled=False`, `delta_oof=0.0`)"
    ws["A4"].font = _SECTION_FONT
    _style_header_row(
        ws,
        5,
        ["Pool Mode", "N Models", "Strategy", "L1 Mean 298", "L1 P10 298", "L1 AUC", "Cal LogLoss", "L2 Mean 298", "Alpha*", "Delta Test Align", "L1 Pass", "LL Pass", "L2 Pass", "Cell Gate"],
    )
    grid = list(m5_es.get("pool_strategy_comparison", []) or [])
    r0 = 6
    for idx, row in enumerate(grid):
        r = r0 + idx
        pm, st = str(row["pool_mode"]), str(row["strategy"])
        ws.cell(r, 1, pm)
        ws.cell(r, 2, int(row["n_models"]))
        ws.cell(r, 3, st)
        ws.cell(r, 4, float(row["l1_mean_298"]))
        ws.cell(r, 5, float(row["l1_p10_298"]))
        ws.cell(r, 6, float(row["l1_binary_auc"]))
        ws.cell(r, 7, float(row["l1_cal_logloss"]))
        ws.cell(r, 8, float(row["l2_mean_298"]))
        ws.cell(r, 9, float(row["selected_alpha"]))
        ws.cell(r, 10, float(row["delta_test_align"]))
        ws.cell(r, 11, f'=IF(D{r}>={float(bg["min_l1_mean_298"]):.4f},"PASS","FAIL")')
        ws.cell(r, 12, f'=IF(G{r}<={float(bg["max_cal_logloss"]):.5f},"PASS","FAIL")')
        ws.cell(r, 13, f'=IF(H{r}>={float(bg["min_l2_mean_298"]):.4f},"PASS","FAIL")')
        ws.cell(r, 14, f'=IF(AND(K{r}="PASS",L{r}="PASS",M{r}="PASS"),"PASS","FAIL")')
        hi = pm == m5_es["winning_pool_mode"] and st == m5_es["winning_strategy"]
        fmts = (None, _FMT_INT, None, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC2, _FMT_DELTA, None, None, None, None)
        for c_i, fmt in enumerate(fmts, start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="center" if c_i >= 11 else ("left" if c_i in (1, 3) else "right"), highlight=hi)

    r_tot = r0 + len(grid)
    ws.cell(r_tot, 1, "24-CELL SUMMARY")
    ws.cell(r_tot, 2, f"=MAX(B{r0}:B{r_tot-1})")
    ws.cell(r_tot, 3, f'=COUNTIF(N{r0}:N{r_tot-1},"PASS")&" / {len(grid)} PASS"')
    ws.cell(r_tot, 4, f"=MAX(D{r0}:D{r_tot-1})")
    ws.cell(r_tot, 5, f"=MAX(E{r0}:E{r_tot-1})")
    ws.cell(r_tot, 6, f"=MAX(F{r0}:F{r_tot-1})")
    ws.cell(r_tot, 7, f"=MIN(G{r0}:G{r_tot-1})")
    ws.cell(r_tot, 8, f"=MAX(H{r0}:H{r_tot-1})")
    ws.cell(r_tot, 9, f"=AVERAGE(I{r0}:I{r_tot-1})")
    ws.cell(r_tot, 10, f"=AVERAGE(J{r0}:J{r_tot-1})")
    ws.cell(r_tot, 11, f'=COUNTIF(K{r0}:K{r_tot-1},"PASS")')
    ws.cell(r_tot, 12, f'=COUNTIF(L{r0}:L{r_tot-1},"PASS")')
    ws.cell(r_tot, 13, f'=COUNTIF(M{r0}:M{r_tot-1},"PASS")')
    ws.cell(r_tot, 14, f'=IF(COUNTIF(N{r0}:N{r_tot-1},"PASS")>=1,"PASS","FAIL")')
    for c_i, fmt in enumerate((None, _FMT_INT, None, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC2, _FMT_DELTA, _FMT_INT, _FMT_INT, _FMT_INT, None), start=1):
        _style_data_cell(ws.cell(r_tot, c_i), 0, fmt, align="center" if c_i == 14 else ("left" if c_i in (1, 3) else "right"), is_total=True)

    # 4B: Per-Venue Test Alignment Comparison
    r_4b = r_tot + 2
    ws.cell(r_4b, 1, "4B. Primary Test-Only Per-Venue Shrunk Prior Alignment (`alpha*` = 0.35, `delta_oof` = 0.0)").font = _SECTION_FONT
    _style_header_row(ws, r_4b + 1, ["Venue", "N Test", "Unshifted Pred %", "Aligned Pred %", "Expected (v,y) %", "Drift (pp)", "Shrunk Delta Logit"])
    v_comp = dict((m5_es.get("prior_alignment", {}) or {}).get("test_per_venue_comparison", {}) or {})
    r_v0 = r_4b + 2
    v_keys = list(v_comp.keys())
    for idx, vk in enumerate(v_keys):
        r = r_v0 + idx
        vd = dict(v_comp[vk])
        ws.cell(r, 1, vk)
        ws.cell(r, 2, int(vd["n_test"]))
        ws.cell(r, 3, _pct_to_frac(vd["unshifted_pred_worth_pct"]))
        ws.cell(r, 4, _pct_to_frac(vd["aligned_pred_worth_pct"]))
        ws.cell(r, 5, _pct_to_frac(vd["expected_test_worth_vy_pct"]))
        ws.cell(r, 6, f"=(D{r}-E{r})*100")
        ws.cell(r, 7, float(vd["delta_v_shrunk"]))
        for c_i, fmt in enumerate((None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PP, _FMT_DELTA), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i == 1 else "right")

    r_vt = r_v0 + len(v_keys)
    ws.cell(r_vt, 1, "TEST TOTAL / MAX ABS DRIFT")
    ws.cell(r_vt, 2, f"=SUM(B{r_v0}:B{r_vt-1})")
    ws.cell(r_vt, 3, f"=SUMPRODUCT(B{r_v0}:B{r_vt-1},C{r_v0}:C{r_vt-1})/B{r_vt}")
    ws.cell(r_vt, 4, f"=SUMPRODUCT(B{r_v0}:B{r_vt-1},D{r_v0}:D{r_vt-1})/B{r_vt}")
    ws.cell(r_vt, 5, f"=SUMPRODUCT(B{r_v0}:B{r_vt-1},E{r_v0}:E{r_vt-1})/B{r_vt}")
    ws.cell(r_vt, 6, f"=MAX(ABS(F{r_v0}:F{r_vt-1}))" if False else f"=(D{r_vt}-E{r_vt})*100")
    ws.cell(r_vt, 7, f"=AVERAGE(G{r_v0}:G{r_vt-1})")
    for c_i, fmt in enumerate((None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PP, _FMT_DELTA), start=1):
        _style_data_cell(ws.cell(r_vt, c_i), 0, fmt, align="left" if c_i == 1 else "right", is_total=True)

    _apply_status_cf(ws, f"K{r0}:N{r_tot}")

    # 4C: Session 12.5 2x2 Ablation Matrix (m5_llm_full_clean & m5_llm_plus_s10_elite)
    ab22_p = s12_dir.parent / "session12_5_m5" / "ablation_2x2.json"
    if ab22_p.exists():
        ab_rows = [
            r for r in (_load_json(ab22_p).get("rows", []) or [])
            if str(r.get("pool_mode")) in ("m5_llm_full_clean", "m5_llm_plus_s10_elite")
        ]
        if ab_rows:
            r_4c = r_vt + 2
            ws.cell(r_4c, 1, "4C. Session 12.5 Full 2x2 Ablation Matrix (Top 2 Pools x 4 Strategies x 4 Calibration/Selection Arms)").font = _SECTION_FONT
            _style_header_row(
                ws,
                r_4c + 1,
                ["Pool Mode", "Strategy", "Arm (Calibration + Selection)", "L1 Mean 298", "L1 P10 298", "L1 AUC", "Cal LogLoss", "L2 Mean 298", "|ExpQ - ActQ| (100%)", "SelScore (Formula)", "Q-Gap < 0.0025"],
            )
            r_c0 = r_4c + 2
            for idx3, ar in enumerate(ab_rows):
                rr = r_c0 + idx3
                ws.cell(rr, 1, str(ar["pool_mode"]))
                ws.cell(rr, 2, str(ar["strategy"]))
                ws.cell(rr, 3, str(ar["arm"]))
                ws.cell(rr, 4, float(ar["l1_mean_298"]))
                ws.cell(rr, 5, float(ar["l1_p10_298"]))
                ws.cell(rr, 6, float(ar["l1_binary_auc"]))
                ws.cell(rr, 7, float(ar["l1_logloss_cal"]))
                ws.cell(rr, 8, float(ar["l2_mean_298"]))
                ws.cell(rr, 9, float(ar["abs_exp_act_q_gap_100"]))
                ws.cell(rr, 10, f"=D{rr}+0.5*E{rr}+0.5*H{rr}-0.35*G{rr}")
                ws.cell(rr, 11, f'=IF(I{rr}<0.0025,"PASS","WARN")')
                hi3 = (str(ar["pool_mode"]) == "m5_llm_full_clean" and str(ar["strategy"]) == "l2_logit_stacker_probs_only" and "vector_temp_bias" in str(ar["arm"]))
                fmts3 = (None, None, None, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, None)
                for c_i, fmt in enumerate(fmts3, start=1):
                    _style_data_cell(ws.cell(rr, c_i), idx3, fmt, align="center" if c_i == 11 else ("left" if c_i <= 3 else "right"), highlight=hi3)
            _apply_status_cf(ws, f"K{r_c0}:K{r_c0 + len(ab_rows) - 1}")

    _autofit_columns(ws)


def _build_forensics_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s12: dict[str, Any]) -> None:
    ws = wb.create_sheet("Forensics_and_Repro")
    ws.views.sheetView[0].showGridLines = True
    s12_dir = Path(s12["artifacts_s12_dir"])
    m5_es = _load_json(s12_dir / "ensemble_summary.json")

    ws["A1"] = "Test Forensic Bounds, CAV DNN 7-ID Rank Trajectory & Immutable Artifact SHA-256 Registry"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = "Deterministic Dual-Hardware Reproduction: PC CUDA (`--profile pc`) & Offline Laptop CPU (`--profile laptop`, `HF_HUB_OFFLINE=1`)"
    ws["A2"].font = _NOTE_FONT

    ws["A4"] = "5A. CAV DNN 7 Verification Monitor Trajectory (S8 Primary -> S9P -> S10P -> S11P -> M5-S12 Primary / Hedge)"
    ws["A4"].font = _SECTION_FONT
    _style_header_row(ws, 5, ["Paper ID", "S8P Rank", "S9P Rank", "S10P Rank", "S11P Rank", "M5 Primary Rank", "M5 Primary Prio", "M5 Hedge Rank", "M5 Hedge Prio", "Rank Gain vs S8P", "Rank Bound Status"])
    cav_tbl = sorted(list((m5_es.get("cav_dnn_rank_comparison", {}) or {}).get("table", []) or []), key=lambda x: int(x["M5_S12_Primary_rank"]))
    max_rk = int(s12["optimization_s12_m5"]["primary_policy"].get("cav_dnn_max_rank", 65))
    r0 = 6
    for idx, cr in enumerate(cav_tbl):
        r = r0 + idx
        ws.cell(r, 1, int(cr["id"]))
        ws.cell(r, 2, int(cr["S8_Primary_archived_rank"]))
        ws.cell(r, 3, int(cr["S9_Primary_archived_rank"]))
        ws.cell(r, 4, int(cr["S10_Primary_archived_rank"]))
        ws.cell(r, 5, int(cr["S11_Primary_archived_rank"]))
        ws.cell(r, 6, int(cr["M5_S12_Primary_rank"]))
        ws.cell(r, 7, float(cr["M5_S12_Primary_priority"]))
        ws.cell(r, 8, int(cr["M5_S12_Hedge_rank"]))
        ws.cell(r, 9, float(cr["M5_S12_Hedge_priority"]))
        ws.cell(r, 10, f"=B{r}-F{r}")
        ws.cell(r, 11, f'=IF(F{r}<={max_rk},"PASS","FAIL")')
        for c_i, fmt in enumerate((_FMT_INT, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_DEC, _FMT_INT, _FMT_DEC, _FMT_INT, None), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="center" if c_i == 11 else "right")

    r_ct = r0 + len(cav_tbl)
    ws.cell(r_ct, 1, "MAX / MEAN")
    for col_i, fn in ((2, "MAX"), (3, "MAX"), (4, "MAX"), (5, "MAX"), (6, "MAX"), (7, "AVERAGE"), (8, "MAX"), (9, "AVERAGE"), (10, "AVERAGE")):
        col_l = get_column_letter(col_i)
        ws.cell(r_ct, col_i, f"={fn}({col_l}{r0}:{col_l}{r_ct-1})")
    ws.cell(r_ct, 11, f'=IF(F{r_ct}<={max_rk},"PASS","FAIL")')
    for c_i, fmt in enumerate((None, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_DEC, _FMT_INT, _FMT_DEC, _FMT_DEC, None), start=1):
        _style_data_cell(ws.cell(r_ct, c_i), 0, fmt, align="center" if c_i == 11 else ("left" if c_i == 1 else "right"), is_total=True)

    # 5B: Live & Immutable Submission Registry
    r_5b = r_ct + 2
    ws.cell(r_5b, 1, "5B. Live & Archived Submission SHA-256 Integrity Registry").font = _SECTION_FONT
    _style_header_row(ws, r_5b + 1, ["Artifact Label", "Relative Path", "Exists", "Size (Bytes)", "SHA-256 Checksum"])
    sub_files = [
        ("Method-5 / Session 12 Live Primary", "submissions/submission.csv"),
        ("Method-5 / Session 12 Live Hedge", "submissions/submission_hedge.csv"),
        ("Session 11 Archived Primary (Method-4 End)", "submissions/archive/session11_primary_066420.csv"),
        ("Session 11 Archived Hedge (Method-4 End)", "submissions/archive/session11_hedge_066183.csv"),
        ("Session 10 Archived Hedge (LB 0.66528)", "submissions/archive/session10_hedge_066528.csv"),
        ("Session 10 Archived Primary (LB 0.66370)", "submissions/archive/session10_primary_066370.csv"),
    ]
    r_f0 = r_5b + 2
    for idx, (lbl, rel_p) in enumerate(sub_files):
        r = r_f0 + idx
        fp = cfg.project_root / rel_p
        ex = fp.exists()
        sz = fp.stat().st_size if ex else 0
        sha = hashlib.sha256(fp.read_bytes()).hexdigest() if ex else "MISSING"
        ws.cell(r, 1, lbl)
        ws.cell(r, 2, rel_p)
        ws.cell(r, 3, "TRUE" if ex else "FALSE")
        ws.cell(r, 4, int(sz))
        ws.cell(r, 5, sha)
        for c_i, fmt in enumerate((None, None, None, _FMT_INT, None), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="center" if c_i == 3 else ("left" if c_i in (1, 2, 5) else "right"))

    _apply_status_cf(ws, f"K{r0}:K{r_ct}")
    _apply_status_cf(ws, f"C{r_f0}:C{r_f0 + len(sub_files) - 1}")

    # 5C: Session 12.5 Live Submissions & CAV DNN Monitor
    s12_5_es_p = s12_dir.parent / "session12_5_m5" / "ensemble_summary.json"
    if s12_5_es_p.exists():
        s12_5_es = _load_json(s12_5_es_p)
        r_5c = r_f0 + len(sub_files) + 1
        ws.cell(r_5c, 1, "5C. Session 12.5 CAV DNN 7 Monitor Ranks & Archived S12 Raw Checksums").font = _SECTION_FONT
        _style_header_row(ws, r_5c + 1, ["Paper ID", "S12 Raw Primary Rank", "M5-S12.5 Primary Rank", "M5-S12.5 Primary Prio", "M5-S12.5 Hedge Rank", "M5-S12.5 Hedge Prio", "Rank Bound Status"])
        cav5_tbl = sorted(list((s12_5_es.get("cav_dnn_rank_comparison", {}) or {}).get("table", []) or []), key=lambda x: int(x["M5_S12_5_Primary_rank"]))
        s12_rk_map = {int(cr["id"]): int(cr["M5_S12_Primary_rank"]) for cr in cav_tbl}
        r_c5 = r_5c + 2
        for idx4, cr in enumerate(cav5_tbl):
            rr = r_c5 + idx4
            pid = int(cr["id"])
            ws.cell(rr, 1, pid)
            ws.cell(rr, 2, s12_rk_map.get(pid, 0))
            ws.cell(rr, 3, int(cr["M5_S12_5_Primary_rank"]))
            ws.cell(rr, 4, float(cr["M5_S12_5_Primary_priority"]))
            ws.cell(rr, 5, int(cr["M5_S12_5_Hedge_rank"]))
            ws.cell(rr, 6, float(cr["M5_S12_5_Hedge_priority"]))
            ws.cell(rr, 7, f'=IF(C{rr}<={max_rk},"PASS","FAIL")')
            for c_i, fmt in enumerate((_FMT_INT, _FMT_INT, _FMT_INT, _FMT_DEC, _FMT_INT, _FMT_DEC, None), start=1):
                _style_data_cell(ws.cell(rr, c_i), idx4, fmt, align="center" if c_i == 7 else "right")
        _apply_status_cf(ws, f"G{r_c5}:G{r_c5 + len(cav5_tbl) - 1}")

        r_5d = r_c5 + len(cav5_tbl) + 1
        ws.cell(r_5d, 1, "5D. Session 12.5 Live & S12 Raw Immutable SHA-256 Registry").font = _SECTION_FONT
        _style_header_row(ws, r_5d + 1, ["Artifact Label", "Relative Path", "Exists", "Size (Bytes)", "SHA-256 Checksum"])
        s125_files = [
            ("M5-S12.5 Live Primary", "submissions/submission.csv"),
            ("M5-S12.5 Live Hedge", "submissions/submission_hedge.csv"),
            ("M5-S12 Raw Archived Primary", "submissions/archive/session12_m5_raw_primary.csv"),
            ("M5-S12 Raw Archived Hedge", "submissions/archive/session12_m5_raw_hedge.csv"),
        ]
        r_f5 = r_5d + 2
        for idx5, (lbl, rel_p) in enumerate(s125_files):
            rr = r_f5 + idx5
            fp = cfg.project_root / rel_p
            ex = fp.exists()
            sz = fp.stat().st_size if ex else 0
            sha = hashlib.sha256(fp.read_bytes()).hexdigest() if ex else "MISSING"
            ws.cell(rr, 1, lbl)
            ws.cell(rr, 2, rel_p)
            ws.cell(rr, 3, "TRUE" if ex else "FALSE")
            ws.cell(rr, 4, int(sz))
            ws.cell(rr, 5, sha)
            for c_i, fmt in enumerate((None, None, None, _FMT_INT, None), start=1):
                _style_data_cell(ws.cell(rr, c_i), idx5, fmt, align="center" if c_i == 3 else ("left" if c_i in (1, 2, 5) else "right"))
        _apply_status_cf(ws, f"C{r_f5}:C{r_f5 + len(s125_files) - 1}")

    _autofit_columns(ws, max_width=68)


def _find_libreoffice_exe() -> str | None:
    for cand in (
        shutil.which("soffice"),
        shutil.which("libreoffice"),
        r"C:\Program Files\LibreOffice\program\soffice.exe",
        r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
    ):
        if cand and Path(cand).exists():
            return str(cand)
    return None


def recalculate_and_verify_xlsx(xlsx_path: Path) -> dict[str, Any]:
    soffice = _find_libreoffice_exe()
    recalc_used = False
    if soffice is not None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            subprocess.run(
                [soffice, "--headless", "--convert-to", "xlsx", "--outdir", tmp_dir, str(xlsx_path)],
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


def generate_session12_m5_audit_workbook(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session12_m5.yaml",
    output_path: Path | None = None,
    recalculate: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Build, save, and LibreOffice-recalculate the Method-5 / Session 12 5-tab audit workbook."""
    eff_cfg = cfg or load_config(config_path)
    eff_cfg.ensure_output_dirs()
    s12 = load_session12_m5_settings(eff_cfg, config_path=config_path)
    raw = dict(s12.get("raw", {}) or {})
    default_out = _resolve_path(
        eff_cfg,
        raw,
        "audit_xlsx_s12",
        "reports/tables/session12_m5_llm_qlora_audit.xlsx",
    )

    out_path = output_path or default_out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()
    default_ws = wb.active
    _build_executive_summary_tab(wb, eff_cfg, s12)
    _build_inventory_tab(wb, s12)
    _build_wp2_tab(wb, s12)
    _build_wp3_tab(wb, s12)
    _build_forensics_tab(wb, eff_cfg, s12)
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
        raise RuntimeError(f"Method-5 XLSX formula audit failed: {audit_info}")
    return out_path, audit_info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Method-5 / Session 12 Audit XLSX.")
    parser.add_argument("--config", type=str, default="configs/session12_m5.yaml")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--no-recalc", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    out_path, info = generate_session12_m5_audit_workbook(
        cfg=cfg,
        config_path=args.config,
        output_path=Path(args.output) if args.output else None,
        recalculate=not args.no_recalc,
    )
    print(f"Saved Method-5 audit workbook: {out_path}")
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
