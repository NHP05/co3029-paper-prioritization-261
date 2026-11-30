"""Generate Session 11 Cross-Encoder & Venue-Meta Audit Workbook (5 Tabs, Arial, Dynamic Formulas).

Outputs ``reports/tables/session11_cross_encoder_and_venue_meta_audit.xlsx`` with 5 tabs:
1. ``Executive_Summary``
2. ``Cross_Encoders_and_Ablations``
3. ``Stage2_v6_and_Quality_Floor``
4. ``Meta_Grid_30Cells_and_Align``
5. ``CAV_DNN_and_Repro``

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

import numpy as np
import openpyxl
import pandas as pd
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from src.optimization.caruana_ensemble import load_session11_settings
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
_FMT_DEC1 = "0.0"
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
    for word in ("PASS", "ADMITTED", "TRUE", "COMPLETED"):
        ws.conditional_formatting.add(
            cell_range,
            CellIsRule(
                operator="equal",
                formula=[f'"{word}"'],
                fill=_PASS_FILL,
                font=Font(name=_FONT_FAMILY, size=10, bold=True, color="22543D"),
            ),
        )
    for word in ("FAIL", "REJECTED", "FALSE", "ABORTED_FOLD0_GUARD"):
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


def _subvenue_from_es(es: dict[str, Any], variant_key: str, slot: str) -> tuple[Any, Any, Any, Any]:
    sub = es.get(variant_key, {}) or {}
    if "subvenue_lics_main" in sub:
        return (
            float(sub["subvenue_lics_main"]),
            float(sub["subvenue_cav_main"]),
            float(sub["subvenue_kr_main"]),
            float(sub["subvenue_lpnmr_main"]),
        )
    csa = (es.get("canonical_subvenue_aucs", {}) or {}).get(slot, {}) or {}
    if csa:
        return (
            float(csa.get("lics_main", 0.0)),
            float(csa.get("cav_main", 0.0)),
            float(csa.get("kr_main", 0.0)),
            float(csa.get("lpnmr_main", 0.0)),
        )
    return ("—", "—", "—", "—")


def _build_executive_summary_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s11: dict[str, Any]) -> None:
    ws = wb.create_sheet("Executive_Summary")
    ws.views.sheetView[0].showGridLines = True

    raw = dict(s11.get("raw", {}) or {})
    s11_dir = Path(s11["artifacts_s11_dir"])
    s10_dir = _resolve_path(cfg, raw, "artifacts_s10_dir", "artifacts/session10")
    s9_dir = _resolve_path(cfg, raw, "artifacts_s9_dir", "artifacts/session9")
    s8_dir = _resolve_path(cfg, raw, "artifacts_s8_dir", "artifacts/session8")
    s6_dir = _resolve_path(cfg, raw, "artifacts_s6_dir", "artifacts/session6")
    s4_dir = _resolve_path(cfg, raw, "artifacts_s4_dir", "artifacts/session4")
    s2_dir = _resolve_path(cfg, raw, "artifacts_s2_dir", "artifacts/session2")
    s1_dir = _resolve_path(cfg, raw, "artifacts_dir", "artifacts/session1")

    s11_es = _load_json(s11_dir / "ensemble_summary.json")
    s10_es = _load_json(s10_dir / "ensemble_summary.json")
    s9_es = _load_json(s9_dir / "ensemble_summary.json")
    s8_es = _load_json(s8_dir / "ensemble_summary.json")
    s6_es = _load_json(s6_dir / "ensemble_summary.json")
    s4_es = _load_json(s4_dir / "ensemble_summary.json")
    s2_es = _load_json(s2_dir / "ensemble_summary.json")
    s1_sum = _load_json(s1_dir / "session1_summary.json")
    audit_v6 = _load_json(s11_dir / "stage2_full2494_v6_audit.json")
    wp2_comp = _load_json(s11_dir / "wp2_stage2_v6_comparison.json")

    ws["A1"] = "CO3029 Paper Reading Priority — Session 11 Cross-Encoder Scaling & Venue-Meta Executive Summary"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = (
        f"Source: artifacts/session11/ensemble_summary.json | calibration_source={s11_es.get('calibration_source')} | "
        f"inner_oof_temp_used={s11_es.get('inner_oof_temp_used')} | decoupled={s11_es.get('decoupled')} | "
        f"delta_oof={s11_es.get('delta_oof')} | alpha*={s11_es.get('selected_alpha')} | seed={s11.get('seed')}"
    )
    ws["A2"].font = _NOTE_FONT

    # 1A: WP1-WP4 Summary
    ws["A4"] = "1A. Session 11 Work Packages (Direction B Non-LLM <= 568M Params, Zero Generative LLMs)"
    ws["A4"].font = _SECTION_FONT
    _style_header_row(ws, 5, ["Work Package", "Component", "Prior Baseline (S10)", "Session 11 Implementation", "Verified Result"])

    adm_map = {m["name"]: m for m in s11_es["admitted_models"]}
    rej_map = {m["name"]: m for m in s11_es["rejected_models"]}
    ce3 = adm_map["ft_ce_pair_persona_bgem3_v6_3seed"]
    ce_s10 = adm_map["ft_cross_encoder_persona_bge_v5"]
    arc = adm_map["ft_arctic_embed_l_v2_v6"]
    lgb6 = adm_map["lgbm_v6_residual_bc_clean"]
    vsp6 = adm_map["venue_specialist_routed_v6"]
    fp = dict(s11_es["forensic_primary"])
    fh = dict(s11_es["forensic_hedge"])

    wps = [
        (
            "WP1 + Step 1B",
            "Cross-Encoder Family Scaling & 3-Seed Rescue",
            f"S10 1-seed CE L1={ce_s10['l1_mean_298']:.5f}, L2={ce_s10['l2_mean_298']:.5f}",
            f"4 negative ablations audited (vPersona/RAG/mxbai/bge-reranker-large Fold-0 abort); 3-seed Pair-Persona BGE-M3 + Arctic-Embed-L-v2",
            f"3-seed CE L2={ce3['l2_mean_298']:.5f} ({ce3['l2_mean_298'] - ce_s10['l2_mean_298']:+.5f} vs S10), AUC={ce3['l1_binary_auc']:.5f}; Arctic AUC={arc['l1_binary_auc']:.5f}",
        ),
        (
            "WP2",
            "Clean Stage-2 Bridge v6 & 4 Stage-2 v6 Models",
            "S8 Bridge v4 had weak encoders (<0.785) & 273+ cols",
            f"{audit_v6['n_total_cols']} cols ({audit_v6['n_block_a_cols']} Block A, {audit_v6['n_block_b_cols']} B, {audit_v6['n_block_c_cols']} C), 0 enc <0.785; 4 v6 models incl. Soft-Routed Specialist",
            f"lgbm_v6 L1={lgb6['l1_mean_298']:.5f}, AUC={lgb6['l1_binary_auc']:.5f}; venue_specialist L2={vsp6['l2_mean_298']:.5f} (#1 Stage-2 L2)",
        ),
        (
            "WP3",
            "30-Cell Meta-CV, Venue-Gated Stacker & Tri-Meta Blend",
            f"S10 Hedge L1={s10_es['nested_hedge']['mean_298']:.5f}, CalLL={s10_es['nested_hedge']['logloss_cal']:.5f}, L2={s10_es['layer2_hedge']['mean_298']:.5f}",
            "5 pools x 6 strategies (30 cells), inner-OOF T, C_venue shrinkage proof (C_venue=0 in 24/25 pool-folds), Tri-Meta SLSQP",
            f"S11 Primary L1={s11_es['nested_primary']['mean_298']:.5f}, CalLL={s11_es['nested_primary']['logloss_cal']:.5f}, L2={s11_es['layer2_ensemble']['mean_298']:.5f}, a*={s11_es['selected_alpha']:.2f}",
        ),
        (
            "WP4",
            "CLI + 2 PNGs + 5-Tab Audit XLSX + Report + E2E Tests",
            "Session 10 WP4 artifacts",
            "main.py --config configs/session11.yaml, 2x 300-DPI PNG, 5-tab LibreOffice XLSX, REPORT.md/pdf, offline parity tests",
            f"Gate 11 PASS; Primary kept {fp['test_kept_pct']:.2f}% ({fp['test_kept_count']}/596), Hedge {fh['test_kept_pct']:.2f}% ({fh['test_kept_count']}/596), CAV max rank #{s11_es['benchmark_gate']['primary_cav_dnn_max_rank']}",
        ),
    ]
    for idx, row in enumerate(wps):
        r = 6 + idx
        for c_i, val in enumerate(row, start=1):
            ws.cell(r, c_i, val)
            _style_data_cell(ws.cell(r, c_i), idx, align="left")

    # 1B: 11-Session Ceiling Audit Table
    r_1b_sec = 11
    ws.cell(r_1b_sec, 1, "1B. 11-Session Direction B Ceiling Progression (S1 -> S11 Primary & Hedge + Sub-Venue AUCs)").font = _SECTION_FONT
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
            "LICS AUC",
            "CAV AUC",
            "KR AUC",
            "LPNMR AUC",
            "L1 Cal LogLoss",
            "L2 Mean 298",
            "Delta L1 vs S10H",
            "Delta L2 vs S10H",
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
    s11_np, s11_nh = s11_es["nested_primary"], s11_es["nested_hedge"]
    s11_l2p, s11_l2h = s11_es["layer2_ensemble"], s11_es["layer2_hedge"]
    orc = s11_es["oracle"]

    prog_rows = [
        ("S1 SparseLinear Baseline", "268 dense cols | L1 5x5 / L2 5-fold", s1_b["mean_298"], s1_b["std_298"], s1_b["p10_298"], s1_b["mean_Q"], s1_b["mean_R"], _pct_to_frac(s1_b["mean_kept_pct"]), s1_b["binary_auc"], s1_b["spearman_rho"], ("—", "—", "—", "—"), s1_b["oof_logloss_cal"], s1_l2["mean_298"], False),
        ("S2 7-Fam Nested (Archived)", "LB 0.63457 | Classical ML", s2_np["mean_298"], s2_np["std_298"], s2_np["p10_298"], s2_np["mean_Q"], s2_np["mean_R"], _pct_to_frac(s2_np["mean_kept_pct"]), s2_np["binary_auc"], s2_np["spearman_rho"], ("—", "—", "—", "—"), s2_np["logloss_cal"], s2_l2["mean_298"], False),
        ("S4 8-Fam Nested (Archived)", "LB 0.64702 | Enrichment v2", s4_np["mean_298"], s4_np["std_298"], s4_np["p10_298"], s4_np["mean_Q"], s4_np["mean_R"], _pct_to_frac(s4_np["mean_kept_pct"]), s4_np["binary_auc"], s4_np["spearman_rho"], ("—", "—", "—", "—"), s4_np["logloss_cal"], s4_l2["mean_298"], False),
        ("S6 Nested Primary (Archived)", "LB 0.64975 / Hedge 0.65023", s6_np["mean_298"], s6_np["std_298"], s6_np["p10_298"], s6_np["mean_Q"], s6_np["mean_R"], _pct_to_frac(s6_np["mean_kept_pct"]), s6_np["binary_auc"], s6_np["spearman_rho"], ("—", "—", "—", "—"), s6_np["logloss_cal"], s6_l2["mean_298"], False),
        ("S8 Nested Primary (Archived)", "LB 0.64504 | override_decoupled", s8_np["mean_298"], s8_np["std_298"], s8_np["p10_298"], s8_np["mean_Q"], s8_np["mean_R"], _pct_to_frac(s8_np["mean_kept_pct"]), s8_np["binary_auc"], s8_np["spearman_rho"], _subvenue_from_es(s8_es, "nested_primary", "primary"), s8_np["logloss_cal"], s8_l2p["mean_298"], False),
        ("S8 Nested Hedge (Archived)", "LB 0.65108 | prob_derived (k=1.05)", s8_nh["mean_298"], s8_nh["std_298"], s8_nh["p10_298"], s8_nh["mean_Q"], s8_nh["mean_R"], _pct_to_frac(s8_nh["mean_kept_pct"]), s8_nh["binary_auc"], s8_nh["spearman_rho"], _subvenue_from_es(s8_es, "nested_hedge", "hedge"), s8_nh["logloss_cal"], s8_l2h["mean_298"], False),
        ("S9 Nested Primary (Archived)", "LB 0.65492 | anti_dc_11 hybrid", s9_np["mean_298"], s9_np["std_298"], s9_np["p10_298"], s9_np["mean_Q"], s9_np["mean_R"], _pct_to_frac(s9_np["mean_kept_pct"]), s9_np["binary_auc"], s9_np["spearman_rho"], _subvenue_from_es(s9_es, "nested_primary", "primary"), s9_np["logloss_cal"], s9_l2p["mean_298"], False),
        ("S9 Nested Hedge (Archived)", "LB 0.65481 | l2_logit_stacker", s9_nh["mean_298"], s9_nh["std_298"], s9_nh["p10_298"], s9_nh["mean_Q"], s9_nh["mean_R"], _pct_to_frac(s9_nh["mean_kept_pct"]), s9_nh["binary_auc"], s9_nh["spearman_rho"], _subvenue_from_es(s9_es, "nested_hedge", "hedge"), s9_nh["logloss_cal"], s9_l2h["mean_298"], False),
        ("S10 Nested Primary (Archived)", f"LB 0.66370 | {s10_es['winning_pool_mode']} | {s10_es['winning_strategy']}", s10_np["mean_298"], s10_np["std_298"], s10_np["p10_298"], s10_np["mean_Q"], s10_np["mean_R"], _pct_to_frac(s10_np["mean_kept_pct"]), s10_np["binary_auc"], s10_np["spearman_rho"], _subvenue_from_es(s10_es, "nested_primary", "primary"), s10_np["logloss_cal"], s10_l2p["mean_298"], False),
        ("S10 Nested Hedge (Archived)", f"LB 0.66528 | {s10_es['hedge_pool_mode']} | {s10_es['hedge_strategy']}", s10_nh["mean_298"], s10_nh["std_298"], s10_nh["p10_298"], s10_nh["mean_Q"], s10_nh["mean_R"], _pct_to_frac(s10_nh["mean_kept_pct"]), s10_nh["binary_auc"], s10_nh["spearman_rho"], _subvenue_from_es(s10_es, "nested_hedge", "hedge"), s10_nh["logloss_cal"], s10_l2h["mean_298"], False),
        ("S11 Nested Primary (Live)", f"{s11_es['winning_pool_mode']} | {s11_es['winning_strategy']} | k={s11_es['q_weight_kappa']:.2f}", s11_np["mean_298"], s11_np["std_298"], s11_np["p10_298"], s11_np["mean_Q"], s11_np["mean_R"], _pct_to_frac(s11_np["mean_kept_pct"]), s11_np["binary_auc"], s11_np["spearman_rho"], _subvenue_from_es(s11_es, "nested_primary", "primary"), s11_np["logloss_cal"], s11_l2p["mean_298"], True),
        ("S11 Nested Hedge (Live)", f"{s11_es['hedge_pool_mode']} | {s11_es['hedge_strategy']} | k={s11_es['hedge_q_weight_kappa']:.2f}", s11_nh["mean_298"], s11_nh["std_298"], s11_nh["p10_298"], s11_nh["mean_Q"], s11_nh["mean_R"], _pct_to_frac(s11_nh["mean_kept_pct"]), s11_nh["binary_auc"], s11_nh["spearman_rho"], _subvenue_from_es(s11_es, "nested_hedge", "hedge"), s11_nh["logloss_cal"], s11_l2h["mean_298"], True),
        ("Oracle Keep-All (y >= 1)", "Theoretical Floor", orc["keep_all_mean_298"], orc["keep_all_std_298"], 0.0, orc["keep_all_mean_Q"], orc["keep_all_mean_R"], 1.0, 0.5, 0.0, ("—", "—", "—", "—"), 0.0, 0.0, False),
        ("Oracle Cut (y > 1 Ceiling)", "Theoretical Ceiling", orc["oracle_mean_298"], orc["oracle_std_298"], 0.0, orc["oracle_mean_Q"], orc["oracle_mean_R"], _pct_to_frac(orc["oracle_mean_kept_pct"]), 1.0, 1.0, ("—", "—", "—", "—"), 0.0, 0.0, False),
    ]

    r_start = r_1b_hdr + 1
    r_s10_h = r_start + 9
    r_s11_p = r_start + 10
    r_s11_h = r_start + 11
    r_orc = r_start + len(prog_rows) - 1

    for idx, row in enumerate(prog_rows):
        r = r_start + idx
        name, ctx, m298, s298, p10, mq, mr, mk, auc, rho, sv_tuple, ll, l2, hi = row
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
        for sv_i, sv_val in enumerate(sv_tuple):
            ws.cell(r, 11 + sv_i, sv_val)
        ws.cell(r, 15, float(ll))
        ws.cell(r, 16, float(l2))
        ws.cell(r, 17, f"=C{r}-$C${r_s10_h}")
        ws.cell(r, 18, f"=P{r}-$P${r_s10_h}")
        ws.cell(r, 19, f"=IFERROR(C{r}/$C${r_orc},0)")
        fmts = (
            None, None, _FMT_DEC5, _FMT_DEC, _FMT_DEC5, _FMT_DEC, _FMT_DEC,
            _FMT_PCT, _FMT_DEC, _FMT_DEC,
            _FMT_DEC if isinstance(sv_tuple[0], float) else None,
            _FMT_DEC if isinstance(sv_tuple[1], float) else None,
            _FMT_DEC if isinstance(sv_tuple[2], float) else None,
            _FMT_DEC if isinstance(sv_tuple[3], float) else None,
            _FMT_DEC5, _FMT_DEC5, _FMT_DELTA, _FMT_DELTA, _FMT_PCT,
        )
        for c_i, fmt in enumerate(fmts, start=1):
            al = "left" if c_i <= 2 else ("center" if 11 <= c_i <= 14 and not isinstance(sv_tuple[c_i - 11], float) else "right")
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align=al, highlight=hi)

    # 1C: Gate 11 Audit (Empirical Pareto Gate 11 + Aspirational North Star + Invariants)
    r_1c_sec = r_orc + 2
    ws.cell(r_1c_sec, 1, "1C. Session 11 Gate 11 Audit (Empirical Pareto vs. Aspirational Ceiling, Policies & Zero-Leakage Invariants)").font = _SECTION_FONT
    r_1c_hdr = r_1c_sec + 1
    _style_header_row(ws, r_1c_hdr, ["Gate / Specification Field", "Observed Value", "Bound / Reference", "Delta vs Bound", "Status"])

    bench = dict(s11_es["benchmark_gate"])
    opt_s11 = dict(s11["optimization_s11"])
    p_pol = dict(opt_s11["primary_policy"])
    h_pol = dict(opt_s11["hedge_policy"])

    r_g = r_1c_hdr + 1
    gate_rows = [
        ("Empirical Gate 11: Primary L1 Mean 298", f"=C{r_s11_p}", float(bench["min_l1_mean_298"]), f"=B{r_g}-C{r_g}", f'=IF(B{r_g}>=C{r_g},"PASS","FAIL")', _FMT_DEC5, _FMT_DELTA),
        ("Empirical Gate 11: Primary L1 Cal LogLoss", f"=O{r_s11_p}", float(bench["max_cal_logloss"]), f"=B{r_g+1}-C{r_g+1}", f'=IF(B{r_g+1}<=C{r_g+1},"PASS","FAIL")', _FMT_DEC5, _FMT_DELTA),
        ("Empirical Gate 11: Primary L2 Author-Group 298", f"=P{r_s11_p}", float(bench["min_l2_mean_298"]), f"=B{r_g+2}-C{r_g+2}", f'=IF(B{r_g+2}>=C{r_g+2},"PASS","FAIL")', _FMT_DEC5, _FMT_DELTA),
        ("Overall Empirical Pareto Gate 11 (3/3)", f'=IF(AND(E{r_g}="PASS",E{r_g+1}="PASS",E{r_g+2}="PASS"),"PASS","FAIL")', "Beats S10 Hedge (0.66528) on L1, CalLL & L2", "—", f"=B{r_g+3}", None, None),
        ("S11 Primary vs S10 Hedge Simultaneous Gain (L1 / CalLL / L2)", f'=IF(AND(C{r_s11_p}>C{r_s10_h},O{r_s11_p}<O{r_s10_h},P{r_s11_p}>P{r_s10_h}),"PASS","FAIL")', "Strict 3-axis improvement over S10 Hedge", f"=C{r_s11_p}-C{r_s10_h}", f"=B{r_g+4}", None, _FMT_DELTA),
        ("Aspirational North Star: L1 Mean 298 (Reference Only)", f"=C{r_s11_p}", 0.6345, f"=B{r_g+5}-C{r_g+5}", "REF_PARETO", _FMT_DEC5, _FMT_DELTA),
        ("Aspirational North Star: Cal LogLoss (Reference Only)", f"=O{r_s11_p}", 1.1240, f"=B{r_g+6}-C{r_g+6}", "REF_PARETO", _FMT_DEC5, _FMT_DELTA),
        ("Aspirational North Star: L2 Mean 298 (Reference Only)", f"=P{r_s11_p}", 0.6280, f"=B{r_g+7}-C{r_g+7}", "REF_PARETO", _FMT_DEC5, _FMT_DELTA),
        ("Primary Test Kept %", _pct_to_frac(fp["test_kept_pct"]), f"[{p_pol['kept_min_pct']:.1f}%, {p_pol['kept_max_pct']:.1f}%]", f"=(B{r_g+8}-0.57)*100", f'=IF(AND(B{r_g+8}>={p_pol["kept_min_pct"]/100:.4f},B{r_g+8}<={p_pol["kept_max_pct"]/100:.4f}),"PASS","FAIL")', _FMT_PCT, _FMT_PP),
        ("Hedge Test Kept % (Delta below Primary)", _pct_to_frac(fh["test_kept_pct"]), f"[{h_pol['kept_min_pct']:.1f}%, {h_pol['kept_max_pct']:.1f}%] (-1.2..-2.2pp)", f"=(B{r_g+8}-B{r_g+9})*100", f'=IF(AND(B{r_g+9}>={h_pol["kept_min_pct"]/100:.4f},B{r_g+9}<={h_pol["kept_max_pct"]/100:.4f},D{r_g+9}>={h_pol["delta_below_primary_min_pp"]:.2f},D{r_g+9}<={h_pol["delta_below_primary_max_pp"]:.2f}),"PASS","FAIL")', _FMT_PCT, _FMT_PP),
        ("Primary LPNMR Test Kept %", _pct_to_frac(fp["venue_kept_pct"]["lpnmr"]), float(p_pol["max_lpnmr_pct"]) / 100.0, f"=(B{r_g+10}-C{r_g+10})*100", f'=IF(B{r_g+10}<C{r_g+10},"PASS","FAIL")', _FMT_PCT, _FMT_PP),
        ("CAV DNN Monitor Max Rank (Primary)", int(bench["primary_cav_dnn_max_rank"]), int(p_pol["cav_dnn_max_rank"]), f"=B{r_g+11}-C{r_g+11}", f'=IF(B{r_g+11}<=C{r_g+11},"PASS","FAIL")', _FMT_INT, _FMT_INT),
        ("Non-Paper Headers Kept (n=16)", int(fp["non_paper_headers_total"] - fp["non_paper_headers_zero"]), 0, f"=B{r_g+12}-C{r_g+12}", f'=IF(B{r_g+12}=C{r_g+12},"PASS","FAIL")', _FMT_INT, _FMT_INT),
        ("Zero-Leakage Invariants (cal_src / inner_oof_temp / decoupled / delta_oof / overrides)", f"{s11_es['calibration_source']} / {s11_es['inner_oof_temp_used']} / {s11_es['decoupled']} / {s11_es['delta_oof']} / {s11_es['use_overrides']}", "nested_oof_raw / True / False / 0.0 / False", f"Bridge v6 weak enc={0 if wp2_comp['bridge_v6']['zero_weak_encoders_lt_0785'] else 1}", f'=IF(AND("{s11_es["calibration_source"]}"="nested_oof_raw","{s11_es["inner_oof_temp_used"]}"="True","{s11_es["decoupled"]}"="False",{s11_es["delta_oof"]}=0,"{s11_es["use_overrides"]}"="False"),"PASS","FAIL")', None, None),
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
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="center" if c_i == 5 else ("left" if c_i in (1, 3) and f_bnd is None else "right"), highlight=(idx <= 4))

    _apply_status_cf(ws, f"E{r_g}:E{r_g + len(gate_rows) - 1}")

    s11_5_dir = cfg.project_root / "artifacts" / "session11_5"
    s11_5_es_path = s11_5_dir / "ensemble_summary.json"
    if s11_5_es_path.exists():
        s11_5_es = _load_json(s11_5_es_path)
        ab_2x2 = dict(s11_5_es.get("ablation_2x2", {}) or {})
        arms = dict(ab_2x2.get("arms", {}) or {})
        eq_100 = dict(s11_5_es.get("expected_vs_actual_q_at_100pct", {}) or {})
        r_1d_sec = r_g + len(gate_rows) + 1
        ws.cell(r_1d_sec, 1, "1D. Session 11.5 CPU-Only Surgical Upgrade (2x2 Ablation: Calibration Mode x Selection Rule)").font = _SECTION_FONT
        r_1d_hdr = r_1d_sec + 1
        _style_header_row(ws, r_1d_hdr, ["Arm / Metric (12-Cell Mean or Winning Cell)", "Observed Value", "Reference / Scalar Baseline", "Delta vs Reference", "Status"])
        arm_sc = dict(arms.get("scalar_temp_legacy_mu", {}) or {})
        arm_sc_t2 = dict(arms.get("scalar_temp_theorem2", {}) or {})
        arm_v_mu = dict(arms.get("vector_temp_bias_legacy_mu", {}) or {})
        arm_v_t2 = dict(arms.get("vector_temp_bias_theorem2", {}) or {})
        s11_5_rows = [
            ("12-Cell Mean L1 (vector_temp_bias + Theorem-2)", float(arm_v_t2.get("mean_l1_298", 0.0)), float(arm_sc_t2.get("mean_l1_298", 0.0)), f"=B{r_1d_hdr+1}-C{r_1d_hdr+1}", f'=IF(B{r_1d_hdr+1}>=C{r_1d_hdr+1},"PASS","FAIL")', _FMT_DEC5, _FMT_DELTA),
            ("12-Cell Mean Cal LogLoss (vector_temp_bias)", float(arm_v_t2.get("mean_cal_logloss", 0.0)), float(arm_sc.get("mean_cal_logloss", 0.0)), f"=B{r_1d_hdr+2}-C{r_1d_hdr+2}", f'=IF(B{r_1d_hdr+2}<=C{r_1d_hdr+2},"PASS","FAIL")', _FMT_DEC5, _FMT_DELTA),
            ("12-Cell Mean |Expected_Q - Q| @100% (vector_temp_bias)", float(arm_v_t2.get("mean_abs_q_gap_at_100", 0.0)), float(arm_sc.get("mean_abs_q_gap_at_100", 0.0)), f"=B{r_1d_hdr+3}-C{r_1d_hdr+3}", f'=IF(B{r_1d_hdr+3}<0.5*C{r_1d_hdr+3},"PASS","FAIL")', _FMT_DEC5, _FMT_DELTA),
            ("12-Cell Mean L1 (vector_temp_bias + legacy mu)", float(arm_v_mu.get("mean_l1_298", 0.0)), float(arm_sc.get("mean_l1_298", 0.0)), f"=B{r_1d_hdr+4}-C{r_1d_hdr+4}", f'=IF(B{r_1d_hdr+4}>=C{r_1d_hdr+4},"PASS","FAIL")', _FMT_DEC5, _FMT_DELTA),
            ("S11.5 Winning Primary L1 Mean 298", float(s11_5_es["nested_primary"]["mean_298"]), float(s11_es["nested_primary"]["mean_298"]), f"=B{r_1d_hdr+5}-C{r_1d_hdr+5}", f'=IF(B{r_1d_hdr+5}>=C{r_1d_hdr+5},"PASS","FAIL")', _FMT_DEC5, _FMT_DELTA),
            ("S11.5 Winning Primary Cal LogLoss", float(s11_5_es["nested_primary"]["logloss_cal"]), float(s11_es["nested_primary"]["logloss_cal"]), f"=B{r_1d_hdr+6}-C{r_1d_hdr+6}", f'=IF(B{r_1d_hdr+6}<=C{r_1d_hdr+6},"PASS","FAIL")', _FMT_DEC5, _FMT_DELTA),
            ("S11.5 Winning |Expected_Q - Q| @100%", float(eq_100.get("abs_gap", 0.0)), 0.0040, f"=B{r_1d_hdr+7}-C{r_1d_hdr+7}", f'=IF(B{r_1d_hdr+7}<C{r_1d_hdr+7},"PASS","FAIL")', _FMT_DEC5, _FMT_DELTA),
            ("S11.5 CAV DNN Max Rank (Primary)", int(s11_5_es["benchmark_gate"]["primary_cav_dnn_max_rank"]), 65, f"=B{r_1d_hdr+8}-C{r_1d_hdr+8}", f'=IF(B{r_1d_hdr+8}<=C{r_1d_hdr+8},"PASS","FAIL")', _FMT_INT, _FMT_INT),
        ]
        for idx2, (fld, obs, bnd, dlt, st, f_obs, f_dlt) in enumerate(s11_5_rows):
            rr = r_1d_hdr + 1 + idx2
            ws.cell(rr, 1, fld)
            ws.cell(rr, 2, obs)
            ws.cell(rr, 3, bnd)
            ws.cell(rr, 4, dlt)
            ws.cell(rr, 5, st)
            for c_i, fmt in enumerate((None, f_obs, f_obs, f_dlt, None), start=1):
                _style_data_cell(ws.cell(rr, c_i), idx2, fmt, align="center" if c_i == 5 else ("left" if c_i == 1 else "right"), highlight=(idx2 >= 4))
        _apply_status_cf(ws, f"E{r_1d_hdr + 1}:E{r_1d_hdr + len(s11_5_rows)}")

    _autofit_columns(ws)


def _build_cross_encoders_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s11: dict[str, Any]) -> None:
    ws = wb.create_sheet("Cross_Encoders_and_Ablations")
    ws.views.sheetView[0].showGridLines = True

    raw = dict(s11.get("raw", {}) or {})
    s11_dir = Path(s11["artifacts_s11_dir"])
    models_s11_dir = _resolve_path(cfg, raw, "models_s11_dir", "artifacts/session11/models")
    models_s10_dir = _resolve_path(cfg, raw, "models_s10_dir", "artifacts/session10/models")

    s11_es = _load_json(s11_dir / "ensemble_summary.json")
    opt_s11 = dict(s11["optimization_s11"])
    qf = dict(opt_s11["quality_floor"])
    shared_enc = dict(s11.get("finetuned_encoders_s11", {}).get("shared", {}) or {})
    enc_models_cfg = dict(s11.get("finetuned_encoders_s11", {}).get("models", {}) or {})

    ws["A1"] = "Session 11 WP1 + Step 1B: Cross-Encoder Family Scaling, Negative Ablations & 3-Seed Rescue"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = "Reads _status.json & model .json artifacts dynamically; computes deltas vs. S10 1-seed ft_cross_encoder_persona_bge_v5 via Excel formulas."
    ws["A2"].font = _NOTE_FONT

    _style_header_row(ws, 3, ["Threshold Parameter", "Config Key", "Gate Value", "Rule Description"])
    thresh_rows = [
        ("S11 Encoder Min L1 Binary AUC", "min_s11_encoder_auc", float(qf["min_s11_encoder_auc"]), "New S11 encoders must satisfy L1 Binary AUC >= 0.79000"),
        ("General Min L1 Binary AUC", "min_l1_auc", float(qf["min_l1_auc"]), "All candidates & Bridge v6 encoders must satisfy L1 AUC >= 0.78500"),
        ("General Min L1 Mean 298", "min_l1_mean_298", float(qf["min_l1_mean_298"]), "All candidates must satisfy L1 Mean 298 >= 0.60200"),
        ("Fold-0 Hard-Abort AUC Guard", "fold0_hard_abort_auc", float(shared_enc.get("fold0_hard_abort_auc", 0.750)), "Optional encoders aborted gracefully if Fold-0 ge713 AUC < 0.75000"),
    ]
    for idx, (lbl, key, val, desc) in enumerate(thresh_rows):
        r = 4 + idx
        ws.cell(r, 1, lbl)
        ws.cell(r, 2, key)
        ws.cell(r, 3, val)
        ws.cell(r, 4, desc)
        for c_i, fmt in enumerate((None, None, _FMT_DEC5, None), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i != 3 else "right", highlight=True)

    ws["A9"] = "2A. WP1 Negative Ablations, S11 Bi-Encoder & Step 1B 3-Seed Cross-Encoder Rescue (vs. S10 Encoders)"
    ws["A9"].font = _SECTION_FONT
    r_hdr = 10
    _style_header_row(
        ws,
        r_hdr,
        [
            "Model Name",
            "Session / Role",
            "Backbone",
            "Prompt Mode",
            "Max Len",
            "Execution Status",
            "Fold-0 AUC",
            "Fold-0 NLL",
            "Eff LR Enc",
            "Peak VRAM (MB)",
            "Wall (s)",
            "L1 Mean 298",
            "L1 Binary AUC",
            "L1 Cal LogLoss",
            "L2 Mean 298",
            "L2 Binary AUC",
            "Delta L1 Mean vs S10 CE",
            "Delta L1 AUC vs S10 CE",
            "Delta L2 Mean vs S10 CE",
            "Delta L2 AUC vs S10 CE",
            "Quality Floor Status",
        ],
    )

    adm_map = {m["name"]: m for m in s11_es["admitted_models"]}
    rej_map = {m["name"]: m for m in s11_es["rejected_models"]}

    enc_order = [
        ("ft_cross_encoder_persona_bge_v5", "S10 Reference (1-Seed=42)", models_s10_dir, "pairwise_persona_v3", 768),
        ("ft_ce_pair_persona_bgem3_seed23_v6", "S11 Step 1B (Seeds 1042+2042)", models_s11_dir, "pairwise_persona_v3", 768),
        ("ft_ce_pair_persona_bgem3_v6_3seed", "S11 Step 1B (3-Seed Rescue)", models_s11_dir, "pairwise_persona_v3", 768),
        ("ft_arctic_embed_l_v2_v6", "S11 WP1 Bi-Encoder", models_s11_dir, "rich_v3", 768),
        ("ft_bge_large_v5_compact_swa", "S10 Reference Bi-Enc", models_s10_dir, "compact_v3", 256),
        ("ft_bge_m3_long1024_v5_2seed", "S10 Reference Long1024", models_s10_dir, "rich_v3", 1024),
        ("ft_ce_vpersona_bgem3_v6", "S11 WP1 Neg Ablation (vPersona)", models_s11_dir, "venue_persona_v4", 768),
        ("ft_ce_rag_anchor_bgem3_v6", "S11 WP1 Neg Ablation (RAG-Anchor)", models_s11_dir, "venue_rag_cross_v4", 768),
        ("ft_ce_vpersona_mxbai_deberta_v6", "S11 WP1 Neg Ablation (mxbai)", models_s11_dir, "venue_persona_v4", 512),
        ("ft_ce_vpersona_bge_reranker_large_v6", "S11 WP1 Neg Ablation (Fold-0 Abort)", models_s11_dir, "venue_persona_v4", 512),
    ]

    r_start = r_hdr + 1
    r_s10_ce = r_start  # row 11 is ft_cross_encoder_persona_bge_v5

    for idx, (m_name, role_lbl, m_dir, p_mode_def, m_len_def) in enumerate(enc_order):
        r = r_start + idx
        j_path = m_dir / f"{m_name}.json"
        st_path = models_s11_dir / f"{m_name}_status.json"
        j_data = _load_json(j_path) if j_path.exists() else {}
        st_data = _load_json(st_path) if st_path.exists() else {}

        cfg_m = dict(enc_models_cfg.get(m_name, {}) or {})
        backbone = str(st_data.get("backbone", j_data.get("params", {}).get("backbone", cfg_m.get("backbone", "—"))))
        prompt_mode = str(j_data.get("params", {}).get("prompt_mode", cfg_m.get("prompt_mode", p_mode_def)))
        max_len = int(j_data.get("params", {}).get("max_length", cfg_m.get("max_length", m_len_def)))
        exec_status = str(st_data.get("status", "COMPLETED" if j_path.exists() else "UNKNOWN"))

        m1 = j_data.get("metrics_l1", {}) or {}
        m2 = j_data.get("metrics_l2", {}) or {}
        adm_rec = adm_map.get(m_name)
        rej_rec = rej_map.get(m_name)

        l1_mean = float(m1.get("mean_298", (adm_rec or rej_rec or {}).get("l1_mean_298", 0.0)))
        l1_auc = float(m1.get("binary_auc", (adm_rec or rej_rec or {}).get("l1_binary_auc", st_data.get("fold0_auc", 0.0))))
        l1_ll = float(m1.get("logloss_cal", (adm_rec or rej_rec or {}).get("l1_logloss_cal", 0.0)))
        l2_mean = float(m2.get("mean_298", (adm_rec or rej_rec or {}).get("l2_mean_298", 0.0)))
        l2_auc = float(m2.get("binary_auc", st_data.get("l2_auc", 0.0)))

        f0_auc = float(st_data["fold0_auc"]) if "fold0_auc" in st_data else "—"
        f0_nll = float(st_data["fold0_nll"]) if "fold0_nll" in st_data else "—"
        eff_lr = float(st_data["effective_lr_encoder"]) if "effective_lr_encoder" in st_data else (float(st_data["lr_tried"]) if "lr_tried" in st_data else "—")
        vram = float(st_data["peak_vram_mb"]) if "peak_vram_mb" in st_data else "—"
        wall_s = float(st_data["wall_seconds"]) if "wall_seconds" in st_data else "—"

        ws.cell(r, 1, m_name)
        ws.cell(r, 2, role_lbl)
        ws.cell(r, 3, backbone)
        ws.cell(r, 4, prompt_mode)
        ws.cell(r, 5, max_len)
        ws.cell(r, 6, exec_status)
        ws.cell(r, 7, f0_auc)
        ws.cell(r, 8, f0_nll)
        ws.cell(r, 9, eff_lr)
        ws.cell(r, 10, vram)
        ws.cell(r, 11, wall_s)
        ws.cell(r, 12, l1_mean)
        ws.cell(r, 13, l1_auc)
        ws.cell(r, 14, l1_ll)
        ws.cell(r, 15, l2_mean)
        ws.cell(r, 16, l2_auc)
        ws.cell(r, 17, f"=L{r}-$L${r_s10_ce}")
        ws.cell(r, 18, f"=M{r}-$M${r_s10_ce}")
        ws.cell(r, 19, f"=O{r}-$O${r_s10_ce}")
        ws.cell(r, 20, f"=P{r}-$P${r_s10_ce}")
        ws.cell(r, 21, f'=IF(F{r}="ABORTED_FOLD0_GUARD","REJECTED",IF(AND(M{r}>=$C$4,L{r}>=$C$6),"ADMITTED","REJECTED"))')

        fmts = (
            None, None, None, None, _FMT_INT, None,
            _FMT_DEC5 if isinstance(f0_auc, float) else None,
            _FMT_DEC5 if isinstance(f0_nll, float) else None,
            _FMT_SCI if isinstance(eff_lr, float) else None,
            _FMT_DEC1 if isinstance(vram, float) else None,
            _FMT_DEC1 if isinstance(wall_s, float) else None,
            _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5,
            _FMT_DELTA, _FMT_DELTA, _FMT_DELTA, _FMT_DELTA, None,
        )
        hi = m_name in ("ft_ce_pair_persona_bgem3_v6_3seed", "ft_ce_pair_persona_bgem3_seed23_v6", "ft_arctic_embed_l_v2_v6")
        for c_i, fmt in enumerate(fmts, start=1):
            al = "center" if c_i in (6, 21) else ("left" if c_i <= 4 else ("center" if fmt is None else "right"))
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align=al, highlight=hi)

    r_end = r_start + len(enc_order) - 1
    r_tot = r_end + 1
    ws.cell(r_tot, 1, f"=COUNTA(A{r_start}:A{r_end})")
    ws.cell(r_tot, 2, "SUMMARY (ADMITTED AVG / COUNTS)")
    ws.cell(r_tot, 3, f'=COUNTIF(U{r_start}:U{r_end},"ADMITTED") & " ADMITTED / " & COUNTIF(U{r_start}:U{r_end},"REJECTED") & " REJ"')
    for c_i in range(4, 12):
        ws.cell(r_tot, c_i, "—")
    for c_i in range(12, 21):
        cl = get_column_letter(c_i)
        ws.cell(r_tot, c_i, f'=IFERROR(AVERAGEIF($U${r_start}:$U${r_end},"ADMITTED",{cl}{r_start}:{cl}{r_end}),0)')
    ws.cell(r_tot, 21, f'=COUNTIF(U{r_start}:U{r_end},"ADMITTED")')
    fmts_t = (
        _FMT_INT, None, None, None, None, None, None, None, None, None, None,
        _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5,
        _FMT_DELTA, _FMT_DELTA, _FMT_DELTA, _FMT_DELTA, _FMT_INT,
    )
    for c_i, fmt in enumerate(fmts_t, start=1):
        _style_data_cell(ws.cell(r_tot, c_i), 0, fmt, align="left" if c_i in (2, 3) else ("center" if 4 <= c_i <= 11 else "right"), is_total=True)

    _apply_status_cf(ws, f"F{r_start}:F{r_end}")
    _apply_status_cf(ws, f"U{r_start}:U{r_end}")
    _autofit_columns(ws)


def _build_stage2_v6_and_qf_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s11: dict[str, Any]) -> None:
    ws = wb.create_sheet("Stage2_v6_and_Quality_Floor")
    ws.views.sheetView[0].showGridLines = True

    s11_dir = Path(s11["artifacts_s11_dir"])
    s11_es = _load_json(s11_dir / "ensemble_summary.json")
    audit_v6 = _load_json(s11_dir / "stage2_full2494_v6_audit.json")
    wp2_comp = _load_json(s11_dir / "wp2_stage2_v6_comparison.json")
    lb_df = pd.read_csv(s11_dir / "leaderboard_session11.csv")
    opt_s11 = dict(s11["optimization_s11"])
    qf = dict(opt_s11["quality_floor"])

    ws["A1"] = "Session 11 WP2: Clean Stage-2 Bridge v6 (210 Cols), 4 Stage-2 v6 Models & 34-Candidate Quality Floor"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = "Bridge v6 enforces 0 encoders < 0.785 AUC, <= 210 dense cols, 0% L2 author overlap, and 0.0 label-perturbation delta."
    ws["A2"].font = _NOTE_FONT

    # 3A: Bridge v6 Audit
    _style_header_row(ws, 3, ["Bridge v6 Integrity Parameter", "Observed Value", "Contract Bound", "Status", "Detail / Selected Encoders"])
    n_blk_a = int(audit_v6["n_block_a_cols"])
    n_blk_b = int(audit_v6["n_block_b_cols"])
    n_blk_c = int(audit_v6["n_block_c_cols"])
    n_tot = int(audit_v6["n_total_cols"])
    sel_encs = list(audit_v6["selected_encoders"])
    min_sel_auc = min(float(e["l1_binary_auc"]) for e in sel_encs)
    enc_summary_str = ", ".join(f"{e['name']} ({e['l1_binary_auc']:.4f})" for e in sel_encs)

    bridge_rows = [
        ("Total Dense Columns", n_tot, int(audit_v6["max_total_cols"]), '=IF(B4<=C4,"PASS","FAIL")', f"Block A ({n_blk_a}) + Block B ({n_blk_b}) + Block C ({n_blk_c}) = {n_blk_a + n_blk_b + n_blk_c}", _FMT_INT),
        ("Block A Clean Encoder Columns", n_blk_a, int(audit_v6["block_a_max_cols"]), '=IF(B5<=C5,"PASS","FAIL")', f"5 encoders x 8 + 5 cross-family disagreement cols = {n_blk_a}", _FMT_INT),
        ("Min L1 Binary AUC among Selected Encoders", min_sel_auc, float(audit_v6["min_hard_encoder_auc"]), '=IF(B6>=C6,"PASS","FAIL")', enc_summary_str, _FMT_DEC5),
        ("Zero Weak Encoders (< 0.785 AUC)", str(audit_v6["zero_weak_encoders_lt_0785"]), "True", '=IF(B7="True","PASS","FAIL")', "All weak S8/S11 encoders (<0.785) strictly excluded", None),
        ("Layer 1 / Layer 2 Folds & 0% Author Overlap", f"{audit_v6['layers']['layer1']['n_folds']} L1 / {audit_v6['layers']['layer2']['n_folds']} L2", "5 L1 / 5 L2 (0% overlap)", '=IF(B8="5 L1 / 5 L2","PASS","FAIL")', "Fold-local OA SVD & CARs fit strictly inside fold_tr", None),
    ]
    for idx, (lbl, obs, bnd, st, det, fmt) in enumerate(bridge_rows):
        r = 4 + idx
        ws.cell(r, 1, lbl)
        ws.cell(r, 2, obs)
        ws.cell(r, 3, bnd)
        ws.cell(r, 4, st)
        ws.cell(r, 5, det)
        f_bnd = fmt if isinstance(bnd, (int, float)) else None
        for c_i, f_i in enumerate((None, fmt, f_bnd, None, None), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, f_i, align="center" if c_i == 4 else ("left" if c_i in (1, 5) or f_i is None else "right"), highlight=(idx == 2))
    _apply_status_cf(ws, "D4:D8")

    # 3B: 4 Stage-2 v6 Models vs S8 v4 Baselines
    ws["A10"] = "3B. 4 Clean Stage-2 v6 Models vs. S8 v4 Baselines (Sub-Venue AUCs, L1 & L2 Mean 298, Cal LogLoss)"
    ws["A10"].font = _SECTION_FONT
    r_3b_hdr = 11
    _style_header_row(
        ws,
        r_3b_hdr,
        [
            "Stage-2 v6 Model",
            "S8 v4 Baseline",
            "v6 L1 Mean 298",
            "v4 L1 Mean 298",
            "Delta L1 298",
            "v6 L1 AUC",
            "v4 L1 AUC",
            "Delta L1 AUC",
            "v6 LICS AUC",
            "v6 CAV AUC",
            "v6 KR AUC",
            "v6 LPNMR AUC",
            "v6 Cal LL",
            "v4 Cal LL",
            "Delta Cal LL",
            "v6 L2 Mean 298",
            "v4 L2 Mean 298",
            "Delta L2 298",
            "v6 L2 AUC",
        ],
    )
    comps = list(wp2_comp["models_comparison"])
    r_3b_start = r_3b_hdr + 1
    for idx, c in enumerate(comps):
        r = r_3b_start + idx
        v6, v4 = c["v6"], c["s8_baseline"]
        ws.cell(r, 1, str(v6["name"]))
        ws.cell(r, 2, str(v4["name"]))
        ws.cell(r, 3, float(v6["l1_mean_298"]))
        ws.cell(r, 4, float(v4["l1_mean_298"]))
        ws.cell(r, 5, f"=C{r}-D{r}")
        ws.cell(r, 6, float(v6["l1_auc"]))
        ws.cell(r, 7, float(v4["l1_auc"]))
        ws.cell(r, 8, f"=F{r}-G{r}")
        ws.cell(r, 9, float(v6["lics_main"]))
        ws.cell(r, 10, float(v6["cav_main"]))
        ws.cell(r, 11, float(v6["kr_main"]))
        ws.cell(r, 12, float(v6["lpnmr_main"]))
        ws.cell(r, 13, float(v6["cal_ll"]))
        ws.cell(r, 14, float(v4["cal_ll"]))
        ws.cell(r, 15, f"=M{r}-N{r}")
        ws.cell(r, 16, float(v6["l2_mean_298"]))
        ws.cell(r, 17, float(v4["l2_mean_298"]))
        ws.cell(r, 18, f"=P{r}-Q{r}")
        ws.cell(r, 19, float(v6["l2_auc"]))
        fmts_3b = (
            None, None,
            _FMT_DEC5, _FMT_DEC5, _FMT_DELTA,
            _FMT_DEC5, _FMT_DEC5, _FMT_DELTA,
            _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC,
            _FMT_DEC5, _FMT_DEC5, _FMT_DELTA,
            _FMT_DEC5, _FMT_DEC5, _FMT_DELTA, _FMT_DEC5,
        )
        for c_i, fmt in enumerate(fmts_3b, start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i <= 2 else "right", highlight=(c_i in (5, 8, 15, 18)))

    r_3b_end = r_3b_start + len(comps) - 1
    r_3b_avg = r_3b_end + 1
    ws.cell(r_3b_avg, 1, f"=COUNTA(A{r_3b_start}:A{r_3b_end})")
    ws.cell(r_3b_avg, 2, "AVERAGE ACROSS 4 STAGE-2 v6 MODELS")
    for c_i in range(3, 20):
        cl = get_column_letter(c_i)
        ws.cell(r_3b_avg, c_i, f"=AVERAGE({cl}{r_3b_start}:{cl}{r_3b_end})")
    fmts_3b_avg = (_FMT_INT,) + fmts_3b[1:]
    for c_i, fmt in enumerate(fmts_3b_avg, start=1):
        _style_data_cell(ws.cell(r_3b_avg, c_i), 0, fmt, align="left" if c_i == 2 else "right", is_total=True)

    # 3C: Full Leaderboard (Admitted + Rejected)
    r_3c_sec = r_3b_avg + 2
    ws.cell(r_3c_sec, 1, f"3C. Complete Session 11 Candidate Leaderboard & Quality Floor ({len(lb_df)} Admitted/Ensemble + {len(s11_es['rejected_models'])} Rejected)").font = _SECTION_FONT
    r_3c_hdr = r_3c_sec + 1
    _style_header_row(
        ws,
        r_3c_hdr,
        [
            "#",
            "Model Name",
            "Family",
            "In Primary Pool",
            "Winning Weight",
            "Caruana Logit Wt",
            "L1 Mean 298",
            "L1 P10 298",
            "L1 Binary AUC",
            "LICS AUC",
            "CAV AUC",
            "KR AUC",
            "LPNMR AUC",
            "L1 Cal LogLoss",
            "L2 Mean 298",
            "L2 Binary AUC",
            "AUC >= 0.785",
            "Mean298 >= 0.602",
            "Quality Floor Status",
            "Note / Rejection Reason",
        ],
    )

    all_lb_rows: list[dict[str, Any]] = []
    for _, r_df in lb_df.iterrows():
        all_lb_rows.append(
            {
                "name": str(r_df["name"]),
                "family": str(r_df["family"]),
                "in_pool": 1 if bool(r_df["in_primary_pool"]) else 0,
                "win_wt": float(r_df["winning_weight"]),
                "c_logit_wt": float(r_df["weight_caruana_logit"]),
                "l1_mean": float(r_df["l1_mean_298"]),
                "l1_p10": float(r_df["l1_p10_298"]),
                "l1_auc": float(r_df["l1_auc"]),
                "lics": float(r_df["lics_main"]),
                "cav": float(r_df["cav_main"]),
                "kr": float(r_df["kr_main"]),
                "lpnmr": float(r_df["lpnmr_main"]),
                "cal_ll": float(r_df["l1_logloss_cal"]),
                "l2_mean": float(r_df["l2_mean_298"]),
                "l2_auc": float(r_df["l2_auc"]),
                "admitted_flag": bool(r_df["admitted"]),
                "note": "Primary/Hedge Ensemble" if "ENSEMBLE_S11" in str(r_df["name"]) else "Admitted",
            }
        )
    for rej in s11_es["rejected_models"]:
        all_lb_rows.append(
            {
                "name": str(rej["name"]),
                "family": str(rej.get("family", "")),
                "in_pool": 0,
                "win_wt": 0.0,
                "c_logit_wt": 0.0,
                "l1_mean": float(rej.get("l1_mean_298", 0.0)),
                "l1_p10": 0.0,
                "l1_auc": float(rej.get("l1_binary_auc", 0.0)),
                "lics": 0.0,
                "cav": 0.0,
                "kr": 0.0,
                "lpnmr": 0.0,
                "cal_ll": float(rej.get("l1_logloss_cal", 0.0)),
                "l2_mean": float(rej.get("l2_mean_298", 0.0)),
                "l2_auc": 0.0,
                "admitted_flag": False,
                "note": str(rej.get("reason", "REJECTED")),
            }
        )

    min_auc_qf = float(qf["min_l1_auc"])
    min_m298_qf = float(qf["min_l1_mean_298"])
    r_3c_start = r_3c_hdr + 1
    for idx, rec in enumerate(all_lb_rows):
        r = r_3c_start + idx
        ws.cell(r, 1, idx + 1)
        ws.cell(r, 2, rec["name"])
        ws.cell(r, 3, rec["family"])
        ws.cell(r, 4, rec["in_pool"])
        ws.cell(r, 5, rec["win_wt"])
        ws.cell(r, 6, rec["c_logit_wt"])
        ws.cell(r, 7, rec["l1_mean"])
        ws.cell(r, 8, rec["l1_p10"])
        ws.cell(r, 9, rec["l1_auc"])
        ws.cell(r, 10, rec["lics"])
        ws.cell(r, 11, rec["cav"])
        ws.cell(r, 12, rec["kr"])
        ws.cell(r, 13, rec["lpnmr"])
        ws.cell(r, 14, rec["cal_ll"])
        ws.cell(r, 15, rec["l2_mean"])
        ws.cell(r, 16, rec["l2_auc"])
        ws.cell(r, 17, f'=IF(I{r}>={min_auc_qf:.3f},"PASS","FAIL")')
        ws.cell(r, 18, f'=IF(G{r}>={min_m298_qf:.3f},"PASS","FAIL")')
        ws.cell(r, 19, f'=IF(AND(Q{r}="PASS",R{r}="PASS"),"ADMITTED","REJECTED")')
        ws.cell(r, 20, rec["note"])
        fmts_3c = (
            _FMT_INT, None, None, _FMT_INT, _FMT_PCT, _FMT_PCT,
            _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC,
            _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, None, None, None, None,
        )
        hi = "ENSEMBLE_S11" in rec["name"] or "_v6" in rec["name"]
        for c_i, fmt in enumerate(fmts_3c, start=1):
            al = "center" if c_i in (17, 18, 19) else ("left" if c_i in (2, 3, 20) else "right")
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align=al, highlight=hi)

    r_3c_end = r_3c_start + len(all_lb_rows) - 1
    r_3c_adm = r_3c_end + 1
    r_3c_rej = r_3c_end + 2
    for rr, st_lbl, desc in (
        (r_3c_adm, "ADMITTED", "SUMMARY: ADMITTED & ENSEMBLE ROWS (COUNTIF / AVERAGEIF)"),
        (r_3c_rej, "REJECTED", "SUMMARY: REJECTED / ABORTED ROWS (COUNTIF / AVERAGEIF)"),
    ):
        ws.cell(rr, 1, f'=COUNTIF($S${r_3c_start}:$S${r_3c_end},"{st_lbl}")')
        ws.cell(rr, 2, desc)
        ws.cell(rr, 3, st_lbl)
        ws.cell(rr, 4, f'=SUMIF($S${r_3c_start}:$S${r_3c_end},"{st_lbl}",$D${r_3c_start}:$D${r_3c_end})')
        ws.cell(rr, 5, f'=SUMIF($S${r_3c_start}:$S${r_3c_end},"{st_lbl}",$E${r_3c_start}:$E${r_3c_end})')
        ws.cell(rr, 6, f'=SUMIF($S${r_3c_start}:$S${r_3c_end},"{st_lbl}",$F${r_3c_start}:$F${r_3c_end})')
        for c_i in range(7, 17):
            cl = get_column_letter(c_i)
            ws.cell(rr, c_i, f'=IFERROR(AVERAGEIF($S${r_3c_start}:$S${r_3c_end},"{st_lbl}",{cl}{r_3c_start}:{cl}{r_3c_end}),0)')
        ws.cell(rr, 17, f'=COUNTIFS($S${r_3c_start}:$S${r_3c_end},"{st_lbl}",$Q${r_3c_start}:$Q${r_3c_end},"PASS")')
        ws.cell(rr, 18, f'=COUNTIFS($S${r_3c_start}:$S${r_3c_end},"{st_lbl}",$R${r_3c_start}:$R${r_3c_end},"PASS")')
        ws.cell(rr, 19, st_lbl)
        ws.cell(rr, 20, "Dynamic quality floor summary")
        fmts_s = (_FMT_INT, None, None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_INT, _FMT_INT, None, None)
        for c_i, fmt in enumerate(fmts_s, start=1):
            _style_data_cell(ws.cell(rr, c_i), 0, fmt, align="center" if c_i == 19 else ("left" if c_i in (2, 3, 20) else "right"), is_total=True)

    _apply_status_cf(ws, f"Q{r_3c_start}:S{r_3c_end}")
    _autofit_columns(ws)


def _build_meta_grid_and_align_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s11: dict[str, Any]) -> None:
    ws = wb.create_sheet("Meta_Grid_30Cells_and_Align")
    ws.views.sheetView[0].showGridLines = True

    raw = dict(s11.get("raw", {}) or {})
    s11_dir = Path(s11["artifacts_s11_dir"])
    s10_dir = _resolve_path(cfg, raw, "artifacts_s10_dir", "artifacts/session10")

    s11_es = _load_json(s11_dir / "ensemble_summary.json")
    s10_es = _load_json(s10_dir / "ensemble_summary.json")
    alpha_ab = _load_json(s11_dir / "per_venue_alpha_ablation.json")
    ps_df = pd.read_csv(s11_dir / "prior_shift_audit.csv")
    bench = dict(s11_es["benchmark_gate"])

    ws["A1"] = "Session 11 WP3: 30-Cell Meta-CV Grid, Venue-Gated C_venue Shrinkage, Tri-Meta & Prior Alignment"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = "5 pools x 6 strategies (inner-OOF T, decoupled=False, delta_oof=0.0) + C_venue shrinkage audit + Tri-Meta SLSQP fold weights + alpha ablation."
    ws["A2"].font = _NOTE_FONT

    _style_header_row(ws, 3, ["Benchmark Gate 11 / Reference", "Gate 11 Bound", "S11 Primary Observed", "S11 Hedge Observed", "S10 Hedge (0.66528 LB)"])
    ws.cell(4, 1, "min_l1_mean_298")
    ws.cell(4, 2, float(bench["min_l1_mean_298"]))
    ws.cell(4, 3, float(s11_es["nested_primary"]["mean_298"]))
    ws.cell(4, 4, float(s11_es["nested_hedge"]["mean_298"]))
    ws.cell(4, 5, float(s10_es["nested_hedge"]["mean_298"]))
    ws.cell(5, 1, "max_cal_logloss")
    ws.cell(5, 2, float(bench["max_cal_logloss"]))
    ws.cell(5, 3, float(s11_es["nested_primary"]["logloss_cal"]))
    ws.cell(5, 4, float(s11_es["nested_hedge"]["logloss_cal"]))
    ws.cell(5, 5, float(s10_es["nested_hedge"]["logloss_cal"]))
    ws.cell(6, 1, "min_l2_mean_298")
    ws.cell(6, 2, float(bench["min_l2_mean_298"]))
    ws.cell(6, 3, float(s11_es["layer2_ensemble"]["mean_298"]))
    ws.cell(6, 4, float(s11_es["layer2_hedge"]["mean_298"]))
    ws.cell(6, 5, float(s10_es["layer2_hedge"]["mean_298"]))
    for rr in (4, 5, 6):
        for cc in range(1, 6):
            _style_data_cell(ws.cell(rr, cc), rr - 4, _FMT_DEC5 if cc >= 2 else None, align="left" if cc == 1 else "right", highlight=True)

    # 4A: 30-Cell Grid + Final Primary & Hedge
    ws["A8"] = "4A. Full 30-Cell (5 Pools x 6 Strategies) Nested 5-Fold Meta-CV Grid + Final Primary & Hedge"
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
            "Delta L1 vs S10H",
            "Delta CalLL vs S10H",
            "Delta L2 vs S10H",
            "Gate 11 Status",
        ],
    )

    grid_rows = list(s11_es["pool_strategy_comparison"])
    win_p = (s11_es["winning_pool_mode"], s11_es["winning_strategy"])
    win_h = (s11_es["hedge_pool_mode"], s11_es["hedge_strategy"])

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

    p_np, p_l2 = s11_es["nested_primary"], s11_es["layer2_ensemble"]
    h_np, h_l2 = s11_es["nested_hedge"], s11_es["layer2_hedge"]
    for lbl, n_m, st, kp, tmp, dta, alp, np_d, l2_d in (
        (f"FINAL_PRIMARY ({s11_es['winning_pool_mode']})", len(s11_es["winning_pool_models"]), s11_es["winning_strategy"], s11_es["q_weight_kappa"], s11_es["temperature"], s11_es["delta_test_align"], s11_es["selected_alpha"], p_np, p_l2),
        (f"FINAL_HEDGE ({s11_es['hedge_pool_mode']})", len(s11_es["hedge_pool_models"]), s11_es["hedge_strategy"], s11_es["hedge_q_weight_kappa"], s11_es["hedge_temperature"], s11_es["hedge_delta_test_align"], s11_es["hedge_selected_alpha"], h_np, h_l2),
    ):
        all_rows.append(
            {
                "pool_mode": lbl,
                "n_models": n_m,
                "strategy": st,
                "kappa": float(kp),
                "temp": float(tmp),
                "delta_oof": float(s11_es["delta_oof"]),
                "alpha": float(alp),
                "delta_test_align": float(dta),
                "l1_mean_298": float(np_d["mean_298"]),
                "l1_p10_298": float(np_d["p10_298"]),
                "l1_auc": float(np_d["binary_auc"]),
                "l1_cal_logloss": float(np_d["logloss_cal"]),
                "l2_mean_298": float(l2_d["mean_298"]),
                "composite_score": float(np_d["mean_298"] + 0.5 * np_d["p10_298"] + 0.5 * l2_d["mean_298"] - 0.30 * np_d["logloss_cal"]),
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
        ws.cell(r, 15, f"=I{r}-$E$4")
        ws.cell(r, 16, f"=L{r}-$E$5")
        ws.cell(r, 17, f"=M{r}-$E$6")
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
    r_4a_tot = r_end + 1
    ws.cell(r_4a_tot, 1, f"=COUNTA(A{r_start}:A{r_end})")
    ws.cell(r_4a_tot, 2, "GATE 11 PASS COUNT:")
    ws.cell(r_4a_tot, 3, f'=COUNTIF(R{r_start}:R{r_end},"PASS")')
    for c_i in range(4, 9):
        ws.cell(r_4a_tot, c_i, "—")
    for c_i in range(9, 18):
        cl = get_column_letter(c_i)
        ws.cell(r_4a_tot, c_i, f"=AVERAGE({cl}{r_start}:{cl}{r_end})")
    ws.cell(r_4a_tot, 18, f'=COUNTIF(R{r_start}:R{r_end},"PASS") & " / " & COUNTA(R{r_start}:R{r_end})')
    fmts_4a_t = (_FMT_INT, None, _FMT_INT, None, None, None, None, None, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC, _FMT_DELTA, _FMT_DELTA, _FMT_DELTA, None)
    for c_i, fmt in enumerate(fmts_4a_t, start=1):
        _style_data_cell(ws.cell(r_4a_tot, c_i), 0, fmt, align="center" if c_i in (4, 5, 6, 7, 8, 18) else ("left" if c_i == 2 else "right"), is_total=True)
    _apply_status_cf(ws, f"R{r_start}:R{r_end}")

    # 4B: Venue-Gated C_venue Shrinkage Proof & Tri-Meta Fold Weights (Primary Pool)
    r_4b_sec = r_4a_tot + 2
    ws.cell(r_4b_sec, 1, "4B. Venue-Gated Logit Stacker Shrinkage Audit (C_venue = 0.0) & Tri-Meta SLSQP Fold Weights (Primary Pool)").font = _SECTION_FONT
    r_4b_hdr = r_4b_sec + 1
    _style_header_row(
        ws,
        r_4b_hdr,
        [
            "Meta Fold",
            "Global Stacker C0",
            "Ordinal Stacker C",
            "Venue-Gated C0",
            "Venue-Gated C_venue",
            "Shrunk to Global? (C_venue=0)",
            "Tri-Meta w_caruana",
            "Tri-Meta w_venue_gated",
            "Tri-Meta w_ordinal",
            "Tri-Meta Weight Sum",
        ],
    )
    c_glob = list(s11_es.get("fold_chosen_c_primary_pool", []))
    c_ord = list(s11_es.get("fold_chosen_c_ord_primary_pool", []))
    c0_vg = list(s11_es.get("fold_chosen_c0_vg_primary_pool", []))
    cv_vg = list(s11_es.get("fold_chosen_c_venue_vg_primary_pool", []))
    tri_w = list(s11_es.get("fold_tri_weights_primary_pool", []))

    r_4b_start = r_4b_hdr + 1
    for f_i in range(len(tri_w)):
        r = r_4b_start + f_i
        w_vec = tri_w[f_i]
        ws.cell(r, 1, f"Meta Fold {f_i}")
        ws.cell(r, 2, float(c_glob[f_i]))
        ws.cell(r, 3, float(c_ord[f_i]))
        ws.cell(r, 4, float(c0_vg[f_i]))
        ws.cell(r, 5, float(cv_vg[f_i]))
        ws.cell(r, 6, f'=IF(E{r}=0,"YES","NO")')
        ws.cell(r, 7, float(w_vec[0]))
        ws.cell(r, 8, float(w_vec[1]))
        ws.cell(r, 9, float(w_vec[2]))
        ws.cell(r, 10, f"=SUM(G{r}:I{r})")
        for c_i, fmt in enumerate((None, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, None, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT), start=1):
            _style_data_cell(ws.cell(r, c_i), f_i, fmt, align="center" if c_i == 6 else ("left" if c_i == 1 else "right"), highlight=(c_i in (5, 7, 8)))

    r_4b_end = r_4b_start + len(tri_w) - 1
    r_4b_avg = r_4b_end + 1
    ws.cell(r_4b_avg, 1, "AVERAGE / COUNT (5 FOLDS)")
    for c_i in (2, 3, 4, 5, 7, 8, 9, 10):
        cl = get_column_letter(c_i)
        ws.cell(r_4b_avg, c_i, f"=AVERAGE({cl}{r_4b_start}:{cl}{r_4b_end})")
    ws.cell(r_4b_avg, 6, f'=COUNTIF(F{r_4b_start}:F{r_4b_end},"YES") & " / " & COUNTA(F{r_4b_start}:F{r_4b_end})')
    for c_i, fmt in enumerate((None, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, None, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT), start=1):
        _style_data_cell(ws.cell(r_4b_avg, c_i), 0, fmt, align="center" if c_i == 6 else ("left" if c_i == 1 else "right"), is_total=True)

    # 4C: Alpha Shrinkage Ablation
    r_4c_sec = r_4b_avg + 2
    ws.cell(r_4c_sec, 1, "4C. Per-Venue Shrunk Prior Alignment Alpha Ablation (alpha in [0.0, 0.25, 0.35, 0.50])").font = _SECTION_FONT
    r_4c_hdr = r_4c_sec + 1
    _style_header_row(
        ws,
        r_4c_hdr,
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
    r_4c_start = r_4c_hdr + 1
    ab_rows: list[tuple[str, float, dict[str, Any]]] = []
    for slot_key, slot_lbl in (("primary", "Primary"), ("hedge", "Hedge")):
        slot_d = alpha_ab[slot_key]
        sel_a = float(slot_d["selected_alpha"])
        for ar in slot_d["alpha_ablation"]:
            ab_rows.append((slot_lbl, sel_a, ar))

    exp_vy_frac = _pct_to_frac(alpha_ab["primary"]["expected_test_worth_vy_pct"])
    for idx, (slot_lbl, sel_a, ar) in enumerate(ab_rows):
        r = r_4c_start + idx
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
        fmts_4c = (None, _FMT_DEC2, None, None, _FMT_DEC5, _FMT_PCT, _FMT_PCT, _FMT_SCI, _FMT_DEC2, _FMT_DEC2, _FMT_DEC5, _FMT_DELTA, None)
        for c_i, fmt in enumerate(fmts_4c, start=1):
            al = "center" if c_i in (3, 4, 13) else ("left" if c_i == 1 else "right")
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align=al, highlight=is_sel)
    _apply_status_cf(ws, f"C{r_4c_start}:D{r_4c_start + len(ab_rows) - 1}")

    # 4D: Per-Venue Prior Shift Audit Table
    r_4d_sec = r_4c_start + len(ab_rows) + 1
    ws.cell(r_4d_sec, 1, "4D. Per-Venue Prior Shift Audit (prior_shift_audit.csv, Primary alpha*=0.0)").font = _SECTION_FONT
    r_4d_hdr = r_4d_sec + 1
    _style_header_row(
        ws,
        r_4d_hdr,
        [
            "Venue",
            "N OOF",
            "OOF True Worth %",
            "OOF Pred Worth %",
            "OOF Kept %",
            "N Test",
            "Expected Test (v,y) %",
            "Aligned Test Worth %",
            "Test Kept %",
            "Test Venue Drift (pp)",
        ],
    )
    ps_venues = ps_df[ps_df["venue"] != "ALL"].copy()
    r_4d_start = r_4d_hdr + 1
    for idx, (_, pr) in enumerate(ps_venues.iterrows()):
        r = r_4d_start + idx
        ws.cell(r, 1, str(pr["venue"]).upper())
        ws.cell(r, 2, int(pr["n_oof"]))
        ws.cell(r, 3, _pct_to_frac(pr["oof_true_worth_pct"]))
        ws.cell(r, 4, _pct_to_frac(pr["oof_pred_worth_pct"]))
        ws.cell(r, 5, _pct_to_frac(pr["oof_kept_pct"]))
        ws.cell(r, 6, int(pr["n_test"]))
        ws.cell(r, 7, _pct_to_frac(pr["expected_test_worth_vy"]))
        ws.cell(r, 8, _pct_to_frac(pr["test_pred_worth_pct"]))
        ws.cell(r, 9, _pct_to_frac(pr["test_kept_pct"]))
        ws.cell(r, 10, f"=(H{r}-G{r})*100")
        fmts_4d = (None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PP)
        for c_i, fmt in enumerate(fmts_4d, start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i == 1 else "right", highlight=(c_i == 10))

    r_4d_end = r_4d_start + len(ps_venues) - 1
    r_4d_tot = r_4d_end + 1
    ws.cell(r_4d_tot, 1, "ALL (Weighted)")
    ws.cell(r_4d_tot, 2, f"=SUM(B{r_4d_start}:B{r_4d_end})")
    for c_i in (3, 4, 5):
        cl = get_column_letter(c_i)
        ws.cell(r_4d_tot, c_i, f"=SUMPRODUCT($B${r_4d_start}:$B${r_4d_end},{cl}{r_4d_start}:{cl}{r_4d_end})/B{r_4d_tot}")
    ws.cell(r_4d_tot, 6, f"=SUM(F{r_4d_start}:F{r_4d_end})")
    for c_i in (7, 8, 9):
        cl = get_column_letter(c_i)
        ws.cell(r_4d_tot, c_i, f"=SUMPRODUCT($F${r_4d_start}:$F${r_4d_end},{cl}{r_4d_start}:{cl}{r_4d_end})/F{r_4d_tot}")
    ws.cell(r_4d_tot, 10, f"=(H{r_4d_tot}-G{r_4d_tot})*100")
    for c_i, fmt in enumerate((None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PP), start=1):
        _style_data_cell(ws.cell(r_4d_tot, c_i), 0, fmt, align="left" if c_i == 1 else "right", is_total=True)

    _autofit_columns(ws)


def _build_cav_dnn_and_repro_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s11: dict[str, Any]) -> None:
    ws = wb.create_sheet("CAV_DNN_and_Repro")
    ws.views.sheetView[0].showGridLines = True

    raw = dict(s11.get("raw", {}) or {})
    s11_dir = Path(s11["artifacts_s11_dir"])
    s11_es = _load_json(s11_dir / "ensemble_summary.json")
    s1_dir = _resolve_path(cfg, raw, "artifacts_dir", "artifacts/session1")

    test_df = pd.read_parquet(s1_dir / "test_clean.parquet")
    doi_te = pd.read_parquet(s1_dir / "doi_forensics_test.parquet")
    test_df["sub_venue"] = doi_te["sub_venue"].astype(str)

    npz = np.load(s11_dir / "oof_and_test_predictions.npz", allow_pickle=False)
    p_al = npz["test_probs_aligned"]
    p_worth = 1.0 - p_al[:, 0]
    mu_al = p_al @ np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
    prob_df = pd.DataFrame({"id": npz["test_ids"].astype(int), "s11_p_worth": p_worth, "s11_mu_gain": mu_al})
    meta_df = test_df[["id", "sub_venue", "clean_title"]].merge(prob_df, on="id", how="left").set_index("id")

    ws["A1"] = "Session 11 CAV DNN Verification Forensics (7 Monitor IDs) & Submission SHA-256 Reproducibility"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = "Tracks 7 CAV DNN monitor IDs across S6 Hedge -> S8 -> S9 -> S10 -> S11 Primary & Hedge, plus live & archived SHA-256."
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
            "S6 Hedge Rank",
            "S8 Primary Rank",
            "S9 Primary Rank",
            "S10 Primary Rank",
            "S10 Hedge Rank",
            "S11 P(worth)",
            "S11 Mu Gain",
            "S11 Primary Prio",
            "S11 Primary Rank",
            "S11 Hedge Prio",
            "S11 Hedge Rank",
            "Rank Gain (S8P - S11P)",
            "Rank Diff (S10P - S11P)",
            "Prio Delta (S11P - S10P)",
        ],
    )

    cav_rows = sorted(list(s11_es["cav_dnn_rank_comparison"]["table"]), key=lambda x: int(x["S11_Primary_rank"]))
    r_start = r_hdr + 1
    for idx, rec in enumerate(cav_rows):
        r = r_start + idx
        pid = int(rec["id"])
        m_row = meta_df.loc[pid]
        ws.cell(r, 1, pid)
        ws.cell(r, 2, str(m_row["sub_venue"]))
        ws.cell(r, 3, str(m_row["clean_title"])[:64])
        ws.cell(r, 4, int(rec["S6_Hedge_rank"]))
        ws.cell(r, 5, int(rec["S8_Primary_archived_rank"]))
        ws.cell(r, 6, int(rec["S9_Primary_archived_rank"]))
        ws.cell(r, 7, int(rec["S10_Primary_archived_rank"]))
        ws.cell(r, 8, int(rec["S10_Hedge_archived_rank"]))
        ws.cell(r, 9, float(m_row["s11_p_worth"]))
        ws.cell(r, 10, float(m_row["s11_mu_gain"]))
        ws.cell(r, 11, float(rec["S11_Primary_priority"]))
        ws.cell(r, 12, int(rec["S11_Primary_rank"]))
        ws.cell(r, 13, float(rec["S11_Hedge_priority"]))
        ws.cell(r, 14, int(rec["S11_Hedge_rank"]))
        ws.cell(r, 15, f"=E{r}-L{r}")
        ws.cell(r, 16, f"=G{r}-L{r}")
        ws.cell(r, 17, f"=K{r}-{float(rec['S10_Primary_archived_priority']):.6f}")

        fmts = (
            _FMT_INT, None, None,
            _FMT_INT, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_INT,
            _FMT_PCT, _FMT_DEC, _FMT_DEC, _FMT_INT, _FMT_DEC, _FMT_INT,
            _FMT_INT, _FMT_INT, _FMT_DELTA4,
        )
        for c_i, fmt in enumerate(fmts, start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i in (2, 3) else "right", highlight=(c_i in (12, 14, 15)))

    r_end = r_start + len(cav_rows) - 1
    for offset, (agg_fn, lbl) in enumerate((("AVERAGE", "AVERAGE ACROSS 7 MONITOR PAPERS"), ("MIN", "MIN ACROSS 7 PAPERS"), ("MAX", "MAX ACROSS 7 PAPERS"))):
        rr = r_end + 1 + offset
        ws.cell(rr, 1, f"=COUNTA(A{r_start}:A{r_end})")
        ws.cell(rr, 2, agg_fn)
        ws.cell(rr, 3, lbl)
        for c_i in range(4, 18):
            cl = get_column_letter(c_i)
            ws.cell(rr, c_i, f"={agg_fn}({cl}{r_start}:{cl}{r_end})")
        rk_fmt = _FMT_DEC2 if agg_fn == "AVERAGE" else _FMT_INT
        fmts_agg = (
            _FMT_INT, None, None,
            rk_fmt, rk_fmt, rk_fmt, rk_fmt, rk_fmt,
            _FMT_PCT, _FMT_DEC, _FMT_DEC, rk_fmt, _FMT_DEC, rk_fmt,
            rk_fmt, rk_fmt, _FMT_DELTA4,
        )
        for c_i, fmt in enumerate(fmts_agg, start=1):
            _style_data_cell(ws.cell(rr, c_i), 0, fmt, align="left" if c_i in (2, 3) else "right", is_total=True)

    # 5B: Live Submissions & Archive SHA-256 Checksums
    has_s11_5 = (cfg.project_root / "artifacts" / "session11_5" / "ensemble_summary.json").exists()
    r_5b_sec = r_end + 5
    ws.cell(r_5b_sec, 1, "5B. Live Session 11.5 Submissions & Immutable submissions/archive/* SHA-256 Integrity" if has_s11_5 else "5B. Live Session 11 Submissions & Immutable submissions/archive/* SHA-256 Integrity").font = _SECTION_FONT
    r_5b_hdr = r_5b_sec + 1
    _style_header_row(
        ws,
        r_5b_hdr,
        ["Role", "Relative Path", "Rows", "Kept (>0)", "Kept %", "File Bytes", "SHA-256 Checksum", "Integrity Status"],
    )
    live_p_lbl = "LIVE_S11_5_PRIMARY" if has_s11_5 else "LIVE_S11_PRIMARY"
    live_h_lbl = "LIVE_S11_5_HEDGE" if has_s11_5 else "LIVE_S11_HEDGE"
    sub_files: list[tuple[str, Path]] = [
        (live_p_lbl, _resolve_path(cfg, raw, "primary_sub_path", "submissions/submission.csv")),
        (live_h_lbl, _resolve_path(cfg, raw, "hedge_sub_path", "submissions/submission_hedge.csv")),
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

    # 5C: CLI Reproducibility Commands
    r_5c_sec = r_5b_tot + 2
    ws.cell(r_5c_sec, 1, "5C. Reproducibility CLI Commands (PC GPU & Offline Laptop CPU)").font = _SECTION_FONT
    cmds = [
        ("Full Pipeline (PC CUDA)", "uv run python main.py --mode full --config configs/session11.yaml --profile auto --seed 42"),
        ("Offline Evaluate (S11.5 Laptop CPU)", "$env:HF_HUB_OFFLINE='1'; uv run python main.py --mode evaluate --config configs/session11_5.yaml --profile laptop --seed 42"),
        ("Regenerate Report & Audit (S11.5)", "uv run python main.py --mode report --config configs/session11_5.yaml --profile laptop --seed 42"),
        ("Run Session 11 + 11.5 + E2E Tests", "uv run pytest tests/test_session11_5_postprocess_vector_cal.py tests/test_session11_cross_encoder_and_venue_meta.py tests/test_e2e_submission.py -v"),
    ]
    for idx, (lbl, cmd) in enumerate(cmds):
        rr = r_5c_sec + 1 + idx
        ws.cell(rr, 1, lbl)
        ws.cell(rr, 2, cmd)
        _style_data_cell(ws.cell(rr, 1), idx, align="left")
        _style_data_cell(ws.cell(rr, 2), idx, align="left")

    _autofit_columns(ws, min_width=10, max_width=70)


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
        with tempfile.TemporaryDirectory(prefix="xlsx_recalc_s11_") as tmp_dir:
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


def generate_session11_audit_workbook(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session11.yaml",
    output_path: Path | None = None,
    recalculate: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Build, save, and LibreOffice-recalculate the Session 11 5-tab audit workbook."""
    eff_cfg = cfg or load_config(config_path)
    eff_cfg.ensure_output_dirs()
    s11 = load_session11_settings(eff_cfg, config_path=config_path)
    raw = dict(s11.get("raw", {}) or {})
    default_out = _resolve_path(
        eff_cfg,
        raw,
        "audit_xlsx_s11",
        "reports/tables/session11_cross_encoder_and_venue_meta_audit.xlsx",
    )

    out_path = output_path or default_out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()
    default_ws = wb.active
    _build_executive_summary_tab(wb, eff_cfg, s11)
    _build_cross_encoders_tab(wb, eff_cfg, s11)
    _build_stage2_v6_and_qf_tab(wb, eff_cfg, s11)
    _build_meta_grid_and_align_tab(wb, eff_cfg, s11)
    _build_cav_dnn_and_repro_tab(wb, eff_cfg, s11)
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
        raise RuntimeError(f"Session 11 XLSX formula audit failed: {audit_info}")
    return out_path, audit_info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Session 11 Cross-Encoder & Venue-Meta Audit XLSX.")
    parser.add_argument("--config", type=str, default="configs/session11.yaml", help="YAML config path.")
    parser.add_argument("--output", type=str, default=None, help="Output .xlsx path.")
    parser.add_argument("--no-recalc", action="store_true", help="Skip LibreOffice recalculation.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    out_path, info = generate_session11_audit_workbook(
        cfg=cfg,
        config_path=args.config,
        output_path=Path(args.output) if args.output else None,
        recalculate=not args.no_recalc,
    )
    print(f"Saved Session 11 audit workbook: {out_path}")
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
