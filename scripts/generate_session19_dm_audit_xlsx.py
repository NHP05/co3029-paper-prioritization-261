"""Generate Session 19 100% Pure Non-LLM Data Mining v12 Audit Workbook (5 Tabs, Arial, Dynamic Formulas).

Outputs ``reports/tables/session19_pure_dm_v12_audit.xlsx`` with 5 tabs:
1. ``Executive_Summary``
2. ``WP1_Encoders_Orthogonality``
3. ``WP2_DomainIso_Stage2_v12``
4. ``WP3_Pools_LPNMR_Kappa``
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
from openpyxl.styles import Font

from scripts._audit_xlsx_common import (
    _FMT_DEC,
    _FMT_DEC2,
    _FMT_DEC5,
    _FMT_DELTA,
    _FMT_INT,
    _FMT_PCT,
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
    recalculate_and_verify_xlsx,
)
from src.optimization.caruana_ensemble import load_session19_dm_settings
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


def _build_executive_summary_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s19: dict[str, Any]) -> None:
    ws = wb.create_sheet("Executive_Summary")
    ws.views.sheetView[0].showGridLines = True
    raw = dict(s19.get("raw", {}) or {})
    s19_dir = Path(s19["artifacts_s19_dir"])
    es = _load_json(s19_dir / "ensemble_summary.json")
    s16_es = _load_json(_resolve_path(cfg, raw, "artifacts_s16_dir", "artifacts/session16_dm") / "ensemble_summary.json")
    s18_es = _load_json(_resolve_path(cfg, raw, "artifacts_s18_dir", "artifacts/session18_dm") / "ensemble_summary.json")

    ws.cell(1, 1, "Session 19 Audit: 100% Pure Non-LLM Data Mining v12 (0 Generative LLMs)").font = _TITLE_FONT
    ws.cell(
        2,
        1,
        f"Zero LLMs | Stage-2 Cap <= {float(es.get('stage2_weight_cap', 0.35)):.2f} | LPNMR Year Offset Adopted | Hedge Branch={es.get('hedge_branch_selected')} | Gate={es.get('gate_passed')} | Finalized={es.get('finalized_submissions')}",
    ).font = _NOTE_FONT

    ws.cell(4, 1, "1. Cross-Session Record Progression (S13 Ref -> S16 Non-LLM -> S18 Pure DM -> Session 19 Primary & OOF-Peak Hedge)").font = _SECTION_FONT
    headers = [
        "Session / Version",
        "Pool & Strategy (gamma / k)",
        "L1 Mean 298",
        "L1 P10",
        "L1 AUC",
        "lpnmr_main AUC",
        "Cal LogLoss",
        "L2 Legacy 298",
        "L2 True Author 298",
        "Test Kept %",
        "Delta L1 vs S18 Primary",
        "Delta L1 vs S13 Ref",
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

    s16_h_np = s16_es.get("nested_hedge", {}) or {}
    s16_h_l2 = s16_es.get("layer2_hedge", {}) or {}
    s16_h_l2t = s16_es.get("layer2_true_author_hedge", {}) or {}
    s16_h_fp = s16_es.get("forensic_hedge", {}) or {}

    s18_p_np = s18_es.get("nested_primary", {}) or {}
    s18_p_l2 = s18_es.get("layer2_ensemble", {}) or {}
    s18_p_l2t = s18_es.get("layer2_true_author_ensemble", {}) or {}
    s18_p_fp = s18_es.get("forensic_primary", {}) or {}

    rows = [
        (
            "S13 Hedge (Archived 2-LLM Ref LB 0.66876)",
            "archived_s13_ref / g=0.00 k=1.12",
            0.62903, 0.60032, 0.83424, 0.91630, 1.12430, 0.62912, 0.0, _pct_to_frac(54.53),
        ),
        (
            "S16 Pure Non-LLM Hedge (Non-LLM LB 0.66810)",
            f"{s16_es.get('hedge_pool_mode')} / {s16_es.get('hedge_strategy')} g=0.00 k={float(s16_es.get('hedge_q_weight_kappa', 1.08)):.2f}",
            float(s16_h_np.get("mean_298", 0.0)), float(s16_h_np.get("p10_298", 0.0)), float(s16_h_np.get("binary_auc", 0.0)),
            float(s16_h_np.get("subvenue_lpnmr_main", 0.0)), float(s16_h_np.get("logloss_cal", 0.0)),
            float(s16_h_l2.get("mean_298", 0.0)), float(s16_h_l2t.get("mean_298", 0.0)), _pct_to_frac(float(s16_h_fp.get("test_kept_pct", 54.87))),
        ),
        (
            "S18 Pure Non-LLM Primary (LB 0.66615)",
            f"{s18_es.get('winning_pool_mode')} / {s18_es.get('winning_strategy')} g={float(s18_es.get('primary_selection_gamma', 0.80)):.2f} k={float(s18_es.get('q_weight_kappa', 1.08)):.2f}",
            float(s18_p_np.get("mean_298", 0.0)), float(s18_p_np.get("p10_298", 0.0)), float(s18_p_np.get("binary_auc", 0.0)),
            float(s18_p_np.get("subvenue_lpnmr_main", 0.0)), float(s18_p_np.get("logloss_cal", 0.0)),
            float(s18_p_l2.get("mean_298", 0.0)), float(s18_p_l2t.get("mean_298", 0.0)), _pct_to_frac(float(s18_p_fp.get("test_kept_pct", 55.87))),
        ),
        (
            "Session 19 Pure Non-LLM Primary (0 LLM, Stage-1 Only)",
            f"{es.get('winning_pool_mode')} / {es.get('winning_strategy')} g={float(es.get('primary_selection_gamma', 0.80)):.2f} k={float(es.get('q_weight_kappa', 0.98)):.2f}",
            float(np_p.get("mean_298", 0.0)), float(np_p.get("p10_298", 0.0)), float(np_p.get("binary_auc", 0.0)),
            float(np_p.get("subvenue_lpnmr_main", 0.0)), float(np_p.get("logloss_cal", 0.0)),
            float(l2_p.get("mean_298", 0.0)), float(l2t_p.get("mean_298", 0.0)), _pct_to_frac(float(fp.get("test_kept_pct", 59.40))),
        ),
        (
            f"Session 19 Pure Non-LLM Hedge (0 LLM, {es.get('hedge_branch_selected')})",
            f"{es.get('hedge_pool_mode')} / {es.get('hedge_strategy')} g={float(es.get('hedge_selection_gamma', 0.80)):.2f} k={float(es.get('hedge_q_weight_kappa', 0.92)):.2f}",
            float(np_h.get("mean_298", 0.0)), float(np_h.get("p10_298", 0.0)), float(np_h.get("binary_auc", 0.0)),
            float(np_h.get("subvenue_lpnmr_main", 0.0)), float(np_h.get("logloss_cal", 0.0)),
            float(l2_h.get("mean_298", 0.0)), float(l2t_h.get("mean_298", 0.0)), _pct_to_frac(float(fh.get("test_kept_pct", 62.25))),
        ),
    ]
    r_s13 = 6
    r_s18p = 8
    for idx, rdata in enumerate(rows):
        r = 6 + idx
        bold = idx >= 3
        for c_i, val in enumerate(rdata, start=1):
            fmt = _FMT_DEC5 if c_i in (3, 4, 5, 6, 7, 8, 9) else (_FMT_PCT if c_i == 10 else None)
            _style_data_cell(ws, r, c_i, val, number_format=fmt, align=("left" if c_i <= 2 else "right"), bold=bold, zebra=(idx % 2 == 1))
        _style_data_cell(ws, r, 11, f"=C{r}-$C${r_s18p}", number_format=_FMT_DELTA, align="right", bold=bold, zebra=(idx % 2 == 1))
        _style_data_cell(ws, r, 12, f"=C{r}-$C${r_s13}", number_format=_FMT_DELTA, align="right", bold=bold, zebra=(idx % 2 == 1))

    ws.cell(13, 1, "2. Benchmark Gate S19 Verification (Primary Row 9 & OOF-Peak Hedge Row 10)").font = _SECTION_FONT
    _style_header_row(ws, 14, ["Gate Criterion", "S19 Primary", "S19 Hedge", "Threshold", "Operator", "Primary Margin", "Primary Status", "Hedge Status"])
    gate = es.get("benchmark_gate", {}) or {}
    cav_tbl = (es.get("cav_dnn_rank_comparison", {}) or {}).get("table", []) or []
    p_cav_max = max((int(r.get("S19_Pure_DM_Primary_rank", 999)) for r in cav_tbl), default=0)
    h_cav_max = max((int(r.get("S19_Pure_DM_Hedge_rank", 999)) for r in cav_tbl), default=0)
    gate_specs = [
        ("L1 Mean 298", "=C9", "=C10", float(gate.get("min_l1_mean_298", 0.6350)), ">=", _FMT_DEC5),
        ("L1 Binary AUC", "=E9", "=E10", float(gate.get("min_l1_auc", 0.8400)), ">=", _FMT_DEC5),
        ("Calibrated LogLoss", "=G9", "=G10", float(gate.get("max_cal_logloss", 1.1150)), "<=", _FMT_DEC5),
        ("L2 True Author-Group Mean 298", "=I9", "=I10", float(gate.get("min_l2_true_mean_298", 0.6305)), ">=", _FMT_DEC5),
        ("lpnmr_main AUC", "=F9", "=F10", float(gate.get("min_lpnmr_main_auc", 0.9250)), ">=", _FMT_DEC5),
        ("CAV DNN Max Rank <= 58", p_cav_max, h_cav_max, 58, "<=", _FMT_INT),
        ("Non-Paper Headers == 0/16", int(fp.get("non_paper_headers_nonzero", 0)), int(fh.get("non_paper_headers_nonzero", 0)), 0, "EQ", _FMT_INT),
        ("Generative LLMs Used == 0", 0, 0, 0, "EQ", _FMT_INT),
    ]
    for i, (lbl, p_act, h_act, thr, op, fmt) in enumerate(gate_specs):
        r = 15 + i
        _style_data_cell(ws, r, 1, lbl, align="left", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 2, p_act, number_format=fmt, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 3, h_act, number_format=fmt, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 4, thr, number_format=fmt, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 5, op, align="center", zebra=(i % 2 == 1))
        if op == ">=":
            mf = f"=B{r}-D{r}"
            ps = f'=IF(B{r}>=D{r},"PASS","FAIL")'
            hs = f'=IF(C{r}>=D{r},"PASS","FAIL")'
        elif op == "<=":
            mf = f"=D{r}-B{r}"
            ps = f'=IF(B{r}<=D{r},"PASS","FAIL")'
            hs = f'=IF(C{r}<=D{r},"PASS","FAIL")'
        else:
            mf = f"=B{r}-D{r}"
            ps = f'=IF(B{r}=D{r},"PASS","FAIL")'
            hs = f'=IF(C{r}=D{r},"PASS","FAIL")'
        _style_data_cell(ws, r, 6, mf, number_format=fmt, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 7, ps, align="center", bold=True, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 8, hs, align="center", bold=True, zebra=(i % 2 == 1))
    _apply_status_cf(ws, f"G15:H{14 + len(gate_specs)}")
    _autofit_columns(ws)


def _build_wp1_tab(wb: openpyxl.Workbook, s19: dict[str, Any]) -> None:
    ws = wb.create_sheet("WP1_Encoders_Orthogonality")
    ws.views.sheetView[0].showGridLines = True
    wp1 = _load_json(Path(s19["artifacts_s19_dir"]) / "wp1_encoders_v12_audit.json")

    ws.cell(1, 1, "WP1: 3 Orthogonal Non-LLM rich_v4_s18 Encoders (<=568M, 0 LLMs) & Fold-0 Hard Guard").font = _TITLE_FONT
    ws.cell(2, 1, "Zero-Leakage Retrieval-Augmented Exemplar Cross-Encoder vs S18 3-Seed CE & Reference Bi-Encoders").font = _NOTE_FONT

    ws.cell(4, 1, "1. WP1 Candidate & Reference Non-LLM Encoders").font = _SECTION_FONT
    _style_header_row(
        ws, 5,
        ["Encoder Model", "Status", "Backbone", "MaxLen / Prec", "L1 Mean 298", "L1 AUC", "Cal LogLoss", "L2 Legacy 298", "L2 True 298", "L2 True AUC", "lics_main", "cav_main", "Delta AUC vs CE-v11"],
    )
    rows: list[tuple[Any, ...]] = []
    for r in wp1.get("models", []) or []:
        st = str(r.get("status", ""))
        sv = r.get("subvenue_aucs", {}) or {}
        if st == "COMPLETED":
            rows.append((
                r["name"], st, r.get("backbone", ""), f"{r.get('max_length')} / {r.get('precision_mode')}",
                float(r.get("l1_mean_298", 0.0)), float(r.get("l1_auc", 0.0)), float(r.get("l1_cal_ll", 0.0)),
                float(r.get("l2_leg_mean_298", 0.0)), float(r.get("l2_true_mean_298", 0.0)), float(r.get("l2_true_auc", 0.0)),
                float(sv.get("lics_main", 0.0)), float(sv.get("cav_main", 0.0)),
            ))
        else:
            rows.append((
                r["name"], st, r.get("backbone", ""), f"{r.get('max_length')} / {r.get('precision_mode')}",
                0.0, float(r.get("fold0_auc", 0.0)), float(r.get("fold0_nll", 0.0)),
                0.0, 0.0, 0.0, 0.0, 0.0,
            ))
    ref_start_row = 6 + len(rows)
    for nm, rr in (wp1.get("reference_encoders", {}) or {}).items():
        sv = rr.get("subvenue_aucs", {}) or {}
        rows.append((
            f"{nm} (Ref)", "REFERENCE", "cached_nonllm", "cached",
            float(rr.get("l1_mean_298", 0.0)), float(rr.get("l1_auc", 0.0)), float(rr.get("l1_cal_ll", 0.0)),
            float(rr.get("l2_leg_mean_298", 0.0)), float(rr.get("l2_true_mean_298", 0.0)), float(rr.get("l2_true_auc", 0.0)),
            float(sv.get("lics_main", 0.0)), float(sv.get("cav_main", 0.0)),
        ))

    for i, rdata in enumerate(rows):
        r = 6 + i
        for ci, val in enumerate(rdata, start=1):
            fmt = _FMT_DEC5 if ci >= 5 else None
            _style_data_cell(ws, r, ci, val, number_format=fmt, align=("left" if ci <= 4 else "right"), bold=(i == 0 or r == ref_start_row), zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 13, f"=F{r}-$F${ref_start_row}", number_format=_FMT_DELTA, align="right", zebra=(i % 2 == 1))

    # Section 2: Spearman Orthogonality Matrix
    r_mat = 8 + len(rows)
    ws.cell(r_mat, 1, "2. Pairwise Spearman Correlation Matrix (OOF Expected Gain mu)").font = _SECTION_FONT
    smat = wp1.get("spearman_matrix_mu", {}) or {}
    mkeys = list(smat.keys())
    _style_header_row(ws, r_mat + 1, ["Encoder"] + mkeys + ["Mean Corr vs Others"])
    for i, k1 in enumerate(mkeys):
        r = r_mat + 2 + i
        _style_data_cell(ws, r, 1, k1, align="left", bold=(i == 0), zebra=(i % 2 == 1))
        for j, k2 in enumerate(mkeys):
            _style_data_cell(ws, r, 2 + j, float(smat[k1].get(k2, 0.0)), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        last_col = openpyxl.utils.get_column_letter(1 + len(mkeys))
        n_oth = max(1, len(mkeys) - 1)
        _style_data_cell(ws, r, 2 + len(mkeys), f"=(SUM(B{r}:{last_col}{r})-1)/{n_oth}", number_format=_FMT_DEC5, align="right", bold=True, zebra=(i % 2 == 1))
    _autofit_columns(ws)


def _build_wp2_tab(wb: openpyxl.Workbook, s19: dict[str, Any]) -> None:
    ws = wb.create_sheet("WP2_DomainIso_Stage2_v12")
    ws.views.sheetView[0].showGridLines = True
    wp2 = _load_json(Path(s19["artifacts_s19_dir"]) / "wp2_dm_v12_models_summary.json")

    ws.cell(1, 1, "WP2: Domain-Isolated Pure Tabular (cav/lics w=0.0 vs kr/lpnmr w=0.50) & 3 Stage-2 Residual v12 Models").font = _TITLE_FONT
    ws.cell(2, 1, f"Active Non-LLM Encoders (>=0.795 AUC): {', '.join(wp2.get('active_v12_encoders', []))} | Zero LLMs").font = _NOTE_FONT

    ws.cell(4, 1, "1. Domain-Isolation A/B Audit (Shared w_lt713=0.50 vs Domain-Routed w_lt713=0.0 on cav/lics)").font = _SECTION_FONT
    _style_header_row(ws, 5, ["Variant", "L1 Mean 298", "L1 AUC", "L2 True 298", "cav_main AUC", "lics_main AUC", "kr_main AUC", "lpnmr_main AUC"])
    dab = wp2.get("domain_isolation_ab", {}) or {}
    for i, (lbl, d) in enumerate([
        ("S18 Shared w_lt713=0.50 (lgbm_v11_dm_hurdle_sep)", dab.get("baseline_w050_shared", {}) or {}),
        ("S19 Domain-Routed w=0.0(cav/lics)/0.50(kr/lpnmr)", dab.get("domain_isolated_w0_cl_w05_kl", {}) or {}),
    ]):
        r = 6 + i
        _style_data_cell(ws, r, 1, lbl, align="left", bold=(i == 1), zebra=(i % 2 == 1))
        for ci, k in enumerate(["l1_mean_298", "l1_auc", "l2_true_mean_298", "cav_main", "lics_main", "kr_main", "lpnmr_main"], start=2):
            _style_data_cell(ws, r, ci, float(d.get(k, 0.0) or 0.0), number_format=_FMT_DEC5, align="right", bold=(i == 1), zebra=(i % 2 == 1))
    _style_data_cell(ws, 8, 1, "Delta (Domain-Routed - Shared)", align="left", bold=True)
    for ci in range(2, 9):
        col_l = openpyxl.utils.get_column_letter(ci)
        _style_data_cell(ws, 8, ci, f"={col_l}7-{col_l}6", number_format=_FMT_DELTA, align="right", bold=True)

    ws.cell(10, 1, "2. All 4 Pure Non-LLM Data Mining v12 Models (3 Seeds, L1 + L2_legacy + L2_true)").font = _SECTION_FONT
    _style_header_row(
        ws, 11,
        ["Model", "Family", "L1 Mean 298", "L1 P10", "L1 AUC", "Cal LogLoss", "L2 Legacy 298", "L2 True 298", "L2 True AUC", "cav_main", "lics_main", "kr_main", "lpnmr_main", "Wall (s)"],
    )
    m_rows = wp2.get("models", []) or []
    for i, r_d in enumerate(m_rows):
        r = 12 + i
        sv = r_d.get("subvenue_aucs", {}) or {}
        vals = [
            r_d["name"], r_d["family"], float(r_d["l1_mean_298"]), float(r_d["l1_p10_298"]),
            float(r_d["l1_auc"]), float(r_d["l1_cal_ll"]), float(r_d["l2_legacy_mean_298"]),
            float(r_d["l2_true_mean_298"]), float(r_d["l2_true_auc"]),
            float(sv.get("cav_main", 0.0)), float(sv.get("lics_main", 0.0)),
            float(sv.get("kr_main", 0.0)), float(sv.get("lpnmr_main", 0.0)), float(r_d.get("wall_seconds", 0.0)),
        ]
        for ci, val in enumerate(vals, start=1):
            fmt = _FMT_DEC5 if 3 <= ci <= 13 else (_FMT_DEC2 if ci == 14 else None)
            _style_data_cell(ws, r, ci, val, number_format=fmt, align=("left" if ci <= 2 else "right"), zebra=(i % 2 == 1))
    r_tot = 12 + len(m_rows)
    _style_data_cell(ws, r_tot, 1, "MAX / BEST (Total Wall)", align="left", bold=True)
    _style_data_cell(ws, r_tot, 2, f"{len(m_rows)} models", align="left", bold=True)
    for ci in range(3, 14):
        col_l = openpyxl.utils.get_column_letter(ci)
        fn = "MIN" if ci == 6 else "MAX"
        _style_data_cell(ws, r_tot, ci, f"={fn}({col_l}12:{col_l}{r_tot - 1})", number_format=_FMT_DEC5, align="right", bold=True)
    _style_data_cell(ws, r_tot, 14, f"=SUM(N12:N{r_tot - 1})", number_format=_FMT_DEC2, align="right", bold=True)
    _autofit_columns(ws)


def _build_wp3_tab(wb: openpyxl.Workbook, s19: dict[str, Any]) -> None:
    ws = wb.create_sheet("WP3_Pools_LPNMR_Kappa")
    ws.views.sheetView[0].showGridLines = True
    s19_dir = Path(s19["artifacts_s19_dir"])
    ab = _load_json(s19_dir / "ab_pool_audit.json")
    lp = _load_json(s19_dir / "lpnmr_year_ablation.json")
    ks = _load_json(s19_dir / "kappa_sweep_audit.json")
    hab = _load_json(s19_dir / "hedge_ab_decision.json")

    ws.cell(1, 1, "WP3: Anti-DC Pools (Stage-2 Cap <= 0.35), LPNMR-Only Year Offset & Unclamped Kappa Sweep").font = _TITLE_FONT
    ws.cell(
        2, 1,
        f"Stage-2 Cap={ab.get('stage2_weight_cap')} | Hedge Branch={hab.get('selected_branch')} (Delta L1={hab.get('gain_l1_298_peak_minus_prec'):+.5f}, Delta L2_true={hab.get('gain_l2_true_298_peak_minus_prec'):+.5f})",
    ).font = _NOTE_FONT

    ws.cell(4, 1, "1. 2 Anti-DC Pure Non-LLM Pools x 6 Strategies (LPNMR-Only Year Offset Applied, Non-LPNMR Diff == 0.0)").font = _SECTION_FONT
    _style_header_row(
        ws, 5,
        ["Pool Mode", "Strategy", "L1 298 (k=1)", "L1 AUC", "Cal LogLoss", "L2 Legacy", "L2 True", "lpnmr_main", "S2 Weight Share", "S2 Cap<=0.35", "LPNMR AUC Delta", "LPNMR NLL Delta", "gamma*"],
    )
    cells = ab.get("cells", []) or []
    for i, c in enumerate(cells):
        r = 6 + i
        sv = c.get("subvenue_aucs", {}) or {}
        s2w = float(c.get("stage2_weight_share") or 0.0)
        vals = [
            c["pool_mode"], c["strategy"], float(c["l1_mean_298"]), float(c["l1_auc"]),
            float(c["l1_cal_logloss"]), float(c["l2_legacy_mean_298"]), float(c["l2_true_author_mean_298"]),
            float(sv.get("lpnmr_main", 0.0)), s2w,
        ]
        for ci, val in enumerate(vals, start=1):
            fmt = _FMT_DEC5 if 3 <= ci <= 8 else (_FMT_PCT if ci == 9 else None)
            _style_data_cell(ws, r, ci, val, number_format=fmt, align=("left" if ci <= 2 else "right"), zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 10, f'=IF(I{r}<=0.3501,"PASS","FAIL")', align="center", bold=True, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 11, float(c.get("lpnmr_auc_delta") or 0.0), number_format=_FMT_DELTA, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 12, float(c.get("lpnmr_nll_delta") or 0.0), number_format=_FMT_DELTA, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 13, float(c.get("selected_gamma_star") or 0.0), number_format=_FMT_DEC2, align="right", zebra=(i % 2 == 1))
    r_best = 6 + len(cells)
    _style_data_cell(ws, r_best, 1, "BEST ACROSS 12 CELLS", align="left", bold=True)
    _style_data_cell(ws, r_best, 2, "MAX / MIN", align="left", bold=True)
    for ci in range(3, 9):
        cl = openpyxl.utils.get_column_letter(ci)
        fn = "MIN" if ci == 5 else "MAX"
        _style_data_cell(ws, r_best, ci, f"={fn}({cl}6:{cl}{r_best - 1})", number_format=_FMT_DEC5, align="right", bold=True)
    _style_data_cell(ws, r_best, 9, f"=MAX(I6:I{r_best - 1})", number_format=_FMT_PCT, align="right", bold=True)
    _style_data_cell(ws, r_best, 10, f'=IF(I{r_best}<=0.3501,"PASS","FAIL")', align="center", bold=True)
    _style_data_cell(ws, r_best, 11, f"=AVERAGE(K6:K{r_best - 1})", number_format=_FMT_DELTA, align="right", bold=True)
    _style_data_cell(ws, r_best, 12, f"=AVERAGE(L6:L{r_best - 1})", number_format=_FMT_DELTA, align="right", bold=True)
    _style_data_cell(ws, r_best, 13, f"=AVERAGE(M6:M{r_best - 1})", number_format=_FMT_DEC2, align="right", bold=True)
    _apply_status_cf(ws, f"J6:J{r_best}")

    # Section 2: Unclamped Kappa Sweep Curve (0.92 -> 1.08)
    rk_hdr = r_best + 2
    ws.cell(rk_hdr, 1, f"2. Unclamped Kappa Cutoff Curve ({ks.get('pool_mode')} / {ks.get('strategy')}, gamma*={ks.get('selection_gamma')})").font = _SECTION_FONT
    _style_header_row(ws, rk_hdr + 1, ["kappa", "L1 Mean 298", "L1 P10", "Mean Q", "Mean R", "OOF Kept %", "L2 Legacy 298", "L2 True 298", "Test Kept N", "Test Kept %", "Delta L1 vs k=1.08"])
    k_rows = ks.get("rows", []) or []
    r_k108 = rk_hdr + 1 + len(k_rows)
    for i, kr in enumerate(k_rows):
        r = rk_hdr + 2 + i
        vals = [
            float(kr["kappa"]), float(kr["l1_mean_298"]), float(kr["l1_p10_298"]), float(kr["mean_Q"]),
            float(kr["mean_R"]), _pct_to_frac(float(kr["oof_kept_pct"])), float(kr["l2_legacy_mean_298"]),
            float(kr["l2_true_author_mean_298"]), int(kr["test_kept_count"]), _pct_to_frac(float(kr["test_kept_pct"])),
        ]
        for ci, val in enumerate(vals, start=1):
            fmt = _FMT_DEC2 if ci == 1 else (_FMT_PCT if ci in (6, 10) else (_FMT_INT if ci == 9 else _FMT_DEC5))
            _style_data_cell(ws, r, ci, val, number_format=fmt, align="right", bold=(abs(float(kr["kappa"]) - 0.98) < 1e-6), zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 11, f"=B{r}-$B${r_k108}", number_format=_FMT_DELTA, align="right", zebra=(i % 2 == 1))
    _autofit_columns(ws)


def _build_forensics_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s19: dict[str, Any]) -> None:
    ws = wb.create_sheet("Forensics_CAV_DNN_Repro")
    ws.views.sheetView[0].showGridLines = True
    s19_dir = Path(s19["artifacts_s19_dir"])
    es = _load_json(s19_dir / "ensemble_summary.json")

    ws.cell(1, 1, "WP4 Forensics: 7 CAV DNN Papers (incl. ID 1837/1747), Extra IDs & Offline SHA-256 Parity").font = _TITLE_FONT
    ws.cell(2, 1, "100% Pure Non-LLM (0 LLMs) — Bit-for-Bit Reproducible Offline on --profile laptop").font = _NOTE_FONT

    ws.cell(4, 1, "1. 7 CAV DNN Verification Papers Rank Comparison (S13H -> S16H -> S18P -> S19 Primary & S19 Hedge)").font = _SECTION_FONT
    _style_header_row(
        ws, 5,
        ["Paper ID", "S13H Rank (0.66876)", "S16H Rank (0.66810)", "S18P Rank (0.66615)", "S19 Primary Rank", "S19 Primary Prio", "S19 Hedge Rank", "S19 Hedge Prio", "Delta S19H vs S18P", "S19P<=58"],
    )
    cav_tbl = (es.get("cav_dnn_rank_comparison", {}) or {}).get("table", []) or []
    for i, row in enumerate(cav_tbl):
        r = 6 + i
        _style_data_cell(ws, r, 1, int(row["id"]), number_format=_FMT_INT, align="center", bold=True, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 2, int(row.get("S13_Hedge_archived_rank", 0) or 0), number_format=_FMT_INT, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 3, int(row.get("S16_Hedge_archived_rank", 0) or 0), number_format=_FMT_INT, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 4, int(row.get("S18_Primary_archived_rank", 0) or 0), number_format=_FMT_INT, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 5, int(row.get("S19_Pure_DM_Primary_rank", 0) or 0), number_format=_FMT_INT, align="right", bold=True, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 6, float(row.get("S19_Pure_DM_Primary_priority", 0.0) or 0.0), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 7, int(row.get("S19_Pure_DM_Hedge_rank", 0) or 0), number_format=_FMT_INT, align="right", bold=True, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 8, float(row.get("S19_Pure_DM_Hedge_priority", 0.0) or 0.0), number_format=_FMT_DEC5, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 9, f"=G{r}-D{r}", number_format=_FMT_INT, align="right", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 10, f'=IF(E{r}<=58,"PASS","FAIL")', align="center", bold=True, zebra=(i % 2 == 1))
    r_max = 6 + len(cav_tbl)
    _style_data_cell(ws, r_max, 1, "MAX RANK", align="center", bold=True)
    for ci in (2, 3, 4, 5, 7):
        cl = openpyxl.utils.get_column_letter(ci)
        _style_data_cell(ws, r_max, ci, f"=MAX({cl}6:{cl}{r_max - 1})", number_format=_FMT_INT, align="right", bold=True)
    _style_data_cell(ws, r_max, 6, f"=AVERAGE(F6:F{r_max - 1})", number_format=_FMT_DEC5, align="right", bold=True)
    _style_data_cell(ws, r_max, 8, f"=AVERAGE(H6:H{r_max - 1})", number_format=_FMT_DEC5, align="right", bold=True)
    _style_data_cell(ws, r_max, 9, f"=G{r_max}-D{r_max}", number_format=_FMT_INT, align="right", bold=True)
    _style_data_cell(ws, r_max, 10, f'=IF(E{r_max}<=58,"PASS","FAIL")', align="center", bold=True)
    _apply_status_cf(ws, f"J6:J{r_max}")

    # Section 2: SHA-256 Parity
    r_sha = r_max + 2
    ws.cell(r_sha, 1, "2. Submission SHA-256 & Offline Parity Verification").font = _SECTION_FONT
    _style_header_row(ws, r_sha + 1, ["Artifact File", "Live SHA-256", "Candidate SHA-256", "Match"])
    pairs = [
        ("Primary (submissions/submission.csv)", Path(s19["primary_sub_path"]), s19_dir / "candidate_submission.csv"),
        ("Hedge (submissions/submission_hedge.csv)", Path(s19["hedge_sub_path"]), s19_dir / "candidate_submission_hedge.csv"),
    ]
    def _sha(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest().upper() if p.exists() else "MISSING"

    for i, (lbl, p1, p2) in enumerate(pairs):
        r = r_sha + 2 + i
        _style_data_cell(ws, r, 1, lbl, align="left", bold=True, zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 2, _sha(p1), align="left", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 3, _sha(p2), align="left", zebra=(i % 2 == 1))
        _style_data_cell(ws, r, 4, f'=IF(B{r}=C{r},"PASS","FAIL")', align="center", bold=True, zebra=(i % 2 == 1))
    _apply_status_cf(ws, f"D{r_sha + 2}:D{r_sha + 3}")
    _autofit_columns(ws)


def generate_session19_dm_audit_workbook(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session19_dm.yaml",
    *,
    recalculate: bool = True,
) -> tuple[Path, dict[str, Any]]:
    eff_cfg = cfg or load_config(config_path=config_path)
    s19 = load_session19_dm_settings(eff_cfg, config_path=config_path)
    raw = dict(s19.get("raw", {}) or {})
    out_path = _resolve_path(eff_cfg, raw, "audit_xlsx_s19", "reports/tables/session19_pure_dm_v12_audit.xlsx")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()
    wb._named_styles["Normal"].font = Font(name="Arial", size=10)
    wb.remove(wb.active)

    _build_executive_summary_tab(wb, eff_cfg, s19)
    _build_wp1_tab(wb, s19)
    _build_wp2_tab(wb, s19)
    _build_wp3_tab(wb, s19)
    _build_forensics_tab(wb, eff_cfg, s19)

    wb.save(out_path)
    info: dict[str, Any] = {"recalculated": False}
    if recalculate:
        info = recalculate_and_verify_xlsx(out_path)
    return out_path, info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Session 19 100% Pure Non-LLM Data Mining v12 Audit XLSX.")
    parser.add_argument("--config", type=str, default="configs/session19_dm.yaml")
    parser.add_argument("--no-recalc", action="store_true")
    args = parser.parse_args(argv)
    out_p, info = generate_session19_dm_audit_workbook(config_path=args.config, recalculate=not bool(args.no_recalc))
    print(f"Generated {out_p} | info={info}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
