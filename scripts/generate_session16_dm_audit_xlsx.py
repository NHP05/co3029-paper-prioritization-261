"""Generate Session 16 Data Mining v9 & Metric-Direct Post-Processing Audit Workbook (5 Tabs, Arial, Dynamic Formulas).

Outputs ``reports/tables/session16_dm_v9_audit.xlsx`` with 5 tabs:
1. ``Executive_Summary``
2. ``WP1_OpenAlex_v4_DMv9``
3. ``WP2_DMv9_Models``
4. ``WP3_PostProc_and_3Pool_AB``
5. ``Forensics_CAV_DNN_Repro``

Uses strictly Arial font and Excel-2007-compatible dynamic formulas only, recalculates
cached values via LibreOffice Calc, and verifies >= 100 formulas, 0 errors, and 0 None.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import openpyxl

from scripts._audit_xlsx_common import (
    _FMT_DEC,
    _FMT_DEC2,
    _FMT_DEC5,
    _FMT_DELTA,
    _FMT_INT,
    _FMT_PCT,
    _FMT_PP,
    _NOTE_FONT,
    _SECTION_FONT,
    _TITLE_FONT,
    _apply_status_cf,
    _autofit_columns,
    _load_json,
    _pct_to_frac,
    _resolve_path,
    _style_data_cell,
    _style_header_row,
    _subvenue_from_es,
    recalculate_and_verify_xlsx,
)
from src.optimization.caruana_ensemble import load_session16_dm_settings
from src.utils.config import ProjectConfig, load_config


def _build_executive_summary_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s16: dict[str, Any]) -> None:
    ws = wb.create_sheet("Executive_Summary")
    ws.views.sheetView[0].showGridLines = True
    raw = dict(s16.get("raw", {}) or {})
    s16_dir = Path(s16["artifacts_s16_dir"])
    es = _load_json(s16_dir / "ensemble_summary.json")
    s15_es = _load_json(_resolve_path(cfg, raw, "artifacts_s15_dir", "artifacts/session15_dm") / "ensemble_summary.json")
    s13_es = _load_json(_resolve_path(cfg, raw, "artifacts_s13_dir", "artifacts/session13_m5") / "ensemble_summary.json")
    s10_es = _load_json(_resolve_path(cfg, raw, "artifacts_s10_dir", "artifacts/session10") / "ensemble_summary.json")

    ws.cell(1, 1, "Session 16 Audit: Data Mining v9 (OpenAlex Labs/RefTitles/FWCI) & Metric-Direct Post-Processing").font = _TITLE_FONT
    ws.cell(
        2,
        1,
        f"0 LLM GPU Hours | Gate={es.get('gate_passed')} | Finalized={es.get('finalized_submissions')} | calibration_mode={es.get('calibration_mode')} | decoupled={es.get('decoupled')}",
    ).font = _NOTE_FONT

    ws.cell(4, 1, "1. Cross-Session Progression (S10 Pure Non-LLM -> S13 LB Record -> S15 -> Session 16 Primary & Pure Non-LLM Hedge)").font = _SECTION_FONT
    headers = [
        "Session / Version",
        "Pool & Strategy (k)",
        "L1 Mean 298",
        "L1 P10",
        "L1 AUC",
        "lpnmr_main AUC",
        "Cal LogLoss",
        "L2 Legacy 298",
        "L2 True Author 298",
        "Test Kept %",
        "Delta L1 vs S13 Hedge",
        "Delta L2_leg vs S13 Hedge",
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

    s10_h_np = s10_es.get("nested_hedge", {}) or {}
    s10_h_l2 = s10_es.get("layer2_hedge", {}) or {}
    s10_h_fp = s10_es.get("forensic_hedge", {}) or {}

    s13_h_np = s13_es.get("nested_hedge", {}) or {}
    s13_h_l2 = s13_es.get("layer2_hedge", {}) or {}
    s13_h_fp = s13_es.get("forensic_hedge", {}) or {}

    s15_p_np = s15_es.get("nested_primary", {}) or {}
    s15_p_l2 = s15_es.get("layer2_ensemble", {}) or {}
    s15_p_l2t = s15_es.get("layer2_true_author_ensemble", {}) or {}
    s15_p_fp = s15_es.get("forensic_primary", {}) or {}

    s15_h_np = s15_es.get("nested_hedge", {}) or {}
    s15_h_l2 = s15_es.get("layer2_hedge", {}) or {}
    s15_h_l2t = s15_es.get("layer2_true_author_hedge", {}) or {}
    s15_h_fp = s15_es.get("forensic_hedge", {}) or {}

    rows = [
        (
            "S10 Hedge (Non-LLM LB 0.66528)",
            f"s10_pure_nonllm / k={float(s10_es.get('hedge_q_weight_kappa', 1.10)):.2f}",
            float(s10_h_np.get("mean_298", 0.0)),
            float(s10_h_np.get("p10_298", 0.0)),
            float(s10_h_np.get("binary_auc", 0.0)),
            float(_subvenue_from_es(s10_es, "nested_hedge")[3]),
            float(s10_h_np.get("logloss_cal", 0.0)),
            float(s10_h_l2.get("mean_298", 0.0)),
            0.0,
            _pct_to_frac(float(s10_h_fp.get("test_kept_pct", 55.20))),
        ),
        (
            "M5-S13 Hedge (LB Record 0.66876)",
            f"s13_plus_v6res / l2_logit k={float(s13_es.get('hedge_q_weight_kappa', 1.12)):.2f}",
            float(s13_h_np.get("mean_298", 0.0)),
            float(s13_h_np.get("p10_298", 0.0)),
            float(s13_h_np.get("binary_auc", 0.0)),
            float(_subvenue_from_es(s13_es, "nested_hedge")[3]),
            float(s13_h_np.get("logloss_cal", 0.0)),
            float(s13_h_l2.get("mean_298", 0.0)),
            0.0,
            _pct_to_frac(float(s13_h_fp.get("test_kept_pct", 54.53))),
        ),
        (
            "S15 DM Primary (LB 0.66302)",
            f"{s15_es.get('winning_pool_mode')} / k={float(s15_es.get('q_weight_kappa', 1.12)):.2f}",
            float(s15_p_np.get("mean_298", 0.0)),
            float(s15_p_np.get("p10_298", 0.0)),
            float(s15_p_np.get("binary_auc", 0.0)),
            float(s15_p_np.get("subvenue_lpnmr_main", 0.0)),
            float(s15_p_np.get("logloss_cal", 0.0)),
            float(s15_p_l2.get("mean_298", 0.0)),
            float(s15_p_l2t.get("mean_298", 0.0)),
            _pct_to_frac(float(s15_p_fp.get("test_kept_pct", 54.53))),
        ),
        (
            "S15 DM Hedge (Pure 0-LLM LB 0.66291)",
            f"{s15_es.get('hedge_pool_mode')} / k={float(s15_es.get('hedge_q_weight_kappa', 1.12)):.2f}",
            float(s15_h_np.get("mean_298", 0.0)),
            float(s15_h_np.get("p10_298", 0.0)),
            float(s15_h_np.get("binary_auc", 0.0)),
            float(s15_h_np.get("subvenue_lpnmr_main", 0.0)),
            float(s15_h_np.get("logloss_cal", 0.0)),
            float(s15_h_l2.get("mean_298", 0.0)),
            float(s15_h_l2t.get("mean_298", 0.0)),
            _pct_to_frac(float(s15_h_fp.get("test_kept_pct", 53.86))),
        ),
        (
            "S16 DM v9 Primary (LIVE)",
            f"{es.get('winning_pool_mode')} / {es.get('winning_strategy')} k={float(es.get('q_weight_kappa', 1.00)):.2f}",
            float(np_p.get("mean_298", 0.0)),
            float(np_p.get("p10_298", 0.0)),
            float(np_p.get("binary_auc", 0.0)),
            float(np_p.get("subvenue_lpnmr_main", 0.0)),
            float(np_p.get("logloss_cal", 0.0)),
            float(l2_p.get("mean_298", 0.0)),
            float(l2t_p.get("mean_298", 0.0)),
            _pct_to_frac(float(fp.get("test_kept_pct", 0.0))),
        ),
        (
            "S16 DM v9 Hedge (Pure 0-LLM LIVE)",
            f"{es.get('hedge_pool_mode')} / {es.get('hedge_strategy')} k={float(es.get('hedge_q_weight_kappa', 1.00)):.2f}",
            float(np_h.get("mean_298", 0.0)),
            float(np_h.get("p10_298", 0.0)),
            float(np_h.get("binary_auc", 0.0)),
            float(np_h.get("subvenue_lpnmr_main", 0.0)),
            float(np_h.get("logloss_cal", 0.0)),
            float(l2_h.get("mean_298", 0.0)),
            float(l2t_h.get("mean_298", 0.0)),
            _pct_to_frac(float(fh.get("test_kept_pct", 0.0))),
        ),
    ]
    r0 = 6
    s13_ref_row = r0 + 1
    for idx, rec in enumerate(rows):
        r = r0 + idx
        vals = list(rec) + [f"=C{r}-$C${s13_ref_row}", f"=H{r}-$H${s13_ref_row}"]
        fmts = (None, None, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_PCT, _FMT_DELTA, _FMT_DELTA)
        for c_i, (val, fmt) in enumerate(zip(vals, fmts), start=1):
            _style_data_cell(ws.cell(r, c_i, val), idx, fmt, align="left" if c_i <= 2 else "right")

    ws.cell(14, 1, "2. Gate S16 Hard Benchmark & Zero-Leakage Verification (Dynamic Formulas)").font = _SECTION_FONT
    _style_header_row(ws, 15, ["Gate Metric / Invariant", "Primary Observed", "Threshold", "Operator", "Margin", "Status"])
    bg = es.get("benchmark_gate", {}) or {}
    pa = es.get("prior_alignment", {}) or {}
    feat_audit = _load_json(s16_dir / "dm_v9_feature_audit.json")
    v4_audit = _load_json(_resolve_path(cfg, raw, "deep_enrichment_v4_audit_path", "data/external/deep_scholarly_v4_audit.json"))
    prim_row = r0 + 4
    pp_cfg = (s16.get("optimization_s16_dm", {}) or {}).get("primary_policy", {}) or {}
    kept_lo = float(pp_cfg.get("kept_min_pct", 54.8)) / 100.0
    kept_hi = float(pp_cfg.get("kept_max_pct", 57.2)) / 100.0
    gate_specs = [
        ("L1 Mean 298 (Selected k)", f"=C{prim_row}", float(bg.get("min_l1_mean_298", 0.6295)), ">=", "=B16-C16", '=IF(B16>=C16,"PASS","FAIL")'),
        ("L1 Binary AUC", f"=E{prim_row}", float(bg.get("min_l1_auc", 0.8330)), ">=", "=B17-C17", '=IF(B17>=C17,"PASS","FAIL")'),
        ("Calibrated LogLoss", f"=G{prim_row}", float(bg.get("max_cal_logloss", 1.1245)), "<=", "=C18-B18", '=IF(B18<=C18,"PASS","FAIL")'),
        ("L2 Legacy Author-Group 298", f"=H{prim_row}", float(bg.get("min_l2_mean_298", 0.6285)), ">=", "=B19-C19", '=IF(B19>=C19,"PASS","FAIL")'),
        ("lpnmr_main Binary AUC", f"=F{prim_row}", float(bg.get("min_lpnmr_main_auc", 0.9100)), ">=", "=B20-C20", '=IF(B20>=C20,"PASS","FAIL")'),
        ("Test Kept % Lower Bound", f"=J{prim_row}", kept_lo, ">=", "=B21-C21", '=IF(B21>=C21,"PASS","FAIL")'),
        ("Test Kept % Upper Bound", f"=J{prim_row}", kept_hi, "<=", "=C22-B22", '=IF(B22<=C22,"PASS","FAIL")'),
        ("CAV DNN Max Rank", float(bg.get("primary_cav_dnn_max_rank", 0) or 0), 60.0, "<=", "=C23-B23", '=IF(B23<=C23,"PASS","FAIL")'),
        ("OpenAlex v4 Max Parity Gap (pp)", float(v4_audit.get("max_parity_gap_pp", 0.0)), 3.0, "<=", "=C24-B24", '=IF(B24<=C24,"PASS","FAIL")'),
        ("Zero-Leakage Label Perturb Delta", float(feat_audit.get("zero_leakage_label_perturbation_max_diff_va", 0.0)), 1e-12, "<=", "=C25-B25", '=IF(B25<=C25,"PASS","FAIL")'),
        ("Zero Block A Columns in DM v9", 0.0 if feat_audit.get("zero_block_a_cols", True) else 1.0, 0.0, "EQ", "=C26-B26", '=IF(B26=C26,"PASS","FAIL")'),
        ("Max Venue Drift (pp)", float(pa.get("test_max_venue_drift_pp", 0.0)), 6.0, "<=", "=C27-B27", '=IF(B27<=C27,"PASS","FAIL")'),
    ]
    for idx, (m_lbl, obs, thr, op, mgn, st_f) in enumerate(gate_specs):
        r = 16 + idx
        fmt_val = _FMT_PCT if "Kept" in m_lbl else (_FMT_INT if "Rank" in m_lbl or "Block A" in m_lbl else _FMT_DEC5)
        for c_i, (val, fmt) in enumerate(
            [(m_lbl, None), (obs, fmt_val), (thr, fmt_val), (op, None), (mgn, _FMT_DELTA), (st_f, None)],
            start=1,
        ):
            _style_data_cell(ws.cell(r, c_i, val), idx, fmt, align="left" if c_i in (1, 4) else "right")
    _apply_status_cf(ws, "F16:F27")
    _autofit_columns(ws)


def _build_wp1_openalex_v4_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s16: dict[str, Any]) -> None:
    ws = wb.create_sheet("WP1_OpenAlex_v4_DMv9")
    ws.views.sheetView[0].showGridLines = True
    s16_dir = Path(s16["artifacts_s16_dir"])
    raw = dict(s16.get("raw", {}) or {})
    v4 = _load_json(_resolve_path(cfg, raw, "deep_enrichment_v4_audit_path", "data/external/deep_scholarly_v4_audit.json"))
    fa = _load_json(s16_dir / "dm_v9_feature_audit.json")

    ws.cell(1, 1, "WP1 OpenAlex v4 Symmetric Enrichment Parity Gate & Data Mining v9 Feature Blocks (0 Label Access)").font = _TITLE_FONT
    ws.cell(3, 1, "1. OpenAlex v4 Coverage Parity Gate (Train ge713 vs Test, Tolerance <= 3.0pp)").font = _SECTION_FONT
    _style_header_row(ws, 4, ["OpenAlex v4 Signal", "Train ge713 Cov %", "Test Cov %", "Abs Gap (pp)", "Threshold (pp)", "Margin (pp)", "Status"])
    cov = v4.get("parity", {}) or {}
    for idx, (k, lbl) in enumerate(
        [
            ("has_institution", "Institutions / Labs & Country Codes"),
            ("has_cited_titles", "Cited-Paper Titles (Top 3,500 Ref Works)"),
            ("has_fwci", "Field-Weighted Citation Impact (FWCI)"),
            ("has_keywords", "OpenAlex Extracted Keywords"),
        ]
    ):
        r = 5 + idx
        c = cov.get(k, {}) or {}
        vals = [
            lbl,
            float(c.get("train_ge713_pct", 0.0)) / 100.0,
            float(c.get("test_pct", 0.0)) / 100.0,
            f"=ABS(C{r}-B{r})*100",
            3.0,
            f"=E{r}-D{r}",
            f'=IF(D{r}<=E{r},"PASS","FAIL")',
        ]
        fmts = [None, _FMT_PCT, _FMT_PCT, _FMT_PP, _FMT_PP, _FMT_PP, None]
        for c_i, (val, fmt) in enumerate(zip(vals, fmts), start=1):
            _style_data_cell(ws.cell(r, c_i, val), idx, fmt, align="left" if c_i == 1 else "right")
    _apply_status_cf(ws, "G5:G8")

    ws.cell(11, 1, "2. DM v9 Feature Block Standalone OOF Binary AUC (L1 5-Fold vs L2 True Author-Group)").font = _SECTION_FONT
    _style_header_row(ws, 12, ["DM v9 Feature Block", "L1 OOF AUC", "L2 True Author AUC", "L2-L1 Generalization Gap", "Lift vs DM v8 (0.69690)", "Leakage Delta", "Status"])
    blks_l1 = fa.get("block_standalone_oof_auc_l1", {}) or {}
    blks_l2 = fa.get("block_standalone_oof_auc_l2_true", {}) or {}
    lk = float(fa.get("zero_leakage_label_perturbation_max_diff_va", 0.0))
    blk_specs = [
        ("Block 1: Institutions/Labs + Tripartite Graph LP", float(blks_l1.get("block1_institutions_tripartite", 0.0)), float(blks_l2.get("block1_institutions_tripartite", 0.0))),
        ("Block 2: Cited-Paper Titles + Keywords OOF", float(blks_l1.get("block2_reftitles_keywords", 0.0)), float(blks_l2.get("block2_reftitles_keywords", 0.0))),
        ("Block 3: FWCI + OpenAlex Concepts OOF", float(blks_l1.get("block3_fwci_concepts", 0.0)), float(blks_l2.get("block3_fwci_concepts", 0.0))),
        ("Combined All New DM v9 Blocks (59 cols)", float(blks_l1.get("all_new_dm_v9_blocks", 0.0)), float(blks_l2.get("all_new_dm_v9_blocks", 0.0))),
    ]
    for idx, (lbl, auc1, auc2) in enumerate(blk_specs):
        r = 13 + idx
        vals = [lbl, auc1, auc2, f"=C{r}-B{r}", f"=B{r}-0.69690", lk, f'=IF(F{r}<=1e-12,"PASS","FAIL")']
        fmts = [None, _FMT_DEC5, _FMT_DEC5, _FMT_DELTA, _FMT_DELTA, _FMT_DEC5, None]
        for c_i, (val, fmt) in enumerate(zip(vals, fmts), start=1):
            _style_data_cell(ws.cell(r, c_i, val), idx, fmt, align="left" if c_i == 1 else "right")
    _apply_status_cf(ws, "G13:G16")

    ws.cell(19, 1, "3. Top 12 Individual New DM v9 Features by 5-Fold OOF Binary AUC (L1 & L2 True Author)").font = _SECTION_FONT
    _style_header_row(ws, 20, ["Rank", "Feature Name", "L1 OOF AUC", "L2 True Author AUC", "L2-L1 Retention", "Lift vs Random (0.50)"])
    top_f1 = list(fa.get("top15_univariate_aucs_l1", []) or [])[:12]
    top_f2_map = {str(k): float(v) for k, v in (fa.get("top15_univariate_aucs_l2_true", []) or [])}
    for idx, item in enumerate(top_f1):
        r = 21 + idx
        fname = str(item[0])
        a1 = float(item[1])
        a2 = float(top_f2_map.get(fname, a1))
        vals = [idx + 1, fname, a1, a2, f"=D{r}-C{r}", f"=C{r}-0.5"]
        fmts = [_FMT_INT, None, _FMT_DEC5, _FMT_DEC5, _FMT_DELTA, _FMT_DELTA]
        for c_i, (val, fmt) in enumerate(zip(vals, fmts), start=1):
            _style_data_cell(ws.cell(r, c_i, val), idx, fmt, align="left" if c_i == 2 else "right")
    _autofit_columns(ws)


def _build_wp2_models_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s16: dict[str, Any]) -> None:
    ws = wb.create_sheet("WP2_DMv9_Models")
    ws.views.sheetView[0].showGridLines = True
    s16_dir = Path(s16["artifacts_s16_dir"])
    wp2 = _load_json(s16_dir / "wp2_dm_v9_models_summary.json")

    ws.cell(1, 1, "WP2 7 Session 16 DM v9 Models (5 Pure Non-LLM incl. Direct-HDG298 Tabular ResNet + 2 Residual v9)").font = _TITLE_FONT
    ws.cell(2, 1, f"Domain Weight w_lt713={wp2.get('w_lt713', 0.50)} | 0 LLM Training Hours | Evaluated on L1, L2 Legacy & L2 True Author-Group").font = _NOTE_FONT
    _style_header_row(
        ws,
        4,
        [
            "Model Name",
            "Family",
            "L1 Mean 298",
            "L1 P10",
            "L1 AUC",
            "Cal LogLoss",
            "L2 Legacy 298",
            "L2 True Author 298",
            "L2 True-Leg Gap",
            "lics_main",
            "cav_main",
            "lpnmr_main",
            "Delta L1 vs S15 LGBM v8 (0.60205)",
        ],
    )
    models = list(wp2.get("models", []) or [])
    r_start = 5
    for idx, m in enumerate(models):
        r = r_start + idx
        sv = m.get("subvenue_aucs", {}) or {}
        vals = [
            m["name"],
            m["family"],
            float(m["l1_mean_298"]),
            float(m["l1_p10_298"]),
            float(m["l1_auc"]),
            float(m["l1_cal_ll"]),
            float(m["l2_legacy_mean_298"]),
            float(m["l2_true_mean_298"]),
            f"=H{r}-G{r}",
            float(sv.get("lics_main", 0.0)),
            float(sv.get("cav_main", 0.0)),
            float(sv.get("lpnmr_main", 0.0)),
            f"=C{r}-0.60205",
        ]
        fmts = [None, None, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DELTA, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DELTA]
        for c_i, (val, fmt) in enumerate(zip(vals, fmts), start=1):
            _style_data_cell(ws.cell(r, c_i, val), idx, fmt, align="left" if c_i <= 2 else "right")
    if models:
        r_end = r_start + len(models) - 1
        r_sum = r_end + 1
        s_vals = [
            "BEST / SUMMARY (7 WP2 Models)",
            "summary",
            f"=MAX(C{r_start}:C{r_end})",
            f"=MAX(D{r_start}:D{r_end})",
            f"=MAX(E{r_start}:E{r_end})",
            f"=MIN(F{r_start}:F{r_end})",
            f"=MAX(G{r_start}:G{r_end})",
            f"=MAX(H{r_start}:H{r_end})",
            f"=AVERAGE(I{r_start}:I{r_end})",
            f"=MAX(J{r_start}:J{r_end})",
            f"=MAX(K{r_start}:K{r_end})",
            f"=MAX(L{r_start}:L{r_end})",
            f"=MAX(M{r_start}:M{r_end})",
        ]
        fmts = [None, None, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DELTA, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DELTA]
        for c_i, (val, fmt) in enumerate(zip(s_vals, fmts), start=1):
            _style_data_cell(ws.cell(r_sum, c_i, val), len(models), fmt, align="left" if c_i <= 2 else "right")
    _autofit_columns(ws)


def _build_wp3_ab_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s16: dict[str, Any]) -> None:
    ws = wb.create_sheet("WP3_PostProc_and_3Pool_AB")
    ws.views.sheetView[0].showGridLines = True
    s16_dir = Path(s16["artifacts_s16_dir"])
    ab = _load_json(s16_dir / "ab_pool_audit.json")
    abl = _load_json(s16_dir / "s16_ablation_audit.json")
    cells = list(ab.get("cells", []) or [])

    ws.cell(1, 1, "WP3 Clean 3-Pool A/B Nested CV Matrix & Metric-Direct Post-Processing Ablations").font = _TITLE_FONT
    ws.cell(3, 1, "1. Clean 3-Pool x 5-Strategy Nested 5-Fold Meta-CV (incl. Direct-HDG298 Meta-Simplex)").font = _SECTION_FONT
    _style_header_row(
        ws,
        4,
        [
            "Pool Mode",
            "Strategy",
            "Cal Mode",
            "L1 Mean 298",
            "L1 P10",
            "L1 AUC",
            "Cal LogLoss",
            "L2 Legacy 298",
            "L2 True Author 298",
            "lpnmr_main",
            "Tabular Share %",
            "Dynamic SelScore",
            "Gate Check",
        ],
    )
    r_start = 5
    for idx, c in enumerate(cells):
        r = r_start + idx
        sv = c.get("subvenue_aucs", {}) or {}
        vals = [
            c["pool_mode"],
            c["strategy"],
            c.get("calibration_mode", "vector_temp_bias"),
            float(c["l1_mean_298"]),
            float(c["l1_p10_298"]),
            float(c["l1_auc"]),
            float(c["l1_cal_logloss"]),
            float(c["l2_legacy_mean_298"]),
            float(c["l2_true_author_mean_298"]),
            float(sv.get("lpnmr_main", 0.0)),
            float(c.get("tabular_gbdt_linear_weight_share", 0.0)),
            f"=D{r}+0.5*E{r}+0.6*H{r}-0.4*G{r}",
            f'=IF(AND(D{r}>=0.6280,F{r}>=0.8335,G{r}<=1.1245,H{r}>=0.6285,J{r}>=0.9100),"PASS","BELOW")',
        ]
        fmts = [None, None, None, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC, _FMT_PCT, _FMT_DEC5, None]
        for c_i, (val, fmt) in enumerate(zip(vals, fmts), start=1):
            _style_data_cell(ws.cell(r, c_i, val), idx, fmt, align="left" if c_i <= 3 else "right")
    r_next = r_start + len(cells) + 1
    if cells:
        r_end = r_start + len(cells) - 1
        _apply_status_cf(ws, f"M{r_start}:M{r_end}")
        r_sum = r_end + 1
        s_vals = [
            "BEST ACROSS 3-POOL A/B",
            f'=COUNTIF(M{r_start}:M{r_end},"PASS")',
            "summary",
            f"=MAX(D{r_start}:D{r_end})",
            f"=MAX(E{r_start}:E{r_end})",
            f"=MAX(F{r_start}:F{r_end})",
            f"=MIN(G{r_start}:G{r_end})",
            f"=MAX(H{r_start}:H{r_end})",
            f"=MAX(I{r_start}:I{r_end})",
            f"=MAX(J{r_start}:J{r_end})",
            f"=AVERAGE(K{r_start}:K{r_end})",
            f"=MAX(L{r_start}:L{r_end})",
            f'=IF(COUNTIF(M{r_start}:M{r_end},"PASS")>=1,"PASS","CHECK")',
        ]
        fmts = [None, _FMT_INT, None, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC, _FMT_PCT, _FMT_DEC5, None]
        for c_i, (val, fmt) in enumerate(zip(s_vals, fmts), start=1):
            _style_data_cell(ws.cell(r_sum, c_i, val), len(cells), fmt, align="left" if c_i in (1, 3) else "right")
        r_next = r_sum + 2

    ws.cell(r_next, 1, "2. Kappa Over-Tightening Ablation (k=1.12 S15 vs k=1.00..k*) & Per-Venue Kept %").font = _SECTION_FONT
    _style_header_row(
        ws,
        r_next + 1,
        ["Role", "Pool / Strategy", "Kappa", "L1 Mean 298", "L2 Legacy 298", "L2 True Author 298", "Overall Kept %", "LICS Kept %", "CAV Kept %", "KR Kept %", "LPNMR Kept %", "Delta L2 vs k=1.12"],
    )
    k_rows = list(abl.get("kappa_ablation", []) or [])
    rk0 = r_next + 2
    # Find row index of k=1.12 per role for dynamic delta
    k112_row: dict[str, int] = {}
    for idx, kr in enumerate(k_rows):
        if abs(float(kr["kappa"]) - 1.12) < 1e-6:
            k112_row[str(kr["role"])] = rk0 + idx
    for idx, kr in enumerate(k_rows):
        r = rk0 + idx
        ref_r = k112_row.get(str(kr["role"]), r)
        vals = [
            str(kr["role"]),
            f"{kr['pool_mode']}/{kr['strategy']}",
            float(kr["kappa"]),
            float(kr["l1_mean_298"]),
            float(kr["l2_legacy_mean_298"]),
            float(kr["l2_true_author_mean_298"]),
            float(kr["overall_kept_pct"]) / 100.0,
            float(kr["lics_kept_pct"]) / 100.0,
            float(kr["cav_kept_pct"]) / 100.0,
            float(kr["kr_kept_pct"]) / 100.0,
            float(kr["lpnmr_kept_pct"]) / 100.0,
            f"=E{r}-$E${ref_r}",
        ]
        fmts = [None, None, _FMT_DEC2, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_DELTA]
        for c_i, (val, fmt) in enumerate(zip(vals, fmts), start=1):
            _style_data_cell(ws.cell(r, c_i, val), idx, fmt, align="left" if c_i <= 2 else "right")
    _autofit_columns(ws)


def _build_forensics_repro_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s16: dict[str, Any]) -> None:
    ws = wb.create_sheet("Forensics_CAV_DNN_Repro")
    ws.views.sheetView[0].showGridLines = True
    s16_dir = Path(s16["artifacts_s16_dir"])
    es = _load_json(s16_dir / "ensemble_summary.json")
    cav = es.get("cav_dnn_rank_comparison", {}) or {}
    tbl = list(cav.get("table", []) or [])

    ws.cell(1, 1, "CAV DNN Rank Trajectory, Per-Venue Test Kept %, S13H/S15 Diff & SHA-256 Checksums").font = _TITLE_FONT
    ws.cell(3, 1, "1. CAV DNN Verification Monitor Papers (Rank Trajectory Across Sessions, Constraint: Max Rank <= 60)").font = _SECTION_FONT
    _style_header_row(ws, 4, ["Paper ID", "S13 Hedge Rank", "S15 Prim Rank", "S15 Hedge Rank", "S16 Primary Rank", "S16 Hedge Rank", "Delta S16P vs S13H", "Rank <= 60"])
    r0 = 5
    for idx, row in enumerate(tbl):
        r = r0 + idx
        vals = [
            int(row["id"]),
            int(row.get("S13_Hedge_archived_rank", 0) or 0),
            int(row.get("S15_Primary_archived_rank", 0) or 0),
            int(row.get("S15_Hedge_archived_rank", 0) or 0),
            int(row.get("S16_DM_Primary_rank", 0) or 0),
            int(row.get("S16_DM_Hedge_rank", 0) or 0),
            f"=E{r}-B{r}",
            f'=IF(E{r}<=60,"PASS","FAIL")',
        ]
        fmts = [_FMT_INT, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_DELTA, None]
        for c_i, (val, fmt) in enumerate(zip(vals, fmts), start=1):
            _style_data_cell(ws.cell(r, c_i, val), idx, fmt, align="right")
    r_max = r0 + len(tbl)
    if tbl:
        _apply_status_cf(ws, f"H{r0}:H{r_max-1}")
        max_vals = [
            "MAX RANK",
            f"=MAX(B{r0}:B{r_max-1})",
            f"=MAX(C{r0}:C{r_max-1})",
            f"=MAX(D{r0}:D{r_max-1})",
            f"=MAX(E{r0}:E{r_max-1})",
            f"=MAX(F{r0}:F{r_max-1})",
            f"=E{r_max}-B{r_max}",
            f'=IF(E{r_max}<=60,"PASS","FAIL")',
        ]
        fmts = [None, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_DELTA, None]
        for c_i, (val, fmt) in enumerate(zip(max_vals, fmts), start=1):
            _style_data_cell(ws.cell(r_max, c_i, val), len(tbl), fmt, align="left" if c_i == 1 else "right")
        _apply_status_cf(ws, f"H{r_max}:H{r_max}")

    r_s2 = r_max + 2
    ws.cell(r_s2, 1, "2. Per-Venue Test Kept % Comparison (S13 Hedge -> S15 -> S16 Primary & Pure Non-LLM Hedge)").font = _SECTION_FONT
    _style_header_row(ws, r_s2 + 1, ["Submission", "Overall Kept Count", "Overall Kept %", "LICS Kept %", "CAV Kept %", "KR Kept %", "LPNMR Kept %", "Delta LICS vs S15P"])
    vk = es.get("venue_kept_comparison", {}) or {}
    vk_rows = [
        ("S13 Hedge (0.66876 Record)", vk.get("s13_hedge_066876", {})),
        ("S15 Primary (0.66302, k=1.12)", vk.get("s15_primary_066302", {})),
        ("S15 Hedge (0.66291, 0-LLM)", vk.get("s15_hedge_066291", {})),
        ("S16 Primary (LIVE)", vk.get("s16_primary", {})),
        ("S16 Hedge (Pure 0-LLM LIVE)", vk.get("s16_hedge", {})),
    ]
    rv0 = r_s2 + 2
    s15p_row = rv0 + 1
    for idx, (lbl, d) in enumerate(vk_rows):
        r = rv0 + idx
        vals = [
            lbl,
            int(d.get("overall_kept_count", 0)),
            f"=B{r}/596",
            float(d.get("lics_kept_pct", 0.0)) / 100.0,
            float(d.get("cav_kept_pct", 0.0)) / 100.0,
            float(d.get("kr_kept_pct", 0.0)) / 100.0,
            float(d.get("lpnmr_kept_pct", 0.0)) / 100.0,
            f"=(D{r}-$D${s15p_row})*100",
        ]
        fmts = [None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PP]
        for c_i, (val, fmt) in enumerate(zip(vals, fmts), start=1):
            _style_data_cell(ws.cell(r, c_i, val), idx, fmt, align="left" if c_i == 1 else "right")

    r_s3 = rv0 + len(vk_rows) + 2
    ws.cell(r_s3, 1, "3. Submission Diff vs S13 Hedge (0.66876) & SHA-256 Checksums").font = _SECTION_FONT
    _style_header_row(ws, r_s3 + 1, ["Submission File", "Kept Count", "Kept %", "Added vs S13H", "Dropped vs S13H", "Total Diff vs S13H", "SHA-256 Prefix (24 chars)"])
    diff_s13 = es.get("diff_vs_s13_hedge_066876", {}) or {}
    sub_specs = [
        ("submissions/submission.csv (S16 Primary)", Path(s16["primary_sub_path"]), diff_s13.get("primary", {}) or {}),
        ("submissions/submission_hedge.csv (S16 Pure 0-LLM Hedge)", Path(s16["hedge_sub_path"]), diff_s13.get("hedge", {}) or {}),
    ]
    for idx, (lbl, spath, dobj) in enumerate(sub_specs):
        r = r_s3 + 2 + idx
        sha = hashlib.sha256(spath.read_bytes()).hexdigest()[:24] if spath.exists() else "pending"
        kc = int(dobj.get("kept_count", 0))
        vals = [
            lbl,
            kc,
            f"=B{r}/596",
            int(dobj.get("added_count", 0)),
            int(dobj.get("dropped_count", 0)),
            f"=D{r}+E{r}",
            sha,
        ]
        fmts = [None, _FMT_INT, _FMT_PCT, _FMT_INT, _FMT_INT, _FMT_INT, None]
        for c_i, (val, fmt) in enumerate(zip(vals, fmts), start=1):
            _style_data_cell(ws.cell(r, c_i, val), idx, fmt, align="left" if c_i in (1, 7) else "right")
    _autofit_columns(ws)


def generate_session16_dm_audit_workbook(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session16_dm.yaml",
    *,
    recalculate: bool = True,
) -> tuple[Path, dict[str, Any]]:
    active_cfg = cfg if cfg is not None else load_config(config_path)
    s16 = load_session16_dm_settings(active_cfg, config_path=config_path)
    raw = dict(s16.get("raw", {}) or {})
    out_path = _resolve_path(active_cfg, raw, "audit_xlsx_s16", "reports/tables/session16_dm_v9_audit.xlsx")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    _build_executive_summary_tab(wb, active_cfg, s16)
    _build_wp1_openalex_v4_tab(wb, active_cfg, s16)
    _build_wp2_models_tab(wb, active_cfg, s16)
    _build_wp3_ab_tab(wb, active_cfg, s16)
    _build_forensics_repro_tab(wb, active_cfg, s16)
    wb.save(out_path)

    info: dict[str, Any] = {"path": str(out_path)}
    if recalculate:
        info = recalculate_and_verify_xlsx(out_path)
    return out_path, info


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Session 16 DM v9 5-tab Audit Workbook.")
    parser.add_argument("--config", type=str, default="configs/session16_dm.yaml")
    parser.add_argument("--no-recalc", action="store_true")
    args = parser.parse_args()
    out_path, info = generate_session16_dm_audit_workbook(config_path=args.config, recalculate=not args.no_recalc)
    print(f"Saved {out_path} -> {json.dumps(info)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
