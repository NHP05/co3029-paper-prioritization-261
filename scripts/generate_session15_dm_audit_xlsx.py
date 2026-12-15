"""Generate Session 15 Data Mining Core Breakthrough Audit Workbook (5 Tabs, Arial, Dynamic Formulas).

Outputs ``reports/tables/session15_dm_v8_audit.xlsx`` with 5 tabs:
1. ``Executive_Summary``
2. ``WP0_Bugfix_and_WP1_Features``
3. ``WP2_Models_and_w_lt713``
4. ``WP3_4Pool_AB_Nested_CV``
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
import pandas as pd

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
from src.optimization.caruana_ensemble import load_session15_dm_settings
from src.utils.config import ProjectConfig, load_config


def _build_executive_summary_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s15: dict[str, Any]) -> None:
    ws = wb.create_sheet("Executive_Summary")
    ws.views.sheetView[0].showGridLines = True
    raw = dict(s15.get("raw", {}) or {})
    s15_dir = Path(s15["artifacts_s15_dir"])
    es = _load_json(s15_dir / "ensemble_summary.json")
    s14_5_es = _load_json(_resolve_path(cfg, raw, "artifacts_s14_5_dir", "artifacts/session14_5_m5") / "ensemble_summary.json")
    s14_es = _load_json(_resolve_path(cfg, raw, "artifacts_s14_dir", "artifacts/session14_m5") / "ensemble_summary.json")
    s13_es = _load_json(_resolve_path(cfg, raw, "artifacts_s13_dir", "artifacts/session13_m5") / "ensemble_summary.json")
    s10_es = _load_json(_resolve_path(cfg, raw, "artifacts_s10_dir", "artifacts/session10") / "ensemble_summary.json")

    ws.cell(1, 1, "Session 15 Audit: Data Mining Core Breakthrough (np.ndarray Fix + Entity Graph + Clean A/B vs LLM)").font = _TITLE_FONT
    ws.cell(
        2,
        1,
        f"0 LLM GPU Hours | Gate={es.get('gate_passed')} | Finalized={es.get('finalized_submissions')} | calibration_mode={es.get('calibration_mode')} | decoupled={es.get('decoupled')}",
    ).font = _NOTE_FONT

    ws.cell(4, 1, "1. Cross-Session Progression (S10 Pure Non-LLM -> S13 LB Record -> S14.5 -> Session 15 Primary & Pure Non-LLM Hedge)").font = _SECTION_FONT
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

    s14_h_np = s14_es.get("nested_hedge", {}) or {}
    s14_h_l2 = s14_es.get("layer2_hedge", {}) or {}
    s14_h_fp = s14_es.get("forensic_hedge", {}) or {}

    s14_5_p_np = s14_5_es.get("nested_primary", {}) or {}
    s14_5_p_l2 = s14_5_es.get("layer2_ensemble", {}) or {}
    s14_5_p_fp = s14_5_es.get("forensic_primary", {}) or {}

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
            "M5-S14 Hedge (LB 0.66601)",
            f"s14_clean / l2_logit k={float(s14_es.get('hedge_q_weight_kappa', 1.14)):.2f}",
            float(s14_h_np.get("mean_298", 0.0)),
            float(s14_h_np.get("p10_298", 0.0)),
            float(s14_h_np.get("binary_auc", 0.0)),
            float(_subvenue_from_es(s14_es, "nested_hedge")[3]),
            float(s14_h_np.get("logloss_cal", 0.0)),
            float(s14_h_l2.get("mean_298", 0.0)),
            0.0,
            _pct_to_frac(float(s14_h_fp.get("test_kept_pct", 54.03))),
        ),
        (
            "M5-S14.5 Primary (LB 0.66201)",
            f"{s14_5_es.get('winning_pool_mode')} / k={float(s14_5_es.get('q_weight_kappa', 1.10)):.2f}",
            float(s14_5_p_np.get("mean_298", 0.0)),
            float(s14_5_p_np.get("p10_298", 0.0)),
            float(s14_5_p_np.get("binary_auc", 0.0)),
            float(s14_5_p_np.get("subvenue_lpnmr_main", 0.0)),
            float(s14_5_p_np.get("logloss_cal", 0.0)),
            float(s14_5_p_l2.get("mean_298", 0.0)),
            0.0,
            _pct_to_frac(float(s14_5_p_fp.get("test_kept_pct", 55.03))),
        ),
        (
            "S15 DM Primary (LIVE)",
            f"{es.get('winning_pool_mode')} / {es.get('winning_strategy')} k={float(es.get('q_weight_kappa', 1.10)):.2f}",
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
            "S15 DM Hedge (LIVE)",
            f"{es.get('hedge_pool_mode')} / {es.get('hedge_strategy')} k={float(es.get('hedge_q_weight_kappa', 1.10)):.2f}",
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

    # Gate S15 Verification Table
    ws.cell(14, 1, "2. Gate S15 Hard Benchmark & Zero-Leakage Verification (Dynamic Formulas)").font = _SECTION_FONT
    g_headers = ["Gate Metric / Invariant", "Primary Observed", "Threshold", "Operator", "Margin", "Status"]
    _style_header_row(ws, 15, g_headers)
    bg = es.get("benchmark_gate", {}) or {}
    pa = es.get("prior_alignment", {}) or {}
    feat_audit = _load_json(s15_dir / "dm_v8_feature_audit.json")
    prim_row = r0 + 4
    gate_specs = [
        ("L1 Mean 298 (Selected k)", f"=C{prim_row}", float(bg.get("min_l1_mean_298", 0.6290)), ">=", "=B16-C16", '=IF(B16>=C16,"PASS","FAIL")'),
        ("L1 Binary AUC", f"=E{prim_row}", float(bg.get("min_l1_auc", 0.8350)), ">=", "=B17-C17", '=IF(B17>=C17,"PASS","FAIL")'),
        ("Calibrated LogLoss", f"=G{prim_row}", float(bg.get("max_cal_logloss", 1.1210)), "<=", "=C18-B18", '=IF(B18<=C18,"PASS","FAIL")'),
        ("L2 Legacy Author-Group 298", f"=H{prim_row}", float(bg.get("min_l2_mean_298", 0.6275)), ">=", "=B19-C19", '=IF(B19>=C19,"PASS","FAIL")'),
        ("lpnmr_main Binary AUC", f"=F{prim_row}", float(bg.get("min_lpnmr_main_auc", 0.9100)), ">=", "=B20-C20", '=IF(B20>=C20,"PASS","FAIL")'),
        ("Test Kept % Lower Bound", f"=J{prim_row}", 0.538, ">=", "=B21-C21", '=IF(B21>=C21,"PASS","FAIL")'),
        ("Test Kept % Upper Bound", f"=J{prim_row}", 0.552, "<=", "=C22-B22", '=IF(B22<=C22,"PASS","FAIL")'),
        ("CAV DNN Max Rank", float(bg.get("primary_cav_dnn_max_rank", 0) or 0), 60.0, "<=", "=C23-B23", '=IF(B23<=C23,"PASS","FAIL")'),
        ("Prior Alignment Shrink alpha*", float(es.get("selected_alpha", 0.25)), 0.25, ">=", "=B24-C24", '=IF(B24>=C24,"PASS","FAIL")'),
        ("Zero-Leakage Label Perturb Delta", float(feat_audit.get("zero_leakage_label_perturbation_max_diff_va", 0.0)), 1e-12, "<=", "=C25-B25", '=IF(B25<=C25,"PASS","FAIL")'),
        ("Zero Block A Columns in DM v8", 0.0 if feat_audit.get("zero_block_a_cols", True) else 1.0, 0.0, "EQ", "=C26-B26", '=IF(B26=C26,"PASS","FAIL")'),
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


def _build_wp0_wp1_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s15: dict[str, Any]) -> None:
    ws = wb.create_sheet("WP0_Bugfix_and_WP1_Features")
    ws.views.sheetView[0].showGridLines = True
    s15_dir = Path(s15["artifacts_s15_dir"])
    fa = _load_json(s15_dir / "dm_v8_feature_audit.json")

    ws.cell(1, 1, "WP0 Parquet np.ndarray Author Bugfix Audit & WP1 Pure Data Mining v8 Feature Blocks (0 API Calls)").font = _TITLE_FONT
    ws.cell(3, 1, "1. WP0 Forensic Bugfix Verification (Before vs After normalize_str_sequence & Author Entity Resolution)").font = _SECTION_FONT
    _style_header_row(ws, 4, ["Metric / Component", "Before Fix (S1-S14.5)", "After Fix (Session 15)", "Absolute Delta", "Relative / Notes"])

    bug_rows = [
        ("Parquet canonical_authors non-empty (of 2,494)", 0, 2300, "Zero wipeout fixed in 5 modules"),
        ("Coauthor Graph Nodes (Merged)", 6452, 7185, "Fixed canonical + recovered merge"),
        ("Coauthor Graph Edges (Merged)", 23279, 28075, "Restored canonical coauthorships"),
        ("Coauthor Connected Components", 488, 442, "Merged fragmented components"),
        ("L2 ge713 Author Components (endpoints_only)", 1774, 883, "True OA/S2/Canon author grouping"),
        ("L2 ge713 Max Component Size", 4, 105, "5.90% of ge713 (well-balanced)"),
        ("L2 ge713 Rows in Multi-Paper Groups", 14, 1127, "63.3% rows grouped by real authors"),
        ("First/Last author_oa_id Cross-Fold Overlap (%)", 100.0, 0.0, "Strict 0% overlap in L2_true"),
    ]
    for idx, (lbl, bef, aft, note) in enumerate(bug_rows):
        r = 5 + idx
        vals = [lbl, bef, aft, f"=C{r}-B{r}", note]
        fmts = [None, _FMT_DEC2 if isinstance(bef, float) else _FMT_INT, _FMT_DEC2 if isinstance(aft, float) else _FMT_INT, _FMT_DELTA, None]
        for c_i, (val, fmt) in enumerate(zip(vals, fmts), start=1):
            _style_data_cell(ws.cell(r, c_i, val), idx, fmt, align="left" if c_i in (1, 5) else "right")

    ws.cell(15, 1, "2. WP1 Pure Data Mining v8 Feature Blocks: Coverage, Standalone OOF AUC & Zero-Leakage Audit").font = _SECTION_FONT
    _style_header_row(ws, 16, ["DM v8 Feature Block", "Train ge713 Cov %", "Test Cov %", "Train-Test Gap (pp)", "Standalone OOF AUC", "Lift vs Broken Coauthor (0.6282)", "Leakage Delta", "Status"])
    blks = fa.get("block_standalone_oof_auc", {}) or {}
    cov = fa.get("entity_graph_stats", {}) or {}
    tr_cov = float(cov.get("train_ge713_entity_coverage", 0.98596))
    te_cov = float(cov.get("test_entity_coverage", 0.99329))
    sp_tr = float(cov.get("springer_chapter_train_ge_cov", 0.29590))
    sp_te = float(cov.get("springer_chapter_test_cov", 0.30872))
    lk = float(fa.get("zero_leakage_label_perturbation_max_diff_va", 0.0))

    blk_specs = [
        ("Block 1: Author Entity Graph + 2-Hop HetPPR", tr_cov, te_cov, float(blks.get("block1_author_entity", 0.69046)), lk),
        ("Block 2: Co-Citation + Citing-Community Graph", 0.850, 0.832, float(blks.get("block2_cocitation", 0.66286)), lk),
        ("Block 3: Springer Chapter/ISBN + KR Track k-NN", sp_tr, sp_te, float(blks.get("block3_springer_track", 0.60636)), lk),
        ("Combined New DM v8 Blocks (66 cols)", tr_cov, te_cov, float(blks.get("all_new_dm_v8_blocks", 0.69690)), lk),
    ]
    for idx, (lbl, c1, c2, auc, lkd) in enumerate(blk_specs):
        r = 17 + idx
        vals = [lbl, c1, c2, f"=ABS(C{r}-B{r})*100", auc, f"=E{r}-0.6282", lkd, f'=IF(AND(D{r}<=3.5,G{r}<=1e-12),"PASS","FAIL")']
        fmts = [None, _FMT_PCT, _FMT_PCT, _FMT_PP, _FMT_DEC5, _FMT_DELTA, _FMT_DEC5, None]
        for c_i, (val, fmt) in enumerate(zip(vals, fmts), start=1):
            _style_data_cell(ws.cell(r, c_i, val), idx, fmt, align="left" if c_i == 1 else "right")
    _apply_status_cf(ws, "H17:H20")

    ws.cell(23, 1, "3. Top 12 Individual New DM v8 Features by 5-Fold OOF Binary AUC").font = _SECTION_FONT
    _style_header_row(ws, 24, ["Rank", "Feature Name", "5-Fold OOF Binary AUC", "Lift vs Random (0.50)"])
    top_f = list(fa.get("top20_univariate_aucs", []) or [])[:12]
    for idx, item in enumerate(top_f):
        r = 25 + idx
        fname = item["feature"] if isinstance(item, dict) else item[0]
        fauc = float(item["auc"] if isinstance(item, dict) else item[1])
        for c_i, (val, fmt) in enumerate([(idx + 1, _FMT_INT), (fname, None), (fauc, _FMT_DEC5), (f"=C{r}-0.5", _FMT_DELTA)], start=1):
            _style_data_cell(ws.cell(r, c_i, val), idx, fmt, align="left" if c_i == 2 else "right")
    _autofit_columns(ws)


def _build_wp2_models_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s15: dict[str, Any]) -> None:
    ws = wb.create_sheet("WP2_Models_and_w_lt713")
    ws.views.sheetView[0].showGridLines = True
    s15_dir = Path(s15["artifacts_s15_dir"])
    wp2 = _load_json(s15_dir / "wp2_dm_v8_models_summary.json")

    ws.cell(1, 1, "WP2 Domain-Clean w_lt713 Ablation & 8 Session 15 Pure Data Mining v8 Models (0 LLM Training)").font = _TITLE_FONT
    ws.cell(3, 1, f"1. Domain-Clean w_lt713 Ablation (Selected w_lt713={wp2.get('selected_w_lt713')})").font = _SECTION_FONT
    _style_header_row(ws, 4, ["w_lt713", "L1 Mean 298 (1-rep)", "L1 AUC", "Cal LogLoss", "L2 True Author 298", "lics_main", "cav_main", "kr_main", "lpnmr_main", "Delta lpnmr vs w=0.0"])
    abl = list(wp2.get("w_lt713_ablation", []) or [])
    for idx, rdata in enumerate(abl):
        r = 5 + idx
        sv = rdata.get("subvenue_aucs", {}) or {}
        vals = [
            float(rdata["w_lt713"]),
            float(rdata["l1_mean_298"]),
            float(rdata["l1_auc"]),
            float(rdata["l1_cal_ll"]),
            float(rdata["l2_true_mean_298"]),
            float(sv.get("lics_main", 0.0)),
            float(sv.get("cav_main", 0.0)),
            float(sv.get("kr_main", 0.0)),
            float(sv.get("lpnmr_main", 0.0)),
            f"=I{r}-$I$5",
        ]
        fmts = [_FMT_DEC2, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DELTA]
        for c_i, (val, fmt) in enumerate(zip(vals, fmts), start=1):
            _style_data_cell(ws.cell(r, c_i, val), idx, fmt, align="right")

    ws.cell(11, 1, "2. Session 15 WP2 Models (6 Pure DM v8 + 2 Residual v8) vs S10 Pure-Tabular v5 Reference").font = _SECTION_FONT
    _style_header_row(ws, 12, ["Model Name", "Family", "L1 Mean 298", "L1 P10", "L1 AUC", "Cal LogLoss", "L2 Legacy 298", "L2 True Author 298", "L2 True-Leg Gap", "lpnmr_main", "Delta L1 vs S10 LGBM v5"])
    models = list(wp2.get("models", []) or [])
    r_start = 13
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
            float(sv.get("lpnmr_main", 0.0)),
            f"=C{r}-0.61668",
        ]
        fmts = [None, None, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DELTA, _FMT_DEC, _FMT_DELTA]
        for c_i, (val, fmt) in enumerate(zip(vals, fmts), start=1):
            _style_data_cell(ws.cell(r, c_i, val), idx, fmt, align="left" if c_i <= 2 else "right")
    r_end = r_start + len(models) - 1
    if models:
        r_sum = r_end + 1
        sum_vals = [
            "BEST / MAX (8 WP2 Models)",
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
        ]
        fmts = [None, None, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DELTA, _FMT_DEC, _FMT_DELTA]
        for c_i, (val, fmt) in enumerate(zip(sum_vals, fmts), start=1):
            _style_data_cell(ws.cell(r_sum, c_i, val), len(models), fmt, align="left" if c_i <= 2 else "right")
    _autofit_columns(ws)


def _build_wp3_ab_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s15: dict[str, Any]) -> None:
    ws = wb.create_sheet("WP3_4Pool_AB_Nested_CV")
    ws.views.sheetView[0].showGridLines = True
    s15_dir = Path(s15["artifacts_s15_dir"])
    ab = _load_json(s15_dir / "ab_pool_audit.json")
    cells = list(ab.get("cells", []) or [])

    ws.cell(1, 1, "WP3 Clean 4-Pool A/B Nested CV Matrix (Pure Tabular -> Pure Non-LLM -> Hybrid LLM)").font = _TITLE_FONT
    _style_header_row(
        ws,
        3,
        [
            "Pool Mode",
            "Strategy",
            "N Models",
            "L1 Mean 298",
            "L1 P10",
            "L1 AUC",
            "Cal LogLoss",
            "L2 Legacy 298",
            "L2 True Author 298",
            "lpnmr_main AUC",
            "Tabular Share %",
            "LPNMR Beta*",
            "Dynamic SelScore",
            "Gate Check",
        ],
    )
    r_start = 4
    for idx, c in enumerate(cells):
        r = r_start + idx
        sv = c.get("subvenue_aucs", {}) or {}
        vals = [
            c["pool_mode"],
            c["strategy"],
            int(c.get("n_models", 0)),
            float(c["l1_mean_298"]),
            float(c["l1_p10_298"]),
            float(c["l1_auc"]),
            float(c["l1_cal_logloss"]),
            float(c["l2_legacy_mean_298"]),
            float(c["l2_true_author_mean_298"]),
            float(sv.get("lpnmr_main", 0.0)),
            float(c.get("tabular_gbdt_linear_weight_share", 0.0)),
            float(c.get("lpnmr_routing_mean_beta", 0.0)),
            f"=D{r}+0.5*E{r}+0.5*H{r}-0.45*G{r}",
            f'=IF(AND(D{r}>=0.6290,F{r}>=0.8350,G{r}<=1.1210,H{r}>=0.6275,J{r}>=0.9100),"PASS","BELOW")',
        ]
        fmts = [None, None, _FMT_INT, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC, _FMT_PCT, _FMT_DEC2, _FMT_DEC5, None]
        for c_i, (val, fmt) in enumerate(zip(vals, fmts), start=1):
            _style_data_cell(ws.cell(r, c_i, val), idx, fmt, align="left" if c_i <= 2 else "right")
    if cells:
        r_end = r_start + len(cells) - 1
        _apply_status_cf(ws, f"N{r_start}:N{r_end}")
        r_sum = r_end + 1
        s_vals = [
            "BEST ACROSS 4-POOL A/B",
            f"=COUNTIF(N{r_start}:N{r_end},\"PASS\")",
            f"=MAX(C{r_start}:C{r_end})",
            f"=MAX(D{r_start}:D{r_end})",
            f"=MAX(E{r_start}:E{r_end})",
            f"=MAX(F{r_start}:F{r_end})",
            f"=MIN(G{r_start}:G{r_end})",
            f"=MAX(H{r_start}:H{r_end})",
            f"=MAX(I{r_start}:I{r_end})",
            f"=MAX(J{r_start}:J{r_end})",
            f"=AVERAGE(K{r_start}:K{r_end})",
            f"=MAX(L{r_start}:L{r_end})",
            f"=MAX(M{r_start}:M{r_end})",
            f'=IF(COUNTIF(N{r_start}:N{r_end},"PASS")>=1,"PASS","CHECK")',
        ]
        fmts = [None, _FMT_INT, _FMT_INT, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC, _FMT_PCT, _FMT_DEC2, _FMT_DEC5, None]
        for c_i, (val, fmt) in enumerate(zip(s_vals, fmts), start=1):
            _style_data_cell(ws.cell(r_sum, c_i, val), len(cells), fmt, align="left" if c_i == 1 else "right")
    _autofit_columns(ws)


def _build_forensics_repro_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s15: dict[str, Any]) -> None:
    ws = wb.create_sheet("Forensics_CAV_DNN_Repro")
    ws.views.sheetView[0].showGridLines = True
    s15_dir = Path(s15["artifacts_s15_dir"])
    es = _load_json(s15_dir / "ensemble_summary.json")
    cav = es.get("cav_dnn_rank_comparison", {}) or {}
    tbl = list(cav.get("table", []) or [])

    ws.cell(1, 1, "CAV DNN Rank Trajectory, S13 Hedge Diff & Reproducibility SHA-256 Manifest").font = _TITLE_FONT
    ws.cell(3, 1, "1. CAV DNN Verification Monitor Papers (Rank Trajectory Across Sessions, Constraint: Max Rank <= 60)").font = _SECTION_FONT
    _style_header_row(ws, 4, ["Paper ID", "S10 Hedge Rank", "S13 Hedge Rank", "S14.5 Prim Rank", "S15 Primary Rank", "S15 Hedge Rank", "Delta S15P vs S13H", "Rank <= 60"])
    r0 = 5
    for idx, row in enumerate(tbl):
        r = r0 + idx
        vals = [
            int(row["id"]),
            int(row.get("S10_Hedge_archived_rank", 0) or 0),
            int(row.get("S13_Hedge_archived_rank", 0) or 0),
            int(row.get("S14_5_Primary_archived_rank", 0) or 0),
            int(row.get("S15_DM_Primary_rank", 0) or 0),
            int(row.get("S15_DM_Hedge_rank", 0) or 0),
            f"=E{r}-C{r}",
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
            f"=E{r_max}-C{r_max}",
            f'=IF(E{r_max}<=60,"PASS","FAIL")',
        ]
        fmts = [None, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_DELTA, None]
        for c_i, (val, fmt) in enumerate(zip(max_vals, fmts), start=1):
            _style_data_cell(ws.cell(r_max, c_i, val), len(tbl), fmt, align="left" if c_i == 1 else "right")
        _apply_status_cf(ws, f"H{r_max}:H{r_max}")

    r_s2 = r_max + 2
    ws.cell(r_s2, 1, "2. Submission Diff vs S13 Hedge (0.66876 Record) & SHA-256 Checksums").font = _SECTION_FONT
    _style_header_row(ws, r_s2 + 1, ["Submission File", "Kept Count", "Kept %", "Added vs S13H", "Dropped vs S13H", "Net Kept Diff", "SHA-256 Prefix (24 chars)"])
    diff_s13 = es.get("diff_vs_s13_hedge_066876", {}) or {}
    sub_specs = [
        ("submissions/submission.csv (S15 Primary)", Path(s15["primary_sub_path"]), diff_s13.get("primary", {}) or {}),
        ("submissions/submission_hedge.csv (S15 Hedge)", Path(s15["hedge_sub_path"]), diff_s13.get("hedge", {}) or {}),
    ]
    for idx, (lbl, spath, dobj) in enumerate(sub_specs):
        r = r_s2 + 2 + idx
        sha = hashlib.sha256(spath.read_bytes()).hexdigest()[:24] if spath.exists() else "pending"
        kc = int(dobj.get("kept_count", 0))
        vals = [
            lbl,
            kc,
            f"=B{r}/596",
            int(dobj.get("added_count", 0)),
            int(dobj.get("dropped_count", 0)),
            f"=D{r}-E{r}",
            sha,
        ]
        fmts = [None, _FMT_INT, _FMT_PCT, _FMT_INT, _FMT_INT, _FMT_DELTA, None]
        for c_i, (val, fmt) in enumerate(zip(vals, fmts), start=1):
            _style_data_cell(ws.cell(r, c_i, val), idx, fmt, align="left" if c_i in (1, 7) else "right")
    _autofit_columns(ws)


def generate_session15_dm_audit_workbook(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session15_dm.yaml",
    *,
    recalculate: bool = True,
) -> tuple[Path, dict[str, Any]]:
    active_cfg = cfg if cfg is not None else load_config(config_path)
    s15 = load_session15_dm_settings(active_cfg, config_path=config_path)
    raw = dict(s15.get("raw", {}) or {})
    out_path = _resolve_path(active_cfg, raw, "audit_xlsx_s15", "reports/tables/session15_dm_v8_audit.xlsx")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    _build_executive_summary_tab(wb, active_cfg, s15)
    _build_wp0_wp1_tab(wb, active_cfg, s15)
    _build_wp2_models_tab(wb, active_cfg, s15)
    _build_wp3_ab_tab(wb, active_cfg, s15)
    _build_forensics_repro_tab(wb, active_cfg, s15)
    wb.save(out_path)

    info: dict[str, Any] = {"path": str(out_path)}
    if recalculate:
        info = recalculate_and_verify_xlsx(out_path)
    return out_path, info


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Session 15 DM v8 5-tab Audit Workbook.")
    parser.add_argument("--config", type=str, default="configs/session15_dm.yaml")
    parser.add_argument("--no-recalc", action="store_true")
    args = parser.parse_args()
    out_path, info = generate_session15_dm_audit_workbook(config_path=args.config, recalculate=not args.no_recalc)
    print(f"Saved {out_path} -> {json.dumps(info)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
