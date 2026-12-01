"""Generate Method-5 / Session 13 CausalLM Vocab-Logit Audit Workbook (5 Tabs, Arial, Dynamic Formulas).

Outputs ``reports/tables/session13_m5_vocab_logit_llm_audit.xlsx`` with 5 tabs:
1. ``Executive_Summary``
2. ``ZeroShot_and_VocabLogit_LLMs``
3. ``WP3_4Pool_Nested_CV``
4. ``Prior_Alignment_and_CAV_DNN``
5. ``Forensics_and_Repro``

Uses strictly Arial font and Excel-2007-compatible dynamic formulas only, recalculates
cached values via LibreOffice Calc, and verifies >100 formulas, 0 errors, and 0 None cached values.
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
from openpyxl.utils import get_column_letter

from scripts.generate_session12_m5_audit_xlsx import (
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
from src.optimization.caruana_ensemble import load_session13_m5_settings
from src.utils.config import ProjectConfig, load_config


def _build_executive_summary_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s13: dict[str, Any]) -> None:
    ws = wb.create_sheet("Executive_Summary")
    ws.views.sheetView[0].showGridLines = True
    raw = dict(s13.get("raw", {}) or {})
    s13_dir = Path(s13["artifacts_s13_dir"])
    s13_es = _load_json(s13_dir / "ensemble_summary.json")

    s1_sum = _load_json(_resolve_path(cfg, raw, "artifacts_dir", "artifacts/session1") / "session1_summary.json")
    s10_es = _load_json(_resolve_path(cfg, raw, "artifacts_s10_dir", "artifacts/session10") / "ensemble_summary.json")
    s11_es = _load_json(_resolve_path(cfg, raw, "artifacts_s11_dir", "artifacts/session11") / "ensemble_summary.json")
    s12_es = _load_json(_resolve_path(cfg, raw, "artifacts_s12_dir", "artifacts/session12_m5") / "ensemble_summary.json")
    s12_5_es = _load_json(_resolve_path(cfg, raw, "artifacts_s12_5_dir", "artifacts/session12_5_m5") / "ensemble_summary.json")

    ws["A1"] = "CO3029 Paper Reading Priority -- Method-5 / Session 13 CausalLM Vocab-Logit Executive Audit"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = (
        f"calibration_mode={s13_es.get('calibration_mode')} | inner_oof_temp={s13_es.get('inner_oof_temp_used')} | "
        f"decoupled={s13_es.get('decoupled')} | use_theorem2_selection={s13_es.get('use_theorem2_selection')} | "
        f"delta_oof={s13_es.get('delta_oof')} | alpha*={s13_es.get('selected_alpha')}"
    )
    ws["A2"].font = _NOTE_FONT

    ws["A4"] = "1A. Cross-Session Milestone Progression (S1 Baseline -> S10 Hedge -> M5-S12.5 -> M5-S13 Primary & Hedge)"
    ws["A4"].font = _SECTION_FONT
    _style_header_row(
        ws,
        5,
        [
            "Session / Milestone",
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
            "Delta L1 vs S12.5P",
            "Delta LL vs S12.5P",
            "Delta L2 vs S12.5P",
            "% of Oracle",
        ],
    )

    s1_b = s1_sum["layer1_best"]
    s1_l2 = s1_sum["layer2_results"][0]
    orc = s13_es["oracle"]
    s13_p, s13_h = s13_es["nested_primary"], s13_es["nested_hedge"]
    llm_only_rows = [
        r for r in (s13_es.get("pool_strategy_comparison", []) or [])
        if str(r.get("pool_mode")) == "m5_s13_llm_only"
    ]
    best_llm_only = max(llm_only_rows, key=lambda r: float(r.get("l1_mean_298", 0.0))) if llm_only_rows else None

    rows = [
        ("S1 Baseline", "268 dense cols", s1_b["mean_298"], s1_b["p10_298"], s1_b["binary_auc"], s1_b["spearman_rho"], ("--", "--", "--", "--"), s1_b["oof_logloss_cal"], s1_l2["mean_298"], False),
        ("S10 Primary (M4)", "LB 0.66370 | anti_dc_v5", s10_es["nested_primary"]["mean_298"], s10_es["nested_primary"]["p10_298"], s10_es["nested_primary"]["binary_auc"], s10_es["nested_primary"]["spearman_rho"], _subvenue_from_es(s10_es, "nested_primary"), s10_es["nested_primary"]["logloss_cal"], s10_es["layer2_ensemble"]["mean_298"], False),
        ("S10 Hedge (M4 LB Record)", "LB 0.66528 | l2_logit_stacker", s10_es["nested_hedge"]["mean_298"], s10_es["nested_hedge"]["p10_298"], s10_es["nested_hedge"]["binary_auc"], s10_es["nested_hedge"]["spearman_rho"], _subvenue_from_es(s10_es, "nested_hedge"), s10_es["nested_hedge"]["logloss_cal"], s10_es["layer2_hedge"]["mean_298"], False),
        ("S11 Primary (M4 End)", f"{s11_es['winning_pool_mode']} | {s11_es['winning_strategy']}", s11_es["nested_primary"]["mean_298"], s11_es["nested_primary"]["p10_298"], s11_es["nested_primary"]["binary_auc"], s11_es["nested_primary"]["spearman_rho"], _subvenue_from_es(s11_es, "nested_primary"), s11_es["nested_primary"]["logloss_cal"], s11_es["layer2_ensemble"]["mean_298"], False),
        ("M5-S12 Raw Primary", f"{s12_es['winning_pool_mode']} | {s12_es['winning_strategy']}", s12_es["nested_primary"]["mean_298"], s12_es["nested_primary"]["p10_298"], s12_es["nested_primary"]["binary_auc"], s12_es["nested_primary"]["spearman_rho"], _subvenue_from_es(s12_es, "nested_primary"), s12_es["nested_primary"]["logloss_cal"], s12_es["layer2_ensemble"]["mean_298"], False),
        ("M5-S12.5 Primary (Archived 0.66117)", f"{s12_5_es['winning_pool_mode']} | {s12_5_es['winning_strategy']}", s12_5_es["nested_primary"]["mean_298"], s12_5_es["nested_primary"]["p10_298"], s12_5_es["nested_primary"]["binary_auc"], s12_5_es["nested_primary"]["spearman_rho"], _subvenue_from_es(s12_5_es, "nested_primary"), s12_5_es["nested_primary"]["logloss_cal"], s12_5_es["layer2_ensemble"]["mean_298"], False),
        ("M5-S12.5 Hedge (Archived 0.66293)", f"{s12_5_es['hedge_pool_mode']} | {s12_5_es['hedge_strategy']}", s12_5_es["nested_hedge"]["mean_298"], s12_5_es["nested_hedge"]["p10_298"], s12_5_es["nested_hedge"]["binary_auc"], s12_5_es["nested_hedge"]["spearman_rho"], _subvenue_from_es(s12_5_es, "nested_hedge"), s12_5_es["nested_hedge"]["logloss_cal"], s12_5_es["layer2_hedge"]["mean_298"], False),
    ]
    if best_llm_only is not None:
        rows.append(
            ("M5-S13 LLM-Only (Direction A Solo)", f"m5_s13_llm_only | {best_llm_only['strategy']}", best_llm_only["l1_mean_298"], best_llm_only["l1_p10_298"], best_llm_only["l1_binary_auc"], best_llm_only.get("l1_rho", 0.0), ("--", "--", "--", "--"), best_llm_only["l1_cal_logloss"], best_llm_only["l2_mean_298"], False)
        )
    rows.extend(
        [
            ("M5-S13 Primary (Live)", f"{s13_es['winning_pool_mode']} | {s13_es['winning_strategy']} | k={s13_es['q_weight_kappa']:.3f}", s13_p["mean_298"], s13_p["p10_298"], s13_p["binary_auc"], s13_p["spearman_rho"], _subvenue_from_es(s13_es, "nested_primary"), s13_p["logloss_cal"], s13_es["layer2_ensemble"]["mean_298"], True),
            ("M5-S13 Hedge (Live)", f"{s13_es['hedge_pool_mode']} | {s13_es['hedge_strategy']} | k={s13_es['hedge_q_weight_kappa']:.3f}", s13_h["mean_298"], s13_h["p10_298"], s13_h["binary_auc"], s13_h["spearman_rho"], _subvenue_from_es(s13_es, "nested_hedge"), s13_h["logloss_cal"], s13_es["layer2_hedge"]["mean_298"], True),
            ("Oracle Cut (y > 1 Ceiling)", "Theoretical Ceiling", orc["oracle_mean_298"], 0.0, 1.0, 1.0, ("--", "--", "--", "--"), 0.0, 0.0, False),
        ]
    )

    r_start = 6
    r_s125_p = r_start + 5
    r_s13_p = r_start + len(rows) - 3
    r_s13_h = r_start + len(rows) - 2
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
        ws.cell(r, 13, f"=C{r}-$C${r_s125_p}")
        ws.cell(r, 14, f"=K{r}-$K${r_s125_p}")
        ws.cell(r, 15, f"=L{r}-$L${r_s125_p}")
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
    ws.cell(r_g_sec, 1, "1B. Gate M5-13 Formula Audit (Strict Empirical Bounds & Forensics)").font = _SECTION_FONT
    r_g_hdr = r_g_sec + 1
    _style_header_row(ws, r_g_hdr, ["Gate / Audit Check", "Observed Value", "Bound / Reference", "Delta vs Bound", "Status"])

    bg = dict(s13_es["benchmark_gate"])
    fp = dict(s13_es["forensic_primary"])
    fh = dict(s13_es["forensic_hedge"])
    opt = dict(s13["optimization_s13_m5"])
    p_pol, h_pol = dict(opt["primary_policy"]), dict(opt["hedge_policy"])
    r_g = r_g_hdr + 1
    gate_rows = [
        ("Gate M5-13: Primary L1 Mean 298", f"=C{r_s13_p}", float(bg["min_l1_mean_298"]), f"=B{r_g}-C{r_g}", f'=IF(B{r_g}>=C{r_g},"PASS","FAIL")', _FMT_DEC5, _FMT_DELTA),
        ("Gate M5-13: Primary Cal LogLoss", f"=K{r_s13_p}", float(bg["max_cal_logloss"]), f"=B{r_g+1}-C{r_g+1}", f'=IF(B{r_g+1}<=C{r_g+1},"PASS","FAIL")', _FMT_DEC5, _FMT_DELTA),
        ("Gate M5-13: Primary L2 Author-Group 298", f"=L{r_s13_p}", float(bg["min_l2_mean_298"]), f"=B{r_g+2}-C{r_g+2}", f'=IF(B{r_g+2}>=C{r_g+2},"PASS","FAIL")', _FMT_DEC5, _FMT_DELTA),
        ("Gate M5-13: Primary L1 Binary AUC", f"=E{r_s13_p}", float(bg.get("min_l1_auc", 0.836)), f"=B{r_g+3}-C{r_g+3}", f'=IF(B{r_g+3}>=C{r_g+3},"PASS","FAIL")', _FMT_DEC5, _FMT_DELTA),
        ("CAV DNN Monitor Max Rank (<= #60)", int(bg["primary_cav_dnn_max_rank"]), int(p_pol["cav_dnn_max_rank"]), f"=B{r_g+4}-C{r_g+4}", f'=IF(B{r_g+4}<=C{r_g+4},"PASS","FAIL")', _FMT_INT, _FMT_INT),
        ("Alpha* >= 0.25 & use_theorem2_selection=False", float(s13_es.get("selected_alpha", 0.0)), 0.25, f"=B{r_g+5}-C{r_g+5}", f'=IF(B{r_g+5}>=C{r_g+5},"PASS","FAIL")', _FMT_DEC2, _FMT_DEC2),
        ("Primary Test Kept %", _pct_to_frac(fp["test_kept_pct"]), f"[{p_pol['kept_min_pct']:.1f}%, {p_pol['kept_max_pct']:.1f}%]", f"=(B{r_g+6}-0.558)*100", f'=IF(AND(B{r_g+6}>={p_pol["kept_min_pct"]/100:.4f},B{r_g+6}<={p_pol["kept_max_pct"]/100:.4f}),"PASS","FAIL")', _FMT_PCT, _FMT_PP),
        ("Hedge Test Kept % (Delta below Primary)", _pct_to_frac(fh["test_kept_pct"]), f"[{h_pol['kept_min_pct']:.1f}%, {h_pol['kept_max_pct']:.1f}%]", f"=(B{r_g+6}-B{r_g+7})*100", f'=IF(AND(B{r_g+7}>={h_pol["kept_min_pct"]/100:.4f},B{r_g+7}<={h_pol["kept_max_pct"]/100:.4f},D{r_g+7}>={h_pol["delta_below_primary_min_pp"]:.2f},D{r_g+7}<={h_pol["delta_below_primary_max_pp"]:.2f}),"PASS","FAIL")', _FMT_PCT, _FMT_PP),
        ("Primary LPNMR Test Kept %", _pct_to_frac(fp["venue_kept_pct"]["lpnmr"]), float(p_pol["max_lpnmr_pct"]) / 100.0, f"=(B{r_g+8}-C{r_g+8})*100", f'=IF(B{r_g+8}<C{r_g+8},"PASS","FAIL")', _FMT_PCT, _FMT_PP),
        ("Non-Paper Headers Kept (n=16)", int(fp["non_paper_headers_total"] - fp["non_paper_headers_zero"]), 0, f"=B{r_g+9}-C{r_g+9}", f'=IF(B{r_g+9}=C{r_g+9},"PASS","FAIL")', _FMT_INT, _FMT_INT),
        ("Overall Gate M5-13 Status", f'=IF(AND(E{r_g}="PASS",E{r_g+1}="PASS",E{r_g+2}="PASS",E{r_g+3}="PASS",E{r_g+4}="PASS",E{r_g+5}="PASS",E{r_g+6}="PASS",E{r_g+7}="PASS",E{r_g+8}="PASS",E{r_g+9}="PASS"),"PASS","FAIL")', "10 / 10 Required Checks", "—", f"=B{r_g+10}", None, None),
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
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="center" if c_i == 5 else ("left" if c_i in (1, 3) and f_bnd is None else "right"), highlight=(idx == len(gate_rows) - 1))

    _apply_status_cf(ws, f"E{r_g}:E{r_g + len(gate_rows) - 1}")
    _autofit_columns(ws)


def _build_wp2_llm_tab(wb: openpyxl.Workbook, s13: dict[str, Any]) -> None:
    ws = wb.create_sheet("ZeroShot_and_VocabLogit_LLMs")
    ws.views.sheetView[0].showGridLines = True
    s13_dir = Path(s13["artifacts_s13_dir"])
    wp2 = _load_json(s13_dir / "wp2_llm_comparison.json")
    zs = _load_json(s13_dir / "zero_shot_gate.json") if (s13_dir / "zero_shot_gate.json").exists() else {}
    s12_abort = float((wp2.get("s12_qwen3_reranker_4b_abort", {}) or {}).get("fold0_auc", 0.71450) or 0.71450)

    ws["A1"] = "Session 13 Zero-Shot Gate vs Fine-Tuned CausalLM Vocab-Logit Models & Method-4 Anchors"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = f"S12 Qwen3-Reranker-4B Random-Head Bug Baseline: Fold-0 AUC = {s12_abort:.5f} (ABORTED)"
    ws["A2"].font = _NOTE_FONT

    ws["A4"] = "2A. Session 13 Vocab-Logit LLMs & Nemotron-1B"
    ws["A4"].font = _SECTION_FONT
    _style_header_row(
        ws,
        5,
        ["Model Name", "Active Repo", "Status", "Zero-Shot AUC", "Zero-Shot Spearman", "L1 Mean 298", "L1 AUC", "Delta AUC vs S12 Bug", "L1 Spearman", "Cal LogLoss", "L2 Mean 298", "L2 AUC", "LICS AUC", "CAV AUC", "KR AUC", "LPNMR AUC", "Wall (s)", "VRAM (MB)"],
    )
    s13_rows = list(wp2.get("s13_models", []) or [])
    r0 = 6
    for idx, row in enumerate(s13_rows):
        r = r0 + idx
        sv = dict(row.get("subvenue_aucs", {}) or {})
        ws.cell(r, 1, str(row.get("name")))
        ws.cell(r, 2, str(row.get("active_repo", "")))
        ws.cell(r, 3, str(row.get("status", "UNKNOWN")))
        zs_a = row.get("zero_shot_auc")
        zs_r = row.get("zero_shot_spearman")
        ws.cell(r, 4, float(zs_a) if zs_a is not None else "--")
        ws.cell(r, 5, float(zs_r) if zs_r is not None else "--")
        ws.cell(r, 6, float(row.get("l1_mean_298", 0.0)))
        ws.cell(r, 7, float(row.get("l1_auc", row.get("fold0_auc") or 0.0)))
        ws.cell(r, 8, f"=IF(G{r}>0,G{r}-{s12_abort:.5f},0)")
        ws.cell(r, 9, float(row.get("l1_spearman", 0.0)))
        ws.cell(r, 10, float(row.get("l1_cal_ll", 0.0)))
        ws.cell(r, 11, float(row.get("l2_mean_298", 0.0)))
        ws.cell(r, 12, float(row.get("l2_auc", 0.0)))
        ws.cell(r, 13, float(sv.get("lics_main", 0.0)))
        ws.cell(r, 14, float(sv.get("cav_main", 0.0)))
        ws.cell(r, 15, float(sv.get("kr_main", 0.0)))
        ws.cell(r, 16, float(sv.get("lpnmr_main", 0.0)))
        ws.cell(r, 17, float(row.get("wall_seconds", 0.0)))
        ws.cell(r, 18, float(row.get("peak_vram_mb", 0.0)))
        fmts = (None, None, None, _FMT_DEC5 if zs_a is not None else None, _FMT_DEC if zs_r is not None else None, _FMT_DEC5, _FMT_DEC5, _FMT_DELTA, _FMT_DEC, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC2, _FMT_DEC2)
        for c_i, fmt in enumerate(fmts, start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="center" if c_i == 3 else ("left" if c_i <= 2 else "right"), highlight=(row.get("status") == "COMPLETED"))

    r_s13_end = r0 + len(s13_rows)
    ws.cell(r_s13_end, 1, "COMPLETED S13 MAX / MEAN")
    ws.cell(r_s13_end, 2, "Summary across S13 models")
    ws.cell(r_s13_end, 3, f'=COUNTIF(C{r0}:C{r_s13_end-1},"COMPLETED")&" COMPLETED"')
    for col_i in (6, 7, 8, 9, 11, 12):
        cl = get_column_letter(col_i)
        fn = "MAX" if col_i != 10 else "MIN"
        ws.cell(r_s13_end, col_i, f"={fn}({cl}{r0}:{cl}{r_s13_end-1})")
    ws.cell(r_s13_end, 10, f"=AVERAGE(J{r0}:J{r_s13_end-1})")
    for c_i in range(1, 19):
        _style_data_cell(ws.cell(r_s13_end, c_i), 0, _FMT_DEC5 if c_i in (6, 7, 8, 10, 11, 12) else (_FMT_DEC if c_i == 9 else None), align="center" if c_i == 3 else ("left" if c_i <= 2 else "right"), is_total=True)

    # 2B: Spearman Diversity Matrix vs Method-4 & S12 Anchors
    sp_dict = dict(wp2.get("spearman_vs_m4", {}) or {})
    anchors = [str(r["name"]) for r in (wp2.get("m4_anchors", []) or [])]
    r_2b = r_s13_end + 2
    ws.cell(r_2b, 1, "2B. Cross-Paradigm Rank Diversity (Spearman rho of p_worth vs Method-4 & S12 Anchors)").font = _SECTION_FONT
    _style_header_row(ws, r_2b + 1, ["S13 LLM Model"] + anchors + ["Mean Spearman vs Anchors"])
    comp_names = [str(r["name"]) for r in s13_rows if str(r.get("status")) == "COMPLETED" and str(r.get("name")) in sp_dict]
    r_sp0 = r_2b + 2
    for idx, nm in enumerate(comp_names):
        r = r_sp0 + idx
        ws.cell(r, 1, nm)
        for j, anc in enumerate(anchors):
            ws.cell(r, 2 + j, float((sp_dict.get(nm, {}).get(anc, {}) or {}).get("spearman_p_worth", 0.0)))
        last_col = get_column_letter(1 + len(anchors))
        ws.cell(r, 2 + len(anchors), f"=AVERAGE(B{r}:{last_col}{r})" if anchors else 0.0)
        for c_i in range(1, 3 + len(anchors)):
            _style_data_cell(ws.cell(r, c_i), idx, _FMT_DEC5 if c_i >= 2 else None, align="left" if c_i == 1 else "right")

    # 2C: Zero-Shot Gate Variant Details
    zs_models = dict(zs.get("models", {}) or {})
    if zs_models:
        r_2c = r_sp0 + len(comp_names) + 2
        ws.cell(r_2c, 1, "2C. Pre-Training Zero-Shot Gate Variant Diagnostics").font = _SECTION_FONT
        _style_header_row(ws, r_2c + 1, ["Model", "Variant", "Fold0 ge713 AUC", "Fold0 ge713 Spearman", "Fold0 All-2494 AUC", "Native yes/no AUC", "Passed Gate"])
        r_z0 = r_2c + 2
        idx_z = 0
        for m_nm, m_info in zs_models.items():
            for v_nm, v_info in (m_info.get("variants", {}) or {}).items():
                rz = r_z0 + idx_z
                fg = v_info.get("fold0_ge713", {}) or {}
                fa = v_info.get("fold0_all2494", {}) or {}
                ws.cell(rz, 1, m_nm)
                ws.cell(rz, 2, v_nm)
                ws.cell(rz, 3, float(fg.get("effective_auc", 0.0)))
                ws.cell(rz, 4, float(fg.get("effective_spearman", 0.0)))
                ws.cell(rz, 5, float(fa.get("effective_auc", 0.0)))
                yn_a = fg.get("yesno_auc")
                ws.cell(rz, 6, float(yn_a) if yn_a is not None else "--")
                ws.cell(rz, 7, f'=IF(C{rz}>={float(m_info.get("zero_shot_min_auc", 0.65)):.2f},"PASS","FAIL")')
                for c_i, fmt in enumerate((None, None, _FMT_DEC5, _FMT_DEC, _FMT_DEC5, _FMT_DEC5 if yn_a is not None else None, None), start=1):
                    _style_data_cell(ws.cell(rz, c_i), idx_z, fmt, align="center" if c_i == 7 else ("left" if c_i <= 2 else "right"))
                idx_z += 1
        _apply_status_cf(ws, f"G{r_z0}:G{r_z0 + idx_z - 1}")

    _apply_status_cf(ws, f"C{r0}:C{r_s13_end-1}")
    _autofit_columns(ws)


def _build_wp3_tab(wb: openpyxl.Workbook, s13: dict[str, Any]) -> None:
    ws = wb.create_sheet("WP3_4Pool_Nested_CV")
    ws.views.sheetView[0].showGridLines = True
    s13_dir = Path(s13["artifacts_s13_dir"])
    s13_es = _load_json(s13_dir / "ensemble_summary.json")
    bg = dict(s13_es["benchmark_gate"])
    opt = dict(s13["optimization_s13_m5"])
    sw = dict(opt.get("selection_score_weights", {}) or {})
    w_l1 = float(sw.get("w_l1", 1.0))
    w_p10 = float(sw.get("w_p10", 0.50))
    w_l2 = float(sw.get("w_l2", 0.50))
    w_ll = float(sw.get("w_cal_ll", -0.40))

    ws["A1"] = "WP3 Clean Anti-DC 4-Pool x 4-Strategy Nested 5-Fold Meta-CV (`vector_temp_bias` + `mu_prefix`)"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = f"Primary=({s13_es['winning_pool_mode']}, {s13_es['winning_strategy']}, k={s13_es['q_weight_kappa']:.3f}) | Hedge=({s13_es['hedge_pool_mode']}, {s13_es['hedge_strategy']}, k={s13_es['hedge_q_weight_kappa']:.3f})"
    ws["A2"].font = _NOTE_FONT

    ws["A4"] = "3A. Full 16-Cell Nested Meta-CV Grid (`use_theorem2_selection=False`, `alpha* >= 0.25`, `delta_oof=0.0`)"
    ws["A4"].font = _SECTION_FONT
    _style_header_row(
        ws,
        5,
        ["Pool Mode", "N Models", "Strategy", "L1 Mean 298", "L1 P10 298", "L1 AUC", "Cal LogLoss", "L2 Mean 298", "SelScore (Formula)", "Alpha*", "Delta Test Align", "L1 Pass", "LL Pass", "L2 Pass", "AUC Pass", "Cell Gate"],
    )
    grid = list(s13_es.get("pool_strategy_comparison", []) or [])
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
        ws.cell(r, 9, f"={w_l1:.2f}*D{r}+{w_p10:.2f}*E{r}+{w_l2:.2f}*H{r}+{w_ll:.2f}*G{r}")
        ws.cell(r, 10, float(row["selected_alpha"]))
        ws.cell(r, 11, float(row["delta_test_align"]))
        ws.cell(r, 12, f'=IF(D{r}>={float(bg["min_l1_mean_298"]):.4f},"PASS","FAIL")')
        ws.cell(r, 13, f'=IF(G{r}<={float(bg["max_cal_logloss"]):.5f},"PASS","FAIL")')
        ws.cell(r, 14, f'=IF(H{r}>={float(bg["min_l2_mean_298"]):.4f},"PASS","FAIL")')
        ws.cell(r, 15, f'=IF(F{r}>={float(bg.get("min_l1_auc", 0.836)):.4f},"PASS","FAIL")')
        ws.cell(r, 16, f'=IF(AND(L{r}="PASS",M{r}="PASS",N{r}="PASS",O{r}="PASS"),"PASS","FAIL")')
        hi = pm == s13_es["winning_pool_mode"] and st == s13_es["winning_strategy"]
        fmts = (None, _FMT_INT, None, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC2, _FMT_DELTA, None, None, None, None, None)
        for c_i, fmt in enumerate(fmts, start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="center" if c_i >= 12 else ("left" if c_i in (1, 3) else "right"), highlight=hi)

    r_tot = r0 + len(grid)
    ws.cell(r_tot, 1, "16-CELL SUMMARY")
    ws.cell(r_tot, 2, f"=MAX(B{r0}:B{r_tot-1})")
    ws.cell(r_tot, 3, f'=COUNTIF(P{r0}:P{r_tot-1},"PASS")&" / {len(grid)} PASS"')
    for col_i, fn in ((4, "MAX"), (5, "MAX"), (6, "MAX"), (7, "MIN"), (8, "MAX"), (9, "MAX"), (10, "AVERAGE"), (11, "AVERAGE")):
        cl = get_column_letter(col_i)
        ws.cell(r_tot, col_i, f"={fn}({cl}{r0}:{cl}{r_tot-1})")
    for col_i, cl in ((12, "L"), (13, "M"), (14, "N"), (15, "O")):
        ws.cell(r_tot, col_i, f'=COUNTIF({cl}{r0}:{cl}{r_tot-1},"PASS")')
    ws.cell(r_tot, 16, f'=IF(COUNTIF(P{r0}:P{r_tot-1},"PASS")>=1,"PASS","FAIL")')
    for c_i, fmt in enumerate((None, _FMT_INT, None, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC5, _FMT_DEC2, _FMT_DELTA, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_INT, None), start=1):
        _style_data_cell(ws.cell(r_tot, c_i), 0, fmt, align="center" if c_i == 16 else ("left" if c_i in (1, 3) else "right"), is_total=True)

    _apply_status_cf(ws, f"L{r0}:P{r_tot}")
    _autofit_columns(ws)


def _build_prior_and_cav_tab(wb: openpyxl.Workbook, s13: dict[str, Any]) -> None:
    ws = wb.create_sheet("Prior_Alignment_and_CAV_DNN")
    ws.views.sheetView[0].showGridLines = True
    s13_dir = Path(s13["artifacts_s13_dir"])
    s13_es = _load_json(s13_dir / "ensemble_summary.json")
    pa = dict(s13_es.get("prior_alignment", {}) or {})
    pa_all = _load_json(s13_dir / "per_venue_alpha_ablation.json")
    prim_key = f"{s13_es['winning_pool_mode']}::{s13_es['winning_strategy']}"

    ws["A1"] = "Per-Venue Shrunk Prior Alignment (alpha* >= 0.25) & CAV DNN 7 Monitor"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = f"Primary selected_alpha={pa.get('selected_alpha')} | delta_oof={pa.get('delta_oof')} | residual_pp={pa.get('residual_pp')}"
    ws["A2"].font = _NOTE_FONT

    ws["A4"] = "4A. Primary Test Per-Venue Shrunk Prior Alignment"
    ws["A4"].font = _SECTION_FONT
    _style_header_row(ws, 5, ["Venue", "N Test", "Unshifted Pred %", "Aligned Pred %", "Expected (v,y) %", "Drift (pp)", "Shrunk Delta Logit"])
    v_comp = dict(pa.get("test_per_venue_comparison", {}) or {})
    r0 = 6
    for idx, vk in enumerate(v_comp.keys()):
        r = r0 + idx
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
    r_vt = r0 + len(v_comp)
    ws.cell(r_vt, 1, "TEST TOTAL")
    ws.cell(r_vt, 2, f"=SUM(B{r0}:B{r_vt-1})")
    ws.cell(r_vt, 3, f"=SUMPRODUCT(B{r0}:B{r_vt-1},C{r0}:C{r_vt-1})/B{r_vt}")
    ws.cell(r_vt, 4, f"=SUMPRODUCT(B{r0}:B{r_vt-1},D{r0}:D{r_vt-1})/B{r_vt}")
    ws.cell(r_vt, 5, f"=SUMPRODUCT(B{r0}:B{r_vt-1},E{r0}:E{r_vt-1})/B{r_vt}")
    ws.cell(r_vt, 6, f"=(D{r_vt}-E{r_vt})*100")
    ws.cell(r_vt, 7, f"=AVERAGE(G{r0}:G{r_vt-1})")
    for c_i, fmt in enumerate((None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PP, _FMT_DELTA), start=1):
        _style_data_cell(ws.cell(r_vt, c_i), 0, fmt, align="left" if c_i == 1 else "right", is_total=True)

    # 4B: Shrinkage Alpha Ablation on OOF (v,y) Shift Simulation
    prim_pa_obj = dict(pa_all.get(prim_key, {}) or {})
    abl_rows = list(prim_pa_obj.get("oof_alpha_ablation", []) or [])
    r_4b = r_vt + 2
    ws.cell(r_4b, 1, "4B. Shrunk Alpha OOF (venue, year)-Shift Stability Ablation").font = _SECTION_FONT
    _style_header_row(ws, r_4b + 1, ["Alpha", "Stable OOF", "Within Tol", "Max Venue Drift (pp)", "Mean Abs Drift (pp)", "OOF Sim Mean 298"])
    r_a0 = r_4b + 2
    for idx, ar in enumerate(abl_rows):
        r = r_a0 + idx
        ws.cell(r, 1, float(ar["alpha"]))
        ws.cell(r, 2, "TRUE" if ar.get("stable_oof") else "FALSE")
        ws.cell(r, 3, "TRUE" if ar.get("within_tolerance") else "FALSE")
        ws.cell(r, 4, float(ar["test_max_venue_drift_pp"]))
        ws.cell(r, 5, float(ar["test_mean_abs_venue_drift_pp"]))
        ws.cell(r, 6, float(ar["oof_sim_mean_298"]))
        for c_i, fmt in enumerate((_FMT_DEC2, None, None, _FMT_DEC2, _FMT_DEC2, _FMT_DEC5), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="center" if c_i in (2, 3) else "right")

    # 4C: CAV DNN 7 Verification Monitor
    r_4c = r_a0 + max(1, len(abl_rows)) + 2
    max_rk = int(s13["optimization_s13_m5"]["primary_policy"].get("cav_dnn_max_rank", 60))
    ws.cell(r_4c, 1, f"4C. CAV DNN 7 Monitor Trajectory (Max Rank <= #{max_rk})").font = _SECTION_FONT
    _style_header_row(ws, r_4c + 1, ["Paper ID", "S8P Rank", "S10P Rank", "S11P Rank", "M5-S13 Primary Rank", "M5-S13 Primary Prio", "M5-S13 Hedge Rank", "M5-S13 Hedge Prio", "Rank Bound Status"])
    cav_tbl = sorted(list((s13_es.get("cav_dnn_rank_comparison", {}) or {}).get("table", []) or []), key=lambda x: int(x["M5_S13_Primary_rank"]))
    r_c0 = r_4c + 2
    for idx, cr in enumerate(cav_tbl):
        r = r_c0 + idx
        ws.cell(r, 1, int(cr["id"]))
        ws.cell(r, 2, int(cr["S8_Primary_archived_rank"]))
        ws.cell(r, 3, int(cr["S10_Primary_archived_rank"]))
        ws.cell(r, 4, int(cr["S11_Primary_archived_rank"]))
        ws.cell(r, 5, int(cr["M5_S13_Primary_rank"]))
        ws.cell(r, 6, float(cr["M5_S13_Primary_priority"]))
        ws.cell(r, 7, int(cr["M5_S13_Hedge_rank"]))
        ws.cell(r, 8, float(cr["M5_S13_Hedge_priority"]))
        ws.cell(r, 9, f'=IF(E{r}<={max_rk},"PASS","FAIL")')
        for c_i, fmt in enumerate((_FMT_INT, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_DEC, _FMT_INT, _FMT_DEC, None), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="center" if c_i == 9 else "right")
    r_ct = r_c0 + len(cav_tbl)
    ws.cell(r_ct, 1, "MAX / MEAN")
    for ci, fn in ((2, "MAX"), (3, "MAX"), (4, "MAX"), (5, "MAX"), (6, "AVERAGE"), (7, "MAX"), (8, "AVERAGE")):
        cl = get_column_letter(ci)
        ws.cell(r_ct, ci, f"={fn}({cl}{r_c0}:{cl}{r_ct-1})")
    ws.cell(r_ct, 9, f'=IF(E{r_ct}<={max_rk},"PASS","FAIL")')
    for c_i, fmt in enumerate((None, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_INT, _FMT_DEC, _FMT_INT, _FMT_DEC, None), start=1):
        _style_data_cell(ws.cell(r_ct, c_i), 0, fmt, align="center" if c_i == 9 else ("left" if c_i == 1 else "right"), is_total=True)

    _apply_status_cf(ws, f"I{r_c0}:I{r_ct}")
    _autofit_columns(ws)


def _build_forensics_tab(wb: openpyxl.Workbook, cfg: ProjectConfig, s13: dict[str, Any]) -> None:
    ws = wb.create_sheet("Forensics_and_Repro")
    ws.views.sheetView[0].showGridLines = True
    s13_dir = Path(s13["artifacts_s13_dir"])
    s13_es = _load_json(s13_dir / "ensemble_summary.json")
    fp = dict(s13_es["forensic_primary"])
    fh = dict(s13_es["forensic_hedge"])

    ws["A1"] = "Test Forensic Invariants, SHA-256 Registry & Offline CPU Reproduction Commands"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = "Deterministic Reproduction: HF_HUB_OFFLINE=1 uv run python main.py --mode evaluate --config configs/session13_m5.yaml --profile laptop --seed 42"
    ws["A2"].font = _NOTE_FONT

    ws["A4"] = "5A. Live Submission Forensic Metrics"
    ws["A4"].font = _SECTION_FONT
    _style_header_row(ws, 5, ["Metric", "M5-S13 Primary", "M5-S13 Hedge", "Delta (P - H)"])
    f_rows = [
        ("Test Kept %", _pct_to_frac(fp["test_kept_pct"]), _pct_to_frac(fh["test_kept_pct"]), f"=(B6-C6)*100", _FMT_PCT, _FMT_PP),
        ("Test Kept Count", int(fp["test_kept_count"]), int(fh["test_kept_count"]), "=B7-C7", _FMT_INT, _FMT_INT),
        ("Overall Mean Priority", float(fp["overall_mean_prio"]), float(fh["overall_mean_prio"]), "=B8-C8", _FMT_DEC, _FMT_DELTA),
        ("LPNMR Test Kept %", _pct_to_frac(fp["venue_kept_pct"]["lpnmr"]), _pct_to_frac(fh["venue_kept_pct"]["lpnmr"]), "=(B9-C9)*100", _FMT_PCT, _FMT_PP),
        ("Author-Missing=1 Kept Rate", float(fp["auth_missing_1_kept_rate"]), float(fh["auth_missing_1_kept_rate"]), "=B10-C10", _FMT_DEC, _FMT_DELTA),
        ("Author-Missing=0 Kept Rate", float(fp["auth_missing_0_kept_rate"]), float(fh["auth_missing_0_kept_rate"]), "=B11-C11", _FMT_DEC, _FMT_DELTA),
        ("Non-Paper Headers Zeroed (/16)", int(fp["non_paper_headers_zero"]), int(fh["non_paper_headers_zero"]), "=B12-C12", _FMT_INT, _FMT_INT),
    ]
    for idx, (lbl, vp, vh, dlt, f_v, f_d) in enumerate(f_rows):
        r = 6 + idx
        ws.cell(r, 1, lbl)
        ws.cell(r, 2, vp)
        ws.cell(r, 3, vh)
        ws.cell(r, 4, dlt)
        for c_i, fmt in enumerate((None, f_v, f_v, f_d), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i == 1 else "right")

    r_5b = 15
    ws.cell(r_5b, 1, "5B. Live & Archived Submission SHA-256 Registry").font = _SECTION_FONT
    _style_header_row(ws, r_5b + 1, ["Artifact Label", "Relative Path", "Exists", "Size (Bytes)", "SHA-256 Checksum"])
    sub_files = [
        ("M5-S13 Live Primary", "submissions/submission.csv"),
        ("M5-S13 Live Hedge", "submissions/submission_hedge.csv"),
        ("M5-S12.5 Archived Primary", "submissions/archive/session12_5_primary_066117.csv"),
        ("M5-S12.5 Archived Hedge", "submissions/archive/session12_5_hedge_066293.csv"),
        ("M5-S12 Raw Archived Primary", "submissions/archive/session12_m5_raw_primary.csv"),
        ("M5-S12 Raw Archived Hedge", "submissions/archive/session12_m5_raw_hedge.csv"),
        ("S11 Archived Primary (M4 End)", "submissions/archive/session11_primary_066420.csv"),
        ("S11 Archived Hedge (M4 End)", "submissions/archive/session11_hedge_066183.csv"),
        ("S10 Archived Hedge (LB 0.66528)", "submissions/archive/session10_hedge_066528.csv"),
    ]
    r_f0 = r_5b + 2
    for idx, (lbl, rel_p) in enumerate(sub_files):
        r = r_f0 + idx
        fp_sub = cfg.project_root / rel_p
        ex = fp_sub.exists()
        sz = fp_sub.stat().st_size if ex else 0
        sha = hashlib.sha256(fp_sub.read_bytes()).hexdigest() if ex else "MISSING"
        ws.cell(r, 1, lbl)
        ws.cell(r, 2, rel_p)
        ws.cell(r, 3, "TRUE" if ex else "FALSE")
        ws.cell(r, 4, int(sz))
        ws.cell(r, 5, sha)
        for c_i, fmt in enumerate((None, None, None, _FMT_INT, None), start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="center" if c_i == 3 else ("left" if c_i in (1, 2, 5) else "right"))
    _apply_status_cf(ws, f"C{r_f0}:C{r_f0 + len(sub_files) - 1}")
    _autofit_columns(ws, max_width=68)


def generate_session13_m5_audit_workbook(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session13_m5.yaml",
    output_path: Path | None = None,
    recalculate: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Build, save, and LibreOffice-recalculate the Method-5 / Session 13 5-tab audit workbook."""
    eff_cfg = cfg or load_config(config_path)
    eff_cfg.ensure_output_dirs()
    s13 = load_session13_m5_settings(eff_cfg, config_path=config_path)
    raw = dict(s13.get("raw", {}) or {})
    default_out = _resolve_path(
        eff_cfg,
        raw,
        "audit_xlsx_s13",
        "reports/tables/session13_m5_vocab_logit_llm_audit.xlsx",
    )

    out_path = output_path or default_out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()
    default_ws = wb.active
    _build_executive_summary_tab(wb, eff_cfg, s13)
    _build_wp2_llm_tab(wb, s13)
    _build_wp3_tab(wb, s13)
    _build_prior_and_cav_tab(wb, s13)
    _build_forensics_tab(wb, eff_cfg, s13)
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
        raise RuntimeError(f"Session 13 XLSX formula audit failed: {audit_info}")
    return out_path, audit_info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Method-5 / Session 13 Audit XLSX.")
    parser.add_argument("--config", type=str, default="configs/session13_m5.yaml")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--no-recalc", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    out_path, info = generate_session13_m5_audit_workbook(
        cfg=cfg,
        config_path=args.config,
        output_path=Path(args.output) if args.output else None,
        recalculate=not args.no_recalc,
    )
    print(f"Saved Session 13 audit workbook: {out_path}")
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
