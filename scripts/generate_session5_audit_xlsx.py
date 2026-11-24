"""Generate Session 5 Gate 5 Encoder, Signal, Dual-View & Stage-1 Blend Audit Workbook.

Reads ``configs/session5.yaml`` and writes ``reports/tables/session5_encoder_and_signal_audit.xlsx``
with the 4 required tabs:
1. ``Enrichment_v2_Coverage``
2. ``FT_Encoders_L1_L2_Comparison``
3. ``DualView_Emb_And_Citation_Abl``
4. ``Stage1_Blend_RiskAverse_Audit``

Uses Arial font and Excel-2007-compatible dynamic formulas only, with LibreOffice Calc
recalculation and ``openpyxl(data_only=True)`` verification (0 formula errors, 0 None cached values).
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

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import yaml

from src.utils.config import ProjectConfig, load_config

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
_FMT_DELTA = "+0.0000;-0.0000;0.0000"
_FMT_PP = "+0.00%;-0.00%;0.00%"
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
            best_len = max(best_len, 14 if s.startswith("=") else (len(s) + 3))
        ws.column_dimensions[col_letter].width = min(max_width, best_len)


def _pct_frac(val: Any) -> float:
    v = float(val or 0.0)
    return v / 100.0 if v > 1.0 else v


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
        with tempfile.TemporaryDirectory(prefix="s5_xlsx_recalc_") as tmp_dir:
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


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, dict) else {}


def _load_gate5_inputs(cfg: ProjectConfig, raw_yaml: dict[str, Any]) -> dict[str, Any]:
    paths_cfg = dict(raw_yaml.get("paths", {}) or {})

    def _res(key: str, default_rel: str) -> Path:
        val = raw_yaml.get(key, paths_cfg.get(key, default_rel))
        p = Path(str(val))
        return p if p.is_absolute() else (cfg.project_root / p)

    s5_dir = _res("artifacts_s5_dir", "artifacts/session5")
    gate5 = _read_json(s5_dir / "gate5_summary.json")
    enr_audit = dict(gate5.get("enrichment_audit") or _read_json(_res("enrichment_audit_path", "data/external/enrichment_audit.json")))
    cit_abl = dict(gate5.get("citation_ablation") or _read_json(s5_dir / "citation_ablation.json"))
    dv_abl = dict(gate5.get("dual_view_ablation") or _read_json(s5_dir / "dual_view_ablation.json"))

    return {
        "s5_dir": s5_dir,
        "audit_xlsx_path": _res("audit_xlsx_s5", "reports/tables/session5_encoder_and_signal_audit.xlsx"),
        "gate5": gate5,
        "enrichment_audit": enr_audit,
        "citation_ablation": cit_abl,
        "dual_view_ablation": dv_abl,
        "raw_yaml": raw_yaml,
    }


def _build_enrichment_v2_tab(wb: openpyxl.Workbook, data: dict[str, Any]) -> None:
    ws = wb.create_sheet(title="Enrichment_v2_Coverage")
    ws.views.sheetView[0].showGridLines = True

    ws["A1"] = "Session 5 Enrichment v2 Gap-Fill Coverage, Parity Gate & cited_ai_ml_ratio"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = "Source: data/external/enrichment_audit.json (Symmetric train+test enrichment, 0 label leakage)"
    ws["A2"].font = _NOTE_FONT

    enr = dict(data.get("enrichment_audit", {}) or {})

    # Section 1: Overall Split Summary + Parity Gate
    ws["A4"] = "1. Split Coverage & Parity Gate (|Train_ge713 - Test| <= 3.00%)"
    ws["A4"].font = _SECTION_FONT
    headers_s1 = [
        "Split",
        "N All",
        "N Real Papers",
        "Has Abstract %",
        "Has TLDR %",
        "Has Abs/TLDR %",
        "Has Refs %",
        "Recovered Authors %",
        "OpenAlex Matched %",
        "S2 Matched %",
    ]
    _style_header_row(ws, 5, headers_s1)

    split_keys = (("overall", "Overall (Train+Test)"), ("train_all", "Train All"), ("train_ge713", "Train (id >= 713)"), ("test", "Test (596)"))
    for idx, (sk, label) in enumerate(split_keys):
        r = 6 + idx
        d = dict(enr.get(sk, {}) or {})
        ws.cell(r, 1, label)
        ws.cell(r, 2, int(d.get("n_all", 0)))
        ws.cell(r, 3, int(d.get("n_real_papers", 0)))
        ws.cell(r, 4, _pct_frac(d.get("has_abstract_pct", 0.0)))
        ws.cell(r, 5, _pct_frac(d.get("has_tldr_pct", 0.0)))
        ws.cell(r, 6, _pct_frac(d.get("has_abstract_or_tldr_pct", 0.0)))
        ws.cell(r, 7, _pct_frac(d.get("has_refs_pct", 0.0)))
        ws.cell(r, 8, _pct_frac(d.get("recovered_authors_pct", 0.0)))
        ws.cell(r, 9, _pct_frac(d.get("openalex_matched_pct", 0.0)))
        ws.cell(r, 10, _pct_frac(d.get("s2_matched_pct", 0.0)))
        for c in range(1, 11):
            fmt = _FMT_INT if c in (2, 3) else (_FMT_PCT if c >= 4 else None)
            _style_data_cell(ws.cell(r, c), idx, fmt, align="left" if c == 1 else "right")

    # Parity row using formulas referencing Row 8 (train_ge713) & Row 9 (test)
    pr = 10
    ws.cell(pr, 1, "Parity Diff |Test - Train_ge713|")
    ws.cell(pr, 2, "=B9-B8")
    ws.cell(pr, 3, "=C9-C8")
    for c_idx, col_l in ((4, "D"), (5, "E"), (6, "F"), (7, "G"), (8, "H"), (9, "I"), (10, "J")):
        ws.cell(pr, c_idx, f"=ABS({col_l}9-{col_l}8)")
    for c in range(1, 11):
        fmt = _FMT_INT if c in (2, 3) else (_FMT_PCT if c >= 4 else None)
        _style_data_cell(ws.cell(pr, c), 0, fmt, align="left" if c == 1 else "right", is_total=True)

    ws["A11"] = "Parity Gate Status (Abs/TLDR <= 3.0% & Refs <= 3.0%)"
    ws["A11"].font = _TOTAL_FONT
    ws["B11"] = '=IF(AND(F10<=0.03,G10<=0.03),"PASS","FAIL")'
    _style_data_cell(ws["B11"], 0, None, align="center", is_total=True)

    # Section 2: Per-Venue Train_ge713 vs Test
    ws["A13"] = "2. Per-Venue Coverage (Train_ge713 vs Test) & cited_ai_ml_ratio"
    ws["A13"].font = _SECTION_FONT
    headers_s2 = [
        "Venue",
        "Train N",
        "Train Abs %",
        "Train Abs/TLDR %",
        "Train Refs %",
        "Test N",
        "Test Abs %",
        "Test Abs/TLDR %",
        "Test Refs %",
        "Abs/TLDR Shift (Test-Train)",
        "Mean cited_ai_ml_ratio",
    ]
    _style_header_row(ws, 14, headers_s2)

    pv = dict(enr.get("per_venue", {}) or {})
    pv_tr = dict(pv.get("train_ge713", {}) or {})
    pv_te = dict(pv.get("test", {}) or {})
    ratio_by_venue = dict((enr.get("cited_ai_ml_ratio_stats", {}) or {}).get("by_venue_mean", {}) or {})

    venues = ("cav", "kr", "lics", "lpnmr")
    for idx, v in enumerate(venues):
        r = 15 + idx
        tr_v = dict(pv_tr.get(v, {}) or {})
        te_v = dict(pv_te.get(v, {}) or {})
        ws.cell(r, 1, v)
        ws.cell(r, 2, int(tr_v.get("n_all", 0)))
        ws.cell(r, 3, _pct_frac(tr_v.get("has_abstract_pct", 0.0)))
        ws.cell(r, 4, _pct_frac(tr_v.get("has_abstract_or_tldr_pct", 0.0)))
        ws.cell(r, 5, _pct_frac(tr_v.get("has_refs_pct", 0.0)))
        ws.cell(r, 6, int(te_v.get("n_all", 0)))
        ws.cell(r, 7, _pct_frac(te_v.get("has_abstract_pct", 0.0)))
        ws.cell(r, 8, _pct_frac(te_v.get("has_abstract_or_tldr_pct", 0.0)))
        ws.cell(r, 9, _pct_frac(te_v.get("has_refs_pct", 0.0)))
        ws.cell(r, 10, f"=H{r}-D{r}")
        ws.cell(r, 11, float(ratio_by_venue.get(v, 0.0)))
        for c in range(1, 12):
            fmt = (
                _FMT_INT
                if c in (2, 6)
                else (_FMT_PP if c == 10 else (_FMT_DEC if c == 11 else (_FMT_PCT if c >= 3 else None)))
            )
            _style_data_cell(ws.cell(r, c), idx, fmt, align="left" if c == 1 else "right")

    tot_r = 19
    ws.cell(tot_r, 1, "Total / Average")
    ws.cell(tot_r, 2, "=SUM(B15:B18)")
    ws.cell(tot_r, 3, "=AVERAGE(C15:C18)")
    ws.cell(tot_r, 4, "=AVERAGE(D15:D18)")
    ws.cell(tot_r, 5, "=AVERAGE(E15:E18)")
    ws.cell(tot_r, 6, "=SUM(F15:F18)")
    ws.cell(tot_r, 7, "=AVERAGE(G15:G18)")
    ws.cell(tot_r, 8, "=AVERAGE(H15:H18)")
    ws.cell(tot_r, 9, "=AVERAGE(I15:I18)")
    ws.cell(tot_r, 10, "=AVERAGE(J15:J18)")
    ws.cell(tot_r, 11, "=AVERAGE(K15:K18)")
    for c in range(1, 12):
        fmt = (
            _FMT_INT
            if c in (2, 6)
            else (_FMT_PP if c == 10 else (_FMT_DEC if c == 11 else (_FMT_PCT if c >= 3 else None)))
        )
        _style_data_cell(ws.cell(tot_r, c), 0, fmt, align="left" if c == 1 else "right", is_total=True)

    _autofit_columns(ws)


def _build_ft_encoders_tab(wb: openpyxl.Workbook, data: dict[str, Any]) -> None:
    ws = wb.create_sheet(title="FT_Encoders_L1_L2_Comparison")
    ws.views.sheetView[0].showGridLines = True

    ws["A1"] = "Session 5 Full-LLRD Multi-Task Encoders vs Session 4 SciBERT Baseline (L1 & L2)"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = "Source: configs/session5.yaml & artifacts/session5/gate5_summary.json"
    ws["A2"].font = _NOTE_FONT

    headers = [
        "Model",
        "Role",
        "Formulation",
        "L1 AUC",
        "L1 Rho",
        "L1 Cal LL",
        "L1 Mean 298",
        "L1 P10 298",
        "L2 AUC",
        "L2 Cal LL",
        "L2 Mean 298",
        "Delta L1 Mean 298 vs SciBERT",
        "Delta L2 Mean 298 vs SciBERT",
    ]
    _style_header_row(ws, 4, headers)

    lb_rows = list((data.get("gate5", {}) or {}).get("encoder_leaderboard", []) or [])
    if not lb_rows:
        s5_models = list(
            (((data.get("raw_yaml", {}) or {}).get("finetuned_encoders_s5", {}) or {}).get("models", {}) or {}).keys()
        )
        lb_rows = [{"name": "ft_scibert_coral", "role": "s4_baseline", "formulation": "pending", "l1": {}, "l2": {}}]
        for name in s5_models:
            lb_rows.append({"name": name, "role": "s5_candidate", "formulation": "pending", "l1": {}, "l2": {}})

    start_r = 5
    base_r = start_r
    for idx, row_info in enumerate(lb_rows):
        r = start_r + idx
        l1 = dict(row_info.get("l1", {}) or {})
        l2 = dict(row_info.get("l2", {}) or {})
        ws.cell(r, 1, str(row_info.get("name", "")))
        ws.cell(r, 2, str(row_info.get("role", "")))
        ws.cell(r, 3, str(row_info.get("formulation", "")))
        ws.cell(r, 4, float(l1.get("binary_auc", 0.0)))
        ws.cell(r, 5, float(l1.get("spearman_rho", 0.0)))
        ws.cell(r, 6, float(l1.get("logloss_cal", 0.0)))
        ws.cell(r, 7, float(l1.get("mean_298", 0.0)))
        ws.cell(r, 8, float(l1.get("p10_298", 0.0)))
        ws.cell(r, 9, float(l2.get("binary_auc", 0.0)))
        ws.cell(r, 10, float(l2.get("logloss_cal", 0.0)))
        ws.cell(r, 11, float(l2.get("mean_298", 0.0)))
        ws.cell(r, 12, f"=G{r}-$G${base_r}")
        ws.cell(r, 13, f"=K{r}-$K${base_r}")
        for c in range(1, 14):
            fmt = _FMT_DELTA if c in (12, 13) else (_FMT_DEC if c >= 4 else None)
            _style_data_cell(ws.cell(r, c), idx, fmt, align="left" if c <= 3 else "right")

    end_r = start_r + len(lb_rows) - 1
    tot_r = end_r + 1
    ws.cell(tot_r, 1, "Average")
    ws.cell(tot_r, 2, f'=COUNTA(A{start_r}:A{end_r})&" models"')
    ws.cell(tot_r, 3, "-")
    for c_idx, col_l in ((4, "D"), (5, "E"), (6, "F"), (7, "G"), (8, "H"), (9, "I"), (10, "J"), (11, "K"), (12, "L"), (13, "M")):
        ws.cell(tot_r, c_idx, f"=AVERAGE({col_l}{start_r}:{col_l}{end_r})")
    for c in range(1, 14):
        fmt = _FMT_DELTA if c in (12, 13) else (_FMT_DEC if c >= 4 else None)
        _style_data_cell(ws.cell(tot_r, c), 0, fmt, align="left" if c <= 3 else "right", is_total=True)

    _autofit_columns(ws)


def _build_dualview_and_citation_tab(wb: openpyxl.Workbook, data: dict[str, Any]) -> None:
    ws = wb.create_sheet(title="DualView_Emb_And_Citation_Abl")
    ws.views.sheetView[0].showGridLines = True

    ws["A1"] = "Session 5 Within-Venue Citation Overhaul & Dual-View Embedding Ablation"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = "Sources: artifacts/session5/citation_ablation.json & artifacts/session5/dual_view_ablation.json"
    ws["A2"].font = _NOTE_FONT

    # Section 1: Citation Ablation
    ws["A4"] = "1. Citation Graph Ablation (Layer 1 Repeat-0 & Layer 2 Author-GroupKFold)"
    ws["A4"].font = _SECTION_FONT
    headers_cit = [
        "Layer",
        "Variant",
        "Probe Model",
        "N Cols",
        "Binary AUC",
        "Mean 298",
        "P10 298",
        "Cal LogLoss",
        "Delta Mean 298 vs S3 LogReg",
    ]
    _style_header_row(ws, 5, headers_cit)

    cit = dict(data.get("citation_ablation", {}) or {})
    cit_rows: list[tuple[str, str, str, float, float, float, float, float]] = []
    for layer_key, layer_lbl in (("layer1_repeat0", "L1 Repeat-0"), ("layer2_author_group", "L2 Author-Group")):
        ld = dict(cit.get(layer_key, {}) or {})
        for var_key in ("session3_cit_full", "session5_wv_plus_svd8", "session5_compact_cit"):
            vd = dict(ld.get(var_key, {}) or {})
            ncols = float(vd.get("n_cols_mean", 0.0))
            for mod_key in ("logreg", "lgbm"):
                md = dict(vd.get(mod_key, {}) or {})
                if md:
                    cit_rows.append(
                        (
                            layer_lbl,
                            var_key,
                            mod_key,
                            ncols,
                            float(md.get("binary_auc", 0.0)),
                            float(md.get("mean_298", 0.0)),
                            float(md.get("p10_298", 0.0)),
                            float(md.get("logloss_cal", 0.0)),
                        )
                    )
    if not cit_rows:
        cit_rows = [("L1 Repeat-0", "session3_cit_full", "logreg", 78.0, 0.0, 0.0, 0.0, 0.0)]

    c_start = 6
    for idx, (llbl, vk, mk, nc, auc_v, m298, p10, cll) in enumerate(cit_rows):
        r = c_start + idx
        ws.cell(r, 1, llbl)
        ws.cell(r, 2, vk)
        ws.cell(r, 3, mk)
        ws.cell(r, 4, nc)
        ws.cell(r, 5, auc_v)
        ws.cell(r, 6, m298)
        ws.cell(r, 7, p10)
        ws.cell(r, 8, cll)
        ws.cell(r, 9, f"=F{r}-$F${c_start}")
        for c in range(1, 10):
            fmt = _FMT_DELTA if c == 9 else ("0.0" if c == 4 else (_FMT_DEC if c >= 5 else None))
            _style_data_cell(ws.cell(r, c), idx, fmt, align="left" if c <= 3 else "right")

    # Section 2: Dual-View Embedding Ablation
    sec2_r = c_start + len(cit_rows) + 2
    ws.cell(sec2_r, 1, "2. Dual-View Embedding Probe (view_t vs view_f vs dual_view)").font = _SECTION_FONT
    headers_dv = [
        "Layer",
        "Representation",
        "Dim",
        "Binary AUC",
        "Spearman Rho",
        "Mean 298",
        "P10 298",
        "Cal LogLoss",
        "Kept %",
        "Delta Mean 298 vs all_view_f",
    ]
    _style_header_row(ws, sec2_r + 1, headers_dv)

    dv = dict(data.get("dual_view_ablation", {}) or {})
    dv_rows: list[tuple[str, str, int, float, float, float, float, float, float]] = []
    for layer_key, layer_lbl in (("layer1_repeat0", "L1 Repeat-0"), ("layer2_author_group", "L2 Author-Group")):
        ld = dict(dv.get(layer_key, {}) or {})
        for rep_key, rep_info in ld.items():
            if not isinstance(rep_info, dict):
                continue
            met = dict(rep_info.get("metrics", {}) or {})
            if not met:
                continue
            dv_rows.append(
                (
                    layer_lbl,
                    str(rep_key),
                    int(rep_info.get("dim", 0)),
                    float(met.get("binary_auc", 0.0)),
                    float(met.get("spearman_rho", 0.0)),
                    float(met.get("mean_298", 0.0)),
                    float(met.get("p10_298", 0.0)),
                    float(met.get("logloss_cal", 0.0)),
                    _pct_frac(met.get("mean_kept_pct", 0.0)),
                )
            )
    if not dv_rows:
        dv_rows = [("L1 Repeat-0", "all_encoders__view_f", 2816, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)]

    dv_start = sec2_r + 2
    ref_row = dv_start
    for idx, row_t in enumerate(dv_rows):
        if row_t[0] == "L1 Repeat-0" and row_t[1] == "all_encoders__view_f":
            ref_row = dv_start + idx
            break

    for idx, (llbl, rep_k, dim_v, auc_v, rho_v, m298, p10, cll, kept_f) in enumerate(dv_rows):
        r = dv_start + idx
        ws.cell(r, 1, llbl)
        ws.cell(r, 2, rep_k)
        ws.cell(r, 3, dim_v)
        ws.cell(r, 4, auc_v)
        ws.cell(r, 5, rho_v)
        ws.cell(r, 6, m298)
        ws.cell(r, 7, p10)
        ws.cell(r, 8, cll)
        ws.cell(r, 9, kept_f)
        ws.cell(r, 10, f"=F{r}-$F${ref_row}")
        for c in range(1, 11):
            fmt = (
                _FMT_INT
                if c == 3
                else (_FMT_PCT if c == 9 else (_FMT_DELTA if c == 10 else (_FMT_DEC if c >= 4 else None)))
            )
            _style_data_cell(ws.cell(r, c), idx, fmt, align="left" if c <= 2 else "right")

    _autofit_columns(ws)


def _build_stage1_blend_tab(wb: openpyxl.Workbook, data: dict[str, Any]) -> None:
    ws = wb.create_sheet(title="Stage1_Blend_RiskAverse_Audit")
    ws.views.sheetView[0].showGridLines = True

    ws["A1"] = "Session 5 Stage-1 Cross-Family Blend, Strict Nested Calibration & Risk-Averse Audit"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = "Verifies calibration_source == nested_oof_raw, S5+S4 vs S4-only, and Risk-Averse (kappa*, gamma_scale*)"
    ws["A2"].font = _NOTE_FONT

    gate5 = dict(data.get("gate5", {}) or {})

    # Section 1: S5 Encoders Only (Strict Nested vs Legacy In-Sample)
    ws["A4"] = "1. Session 5 Encoders Only: Strict Nested OOF Calibration vs Legacy In-Sample"
    ws["A4"].font = _SECTION_FONT
    h1 = [
        "Mode",
        "Calibration Source",
        "Meta Strategy",
        "Kappa",
        "Gamma Scale",
        "Temperature",
        "L1 Mean 298",
        "L1 P10 298",
        "L1 Cal LL",
        "L2 Mean 298",
        "Delta Mean vs Legacy",
    ]
    _style_header_row(ws, 5, h1)

    s5_cal = dict(gate5.get("s5_encoders_only_calibration", {}) or {})
    s_nested = dict(s5_cal.get("strict_nested", {}) or {})
    s_legacy = dict(s5_cal.get("legacy_insample", {}) or {})
    for idx, (label, d, def_src) in enumerate(
        (
            ("strict_nested_calibration=True", s_nested, "nested_oof_raw"),
            ("strict_nested_calibration=False", s_legacy, "in_sample_full_raw"),
        )
    ):
        r = 6 + idx
        np_d = dict(d.get("nested_primary", {}) or {})
        l2_d = dict(d.get("layer2_primary", {}) or {})
        ws.cell(r, 1, label)
        ws.cell(r, 2, str(d.get("calibration_source", def_src)))
        ws.cell(r, 3, str(d.get("meta_strategy", "pending")))
        ws.cell(r, 4, float(d.get("q_weight_kappa", 1.0)))
        ws.cell(r, 5, float(d.get("gamma_scale", 1.0)))
        ws.cell(r, 6, float(d.get("temperature", 1.0)))
        ws.cell(r, 7, float(np_d.get("mean_298", 0.0)))
        ws.cell(r, 8, float(np_d.get("p10_298", 0.0)))
        ws.cell(r, 9, float(np_d.get("logloss_cal", 0.0)))
        ws.cell(r, 10, float(l2_d.get("mean_298", 0.0)))
        ws.cell(r, 11, f"=G{r}-$G$7")
        for c in range(1, 12):
            fmt = _FMT_DELTA if c == 11 else (_FMT_DEC if c >= 4 else None)
            _style_data_cell(ws.cell(r, c), idx, fmt, align="left" if c <= 3 else "right")

    # Section 2: Stage-1 Cross-Family Blend (S4 Panel vs S5+S4 Plug-in vs S5+S4 Risk-Averse)
    ws["A9"] = "2. Stage-1 Cross-Family Blend (4 S5 Encoders + 9 Diverse S4 Models)"
    ws["A9"].font = _SECTION_FONT
    h2 = [
        "Stage-1 Variant",
        "N Models",
        "Kappa",
        "Gamma Scale",
        "L1 Mean 298",
        "L1 P10 298",
        "L1 Cal LL",
        "L1 AUC",
        "L2 Mean 298",
        "OOF Kept %",
        "Test Kept %",
        "Test - OOF Kept Shift",
        "Delta L1 Mean vs S4 Panel",
    ]
    _style_header_row(ws, 10, h2)

    st1 = dict(gate5.get("stage1_cross_family_blend", {}) or {})
    st1_keys = (
        ("s4_panel_only", "S4 Diverse Panel Only (Strict Nested)"),
        ("s5_plus_s4_plugin", "Stage-1 S5+S4 Plug-in (1.0, 1.0)"),
        ("s5_plus_s4_risk_averse", "Stage-1 S5+S4 Risk-Averse (kappa*, gamma*)"),
    )
    for idx, (sk, lbl) in enumerate(st1_keys):
        r = 11 + idx
        d = dict(st1.get(sk, {}) or {})
        np_d = dict(d.get("nested_primary", {}) or {})
        l2_d = dict(d.get("layer2_primary", {}) or {})
        ws.cell(r, 1, lbl)
        ws.cell(r, 2, int(d.get("n_models", 0)))
        ws.cell(r, 3, float(d.get("q_weight_kappa", 1.0)))
        ws.cell(r, 4, float(d.get("gamma_scale", 1.0)))
        ws.cell(r, 5, float(np_d.get("mean_298", 0.0)))
        ws.cell(r, 6, float(np_d.get("p10_298", 0.0)))
        ws.cell(r, 7, float(np_d.get("logloss_cal", 0.0)))
        ws.cell(r, 8, float(np_d.get("binary_auc", 0.0)))
        ws.cell(r, 9, float(l2_d.get("mean_298", 0.0)))
        ws.cell(r, 10, _pct_frac(d.get("oof_kept_pct_298", np_d.get("mean_kept_pct", 0.0))))
        ws.cell(r, 11, _pct_frac(d.get("test_kept_pct", 0.0)))
        ws.cell(r, 12, f"=K{r}-J{r}")
        ws.cell(r, 13, f"=E{r}-$E$11")
        for c in range(1, 14):
            fmt = (
                _FMT_INT
                if c == 2
                else (_FMT_PCT if c in (10, 11) else (_FMT_PP if c == 12 else (_FMT_DELTA if c == 13 else (_FMT_DEC if c >= 3 else None))))
            )
            _style_data_cell(ws.cell(r, c), idx, fmt, align="left" if c == 1 else "right")

    ws["A15"] = "Mean S5 vs S4 GBDT Spearman Correlation (mu_gain)"
    ws["A15"].font = _TOTAL_FONT
    ws["B15"] = float(gate5.get("mean_s5_vs_s4_gbdt_spearman") or 0.0)
    _style_data_cell(ws["B15"], 0, _FMT_DEC, align="right", is_total=True)

    # Section 3: Risk-Averse Candidate Grid
    ws["A17"] = "3. Risk-Averse (kappa, gamma_scale) Nested Meta-CV Grid"
    ws["A17"].font = _SECTION_FONT
    h3 = ["Kappa", "Gamma Scale", "Mean 298", "P10 298", "Mean Q", "Mean R", "Kept %", "Passes Gate vs (1.0,1.0)"]
    _style_header_row(ws, 18, h3)

    ra_cands = list((st1.get("s5_plus_s4_risk_averse", {}) or {}).get("risk_aversion_candidates", []) or [])
    if not ra_cands:
        ra_cands = [{"q_weight_kappa": 1.0, "gamma_scale": 1.0, "mean_298": 0.0, "p10_298": 0.0, "mean_Q": 0.0, "mean_R": 0.0, "mean_kept_pct": 0.0}]

    g_start = 19
    base_g_row = g_start
    for idx, c_row in enumerate(ra_cands):
        if abs(float(c_row.get("q_weight_kappa", 1.0)) - 1.0) < 1e-9 and abs(float(c_row.get("gamma_scale", 1.0)) - 1.0) < 1e-9:
            base_g_row = g_start + idx
            break

    for idx, c_row in enumerate(ra_cands):
        r = g_start + idx
        ws.cell(r, 1, float(c_row.get("q_weight_kappa", 1.0)))
        ws.cell(r, 2, float(c_row.get("gamma_scale", 1.0)))
        ws.cell(r, 3, float(c_row.get("mean_298", 0.0)))
        ws.cell(r, 4, float(c_row.get("p10_298", 0.0)))
        ws.cell(r, 5, float(c_row.get("mean_Q", 0.0)))
        ws.cell(r, 6, float(c_row.get("mean_R", 0.0)))
        ws.cell(r, 7, _pct_frac(c_row.get("mean_kept_pct", 0.0)))
        ws.cell(r, 8, f'=IF(AND(C{r}>$C${base_g_row},D{r}>=$D${base_g_row}),"PASS","NO")')
        for c in range(1, 9):
            fmt = _FMT_PCT if c == 7 else (_FMT_DEC if c <= 6 else None)
            _style_data_cell(ws.cell(r, c), idx, fmt, align="center" if c == 8 else "right")

    _autofit_columns(ws)


def generate_session5_audit_workbook(
    config_path: str | Path = "configs/session5.yaml",
    output_path: Path | None = None,
    recalculate: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Build, save, and LibreOffice-recalculate the Session 5 Gate 5 4-tab audit workbook."""
    cfg_p = Path(config_path)
    if not cfg_p.is_absolute():
        cfg_p = _PROJECT_ROOT / cfg_p
    cfg = load_config(cfg_p)
    with cfg_p.open("r", encoding="utf-8") as fh:
        raw_yaml = yaml.safe_load(fh) or {}

    data = _load_gate5_inputs(cfg, raw_yaml)
    out_path = output_path or data["audit_xlsx_path"]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()
    default_ws = wb.active
    _build_enrichment_v2_tab(wb, data)
    _build_ft_encoders_tab(wb, data)
    _build_dualview_and_citation_tab(wb, data)
    _build_stage1_blend_tab(wb, data)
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
        raise RuntimeError(f"Session 5 XLSX formula audit failed: {audit_info}")
    return out_path, audit_info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Session 5 Gate 5 4-Tab Audit XLSX.")
    parser.add_argument("--config", type=str, default="configs/session5.yaml", help="YAML config path.")
    parser.add_argument("--output", type=str, default=None, help="Output .xlsx path.")
    parser.add_argument("--no-recalc", action="store_true", help="Skip LibreOffice recalculation.")
    args = parser.parse_args(argv)

    out_path, info = generate_session5_audit_workbook(
        config_path=args.config,
        output_path=Path(args.output) if args.output else None,
        recalculate=not args.no_recalc,
    )
    print(f"Saved Session 5 audit workbook: {out_path}")
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
