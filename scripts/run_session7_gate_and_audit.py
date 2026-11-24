"""Session 7 Gate 7 Audit, Quick Blend & 4-Tab Excel Audit Workbook Generator.

Reads ``configs/session7.yaml`` with zero hardcoded paths or hyperparameters:
1. Runs ``run_dual_view_clean_ablation`` (24 curated cols, inner-CV OOF fix).
2. Loads all 5 Session 7 Encoders, 4 Session 5 Encoders, 5 Session 4 Anchors,
   1 Session 5 Anchor (``ft_bge_large_full``), and the Session 6 Primary Reference.
3. Computes canonical Binary AUC (``y > 1``) overall and per subvenue
   (``lics_main``, ``cav_main``, ``kr_main``, ``lpnmr_main``) consistently across all models.
4. Evaluates Stage-1 Quick Blends under strict nested calibration
   (``calibration_source == "nested_oof_raw"``) for BOTH ``l1_simplex`` and
   ``l2_logit_stacker`` on Layer 1 and Layer 2 without overwriting Session 6 submissions.
5. Saves ``artifacts/session7/gate7_summary.json`` and builds + LibreOffice-verifies
   the 4-tab Excel workbook ``reports/tables/session7_deep_enrichment_and_encoders_audit.xlsx``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import openpyxl
import pandas as pd
import yaml
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from sklearn.metrics import roc_auc_score

from src.features.doi_forensics import build_doi_forensic_features
from src.features.dual_view_clean import run_dual_view_clean_ablation
from src.models.base import ModelResult, load_model_result
from src.models.deberta_encoders import load_session7_encoder_extras
from src.optimization.blending import (
    DirichletSimplexBlender,
    _normalize_probs,
    evaluate_layer2_ensemble,
    evaluate_nested_meta_cv,
)
from src.optimization.postprocess import compute_train_test_prior_shift_audit
from src.utils.config import ProjectConfig, load_config
from src.utils.io_cleaner import clean_dataframe, load_raw_datasets

_LOGGER = logging.getLogger(__name__)

_SUBVENUE_ORDER: tuple[str, ...] = ("lics_main", "cav_main", "kr_main", "lpnmr_main")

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
_FMT_DEC1 = "#,##0.0"
_FMT_DELTA = "+0.0000;-0.0000;0.0000"
_FMT_DELTA5 = "+0.00000;-0.00000;0.00000"

_EXCEL_ERRORS = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "Err:")


def _load_yaml(cfg: ProjectConfig, config_path: Path | None = None) -> dict[str, Any]:
    target = config_path or (cfg.project_root / "configs" / "session7.yaml")
    if not target.exists():
        raise FileNotFoundError(f"Session 7 config YAML not found: {target}")
    with target.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in {target}, got {type(raw)}")
    return raw


def _resolve_path(cfg: ProjectConfig, raw: dict[str, Any], key: str, default_rel: str) -> Path:
    paths_cfg = dict(raw.get("paths", {}) or {})
    val = raw.get(key, paths_cfg.get(key, default_rel))
    p = Path(str(val))
    return p if p.is_absolute() else (cfg.project_root / p)


def _read_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _load_inputs(
    cfg: ProjectConfig,
    raw: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    s1_dir = _resolve_path(cfg, raw, "artifacts_dir", "artifacts/session1")
    id_thresh = int(raw.get("id_threshold", 713))

    tr_p = s1_dir / "train_clean.parquet"
    te_p = s1_dir / "test_clean.parquet"
    if tr_p.exists() and te_p.exists():
        train_df = pd.read_parquet(tr_p)
        test_df = pd.read_parquet(te_p)
    else:
        raw_tr, raw_te, _ = load_raw_datasets(cfg)
        train_df = clean_dataframe(raw_tr, is_train=True, id_threshold=id_thresh)
        test_df = clean_dataframe(raw_te, is_train=False, id_threshold=id_thresh)

    dtr_p = s1_dir / "doi_forensics_train.parquet"
    dte_p = s1_dir / "doi_forensics_test.parquet"
    if dtr_p.exists() and dte_p.exists():
        doi_tr = pd.read_parquet(dtr_p)
        doi_te = pd.read_parquet(dte_p)
    else:
        doi_tr, doi_te = build_doi_forensic_features(train_df, test_df, cfg)

    ge_mask = train_df["id"].to_numpy(dtype=np.int64) >= id_thresh
    ids_ge = train_df.loc[ge_mask, "id"].to_numpy(dtype=np.int64)
    y_ge = train_df.loc[ge_mask, "Label"].to_numpy(dtype=np.int64)
    fzm_ge = train_df.loc[ge_mask, "is_non_paper_header"].to_numpy(dtype=bool)
    venues_ge = train_df.loc[ge_mask, "venue"].fillna("unknown").astype(str).to_numpy()
    subvenues_ge = doi_tr.loc[ge_mask, "sub_venue"].fillna("unknown").astype(str).to_numpy()
    fzm_test = test_df["is_non_paper_header"].to_numpy(dtype=bool)
    return train_df, test_df, doi_tr, ge_mask, ids_ge, y_ge, fzm_ge, venues_ge, subvenues_ge, fzm_test


def _slice_ge_result(res: ModelResult, ge_mask: np.ndarray) -> ModelResult:
    def _sl(arr: np.ndarray) -> np.ndarray:
        return arr[ge_mask] if arr.shape[0] == len(ge_mask) else arr

    return ModelResult(
        name=res.name,
        family=res.family,
        formulation=res.formulation,
        oof_probs_l1=_sl(res.oof_probs_l1),
        oof_p_worth_l1=_sl(res.oof_p_worth_l1),
        oof_mu_gain_l1=_sl(res.oof_mu_gain_l1),
        test_probs_l1=res.test_probs_l1,
        test_p_worth_l1=res.test_p_worth_l1,
        test_mu_gain_l1=res.test_mu_gain_l1,
        oof_probs_l2=_sl(res.oof_probs_l2),
        oof_p_worth_l2=_sl(res.oof_p_worth_l2),
        oof_mu_gain_l2=_sl(res.oof_mu_gain_l2),
        metrics_l1=res.metrics_l1,
        metrics_l2=res.metrics_l2,
        wall_seconds=res.wall_seconds,
        peak_rss_mb=res.peak_rss_mb,
        params=res.params,
    )


def _load_model_with_fallback(
    name: str, primary_dir: Path, fallback_dir: Path | None = None
) -> ModelResult:
    for d in (primary_dir, fallback_dir):
        if d is not None and (d / f"{name}.json").exists() and (d / f"{name}.npz").exists():
            return load_model_result(name, d)
    raise FileNotFoundError(f"Could not find model '{name}' in {primary_dir} or {fallback_dir}")


def compute_canonical_binary_aucs(
    y_ge: np.ndarray,
    p_worth_scores: np.ndarray,
    sub_venues_ge: np.ndarray,
) -> dict[str, float]:
    """Compute canonical Binary AUC (y > 1) overall and per subvenue."""
    y_bin = (np.asarray(y_ge, dtype=np.int64) > 1).astype(np.int64)
    p_arr = np.clip(np.asarray(p_worth_scores, dtype=np.float64), 0.0, 1.0)
    out: dict[str, float] = {
        "overall": float(roc_auc_score(y_bin, p_arr)) if len(np.unique(y_bin)) > 1 else 0.5
    }
    sv_arr = np.asarray(sub_venues_ge, dtype=str)
    for sv in _SUBVENUE_ORDER:
        mask = sv_arr == sv
        if int(np.sum(mask)) > 1 and len(np.unique(y_bin[mask])) > 1:
            out[sv] = float(roc_auc_score(y_bin[mask], p_arr[mask]))
        else:
            out[sv] = 0.5
    return out


def _predict_test_from_meta(
    meta: dict[str, Any],
    panel_results: list[ModelResult],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    blender = DirichletSimplexBlender()
    te_probs_list = [_normalize_probs(r.test_probs_l1) for r in panel_results]
    te_p_list = [np.clip(np.asarray(r.test_p_worth_l1, dtype=np.float64), 0.0, 1.0) for r in panel_results]
    te_mu_list = [np.clip(np.asarray(r.test_mu_gain_l1, dtype=np.float64), 0.0, 1.0) for r in panel_results]

    sx_probs = blender.blend_probs(te_probs_list, weights=meta["weights_probs_vec"])
    sx_p, sx_mu = blender.blend_channels(
        te_p_list,
        te_mu_list,
        weights_p=meta["weights_p_vec"],
        weights_mu=meta["weights_mu_vec"],
    )
    strat = str(meta.get("meta_strategy", "l1_simplex"))
    stacker = meta.get("logit_stacker")
    if stacker is not None and strat != "l1_simplex":
        stk_p5, stk_pw, stk_mu = stacker.predict(te_probs_list, te_p_list, te_mu_list)
        if strat == "l2_logit_stacker":
            return stk_p5, stk_pw, stk_mu
        return (
            _normalize_probs(0.5 * sx_probs + 0.5 * stk_p5),
            0.5 * sx_p + 0.5 * stk_pw,
            0.5 * sx_mu + 0.5 * stk_mu,
        )
    return sx_probs, sx_p, sx_mu


def _evaluate_strategy_variant(
    *,
    strategy_name: str,
    panel_results: list[ModelResult],
    ids_ge: np.ndarray,
    y_ge: np.ndarray,
    fzm_ge: np.ndarray,
    subvenues_ge: np.ndarray,
    train_ge_df: pd.DataFrame,
    test_df: pd.DataFrame,
    fzm_test: np.ndarray,
    common_kwargs: dict[str, Any],
    n_trials: int,
    seed: int,
    target_eval_n: int,
) -> dict[str, Any]:
    meta = evaluate_nested_meta_cv(
        **common_kwargs,
        results=panel_results,
        allowed_strategies=(strategy_name,),
    )
    if str(meta.get("calibration_source")) != "nested_oof_raw":
        raise AssertionError(
            f"Expected strict calibration_source=='nested_oof_raw', got {meta.get('calibration_source')}"
        )

    l2_metrics = evaluate_layer2_ensemble(
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=fzm_ge,
        results=panel_results,
        weights_probs=meta["weights_probs_vec"],
        weights_p=meta["weights_p_vec"],
        weights_mu=meta["weights_mu_vec"],
        temperature=meta["temperature"],
        use_overrides=meta["use_overrides"],
        n_trials=n_trials,
        seed=seed,
        target_eval_n=target_eval_n,
        postprocessor=meta["post_primary"],
        meta_strategy=meta["meta_strategy"],
        logit_stacker=meta["logit_stacker"],
    )

    post_prim = meta["post_primary"]
    use_ovr = bool(meta.get("use_overrides", True))
    preds = meta["predictions"]

    oof_p_eval = (
        preds["nested_oof_p_ovr"]
        if use_ovr
        else np.clip(1.0 - preds["nested_oof_probs_cal"][:, 0], 0.0, 1.0)
    )
    subvenue_auc_l1 = compute_canonical_binary_aucs(y_ge, oof_p_eval, subvenues_ge)

    oof_prios = post_prim.transform(
        preds["nested_oof_probs_raw"],
        p_worth_override=preds["nested_oof_p_ovr_raw"] if use_ovr else None,
        mu_gain_override=preds["nested_oof_mu_ovr_raw"] if use_ovr else None,
        force_zero_mask=fzm_ge,
    )
    te_probs_raw, te_p_raw, te_mu_raw = _predict_test_from_meta(meta, panel_results)
    test_prios = post_prim.transform(
        te_probs_raw,
        p_worth_override=te_p_raw if use_ovr else None,
        mu_gain_override=te_mu_raw if use_ovr else None,
        force_zero_mask=fzm_test,
    )
    te_p_cal = (
        post_prim.calibrate_p_worth(te_p_raw)
        if use_ovr
        else np.clip(1.0 - te_probs_raw[:, 0], 0.0, 1.0)
    )
    prior_shift_df = compute_train_test_prior_shift_audit(
        train_ge_df=train_ge_df,
        test_df=test_df,
        oof_p_worth=oof_p_eval,
        test_p_worth=te_p_cal,
        oof_prios=oof_prios,
        test_prios=test_prios,
    )

    return {
        "meta_strategy": meta["meta_strategy"],
        "calibration_source": meta["calibration_source"],
        "strict_nested_calibration": bool(meta["strict_nested_calibration"]),
        "winning_channel_mode": meta["winning_channel_mode"],
        "temperature": float(meta["temperature"]),
        "q_weight_kappa": float(meta["q_weight_kappa"]),
        "gamma_scale": float(meta["gamma_scale"]),
        "weights_probs": meta["weights_probs"],
        "weights_p": meta["weights_p"],
        "weights_mu": meta["weights_mu"],
        "nested_primary": meta["nested_primary"],
        "nested_hedge": meta["nested_hedge"],
        "layer2_primary": l2_metrics,
        "subvenue_auc_l1": subvenue_auc_l1,
        "oof_kept_pct_298": float(meta["nested_primary"]["mean_kept_pct"]),
        "test_kept_pct": float(100.0 * np.mean(test_prios > 0.0)),
        "test_n_kept": int(np.sum(test_prios > 0.0)),
        "prior_shift_audit": prior_shift_df.to_dict(orient="records"),
    }


def _evaluate_pool(
    *,
    pool_name: str,
    panel_results: list[ModelResult],
    ids_ge: np.ndarray,
    y_ge: np.ndarray,
    fzm_ge: np.ndarray,
    subvenues_ge: np.ndarray,
    train_ge_df: pd.DataFrame,
    test_df: pd.DataFrame,
    fzm_test: np.ndarray,
    common_kwargs: dict[str, Any],
    n_trials: int,
    seed: int,
    target_eval_n: int,
) -> dict[str, Any]:
    l1_res = _evaluate_strategy_variant(
        strategy_name="l1_simplex",
        panel_results=panel_results,
        ids_ge=ids_ge,
        y_ge=y_ge,
        fzm_ge=fzm_ge,
        subvenues_ge=subvenues_ge,
        train_ge_df=train_ge_df,
        test_df=test_df,
        fzm_test=fzm_test,
        common_kwargs=common_kwargs,
        n_trials=n_trials,
        seed=seed,
        target_eval_n=target_eval_n,
    )
    l2_res = _evaluate_strategy_variant(
        strategy_name="l2_logit_stacker",
        panel_results=panel_results,
        ids_ge=ids_ge,
        y_ge=y_ge,
        fzm_ge=fzm_ge,
        subvenues_ge=subvenues_ge,
        train_ge_df=train_ge_df,
        test_df=test_df,
        fzm_test=fzm_test,
        common_kwargs=common_kwargs,
        n_trials=n_trials,
        seed=seed,
        target_eval_n=target_eval_n,
    )

    l1_m = l1_res["nested_primary"]
    l2_m = l2_res["nested_primary"]
    beats_l1 = (
        float(l2_m["mean_298"]) > float(l1_m["mean_298"])
        and float(l2_m["p10_298"]) >= float(l1_m["p10_298"])
        and float(l2_m["logloss_cal"]) <= float(l1_m["logloss_cal"])
    )
    selected = l2_res if beats_l1 else l1_res
    return {
        "pool_name": pool_name,
        "n_models": len(panel_results),
        "model_names": [r.name for r in panel_results],
        "l1_simplex": l1_res,
        "l2_logit_stacker": l2_res,
        "selected_strategy": selected["meta_strategy"],
        "selected": selected,
    }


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
        with tempfile.TemporaryDirectory(prefix="xlsx_recalc_s7_") as tmp_dir:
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


def _pct_frac(val: Any) -> float:
    f = float(val) if val is not None else 0.0
    return f / 100.0 if f > 1.0 else f


def _build_tab1_coverage_parity(wb: openpyxl.Workbook, v3_audit: dict[str, Any]) -> None:
    ws = wb.create_sheet("Coverage_Parity_v3")
    ws.views.sheetView[0].showGridLines = True

    ws["A1"] = "Session 7 Deep Enrichment v3 — Source A/B/C Coverage & Parity Gate"
    ws["A1"].font = _TITLE_FONT
    max_diff_frac = float(v3_audit.get("parity_max_diff_pct", 4.0)) / 100.0
    ws["A2"] = (
        f"Source: deep_enrichment_v3_audit.json | total_rows={v3_audit.get('total_rows', 3090)} | "
        f"parity_max_diff={v3_audit.get('parity_max_diff_pct', 4.0)}% | parity_gate_passed={v3_audit.get('parity_gate_passed')}"
    )
    ws["A2"].font = _NOTE_FONT

    ws["A4"] = "1A. Overall Coverage Parity Gate (train_ge713 vs test, <= 4.00% Threshold)"
    ws["A4"].font = _SECTION_FONT

    _style_header_row(
        ws,
        5,
        ["Signal (Source A/B/C)", "Train (id >= 713)", "Train (id < 713)", "Test (596)", "Abs Diff (ge713 vs Test)", "Gate (<= 4%)"],
    )

    cov_overall = dict((v3_audit.get("parity_coverage", {}) or {}).get("overall", {}) or {})
    signals = [
        ("has_cited_venues", "Source A1: Cited Venues (has_cited_venues)"),
        ("has_citing_venues", "Source A2: Citing Venues (has_citing_venues)"),
        ("has_author_profile", "Source B: Author Profile (has_author_profile)"),
        ("has_oa_intro", "Source C: OA Intro (has_oa_intro)"),
        ("has_abstract_v3", "Source C: Abstract v3 (has_abstract_v3)"),
    ]
    for idx, (key, label) in enumerate(signals):
        r = 6 + idx
        row = dict(cov_overall.get(key, {}) or {})
        ws.cell(r, 1, label)
        ws.cell(r, 2, _pct_frac(row.get("train_ge713", 0.0)))
        ws.cell(r, 3, _pct_frac(row.get("train_lt713", 0.0)))
        ws.cell(r, 4, _pct_frac(row.get("test", 0.0)))
        ws.cell(r, 5, f"=ABS(B{r}-D{r})")
        ws.cell(r, 6, f'=IF(E{r}<={max_diff_frac:.4f},"PASS","FAIL")')
        for c_i, fmt in enumerate((None, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT, None), start=1):
            _style_data_cell(
                ws.cell(r, c_i),
                idx,
                fmt,
                align="left" if c_i == 1 else ("center" if c_i == 6 else "right"),
                highlight=(key in ("has_abstract_v3", "has_author_profile")),
            )

    r_sec2 = 13
    ws.cell(r_sec2, 1, "1B. Per-Venue Source A/B/C Coverage Breakdown (cav, kr, lics, lpnmr, iclp)").font = _SECTION_FONT
    r_hdr2 = r_sec2 + 1
    _style_header_row(
        ws,
        r_hdr2,
        [
            "Venue",
            "Split",
            "N Papers",
            "has_cited_venues",
            "has_citing_venues",
            "has_author_profile",
            "has_oa_intro",
            "has_abstract_v3",
        ],
    )

    by_venue = dict((v3_audit.get("parity_coverage", {}) or {}).get("by_venue", {}) or {})
    r_cur = r_hdr2 + 1
    row_off = 0
    for venue in ("cav", "kr", "lics", "lpnmr", "iclp"):
        for split_key, split_lbl in (
            ("train_ge713", "Train (id >= 713)"),
            ("train_all", "Train (All 2494)"),
            ("test", "Test (596)"),
        ):
            v_dict = dict((by_venue.get(split_key, {}) or {}).get(venue, {}) or {})
            if not v_dict:
                continue
            ws.cell(r_cur, 1, venue)
            ws.cell(r_cur, 2, split_lbl)
            ws.cell(r_cur, 3, int(v_dict.get("n", 0)))
            ws.cell(r_cur, 4, _pct_frac(v_dict.get("has_cited_venues_pct", 0.0)))
            ws.cell(r_cur, 5, _pct_frac(v_dict.get("has_citing_venues_pct", 0.0)))
            ws.cell(r_cur, 6, _pct_frac(v_dict.get("has_author_profile_pct", 0.0)))
            ws.cell(r_cur, 7, _pct_frac(v_dict.get("has_oa_intro_pct", 0.0)))
            ws.cell(r_cur, 8, _pct_frac(v_dict.get("has_abstract_v3_pct", 0.0)))
            for c_i, fmt in enumerate(
                (None, None, _FMT_INT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT, _FMT_PCT),
                start=1,
            ):
                _style_data_cell(ws.cell(r_cur, c_i), row_off, fmt, align="left" if c_i <= 2 else "right")
            r_cur += 1
            row_off += 1

    _autofit_columns(ws)


def _build_tab2_univariate_auc(wb: openpyxl.Workbook, v3_audit: dict[str, Any]) -> None:
    ws = wb.create_sheet("Univariate_AUC_Slices")
    ws.views.sheetView[0].showGridLines = True

    ws["A1"] = "Session 7 Deep Enrichment v3 — Univariate Binary AUC (y > 1) Across Venue Slices"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = "Evaluated on id >= 713 (N=1,781) using deep_scholarly_v3.parquet Source A/B/C signals."
    ws["A2"].font = _NOTE_FONT

    ws["A4"] = "2A. Univariate Binary AUC by Venue Slice"
    ws["A4"].font = _SECTION_FONT

    _style_header_row(
        ws,
        5,
        [
            "Feature (Source A/B/C)",
            "all_ge713",
            "lics_main",
            "cav_main",
            "kr_main",
            "lpnmr_main",
            "Max Slice AUC",
            "Mean Subvenue AUC",
            "Lift vs 0.50 (All)",
        ],
    )

    u_auc = dict(v3_audit.get("univariate_auc_ge713", {}) or {})
    all_feats = dict(u_auc.get("all_ge713", {}) or {})
    sorted_feats = sorted(all_feats.keys(), key=lambda f: -abs(float(all_feats[f]) - 0.5))

    for idx, feat in enumerate(sorted_feats):
        r = 6 + idx
        ws.cell(r, 1, feat)
        ws.cell(r, 2, float((u_auc.get("all_ge713", {}) or {}).get(feat, 0.5)))
        ws.cell(r, 3, float((u_auc.get("lics_main", {}) or {}).get(feat, 0.5)))
        ws.cell(r, 4, float((u_auc.get("cav_main", {}) or {}).get(feat, 0.5)))
        ws.cell(r, 5, float((u_auc.get("kr_main", {}) or {}).get(feat, 0.5)))
        ws.cell(r, 6, float((u_auc.get("lpnmr_main", {}) or {}).get(feat, 0.5)))
        ws.cell(r, 7, f"=MAX(B{r}:F{r})")
        ws.cell(r, 8, f"=AVERAGE(C{r}:F{r})")
        ws.cell(r, 9, f"=B{r}-0.5")
        hi = float(all_feats[feat]) >= 0.60
        for c_i, fmt in enumerate(
            (None, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DELTA),
            start=1,
        ):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i == 1 else "right", highlight=hi)

    r_sum = 6 + len(sorted_feats)
    ws.cell(r_sum, 1, "Summary Max / Average Across Features")
    for c_i in range(2, 9):
        col_let = get_column_letter(c_i)
        ws.cell(r_sum, c_i, f"=MAX({col_let}6:{col_let}{r_sum-1})")
    ws.cell(r_sum, 9, f"=AVERAGE(I6:I{r_sum-1})")
    for c_i, fmt in enumerate(
        (None, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DELTA),
        start=1,
    ):
        _style_data_cell(ws.cell(r_sum, c_i), 0, fmt, align="left" if c_i == 1 else "right", is_total=True)

    _autofit_columns(ws)


def _build_tab3_encoder_leaderboard(wb: openpyxl.Workbook, gate7: dict[str, Any]) -> None:
    ws = wb.create_sheet("Encoder_v3_vs_S5_Leaderboard")
    ws.views.sheetView[0].showGridLines = True

    ws["A1"] = "Session 7 Full-2494 Encoders vs Session 5 Full-LLRD Encoders Leaderboard"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = (
        "All AUCs computed on id >= 713 (N=1,781) using canonical Binary AUC (y > 1). "
        "Delta formulas dynamically reference S5 ft_bge_large_full & ft_deberta_v3_large_full."
    )
    ws["A2"].font = _NOTE_FONT

    ws["A4"] = "3A. Multi-Session Non-LLM Encoder Leaderboard (<= 568M params)"
    ws["A4"].font = _SECTION_FONT

    headers = [
        "Model Name",
        "Session",
        "Prompt / MaxLen",
        "L1 Mean 298",
        "L1 P10 298",
        "L1 Binary AUC",
        "L1 Spearman Rho",
        "L1 Cal LogLoss",
        "L2 Mean 298",
        "L2 Binary AUC",
        "lics_main AUC",
        "cav_main AUC",
        "VRAM MB",
        "Wall s",
        "2494-OOF",
        "Delta L1 298 vs S5 BGE",
        "Delta AUC vs S5 BGE",
        "Delta L1 298 vs S5 DeBERTa-L",
        "Delta AUC vs S5 DeBERTa-L",
        "Forensic Note",
    ]
    _style_header_row(ws, 5, headers)

    rows = list(gate7.get("encoder_leaderboard_s7", []) or []) + list(
        gate7.get("encoder_leaderboard_s5", []) or []
    )
    r_start = 6
    row_by_name = {row["name"]: r_start + i for i, row in enumerate(rows)}
    r_s5_bge = row_by_name["ft_bge_large_full"]
    r_s5_deb = row_by_name["ft_deberta_v3_large_full"]

    for idx, row in enumerate(rows):
        r = r_start + idx
        l1 = dict(row.get("l1", {}) or {})
        l2 = dict(row.get("l2", {}) or {})
        sv = dict(row.get("subvenue_auc_l1", {}) or {})

        ws.cell(r, 1, str(row.get("name", "")))
        ws.cell(r, 2, str(row.get("session", "")))
        ws.cell(r, 3, f"{row.get('prompt_mode', '-')}/{row.get('max_length', '-')}")
        ws.cell(r, 4, float(l1.get("mean_298", 0.0)))
        ws.cell(r, 5, float(l1.get("p10_298", 0.0)))
        ws.cell(r, 6, float(l1.get("binary_auc", 0.0)))
        ws.cell(r, 7, float(l1.get("spearman_rho", 0.0)))
        ws.cell(r, 8, float(l1.get("logloss_cal", 0.0)))
        ws.cell(r, 9, float(l2.get("mean_298", 0.0)))
        ws.cell(r, 10, float(l2.get("binary_auc", 0.0)))
        ws.cell(r, 11, float(sv.get("lics_main", 0.0)))
        ws.cell(r, 12, float(sv.get("cav_main", 0.0)))
        ws.cell(r, 13, float(row.get("peak_vram_mb", 0.0)))
        ws.cell(r, 14, float(row.get("wall_seconds", 0.0)))
        ws.cell(r, 15, "YES" if row.get("has_all2494_oof") else "NO")
        ws.cell(r, 16, f"=D{r}-$D${r_s5_bge}")
        ws.cell(r, 17, f"=F{r}-$F${r_s5_bge}")
        ws.cell(r, 18, f"=D{r}-$D${r_s5_deb}")
        ws.cell(r, 19, f"=F{r}-$F${r_s5_deb}")
        ws.cell(r, 20, str(row.get("forensic_note", "")))

        fmts = (
            None, None, None, _FMT_DEC5, _FMT_DEC5, _FMT_DEC, _FMT_DEC, _FMT_DEC,
            _FMT_DEC5, _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC1, _FMT_DEC1, None,
            _FMT_DELTA5, _FMT_DELTA, _FMT_DELTA5, _FMT_DELTA, None,
        )
        hi = row.get("session") == "S7" and float(l1.get("mean_298", 0.0)) >= 0.610
        for c_i, fmt in enumerate(fmts, start=1):
            align = "left" if c_i in (1, 2, 3, 20) else ("center" if c_i == 15 else "right")
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align=align, highlight=hi)

    _autofit_columns(ws, max_width=52)


def _build_tab4_quick_blend_and_dv(wb: openpyxl.Workbook, gate7: dict[str, Any]) -> None:
    ws = wb.create_sheet("Quick_Blend_And_Clean_DV")
    ws.views.sheetView[0].showGridLines = True

    ws["A1"] = "Session 7 Clean Dual-View Fix & Stage-1 Quick Blends vs S6 Primary Reference"
    ws["A1"].font = _TITLE_FONT
    ws["A2"] = (
        "Section A audits the 24-col inner-CV OOF Dual-View fix vs S5 141-col leaky block. "
        "Section B evaluates strict nested Stage-1 quick blends without overwriting S6 submissions."
    )
    ws["A2"].font = _NOTE_FONT

    # Section A: Clean Dual-View vs S5 141cols
    ws["A4"] = "4A. Dual-View Clean Probe (24 Cols) vs Session 5 Buggy OOF Block (141 Cols)"
    ws["A4"].font = _SECTION_FONT
    _style_header_row(
        ws,
        5,
        [
            "Representation",
            "Cols",
            "L1 Mean 298",
            "L1 P10 298",
            "L1 Binary AUC",
            "L1 Spearman Rho",
            "L1 Raw LogLoss",
            "L1 Cal LogLoss",
            "L1 Temperature",
            "L2 Mean 298",
            "L2 Cal LogLoss",
            "Delta L1 298 vs S5",
            "Delta Cal LL vs S5",
        ],
    )

    dv = dict(gate7.get("dual_view_clean", {}) or {})
    dv_l1 = dict((dv.get("layer1_repeat0", {}) or {}).get("metrics", {}) or {})
    dv_l2 = dict((dv.get("layer2_author_group", {}) or {}).get("metrics", {}) or {})
    s5_ref = dict(dv.get("session5_buggy_reference", {}) or {})
    s5_l1 = dict((s5_ref.get("l1", {}) or {}).get("metrics", {}) or {})
    s5_l2 = dict((s5_ref.get("l2", {}) or {}).get("metrics", {}) or {})

    r_s5_dv = 6
    r_s7_dv = 7
    dv_rows = [
        ("S5 dual_view_oof_block_141cols (In-Sample Leak)", 141, s5_l1, s5_l2, False),
        ("S7 dual_view_clean (Inner-CV OOF + L2 Reg)", int(dv.get("n_cols", 24)), dv_l1, dv_l2, True),
    ]
    for idx, (lbl, ncols, m1, m2, hi) in enumerate(dv_rows):
        r = 6 + idx
        ws.cell(r, 1, lbl)
        ws.cell(r, 2, ncols)
        ws.cell(r, 3, float(m1.get("mean_298", 0.0)))
        ws.cell(r, 4, float(m1.get("p10_298", 0.0)))
        ws.cell(r, 5, float(m1.get("binary_auc", 0.0)))
        ws.cell(r, 6, float(m1.get("spearman_rho", 0.0)))
        ws.cell(r, 7, float(m1.get("logloss_raw", 0.0)))
        ws.cell(r, 8, float(m1.get("logloss_cal", 0.0)))
        ws.cell(r, 9, float(m1.get("temperature", 0.0)))
        ws.cell(r, 10, float(m2.get("mean_298", 0.0)))
        ws.cell(r, 11, float(m2.get("logloss_cal", 0.0)))
        ws.cell(r, 12, f"=C{r}-$C${r_s5_dv}")
        ws.cell(r, 13, f"=H{r}-$H${r_s5_dv}")
        fmts = (
            None, _FMT_INT, _FMT_DEC5, _FMT_DEC5, _FMT_DEC, _FMT_DEC,
            _FMT_DEC, _FMT_DEC, _FMT_DEC, _FMT_DEC5, _FMT_DEC, _FMT_DELTA5, _FMT_DELTA,
        )
        for c_i, fmt in enumerate(fmts, start=1):
            _style_data_cell(ws.cell(r, c_i), idx, fmt, align="left" if c_i == 1 else "right", highlight=hi)

    # Section B: Quick Blends vs S6 Primary Reference
    ws["A10"] = "4B. Stage-1 Quick Blends (Strict Nested Calibration) vs Session 6 Primary Reference"
    ws["A10"].font = _SECTION_FONT
    _style_header_row(
        ws,
        11,
        [
            "Pool / Variant",
            "Meta Strategy",
            "N Models",
            "Cal Source",
            "L1 Mean 298",
            "L1 P10 298",
            "L1 Binary AUC",
            "lics_main AUC",
            "cav_main AUC",
            "L1 Cal LogLoss",
            "L2 Mean 298",
            "Test Kept %",
            "Delta L1 298 vs S6",
            "Delta AUC vs S6",
            "Delta lics vs S6",
            "Delta cav vs S6",
        ],
    )

    qb = dict(gate7.get("quick_blends", {}) or {})
    pools = dict(qb.get("pools", {}) or {})
    s6_ref = dict(gate7.get("s6_primary_reference", {}) or {})
    s6_sv = dict(s6_ref.get("subvenue_auc", {}) or {})

    blend_entries: list[tuple[str, str, int, str, dict[str, Any], dict[str, Any], dict[str, Any], float, bool, bool]] = []
    for pool_name, pdata in pools.items():
        n_mod = int(pdata.get("n_models", 0))
        sel_strat = str(pdata.get("selected_strategy", ""))
        for strat_key in ("l1_simplex", "l2_logit_stacker"):
            st = dict(pdata.get(strat_key, {}) or {})
            if not st:
                continue
            l1m = dict(st.get("nested_primary", {}) or {})
            l2m = dict(st.get("layer2_primary", {}) or {})
            sv = dict(st.get("subvenue_auc_l1", {}) or {})
            is_sel = (strat_key == sel_strat) and (pool_name == "S7_quick_blend_best_subset")
            blend_entries.append(
                (
                    f"{pool_name}",
                    f"{strat_key}{'*' if strat_key == sel_strat else ''}",
                    n_mod,
                    str(st.get("calibration_source", "nested_oof_raw")),
                    l1m,
                    l2m,
                    sv,
                    _pct_frac(st.get("test_kept_pct", 0.0)),
                    is_sel,
                    False,
                )
            )

    r_s6 = 12 + len(blend_entries)
    blend_entries.append(
        (
            "S6_primary_reference (Stage-2 Final)",
            "l2_logit_stacker",
            17,
            "nested_oof_raw",
            s6_ref,
            {"mean_298": float(s6_ref.get("l2_mean_298", 0.0))},
            s6_sv,
            _pct_frac(s6_ref.get("test_kept_pct", 0.0)),
            False,
            True,
        )
    )

    for idx, (pname, strat, nmod, csrc, l1m, l2m, sv, tk_frac, hi, is_tot) in enumerate(blend_entries):
        r = 12 + idx
        ws.cell(r, 1, pname)
        ws.cell(r, 2, strat)
        ws.cell(r, 3, nmod)
        ws.cell(r, 4, csrc)
        ws.cell(r, 5, float(l1m.get("mean_298", 0.0)))
        ws.cell(r, 6, float(l1m.get("p10_298", 0.0)))
        ws.cell(r, 7, float(l1m.get("binary_auc", 0.0)))
        ws.cell(r, 8, float(sv.get("lics_main", 0.0)))
        ws.cell(r, 9, float(sv.get("cav_main", 0.0)))
        ws.cell(r, 10, float(l1m.get("logloss_cal", 0.0)))
        ws.cell(r, 11, float(l2m.get("mean_298", 0.0)))
        ws.cell(r, 12, tk_frac)
        ws.cell(r, 13, f"=E{r}-$E${r_s6}")
        ws.cell(r, 14, f"=G{r}-$G${r_s6}")
        ws.cell(r, 15, f"=H{r}-$H${r_s6}")
        ws.cell(r, 16, f"=I{r}-$I${r_s6}")

        fmts = (
            None, None, _FMT_INT, None, _FMT_DEC5, _FMT_DEC5, _FMT_DEC, _FMT_DEC,
            _FMT_DEC, _FMT_DEC, _FMT_DEC5, _FMT_PCT, _FMT_DELTA5, _FMT_DELTA, _FMT_DELTA, _FMT_DELTA,
        )
        for c_i, fmt in enumerate(fmts, start=1):
            _style_data_cell(
                ws.cell(r, c_i),
                idx,
                fmt,
                align="left" if c_i in (1, 2, 4) else "right",
                is_total=is_tot,
                highlight=hi,
            )

    _autofit_columns(ws)


def generate_session7_audit_workbook(
    gate7: dict[str, Any],
    v3_audit: dict[str, Any],
    out_path: Path,
    recalculate: bool = True,
) -> dict[str, Any]:
    """Build, save, and LibreOffice-verify the 4-tab Session 7 Excel workbook."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    default_ws = wb.active
    _build_tab1_coverage_parity(wb, v3_audit)
    _build_tab2_univariate_auc(wb, v3_audit)
    _build_tab3_encoder_leaderboard(wb, gate7)
    _build_tab4_quick_blend_and_dv(wb, gate7)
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
        raise RuntimeError(f"Session 7 XLSX formula audit failed: {audit_info}")
    return audit_info


def run_session7_gate_and_audit(
    config_path: str | Path = "configs/session7.yaml",
    output_path: str | Path | None = None,
    recalculate_xlsx: bool = True,
) -> dict[str, Any]:
    """Execute Session 7 Gate 7 audit, clean dual-view, quick blends, and 4-tab XLSX."""
    cfg_p = Path(config_path)
    if not cfg_p.is_absolute():
        cfg_p = _PROJECT_ROOT / cfg_p
    cfg = load_config(cfg_p)
    raw = _load_yaml(cfg, cfg_p)

    artifacts_s7_dir = _resolve_path(cfg, raw, "artifacts_s7_dir", "artifacts/session7")
    artifacts_s6_dir = _resolve_path(cfg, raw, "artifacts_s6_dir", "artifacts/session6")
    models_s7_dir = _resolve_path(cfg, raw, "models_s7_dir", "artifacts/session7/models")
    models_s5_dir = _resolve_path(cfg, raw, "models_s5_dir", "artifacts/session5/models")
    models_s4_dir = _resolve_path(cfg, raw, "models_s4_dir", "artifacts/session4/models")
    models_s4_final_dir = _resolve_path(cfg, raw, "models_s4_final_dir", "artifacts/session4/models_final")
    v3_audit_path = _resolve_path(cfg, raw, "deep_enrichment_v3_audit_path", "data/external/deep_enrichment_v3_audit.json")
    audit_xlsx_path = _resolve_path(
        cfg, raw, "audit_xlsx_s7", "reports/tables/session7_deep_enrichment_and_encoders_audit.xlsx"
    )
    artifacts_s7_dir.mkdir(parents=True, exist_ok=True)

    # Guardrail: verify submissions are NOT overwritten
    primary_sub = _resolve_path(cfg, raw, "primary_sub_path", "submissions/submission.csv")
    hedge_sub = _resolve_path(cfg, raw, "hedge_sub_path", "submissions/submission_hedge.csv")
    sub_mtimes_before = {
        str(p): p.stat().st_mtime_ns if p.exists() else None
        for p in (primary_sub, hedge_sub)
    }

    # 1. Run clean dual-view ablation (24 curated cols, inner-CV OOF fix)
    dv_clean = run_dual_view_clean_ablation(cfg=cfg, config_path=cfg_p)

    # 2. Load data & enrichment v3 audit
    train_df, test_df, _, ge_mask, ids_ge, y_ge, fzm_ge, venues_ge, subvenues_ge, fzm_test = _load_inputs(cfg, raw)
    train_ge_df = train_df.loc[ge_mask].copy().reset_index(drop=True)
    v3_audit = _read_json_if_exists(v3_audit_path)

    # 3. Load all 5 S7 Encoders, 4 S5 Encoders, 5 S4 Anchors, and S5 Anchor
    ft_s7_models_cfg = dict((raw.get("finetuned_encoders_s7", {}) or {}).get("models", {}) or {})
    s7_names = list(ft_s7_models_cfg.keys())
    s7_results: dict[str, ModelResult] = {}
    encoder_leaderboard_s7: list[dict[str, Any]] = []

    for name in s7_names:
        res_full = _load_model_with_fallback(name, models_s7_dir)
        res_ge = _slice_ge_result(res_full, ge_mask)
        s7_results[name] = res_ge

        extras = load_session7_encoder_extras(name, models_s7_dir)
        all2494_arr = extras.get("oof_probs_all2494_l1")
        has_2494 = all2494_arr is not None and all2494_arr.shape == (len(train_df), 5)

        sv_l1 = compute_canonical_binary_aucs(y_ge, 1.0 - res_ge.oof_probs_l1[:, 0], subvenues_ge)
        sv_l2 = compute_canonical_binary_aucs(y_ge, 1.0 - res_ge.oof_probs_l2[:, 0], subvenues_ge)
        p_dict = dict(res_ge.params or {})
        forensic_note = ""
        if name == "ft_deberta_v3_large_v3_fixed":
            forensic_note = (
                f"lr_encoder={p_dict.get('lr_encoder')} triggered Fold-0 collapse guard -> "
                f"fallback effective_lr_encoder={p_dict.get('effective_lr_encoder')} ({p_dict.get('precision_mode')}); "
                "improves slightly over S5 DeBERTa-L (0.5823 vs 0.5774) but trails BGE/E5/ModernBERT-long."
            )
        encoder_leaderboard_s7.append(
            {
                "name": name,
                "session": "S7",
                "backbone": p_dict.get("backbone", ""),
                "prompt_mode": p_dict.get("prompt_mode", ""),
                "max_length": int(p_dict.get("max_length", 512)),
                "precision_mode": p_dict.get("precision_mode", "bf16"),
                "effective_lr_encoder": p_dict.get("effective_lr_encoder", p_dict.get("lr_encoder")),
                "peak_vram_mb": float(p_dict.get("peak_vram_mb", 0.0)),
                "wall_seconds": float(res_ge.wall_seconds),
                "has_all2494_oof": bool(has_2494),
                "all2494_shape": list(all2494_arr.shape) if all2494_arr is not None else [],
                "l1": dict(res_ge.metrics_l1),
                "l2": dict(res_ge.metrics_l2),
                "subvenue_auc_l1": sv_l1,
                "subvenue_auc_l2": sv_l2,
                "forensic_note": forensic_note,
            }
        )

    s5_json_files = sorted(models_s5_dir.glob("*.json"))
    s5_results: dict[str, ModelResult] = {}
    encoder_leaderboard_s5: list[dict[str, Any]] = []
    for jp in s5_json_files:
        name = jp.stem
        res_full = _load_model_with_fallback(name, models_s5_dir)
        res_ge = _slice_ge_result(res_full, ge_mask)
        s5_results[name] = res_ge
        sv_l1 = compute_canonical_binary_aucs(y_ge, 1.0 - res_ge.oof_probs_l1[:, 0], subvenues_ge)
        sv_l2 = compute_canonical_binary_aucs(y_ge, 1.0 - res_ge.oof_probs_l2[:, 0], subvenues_ge)
        p_dict = dict(res_ge.params or {})
        encoder_leaderboard_s5.append(
            {
                "name": name,
                "session": "S5",
                "backbone": p_dict.get("backbone", ""),
                "prompt_mode": p_dict.get("prompt_mode", ""),
                "max_length": int(p_dict.get("max_length", 512)),
                "precision_mode": p_dict.get("dtype", "bf16"),
                "effective_lr_encoder": p_dict.get("lr_encoder"),
                "peak_vram_mb": float(p_dict.get("peak_vram_mb", 0.0)),
                "wall_seconds": float(res_ge.wall_seconds),
                "has_all2494_oof": False,
                "all2494_shape": [],
                "l1": dict(res_ge.metrics_l1),
                "l2": dict(res_ge.metrics_l2),
                "subvenue_auc_l1": sv_l1,
                "subvenue_auc_l2": sv_l2,
                "forensic_note": "Session 5 ge713-only training baseline",
            }
        )

    qb_cfg = dict(raw.get("quick_blend_s7", {}) or {})
    blend_cfg = dict(raw.get("blending", {}) or {})
    cv_cfg = dict(raw.get("cv", {}) or {})

    s4_anchor_names = [str(n) for n in qb_cfg.get("s4_anchors", [])]
    s5_anchor_names = [str(n) for n in qb_cfg.get("s5_anchors", [])]
    s4_anchors = {n: _slice_ge_result(_load_model_with_fallback(n, models_s4_dir, models_s4_final_dir), ge_mask) for n in s4_anchor_names}
    s5_anchors = {n: s5_results[n] if n in s5_results else _slice_ge_result(_load_model_with_fallback(n, models_s5_dir), ge_mask) for n in s5_anchor_names}

    # S6 Primary Reference
    s6_ens = json.loads((artifacts_s6_dir / "ensemble_summary.json").read_text(encoding="utf-8"))
    with np.load(artifacts_s6_dir / "oof_and_test_predictions.npz", allow_pickle=False) as s6_npz:
        s6_p_ovr = s6_npz["nested_oof_p_ovr"].astype(np.float64)
        s6_sub_aucs = compute_canonical_binary_aucs(y_ge, s6_p_ovr, subvenues_ge)
    s6_np = dict(s6_ens.get("nested_primary", {}) or {})
    s6_l2 = dict(s6_ens.get("layer2_ensemble", {}) or {})
    s6_ad = dict(s6_ens.get("anti_drift_primary", {}) or {})
    s6_primary_reference = {
        **s6_np,
        "l2_mean_298": float(s6_l2.get("mean_298", 0.0)),
        "l2_binary_auc": float(s6_l2.get("binary_auc", 0.0)),
        "subvenue_auc": s6_sub_aucs,
        "test_kept_pct": float(s6_ad.get("test_kept_pct", 0.0)),
        "test_n_kept": int(s6_ad.get("test_kept_count", 0)),
    }

    # 4. Stage-1 Quick Blends (Strict Nested Calibration)
    seed = int(raw.get("seed", 42))
    n_meta_folds = int(qb_cfg.get("n_meta_folds", blend_cfg.get("n_meta_folds", 5)))
    reg_lambda = float(qb_cfg.get("reg_lambda", blend_cfg.get("reg_lambda", 0.012)))
    n_trials = int(qb_cfg.get("n_sim_trials", cv_cfg.get("n_sim_trials", 1000)))
    target_eval_n = int(qb_cfg.get("target_eval_n", cv_cfg.get("target_eval_n", 298)))

    common_kwargs: dict[str, Any] = {
        "ids_ge": ids_ge,
        "y_ge": y_ge,
        "force_zero_ge": fzm_ge,
        "reg_lambda": reg_lambda,
        "n_meta_folds": n_meta_folds,
        "n_trials": n_trials,
        "seed": seed,
        "target_eval_n": target_eval_n,
        "require_both_mean_and_p10": bool(blend_cfg.get("require_both_mean_and_p10", True)),
        "mu_loss": str(blend_cfg.get("mu_loss", "huber_rank")),
        "try_logit_stacking": False,
        "logit_stacker_Cs": tuple(float(c) for c in blend_cfg.get("logit_stacker_Cs", [0.0005, 0.001, 0.003, 0.01])),
        "logit_stacker_ridge_alphas": tuple(float(a) for a in blend_cfg.get("logit_stacker_ridge_alphas", [100.0, 300.0, 1000.0])),
        "strict_nested_calibration": bool(blend_cfg.get("strict_nested_calibration", True)),
        "optimize_risk_aversion": bool(blend_cfg.get("optimize_risk_aversion", True)),
    }

    s7_strong_names = [n for n in s7_names if n != "ft_deberta_v3_large_v3_fixed"]
    pool_specs: dict[str, list[ModelResult]] = {
        "S4_anchors_only": [s4_anchors[n] for n in s4_anchor_names],
        "S7_5encoders_only": [s7_results[n] for n in s7_names],
        "S7_quick_blend_5enc_plus_s4": [s7_results[n] for n in s7_names] + [s4_anchors[n] for n in s4_anchor_names],
        "S7_quick_blend_4strong_plus_s4": [s7_results[n] for n in s7_strong_names] + [s4_anchors[n] for n in s4_anchor_names],
        "S7_quick_blend_4strong_plus_s4_plus_s5bge": [s7_results[n] for n in s7_strong_names] + [s4_anchors[n] for n in s4_anchor_names] + [s5_anchors[n] for n in s5_anchor_names],
        "S7_quick_blend_5enc_plus_s4_plus_s5bge": [s7_results[n] for n in s7_names] + [s4_anchors[n] for n in s4_anchor_names] + [s5_anchors[n] for n in s5_anchor_names],
    }

    pools_out: dict[str, Any] = {}
    for pname, panel in pool_specs.items():
        _LOGGER.info("Evaluating Quick Blend pool %s (%d models)...", pname, len(panel))
        pools_out[pname] = _evaluate_pool(
            pool_name=pname,
            panel_results=panel,
            ids_ge=ids_ge,
            y_ge=y_ge,
            fzm_ge=fzm_ge,
            subvenues_ge=subvenues_ge,
            train_ge_df=train_ge_df,
            test_df=test_df,
            fzm_test=fzm_test,
            common_kwargs=common_kwargs,
            n_trials=n_trials,
            seed=seed,
            target_eval_n=target_eval_n,
        )

    cand_subset_names = [
        "S7_quick_blend_4strong_plus_s4",
        "S7_quick_blend_5enc_plus_s4",
        "S7_quick_blend_4strong_plus_s4_plus_s5bge",
        "S7_quick_blend_5enc_plus_s4_plus_s5bge",
    ]
    best_cand_name = max(
        cand_subset_names,
        key=lambda pn: (
            float(pools_out[pn]["selected"]["nested_primary"]["mean_298"]),
            float(pools_out[pn]["selected"]["nested_primary"]["p10_298"]),
            -float(pools_out[pn]["selected"]["nested_primary"]["logloss_cal"]),
        ),
    )
    pools_out["S7_quick_blend_best_subset"] = {
        **pools_out[best_cand_name],
        "pool_name": "S7_quick_blend_best_subset",
        "selected_subset_source": best_cand_name,
    }

    gate7_summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(cfg_p),
        "parity_gate": v3_audit,
        "encoder_leaderboard_s7": encoder_leaderboard_s7,
        "encoder_leaderboard_s5": encoder_leaderboard_s5,
        "dual_view_clean": dv_clean,
        "quick_blends": {
            "calibration_source": "nested_oof_raw",
            "strict_nested_calibration": bool(common_kwargs["strict_nested_calibration"]),
            "best_subset_source": best_cand_name,
            "pools": pools_out,
        },
        "s6_primary_reference": s6_primary_reference,
    }

    # 5. Build & LibreOffice-verify 4-Tab Excel Workbook
    xlsx_info = generate_session7_audit_workbook(
        gate7=gate7_summary,
        v3_audit=v3_audit,
        out_path=audit_xlsx_path,
        recalculate=recalculate_xlsx,
    )
    gate7_summary["audit_xlsx"] = xlsx_info

    out_json = Path(output_path) if output_path is not None else (artifacts_s7_dir / "gate7_summary.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(gate7_summary, indent=2), encoding="utf-8")

    # Verify submissions were untouched
    for p in (primary_sub, hedge_sub):
        mtime_after = p.stat().st_mtime_ns if p.exists() else None
        if mtime_after != sub_mtimes_before[str(p)]:
            raise AssertionError(f"Submission file {p} was modified during Session 7 gate!")

    return gate7_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Session 7 Gate 7 & 4-Tab Excel Audit.")
    parser.add_argument("--config", type=str, default="configs/session7.yaml", help="YAML config path.")
    parser.add_argument("--output", type=str, default=None, help="Optional gate7_summary.json path.")
    parser.add_argument("--no-recalc", action="store_true", help="Skip LibreOffice XLSX recalculation.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    summary = run_session7_gate_and_audit(
        config_path=args.config,
        output_path=args.output,
        recalculate_xlsx=not args.no_recalc,
    )
    qb = summary["quick_blends"]["pools"]
    best = qb["S7_quick_blend_best_subset"]["selected"]
    print("=== Session 7 Gate 7 Audit Complete ===")
    print("Dual-View Clean L1:", json.dumps(summary["dual_view_clean"]["layer1_repeat0"]["metrics"], indent=2))
    print("Best Quick Blend:", summary["quick_blends"]["best_subset_source"], best["meta_strategy"])
    print("  L1:", json.dumps(best["nested_primary"], indent=2))
    print("  Subvenue AUCs:", json.dumps(best["subvenue_auc_l1"], indent=2))
    print("  L2:", json.dumps(best["layer2_primary"], indent=2))
    print("  Excel Audit:", json.dumps(summary["audit_xlsx"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
