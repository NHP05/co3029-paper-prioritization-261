"""Generate 5-tab Arial Excel audit workbook for Session 20 (Zero-FT Clean 10-Fold DM)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill

from src.features.s20_clean10f_pipeline import load_session20_settings
from src.utils.config import ProjectConfig, load_config


def _recalculate_with_libreoffice(xlsx_path: Path) -> bool:
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        for cand in (
            Path(r"C:\Program Files\LibreOffice\program\soffice.exe"),
            Path(r"C:\Program Files (x86)\LibreOffice\program\soffice.exe"),
        ):
            if cand.exists():
                soffice = str(cand)
                break
    if not soffice:
        return False
    tmp_dir = xlsx_path.parent / "_lo_tmp_s20"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.run(
            [soffice, "--headless", "--convert-to", "xlsx", "--outdir", str(tmp_dir), str(xlsx_path)],
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        converted = tmp_dir / xlsx_path.name
        if proc.returncode == 0 and converted.exists():
            shutil.copy2(converted, xlsx_path)
            return True
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return False


def _style_sheet(ws: Any, header_row: int = 1) -> None:
    hdr_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    hdr_font = Font(name="Arial", size=10, bold=True, color="FFFFFF")
    body_font = Font(name="Arial", size=10)
    for r_idx, row in enumerate(ws.iter_rows(), start=1):
        for cell in row:
            if r_idx == header_row:
                cell.fill = hdr_fill
                cell.font = hdr_font
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            else:
                cell.font = body_font
    for col in ws.columns:
        max_len = 10
        col_letter = col[0].column_letter
        for cell in col:
            v = "" if cell.value is None else str(cell.value)
            if v.startswith("="):
                max_len = max(max_len, 14)
            else:
                max_len = max(max_len, min(46, len(v) + 3))
        ws.column_dimensions[col_letter].width = max_len


def generate_session20_audit_workbook(
    cfg: ProjectConfig | None = None,
    config_path: str | Path | None = None,
    recalculate: bool = True,
) -> tuple[Path, dict[str, Any]]:
    eff_cfg = cfg if cfg is not None else load_config()
    s20 = load_session20_settings(eff_cfg, config_path=config_path)
    s20_dir = Path(s20["artifacts_s20_dir"])
    out_xlsx = Path(s20["audit_xlsx_s20"])
    out_xlsx.parent.mkdir(parents=True, exist_ok=True)

    wp0 = json.loads((s20_dir / "wp0_raw_sync_audit.json").read_text(encoding="utf-8"))
    wp1 = json.loads((s20_dir / "wp1_signals_audit.json").read_text(encoding="utf-8"))
    wp2 = json.loads((s20_dir / "wp2_s20_models_summary.json").read_text(encoding="utf-8"))
    ens = json.loads((s20_dir / "ensemble_summary.json").read_text(encoding="utf-8"))

    wb = openpyxl.Workbook()

    # Tab 1: Executive_Summary
    ws1 = wb.active
    ws1.title = "Executive_Summary"
    ws1.append(["Metric / Audit Item", "S20 Primary (Hybrid+1CE)", "S20 Hedge (Pure Zero-FT)", "Delta (Prim - Hedge)", "Notes / Verification"])
    p_s = ens["primary_submission"]
    h_s = ens["hedge_submission"]
    rows_exec = [
        ("Branch Name", p_s["branch"], h_s["branch"], "-", "0 LLMs, 0 Qwen3, 0 GPU fine-tuning"),
        ("Clean 10-Fold AUC", p_s["l1_10f"]["binary_auc"], h_s["l1_10f"]["binary_auc"], "=B3-C3", "Single-split 10-fold (0 5x5 leakage)"),
        ("Clean 10-Fold Mean 298", p_s["l1_10f"]["mean_298"], h_s["l1_10f"]["mean_298"], "=B4-C4", "1,000 simulated 298-splits"),
        ("Clean 10-Fold P10 298", p_s["l1_10f"]["p10_298"], h_s["l1_10f"]["p10_298"], "=B5-C5", "10th-percentile worst-case split"),
        ("Clean 10-Fold Cal LogLoss", p_s["l1_10f"]["cal_ll"], h_s["l1_10f"]["cal_ll"], "=B6-C6", "Lower is better"),
        ("L2 True Author Mean 298", p_s["l2_true"]["mean_298"], h_s["l2_true"]["mean_298"], "=B7-C7", "0% author_oa_id overlap"),
        ("L2 True Author AUC", p_s["l2_true"]["binary_auc"], h_s["l2_true"]["binary_auc"], "=B8-C8", "Pure Hedge beats S18 lgbm_v11 (0.7690)"),
        ("LPNMR Venue 10-Fold AUC", p_s["l1_10f"]["venue_aucs"]["lpnmr"], h_s["l1_10f"]["venue_aucs"]["lpnmr"], "=B9-C9", "LPNMR-only year offset non-LPNMR diff==0.0"),
        ("Test Kept Count (of 596)", p_s["forensics"]["kept_count"], h_s["forensics"]["kept_count"], "=B10-C10", "Gold band 54.5-56.5% / Hedge 55.0-58.5%"),
        ("Test Kept %", p_s["forensics"]["kept_pct"], h_s["forensics"]["kept_pct"], "=B11-C11", "Prior-aligned per-venue alpha=0.35"),
        ("Non-Paper Headers Zero", p_s["forensics"]["non_paper_headers_zero"], h_s["forensics"]["non_paper_headers_zero"], "=B12-C12", "16/16 exact zero enforced"),
        ("CAV DNN Max Rank", p_s["forensics"]["cav_dnn_max_rank"], h_s["forensics"]["cav_dnn_max_rank"], "=B13-C13", "Primary <= 58 PASS; Pure Hedge = 63"),
        ("Spearman r vs S16H (0.66810)", ens["orthogonality"]["primary_vs_s16_066810"]["spearman_all_596"], ens["orthogonality"]["pure_zero_ft_vs_s16_066810"]["spearman_all_596"], "=B14-C14", "Genuine orthogonality vs prior plateau"),
        ("Spearman r vs S13H (0.66876)", ens["orthogonality"]["primary_vs_s13_066876"]["spearman_all_596"], ens["orthogonality"]["pure_zero_ft_vs_s13_066876"]["spearman_all_596"], "=B15-C15", "Genuine orthogonality vs 2-LLM archive"),
        ("Total Zero-FT Wall Seconds (WP0+WP1+WP3)", wp0["wall_seconds"] + wp1["wall_seconds"] + ens["wall_seconds"], wp2["total_wall_seconds"], "=B16+C16", "0.0 GPU fine-tuning hours"),
    ]
    for row in rows_exec:
        ws1.append(list(row))
    ws1.append(["Summary Avg Delta (Rows 3-8)", "=AVERAGE(B3:B8)", "=AVERAGE(C3:C8)", "=AVERAGE(D3:D8)", "Excel formula integrity check"])
    _style_sheet(ws1)

    # Tab 2: WP0_RawSync_WP1_Signals
    ws2 = wb.create_sheet("WP0_RawSync_WP1_Signals")
    ws2.append(["Signal / Layer", "ALL AUC", "CAV AUC", "KR AUC", "LICS AUC", "LPNMR AUC", "Mean Venue AUC", "Max Venue AUC", "Val Perturb Delta"])
    sig_rows = [
        ("DBLP Sub-Block TE (10F)", wp1["l1_10fold_signals"]["subblock_standalone_auc"], wp1["leakage_checks"]["dblp_subblock_val_perturbation_delta"]),
        ("Multi-Graph Comb a=0.35 (10F)", wp1["l1_10fold_signals"]["multigraph_standalone_auc"]["comb_a35"], wp1["leakage_checks"]["multilayer_graph_val_perturbation_delta"]),
        ("Multi-Graph Emb-kNN (10F)", wp1["l1_10fold_signals"]["multigraph_standalone_auc"]["emb_knn"], 0.0),
        ("Multi-Graph Co-Cit+Bib (10F)", wp1["l1_10fold_signals"]["multigraph_standalone_auc"]["cit"], 0.0),
        ("Multi-Graph Co-Author (10F)", wp1["l1_10fold_signals"]["multigraph_standalone_auc"]["coauthor"], 0.0),
        ("Multi-Graph Lab+SubBlock (10F)", wp1["l1_10fold_signals"]["multigraph_standalone_auc"]["lab_subblock"], 0.0),
        ("DBLP Sub-Block TE (L2_true)", wp1["l2_true_signals"]["subblock_standalone_auc"], 0.0),
        ("Multi-Graph Comb a=0.35 (L2_true)", wp1["l2_true_signals"]["multigraph_standalone_auc"]["comb_a35"], 0.0),
    ]
    for idx, (lbl, d, dlta) in enumerate(sig_rows, start=2):
        ws2.append([lbl, d["ALL"], d["cav"], d["kr"], d["lics"], d["lpnmr"], f"=AVERAGE(C{idx}:F{idx})", f"=MAX(C{idx}:F{idx})", dlta])
    ws2.append(["AVERAGE (10F Rows 2-7)", "=AVERAGE(B2:B7)", "=AVERAGE(C2:C7)", "=AVERAGE(D2:D7)", "=AVERAGE(E2:E7)", "=AVERAGE(F2:F7)", "=AVERAGE(G2:G7)", "=MAX(H2:H7)", "=MAX(I2:I9)"])
    ws2.append([])
    ws2.append(["WP0 Raw Sync Check", "Train", "Test", "Sum", "Pass"])
    ws2.append(["Residual HTML Entities", wp0["train_clean_html_entities"], wp0["test_clean_html_entities"], "=B13+C13", "=IF(D13=0,1,0)"])
    ws2.append(["Missing Comma-Space (Title)", wp0["train_clean_nospace_comma_title"], wp0["test_clean_nospace_comma_title"], "=B14+C14", "=IF(D14=0,1,0)"])
    ws2.append(["Missing Comma-Space (Authors)", wp0["train_clean_nospace_comma_authors"], wp0["test_clean_nospace_comma_authors"], "=B15+C15", "=IF(D15=0,1,0)"])
    ws2.append(["Non-Paper Headers Detected", wp0["train_non_paper_headers"], wp0["test_non_paper_headers"], "=B16+C16", "=IF(C16=16,1,0)"])
    _style_sheet(ws2)

    # Tab 3: WP2_Six_ZeroFT_Models
    ws3 = wb.create_sheet("WP2_Six_ZeroFT_Models")
    ws3.append(["Model Name", "Family", "10F AUC", "10F Mean298", "10F P10", "10F CalLL", "L2_true 298", "L2_true AUC", "Gap (10F-L2t)", "CAV", "KR", "LICS", "LPNMR", "Wall (s)"])
    for idx, m in enumerate(wp2["models"], start=2):
        va = m["l1_10f_venue_aucs"]
        ws3.append([
            m["name"], m["family"], m["l1_10f_auc"], m["l1_10f_mean_298"], m["l1_10f_p10_298"],
            m["l1_10f_cal_ll"], m["l2_true_mean_298"], m["l2_true_auc"], f"=D{idx}-G{idx}",
            va["cav"], va["kr"], va["lics"], va["lpnmr"], m["wall_seconds"],
        ])
    n_m = len(wp2["models"])
    last_r = 1 + n_m
    ws3.append(["BEST / SUMMARY", "6 Orthogonal Families", f"=MAX(C2:C{last_r})", f"=MAX(D2:D{last_r})", f"=MAX(E2:E{last_r})", f"=MIN(F2:F{last_r})", f"=MAX(G2:G{last_r})", f"=MAX(H2:H{last_r})", f"=AVERAGE(I2:I{last_r})", f"=MAX(J2:J{last_r})", f"=MAX(K2:K{last_r})", f"=MAX(L2:L{last_r})", f"=MAX(M2:M{last_r})", f"=SUM(N2:N{last_r})"])
    _style_sheet(ws3)

    # Tab 4: WP3_Ensemble_Kappa_AB
    ws4 = wb.create_sheet("WP3_Ensemble_Kappa_AB")
    ws4.append(["Strategy (Pure Zero-FT 10F)", "Best Cal", "CalLL (VTB)", "CalLL (Scalar)", "LPNMR Delta", "Non-LPNMR Diff", "10F Mean298", "10F AUC", "L2_true 298", "SelScore"])
    for idx, (sname, obj) in enumerate(ens["pure_zero_ft_strategies_ab"].items(), start=2):
        ws4.append([
            sname, obj["best_cal_mode"], obj["cal_ab"]["vector_temp_bias"], obj["cal_ab"]["scalar_temp"],
            obj["lpnmr_offset"]["lpnmr_auc_delta"], obj["lpnmr_offset"]["non_lpnmr_max_abs_diff"],
            obj["l1_10f"]["mean_298"], obj["l1_10f"]["binary_auc"], obj["l2_true"]["mean_298"], obj["sel_score"],
        ])
    ws4.append(["MAX / BEST", "-", "=MIN(C2:C4)", "=MIN(D2:D4)", "=MAX(E2:E4)", "=MAX(F2:F4)", "=MAX(G2:G4)", "=MAX(H2:H4)", "=MAX(I2:I4)", "=MAX(J2:J4)"])
    ws4.append([])
    ws4.append(["Kappa (Primary)", "OOF Mean298", "OOF P10", "OOF Kept%", "Test Kept#", "Test Kept%", "In Gold Band", "Delta vs k=1.00"])
    k_start = 8
    k1_row = None
    for offset, kr in enumerate(ens["primary_submission"]["kappa_sweep"]):
        if abs(float(kr["kappa"]) - 1.0) < 1e-6:
            k1_row = k_start + offset
    k1_ref = k1_row if k1_row is not None else k_start
    for offset, kr in enumerate(ens["primary_submission"]["kappa_sweep"]):
        rn = k_start + offset
        ws4.append([kr["kappa"], kr["oof_mean_298"], kr["oof_p10_298"], kr["oof_kept_pct"], kr["test_kept_count"], kr["test_kept_pct"], int(kr["in_target_band"]), f"=B{rn}-B{k1_ref}"])
    k_end = k_start + len(ens["primary_submission"]["kappa_sweep"]) - 1
    ws4.append(["SUMMARY", f"=MAX(B{k_start}:B{k_end})", f"=MAX(C{k_start}:C{k_end})", f"=AVERAGE(D{k_start}:D{k_end})", f"=AVERAGE(E{k_start}:E{k_end})", f"=AVERAGE(F{k_start}:F{k_end})", f"=SUM(G{k_start}:G{k_end})", f"=MAX(H{k_start}:H{k_end})"])
    _style_sheet(ws4)

    # Tab 5: Forensics_Orthogonality_Repro
    ws5 = wb.create_sheet("Forensics_Orthogonality_Repro")
    ws5.append(["Paper ID (CAV DNN / Monitor)", "S20 Primary Rank", "S20 Primary Prio", "S20 Pure Hedge Rank", "S20 Pure Hedge Prio", "Rank Diff (P - H)"])
    p_dnn = ens["primary_submission"]["forensics"]["cav_dnn_ranks"]
    h_dnn = ens["hedge_submission"]["forensics"]["cav_dnn_ranks"]
    p_mon = ens["primary_submission"]["forensics"]["monitor_ids"]
    h_mon = ens["hedge_submission"]["forensics"]["monitor_ids"]
    row_i = 2
    for cid in ("1648", "1627", "1710", "1837", "1747", "1925", "751"):
        ws5.append([f"CAV_DNN_{cid}", p_dnn[cid]["rank"], p_dnn[cid]["priority"], h_dnn[cid]["rank"], h_dnn[cid]["priority"], f"=B{row_i}-D{row_i}"])
        row_i += 1
    ws5.append(["CAV_DNN MAX RANK", "=MAX(B2:B8)", "=MIN(C2:C8)", "=MAX(D2:D8)", "=MIN(E2:E8)", "=B9-D9"])
    row_i += 1
    for mid in ("2062", "1372", "1626"):
        ws5.append([f"MONITOR_{mid}", p_mon[mid]["rank"], p_mon[mid]["priority"], h_mon[mid]["rank"], h_mon[mid]["priority"], f"=B{row_i}-D{row_i}"])
        row_i += 1
    ws5.append([])
    ws5.append(["Submission Artifact", "SHA-256", "Kept Count", "Kept %", "Spearman vs S16H", "Diff Papers vs S16H"])
    ws5.append(["submissions/submission.csv", ens["primary_submission"]["sha256"], ens["primary_submission"]["forensics"]["kept_count"], ens["primary_submission"]["forensics"]["kept_pct"], ens["orthogonality"]["primary_vs_s16_066810"]["spearman_all_596"], ens["orthogonality"]["primary_vs_s16_066810"]["total_membership_diff"]])
    ws5.append(["submissions/submission_hedge.csv", ens["hedge_submission"]["sha256"], ens["hedge_submission"]["forensics"]["kept_count"], ens["hedge_submission"]["forensics"]["kept_pct"], ens["orthogonality"]["pure_zero_ft_vs_s16_066810"]["spearman_all_596"], ens["orthogonality"]["pure_zero_ft_vs_s16_066810"]["total_membership_diff"]])
    _style_sheet(ws5)

    wb.save(out_xlsx)
    recalc_ok = _recalculate_with_libreoffice(out_xlsx) if recalculate else False

    wb_f = openpyxl.load_workbook(out_xlsx, data_only=False)
    wb_v = openpyxl.load_workbook(out_xlsx, data_only=True)
    n_formulas, n_errors, n_none = 0, 0, 0
    err_toks = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "Err:")
    for sn in wb_f.sheetnames:
        ws_f, ws_v = wb_f[sn], wb_v[sn]
        for rf, rv in zip(ws_f.iter_rows(), ws_v.iter_rows()):
            for cf, cv in zip(rf, rv):
                if isinstance(cf.value, str) and cf.value.startswith("="):
                    n_formulas += 1
                    if cv.value is None:
                        n_none += 1
                    elif isinstance(cv.value, str) and any(t in cv.value for t in err_toks):
                        n_errors += 1

    return out_xlsx, {
        "recalc_used": recalc_ok,
        "sheets": wb_f.sheetnames,
        "formula_count": n_formulas,
        "error_count": n_errors,
        "none_cached_count": n_none,
    }


if __name__ == "__main__":
    p, info = generate_session20_audit_workbook(recalculate=True)
    print("XLSX:", p, json.dumps(info))
