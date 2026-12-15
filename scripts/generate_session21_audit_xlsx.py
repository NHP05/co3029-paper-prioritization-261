"""Generate 5-tab Arial Excel audit workbook for Session 21 (Pure Non-LLM + TabICL v2 Fusion)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill

from src.models.s21_tabicl_fusion_models import load_session21_dm_settings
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
    tmp_dir = xlsx_path.parent / "_lo_tmp_s21"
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
        return False
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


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


def generate_session21_audit_workbook(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session21_dm.yaml",
    recalculate: bool = True,
) -> tuple[Path, dict[str, Any]]:
    eff_cfg = cfg if cfg is not None else load_config()
    s21 = load_session21_dm_settings(eff_cfg, config_path=config_path)
    s21_dir = Path(s21["artifacts_s21_dir"])
    out_xlsx = Path(s21["audit_xlsx_s21"])
    out_xlsx.parent.mkdir(parents=True, exist_ok=True)

    wp1 = json.loads((s21_dir / "wp1_tabicl_models_summary.json").read_text(encoding="utf-8"))
    ens = json.loads((s21_dir / "ensemble_summary.json").read_text(encoding="utf-8"))

    wb = openpyxl.Workbook()

    # Tab 1: Executive_Summary
    ws1 = wb.active
    ws1.title = "Executive_Summary"
    ws1.append(["Metric / Audit Item", "S21 Primary (Golden)", "S21 High-Prec Hedge", "Delta (Prim - Hedge)", "Notes / Verification"])
    p_s = ens["primary_submission"]
    h_s = ens["hedge_submission"]
    rows_exec = [
        ("Pool / Strategy", f"{p_s['pool']} / {p_s['strategy']}", f"{h_s['pool']} / {h_s['strategy']}", "-", "0 LLMs, 0 Qwen3, 0 GPU fine-tuning"),
        ("Nested L1 AUC", p_s["l1_final"]["binary_auc"], h_s["l1_final"]["binary_auc"], "=B3-C3", "LPNMR-Only Bayesian Year Offset applied"),
        ("Nested L1 CalLL", p_s["l1_final"]["cal_ll"], h_s["l1_final"]["cal_ll"], "=B4-C4", "vector_temp_bias, delta_oof=0.0"),
        ("Nested L1 Mean 298", p_s["l1_final"]["mean_298"], h_s["l1_final"]["mean_298"], "=B5-C5", "1,000 simulated 298-splits"),
        ("Nested L1 P10 298", p_s["l1_final"]["p10_298"], h_s["l1_final"]["p10_298"], "=B6-C6", "10th-percentile stability"),
        ("L2_legacy Mean 298", p_s["l2_leg_final"]["mean_298"], h_s["l2_leg_final"]["mean_298"], "=B7-C7", "Legacy author-group 5-fold"),
        ("L2_true Mean 298", p_s["l2_true_final"]["mean_298"], h_s["l2_true_final"]["mean_298"], "=B8-C8", "True author_oa_id 5-fold (0% author leak)"),
        ("L2_true AUC", p_s["l2_true_final"]["binary_auc"], h_s["l2_true_final"]["binary_auc"], "=B9-C9", "Unseen author discrimination"),
        ("Selected Gamma / Kappa", f"g={p_s['selected_gamma']:.2f}, k={p_s['selected_kappa']:.2f}", f"g={h_s['selected_gamma']:.2f}, k={h_s['selected_kappa']:.2f}", "-", "U = mu + gamma*p_worth vs mu_prefix A/B"),
        ("Test Kept Count (/596)", p_s["forensics"]["kept_count"], h_s["forensics"]["kept_count"], "=B11-C11", "Primary 54.0-55.2% | Hedge 51.8-53.5%"),
        ("Test Kept %", p_s["forensics"]["kept_pct"], h_s["forensics"]["kept_pct"], "=B12-C12", "Precision-tight golden cutoff verification"),
        ("LPNMR AUC (Main)", p_s["l1_final"]["venue_aucs"]["lpnmr"], h_s["l1_final"]["venue_aucs"]["lpnmr"], "=B13-C13", "non_lpnmr_max_abs_diff == 0.0"),
        ("CAV DNN Max Rank", p_s["forensics"]["cav_dnn_max_rank"], h_s["forensics"]["cav_dnn_max_rank"], "=B14-C14", "Forensic guard <= #58"),
        ("Forensics Guard Pass", str(p_s["forensics"]["passed_all_forensics"]), str(h_s["forensics"]["passed_all_forensics"]), "-", "16/16 non-paper=0, ID 1372>0, ID 1626>0"),
        ("Stage-2 Weight Share", p_s["stage2_share_mean"], h_s["stage2_share_mean"], "=B16-C16", "Hard Stage-2 weight cap <= 0.35"),
        ("SHA-256 (first 16)", p_s["sha256"][:16], h_s["sha256"][:16], "-", "100% deterministic offline laptop replay"),
    ]
    for r in rows_exec:
        ws1.append(list(r))
    _style_sheet(ws1)

    # Tab 2: WP1_TabICL_v2_vs_GBDT
    ws2 = wb.create_sheet("WP1_TabICL_v2_vs_GBDT")
    ws2.append(["Model", "Category", "Cols", "Wall(s)", "L1 AUC", "L1 CalLL", "L1 298", "L2_leg 298", "L2_true 298", "L2_true AUC", "Delta L2_true 298 vs GBDT", "Delta L2_true AUC vs GBDT"])
    b_p = wp1["s19_baselines_for_table1"]["lgbm_v12_domain_routed_tabular"]
    b_s = wp1["s19_baselines_for_table1"]["lgbm_v12_residual_nonllm"]
    m_p = wp1["models"][0]
    m_s = wp1["models"][1]
    ws2.append(["lgbm_v12_domain_routed_tabular", "Pure Tabular (S19 Baseline)", 340, "-", b_p["l1_auc"], b_p["l1_cal_ll"], b_p["l1_mean_298"], b_p["l2_leg_mean_298"], b_p["l2_true_mean_298"], b_p["l2_true_auc"], 0.0, 0.0])
    ws2.append([m_p["name"], "Pure Tabular (S21 TabICL v2)", m_p["n_cols"], m_p["wall_seconds"], m_p["l1_auc"], m_p["l1_cal_ll"], m_p["l1_mean_298"], m_p["l2_leg_mean_298"], m_p["l2_true_mean_298"], m_p["l2_true_auc"], "=I3-I2", "=J3-J2"])
    ws2.append(["lgbm_v12_residual_nonllm", "Stage-2 Residual (S19 Baseline)", 344, "-", b_s["l1_auc"], b_s["l1_cal_ll"], b_s["l1_mean_298"], b_s["l2_leg_mean_298"], b_s["l2_true_mean_298"], b_s["l2_true_auc"], 0.0, 0.0])
    ws2.append([m_s["name"], "Stage-2 Non-LLM (S21 TabICL v2)", m_s["n_cols"], m_s["wall_seconds"], m_s["l1_auc"], m_s["l1_cal_ll"], m_s["l1_mean_298"], m_s["l2_leg_mean_298"], m_s["l2_true_mean_298"], m_s["l2_true_auc"], "=I5-I4", "=J5-J4"])
    ws2.append(["Leakage Audit: dblp_subblock delta", wp1["leakage_checks"]["dblp_subblock_val_perturbation_delta"], "multigraph delta", wp1["leakage_checks"]["multilayer_graph_val_perturbation_delta"], "Total WP1 Wall(s)", wp1["total_wall_seconds"], "", "", "", "", "", ""])
    _style_sheet(ws2)

    # Tab 3: WP2_Pools_x_Strategies
    ws3 = wb.create_sheet("WP2_Pools_x_Strategies")
    ws3.append(["Pool", "Strategy", "Stage-2 Share", "LPNMR Delta", "Non-LPNMR Diff", "L1 AUC", "L1 CalLL", "L1 298 (@k=1)", "L2_leg 298", "L2_true 298", "L2_true AUC", "SelScore (Formula)"])
    row_i = 2
    for p_name, po in ens["pools"].items():
        for st_name, co in po["cells"].items():
            ws3.append([
                p_name, st_name, co["stage2_share_mean"], co["lpnmr_offset"]["lpnmr_auc_delta"],
                co["lpnmr_offset"]["non_lpnmr_max_abs_diff"],
                co["l1_at_k1"]["binary_auc"], co["l1_at_k1"]["cal_ll"], co["l1_at_k1"]["mean_298"],
                co["l2_leg_at_k1"]["mean_298"], co["l2_true_at_k1"]["mean_298"], co["l2_true_at_k1"]["binary_auc"],
                f"=H{row_i}+0.5*0+0.6*J{row_i}-0.4*G{row_i}",
            ])
            row_i += 1
    ws3.append(["MAX / BEST", "-", f"=MAX(C2:C{row_i-1})", f"=MAX(D2:D{row_i-1})", f"=MAX(E2:E{row_i-1})", f"=MAX(F2:F{row_i-1})", f"=MIN(G2:G{row_i-1})", f"=MAX(H2:H{row_i-1})", f"=MAX(I2:I{row_i-1})", f"=MAX(J2:J{row_i-1})", f"=MAX(K2:K{row_i-1})", f"=MAX(L2:L{row_i-1})"])
    _style_sheet(ws3)

    # Tab 4: Golden_Cutoff_Sweep
    ws4 = wb.create_sheet("Golden_Cutoff_Sweep")
    ws4.append(["Slot", "Gamma", "Kappa", "Test Kept Count", "Test Kept %", "In Band", "Forensics Pass", "L1 298", "L2_true 298", "Obj (L1 + 0.6*L2t)"])
    r4 = 2
    for slot_lbl, sub_obj in (("PRIMARY_GOLDEN_54_55", p_s), ("HEDGE_HIGHPREC_51_53", h_s)):
        for row in sub_obj["sweep_table"]:
            if row["l1_298"] is not None:
                ws4.append([
                    slot_lbl, row["gamma"], row["kappa"], row["kept_count"], row["kept_pct"],
                    str(row["in_band"]), str(row["passed_forensics"]),
                    row["l1_298"], row["l2_true_298"], f"=H{r4}+0.6*I{r4}",
                ])
                r4 += 1
    _style_sheet(ws4)

    # Tab 5: Forensics_Venues_Orthogonality
    ws5 = wb.create_sheet("Forensics_Venues_Orthogonality")
    ws5.append(["Category", "Item", "S21 Primary", "S21 High-Prec Hedge", "Delta / Reference"])
    for v in ("cav", "kr", "lics", "lpnmr"):
        ws5.append(["Venue Kept Count", f"{v.upper()} (/{p_s['forensics']['venue_tot_cnt'][v]})", p_s["forensics"]["venue_kept_cnt"][v], h_s["forensics"]["venue_kept_cnt"][v], f"=C{ws5.max_row+1}-D{ws5.max_row+1}"])
    for v in ("cav", "kr", "lics", "lpnmr"):
        ws5.append(["Venue Kept %", v.upper(), p_s["forensics"]["venue_kept_pct"][v], h_s["forensics"]["venue_kept_pct"][v], f"=C{ws5.max_row+1}-D{ws5.max_row+1}"])
    for cid in ("1747", "1925", "1627", "1837", "1710", "1648", "751"):
        ws5.append(["CAV DNN Rank", f"ID {cid}", p_s["forensics"]["cav_dnn_ranks"][cid]["rank"], h_s["forensics"]["cav_dnn_ranks"][cid]["rank"], f"=C{ws5.max_row+1}-D{ws5.max_row+1}"])
    for mid in ("2062", "1372", "1626"):
        ws5.append(["Monitor ID Rank", f"ID {mid}", p_s["forensics"]["monitor_ids"][mid]["rank"], h_s["forensics"]["monitor_ids"][mid]["rank"], f"=C{ws5.max_row+1}-D{ws5.max_row+1}"])
    orth = ens["orthogonality"]
    for ref_k, lbl in (("s16_066810", "vs S16H (0.66810)"), ("s13_066876", "vs S13H (0.66876)"), ("s19_066650", "vs S19H (0.66650)")):
        op = orth[f"primary_vs_{ref_k}"]
        oh = orth[f"hedge_vs_{ref_k}"]
        ws5.append(["Spearman (All 596)", lbl, op["spearman_all_596"], oh["spearman_all_596"], f"=C{ws5.max_row+1}-D{ws5.max_row+1}"])
        ws5.append(["Added / Dropped", lbl, f"+{op['added_vs_ref']} / -{op['dropped_vs_ref']} ({op['total_membership_diff']})", f"+{oh['added_vs_ref']} / -{oh['dropped_vs_ref']} ({oh['total_membership_diff']})", "Membership diff"])
    _style_sheet(ws5)

    wb.save(out_xlsx)

    recalc_used = _recalculate_with_libreoffice(out_xlsx) if recalculate else False

    wb_f = openpyxl.load_workbook(out_xlsx, data_only=False)
    wb_v = openpyxl.load_workbook(out_xlsx, data_only=True)
    formula_count = 0
    error_count = 0
    none_cached_count = 0
    for sname in wb_f.sheetnames:
        ws_f, ws_v = wb_f[sname], wb_v[sname]
        for row_f, row_v in zip(ws_f.iter_rows(), ws_v.iter_rows()):
            for cf, cv in zip(row_f, row_v):
                if isinstance(cf.value, str) and cf.value.startswith("="):
                    formula_count += 1
                    if cv.value is None:
                        none_cached_count += 1
                    elif isinstance(cv.value, str) and cv.value.startswith("#"):
                        error_count += 1

    info = {
        "recalc_used": recalc_used,
        "sheets": list(wb_f.sheetnames),
        "formula_count": formula_count,
        "error_count": error_count,
        "none_cached_count": none_cached_count,
    }
    return out_xlsx, info


if __name__ == "__main__":
    p, info = generate_session21_audit_workbook(recalculate=True)
    print("XLSX:", p, json.dumps(info))
