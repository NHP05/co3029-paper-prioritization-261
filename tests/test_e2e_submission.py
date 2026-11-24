"""End-to-end validation tests for Session 2 submissions, forensic fixes, and CLI."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.utils.config import load_config
from src.utils.io_cleaner import clean_dataframe, load_raw_datasets


def _load_test_forensics():
    cfg = load_config()
    _, test_raw, sample_sub = load_raw_datasets(cfg)
    test_clean = clean_dataframe(test_raw, is_train=False, id_threshold=cfg.id_threshold)
    return cfg, test_clean, sample_sub


@pytest.mark.parametrize("sub_filename", ["submission.csv", "submission_hedge.csv"])
def test_submission_schema_forensics_and_sanity(sub_filename: str) -> None:
    """Validate format, ID order, non-paper headers, spotlight IDs, Bayes band, and artifact removal."""
    cfg, test_clean, sample_sub = _load_test_forensics()
    sub_path = cfg.submissions_dir / sub_filename
    assert sub_path.exists(), f"Missing submission file: {sub_path}"

    sub_df = pd.read_csv(sub_path)
    assert list(sub_df.columns) == ["id", "priority"]
    assert len(sub_df) == 596
    assert sub_df["id"].astype(int).tolist() == sample_sub["id"].astype(int).tolist()

    prio = sub_df["priority"].to_numpy(dtype=np.float64)
    assert np.all(np.isfinite(prio))
    assert np.all(prio >= 0.0)

    merged = test_clean[["id", "venue", "is_author_missing", "is_non_paper_header"]].merge(
        sub_df, on="id", how="left"
    )
    assert len(merged) == 596

    # 16/16 non-paper headers must be zeroed
    nph_mask = merged["is_non_paper_header"] == 1
    assert int(nph_mask.sum()) == 16
    assert np.all(merged.loc[nph_mask, "priority"].to_numpy() == 0.0)

    # Spotlight forensic IDs
    prio_1372 = float(merged.loc[merged["id"] == 1372, "priority"].iloc[0])
    prio_1626 = float(merged.loc[merged["id"] == 1626, "priority"].iloc[0])
    assert prio_1372 > 0.0, f"ID 1372 (LPNMR MDP paper) should have positive priority, got {prio_1372}"
    assert prio_1626 > 0.0, f"ID 1626 (CAV Vehicle Tutorial) should have positive priority, got {prio_1626}"

    # Keep rate in sensible Bayes-optimal band [45%, 65%]
    keep_rate = float(np.mean(prio > 0.0))
    assert 0.45 <= keep_rate <= 0.65, f"{sub_filename} keep rate {keep_rate:.4f} outside [0.45, 0.65]"

    # Per-venue Test keep-rate sanity bands (explicitly ensuring lpnmr < 100%)
    venue_bounds = {
        "cav": (0.40, 0.70),
        "kr": (0.70, 0.95),
        "lics": (0.35, 0.65),
        "lpnmr": (0.60, 0.9999),
    }
    for venue_name, (lo, hi) in venue_bounds.items():
        v_mask = merged["venue"] == venue_name
        assert int(v_mask.sum()) > 0
        v_kept = float((merged.loc[v_mask, "priority"] > 0.0).mean())
        assert lo <= v_kept <= hi, (
            f"{sub_filename} venue={venue_name} kept rate {v_kept:.4f} outside [{lo}, {hi}]"
        )

    # auth_missing == 1 must have strictly lower kept rate than auth_missing == 0 on Test,
    # and strictly lower mean priority than the 0.64833 baseline (which over-scored missing authors)
    kept_am1 = float((merged.loc[merged["is_author_missing"] == 1, "priority"] > 0.0).mean())
    kept_am0 = float((merged.loc[merged["is_author_missing"] == 0, "priority"] > 0.0).mean())
    assert kept_am1 < kept_am0, (
        f"Expected auth_missing==1 kept rate ({kept_am1:.4f}) < auth_missing==0 kept rate ({kept_am0:.4f})"
    )
    mean_am1 = float(merged.loc[merged["is_author_missing"] == 1, "priority"].mean())
    assert mean_am1 < 2.80, f"Expected auth_missing==1 mean ({mean_am1:.4f}) < 0.64833 baseline (2.8304)"

    # No constant-step (~0.0864) linear rescue artifact at bottom of kr/lpnmr
    kr_lp_tail = merged.loc[
        merged["venue"].isin(["kr", "lpnmr"]) & (merged["priority"] > 0.0) & (merged["priority"] < 1.5),
        "priority",
    ].sort_values()
    if len(kr_lp_tail) >= 6:
        diffs = np.diff(kr_lp_tail.to_numpy(dtype=np.float64))
        is_constant_rescue = (len(kr_lp_tail) >= 10) and (np.std(diffs) < 1e-3) and (0.05 < np.mean(diffs) < 0.12)
        assert not is_constant_rescue, "Detected constant-step linear rescue artifact at bottom of kr/lpnmr"


def test_primary_submission_diff_vs_064833_baseline() -> None:
    """Verify quantitative difference and forensic improvements vs submission_064833_baseline.csv."""
    cfg, test_clean, _ = _load_test_forensics()
    prim_path = cfg.submissions_dir / "submission.csv"
    base_path = cfg.submissions_dir / "submission_064833_baseline.csv"
    assert prim_path.exists() and base_path.exists()

    prim_df = pd.read_csv(prim_path).rename(columns={"priority": "prio_prim"})
    base_df = pd.read_csv(base_path).rename(columns={"priority": "prio_base"})
    merged = test_clean[["id", "venue", "is_non_paper_header"]].merge(prim_df, on="id").merge(base_df, on="id")

    mae = float(np.mean(np.abs(merged["prio_prim"] - merged["prio_base"])))
    kept_flips = int(np.sum((merged["prio_prim"] > 0.0) != (merged["prio_base"] > 0.0)))
    assert mae > 0.05, f"Primary submission suspiciously close to 0.64833 baseline (MAE={mae:.6f})"
    assert kept_flips >= 10, f"Expected meaningful selection refinements vs 0.64833, got {kept_flips} flips"


def test_oof_auth_missing_slice_direction() -> None:
    """Verify OOF auth_missing==1 receives strictly lower mean_priority, mean_p_worth, and kept_rate."""
    cfg = load_config()
    err_path = cfg.project_root / "artifacts" / "session2" / "oof_error_analysis.csv"
    assert err_path.exists(), f"Missing OOF error analysis CSV: {err_path}"
    err_df = pd.read_csv(err_path)
    am = err_df[err_df["record_type"] == "slice_auth_missing"].copy()
    assert len(am) == 2
    am["key"] = am["slice_name"].astype(int)
    r0 = am.loc[am["key"] == 0].iloc[0]
    r1 = am.loc[am["key"] == 1].iloc[0]
    assert float(r1["mean_priority"]) < float(r0["mean_priority"])
    assert float(r1["mean_p_worth"]) < float(r0["mean_p_worth"])
    assert float(r1["kept_rate"]) < float(r0["kept_rate"])


def test_cli_help_invocation() -> None:
    """Verify main.py CLI parses --help cleanly."""
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parents[1] / "main.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--mode" in proc.stdout
    assert "--profile" in proc.stdout
    assert "--seed" in proc.stdout


def test_session4_artifacts_and_oof_error_analysis() -> None:
    """Verify Session 4 20-model/8-family artifacts, archives, and OOF auth_missing slice."""
    import json

    cfg = load_config("configs/session4.yaml")
    s4_dir = cfg.project_root / "artifacts" / "session4"
    for fname in (
        "ensemble_summary.json",
        "optimization_log.json",
        "leaderboard_8families.csv",
        "correlation_matrix_mu.csv",
        "prior_shift_audit.csv",
        "oof_error_analysis.csv",
    ):
        assert (s4_dir / fname).exists(), f"Missing Session 4 artifact: {s4_dir / fname}"

    lb = pd.read_csv(s4_dir / "leaderboard_8families.csv")
    assert len(lb) == 20
    assert lb["family"].nunique() == 8

    ens = json.loads((s4_dir / "ensemble_summary.json").read_text(encoding="utf-8"))
    assert float(ens["nested_primary"]["mean_298"]) > 0.620
    assert float(ens["layer2_ensemble"]["mean_298"]) > 0.610

    err_df = pd.read_csv(s4_dir / "oof_error_analysis.csv")
    am = err_df[err_df["record_type"] == "slice_auth_missing"].copy()
    assert len(am) == 2
    am["key"] = am["slice_name"].astype(int)
    r0 = am.loc[am["key"] == 0].iloc[0]
    r1 = am.loc[am["key"] == 1].iloc[0]
    assert float(r1["mean_priority"]) < float(r0["mean_priority"])
    assert float(r1["kept_rate"]) < float(r0["kept_rate"])

    for arch in ("session2_primary_063234.csv", "session2_hedge_063457.csv"):
        p = cfg.submissions_dir / "archive" / arch
        assert p.exists(), f"Missing archived Session 2 submission: {p}"
        assert len(pd.read_csv(p)) == 596


def test_session6_artifacts_and_reproducibility() -> None:
    """Verify Session 6 WP4 deliverables, 0-error XLSX, 5 PNGs, PDF, and offline laptop reproducibility."""
    import hashlib
    import json
    import os

    import openpyxl
    from pypdf import PdfReader

    cfg = load_config("configs/session6.yaml")
    root = cfg.project_root
    s6_dir = root / "artifacts" / "session6"

    ens = json.loads((s6_dir / "ensemble_summary.json").read_text(encoding="utf-8"))
    assert ens["calibration_source"] == "nested_oof_raw"
    assert ens["strict_nested_calibration"] is True
    assert float(ens["nested_primary"]["mean_298"]) > 0.620
    assert float(ens["layer2_ensemble"]["mean_298"]) > 0.615

    # Verify 5-tab Excel workbook with 0 formula errors and 0 None cached values
    xlsx_path = root / "reports" / "tables" / "session6_final_experiments_and_error_analysis.xlsx"
    assert xlsx_path.exists(), f"Missing Session 6 workbook: {xlsx_path}"
    expected_tabs = [
        "Executive_6Session_Summary",
        "MultiFamily_Leaderboard_S6",
        "Optimization_4Round_Log",
        "PriorShift_And_Forensics",
        "OOF_Error_Analysis",
    ]
    wb_f = openpyxl.load_workbook(xlsx_path, data_only=False)
    wb_v = openpyxl.load_workbook(xlsx_path, data_only=True)
    assert wb_f.sheetnames == expected_tabs
    excel_errors = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "Err:")
    formula_count = 0
    for sname in wb_f.sheetnames:
        ws_f = wb_f[sname]
        ws_v = wb_v[sname]
        for row in ws_f.iter_rows():
            for cell in row:
                if isinstance(cell.value, str) and cell.value.startswith("="):
                    formula_count += 1
                    cached = ws_v[cell.coordinate].value
                    assert cached is not None, f"Uncached formula at {sname}!{cell.coordinate}"
                    if isinstance(cached, str):
                        assert not any(err in cached for err in excel_errors), (
                            f"Excel error at {sname}!{cell.coordinate}={cached}"
                        )
    assert formula_count > 100

    # Verify all 5 Session 6 300-DPI PNG figures
    expected_figs = (
        "fig1_session6_enrichment_citation_parity.png",
        "fig2_session6_six_session_progression.png",
        "fig3_session6_multifamily_leaderboard_corr.png",
        "fig4_session6_nested_calibration_qr_tradeoff.png",
        "fig5_session6_submission_forensics_comparison.png",
    )
    for fn in expected_figs:
        fp = root / "reports" / "figures" / fn
        assert fp.exists() and fp.stat().st_size > 50_000, f"Invalid/missing figure: {fp}"

    # Verify non-empty REPORT.pdf
    pdf_path = root / "reports" / "REPORT.pdf"
    assert pdf_path.exists() and pdf_path.stat().st_size > 100_000
    reader = PdfReader(str(pdf_path))
    assert len(reader.pages) >= 5
    total_chars = sum(len((p.extract_text() or "").strip()) for p in reader.pages)
    assert total_chars > 5000

    # Verify offline laptop evaluation reproduces exact Session 6 archive SHA-256 checksums
    # without overwriting active Session 8 submissions on disk.
    def _sha256(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    prim_path = cfg.submissions_dir / "submission.csv"
    hedge_path = cfg.submissions_dir / "submission_hedge.csv"
    arch_prim = cfg.submissions_dir / "archive" / "session6_primary_064975.csv"
    arch_hedge = cfg.submissions_dir / "archive" / "session6_hedge_065023.csv"
    assert arch_prim.exists() and arch_hedge.exists()

    orig_prim_bytes = prim_path.read_bytes() if prim_path.exists() else None
    orig_hedge_bytes = hedge_path.read_bytes() if hedge_path.exists() else None

    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    try:
        proc = subprocess.run(
            [
                sys.executable,
                str(root / "main.py"),
                "--mode",
                "evaluate",
                "--config",
                "configs/session6.yaml",
                "--profile",
                "laptop",
                "--seed",
                "42",
            ],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        assert "nested_oof_raw" in proc.stdout
        assert _sha256(prim_path) == _sha256(arch_prim)
        assert _sha256(hedge_path) == _sha256(arch_hedge)
    finally:
        if orig_prim_bytes is not None:
            prim_path.write_bytes(orig_prim_bytes)
        if orig_hedge_bytes is not None:
            hedge_path.write_bytes(orig_hedge_bytes)


def test_session8_artifacts_antidrift_and_reproducibility() -> None:
    """Verify Session 8 WP4 deliverables, 0-error XLSX, 5 PNGs, PDF, Anti-Drift & offline laptop reproducibility."""
    import hashlib
    import json
    import os

    import openpyxl
    from pypdf import PdfReader

    from src.features.stage2_full2494_bridge import load_session8_settings

    cfg = load_config("configs/session8.yaml")
    s8 = load_session8_settings(cfg, config_path="configs/session8.yaml")
    root = cfg.project_root
    s8_dir = Path(s8["artifacts_s8_dir"])

    for fname in (
        "ensemble_summary.json",
        "optimization_log.json",
        "leaderboard_session8.csv",
        "prior_shift_audit.csv",
        "oof_and_test_predictions.npz",
        "oof_error_analysis.csv",
    ):
        assert (s8_dir / fname).exists(), f"Missing Session 8 artifact: {s8_dir / fname}"

    ens = json.loads((s8_dir / "ensemble_summary.json").read_text(encoding="utf-8"))
    assert ens["calibration_source"] == "nested_oof_raw"
    assert ens["strict_nested_calibration"] is True
    assert float(ens["nested_primary"]["mean_298"]) > 0.624
    assert float(ens["layer2_ensemble"]["mean_298"]) > 0.620

    # Verify 5-tab Excel workbook with 0 formula errors, 0 None cached values, and Arial font
    xlsx_path = root / "reports" / "tables" / "session8_final_experiments_and_error_analysis.xlsx"
    assert xlsx_path.exists(), f"Missing Session 8 workbook: {xlsx_path}"
    expected_tabs = [
        "Executive_8Session_Summary",
        "MultiFamily_Leaderboard_S8",
        "PriorShift_And_DualSlot",
        "Subvenue_LicCav_Lift",
        "OOF_Error_Analysis_S8",
    ]
    wb_f = openpyxl.load_workbook(xlsx_path, data_only=False)
    wb_v = openpyxl.load_workbook(xlsx_path, data_only=True)
    assert wb_f.sheetnames == expected_tabs
    excel_errors = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "Err:")
    formula_count = 0
    for sname in wb_f.sheetnames:
        ws_f = wb_f[sname]
        ws_v = wb_v[sname]
        for row in ws_f.iter_rows():
            for cell in row:
                if cell.value is not None and cell.font is not None and cell.font.name:
                    assert cell.font.name == "Arial", f"Non-Arial font at {sname}!{cell.coordinate}: {cell.font.name}"
                if isinstance(cell.value, str) and cell.value.startswith("="):
                    formula_count += 1
                    cached = ws_v[cell.coordinate].value
                    assert cached is not None, f"Uncached formula at {sname}!{cell.coordinate}"
                    if isinstance(cached, str):
                        assert not any(err in cached for err in excel_errors), (
                            f"Excel error at {sname}!{cell.coordinate}={cached}"
                        )
    assert formula_count > 100

    # Verify all 5 Session 8 300-DPI PNG figures
    expected_figs = (
        "fig1_session8_deep_enrichment_v3_signal.png",
        "fig2_session8_eight_session_progression.png",
        "fig3_session8_multifamily_leaderboard_corr.png",
        "fig4_session8_calibration_antidrift_qr.png",
        "fig5_session8_submission_forensics_s8_vs_s6.png",
    )
    for fn in expected_figs:
        fp = root / "reports" / "figures" / fn
        assert fp.exists() and fp.stat().st_size > 50_000, f"Invalid/missing figure: {fp}"

    # Verify non-empty REPORT.pdf and archived Session 6 submissions
    pdf_path = root / "reports" / "REPORT.pdf"
    assert pdf_path.exists() and pdf_path.stat().st_size > 100_000
    reader = PdfReader(str(pdf_path))
    assert len(reader.pages) >= 5
    total_chars = sum(len((p.extract_text() or "").strip()) for p in reader.pages)
    assert total_chars > 5000

    for arch in ("session6_primary_064975.csv", "session6_hedge_065023.csv"):
        ap = cfg.submissions_dir / "archive" / arch
        assert ap.exists() and len(pd.read_csv(ap)) == 596

    # Anti-Drift & forensic verification directly from configs/session8.yaml
    opt_cfg = s8["optimization_s8"]
    prim_cfg = opt_cfg["primary_anti_drift"]
    hdg_cfg = opt_cfg["hedge_anti_drift"]

    _, test_clean, sample_sub = _load_test_forensics()
    prim_path = cfg.submissions_dir / "submission.csv"
    hedge_path = cfg.submissions_dir / "submission_hedge.csv"
    prim_df = pd.read_csv(prim_path)
    hedge_df = pd.read_csv(hedge_path)

    for label, sub_df, ad_cfg in (("primary", prim_df, prim_cfg), ("hedge", hedge_df, hdg_cfg)):
        assert list(sub_df.columns) == ["id", "priority"]
        assert len(sub_df) == 596
        assert sub_df["id"].astype(int).tolist() == sample_sub["id"].astype(int).tolist()
        m = test_clean[["id", "venue", "is_author_missing", "is_non_paper_header"]].merge(sub_df, on="id", how="left")
        prios = m["priority"].to_numpy(dtype=np.float64)
        assert np.all(np.isfinite(prios)) and np.all(prios >= 0.0)
        assert np.all(prios[m["is_non_paper_header"].to_numpy() == 1] == 0.0)
        assert float(m.loc[m["id"] == 1372, "priority"].iloc[0]) > 0.0
        assert float(m.loc[m["id"] == 1626, "priority"].iloc[0]) > 0.0
        kept_pct = 100.0 * float(np.mean(prios > 0.0))
        assert float(ad_cfg["kept_min_pct"]) <= kept_pct <= float(ad_cfg["kept_max_pct"]), (
            f"{label} kept_pct={kept_pct:.2f}% outside [{ad_cfg['kept_min_pct']}, {ad_cfg['kept_max_pct']}]"
        )
        lpnmr_pct = 100.0 * float((m.loc[m["venue"] == "lpnmr", "priority"] > 0.0).mean())
        assert lpnmr_pct < float(ad_cfg["max_lpnmr_pct"])
        if "lics_min_pct" in ad_cfg and "lics_max_pct" in ad_cfg:
            lics_pct = 100.0 * float((m.loc[m["venue"] == "lics", "priority"] > 0.0).mean())
            assert float(ad_cfg["lics_min_pct"]) <= lics_pct <= float(ad_cfg["lics_max_pct"])
        am1 = m.loc[m["is_author_missing"] == 1, "priority"]
        am0 = m.loc[m["is_author_missing"] == 0, "priority"]
        assert float((am1 > 0.0).mean()) < float((am0 > 0.0).mean())
        assert float(am1.mean()) < float(ad_cfg["max_mean_prio"])
        assert float(prios.mean()) < float(ad_cfg["max_mean_prio"])

    delta_pp = 100.0 * float((prim_df["priority"] > 0.0).mean() - (hedge_df["priority"] > 0.0).mean())
    assert (
        float(hdg_cfg["delta_below_primary_min_pp"]) - 1e-6
        <= delta_pp
        <= float(hdg_cfg["delta_below_primary_max_pp"]) + 1e-6
    )

    # Verify offline laptop evaluation reproduces byte-identical SHA-256 checksums
    def _sha256(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    sha_prim_before = _sha256(prim_path)
    sha_hedge_before = _sha256(hedge_path)

    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            str(root / "main.py"),
            "--mode",
            "evaluate",
            "--config",
            "configs/session8.yaml",
            "--profile",
            "laptop",
            "--seed",
            "42",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert "nested_oof_raw" in proc.stdout
    assert _sha256(prim_path) == sha_prim_before
    assert _sha256(hedge_path) == sha_hedge_before

