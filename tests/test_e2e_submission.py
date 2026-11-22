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
