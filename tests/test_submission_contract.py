"""Strict contract tests for SubmissionGenerator and submissions/submission.csv."""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.data.preprocessor import Preprocessor
from src.data.rtf_cleaner import RTFCleaner
from src.inference.submission_generator import SubmissionGenerator
from src.metrics.competition_metric import CompetitionMetric

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_submission_generator_contract_synthetic_596(tmp_path: Path) -> None:
    """SubmissionGenerator outputs tie-free [0.50, 0.99] active rows and 0.0 on frontmatter/excluded."""
    tmpl_path = os.path.join(REPO_ROOT, "data/raw/Submission.csv")
    tmpl_df = pd.read_csv(tmpl_path)
    test_proc = Preprocessor.process_dataframe(
        RTFCleaner.clean_test_csv(os.path.join(REPO_ROOT, "data/raw/Test.csv"))
    )

    test_ids = test_proc["id"].to_numpy(dtype=np.int64)
    n = len(test_ids)
    assert n == 596

    rng = np.random.default_rng(17)
    is_fm = test_proc["is_frontmatter"].to_numpy(dtype=bool)
    venues = test_proc["venue"].to_numpy(dtype=object)

    # Deliberately introduce duplicate calibrated g_hat values to exercise tie-breaking
    logits = rng.normal(0.0, 1.0, size=(n, 5))
    logits[:300, 2:] += 1.4
    logits[300:, 0] += 1.6
    exp_l = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs_5 = exp_l / np.sum(exp_l, axis=1, keepdims=True)
    probs_5[is_fm] = np.array([1.0, 0.0, 0.0, 0.0, 0.0])

    r_hat = np.sum(probs_5[:, 1:], axis=1)
    g_hat = probs_5 @ np.array([0.0, 0.25, 0.50, 0.75, 1.0])
    # Quantize g_hat into coarse plateaus so Venn-Abers ties occur
    g_hat = np.round(g_hat * 20.0) / 20.0
    raw_meta_g = g_hat + rng.uniform(0.0, 1e-3, size=n)
    r_hat[is_fm] = 0.0
    g_hat[is_fm] = 0.0
    raw_meta_g[is_fm] = 0.0

    out_csv = tmp_path / "submission.csv"
    gen = SubmissionGenerator(
        sample_submission_path=tmpl_path,
        output_path=out_csv,
        min_priority=0.50,
        max_priority=0.99,
        mbr_scenarios=40,
        use_mbr=True,
        seed=42,
    )
    df_out = gen.generate(
        test_ids=test_ids,
        probs_5class=probs_5,
        r_hat=r_hat,
        g_hat=g_hat,
        raw_meta_g=raw_meta_g,
        is_frontmatter=is_fm,
        venues=venues,
        reoptimize=True,
        output_path=out_csv,
    )

    assert out_csv.is_file()
    assert len(df_out) == 596
    assert list(df_out.columns) == ["id", "priority"]
    assert np.array_equal(df_out["id"].to_numpy(dtype=np.int64), tmpl_df["id"].to_numpy(dtype=np.int64))

    prios = df_out["priority"].to_numpy(dtype=np.float64)
    assert np.all(np.isfinite(prios))
    assert np.all(prios >= 0.0)

    fm_map = dict(zip(test_ids.tolist(), is_fm.tolist()))
    fm_aligned = np.array([fm_map[int(tid)] for tid in df_out["id"]], dtype=bool)
    assert np.all(prios[fm_aligned] == 0.0)

    pos = prios[prios > 0.0]
    assert len(pos) > 0
    assert np.all((pos >= 0.50 - 1e-9) & (pos <= 0.99 + 1e-9))
    is_valid_tie, num_dup, min_delta = CompetitionMetric.check_tie_breaking(prios, min_separation=1e-4)
    assert is_valid_tie and num_dup == 0 and min_delta >= 1e-4


def test_canonical_submission_csv_contract_if_present() -> None:
    """Validate submissions/submission.csv against data/raw/Submission.csv and frontmatter rules."""
    sub_path = os.path.join(REPO_ROOT, "submissions/submission.csv")
    if not os.path.exists(sub_path):
        pytest.skip("submissions/submission.csv not yet generated. Run inference first.")

    tmpl_df = pd.read_csv(os.path.join(REPO_ROOT, "data/raw/Submission.csv"))
    sub_df = pd.read_csv(sub_path)
    test_proc = Preprocessor.process_dataframe(
        RTFCleaner.clean_test_csv(os.path.join(REPO_ROOT, "data/raw/Test.csv"))
    )

    assert len(sub_df) == 596, f"Expected 596 rows, found {len(sub_df)}"
    assert list(sub_df.columns) == ["id", "priority"], f"Invalid columns: {list(sub_df.columns)}"
    assert np.array_equal(
        sub_df["id"].to_numpy(dtype=np.int64),
        tmpl_df["id"].to_numpy(dtype=np.int64),
    ), "submissions/submission.csv IDs/order must match data/raw/Submission.csv exactly"

    prios = sub_df["priority"].to_numpy(dtype=np.float64)
    assert np.all(np.isfinite(prios)), "Submission contains NaN or Inf"
    assert np.all(prios >= 0.0), "Submission contains negative priority"

    fm_map = dict(zip(test_proc["id"].astype(int), test_proc["is_frontmatter"].astype(bool)))
    fm_aligned = np.array([fm_map[int(tid)] for tid in sub_df["id"]], dtype=bool)
    assert np.all(prios[fm_aligned] == 0.0), "Frontmatter rows must have deterministic priority 0.0"

    pos = prios[prios > 0.0]
    assert 0 < len(pos) < 596
    assert np.all((pos >= 0.50 - 1e-9) & (pos <= 0.99 + 1e-9)), (
        f"Active priorities [{pos.min():.6f}, {pos.max():.6f}] outside [0.50, 0.99]"
    )
    is_valid_tie, num_dup, min_delta = CompetitionMetric.check_tie_breaking(prios, min_separation=1e-4)
    assert is_valid_tie and num_dup == 0 and min_delta >= 1e-4, (
        f"Tie-break check failed: num_dup={num_dup}, min_delta={min_delta}"
    )

    gen = SubmissionGenerator(sample_submission_path=os.path.join(REPO_ROOT, "data/raw/Submission.csv"))
    gen.verify_submission(sub_df, template_ids=tmpl_df["id"].to_numpy(dtype=np.int64), is_frontmatter=fm_aligned)
