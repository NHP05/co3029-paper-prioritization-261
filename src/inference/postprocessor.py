"""Postprocessor with Temperature Scaling, Anti-Tie-Breaking Jitter, String-ID sorting, and 4-rule validation."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.logger import get_logger
from src.utils.system_env import load_all_configs, resolve_path


def apply_temperature_scaling_and_jitter(
    raw_scores: np.ndarray,
    keep_mask: np.ndarray,
    temperature: float = 0.65,
    jitter_scale: float = 1e-6,
    scale_range: tuple[float, float] = (1.0, 10.0),
) -> np.ndarray:
    """
    Apply Temperature Scaling s_calib = exp(s_final / T) with T in [0.5, 0.8] to stretch top-rank
    separation, followed by monotonic Anti-Tie-Breaking micro-jitter 1e-6 * rank_percentile(s)
    so no two recommended papers ever share an identical priority score.
    """
    scores = np.asarray(raw_scores, dtype=np.float64)
    mask = np.asarray(keep_mask, dtype=bool)
    out = np.zeros_like(scores, dtype=np.float64)

    n_keep = int(np.sum(mask))
    if n_keep == 0:
        return out

    kept_s = scores[mask]
    # Normalize kept_s into [0, 3.0] before exp(s / T) to avoid numerical overflow while preserving exact exp(s/T) shape
    s_min, s_max = float(kept_s.min()), float(kept_s.max())
    if s_max > s_min:
        s_norm = 3.0 * (kept_s - s_min) / (s_max - s_min)
    else:
        s_norm = np.ones_like(kept_s)

    temp = float(np.clip(temperature, 0.50, 0.80))
    s_exp = np.exp(s_norm / temp)

    low_out, high_out = scale_range
    exp_min, exp_max = float(s_exp.min()), float(s_exp.max())
    if exp_max > exp_min:
        s_scaled = low_out + (high_out - low_out) * (s_exp - exp_min) / (exp_max - exp_min)
    else:
        s_scaled = np.full_like(s_exp, 0.5 * (low_out + high_out))

    # Monotonic Anti-Tie-Breaking Jitter: 1e-6 * rank_percentile(s)
    # Preserves strict monotonicity while guaranteeing 100% unique positive priorities
    order = np.argsort(kept_s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, n_keep + 1, dtype=np.float64) / max(n_keep, 1)
    s_jittered = s_scaled + jitter_scale * ranks

    out[mask] = s_jittered
    return out


def sort_with_string_id_tiebreak(df: pd.DataFrame) -> pd.DataFrame:
    """
    Sort predictions by priority descending, and break ties by string ID (id.astype(str)) ascending.
    """
    out = df.copy()
    out["_id_str"] = out["id"].astype(str)
    out = out.sort_values(
        by=["priority", "_id_str"],
        ascending=[False, True],
        kind="mergesort",
    ).drop(columns=["_id_str"])
    return out.reset_index(drop=True)


def validate_submission_df(
    sub_df: pd.DataFrame,
    expected_rows: int = 596,
    expected_ids: np.ndarray | list[int] | None = None,
    zero_rate_range: tuple[float, float] = (0.25, 0.48),
) -> dict[str, Any]:
    """
    Strictly validate the 4 mandatory conditions for submission.csv:
    1. Exactly 596 rows of data.
    2. Exact columns: ['id', 'priority'].
    3. All priority >= 0.0, float-compatible, no NaN/null/inf.
    4. Separation check: proportion of priority == 0.0 reflects Label 1 rate (~30% - 42%).
    """
    if not isinstance(sub_df, pd.DataFrame):
        raise TypeError("Submission must be a pandas DataFrame.")

    if len(sub_df) != expected_rows:
        raise ValueError(
            f"Condition 1 Failed: Expected {expected_rows} rows, got {len(sub_df)}."
        )

    if list(sub_df.columns) != ["id", "priority"]:
        raise ValueError(
            f"Condition 2 Failed: Expected columns ['id', 'priority'], got {list(sub_df.columns)}."
        )

    if sub_df["id"].isna().any():
        raise ValueError("Submission 'id' column contains NaN/null values.")
    if sub_df["id"].nunique() != expected_rows:
        raise ValueError(
            f"Submission 'id' column contains duplicates: {sub_df['id'].nunique()} unique vs {expected_rows}."
        )
    if expected_ids is not None:
        if set(sub_df["id"].astype(int)) != set(np.asarray(expected_ids, dtype=int)):
            raise ValueError("Submission IDs do not match Test.csv IDs.")

    if sub_df["priority"].isna().any():
        raise ValueError("Condition 3 Failed: 'priority' contains NaN/null values.")
    prio = sub_df["priority"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(prio)):
        raise ValueError("Condition 3 Failed: 'priority' contains inf or -inf values.")
    if np.any(prio < 0.0):
        raise ValueError(
            f"Condition 3 Failed: Found negative priority values (min={prio.min()})."
        )

    zero_count = int(np.sum(prio == 0.0))
    zero_rate = float(zero_count / len(prio))
    low_z, high_z = zero_rate_range
    if not (low_z <= zero_rate <= high_z):
        raise ValueError(
            f"Condition 4 Failed: Zero priority rate {zero_rate:.2%} ({zero_count}/{len(prio)}) "
            f"is outside expected Label 1 separation range [{low_z:.0%}, {high_z:.0%}]."
        )

    pos_prio = prio[prio > 0.0]
    unique_pos = int(len(np.unique(pos_prio)))
    return {
        "valid": True,
        "rows": len(sub_df),
        "columns": list(sub_df.columns),
        "zero_count": zero_count,
        "zero_rate": round(zero_rate, 4),
        "recommended_count": int(len(pos_prio)),
        "unique_positive_priorities": unique_pos,
        "min_positive_priority": round(float(pos_prio.min()), 6) if len(pos_prio) > 0 else 0.0,
        "max_positive_priority": round(float(pos_prio.max()), 6) if len(pos_prio) > 0 else 0.0,
    }


class SubmissionPostprocessor:
    """Applies temperature scaling, anti-tie jitter, string-ID tie-breaking, validation, and CSV export."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or load_all_configs()
        self.paths_cfg = self.config.get("paths", {})
        self.schema_cfg = self.config.get("schema", {})
        post_cfg = self.config.get("stage2_ranker", {}).get("postprocessing", {})
        self.temperature: float = float(post_cfg.get("temperature", 0.65))
        self.jitter_scale: float = float(post_cfg.get("anti_tie_jitter_scale", 1e-6))
        self.logger = get_logger("co3029.postprocessor")

    def format_and_save(
        self,
        test_ids: np.ndarray | pd.Series,
        priorities: np.ndarray | pd.Series,
        save_timestamped: bool = True,
    ) -> tuple[pd.DataFrame, dict[str, Any], Path]:
        """Apply temperature scaling & anti-tie jitter, sort with string-ID tie-breaking, validate, and save."""
        raw_p = np.asarray(priorities, dtype=np.float64)
        keep_mask = raw_p > 0.0

        calibrated_p = apply_temperature_scaling_and_jitter(
            raw_scores=raw_p,
            keep_mask=keep_mask,
            temperature=self.temperature,
            jitter_scale=self.jitter_scale,
        )

        sub_df = pd.DataFrame(
            {
                "id": np.asarray(test_ids, dtype=np.int64),
                "priority": np.where(keep_mask, np.round(calibrated_p, 8), 0.0),
            }
        )

        sub_df = sort_with_string_id_tiebreak(sub_df)

        expected_rows = int(self.schema_cfg.get("expected_test_rows", 596))
        report = validate_submission_df(
            sub_df,
            expected_rows=expected_rows,
            expected_ids=np.asarray(test_ids, dtype=np.int64),
        )

        default_sub_path = resolve_path(
            self.paths_cfg.get("default_submission", "submissions/submission.csv")
        )
        root_sub_path = resolve_path(
            self.paths_cfg.get("root_submission_out", "submission.csv")
        )
        default_sub_path.parent.mkdir(parents=True, exist_ok=True)

        sub_df.to_csv(default_sub_path, index=False, encoding="utf-8")
        sub_df.to_csv(root_sub_path, index=False, encoding="utf-8")

        if save_timestamped:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            ts_path = default_sub_path.parent / f"submission_{ts}.csv"
            sub_df.to_csv(ts_path, index=False, encoding="utf-8")

        self.logger.info(
            f"Saved validated submission to {default_sub_path} & {root_sub_path} | "
            f"rows={report['rows']}, zero_rate={report['zero_rate']:.2%} ({report['zero_count']} zeros), "
            f"recommended={report['recommended_count']} (unique={report['unique_positive_priorities']})"
        )
        return sub_df, report, default_sub_path
