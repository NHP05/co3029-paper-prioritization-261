"""Zero-leakage Method-4 submission generator powered by Dinkelbach + MC298 MBR."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np
import pandas as pd

from src.optimization.dinkelbach_wcrc_solver import (
    DinkelbachWCRCSolver,
    MC298MBRSolver,
)
from src.utils.logger import get_logger

logger = get_logger("Method4.SubmissionGenerator")


class SubmissionGenerator:
    """Generates exact id,priority Submission.csv from calibrated posteriors & MBR solver."""

    def __init__(
        self,
        sample_submission_path: str | Path = "data/raw/Submission.csv",
        output_path: str | Path = "submissions/submission.csv",
        min_priority: float = 0.50,
        max_priority: float = 0.99,
        mbr_scenarios: int = 500,
        use_mbr: bool = True,
        min_separation: float = 1e-4,
        seed: int = 42,
    ) -> None:
        self.sample_submission_path = Path(sample_submission_path)
        self.output_path = Path(output_path)
        self.min_priority = float(min_priority)
        self.max_priority = float(max_priority)
        self.mbr_scenarios = int(mbr_scenarios)
        self.use_mbr = bool(use_mbr)
        self.min_separation = float(min_separation)
        self.seed = int(seed)
        self.last_diagnostics_: Dict[str, Any] = {}

    @staticmethod
    def _extract_bundle_inputs(
        artifacts: Optional[Dict[str, Any]],
        test_ids: Optional[np.ndarray],
        probs_5class: Optional[np.ndarray],
        r_hat: Optional[np.ndarray],
        g_hat: Optional[np.ndarray],
        raw_meta_g: Optional[np.ndarray],
        is_frontmatter: Optional[np.ndarray],
        venues: Optional[np.ndarray],
        active_mask: Optional[np.ndarray],
        gatekeeper: Optional[Any],
    ) -> Dict[str, Any]:
        """Normalizes inputs from Method4UnifiedTrainer bundle or direct keyword arrays."""
        bundle = artifacts or {}
        test_cal = bundle.get("test_calibrated", {})

        out_ids = bundle.get("test_ids") if test_ids is None else test_ids
        out_p5 = test_cal.get("probs_5class") if probs_5class is None else probs_5class
        out_r = test_cal.get("r_hat") if r_hat is None else r_hat
        out_g = test_cal.get("g_hat") if g_hat is None else g_hat
        out_raw_g = bundle.get("raw_meta_test_g") if raw_meta_g is None else raw_meta_g
        out_fm = bundle.get("is_frontmatter_test") if is_frontmatter is None else is_frontmatter
        out_venues = bundle.get("test_venues") if venues is None else venues

        out_mask = active_mask
        if out_mask is None and "test_mbr_mask" in bundle:
            out_mask = bundle["test_mbr_mask"]

        if out_ids is None or out_g is None:
            raise ValueError(
                "SubmissionGenerator.generate requires artifacts bundle or explicit test_ids and g_hat."
            )

        out_ids = np.asarray(out_ids, dtype=np.int64)
        n = len(out_ids)
        out_g = np.asarray(out_g, dtype=np.float64)
        if out_r is None:
            out_r = out_g.copy()
        else:
            out_r = np.asarray(out_r, dtype=np.float64)

        if out_raw_g is None:
            out_raw_g = out_g.copy()
        else:
            out_raw_g = np.asarray(out_raw_g, dtype=np.float64)

        if out_fm is None:
            if gatekeeper is not None and hasattr(gatekeeper, "is_frontmatter"):
                out_fm = np.asarray(gatekeeper.is_frontmatter, dtype=bool)
            else:
                out_fm = np.zeros(n, dtype=bool)
        else:
            out_fm = np.asarray(out_fm, dtype=bool)

        if out_venues is not None:
            out_venues = np.asarray(out_venues, dtype=object)

        if out_p5 is not None:
            out_p5 = np.asarray(out_p5, dtype=np.float64)

        return {
            "test_ids": out_ids,
            "probs_5class": out_p5,
            "r_hat": out_r,
            "g_hat": out_g,
            "raw_meta_g": out_raw_g,
            "is_frontmatter": out_fm,
            "venues": out_venues,
            "active_mask": None if out_mask is None else np.asarray(out_mask, dtype=bool),
        }

    def _map_priorities(
        self,
        ids: np.ndarray,
        active_mask: np.ndarray,
        g_hat: np.ndarray,
        raw_meta_g: np.ndarray,
        is_frontmatter: np.ndarray,
    ) -> np.ndarray:
        """Maps active papers strictly descending into [0.50, 0.99] and excluded/frontmatter to 0.0."""
        n = len(ids)
        eff_active = np.asarray(active_mask, dtype=bool) & (~np.asarray(is_frontmatter, dtype=bool))
        priorities = np.zeros(n, dtype=np.float64)

        active_idx = np.flatnonzero(eff_active)
        m = len(active_idx)
        if m == 0:
            return priorities

        # Sort strictly descending by calibrated g_hat, breaking Venn-Abers ties via continuous raw_meta_g and id
        ordered = sorted(
            active_idx.tolist(),
            key=lambda i: (-round(float(g_hat[i]), 12), -float(raw_meta_g[i]), str(ids[i])),
        )
        if m == 1:
            priorities[ordered[0]] = round(self.max_priority, 8)
            return priorities

        # Round to 8 decimal places while guaranteeing strict unique separation >= 1e-4
        grid = np.linspace(self.max_priority, self.min_priority, m, dtype=np.float64)
        grid = np.round(grid, 8)
        priorities[np.asarray(ordered, dtype=np.int64)] = grid
        return priorities

    def verify_submission(
        self,
        df_sub: pd.DataFrame | str | Path,
        template_ids: Optional[np.ndarray] = None,
        is_frontmatter: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Validates exact id,priority schema, zero exclusions, bounds, and tie-free gaps."""
        if isinstance(df_sub, (str, Path)):
            df = pd.read_csv(df_sub)
        else:
            df = df_sub.copy()

        if list(df.columns) != ["id", "priority"]:
            raise ValueError(f"Expected exact columns ['id', 'priority'], got {list(df.columns)}")

        if template_ids is None and self.sample_submission_path.exists():
            template_df = pd.read_csv(self.sample_submission_path)
            template_ids = template_df["id"].to_numpy(dtype=np.int64)

        sub_ids = df["id"].to_numpy(dtype=np.int64)
        if template_ids is not None:
            if len(sub_ids) != len(template_ids) or not np.array_equal(sub_ids, template_ids):
                raise ValueError("Submission id order or length does not match template Submission.csv!")

        prios = df["priority"].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(prios)):
            raise ValueError("Submission contains NaN or Inf priority values.")
        if np.any(prios < 0.0):
            raise ValueError("Submission contains negative priority values.")

        if is_frontmatter is not None:
            fm = np.asarray(is_frontmatter, dtype=bool)
            if len(fm) == len(prios) and np.any(prios[fm] != 0.0):
                raise ValueError("Frontmatter items must have exact priority == 0.0.")

        pos = np.sort(prios[prios > 0.0])[::-1]
        min_gap = float(np.min(-np.diff(pos))) if len(pos) >= 2 else float("inf")
        if len(pos) > 0:
            if float(np.min(pos)) < self.min_priority - 1e-9 or float(np.max(pos)) > self.max_priority + 1e-9:
                raise ValueError(
                    f"Active priorities [{np.min(pos):.6f}, {np.max(pos):.6f}] exceed "
                    f"[{self.min_priority}, {self.max_priority}]."
                )
        if len(pos) >= 2 and min_gap + 1e-12 < self.min_separation:
            raise ValueError(f"Adjacent active priorities separated by {min_gap:.2e} < {self.min_separation:.2e}")
        if len(np.unique(pos)) != len(pos):
            raise ValueError("Duplicate positive priorities detected.")

        n_active = int(len(pos))
        return {
            "n_total": int(len(prios)),
            "n_active": n_active,
            "n_excluded": int(len(prios) - n_active),
            "active_fraction": float(n_active / max(1, len(prios))),
            "min_active_priority": float(pos[-1]) if n_active > 0 else 0.0,
            "max_active_priority": float(pos[0]) if n_active > 0 else 0.0,
            "min_gap": min_gap,
        }

    def generate(
        self,
        artifacts: Optional[Dict[str, Any]] = None,
        *,
        test_ids: Optional[np.ndarray] = None,
        probs_5class: Optional[np.ndarray] = None,
        r_hat: Optional[np.ndarray] = None,
        g_hat: Optional[np.ndarray] = None,
        raw_meta_g: Optional[np.ndarray] = None,
        is_frontmatter: Optional[np.ndarray] = None,
        venues: Optional[np.ndarray] = None,
        active_mask: Optional[np.ndarray] = None,
        reoptimize: bool = False,
        gatekeeper: Optional[Any] = None,
        method4_trainer: Optional[Any] = None,
        vy_calibrator: Optional[Any] = None,
        feature_pipeline: Optional[Any] = None,
        output_path: Optional[str | Path] = None,
    ) -> pd.DataFrame:
        """Runs unconstrained Dinkelbach/MC298 MBR selection and writes validated Submission.csv."""
        del method4_trainer, vy_calibrator, feature_pipeline
        data = self._extract_bundle_inputs(
            artifacts=artifacts,
            test_ids=test_ids,
            probs_5class=probs_5class,
            r_hat=r_hat,
            g_hat=g_hat,
            raw_meta_g=raw_meta_g,
            is_frontmatter=is_frontmatter,
            venues=venues,
            active_mask=None if reoptimize else active_mask,
            gatekeeper=gatekeeper,
        )
        if reoptimize:
            data["active_mask"] = None

        ids = data["test_ids"]
        fm = data["is_frontmatter"]
        g_arr = data["g_hat"]
        r_arr = data["r_hat"]
        raw_g = data["raw_meta_g"]
        p5 = data["probs_5class"]
        venues_arr = data["venues"]
        mask = data["active_mask"]

        diag: Dict[str, Any] = {}
        if mask is None:
            dink = DinkelbachWCRCSolver()
            dink_mask, dink_diag = dink.solve(r_hat=r_arr, g_hat=g_arr, is_frontmatter=fm, ids=ids)
            diag["dinkelbach"] = dink_diag
            if self.use_mbr and p5 is not None:
                mbr = MC298MBRSolver(
                    n_scenarios=self.mbr_scenarios,
                    sample_size=min(298, len(ids)),
                    seed=self.seed,
                )
                mask, mbr_diag = mbr.solve(
                    probs_5class=p5,
                    g_hat=g_arr,
                    venues=venues_arr,
                    is_frontmatter=fm,
                    ids=ids,
                    init_active_mask=dink_mask,
                    r_hat=r_arr,
                )
                diag["mbr"] = mbr_diag
            else:
                mask = dink_mask
        mask = np.asarray(mask, dtype=bool) & (~fm)

        priorities = self._map_priorities(ids, mask, g_arr, raw_g, fm)

        df_out = pd.DataFrame({"id": ids, "priority": priorities})

        # Align strictly to exact data/raw/Submission.csv row order when present
        template_ids: Optional[np.ndarray] = None
        if self.sample_submission_path.exists():
            tmpl = pd.read_csv(self.sample_submission_path)
            template_ids = tmpl["id"].to_numpy(dtype=np.int64)
            if set(template_ids.tolist()) == set(ids.tolist()) and len(template_ids) == len(ids):
                df_out = df_out.set_index("id").loc[template_ids].reset_index()
                id_to_fm = {int(tid): bool(fval) for tid, fval in zip(ids, fm)}
                fm_aligned = np.array([id_to_fm[int(tid)] for tid in template_ids], dtype=bool)
            else:
                template_ids = ids
                fm_aligned = fm
        else:
            template_ids = ids
            fm_aligned = fm

        stats = self.verify_submission(df_out, template_ids=template_ids, is_frontmatter=fm_aligned)
        diag["submission_stats"] = stats
        self.last_diagnostics_ = diag

        out_file = Path(self.output_path if output_path is None else output_path)
        if self.sample_submission_path.exists() and out_file.resolve() == self.sample_submission_path.resolve():
            raise ValueError(f"Refusing to overwrite immutable template {self.sample_submission_path}")

        out_file.parent.mkdir(parents=True, exist_ok=True)
        df_out.to_csv(out_file, index=False, float_format="%.8f")
        logger.info(
            f"Generated {out_file} | total={stats['n_total']}, active={stats['n_active']} "
            f"({stats['active_fraction']:.3f}), min_gap={stats['min_gap']:.6f}"
        )
        return df_out
