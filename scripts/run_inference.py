"""Zero-leakage test inference script generating canonical submissions/submission.csv."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts._runtime_utils import (
    build_fold_datasets,
    load_clean_enriched_folds,
    load_config,
    resolve_runtime_settings,
)
from src.inference.submission_generator import SubmissionGenerator
from src.models.method4_unified_trainer import Method4UnifiedTrainer
from src.utils.hardware_runtime import HardwareRuntime
from src.utils.logger import get_logger

logger = get_logger("Scripts.Inference")


def run_inference(args: argparse.Namespace) -> pd.DataFrame:
    """Loads persisted posteriors (or trains CV if allowed), solves MBR, and validates output."""
    cfg = load_config(args.config)
    settings = resolve_runtime_settings(
        cfg,
        cache_dir=args.cache_dir,
        checkpoint_dir=args.checkpoint_dir,
        output_path=args.output,
    )
    profile, device = HardwareRuntime.setup(cpu_only=args.cpu_replay, seed=settings["seed"])
    logger.info(f"Inference started | profile={profile} | device={device} | cpu_replay={args.cpu_replay}")

    ckpt_dir = Path(settings["checkpoint_dir"])
    npz_path = ckpt_dir / "oof_and_test_bundle.npz"
    if npz_path.exists():
        bundle = Method4UnifiedTrainer.load_artifacts(checkpoint_dir=str(ckpt_dir))
    elif args.train_if_missing and not args.cpu_replay:
        logger.info("No saved model bundle found; running 8-fold CV training before inference...")
        train_df, test_df, folds_df = load_clean_enriched_folds(settings, allow_network=False)
        fold_datasets = build_fold_datasets(
            train_df, test_df, folds_df, settings, cpu_replay=args.cpu_replay
        )
        trainer = Method4UnifiedTrainer(
            config=cfg,
            cpu_replay=args.cpu_replay,
            checkpoint_dir=str(ckpt_dir),
            random_state=settings["seed"],
        )
        bundle = trainer.fit_cv(fold_datasets, save_artifacts=True)
    else:
        raise FileNotFoundError(
            f"Saved model bundle not found at {npz_path}. Run scripts/run_train_cv.py first."
        )

    use_mbr = False if args.no_mbr else settings["mbr_enabled"]
    mbr_scenarios = args.mbr_scenarios if args.mbr_scenarios is not None else settings["mbr_scenarios"]

    gen = SubmissionGenerator(
        sample_submission_path=settings["sample_submission"],
        output_path=settings["final_submission"],
        min_priority=settings["min_priority"],
        max_priority=settings["max_priority"],
        mbr_scenarios=mbr_scenarios,
        use_mbr=use_mbr,
        min_separation=settings["min_separation"],
        seed=settings["mbr_seed"],
    )
    sub_df = gen.generate(
        artifacts=bundle,
        reoptimize=True,
        output_path=settings["final_submission"],
    )

    test_ids = np.asarray(bundle["test_ids"], dtype=np.int64)
    fm_raw = np.asarray(bundle["is_frontmatter_test"], dtype=bool)
    fm_map: Dict[int, bool] = dict(zip(test_ids.tolist(), fm_raw.tolist()))
    fm_aligned = np.array([fm_map[int(tid)] for tid in sub_df["id"]], dtype=bool)
    diag = gen.verify_submission(sub_df, is_frontmatter=fm_aligned)

    logger.info(
        f"Verified submission -> {settings['final_submission']} | total={diag['n_total']} "
        f"| active={diag['n_active']} | excluded={diag['n_excluded']} "
        f"| range=[{diag['min_active_priority']:.6f}, {diag['max_active_priority']:.6f}] "
        f"| min_gap={diag['min_gap']:.6f}"
    )
    return sub_df


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Method-4 Canonical Submission Inference")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config path")
    parser.add_argument("--cpu-replay", action="store_true", help="Deterministic CPU-only replay mode")
    parser.add_argument("--cache-dir", type=str, default=None, help="Artifacts cache directory")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Model artifact directory")
    parser.add_argument("--output", type=str, default=None, help="Submission CSV output path")
    parser.add_argument("--no-mbr", action="store_true", help="Use Dinkelbach mask without MBR")
    parser.add_argument("--mbr-scenarios", type=int, default=None, help="Override MC298-MBR scenario count")
    parser.add_argument(
        "--train-if-missing",
        action="store_true",
        help="Train 8-fold CV if oof_and_test_bundle.npz does not exist (disabled in --cpu-replay)",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    run_inference(parse_args())
