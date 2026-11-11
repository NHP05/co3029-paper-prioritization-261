"""Central Command-Line Interface for Method-4 Unified HGT-SPECTER2-Dinkelbach-WCRC System."""

from __future__ import annotations
import os
import argparse
import sys

from src.utils.logger import get_logger
from src.utils.hardware_runtime import HardwareRuntime
from src.data.preprocessor import Preprocessor
from src.utils.doc_synchronizer import sync_uptodate_and_docs

logger = get_logger("Main")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Method-4: Unified HGT-SPECTER2-Dinkelbach-WCRC Paper Prioritization System"
    )
    parser.add_argument(
        "--mode",
        choices=["all", "enrich", "eda", "train_cv", "inference", "verify", "loop"],
        default="all",
        help="Execution mode (default: all)",
    )
    parser.add_argument(
        "--profile",
        choices=["primary", "portable"],
        default=None,
        help="Hardware execution profile override ('primary' for RTX 5070 Ti PC, 'portable' for Ryzen 8845HS Laptop)",
    )
    args = parser.parse_args()

    # 1. Setup hardware and deterministic seeds
    profile, device = HardwareRuntime.setup(force_profile=args.profile)
    logger.info(f"Initialized Method-4 Execution Profile: {profile} on device: {device}")

    # 2. Ensure data/processed/ is populated from read-only data/raw/
    df_train_proc, df_test_proc = Preprocessor.ensure_processed_data()

    if args.mode == "loop":
        from scripts.run_autonomous_loop import AutonomousLoopEngine
        logger.info("Executing Autonomous Loop Engineering mode (Level 4)...")
        engine = AutonomousLoopEngine()
        engine.run_loop()
        return

    if args.mode in ("all", "eda"):
        from scripts.run_eda import run_eda
        logger.info("Executing EDA mode on data/processed/...")
        run_eda()

    if args.mode in ("all", "enrich"):
        from src.data.scholarly_enrichment import ScholarlyEnrichment
        import pandas as pd
        logger.info("Executing Scholarly Enrichment mode for all 3,090 papers from data/processed/...")
        enricher = ScholarlyEnrichment()
        cached = enricher.load_cache()
        has_rich_abs = (cached["abstract_or_tldr"].fillna("").str.len() > 20).sum() if cached is not None else 0
        if cached is None or has_rich_abs < 1000:
            all_df = pd.concat([df_train_proc, df_test_proc], ignore_index=True)
            enricher.enrich_collection(all_df)
        else:
            logger.info(f"Loaded existing rich scholarly metadata cache ({len(cached)} rows, {has_rich_abs} real abstracts).")

    cv_artifacts = None
    if args.mode in ("all", "train_cv"):
        from scripts.run_train_cv import run_cv
        logger.info("Executing Method-4 8-Fold Train CV mode...")
        cv_artifacts = run_cv()

    if args.mode == "all" and cv_artifacts is not None:
        from src.inference.submission_generator import SubmissionGenerator
        logger.info("Generating Method-4 unified submission using trained production model...")
        gen = SubmissionGenerator()
        gen.generate(
            feature_pipeline=cv_artifacts["pipeline"],
            method4_trainer=cv_artifacts["method4_trainer"],
            vy_calibrator=cv_artifacts["vy_calibrator"],
            gatekeeper=cv_artifacts.get("gatekeeper"),
        )
    elif args.mode == "inference":
        from scripts.run_inference import run_inference
        logger.info("Executing standalone Method-4 Inference mode...")
        run_inference()

    if args.mode in ("all", "verify"):
        logger.info("Executing Method-4 Verification mode...")
        if os.path.exists("submissions/submission_safe_monotonic.csv"):
            try:
                os.remove("submissions/submission_safe_monotonic.csv")
                logger.info("Removed deprecated auxiliary submission file: submissions/submission_safe_monotonic.csv")
            except Exception as e:
                logger.warning(f"Could not remove submission_safe_monotonic.csv: {e}")

        from src.inference.submission_generator import SubmissionGenerator
        import pandas as pd
        if os.path.exists("submissions/submission.csv"):
            sub_df = pd.read_csv("submissions/submission.csv")
            gen = SubmissionGenerator()
            gen.verify_submission(sub_df, df_test_proc)
            logger.info("Verification completed successfully: submissions/submission.csv is 100% compliant!")

        # Regenerate all empirical publication figures
        from scripts.generate_figures import generate_all_figures
        logger.info("Regenerating all empirical publication figures...")
        generate_all_figures()

    # Auto-synchronize uptodate.md after every run
    sync_uptodate_and_docs()
    logger.info("Method-4 workflow completed successfully!")


if __name__ == "__main__":
    main()
