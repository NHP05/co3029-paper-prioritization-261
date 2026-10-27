"""Central Command-Line Interface for Method 3 Paper Prioritization System."""

from __future__ import annotations
import argparse
import sys

from src.utils.logger import get_logger
from src.utils.hardware_runtime import HardwareRuntime

logger = get_logger("Main")


def main() -> None:
    parser = argparse.ArgumentParser(description="Method 3: Bilevel Dinkelbach-Rearrangement Fractional Optimizer (BDRFO)")
    parser.add_argument(
        "--mode",
        choices=["all", "enrich", "eda", "train_cv", "inference", "verify"],
        default="all",
        help="Execution mode (default: all)",
    )
    parser.add_argument(
        "--profile",
        choices=["primary", "portable"],
        default=None,
        help="Hardware execution profile override",
    )
    args = parser.parse_args()

    # Setup hardware and seeds
    profile, device = HardwareRuntime.setup(force_profile=args.profile)
    logger.info(f"Initialized Method 3 Execution Profile: {profile} on device: {device}")

    if args.mode in ("all", "eda"):
        from scripts.run_eda import run_eda
        logger.info("Executing EDA mode...")
        run_eda()

    if args.mode in ("all", "enrich"):
        from src.data.scholarly_enrichment import ScholarlyEnrichment
        from src.data.preprocessor import Preprocessor
        import pandas as pd
        logger.info("Executing Scholarly Enrichment mode...")
        raw_df = pd.read_csv("data/raw/train.csv")
        proc_df = Preprocessor.process_dataframe(raw_df)
        enricher = ScholarlyEnrichment()
        enricher.enrich(proc_df)

    if args.mode in ("all", "train_cv"):
        from scripts.run_train_cv import run_cv
        logger.info("Executing Train CV mode...")
        run_cv()

    if args.mode in ("all", "inference"):
        from scripts.run_inference import run_inference
        logger.info("Executing Inference mode...")
        run_inference()

    if args.mode in ("all", "verify"):
        logger.info("Executing Verification mode...")
        from src.inference.submission_generator import SubmissionGenerator
        from src.data.rtf_cleaner import RTFCleaner
        from src.data.preprocessor import Preprocessor
        import pandas as pd
        if os.path.exists("submissions/submission.csv"):
            sub_df = pd.read_csv("submissions/submission.csv")
            test_raw = RTFCleaner.clean_test_csv("data/raw/Test.csv")
            test_proc = Preprocessor.process_dataframe(test_raw)
            gen = SubmissionGenerator()
            gen.verify_submission(sub_df, test_proc)
            logger.info("Verification completed successfully: submissions/submission.csv is 100% compliant!")

    logger.info("Workflow completed successfully!")


if __name__ == "__main__":
    import os
    main()
