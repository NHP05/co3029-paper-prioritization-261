"""Central Command-Line Interface for Method 3 Paper Prioritization System."""

from __future__ import annotations
import os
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
        from src.data.rtf_cleaner import RTFCleaner
        import pandas as pd
        logger.info("Executing Scholarly Enrichment mode for all 3,090 papers (Train + Test)...")
        enricher = ScholarlyEnrichment()
        cached = enricher.load_cache()
        has_rich_abs = (cached["abstract_or_tldr"].fillna("").str.len() > 20).sum() if cached is not None else 0
        if cached is None or has_rich_abs < 1000:
            train_raw = RTFCleaner.clean_train_csv("data/raw/train.csv")
            test_raw = RTFCleaner.clean_test_csv("data/raw/Test.csv")
            train_proc = Preprocessor.process_dataframe(train_raw)
            test_proc = Preprocessor.process_dataframe(test_raw)
            all_df = pd.concat([train_proc, test_proc], ignore_index=True)
            enricher.enrich_collection(all_df)
        else:
            logger.info(f"Loaded existing rich scholarly metadata cache ({len(cached)} rows, {has_rich_abs} real abstracts).")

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
        # Clean up any residual deprecated submission file
        if os.path.exists("submissions/submission_safe_monotonic.csv"):
            try:
                os.remove("submissions/submission_safe_monotonic.csv")
                logger.info("Removed deprecated auxiliary submission file: submissions/submission_safe_monotonic.csv")
            except Exception as e:
                logger.warning(f"Could not remove submission_safe_monotonic.csv: {e}")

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

        # Regenerate all figures from empirical OOF results
        from scripts.generate_figures import generate_all_figures
        logger.info("Regenerating all empirical publication figures...")
        generate_all_figures()

    logger.info("Workflow completed successfully!")


if __name__ == "__main__":
    import os
    main()
