"""Inference script to train final Method-4 models on data/processed/ and generate verified submission.csv."""

from __future__ import annotations
import os
import pandas as pd

from src.utils.logger import get_logger
from src.utils.hardware_runtime import HardwareRuntime
from src.data.preprocessor import Preprocessor
from src.data.scholarly_enrichment import ScholarlyEnrichment
from src.features.feature_pipeline import FeaturePipeline
from src.models.domain_adapter import DomainAdapter
from src.models.method4_unified_trainer import Method4UnifiedTrainer
from src.inference.submission_generator import SubmissionGenerator

logger = get_logger("Inference")


def run_inference(
    processed_dir: str = "data/processed",
) -> pd.DataFrame:
    """Trains full Method-4 pipeline on cleaned data from data/processed/ and generates submissions/submission.csv."""
    HardwareRuntime.setup()

    logger.info(f"Loading cleaned train and test datasets from {processed_dir}...")
    df_train, df_test = Preprocessor.load_processed_data(processed_dir=processed_dir)

    enricher = ScholarlyEnrichment()
    df_train = enricher.enrich(df_train)
    df_test = enricher.enrich(df_test)

    domain_adapter = DomainAdapter()
    domain_adapter.fit(df_train)
    sample_weights = domain_adapter.compute_sample_weights(df_train)

    # Transductive sequence and 5-node HGT graph representation across all 3,090 papers
    all_papers_df = pd.concat([df_train, df_test], ignore_index=True)

    pipeline = FeaturePipeline()
    X_dense_trn, X_sparse_trn = pipeline.fit_transform(
        df_train=df_train,
        all_papers_df=all_papers_df,
        sample_weights=sample_weights,
    )

    y_train = df_train["Label"].values.astype(float)

    logger.info("Training full Method-4 Unified Multi-Task Trainer (CORAL + SwiGLU RankNet + Venn-Abers + EVT)...")
    m4_trainer = Method4UnifiedTrainer()
    m4_trainer.fit(
        X_dense=X_dense_trn,
        X_sparse=X_sparse_trn,
        y=y_train,
        train_df=df_train,
        sample_weights=sample_weights,
    )

    logger.info("Generating Method-4 test submission with Dinkelbach-WCRC...")
    generator = SubmissionGenerator()
    sub_df = generator.generate(
        feature_pipeline=pipeline,
        method4_trainer=m4_trainer,
        vy_calibrator=m4_trainer.vy_calibrator,
    )

    logger.info("Method-4 Inference completed successfully!")
    return sub_df


if __name__ == "__main__":
    run_inference()
