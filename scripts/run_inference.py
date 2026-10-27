"""Inference script to train final models and generate verified submission.csv."""

from __future__ import annotations
import os
import pandas as pd
from scipy import sparse

from src.utils.logger import get_logger
from src.utils.hardware_runtime import HardwareRuntime
from src.data.preprocessor import Preprocessor
from src.data.scholarly_enrichment import ScholarlyEnrichment
from src.features.feature_pipeline import FeaturePipeline
from src.models.domain_adapter import DomainAdapter
from src.models.stage1_ordinal_gate import Stage1OrdinalGate
from src.models.stage2_ltr_ensemble import Stage2LTREnsemble
from src.inference.submission_generator import SubmissionGenerator

logger = get_logger("Inference")


def run_inference(
    train_path: str = "data/raw/train.csv",
    test_path: str = "data/raw/Test.csv",
) -> pd.DataFrame:
    """Trains full pipeline on train dataset and generates final submission.csv."""
    HardwareRuntime.setup()

    logger.info(f"Loading and preprocessing train data from {train_path}...")
    raw_train = pd.read_csv(train_path)
    df_train = Preprocessor.process_dataframe(raw_train)

    enricher = ScholarlyEnrichment()
    df_train = enricher.enrich(df_train)

    domain_adapter = DomainAdapter()
    domain_adapter.fit(df_train)
    sample_weights = domain_adapter.compute_sample_weights(df_train)

    pipeline = FeaturePipeline()
    X_dense_trn, X_sparse_trn = pipeline.fit_transform(df_train)

    y_train = df_train["Label"].values.astype(float)
    venues_train = df_train["venue"].values

    logger.info("Training full Stage 1 Gatekeeper...")
    s1_model = Stage1OrdinalGate()
    s1_model.fit(X_dense_trn, X_sparse_trn, y_train, venues=venues_train, sample_weights=sample_weights)

    logger.info("Training full Stage 2 LTR Ensemble...")
    s2_model = Stage2LTREnsemble()
    s2_model.fit(X_dense_trn, X_sparse_trn, y_train)

    logger.info("Generating test submission...")
    generator = SubmissionGenerator()
    sub_df = generator.generate(
        feature_pipeline=pipeline,
        stage1_model=s1_model,
        stage2_model=s2_model,
        test_path=test_path,
    )

    logger.info("Inference completed successfully!")
    return sub_df


if __name__ == "__main__":
    run_inference()
