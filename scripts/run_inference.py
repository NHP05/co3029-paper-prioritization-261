"""Inference script to train final Method-4 models on data/processed/ and generate verified submission.csv."""

from __future__ import annotations
import os, sys
sys.path.insert(0, os.path.abspath("."))
import numpy as np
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

    # Fit production Gatekeeper if OOF features available
    from src.optimization.cascade_gatekeeper_ranker import CascadeGatekeeperRanker
    from src.features.author_bayesian_miner import AuthorBayesianMiner
    from src.features.dblp_block_miner import DBLPSubblockMiner
    from src.features.ordinal_supcon_embedder import OrdinalSupConEmbedder
    from src.features.sparse_ortho_tfidf import SparseOrthoTFIDF

    gatekeeper_prod = None
    oof_path = "reports/tables/oof_predictions.csv"
    if os.path.exists(oof_path):
        df_oof = pd.read_csv(oof_path)
        r_calib = df_oof["r_blended"].values
        g_calib = df_oof["g_cond_new"].values
        oof_priorities = df_oof["priority"].values

        ab_miner = AuthorBayesianMiner().fit(df_train)
        auth_feats_tr = ab_miner.extract_features(df_train)
        dblp_miner = DBLPSubblockMiner(bayes_c=3.0)
        dblp_miner.build_transductive_subblocks(all_papers_df)
        dblp_miner.fit(df_train)
        dblp_feats_tr = dblp_miner.extract_features(df_train)

        supcon = OrdinalSupConEmbedder()
        fallback_tr = np.zeros((len(df_train), 128), dtype=np.float32)
        Z_tr = supcon.load_pretrained_embeddings(df_train, fallback_tr)
        y_f = y_train.astype(np.float32)
        c_read = Z_tr[y_f >= 2].mean(axis=0, keepdims=True)
        c_skip = Z_tr[y_f == 1].mean(axis=0, keepdims=True)
        c_read = c_read / (np.linalg.norm(c_read) + 1e-8)
        c_skip = c_skip / (np.linalg.norm(c_skip) + 1e-8)
        sem_margin_tr = ((Z_tr @ c_read.T) - (Z_tr @ c_skip.T)).ravel()

        polarity_tr = df_train["title"].apply(SparseOrthoTFIDF.compute_keyword_polarity).values
        cit_vy_tr, inf_vy_tr, _ = FeaturePipeline.compute_within_vy_citation_stats(df_train)

        X_rich_tr = CascadeGatekeeperRanker.build_gate_features(
            df=df_train, r_hat=r_calib, g_hat=g_calib, p_base=oof_priorities,
            ab_feats=auth_feats_tr, dblp_feats=dblp_feats_tr,
            cit_vy_pct=cit_vy_tr, inf_vy_pct=inf_vy_tr,
            sem_margin=sem_margin_tr, polarity=polarity_tr,
        )
        gatekeeper_prod = CascadeGatekeeperRanker(
            n_estimators=260, max_depth=7, learning_rate=0.06, min_child_samples=3,
            colsample_bytree=0.85, reg_lambda=1.0, elite_weight=1.00, random_state=42
        )
        gatekeeper_prod.fit(X_train=X_rich_tr, y_train=y_train, p_train=oof_priorities)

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
