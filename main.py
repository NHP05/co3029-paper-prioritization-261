"""Central CLI entrypoint for Method-4 end-to-end training and --cpu-replay inference."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import pandas as pd

from src.inference.submission_generator import SubmissionGenerator
from src.models.method4_unified_trainer import Method4UnifiedTrainer
from src.utils.config_loader import ConfigLoader
from src.utils.doc_synchronizer import sync_uptodate_and_docs
from src.utils.hardware_runtime import HardwareRuntime
from src.utils.logger import get_logger

logger = get_logger("Method4.Main")


def _load_or_prepare_data(cfg: Dict[str, Any], allow_network: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Loads cleaned datasets, offline/online enrichment metadata, and 8-fold TargetDomain split."""
    from src.data.preprocessor import Preprocessor
    from src.data.scholarly_enrichment import ScholarlyEnrichment
    from src.metrics.target_domain_splitter import TargetDomainSplitter

    data_cfg = cfg.get("data", {})
    raw_dir = data_cfg.get("raw_dir", "data/raw")
    processed_dir = data_cfg.get("processed_dir", "data/processed")
    folds_path = data_cfg.get("folds_path", "artifacts/folds_8.parquet")

    prep = Preprocessor(raw_dir=raw_dir, processed_dir=processed_dir)
    train_df, test_df = prep.ensure_processed_data()

    enrich_cfg = cfg.get("enrichment", {})
    enricher = ScholarlyEnrichment(
        parquet_path=enrich_cfg.get("cache_path", "data/processed/scholarly_metadata_cache.parquet"),
        sim_threshold=float(enrich_cfg.get("sim_threshold", 0.88)),
        citation_cutoff_year=int(enrich_cfg.get("citation_cutoff_year", 2025)),
    )
    train_df = enricher.enrich(train_df, allow_network=allow_network)
    test_df = enricher.enrich(test_df, allow_network=allow_network)

    splitter = TargetDomainSplitter(
        n_splits=int(data_cfg.get("n_splits", 8)),
        random_state=int(data_cfg.get("random_state", 42)),
        title_sim_threshold=float(data_cfg.get("title_sim_threshold", 0.85)),
    )
    folds_df = splitter.load_or_create_folds(train_df, save_path=folds_path)
    return train_df, test_df, folds_df


def _run_enrich(cfg: Dict[str, Any]) -> None:
    """Runs RTF preprocessing and asynchronous scholarly metadata enrichment."""
    from src.data.preprocessor import Preprocessor
    from src.data.scholarly_enrichment import ScholarlyEnrichment

    data_cfg = cfg.get("data", {})
    enrich_cfg = cfg.get("enrichment", {})
    prep = Preprocessor(
        raw_dir=data_cfg.get("raw_dir", "data/raw"),
        processed_dir=data_cfg.get("processed_dir", "data/processed"),
    )
    train_df, test_df = prep.ensure_processed_data()
    all_df = pd.concat([train_df, test_df], ignore_index=True)

    enricher = ScholarlyEnrichment(
        parquet_path=enrich_cfg.get("cache_path", "data/processed/scholarly_metadata_cache.parquet"),
        sim_threshold=float(enrich_cfg.get("sim_threshold", 0.88)),
        citation_cutoff_year=int(enrich_cfg.get("citation_cutoff_year", 2025)),
    )
    enricher.enrich_collection(all_df)
    logger.info("Completed Stage Enrich.")


def _run_embed(cfg: Dict[str, Any], cpu_replay: bool = False) -> None:
    """Runs offline/cached multi-backbone neural embedding extraction."""
    from src.features.neural_embedder import NeuralEmbedder

    train_df, test_df, _ = _load_or_prepare_data(cfg, allow_network=False)
    embedder = NeuralEmbedder(config=cfg, cpu_replay=cpu_replay)
    if hasattr(embedder, "build_or_load_embeddings"):
        embedder.build_or_load_embeddings(train_df, test_df)
    elif hasattr(embedder, "fit_transform"):
        embedder.fit_transform(train_df, test_df)
    else:
        embedder.encode(train_df, test_df)
    logger.info("Completed Stage Embed.")


def _run_rerank(cfg: Dict[str, Any], cpu_replay: bool = False) -> None:
    """Runs zero-leakage cross-encoder reranking relevance score caching."""
    from src.features.cross_encoder_reranker import CrossEncoderReranker

    train_df, test_df, _ = _load_or_prepare_data(cfg, allow_network=False)
    reranker = CrossEncoderReranker(config=cfg, cpu_replay=cpu_replay)
    if hasattr(reranker, "build_or_load_scores"):
        reranker.build_or_load_scores(train_df, test_df)
    elif hasattr(reranker, "score"):
        reranker.score(train_df, test_df)
    logger.info("Completed Stage Rerank.")


def _run_train(cfg: Dict[str, Any], cpu_replay: bool = False) -> Dict[str, Any]:
    """Builds 8-fold zero-leakage feature matrices and executes Method-4 CV training."""
    from src.features.feature_pipeline import FeaturePipeline

    train_df, test_df, folds_df = _load_or_prepare_data(cfg, allow_network=False)
    pipeline = FeaturePipeline(config=cfg, cpu_replay=cpu_replay)
    fold_datasets = pipeline.build_all_folds(train_df, test_df, folds_df)

    ckpt_dir = cfg.get("paths", {}).get("model_checkpoint_dir", "artifacts/models")
    trainer = Method4UnifiedTrainer(
        config=cfg,
        cpu_replay=cpu_replay,
        checkpoint_dir=ckpt_dir,
        random_state=int(cfg.get("seed", 42)),
    )
    bundle = trainer.fit_cv(fold_datasets, save_artifacts=True)
    logger.info("Completed Stage Train.")
    return bundle


def _run_infer(
    cfg: Dict[str, Any],
    bundle: Optional[Dict[str, Any]] = None,
    output_path: Optional[str] = None,
    gatekeeper: Optional[Any] = None,
) -> pd.DataFrame:
    """Loads persisted posteriors (or live bundle), solves MC298-MBR, and writes Submission.csv."""
    ckpt_dir = cfg.get("paths", {}).get("model_checkpoint_dir", "artifacts/models")
    if bundle is None:
        bundle = Method4UnifiedTrainer.load_artifacts(checkpoint_dir=ckpt_dir)

    inf_cfg = cfg.get("inference", {})
    opt_cfg = cfg.get("optimization", {})
    out_file = output_path or inf_cfg.get("output_path", "Submission.csv")

    gen = SubmissionGenerator(
        sample_submission_path=inf_cfg.get("sample_submission_path", "data/raw/Submission.csv"),
        output_path=out_file,
        min_priority=float(inf_cfg.get("min_priority", 0.50)),
        max_priority=float(inf_cfg.get("max_priority", 0.99)),
        mbr_scenarios=int(opt_cfg.get("mbr_scenarios", 500)),
        use_mbr=bool(opt_cfg.get("use_mbr", True)),
        seed=int(cfg.get("seed", 42)),
    )
    df_sub = gen.generate(
        artifacts=bundle,
        reoptimize=True,
        gatekeeper=gatekeeper,
        output_path=out_file,
    )
    sync_uptodate_and_docs(
        sub_path=str(out_file),
        processed_dir=cfg.get("data", {}).get("processed_dir", "data/processed"),
        reports_dir=cfg.get("paths", {}).get("reports_dir", "reports"),
    )
    return df_sub


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Method-4 Zero-Leakage WCRC-298 CLI")
    parser.add_argument(
        "--mode",
        choices=["all", "enrich", "embed", "rerank", "train", "infer"],
        default="all",
        help="Execution stage to run (default: all)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional YAML config override path (defaults to configs/default.yaml)",
    )
    parser.add_argument(
        "--cpu-replay",
        action="store_true",
        help="Deterministic CPU-only execution and artifact replay mode",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output submission CSV path (default: Submission.csv)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    profile, device = HardwareRuntime.setup(cpu_only=args.cpu_replay)
    cfg = ConfigLoader.load(args.config) if args.config else ConfigLoader.get_default_config()
    logger.info(f"Method-4 CLI started | mode={args.mode} | cpu_replay={args.cpu_replay} | profile={profile} | device={device}")

    if args.mode == "enrich":
        _run_enrich(cfg)
    elif args.mode == "embed":
        _run_embed(cfg, cpu_replay=args.cpu_replay)
    elif args.mode == "rerank":
        _run_rerank(cfg, cpu_replay=args.cpu_replay)
    elif args.mode == "train":
        _run_train(cfg, cpu_replay=args.cpu_replay)
    elif args.mode == "infer":
        _run_infer(cfg, output_path=args.output)
    elif args.mode == "all":
        if not args.cpu_replay:
            _run_enrich(cfg)
            _run_embed(cfg, cpu_replay=False)
            _run_rerank(cfg, cpu_replay=False)
        bundle = _run_train(cfg, cpu_replay=args.cpu_replay)
        _run_infer(cfg, bundle=bundle, output_path=args.output)

    logger.info("Method-4 execution finished cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
