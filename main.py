"""Central CLI entrypoint for Method-4 end-to-end training and --cpu-replay inference."""

from __future__ import annotations

import argparse
import inspect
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


def _resolve_runtime_settings(
    cfg: Dict[str, Any],
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolves paths and hyperparameters supporting configs/default.yaml and legacy layouts."""
    paths_cfg = cfg.get("paths", {})
    data_cfg = cfg.get("data", {})
    val_cfg = cfg.get("validation", {})
    enrich_cfg = cfg.get("enrichment", {})
    inf_cfg = cfg.get("inference", {})
    opt_cfg = cfg.get("optimization", {})
    mbr_cfg = opt_cfg.get("mbr", {}) if isinstance(opt_cfg.get("mbr"), dict) else {}
    opt_sub_cfg = opt_cfg.get("submission", {}) if isinstance(opt_cfg.get("submission"), dict) else {}
    hf_rerank = cfg.get("hf_models", {}).get("rerankers", {}).get("zerank_2", {})
    if not isinstance(hf_rerank, dict):
        hf_rerank = {}

    raw_dir = data_cfg.get("raw_dir") or (
        str(Path(paths_cfg["raw_train"]).parent) if "raw_train" in paths_cfg else "data/raw"
    )
    raw_train = paths_cfg.get("raw_train") or str(Path(raw_dir) / "train.csv")
    raw_test = paths_cfg.get("raw_test") or str(Path(raw_dir) / "Test.csv")
    processed_dir = data_cfg.get("processed_dir") or (
        str(Path(paths_cfg["clean_train"]).parent) if "clean_train" in paths_cfg else "data/processed"
    )
    folds_path = paths_cfg.get("folds_path") or data_cfg.get("folds_path") or "artifacts/folds_8.parquet"
    cache_dir = (
        paths_cfg.get("artifacts_dir")
        or paths_cfg.get("cache_dir")
        or (str(Path(folds_path).parent) if folds_path else "artifacts")
    )
    scholarly_cache = (
        paths_cfg.get("scholarly_cache")
        or enrich_cfg.get("cache_path")
        or "data/processed/scholarly_metadata_cache.parquet"
    )
    ckpt_dir = (
        paths_cfg.get("model_checkpoint_dir")
        or paths_cfg.get("models_dir")
        or "artifacts/models"
    )
    sample_submission = (
        inf_cfg.get("sample_submission_path")
        or paths_cfg.get("sample_submission")
        or "data/raw/Submission.csv"
    )
    final_submission = (
        output_path
        or inf_cfg.get("output_path")
        or paths_cfg.get("final_submission")
        or paths_cfg.get("submission_path")
        or "submissions/submission.csv"
    )
    reports_dir = paths_cfg.get("reports_dir") or "reports"
    feat_cfg = cfg.get("features", {})
    rerank_cfg = cfg.get("reranker", {})
    seed = int(
        val_cfg.get(
            "seed",
            val_cfg.get("random_state", data_cfg.get("random_state", cfg.get("seed", 42))),
        )
    )

    return {
        "raw_dir": raw_dir,
        "raw_train": raw_train,
        "raw_test": raw_test,
        "processed_dir": processed_dir,
        "folds_path": folds_path,
        "cache_dir": cache_dir,
        "scholarly_cache": scholarly_cache,
        "sim_threshold": float(enrich_cfg.get("title_sim_threshold", enrich_cfg.get("sim_threshold", 0.88))),
        "citation_cutoff_year": int(enrich_cfg.get("citation_cutoff_year", 2025)),
        "n_folds": int(val_cfg.get("n_folds", data_cfg.get("n_splits", 8))),
        "group_title_sim_threshold": float(
            val_cfg.get("group_title_sim_threshold", data_cfg.get("title_sim_threshold", 0.85))
        ),
        "seed": seed,
        "checkpoint_dir": ckpt_dir,
        "sample_submission": sample_submission,
        "final_submission": final_submission,
        "reports_dir": reports_dir,
        "min_priority": float(inf_cfg.get("min_priority", opt_sub_cfg.get("active_priority_min", 0.50))),
        "max_priority": float(inf_cfg.get("max_priority", opt_sub_cfg.get("active_priority_max", 0.99))),
        "min_separation": float(inf_cfg.get("min_separation", opt_sub_cfg.get("min_tie_break_delta", 1e-4))),
        "model_keys": feat_cfg.get("model_keys", None),
        "include_reranker": bool(feat_cfg.get("include_reranker", True)),
        "svd_dim": int(feat_cfg.get("svd_dim", 64)),
        "n_vmf_clusters": int(feat_cfg.get("n_vmf_clusters", 24)),
        "top_pos": int(rerank_cfg.get("top_pos", hf_rerank.get("n_pos_anchors", 5))),
        "top_neg": int(rerank_cfg.get("top_neg", hf_rerank.get("n_neg_anchors", 5))),
        "mbr_enabled": bool(mbr_cfg.get("enabled", opt_cfg.get("use_mbr", True))),
        "mbr_scenarios": int(mbr_cfg.get("n_scenarios", opt_cfg.get("mbr_scenarios", 500))),
        "mbr_seed": int(mbr_cfg.get("seed", seed)),
    }


def _load_clean_data(s: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Invokes Preprocessor cleanly whether ensure_processed_data is a classmethod or instance method."""
    from src.data.preprocessor import Preprocessor

    init_params = inspect.signature(Preprocessor).parameters
    if "raw_dir" in init_params or "processed_dir" in init_params:
        prep_kwargs: Dict[str, Any] = {}
        if "raw_dir" in init_params:
            prep_kwargs["raw_dir"] = s["raw_dir"]
        if "processed_dir" in init_params:
            prep_kwargs["processed_dir"] = s["processed_dir"]
        target = Preprocessor(**prep_kwargs)
    else:
        target = Preprocessor

    ep_params = inspect.signature(target.ensure_processed_data).parameters
    ep_kwargs: Dict[str, Any] = {}
    if "raw_train_path" in ep_params:
        ep_kwargs["raw_train_path"] = s["raw_train"]
    elif "raw_train" in ep_params:
        ep_kwargs["raw_train"] = s["raw_train"]
    if "raw_test_path" in ep_params:
        ep_kwargs["raw_test_path"] = s["raw_test"]
    elif "raw_test" in ep_params:
        ep_kwargs["raw_test"] = s["raw_test"]
    if "raw_dir" in ep_params:
        ep_kwargs["raw_dir"] = s["raw_dir"]
    if "processed_dir" in ep_params:
        ep_kwargs["processed_dir"] = s["processed_dir"]
    return target.ensure_processed_data(**ep_kwargs)


def _load_or_prepare_data(
    cfg: Dict[str, Any],
    allow_network: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Loads cleaned datasets, offline/online enrichment metadata, and 8-fold TargetDomain split."""
    from src.data.scholarly_enrichment import ScholarlyEnrichment
    from src.validation.target_domain_splitter import TargetDomainSplitter

    s = _resolve_runtime_settings(cfg)
    train_df, test_df = _load_clean_data(s)

    enricher = ScholarlyEnrichment(
        parquet_path=s["scholarly_cache"],
        sim_threshold=s["sim_threshold"],
        citation_cutoff_year=s["citation_cutoff_year"],
    )
    train_df = enricher.enrich(train_df, allow_network=allow_network)
    test_df = enricher.enrich(test_df, allow_network=allow_network)

    splitter = TargetDomainSplitter(
        n_splits=s["n_folds"],
        random_state=s["seed"],
        title_sim_threshold=s["group_title_sim_threshold"],
    )
    folds_df = splitter.load_or_create_folds(train_df, save_path=s["folds_path"])
    return train_df, test_df, folds_df


def _run_enrich(cfg: Dict[str, Any]) -> None:
    """Runs RTF preprocessing and asynchronous scholarly metadata enrichment."""
    from src.data.scholarly_enrichment import ScholarlyEnrichment

    s = _resolve_runtime_settings(cfg)
    train_df, test_df = _load_clean_data(s)
    all_df = pd.concat(
        [train_df.drop(columns=["Label"], errors="ignore"), test_df],
        ignore_index=True,
    )

    enricher = ScholarlyEnrichment(
        parquet_path=s["scholarly_cache"],
        sim_threshold=s["sim_threshold"],
        citation_cutoff_year=s["citation_cutoff_year"],
    )
    enricher.enrich_collection(all_df)
    logger.info("Completed Stage Enrich.")


def _run_embed(cfg: Dict[str, Any], cpu_replay: bool = False) -> None:
    """Runs offline/cached multi-backbone neural embedding extraction."""
    from src.features.neural_embedder import NeuralEmbedder

    s = _resolve_runtime_settings(cfg)
    train_df, test_df, _ = _load_or_prepare_data(cfg, allow_network=False)
    embedder = NeuralEmbedder(
        cache_dir=s["cache_dir"],
        model_keys=s["model_keys"],
        device="cpu" if cpu_replay else None,
    )
    embedder.extract_all(train_df, test_df, cpu_replay=cpu_replay)
    logger.info("Completed Stage Embed.")


def _run_rerank(cfg: Dict[str, Any], cpu_replay: bool = False) -> None:
    """Runs zero-leakage cross-encoder reranking relevance score caching."""
    from src.features.cross_encoder_reranker import CrossEncoderReranker
    from src.features.neural_embedder import NeuralEmbedder
    from src.features.prototype_and_text_miner import compute_fused_embedding

    s = _resolve_runtime_settings(cfg)
    train_df, test_df, folds_df = _load_or_prepare_data(cfg, allow_network=False)
    device_str = "cpu" if cpu_replay else None

    embedder = NeuralEmbedder(
        cache_dir=s["cache_dir"],
        model_keys=s["model_keys"],
        device=device_str,
    )
    train_embs, test_embs = embedder.extract_all(train_df, test_df, cpu_replay=cpu_replay)
    train_fused_emb, _ = compute_fused_embedding(train_embs)
    test_fused_emb, _ = compute_fused_embedding(test_embs)

    reranker = CrossEncoderReranker(
        cache_dir=s["cache_dir"],
        top_pos=s["top_pos"],
        top_neg=s["top_neg"],
        device=device_str,
    )
    reranker.compute_all_folds(
        train_df=train_df,
        test_df=test_df,
        folds_df=folds_df,
        train_fused_emb=train_fused_emb,
        test_fused_emb=test_fused_emb,
        cpu_replay=cpu_replay,
    )
    logger.info("Completed Stage Rerank.")


def _run_train(cfg: Dict[str, Any], cpu_replay: bool = False) -> Dict[str, Any]:
    """Builds 8-fold zero-leakage feature matrices and executes Method-4 CV training."""
    from src.features.feature_pipeline import FeaturePipeline

    s = _resolve_runtime_settings(cfg)
    train_df, test_df, folds_df = _load_or_prepare_data(cfg, allow_network=False)
    pipeline = FeaturePipeline(
        cache_dir=s["cache_dir"],
        model_keys=s["model_keys"],
        include_reranker=s["include_reranker"],
        svd_dim=s["svd_dim"],
        n_vmf_clusters=s["n_vmf_clusters"],
        seed=s["seed"],
        device="cpu" if cpu_replay else None,
    )
    fold_datasets = pipeline.build_all_folds(
        train_df=train_df,
        test_df=test_df,
        folds_df=folds_df,
        cpu_replay=cpu_replay,
        use_feature_cache=True,
        enrichment_cache_path=s["scholarly_cache"],
    )

    trainer = Method4UnifiedTrainer(
        config=cfg,
        cpu_replay=cpu_replay,
        checkpoint_dir=s["checkpoint_dir"],
        random_state=s["seed"],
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
    """Loads persisted posteriors (or live bundle), solves MC298-MBR, and writes submission CSV."""
    s = _resolve_runtime_settings(cfg, output_path=output_path)
    if bundle is None:
        bundle = Method4UnifiedTrainer.load_artifacts(checkpoint_dir=s["checkpoint_dir"])

    gen = SubmissionGenerator(
        sample_submission_path=s["sample_submission"],
        output_path=s["final_submission"],
        min_priority=s["min_priority"],
        max_priority=s["max_priority"],
        mbr_scenarios=s["mbr_scenarios"],
        use_mbr=s["mbr_enabled"],
        min_separation=s["min_separation"],
        seed=s["mbr_seed"],
    )
    df_sub = gen.generate(
        artifacts=bundle,
        reoptimize=True,
        gatekeeper=gatekeeper,
        output_path=s["final_submission"],
    )
    sync_uptodate_and_docs(
        sub_path=str(s["final_submission"]),
        processed_dir=s["processed_dir"],
        reports_dir=s["reports_dir"],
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
        help="Output submission CSV path (default: submissions/submission.csv)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    profile, device = HardwareRuntime.setup(cpu_only=args.cpu_replay)
    cfg = ConfigLoader.load(args.config) if args.config else ConfigLoader.get_default_config()
    logger.info(
        f"Method-4 CLI started | mode={args.mode} | cpu_replay={args.cpu_replay} "
        f"| profile={profile} | device={device}"
    )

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
