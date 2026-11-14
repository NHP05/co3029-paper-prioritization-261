"""Zero-leakage scholarly feature extraction modules for Method-4."""

from src.features.cross_encoder_reranker import CrossEncoderReranker, FoldAnchorPlan, reranker_feature_names
from src.features.feature_distillation import DISTILLED_60_FEATURE_NAMES, FeatureDistiller
from src.features.feature_pipeline import FeaturePipeline, FoldDataset, build_all_folds
from src.features.graph_author_miner import GraphAuthorMiner
from src.features.neural_embedder import DEFAULT_MODEL_KEYS, EMBEDDER_SPECS, EmbedderSpec, NeuralEmbedder
from src.features.pattern_cluster_miner import PatternClusterMiner
from src.features.prototype_and_text_miner import PrototypeAndTextMiner, compute_fused_embedding

__all__ = [
    "DEFAULT_MODEL_KEYS",
    "EMBEDDER_SPECS",
    "EmbedderSpec",
    "NeuralEmbedder",
    "CrossEncoderReranker",
    "FoldAnchorPlan",
    "reranker_feature_names",
    "PrototypeAndTextMiner",
    "compute_fused_embedding",
    "GraphAuthorMiner",
    "PatternClusterMiner",
    "FeaturePipeline",
    "FoldDataset",
    "build_all_folds",
    "FeatureDistiller",
    "DISTILLED_60_FEATURE_NAMES",
]
