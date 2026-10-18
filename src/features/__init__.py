"""Multi-modal feature extraction: TF-IDF, Dense Embeddings, K-Means Clustering, FP-Growth Co-authorship, and OOF Target Encoding."""

from src.features.clustering_miner import ClusteringMiner
from src.features.coauthorship_miner import CoauthorshipMiner
from src.features.sparse_tfidf import SparseTfidfExtractor
from src.features.target_encoder import OutOfFoldTargetEncoder
from src.features.text_embeddings import TextEmbeddingExtractor

__all__ = [
    "SparseTfidfExtractor",
    "TextEmbeddingExtractor",
    "ClusteringMiner",
    "CoauthorshipMiner",
    "OutOfFoldTargetEncoder",
]
