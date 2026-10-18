"""Integration tests verifying API contracts across preprocessing, feature miners, and Two-Stage models."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.loader import DataLoader
from src.data.preprocessor import DataPreprocessor
from src.features.clustering_miner import ClusteringMiner
from src.features.coauthorship_miner import CoauthorshipMiner
from src.features.sparse_tfidf import SparseTfidfExtractor
from src.features.target_encoder import OutOfFoldTargetEncoder
from src.features.text_embeddings import TextEmbeddingExtractor
from src.models.stage1_gatekeeper import Stage1Gatekeeper
from src.models.stage2_ranker import Stage2Ranker
from src.validation.splitters import MultiVariableStratifiedKFold


def test_end_to_end_subset_pipeline_contract() -> None:
    loader = DataLoader()
    train_df = loader.load_train().iloc[:240].copy().reset_index(drop=True)
    test_df = loader.load_test().iloc[:60].copy().reset_index(drop=True)

    prep = DataPreprocessor()
    tr_proc, te_proc = prep.fit_transform(train_df, test_df)
    y = tr_proc["Label"].to_numpy(dtype=np.int32)

    splitter = MultiVariableStratifiedKFold({"validation": {"n_splits": 4, "shuffle": True, "random_state": 42}})
    folds = splitter.split(tr_proc)
    assert len(folds) == 4

    # 1. Sparse TF-IDF
    tfidf = SparseTfidfExtractor({"sparse_tfidf": {"svd_components": 16, "word_max_features": 500, "char_max_features": 500}})
    tfidf.fit(tr_proc, te_proc)
    X_tr_sp = tfidf.transform_sparse(tr_proc)
    X_te_sp = tfidf.transform_sparse(te_proc)
    assert X_tr_sp.shape[0] == 240
    assert X_te_sp.shape[0] == 60

    # 2. Embeddings + Clustering
    emb_ext = TextEmbeddingExtractor({"text_embeddings": {"embedding_dim": 16, "allow_remote_download": False}})
    emb_ext.fit(tr_proc, te_proc)
    tr_embs = emb_ext.transform(tr_proc)
    te_embs = emb_ext.transform(te_proc)
    assert tr_embs.shape == (240, 16)
    assert te_embs.shape == (60, 16)

    c_miner = ClusteringMiner({"clustering": {"n_clusters_high": 3, "n_clusters_low": 3, "n_clusters_all": 4}})
    tr_clust, te_clust = c_miner.fit_transform_oof(tr_embs, y, folds, te_embs)
    assert "sim_to_core_cluster" in tr_clust.columns
    assert te_clust is not None and len(te_clust) == 60

    # 3. Co-authorship Itemset Miner
    co_miner = CoauthorshipMiner()
    tr_co, te_co = co_miner.fit_transform_oof(tr_proc, y, folds, te_proc)
    assert "coauthor_max_conf_pos" in tr_co.columns
    assert te_co is not None and len(te_co) == 60

    # 4. OOF Target Encoder
    te_enc = OutOfFoldTargetEncoder()
    tr_te, te_te = te_enc.fit_transform_oof(tr_proc, y, folds, te_proc)
    assert "te_venue_pos_rate" in tr_te.columns
    assert te_te is not None and len(te_te) == 60

    # 5. Stage 1 & Stage 2 Models contract
    X_tr_tab = pd.concat([tr_clust, tr_co, tr_te], axis=1)
    X_te_tab = pd.concat([te_clust, te_co, te_te], axis=1)

    s1 = Stage1Gatekeeper()
    s1.fit(X_tr_tab, y, X_tr_sp)
    p1 = s1.predict_proba(X_te_tab, X_te_sp)
    assert p1.shape == (60,)
    assert np.all((p1 >= 0.0) & (p1 <= 1.0))

    s2 = Stage2Ranker()
    s2.fit(X_tr_tab, y, X_tr_sp)
    r2 = s2.predict(X_te_tab, X_te_sp)
    assert r2.shape == (60,)
    assert np.all((r2 >= 1.0) & (r2 <= 5.0))
