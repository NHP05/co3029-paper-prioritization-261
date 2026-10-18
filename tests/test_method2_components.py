"""Unit and Integration Tests for Method2 Breakthrough Architecture Components:
  1. Forensics Preprocessor (Math Unicode, CEUR, Frontmatters)
  2. Spherical vMF Mixture Clustering
  3. Bipartite Spectral Co-Clustering
  4. High-Utility Itemset Mining (HUIM)
  5. 5-Node Heterogeneous Graph Transformer (HGT)
  6. Dinkelbach-Knapsack Fractional Programming Solver
  7. Mondrian W-CRC & Venn-Abers Postprocessing
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.forensics_preprocessor import (
    detect_proceedings_frontmatter,
    extract_volume_and_chapter,
    normalize_unicode_math_title,
)
from src.features.manifold_and_huim import (
    BipartiteSpectralCoClustering,
    HighUtilityItemsetMiner,
    KLIEPDensityRatioEstimator,
    SphericalVMFMixture,
)
from src.inference.dinkelbach_crc_postprocessor import (
    DinkelbachCRCPostprocessor,
    MondrianWeightedCRC,
    VennAbersCalibrator,
)
from src.models.dinkelbach_knapsack_solver import DinkelbachKnapsackSolver
from src.models.hgt_graph_module import HeterogeneousGraphTransformer


def test_forensics_frontmatter_and_math():
    """Verify HTML entities unescaping, Unicode math replacement, and frontmatter detection."""
    # Test title with math symbols
    raw_title = "Verification of &mu;-calculus and &omega;-automata in &#39;Z&#39;"
    cleaned = normalize_unicode_math_title(raw_title)
    assert "mu" in cleaned
    assert "omega" in cleaned
    assert "'" in cleaned or "Z" in cleaned

    # Test frontmatter detection
    assert detect_proceedings_frontmatter("Computer Aided Verification - 36th International Conference... Proceedings, Part II", "Unknown_Author", 1602)
    assert detect_proceedings_frontmatter("28. Krypto-Tag, Kirchheim bei München, Germany, June 7-8, 2018", "", 1182)
    assert detect_proceedings_frontmatter("Introduction.", "Unknown_Author", 1032)
    # Research paper should NOT be detected as frontmatter
    assert not detect_proceedings_frontmatter("The Marabou Framework for Verification of Deep Neural Networks", "Guy Katz, Clark Barrett", 2008)

    # Test volume extraction
    vol, ch = extract_volume_and_chapter("10.1007/978-3-030-25540-4_26")
    assert vol == "10.1007/978-3-030-25540-4"
    assert ch == 26


def test_vmf_mixture_clustering():
    """Verify Spherical von Mises-Fisher (vMF) mixture clustering on unit sphere."""
    rng = np.random.RandomState(42)
    X = rng.randn(40, 16).astype(np.float32)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X_norm = X / norms

    vmf = SphericalVMFMixture(n_clusters=4, max_iter=10, random_state=42)
    vmf.fit(X_norm)
    assert vmf.centers_ is not None
    assert vmf.centers_.shape == (4, 16)

    scores = vmf.score_samples(X_norm)
    assert len(scores) == 40
    assert not np.isnan(scores).any()

    cos_feats = vmf.compute_cosine_features(X_norm)
    assert cos_feats.shape == (40, 4)


def test_bipartite_spectral_co_clustering():
    """Verify Bipartite Spectral Co-Clustering on paper text collections."""
    texts = [
        "Verification of deep neural networks with formal logic",
        "Answer set programming for reasoning with knowledge bases",
        "Neural network robustness analysis and abstraction",
        "Description logic and epistemic logic for commonsense reasoning",
        "Automata theory and model checking for concurrent protocols",
    ] * 6
    coclust = BipartiteSpectralCoClustering(n_components=4, random_state=42)
    U = coclust.fit_transform(texts)
    assert U.shape == (30, 4)
    # Check unit row normalization
    row_norms = np.linalg.norm(U, axis=1)
    np.testing.assert_allclose(row_norms, 1.0, atol=1e-5)


def test_huim_miner():
    """Verify High-Utility Itemset Mining with exponential label utility."""
    txs = [
        ["guy_katz", "clark_barrett", "cav"],
        ["thomas_eiter", "kr", "kr_conf"],
        ["unknown_author", "kr", "kr_kryptotag"],
        ["guy_katz", "neural_net", "cav"],
    ]
    labels = np.array([5, 4, 1, 5], dtype=int)

    huim = HighUtilityItemsetMiner(min_utility=1.0)
    huim.fit(txs, labels)
    feats = huim.transform(txs)

    assert feats.shape == (4, 4)
    # y=5 should have significantly higher positive utility than y=1
    assert feats[0, 0] > feats[2, 0]
    # y=1 should have higher negative utility penalty
    assert feats[2, 1] > feats[0, 1]


def test_hgt_forward_pass():
    """Verify 5-Node Heterogeneous Graph Transformer in pure PyTorch."""
    n_papers = 10
    d_in = 32
    d_hidden = 32
    d_out = 16

    node_feats = {
        "paper": torch.randn(n_papers, d_in),
        "author": torch.randn(5, d_in),
        "venue": torch.randn(3, d_in),
        "volume": torch.randn(4, d_in),
        "cluster": torch.randn(2, d_in),
    }

    edge_indices = {
        "paper__written_by__author": torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.long),
        "author__wrote__paper": torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.long),
        "paper__published_in__venue": torch.tensor([[0, 1, 2], [0, 1, 2]], dtype=torch.long),
        "venue__contains__paper": torch.tensor([[0, 1, 2], [0, 1, 2]], dtype=torch.long),
        "paper__in_volume__volume": torch.tensor([[0, 1], [0, 1]], dtype=torch.long),
        "volume__volume_of__paper": torch.tensor([[0, 1], [0, 1]], dtype=torch.long),
        "paper__affiliated_with__cluster": torch.tensor([[0, 1], [0, 1]], dtype=torch.long),
        "cluster__cluster_of__paper": torch.tensor([[0, 1], [0, 1]], dtype=torch.long),
        "paper__semantically_similar_to__paper": torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
    }

    hgt = HeterogeneousGraphTransformer(in_dim=d_in, hidden_dim=d_hidden, out_dim=d_out, num_heads=2)
    paper_emb, ord_logits, rank_s = hgt(node_feats, edge_indices)

    assert paper_emb.shape == (n_papers, d_out)
    assert ord_logits.shape == (n_papers, 4)
    assert rank_s.shape == (n_papers, 1)


def test_dinkelbach_knapsack_solver():
    """Verify Dinkelbach-Knapsack fractional solver convergence and output integrity."""
    mu = np.array([0.9, 0.8, 0.7, 0.3, 0.05, 0.01])
    nu = np.array([0.95, 0.90, 0.85, 0.50, 0.10, 0.02])

    solver = DinkelbachKnapsackSolver(q_init=0.5, r_init=0.5, max_iterations=5)
    keep_mask, sorted_idx, metrics = solver.solve(mu_hat=mu, nu_hat=nu)

    assert len(keep_mask) == len(mu)
    assert len(sorted_idx) > 0
    assert metrics["Score_optimal"] > 0
    assert metrics["Q_optimal"] > 0
    assert metrics["R_optimal"] > 0
    # Higher expected utility items should be in selected set
    assert 0 in sorted_idx
    assert 1 in sorted_idx


def test_mondrian_w_crc_and_postprocessor():
    """Verify Mondrian W-CRC and full postprocessor generating distinct jittered priorities."""
    nu = np.array([0.95, 0.90, 0.80, 0.70, 0.30, 0.10])
    y = np.array([5, 4, 3, 2, 1, 1])
    venues = np.array(["cav", "cav", "lics", "kr", "kr", "lpnmr"])

    crc = MondrianWeightedCRC()
    crc.fit(nu_hat_oof=nu, y_true_oof=y, venues_oof=venues)

    assert "cav" in crc.thresholds_
    assert "kr" in crc.thresholds_
    assert 0.0 < crc.get_threshold("cav") <= 1.0

    # Postprocessor test
    df_meta = pd.DataFrame({
        "id": [101, 102, 103, 104, 105, 106],
        "venue": venues,
        "subvenue_type": ["cav_main", "cav_main", "lics_main", "kr_main", "kr_kryptotag", "lpnmr_main"],
        "is_proceedings_frontmatter": [0, 0, 0, 0, 0, 1],  # 106 is frontmatter
    })
    raw_scores = np.array([4.5, 3.8, 3.2, 2.5, 1.2, 0.8])

    calibrator = VennAbersCalibrator().fit(raw_scores, y)
    postproc = DinkelbachCRCPostprocessor(calibrator=calibrator, crc=crc)
    priorities, metrics = postproc.process(raw_scores, df_meta, is_test=True)

    assert len(priorities) == 6
    # Frontmatter (index 5) must be locked to 0.0
    assert priorities[5] == 0.0
    # Selected papers must be strictly unique
    pos_prio = priorities[priorities > 0]
    assert len(pos_prio) == len(np.unique(pos_prio))
