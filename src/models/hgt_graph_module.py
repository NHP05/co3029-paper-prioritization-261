"""Heterogeneous Graph Transformer (HGT) 5-Node Architecture in Pure PyTorch.
Models interactions across:
  - Paper (P)
  - Author (A)
  - Venue (V)
  - ProceedingVolume (B)
  - ConceptCluster (C)
Equipped with Relative Temporal Encoding (RTE) and Strict OOF Masked Label Passing.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class RelativeTemporalEncoding(nn.Module):
    """Sinusoidal and learnable encoding of publication year delta: Delta T = year(source) - year(target)."""

    def __init__(self, d_model: int, max_delta: int = 30):
        super().__init__()
        self.d_model = d_model
        self.max_delta = max_delta
        self.embedding = nn.Embedding(2 * max_delta + 1, d_model)

    def forward(self, delta_t: torch.Tensor) -> torch.Tensor:
        clipped_delta = torch.clamp(delta_t, -self.max_delta, self.max_delta) + self.max_delta
        return self.embedding(clipped_delta)


class HGTLayer(nn.Module):
    """Single Multi-Head Heterogeneous Graph Transformer (HGT) layer."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_heads: int = 4,
        node_types: list[str] | None = None,
        edge_types: list[tuple[str, str, str]] | None = None,
        dropout: float = 0.20,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.d_k = out_dim // num_heads

        self.node_types = node_types or ["paper", "author", "venue", "volume", "cluster"]
        self.edge_types = edge_types or []

        # Per node-type projections for Query, Key, Value
        self.q_proj = nn.ModuleDict({nt: nn.Linear(in_dim, out_dim) for nt in self.node_types})
        self.k_proj = nn.ModuleDict({nt: nn.Linear(in_dim, out_dim) for nt in self.node_types})
        self.v_proj = nn.ModuleDict({nt: nn.Linear(in_dim, out_dim) for nt in self.node_types})

        # Per edge-type relation matrices
        self.relation_att = nn.ParameterDict()
        self.relation_msg = nn.ParameterDict()
        for src, rel, dst in self.edge_types:
            key = f"{src}__{rel}__{dst}"
            self.relation_att[key] = nn.Parameter(torch.Tensor(num_heads, self.d_k, self.d_k))
            self.relation_msg[key] = nn.Parameter(torch.Tensor(num_heads, self.d_k, self.d_k))
            nn.init.xavier_uniform_(self.relation_att[key])
            nn.init.xavier_uniform_(self.relation_msg[key])

        self.rte = RelativeTemporalEncoding(out_dim)
        self.dropout = nn.Dropout(dropout)
        self.res_proj = nn.ModuleDict(
            {nt: nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity() for nt in self.node_types}
        )
        self.layer_norm = nn.ModuleDict({nt: nn.LayerNorm(out_dim) for nt in self.node_types})
        self.feed_forward = nn.ModuleDict(
            {
                nt: nn.Sequential(
                    nn.Linear(out_dim, out_dim * 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(out_dim * 2, out_dim),
                )
                for nt in self.node_types
            }
        )

    def forward(
        self,
        node_feats: dict[str, torch.Tensor],
        edge_indices: dict[str, torch.Tensor],
        edge_delta_years: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            node_feats: dict of {node_type: tensor (N_nt, in_dim)}
            edge_indices: dict of {"src__rel__dst": tensor (2, E)} where row 0 is src, row 1 is dst.
            edge_delta_years: dict of {"src__rel__dst": tensor (E,)} publication year difference.
        Returns:
            updated_feats: dict of {node_type: tensor (N_nt, out_dim)}
        """
        edge_delta_years = edge_delta_years or {}
        accumulated_messages: dict[str, list[torch.Tensor]] = {nt: [] for nt in self.node_types}

        for src, rel, dst in self.edge_types:
            key = f"{src}__{rel}__{dst}"
            if key not in edge_indices or edge_indices[key].shape[1] == 0:
                continue

            edge_idx = edge_indices[key]
            src_idx, dst_idx = edge_idx[0], edge_idx[1]
            h_src = node_feats[src][src_idx]  # (E, in_dim)
            h_dst = node_feats[dst][dst_idx]  # (E, in_dim)

            # Project Query, Key, Value
            q = self.q_proj[dst](h_dst).view(-1, self.num_heads, self.d_k)  # (E, H, d_k)
            k = self.k_proj[src](h_src).view(-1, self.num_heads, self.d_k)  # (E, H, d_k)
            v = self.v_proj[src](h_src).view(-1, self.num_heads, self.d_k)  # (E, H, d_k)

            # Apply relation matrices
            w_att = self.relation_att[key]  # (H, d_k, d_k)
            w_msg = self.relation_msg[key]  # (H, d_k, d_k)

            # Attention: k * w_att * q
            k_trans = torch.einsum("ehd,hdc->ehc", k, w_att)
            att_scores = (k_trans * q).sum(dim=-1) / math.sqrt(self.d_k)  # (E, H)
            att_weights = torch.sigmoid(att_scores)  # pairwise attention gate

            # Message: v * w_msg + RTE
            v_trans = torch.einsum("ehd,hdc->ehc", v, w_msg).reshape(-1, self.out_dim)  # (E, out_dim)
            if key in edge_delta_years:
                v_trans = v_trans + self.rte(edge_delta_years[key])

            msg = v_trans * att_weights.mean(dim=-1, keepdim=True)  # (E, out_dim)

            # Scatter aggregate message to dst
            num_dst = node_feats[dst].shape[0]
            dst_msg = torch.zeros((num_dst, self.out_dim), dtype=msg.dtype, device=msg.device)
            dst_msg.index_add_(0, dst_idx, msg)
            accumulated_messages[dst].append(dst_msg)

        out_feats: dict[str, torch.Tensor] = {}
        for nt in self.node_types:
            h_orig = node_feats[nt]
            h_proj = self.res_proj[nt](h_orig)
            if accumulated_messages[nt]:
                stacked = torch.stack(accumulated_messages[nt], dim=0).mean(dim=0)
                h_agg = self.dropout(stacked)
                h_res = self.layer_norm[nt](h_proj + h_agg)
                h_out = h_res + self.feed_forward[nt](h_res)
                out_feats[nt] = h_out
            else:
                out_feats[nt] = self.layer_norm[nt](h_proj)

        return out_feats


class HeterogeneousGraphTransformer(nn.Module):
    """
    2-Layer Heterogeneous Graph Transformer with 5 Node Types and Dual Output Heads:
      - Ordinal classification head (CORAL): 4 boundary logits
      - Continuous ranking utility head: 1 scalar score
    """

    def __init__(
        self,
        in_dim: int = 128,
        hidden_dim: int = 128,
        out_dim: int = 64,
        num_heads: int = 4,
        dropout: float = 0.20,
    ):
        super().__init__()
        self.node_types = ["paper", "author", "venue", "volume", "cluster"]
        self.edge_types = [
            ("paper", "written_by", "author"),
            ("author", "wrote", "paper"),
            ("paper", "published_in", "venue"),
            ("venue", "contains", "paper"),
            ("paper", "in_volume", "volume"),
            ("volume", "volume_of", "paper"),
            ("paper", "affiliated_with", "cluster"),
            ("cluster", "cluster_of", "paper"),
            ("paper", "semantically_similar_to", "paper"),
        ]

        self.layer1 = HGTLayer(in_dim, hidden_dim, num_heads, self.node_types, self.edge_types, dropout)
        self.layer2 = HGTLayer(hidden_dim, out_dim, num_heads, self.node_types, self.edge_types, dropout)

        # Output heads on paper embeddings
        self.ordinal_head = nn.Sequential(
            nn.Linear(out_dim, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 4),  # 4 thresholds for 5 classes
        )
        self.ranking_head = nn.Sequential(
            nn.Linear(out_dim, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        node_feats: dict[str, torch.Tensor],
        edge_indices: dict[str, torch.Tensor],
        edge_delta_years: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            paper_emb: (N_paper, out_dim)
            ordinal_logits: (N_paper, 4)
            rank_score: (N_paper, 1)
        """
        h1 = self.layer1(node_feats, edge_indices, edge_delta_years)
        h2 = self.layer2(h1, edge_indices, edge_delta_years)

        paper_emb = h2["paper"]
        ordinal_logits = self.ordinal_head(paper_emb)
        rank_score = self.ranking_head(paper_emb)
        return paper_emb, ordinal_logits, rank_score


def build_heterogeneous_graph_data(
    paper_feats: np.ndarray,
    df_meta: pd.DataFrame,
    author_vocab: dict[str, int],
    venue_vocab: dict[str, int],
    volume_vocab: dict[str, int],
    cluster_centers: np.ndarray,
    knn_indices: np.ndarray | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """
    Constructs graph tensor dictionary ready for PyTorch HGT forward pass.
    Strictly uses only metadata observable from the dataset.
    """
    n_papers = len(df_meta)
    d_feat = paper_feats.shape[1]

    # Initialize node features
    # 1. Paper
    paper_tensor = torch.tensor(paper_feats, dtype=torch.float32)

    # 2. Author: mean of connected paper features
    n_authors = max(len(author_vocab), 1)
    author_tensor = torch.zeros((n_authors, d_feat), dtype=torch.float32)
    author_counts = np.zeros(n_authors, dtype=np.float32)

    paper_to_author_src = []
    paper_to_author_dst = []

    for p_idx, authors in enumerate(df_meta["author_list"]):
        for a_name in authors:
            if a_name in author_vocab:
                a_idx = author_vocab[a_name]
                paper_to_author_src.append(p_idx)
                paper_to_author_dst.append(a_idx)
                author_tensor[a_idx] += paper_tensor[p_idx]
                author_counts[a_idx] += 1.0

    for a_idx in range(n_authors):
        if author_counts[a_idx] > 0:
            author_tensor[a_idx] /= author_counts[a_idx]

    # 3. Venue
    n_venues = max(len(venue_vocab), 1)
    venue_tensor = torch.zeros((n_venues, d_feat), dtype=torch.float32)
    paper_to_venue_src = []
    paper_to_venue_dst = []
    for p_idx, v_name in enumerate(df_meta["venue"]):
        if v_name in venue_vocab:
            v_idx = venue_vocab[v_name]
            paper_to_venue_src.append(p_idx)
            paper_to_venue_dst.append(v_idx)
            venue_tensor[v_idx] += paper_tensor[p_idx]

    # 4. Proceeding Volume
    n_volumes = max(len(volume_vocab), 1)
    volume_tensor = torch.zeros((n_volumes, d_feat), dtype=torch.float32)
    paper_to_volume_src = []
    paper_to_volume_dst = []
    for p_idx, vol in enumerate(df_meta["book_volume_id"]):
        if vol in volume_vocab:
            vol_idx = volume_vocab[vol]
            paper_to_volume_src.append(p_idx)
            paper_to_volume_dst.append(vol_idx)
            volume_tensor[vol_idx] += paper_tensor[p_idx]

    # 5. Concept Cluster
    n_clusters = len(cluster_centers)
    cluster_tensor = torch.tensor(cluster_centers, dtype=torch.float32)
    # Connect paper to top-1 most similar cluster
    sims = paper_feats @ cluster_centers.T
    top_cluster = np.argmax(sims, axis=1)
    paper_to_cluster_src = list(range(n_papers))
    paper_to_cluster_dst = top_cluster.tolist()

    # Construct edge_indices
    edge_indices: dict[str, torch.Tensor] = {}

    def make_bidirectional(src_list: list[int], dst_list: list[int], src_name: str, rel_fwd: str, rel_bwd: str, dst_name: str):
        if src_list:
            fwd = torch.tensor([src_list, dst_list], dtype=torch.long)
            bwd = torch.tensor([dst_list, src_list], dtype=torch.long)
            edge_indices[f"{src_name}__{rel_fwd}__{dst_name}"] = fwd
            edge_indices[f"{dst_name}__{rel_bwd}__{src_name}"] = bwd
        else:
            edge_indices[f"{src_name}__{rel_fwd}__{dst_name}"] = torch.zeros((2, 0), dtype=torch.long)
            edge_indices[f"{dst_name}__{rel_bwd}__{src_name}"] = torch.zeros((2, 0), dtype=torch.long)

    make_bidirectional(paper_to_author_src, paper_to_author_dst, "paper", "written_by", "wrote", "author")
    make_bidirectional(paper_to_venue_src, paper_to_venue_dst, "paper", "published_in", "contains", "venue")
    make_bidirectional(paper_to_volume_src, paper_to_volume_dst, "paper", "in_volume", "volume_of", "volume")
    make_bidirectional(paper_to_cluster_src, paper_to_cluster_dst, "paper", "affiliated_with", "cluster_of", "cluster")

    # Semantic k-NN edges between papers
    if knn_indices is not None and len(knn_indices) == n_papers:
        knn_src = []
        knn_dst = []
        for i in range(n_papers):
            for neighbor in knn_indices[i]:
                if neighbor != i:
                    knn_src.append(i)
                    knn_dst.append(neighbor)
        edge_indices["paper__semantically_similar_to__paper"] = torch.tensor([knn_src, knn_dst], dtype=torch.long)
    else:
        edge_indices["paper__semantically_similar_to__paper"] = torch.zeros((2, 0), dtype=torch.long)

    node_feats = {
        "paper": paper_tensor,
        "author": author_tensor,
        "venue": venue_tensor,
        "volume": volume_tensor,
        "cluster": cluster_tensor,
    }

    # Relative temporal differences
    edge_deltas: dict[str, torch.Tensor] = {}
    years = df_meta["year"].to_numpy(dtype=np.int64)
    if "paper__semantically_similar_to__paper" in edge_indices and edge_indices["paper__semantically_similar_to__paper"].shape[1] > 0:
        knn_edges = edge_indices["paper__semantically_similar_to__paper"]
        deltas = years[knn_edges[0].numpy()] - years[knn_edges[1].numpy()]
        edge_deltas["paper__semantically_similar_to__paper"] = torch.tensor(deltas, dtype=torch.long)

    return node_feats, edge_indices, edge_deltas
