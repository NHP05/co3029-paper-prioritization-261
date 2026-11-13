"""Pillar 1 (Spherical vMF + Bipartite Spectral Co-Clustering) & Pillar 2 (EFIM Closed Emerging Patterns)."""

from __future__ import annotations

import collections
import re
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import logsumexp
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer

from src.features._utils import (
    get_effective_authors_raw,
    get_frontmatter_mask,
    get_group_ids,
    l2_normalize,
    make_internal_folds,
    parse_authors,
    safe_str,
    sanitize_matrix,
)


class PatternClusterMiner:
    """Zero-leakage Pillar 1 (vMF + Bipartite Co-Clustering) and Pillar 2 (EFIM/Emerging Patterns).

    All clustering models, spectral SVD projections, author/phrase vocabularies, and
    high-utility closed itemsets are fitted strictly inside `Train_Fold_k`. Training
    split outputs enforce exact Leave-One-Out/Leave-Group-Out subtraction or internal
    out-of-fold evaluation so `X_train_fold` matches `X_val_fold` and `X_test_fold_k`.
    """

    def __init__(
        self,
        n_vmf_clusters: int = 24,
        n_spectral_dims: int = 12,
        n_bipartite_clusters: int = 16,
        bayes_c: float = 5.0,
        seed: int = 42,
    ) -> None:
        self.n_vmf_clusters = int(n_vmf_clusters)
        self.n_spectral_dims = int(n_spectral_dims)
        self.n_bipartite_clusters = int(n_bipartite_clusters)
        self.bayes_c = float(bayes_c)
        self.seed = int(seed)

        # Pillar 1A: Spherical KMeans++ / vMF state
        self.vmf_centers: Optional[np.ndarray] = None  # (K_eff, d)
        self.vmf_kappas: Optional[np.ndarray] = None   # (K_eff,)
        self.vmf_weights: Optional[np.ndarray] = None  # (K_eff,)
        self.vmf_k_eff: int = 0
        self.vmf_N_k: Optional[np.ndarray] = None
        self.vmf_S_grade: Optional[np.ndarray] = None
        self.vmf_S_pos: Optional[np.ndarray] = None
        self.vmf_S_elite: Optional[np.ndarray] = None
        self.vmf_train_gamma: Optional[np.ndarray] = None

        # Polar vMF OOF models (internal 5-fold inside Train_Fold_k)
        self._polar_inner_models: List[Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]] = []
        self._polar_train_oof: Optional[np.ndarray] = None  # (N_train, 3): pos_ll, neg_ll, llr

        # Fallback TF-IDF SVD when external embeddings are absent (e.g., synthetic tests)
        self._fallback_vec: Optional[CountVectorizer] = None
        self._fallback_svd: Optional[TruncatedSVD] = None
        self._uses_fallback_emb: bool = False

        # Pillar 1B: Bipartite Spectral Co-Clustering
        self.bip_vec: Optional[CountVectorizer] = None
        self.bip_svd: Optional[TruncatedSVD] = None
        self.bip_kmeans: Optional[MiniBatchKMeans] = None
        self.bip_col_inv_sqrt: Optional[np.ndarray] = None
        self.bip_svd_sign: Optional[np.ndarray] = None
        self.bip_cluster_stats: Dict[int, List[float]] = {}
        self.vc_stats: Dict[Tuple[str, int], List[float]] = {}
        self.train_bip_assign: Dict[int, Tuple[int, Tuple[str, int], float, float, float]] = {}

        # Pillar 2: EFIM / Closed Emerging Patterns
        self.pat_vec: Optional[CountVectorizer] = None
        self.pat_analyzer: Any = None
        self.freq_authors: Set[str] = set()
        self.closed_1items: Set[str] = set()
        self.closed_2items: Set[Tuple[str, str]] = set()
        self.pat_stats: Dict[Any, List[float]] = {}  # key -> [cnt_pos, cnt_elite, cnt_neg, u_pos, u_neg]
        self.train_tx_info: Dict[int, Tuple[Set[str], List[Tuple[str, str]], float, float, float, float, float]] = {}
        self.n_clean_pos: int = 1
        self.n_clean_elite: int = 1
        self.n_clean_neg: int = 1

        # Global priors & training references
        self.global_grade: float = 0.30
        self.global_pos: float = 0.60
        self.global_elite: float = 0.22
        self._global_n: int = 0
        self._global_sum_grade: float = 0.0
        self._global_sum_pos: float = 0.0
        self._global_sum_elite: float = 0.0
        self.train_pid_to_row: Dict[int, int] = {}
        self.train_group_ids: Optional[np.ndarray] = None
        self.group_to_rows: Dict[int, List[int]] = collections.defaultdict(list)
        self.train_fm_mask: Optional[np.ndarray] = None
        self.train_y_stats: Optional[np.ndarray] = None  # (N_train, 3): grade, pos, elite
        self._train_df_ref: Optional[pd.DataFrame] = None
        self._train_emb_ref: Optional[np.ndarray] = None
        self._n_inner_folds: int = 0
        self._train_inner_fold_id: np.ndarray = np.zeros(0, dtype=np.int64)
        self._vmf_fold_tables: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]] = []
        self._bip_fold_tables: List[Tuple[Dict[int, List[float]], Dict[Tuple[str, int], List[float]]]] = []
        self._pat_fold_tables: List[Tuple[Dict[Any, List[float]], int, int, int]] = []
        self.is_fitted: bool = False

    def feature_names(self) -> List[str]:
        """Returns deterministic feature column names."""
        names: List[str] = [f"cluster_vmf_prob_{k}" for k in range(self.n_vmf_clusters)]
        names.extend([
            "cluster_vmf_eb_grade",
            "cluster_vmf_eb_pos",
            "cluster_vmf_eb_elite",
            "cluster_vmf_max_prob",
            "cluster_vmf_entropy",
            "cluster_vmf_polar_pos_ll",
            "cluster_vmf_polar_neg_ll",
            "cluster_vmf_polar_llr",
        ])
        names.extend([f"cluster_bipartite_spec_{d}" for d in range(self.n_spectral_dims)])
        names.extend([
            "cluster_bipartite_eb_grade",
            "cluster_bipartite_eb_pos",
            "cluster_bipartite_eb_elite",
            "cluster_venue_cell_eb_grade",
            "cluster_venue_cell_eb_pos",
        ])
        names.extend([
            "pattern_closed_matched_log",
            "pattern_pos_log_odds_mean",
            "pattern_pos_log_odds_max",
            "pattern_pos_log_odds_min",
            "pattern_elite_log_odds_mean",
            "pattern_elite_log_odds_max",
            "pattern_efim_pos_util_mean",
            "pattern_efim_neg_util_mean",
            "pattern_efim_net_util",
            "pattern_pos_emerging_hits",
            "pattern_neg_emerging_hits",
            "pattern_2item_pos_log_odds_max",
            "pattern_2item_neg_log_odds_min",
            "pattern_2item_net_util",
        ])
        return names

    @staticmethod
    def _spherical_kmeans_pp_init(Z: np.ndarray, k: int, seed: int) -> np.ndarray:
        n = Z.shape[0]
        rng = np.random.RandomState(seed)
        chosen = [int(rng.randint(n))]
        for _ in range(1, k):
            sims = Z @ Z[chosen].T
            max_sim = np.max(sims, axis=1)
            dist = np.maximum(0.0, 1.0 - max_sim).astype(np.float64)
            s_dist = float(np.sum(dist))
            if s_dist <= 1e-12:
                probs = np.full(n, 1.0 / n, dtype=np.float64)
            else:
                probs = dist / s_dist
                probs /= np.sum(probs)
            chosen.append(int(rng.choice(n, p=probs)))
        return Z[chosen].copy()

    @classmethod
    def _fit_vmf_em(
        cls,
        Z: np.ndarray,
        n_clusters: int,
        seed: int = 42,
        max_iter: int = 30,
        kappa_range: Tuple[float, float] = (8.0, 40.0),
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n, d = Z.shape
        k_eff = min(n_clusters, max(1, n))
        centers = cls._spherical_kmeans_pp_init(Z, k_eff, seed=seed)
        kappas = np.full(k_eff, 20.0, dtype=np.float32)
        weights = np.full(k_eff, 1.0 / k_eff, dtype=np.float32)
        prev_ll = -np.inf

        for _ in range(max_iter):
            dots = Z @ centers.T
            logits = dots * kappas[None, :] + np.log(np.maximum(weights, 1e-12))[None, :]
            lse = logsumexp(logits, axis=1, keepdims=True)
            gamma = np.exp(logits - lse)

            nk = np.sum(gamma, axis=0) + 1e-9
            weights = (nk / float(n)).astype(np.float32)
            w_sums = gamma.T @ Z
            norms = np.linalg.norm(w_sums, axis=1, keepdims=True)
            valid = norms.squeeze(-1) > 1e-8
            new_centers = centers.copy()
            new_centers[valid] = (w_sums[valid] / norms[valid]).astype(np.float32)
            centers = new_centers

            r_bar = np.clip(norms.squeeze(-1) / nk, 0.05, 0.96)
            raw_k = (r_bar * float(d) - r_bar ** 3) / np.maximum(1e-6, 1.0 - r_bar ** 2)
            # Rescale kappa proportionally so high-D vectors retain calibrated soft posteriors
            scaled_k = raw_k * min(1.0, 64.0 / max(1.0, float(d)))
            kappas = np.clip(scaled_k, kappa_range[0], kappa_range[1]).astype(np.float32)

            cur_ll = float(np.sum(lse))
            if abs(cur_ll - prev_ll) < 1e-4 * max(1.0, abs(cur_ll)):
                break
            prev_ll = cur_ll

        return centers.astype(np.float32), kappas, weights

    @staticmethod
    def _vmf_posterior(
        Z: np.ndarray, centers: np.ndarray, kappas: np.ndarray, weights: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        dots = Z @ centers.T
        logits = dots * kappas[None, :] + np.log(np.maximum(weights, 1e-12))[None, :]
        lse = logsumexp(logits, axis=1, keepdims=True)
        gamma = np.exp(logits - lse).astype(np.float32)
        return gamma, lse.squeeze(-1).astype(np.float32)

    def _prepare_embedding(self, df: pd.DataFrame, emb: Optional[np.ndarray], fit_mode: bool) -> np.ndarray:
        if emb is not None and emb.shape[0] == len(df) and emb.shape[1] > 0:
            self._uses_fallback_emb = False
            return l2_normalize(emb)

        texts = [
            f"{safe_str(r.get('venue', ''))} {safe_str(r.get('title', ''))} {safe_str(r.get('abstract_or_tldr', ''))[:400]}"
            for _, r in df.iterrows()
        ]
        if fit_mode:
            self._uses_fallback_emb = True
            self._fallback_vec = CountVectorizer(ngram_range=(1, 2), min_df=1, max_features=4000, stop_words="english")
            X_cnt = self._fallback_vec.fit_transform(texts).astype(np.float32)
            n_comp = min(32, max(1, min(X_cnt.shape[0] - 1, X_cnt.shape[1] - 1)))
            self._fallback_svd = TruncatedSVD(n_components=n_comp, random_state=self.seed)
            Z = self._fallback_svd.fit_transform(X_cnt)
            return l2_normalize(Z)
        else:
            assert self._fallback_vec is not None and self._fallback_svd is not None
            X_cnt = self._fallback_vec.transform(texts).astype(np.float32)
            Z = self._fallback_svd.transform(X_cnt)
            return l2_normalize(Z)

    def _build_bipartite_docs(self, df: pd.DataFrame, vmf_assign: np.ndarray) -> List[str]:
        docs: List[str] = []
        for idx, (_, row) in enumerate(df.iterrows()):
            venue = safe_str(row.get("venue", "")).lower() or "unk"
            role = safe_str(row.get("paper_role", "THEORY_ALGO")).lower()
            title = safe_str(row.get("title", "")).lower()
            concepts = safe_str(row.get("concepts", "")).lower()
            abs_txt = safe_str(row.get("abstract_or_tldr", "")).lower()[:400]
            cid = int(vmf_assign[idx])
            toks = [
                f"venue_{venue}",
                f"role_{role}",
                f"vmf_{cid}",
                f"vclust_{venue}_{cid}",
            ]
            auths = parse_authors(get_effective_authors_raw(row))[:4]
            for a in auths:
                toks.append(f"auth_{a.replace(' ', '_')}")
            docs.append(" ".join(toks) + " " + title + " " + concepts + " " + abs_txt)
        return docs

    def _extract_tx_items(self, row: pd.Series, pid: int, is_train_fit: bool) -> Set[str]:
        venue = safe_str(row.get("venue", "")).lower() or "unk"
        role = safe_str(row.get("paper_role", "THEORY_ALGO")).upper() or "THEORY_ALGO"
        items: Set[str] = {
            f"VENUE:{venue}",
            f"ROLE:{role}",
            f"V_ROLE:{venue}_{role}",
        }
        for a in parse_authors(get_effective_authors_raw(row))[:6]:
            if a in self.freq_authors:
                items.add(f"AUTH:{a}")
        raw_concepts = re.split(r"[;,|\s]+", safe_str(row.get("concepts", "")).lower())
        concepts = [tok.strip(";,.") for tok in raw_concepts if tok.strip(";,.")]
        for c in concepts[:8]:
            if c and c != "general_theory":
                items.add(f"CONCEPT:{c}")
        text = f"{safe_str(row.get('title', ''))} {safe_str(row.get('abstract_or_tldr', ''))[:600]}"
        if self.pat_analyzer is not None:
            for tok in self.pat_analyzer(text):
                items.add(f"KEY:{tok}")
        return items

    def fit(
        self,
        train_df: pd.DataFrame,
        train_emb: Optional[np.ndarray] = None,
        group_ids: Optional[np.ndarray] = None,
    ) -> "PatternClusterMiner":
        """Fits vMF, Bipartite Spectral Co-Clustering, and EFIM/Emerging miners on `train_df` only."""
        self._train_df_ref = train_df
        n = len(train_df)
        gids = group_ids if group_ids is not None else get_group_ids(train_df)
        self.train_group_ids = np.asarray(gids, dtype=np.int64)
        self.group_to_rows.clear()
        self.train_pid_to_row.clear()
        for r_idx, (_, row) in enumerate(train_df.iterrows()):
            pid = int(row.get("id", r_idx))
            self.train_pid_to_row[pid] = r_idx
            self.group_to_rows[int(self.train_group_ids[r_idx])].append(r_idx)

        fm_mask = get_frontmatter_mask(train_df)
        self.train_fm_mask = fm_mask
        y_col = "Label" if "Label" in train_df.columns else "label"
        labels = pd.to_numeric(train_df[y_col], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)
        grades = (labels - 1.0) / 4.0
        pos_bin = (labels >= 2.0).astype(np.float64)
        elite_bin = (labels >= 4.0).astype(np.float64)
        self.train_y_stats = np.column_stack([grades, pos_bin, elite_bin]).astype(np.float32)

        non_fm = ~fm_mask
        if np.any(non_fm):
            self._global_n = int(np.sum(non_fm))
            self._global_sum_grade = float(np.sum(grades[non_fm]))
            self._global_sum_pos = float(np.sum(pos_bin[non_fm]))
            self._global_sum_elite = float(np.sum(elite_bin[non_fm]))
            self.global_grade = self._global_sum_grade / self._global_n
            self.global_pos = self._global_sum_pos / self._global_n
            self.global_elite = self._global_sum_elite / self._global_n
        else:
            self._global_n = 0
            self._global_sum_grade = self._global_sum_pos = self._global_sum_elite = 0.0

        Z = self._prepare_embedding(train_df, train_emb, fit_mode=True)
        self._train_emb_ref = Z

        # 1A. Spherical vMF (K=24) on Train_Fold_k
        k_eff = min(self.n_vmf_clusters, max(2, n // 4))
        self.vmf_k_eff = k_eff
        self.vmf_centers, self.vmf_kappas, self.vmf_weights = self._fit_vmf_em(
            Z, n_clusters=k_eff, seed=self.seed
        )
        gamma_tr, _ = self._vmf_posterior(Z, self.vmf_centers, self.vmf_kappas, self.vmf_weights)
        self.vmf_train_gamma = gamma_tr

        valid_w = non_fm.astype(np.float64)[:, None]
        g_masked = gamma_tr * valid_w
        self.vmf_N_k = np.sum(g_masked, axis=0)
        self.vmf_S_grade = np.sum(g_masked * grades[:, None], axis=0)
        self.vmf_S_pos = np.sum(g_masked * pos_bin[:, None], axis=0)
        self.vmf_S_elite = np.sum(g_masked * elite_bin[:, None], axis=0)

        # Internal 5-fold partition (label-blind & group-invariant) for zero-leakage supervised cluster/pattern stats
        self._polar_inner_models.clear()
        self._polar_train_oof = np.zeros((n, 3), dtype=np.float32)
        inner_folds = make_internal_folds(pos_bin, self.train_group_ids, n_splits=5, seed=self.seed)
        self._n_inner_folds = len(inner_folds)
        self._train_inner_fold_id = np.zeros(n, dtype=np.int64)
        for m_idx, (_, in_va) in enumerate(inner_folds):
            self._train_inner_fold_id[in_va] = m_idx

        self._vmf_fold_tables.clear()
        c_vmf = self.bayes_c
        for in_tr, _ in inner_folds:
            clean_tr = np.zeros(n, dtype=bool)
            clean_tr[in_tr] = non_fm[in_tr]
            gn_m = int(np.sum(clean_tr))
            p_g_m = float(np.sum(grades[clean_tr]) / gn_m) if gn_m > 0 else self.global_grade
            p_p_m = float(np.sum(pos_bin[clean_tr]) / gn_m) if gn_m > 0 else self.global_pos
            p_e_m = float(np.sum(elite_bin[clean_tr]) / gn_m) if gn_m > 0 else self.global_elite
            w_m = clean_tr.astype(np.float64)[:, None]
            gm = gamma_tr * w_m
            n_k_m = np.sum(gm, axis=0)
            s_g_m = np.sum(gm * grades[:, None], axis=0)
            s_p_m = np.sum(gm * pos_bin[:, None], axis=0)
            s_e_m = np.sum(gm * elite_bin[:, None], axis=0)
            rate_g_m = ((s_g_m + c_vmf * p_g_m) / (n_k_m + c_vmf)).astype(np.float32)
            rate_p_m = ((s_p_m + c_vmf * p_p_m) / (n_k_m + c_vmf)).astype(np.float32)
            rate_e_m = ((s_e_m + c_vmf * p_e_m) / (n_k_m + c_vmf)).astype(np.float32)
            self._vmf_fold_tables.append((rate_g_m, rate_p_m, rate_e_m, p_g_m, p_p_m, p_e_m))
        for in_tr, in_va in inner_folds:
            in_non_fm = non_fm[in_tr]
            pos_sub = Z[in_tr][(labels[in_tr] >= 4.0) & in_non_fm]
            neg_sub = Z[in_tr][(labels[in_tr] == 1.0) & in_non_fm]
            if len(pos_sub) < 2:
                pos_sub = Z[in_tr]
            if len(neg_sub) < 2:
                neg_sub = Z[in_tr]
            m_pos = self._fit_vmf_em(pos_sub, n_clusters=min(8, len(pos_sub)), seed=self.seed, max_iter=18)
            m_neg = self._fit_vmf_em(neg_sub, n_clusters=min(6, len(neg_sub)), seed=self.seed, max_iter=18)
            self._polar_inner_models.append((m_pos, m_neg))
            _, lp = self._vmf_posterior(Z[in_va], *m_pos)
            _, ln = self._vmf_posterior(Z[in_va], *m_neg)
            self._polar_train_oof[in_va, 0] = lp
            self._polar_train_oof[in_va, 1] = ln
            self._polar_train_oof[in_va, 2] = lp - ln

        # 1B. Bipartite Spectral Co-Clustering (venue x cluster/terms) strictly on Train_Fold_k
        vmf_assign = np.argmax(gamma_tr, axis=1)
        bip_docs = self._build_bipartite_docs(train_df, vmf_assign)
        min_df_b = 2 if n >= 30 else 1
        self.bip_vec = CountVectorizer(max_features=3500, min_df=min_df_b, token_pattern=r"(?u)\b[a-zA-Z0-9_]{2,}\b")
        A = self.bip_vec.fit_transform(bip_docs).astype(np.float32)
        if A.shape[1] == 0:
            self.bip_vec = CountVectorizer(max_features=3500, min_df=1)
            A = self.bip_vec.fit_transform(bip_docs).astype(np.float32)

        r_deg = np.maximum(1.0, np.asarray(A.sum(axis=1)).ravel())
        c_deg = np.maximum(1.0, np.asarray(A.sum(axis=0)).ravel())
        self.bip_col_inv_sqrt = (1.0 / np.sqrt(c_deg)).astype(np.float32)
        A_norm = (sparse.diags(1.0 / np.sqrt(r_deg)) @ A @ sparse.diags(self.bip_col_inv_sqrt)).tocsr()

        n_comp = min(self.n_spectral_dims, max(1, min(A_norm.shape[0] - 1, A_norm.shape[1] - 1)))
        self.bip_svd = TruncatedSVD(n_components=n_comp, random_state=self.seed)
        U_raw = self.bip_svd.fit_transform(A_norm)
        # Deterministic column sign based on right singular vectors
        vt = self.bip_svd.components_
        signs = np.ones(n_comp, dtype=np.float32)
        for j in range(n_comp):
            max_idx = int(np.argmax(np.abs(vt[j])))
            if vt[j, max_idx] < 0:
                signs[j] = -1.0
                self.bip_svd.components_[j] *= -1.0
        self.bip_svd_sign = signs
        U_signed = U_raw * signs[None, :]
        if n_comp < self.n_spectral_dims:
            U_signed = np.pad(U_signed, ((0, 0), (0, self.n_spectral_dims - n_comp)))
        U_norm = l2_normalize(U_signed)

        k_bip = min(self.n_bipartite_clusters, max(2, n // 4))
        self.bip_kmeans = MiniBatchKMeans(n_clusters=k_bip, random_state=self.seed, batch_size=min(256, n), n_init=5)
        bip_assign = self.bip_kmeans.fit_predict(U_norm)

        self.bip_cluster_stats.clear()
        self.vc_stats.clear()
        self.train_bip_assign.clear()
        for idx, (_, row) in enumerate(train_df.iterrows()):
            pid = int(row.get("id", idx))
            if fm_mask[idx]:
                continue
            cid = int(bip_assign[idx])
            venue = safe_str(row.get("venue", "")).lower() or "unk"
            vc_key = (venue, int(vmf_assign[idx]))
            g_v, p_v, e_v = float(grades[idx]), float(pos_bin[idx]), float(elite_bin[idx])

            if cid not in self.bip_cluster_stats:
                self.bip_cluster_stats[cid] = [0.0, 0.0, 0.0, 0.0]
            self.bip_cluster_stats[cid][0] += 1.0
            self.bip_cluster_stats[cid][1] += g_v
            self.bip_cluster_stats[cid][2] += p_v
            self.bip_cluster_stats[cid][3] += e_v

            if vc_key not in self.vc_stats:
                self.vc_stats[vc_key] = [0.0, 0.0, 0.0]
            self.vc_stats[vc_key][0] += 1.0
            self.vc_stats[vc_key][1] += g_v
            self.vc_stats[vc_key][2] += p_v

            self.train_bip_assign[pid] = (cid, vc_key, g_v, p_v, e_v)

        self._bip_fold_tables.clear()
        for in_tr, _ in inner_folds:
            b_m: Dict[int, List[float]] = {}
            vc_m: Dict[Tuple[str, int], List[float]] = {}
            for idx in in_tr:
                if fm_mask[idx]:
                    continue
                row = train_df.iloc[idx]
                cid = int(bip_assign[idx])
                venue = safe_str(row.get("venue", "")).lower() or "unk"
                vc_key = (venue, int(vmf_assign[idx]))
                g_v, p_v, e_v = float(grades[idx]), float(pos_bin[idx]), float(elite_bin[idx])
                b_ent = b_m.setdefault(cid, [0.0, 0.0, 0.0, 0.0])
                b_ent[0] += 1.0
                b_ent[1] += g_v
                b_ent[2] += p_v
                b_ent[3] += e_v
                vc_ent = vc_m.setdefault(vc_key, [0.0, 0.0, 0.0])
                vc_ent[0] += 1.0
                vc_ent[1] += g_v
                vc_ent[2] += p_v
            self._bip_fold_tables.append((b_m, vc_m))

        # 2. Pillar 2: EFIM / Closed Emerging Patterns strictly on Train_Fold_k
        auth_cnts: collections.Counter[str] = collections.Counter()
        for idx, (_, row) in enumerate(train_df.iterrows()):
            if fm_mask[idx]:
                continue
            for a in set(parse_authors(get_effective_authors_raw(row))[:6]):
                auth_cnts[a] += 1
        self.freq_authors = {a for a, c in auth_cnts.items() if c >= 2}

        pat_texts = [
            f"{safe_str(r.get('title', ''))} {safe_str(r.get('abstract_or_tldr', ''))[:600]}"
            for _, r in train_df.iterrows()
        ]
        min_df_p = max(3, int(0.004 * n)) if n >= 100 else 1
        self.pat_vec = CountVectorizer(
            ngram_range=(1, 2),
            min_df=min_df_p,
            max_features=1200,
            stop_words="english",
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]{2,}\b",
        )
        try:
            self.pat_vec.fit(pat_texts)
        except ValueError:
            self.pat_vec = CountVectorizer(ngram_range=(1, 1), min_df=1, max_features=500)
            self.pat_vec.fit(pat_texts)
        self.pat_analyzer = self.pat_vec.build_analyzer()

        self.closed_1items.clear()
        self.closed_2items.clear()
        self.pat_stats.clear()
        self.train_tx_info.clear()

        clean_idx = np.where(non_fm)[0]
        self.n_clean_pos = int(np.sum(pos_bin[clean_idx] > 0.5))
        self.n_clean_elite = int(np.sum(elite_bin[clean_idx] > 0.5))
        self.n_clean_neg = int(np.sum(pos_bin[clean_idx] < 0.5))

        item_supp: collections.Counter[str] = collections.Counter()
        raw_txs: List[Tuple[int, Set[str], float, float, float, float, float]] = []

        for idx, (_, row) in enumerate(train_df.iterrows()):
            pid = int(row.get("id", idx))
            if fm_mask[idx]:
                continue
            tx = self._extract_tx_items(row, pid, is_train_fit=True)
            y_v = float(labels[idx])
            is_p = float(y_v >= 2.0)
            is_e = float(y_v >= 4.0)
            is_n = float(y_v < 2.0)
            u_pos = float((2.0 ** (max(1.0, y_v) - 1.0) - 1.0) / 15.0)
            u_neg = float(y_v < 2.0)
            for it in tx:
                item_supp[it] += 1
            raw_txs.append((pid, tx, is_p, is_e, is_n, u_pos, u_neg))

        min_supp = max(3, int(0.005 * max(1, len(raw_txs)))) if len(raw_txs) >= 60 else 1
        # Unsupervised closed-itemset candidate discovery inside Train_Fold_k (label-blind -> strict LGO/self invariance)
        freq_1 = {it for it, c in item_supp.items() if c >= min_supp}

        # EFIM 2-itemset mining over frequent 1-items (sorted deterministically by support/name)
        pair_supp: collections.Counter[Tuple[str, str]] = collections.Counter()
        tx_pairs_list: List[Tuple[int, Set[str], List[Tuple[str, str]], float, float, float, float, float]] = []

        for pid, tx, is_p, is_e, is_n, u_pos, u_neg in raw_txs:
            kept = sorted(it for it in tx if it in freq_1)[:20]
            pairs: List[Tuple[str, str]] = []
            for a_i in range(len(kept)):
                for b_i in range(a_i + 1, len(kept)):
                    pr = (kept[a_i], kept[b_i])
                    pair_supp[pr] += 1
                    pairs.append(pr)
            tx_pairs_list.append((pid, set(kept), pairs, is_p, is_e, is_n, u_pos, u_neg))

        freq_2 = {pr for pr, c in pair_supp.items() if c >= min_supp}
        # Closure check: drop 1-item `it` if some 2-item `(it, other)` has identical support
        non_closed_1: Set[str] = set()
        for a, b in freq_2:
            c2 = pair_supp[(a, b)]
            if c2 == item_supp[a]:
                non_closed_1.add(a)
            if c2 == item_supp[b]:
                non_closed_1.add(b)

        self.closed_1items = freq_1 - non_closed_1
        self.closed_2items = freq_2

        for pid, tx1, pairs, is_p, is_e, is_n, u_pos, u_neg in tx_pairs_list:
            c_tx1 = tx1 & self.closed_1items
            c_pairs = [pr for pr in pairs if pr in self.closed_2items]
            self.train_tx_info[pid] = (c_tx1, c_pairs, is_p, is_e, is_n, u_pos, u_neg)

            for pat in list(c_tx1) + list(c_pairs):
                if pat not in self.pat_stats:
                    self.pat_stats[pat] = [0.0, 0.0, 0.0, 0.0, 0.0]
                st = self.pat_stats[pat]
                st[0] += is_p
                st[1] += is_e
                st[2] += is_n
                st[3] += u_pos
                st[4] += u_neg

        # Precompute strict complement EFIM/pattern label stats per internal fold (zero S - y_i leak)
        self._pat_fold_tables.clear()
        pid_by_row = [int(r.get("id", idx)) for idx, (_, r) in enumerate(train_df.iterrows())]
        for in_tr, _ in inner_folds:
            p_stats_m: Dict[Any, List[float]] = {}
            np_m = ne_m = nn_m = 0
            for idx in in_tr:
                if fm_mask[idx]:
                    continue
                info = self.train_tx_info.get(pid_by_row[int(idx)])
                if info is None:
                    continue
                c_tx1, c_pairs, is_p, is_e, is_n, u_pos, u_neg = info
                if is_p > 0.5:
                    np_m += 1
                else:
                    nn_m += 1
                if is_e > 0.5:
                    ne_m += 1
                for pat in list(c_tx1) + list(c_pairs):
                    st_m = p_stats_m.setdefault(pat, [0.0, 0.0, 0.0, 0.0, 0.0])
                    st_m[0] += is_p
                    st_m[1] += is_e
                    st_m[2] += is_n
                    st_m[3] += u_pos
                    st_m[4] += u_neg
            self._pat_fold_tables.append((p_stats_m, max(1, np_m), max(1, ne_m), max(1, nn_m)))

        self.is_fitted = True
        return self

    def transform_train_oof(self) -> np.ndarray:
        """Transforms the fitted training split with strict LOO/LGO & internal OOF."""
        if not self.is_fitted or self._train_df_ref is None:
            raise RuntimeError("PatternClusterMiner must be fitted first.")
        return self._transform_impl(self._train_df_ref, self._train_emb_ref, is_train_ref=True)

    def transform(self, query_df: pd.DataFrame, query_emb: Optional[np.ndarray] = None) -> np.ndarray:
        """Transforms validation or test DataFrame strictly from fitted `Train_Fold_k` state."""
        if not self.is_fitted:
            raise RuntimeError("PatternClusterMiner must be fitted first.")
        Z_q = self._prepare_embedding(query_df, query_emb, fit_mode=False)
        return self._transform_impl(query_df, Z_q, is_train_ref=False)

    def _transform_impl(
        self,
        df: pd.DataFrame,
        Z: Optional[np.ndarray],
        is_train_ref: bool,
    ) -> np.ndarray:
        n = len(df)
        fnames = self.feature_names()
        out = np.zeros((n, len(fnames)), dtype=np.float32)
        if n == 0:
            return out
        assert Z is not None
        assert self.vmf_centers is not None and self.vmf_kappas is not None and self.vmf_weights is not None
        assert self.vmf_N_k is not None and self.vmf_S_grade is not None and self.vmf_S_pos is not None and self.vmf_S_elite is not None

        # 1A. vMF posteriors & shrunk cluster rates via internal OOF folds (zero S - y_i leak)
        if is_train_ref and self.vmf_train_gamma is not None:
            gamma = self.vmf_train_gamma
        else:
            gamma, _ = self._vmf_posterior(Z, self.vmf_centers, self.vmf_kappas, self.vmf_weights)

        gamma_pad = np.zeros((n, self.n_vmf_clusters), dtype=np.float32)
        gamma_pad[:, : self.vmf_k_eff] = gamma

        vmf_eb_grade = np.zeros(n, dtype=np.float32)
        vmf_eb_pos = np.zeros(n, dtype=np.float32)
        vmf_eb_elite = np.zeros(n, dtype=np.float32)
        vmf_max_p = np.max(gamma, axis=1).astype(np.float32)
        denom_ent = max(1.0, float(np.log(max(2, self.vmf_k_eff))))
        vmf_entropy = (-np.sum(gamma * np.log(np.maximum(gamma, 1e-12)), axis=1) / denom_ent).astype(np.float32)

        c = self.bayes_c
        n_inner = len(self._vmf_fold_tables)
        if is_train_ref and n_inner > 0:
            row_priors: List[Tuple[float, float, float]] = []
            for i in range(n):
                m = int(self._train_inner_fold_id[i])
                rate_g, rate_p, rate_e, p_g, p_p, p_e = self._vmf_fold_tables[m]
                row_priors.append((p_g, p_p, p_e))
                vmf_eb_grade[i] = float(np.dot(gamma[i], rate_g))
                vmf_eb_pos[i] = float(np.dot(gamma[i], rate_p))
                vmf_eb_elite[i] = float(np.dot(gamma[i], rate_e))
        elif n_inner > 0:
            mean_rg = np.mean([t[0] for t in self._vmf_fold_tables], axis=0)
            mean_rp = np.mean([t[1] for t in self._vmf_fold_tables], axis=0)
            mean_re = np.mean([t[2] for t in self._vmf_fold_tables], axis=0)
            vmf_eb_grade = (gamma @ mean_rg).astype(np.float32)
            vmf_eb_pos = (gamma @ mean_rp).astype(np.float32)
            vmf_eb_elite = (gamma @ mean_re).astype(np.float32)
            row_priors = [(t[3], t[4], t[5]) for t in self._vmf_fold_tables]
        else:
            rate_g = ((self.vmf_S_grade + c * self.global_grade) / (self.vmf_N_k + c)).astype(np.float32)
            rate_p = ((self.vmf_S_pos + c * self.global_pos) / (self.vmf_N_k + c)).astype(np.float32)
            rate_e = ((self.vmf_S_elite + c * self.global_elite) / (self.vmf_N_k + c)).astype(np.float32)
            vmf_eb_grade = (gamma @ rate_g).astype(np.float32)
            vmf_eb_pos = (gamma @ rate_p).astype(np.float32)
            vmf_eb_elite = (gamma @ rate_e).astype(np.float32)
            row_priors = [(self.global_grade, self.global_pos, self.global_elite)] * n

        # Polar vMF OOF / bagged inner predictions
        if is_train_ref and self._polar_train_oof is not None:
            polar_feats = self._polar_train_oof
        elif self._polar_inner_models:
            lp_acc = np.zeros(n, dtype=np.float32)
            ln_acc = np.zeros(n, dtype=np.float32)
            for m_pos, m_neg in self._polar_inner_models:
                _, lp = self._vmf_posterior(Z, *m_pos)
                _, ln = self._vmf_posterior(Z, *m_neg)
                lp_acc += lp
                ln_acc += ln
            lp_m = lp_acc / float(len(self._polar_inner_models))
            ln_m = ln_acc / float(len(self._polar_inner_models))
            polar_feats = np.column_stack([lp_m, ln_m, lp_m - ln_m]).astype(np.float32)
        else:
            polar_feats = np.zeros((n, 3), dtype=np.float32)

        # 1B. Bipartite Spectral Co-Clustering
        assert self.bip_vec is not None and self.bip_svd is not None and self.bip_kmeans is not None
        assert self.bip_col_inv_sqrt is not None and self.bip_svd_sign is not None
        vmf_assign = np.argmax(gamma, axis=1)
        bip_docs = self._build_bipartite_docs(df, vmf_assign)
        A_q = self.bip_vec.transform(bip_docs).astype(np.float32)
        r_deg_q = np.maximum(1.0, np.asarray(A_q.sum(axis=1)).ravel())
        A_norm_q = (sparse.diags(1.0 / np.sqrt(r_deg_q)) @ A_q @ sparse.diags(self.bip_col_inv_sqrt)).tocsr()
        U_q = self.bip_svd.transform(A_norm_q)
        if U_q.shape[1] < self.n_spectral_dims:
            U_q = np.pad(U_q, ((0, 0), (0, self.n_spectral_dims - U_q.shape[1])))
        spec_coords = l2_normalize(U_q)
        bip_assign_q = self.bip_kmeans.predict(spec_coords)

        bip_eb_grade = np.zeros(n, dtype=np.float32)
        bip_eb_pos = np.zeros(n, dtype=np.float32)
        bip_eb_elite = np.zeros(n, dtype=np.float32)
        vc_eb_grade = np.zeros(n, dtype=np.float32)
        vc_eb_pos = np.zeros(n, dtype=np.float32)

        for i, (_, row) in enumerate(df.iterrows()):
            cid = int(bip_assign_q[i])
            venue = safe_str(row.get("venue", "")).lower() or "unk"
            vc_key = (venue, int(vmf_assign[i]))

            if is_train_ref and self._bip_fold_tables:
                m = int(self._train_inner_fold_id[i])
                b_map, vc_map = self._bip_fold_tables[m]
                b_st = b_map.get(cid, [0.0, 0.0, 0.0, 0.0])
                vc_st = vc_map.get(vc_key, [0.0, 0.0, 0.0])
                p_g, p_p, p_e = row_priors[i]
                bip_eb_grade[i] = float((b_st[1] + c * p_g) / (b_st[0] + c))
                bip_eb_pos[i] = float((b_st[2] + c * p_p) / (b_st[0] + c))
                bip_eb_elite[i] = float((b_st[3] + c * p_e) / (b_st[0] + c))
                vc_eb_grade[i] = float((vc_st[1] + c * p_g) / (vc_st[0] + c))
                vc_eb_pos[i] = float((vc_st[2] + c * p_p) / (vc_st[0] + c))
            elif self._bip_fold_tables:
                bg_acc = bp_acc = be_acc = vcg_acc = vcp_acc = 0.0
                for m_idx, (b_map, vc_map) in enumerate(self._bip_fold_tables):
                    b_st = b_map.get(cid, [0.0, 0.0, 0.0, 0.0])
                    vc_st = vc_map.get(vc_key, [0.0, 0.0, 0.0])
                    p_g, p_p, p_e = row_priors[m_idx]
                    bg_acc += (b_st[1] + c * p_g) / (b_st[0] + c)
                    bp_acc += (b_st[2] + c * p_p) / (b_st[0] + c)
                    be_acc += (b_st[3] + c * p_e) / (b_st[0] + c)
                    vcg_acc += (vc_st[1] + c * p_g) / (vc_st[0] + c)
                    vcp_acc += (vc_st[2] + c * p_p) / (vc_st[0] + c)
                inv_k = 1.0 / float(len(self._bip_fold_tables))
                bip_eb_grade[i] = float(bg_acc * inv_k)
                bip_eb_pos[i] = float(bp_acc * inv_k)
                bip_eb_elite[i] = float(be_acc * inv_k)
                vc_eb_grade[i] = float(vcg_acc * inv_k)
                vc_eb_pos[i] = float(vcp_acc * inv_k)

        # 2. Pillar 2: EFIM / Closed Emerging Pattern Scoring via internal OOF folds
        def _score_efim_with_table(
            all_pats: List[Any],
            p_stats: Dict[Any, List[float]],
            n_pos_eff: int,
            n_elite_eff: int,
            n_neg_eff: int,
        ) -> np.ndarray:
            lo_pos_list: List[float] = []
            lo_elite_list: List[float] = []
            up_list: List[float] = []
            un_list: List[float] = []
            p2_lo_list: List[float] = []
            p2_up_list: List[float] = []
            p2_un_list: List[float] = []
            for pat in all_pats:
                st = p_stats.get(pat)
                if st is None:
                    continue
                cp, ce, cn, up, un = st[0], st[1], st[2], st[3], st[4]
                supp_p = (cp + 0.5) / (float(n_pos_eff) + 1.0)
                supp_e = (ce + 0.5) / (float(n_elite_eff) + 1.0)
                supp_n = (cn + 0.5) / (float(n_neg_eff) + 1.0)
                lo_pn = float(np.log(supp_p / supp_n))
                lo_en = float(np.log(supp_e / supp_n))
                lo_pos_list.append(lo_pn)
                lo_elite_list.append(lo_en)
                up_val = float(np.log1p(up))
                un_val = float(np.log1p(un))
                up_list.append(up_val)
                un_list.append(un_val)
                if isinstance(pat, tuple):
                    p2_lo_list.append(lo_pn)
                    p2_up_list.append(up_val)
                    p2_un_list.append(un_val)
            if not lo_pos_list:
                return np.zeros(14, dtype=np.float32)
            up_mean = float(np.mean(up_list))
            un_mean = float(np.mean(un_list))
            p2_up_m = float(np.mean(p2_up_list)) if p2_up_list else 0.0
            p2_un_m = float(np.mean(p2_un_list)) if p2_un_list else 0.0
            return np.array([
                float(np.log1p(len(lo_pos_list))),
                float(np.mean(lo_pos_list)),
                float(np.max(lo_pos_list)),
                float(np.min(lo_pos_list)),
                float(np.mean(lo_elite_list)),
                float(np.max(lo_elite_list)),
                up_mean,
                un_mean,
                up_mean - un_mean,
                float(sum(1 for v in lo_pos_list if v > 0.4)),
                float(sum(1 for v in lo_pos_list if v < -0.4)),
                float(np.max(p2_lo_list)) if p2_lo_list else 0.0,
                float(np.min(p2_lo_list)) if p2_lo_list else 0.0,
                p2_up_m - p2_un_m,
            ], dtype=np.float32)

        pat_feats = np.zeros((n, 14), dtype=np.float32)
        for i, (_, row) in enumerate(df.iterrows()):
            pid = int(row.get("id", i))
            if pid in self.train_tx_info:
                c_tx1, c_pairs, _, _, _, _, _ = self.train_tx_info[pid]
            else:
                raw_tx = self._extract_tx_items(row, pid, is_train_fit=False)
                c_tx1 = raw_tx & self.closed_1items
                kept = sorted(raw_tx)
                c_pairs = [
                    (kept[a_i], kept[b_i])
                    for a_i in range(len(kept))
                    for b_i in range(a_i + 1, len(kept))
                    if (kept[a_i], kept[b_i]) in self.closed_2items
                ]
            all_pats: List[Any] = list(c_tx1) + list(c_pairs)
            if not all_pats:
                continue

            if is_train_ref and self._pat_fold_tables:
                m = int(self._train_inner_fold_id[i])
                p_stats_m, np_m, ne_m, nn_m = self._pat_fold_tables[m]
                pat_feats[i] = _score_efim_with_table(all_pats, p_stats_m, np_m, ne_m, nn_m)
            elif self._pat_fold_tables:
                acc = np.zeros(14, dtype=np.float64)
                for p_stats_m, np_m, ne_m, nn_m in self._pat_fold_tables:
                    acc += _score_efim_with_table(all_pats, p_stats_m, np_m, ne_m, nn_m)
                pat_feats[i] = (acc / float(len(self._pat_fold_tables))).astype(np.float32)

        mat = np.column_stack([
            gamma_pad,
            vmf_eb_grade,
            vmf_eb_pos,
            vmf_eb_elite,
            vmf_max_p,
            vmf_entropy,
            polar_feats,
            spec_coords,
            bip_eb_grade,
            bip_eb_pos,
            bip_eb_elite,
            vc_eb_grade,
            vc_eb_pos,
            pat_feats,
        ]).astype(np.float32)
        return sanitize_matrix(mat)
