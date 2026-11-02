"""Bipartite Spectral Co-Clustering, Polarity vMF-EM & High-Utility Itemset Mining (HUIM / EFIM, Method-4 Tier 2)."""

from __future__ import annotations
import re
from typing import Dict, Any, List, Tuple, Set
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import logsumexp
from sklearn.preprocessing import normalize
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.cluster import MiniBatchKMeans

from src.utils.logger import get_logger
from src.data.preprocessor import Preprocessor

logger = get_logger(__name__)


class SpectralCoClusteringAndHUIM:
    """Upgraded Pillar 3 (Polarity vMF-EM + Bipartite Spectral Co-Clustering) and Pillar 4 (HUIM / EFIM & Emerging Patterns).

    1. Polarity vMF-EM:
       Fits von Mises-Fisher mixtures separately on Elite Set D_+ (y >= 4, K_+ = 12)
       and Skip Set D_- (y == 1, K_- = 8) to compute LLR_vMF(z_i).
    2. Bipartite Spectral Co-Clustering:
       Normalized SVD on A_norm = D_paper^{-1/2} A D_{term/doi/auth}^{-1/2} extracting 16 spectral coordinates
       and out-of-fold bipartite co-cluster utility expectation.
    3. High-Utility Itemset Mining (HUIM / EFIM) & Contrastive Emerging Patterns:
       Transactions T_i = {AUTH: a} U {CONCEPT: c} U {SUBVENUE: v} U {ROLE: rho} U {TERM: w}
       with positive utility u_+(y_i) = 2^{y_i - 1} - 1 and skip penalty u_-(y_i) = I(y_i == 1) * 4.0.
    """

    SCALAR_FEATURE_NAMES = [
        "vmf_llr_polarity",
        "vmf_pos_loglik",
        "vmf_neg_loglik",
        "vmf_max_pos_cosine",
        "vmf_max_neg_cosine",
        "bipartite_cocluster_oof_gain",
        "bipartite_cocluster_oof_read_rate",
        "huim_pos_utility_score",
        "huim_neg_skip_penalty",
        "huim_net_utility_contrast",
        "emerging_pattern_growth_ratio",
        "emerging_pattern_max_lift",
    ]

    def __init__(
        self,
        k_pos_vmf: int = 12,
        k_neg_vmf: int = 8,
        n_spectral_dims: int = 16,
        n_bipartite_clusters: int = 24,
    ) -> None:
        self.k_pos_vmf = k_pos_vmf
        self.k_neg_vmf = k_neg_vmf
        self.n_spectral_dims = n_spectral_dims
        self.n_bipartite_clusters = n_bipartite_clusters

        # Bipartite graph state
        self.bipartite_vec = CountVectorizer(max_features=4500, min_df=2, token_pattern=r"(?u)\b[\w:/\.\-]+\b")
        self.bipartite_svd = TruncatedSVD(n_components=n_spectral_dims, random_state=42)
        self.bipartite_kmeans = MiniBatchKMeans(n_clusters=n_bipartite_clusters, random_state=42, batch_size=256, n_init=3)
        self.col_deg_inv_sqrt: np.ndarray = np.array([], dtype=np.float32)
        self.id_to_spectral_coords: Dict[int, np.ndarray] = {}
        self.id_to_bipartite_cluster: Dict[int, int] = {}

        # Polarity vMF-EM state
        self.mu_pos: np.ndarray = np.empty((0, 1), dtype=np.float32)
        self.kappa_pos: np.ndarray = np.array([], dtype=np.float32)
        self.pi_pos: np.ndarray = np.array([], dtype=np.float32)
        self.mu_neg: np.ndarray = np.empty((0, 1), dtype=np.float32)
        self.kappa_neg: np.ndarray = np.array([], dtype=np.float32)
        self.pi_neg: np.ndarray = np.array([], dtype=np.float32)

        # HUIM & Emerging Pattern state
        self.item_pos_util: Dict[str, float] = {}
        self.item_neg_util: Dict[str, float] = {}
        self.item_pos_count: Dict[str, int] = {}
        self.item_neg_count: Dict[str, int] = {}
        self.pair_pos_util: Dict[Tuple[str, str], float] = {}
        self.pair_neg_util: Dict[Tuple[str, str], float] = {}
        self.n_pos_docs: int = 1
        self.n_neg_docs: int = 1
        self.trn_id_to_tx: Dict[int, Tuple[List[str], float, float, bool, bool]] = {}

        # Bipartite cluster OOF stats
        self.cluster_gain_sum: Dict[int, float] = {}
        self.cluster_read_sum: Dict[int, float] = {}
        self.cluster_cnt: Dict[int, int] = {}
        self.trn_id_to_bipartite_info: Dict[int, Tuple[int, float, float]] = {}
        self.global_gain_prior: float = 0.25
        self.global_read_prior: float = 0.62
        self.is_bipartite_fitted = False

    @staticmethod
    def _build_bipartite_tokens(row: pd.Series) -> str:
        """Constructs bipartite right-hand nodes: Technical Keyword Phrases + DOI Prefix + Normalized Authors."""
        title = str(row.get("title", "")).lower()
        concepts = str(row.get("concepts", "")).lower()
        venue = str(row.get("venue", "")).lower()
        year = int(row.get("year", 2020))
        role = str(row.get("paper_role", "THEORY_ALGO"))
        b_vol = str(row.get("book_volume_id", f"vol_{venue}_{year}"))

        words = [w for w in re.findall(r"\b[a-z][a-z0-9\-]{2,}\b", f"{title} {concepts}") if len(w) >= 3][:25]
        bigrams = [f"bg_{words[i]}_{words[i+1]}" for i in range(min(12, len(words) - 1))]
        auths = [f"auth_{a.replace(' ', '_')}" for a in Preprocessor.extract_normalized_authors(str(row.get("authors", "")))[:5]]
        doi_tok = f"vol_{b_vol.replace(' ', '_')}"
        role_tok = f"role_{role}"
        subv_tok = f"subv_{venue}_{year}"

        return " ".join(words + bigrams + auths + [doi_tok, role_tok, subv_tok])

    @staticmethod
    def _extract_transaction_items(row: pd.Series) -> List[str]:
        """Extracts transaction T_i = {AUTH: a} U {CONCEPT: c} U {SUBVENUE: v} U {ROLE: rho} U {TERM: w}."""
        items: List[str] = []
        venue = str(row.get("venue", "")).lower()
        year = int(row.get("year", 2020))
        subvenue = str(row.get("subvenue_type", f"{venue}_{year}"))
        role = str(row.get("paper_role", "THEORY_ALGO"))

        items.append(f"SUBVENUE:{subvenue}")
        items.append(f"VENUE_ROLE:{venue}_{role}")
        items.append(f"ROLE:{role}")

        for a_norm in Preprocessor.extract_normalized_authors(str(row.get("authors", "")))[:6]:
            items.append(f"AUTH:{a_norm}")

        concepts_str = str(row.get("concepts", "general_theory")).lower()
        for c in concepts_str.split()[:6]:
            if c:
                items.append(f"CONCEPT:{c}")
                items.append(f"V_CONCEPT:{venue}_{c}")

        title = str(row.get("title", "")).lower()
        key_terms = re.findall(r"\b(neural|verification|reachability|datalog|ontology|argumentation|answer|grounding|solver|explainab\w+|smt|sat|automata|temporal|epistemic|causal|description|nonmonotonic|bayesian|synthesis|model_checking)\b", title)
        for kt in set(key_terms):
            items.append(f"TERM:{kt}")

        return list(dict.fromkeys(items))

    def fit_unsupervised_bipartite(self, all_papers_df: pd.DataFrame) -> "SpectralCoClusteringAndHUIM":
        """Fits Bipartite Spectral Co-Clustering A_norm = D_paper^{-1/2} A D_{term/doi}^{-1/2} across all 3,090 papers."""
        corpus = [self._build_bipartite_tokens(row) for _, row in all_papers_df.iterrows()]
        A = self.bipartite_vec.fit_transform(corpus).astype(np.float32)

        row_deg = np.asarray(A.sum(axis=1)).ravel()
        col_deg = np.asarray(A.sum(axis=0)).ravel()
        row_inv_sqrt = 1.0 / np.sqrt(np.maximum(1.0, row_deg))
        self.col_deg_inv_sqrt = (1.0 / np.sqrt(np.maximum(1.0, col_deg))).astype(np.float32)

        D_r = sparse.diags(row_inv_sqrt)
        D_c = sparse.diags(self.col_deg_inv_sqrt)
        A_norm = (D_r @ A @ D_c).tocsr()

        U = self.bipartite_svd.fit_transform(A_norm)
        U_norm = normalize(np.nan_to_num(U, nan=0.0), norm="l2", axis=1).astype(np.float32)
        clusters = self.bipartite_kmeans.fit_predict(U_norm)

        self.id_to_spectral_coords.clear()
        self.id_to_bipartite_cluster.clear()
        for pid, coord, cid in zip(all_papers_df["id"].values.astype(int), U_norm, clusters):
            self.id_to_spectral_coords[int(pid)] = coord
            self.id_to_bipartite_cluster[int(pid)] = int(cid)

        self.is_bipartite_fitted = True
        logger.info(
            f"Fitted Bipartite Spectral Co-Clustering on {A_norm.shape} incidence matrix "
            f"({self.n_spectral_dims} spectral dims, {self.n_bipartite_clusters} co-clusters)."
        )
        return self

    @staticmethod
    def _fit_vmf_mixture(Z: np.ndarray, n_components: int, n_iter: int = 12) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fits a von Mises-Fisher (vMF) mixture model via Spherical EM on unit-norm embeddings Z."""
        N, d = Z.shape
        k_eff = min(n_components, max(1, N // 3))
        km = MiniBatchKMeans(n_clusters=k_eff, random_state=42, batch_size=min(256, N), n_init=3)
        labels = km.fit_predict(Z)

        mu = np.zeros((k_eff, d), dtype=np.float32)
        kappa = np.full(k_eff, 10.0, dtype=np.float32)
        pi = np.full(k_eff, 1.0 / k_eff, dtype=np.float32)

        for k in range(k_eff):
            mask = (labels == k)
            if np.any(mask):
                r_vec = np.mean(Z[mask], axis=0)
                r_norm = float(np.linalg.norm(r_vec))
                mu[k] = r_vec / max(r_norm, 1e-8)
                r_bar = min(0.95, max(0.05, r_norm))
                kappa[k] = float(np.clip(r_bar * (d - r_bar ** 2) / (1.0 - r_bar ** 2 + 1e-6), 2.0, 45.0))
                pi[k] = float(np.mean(mask))
            else:
                mu[k] = Z[k % N]

        # EM refinement iterations
        for _ in range(n_iter):
            # Log C_d(kappa) approximation for high dimension d: (d/2 - 1)*log(kappa) - kappa
            log_c = (0.5 * d - 1.0) * np.log(np.maximum(kappa, 1.0)) - kappa
            logits = Z @ (mu * kappa[:, None]).T + np.log(np.maximum(pi, 1e-6))[None, :] + log_c[None, :]
            log_norm = logsumexp(logits, axis=1, keepdims=True)
            resp = np.exp(logits - log_norm)

            nk = np.sum(resp, axis=0) + 1e-6
            pi = (nk / N).astype(np.float32)
            for k in range(k_eff):
                r_vec = np.sum(resp[:, k : k + 1] * Z, axis=0) / nk[k]
                r_norm = float(np.linalg.norm(r_vec))
                if r_norm > 1e-8:
                    mu[k] = (r_vec / r_norm).astype(np.float32)
                r_bar = min(0.95, max(0.05, r_norm))
                kappa[k] = float(np.clip(r_bar * (d - r_bar ** 2) / (1.0 - r_bar ** 2 + 1e-6), 2.0, 45.0))

        return mu, kappa, pi

    @staticmethod
    def _vmf_log_density(Z: np.ndarray, mu: np.ndarray, kappa: np.ndarray, pi: np.ndarray) -> np.ndarray:
        """Computes log(sum_k pi_k C_d(kappa_k) exp(kappa_k mu_k^T z_i)) scaled by dimension d."""
        d = Z.shape[1]
        log_c = (0.5 * d - 1.0) * np.log(np.maximum(kappa, 1.0)) - kappa
        logits = (Z @ (mu * kappa[:, None]).T + log_c[None, :]) / np.sqrt(float(d)) + np.log(np.maximum(pi, 1e-6))[None, :]
        return logsumexp(logits, axis=1).astype(np.float32)

    def fit_fold(
        self,
        train_df: pd.DataFrame,
        X_svd_train: np.ndarray,
    ) -> "SpectralCoClusteringAndHUIM":
        """Fits Polarity vMF-EM, Bipartite Co-Cluster OOF statistics, and HUIM / Emerging Patterns on training fold."""
        if not self.is_bipartite_fitted:
            self.fit_unsupervised_bipartite(train_df)

        Z_trn = normalize(np.nan_to_num(X_svd_train, nan=0.0), norm="l2", axis=1).astype(np.float32)
        y_trn = train_df["Label"].values.astype(float)
        is_fm = train_df.get("is_frontmatter_collision", pd.Series(0, index=train_df.index)).values == 1

        pos_mask = (y_trn >= 4.0) & (~is_fm)
        neg_mask = (y_trn == 1.0) & (~is_fm)

        # 1. Fit Polarity vMF-EM on D_+ (K_+ = 12) and D_- (K_- = 8)
        Z_pos = Z_trn[pos_mask] if np.any(pos_mask) else Z_trn[:20]
        Z_neg = Z_trn[neg_mask] if np.any(neg_mask) else Z_trn[-20:]
        self.mu_pos, self.kappa_pos, self.pi_pos = self._fit_vmf_mixture(Z_pos, self.k_pos_vmf)
        self.mu_neg, self.kappa_neg, self.pi_neg = self._fit_vmf_mixture(Z_neg, self.k_neg_vmf)

        # 2. Fit Bipartite Co-Cluster OOF Statistics
        self.cluster_gain_sum.clear()
        self.cluster_read_sum.clear()
        self.cluster_cnt.clear()
        self.trn_id_to_bipartite_info.clear()

        gains = (2.0 ** (y_trn - 1.0) - 1.0) / 15.0
        reads = (y_trn >= 2.0).astype(float)
        self.global_gain_prior = float(np.mean(gains))
        self.global_read_prior = float(np.mean(reads))

        for pid, g_v, r_v in zip(train_df["id"].values.astype(int), gains, reads):
            cid = self.id_to_bipartite_cluster.get(int(pid), 0)
            self.cluster_gain_sum[cid] = self.cluster_gain_sum.get(cid, 0.0) + float(g_v)
            self.cluster_read_sum[cid] = self.cluster_read_sum.get(cid, 0.0) + float(r_v)
            self.cluster_cnt[cid] = self.cluster_cnt.get(cid, 0) + 1
            self.trn_id_to_bipartite_info[int(pid)] = (cid, float(g_v), float(r_v))

        # 3. Fit High-Utility Itemset Mining (HUIM / EFIM) & Contrastive Emerging Patterns
        self.item_pos_util.clear()
        self.item_neg_util.clear()
        self.item_pos_count.clear()
        self.item_neg_count.clear()
        self.pair_pos_util.clear()
        self.pair_neg_util.clear()
        self.trn_id_to_tx.clear()

        self.n_pos_docs = max(1, int(np.sum(pos_mask)))
        self.n_neg_docs = max(1, int(np.sum(neg_mask)))

        for idx, (_, row) in enumerate(train_df.iterrows()):
            pid = int(row["id"])
            y_val = float(y_trn[idx])
            u_pos = float(2.0 ** (y_val - 1.0) - 1.0)  # in {0, 1, 3, 7, 15}
            u_neg = 4.0 if y_val == 1.0 else 0.0
            is_p = bool(pos_mask[idx])
            is_n = bool(neg_mask[idx])

            tx_items = self._extract_transaction_items(row)
            self.trn_id_to_tx[pid] = (tx_items, u_pos, u_neg, is_p, is_n)

            for it in tx_items:
                self.item_pos_util[it] = self.item_pos_util.get(it, 0.0) + u_pos
                self.item_neg_util[it] = self.item_neg_util.get(it, 0.0) + u_neg
                if is_p:
                    self.item_pos_count[it] = self.item_pos_count.get(it, 0) + 1
                if is_n:
                    self.item_neg_count[it] = self.item_neg_count.get(it, 0) + 1

            # High-utility 2-itemset mining over key items (EFIM upper-bound pruning)
            core_items = [it for it in tx_items if it.startswith(("AUTH:", "CONCEPT:", "SUBVENUE:"))][:8]
            for a_i in range(len(core_items)):
                for b_i in range(a_i + 1, len(core_items)):
                    pair = (core_items[a_i], core_items[b_i]) if core_items[a_i] < core_items[b_i] else (core_items[b_i], core_items[a_i])
                    self.pair_pos_util[pair] = self.pair_pos_util.get(pair, 0.0) + u_pos
                    self.pair_neg_util[pair] = self.pair_neg_util.get(pair, 0.0) + u_neg

        return self

    def extract_features(
        self,
        query_df: pd.DataFrame,
        X_svd_query: np.ndarray,
    ) -> np.ndarray:
        """Extracts 12 scalar vMF/HUIM/Bipartite features + 16 spectral co-clustering coordinates (28 dims total)."""
        N_q = len(query_df)
        Z_q = normalize(np.nan_to_num(X_svd_query, nan=0.0), norm="l2", axis=1).astype(np.float32)

        # 1. Polarity vMF-EM Log-Likelihood Ratio
        vmf_pos_ll = self._vmf_log_density(Z_q, self.mu_pos, self.kappa_pos, self.pi_pos)
        vmf_neg_ll = self._vmf_log_density(Z_q, self.mu_neg, self.kappa_neg, self.pi_neg)
        vmf_llr = vmf_pos_ll - vmf_neg_ll

        vmf_max_pos_cos = np.max(Z_q @ self.mu_pos.T, axis=1).astype(np.float32)
        vmf_max_neg_cos = np.max(Z_q @ self.mu_neg.T, axis=1).astype(np.float32)

        # 2. Bipartite Spectral Co-Clustering coordinates & OOF cluster utility + 3. HUIM & Emerging Patterns
        bipartite_gain = np.zeros(N_q, dtype=np.float32)
        bipartite_read = np.zeros(N_q, dtype=np.float32)
        huim_pos_score = np.zeros(N_q, dtype=np.float32)
        huim_neg_penalty = np.zeros(N_q, dtype=np.float32)
        ep_growth_ratio = np.zeros(N_q, dtype=np.float32)
        ep_max_lift = np.zeros(N_q, dtype=np.float32)
        spectral_coords = np.zeros((N_q, self.n_spectral_dims), dtype=np.float32)

        for i, (_, row) in enumerate(query_df.iterrows()):
            pid = int(row["id"])

            # Spectral coordinates
            if pid in self.id_to_spectral_coords:
                spectral_coords[i] = self.id_to_spectral_coords[pid]
                cid = self.id_to_bipartite_cluster[pid]
            else:
                tok_str = self._build_bipartite_tokens(row)
                a_vec = self.bipartite_vec.transform([tok_str]).astype(np.float32)
                r_deg = max(1.0, float(a_vec.sum()))
                a_norm = a_vec.multiply(1.0 / np.sqrt(r_deg)).multiply(self.col_deg_inv_sqrt)
                u_vec = normalize(self.bipartite_svd.transform(a_norm), norm="l2", axis=1)[0].astype(np.float32)
                spectral_coords[i] = u_vec
                cid = int(self.bipartite_kmeans.predict(u_vec[None, :])[0])

            # Leave-One-Out Bipartite Co-Cluster Expected Gain & Read Rate
            c_g_sum = self.cluster_gain_sum.get(cid, 0.0)
            c_r_sum = self.cluster_read_sum.get(cid, 0.0)
            c_cnt = self.cluster_cnt.get(cid, 0)
            if pid in self.trn_id_to_bipartite_info:
                _, self_g, self_r = self.trn_id_to_bipartite_info[pid]
                c_g_sum -= self_g
                c_r_sum -= self_r
                c_cnt -= 1

            bipartite_gain[i] = float((c_g_sum + 3.0 * self.global_gain_prior) / (max(0, c_cnt) + 3.0))
            bipartite_read[i] = float((c_r_sum + 3.0 * self.global_read_prior) / (max(0, c_cnt) + 3.0))

            # Leave-One-Out HUIM & Contrastive Emerging Pattern Evaluation
            if pid in self.trn_id_to_tx:
                tx_items, self_upos, self_uneg, self_isp, self_isn = self.trn_id_to_tx[pid]
            else:
                tx_items = self._extract_transaction_items(row)
                self_upos, self_uneg, self_isp, self_isn = 0.0, 0.0, False, False

            pos_u_acc = 0.0
            neg_u_acc = 0.0
            growth_rates: List[float] = []

            for it in tx_items:
                up = max(0.0, self.item_pos_util.get(it, 0.0) - self_upos)
                un = max(0.0, self.item_neg_util.get(it, 0.0) - self_uneg)
                cp = max(0, self.item_pos_count.get(it, 0) - (1 if self_isp else 0))
                cn = max(0, self.item_neg_count.get(it, 0) - (1 if self_isn else 0))

                weight_type = 1.6 if it.startswith("AUTH:") else (1.25 if it.startswith("V_CONCEPT:") else 1.0)
                pos_u_acc += weight_type * np.log1p(up)
                neg_u_acc += weight_type * np.log1p(un)

                supp_pos = (cp + 0.5) / (self.n_pos_docs + 1.0)
                supp_neg = (cn + 0.5) / (self.n_neg_docs + 1.0)
                gr = supp_pos / supp_neg
                growth_rates.append(float(gr))

            # Add 2-itemset pair utilities
            core_items = [it for it in tx_items if it.startswith(("AUTH:", "CONCEPT:", "SUBVENUE:"))][:8]
            for a_i in range(len(core_items)):
                for b_i in range(a_i + 1, len(core_items)):
                    pair = (core_items[a_i], core_items[b_i]) if core_items[a_i] < core_items[b_i] else (core_items[b_i], core_items[a_i])
                    pup = max(0.0, self.pair_pos_util.get(pair, 0.0) - self_upos)
                    pun = max(0.0, self.pair_neg_util.get(pair, 0.0) - self_uneg)
                    pos_u_acc += 0.8 * np.log1p(pup)
                    neg_u_acc += 0.8 * np.log1p(pun)

            n_items = max(1.0, float(len(tx_items)))
            huim_pos_score[i] = float(pos_u_acc / n_items)
            huim_neg_penalty[i] = float(neg_u_acc / n_items)
            if growth_rates:
                ep_growth_ratio[i] = float(np.mean(np.log(growth_rates)))
                ep_max_lift[i] = float(np.log(max(growth_rates)))

        huim_net = huim_pos_score - 0.85 * huim_neg_penalty

        scalar_feats = np.column_stack([
            vmf_llr,
            vmf_pos_ll,
            vmf_neg_ll,
            vmf_max_pos_cos,
            vmf_max_neg_cos,
            bipartite_gain,
            bipartite_read,
            huim_pos_score,
            huim_neg_penalty,
            huim_net,
            ep_growth_ratio,
            ep_max_lift,
        ]).astype(np.float32)

        all_feats = np.column_stack([scalar_feats, spectral_coords]).astype(np.float32)
        return np.nan_to_num(all_feats, nan=0.0, posinf=0.0, neginf=0.0)
