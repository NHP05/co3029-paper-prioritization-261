"""Zero-Leakage Multi-Prototype, Top-K MaxSim, k-NN Density, OOF Probes & TF-IDF/SVD Miner."""

from __future__ import annotations

import collections
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge

from src.features._utils import (
    format_paper_text,
    get_frontmatter_mask,
    get_group_ids,
    get_target_domain_mask,
    l2_normalize,
    make_internal_folds,
    safe_str,
    sanitize_matrix,
)

# General CS / Formal Methods / KR / Logic research discipline indicators (zero specific paper substrings)
_DOMAIN_CONCEPT_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("neural_verification", re.compile(r"\b(neural\s+network[s]?|deep\s+learning|adversarial|robustness|relu|transformer)\b", re.I)),
    ("formal_verification", re.compile(r"\b(verif\w*|model\s+checking|reachability|safety|invariant|abstract\s+interpretation|symbolic\s+execution)\b", re.I)),
    ("sat_smt_solving", re.compile(r"\b(satisfiab\w*|\bsat\b|\bsmt\b|solver[s]?|constraint|quantified\s+boolean|\bqbf\b)\b", re.I)),
    ("logic_prog_asp", re.compile(r"\b(answer\s+set|logic\s+program\w*|\basp\b|datalog|prolog|nonmonotonic|grounding)\b", re.I)),
    ("kr_ontology", re.compile(r"\b(knowledge\s+representation|ontolog\w+|description\s+logic|semantic\s+web|belief\s+revision)\b", re.I)),
    ("argumentation_reasoning", re.compile(r"\b(argumentation|abduction|epistemic|causal|counterfactual|commonsense|planning)\b", re.I)),
    ("automata_temporal", re.compile(r"\b(automat[ao]n?|temporal\s+logic|\bltl\b|\bctl\b|synthesis|parity\s+game|petri\s+net)\b", re.I)),
    ("probabilistic_stochastic", re.compile(r"\b(probabilistic|markov|stochastic|bayesian|\bmdp\b|\bpomdp\b|uncertainty)\b", re.I)),
    ("explainability_xai", re.compile(r"\b(explainab\w*|interpretab\w*|\bxai\b|feature\s+attribution|shapley)\b", re.I)),
    ("complexity_type_theory", re.compile(r"\b(decidability|complexity|completeness|homotopy|type\s+theory|lambda\s+calculus|category\s+theory|proof\s+theory)\b", re.I)),
    ("hardware_cryptography", re.compile(r"\b(cryptograph\w*|cipher|side[\-\s]channel|hardware\s+security|circuit[s]?|fpga)\b", re.I)),
)

# Fixed retrieval fusion weights (never fitted on Val/Test)
_MODEL_FUSION_WEIGHTS: Dict[str, float] = {
    "zembed_4b": 1.30,
    "pplx_4b": 1.25,
    "qwen3_doc": 1.20,
    "qwen3_instr": 1.25,
    "sciembed_149m": 1.10,
    "specter2_prox": 1.00,
    "specter2_cls": 0.85,
    "ultrabert_380m": 1.00,
}

TARGET_VENUES: Tuple[str, ...] = ("cav", "lics", "kr", "lpnmr")


def compute_fused_embedding(embeddings: Dict[str, np.ndarray]) -> Tuple[np.ndarray, List[str]]:
    """Builds balanced full-dim L2-normalized fusion across available embedding spaces."""
    keys = sorted(embeddings.keys())
    if not keys:
        return np.zeros((0, 0), dtype=np.float32), []
    blocks: List[np.ndarray] = []
    for k in keys:
        w = float(np.sqrt(_MODEL_FUSION_WEIGHTS.get(k, 1.0)))
        blocks.append(l2_normalize(embeddings[k]) * w)
    fused = l2_normalize(np.hstack(blocks))
    return fused, keys


class _SafeBinaryLogistic:
    """Thin wrapper guarding degenerate single-class inner folds."""

    def __init__(self, C: float = 1.0, max_iter: int = 300, seed: int = 42) -> None:
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.seed = int(seed)
        self.clf: Optional[LogisticRegression] = None
        self.const_prob: float = 0.5

    def fit(self, X: Any, y: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> "_SafeBinaryLogistic":
        uniq = np.unique(y)
        if len(uniq) < 2:
            self.const_prob = float(uniq[0]) if len(uniq) == 1 else 0.5
            self.clf = None
            return self
        self.clf = LogisticRegression(C=self.C, max_iter=self.max_iter, solver="lbfgs", random_state=self.seed)
        self.clf.fit(X, y, sample_weight=sample_weight)
        return self

    def predict_proba_pos(self, X: Any) -> np.ndarray:
        if self.clf is None:
            return np.full(X.shape[0], self.const_prob, dtype=np.float32)
        return np.clip(self.clf.predict_proba(X)[:, 1], 1e-4, 1.0 - 1e-4).astype(np.float32)


class PrototypeAndTextMiner:
    """Computes full-dim prototypes, Top-K MaxSim, k-NN kernel estimates, embedding/TF-IDF probes, and SVD."""

    def __init__(
        self,
        svd_dim: int = 64,
        venue_shrink: float = 15.0,
        recency_decay: float = 0.25,
        knn_tau: float = 0.07,
        seed: int = 42,
    ) -> None:
        self.svd_dim = int(svd_dim)
        self.venue_shrink = float(venue_shrink)
        self.recency_decay = float(recency_decay)
        self.knn_tau = float(knn_tau)
        self.seed = int(seed)

        self.model_keys: List[str] = []
        self.train_df_ref: Optional[pd.DataFrame] = None
        self.train_ids: np.ndarray = np.zeros(0, dtype=np.int64)
        self.train_group_ids: np.ndarray = np.zeros(0, dtype=np.int64)
        self.train_venues: np.ndarray = np.zeros(0, dtype=object)
        self.train_years: np.ndarray = np.zeros(0, dtype=np.int64)
        self.train_labels: np.ndarray = np.zeros(0, dtype=np.float32)
        self.train_grades: np.ndarray = np.zeros(0, dtype=np.float32)
        self.train_fm_mask: np.ndarray = np.zeros(0, dtype=bool)
        self.train_target_mask: np.ndarray = np.zeros(0, dtype=bool)
        self.train_pid_to_row: Dict[int, int] = {}
        self.group_to_rows: Dict[int, List[int]] = collections.defaultdict(list)
        self.max_train_year: int = 2025

        # Stored normalized train embeddings and internal-fold structures
        self.train_embs: Dict[str, np.ndarray] = {}
        self.train_fused: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self._inner_folds: List[Tuple[np.ndarray, np.ndarray]] = []
        self._inner_proto_folds: List[Dict[str, Any]] = []
        self._inner_pool_idx: List[Dict[str, Any]] = []

        # Prototype raw unnormalized sums per space (full fallback if degenerate n < 4)
        self._proto_sums: Dict[str, Dict[str, Tuple[np.ndarray, Set[int]]]] = {}
        self._venue_pos_sums: Dict[str, Dict[str, Tuple[np.ndarray, Set[int]]]] = {}
        self._venue_neg_sums: Dict[str, Dict[str, Tuple[np.ndarray, Set[int]]]] = {}

        # TF-IDF & SVD strictly fit on Train_Fold_k
        self.word_vec: Optional[TfidfVectorizer] = None
        self.char_vec: Optional[TfidfVectorizer] = None
        self.svd: Optional[TruncatedSVD] = None
        self.svd_signs: Optional[np.ndarray] = None
        self.svd_actual_dim: int = 0
        self._train_tfidf_svd: np.ndarray = np.zeros((0, 64), dtype=np.float32)

        # Internal OOF probes
        self._emb_probe_train_oof: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self._tfidf_probe_train_oof: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self._joint_probe_train_oof: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self._emb_probe_models: List[Dict[str, Any]] = []
        self._tfidf_probe_models: List[Dict[str, Any]] = []
        self._joint_probe_models: List[Dict[str, Any]] = []

        self.is_fitted: bool = False

    def feature_names_and_groups(self) -> Tuple[List[str], Dict[str, List[int]]]:
        """Returns deterministic feature names and semantic group index map."""
        names: List[str] = []
        groups: Dict[str, List[int]] = collections.defaultdict(list)

        def add(group: str, col_name: str) -> None:
            groups[group].append(len(names))
            names.append(col_name)

        # 1. Prototypes on fused
        for p_name in (
            "global_pos", "target_pos", "hist_pos", "elite", "super_elite",
            "hard_neg", "venue_pos", "venue_neg", "recency_pos", "recency_elite",
        ):
            add("prototypes", f"proto_fused_{p_name}")
        for m_name in (
            "margin_global", "margin_target", "margin_target_hist",
            "margin_elite", "margin_super_elite", "margin_venue", "margin_recency",
        ):
            add("prototypes", f"proto_fused_{m_name}")

        # Per-model prototypes
        for mk in self.model_keys:
            for p_name in ("global_pos", "elite", "hard_neg", "venue_pos", "margin_pos", "margin_elite"):
                add("prototypes", f"proto_{mk}_{p_name}")

        # 2. Top-K MaxSim & Margins
        for k_top in (1, 3, 5, 10):
            for stat in ("pos", "elite", "neg", "margin_pos", "margin_elite"):
                add("knn", f"top{k_top}_fused_{stat}")
        for mk in self.model_keys:
            for stat in ("top1_pos", "top1_neg", "top1_margin", "top5_pos", "top5_neg", "top5_margin"):
                add("knn", f"{stat}_{mk}")

        # 3. Local k-NN Density & Kernel Expectations
        for k_nn in (5, 15, 30):
            for stat in ("density", "pos_density", "kernel_grade", "kernel_pos_prob", "kernel_elite_prob", "grade_std"):
                add("knn", f"knn_fused_k{k_nn}_{stat}")
        add("knn", "knn_fused_same_venue_k15_grade")
        add("knn", "knn_fused_same_venue_k15_pos")
        for mk in self.model_keys:
            add("knn", f"knn_{mk}_k15_grade")
            add("knn", f"knn_{mk}_k15_pos")

        # 4. Regularized Embedding OOF Probes
        for mk in self.model_keys:
            add("emb_probes", f"emb_probe_{mk}_ridge_grade")
            add("emb_probes", f"emb_probe_{mk}_logit_pos")
            add("emb_probes", f"emb_probe_{mk}_logit_elite")
        for col in (
            "emb_probe_joint_ridge_a10", "emb_probe_joint_ridge_a50",
            "emb_probe_joint_p_ge2", "emb_probe_joint_p_ge3",
            "emb_probe_joint_p_ge4", "emb_probe_joint_p_eq5",
            "emb_probe_joint_ordinal_grade",
        ):
            add("emb_probes", col)

        # 5. TF-IDF OOF Probes & TruncatedSVD(64)
        for col in (
            "tfidf_probe_ridge_a3", "tfidf_probe_ridge_a15",
            "tfidf_probe_logit_pos_c05", "tfidf_probe_logit_pos_c2",
            "tfidf_probe_logit_elite_c05", "tfidf_probe_logit_elite_c2",
        ):
            add("tfidf_probes", col)
        # 5B. Joint Multi-Embedding + TF-IDF Internal OOF Probes & Canonical Contract Columns
        for col in (
            "joint_emb_tfidf_ridge_a20",
            "joint_emb_tfidf_logit_pos_c05",
            "joint_emb_tfidf_logit_pos_c15",
            "joint_emb_tfidf_logit_elite_c10",
            "joint_emb_tfidf_target_ridge_a20",
            "joint_emb_tfidf_target_logit_pos",
            # Canonical PROJECT.md Interface Contract Columns (M4):
            "probe_joint_target_w_pos",
            "probe_joint_target_w_grade",
            "probe_venue_interact_pos",
            "probe_venue_interact_grade",
        ):
            add("joint_probes", col)
        for d in range(self.svd_dim):
            add("tfidf_svd", f"tfidf_svd_{d}")

        # 6. General domain-concept indicators
        for cname, _ in _DOMAIN_CONCEPT_PATTERNS:
            add("domain_concepts", f"concept_{cname}")
        add("domain_concepts", "concept_count_total")

        return names, dict(groups)

    @staticmethod
    def _build_venue_interact_matrix(
        Z: np.ndarray,
        venues: Sequence[Any] | np.ndarray,
        target_venues: Sequence[str] = TARGET_VENUES,
    ) -> np.ndarray:
        """Constructs hierarchical [Z, I(v=cav)*Z, I(v=lics)*Z, I(v=kr)*Z, I(v=lpnmr)*Z] matrix."""
        Z_arr = np.asarray(Z, dtype=np.float32)
        if Z_arr.ndim == 1:
            Z_arr = Z_arr.reshape(-1, 1) if len(venues) > 1 else Z_arr.reshape(1, -1)
        if Z_arr.shape[0] == 0:
            n_cols = Z_arr.shape[1] * (1 + len(target_venues))
            return np.zeros((0, n_cols), dtype=np.float32)
        v_clean = np.asarray([str(v).lower().strip() for v in venues], dtype=object)
        blocks = [Z_arr]
        for v in target_venues:
            mask = (v_clean == v)[:, None]
            blocks.append(np.where(mask, Z_arr, 0.0).astype(np.float32))
        return np.hstack(blocks).astype(np.float32)

    _build_venue_interaction_matrix = _build_venue_interact_matrix

    @staticmethod
    def _prepare_tfidf_texts(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
        word_texts: List[str] = []
        char_texts: List[str] = []
        for _, row in df.iterrows():
            venue = safe_str(row.get("venue", "")).lower()
            role = safe_str(row.get("paper_role", "THEORY_ALGO"))
            title = safe_str(row.get("title", ""))
            concepts = safe_str(row.get("concepts", "")).replace("_", " ")
            abstract = safe_str(row.get("abstract_or_tldr", ""))
            word_texts.append(f"{venue} {role} | {title} | {concepts} | {abstract}")
            char_texts.append(f"{title} | {concepts} | {abstract[:400]}")
        return word_texts, char_texts

    def _fit_tfidf(self, train_df: pd.DataFrame) -> sparse.csr_matrix:
        n = len(train_df)
        w_texts, c_texts = self._prepare_tfidf_texts(train_df)
        min_df_w = 2 if n >= 40 else 1
        min_df_c = 3 if n >= 50 else 1

        self.word_vec = TfidfVectorizer(
            ngram_range=(1, 2), min_df=min_df_w, max_features=25000, sublinear_tf=True
        )
        try:
            Xw = self.word_vec.fit_transform(w_texts)
        except ValueError:
            self.word_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=25000, sublinear_tf=True)
            Xw = self.word_vec.fit_transform(w_texts)

        self.char_vec = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=min_df_c, max_features=20000, sublinear_tf=True
        )
        try:
            Xc = self.char_vec.fit_transform(c_texts)
        except ValueError:
            self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, max_features=20000, sublinear_tf=True)
            Xc = self.char_vec.fit_transform(c_texts)

        X_sp = sparse.hstack([Xw, Xc], format="csr").astype(np.float32)

        n_comp = min(self.svd_dim, max(1, min(X_sp.shape[0] - 1, X_sp.shape[1] - 1)))
        self.svd_actual_dim = n_comp
        self.svd = TruncatedSVD(n_components=n_comp, random_state=self.seed)
        U_raw = self.svd.fit_transform(X_sp).astype(np.float32)
        vt = self.svd.components_
        signs = np.ones(n_comp, dtype=np.float32)
        for j in range(n_comp):
            idx_max = int(np.argmax(np.abs(vt[j])))
            if vt[j, idx_max] < 0:
                signs[j] = -1.0
                self.svd.components_[j] *= -1.0
        self.svd_signs = signs
        U_signed = U_raw * signs[None, :]
        if n_comp < self.svd_dim:
            U_signed = np.pad(U_signed, ((0, 0), (0, self.svd_dim - n_comp)))
        self._train_tfidf_svd = sanitize_matrix(U_signed)
        return X_sp

    def _transform_tfidf(self, df: pd.DataFrame) -> Tuple[sparse.csr_matrix, np.ndarray]:
        assert self.word_vec is not None and self.char_vec is not None and self.svd is not None
        w_texts, c_texts = self._prepare_tfidf_texts(df)
        Xw = self.word_vec.transform(w_texts)
        Xc = self.char_vec.transform(c_texts)
        X_sp = sparse.hstack([Xw, Xc], format="csr").astype(np.float32)
        U = self.svd.transform(X_sp).astype(np.float32)
        if U.shape[1] < self.svd_dim:
            U = np.pad(U, ((0, 0), (0, self.svd_dim - U.shape[1])))
        return X_sp, sanitize_matrix(U)

    def _build_prototypes_for_space(
        self,
        space_key: str,
        Z: np.ndarray,
        allow_mask: Optional[np.ndarray] = None,
        target_proto_sums: Optional[Dict[str, Dict[str, Tuple[np.ndarray, Set[int]]]]] = None,
        target_v_pos: Optional[Dict[str, Dict[str, Tuple[np.ndarray, Set[int]]]]] = None,
        target_v_neg: Optional[Dict[str, Dict[str, Tuple[np.ndarray, Set[int]]]]] = None,
    ) -> None:
        non_fm = ~self.train_fm_mask
        if allow_mask is not None:
            non_fm = non_fm & allow_mask
        pos_mask = (self.train_labels >= 2.0) & non_fm
        target_pos_mask = pos_mask & self.train_target_mask
        hist_pos_mask = pos_mask & (~self.train_target_mask)
        elite_mask = (self.train_labels >= 4.0) & non_fm
        super_mask = (self.train_labels >= 5.0) & non_fm
        neg_mask = (self.train_labels == 1.0) & non_fm

        def build_sum(mask: np.ndarray, weights: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Set[int]]:
            idx = np.where(mask)[0]
            if len(idx) == 0:
                return np.zeros(Z.shape[1], dtype=np.float64), set()
            if weights is None:
                vec = np.sum(Z[idx].astype(np.float64), axis=0)
            else:
                vec = np.sum(Z[idx].astype(np.float64) * weights[idx, None], axis=0)
            return vec, set(int(i) for i in idx)

        rec_w = np.exp(-self.recency_decay * np.maximum(0, self.max_train_year - self.train_years)).astype(np.float64)

        p_dest = target_proto_sums if target_proto_sums is not None else self._proto_sums
        vp_dest = target_v_pos if target_v_pos is not None else self._venue_pos_sums
        vn_dest = target_v_neg if target_v_neg is not None else self._venue_neg_sums

        p_dest[space_key] = {
            "global_pos": build_sum(pos_mask),
            "target_pos": build_sum(target_pos_mask),
            "hist_pos": build_sum(hist_pos_mask),
            "elite": build_sum(elite_mask),
            "super_elite": build_sum(super_mask),
            "hard_neg": build_sum(neg_mask),
            "recency_pos": build_sum(pos_mask, rec_w),
            "recency_elite": build_sum(elite_mask, rec_w),
        }

        v_pos: Dict[str, Tuple[np.ndarray, Set[int]]] = {}
        v_neg: Dict[str, Tuple[np.ndarray, Set[int]]] = {}
        for v in np.unique(self.train_venues):
            v_str = str(v)
            v_pos[v_str] = build_sum(pos_mask & (self.train_venues == v))
            v_neg[v_str] = build_sum(neg_mask & (self.train_venues == v))
        vp_dest[space_key] = v_pos
        vn_dest[space_key] = v_neg

    def fit(
        self,
        train_df: pd.DataFrame,
        train_embeddings: Optional[Dict[str, np.ndarray]] = None,
        group_ids: Optional[np.ndarray] = None,
        sample_weights: Optional[np.ndarray] = None,
    ) -> "PrototypeAndTextMiner":
        """Fits prototypes, TF-IDF/SVD, and internal 5-fold OOF linear probes strictly on `train_df`."""
        self.train_df_ref = train_df
        n = len(train_df)
        self.train_ids = pd.to_numeric(train_df["id"], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)
        gids = group_ids if group_ids is not None else get_group_ids(train_df)
        self.train_group_ids = np.asarray(gids, dtype=np.int64)
        self.train_pid_to_row = {int(pid): i for i, pid in enumerate(self.train_ids)}
        self.group_to_rows.clear()
        for i, gid in enumerate(self.train_group_ids):
            self.group_to_rows[int(gid)].append(i)

        self.train_venues = train_df["venue"].astype(str).str.lower().to_numpy()
        self.train_years = pd.to_numeric(train_df.get("year", 2020), errors="coerce").fillna(2020).to_numpy(dtype=np.int64)
        self.max_train_year = int(np.max(self.train_years)) if n > 0 else 2025

        y_col = "Label" if "Label" in train_df.columns else "label"
        self.train_labels = pd.to_numeric(train_df[y_col], errors="coerce").fillna(1.0).to_numpy(dtype=np.float32)
        self.train_grades = ((self.train_labels - 1.0) / 4.0).astype(np.float32)
        self.train_fm_mask = get_frontmatter_mask(train_df)
        self.train_target_mask = get_target_domain_mask(train_df)

        # 1. Fit TF-IDF + SVD strictly on Train_Fold_k
        X_sp_train = self._fit_tfidf(train_df)

        # 2. Prepare embedding spaces
        self.train_embs.clear()
        if train_embeddings:
            for mk in sorted(train_embeddings.keys()):
                self.train_embs[mk] = l2_normalize(train_embeddings[mk])
        else:
            # Text-only / minimal fallback
            self.train_embs["tfidf_svd"] = l2_normalize(self._train_tfidf_svd)

        self.train_fused, self.model_keys = compute_fused_embedding(self.train_embs)
        self._proto_sums.clear()
        self._venue_pos_sums.clear()
        self._venue_neg_sums.clear()
        self._build_prototypes_for_space("__fused__", self.train_fused)
        for mk in self.model_keys:
            self._build_prototypes_for_space(mk, self.train_embs[mk])

        # 3. Internal 5-fold OOF prototypes, neighbor pools, and linear probes strictly inside Train_Fold_k
        y_ge2 = (self.train_labels >= 2.0).astype(int)
        y_ge3 = (self.train_labels >= 3.0).astype(int)
        y_ge4 = (self.train_labels >= 4.0).astype(int)
        y_eq5 = (self.train_labels >= 5.0).astype(int)
        inner_folds = make_internal_folds(y_ge2, self.train_group_ids, n_splits=5, seed=self.seed)
        self._inner_folds = inner_folds
        self._inner_proto_folds.clear()
        self._inner_pool_idx.clear()

        non_fm_all = ~self.train_fm_mask
        unique_venues = [str(v) for v in np.unique(self.train_venues)]
        for in_tr, _ in inner_folds:
            tr_mask = np.zeros(n, dtype=bool)
            tr_mask[in_tr] = True
            p_sums_m: Dict[str, Dict[str, Tuple[np.ndarray, Set[int]]]] = {}
            vp_sums_m: Dict[str, Dict[str, Tuple[np.ndarray, Set[int]]]] = {}
            vn_sums_m: Dict[str, Dict[str, Tuple[np.ndarray, Set[int]]]] = {}
            self._build_prototypes_for_space("__fused__", self.train_fused, tr_mask, p_sums_m, vp_sums_m, vn_sums_m)
            for mk in self.model_keys:
                self._build_prototypes_for_space(mk, self.train_embs[mk], tr_mask, p_sums_m, vp_sums_m, vn_sums_m)
            self._inner_proto_folds.append({
                "proto_sums": p_sums_m,
                "venue_pos_sums": vp_sums_m,
                "venue_neg_sums": vn_sums_m,
            })

            clean_m = tr_mask & non_fm_all
            v_map_m = {v: np.where(clean_m & (self.train_venues == v))[0] for v in unique_venues}
            self._inner_pool_idx.append({
                "non_fm": np.where(clean_m)[0],
                "pos": np.where((self.train_labels >= 2.0) & clean_m)[0],
                "elite": np.where((self.train_labels >= 4.0) & clean_m)[0],
                "neg": np.where((self.train_labels == 1.0) & clean_m)[0],
                "venue_non_fm": v_map_m,
            })

        n_emb_cols = len(self.model_keys) * 3 + 7
        self._emb_probe_train_oof = np.zeros((n, n_emb_cols), dtype=np.float32)
        self._tfidf_probe_train_oof = np.zeros((n, 6), dtype=np.float32)
        self._joint_probe_train_oof = np.zeros((n, 10), dtype=np.float32)
        self._emb_probe_models.clear()
        self._tfidf_probe_models.clear()
        self._joint_probe_models.clear()

        # Precompute joint normalized concatenation, joint [embeddings + 1.5*TF-IDF] CSR matrix,
        # and hierarchical venue interaction representation
        X_joint_emb = np.hstack([self.train_embs[mk] for mk in self.model_keys]).astype(np.float32)
        X_joint_all = sparse.hstack([sparse.csr_matrix(X_joint_emb), X_sp_train * 1.5], format="csr")
        X_interact_tr = self._build_venue_interact_matrix(self.train_fused, self.train_venues)
        w_arr = np.asarray(sample_weights, dtype=np.float32) if sample_weights is not None else np.ones(n, dtype=np.float32)
        w_clean = np.where(self.train_fm_mask, 0.25 * w_arr, w_arr)
        t_mult = np.where(self.train_target_mask, 2.0, 0.5).astype(np.float32) if np.any(self.train_target_mask) else np.ones(n, dtype=np.float32)
        w_clean_target = w_clean * t_mult

        for in_tr, in_va in inner_folds:
            sw_tr = w_clean[in_tr]
            sw_tgt = w_clean_target[in_tr]
            emb_fold_models: Dict[str, Any] = {}
            col_ptr = 0
            for mk in self.model_keys:
                Zm = self.train_embs[mk]
                r_m = Ridge(alpha=10.0, random_state=self.seed).fit(Zm[in_tr], self.train_grades[in_tr], sample_weight=sw_tr)
                c2_m = _SafeBinaryLogistic(C=1.0, seed=self.seed).fit(Zm[in_tr], y_ge2[in_tr], sample_weight=sw_tr)
                c4_m = _SafeBinaryLogistic(C=1.0, seed=self.seed).fit(Zm[in_tr], y_ge4[in_tr], sample_weight=sw_tr)
                self._emb_probe_train_oof[in_va, col_ptr] = np.clip(r_m.predict(Zm[in_va]), 0.0, 1.0)
                self._emb_probe_train_oof[in_va, col_ptr + 1] = c2_m.predict_proba_pos(Zm[in_va])
                self._emb_probe_train_oof[in_va, col_ptr + 2] = c4_m.predict_proba_pos(Zm[in_va])
                emb_fold_models[mk] = (r_m, c2_m, c4_m)
                col_ptr += 3

            jr10 = Ridge(alpha=10.0, random_state=self.seed).fit(X_joint_emb[in_tr], self.train_grades[in_tr], sample_weight=sw_tr)
            jr50 = Ridge(alpha=50.0, random_state=self.seed).fit(X_joint_emb[in_tr], self.train_grades[in_tr], sample_weight=sw_tr)
            jc2 = _SafeBinaryLogistic(C=1.0, seed=self.seed).fit(X_joint_emb[in_tr], y_ge2[in_tr], sample_weight=sw_tr)
            jc3 = _SafeBinaryLogistic(C=1.0, seed=self.seed).fit(X_joint_emb[in_tr], y_ge3[in_tr], sample_weight=sw_tr)
            jc4 = _SafeBinaryLogistic(C=1.0, seed=self.seed).fit(X_joint_emb[in_tr], y_ge4[in_tr], sample_weight=sw_tr)
            jc5 = _SafeBinaryLogistic(C=1.0, seed=self.seed).fit(X_joint_emb[in_tr], y_eq5[in_tr], sample_weight=sw_tr)

            p2 = jc2.predict_proba_pos(X_joint_emb[in_va])
            p3 = jc3.predict_proba_pos(X_joint_emb[in_va])
            p4 = jc4.predict_proba_pos(X_joint_emb[in_va])
            p5 = jc5.predict_proba_pos(X_joint_emb[in_va])
            self._emb_probe_train_oof[in_va, col_ptr + 0] = np.clip(jr10.predict(X_joint_emb[in_va]), 0.0, 1.0)
            self._emb_probe_train_oof[in_va, col_ptr + 1] = np.clip(jr50.predict(X_joint_emb[in_va]), 0.0, 1.0)
            self._emb_probe_train_oof[in_va, col_ptr + 2] = p2
            self._emb_probe_train_oof[in_va, col_ptr + 3] = p3
            self._emb_probe_train_oof[in_va, col_ptr + 4] = p4
            self._emb_probe_train_oof[in_va, col_ptr + 5] = p5
            self._emb_probe_train_oof[in_va, col_ptr + 6] = 0.25 * (p2 + p3 + p4 + p5)
            emb_fold_models["__joint__"] = (jr10, jr50, jc2, jc3, jc4, jc5)
            self._emb_probe_models.append(emb_fold_models)

            # TF-IDF internal OOF probes
            tr3 = Ridge(alpha=3.0, random_state=self.seed).fit(X_sp_train[in_tr], self.train_grades[in_tr], sample_weight=sw_tr)
            tr15 = Ridge(alpha=15.0, random_state=self.seed).fit(X_sp_train[in_tr], self.train_grades[in_tr], sample_weight=sw_tr)
            tc2_a = _SafeBinaryLogistic(C=0.5, seed=self.seed).fit(X_sp_train[in_tr], y_ge2[in_tr], sample_weight=sw_tr)
            tc2_b = _SafeBinaryLogistic(C=2.0, seed=self.seed).fit(X_sp_train[in_tr], y_ge2[in_tr], sample_weight=sw_tr)
            tc4_a = _SafeBinaryLogistic(C=0.5, seed=self.seed).fit(X_sp_train[in_tr], y_ge4[in_tr], sample_weight=sw_tr)
            tc4_b = _SafeBinaryLogistic(C=2.0, seed=self.seed).fit(X_sp_train[in_tr], y_ge4[in_tr], sample_weight=sw_tr)

            self._tfidf_probe_train_oof[in_va, 0] = np.clip(tr3.predict(X_sp_train[in_va]), 0.0, 1.0)
            self._tfidf_probe_train_oof[in_va, 1] = np.clip(tr15.predict(X_sp_train[in_va]), 0.0, 1.0)
            self._tfidf_probe_train_oof[in_va, 2] = tc2_a.predict_proba_pos(X_sp_train[in_va])
            self._tfidf_probe_train_oof[in_va, 3] = tc2_b.predict_proba_pos(X_sp_train[in_va])
            self._tfidf_probe_train_oof[in_va, 4] = tc4_a.predict_proba_pos(X_sp_train[in_va])
            self._tfidf_probe_train_oof[in_va, 5] = tc4_b.predict_proba_pos(X_sp_train[in_va])
            self._tfidf_probe_models.append({
                "r3": tr3, "r15": tr15, "c2a": tc2_a, "c2b": tc2_b, "c4a": tc4_a, "c4b": tc4_b
            })

            # Joint Multi-Embedding + TF-IDF internal OOF probes
            ja_r20 = Ridge(alpha=20.0, random_state=self.seed).fit(X_joint_all[in_tr], self.train_grades[in_tr], sample_weight=sw_tr)
            ja_c2a = _SafeBinaryLogistic(C=0.5, seed=self.seed).fit(X_joint_all[in_tr], y_ge2[in_tr], sample_weight=sw_tr)
            ja_c2b = _SafeBinaryLogistic(C=1.5, seed=self.seed).fit(X_joint_all[in_tr], y_ge2[in_tr], sample_weight=sw_tr)
            ja_c4 = _SafeBinaryLogistic(C=1.0, seed=self.seed).fit(X_joint_all[in_tr], y_ge4[in_tr], sample_weight=sw_tr)
            ja_rtgt = Ridge(alpha=20.0, random_state=self.seed).fit(X_joint_all[in_tr], self.train_grades[in_tr], sample_weight=sw_tgt)
            ja_ctgt = _SafeBinaryLogistic(C=1.0, seed=self.seed).fit(X_joint_all[in_tr], y_ge2[in_tr], sample_weight=sw_tgt)

            # Hierarchical Venue x Embedding Interaction Probes (Ridge alpha=25.0, Logistic C=1.0)
            v_r25 = Ridge(alpha=25.0, random_state=self.seed).fit(
                X_interact_tr[in_tr], self.train_grades[in_tr], sample_weight=sw_tgt
            )
            v_c1 = _SafeBinaryLogistic(C=1.0, seed=self.seed).fit(
                X_interact_tr[in_tr], y_ge2[in_tr], sample_weight=sw_tgt
            )

            p_rtgt_val = np.clip(ja_rtgt.predict(X_joint_all[in_va]), 0.0, 1.0)
            p_ctgt_val = ja_ctgt.predict_proba_pos(X_joint_all[in_va])
            v_pos_val = v_c1.predict_proba_pos(X_interact_tr[in_va])
            v_grade_val = np.clip(v_r25.predict(X_interact_tr[in_va]), 0.0, 1.0)

            self._joint_probe_train_oof[in_va, 0] = np.clip(ja_r20.predict(X_joint_all[in_va]), 0.0, 1.0)
            self._joint_probe_train_oof[in_va, 1] = ja_c2a.predict_proba_pos(X_joint_all[in_va])
            self._joint_probe_train_oof[in_va, 2] = ja_c2b.predict_proba_pos(X_joint_all[in_va])
            self._joint_probe_train_oof[in_va, 3] = ja_c4.predict_proba_pos(X_joint_all[in_va])
            self._joint_probe_train_oof[in_va, 4] = p_rtgt_val
            self._joint_probe_train_oof[in_va, 5] = p_ctgt_val
            # Canonical M4 Contract Probes (PROJECT.md lines 80-87)
            self._joint_probe_train_oof[in_va, 6] = p_ctgt_val     # probe_joint_target_w_pos
            self._joint_probe_train_oof[in_va, 7] = p_rtgt_val     # probe_joint_target_w_grade
            self._joint_probe_train_oof[in_va, 8] = v_pos_val      # probe_venue_interact_pos
            self._joint_probe_train_oof[in_va, 9] = v_grade_val    # probe_venue_interact_grade

            self._joint_probe_models.append({
                "r20": ja_r20, "c2a": ja_c2a, "c2b": ja_c2b, "c4": ja_c4,
                "rtgt": ja_rtgt, "ctgt": ja_ctgt,
                "v_r25": v_r25, "v_ridge": v_r25,
                "v_c1": v_c1, "v_logit": v_c1,
            })

        self.is_fitted = True
        return self

    def _compute_proto_sim_vectorized(
        self,
        Z_q: np.ndarray,
        Z_tr: np.ndarray,
        sum_vec: np.ndarray,
        member_set: Set[int],
        query_train_rows: Optional[List[List[int]]],
        recency_weights: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Computes exact L2-normalized cosine similarity to prototype with optional LOO/LGO exclusion."""
        n_q = Z_q.shape[0]
        raw_norm = float(np.linalg.norm(sum_vec))
        if raw_norm <= 1e-8 or not member_set:
            return np.zeros(n_q, dtype=np.float32)

        mu = (sum_vec / raw_norm).astype(np.float32)
        sims = (Z_q @ mu).astype(np.float32)
        if query_train_rows is None:
            return sims

        # Adjust ONLY rows whose excluded group rows overlap `member_set`
        for i, excl_list in enumerate(query_train_rows):
            hits = [r for r in excl_list if r in member_set]
            if not hits:
                continue
            if recency_weights is None:
                sub_vec = np.sum(Z_tr[hits].astype(np.float64), axis=0)
            else:
                sub_vec = np.sum(Z_tr[hits].astype(np.float64) * recency_weights[hits, None], axis=0)
            eff = sum_vec - sub_vec
            eff_norm = float(np.linalg.norm(eff))
            if eff_norm <= 1e-8:
                sims[i] = 0.0
            else:
                sims[i] = float(np.dot(Z_q[i], (eff / eff_norm).astype(np.float32)))
        return sims

    def _compute_shrunk_venue_proto_sim(
        self,
        Z_q: np.ndarray,
        Z_tr: np.ndarray,
        q_venues: np.ndarray,
        venue_sums: Dict[str, Tuple[np.ndarray, Set[int]]],
        global_bundle: Tuple[np.ndarray, Set[int]],
        query_train_rows: Optional[List[List[int]]],
    ) -> np.ndarray:
        n_q = Z_q.shape[0]
        out = np.zeros(n_q, dtype=np.float32)
        g_sum, g_members = global_bundle
        g_norm = float(np.linalg.norm(g_sum))
        if g_norm <= 1e-8:
            return out
        mu_global = g_sum / g_norm

        for v in np.unique(q_venues):
            v_str = str(v)
            mask = q_venues == v
            idx_q = np.where(mask)[0]
            v_sum, v_members = venue_sums.get(v_str, (np.zeros_like(g_sum), set()))
            combined = v_sum + self.venue_shrink * mu_global
            c_norm = float(np.linalg.norm(combined))
            if c_norm > 1e-8:
                out[idx_q] = Z_q[idx_q] @ (combined / c_norm).astype(np.float32)

            if query_train_rows is not None:
                for i in idx_q:
                    excl = query_train_rows[i]
                    g_hits = [r for r in excl if r in g_members]
                    v_hits = [r for r in excl if r in v_members]
                    if not g_hits and not v_hits:
                        continue
                    g_eff = g_sum - (np.sum(Z_tr[g_hits].astype(np.float64), axis=0) if g_hits else 0.0)
                    gn_eff = float(np.linalg.norm(g_eff))
                    mu_g_eff = (g_eff / gn_eff) if gn_eff > 1e-8 else np.zeros_like(g_sum)
                    v_eff = v_sum - (np.sum(Z_tr[v_hits].astype(np.float64), axis=0) if v_hits else 0.0)
                    comb_eff = v_eff + self.venue_shrink * mu_g_eff
                    ce_norm = float(np.linalg.norm(comb_eff))
                    out[i] = float(np.dot(Z_q[i], (comb_eff / ce_norm).astype(np.float32))) if ce_norm > 1e-8 else 0.0
        return out

    @staticmethod
    def _topk_mean(sim_sub: np.ndarray, k: int) -> np.ndarray:
        n_q, n_c = sim_sub.shape
        if n_c == 0:
            return np.zeros(n_q, dtype=np.float32)
        k_eff = min(k, n_c)
        if k_eff == n_c:
            vals = np.sort(sim_sub, axis=1)[:, -k_eff:]
        else:
            vals = np.partition(sim_sub, n_c - k_eff, axis=1)[:, -k_eff:]
        # Exclude masked -1e8 entries cleanly
        valid = vals > -1e4
        sums = np.sum(np.where(valid, vals, 0.0), axis=1)
        cnts = np.maximum(1.0, np.sum(valid, axis=1).astype(np.float32))
        return (sums / cnts).astype(np.float32)

    def _compute_knn_block(
        self,
        sim_mat: np.ndarray,
        k_list: Sequence[int],
        non_fm_idx: np.ndarray,
    ) -> np.ndarray:
        """Computes density, pos_density, kernel grade, pos_prob, elite_prob, grade_std per K."""
        n_q = sim_mat.shape[0]
        if len(non_fm_idx) == 0:
            return np.zeros((n_q, 6 * len(k_list)), dtype=np.float32)

        sub = sim_mat[:, non_fm_idx]
        y_sub = self.train_labels[non_fm_idx]
        g_sub = self.train_grades[non_fm_idx]
        pos_sub = (y_sub >= 2.0).astype(np.float32)
        elite_sub = (y_sub >= 4.0).astype(np.float32)
        pos_cols = np.where(y_sub >= 2.0)[0]

        n_c = sub.shape[1]
        k_max = min(max(k_list), n_c)
        if k_max == n_c:
            top_idx = np.argsort(-sub, axis=1)[:, :k_max]
        else:
            part = np.argpartition(-sub, k_max - 1, axis=1)[:, :k_max]
            r_idx = np.arange(n_q)[:, None]
            order = np.argsort(-sub[r_idx, part], axis=1)
            top_idx = part[r_idx, order]

        r_idx = np.arange(n_q)[:, None]
        top_sims = sub[r_idx, top_idx]
        top_g = g_sub[top_idx]
        top_p = pos_sub[top_idx]
        top_e = elite_sub[top_idx]

        # Positive-only top similarities
        if len(pos_cols) > 0:
            sub_pos = sub[:, pos_cols]
            kp_max = min(max(k_list), len(pos_cols))
            top_pos_sims = -np.sort(-sub_pos, axis=1)[:, :kp_max]
        else:
            top_pos_sims = np.zeros((n_q, max(k_list)), dtype=np.float32)

        blocks: List[np.ndarray] = []
        for k in k_list:
            ke = min(k, k_max)
            s_k = top_sims[:, :ke]
            valid = s_k > -1e4
            s_safe = np.where(valid, s_k, -1e4)
            s_max = np.max(s_safe, axis=1, keepdims=True)
            w = np.where(valid, np.exp(np.clip((s_safe - s_max) / max(self.knn_tau, 1e-4), -30.0, 0.0)), 0.0)
            w_sum = np.sum(w, axis=1, keepdims=True) + 1e-12
            w_norm = w / w_sum

            density = np.sum(np.where(valid, s_k, 0.0), axis=1) / np.maximum(1.0, np.sum(valid, axis=1))
            kpe = min(k, top_pos_sims.shape[1])
            sp_k = top_pos_sims[:, :kpe]
            valid_p = sp_k > -1e4
            pos_density = np.sum(np.where(valid_p, sp_k, 0.0), axis=1) / np.maximum(1.0, np.sum(valid_p, axis=1))

            exp_g = np.sum(w_norm * top_g[:, :ke], axis=1)
            exp_p = np.sum(w_norm * top_p[:, :ke], axis=1)
            exp_e = np.sum(w_norm * top_e[:, :ke], axis=1)
            var_g = np.sum(w_norm * (top_g[:, :ke] - exp_g[:, None]) ** 2, axis=1)
            std_g = np.sqrt(np.maximum(0.0, var_g))
            blocks.append(np.column_stack([density, pos_density, exp_g, exp_p, exp_e, std_g]).astype(np.float32))

        return np.hstack(blocks)

    @staticmethod
    def _extract_domain_concepts(df: pd.DataFrame) -> np.ndarray:
        n = len(df)
        feats = np.zeros((n, len(_DOMAIN_CONCEPT_PATTERNS) + 1), dtype=np.float32)
        for i, (_, row) in enumerate(df.iterrows()):
            text = f"{safe_str(row.get('title', ''))} {safe_str(row.get('concepts', '')).replace('_', ' ')} {safe_str(row.get('abstract_or_tldr', ''))[:800]}"
            cnt = 0.0
            for j, (_, pat) in enumerate(_DOMAIN_CONCEPT_PATTERNS):
                if pat.search(text):
                    feats[i, j] = 1.0
                    cnt += 1.0
            feats[i, -1] = cnt
        return feats

    def transform_train_oof(self) -> np.ndarray:
        """Extracts strictly leak-free LOO/LGO + internal OOF features for `Train_Fold_k`."""
        if not self.is_fitted or self.train_df_ref is None:
            raise RuntimeError("PrototypeAndTextMiner must be fitted first.")
        return self._transform_impl(
            self.train_df_ref,
            self.train_embs,
            X_sp_query=None,
            tfidf_svd_query=self._train_tfidf_svd,
            is_train_ref=True,
        )

    def transform(
        self,
        query_df: pd.DataFrame,
        query_embeddings: Optional[Dict[str, np.ndarray]] = None,
    ) -> np.ndarray:
        """Extracts features for `Val_Fold_k` or `Test` (auto-LOO if IDs overlap train)."""
        if not self.is_fitted:
            raise RuntimeError("PrototypeAndTextMiner must be fitted first.")
        X_sp_q, svd_q = self._transform_tfidf(query_df)
        embs_q: Dict[str, np.ndarray] = {}
        if query_embeddings:
            for mk in self.model_keys:
                if mk in query_embeddings:
                    embs_q[mk] = l2_normalize(query_embeddings[mk])
                else:
                    embs_q[mk] = np.zeros((len(query_df), self.train_embs[mk].shape[1]), dtype=np.float32)
        else:
            embs_q["tfidf_svd"] = l2_normalize(svd_q)

        return self._transform_impl(
            query_df,
            embs_q,
            X_sp_query=X_sp_q,
            tfidf_svd_query=svd_q,
            is_train_ref=False,
        )

    def _transform_impl(
        self,
        df: pd.DataFrame,
        embs_q: Dict[str, np.ndarray],
        X_sp_query: Optional[sparse.csr_matrix],
        tfidf_svd_query: np.ndarray,
        is_train_ref: bool,
    ) -> np.ndarray:
        n_q = len(df)
        fnames, _ = self.feature_names_and_groups()
        if n_q == 0:
            return np.zeros((0, len(fnames)), dtype=np.float32)

        q_ids = pd.to_numeric(df["id"], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)
        q_venues = df["venue"].astype(str).str.lower().to_numpy()
        non_fm = ~self.train_fm_mask
        non_fm_idx = np.where(non_fm)[0]
        pos_idx = np.where((self.train_labels >= 2.0) & non_fm)[0]
        elite_idx = np.where((self.train_labels >= 4.0) & non_fm)[0]
        neg_idx = np.where((self.train_labels == 1.0) & non_fm)[0]

        # Build LOO exclusion map if querying any training IDs
        query_train_rows: Optional[List[List[int]]] = None
        if is_train_ref or any(int(pid) in self.train_pid_to_row for pid in q_ids):
            query_train_rows = []
            for i, pid in enumerate(q_ids):
                r_idx = i if is_train_ref else self.train_pid_to_row.get(int(pid), -1)
                if r_idx >= 0:
                    gid = int(self.train_group_ids[r_idx])
                    query_train_rows.append(self.group_to_rows.get(gid, [r_idx]))
                else:
                    query_train_rows.append([])

        rec_w = np.exp(-self.recency_decay * np.maximum(0, self.max_train_year - self.train_years)).astype(np.float64)

        # Build fused embedding
        fused_q, _ = compute_fused_embedding({mk: embs_q[mk] for mk in self.model_keys})

        def _eval_proto_for_bundle(
            q_fused: np.ndarray,
            q_embs: Dict[str, np.ndarray],
            venues_sub: np.ndarray,
            proto_sums: Dict[str, Dict[str, Tuple[np.ndarray, Set[int]]]],
            v_pos_sums: Dict[str, Dict[str, Tuple[np.ndarray, Set[int]]]],
            v_neg_sums: Dict[str, Dict[str, Tuple[np.ndarray, Set[int]]]],
        ) -> Tuple[np.ndarray, np.ndarray]:
            pf_s = proto_sums["__fused__"]
            f_gpos = self._compute_proto_sim_vectorized(q_fused, self.train_fused, *pf_s["global_pos"], None)
            f_tpos = self._compute_proto_sim_vectorized(q_fused, self.train_fused, *pf_s["target_pos"], None)
            f_hpos = self._compute_proto_sim_vectorized(q_fused, self.train_fused, *pf_s["hist_pos"], None)
            f_eli = self._compute_proto_sim_vectorized(q_fused, self.train_fused, *pf_s["elite"], None)
            f_sup = self._compute_proto_sim_vectorized(q_fused, self.train_fused, *pf_s["super_elite"], None)
            f_neg = self._compute_proto_sim_vectorized(q_fused, self.train_fused, *pf_s["hard_neg"], None)
            f_vpos = self._compute_shrunk_venue_proto_sim(
                q_fused, self.train_fused, venues_sub, v_pos_sums["__fused__"], pf_s["global_pos"], None
            )
            f_vneg = self._compute_shrunk_venue_proto_sim(
                q_fused, self.train_fused, venues_sub, v_neg_sums["__fused__"], pf_s["hard_neg"], None
            )
            f_rpos = self._compute_proto_sim_vectorized(q_fused, self.train_fused, *pf_s["recency_pos"], None, rec_w)
            f_reli = self._compute_proto_sim_vectorized(q_fused, self.train_fused, *pf_s["recency_elite"], None, rec_w)
            pf_blk = np.column_stack([
                f_gpos, f_tpos, f_hpos, f_eli, f_sup, f_neg, f_vpos, f_vneg, f_rpos, f_reli,
                f_gpos - f_neg, f_tpos - f_neg, f_tpos - f_hpos,
                f_eli - f_neg, f_sup - f_neg, f_vpos - f_vneg, f_rpos - f_neg,
            ]).astype(np.float32)

            pm_cols: List[np.ndarray] = []
            for mk in self.model_keys:
                pm = proto_sums[mk]
                Zm_tr = self.train_embs[mk]
                Zm_q = q_embs[mk]
                mp = self._compute_proto_sim_vectorized(Zm_q, Zm_tr, *pm["global_pos"], None)
                me = self._compute_proto_sim_vectorized(Zm_q, Zm_tr, *pm["elite"], None)
                mn = self._compute_proto_sim_vectorized(Zm_q, Zm_tr, *pm["hard_neg"], None)
                mvp = self._compute_shrunk_venue_proto_sim(
                    Zm_q, Zm_tr, venues_sub, v_pos_sums[mk], pm["global_pos"], None
                )
                pm_cols.extend([mp, me, mn, mvp, mp - mn, me - mn])
            pm_blk = np.column_stack(pm_cols).astype(np.float32)
            return pf_blk, pm_blk

        # 1. Prototypes (Nested 5-fold internal OOF for Train_Fold_k; bagged over inner folds for Val/Test)
        use_inner = len(self._inner_proto_folds) >= 2 and (is_train_ref or not any(int(pid) in self.train_pid_to_row for pid in q_ids))
        if use_inner and is_train_ref:
            proto_fused_block = np.zeros((n_q, 17), dtype=np.float32)
            proto_model_block = np.zeros((n_q, 6 * len(self.model_keys)), dtype=np.float32)
            for (_, in_va), bundle in zip(self._inner_folds, self._inner_proto_folds):
                pf_sub, pm_sub = _eval_proto_for_bundle(
                    fused_q[in_va],
                    {mk: embs_q[mk][in_va] for mk in self.model_keys},
                    q_venues[in_va],
                    bundle["proto_sums"],
                    bundle["venue_pos_sums"],
                    bundle["venue_neg_sums"],
                )
                proto_fused_block[in_va] = pf_sub
                proto_model_block[in_va] = pm_sub
        elif use_inner:
            pf_acc = np.zeros((n_q, 17), dtype=np.float64)
            pm_acc = np.zeros((n_q, 6 * len(self.model_keys)), dtype=np.float64)
            for bundle in self._inner_proto_folds:
                pf_sub, pm_sub = _eval_proto_for_bundle(
                    fused_q,
                    embs_q,
                    q_venues,
                    bundle["proto_sums"],
                    bundle["venue_pos_sums"],
                    bundle["venue_neg_sums"],
                )
                pf_acc += pf_sub
                pm_acc += pm_sub
            inv_k = 1.0 / float(len(self._inner_proto_folds))
            proto_fused_block = (pf_acc * inv_k).astype(np.float32)
            proto_model_block = (pm_acc * inv_k).astype(np.float32)
        else:
            pf_s = self._proto_sums["__fused__"]
            f_gpos = self._compute_proto_sim_vectorized(fused_q, self.train_fused, *pf_s["global_pos"], query_train_rows)
            f_tpos = self._compute_proto_sim_vectorized(fused_q, self.train_fused, *pf_s["target_pos"], query_train_rows)
            f_hpos = self._compute_proto_sim_vectorized(fused_q, self.train_fused, *pf_s["hist_pos"], query_train_rows)
            f_eli = self._compute_proto_sim_vectorized(fused_q, self.train_fused, *pf_s["elite"], query_train_rows)
            f_sup = self._compute_proto_sim_vectorized(fused_q, self.train_fused, *pf_s["super_elite"], query_train_rows)
            f_neg = self._compute_proto_sim_vectorized(fused_q, self.train_fused, *pf_s["hard_neg"], query_train_rows)
            f_vpos = self._compute_shrunk_venue_proto_sim(
                fused_q, self.train_fused, q_venues, self._venue_pos_sums["__fused__"], pf_s["global_pos"], query_train_rows
            )
            f_vneg = self._compute_shrunk_venue_proto_sim(
                fused_q, self.train_fused, q_venues, self._venue_neg_sums["__fused__"], pf_s["hard_neg"], query_train_rows
            )
            f_rpos = self._compute_proto_sim_vectorized(fused_q, self.train_fused, *pf_s["recency_pos"], query_train_rows, rec_w)
            f_reli = self._compute_proto_sim_vectorized(fused_q, self.train_fused, *pf_s["recency_elite"], query_train_rows, rec_w)
            proto_fused_block = np.column_stack([
                f_gpos, f_tpos, f_hpos, f_eli, f_sup, f_neg, f_vpos, f_vneg, f_rpos, f_reli,
                f_gpos - f_neg, f_tpos - f_neg, f_tpos - f_hpos,
                f_eli - f_neg, f_sup - f_neg, f_vpos - f_vneg, f_rpos - f_neg,
            ]).astype(np.float32)
            pm_cols = []
            for mk in self.model_keys:
                pm = self._proto_sums[mk]
                Zm_tr = self.train_embs[mk]
                Zm_q = embs_q[mk]
                mp = self._compute_proto_sim_vectorized(Zm_q, Zm_tr, *pm["global_pos"], query_train_rows)
                me = self._compute_proto_sim_vectorized(Zm_q, Zm_tr, *pm["elite"], query_train_rows)
                mn = self._compute_proto_sim_vectorized(Zm_q, Zm_tr, *pm["hard_neg"], query_train_rows)
                mvp = self._compute_shrunk_venue_proto_sim(
                    Zm_q, Zm_tr, q_venues, self._venue_pos_sums[mk], pm["global_pos"], query_train_rows
                )
                pm_cols.extend([mp, me, mn, mvp, mp - mn, me - mn])
            proto_model_block = np.column_stack(pm_cols).astype(np.float32)

        # 2. Top-K MaxSim & 3. k-NN on fused & per-model (Nested 5-fold internal OOF on Train_Fold_k)
        sim_fused = (fused_q @ self.train_fused.T).astype(np.float32)
        sim_models = {mk: (embs_q[mk] @ self.train_embs[mk].T).astype(np.float32) for mk in self.model_keys}
        if not use_inner and query_train_rows is not None:
            for i, excl in enumerate(query_train_rows):
                if excl:
                    sim_fused[i, excl] = -1e9
                    for mk in self.model_keys:
                        sim_models[mk][i, excl] = -1e9

        def _eval_knn_topk(
            sf_sub: np.ndarray,
            sm_map_sub: Dict[str, np.ndarray],
            venues_sub: np.ndarray,
            nfm_c: np.ndarray,
            p_c: np.ndarray,
            e_c: np.ndarray,
            n_c: np.ndarray,
            v_nfm_map: Optional[Dict[str, np.ndarray]],
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            n_sub = sf_sub.shape[0]
            tk_f_cols: List[np.ndarray] = []
            for k_top in (1, 3, 5, 10):
                tp = self._topk_mean(sf_sub[:, p_c], k_top)
                te = self._topk_mean(sf_sub[:, e_c], k_top)
                tn = self._topk_mean(sf_sub[:, n_c], k_top)
                tk_f_cols.extend([tp, te, tn, tp - tn, te - tn])
            tk_f_blk = np.column_stack(tk_f_cols).astype(np.float32)
            knn_f_blk = self._compute_knn_block(sf_sub, (5, 15, 30), nfm_c)

            sv_blk = np.zeros((n_sub, 2), dtype=np.float32)
            for v in np.unique(venues_sub):
                v_str = str(v)
                qm = venues_sub == v
                if v_nfm_map is not None:
                    v_nfm = v_nfm_map.get(v_str, np.zeros(0, dtype=np.int64))
                else:
                    v_nfm = np.where(non_fm & (self.train_venues == v))[0]
                if len(v_nfm) > 0:
                    res_v = self._compute_knn_block(sf_sub[qm], (15,), v_nfm)
                    sv_blk[qm, 0] = res_v[:, 2]
                    sv_blk[qm, 1] = res_v[:, 3]
                else:
                    sv_blk[qm, 0] = knn_f_blk[qm, 6 + 2]
                    sv_blk[qm, 1] = knn_f_blk[qm, 6 + 3]

            tk_m_cols: List[np.ndarray] = []
            kn_m_cols: List[np.ndarray] = []
            for mk in self.model_keys:
                sm_s = sm_map_sub[mk]
                t1p = self._topk_mean(sm_s[:, p_c], 1)
                t1n = self._topk_mean(sm_s[:, n_c], 1)
                t5p = self._topk_mean(sm_s[:, p_c], 5)
                t5n = self._topk_mean(sm_s[:, n_c], 5)
                tk_m_cols.extend([t1p, t1n, t1p - t1n, t5p, t5n, t5p - t5n])
                km_res = self._compute_knn_block(sm_s, (15,), nfm_c)
                kn_m_cols.extend([km_res[:, 2], km_res[:, 3]])
            return (
                tk_f_blk,
                np.column_stack(tk_m_cols).astype(np.float32),
                knn_f_blk,
                sv_blk,
                np.column_stack(kn_m_cols).astype(np.float32),
            )

        if use_inner and is_train_ref:
            topk_fused_block = np.zeros((n_q, 20), dtype=np.float32)
            topk_model_block = np.zeros((n_q, 6 * len(self.model_keys)), dtype=np.float32)
            knn_fused_block = np.zeros((n_q, 18), dtype=np.float32)
            sv_knn = np.zeros((n_q, 2), dtype=np.float32)
            knn_model_block = np.zeros((n_q, 2 * len(self.model_keys)), dtype=np.float32)
            for (_, in_va), pool_m in zip(self._inner_folds, self._inner_pool_idx):
                tk_f, tk_m, kn_f, sv_b, kn_m = _eval_knn_topk(
                    sim_fused[in_va],
                    {mk: sim_models[mk][in_va] for mk in self.model_keys},
                    q_venues[in_va],
                    pool_m["non_fm"],
                    pool_m["pos"],
                    pool_m["elite"],
                    pool_m["neg"],
                    pool_m["venue_non_fm"],
                )
                topk_fused_block[in_va] = tk_f
                topk_model_block[in_va] = tk_m
                knn_fused_block[in_va] = kn_f
                sv_knn[in_va] = sv_b
                knn_model_block[in_va] = kn_m
        elif use_inner:
            tf_acc = np.zeros((n_q, 20), dtype=np.float64)
            tm_acc = np.zeros((n_q, 6 * len(self.model_keys)), dtype=np.float64)
            kf_acc = np.zeros((n_q, 18), dtype=np.float64)
            sv_acc = np.zeros((n_q, 2), dtype=np.float64)
            km_acc = np.zeros((n_q, 2 * len(self.model_keys)), dtype=np.float64)
            for pool_m in self._inner_pool_idx:
                tk_f, tk_m, kn_f, sv_b, kn_m = _eval_knn_topk(
                    sim_fused,
                    sim_models,
                    q_venues,
                    pool_m["non_fm"],
                    pool_m["pos"],
                    pool_m["elite"],
                    pool_m["neg"],
                    pool_m["venue_non_fm"],
                )
                tf_acc += tk_f
                tm_acc += tk_m
                kf_acc += kn_f
                sv_acc += sv_b
                km_acc += kn_m
            inv_k = 1.0 / float(len(self._inner_pool_idx))
            topk_fused_block = (tf_acc * inv_k).astype(np.float32)
            topk_model_block = (tm_acc * inv_k).astype(np.float32)
            knn_fused_block = (kf_acc * inv_k).astype(np.float32)
            sv_knn = (sv_acc * inv_k).astype(np.float32)
            knn_model_block = (km_acc * inv_k).astype(np.float32)
        else:
            topk_fused_block, topk_model_block, knn_fused_block, sv_knn, knn_model_block = _eval_knn_topk(
                sim_fused, sim_models, q_venues, non_fm_idx, pos_idx, elite_idx, neg_idx, None
            )

        # 4. Embedding, TF-IDF & Joint Multi-Modal OOF Probes
        if is_train_ref:
            emb_probe_block = self._emb_probe_train_oof
            tfidf_probe_block = self._tfidf_probe_train_oof
            joint_probe_block = self._joint_probe_train_oof
        else:
            X_joint_q = np.hstack([embs_q[mk] for mk in self.model_keys]).astype(np.float32)
            n_emb_cols = len(self.model_keys) * 3 + 7
            emb_acc = np.zeros((n_q, n_emb_cols), dtype=np.float32)
            for fm in self._emb_probe_models:
                col_ptr = 0
                for mk in self.model_keys:
                    r_m, c2_m, c4_m = fm[mk]
                    emb_acc[:, col_ptr] += np.clip(r_m.predict(embs_q[mk]), 0.0, 1.0)
                    emb_acc[:, col_ptr + 1] += c2_m.predict_proba_pos(embs_q[mk])
                    emb_acc[:, col_ptr + 2] += c4_m.predict_proba_pos(embs_q[mk])
                    col_ptr += 3
                jr10, jr50, jc2, jc3, jc4, jc5 = fm["__joint__"]
                p2 = jc2.predict_proba_pos(X_joint_q)
                p3 = jc3.predict_proba_pos(X_joint_q)
                p4 = jc4.predict_proba_pos(X_joint_q)
                p5 = jc5.predict_proba_pos(X_joint_q)
                emb_acc[:, col_ptr + 0] += np.clip(jr10.predict(X_joint_q), 0.0, 1.0)
                emb_acc[:, col_ptr + 1] += np.clip(jr50.predict(X_joint_q), 0.0, 1.0)
                emb_acc[:, col_ptr + 2] += p2
                emb_acc[:, col_ptr + 3] += p3
                emb_acc[:, col_ptr + 4] += p4
                emb_acc[:, col_ptr + 5] += p5
                emb_acc[:, col_ptr + 6] += 0.25 * (p2 + p3 + p4 + p5)
            emb_probe_block = emb_acc / max(1.0, float(len(self._emb_probe_models)))

            assert X_sp_query is not None
            tf_acc = np.zeros((n_q, 6), dtype=np.float32)
            for tm in self._tfidf_probe_models:
                tf_acc[:, 0] += np.clip(tm["r3"].predict(X_sp_query), 0.0, 1.0)
                tf_acc[:, 1] += np.clip(tm["r15"].predict(X_sp_query), 0.0, 1.0)
                tf_acc[:, 2] += tm["c2a"].predict_proba_pos(X_sp_query)
                tf_acc[:, 3] += tm["c2b"].predict_proba_pos(X_sp_query)
                tf_acc[:, 4] += tm["c4a"].predict_proba_pos(X_sp_query)
                tf_acc[:, 5] += tm["c4b"].predict_proba_pos(X_sp_query)
            tfidf_probe_block = tf_acc / max(1.0, float(len(self._tfidf_probe_models)))

            X_joint_all_q = sparse.hstack([sparse.csr_matrix(X_joint_q), X_sp_query * 1.5], format="csr")
            X_interact_q = self._build_venue_interact_matrix(fused_q, q_venues)
            jp_acc = np.zeros((n_q, 10), dtype=np.float32)
            for jm in self._joint_probe_models:
                p_r20 = np.clip(jm["r20"].predict(X_joint_all_q), 0.0, 1.0)
                p_c2a = jm["c2a"].predict_proba_pos(X_joint_all_q)
                p_c2b = jm["c2b"].predict_proba_pos(X_joint_all_q)
                p_c4 = jm["c4"].predict_proba_pos(X_joint_all_q)
                p_rtgt = np.clip(jm["rtgt"].predict(X_joint_all_q), 0.0, 1.0)
                p_ctgt = jm["ctgt"].predict_proba_pos(X_joint_all_q)
                v_model = jm.get("v_c1", jm.get("v_logit"))
                r_model = jm.get("v_r25", jm.get("v_ridge"))
                p_v_pos = v_model.predict_proba_pos(X_interact_q)
                p_v_grade = np.clip(r_model.predict(X_interact_q), 0.0, 1.0)

                jp_acc[:, 0] += p_r20
                jp_acc[:, 1] += p_c2a
                jp_acc[:, 2] += p_c2b
                jp_acc[:, 3] += p_c4
                jp_acc[:, 4] += p_rtgt
                jp_acc[:, 5] += p_ctgt
                # Canonical M4 Contract Probes (PROJECT.md lines 80-87)
                jp_acc[:, 6] += p_ctgt     # probe_joint_target_w_pos
                jp_acc[:, 7] += p_rtgt     # probe_joint_target_w_grade
                jp_acc[:, 8] += p_v_pos    # probe_venue_interact_pos
                jp_acc[:, 9] += p_v_grade  # probe_venue_interact_grade
            joint_probe_block = jp_acc / max(1.0, float(len(self._joint_probe_models)))

        # 6. Domain Concepts
        concepts_block = self._extract_domain_concepts(df)

        mat = np.hstack([
            proto_fused_block,
            proto_model_block,
            topk_fused_block,
            topk_model_block,
            knn_fused_block,
            sv_knn,
            knn_model_block,
            emb_probe_block,
            tfidf_probe_block,
            joint_probe_block,
            tfidf_svd_query,
            concepts_block,
        ]).astype(np.float32)
        return sanitize_matrix(mat)
