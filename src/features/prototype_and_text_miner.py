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

        # Stored normalized train embeddings
        self.train_embs: Dict[str, np.ndarray] = {}
        self.train_fused: np.ndarray = np.zeros((0, 0), dtype=np.float32)

        # Prototype raw unnormalized sums per space -> {proto_name: (sum_vec, member_set)}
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
        self._emb_probe_models: List[Dict[str, Any]] = []
        self._tfidf_probe_models: List[Dict[str, Any]] = []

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
        for d in range(self.svd_dim):
            add("tfidf_svd", f"tfidf_svd_{d}")

        # 6. General domain-concept indicators
        for cname, _ in _DOMAIN_CONCEPT_PATTERNS:
            add("domain_concepts", f"concept_{cname}")
        add("domain_concepts", "concept_count_total")

        return names, dict(groups)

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
    ) -> None:
        non_fm = ~self.train_fm_mask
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

        self._proto_sums[space_key] = {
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
        self._venue_pos_sums[space_key] = v_pos
        self._venue_neg_sums[space_key] = v_neg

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

        # 3. Internal 5-fold OOF linear probes strictly inside Train_Fold_k
        y_ge2 = (self.train_labels >= 2.0).astype(int)
        y_ge3 = (self.train_labels >= 3.0).astype(int)
        y_ge4 = (self.train_labels >= 4.0).astype(int)
        y_eq5 = (self.train_labels >= 5.0).astype(int)
        inner_folds = make_internal_folds(y_ge2, self.train_group_ids, n_splits=5, seed=self.seed)

        n_emb_cols = len(self.model_keys) * 3 + 7
        self._emb_probe_train_oof = np.zeros((n, n_emb_cols), dtype=np.float32)
        self._tfidf_probe_train_oof = np.zeros((n, 6), dtype=np.float32)
        self._emb_probe_models.clear()
        self._tfidf_probe_models.clear()

        # Precompute joint normalized concatenation for joint embedding probes
        X_joint_emb = np.hstack([self.train_embs[mk] for mk in self.model_keys]).astype(np.float32)
        w_arr = np.asarray(sample_weights, dtype=np.float32) if sample_weights is not None else np.ones(n, dtype=np.float32)
        # Exclude frontmatter from linear probe loss or downweight cleanly
        w_clean = np.where(self.train_fm_mask, 0.25 * w_arr, w_arr)

        for in_tr, in_va in inner_folds:
            sw_tr = w_clean[in_tr]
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

        # 1. Prototypes on Fused
        pf_sums = self._proto_sums["__fused__"]
        f_gpos = self._compute_proto_sim_vectorized(fused_q, self.train_fused, *pf_sums["global_pos"], query_train_rows)
        f_tpos = self._compute_proto_sim_vectorized(fused_q, self.train_fused, *pf_sums["target_pos"], query_train_rows)
        f_hpos = self._compute_proto_sim_vectorized(fused_q, self.train_fused, *pf_sums["hist_pos"], query_train_rows)
        f_eli = self._compute_proto_sim_vectorized(fused_q, self.train_fused, *pf_sums["elite"], query_train_rows)
        f_sup = self._compute_proto_sim_vectorized(fused_q, self.train_fused, *pf_sums["super_elite"], query_train_rows)
        f_neg = self._compute_proto_sim_vectorized(fused_q, self.train_fused, *pf_sums["hard_neg"], query_train_rows)
        f_vpos = self._compute_shrunk_venue_proto_sim(
            fused_q, self.train_fused, q_venues, self._venue_pos_sums["__fused__"], pf_sums["global_pos"], query_train_rows
        )
        f_vneg = self._compute_shrunk_venue_proto_sim(
            fused_q, self.train_fused, q_venues, self._venue_neg_sums["__fused__"], pf_sums["hard_neg"], query_train_rows
        )
        f_rpos = self._compute_proto_sim_vectorized(fused_q, self.train_fused, *pf_sums["recency_pos"], query_train_rows, rec_w)
        f_reli = self._compute_proto_sim_vectorized(fused_q, self.train_fused, *pf_sums["recency_elite"], query_train_rows, rec_w)

        proto_fused_block = np.column_stack([
            f_gpos, f_tpos, f_hpos, f_eli, f_sup, f_neg, f_vpos, f_vneg, f_rpos, f_reli,
            f_gpos - f_neg, f_tpos - f_neg, f_tpos - f_hpos,
            f_eli - f_neg, f_sup - f_neg, f_vpos - f_vneg, f_rpos - f_neg,
        ]).astype(np.float32)

        # Per-model prototypes
        proto_model_cols: List[np.ndarray] = []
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
            proto_model_cols.extend([mp, me, mn, mvp, mp - mn, me - mn])
        proto_model_block = np.column_stack(proto_model_cols).astype(np.float32)

        # 2. Top-K MaxSim & 3. k-NN on fused
        sim_fused = (fused_q @ self.train_fused.T).astype(np.float32)
        if query_train_rows is not None:
            for i, excl in enumerate(query_train_rows):
                if excl:
                    sim_fused[i, excl] = -1e9

        topk_fused_cols: List[np.ndarray] = []
        for k_top in (1, 3, 5, 10):
            tp = self._topk_mean(sim_fused[:, pos_idx], k_top)
            te = self._topk_mean(sim_fused[:, elite_idx], k_top)
            tn = self._topk_mean(sim_fused[:, neg_idx], k_top)
            topk_fused_cols.extend([tp, te, tn, tp - tn, te - tn])
        topk_fused_block = np.column_stack(topk_fused_cols).astype(np.float32)

        knn_fused_block = self._compute_knn_block(sim_fused, (5, 15, 30), non_fm_idx)

        # Same-venue K=15 kernel grade & pos
        sv_knn = np.zeros((n_q, 2), dtype=np.float32)
        for v in np.unique(q_venues):
            qm = q_venues == v
            v_non_fm = np.where(non_fm & (self.train_venues == v))[0]
            if len(v_non_fm) > 0:
                res_v = self._compute_knn_block(sim_fused[qm], (15,), v_non_fm)
                sv_knn[qm, 0] = res_v[:, 2]
                sv_knn[qm, 1] = res_v[:, 3]
            else:
                sv_knn[qm, 0] = knn_fused_block[qm, 6 + 2]
                sv_knn[qm, 1] = knn_fused_block[qm, 6 + 3]

        # Per-model Top-1/Top-5 & kNN-15
        topk_model_cols: List[np.ndarray] = []
        knn_model_cols: List[np.ndarray] = []
        for mk in self.model_keys:
            sm = (embs_q[mk] @ self.train_embs[mk].T).astype(np.float32)
            if query_train_rows is not None:
                for i, excl in enumerate(query_train_rows):
                    if excl:
                        sm[i, excl] = -1e9
            t1p = self._topk_mean(sm[:, pos_idx], 1)
            t1n = self._topk_mean(sm[:, neg_idx], 1)
            t5p = self._topk_mean(sm[:, pos_idx], 5)
            t5n = self._topk_mean(sm[:, neg_idx], 5)
            topk_model_cols.extend([t1p, t1n, t1p - t1n, t5p, t5n, t5p - t5n])

            km_res = self._compute_knn_block(sm, (15,), non_fm_idx)
            knn_model_cols.extend([km_res[:, 2], km_res[:, 3]])

        topk_model_block = np.column_stack(topk_model_cols).astype(np.float32)
        knn_model_block = np.column_stack(knn_model_cols).astype(np.float32)

        # 4. Embedding & 5. TF-IDF OOF Probes
        if is_train_ref:
            emb_probe_block = self._emb_probe_train_oof
            tfidf_probe_block = self._tfidf_probe_train_oof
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
            tfidf_svd_query,
            concepts_block,
        ]).astype(np.float32)
        return sanitize_matrix(mat)
