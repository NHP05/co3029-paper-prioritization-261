"""Sparse TF-IDF n-gram extractor with venue-word interactions, subvenue tokens, author normalization, and exact sparse k-NN / Polarity features."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import normalize

from src.utils.system_env import load_all_configs


def _expand_author_tokens(alist: list[str] | Any) -> list[str]:
    """Generate full name, first-initial + last-name, and last-name tokens for robust author matching."""
    if not isinstance(alist, list) or not alist:
        return []
    tokens: list[str] = []
    for idx, a in enumerate(alist):
        tokens.append(f"auth_{a}")
        parts = a.split()
        if len(parts) >= 2:
            init_last = f"{parts[0][0]}_{parts[-1]}"
            tokens.append(f"initlast_{init_last}")
            tokens.append(f"last_{parts[-1]}")
            if idx == 0:
                tokens.append(f"firstauth_{init_last}")
            if idx == len(alist) - 1:
                tokens.append(f"lastauth_{init_last}")
    return tokens


class SparseTfidfExtractor:
    """Extracts word/char title TF-IDF, venue-word interactions, author TF-IDF, compact SVD, and OOF linear/k-NN stackers."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or load_all_configs()
        tfidf_cfg = self.config.get("sparse_tfidf", {})
        extra_stops = set(tfidf_cfg.get("scientific_stopwords", []))
        self.stop_words = sorted(
            list((set(ENGLISH_STOP_WORDS) | extra_stops) - {"system", "systems", "via", "without"})
        )

        word_ngram = tuple(tfidf_cfg.get("word_ngram_range", [1, 3]))
        char_ngram = tuple(tfidf_cfg.get("char_ngram_range", [3, 5]))
        self.svd_components: int = int(tfidf_cfg.get("svd_components", 24))
        self.seed: int = int(self.config.get("project", {}).get("seed", 42))

        self.word_vectorizer = TfidfVectorizer(
            ngram_range=word_ngram,
            max_features=int(tfidf_cfg.get("word_max_features", 18000)),
            min_df=int(tfidf_cfg.get("word_min_df", 2)),
            max_df=float(tfidf_cfg.get("word_max_df", 0.95)),
            sublinear_tf=bool(tfidf_cfg.get("word_sublinear_tf", True)),
            stop_words=self.stop_words,
            strip_accents="unicode",
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9_\-]+\b",
        )
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=char_ngram,
            max_features=int(tfidf_cfg.get("char_max_features", 14000)),
            min_df=int(tfidf_cfg.get("char_min_df", 3)),
            sublinear_tf=True,
            strip_accents="unicode",
        )
        self.author_vectorizer = TfidfVectorizer(
            analyzer=_expand_author_tokens,
            min_df=1,
            sublinear_tf=True,
        )
        self.svd = TruncatedSVD(
            n_components=self.svd_components, random_state=self.seed
        )
        self.is_fitted: bool = False

    @staticmethod
    def _compose_rich_text(df: pd.DataFrame) -> list[str]:
        titles = df["title_clean"].fillna("").astype(str).tolist()
        venues = df["venue"].fillna("").astype(str).tolist()
        years = df["year"].fillna(2025).astype(str).tolist()
        doi_prefs = (
            df["doi_prefix"].fillna("").astype(str).tolist()
            if "doi_prefix" in df.columns
            else [""] * len(df)
        )
        subvenues = (
            df["subvenue_type"].fillna("main").astype(str).tolist()
            if "subvenue_type" in df.columns
            else ["main"] * len(df)
        )
        stems = (
            df["doi_volume_stem"].fillna("").astype(str).tolist()
            if "doi_volume_stem" in df.columns
            else [""] * len(df)
        )
        rich_list: list[str] = []
        for t, v, y, dp, sv, st in zip(titles, venues, years, doi_prefs, subvenues, stems):
            words = re.findall(r"[a-zA-Z]{3,}", t.lower())
            vw = " ".join([f"{v}_{w}" for w in words[:20]])
            rich_list.append(
                f"{t} {vw} venue_{v} vy_{v}_{y} track_{sv} doipref_{dp} stem_{st}"
            )
        return rich_list

    def fit(self, train_df: pd.DataFrame, extra_df: pd.DataFrame | None = None) -> "SparseTfidfExtractor":
        """Fit TF-IDF vectorizers and compact TruncatedSVD on title and author corpora."""
        if extra_df is not None:
            combined_df = pd.concat([train_df, extra_df], ignore_index=True)
        else:
            combined_df = train_df

        rich_texts = self._compose_rich_text(combined_df)
        titles_only = combined_df["title_clean"].fillna("").astype(str).tolist()
        author_lists = combined_df["author_list"].tolist()

        X_word = self.word_vectorizer.fit_transform(rich_texts)
        X_char = self.char_vectorizer.fit_transform(titles_only)
        self.author_vectorizer.fit(author_lists)

        X_text = sparse.hstack([X_word, X_char], format="csr")
        n_comp = min(self.svd_components, X_text.shape[1] - 1, X_text.shape[0] - 1)
        if n_comp != self.svd.n_components:
            self.svd = TruncatedSVD(n_components=max(2, n_comp), random_state=self.seed)
        self.svd.fit(X_text)
        self.is_fitted = True
        return self

    def transform_sparse(self, df: pd.DataFrame) -> sparse.csr_matrix:
        """Transform DataFrame into combined sparse CSR matrix [word_tfidf, char_tfidf, author_tfidf]."""
        if not self.is_fitted:
            raise RuntimeError("SparseTfidfExtractor must be fitted before transform_sparse.")
        rich_texts = self._compose_rich_text(df)
        titles_only = df["title_clean"].fillna("").astype(str).tolist()
        author_lists = df["author_list"].tolist()

        X_word = self.word_vectorizer.transform(rich_texts)
        X_char = self.char_vectorizer.transform(titles_only)
        X_auth = self.author_vectorizer.transform(author_lists)
        return sparse.hstack([X_word * 1.20, X_char * 0.80, X_auth * 1.40], format="csr")

    def transform_svd_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return compact dense SVD semantic components and TF-IDF statistical summary features."""
        if not self.is_fitted:
            raise RuntimeError("SparseTfidfExtractor must be fitted before transform_svd_dataframe.")
        rich_texts = self._compose_rich_text(df)
        titles_only = df["title_clean"].fillna("").astype(str).tolist()

        X_word = self.word_vectorizer.transform(rich_texts)
        X_char = self.char_vectorizer.transform(titles_only)
        X_text = sparse.hstack([X_word, X_char], format="csr")

        svd_vecs = self.svd.transform(X_text).astype(np.float32)
        cols = {f"tfidf_svd_{i}": svd_vecs[:, i] for i in range(svd_vecs.shape[1])}

        cols["tfidf_word_l1_norm"] = np.asarray(X_word.sum(axis=1)).ravel().astype(np.float32)
        cols["tfidf_word_nnz"] = np.diff(X_word.indptr).astype(np.float32)
        cols["tfidf_word_max"] = X_word.max(axis=1).toarray().ravel().astype(np.float32)
        return pd.DataFrame(cols, index=df.index)

    @staticmethod
    def _compute_sparse_knn_features(
        X_query_norm: sparse.csr_matrix,
        X_ref_norm: sparse.csr_matrix,
        y_ref: np.ndarray,
    ) -> dict[str, np.ndarray]:
        sim_mat = (X_query_norm @ X_ref_norm.T).toarray().astype(np.float32)
        sim_mat = np.where(sim_mat > 0.9999, -1.0, sim_mat)

        core_mask = y_ref >= 4
        neg_mask = y_ref == 1

        sim_core = sim_mat[:, core_mask]
        sim_neg = sim_mat[:, neg_mask]

        top5_core = np.sort(sim_core, axis=1)[:, -5:].mean(axis=1)
        max_core = sim_core.max(axis=1)
        top5_neg = np.sort(sim_neg, axis=1)[:, -5:].mean(axis=1)
        max_neg = sim_neg.max(axis=1)

        k = min(15, sim_mat.shape[1])
        top_idx = np.argpartition(-sim_mat, kth=k - 1, axis=1)[:, :k]
        row_idx = np.arange(sim_mat.shape[0])[:, None]
        w = np.maximum(0.0, sim_mat[row_idx, top_idx]) ** 2 + 1e-5
        w_sum = w.sum(axis=1)

        knn_lbl = (w * y_ref[top_idx]).sum(axis=1) / w_sum
        knn_pos = (w * (y_ref[top_idx] >= 2).astype(np.float32)).sum(axis=1) / w_sum
        knn_core = (w * (y_ref[top_idx] >= 4).astype(np.float32)).sum(axis=1) / w_sum

        return {
            "sparse_knn_mean_label": knn_lbl.astype(np.float32),
            "sparse_knn_pos_rate": knn_pos.astype(np.float32),
            "sparse_knn_core_rate": knn_core.astype(np.float32),
            "sparse_max_sim_core": max_core.astype(np.float32),
            "sparse_max_sim_neg": max_neg.astype(np.float32),
            "sparse_polarity_delta": (top5_core - top5_neg).astype(np.float32),
        }

    @classmethod
    def compute_oof_and_test_linear_stack(
        cls,
        X_train_sparse: sparse.csr_matrix,
        y_train: np.ndarray,
        X_test_sparse: sparse.csr_matrix | None,
        folds: list[tuple[np.ndarray, np.ndarray]],
        seed: int = 42,
        domain_weights: np.ndarray | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        """
        Compute leak-free Out-of-Fold ordinal & exponentially-weighted linear stacking features
        and exact sparse cosine k-NN / polarity features.
        """
        n_train = X_train_sparse.shape[0]
        y_ge2 = (y_train >= 2).astype(int)
        y_ge3 = (y_train >= 3).astype(int)
        y_ge4 = (y_train >= 4).astype(int)
        y_eq5 = (y_train >= 5).astype(int)
        y_gain = (y_train.astype(np.float64) - 1.0) / 4.0
        w_dom = (
            np.ones(n_train, dtype=np.float64)
            if domain_weights is None
            else np.asarray(domain_weights, dtype=np.float64)
        )
        exp_weights = w_dom * np.power(2.0, y_train.astype(np.float64) - 1.0)

        X_tr_l2 = normalize(X_train_sparse, norm="l2", axis=1)
        X_te_l2 = (
            normalize(X_test_sparse, norm="l2", axis=1)
            if X_test_sparse is not None
            else None
        )

        oof_prob_read = np.zeros(n_train, dtype=np.float32)
        oof_prob_ge3 = np.zeros(n_train, dtype=np.float32)
        oof_prob_core = np.zeros(n_train, dtype=np.float32)
        oof_prob_eq5 = np.zeros(n_train, dtype=np.float32)
        oof_ridge_label = np.zeros(n_train, dtype=np.float32)
        oof_ridge_gain = np.zeros(n_train, dtype=np.float32)
        oof_exp_ridge = np.zeros(n_train, dtype=np.float32)

        knn_keys = [
            "sparse_knn_mean_label",
            "sparse_knn_pos_rate",
            "sparse_knn_core_rate",
            "sparse_max_sim_core",
            "sparse_max_sim_neg",
            "sparse_polarity_delta",
        ]
        oof_knn = {k: np.zeros(n_train, dtype=np.float32) for k in knn_keys}

        n_test = X_test_sparse.shape[0] if X_test_sparse is not None else 0
        test_prob_read = np.zeros(n_test, dtype=np.float32)
        test_prob_ge3 = np.zeros(n_test, dtype=np.float32)
        test_prob_core = np.zeros(n_test, dtype=np.float32)
        test_prob_eq5 = np.zeros(n_test, dtype=np.float32)
        test_ridge_label = np.zeros(n_test, dtype=np.float32)
        test_ridge_gain = np.zeros(n_test, dtype=np.float32)
        test_exp_ridge = np.zeros(n_test, dtype=np.float32)

        n_folds = len(folds)
        for tr_idx, val_idx in folds:
            X_tr, X_val = X_train_sparse[tr_idx], X_train_sparse[val_idx]
            w_tr = w_dom[tr_idx]

            clf_ge2 = LogisticRegression(C=1.2, max_iter=1000, random_state=seed)
            clf_ge2.fit(X_tr, y_ge2[tr_idx], sample_weight=w_tr)
            oof_prob_read[val_idx] = clf_ge2.predict_proba(X_val)[:, 1]

            clf_ge3 = LogisticRegression(C=1.1, max_iter=1000, random_state=seed)
            clf_ge3.fit(X_tr, y_ge3[tr_idx], sample_weight=w_tr)
            oof_prob_ge3[val_idx] = clf_ge3.predict_proba(X_val)[:, 1]

            clf_ge4 = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
            clf_ge4.fit(X_tr, y_ge4[tr_idx], sample_weight=w_tr)
            oof_prob_core[val_idx] = clf_ge4.predict_proba(X_val)[:, 1]

            clf_eq5 = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
            clf_eq5.fit(X_tr, y_eq5[tr_idx], sample_weight=w_tr)
            oof_prob_eq5[val_idx] = clf_eq5.predict_proba(X_val)[:, 1]

            reg_label = Ridge(alpha=2.8, random_state=seed)
            reg_label.fit(X_tr, y_train[tr_idx].astype(np.float64), sample_weight=w_tr)
            oof_ridge_label[val_idx] = np.clip(reg_label.predict(X_val), 1.0, 5.0)

            reg_gain = Ridge(alpha=2.2, random_state=seed)
            reg_gain.fit(X_tr, y_gain[tr_idx], sample_weight=w_tr)
            oof_ridge_gain[val_idx] = np.clip(reg_gain.predict(X_val), 0.0, 1.0)

            reg_exp = Ridge(alpha=4.5, random_state=seed)
            reg_exp.fit(X_tr, y_train[tr_idx].astype(np.float64), sample_weight=exp_weights[tr_idx])
            oof_exp_ridge[val_idx] = np.clip(reg_exp.predict(X_val), 1.0, 5.0)

            fold_knn = cls._compute_sparse_knn_features(
                X_tr_l2[val_idx], X_tr_l2[tr_idx], y_train[tr_idx].astype(np.float32)
            )
            for k in knn_keys:
                oof_knn[k][val_idx] = fold_knn[k]

            if X_test_sparse is not None:
                test_prob_read += clf_ge2.predict_proba(X_test_sparse)[:, 1] / n_folds
                test_prob_ge3 += clf_ge3.predict_proba(X_test_sparse)[:, 1] / n_folds
                test_prob_core += clf_ge4.predict_proba(X_test_sparse)[:, 1] / n_folds
                test_prob_eq5 += clf_eq5.predict_proba(X_test_sparse)[:, 1] / n_folds
                test_ridge_label += np.clip(reg_label.predict(X_test_sparse), 1.0, 5.0) / n_folds
                test_ridge_gain += np.clip(reg_gain.predict(X_test_sparse), 0.0, 1.0) / n_folds
                test_exp_ridge += np.clip(reg_exp.predict(X_test_sparse), 1.0, 5.0) / n_folds

        oof_ord_expectation = (
            1.0 + oof_prob_read + oof_prob_ge3 + oof_prob_core + oof_prob_eq5
        ).astype(np.float32)

        train_dict = {
            "sparse_oof_prob_read": oof_prob_read,
            "sparse_oof_prob_ge3": oof_prob_ge3,
            "sparse_oof_prob_core": oof_prob_core,
            "sparse_oof_prob_eq5": oof_prob_eq5,
            "sparse_oof_ordinal_expected_label": oof_ord_expectation,
            "sparse_oof_ridge_label": oof_ridge_label,
            "sparse_oof_ridge_gain": oof_ridge_gain,
            "sparse_oof_exp_weighted_ridge": oof_exp_ridge,
            **oof_knn,
        }
        train_meta = pd.DataFrame(train_dict)

        test_meta = None
        if X_test_sparse is not None and X_te_l2 is not None:
            test_ord_expectation = (
                1.0 + test_prob_read + test_prob_ge3 + test_prob_core + test_prob_eq5
            ).astype(np.float32)
            test_knn = cls._compute_sparse_knn_features(
                X_te_l2, X_tr_l2, y_train.astype(np.float32)
            )
            test_dict = {
                "sparse_oof_prob_read": test_prob_read,
                "sparse_oof_prob_ge3": test_prob_ge3,
                "sparse_oof_prob_core": test_prob_core,
                "sparse_oof_prob_eq5": test_prob_eq5,
                "sparse_oof_ordinal_expected_label": test_ord_expectation,
                "sparse_oof_ridge_label": test_ridge_label,
                "sparse_oof_ridge_gain": test_ridge_gain,
                "sparse_oof_exp_weighted_ridge": test_exp_ridge,
                **test_knn,
            }
            test_meta = pd.DataFrame(test_dict)
        return train_meta, test_meta
