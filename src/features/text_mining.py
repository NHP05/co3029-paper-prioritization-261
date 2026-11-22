"""Unsupervised transductive text mining features over train + test titles."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.cluster import KMeans
from sklearn.decomposition import LatentDirichletAllocation, NMF, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

if TYPE_CHECKING:
    from src.utils.config import ProjectConfig


_INTERACTION_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "into",
        "via",
        "using",
        "based",
        "toward",
        "towards",
        "over",
        "under",
        "between",
        "through",
        "about",
        "that",
        "this",
        "are",
        "was",
        "were",
        "can",
        "its",
        "their",
        "our",
        "non",
        "new",
        "one",
        "two",
    }
)

_ALL_CAPS_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,}\b")
_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")

_SHORT_PAPER_RE = re.compile(r"\bshort\s+paper\b", re.IGNORECASE)
_EXTENDED_ABSTRACT_RE = re.compile(r"\bextended\s+abstract\b", re.IGNORECASE)
_PRELIM_REPORT_RE = re.compile(
    r"\b(?:preliminary|project|work[\s-]+in[\s-]+progress|wip|position)\s+"
    r"(?:report|paper|study|evaluation|results?)\b|\bpreliminary\b",
    re.IGNORECASE,
)
_INVITED_TALK_RE = re.compile(
    r"\binvited\s+(?:talk|paper|lecture|speaker)\b|\bkeynote\b",
    re.IGNORECASE,
)
_TUTORIAL_RE = re.compile(r"\btutorial\b", re.IGNORECASE)
_BENCHMARK_RE = re.compile(r"\bbenchmark(?:s|ing)?\b", re.IGNORECASE)
_SURVEY_RE = re.compile(
    r"\b(?:survey|overview|state\s+of\s+the\s+art|review)\b",
    re.IGNORECASE,
)

# Quantitative persona lexicons derived from dataset reading-preference signal.
_PERSONA_POS_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"\bai\b",
        r"\bml\b",
        r"\bmachine\s+learning\b",
        r"\bneural\b",
        r"\bdnn\b",
        r"\bgnn\b",
        r"\bllms?\b",
        r"\blarge\s+language\s+models?\b",
        r"\bexplainab(?:le|ility)\b",
        r"\bxai\b",
        r"\bneurosymbolic\b",
        r"\basp\b",
        r"\banswer\s+set\b",
        r"\bprobabilistic\b",
        r"\bknowledge\s+graphs?\b",
        r"\bverif(?:ication|ying|ied)\b",
        r"\bsat\b",
        r"\bsmt\b",
        r"\bfairness\b",
        r"\bsafety\b",
        r"\bcausal(?:ity)?\b",
        r"\brobust(?:ness)?\b",
        r"\bgraphs?\b",
    )
)

_PERSONA_NEG_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"\bautomat(?:a|on)\b",
        r"\bparity\s+games?\b",
        r"\bbisimilar(?:ity)?\b",
        r"\bhomotop(?:y|ies)\b",
        r"\bcategor(?:y|ies|ical)\b",
        r"\bquantum\b",
        r"\bllvm\b",
        r"\bcompil(?:er|ers|ation)\b",
        r"\bconcurren(?:t|cy)\b",
        r"\bhardware\b",
        r"\bcircuits?\b",
        r"\bcryptograph(?:y|ic)?\b",
        r"\bciphers?\b",
        r"\bprocess\s+algebra\b",
        r"\bpetri\s+nets?\b",
        r"\bcoalgebra(?:s|ic)?\b",
        r"\bmonad(?:s|ic)?\b",
        r"\blambda\s+calculus\b",
    )
)


def _build_augmented_titles(titles: list[str], venues: list[str]) -> list[str]:
    """Build venue-augmented title strings containing VENUE_{v} and venue__token."""
    augmented: list[str] = []
    for title, venue in zip(titles, venues):
        t_low = title.lower()
        v_low = venue.strip().lower() or "unknown"
        tokens = [
            tok
            for tok in re.findall(r"[a-z0-9]+", t_low)
            if len(tok) >= 3 and tok not in _INTERACTION_STOPWORDS
        ]
        inter = " ".join(f"{v_low}__{tok}" for tok in tokens)
        augmented.append(f"{t_low} VENUE_{v_low} {inter}".strip())
    return augmented


def _build_bm25_matrix(
    titles: list[str],
    k1: float = 1.2,
    b: float = 0.75,
    min_df: int = 2,
) -> tuple[csr_matrix, int]:
    """Compute sparse non-negative Okapi BM25 matrix over clean titles."""
    n_docs = len(titles)
    eff_min_df = min_df if n_docs >= max(10, min_df) else 1
    vec = CountVectorizer(
        ngram_range=(1, 1),
        min_df=eff_min_df,
        lowercase=True,
        token_pattern=r"(?u)\b\w+\b",
        dtype=np.float32,
    )
    try:
        tf_mat = vec.fit_transform(titles)
    except ValueError:
        vec = CountVectorizer(
            ngram_range=(1, 1),
            min_df=1,
            lowercase=True,
            token_pattern=r"(?u)\b\w+\b",
            dtype=np.float32,
        )
        tf_mat = vec.fit_transform(titles)

    if tf_mat.shape[1] == 0:
        return csr_matrix((n_docs, 0), dtype=np.float32), 0

    tf_coo = tf_mat.tocoo()
    df = np.asarray((tf_mat > 0).sum(axis=0), dtype=np.float64).ravel()
    # Add +1.0 inside log so BM25 weights remain strictly non-negative.
    idf = np.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
    dl = np.asarray(tf_mat.sum(axis=1), dtype=np.float64).ravel()
    avgdl = max(float(dl.mean()), 1e-6)

    tf_vals = tf_coo.data.astype(np.float64)
    row_dl = dl[tf_coo.row]
    col_idf = idf[tf_coo.col]
    denom = tf_vals + k1 * (1.0 - b + b * (row_dl / avgdl))
    bm25_vals = (col_idf * tf_vals * (k1 + 1.0) / np.maximum(denom, 1e-12)).astype(
        np.float32
    )
    bm25_csr = csr_matrix(
        (bm25_vals, (tf_coo.row, tf_coo.col)),
        shape=tf_mat.shape,
        dtype=np.float32,
    )
    return bm25_csr, int(tf_mat.shape[1])


def _extract_morphology_and_persona(titles: list[str]) -> pd.DataFrame:
    """Compute title morphology and quantitative persona lexicon features."""
    rows: list[dict[str, float]] = []
    for title in titles:
        words = _WORD_TOKEN_RE.findall(title)
        n_words = len(words)
        mean_wlen = float(np.mean([len(w) for w in words])) if n_words > 0 else 0.0
        n_all_caps = len(_ALL_CAPS_RE.findall(title))
        pos_hits = sum(len(pat.findall(title)) for pat in _PERSONA_POS_PATTERNS)
        neg_hits = sum(len(pat.findall(title)) for pat in _PERSONA_NEG_PATTERNS)
        rows.append(
            {
                "txt_len_chars": float(len(title)),
                "txt_len_words": float(n_words),
                "txt_mean_word_len": mean_wlen,
                "txt_all_caps_tokens": float(n_all_caps),
                "txt_has_colon": float(":" in title),
                "txt_has_question": float("?" in title),
                "txt_has_parens": float("(" in title or ")" in title),
                "txt_is_short_paper": float(bool(_SHORT_PAPER_RE.search(title))),
                "txt_is_extended_abstract": float(
                    bool(_EXTENDED_ABSTRACT_RE.search(title))
                ),
                "txt_is_prelim_report": float(bool(_PRELIM_REPORT_RE.search(title))),
                "txt_is_invited_talk": float(bool(_INVITED_TALK_RE.search(title))),
                "txt_is_tutorial": float(bool(_TUTORIAL_RE.search(title))),
                "txt_is_benchmark": float(bool(_BENCHMARK_RE.search(title))),
                "txt_is_survey": float(bool(_SURVEY_RE.search(title))),
                "txt_persona_pos_hits": float(pos_hits),
                "txt_persona_neg_hits": float(neg_hits),
                "txt_persona_net_score": float(pos_hits - neg_hits),
            }
        )
    return pd.DataFrame(rows, dtype=np.float32)


def _pad_or_fit_svd(
    mat: csr_matrix, n_components: int, seed: int
) -> tuple[np.ndarray, float]:
    """Fit TruncatedSVD safely even on small inputs, padding to n_components."""
    n_rows, n_cols = mat.shape
    eff_dim = min(n_components, max(1, min(n_rows, n_cols) - 1))
    if n_cols == 0 or n_rows < 2:
        return np.zeros((n_rows, n_components), dtype=np.float32), 0.0
    svd = TruncatedSVD(n_components=eff_dim, random_state=seed)
    emb = svd.fit_transform(mat).astype(np.float32)
    explained = float(np.sum(svd.explained_variance_ratio_))
    if eff_dim < n_components:
        pad = np.zeros((n_rows, n_components - eff_dim), dtype=np.float32)
        emb = np.hstack([emb, pad])
    return emb, explained


def _pad_or_fit_nmf(mat: csr_matrix, n_components: int, seed: int) -> np.ndarray:
    """Fit NMF on non-negative TF-IDF safely, padding to n_components."""
    n_rows, n_cols = mat.shape
    eff_dim = min(n_components, max(1, min(n_rows, n_cols)))
    if n_cols == 0 or n_rows < 2:
        return np.zeros((n_rows, n_components), dtype=np.float32)
    init_mode = "nndsvda" if eff_dim <= min(n_rows, n_cols) else "random"
    nmf = NMF(
        n_components=eff_dim,
        init=init_mode,
        random_state=seed,
        max_iter=400,
    )
    emb = nmf.fit_transform(mat).astype(np.float32)
    if eff_dim < n_components:
        pad = np.zeros((n_rows, n_components - eff_dim), dtype=np.float32)
        emb = np.hstack([emb, pad])
    return emb


def build_transductive_text_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: ProjectConfig,
) -> dict[str, Any]:
    """Build purely unsupervised transductive text features on train + test.

    Expects `train_df` and `test_df` to already have `clean_title` and `venue`.
    No target labels are read or used anywhere in this function.
    """
    seed = int(getattr(cfg, "seed", 42))
    word_ngram_range = tuple(getattr(cfg, "word_ngram_range", (1, 3)))
    word_min_df = int(getattr(cfg, "word_min_df", 2))
    char_ngram_range = tuple(getattr(cfg, "char_ngram_range", (3, 5)))
    char_min_df = int(getattr(cfg, "char_min_df", 3))
    bm25_k1 = float(getattr(cfg, "bm25_k1", 1.2))
    bm25_b = float(getattr(cfg, "bm25_b", 0.75))
    svd_dim = int(getattr(cfg, "svd_dim", 50))
    nmf_dim = int(getattr(cfg, "nmf_dim", 20))
    lda_dim = int(getattr(cfg, "lda_dim", 15))
    skm_clusters = int(getattr(cfg, "skm_clusters", 12))

    n_train = len(train_df)
    all_df = pd.concat([train_df, test_df], ignore_index=True)
    n_total = len(all_df)

    titles = all_df["clean_title"].fillna("").astype(str).tolist()
    venues = all_df["venue"].fillna("unknown").astype(str).tolist()
    augmented_titles = _build_augmented_titles(titles, venues)

    eff_word_min_df = word_min_df if n_total >= max(10, word_min_df) else 1
    word_vec = TfidfVectorizer(
        ngram_range=word_ngram_range,
        min_df=eff_word_min_df,
        sublinear_tf=True,
        lowercase=False,
        token_pattern=r"[A-Za-z0-9_]+",
        dtype=np.float32,
    )
    try:
        word_tfidf = word_vec.fit_transform(augmented_titles)
    except ValueError:
        word_vec = TfidfVectorizer(
            ngram_range=(1, 1),
            min_df=1,
            sublinear_tf=True,
            lowercase=False,
            token_pattern=r"[A-Za-z0-9_]+",
            dtype=np.float32,
        )
        word_tfidf = word_vec.fit_transform(augmented_titles)

    eff_char_min_df = char_min_df if n_total >= max(10, char_min_df) else 1
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=char_ngram_range,
        min_df=eff_char_min_df,
        sublinear_tf=True,
        lowercase=True,
        dtype=np.float32,
    )
    try:
        char_tfidf = char_vec.fit_transform(titles)
    except ValueError:
        char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 4),
            min_df=1,
            sublinear_tf=True,
            lowercase=True,
            dtype=np.float32,
        )
        char_tfidf = char_vec.fit_transform(titles)

    bm25_csr, bm25_vocab_size = _build_bm25_matrix(
        titles=titles,
        k1=bm25_k1,
        b=bm25_b,
        min_df=word_min_df,
    )

    bm25_l2 = normalize(bm25_csr, norm="l2", axis=1).astype(np.float32)
    tfidf_joint = hstack([word_tfidf, char_tfidf], format="csr").astype(np.float32)
    tfidf_l2_all = normalize(tfidf_joint, norm="l2", axis=1).astype(np.float32)
    sparse_all = hstack([word_tfidf, char_tfidf, bm25_l2], format="csr").astype(
        np.float32
    )

    # Dense topic / spectral embeddings
    svd_emb, svd_var_explained = _pad_or_fit_svd(tfidf_joint, svd_dim, seed)
    nmf_emb = _pad_or_fit_nmf(word_tfidf, nmf_dim, seed)

    lda_vec = CountVectorizer(
        ngram_range=(1, 1),
        min_df=eff_word_min_df,
        lowercase=True,
        token_pattern=r"(?u)\b[a-zA-Z0-9_]{2,}\b",
    )
    try:
        raw_counts = lda_vec.fit_transform(titles)
    except ValueError:
        lda_vec = CountVectorizer(ngram_range=(1, 1), min_df=1, lowercase=True)
        raw_counts = lda_vec.fit_transform(titles)

    if raw_counts.shape[1] > 0 and n_total >= 2:
        lda = LatentDirichletAllocation(
            n_components=lda_dim,
            random_state=seed,
            learning_method="batch",
            max_iter=20,
        )
        lda_emb = lda.fit_transform(raw_counts).astype(np.float32)
    else:
        lda_emb = np.zeros((n_total, lda_dim), dtype=np.float32)

    # Spherical K-Means via KMeans on L2-normalized SVD embeddings
    svd_l2 = normalize(svd_emb, norm="l2", axis=1)
    k_eff = min(skm_clusters, max(2, n_total // 2))
    if n_total >= 4 and np.any(svd_l2 != 0):
        km = KMeans(n_clusters=k_eff, random_state=seed, n_init=10)
        labels = km.fit_predict(svd_l2)
        centers_l2 = normalize(km.cluster_centers_, norm="l2", axis=1)
        sims_eff = (svd_l2 @ centers_l2.T).astype(np.float32)
        if len(np.unique(labels)) >= 2:
            skm_sil = float(silhouette_score(svd_l2, labels, metric="cosine"))
        else:
            skm_sil = 0.0
    else:
        labels = np.zeros(n_total, dtype=np.int32)
        sims_eff = np.zeros((n_total, k_eff), dtype=np.float32)
        skm_sil = 0.0

    if k_eff < skm_clusters:
        sims = np.hstack(
            [sims_eff, np.zeros((n_total, skm_clusters - k_eff), dtype=np.float32)]
        )
    else:
        sims = sims_eff[:, :skm_clusters]

    skm_cluster_col = labels.astype(np.float32).reshape(-1, 1)
    skm_max_sim = np.max(sims, axis=1).astype(np.float32).reshape(-1, 1)

    morph_df = _extract_morphology_and_persona(titles)

    dense_parts: dict[str, np.ndarray] = {}
    for i in range(svd_dim):
        dense_parts[f"txt_svd_{i}"] = svd_emb[:, i]
    for i in range(nmf_dim):
        dense_parts[f"txt_nmf_{i}"] = nmf_emb[:, i]
    for i in range(lda_dim):
        dense_parts[f"txt_lda_{i}"] = lda_emb[:, i]
    dense_parts["txt_skm_cluster"] = skm_cluster_col.ravel()
    for i in range(skm_clusters):
        dense_parts[f"txt_skm_sim_{i}"] = sims[:, i]
    dense_parts["txt_skm_max_sim"] = skm_max_sim.ravel()

    dense_spectral_df = pd.DataFrame(dense_parts, dtype=np.float32)
    dense_all_df = pd.concat([dense_spectral_df, morph_df], axis=1)
    dense_all_df = dense_all_df.replace([np.inf, -np.inf], 0.0).fillna(0.0).astype(np.float32)

    X_train_dense = dense_all_df.iloc[:n_train].copy()
    X_test_dense = dense_all_df.iloc[n_train:].copy()
    X_train_dense.index = train_df.index
    X_test_dense.index = test_df.index

    metadata: dict[str, Any] = {
        "n_train": n_train,
        "n_test": len(test_df),
        "word_tfidf_vocab_size": int(word_tfidf.shape[1]),
        "char_tfidf_vocab_size": int(char_tfidf.shape[1]),
        "bm25_vocab_size": bm25_vocab_size,
        "sparse_total_dim": int(sparse_all.shape[1]),
        "dense_total_dim": int(dense_all_df.shape[1]),
        "svd_dim": svd_dim,
        "svd_variance_explained": svd_var_explained,
        "nmf_dim": nmf_dim,
        "lda_dim": lda_dim,
        "skm_clusters": skm_clusters,
        "skm_silhouette_cosine": skm_sil,
    }

    return {
        "X_train_dense": X_train_dense,
        "X_test_dense": X_test_dense,
        "X_train_sparse": sparse_all[:n_train],
        "X_test_sparse": sparse_all[n_train:],
        "X_train_tfidf_l2": tfidf_l2_all[:n_train],
        "X_test_tfidf_l2": tfidf_l2_all[n_train:],
        "metadata": metadata,
    }
