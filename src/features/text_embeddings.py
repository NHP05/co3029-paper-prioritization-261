"""Multi-Backbone Scientific Embedding Extractor with Context-Enriched Prompts, AMP bfloat16, and Multi-Resolution OOF Probes."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import normalize
import torch

from src.utils.hardware import get_autocast_context
from src.utils.logger import get_logger
from src.utils.memory_manager import MemoryManager, release_memory
from src.utils.system_env import detect_hardware, load_all_configs, resolve_path


class TextEmbeddingExtractor:
    """
    Multi-Embedding Ensemble for scientific papers:
    - Formats each paper into a Context-Enriched Scientific Prompt:
        "Venue: {v} | Year: {y} | Track: {subvenue} | Authors: {fa}, {la} | Title: {title}"
    - Supports CUDA-accelerated Transformer backbones (Specter2, SciBERT, BGE-Large, MPNet)
      with bfloat16 AMP and Mean + Max + Attention-Weighted Token Pooling.
    - Provides a Multi-View Orthogonal SVD Semantic Ensemble (Title + Prompt + Subvenue-Author)
      and leak-free Out-of-Fold Multi-Resolution Stacking Probes (d in {32, 64, 128}).
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or load_all_configs()
        self.emb_cfg = self.config.get("text_embeddings", {})
        self.seed: int = int(self.config.get("project", {}).get("seed", 42))
        self.embedding_dim: int = int(self.emb_cfg.get("embedding_dim", 128))
        self.svd_resolutions: list[int] = [
            int(d) for d in self.emb_cfg.get("svd_resolutions", [32, 64, 128])
        ]
        self.batch_size: int = int(self.emb_cfg.get("batch_size", 128))
        self.use_amp_bfloat16: bool = bool(self.emb_cfg.get("use_amp_bfloat16", True))
        self.allow_remote_download: bool = bool(
            self.emb_cfg.get("allow_remote_download", False)
        )
        self.preferred_models: list[str] = list(
            self.emb_cfg.get(
                "preferred_models",
                [
                    "allenai/specter2_base",
                    "allenai/scibert_scivocab_uncased",
                    "BAAI/bge-large-en-v1.5",
                    "sentence-transformers/all-mpnet-base-v2",
                ],
            )
        )
        hw = detect_hardware()
        self.device: str = hw["device"]
        self.logger = get_logger("co3029.embeddings")

        self.backend_used: str = "multi_view_svd_tfidf"
        self.available_hf_models: list[str] = []

        # View 1: Title lexical + subword view
        self.word_vec_v1: TfidfVectorizer | None = None
        self.char_vec_v1: TfidfVectorizer | None = None
        self.svd_v1: TruncatedSVD | None = None

        # View 2: Context-Enriched Scientific Prompt view
        self.ctx_vec_v2: TfidfVectorizer | None = None
        self.svd_v2: TruncatedSVD | None = None

    def _find_cached_transformers(self) -> list[str]:
        """Discover all locally cached scientific Transformer models from preferred_models."""
        if not self.allow_remote_download:
            return []
        found: list[str] = []
        try:
            from transformers import AutoModel, AutoTokenizer

            for model_name in self.preferred_models:
                try:
                    AutoTokenizer.from_pretrained(model_name, local_files_only=True)
                    AutoModel.from_pretrained(model_name, local_files_only=True)
                    found.append(model_name)
                except Exception:
                    continue
        except Exception:
            return []
        return found

    @staticmethod
    def _build_scientific_prompts(df: pd.DataFrame) -> list[str]:
        """Construct Context-Enriched Scientific Prompts for each paper."""
        if "scientific_prompt" in df.columns:
            prompts = df["scientific_prompt"].fillna("").astype(str).tolist()
        else:
            titles = df["title_clean"].fillna("").astype(str).tolist()
            venues = df["venue"].fillna("").astype(str).tolist()
            years = df["year"].fillna(2025).astype(str).tolist()
            subvenues = (
                df["subvenue_type"].fillna("main").astype(str).tolist()
                if "subvenue_type" in df.columns
                else ["main"] * len(df)
            )
            fas = (
                df["first_author"].fillna("").astype(str).tolist()
                if "first_author" in df.columns
                else [""] * len(df)
            )
            las = (
                df["last_author"].fillna("").astype(str).tolist()
                if "last_author" in df.columns
                else [""] * len(df)
            )
            prompts = [
                f"Venue: {v} | Year: {y} | Track: {sv} | Authors: {fa}, {la} | Title: {t}"
                for v, y, sv, fa, la, t in zip(venues, years, subvenues, fas, las, titles)
            ]

        venues = df["venue"].fillna("").astype(str).tolist()
        years = df["year"].fillna(2025).astype(str).tolist()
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
        authors = [
            " ".join([a.replace(" ", "_") for a in alist])
            if isinstance(alist, list)
            else ""
            for alist in df.get("author_list", pd.Series([[]] * len(df)))
        ]
        return [
            f"{p} venue_{v} vy_{v}_{y} track_{sv} stem_{st} {a}"
            for p, v, y, sv, st, a in zip(prompts, venues, years, subvenues, stems, authors)
        ]

    @staticmethod
    def _pool_transformer_hidden(
        last_hidden: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Apply Mean + Max + Attention-Weighted Token Pooling and L2 normalization."""
        mask_f = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
        sum_hidden = (last_hidden * mask_f).sum(dim=1)
        lengths = mask_f.sum(dim=1).clamp(min=1e-6)
        mean_pool = sum_hidden / lengths

        masked_for_max = last_hidden.masked_fill(mask_f == 0, -1e4)
        max_pool = masked_for_max.max(dim=1).values

        cls_pool = last_hidden[:, 0, :]
        pooled = 0.50 * mean_pool + 0.30 * cls_pool + 0.20 * max_pool
        return torch.nn.functional.normalize(pooled.float(), p=2, dim=-1)

    def fit(self, train_df: pd.DataFrame, extra_df: pd.DataFrame | None = None) -> "TextEmbeddingExtractor":
        """Fit multi-embedding ensemble space on scientific prompts, titles, and metadata."""
        cached_models = self._find_cached_transformers()
        if cached_models:
            self.backend_used = "transformer_ensemble"
            self.available_hf_models = cached_models
            self.logger.info(
                f"Using Multi-Transformer Ensemble {cached_models} on device={self.device}"
            )
            return self

        self.backend_used = "multi_view_svd_tfidf"
        if extra_df is not None:
            corpus_df = pd.concat([train_df, extra_df], ignore_index=True)
        else:
            corpus_df = train_df

        titles = corpus_df["title_clean"].fillna("").astype(str).tolist()
        ctx_texts = self._build_scientific_prompts(corpus_df)

        dim_v1 = max(4, int(round(self.embedding_dim * 0.65)))
        dim_v2 = max(4, self.embedding_dim - dim_v1)

        self.word_vec_v1 = TfidfVectorizer(
            ngram_range=(1, 3),
            max_features=16000,
            min_df=2,
            sublinear_tf=True,
            strip_accents="unicode",
        )
        self.char_vec_v1 = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=12000,
            min_df=3,
            sublinear_tf=True,
            strip_accents="unicode",
        )
        X_w1 = self.word_vec_v1.fit_transform(titles)
        X_c1 = self.char_vec_v1.fit_transform(titles)
        X_v1 = sparse.hstack([X_w1, X_c1], format="csr")

        n_comp1 = min(dim_v1, X_v1.shape[1] - 1, X_v1.shape[0] - 1)
        self.svd_v1 = TruncatedSVD(n_components=max(2, n_comp1), random_state=self.seed)
        self.svd_v1.fit(X_v1)

        self.ctx_vec_v2 = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=15000,
            min_df=2,
            sublinear_tf=True,
            strip_accents="unicode",
        )
        X_v2 = self.ctx_vec_v2.fit_transform(ctx_texts)
        n_comp2 = min(dim_v2, X_v2.shape[1] - 1, X_v2.shape[0] - 1)
        self.svd_v2 = TruncatedSVD(
            n_components=max(2, n_comp2), random_state=self.seed + 17
        )
        self.svd_v2.fit(X_v2)

        release_memory(X_w1, X_c1, X_v1, X_v2)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform DataFrame into L2-normalized multi-view dense semantic embeddings (N, D)."""
        with MemoryManager(tag="text_embeddings", logger=self.logger):
            if self.backend_used == "transformer_ensemble" and self.available_hf_models:
                from transformers import AutoModel, AutoTokenizer

                texts = self._build_scientific_prompts(df)
                model_embs: list[np.ndarray] = []
                for model_name in self.available_hf_models:
                    tokenizer = AutoTokenizer.from_pretrained(model_name)
                    model = AutoModel.from_pretrained(model_name).to(self.device)
                    model.eval()
                    batches: list[np.ndarray] = []
                    with torch.no_grad(), get_autocast_context(self.device, self.use_amp_bfloat16):
                        for start in range(0, len(texts), self.batch_size):
                            batch_texts = texts[start : start + self.batch_size]
                            encoded = tokenizer(
                                batch_texts,
                                padding=True,
                                truncation=True,
                                max_length=128,
                                return_tensors="pt",
                            ).to(self.device)
                            outputs = model(**encoded)
                            pooled = self._pool_transformer_hidden(
                                outputs.last_hidden_state, encoded["attention_mask"]
                            )
                            batches.append(pooled.detach().cpu().numpy().astype(np.float32))
                            del encoded, outputs, pooled
                    del model, tokenizer
                    release_memory()
                    emb_m = normalize(np.vstack(batches), norm="l2").astype(np.float32)
                    model_embs.append(emb_m)
                concat_embs = np.hstack(model_embs)
                return normalize(concat_embs, norm="l2").astype(np.float32)

            if (
                self.word_vec_v1 is None
                or self.char_vec_v1 is None
                or self.svd_v1 is None
                or self.ctx_vec_v2 is None
                or self.svd_v2 is None
            ):
                raise RuntimeError("TextEmbeddingExtractor must be fitted before transform.")

            titles = df["title_clean"].fillna("").astype(str).tolist()
            ctx_texts = self._build_scientific_prompts(df)

            X_w1 = self.word_vec_v1.transform(titles)
            X_c1 = self.char_vec_v1.transform(titles)
            X_v1 = sparse.hstack([X_w1, X_c1], format="csr")
            emb_v1 = normalize(self.svd_v1.transform(X_v1), norm="l2").astype(np.float32)

            X_v2 = self.ctx_vec_v2.transform(ctx_texts)
            emb_v2 = normalize(self.svd_v2.transform(X_v2), norm="l2").astype(np.float32)

            release_memory(X_w1, X_c1, X_v1, X_v2)
            combined = np.hstack([emb_v1 * 0.72, emb_v2 * 0.68])
            return normalize(combined, norm="l2").astype(np.float32)

    def compute_oof_and_test_embedding_probes(
        self,
        train_embs: np.ndarray,
        y_train: np.ndarray,
        folds: list[tuple[np.ndarray, np.ndarray]],
        test_embs: np.ndarray | None = None,
        sample_weights: np.ndarray | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        """
        Train Out-of-Fold Ridge & Logistic Stacking Probes across multiple embedding resolutions
        (d in {32, 64, 128}) to extract leak-free semantic meta-features.
        """
        n_train, total_dim = train_embs.shape
        n_test = test_embs.shape[0] if test_embs is not None else 0
        n_folds = len(folds)

        y_arr = np.asarray(y_train, dtype=np.float64)
        y_pos = (y_arr >= 2.0).astype(int)
        y_core = (y_arr >= 4.0).astype(int)
        w_base = np.ones(n_train, dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)
        w_exp = w_base * np.power(2.0, y_arr - 1.0)

        resolutions = sorted({min(d, total_dim) for d in self.svd_resolutions if d >= 8})
        if not resolutions:
            resolutions = [total_dim]

        tr_cols: dict[str, np.ndarray] = {}
        te_cols: dict[str, np.ndarray] = {}

        for d in resolutions:
            E_tr = normalize(train_embs[:, :d], norm="l2")
            E_te = normalize(test_embs[:, :d], norm="l2") if test_embs is not None else None

            oof_p_pos = np.zeros(n_train, dtype=np.float32)
            oof_p_core = np.zeros(n_train, dtype=np.float32)
            oof_r_lbl = np.zeros(n_train, dtype=np.float32)

            te_p_pos = np.zeros(n_test, dtype=np.float32)
            te_p_core = np.zeros(n_test, dtype=np.float32)
            te_r_lbl = np.zeros(n_test, dtype=np.float32)

            for tr_idx, val_idx in folds:
                clf_p = LogisticRegression(C=1.5, max_iter=500, random_state=self.seed)
                clf_p.fit(E_tr[tr_idx], y_pos[tr_idx], sample_weight=w_base[tr_idx])
                oof_p_pos[val_idx] = clf_p.predict_proba(E_tr[val_idx])[:, 1]

                clf_c = LogisticRegression(C=1.2, max_iter=500, random_state=self.seed)
                clf_c.fit(E_tr[tr_idx], y_core[tr_idx], sample_weight=w_base[tr_idx])
                oof_p_core[val_idx] = clf_c.predict_proba(E_tr[val_idx])[:, 1]

                reg = Ridge(alpha=2.0, random_state=self.seed)
                reg.fit(E_tr[tr_idx], y_arr[tr_idx], sample_weight=w_exp[tr_idx])
                oof_r_lbl[val_idx] = np.clip(reg.predict(E_tr[val_idx]), 1.0, 5.0)

                if E_te is not None:
                    te_p_pos += clf_p.predict_proba(E_te)[:, 1] / n_folds
                    te_p_core += clf_c.predict_proba(E_te)[:, 1] / n_folds
                    te_r_lbl += np.clip(reg.predict(E_te), 1.0, 5.0) / n_folds

            tr_cols[f"emb_probe_pos_d{d}"] = oof_p_pos
            tr_cols[f"emb_probe_core_d{d}"] = oof_p_core
            tr_cols[f"emb_probe_ridge_d{d}"] = oof_r_lbl

            if E_te is not None:
                te_cols[f"emb_probe_pos_d{d}"] = te_p_pos
                te_cols[f"emb_probe_core_d{d}"] = te_p_core
                te_cols[f"emb_probe_ridge_d{d}"] = te_r_lbl

        return pd.DataFrame(tr_cols), (pd.DataFrame(te_cols) if test_embs is not None else None)

    def save_cache(self, train_embs: np.ndarray, test_embs: np.ndarray) -> None:
        """Cache extracted train and test embeddings to disk."""
        cache_rel = self.emb_cfg.get("cache_file", "data/features/dense_embeddings.npz")
        cache_path = resolve_path(cache_rel)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, train=train_embs, test=test_embs)
