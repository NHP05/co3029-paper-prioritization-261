"""Pillar 9: Non-LLM local scientific encoder embeddings and leak-free OOF dense probes."""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import LinearSVC, LinearSVR

from src.features.doi_forensics import build_doi_forensic_features
from src.models.base import evaluate_model_predictions, ordinal_gt_to_probs, probs_to_p_worth_and_mu
from src.optimization.cv_splitter import build_layer1_splits, build_layer2_author_group_splits
from src.utils.config import ProjectConfig, load_config, resolve_project_root
from src.utils.hardware_runtime import (
    RuntimeProfile,
    detect_hardware_profile,
    set_global_determinism,
)
from src.utils.io_cleaner import (
    build_duplicate_group_ids,
    canonicalize_author,
    clean_dataframe,
    clean_text,
    load_raw_datasets,
    parse_authors_column,
)

_LOGGER = logging.getLogger(__name__)

_ENCODER_ORDER: tuple[str, ...] = ("specter2", "bge_large", "scibert")

_ENCODER_SPECS: dict[str, dict[str, Any]] = {
    "specter2": {
        "default_model_id": "allenai/specter2_base",
        "adapter_key": "specter2_adapter",
        "pooling": "cls",
        "dim": 768,
        "max_length": 512,
    },
    "bge_large": {
        "default_model_id": "BAAI/bge-large-en-v1.5",
        "adapter_key": None,
        "pooling": "cls",
        "dim": 1024,
        "max_length": 512,
    },
    "scibert": {
        "default_model_id": "allenai/scibert_scivocab_uncased",
        "adapter_key": None,
        "pooling": "mean",
        "dim": 768,
        "max_length": 512,
    },
}

_KNN_GLOBAL_KS: tuple[int, ...] = (3, 7, 15, 30)
_KNN_VENUE_KS: tuple[int, ...] = (5, 15)
_PCA_DIM = 24
_SKM_CLUSTERS = 12

_ENCODER_PROBE_CFG: dict[str, dict[str, Any]] = {
    "specter2": {
        "use_centered_probes": True,
        "ridge_lo": 1.5,
        "ridge_hi": 5.0,
        "logreg_c": 2.0,
        "svc_c": 1.0,
        "svr_c": 1.0,
    },
    "bge_large": {
        "use_centered_probes": False,
        "ridge_lo": 1.5,
        "ridge_hi": 6.0,
        "logreg_c": 2.0,
        "svc_c": 0.2,
        "svr_c": 0.2,
    },
    "scibert": {
        "use_centered_probes": False,
        "ridge_lo": 0.5,
        "ridge_hi": 3.0,
        "logreg_c": 5.0,
        "svc_c": 0.5,
        "svr_c": 0.5,
    },
}


def _load_session3_settings(cfg: ProjectConfig | None = None) -> dict[str, Any]:
    """Load Session 3 YAML paths and encoder IDs under project_root."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    yaml_path = root / "configs" / "session3.yaml"
    raw: dict[str, Any] = {}
    if yaml_path.exists():
        with yaml_path.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh) or {}
        if isinstance(loaded, dict):
            raw = loaded

    paths_cfg = dict(raw.get("paths", {}) or {})

    def _res(key: str, default: str) -> Path:
        val = raw.get(key, paths_cfg.get(key, default))
        p = Path(str(val))
        return p if p.is_absolute() else (root / p)

    enc_cfg = dict(raw.get("encoders", {}) or {})
    encoders = {
        "specter2": str(enc_cfg.get("specter2", _ENCODER_SPECS["specter2"]["default_model_id"])),
        "specter2_adapter": str(enc_cfg.get("specter2_adapter", "allenai/specter2")),
        "bge_large": str(enc_cfg.get("bge_large", _ENCODER_SPECS["bge_large"]["default_model_id"])),
        "scibert": str(enc_cfg.get("scibert", _ENCODER_SPECS["scibert"]["default_model_id"])),
    }

    return {
        "artifacts_s3_dir": _res("artifacts_s3_dir", "artifacts/session3"),
        "embeddings_dir": _res("embeddings_dir", "artifacts/session3/embeddings"),
        "external_enrichment_path": _res(
            "external_enrichment_path", "data/external/scholarly_enrichment.parquet"
        ),
        "encoders": encoders,
    }


def _align_enrichment_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    enrichment_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align enrichment DataFrame rows strictly to train_df and test_df."""
    enr_tr = enrichment_df[enrichment_df["split"] == "train"].copy()
    enr_te = enrichment_df[enrichment_df["split"] == "test"].copy()
    if "row_idx" in enr_tr.columns:
        enr_tr = enr_tr.sort_values("row_idx")
    if "row_idx" in enr_te.columns:
        enr_te = enr_te.sort_values("row_idx")

    tr_ids = train_df["id"].to_numpy(dtype=np.int64)
    te_ids = test_df["id"].to_numpy(dtype=np.int64)

    if len(enr_tr) == len(train_df) and np.array_equal(
        enr_tr["id"].to_numpy(dtype=np.int64), tr_ids
    ):
        aligned_tr = enr_tr.reset_index(drop=True)
    else:
        aligned_tr = (
            pd.DataFrame({"id": tr_ids})
            .merge(enr_tr.drop_duplicates("id"), on="id", how="left")
            .reset_index(drop=True)
        )

    if len(enr_te) == len(test_df) and np.array_equal(
        enr_te["id"].to_numpy(dtype=np.int64), te_ids
    ):
        aligned_te = enr_te.reset_index(drop=True)
    else:
        aligned_te = (
            pd.DataFrame({"id": te_ids})
            .merge(enr_te.drop_duplicates("id"), on="id", how="left")
            .reset_index(drop=True)
        )
    return aligned_tr, aligned_te


def _parse_topics_str(raw_json: Any) -> str:
    """Parse JSON list of topic strings into a compact comma-separated string."""
    if raw_json is None or (isinstance(raw_json, float) and np.isnan(raw_json)):
        return "none"
    s = str(raw_json).strip()
    if not s:
        return "none"
    try:
        items = json.loads(s)
        if isinstance(items, list):
            cleaned = [str(x).strip() for x in items if str(x).strip()]
            return ", ".join(cleaned) if cleaned else "none"
    except Exception:
        pass
    return "none"


def _build_encoder_inputs(
    df: pd.DataFrame,
    enr_df: pd.DataFrame,
    encoder_name: str,
    sep_token: str,
) -> list[str]:
    """Construct encoder-specific deterministic text inputs from cleaned df + enrichment."""
    titles = (
        df["clean_title"].fillna("").astype(str).tolist()
        if "clean_title" in df.columns
        else df["title"].fillna("").astype(str).tolist()
    )
    venues = df["venue"].fillna("").astype(str).str.strip().tolist()
    years = df["year"].fillna(0).astype(int).tolist()

    abstracts = enr_df["abstract"].fillna("").astype(str).str.strip().tolist()
    tldrs = enr_df["tldr"].fillna("").astype(str).str.strip().tolist()
    topics_raw = enr_df["topics_json"].tolist() if "topics_json" in enr_df.columns else ["[]"] * len(df)

    texts: list[str] = []
    for title, venue, year, abs_s, tldr_s, top_raw in zip(
        titles, venues, years, abstracts, tldrs, topics_raw
    ):
        clean_t = title.strip()
        abs_or_tldr = abs_s if abs_s else tldr_s
        if encoder_name == "specter2":
            if clean_t and abs_or_tldr:
                texts.append(f"{clean_t}{sep_token}{abs_or_tldr}")
            else:
                texts.append(clean_t if clean_t else abs_or_tldr)
        elif encoder_name == "bge_large":
            topics_str = _parse_topics_str(top_raw)
            v_str = venue if venue else "unknown"
            texts.append(
                f"Venue: {v_str} ({year}). Topics: {topics_str}. "
                f"Title: {clean_t}. Abstract: {abs_or_tldr}"
            )
        elif encoder_name == "scibert":
            if clean_t and abs_or_tldr:
                texts.append(f"{clean_t}. {abs_or_tldr}")
            else:
                texts.append(clean_t if clean_t else abs_or_tldr)
        else:
            raise ValueError(f"Unknown encoder '{encoder_name}'")
    return texts


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    """L2-normalize float32 rows safely, returning zeros for all-zero rows."""
    arr = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0).astype(np.float32)
    out = (arr / safe_norms).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _encode_with_hf(
    encoder_name: str,
    model_id: str,
    pooling: str,
    max_length: int,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    enr_tr: pd.DataFrame,
    enr_te: pd.DataFrame,
    profile: RuntimeProfile,
    adapter_id: str | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run local encoder-only inference on GPU (bfloat16) or CPU (float32) and L2-normalize."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    use_cuda = bool(profile.use_gpu and profile.device == "cuda" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")
    torch_dtype = torch.bfloat16 if (use_cuda and profile.embedding_dtype == "bfloat16") else torch.float32
    batch_size = max(1, int(profile.embedding_batch_size))

    t0 = time.perf_counter()
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    sep_token = tokenizer.sep_token or " "

    adapter_used = False
    model = None
    if encoder_name == "specter2" and adapter_id:
        try:
            import adapters  # type: ignore[import-not-found]

            base_model = AutoModel.from_pretrained(model_id, dtype=torch_dtype)
            adapters.init(base_model)
            base_model.load_adapter(adapter_id, source="hf", load_as="proximity", set_active=True)
            model = base_model
            adapter_used = True
        except Exception as exc:
            _LOGGER.info(
                "Optional adapters branch unavailable for %s (%s); using %s directly.",
                encoder_name,
                exc,
                model_id,
            )
            model = None

    if model is None:
        model = AutoModel.from_pretrained(model_id, dtype=torch_dtype)

    model.to(device)
    model.eval()

    texts_tr = _build_encoder_inputs(train_df, enr_tr, encoder_name, sep_token=sep_token)
    texts_te = _build_encoder_inputs(test_df, enr_te, encoder_name, sep_token=sep_token)

    def _encode_list(texts: list[str]) -> np.ndarray:
        chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch_texts = texts[start : start + batch_size]
                encoded = tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                    return_token_type_ids=False,
                )
                encoded = {k: v.to(device) for k, v in encoded.items()}
                outputs = model(**encoded)
                hidden = outputs.last_hidden_state
                if pooling == "cls":
                    pooled = hidden[:, 0, :].float()
                elif pooling == "mean":
                    mask = encoded["attention_mask"].unsqueeze(-1).float()
                    summed = (hidden.float() * mask).sum(dim=1)
                    counts = mask.sum(dim=1).clamp(min=1e-9)
                    pooled = summed / counts
                else:
                    raise ValueError(f"Unsupported pooling '{pooling}'")
                normed = F.normalize(pooled, p=2, dim=-1, eps=1e-12)
                chunks.append(normed.cpu().numpy().astype(np.float32))
        if not chunks:
            dim = int(_ENCODER_SPECS[encoder_name]["dim"])
            return np.zeros((0, dim), dtype=np.float32)
        return np.vstack(chunks).astype(np.float32)

    x_tr = _l2_normalize_rows(_encode_list(texts_tr))
    x_te = _l2_normalize_rows(_encode_list(texts_te))

    if use_cuda:
        torch.cuda.synchronize(device)
        peak_vram_mb = round(float(torch.cuda.max_memory_allocated(device)) / (1024**2), 2)
    else:
        peak_vram_mb = 0.0

    wall_seconds = round(time.perf_counter() - t0, 3)
    meta = {
        "model_id": model_id,
        "pooling": pooling,
        "dim": int(x_tr.shape[1]),
        "n_train": int(x_tr.shape[0]),
        "n_test": int(x_te.shape[0]),
        "wall_seconds": wall_seconds,
        "peak_vram_mb": peak_vram_mb,
        "adapter_used": bool(adapter_used),
        "dtype": "bfloat16" if torch_dtype == torch.bfloat16 else "float32",
        "device": str(device),
        "max_length": int(max_length),
    }

    del model, tokenizer
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    return x_tr, x_te, meta


def _load_cached_npz(
    npz_path: Path,
    expected_train_ids: np.ndarray,
    expected_test_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Load cached embeddings if present and aligned with expected train/test IDs."""
    if not npz_path.exists():
        return None
    try:
        with np.load(npz_path, allow_pickle=False) as zf:
            tr_ids = zf["train_ids"].astype(np.int64)
            te_ids = zf["test_ids"].astype(np.int64)
            if np.array_equal(tr_ids, expected_train_ids) and np.array_equal(
                te_ids, expected_test_ids
            ):
                x_tr = _l2_normalize_rows(zf["X_train"].astype(np.float32))
                x_te = _l2_normalize_rows(zf["X_test"].astype(np.float32))
                return x_tr, x_te
    except Exception as exc:
        _LOGGER.warning("Failed loading cached embeddings from %s: %s", npz_path, exc)
    return None


def extract_and_cache_embeddings(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: ProjectConfig,
    profile: RuntimeProfile | None = None,
    enrichment_df: pd.DataFrame | None = None,
    force_rebuild: bool = False,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """Load cached embeddings or extract and cache all 3 scientific encoders."""
    active_profile = profile or detect_hardware_profile()
    s3 = _load_session3_settings(cfg)
    emb_dir: Path = s3["embeddings_dir"]
    emb_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = emb_dir / "manifest.json"

    train_ids = train_df["id"].to_numpy(dtype=np.int64)
    test_ids = test_df["id"].to_numpy(dtype=np.int64)

    existing_manifest: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            existing_manifest = {}

    embeddings: dict[str, dict[str, np.ndarray]] = {}
    manifest_encoders: dict[str, Any] = dict(existing_manifest.get("encoders", {}))
    enr_tr: pd.DataFrame | None = None
    enr_te: pd.DataFrame | None = None
    manifest_dirty = False

    for name in _ENCODER_ORDER:
        spec = _ENCODER_SPECS[name]
        npz_path = emb_dir / f"{name}.npz"

        use_cache = (not force_rebuild) or bool(active_profile.offline_cache_first)
        if active_profile.offline_cache_first and npz_path.exists():
            cached = _load_cached_npz(npz_path, train_ids, test_ids)
            if cached is not None:
                embeddings[name] = {"tr": cached[0], "te": cached[1]}
                _LOGGER.info("Loaded offline-cached %s embeddings from %s", name, npz_path)
                continue

        if use_cache:
            cached = _load_cached_npz(npz_path, train_ids, test_ids)
            if cached is not None:
                embeddings[name] = {"tr": cached[0], "te": cached[1]}
                _LOGGER.info("Loaded cached %s embeddings from %s", name, npz_path)
                continue

        if enr_tr is None or enr_te is None:
            if enrichment_df is None:
                enr_path: Path = s3["external_enrichment_path"]
                if not enr_path.exists():
                    raise FileNotFoundError(
                        f"Scholarly enrichment parquet not found at {enr_path}"
                    )
                enrichment_df = pd.read_parquet(enr_path)
            enr_tr, enr_te = _align_enrichment_split(train_df, test_df, enrichment_df)

        model_id = s3["encoders"][name]
        adapter_key = spec.get("adapter_key")
        adapter_id = s3["encoders"].get(adapter_key) if adapter_key else None

        set_global_determinism(
            seed=int(getattr(cfg, "seed", 42)),
            use_gpu=bool(active_profile.use_gpu),
        )
        x_tr, x_te, meta = _encode_with_hf(
            encoder_name=name,
            model_id=model_id,
            pooling=str(spec["pooling"]),
            max_length=int(spec["max_length"]),
            train_df=train_df,
            test_df=test_df,
            enr_tr=enr_tr,
            enr_te=enr_te,
            profile=active_profile,
            adapter_id=adapter_id,
        )
        np.savez_compressed(
            npz_path,
            X_train=x_tr,
            X_test=x_te,
            train_ids=train_ids,
            test_ids=test_ids,
        )
        embeddings[name] = {"tr": x_tr, "te": x_te}
        manifest_encoders[name] = meta
        manifest_dirty = True
        _LOGGER.info(
            "Extracted & cached %s (%s): train=%s test=%s wall=%.2fs vram=%.1fMB",
            name,
            model_id,
            x_tr.shape,
            x_te.shape,
            meta["wall_seconds"],
            meta["peak_vram_mb"],
        )

    manifest = {
        "encoders": manifest_encoders,
        "profile_device": active_profile.device,
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
    }
    if manifest_dirty or not manifest_path.exists():
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return embeddings, manifest


def prepare_scientific_embeddings_context(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: ProjectConfig,
    profile: RuntimeProfile | None = None,
    force_rebuild_embeddings: bool = False,
    enrichment_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build 108 unlabeled SVD(24)+SphericalKMeans(12) embedding features and OOF context."""
    seed = int(getattr(cfg, "seed", 42))
    n_train = len(train_df)
    n_test = len(test_df)
    n_total = n_train + n_test

    embeddings, manifest = extract_and_cache_embeddings(
        train_df=train_df,
        test_df=test_df,
        cfg=cfg,
        profile=profile,
        enrichment_df=enrichment_df,
        force_rebuild=force_rebuild_embeddings,
    )

    unlabeled_cols_dict: dict[str, np.ndarray] = {}
    for name in _ENCODER_ORDER:
        x_tr = embeddings[name]["tr"]
        x_te = embeddings[name]["te"]
        x_all = np.vstack([x_tr, x_te]).astype(np.float32)

        # TruncatedSVD(24)
        k_svd = min(_PCA_DIM, max(1, min(x_all.shape[0] - 1, x_all.shape[1] - 1)))
        if n_total >= 2 and x_all.shape[1] >= 2:
            svd = TruncatedSVD(n_components=k_svd, random_state=seed)
            pca_eff = svd.fit_transform(x_all).astype(np.float32)
        else:
            pca_eff = np.zeros((n_total, k_svd), dtype=np.float32)
        if k_svd < _PCA_DIM:
            pca_mat = np.hstack(
                [pca_eff, np.zeros((n_total, _PCA_DIM - k_svd), dtype=np.float32)]
            )
        else:
            pca_mat = pca_eff[:, :_PCA_DIM]
        for j in range(_PCA_DIM):
            unlabeled_cols_dict[f"emb_{name}_pca_{j}"] = pca_mat[:, j]

        # Spherical K-Means(12) directly on L2-normalized embedding rows
        k_skm = min(_SKM_CLUSTERS, max(2, n_total // 2))
        if n_total >= 4 and np.any(x_all != 0):
            km = KMeans(n_clusters=k_skm, random_state=seed, n_init=10)
            km.fit(x_all)
            centers_l2 = normalize(km.cluster_centers_, norm="l2", axis=1).astype(np.float32)
            skm_eff = (x_all @ centers_l2.T).astype(np.float32)
        else:
            skm_eff = np.zeros((n_total, k_skm), dtype=np.float32)
        if k_skm < _SKM_CLUSTERS:
            skm_mat = np.hstack(
                [skm_eff, np.zeros((n_total, _SKM_CLUSTERS - k_skm), dtype=np.float32)]
            )
        else:
            skm_mat = skm_eff[:, :_SKM_CLUSTERS]
        for j in range(_SKM_CLUSTERS):
            unlabeled_cols_dict[f"emb_{name}_skm_{j}"] = skm_mat[:, j]

    unlab_all_df = pd.DataFrame(unlabeled_cols_dict, dtype=np.float32)
    unlab_all_df = unlab_all_df.replace([np.inf, -np.inf], 0.0).fillna(0.0).astype(np.float32)

    unlab_tr_df = unlab_all_df.iloc[:n_train].copy()
    unlab_te_df = unlab_all_df.iloc[n_train:].copy()
    unlab_tr_df.index = train_df.index
    unlab_te_df.index = test_df.index

    venues_tr_all = train_df["venue"].fillna("unknown").astype(str).str.strip().str.lower().to_numpy()
    venues_te_all = test_df["venue"].fillna("unknown").astype(str).str.strip().str.lower().to_numpy()

    ctx: dict[str, Any] = {
        "n_train": n_train,
        "n_test": n_test,
        "seed": seed,
        "embeddings": embeddings,
        "manifest": manifest,
        "venues_tr_all": venues_tr_all,
        "venues_te_all": venues_te_all,
    }
    if "Label" in train_df.columns:
        y_all = train_df["Label"].to_numpy(dtype=np.int32)
        ctx["y_all"] = y_all
        ctx["g_train_all"] = ((y_all.astype(np.float64) - 1.0) / 4.0)
        ctx["wo_train_all"] = (y_all > 1).astype(np.float64)

    return unlab_tr_df, unlab_te_df, ctx


def _dense_weighted_l2_centroid(
    x_mat: np.ndarray,
    mask: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Compute L2-normalized weighted centroid for dense L2 rows matching mask."""
    n_dims = x_mat.shape[1]
    if not np.any(mask):
        return np.zeros(n_dims, dtype=np.float32)
    w_sub = weights[mask].astype(np.float64)
    if float(w_sub.sum()) <= 0.0:
        w_sub = np.ones_like(w_sub)
    centroid = (w_sub @ x_mat[mask]).astype(np.float64)
    norm = float(np.linalg.norm(centroid))
    if norm <= 1e-12:
        return np.zeros(n_dims, dtype=np.float32)
    return (centroid / norm).astype(np.float32)


def _dense_cosine_knn(
    x_ev: np.ndarray,
    x_fit: np.ndarray,
    w_fit: np.ndarray,
    g_fit: np.ndarray,
    worth_fit: np.ndarray,
    ks: tuple[int, ...],
    prior_g: float,
    prior_w: float,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Compute weighted cosine k-NN predictions for gain and worth."""
    n_ev = x_ev.shape[0]
    n_fit = x_fit.shape[0]
    if n_ev == 0:
        return {k: (np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)) for k in ks}
    if n_fit == 0:
        return {
            k: (
                np.full(n_ev, prior_g, dtype=np.float32),
                np.full(n_ev, prior_w, dtype=np.float32),
            )
            for k in ks
        }

    sim_mat = (x_ev @ x_fit.T).astype(np.float32)
    g_f32 = g_fit.astype(np.float32)
    w_f32 = worth_fit.astype(np.float32)
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for k in ks:
        k_eff = min(int(k), n_fit)
        if k_eff == n_fit:
            top_idx = np.broadcast_to(np.arange(n_fit, dtype=np.int64), (n_ev, n_fit))
        else:
            top_idx = np.argpartition(-sim_mat, kth=k_eff - 1, axis=1)[:, :k_eff]
        top_sims = np.take_along_axis(sim_mat, top_idx, axis=1)
        k_weights = np.maximum(top_sims, 0.0) * w_fit[top_idx]
        w_sum = k_weights.sum(axis=1)
        safe_denom = np.maximum(w_sum, 1e-12)
        knn_g = np.where(
            w_sum > 1e-12,
            (k_weights * g_f32[top_idx]).sum(axis=1) / safe_denom,
            prior_g,
        ).astype(np.float32)
        knn_w = np.where(
            w_sum > 1e-12,
            (k_weights * w_f32[top_idx]).sum(axis=1) / safe_denom,
            prior_w,
        ).astype(np.float32)
        out[int(k)] = (knn_g, knn_w)
    return out


def _safe_fit_predict_logreg_dense(
    x_tr: np.ndarray,
    y_bin: np.ndarray,
    w_tr: np.ndarray,
    x_eval_list: list[np.ndarray],
    c_val: float,
    seed: int,
) -> list[np.ndarray]:
    """Fit weighted binary LogisticRegression on dense embeddings with single-class fallback."""
    if np.unique(y_bin).size < 2:
        const = float(np.average(y_bin.astype(np.float64), weights=w_tr))
        return [np.full(x.shape[0], const, dtype=np.float32) for x in x_eval_list]
    clf = LogisticRegression(C=c_val, max_iter=500, random_state=seed)
    clf.fit(x_tr, y_bin, sample_weight=w_tr)
    return [clf.predict_proba(x)[:, 1].astype(np.float32) for x in x_eval_list]


def _compute_single_encoder_oof(
    emb_name: str,
    x_fit: np.ndarray,
    w_fit: np.ndarray,
    y_fit: np.ndarray,
    g_fit: np.ndarray,
    worth_fit: np.ndarray,
    venues_fit: np.ndarray,
    eval_batches: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
) -> tuple[list[np.ndarray], list[str], dict[str, list[np.ndarray]]]:
    """Fit centered centroids/k-NN and tuned linear probes on one encoder's vectors."""
    probe_cfg = _ENCODER_PROBE_CFG[emb_name]

    # Strictly fold-fit mean centering (depends only on x_fit, zero target leakage)
    if x_fit.shape[0] > 0:
        mu_fit = np.mean(x_fit, axis=0, keepdims=True).astype(np.float32)
    else:
        mu_fit = np.zeros((1, x_fit.shape[1]), dtype=np.float32)

    x_fit_c = _l2_normalize_rows(x_fit - mu_fit)
    eval_c_batches: list[tuple[np.ndarray, np.ndarray]] = [
        (_l2_normalize_rows(x_ev - mu_fit), venues_ev) for x_ev, venues_ev in eval_batches
    ]

    mask_l5 = y_fit == 5
    mask_l45 = y_fit >= 4
    mask_l1 = y_fit == 1

    c_glob_l5 = _dense_weighted_l2_centroid(x_fit_c, mask_l5, w_fit)
    c_glob_l45 = _dense_weighted_l2_centroid(x_fit_c, mask_l45, w_fit)
    c_glob_l1 = _dense_weighted_l2_centroid(x_fit_c, mask_l1, w_fit)

    venue_centroids: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for v in np.unique(venues_fit):
        vm = venues_fit == v
        c_v_l5 = (
            _dense_weighted_l2_centroid(x_fit_c, vm & mask_l5, w_fit)
            if int(np.sum(vm & mask_l5)) >= 3
            else c_glob_l5
        )
        c_v_l45 = (
            _dense_weighted_l2_centroid(x_fit_c, vm & mask_l45, w_fit)
            if int(np.sum(vm & mask_l45)) >= 3
            else c_glob_l45
        )
        c_v_l1 = (
            _dense_weighted_l2_centroid(x_fit_c, vm & mask_l1, w_fit)
            if int(np.sum(vm & mask_l1)) >= 3
            else c_glob_l1
        )
        venue_centroids[str(v)] = (c_v_l5, c_v_l45, c_v_l1)

    use_centered_probes = bool(probe_cfg["use_centered_probes"])
    x_probe_fit = x_fit_c if use_centered_probes else x_fit
    x_probe_evals = [
        b_c[0] if use_centered_probes else b[0]
        for b_c, b in zip(eval_c_batches, eval_batches)
    ]

    # Regularized linear probes with per-encoder tuned hyperparameters
    ridge_lo = Ridge(alpha=float(probe_cfg["ridge_lo"]), random_state=seed)
    ridge_lo.fit(x_probe_fit, g_fit, sample_weight=w_fit)
    ridge_lo_preds = [ridge_lo.predict(x).astype(np.float32) for x in x_probe_evals]

    ridge_hi = Ridge(alpha=float(probe_cfg["ridge_hi"]), random_state=seed)
    ridge_hi.fit(x_probe_fit, g_fit, sample_weight=w_fit)
    ridge_hi_preds = [ridge_hi.predict(x).astype(np.float32) for x in x_probe_evals]

    logreg_c = float(probe_cfg["logreg_c"])
    ord_preds: list[list[np.ndarray]] = []
    for k_thresh in (1, 2, 3, 4):
        y_ord = (y_fit > k_thresh).astype(np.int32)
        ord_preds.append(
            _safe_fit_predict_logreg_dense(
                x_probe_fit, y_ord, w_fit, x_probe_evals, c_val=logreg_c, seed=seed
            )
        )

    worth_i32 = worth_fit.astype(np.int32)
    if np.unique(worth_i32).size < 2:
        const_margin = 1.0 if int(worth_i32[0]) == 1 else -1.0
        svc_preds = [np.full(x.shape[0], const_margin, dtype=np.float32) for x in x_probe_evals]
    else:
        svc = LinearSVC(C=float(probe_cfg["svc_c"]), max_iter=3000, random_state=seed)
        svc.fit(x_probe_fit, worth_i32, sample_weight=w_fit)
        svc_preds = [svc.decision_function(x).astype(np.float32) for x in x_probe_evals]

    svr = LinearSVR(C=float(probe_cfg["svr_c"]), max_iter=3000, random_state=seed)
    svr.fit(x_probe_fit, g_fit, sample_weight=w_fit)
    svr_preds = [svr.predict(x).astype(np.float32) for x in x_probe_evals]

    prior_g = float(np.average(g_fit, weights=w_fit))
    prior_w = float(np.average(worth_fit, weights=w_fit))

    prefix = f"oof_emb_{emb_name}"
    col_names: list[str] = [
        f"{prefix}_cos_global_L5",
        f"{prefix}_cos_global_L45",
        f"{prefix}_cos_global_L1",
        f"{prefix}_cos_global_L5_minus_L1",
        f"{prefix}_cos_global_L45_minus_L1",
        f"{prefix}_cos_venue_L5",
        f"{prefix}_cos_venue_L45",
        f"{prefix}_cos_venue_L1",
        f"{prefix}_cos_venue_L5_minus_L1",
        f"{prefix}_cos_venue_L45_minus_L1",
    ]
    for k in _KNN_GLOBAL_KS:
        col_names.extend([f"{prefix}_knn_gain_k{k}", f"{prefix}_knn_worth_k{k}"])
    for k in _KNN_VENUE_KS:
        col_names.extend([f"{prefix}_venue_knn_gain_k{k}", f"{prefix}_venue_knn_worth_k{k}"])
    col_names.extend(
        [
            f"{prefix}_ridge_lo_gain",
            f"{prefix}_ridge_hi_gain",
            f"{prefix}_ord_gt1",
            f"{prefix}_ord_gt2",
            f"{prefix}_ord_gt3",
            f"{prefix}_ord_gt4",
            f"{prefix}_ord_mu",
            f"{prefix}_linsvc_worth",
            f"{prefix}_linsvr_gain",
        ]
    )

    consensus_inputs: dict[str, list[np.ndarray]] = {
        "ridge_lo_gain": [],
        "ord_gt1": [],
        "ord_mu": [],
        "knn15_gain": [],
        "knn15_worth": [],
        "cos_L5_minus_L1": [],
    }

    batch_outputs: list[np.ndarray] = []
    for b_idx, (x_ev_c, venues_ev) in enumerate(eval_c_batches):
        feats: list[np.ndarray] = []

        # Global centroids (centered L2 vectors)
        cos_g_l5 = (x_ev_c @ c_glob_l5).astype(np.float32)
        cos_g_l45 = (x_ev_c @ c_glob_l45).astype(np.float32)
        cos_g_l1 = (x_ev_c @ c_glob_l1).astype(np.float32)
        cos_g_diff_5_1 = (cos_g_l5 - cos_g_l1).astype(np.float32)
        cos_g_diff_45_1 = (cos_g_l45 - cos_g_l1).astype(np.float32)
        feats.extend([cos_g_l5, cos_g_l45, cos_g_l1, cos_g_diff_5_1, cos_g_diff_45_1])

        # Venue centroids (centered L2 vectors)
        cos_v_l5 = cos_g_l5.copy()
        cos_v_l45 = cos_g_l45.copy()
        cos_v_l1 = cos_g_l1.copy()
        for v in np.unique(venues_ev):
            v_str = str(v)
            if v_str not in venue_centroids:
                continue
            ev_mask = venues_ev == v
            c_v_l5, c_v_l45, c_v_l1 = venue_centroids[v_str]
            x_sub = x_ev_c[ev_mask]
            cos_v_l5[ev_mask] = (x_sub @ c_v_l5).astype(np.float32)
            cos_v_l45[ev_mask] = (x_sub @ c_v_l45).astype(np.float32)
            cos_v_l1[ev_mask] = (x_sub @ c_v_l1).astype(np.float32)
        feats.extend(
            [
                cos_v_l5,
                cos_v_l45,
                cos_v_l1,
                (cos_v_l5 - cos_v_l1).astype(np.float32),
                (cos_v_l45 - cos_v_l1).astype(np.float32),
            ]
        )

        # Global k-NN (centered L2 vectors)
        glob_knn = _dense_cosine_knn(
            x_ev=x_ev_c,
            x_fit=x_fit_c,
            w_fit=w_fit,
            g_fit=g_fit,
            worth_fit=worth_fit,
            ks=_KNN_GLOBAL_KS,
            prior_g=prior_g,
            prior_w=prior_w,
        )
        for k in _KNN_GLOBAL_KS:
            feats.extend([glob_knn[k][0], glob_knn[k][1]])

        # Venue k-NN (centered L2 vectors; fallback to global k-NN at same k if < 3 venue rows in fit)
        glob_fallback = _dense_cosine_knn(
            x_ev=x_ev_c,
            x_fit=x_fit_c,
            w_fit=w_fit,
            g_fit=g_fit,
            worth_fit=worth_fit,
            ks=_KNN_VENUE_KS,
            prior_g=prior_g,
            prior_w=prior_w,
        )
        venue_knn_g = {k: glob_fallback[k][0].copy() for k in _KNN_VENUE_KS}
        venue_knn_w = {k: glob_fallback[k][1].copy() for k in _KNN_VENUE_KS}
        for v in np.unique(venues_ev):
            v_fit_mask = venues_fit == v
            if int(np.sum(v_fit_mask)) < 3:
                continue
            ev_mask = venues_ev == v
            v_res = _dense_cosine_knn(
                x_ev=x_ev_c[ev_mask],
                x_fit=x_fit_c[v_fit_mask],
                w_fit=w_fit[v_fit_mask],
                g_fit=g_fit[v_fit_mask],
                worth_fit=worth_fit[v_fit_mask],
                ks=_KNN_VENUE_KS,
                prior_g=prior_g,
                prior_w=prior_w,
            )
            for k in _KNN_VENUE_KS:
                venue_knn_g[k][ev_mask] = v_res[k][0]
                venue_knn_w[k][ev_mask] = v_res[k][1]
        for k in _KNN_VENUE_KS:
            feats.extend([venue_knn_g[k], venue_knn_w[k]])

        # Ordinal stack & mu
        ord_stack = np.column_stack([ord_preds[t][b_idx] for t in range(4)]).astype(np.float32)
        ord_stack = np.minimum.accumulate(ord_stack, axis=1)
        ord_mu = (0.25 * ord_stack.sum(axis=1)).astype(np.float32)

        r_lo = ridge_lo_preds[b_idx]
        feats.extend(
            [
                r_lo,
                ridge_hi_preds[b_idx],
                ord_stack[:, 0],
                ord_stack[:, 1],
                ord_stack[:, 2],
                ord_stack[:, 3],
                ord_mu,
                svc_preds[b_idx],
                svr_preds[b_idx],
            ]
        )

        consensus_inputs["ridge_lo_gain"].append(r_lo)
        consensus_inputs["ord_gt1"].append(ord_stack[:, 0])
        consensus_inputs["ord_mu"].append(ord_mu)
        consensus_inputs["knn15_gain"].append(glob_knn[15][0])
        consensus_inputs["knn15_worth"].append(glob_knn[15][1])
        consensus_inputs["cos_L5_minus_L1"].append(cos_g_diff_5_1)

        batch_outputs.append(np.column_stack(feats).astype(np.float32))

    return batch_outputs, col_names, consensus_inputs


def compute_scientific_embeddings_oof_block(
    fit_idx: np.ndarray,
    fit_weights: np.ndarray,
    eval_idx_batches: list[np.ndarray],
    is_test_batch: list[bool],
    ctx: dict[str, Any],
) -> tuple[list[np.ndarray], list[str]]:
    """Compute leak-free OOF centroids, cosine k-NN, linear probes, and cross-encoder consensus."""
    fit_idx_arr = np.asarray(fit_idx, dtype=np.int64)
    w_fit = np.asarray(fit_weights, dtype=np.float64)
    y_all = ctx["y_all"]
    g_all = ctx.get("g_train_all")
    if g_all is None:
        g_all = (y_all.astype(np.float64) - 1.0) / 4.0
    wo_all = ctx.get("wo_train_all")
    if wo_all is None:
        wo_all = (y_all > 1).astype(np.float64)

    y_fit = y_all[fit_idx_arr]
    g_fit = g_all[fit_idx_arr]
    worth_fit = wo_all[fit_idx_arr]
    venues_tr_all = ctx["venues_tr_all"]
    venues_te_all = ctx["venues_te_all"]
    venues_fit = venues_tr_all[fit_idx_arr]
    seed = int(ctx.get("seed", 42))

    n_batches = len(eval_idx_batches)
    per_batch_mats: list[list[np.ndarray]] = [[] for _ in range(n_batches)]
    all_col_names: list[str] = []
    cons_collect: dict[str, list[list[np.ndarray]]] = {
        "ridge_lo_gain": [[] for _ in range(n_batches)],
        "ord_gt1": [[] for _ in range(n_batches)],
        "ord_mu": [[] for _ in range(n_batches)],
        "knn15_gain": [[] for _ in range(n_batches)],
        "knn15_worth": [[] for _ in range(n_batches)],
        "cos_L5_minus_L1": [[] for _ in range(n_batches)],
    }

    for emb_name in _ENCODER_ORDER:
        x_tr_full = ctx["embeddings"][emb_name]["tr"]
        x_te_full = ctx["embeddings"][emb_name]["te"]
        eval_batches: list[tuple[np.ndarray, np.ndarray]] = []
        for ev_idx, is_te in zip(eval_idx_batches, is_test_batch):
            if is_te:
                eval_batches.append((x_te_full, venues_te_all))
            else:
                ev_i = np.asarray(ev_idx, dtype=np.int64)
                eval_batches.append((x_tr_full[ev_i], venues_tr_all[ev_i]))

        b_mats, cols, c_inp = _compute_single_encoder_oof(
            emb_name=emb_name,
            x_fit=x_tr_full[fit_idx_arr],
            w_fit=w_fit,
            y_fit=y_fit,
            g_fit=g_fit,
            worth_fit=worth_fit,
            venues_fit=venues_fit,
            eval_batches=eval_batches,
            seed=seed,
        )
        all_col_names.extend(cols)
        for b_idx in range(n_batches):
            per_batch_mats[b_idx].append(b_mats[b_idx])
            for key in cons_collect:
                cons_collect[key][b_idx].append(c_inp[key][b_idx])

    cons_keys = (
        "ridge_lo_gain",
        "ord_gt1",
        "ord_mu",
        "knn15_gain",
        "knn15_worth",
        "cos_L5_minus_L1",
    )
    for key in cons_keys:
        all_col_names.extend([f"oof_emb_cons_{key}_mean", f"oof_emb_cons_{key}_std"])

    outputs: list[np.ndarray] = []
    for b_idx in range(n_batches):
        cons_cols: list[np.ndarray] = []
        for key in cons_keys:
            stacked = np.column_stack(cons_collect[key][b_idx]).astype(np.float32)
            cons_cols.append(np.mean(stacked, axis=1).astype(np.float32))
            cons_cols.append(np.std(stacked, axis=1).astype(np.float32))
        cons_mat = np.column_stack(cons_cols).astype(np.float32)
        mat = np.hstack(per_batch_mats[b_idx] + [cons_mat]).astype(np.float32)
        mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        outputs.append(mat)

    return outputs, all_col_names


def _cli_main() -> None:
    """CLI entry point to extract, cache, and verify Session 3 or Session 5 scientific embeddings."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Extract and cache scientific embeddings.")
    parser.add_argument("--config", default="configs/session3.yaml")
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--session5", action="store_true", help="Run Session 5 Dual-View embeddings.")
    parser.add_argument("--ablation", action="store_true", help="Also run Session 5 dual-view OOF ablation.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    profile = detect_hardware_profile(force_cpu=args.force_cpu)
    train_raw, test_raw, _ = load_raw_datasets(cfg)
    train_df = clean_dataframe(train_raw, is_train=True, id_threshold=cfg.id_threshold)
    test_df = clean_dataframe(test_raw, is_train=False, id_threshold=cfg.id_threshold)

    if args.session5 or "session5" in str(args.config).lower():
        embeddings, manifest = build_or_load_session5_dual_view_embeddings(
            cfg=cfg,
            profile=profile,
            train_df=train_df,
            test_df=test_df,
            force_rebuild=args.force_rebuild,
            config_path=args.config,
        )
        print("Session 5 Dual-View encoders:", list(embeddings.keys()))
        print("Manifest:", json.dumps(manifest, indent=2))
        if args.ablation:
            ablation = run_dual_view_ablation(
                cfg=cfg,
                profile=profile,
                train_df=train_df,
                test_df=test_df,
                config_path=args.config,
            )
            print("Dual-View Ablation summary:", json.dumps(ablation["summary"], indent=2))
        return

    unlab_tr, unlab_te, ctx = prepare_scientific_embeddings_context(
        train_df=train_df,
        test_df=test_df,
        cfg=cfg,
        profile=profile,
        force_rebuild_embeddings=args.force_rebuild,
    )
    print(f"Unlabeled embedding features: train={unlab_tr.shape}, test={unlab_te.shape}")
    print("Manifest:", json.dumps(ctx["manifest"], indent=2))


# ---------------------------------------------------------------------------
# Session 5: Dual-View Anti-Dilution Embeddings + Multi-Prototype OOF Engine
# ---------------------------------------------------------------------------

_S5_DEFAULT_POOLING: dict[str, str] = {
    "specter2": "cls",
    "bge_large": "cls",
    "e5_large_v2": "mean",
}


def load_session5_dual_view_settings(
    cfg: ProjectConfig | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load Session 5 YAML configuration and ``dual_view_embeddings`` section without hardcoding."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    if config_path is None:
        yaml_path = root / "configs" / "session5.yaml"
    else:
        p = Path(config_path)
        yaml_path = p if p.is_absolute() else (root / p)

    if not yaml_path.exists():
        raise FileNotFoundError(f"Session 5 config YAML not found: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in {yaml_path}, got {type(raw)}")

    dv_cfg = dict(raw.get("dual_view_embeddings", {}) or {})
    if not dv_cfg:
        raise KeyError(f"Missing 'dual_view_embeddings' section in {yaml_path}")

    encoders_raw = dict(dv_cfg.get("encoders", {}) or {})
    if not encoders_raw:
        raise KeyError(f"Missing 'dual_view_embeddings.encoders' in {yaml_path}")

    encoders = {str(k): str(v) for k, v in encoders_raw.items()}
    encoder_order = [k for k in encoders if not k.endswith("_adapter")]
    views = [str(v) for v in dv_cfg["views"]]

    paths_cfg = dict(raw.get("paths", {}) or {})

    def _res(key: str, default: str) -> Path:
        val = raw.get(key, paths_cfg.get(key, default))
        p = Path(str(val))
        return p if p.is_absolute() else (root / p)

    cv_cfg = dict(raw.get("cv", {}) or {})
    return {
        "raw": raw,
        "yaml_path": yaml_path,
        "artifacts_s1_dir": _res("artifacts_dir", "artifacts/session1"),
        "artifacts_s5_dir": _res("artifacts_s5_dir", "artifacts/session5"),
        "embeddings_s5_dir": _res("embeddings_s5_dir", "artifacts/session5/embeddings"),
        "external_enrichment_path": _res(
            "external_enrichment_path", "data/external/scholarly_enrichment.parquet"
        ),
        "encoders": encoders,
        "encoder_order": encoder_order,
        "views": views,
        "max_length_by_view": {
            "view_t": int(dv_cfg["max_length_view_t"]),
            "view_f": int(dv_cfg["max_length_view_f"]),
        },
        "fold_center_all": bool(dv_cfg["fold_center_all"]),
        "prototype_k_l5": int(dv_cfg["prototype_k_l5"]),
        "prototype_k_l1": int(dv_cfg["prototype_k_l1"]),
        "top_m_proto": int(dv_cfg["top_m_proto"]),
        "ridge_alphas": [float(a) for a in dv_cfg["ridge_alphas"]],
        "logreg_c": float(dv_cfg["logreg_c"]),
        "w_lt713": float(raw.get("w_lt713", cv_cfg.get("w_lt713", 0.75))),
        "dup_weight": float(raw.get("dup_weight", cv_cfg.get("dup_weight", 0.5))),
        "n_splits": int(cv_cfg.get("n_splits", 5)),
        "n_repeats": int(cv_cfg.get("n_repeats", 5)),
        "n_sim_trials": int(cv_cfg.get("n_sim_trials", 1000)),
        "target_eval_n": int(cv_cfg.get("target_eval_n", 298)),
    }


def _merge_top_k_authors(raw_auths: Any, rec_json: Any, max_authors: int = 6) -> list[str]:
    """Merge raw canonical authors and recovered JSON authors, preserving order up to max_authors."""
    seen: set[str] = set()
    merged: list[str] = []

    if isinstance(raw_auths, (list, tuple, np.ndarray)):
        for a in raw_auths:
            s = str(a).strip()
            if s and s not in seen:
                seen.add(s)
                merged.append(s)

    rec_items: list[Any] = []
    if rec_json is not None and not (isinstance(rec_json, float) and np.isnan(rec_json)):
        s_json = str(rec_json).strip()
        if s_json:
            try:
                parsed = json.loads(s_json)
                if isinstance(parsed, list):
                    rec_items = parsed
            except Exception:
                rec_items = []

    for item in rec_items:
        canon = canonicalize_author(str(item))
        if canon and canon not in seen:
            seen.add(canon)
            merged.append(canon)
        if len(merged) >= max_authors:
            break

    return merged[:max_authors]


def _parse_topics_topk(raw_json: Any, k: int = 6) -> str:
    """Parse JSON list of topic strings into a compact top-k comma-separated string."""
    if raw_json is None or (isinstance(raw_json, float) and np.isnan(raw_json)):
        return "none"
    s = str(raw_json).strip()
    if not s:
        return "none"
    try:
        items = json.loads(s)
        if isinstance(items, list):
            cleaned = [str(x).strip() for x in items if str(x).strip()][:k]
            return ", ".join(cleaned) if cleaned else "none"
    except Exception:
        pass
    return "none"


def _clip_tldr_short(tldr: str, max_chars: int = 280) -> str:
    """Compact TLDR string cleanly at word boundary without exceeding max_chars."""
    s = " ".join(tldr.split()).strip()
    if len(s) <= max_chars:
        return s
    clipped = s[:max_chars].rsplit(" ", 1)[0].strip()
    return clipped if clipped else s[:max_chars].strip()


def build_dual_view_texts(
    df: pd.DataFrame,
    doi_df: pd.DataFrame | None,
    enr_df: pd.DataFrame | None,
    view: str,
    encoder_name: str,
    sep_token: str = " [SEP] ",
) -> list[str]:
    """Construct dual-view deterministic text inputs for Session 5 encoders.

    - ``view == "view_t"`` (Anti-Dilution Compact):
      ``Venue: {venue} ({year}), {sub_venue}. Authors: {authors_or_missing}. Title: {clean_title}``
      plus ``. TLDR: {tldr_short}`` ONLY if ``tldr`` is non-empty (never full abstract!).
    - ``view == "view_f"`` (Full Scientific Context):
      * ``specter2``: ``{clean_title}{sep_token}{abstract_or_tldr}``
      * ``bge_large`` / ``e5_large_v2``:
        ``Venue: {venue} ({year}) | Sub-venue: {sub_venue}. Topics: {topics}. Title: {clean_title}. Abstract: {abstract_or_tldr}``
    For ``e5_large_v2``, prepends ``"passage: "`` to every text.
    """
    n_rows = len(df)
    if view not in {"view_t", "view_f"}:
        raise ValueError(f"Unsupported dual-view name '{view}'; expected 'view_t' or 'view_f'.")

    if "clean_title" in df.columns:
        titles = df["clean_title"].fillna("").astype(str).map(clean_text).tolist()
    elif "title" in df.columns:
        titles = df["title"].fillna("").astype(str).map(clean_text).tolist()
    else:
        titles = [""] * n_rows

    venues = (
        df["venue"].fillna("").astype(str).str.strip().tolist()
        if "venue" in df.columns
        else [""] * n_rows
    )
    years = (
        pd.to_numeric(df["year"], errors="coerce").fillna(0).astype(int).tolist()
        if "year" in df.columns
        else [0] * n_rows
    )

    if doi_df is not None and "sub_venue" in doi_df.columns:
        sub_venues = doi_df["sub_venue"].fillna("unknown").astype(str).str.strip().tolist()
    else:
        sub_venues = [f"{v}_main" if v else "unknown" for v in venues]

    if "is_author_missing" in df.columns:
        miss_flags = pd.to_numeric(df["is_author_missing"], errors="coerce").fillna(0).astype(int).tolist()
    elif "authors" in df.columns:
        raw_a = df["authors"].fillna("").astype(str).str.strip()
        miss_flags = (raw_a == "").astype(int).tolist()
    else:
        miss_flags = [1] * n_rows

    if "canonical_authors" in df.columns:
        raw_canon_lists = df["canonical_authors"].tolist()
    elif "authors" in df.columns:
        raw_canon_lists = df["authors"].map(parse_authors_column).tolist()
    else:
        raw_canon_lists = [[] for _ in range(n_rows)]

    if enr_df is not None:
        abstracts = (
            enr_df["abstract"].fillna("").astype(str).str.strip().tolist()
            if "abstract" in enr_df.columns
            else [""] * n_rows
        )
        tldrs = (
            enr_df["tldr"].fillna("").astype(str).str.strip().tolist()
            if "tldr" in enr_df.columns
            else [""] * n_rows
        )
        topics_raw = (
            enr_df["topics_json"].tolist()
            if "topics_json" in enr_df.columns
            else ["[]"] * n_rows
        )
        rec_auth_raw = (
            enr_df["recovered_authors_json"].tolist()
            if "recovered_authors_json" in enr_df.columns
            else ["[]"] * n_rows
        )
    else:
        abstracts = [""] * n_rows
        tldrs = [""] * n_rows
        topics_raw = ["[]"] * n_rows
        rec_auth_raw = ["[]"] * n_rows

    texts: list[str] = []
    for title, venue, yr, sv, miss, raw_auths, rec_json, abs_s, tldr_s, top_raw in zip(
        titles,
        venues,
        years,
        sub_venues,
        miss_flags,
        raw_canon_lists,
        rec_auth_raw,
        abstracts,
        tldrs,
        topics_raw,
    ):
        clean_t = title.strip()
        v_str = venue if venue else "unknown"
        sv_str = sv if sv else "unknown"

        if view == "view_t":
            top6 = _merge_top_k_authors(raw_auths, rec_json, max_authors=6)
            if top6:
                auth_str = ", ".join(top6) + (" (raw_missing)" if int(miss) == 1 else "")
            else:
                auth_str = "missing (raw_missing)" if int(miss) == 1 else "unknown"

            text = f"Venue: {v_str} ({yr}), {sv_str}. Authors: {auth_str}. Title: {clean_t}"
            if tldr_s:
                tldr_short = _clip_tldr_short(tldr_s)
                if tldr_short:
                    text = f"{text}. TLDR: {tldr_short}"
        else:
            abs_or_tldr = abs_s if abs_s else tldr_s
            if encoder_name == "specter2":
                if clean_t and abs_or_tldr:
                    text = f"{clean_t}{sep_token}{abs_or_tldr}"
                else:
                    text = clean_t if clean_t else abs_or_tldr
            elif encoder_name in {"bge_large", "e5_large_v2"}:
                topics_str = _parse_topics_topk(top_raw, k=6)
                text = (
                    f"Venue: {v_str} ({yr}) | Sub-venue: {sv_str}. Topics: {topics_str}. "
                    f"Title: {clean_t}. Abstract: {abs_or_tldr}"
                )
            else:
                raise ValueError(f"Unsupported encoder '{encoder_name}' for dual-view texts.")

        if encoder_name == "e5_large_v2":
            text = f"passage: {text}"
        texts.append(text)

    return texts


def _resolve_session5_inputs(
    cfg: ProjectConfig,
    s5: dict[str, Any],
    train_df: pd.DataFrame | None,
    test_df: pd.DataFrame | None,
    doi_train_df: pd.DataFrame | None,
    doi_test_df: pd.DataFrame | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load cleaned train/test and DOI forensic frames without redundant recomputation."""
    s1_dir = Path(getattr(cfg, "artifacts_dir", s5["artifacts_s1_dir"]))
    id_thresh = int(getattr(cfg, "id_threshold", 713))

    if train_df is None:
        p_tr = s1_dir / "train_clean.parquet"
        if p_tr.exists():
            train_df = pd.read_parquet(p_tr)
        else:
            raw_tr, _, _ = load_raw_datasets(cfg)
            train_df = clean_dataframe(raw_tr, is_train=True, id_threshold=id_thresh)

    if test_df is None:
        p_te = s1_dir / "test_clean.parquet"
        if p_te.exists():
            test_df = pd.read_parquet(p_te)
        else:
            _, raw_te, _ = load_raw_datasets(cfg)
            test_df = clean_dataframe(raw_te, is_train=False, id_threshold=id_thresh)

    if doi_train_df is None or doi_test_df is None:
        p_dtr = s1_dir / "doi_forensics_train.parquet"
        p_dte = s1_dir / "doi_forensics_test.parquet"
        if p_dtr.exists() and p_dte.exists():
            doi_train_df = pd.read_parquet(p_dtr) if doi_train_df is None else doi_train_df
            doi_test_df = pd.read_parquet(p_dte) if doi_test_df is None else doi_test_df
        else:
            dtr, dte = build_doi_forensic_features(train_df, test_df, cfg)
            doi_train_df = dtr if doi_train_df is None else doi_train_df
            doi_test_df = dte if doi_test_df is None else doi_test_df

    return train_df, test_df, doi_train_df, doi_test_df


def _encode_dual_view_with_hf(
    encoder_name: str,
    view: str,
    model_id: str,
    pooling: str,
    max_length: int,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame,
    doi_test_df: pd.DataFrame,
    enr_tr: pd.DataFrame,
    enr_te: pd.DataFrame,
    profile: RuntimeProfile,
    adapter_id: str | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run local HF encoder inference for one (encoder, view) pair using bfloat16/TF32 on GPU."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    use_cuda = bool(profile.use_gpu and profile.device == "cuda" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")
    torch_dtype = torch.bfloat16 if (use_cuda and profile.embedding_dtype == "bfloat16") else torch.float32
    batch_size = max(1, int(profile.embedding_batch_size))

    tf32_enabled = False
    t0 = time.perf_counter()
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
        tf32_enabled = True
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    sep_token = f" {tokenizer.sep_token} " if tokenizer.sep_token else " [SEP] "

    adapter_used = False
    model = None
    if encoder_name == "specter2" and adapter_id and importlib.util.find_spec("adapters") is not None:
        try:
            import adapters  # type: ignore[import-not-found]

            base_model = AutoModel.from_pretrained(model_id, dtype=torch_dtype)
            adapters.init(base_model)
            base_model.load_adapter(adapter_id, source="hf", load_as="proximity", set_active=True)
            model = base_model
            adapter_used = True
        except Exception as exc:
            _LOGGER.info(
                "Optional adapters unavailable/incompatible for %s (%s); using %s directly.",
                encoder_name,
                exc,
                model_id,
            )
            model = None

    if model is None:
        model = AutoModel.from_pretrained(model_id, dtype=torch_dtype)

    model.to(device)
    model.eval()
    hidden_dim = int(getattr(model.config, "hidden_size", 768))

    texts_tr = build_dual_view_texts(
        df=train_df,
        doi_df=doi_train_df,
        enr_df=enr_tr,
        view=view,
        encoder_name=encoder_name,
        sep_token=sep_token,
    )
    texts_te = build_dual_view_texts(
        df=test_df,
        doi_df=doi_test_df,
        enr_df=enr_te,
        view=view,
        encoder_name=encoder_name,
        sep_token=sep_token,
    )

    def _encode_list(texts: list[str]) -> np.ndarray:
        chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch_texts = texts[start : start + batch_size]
                encoded = tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                    return_token_type_ids=False,
                )
                encoded = {k: v.to(device) for k, v in encoded.items()}
                outputs = model(**encoded)
                hidden = outputs.last_hidden_state
                if pooling == "cls":
                    pooled = hidden[:, 0, :].float()
                elif pooling == "mean":
                    mask = encoded["attention_mask"].unsqueeze(-1).float()
                    summed = (hidden.float() * mask).sum(dim=1)
                    counts = mask.sum(dim=1).clamp(min=1e-9)
                    pooled = summed / counts
                else:
                    raise ValueError(f"Unsupported pooling '{pooling}'")
                normed = F.normalize(pooled, p=2, dim=-1, eps=1e-12)
                chunks.append(normed.cpu().numpy().astype(np.float32))
        if not chunks:
            return np.zeros((0, hidden_dim), dtype=np.float32)
        return np.vstack(chunks).astype(np.float32)

    x_tr = _l2_normalize_rows(_encode_list(texts_tr))
    x_te = _l2_normalize_rows(_encode_list(texts_te))

    if use_cuda:
        torch.cuda.synchronize(device)
        peak_vram_mb = round(float(torch.cuda.max_memory_allocated(device)) / (1024**2), 2)
    else:
        peak_vram_mb = 0.0

    wall_seconds = round(time.perf_counter() - t0, 3)
    meta = {
        "encoder": encoder_name,
        "view": view,
        "model_id": model_id,
        "pooling": pooling,
        "dim": int(x_tr.shape[1]),
        "n_train": int(x_tr.shape[0]),
        "n_test": int(x_te.shape[0]),
        "wall_seconds": wall_seconds,
        "peak_vram_mb": peak_vram_mb,
        "adapter_used": bool(adapter_used),
        "dtype": "bfloat16" if torch_dtype == torch.bfloat16 else "float32",
        "tf32": bool(tf32_enabled),
        "device": str(device),
        "max_length": int(max_length),
    }

    del model, tokenizer
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    return x_tr, x_te, meta


def build_or_load_session5_dual_view_embeddings(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    doi_train_df: pd.DataFrame | None = None,
    doi_test_df: pd.DataFrame | None = None,
    enrichment_df: pd.DataFrame | None = None,
    force_rebuild: bool = False,
    config_path: str | Path | None = None,
) -> tuple[dict[str, dict[str, dict[str, np.ndarray]]], dict[str, Any]]:
    """Build or load the 6 L2-normalized float32 dual-view embedding caches for Session 5."""
    if cfg is None:
        cfg = load_config(config_path or "configs/session5.yaml")
    active_profile = profile or detect_hardware_profile()
    s5 = load_session5_dual_view_settings(cfg, config_path=config_path)

    emb_dir: Path = s5["embeddings_s5_dir"]
    emb_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = emb_dir / "manifest.json"

    train_df, test_df, doi_train_df, doi_test_df = _resolve_session5_inputs(
        cfg=cfg,
        s5=s5,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
    )
    train_ids = train_df["id"].to_numpy(dtype=np.int64)
    test_ids = test_df["id"].to_numpy(dtype=np.int64)

    existing_manifest: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            existing_manifest = {}

    embeddings: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    manifest_entries: dict[str, Any] = dict(existing_manifest.get("embeddings", {}) or {})
    enr_tr: pd.DataFrame | None = None
    enr_te: pd.DataFrame | None = None
    manifest_dirty = False

    offline_env = os.environ.get("HF_HUB_OFFLINE", "").strip() == "1"

    for enc_name in s5["encoder_order"]:
        embeddings[enc_name] = {}
        model_id = s5["encoders"][enc_name]
        pooling = _S5_DEFAULT_POOLING.get(enc_name, "cls")
        adapter_id = s5["encoders"].get(f"{enc_name}_adapter") if enc_name == "specter2" else None

        for view in s5["views"]:
            cache_key = f"{enc_name}__{view}"
            npz_path = emb_dir / f"{cache_key}.npz"
            max_len = int(s5["max_length_by_view"][view])

            prefer_cache = (not force_rebuild) or bool(active_profile.offline_cache_first) or (
                offline_env and not active_profile.use_gpu
            )
            if prefer_cache and npz_path.exists():
                cached = _load_cached_npz(npz_path, train_ids, test_ids)
                if cached is not None:
                    embeddings[enc_name][view] = {"tr": cached[0], "te": cached[1]}
                    _LOGGER.info("Loaded cached Session 5 %s embeddings from %s", cache_key, npz_path)
                    continue

            if enr_tr is None or enr_te is None:
                if enrichment_df is None:
                    enr_path: Path = s5["external_enrichment_path"]
                    if not enr_path.exists():
                        raise FileNotFoundError(
                            f"Scholarly enrichment parquet not found at {enr_path}"
                        )
                    enrichment_df = pd.read_parquet(enr_path)
                enr_tr, enr_te = _align_enrichment_split(train_df, test_df, enrichment_df)

            set_global_determinism(
                seed=int(getattr(cfg, "seed", 42)),
                use_gpu=bool(active_profile.use_gpu),
            )
            x_tr, x_te, meta = _encode_dual_view_with_hf(
                encoder_name=enc_name,
                view=view,
                model_id=model_id,
                pooling=pooling,
                max_length=max_len,
                train_df=train_df,
                test_df=test_df,
                doi_train_df=doi_train_df,
                doi_test_df=doi_test_df,
                enr_tr=enr_tr,
                enr_te=enr_te,
                profile=active_profile,
                adapter_id=adapter_id,
            )
            np.savez_compressed(
                npz_path,
                X_train=x_tr,
                X_test=x_te,
                train_ids=train_ids,
                test_ids=test_ids,
            )
            meta["npz_file"] = npz_path.name
            embeddings[enc_name][view] = {"tr": x_tr, "te": x_te}
            manifest_entries[cache_key] = meta
            manifest_dirty = True
            _LOGGER.info(
                "Extracted & cached %s (%s, len=%d): train=%s test=%s wall=%.2fs vram=%.1fMB",
                cache_key,
                model_id,
                max_len,
                x_tr.shape,
                x_te.shape,
                meta["wall_seconds"],
                meta["peak_vram_mb"],
            )

    manifest = {
        "embeddings": manifest_entries,
        "encoders": s5["encoder_order"],
        "views": s5["views"],
        "max_length_by_view": s5["max_length_by_view"],
        "profile_device": active_profile.device,
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
    }
    if manifest_dirty or not manifest_path.exists():
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return embeddings, manifest


def fold_weighted_center_embeddings(
    x_fit: np.ndarray,
    fit_weights: np.ndarray,
    eval_arrays: list[np.ndarray],
    center: bool = True,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Compute fold-internal weighted mean mu_fit on x_fit ONLY, subtract, and L2-normalize."""
    n_fit, n_dim = x_fit.shape
    if not center or n_fit == 0:
        mu_fit = np.zeros((1, n_dim), dtype=np.float32)
        return (
            _l2_normalize_rows(x_fit),
            [_l2_normalize_rows(ev) for ev in eval_arrays],
            mu_fit,
        )

    w_safe = np.maximum(np.asarray(fit_weights, dtype=np.float64), 0.0)
    w_sum = float(w_safe.sum())
    if w_sum > 0.0:
        mu_fit = (
            (w_safe[:, None] * x_fit.astype(np.float64)).sum(axis=0, keepdims=True) / w_sum
        ).astype(np.float32)
    else:
        mu_fit = np.mean(x_fit, axis=0, keepdims=True).astype(np.float32)

    x_fit_c = _l2_normalize_rows(x_fit - mu_fit)
    eval_c = [_l2_normalize_rows(ev - mu_fit) for ev in eval_arrays]
    return x_fit_c, eval_c, mu_fit


def _fit_class_prototypes(
    x_cls: np.ndarray,
    w_cls: np.ndarray,
    n_clusters: int,
    seed: int,
) -> np.ndarray:
    """Fit L2-normalized KMeans class prototypes inside fit_idx ONLY."""
    n_samples, n_dims = x_cls.shape
    if n_samples == 0:
        return np.zeros((1, n_dims), dtype=np.float32)

    w_safe = np.maximum(np.asarray(w_cls, dtype=np.float64), 0.0)
    if float(w_safe.sum()) <= 0.0:
        w_safe = np.ones(n_samples, dtype=np.float64)

    n_unique = int(np.unique(np.round(x_cls, 6), axis=0).shape[0])
    k_eff = min(int(n_clusters), n_samples, max(1, n_unique))
    if k_eff <= 1:
        centroid = (w_safe @ x_cls.astype(np.float64)) / float(w_safe.sum())
        return _l2_normalize_rows(centroid[None, :].astype(np.float32))

    km = KMeans(n_clusters=k_eff, random_state=seed, n_init=10)
    km.fit(x_cls, sample_weight=w_safe)
    return _l2_normalize_rows(km.cluster_centers_.astype(np.float32))


def _compute_prototype_similarity_features(
    x_ev: np.ndarray,
    protos_l5: np.ndarray,
    protos_l1: np.ndarray,
    top_m: int,
) -> list[np.ndarray]:
    """Compute max and top-m mean contrastive prototype similarity features for one batch."""
    n_ev = x_ev.shape[0]
    if n_ev == 0:
        empty = np.empty(0, dtype=np.float32)
        return [empty.copy() for _ in range(6)]

    sims_l5 = (x_ev @ protos_l5.T).astype(np.float32)
    sims_l1 = (x_ev @ protos_l1.T).astype(np.float32)

    max_l5 = sims_l5.max(axis=1).astype(np.float32)
    max_l1 = sims_l1.max(axis=1).astype(np.float32)
    diff_max = (max_l5 - max_l1).astype(np.float32)

    m5 = max(1, min(int(top_m), sims_l5.shape[1]))
    m1 = max(1, min(int(top_m), sims_l1.shape[1]))
    topm_l5 = np.sort(sims_l5, axis=1)[:, -m5:].mean(axis=1).astype(np.float32)
    topm_l1 = np.sort(sims_l1, axis=1)[:, -m1:].mean(axis=1).astype(np.float32)
    diff_topm = (topm_l5 - topm_l1).astype(np.float32)

    return [max_l5, max_l1, diff_max, topm_l5, topm_l1, diff_topm]


def _compute_single_rep_oof_features(
    prefix: str,
    x_fit: np.ndarray,
    w_fit: np.ndarray,
    y_fit: np.ndarray,
    g_fit: np.ndarray,
    eval_arrays: list[np.ndarray],
    proto_k_l5: int,
    proto_k_l1: int,
    top_m_proto: int,
    ridge_alphas: list[float],
    logreg_c: float,
    seed: int,
) -> tuple[list[np.ndarray], list[str], dict[str, list[np.ndarray]]]:
    """Fit multi-prototype contrastive similarities, Ridge, and LogisticRegression probes."""
    mask_l5 = y_fit == 5
    mask_l1 = y_fit == 1
    protos_l5 = _fit_class_prototypes(x_fit[mask_l5], w_fit[mask_l5], proto_k_l5, seed=seed)
    protos_l1 = _fit_class_prototypes(x_fit[mask_l1], w_fit[mask_l1], proto_k_l1, seed=seed)

    ridge_preds_by_alpha: list[list[np.ndarray]] = []
    for alpha in ridge_alphas:
        reg = Ridge(alpha=float(alpha), random_state=seed)
        reg.fit(x_fit, g_fit, sample_weight=w_fit)
        ridge_preds_by_alpha.append(
            [
                reg.predict(x_ev).astype(np.float32) if x_ev.shape[0] > 0 else np.empty(0, dtype=np.float32)
                for x_ev in eval_arrays
            ]
        )

    ord_preds: list[list[np.ndarray]] = []
    for k_thresh in (1, 2, 3, 4):
        y_ord = (y_fit > k_thresh).astype(np.int32)
        non_empty = [x for x in eval_arrays if x.shape[0] > 0]
        if non_empty:
            preds_ne = _safe_fit_predict_logreg_dense(
                x_fit, y_ord, w_fit, non_empty, c_val=float(logreg_c), seed=seed
            )
        else:
            preds_ne = []
        it = iter(preds_ne)
        ord_preds.append(
            [next(it) if x.shape[0] > 0 else np.empty(0, dtype=np.float32) for x in eval_arrays]
        )

    y_l5_bin = (y_fit == 5).astype(np.int32)
    non_empty_ev = [x for x in eval_arrays if x.shape[0] > 0]
    if non_empty_ev:
        l5_preds_ne = _safe_fit_predict_logreg_dense(
            x_fit, y_l5_bin, w_fit, non_empty_ev, c_val=float(logreg_c), seed=seed
        )
    else:
        l5_preds_ne = []
    l5_it = iter(l5_preds_ne)
    l5_preds = [next(l5_it) if x.shape[0] > 0 else np.empty(0, dtype=np.float32) for x in eval_arrays]

    col_names: list[str] = [
        f"{prefix}_max_sim_proto_L5",
        f"{prefix}_max_sim_proto_L1",
        f"{prefix}_diff_proto_L5_L1",
        f"{prefix}_top{top_m_proto}mean_sim_L5",
        f"{prefix}_top{top_m_proto}mean_sim_L1",
        f"{prefix}_diff_top{top_m_proto}_L5_L1",
    ]
    for alpha in ridge_alphas:
        col_names.append(f"{prefix}_ridge_a{alpha:g}_gain")
    col_names.extend(
        [
            f"{prefix}_logreg_worth",
            f"{prefix}_logreg_l5",
            f"{prefix}_ord_gt1",
            f"{prefix}_ord_gt2",
            f"{prefix}_ord_gt3",
            f"{prefix}_ord_gt4",
            f"{prefix}_ord_mu",
        ]
    )

    summary_signals: dict[str, list[np.ndarray]] = {
        "diff_proto_L5_L1": [],
        "ridge_gain": [],
        "ord_mu": [],
    }
    batch_outputs: list[np.ndarray] = []
    for b_idx, x_ev in enumerate(eval_arrays):
        proto_feats = _compute_prototype_similarity_features(
            x_ev=x_ev,
            protos_l5=protos_l5,
            protos_l1=protos_l1,
            top_m=top_m_proto,
        )
        ridge_feats = [rp[b_idx] for rp in ridge_preds_by_alpha]
        if x_ev.shape[0] > 0:
            raw_worth = ord_preds[0][b_idx]
            ord_stack = np.column_stack([ord_preds[t][b_idx] for t in range(4)]).astype(np.float32)
            ord_stack = np.minimum.accumulate(ord_stack, axis=1)
            ord_mu = (0.25 * ord_stack.sum(axis=1)).astype(np.float32)
            ord_cols = [ord_stack[:, 0], ord_stack[:, 1], ord_stack[:, 2], ord_stack[:, 3], ord_mu]
        else:
            empty = np.empty(0, dtype=np.float32)
            raw_worth = empty
            ord_mu = empty
            ord_cols = [empty.copy() for _ in range(5)]

        all_cols = proto_feats + ridge_feats + [raw_worth, l5_preds[b_idx]] + ord_cols
        batch_outputs.append(np.column_stack(all_cols).astype(np.float32))

        summary_signals["diff_proto_L5_L1"].append(proto_feats[2])
        summary_signals["ridge_gain"].append(ridge_feats[0] if ridge_feats else ord_mu)
        summary_signals["ord_mu"].append(ord_mu)

    return batch_outputs, col_names, summary_signals


def prepare_dual_view_embeddings_context(
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    doi_train_df: pd.DataFrame | None = None,
    doi_test_df: pd.DataFrame | None = None,
    enrichment_df: pd.DataFrame | None = None,
    force_rebuild_embeddings: bool = False,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build or load Session 5 dual-view embeddings and assemble leak-free OOF context."""
    if cfg is None:
        cfg = load_config(config_path or "configs/session5.yaml")
    s5 = load_session5_dual_view_settings(cfg, config_path=config_path)

    train_df, test_df, doi_train_df, doi_test_df = _resolve_session5_inputs(
        cfg=cfg,
        s5=s5,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
    )
    embeddings, manifest = build_or_load_session5_dual_view_embeddings(
        cfg=cfg,
        profile=profile,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
        enrichment_df=enrichment_df,
        force_rebuild=force_rebuild_embeddings,
        config_path=config_path,
    )

    ctx: dict[str, Any] = {
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "seed": int(getattr(cfg, "seed", 42)),
        "embeddings": embeddings,
        "manifest": manifest,
        "encoders": s5["encoder_order"],
        "views": s5["views"],
        "dual_view_cfg": {
            "fold_center_all": s5["fold_center_all"],
            "prototype_k_l5": s5["prototype_k_l5"],
            "prototype_k_l1": s5["prototype_k_l1"],
            "top_m_proto": s5["top_m_proto"],
            "ridge_alphas": s5["ridge_alphas"],
            "logreg_c": s5["logreg_c"],
        },
    }
    if "Label" in train_df.columns:
        y_all = train_df["Label"].to_numpy(dtype=np.int32)
        ctx["y_all"] = y_all
        ctx["g_train_all"] = (y_all.astype(np.float64) - 1.0) / 4.0
        ctx["wo_train_all"] = (y_all > 1).astype(np.float64)

    return ctx


def compute_dual_view_oof_block(
    fit_idx: np.ndarray,
    fit_weights: np.ndarray,
    eval_idx_batches: list[np.ndarray],
    is_test_batch: list[bool],
    ctx: dict[str, Any],
) -> tuple[list[np.ndarray], list[str]]:
    """Compute strictly fold-centered Session 5 dual-view OOF prototype and linear probe features."""
    fit_idx_arr = np.asarray(fit_idx, dtype=np.int64)
    w_fit = np.asarray(fit_weights, dtype=np.float64)
    y_all = np.asarray(ctx["y_all"], dtype=np.int64)
    g_all = ctx.get("g_train_all")
    if g_all is None:
        g_all = (y_all.astype(np.float64) - 1.0) / 4.0
    else:
        g_all = np.asarray(g_all, dtype=np.float64)

    y_fit = y_all[fit_idx_arr]
    g_fit = g_all[fit_idx_arr]
    seed = int(ctx.get("seed", 42))

    dv_cfg = ctx.get("dual_view_cfg")
    if dv_cfg is None:
        s5_defaults = load_session5_dual_view_settings()
        dv_cfg = {
            "fold_center_all": s5_defaults["fold_center_all"],
            "prototype_k_l5": s5_defaults["prototype_k_l5"],
            "prototype_k_l1": s5_defaults["prototype_k_l1"],
            "top_m_proto": s5_defaults["top_m_proto"],
            "ridge_alphas": s5_defaults["ridge_alphas"],
            "logreg_c": s5_defaults["logreg_c"],
        }
        encoders = ctx.get("encoders", s5_defaults["encoder_order"])
        views = ctx.get("views", s5_defaults["views"])
    else:
        encoders = ctx.get("encoders", list(ctx["embeddings"].keys()))
        views = ctx.get("views", ["view_t", "view_f"])

    do_center = bool(dv_cfg["fold_center_all"])
    proto_k_l5 = int(dv_cfg["prototype_k_l5"])
    proto_k_l1 = int(dv_cfg["prototype_k_l1"])
    top_m_proto = int(dv_cfg["top_m_proto"])
    ridge_alphas = [float(a) for a in dv_cfg["ridge_alphas"]]
    logreg_c = float(dv_cfg["logreg_c"])

    n_batches = len(eval_idx_batches)
    per_batch_mats: list[list[np.ndarray]] = [[] for _ in range(n_batches)]
    all_col_names: list[str] = []
    dual_consensus: dict[str, list[list[np.ndarray]]] = {
        "diff_proto_L5_L1": [[] for _ in range(n_batches)],
        "ridge_gain": [[] for _ in range(n_batches)],
        "ord_mu": [[] for _ in range(n_batches)],
    }

    emb_store = ctx["embeddings"]
    for enc_name in encoders:
        centered_views_fit: list[np.ndarray] = []
        centered_views_evals: list[list[np.ndarray]] = [[] for _ in range(n_batches)]

        for view in views:
            if (enc_name, view) in emb_store:
                mat_dict = emb_store[(enc_name, view)]
            else:
                mat_dict = emb_store[enc_name][view]
            x_tr_full = mat_dict["tr"]
            x_te_full = mat_dict["te"]

            raw_evals: list[np.ndarray] = []
            for ev_idx, is_te in zip(eval_idx_batches, is_test_batch):
                if is_te:
                    ev_i = np.asarray(ev_idx, dtype=np.int64)
                    if len(ev_i) == len(x_te_full) and np.array_equal(
                        ev_i, np.arange(len(x_te_full), dtype=np.int64)
                    ):
                        raw_evals.append(x_te_full)
                    elif len(ev_i) == 0:
                        raw_evals.append(x_te_full[:0])
                    else:
                        raw_evals.append(x_te_full[ev_i])
                else:
                    ev_i = np.asarray(ev_idx, dtype=np.int64)
                    raw_evals.append(x_tr_full[ev_i])

            x_fit_c, eval_c_list, _ = fold_weighted_center_embeddings(
                x_fit=x_tr_full[fit_idx_arr],
                fit_weights=w_fit,
                eval_arrays=raw_evals,
                center=do_center,
            )
            centered_views_fit.append(x_fit_c)
            for b_idx in range(n_batches):
                centered_views_evals[b_idx].append(eval_c_list[b_idx])

            b_mats, cols, _ = _compute_single_rep_oof_features(
                prefix=f"oof_dv_{enc_name}_{view}",
                x_fit=x_fit_c,
                w_fit=w_fit,
                y_fit=y_fit,
                g_fit=g_fit,
                eval_arrays=eval_c_list,
                proto_k_l5=proto_k_l5,
                proto_k_l1=proto_k_l1,
                top_m_proto=top_m_proto,
                ridge_alphas=ridge_alphas,
                logreg_c=logreg_c,
                seed=seed,
            )
            all_col_names.extend(cols)
            for b_idx in range(n_batches):
                per_batch_mats[b_idx].append(b_mats[b_idx])

        # Concatenated dual_view representation on fold-centered L2 embeddings
        if len(centered_views_fit) >= 2:
            x_fit_dual = _l2_normalize_rows(np.hstack(centered_views_fit))
            eval_dual_list = [
                _l2_normalize_rows(np.hstack(centered_views_evals[b_idx]))
                if centered_views_evals[b_idx][0].shape[0] > 0
                else np.empty((0, x_fit_dual.shape[1]), dtype=np.float32)
                for b_idx in range(n_batches)
            ]
            b_mats_d, cols_d, sig_d = _compute_single_rep_oof_features(
                prefix=f"oof_dv_{enc_name}_dual_view",
                x_fit=x_fit_dual,
                w_fit=w_fit,
                y_fit=y_fit,
                g_fit=g_fit,
                eval_arrays=eval_dual_list,
                proto_k_l5=proto_k_l5,
                proto_k_l1=proto_k_l1,
                top_m_proto=top_m_proto,
                ridge_alphas=ridge_alphas,
                logreg_c=logreg_c,
                seed=seed,
            )
            all_col_names.extend(cols_d)
            for b_idx in range(n_batches):
                per_batch_mats[b_idx].append(b_mats_d[b_idx])
                for key in dual_consensus:
                    dual_consensus[key][b_idx].append(sig_d[key][b_idx])

    cons_keys = ("diff_proto_L5_L1", "ridge_gain", "ord_mu")
    has_dual = all(len(dual_consensus[k][0]) > 0 for k in cons_keys) if n_batches > 0 else False
    if has_dual:
        for key in cons_keys:
            all_col_names.extend([f"oof_dv_cons_{key}_mean", f"oof_dv_cons_{key}_std"])

    outputs: list[np.ndarray] = []
    for b_idx in range(n_batches):
        parts = list(per_batch_mats[b_idx])
        if has_dual:
            cons_cols: list[np.ndarray] = []
            for key in cons_keys:
                stacked = np.column_stack(dual_consensus[key][b_idx]).astype(np.float32)
                cons_cols.append(np.mean(stacked, axis=1).astype(np.float32))
                cons_cols.append(np.std(stacked, axis=1).astype(np.float32))
            parts.append(np.column_stack(cons_cols).astype(np.float32))
        mat = np.hstack(parts).astype(np.float32) if parts else np.empty((0, 0), dtype=np.float32)
        mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        outputs.append(mat)

    return outputs, all_col_names


def run_dual_view_ablation(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    doi_train_df: pd.DataFrame | None = None,
    doi_test_df: pd.DataFrame | None = None,
    enrichment_df: pd.DataFrame | None = None,
    config_path: str | Path | None = None,
    output_path: str | Path | None = None,
    n_trials: int | None = None,
) -> dict[str, Any]:
    """Evaluate view_t vs view_f vs dual_view (+ multi-prototype) on Layer-1 & Layer-2 CV."""
    if cfg is None:
        cfg = load_config(config_path or "configs/session5.yaml")
    s5 = load_session5_dual_view_settings(cfg, config_path=config_path)
    train_df, test_df, doi_train_df, doi_test_df = _resolve_session5_inputs(
        cfg=cfg,
        s5=s5,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
    )
    ctx = prepare_dual_view_embeddings_context(
        train_df=train_df,
        test_df=test_df,
        cfg=cfg,
        profile=profile,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
        enrichment_df=enrichment_df,
        force_rebuild_embeddings=False,
        config_path=config_path,
    )

    id_thresh = int(getattr(cfg, "id_threshold", 713))
    seed = int(getattr(cfg, "seed", 42))
    splits_l1 = build_layer1_splits(
        train_df=train_df,
        n_splits=s5["n_splits"],
        n_repeats=1,
        seed=seed,
        w_lt713=s5["w_lt713"],
        id_threshold=id_thresh,
    )
    splits_l2 = build_layer2_author_group_splits(
        train_df=train_df,
        n_splits=s5["n_splits"],
        seed=seed,
        w_lt713=s5["w_lt713"],
        id_threshold=id_thresh,
    )

    dup_groups = build_duplicate_group_ids(train_df)
    dup_weight = float(s5["dup_weight"])
    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    ge_mask = ids_all >= id_thresh
    ge_idx = np.flatnonzero(ge_mask)
    ids_ge = ids_all[ge_mask]
    y_ge = y_all[ge_mask]
    fzm_ge = train_df["is_non_paper_header"].to_numpy(dtype=int)[ge_mask] == 1

    def _build_fold_weights(splits: list[Any]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for sp in splits:
            w = sp.train_weights.astype(np.float64).copy()
            if dup_weight < 1.0:
                counts: dict[int, int] = {}
                for pos, r_idx in enumerate(sp.train_idx.tolist()):
                    gid = int(dup_groups[r_idx])
                    seen_c = counts.get(gid, 0)
                    if seen_c > 0:
                        w[pos] *= dup_weight
                    counts[gid] = seen_c + 1
            out.append(w)
        return out

    logreg_c = float(s5["logreg_c"])
    do_center = bool(s5["fold_center_all"])
    eval_trials = int(n_trials if n_trials is not None else s5["n_sim_trials"])
    emb_store = ctx["embeddings"]

    def _eval_layer(layer_name: str, splits: list[Any]) -> dict[str, Any]:
        fold_weights = _build_fold_weights(splits)

        def _eval_rep(
            rep_name: str,
            x_mats: list[np.ndarray],
            include_proto: bool = False,
            proto_only_block: bool = False,
        ) -> dict[str, Any]:
            oof_probs_sum = np.zeros((len(train_df), 5), dtype=np.float64)
            oof_counts = np.zeros(len(train_df), dtype=np.float64)
            feat_dim = 0

            for sp, w_fit in zip(splits, fold_weights):
                y_fit = y_all[sp.train_idx]
                if proto_only_block:
                    [oof_fit, oof_va], _ = compute_dual_view_oof_block(
                        fit_idx=sp.train_idx,
                        fit_weights=w_fit,
                        eval_idx_batches=[sp.train_idx, sp.val_idx],
                        is_test_batch=[False, False],
                        ctx=ctx,
                    )
                    scaler = StandardScaler()
                    x_fit_rep = scaler.fit_transform(oof_fit).astype(np.float32)
                    x_va_rep = scaler.transform(oof_va).astype(np.float32)
                else:
                    fit_parts: list[np.ndarray] = []
                    va_parts: list[np.ndarray] = []
                    for x_full in x_mats:
                        x_fit_c, [x_va_c], _ = fold_weighted_center_embeddings(
                            x_fit=x_full[sp.train_idx],
                            fit_weights=w_fit,
                            eval_arrays=[x_full[sp.val_idx]],
                            center=do_center,
                        )
                        fit_parts.append(x_fit_c)
                        va_parts.append(x_va_c)

                    x_fit_rep = fit_parts[0] if len(fit_parts) == 1 else _l2_normalize_rows(np.hstack(fit_parts))
                    x_va_rep = va_parts[0] if len(va_parts) == 1 else _l2_normalize_rows(np.hstack(va_parts))

                    if include_proto:
                        # Compute multi-prototype contrastive features strictly inside sp.train_idx
                        proto_fit_list: list[np.ndarray] = []
                        proto_va_list: list[np.ndarray] = []
                        mask_l5 = y_fit == 5
                        mask_l1 = y_fit == 1
                        for x_fit_v, x_va_v in zip(fit_parts, va_parts):
                            pl5 = _fit_class_prototypes(
                                x_fit_v[mask_l5], w_fit[mask_l5], s5["prototype_k_l5"], seed=seed
                            )
                            pl1 = _fit_class_prototypes(
                                x_fit_v[mask_l1], w_fit[mask_l1], s5["prototype_k_l1"], seed=seed
                            )
                            proto_fit_list.extend(
                                _compute_prototype_similarity_features(x_fit_v, pl5, pl1, s5["top_m_proto"])
                            )
                            proto_va_list.extend(
                                _compute_prototype_similarity_features(x_va_v, pl5, pl1, s5["top_m_proto"])
                            )
                        # Also prototypes on concatenated dual_view
                        pl5_d = _fit_class_prototypes(
                            x_fit_rep[mask_l5], w_fit[mask_l5], s5["prototype_k_l5"], seed=seed
                        )
                        pl1_d = _fit_class_prototypes(
                            x_fit_rep[mask_l1], w_fit[mask_l1], s5["prototype_k_l1"], seed=seed
                        )
                        proto_fit_list.extend(
                            _compute_prototype_similarity_features(x_fit_rep, pl5_d, pl1_d, s5["top_m_proto"])
                        )
                        proto_va_list.extend(
                            _compute_prototype_similarity_features(x_va_rep, pl5_d, pl1_d, s5["top_m_proto"])
                        )
                        p_fit_raw = np.column_stack(proto_fit_list).astype(np.float32)
                        p_va_raw = np.column_stack(proto_va_list).astype(np.float32)
                        scaler = StandardScaler()
                        p_fit_l2 = _l2_normalize_rows(scaler.fit_transform(p_fit_raw)) * np.float32(0.35)
                        p_va_l2 = _l2_normalize_rows(scaler.transform(p_va_raw)) * np.float32(0.35)
                        x_fit_rep = _l2_normalize_rows(np.hstack([x_fit_rep, p_fit_l2]))
                        x_va_rep = _l2_normalize_rows(np.hstack([x_va_rep, p_va_l2]))

                feat_dim = int(x_fit_rep.shape[1])
                ord_cols = []
                for k_thresh in (1, 2, 3, 4):
                    y_ord = (y_fit > k_thresh).astype(np.int32)
                    ord_cols.append(
                        _safe_fit_predict_logreg_dense(
                            x_fit_rep, y_ord, w_fit, [x_va_rep], c_val=logreg_c, seed=seed
                        )[0]
                    )
                p_gt = np.column_stack(ord_cols).astype(np.float64)
                probs_va = ordinal_gt_to_probs(p_gt)
                oof_probs_sum[sp.val_idx] += probs_va
                oof_counts[sp.val_idx] += 1.0

            safe_counts = np.maximum(oof_counts[:, None], 1.0)
            oof_probs = oof_probs_sum / safe_counts
            probs_ge = oof_probs[ge_idx]
            p_worth_ge, mu_gain_ge = probs_to_p_worth_and_mu(probs_ge)
            metrics = evaluate_model_predictions(
                ids_ge=ids_ge,
                y_ge=y_ge,
                force_zero_ge=fzm_ge,
                probs=probs_ge,
                p_worth=p_worth_ge,
                mu_gain=mu_gain_ge,
                n_trials=eval_trials,
                seed=seed,
                use_overrides=False,
                target_eval_n=s5["target_eval_n"],
            )
            return {
                "layer": layer_name,
                "representation": rep_name,
                "dim": feat_dim,
                "metrics": metrics,
            }

        layer_res: dict[str, Any] = {}
        for enc_name in s5["encoder_order"]:
            x_t = emb_store[enc_name]["view_t"]["tr"]
            x_f = emb_store[enc_name]["view_f"]["tr"]

            res_t = _eval_rep(f"{enc_name}__view_t", [x_t])
            res_f = _eval_rep(f"{enc_name}__view_f", [x_f])
            res_d = _eval_rep(f"{enc_name}__dual_view", [x_t, x_f])
            res_d["delta_vs_view_f"] = {
                "mean_298": round(res_d["metrics"]["mean_298"] - res_f["metrics"]["mean_298"], 6),
                "p10_298": round(res_d["metrics"]["p10_298"] - res_f["metrics"]["p10_298"], 6),
                "binary_auc": round(res_d["metrics"]["binary_auc"] - res_f["metrics"]["binary_auc"], 6),
                "spearman_rho": round(res_d["metrics"]["spearman_rho"] - res_f["metrics"]["spearman_rho"], 6),
            }
            layer_res[f"{enc_name}__view_t"] = res_t
            layer_res[f"{enc_name}__view_f"] = res_f
            layer_res[f"{enc_name}__dual_view"] = res_d

        all_t_mats = [emb_store[e]["view_t"]["tr"] for e in s5["encoder_order"]]
        all_f_mats = [emb_store[e]["view_f"]["tr"] for e in s5["encoder_order"]]
        all_dual_mats = all_t_mats + all_f_mats

        res_all_t = _eval_rep("all_encoders__view_t", all_t_mats)
        res_all_f = _eval_rep("all_encoders__view_f", all_f_mats)
        res_all_d = _eval_rep("all_encoders__dual_view", all_dual_mats)
        res_all_dp = _eval_rep(
            "all_encoders__dual_view_plus_proto", all_dual_mats, include_proto=True
        )
        res_oof_blk = _eval_rep(
            "dual_view_oof_block_141cols", [], proto_only_block=True
        )

        for key_res in (res_all_d, res_all_dp, res_oof_blk):
            key_res["delta_vs_view_f"] = {
                "mean_298": round(key_res["metrics"]["mean_298"] - res_all_f["metrics"]["mean_298"], 6),
                "p10_298": round(key_res["metrics"]["p10_298"] - res_all_f["metrics"]["p10_298"], 6),
                "binary_auc": round(key_res["metrics"]["binary_auc"] - res_all_f["metrics"]["binary_auc"], 6),
                "spearman_rho": round(key_res["metrics"]["spearman_rho"] - res_all_f["metrics"]["spearman_rho"], 6),
            }

        layer_res["all_encoders__view_t"] = res_all_t
        layer_res["all_encoders__view_f"] = res_all_f
        layer_res["all_encoders__dual_view"] = res_all_d
        layer_res["all_encoders__dual_view_plus_proto"] = res_all_dp
        layer_res["dual_view_oof_block_141cols"] = res_oof_blk
        return layer_res

    l1_results = _eval_layer("layer1_repeat0", splits_l1)
    l2_results = _eval_layer("layer2_author_group", splits_l2)

    def _summarize(layer_res: dict[str, Any]) -> dict[str, Any]:
        return {
            k: {
                "mean_298": round(v["metrics"]["mean_298"], 6),
                "p10_298": round(v["metrics"]["p10_298"], 6),
                "binary_auc": round(v["metrics"]["binary_auc"], 6),
                "spearman_rho": round(v["metrics"]["spearman_rho"], 6),
                "logloss_cal": round(v["metrics"]["logloss_cal"], 6),
            }
            for k, v in layer_res.items()
        }

    payload = {
        "session3_single_view_reference": {
            "mean_298": 0.5941,
            "binary_auc": 0.7576,
            "note": "Session 3 3-encoder single-view baseline reference",
        },
        "config": {
            "encoders": s5["encoder_order"],
            "views": s5["views"],
            "fold_center_all": do_center,
            "prototype_k_l5": s5["prototype_k_l5"],
            "prototype_k_l1": s5["prototype_k_l1"],
            "top_m_proto": s5["top_m_proto"],
            "logreg_c": logreg_c,
            "n_splits": s5["n_splits"],
            "l1_repeats": 1,
            "n_sim_trials": eval_trials,
        },
        "layer1_repeat0": l1_results,
        "layer2_author_group": l2_results,
        "summary": {
            "layer1_repeat0": _summarize(l1_results),
            "layer2_author_group": _summarize(l2_results),
        },
    }

    out_path = Path(output_path) if output_path is not None else (s5["artifacts_s5_dir"] / "dual_view_ablation.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _LOGGER.info("Saved dual-view ablation results to %s", out_path)
    return payload


if __name__ == "__main__":
    _cli_main()
