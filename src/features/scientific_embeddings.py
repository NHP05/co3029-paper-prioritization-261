"""Pillar 9: Non-LLM local scientific encoder embeddings and leak-free OOF dense probes."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC, LinearSVR

from src.utils.config import ProjectConfig, load_config, resolve_project_root
from src.utils.hardware_runtime import (
    RuntimeProfile,
    detect_hardware_profile,
    set_global_determinism,
)
from src.utils.io_cleaner import clean_dataframe, load_raw_datasets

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
    """CLI entry point to extract, cache, and verify all 3 scientific encoders."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Extract and cache Session 3 scientific embeddings.")
    parser.add_argument("--config", default="configs/session3.yaml")
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--force-cpu", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    profile = detect_hardware_profile(force_cpu=args.force_cpu)
    train_raw, test_raw, _ = load_raw_datasets(cfg)
    train_df = clean_dataframe(train_raw, is_train=True, id_threshold=cfg.id_threshold)
    test_df = clean_dataframe(test_raw, is_train=False, id_threshold=cfg.id_threshold)

    unlab_tr, unlab_te, ctx = prepare_scientific_embeddings_context(
        train_df=train_df,
        test_df=test_df,
        cfg=cfg,
        profile=profile,
        force_rebuild_embeddings=args.force_rebuild,
    )
    print(f"Unlabeled embedding features: train={unlab_tr.shape}, test={unlab_te.shape}")
    print("Manifest:", json.dumps(ctx["manifest"], indent=2))


if __name__ == "__main__":
    _cli_main()
