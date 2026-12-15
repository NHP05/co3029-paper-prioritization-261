"""Session 17 WP1: Frozen Dense Semantic Embeddings for OpenAlex v4 (Cited-Paper Titles,
Concepts, Keywords, Institutions) & Data Mining v10 Feature Matrix Builder (<= 329 cols,
0 Block A, 0 LLM, Strict Zero-Leakage across L1, L2_legacy, and L2_true_author_group).

Builds & caches permanently:
1. ``artifacts/session17_dm/embeddings/bge_large__v4_reftitles_concepts.npz``
2. ``artifacts/session17_dm/dm_v10_features_{l1,l2_legacy,l2_true}.npz``
3. ``artifacts/session17_dm/dm_v10_feature_audit.json``
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import torch
from transformers import AutoModel, AutoTokenizer
import yaml

from src.features.dm_v8_entity_graph_and_tracks import _align_split_df
from src.features.dm_v9_institutions_and_reftitles import _standalone_block_oof_auc
from src.models.base import ordinal_gt_to_probs
from src.utils.config import ProjectConfig, load_config, resolve_project_root
from src.utils.hardware_runtime import resource_monitor
from src.utils.io_cleaner import normalize_str_sequence

_LOGGER = logging.getLogger(__name__)
_GAINS = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)

_GENERIC_TOPICS = {"computer science", "mathematics", "engineering", "philosophy"}


def _resolve_path(root: Path, val: str | Path) -> Path:
    p = Path(val)
    return p if p.is_absolute() else (root / p)


def load_session17_dm_settings(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session17_dm.yaml",
) -> dict[str, Any]:
    """Load Session 17 DM v10 YAML settings and resolve all paths."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    yp = _resolve_path(root, config_path)
    if not yp.exists():
        raise FileNotFoundError(f"Session 17 config not found: {yp}")
    raw = yaml.safe_load(yp.read_text(encoding="utf-8")) or {}
    paths_cfg = dict(raw.get("paths", {}) or {})

    def _p(key: str, default: str) -> Path:
        return _resolve_path(root, raw.get(key, paths_cfg.get(key, default)))

    model_search_dirs = [
        _p("models_s17_dir", "artifacts/session17_dm/models"),
        _p("models_s16_dir", "artifacts/session16_dm/models"),
        _p("models_s15_dir", "artifacts/session15_dm/models"),
        _p("models_s14_dir", "artifacts/session14_m5/models"),
        _p("models_s13_dir", "artifacts/session13_m5/models"),
        _p("models_s12_dir", "artifacts/session12_m5/models"),
        _p("models_s11_dir", "artifacts/session11/models"),
        _p("models_s10_dir", "artifacts/session10/models"),
        _p("models_s9_dir", "artifacts/session9/models"),
        _p("models_s8_dir", "artifacts/session8/models"),
        _p("models_s7_dir", "artifacts/session7/models"),
        _p("models_s6_dir", "artifacts/session6/models"),
        _p("models_s5_dir", "artifacts/session5/models"),
        _p("models_s4_dir", "artifacts/session4/models"),
        _p("models_s4_final_dir", "artifacts/session4/models_final"),
    ]
    return {
        "raw": raw,
        "config_path": yp,
        "project_root": root,
        "seed": int(raw.get("seed", 42)),
        "id_threshold": int(raw.get("id_threshold", 713)),
        "artifacts_dir": _p("artifacts_dir", "artifacts/session1"),
        "artifacts_s15_dir": _p("artifacts_s15_dir", "artifacts/session15_dm"),
        "artifacts_s16_dir": _p("artifacts_s16_dir", "artifacts/session16_dm"),
        "artifacts_s17_dir": _p("artifacts_s17_dir", "artifacts/session17_dm"),
        "embeddings_s5_dir": _p("embeddings_s5_dir", "artifacts/session5/embeddings"),
        "embeddings_s17_dir": _p("embeddings_s17_dir", "artifacts/session17_dm/embeddings"),
        "models_s16_dir": _p("models_s16_dir", "artifacts/session16_dm/models"),
        "models_s17_dir": _p("models_s17_dir", "artifacts/session17_dm/models"),
        "model_search_dirs": model_search_dirs,
        "external_enrichment_path": _p("external_enrichment_path", "data/external/scholarly_enrichment.parquet"),
        "deep_enrichment_v3_path": _p("deep_enrichment_v3_path", "data/external/deep_scholarly_v3.parquet"),
        "deep_enrichment_v4_path": _p("deep_enrichment_v4_path", "data/external/deep_scholarly_v4.parquet"),
        "dm_v10_features": dict(raw.get("dm_v10_features", {}) or {}),
        "finetuned_encoders_s17": dict(raw.get("finetuned_encoders_s17", {}) or {}),
        "dm_v10_models": dict(raw.get("dm_v10_models", {}) or {}),
        "optimization_s17_dm": dict(raw.get("optimization_s17_dm", {}) or {}),
    }


def _clean_human_topics(raw_topics: Any, max_items: int = 8) -> list[str]:
    items = normalize_str_sequence(raw_topics)
    cleaned: list[str] = []
    seen: set[str] = set()
    for it in items:
        s = " ".join(str(it).strip().split())
        sl = s.lower()
        if not s or sl in seen or sl in _GENERIC_TOPICS:
            continue
        seen.add(sl)
        cleaned.append(s)
        if len(cleaned) >= max_items:
            break
    if not cleaned and items:
        cleaned = [str(items[0]).strip()]
    return cleaned


def _clean_human_institutions(
    raw_insts_se: Any,
    raw_countries_v4: Any,
    raw_inst_ids_v4: Any,
    max_items: int = 5,
) -> list[str]:
    names = normalize_str_sequence(raw_insts_se)
    cleaned: list[str] = []
    seen: set[str] = set()
    for nm in names:
        s = " ".join(str(nm).strip().split())
        sl = s.lower()
        if not s or sl in seen:
            continue
        seen.add(sl)
        cleaned.append(s)
        if len(cleaned) >= max_items:
            break
    if cleaned:
        return cleaned
    # Fallback to country codes + OpenAlex institution IDs if human names are absent
    ccs = normalize_str_sequence(raw_countries_v4)
    ids = normalize_str_sequence(raw_inst_ids_v4)
    fb = [f"Country:{c}" for c in ccs[:3]] + [str(i) for i in ids[:2]]
    return fb


def build_v4_reftitle_embedding_texts(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    se_df: pd.DataFrame,
    v4_df: pd.DataFrame,
    *,
    cited_titles_max_chars: int = 1800,
) -> tuple[list[str], list[str]]:
    """Build deterministic, strictly label-free OpenAlex v4 semantic texts for train and test."""
    se_tr = _align_split_df(train_df, se_df, "train")
    se_te = _align_split_df(test_df, se_df, "test")
    v4_tr = _align_split_df(train_df, v4_df, "train")
    v4_te = _align_split_df(test_df, v4_df, "test")

    def _build_split(se_s: pd.DataFrame, v4_s: pd.DataFrame) -> list[str]:
        n = len(se_s)
        topics_col = se_s["topics_json"].tolist() if "topics_json" in se_s.columns else [""] * n
        inst_se_col = se_s["institutions_json"].tolist() if "institutions_json" in se_s.columns else [""] * n
        kw_col = v4_s["paper_keywords"].fillna("").astype(str).tolist() if "paper_keywords" in v4_s.columns else [""] * n
        cc_col = v4_s["country_codes_json"].tolist() if "country_codes_json" in v4_s.columns else [""] * n
        inst_id_col = v4_s["institution_oa_ids_json"].tolist() if "institution_oa_ids_json" in v4_s.columns else [""] * n
        ct_col = v4_s["cited_titles_concat"].fillna("").astype(str).tolist() if "cited_titles_concat" in v4_s.columns else [""] * n

        texts: list[str] = []
        for i in range(n):
            concepts = ", ".join(_clean_human_topics(topics_col[i], max_items=8)) or "none"
            keywords = " ".join(kw_col[i].strip().split()) or "none"
            insts = ", ".join(
                _clean_human_institutions(inst_se_col[i], cc_col[i], inst_id_col[i], max_items=5)
            ) or "none"
            cited = " ".join(ct_col[i].strip().split())[:cited_titles_max_chars] or "none"
            texts.append(
                f"Concepts: {concepts} | Keywords: {keywords} | Institutions: {insts} | Cited Papers: {cited}"
            )
        return texts

    return _build_split(se_tr, v4_tr), _build_split(se_te, v4_te)


@torch.no_grad()
def _encode_texts_bge_large(
    texts: Sequence[str],
    *,
    model_name: str,
    max_length: int = 512,
    batch_size: int = 64,
) -> np.ndarray:
    """Encode texts using frozen BAAI/bge-large-en-v1.5 (CLS pooling + L2 norm, bf16 on CUDA)."""
    local_only = str(os.environ.get("HF_HUB_OFFLINE", "")).strip().lower() in {"1", "true", "yes"}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        model = AutoModel.from_pretrained(model_name, torch_dtype=dtype, local_files_only=True)
    except Exception:
        if local_only:
            raise
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name, torch_dtype=dtype)

    model.eval()
    model.to(device)

    n = len(texts)
    # Sort by length for fast batched padding, then restore original order
    order = np.argsort([len(t) for t in texts])
    out: np.ndarray | None = None
    for start in range(0, n, batch_size):
        batch_idx = order[start : start + batch_size]
        batch_txt = [texts[int(j)] for j in batch_idx]
        enc = tokenizer(
            batch_txt,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            res = model(**enc)
            cls_emb = res.last_hidden_state[:, 0, :].float()
        cls_emb = torch.nn.functional.normalize(cls_emb, p=2, dim=1)
        arr = cls_emb.cpu().numpy().astype(np.float32)
        if out is None:
            out = np.zeros((n, arr.shape[1]), dtype=np.float32)
        out[batch_idx] = arr

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    assert out is not None
    return out


def extract_or_load_v4_refemb(
    cfg: ProjectConfig,
    settings: dict[str, Any],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    force_rebuild: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Extract or load frozen BGE-Large embeddings for OpenAlex v4 (Concepts+Keywords+Labs+Cited Titles)."""
    cfg_v10 = settings["dm_v10_features"]
    out_p = _resolve_path(
        settings["project_root"],
        cfg_v10.get("v4_refemb_npz", "artifacts/session17_dm/embeddings/bge_large__v4_reftitles_concepts.npz"),
    )
    out_p.parent.mkdir(parents=True, exist_ok=True)

    train_ids = train_df["id"].astype(np.int64).to_numpy()
    test_ids = test_df["id"].astype(np.int64).to_numpy()

    if out_p.exists() and not force_rebuild:
        z = np.load(out_p)
        if (
            np.array_equal(z["train_ids"].astype(np.int64), train_ids)
            and np.array_equal(z["test_ids"].astype(np.int64), test_ids)
        ):
            X_tr = z["X_train"].astype(np.float32)
            X_te = z["X_test"].astype(np.float32)
            meta = {
                "cache_path": str(out_p),
                "reused_cache": True,
                "shape_train": list(X_tr.shape),
                "shape_test": list(X_te.shape),
            }
            return X_tr, X_te, meta

    se_df = pd.read_parquet(settings["external_enrichment_path"])
    v4_df = pd.read_parquet(settings["deep_enrichment_v4_path"])
    tr_texts, te_texts = build_v4_reftitle_embedding_texts(
        train_df,
        test_df,
        se_df,
        v4_df,
        cited_titles_max_chars=int(cfg_v10.get("cited_titles_max_chars", 1800)),
    )
    all_texts = tr_texts + te_texts
    with resource_monitor("s17_wp1_extract_bge_large_v4_refemb", _LOGGER):
        E_all = _encode_texts_bge_large(
            all_texts,
            model_name=str(cfg_v10.get("bge_large_backbone", "BAAI/bge-large-en-v1.5")),
            max_length=int(cfg_v10.get("max_length_embed", 512)),
            batch_size=int(cfg_v10.get("batch_size_embed", 64)),
        )
    n_tr = len(train_df)
    X_tr = E_all[:n_tr].astype(np.float32)
    X_te = E_all[n_tr:].astype(np.float32)
    np.savez_compressed(
        out_p,
        X_train=X_tr,
        X_test=X_te,
        train_ids=train_ids,
        test_ids=test_ids,
    )
    meta = {
        "cache_path": str(out_p),
        "reused_cache": False,
        "shape_train": list(X_tr.shape),
        "shape_test": list(X_te.shape),
        "mean_chars_train": round(float(np.mean([len(t) for t in tr_texts])), 1),
        "mean_chars_test": round(float(np.mean([len(t) for t in te_texts])), 1),
    }
    return X_tr, X_te, meta


def _fit_predict_v10_refemb_block(
    E_ref: np.ndarray,
    E_pap: np.ndarray,
    cos_pap_ref: np.ndarray,
    tr_i: np.ndarray,
    ev_list: list[np.ndarray],
    ids_all: np.ndarray,
    y_all: np.ndarray,
    cfg_v10: dict[str, Any],
    *,
    id_thresh: int,
    seed: int,
) -> list[np.ndarray]:
    """Fit strictly on ``tr_i`` and predict 14 dense-embedding OOF features on each array in ``ev_list``."""
    w_lt713 = float(cfg_v10.get("w_lt713", 0.50))
    ridge_alpha = float(cfg_v10.get("ridge_alpha", 12.0))
    logreg_C = float(cfg_v10.get("logreg_C", 0.60))
    joint_C = float(cfg_v10.get("joint_logreg_C", 0.50))
    knn_k = int(cfg_v10.get("knn_k", 15))
    proto_k = int(cfg_v10.get("proto_k", 5))

    X_ref_tr = E_ref[tr_i]
    X_pap_tr = E_pap[tr_i]
    ytr = y_all[tr_i]
    gtr = _GAINS[ytr - 1]
    wtr = (ytr > 1).astype(np.int64)
    sw = np.where(ids_all[tr_i] >= id_thresh, 1.0, w_lt713).astype(np.float64)

    # 1. Ref-embedding supervised linear & ordinal models
    rg_ref = Ridge(alpha=ridge_alpha, random_state=seed)
    rg_ref.fit(X_ref_tr, gtr, sample_weight=sw)

    lr_ref = LogisticRegression(C=logreg_C, max_iter=250, random_state=seed)
    lr_ref.fit(X_ref_tr, wtr, sample_weight=sw)

    ord_clfs: list[LogisticRegression] = []
    for th in (1, 2, 3, 4):
        clf = LogisticRegression(C=logreg_C, max_iter=250, random_state=seed + th)
        clf.fit(X_ref_tr, (ytr > th).astype(np.int64), sample_weight=sw)
        ord_clfs.append(clf)

    # 2. Paper-embedding counterparts (strictly fold-local) for cross-view contrast
    rg_pap = Ridge(alpha=ridge_alpha, random_state=seed + 11)
    rg_pap.fit(X_pap_tr, gtr, sample_weight=sw)

    lr_pap = LogisticRegression(C=logreg_C, max_iter=250, random_state=seed + 13)
    lr_pap.fit(X_pap_tr, wtr, sample_weight=sw)

    # 3. Joint [paper_emb, ref_emb] LogisticRegression
    X_joint_tr = np.hstack([X_pap_tr, X_ref_tr])
    lr_joint = LogisticRegression(C=joint_C, max_iter=250, random_state=seed + 17)
    lr_joint.fit(X_joint_tr, wtr, sample_weight=sw)

    # 4. Single & Multi-Prototype Cosine Centroids on E_ref
    def _unit_mean(mask: np.ndarray) -> np.ndarray:
        if not np.any(mask):
            return np.zeros(X_ref_tr.shape[1], dtype=np.float32)
        v = np.average(X_ref_tr[mask], axis=0, weights=sw[mask]).astype(np.float32)
        return v / max(float(np.linalg.norm(v)), 1e-12)

    c_l5 = _unit_mean(ytr == 5)
    c_l45 = _unit_mean(ytr >= 4)
    c_l1 = _unit_mean(ytr == 1)

    def _fit_multi_protos(mask: np.ndarray, sd: int) -> np.ndarray:
        sub = X_ref_tr[mask]
        if len(sub) < proto_k:
            return _unit_mean(mask)[None, :]
        km = KMeans(n_clusters=proto_k, n_init=3, max_iter=50, random_state=sd)
        km.fit(sub)
        ctrs = km.cluster_centers_.astype(np.float32)
        norms = np.maximum(np.linalg.norm(ctrs, axis=1, keepdims=True), 1e-12)
        return ctrs / norms

    pos_protos = _fit_multi_protos(ytr == 5, seed + 23)
    neg_protos = _fit_multi_protos(ytr == 1, seed + 29)

    # Pre-normalize kNN targets
    gtr_f = gtr.astype(np.float32)
    wtr_f = wtr.astype(np.float32)
    sw_f = sw.astype(np.float32)

    outs: list[np.ndarray] = []
    for ev_i in ev_list:
        X_ref_ev = E_ref[ev_i]
        X_pap_ev = E_pap[ev_i]

        ref_ridge = rg_ref.predict(X_ref_ev).astype(np.float64)
        ref_worth = lr_ref.predict_proba(X_ref_ev)[:, 1].astype(np.float64)
        pgt = np.column_stack([c.predict_proba(X_ref_ev)[:, 1] for c in ord_clfs])
        probs_ord = ordinal_gt_to_probs(pgt)
        ord_mu = probs_ord @ _GAINS
        ord_p_high = probs_ord[:, 3] + probs_ord[:, 4]
        p_clip = np.clip(probs_ord, 1e-7, 1.0)
        ord_ent = -np.sum(p_clip * np.log(p_clip), axis=1)

        cos_l5_l1 = (X_ref_ev @ (c_l5 - c_l1)).astype(np.float64)
        cos_l45_l1 = (X_ref_ev @ (c_l45 - c_l1)).astype(np.float64)
        proto5_diff = (
            np.max(X_ref_ev @ pos_protos.T, axis=1) - np.max(X_ref_ev @ neg_protos.T, axis=1)
        ).astype(np.float64)

        # Cosine-weighted top-k kNN
        sims = X_ref_ev @ X_ref_tr.T  # (n_ev, n_tr)
        k_eff = min(knn_k, sims.shape[1])
        top_idx = np.argpartition(sims, -k_eff, axis=1)[:, -k_eff:]
        rows = np.arange(sims.shape[0])[:, None]
        top_s = np.clip(sims[rows, top_idx], 0.0, None)
        w_knn = (top_s ** 2 + 1e-4) * sw_f[top_idx]
        w_sum = np.maximum(np.sum(w_knn, axis=1), 1e-8)
        knn_gain = np.sum(w_knn * gtr_f[top_idx], axis=1) / w_sum
        knn_worth = np.sum(w_knn * wtr_f[top_idx], axis=1) / w_sum

        # Cross-view paper vs ref contrasts
        pap_ridge = rg_pap.predict(X_pap_ev).astype(np.float64)
        pap_worth = lr_pap.predict_proba(X_pap_ev)[:, 1].astype(np.float64)
        joint_worth = lr_joint.predict_proba(np.hstack([X_pap_ev, X_ref_ev]))[:, 1].astype(np.float64)

        mat = np.column_stack(
            [
                ord_mu,
                ref_worth,
                ref_ridge,
                cos_l5_l1,
                proto5_diff,
                knn_gain,
                knn_worth,
                cos_l45_l1,
                ord_p_high,
                ord_ent,
                cos_pap_ref[ev_i],
                ref_ridge - pap_ridge,
                ref_worth - pap_worth,
                joint_worth,
            ]
        ).astype(np.float32)
        outs.append(mat)
    return outs


V10_REFEMB_FEATURE_NAMES: list[str] = [
    "v10_refemb_ord_mu",
    "v10_refemb_logreg_worth",
    "v10_refemb_ridge_gain",
    "v10_refemb_cos_L5_minus_L1",
    "v10_refemb_proto5_L5_minus_L1",
    "v10_refemb_knn_gain_k15",
    "v10_refemb_knn_worth_k15",
    "v10_refemb_cos_L45_minus_L1",
    "v10_refemb_ord_p_high",
    "v10_refemb_ord_entropy",
    "v10_cos_paper_ref_emb",
    "v10_refemb_minus_paper_ridge",
    "v10_refemb_minus_paper_worth",
    "v10_refemb_joint_logreg_worth",
]


def compute_v10_refemb_features_for_fold(
    E_ref_all: np.ndarray,
    E_pap_all: np.ndarray,
    cos_pap_ref_all: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    ids_all: np.ndarray,
    y_all: np.ndarray,
    cfg_v10: dict[str, Any],
    *,
    id_thresh: int = 713,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Compute all 14 strictly fold-local OOF features (inner 5-fold on train_idx, full train_idx on val/test)."""
    X_va, X_te = _fit_predict_v10_refemb_block(
        E_ref_all,
        E_pap_all,
        cos_pap_ref_all,
        train_idx,
        [val_idx, test_idx],
        ids_all,
        y_all,
        cfg_v10,
        id_thresh=id_thresh,
        seed=seed,
    )
    X_tr = np.zeros((len(train_idx), len(V10_REFEMB_FEATURE_NAMES)), dtype=np.float32)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for k_in, (itr, iva) in enumerate(skf.split(train_idx, y_all[train_idx])):
        [p_in] = _fit_predict_v10_refemb_block(
            E_ref_all,
            E_pap_all,
            cos_pap_ref_all,
            train_idx[itr],
            [train_idx[iva]],
            ids_all,
            y_all,
            cfg_v10,
            id_thresh=id_thresh,
            seed=seed + 101 * (k_in + 1),
        )
        X_tr[iva] = p_in
    return X_tr, X_va, X_te, list(V10_REFEMB_FEATURE_NAMES)


def build_or_load_dm_v10_caches(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session17_dm.yaml",
    *,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Build or load Session 17 DM v10 caches across L1, L2_legacy, and L2_true_author_group."""
    if cfg is None:
        cfg = load_config(config_path=config_path)
    settings = load_session17_dm_settings(cfg=cfg, config_path=config_path)
    art16 = settings["artifacts_s16_dir"]
    art17 = settings["artifacts_s17_dir"]
    art17.mkdir(parents=True, exist_ok=True)

    p_l1 = art17 / "dm_v10_features_l1.npz"
    p_l2l = art17 / "dm_v10_features_l2_legacy.npz"
    p_l2t = art17 / "dm_v10_features_l2_true.npz"
    audit_p = art17 / "dm_v10_feature_audit.json"

    if not force_rebuild and p_l1.exists() and p_l2l.exists() and p_l2t.exists() and audit_p.exists():
        return json.loads(audit_p.read_text(encoding="utf-8"))

    seed = int(settings["seed"])
    id_thresh = int(settings["id_threshold"])
    cfg_v10 = settings["dm_v10_features"]
    max_total_cols = int(cfg_v10.get("max_total_cols", 329))

    train_df = pd.read_parquet(settings["artifacts_dir"] / "train_clean.parquet")
    test_df = pd.read_parquet(settings["artifacts_dir"] / "test_clean.parquet")
    n_tr = len(train_df)
    n_te = len(test_df)

    # 1. Extract or load frozen BGE-Large OpenAlex v4 embeddings + Session 5 paper embeddings
    E_ref_tr, E_ref_te, ref_meta = extract_or_load_v4_refemb(
        cfg, settings, train_df, test_df, force_rebuild=force_rebuild
    )
    pap_npz_path = _resolve_path(
        settings["project_root"],
        cfg_v10.get("paper_emb_npz", "artifacts/session5/embeddings/bge_large__view_f.npz"),
    )
    z_pap = np.load(pap_npz_path)
    E_pap_tr = z_pap["X_train"].astype(np.float32)
    E_pap_te = z_pap["X_test"].astype(np.float32)
    # Ensure exact unit L2 norm
    E_pap_tr = E_pap_tr / np.maximum(np.linalg.norm(E_pap_tr, axis=1, keepdims=True), 1e-12)
    E_pap_te = E_pap_te / np.maximum(np.linalg.norm(E_pap_te, axis=1, keepdims=True), 1e-12)

    E_ref_all = np.vstack([E_ref_tr, E_ref_te]).astype(np.float32)
    E_pap_all = np.vstack([E_pap_tr, E_pap_te]).astype(np.float32)
    cos_pap_ref_all = np.sum(E_pap_all * E_ref_all, axis=1).astype(np.float64)
    test_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)

    # 2. Load Session 16 DM v9 caches (3 layers)
    v9_l1 = np.load(art16 / "dm_v9_features_l1.npz", allow_pickle=True)
    v9_l2l = np.load(art16 / "dm_v9_features_l2_legacy.npz", allow_pickle=True)
    v9_l2t = np.load(art16 / "dm_v9_features_l2_true.npz", allow_pickle=True)

    ids_all = v9_l1["ids_all"].astype(np.int64)
    y_all = v9_l1["y_all"].astype(np.int64)
    g2ge_l1 = v9_l1["global_to_ge"].astype(np.int64)
    y_ge = y_all[g2ge_l1 >= 0]

    # 3. Strict Label-Perturbation Zero-Leakage Check on Fold 0
    tr0 = v9_l1["train_idx_0"].astype(np.int64)
    va0 = v9_l1["val_idx_0"].astype(np.int64)
    _, va_orig, te_orig, _ = compute_v10_refemb_features_for_fold(
        E_ref_all, E_pap_all, cos_pap_ref_all, tr0, va0, test_idx, ids_all, y_all, cfg_v10, id_thresh=id_thresh, seed=seed
    )
    y_pert = y_all.copy()
    y_pert[va0] = 6 - y_pert[va0]
    _, va_pert, te_pert, _ = compute_v10_refemb_features_for_fold(
        E_ref_all, E_pap_all, cos_pap_ref_all, tr0, va0, test_idx, ids_all, y_pert, cfg_v10, id_thresh=id_thresh, seed=seed
    )
    leak_va = float(np.max(np.abs(np.nan_to_num(va_orig, nan=0.0) - np.nan_to_num(va_pert, nan=0.0))))
    leak_te = float(np.max(np.abs(np.nan_to_num(te_orig, nan=0.0) - np.nan_to_num(te_pert, nan=0.0))))
    if leak_va != 0.0 or leak_te != 0.0:
        raise RuntimeError(f"DM v10 zero-leakage check FAILED: va={leak_va}, te={leak_te}")

    def _assemble_layer(v9_src: Any, layer_name: str, out_path: Path) -> tuple[np.ndarray, int]:
        n_folds = int(np.asarray(v9_src["n_folds"]).ravel()[0])
        g2ge = v9_src["global_to_ge"].astype(np.int64)
        n_ge = int(np.sum(g2ge >= 0))
        base_names = [str(x) for x in v9_src["feature_names"]]
        max_base = max_total_cols - len(V10_REFEMB_FEATURE_NAMES)
        if len(base_names) > max_base:
            keep_base_idx = np.arange(max_base, dtype=np.int64)
            base_names = base_names[:max_base]
        else:
            keep_base_idx = np.arange(len(base_names), dtype=np.int64)

        save_dict: dict[str, Any] = {
            "layer": np.array([layer_name]),
            "n_folds": np.array([n_folds], dtype=np.int64),
            "cat_feature_names": v9_src["cat_feature_names"],
            "text_feature_names": v9_src["text_feature_names"],
            "cat_tr": v9_src["cat_tr"],
            "cat_te": v9_src["cat_te"],
            "text_tr": v9_src["text_tr"],
            "text_te": v9_src["text_te"],
            "ids_all": v9_src["ids_all"],
            "y_all": v9_src["y_all"],
            "global_to_ge": g2ge,
        }

        oof_new_sum = np.zeros((n_ge, len(V10_REFEMB_FEATURE_NAMES)), dtype=np.float64)
        oof_new_cnt = np.zeros(n_ge, dtype=np.float64)

        for fi in range(n_folds):
            tr_i = v9_src[f"train_idx_{fi}"].astype(np.int64)
            va_i = v9_src[f"val_idx_{fi}"].astype(np.int64)
            n_tr_f, n_va_f, n_te_f, _ = compute_v10_refemb_features_for_fold(
                E_ref_all,
                E_pap_all,
                cos_pap_ref_all,
                tr_i,
                va_i,
                test_idx,
                ids_all,
                y_all,
                cfg_v10,
                id_thresh=id_thresh,
                seed=seed + 19 * fi,
            )
            Xtr_b = v9_src[f"X_tr_{fi}"][:, keep_base_idx].astype(np.float32)
            Xva_b = v9_src[f"X_va_{fi}"][:, keep_base_idx].astype(np.float32)
            Xte_b = v9_src[f"X_te_{fi}"][:, keep_base_idx].astype(np.float32)

            save_dict[f"train_idx_{fi}"] = tr_i
            save_dict[f"val_idx_{fi}"] = va_i
            save_dict[f"X_tr_{fi}"] = np.hstack([Xtr_b, n_tr_f]).astype(np.float32)
            save_dict[f"X_va_{fi}"] = np.hstack([Xva_b, n_va_f]).astype(np.float32)
            save_dict[f"X_te_{fi}"] = np.hstack([Xte_b, n_te_f]).astype(np.float32)
            if f"repeat_idx_{fi}" in v9_src:
                save_dict[f"repeat_idx_{fi}"] = v9_src[f"repeat_idx_{fi}"]
            if f"fold_idx_{fi}" in v9_src:
                save_dict[f"fold_idx_{fi}"] = v9_src[f"fold_idx_{fi}"]

            va_ge = g2ge[va_i]
            oof_new_sum[va_ge] += np.nan_to_num(n_va_f, nan=0.0)
            oof_new_cnt[va_ge] += 1.0

        all_feat_names = base_names + list(V10_REFEMB_FEATURE_NAMES)
        for fn_c in all_feat_names:
            fl = fn_c.lower()
            if fl.startswith(("s2_", "llm_", "ft_")) or "block_a" in fl:
                raise RuntimeError(f"Forbidden Block A/LLM column detected in pure DM v10: {fn_c}")
        save_dict["feature_names"] = np.array(all_feat_names, dtype=object)
        np.savez_compressed(out_path, **save_dict)
        oof_avg = oof_new_sum / np.maximum(oof_new_cnt[:, None], 1.0)
        return oof_avg, len(all_feat_names)

    with resource_monitor("s17_wp1_assemble_dm_v10_3_layers", _LOGGER):
        oof_l1, n_cols_l1 = _assemble_layer(v9_l1, "l1", p_l1)
        oof_l2l, n_cols_l2l = _assemble_layer(v9_l2l, "l2_legacy", p_l2l)
        oof_l2t, n_cols_l2t = _assemble_layer(v9_l2t, "l2_true_author_group", p_l2t)

    # Standalone OOF AUC audit for both pure refemb (first 10 cols) and all 14 cols (incl. paper contrast)
    y_worth = (y_ge > 1).astype(np.int64)
    y_high = (y_ge >= 4).astype(np.int64)

    def _audit_block(oof_mat: np.ndarray) -> dict[str, Any]:
        pure_ref_10 = oof_mat[:, :10]
        all_14 = oof_mat
        uni_worth = []
        uni_high = []
        for idx, cname in enumerate(V10_REFEMB_FEATURE_NAMES):
            v = np.nan_to_num(oof_mat[:, idx], nan=0.0)
            if np.std(v) > 1e-12:
                aw = float(roc_auc_score(y_worth, v))
                ah = float(roc_auc_score(y_high, v))
                uni_worth.append((cname, round(max(aw, 1.0 - aw), 5)))
                uni_high.append((cname, round(max(ah, 1.0 - ah), 5)))
        uni_worth.sort(key=lambda t: -t[1])
        uni_high.sort(key=lambda t: -t[1])
        return {
            "standalone_pure_refemb_10_auc_worth": round(_standalone_block_oof_auc_worth(pure_ref_10, y_ge, seed=seed), 5),
            "standalone_all_14_auc_worth": round(_standalone_block_oof_auc_worth(all_14, y_ge, seed=seed), 5),
            "standalone_pure_refemb_10_auc_ge4": round(_standalone_block_oof_auc(pure_ref_10, y_ge, seed=seed), 5),
            "standalone_all_14_auc_ge4": round(_standalone_block_oof_auc(all_14, y_ge, seed=seed), 5),
            "top_univariate_worth": uni_worth[:10],
            "top_univariate_ge4": uni_high[:10],
        }

    audit_payload = {
        "session": "session17_dm_v10",
        "embedding_meta": ref_meta,
        "n_l1_total_cols": int(n_cols_l1),
        "n_l2_legacy_total_cols": int(n_cols_l2l),
        "n_l2_true_total_cols": int(n_cols_l2t),
        "n_new_v10_refemb_cols": len(V10_REFEMB_FEATURE_NAMES),
        "new_v10_refemb_feature_names": list(V10_REFEMB_FEATURE_NAMES),
        "zero_block_a_cols": True,
        "zero_leakage_label_perturbation_max_diff_va": leak_va,
        "zero_leakage_label_perturbation_max_diff_te": leak_te,
        "l1_audit": _audit_block(oof_l1),
        "l2_legacy_audit": _audit_block(oof_l2l),
        "l2_true_author_audit": _audit_block(oof_l2t),
    }
    audit_p.write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")
    _LOGGER.info(
        "DM v10 built cleanly: L1=%d cols | L1 refemb_all14 AUC(y>1)=%.5f | L2_true refemb_all14 AUC(y>1)=%.5f",
        n_cols_l1,
        audit_payload["l1_audit"]["standalone_all_14_auc_worth"],
        audit_payload["l2_true_author_audit"]["standalone_all_14_auc_worth"],
    )
    return audit_payload


def _standalone_block_oof_auc_worth(X_block: np.ndarray, y_ge: np.ndarray, seed: int = 42) -> float:
    """5-fold OOF LogisticRegression AUC on y > 1 for standalone block audit."""
    X = np.nan_to_num(X_block.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mu = X.mean(axis=0)
    sd = np.maximum(X.std(axis=0), 1e-8)
    Xs = (X - mu) / sd
    yb = (y_ge > 1).astype(np.int64)
    oof = np.zeros(len(yb), dtype=np.float64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr, va in skf.split(Xs, yb):
        clf = LogisticRegression(C=0.5, max_iter=300, random_state=seed)
        clf.fit(Xs[tr], yb[tr])
        oof[va] = clf.predict_proba(Xs[va])[:, 1]
    return float(roc_auc_score(yb, oof))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Session 17 WP1: OpenAlex v4 Dense Embeddings & DM v10 Builder.")
    parser.add_argument("--config", type=str, default="configs/session17_dm.yaml")
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    out = build_or_load_dm_v10_caches(config_path=args.config, force_rebuild=args.force_rebuild)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
