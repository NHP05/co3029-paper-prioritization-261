"""Method-5 / Session 12 Multi-Layer Frozen 4B LLM Probing Engine.

Performs ONE label-free bfloat16 forward pass (`local_files_only=True`) over the 2,494 train +
298 test Rich-v4 paper cards to extract L2-normalized multi-layer hidden representations
`[layer_-1_mean, layer_-1_last, layer_-9_mean]` (7680-d for 4B Qwen3 backbones), caches them
cleanly to disk, and trains strictly fold-local SVD + Cosine-Prototype + Multinomial/Ordinal
Logistic probes across Joint Full-2494 (L1) and Author-GroupKFold (L2) splits.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from src.models.base import ModelResult, inner_train_val_split, save_all_oof_test_eval_helper
from src.models.deberta_encoders import (
    _EXTRA_S7_ARRAY_KEYS,
    FoldPredictions,
    _logits_to_ce_and_ord_probs,
    aggregate_and_save_session7_encoder_result,
    build_joint_2494_l1_splits,
)
from src.models.llm_qlora_ranker import (
    QWEN3_INSTRUCT_PREFIX,
    QWEN3_INSTRUCT_SUFFIX,
    QWEN3_RERANKER_PREFIX,
    QWEN3_RERANKER_SUFFIX,
    DynamicPadCollator,
    _extract_last_non_pad_hidden,
    _load_clean_and_enrichment_data,
    _load_tokenizer_local,
    _TokenizedListDataset,
    _tokenize_prompt_list,
    build_llm_rich_v4_paper_cards,
    resolve_local_model_dir,
)
from src.optimization.cv_splitter import build_layer2_author_group_splits
from src.utils.config import ProjectConfig, load_config, resolve_project_root
from src.utils.download_llm_models import resolve_external_llm_dir
from src.utils.hardware_runtime import (
    RuntimeProfile,
    detect_hardware_profile,
    resource_monitor,
    set_global_determinism,
)

_LOGGER = logging.getLogger(__name__)

_PROBE_STATIC_INSTRUCTION = "Assess academic paper quality, novelty, and broad research significance."
_PROBE_STATIC_QUERY = (
    "Peer-reviewed theoretical & empirical AI, formal verification, "
    "knowledge representation, logic programming, and constraint satisfaction triage."
)

_PROBE_PRESERVE_SUFFIX: dict[str, str] = {
    "qwen3_reranker_probe_v4": QWEN3_RERANKER_SUFFIX,
    "qwen3_instruct_probe_v4": QWEN3_INSTRUCT_SUFFIX,
}


def format_static_probe_prompt(paper_card: str, *, prompt_style: str) -> str:
    """Format a strictly label-free Rich-v4 paper card for frozen LLM representation extraction."""
    if prompt_style == "qwen3_reranker_probe_v4":
        return (
            f"{QWEN3_RERANKER_PREFIX}"
            f"<Instruct>: {_PROBE_STATIC_INSTRUCTION}\n"
            f"<Query>: {_PROBE_STATIC_QUERY}\n"
            f"<Document>: {paper_card}"
            f"{QWEN3_RERANKER_SUFFIX}"
        )
    if prompt_style == "qwen3_instruct_probe_v4":
        return (
            f"{QWEN3_INSTRUCT_PREFIX}"
            "<Paper>\n"
            f"{paper_card}\n"
            "</Paper>\n"
            f"{_PROBE_STATIC_INSTRUCTION}"
            f"{QWEN3_INSTRUCT_SUFFIX}"
        )
    raise ValueError(f"Unsupported probe prompt_style '{prompt_style}'.")


def load_session12_m5_probe_config(
    cfg: ProjectConfig | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load `llm_frozen_probes_m5` and CV settings from `configs/session12_m5.yaml`."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    if config_path is None:
        yaml_path = root / "configs" / "session12_m5.yaml"
    else:
        p = Path(config_path)
        yaml_path = p if p.is_absolute() else (root / p)

    if not yaml_path.exists():
        raise FileNotFoundError(f"Session 12 M5 config YAML not found: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    paths_cfg = dict(raw.get("paths", {}) or {})
    cv_cfg = dict(raw.get("cv", {}) or {})
    probe_cfg = dict(raw.get("llm_frozen_probes_m5", {}) or {})
    shared_cfg = dict(probe_cfg.get("shared", {}) or {})
    raw_models = dict(probe_cfg.get("models", {}) or {})
    if not raw_models:
        raise ValueError(f"No models configured under llm_frozen_probes_m5.models in {yaml_path}")

    def _resolve_path(key: str, default_rel: str) -> Path:
        val = raw.get(key, paths_cfg.get(key, default_rel))
        p = Path(str(val))
        return p if p.is_absolute() else (root / p)

    ext_dir_raw = probe_cfg.get(
        "external_llm_models_dir",
        raw.get("external_llm_models_dir", "../llmmodels"),
    )
    external_llm_dir = resolve_external_llm_dir(root, ext_dir_raw)

    merged_models: dict[str, dict[str, Any]] = {}
    for model_name, model_spec in raw_models.items():
        spec = dict(shared_cfg)
        spec.update(dict(model_spec or {}))
        merged_models[str(model_name)] = spec

    artifacts_s12 = _resolve_path("artifacts_s12_dir", "artifacts/session12_m5")
    return {
        "raw": raw,
        "yaml_path": yaml_path,
        "project_root": root,
        "seed": int(raw.get("seed", cv_cfg.get("seed", 42))),
        "id_threshold": int(raw.get("id_threshold", cv_cfg.get("id_threshold", 713))),
        "n_splits": int(cv_cfg.get("n_splits", raw.get("n_splits", 5))),
        "w_lt713": float(raw.get("w_lt713", cv_cfg.get("w_lt713", 0.75))),
        "dup_weight": float(raw.get("dup_weight", cv_cfg.get("dup_weight", 0.5))),
        "inner_val_frac": float(raw.get("inner_val_frac", cv_cfg.get("inner_val_frac", 0.15))),
        "n_sim_trials": int(cv_cfg.get("n_sim_trials", raw.get("n_sim_trials", 1000))),
        "target_eval_n": int(cv_cfg.get("target_eval_n", raw.get("target_eval_n", 298))),
        "artifacts_dir": _resolve_path("artifacts_dir", "artifacts/session1"),
        "artifacts_s12_dir": artifacts_s12,
        "models_s12_dir": _resolve_path("models_s12_dir", "artifacts/session12_m5/models"),
        "embeddings_s12_dir": artifacts_s12 / "embeddings",
        "external_llm_models_dir": external_llm_dir,
        "external_enrichment_path": _resolve_path(
            "external_enrichment_path", "data/external/scholarly_enrichment.parquet"
        ),
        "deep_enrichment_v3_path": _resolve_path(
            "deep_enrichment_v3_path", "data/external/deep_scholarly_v3.parquet"
        ),
        "shared": shared_cfg,
        "models": merged_models,
    }


def _load_frozen_llm_for_inference(
    local_dir: Path,
    *,
    use_cuda: bool,
    trust_remote_code: bool,
) -> torch.nn.Module:
    from transformers import AutoModel

    dtype = torch.bfloat16 if use_cuda else torch.float32
    kw: dict[str, Any] = {
        "local_files_only": True,
        "trust_remote_code": bool(trust_remote_code),
        "low_cpu_mem_usage": True,
        "dtype": dtype,
    }
    if not trust_remote_code:
        kw["attn_implementation"] = "sdpa"

    try:
        model = AutoModel.from_pretrained(str(local_dir), **kw)
    except (TypeError, ValueError):
        kw.pop("attn_implementation", None)
        try:
            model = AutoModel.from_pretrained(str(local_dir), **kw)
        except TypeError:
            dt = kw.pop("dtype", None)
            if dt is not None:
                kw["torch_dtype"] = dt
            model = AutoModel.from_pretrained(str(local_dir), **kw)

    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    device = torch.device("cuda" if use_cuda else "cpu")
    model = model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def extract_or_load_llm_multilayer_embeddings(
    model_name: str,
    local_dir: Path,
    texts_tr: Sequence[str],
    texts_te: Sequence[str],
    cache_path: Path,
    *,
    prompt_style: str,
    max_length: int = 768,
    batch_size: int = 8,
    mid_layer_offset: int = 9,
    trust_remote_code: bool = False,
    profile: RuntimeProfile | None = None,
    force_reextract: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Extract (or load cached) label-free multi-layer LLM embeddings `[last_mean, last_tok, mid_mean]`."""
    cache_path = Path(cache_path)
    if not force_reextract and cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as d:
            X_tr = np.asarray(d["X_tr"], dtype=np.float32)
            X_te = np.asarray(d["X_te"], dtype=np.float32)
        if X_tr.shape[0] == len(texts_tr) and X_te.shape[0] == len(texts_te):
            _LOGGER.info("[%s] Loaded cached multi-layer embeddings %s %s from %s", model_name, X_tr.shape, X_te.shape, cache_path)
            return X_tr, X_te, 0.0

    rt = profile if profile is not None else detect_hardware_profile()
    use_cuda = bool(rt.use_gpu and rt.device == "cuda" and torch.cuda.is_available())
    if not use_cuda:
        raise RuntimeError(
            f"[{model_name}] Missing embedding cache {cache_path} and CUDA GPU is unavailable."
        )

    t0 = time.perf_counter()
    device = torch.device("cuda")
    tokenizer = _load_tokenizer_local(local_dir, trust_remote_code=trust_remote_code)
    model = _load_frozen_llm_for_inference(
        local_dir,
        use_cuda=True,
        trust_remote_code=trust_remote_code,
    )

    all_texts = list(texts_tr) + list(texts_te)
    preserve_suffix = _PROBE_PRESERVE_SUFFIX.get(prompt_style)
    ids_all = _tokenize_prompt_list(
        tokenizer,
        all_texts,
        max_length=int(max_length),
        preserve_suffix=preserve_suffix,
    )

    n = len(ids_all)
    order = np.argsort([len(s) for s in ids_all], kind="stable")
    inv_order = np.empty(n, dtype=np.int64)
    inv_order[order] = np.arange(n, dtype=np.int64)
    sorted_ids = [ids_all[int(i)] for i in order.tolist()]

    collator = DynamicPadCollator(
        pad_token_id=int(tokenizer.pad_token_id),
        pad_to_multiple_of=8,
        padding_side="right",
    )
    loader = DataLoader(
        _TokenizedListDataset(sorted_ids),
        batch_size=max(1, int(batch_size)),
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
    )

    layers_mod = getattr(model, "layers", None)
    if layers_mod is None and hasattr(model, "model") and hasattr(model.model, "layers"):
        layers_mod = model.model.layers

    captured_mid: dict[str, torch.Tensor] = {}
    hook_handle = None
    if layers_mod is not None and len(layers_mod) >= 1:
        n_layers = len(layers_mod)
        target_layer_idx = max(0, n_layers - int(mid_layer_offset))

        def _mid_hook(_mod: torch.nn.Module, _inp: Any, out: Any) -> None:
            t = out[0] if isinstance(out, tuple) else out
            captured_mid["h"] = t.detach()

        hook_handle = layers_mod[target_layer_idx].register_forward_hook(_mid_hook)

    torch.cuda.reset_peak_memory_stats()
    chunks: list[np.ndarray] = []
    try:
        with torch.inference_mode():
            for step_idx, batch in enumerate(loader):
                b_ids = batch["input_ids"].to(device)
                b_mask = batch["attention_mask"].to(device)
                captured_mid.clear()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                    outputs = model(
                        input_ids=b_ids,
                        attention_mask=b_mask,
                        output_hidden_states=(hook_handle is None),
                        return_dict=True,
                        use_cache=False,
                    )
                if hook_handle is not None and "h" in captured_mid:
                    h_last_layer = outputs.last_hidden_state.float()
                    h_mid_layer = captured_mid["h"].float()
                else:
                    hs = outputs.hidden_states
                    mid_idx = -min(int(mid_layer_offset), len(hs))
                    h_last_layer = hs[-1].float()
                    h_mid_layer = hs[mid_idx].float()

                mask_f = b_mask.float().unsqueeze(-1)
                denom = mask_f.sum(dim=1).clamp(min=1e-6)
                h_last_mean = F.normalize((h_last_layer * mask_f).sum(dim=1) / denom, p=2, dim=-1)
                h_last_tok = F.normalize(_extract_last_non_pad_hidden(h_last_layer, b_mask), p=2, dim=-1)
                h_mid_mean = F.normalize((h_mid_layer * mask_f).sum(dim=1) / denom, p=2, dim=-1)

                feat = torch.cat([h_last_mean, h_last_tok, h_mid_mean], dim=-1).cpu().numpy().astype(np.float32)
                chunks.append(feat)
                if (step_idx + 1) % 150 == 0 or (step_idx + 1) == len(loader):
                    _LOGGER.info("[%s] Embedded batch %d/%d", model_name, step_idx + 1, len(loader))
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    feats_sorted = np.vstack(chunks)
    feats = feats_sorted[inv_order]
    X_tr = feats[: len(texts_tr)].copy()
    X_te = feats[len(texts_tr) :].copy()

    peak_vram_mb = round(float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2), 2)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        X_tr=X_tr,
        X_te=X_te,
        prompt_style=np.array([prompt_style]),
        peak_vram_mb=np.array([peak_vram_mb], dtype=np.float32),
    )
    elapsed_s = float(time.perf_counter() - t0)
    _LOGGER.info(
        "[%s] Cached multi-layer embeddings X_tr=%s X_te=%s in %.2fs (peak VRAM=%.1f MB)",
        model_name,
        X_tr.shape,
        X_te.shape,
        elapsed_s,
        peak_vram_mb,
    )

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return X_tr, X_te, peak_vram_mb


def _weighted_l2_prototype(X: np.ndarray, mask: np.ndarray, weights: np.ndarray) -> np.ndarray:
    if not np.any(mask):
        w = np.asarray(weights, dtype=np.float64)[:, None]
        proto = (X.astype(np.float64) * w).sum(axis=0)
    else:
        w = np.asarray(weights[mask], dtype=np.float64)[:, None]
        proto = (X[mask].astype(np.float64) * w).sum(axis=0)
    norm = float(np.linalg.norm(proto))
    if norm > 1e-12:
        proto = proto / norm
    return proto


def _fit_transform_fold_probe_features(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    w_fit: np.ndarray,
    eval_arrays: Sequence[np.ndarray],
    *,
    svd_components: int,
    seed: int,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Strictly fold-local SVD + L2-normalized class prototype cosine similarity features."""
    max_comp = max(2, min(int(svd_components), X_fit.shape[0] - 2, X_fit.shape[1] - 1))
    svd = TruncatedSVD(n_components=max_comp, random_state=int(seed))
    Z_fit = svd.fit_transform(X_fit)
    svd_scaler = StandardScaler()
    Z_fit_s = svd_scaler.fit_transform(Z_fit)

    def _l2_rows(arr: np.ndarray) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float64)
        norms = np.linalg.norm(a, axis=1, keepdims=True)
        return a / np.clip(norms, 1e-12, None)

    X_fit_u = _l2_rows(X_fit)
    p5 = _weighted_l2_prototype(X_fit_u, y_fit == 5, w_fit)
    p45 = _weighted_l2_prototype(X_fit_u, y_fit >= 4, w_fit)
    p1 = _weighted_l2_prototype(X_fit_u, y_fit == 1, w_fit)
    p12 = _weighted_l2_prototype(X_fit_u, y_fit <= 2, w_fit)

    def _proto_sims(X_u: np.ndarray) -> np.ndarray:
        s5 = X_u @ p5
        s45 = X_u @ p45
        s1 = X_u @ p1
        s12 = X_u @ p12
        return np.column_stack([s5, s45, s1, s12, s5 - s1, s45 - s12])

    P_fit = _proto_sims(X_fit_u)
    proto_scaler = StandardScaler()
    P_fit_s = proto_scaler.fit_transform(P_fit)
    F_fit = np.hstack([Z_fit_s, P_fit_s]).astype(np.float64)

    out_eval: list[np.ndarray] = []
    for arr in eval_arrays:
        if len(arr) == 0:
            out_eval.append(np.empty((0, F_fit.shape[1]), dtype=np.float64))
            continue
        Z_ev_s = svd_scaler.transform(svd.transform(arr))
        P_ev_s = proto_scaler.transform(_proto_sims(_l2_rows(arr)))
        out_eval.append(np.hstack([Z_ev_s, P_ev_s]).astype(np.float64))
    return F_fit, out_eval


def _fit_and_predict_ce_ord_logreg(
    F_fit: np.ndarray,
    y_fit: np.ndarray,
    w_fit: np.ndarray,
    eval_feats: Sequence[np.ndarray],
    *,
    c_val: float,
    blend_alpha: float,
) -> list[FoldPredictions]:
    ce_clf = LogisticRegression(C=float(c_val), max_iter=1000, solver="lbfgs")
    ce_clf.fit(F_fit, y_fit, sample_weight=w_fit)

    ord_clfs: list[LogisticRegression] = []
    for thr in (1, 2, 3, 4):
        yb = (y_fit > thr).astype(np.int64)
        clf_b = LogisticRegression(C=float(c_val), max_iter=1000, solver="lbfgs")
        clf_b.fit(F_fit, yb, sample_weight=w_fit)
        ord_clfs.append(clf_b)

    results: list[FoldPredictions] = []
    for F_ev in eval_feats:
        p_ce_raw = np.clip(ce_clf.predict_proba(F_ev), 1e-7, 1.0 - 1e-7)
        if ce_clf.classes_.tolist() != [1, 2, 3, 4, 5]:
            full_p = np.full((len(F_ev), 5), 1e-7, dtype=np.float64)
            for col_j, cls_val in enumerate(ce_clf.classes_):
                idx_c = int(cls_val) - 1
                if 0 <= idx_c < 5:
                    full_p[:, idx_c] = p_ce_raw[:, col_j]
            full_p /= full_p.sum(axis=1, keepdims=True)
            p_ce_raw = full_p
        logits_ce = np.log(p_ce_raw)
        logits_ce = logits_ce - logits_ce.mean(axis=1, keepdims=True)

        ord_cols = [clf_b.decision_function(F_ev) for clf_b in ord_clfs]
        logits_ord = np.column_stack(ord_cols).astype(np.float64)
        probs_blend, probs_ce, probs_ord = _logits_to_ce_and_ord_probs(logits_ce, logits_ord, blend_alpha)
        weights_gain = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)
        mu_head = np.clip(probs_blend @ weights_gain, 0.0, 1.0)
        results.append(
            FoldPredictions(
                probs_blend=probs_blend,
                probs_ce=probs_ce,
                probs_ord=probs_ord,
                logits_ce=logits_ce,
                logits_ord=logits_ord,
                mu_head=mu_head,
            )
        )
    return results


def _train_predict_probe_fold(
    X_tr_all: np.ndarray,
    X_te_all: np.ndarray | None,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    w_tr: np.ndarray,
    y_all: np.ndarray,
    ids_all: np.ndarray,
    *,
    id_threshold: int,
    inner_val_frac: float,
    svd_components: int,
    c_grid: Sequence[float],
    blend_alpha: float,
    sel_nll_weight: float,
    sel_auc_weight: float,
    seed: int,
) -> tuple[FoldPredictions, FoldPredictions | None, float]:
    """Tune C on inner validation split strictly inside fold `tr_idx`, then refit on full `tr_idx`."""
    sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
        tr_idx,
        w_tr,
        y_all,
        ids_all,
        id_threshold=id_threshold,
        val_frac=inner_val_frac,
        seed=seed,
    )
    sub_tr_global = tr_idx[sub_tr_pos]
    sub_va_global = tr_idx[sub_va_pos]

    F_sub_tr, [F_sub_va] = _fit_transform_fold_probe_features(
        X_tr_all[sub_tr_global],
        y_all[sub_tr_global],
        sub_tr_w,
        [X_tr_all[sub_va_global]],
        svd_components=svd_components,
        seed=seed,
    )
    y_sub_va = y_all[sub_va_global]
    yw_sub_va = (y_sub_va > 1).astype(np.int64)

    best_c = float(c_grid[0])
    best_sel = float("inf")
    for c_val in c_grid:
        [pred_sv] = _fit_and_predict_ce_ord_logreg(
            F_sub_tr,
            y_all[sub_tr_global],
            sub_tr_w,
            [F_sub_va],
            c_val=float(c_val),
            blend_alpha=blend_alpha,
        )
        val_nll = float(log_loss(y_sub_va, pred_sv.probs_blend, labels=[1, 2, 3, 4, 5]))
        val_auc = (
            float(roc_auc_score(yw_sub_va, np.clip(1.0 - pred_sv.probs_blend[:, 0], 0.0, 1.0)))
            if len(np.unique(yw_sub_va)) > 1
            else 0.5
        )
        sel = sel_nll_weight * val_nll - sel_auc_weight * val_auc
        if sel < best_sel:
            best_sel = sel
            best_c = float(c_val)

    eval_inputs = [X_tr_all[va_idx]] + ([X_te_all] if X_te_all is not None else [])
    F_full_tr, full_evals = _fit_transform_fold_probe_features(
        X_tr_all[tr_idx],
        y_all[tr_idx],
        w_tr,
        eval_inputs,
        svd_components=svd_components,
        seed=seed,
    )
    preds = _fit_and_predict_ce_ord_logreg(
        F_full_tr,
        y_all[tr_idx],
        w_tr,
        full_evals,
        c_val=best_c,
        blend_alpha=blend_alpha,
    )
    val_preds = preds[0]
    te_preds = preds[1] if X_te_all is not None else None
    return val_preds, te_preds, best_c


def train_or_load_llm_frozen_probe(
    model_name: str,
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    *,
    config_path: str | Path = "configs/session12_m5.yaml",
    force_retrain: bool = False,
) -> ModelResult:
    """Extract label-free multi-layer 4B LLM embeddings (once) and train 5-fold L1 + L2 probes."""
    active_cfg = cfg if cfg is not None else load_config(config_path)
    s12 = load_session12_m5_probe_config(active_cfg, config_path=config_path)
    if model_name not in s12["models"]:
        raise KeyError(f"Unknown probe model '{model_name}'. Available: {list(s12['models'].keys())}")

    model_cfg = dict(s12["models"][model_name])
    save_dir = Path(s12["models_s12_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    npz_path = save_dir / f"{model_name}.npz"
    json_path = save_dir / f"{model_name}.json"
    status_path = save_dir / f"{model_name}_status.json"

    if not force_retrain and npz_path.exists() and json_path.exists():
        from src.models.base import load_model_result
        res = load_model_result(model_name, save_dir)
        _LOGGER.info("[%s] Loaded cached M5 frozen probe from %s", model_name, npz_path)
        return res

    base_seed = int(s12["seed"])
    set_global_determinism(base_seed, use_gpu=False)
    id_thresh = int(s12["id_threshold"])
    n_splits = int(s12["n_splits"])
    w_lt713 = float(s12["w_lt713"])
    dup_weight = float(s12["dup_weight"])
    inner_val_frac = float(s12["inner_val_frac"])
    n_trials = int(s12["n_sim_trials"])
    target_eval_n = int(s12["target_eval_n"])

    with resource_monitor(f"train_m5_probe_{model_name}", _LOGGER) as st:
        train_df, test_df, doi_tr_df, doi_te_df, enr_tr, enr_te, deep_v3 = _load_clean_and_enrichment_data(
            active_cfg, s12
        )
        cards_tr, cards_te = build_llm_rich_v4_paper_cards(
            train_df=train_df,
            test_df=test_df,
            doi_train_df=doi_tr_df,
            doi_test_df=doi_te_df,
            enr_tr=enr_tr,
            enr_te=enr_te,
            deep_v3_tr=deep_v3,
            deep_v3_te=deep_v3,
            max_authors=int(model_cfg.get("max_authors_prompt", 6)),
            max_topics=int(model_cfg.get("max_topics_prompt", 5)),
            max_venues=int(model_cfg.get("max_venues_prompt", 4)),
        )
        prompt_style = str(model_cfg["prompt_style"])
        texts_tr = [format_static_probe_prompt(c, prompt_style=prompt_style) for c in cards_tr]
        texts_te = [format_static_probe_prompt(c, prompt_style=prompt_style) for c in cards_te]

        local_dir, active_repo = resolve_local_model_dir(s12["external_llm_models_dir"], model_cfg)
        cache_path = Path(s12["embeddings_s12_dir"]) / f"{model_name}_rich_v4.npz"
        X_tr, X_te, peak_vram_mb = extract_or_load_llm_multilayer_embeddings(
            model_name=model_name,
            local_dir=local_dir,
            texts_tr=texts_tr,
            texts_te=texts_te,
            cache_path=cache_path,
            prompt_style=prompt_style,
            max_length=int(model_cfg.get("max_length", 768)),
            batch_size=int(model_cfg.get("embed_batch_size", 8)),
            mid_layer_offset=int(model_cfg.get("mid_layer_offset", 9)),
            trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
            profile=profile,
            force_reextract=False,
        )

        ids_all = train_df["id"].to_numpy(dtype=np.int64)
        y_all = train_df["Label"].to_numpy(dtype=np.int64)
        splits_l1 = build_joint_2494_l1_splits(
            train_df,
            n_splits=n_splits,
            seed=base_seed,
            w_lt713=w_lt713,
            dup_weight=dup_weight,
            id_threshold=id_thresh,
        )
        splits_l2 = build_layer2_author_group_splits(
            train_df,
            n_splits=n_splits,
            seed=base_seed,
            w_lt713=w_lt713,
            id_threshold=id_thresh,
        )

        svd_components = int(model_cfg.get("svd_components", 192))
        c_grid = [float(x) for x in model_cfg.get("C_grid", [0.003, 0.01, 0.03, 0.1, 0.3])]
        blend_alpha = float(model_cfg.get("ce_ord_blend_alpha", 0.50))
        sel_nll_weight = float(model_cfg.get("sel_nll_weight", 1.0))
        sel_auc_weight = float(model_cfg.get("sel_auc_weight", 0.35))

        l1_va_idx: list[np.ndarray] = []
        l1_va_preds: list[FoldPredictions] = []
        l1_te_preds: list[FoldPredictions] = []
        l1_c_stars: list[float] = []
        for fold_k, sp in enumerate(splits_l1):
            va_arr = np.asarray(sp.val_idx, dtype=np.int64)
            vp, tp, c_star = _train_predict_probe_fold(
                X_tr,
                X_te,
                np.asarray(sp.train_idx, dtype=np.int64),
                va_arr,
                np.asarray(sp.train_weights, dtype=np.float32),
                y_all,
                ids_all,
                id_threshold=id_thresh,
                inner_val_frac=inner_val_frac,
                svd_components=svd_components,
                c_grid=c_grid,
                blend_alpha=blend_alpha,
                sel_nll_weight=sel_nll_weight,
                sel_auc_weight=sel_auc_weight,
                seed=base_seed + fold_k * 10,
            )
            assert tp is not None
            l1_va_idx.append(va_arr)
            l1_va_preds.append(vp)
            l1_te_preds.append(tp)
            l1_c_stars.append(c_star)

        l2_va_idx: list[np.ndarray] = []
        l2_va_preds: list[FoldPredictions] = []
        l2_c_stars: list[float] = []
        for fold_k, sp in enumerate(splits_l2):
            va_arr = np.asarray(sp.val_idx, dtype=np.int64)
            vp, _, c_star = _train_predict_probe_fold(
                X_tr,
                None,
                np.asarray(sp.train_idx, dtype=np.int64),
                va_arr,
                np.asarray(sp.train_weights, dtype=np.float32),
                y_all,
                ids_all,
                id_threshold=id_thresh,
                inner_val_frac=inner_val_frac,
                svd_components=svd_components,
                c_grid=c_grid,
                blend_alpha=blend_alpha,
                sel_nll_weight=sel_nll_weight,
                sel_auc_weight=sel_auc_weight,
                seed=base_seed + 500 + fold_k * 10,
            )
            l2_va_idx.append(va_arr)
            l2_va_preds.append(vp)
            l2_c_stars.append(c_star)

    wall_s = float(st["wall_seconds"])
    res = aggregate_and_save_session7_encoder_result(
        name=model_name,
        family="llm_frozen_probe_m5",
        formulation=f"{prompt_style}_multilayer_svd{svd_components}_proto",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=l1_va_idx,
        l1_val_preds=l1_va_preds,
        l1_test_preds=l1_te_preds,
        l2_val_idx=l2_va_idx,
        l2_val_preds=l2_va_preds,
        n_trials=n_trials,
        seed=base_seed,
        target_eval_n=target_eval_n,
        wall_seconds=wall_s,
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            "active_repo": active_repo,
            "local_subdir": local_dir.name,
            "license": str(model_cfg.get("license", "")),
            "prompt_style": prompt_style,
            "embedding_dim": int(X_tr.shape[1]),
            "svd_components": svd_components,
            "mid_layer_offset": int(model_cfg.get("mid_layer_offset", 9)),
            "c_grid": c_grid,
            "l1_c_stars": l1_c_stars,
            "l2_c_stars": l2_c_stars,
            "peak_vram_mb": peak_vram_mb,
            "extra_s7_keys": list(_EXTRA_S7_ARRAY_KEYS),
        },
        out_dir=save_dir,
    )
    status_path.write_text(
        json.dumps(
            {
                "model": model_name,
                "active_repo": active_repo,
                "local_subdir": local_dir.name,
                "status": "COMPLETED",
                "wall_seconds": round(wall_s, 2),
                "peak_vram_mb": peak_vram_mb,
                "l1_metrics": res.metrics_l1,
                "l2_metrics": res.metrics_l2,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _LOGGER.info(
        "[%s] PROBE COMPLETE | L1 Mean298=%.5f AUC=%.5f CalLL=%.5f | L2 Mean298=%.5f",
        model_name,
        float(res.metrics_l1["mean_298"]),
        float(res.metrics_l1["binary_auc"]),
        float(res.metrics_l1["logloss_cal"]),
        float(res.metrics_l2["mean_298"]),
    )
    return res


def _logits_to_ce_ord_fold_preds(
    ce_probs_raw: np.ndarray,
    logits_ord: np.ndarray,
    blend_alpha: float = 0.5,
) -> FoldPredictions:
    p_ce_raw = np.clip(np.asarray(ce_probs_raw, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    p_ce_raw /= p_ce_raw.sum(axis=1, keepdims=True)
    logits_ce = np.log(p_ce_raw)
    logits_ce = logits_ce - logits_ce.mean(axis=1, keepdims=True)
    probs_blend, probs_ce, probs_ord = _logits_to_ce_and_ord_probs(logits_ce, logits_ord, blend_alpha)
    weights_gain = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)
    mu_head = np.clip(probs_blend @ weights_gain, 0.0, 1.0)
    return FoldPredictions(
        probs_blend=probs_blend,
        probs_ce=probs_ce,
        probs_ord=probs_ord,
        logits_ce=logits_ce,
        logits_ord=np.asarray(logits_ord, dtype=np.float64),
        mu_head=mu_head,
    )


def train_or_load_lgbm_v7_llm4b_fusion(
    cfg: ProjectConfig | None = None,
    *,
    config_path: str | Path = "configs/session12_m5.yaml",
    force_retrain: bool = False,
) -> ModelResult:
    """Anti-DC 4B-LLM + Pure-Tabular fusion GBDT (`165` non-encoder cols + `60` fold-local 4B LLM features)."""
    import lightgbm as lgb

    model_name = "lgbm_v7_llm4b_fusion"
    active_cfg = cfg if cfg is not None else load_config(config_path)
    s12 = load_session12_m5_probe_config(active_cfg, config_path=config_path)
    save_dir = Path(s12["models_s12_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    npz_path = save_dir / f"{model_name}.npz"
    json_path = save_dir / f"{model_name}.json"
    status_path = save_dir / f"{model_name}_status.json"

    if not force_retrain and npz_path.exists() and json_path.exists():
        from src.models.base import load_model_result
        res = load_model_result(model_name, save_dir)
        _LOGGER.info("[%s] Loaded cached M5 4B-LLM fusion model from %s", model_name, npz_path)
        return res

    base_seed = int(s12["seed"])
    set_global_determinism(base_seed, use_gpu=False)
    id_thresh = int(s12["id_threshold"])
    inner_val_frac = float(s12["inner_val_frac"])
    n_trials = int(s12["n_sim_trials"])
    target_eval_n = int(s12["target_eval_n"])
    root = active_cfg.project_root

    s11_l1_path = root / "artifacts/session11/stage2_full2494_v6_l1.npz"
    s11_l2_path = root / "artifacts/session11/stage2_full2494_v6_l2.npz"
    rr_cache_path = Path(s12["embeddings_s12_dir"]) / "llm_qwen3_reranker_4b_probe_rich_v4.npz"
    in_cache_path = Path(s12["embeddings_s12_dir"]) / "llm_qwen3_4b_instruct_probe_rich_v4.npz"
    for p_req in (s11_l1_path, s11_l2_path, rr_cache_path, in_cache_path):
        if not p_req.exists():
            raise FileNotFoundError(f"[{model_name}] Missing required cached artifact: {p_req}")

    with resource_monitor(f"train_m5_{model_name}", _LOGGER) as st:
        train_df, _, _, _, _, _, _ = _load_clean_and_enrichment_data(active_cfg, s12)
        ids_all = train_df["id"].to_numpy(dtype=np.int64)
        y_all = train_df["Label"].to_numpy(dtype=np.int64)

        with np.load(rr_cache_path, allow_pickle=False) as d_rr:
            X_tr_rr = np.asarray(d_rr["X_tr"], dtype=np.float32)
            X_te_rr = np.asarray(d_rr["X_te"], dtype=np.float32)
        with np.load(in_cache_path, allow_pickle=False) as d_in:
            X_tr_in = np.asarray(d_in["X_tr"], dtype=np.float32)
            X_te_in = np.asarray(d_in["X_te"], dtype=np.float32)

        lgb_params = dict(
            n_estimators=700,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=25,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.5,
            reg_alpha=1.0,
            reg_lambda=5.0,
            n_jobs=-1,
            verbose=-1,
        )

        def _fit_fold_lgbm(
            d_npz: Any,
            fold_k: int,
            seed: int,
            is_l1: bool,
        ) -> tuple[np.ndarray, FoldPredictions, FoldPredictions | None]:
            non_enc_mask = np.asarray(d_npz["block_b_mask"], dtype=bool) | np.asarray(
                d_npz["block_c_mask"], dtype=bool
            )
            tr_idx = np.asarray(d_npz[f"train_idx_{fold_k}"], dtype=np.int64)
            va_idx = np.asarray(d_npz[f"val_idx_{fold_k}"], dtype=np.int64)
            w_tr = np.asarray(d_npz[f"train_weights_{fold_k}"], dtype=np.float32)
            X_tab_tr = np.asarray(d_npz[f"X_tr_{fold_k}"][:, non_enc_mask], dtype=np.float32)
            X_tab_va = np.asarray(d_npz[f"X_va_{fold_k}"][:, non_enc_mask], dtype=np.float32)
            X_tab_te = (
                np.asarray(d_npz[f"X_te_{fold_k}"][:, non_enc_mask], dtype=np.float32)
                if is_l1
                else None
            )

            sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
                tr_idx,
                w_tr,
                y_all,
                ids_all,
                id_threshold=id_thresh,
                val_frac=inner_val_frac,
                seed=seed,
            )
            sub_tr_global = tr_idx[sub_tr_pos]
            sub_va_global = tr_idx[sub_va_pos]

            F_rr_sub_tr, [F_rr_sub_va] = _fit_transform_fold_probe_features(
                X_tr_rr[sub_tr_global],
                y_all[sub_tr_global],
                sub_tr_w,
                [X_tr_rr[sub_va_global]],
                svd_components=24,
                seed=seed,
            )
            F_in_sub_tr, [F_in_sub_va] = _fit_transform_fold_probe_features(
                X_tr_in[sub_tr_global],
                y_all[sub_tr_global],
                sub_tr_w,
                [X_tr_in[sub_va_global]],
                svd_components=24,
                seed=seed + 1,
            )
            X_s_tr = np.hstack([X_tab_tr[sub_tr_pos], F_rr_sub_tr, F_in_sub_tr]).astype(np.float32)
            X_s_va = np.hstack([X_tab_tr[sub_va_pos], F_rr_sub_va, F_in_sub_va]).astype(np.float32)
            y_s_tr_0 = y_all[sub_tr_global] - 1
            y_s_va_0 = y_all[sub_va_global] - 1

            ce_es = lgb.LGBMClassifier(objective="multiclass", num_class=5, random_state=seed, **lgb_params)
            ce_es.fit(
                X_s_tr,
                y_s_tr_0,
                sample_weight=sub_tr_w,
                eval_set=[(X_s_va, y_s_va_0)],
                callbacks=[lgb.early_stopping(40, verbose=False)],
            )
            ce_iters = max(40, int(round((ce_es.best_iteration_ or 150) * 1.1)))

            ord_iters: list[int] = []
            for thr in (1, 2, 3, 4):
                yb_tr = (y_all[sub_tr_global] > thr).astype(np.int64)
                yb_va = (y_all[sub_va_global] > thr).astype(np.int64)
                bm = lgb.LGBMClassifier(objective="binary", random_state=seed + thr, **lgb_params)
                bm.fit(
                    X_s_tr,
                    yb_tr,
                    sample_weight=sub_tr_w,
                    eval_set=[(X_s_va, yb_va)],
                    callbacks=[lgb.early_stopping(40, verbose=False)],
                )
                ord_iters.append(max(40, int(round((bm.best_iteration_ or 150) * 1.1))))

            rr_evals = [X_tr_rr[va_idx]] + ([X_te_rr] if is_l1 else [])
            in_evals = [X_tr_in[va_idx]] + ([X_te_in] if is_l1 else [])
            F_rr_tr, rr_out = _fit_transform_fold_probe_features(
                X_tr_rr[tr_idx], y_all[tr_idx], w_tr, rr_evals, svd_components=24, seed=seed
            )
            F_in_tr, in_out = _fit_transform_fold_probe_features(
                X_tr_in[tr_idx], y_all[tr_idx], w_tr, in_evals, svd_components=24, seed=seed + 1
            )
            X_full_tr = np.hstack([X_tab_tr, F_rr_tr, F_in_tr]).astype(np.float32)
            eval_mats = [np.hstack([X_tab_va, rr_out[0], in_out[0]]).astype(np.float32)]
            if is_l1 and X_tab_te is not None:
                eval_mats.append(np.hstack([X_tab_te, rr_out[1], in_out[1]]).astype(np.float32))

            p_ce = dict(lgb_params)
            p_ce["n_estimators"] = ce_iters
            ce_full = lgb.LGBMClassifier(objective="multiclass", num_class=5, random_state=seed, **p_ce)
            ce_full.fit(X_full_tr, y_all[tr_idx] - 1, sample_weight=w_tr)

            ord_full_models: list[Any] = []
            for j, thr in enumerate((1, 2, 3, 4)):
                p_o = dict(lgb_params)
                p_o["n_estimators"] = ord_iters[j]
                om = lgb.LGBMClassifier(objective="binary", random_state=seed + thr, **p_o)
                om.fit(X_full_tr, (y_all[tr_idx] > thr).astype(np.int64), sample_weight=w_tr)
                ord_full_models.append(om)

            fold_preds: list[FoldPredictions] = []
            for mat in eval_mats:
                ce_p = ce_full.predict_proba(mat)
                ord_raw = np.column_stack(
                    [om.predict(mat, raw_score=True) for om in ord_full_models]
                ).astype(np.float64)
                fold_preds.append(_logits_to_ce_ord_fold_preds(ce_p, ord_raw, blend_alpha=0.5))

            return va_idx, fold_preds[0], (fold_preds[1] if len(fold_preds) > 1 else None)

        l1_va_idx: list[np.ndarray] = []
        l1_va_probs: list[np.ndarray] = []
        l1_te_probs: list[np.ndarray] = []
        with np.load(s11_l1_path, allow_pickle=False) as d_l1:
            n_l1 = int(np.asarray(d_l1["n_folds"]).ravel()[0])
            for k in range(n_l1):
                va_arr, vp, tp = _fit_fold_lgbm(d_l1, k, base_seed + k * 10, is_l1=True)
                assert tp is not None
                l1_va_idx.append(va_arr)
                l1_va_probs.append(vp.probs_blend)
                l1_te_probs.append(tp.probs_blend)

        l2_va_idx: list[np.ndarray] = []
        l2_va_probs: list[np.ndarray] = []
        with np.load(s11_l2_path, allow_pickle=False) as d_l2:
            n_l2 = int(np.asarray(d_l2["n_folds"]).ravel()[0])
            for k in range(n_l2):
                va_arr, vp, _ = _fit_fold_lgbm(d_l2, k, base_seed + 500 + k * 10, is_l1=False)
                l2_va_idx.append(va_arr)
                l2_va_probs.append(vp.probs_blend)

    wall_s = float(st["wall_seconds"])
    res = save_all_oof_test_eval_helper(
        name=model_name,
        family="llm_fusion_m5",
        formulation="anti_dc_tab165_plus_qwen3_4b_reranker_instruct_svd24_proto6_lgbm",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=l1_va_idx,
        l1_val_probs=l1_va_probs,
        l1_test_probs=l1_te_probs,
        l2_val_idx=l2_va_idx,
        l2_val_probs=l2_va_probs,
        n_trials=n_trials,
        seed=base_seed,
        target_eval_n=target_eval_n,
        wall_seconds=wall_s,
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            "anti_dc_zero_stage1_oof": True,
            "tabular_cols": 165,
            "llm4b_svd_components_per_backbone": 24,
            "llm4b_proto_cols_per_backbone": 6,
            "total_features": 225,
            "backbones": ["Qwen/Qwen3-Reranker-4B", "Qwen/Qwen3-4B-Instruct-2507"],
        },
        out_dir=save_dir,
    )
    status_path.write_text(
        json.dumps(
            {
                "model": model_name,
                "active_repo": "Qwen/Qwen3-Reranker-4B + Qwen/Qwen3-4B-Instruct-2507",
                "status": "COMPLETED",
                "wall_seconds": round(wall_s, 2),
                "l1_metrics": res.metrics_l1,
                "l2_metrics": res.metrics_l2,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _LOGGER.info(
        "[%s] FUSION COMPLETE | L1 Mean298=%.5f AUC=%.5f CalLL=%.5f | L2 Mean298=%.5f",
        model_name,
        float(res.metrics_l1["mean_298"]),
        float(res.metrics_l1["binary_auc"]),
        float(res.metrics_l1["logloss_cal"]),
        float(res.metrics_l2["mean_298"]),
    )
    return res


def train_or_load_all_frozen_probes(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    *,
    config_path: str | Path = "configs/session12_m5.yaml",
    model_names: Sequence[str] | None = None,
    force_retrain: bool = False,
) -> dict[str, ModelResult]:
    """Train or load all frozen 4B LLM probes sequentially."""
    active_cfg = cfg if cfg is not None else load_config(config_path)
    s12 = load_session12_m5_probe_config(active_cfg, config_path=config_path)
    targets = list(model_names) if model_names is not None else list(s12["models"].keys())
    out: dict[str, ModelResult] = {}
    for name in targets:
        if name == "lgbm_v7_llm4b_fusion":
            out[name] = train_or_load_lgbm_v7_llm4b_fusion(
                cfg=active_cfg,
                config_path=config_path,
                force_retrain=force_retrain,
            )
        else:
            out[name] = train_or_load_llm_frozen_probe(
                model_name=name,
                cfg=active_cfg,
                profile=profile,
                config_path=config_path,
                force_retrain=force_retrain,
            )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Method-5 / Session 12 Multi-Layer Frozen 4B LLM Probe & Fusion")
    parser.add_argument("--config", type=str, default="configs/session12_m5.yaml")
    parser.add_argument("--model", type=str, default="all")
    parser.add_argument("--profile", type=str, default="auto", choices=["auto", "pc", "laptop"])
    parser.add_argument("--force-retrain", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    profile = detect_hardware_profile(force_cpu=(args.profile == "laptop"))
    cfg = load_config(args.config)
    s12 = load_session12_m5_probe_config(cfg, config_path=args.config)
    targets = list(s12["models"].keys()) if args.model == "all" else [args.model]
    train_or_load_all_frozen_probes(
        cfg=cfg,
        profile=profile,
        config_path=args.config,
        model_names=targets,
        force_retrain=bool(args.force_retrain),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
