"""Session 21 WP1: Ultra-Fast TabICL v2 Models on Full dm_v11 + DBLP Sub-Block + 4-Layer Graph Diffusion.

STRICT INVARIANTS:
  - 0 Generative LLMs, 0 Qwen3, 0 PyTorch fine-tuning epochs.
  - Builds two orthogonal TabICL v2 models across ALL 3 CV layers (`L1 repeat-0 5-fold`,
    `L2_legacy 5-fold`, `L2_true_author_group 5-fold`):
      1. `tabicl_v2_pure_dm_v12` (Pure Tabular 0-Encoder, 0-LLM):
         In-fold Top-130 non-collinear (|r| < 0.97) features selected from
         `dm_v11 + dblp_subblock + 4layer_graph_diffusion`.
      2. `tabicl_v2_stage2_nonllm` (Stage-2 In-Context Non-LLM, 0-LLM):
         31 probability/logit/contrast features from the 5 strongest cached non-LLM
         encoders (`<= 568M`) + in-fold Top-80 non-collinear features from
         `dm_v11 + dblp_subblock + 4layer_graph_diffusion` (~111 cols total).
  - Strictly zero-leakage: DBLP Sub-Block TE, 4-Layer Graph Diffusion PPR, and
    Top-K collinearity feature selection run 100% inside each outer fold, with exact
    validation label-perturbation invariance (`delta == 0.0`) verified on L1 Fold 0.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.special import expit, logit, softmax
from scipy.stats import spearmanr
from sklearn.metrics import log_loss, roc_auc_score

from src.features.dblp_subblock_segmentation import (
    compute_subblock_fold_features,
    segment_dblp_subblocks,
)
from src.features.dm_v8_entity_graph_and_tracks import (
    build_dm_v8_context,
    load_session15_dm_settings,
)
from src.features.multilayer_graph_diffusion import (
    build_4layer_unlabeled_graphs,
    compute_multigraph_fold_features,
)
from src.features.s20_clean10f_pipeline import (
    load_all_frozen_embeddings,
    load_session20_settings,
)
from src.models.base import (
    ModelResult,
    evaluate_model_predictions,
    load_model_result,
    probs_to_p_worth_and_mu,
    save_model_result,
)
from src.utils.config import ProjectConfig, load_config, resolve_project_root
from src.utils.hardware_runtime import set_global_determinism

_LOGGER = logging.getLogger(__name__)
_GAINS = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)
# Leave-One-Out (LOO) / self-excluding kNN columns inside legacy dm_v11 caches cause
# cross-row in-context Transformers (TabICL v2) to learn the algebraic LOO inversion
# `LOO(i) - LOO(j) = -(y_i - y_j)/(n-1)` on X_tr and invert on X_va. We replace them
# cleanly with strictly 5-Fold Inner-OOF DBLP Sub-Block & 4-Layer Graph Diffusion!
_LOO_POISON_PREFIXES: tuple[str, ...] = (
    "v8_",
    "v9_inst_",
    "v9_country_",
    "v9_tri_",
    "v9_oof_inst_",
    "oof_te_",
    "oof_loc_",
    "v11_oof_idlag_",
)


def load_session21_dm_settings(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session21_dm.yaml",
) -> dict[str, Any]:
    """Load Session 21 Pure Non-LLM TabICL Fusion YAML settings (0 LLMs)."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    p = Path(config_path)
    yaml_path = p if p.is_absolute() else (root / p)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Session 21 config YAML not found: {yaml_path}")
    with yaml_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    paths_cfg = dict(raw.get("paths", {}) or {})

    def _res(key: str, default_rel: str) -> Path:
        val = raw.get(key, paths_cfg.get(key, default_rel))
        pp = Path(str(val))
        return pp if pp.is_absolute() else (root / pp)

    model_search_dirs = [
        _res("models_s21_dir", "artifacts/session21_dm/models"),
        _res("models_s19_dir", "artifacts/session19_dm/models"),
        _res("models_s18_dir", "artifacts/session18_dm/models"),
        _res("models_s17_dir", "artifacts/session17_dm/models"),
        _res("models_s16_dir", "artifacts/session16_dm/models"),
        _res("models_s15_dir", "artifacts/session15_dm/models"),
        _res("models_s11_dir", "artifacts/session11/models"),
        _res("models_s10_dir", "artifacts/session10/models"),
        _res("models_s9_dir", "artifacts/session9/models"),
        _res("models_s8_dir", "artifacts/session8/models"),
        _res("models_s7_dir", "artifacts/session7/models"),
        _res("models_s6_dir", "artifacts/session6/models"),
        _res("models_s5_dir", "artifacts/session5/models"),
        _res("models_s4_final_dir", "artifacts/session4/models_final"),
        _res("models_s4_dir", "artifacts/session4/models"),
    ]
    return {
        "raw": raw,
        "yaml_path": yaml_path,
        "project_root": root,
        "seed": int(raw.get("seed", 42)),
        "id_threshold": int(raw.get("id_threshold", 713)),
        "artifacts_dir": _res("artifacts_dir", "artifacts/session1"),
        "artifacts_s18_dir": _res("artifacts_s18_dir", "artifacts/session18_dm"),
        "artifacts_s19_dir": _res("artifacts_s19_dir", "artifacts/session19_dm"),
        "artifacts_s20_dir": _res("artifacts_s20_dir", "artifacts/session20_fast"),
        "artifacts_s21_dir": _res("artifacts_s21_dir", "artifacts/session21_dm"),
        "embeddings_s5_dir": _res("embeddings_s5_dir", "artifacts/session5/embeddings"),
        "embeddings_s17_dir": _res("embeddings_s17_dir", "artifacts/session17_dm/embeddings"),
        "models_s21_dir": _res("models_s21_dir", "artifacts/session21_dm/models"),
        "external_enrichment_path": _res("external_enrichment_path", "data/external/scholarly_enrichment.parquet"),
        "deep_enrichment_v3_path": _res("deep_enrichment_v3_path", "data/external/deep_scholarly_v3.parquet"),
        "deep_enrichment_v4_path": _res("deep_enrichment_v4_path", "data/external/deep_scholarly_v4.parquet"),
        "deep_enrichment_v5_path": _res("deep_enrichment_v5_path", "data/external/deep_scholarly_v5_struct.parquet"),
        "audit_xlsx_s21": _res("audit_xlsx_s21", "reports/tables/session21_pure_dm_tabicl_audit.xlsx"),
        "model_search_dirs": model_search_dirs,
        "tabicl_s21_models": dict(raw.get("tabicl_s21_models", {}) or {}),
        "optimization_s21_dm": dict(raw.get("optimization_s21_dm", {}) or {}),
    }


def _find_model_dir(name: str, search_dirs: Sequence[Path]) -> Path | None:
    for d in search_dirs:
        if (d / f"{name}.json").exists() and (d / f"{name}.npz").exists():
            return d
    return None


def _sanitize_p5(p: np.ndarray) -> np.ndarray:
    arr = np.asarray(p, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.2, posinf=0.2, neginf=0.2)
    arr = np.clip(arr, 1e-6, 1.0)
    return arr / np.sum(arr, axis=1, keepdims=True)


def _reconcile_p5_with_worth_and_gain(
    p5: np.ndarray,
    p_worth: np.ndarray,
    mu_gain: np.ndarray,
    *,
    w_worth: float = 0.35,
    w_gain: float = 0.25,
) -> np.ndarray:
    """Fuse 5-class probabilities with binary worth and continuous gain heads cleanly."""
    p5_s = _sanitize_p5(p5)
    pw_5 = np.clip(1.0 - p5_s[:, 0], 1e-5, 1.0 - 1e-5)
    pw_b = np.clip(np.asarray(p_worth, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    pw_fused = expit((1.0 - w_worth) * logit(pw_5) + w_worth * logit(pw_b))

    pos_p = p5_s[:, 1:]
    pos_sum = np.maximum(np.sum(pos_p, axis=1, keepdims=True), 1e-8)
    cond = pos_p / pos_sum
    if w_gain > 0.0:
        # Tilt conditional distribution slightly toward TabICLRegressor's expected gain
        cur_cond_mu = cond @ _GAINS[1:]
        tgt_cond_mu = np.clip(np.asarray(mu_gain, dtype=np.float64) / np.maximum(pw_fused, 0.08), 0.25, 1.0)
        delta_mu = np.clip(tgt_cond_mu - cur_cond_mu, -0.25, 0.25)
        tilt = np.exp((w_gain * 3.0) * delta_mu[:, None] * (_GAINS[1:][None, :] - 0.625))
        cond = cond * tilt
        cond = cond / np.maximum(np.sum(cond, axis=1, keepdims=True), 1e-8)

    out = np.zeros_like(p5_s)
    out[:, 0] = 1.0 - pw_fused
    out[:, 1:] = pw_fused[:, None] * cond
    return _sanitize_p5(out)


def _select_top_k_noncollinear_infold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    ids_tr: np.ndarray,
    feat_names: Sequence[str],
    *,
    top_k: int = 130,
    max_corr: float = 0.97,
    id_threshold: int = 713,
    force_keep_prefixes: tuple[str, ...] = ("venue_", "sub_venue_", "sb_te_", "mg_comb_a35_", "is_non_paper"),
) -> np.ndarray:
    """Strictly in-fold univariate relevance + greedy collinearity pruning (|r| < max_corr)."""
    X_clean = np.nan_to_num(np.asarray(X_tr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    ge_mask = np.asarray(ids_tr, dtype=np.int64) >= int(id_threshold)
    X_eval = X_clean[ge_mask] if int(np.sum(ge_mask)) >= 100 else X_clean
    y_eval = np.asarray(y_tr, dtype=np.int64)[ge_mask] if int(np.sum(ge_mask)) >= 100 else np.asarray(y_tr, dtype=np.int64)
    yw = (y_eval > 1).astype(np.int64)

    n_cols = X_eval.shape[1]
    stds = np.std(X_eval, axis=0)
    valid = stds > 1e-9

    scores = np.zeros(n_cols, dtype=np.float64)
    for j in range(n_cols):
        if not valid[j]:
            continue
        col = X_eval[:, j]
        try:
            auc = abs(2.0 * float(roc_auc_score(yw, col)) - 1.0)
        except Exception:
            auc = 0.0
        try:
            rho = abs(float(spearmanr(y_eval, col).statistic))
            if not np.isfinite(rho):
                rho = 0.0
        except Exception:
            rho = 0.0
        scores[j] = 0.55 * auc + 0.45 * rho

    # Standardize valid cols once for fast correlation dot-products
    X_norm = np.zeros_like(X_eval)
    X_norm[:, valid] = (X_eval[:, valid] - np.mean(X_eval[:, valid], axis=0, keepdims=True)) / stds[None, valid]
    inv_n = 1.0 / max(1, X_eval.shape[0])

    selected: list[int] = []
    sel_vecs: list[np.ndarray] = []

    def _try_add(idx: int) -> None:
        if not valid[idx] or idx in selected:
            return
        v = X_norm[:, idx]
        if sel_vecs:
            corrs = np.abs(np.dot(np.asarray(sel_vecs), v) * inv_n)
            if float(np.max(corrs)) >= float(max_corr):
                return
        selected.append(idx)
        sel_vecs.append(v)

    # Anchor priority columns first (venue/subblock/multigraph core)
    anchor_candidates = [
        j for j, nm in enumerate(feat_names)
        if valid[j] and any(str(nm).startswith(pref) for pref in force_keep_prefixes)
    ]
    anchor_candidates.sort(key=lambda j: scores[j], reverse=True)
    for j in anchor_candidates[:24]:
        _try_add(j)

    order = np.argsort(-scores)
    for j in order.tolist():
        if len(selected) >= int(top_k):
            break
        _try_add(j)

    return np.asarray(selected, dtype=np.int64)


def _load_5_cached_encoders_all_layers(
    encoder_names: Sequence[str],
    search_dirs: Sequence[Path],
) -> dict[str, dict[str, np.ndarray]]:
    """Load strictly Non-LLM cached encoders across L1 (ge713), L2_legacy, L2_true, and Test."""
    out: dict[str, dict[str, np.ndarray]] = {}
    for nm in encoder_names:
        low = str(nm).lower()
        if "llm_" in low or "qwen" in low or "gemma" in low or "nemotron" in low:
            raise ValueError(f"Session 21 WP1 forbids LLM encoder: {nm}")
        d = _find_model_dir(nm, search_dirs)
        if d is None:
            raise FileNotFoundError(f"Cached encoder '{nm}' not found in {search_dirs}")
        res = load_model_result(nm, d)
        p_l1 = _sanitize_p5(res.oof_probs_l1)
        p_te = _sanitize_p5(res.test_probs_l1)
        p_l2 = _sanitize_p5(res.oof_probs_l2)
        l2t_p = d / f"{nm}_l2_true.npz"
        if l2t_p.exists():
            with np.load(l2t_p) as zt:
                p_l2t = _sanitize_p5(zt["oof_probs_l2_true"])
        else:
            p_l2t = p_l2.copy()
        out[nm] = {"l1": p_l1, "l2_legacy": p_l2, "l2_true": p_l2t, "test": p_te}
    return out


def _build_encoder_block_matrix(
    enc_map: dict[str, dict[str, np.ndarray]],
    encoder_names: Sequence[str],
    layer_key: str,
) -> tuple[np.ndarray, list[str]]:
    """Construct compact 31-col encoder representation (5 per encoder + 6 consensus/contrasts)."""
    cols: list[np.ndarray] = []
    names: list[str] = []
    pws_all: list[np.ndarray] = []
    mus_map: dict[str, np.ndarray] = {}
    log_ps: list[np.ndarray] = []

    for nm in encoder_names:
        p = enc_map[nm][layer_key]
        pw = np.clip(1.0 - p[:, 0], 1e-5, 1.0 - 1e-5)
        mu = np.clip(p @ _GAINS, 0.0, 1.0)
        lpw = logit(pw)
        p5 = p[:, 4]
        ent = -np.sum(p * np.log(np.clip(p, 1e-7, 1.0)), axis=1)
        cols.extend([pw, mu, lpw, p5, ent])
        short = nm.replace("ft_", "")
        names.extend([f"enc_{short}_pw", f"enc_{short}_mu", f"enc_{short}_lpw", f"enc_{short}_p5", f"enc_{short}_ent"])
        pws_all.append(pw)
        mus_map[nm] = mu
        log_ps.append(np.log(np.clip(p, 1e-6, 1.0)))

    # Geometric consensus across 5 encoders
    mean_log = np.mean(log_ps, axis=0)
    cons_p = _sanitize_p5(softmax(mean_log, axis=1))
    cons_pw = np.clip(1.0 - cons_p[:, 0], 1e-5, 1.0 - 1e-5)
    cons_mu = np.clip(cons_p @ _GAINS, 0.0, 1.0)
    std_pw = np.std(np.column_stack(pws_all), axis=1)
    mu_mat = np.column_stack([mus_map[k] for k in encoder_names])
    mu_spread = np.max(mu_mat, axis=1) - np.min(mu_mat, axis=1)

    ce_rag_minus_pers = (
        mus_map["ft_ce_rag_exemplar_bgem3_v12"] - mus_map["ft_ce_pair_persona_bgem3_v11_v4_3seed"]
        if ("ft_ce_rag_exemplar_bgem3_v12" in mus_map and "ft_ce_pair_persona_bgem3_v11_v4_3seed" in mus_map)
        else np.zeros_like(cons_mu)
    )
    ce_keys = [k for k in encoder_names if "_ce_" in k or "cross_encoder" in k]
    bi_keys = [k for k in encoder_names if k not in ce_keys]
    ce_minus_bi = (
        np.mean([mus_map[k] for k in ce_keys], axis=0) - np.mean([mus_map[k] for k in bi_keys], axis=0)
        if (ce_keys and bi_keys)
        else np.zeros_like(cons_mu)
    )

    cols.extend([cons_pw, cons_mu, std_pw, mu_spread, ce_rag_minus_pers, ce_minus_bi])
    names.extend([
        "enc_cons_pw",
        "enc_cons_mu",
        "enc_std_pw",
        "enc_mu_spread",
        "enc_ce_rag_minus_persona_mu",
        "enc_ce_minus_bi_mu",
    ])
    return np.column_stack(cols).astype(np.float32), names


def _fit_predict_tabicl_triple(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_eval: np.ndarray,
    *,
    device: str,
    n_estimators: int,
    seed: int,
    w_worth: float,
    w_gain: float,
) -> np.ndarray:
    from tabicl import TabICLClassifier, TabICLRegressor

    X_tr_c = np.nan_to_num(np.asarray(X_tr, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    X_ev_c = np.nan_to_num(np.asarray(X_eval, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y_tr_i = np.asarray(y_tr, dtype=np.int64)
    yw_tr = (y_tr_i > 1).astype(np.int64)
    yg_tr = _GAINS[np.clip(y_tr_i - 1, 0, 4)].astype(np.float32)

    clf5 = TabICLClassifier(device=device, n_estimators=n_estimators, random_state=seed, verbose=False)
    clf5.fit(X_tr_c, y_tr_i)
    p5_ev = clf5.predict_proba(X_ev_c)

    clfb = TabICLClassifier(device=device, n_estimators=n_estimators, random_state=seed + 100, verbose=False)
    clfb.fit(X_tr_c, yw_tr)
    pw_ev = clfb.predict_proba(X_ev_c)[:, 1]

    reg = TabICLRegressor(device=device, n_estimators=n_estimators, random_state=seed + 200, verbose=False)
    reg.fit(X_tr_c, yg_tr)
    mg_ev = reg.predict(X_ev_c)

    return _reconcile_p5_with_worth_and_gain(p5_ev, pw_ev, mg_ev, w_worth=w_worth, w_gain=w_gain)


def _compute_venue_aucs(y_ge: np.ndarray, p_ge: np.ndarray, venues_ge: np.ndarray) -> dict[str, float]:
    yw = (y_ge > 1).astype(np.int64)
    pw = 1.0 - p_ge[:, 0]
    out: dict[str, float] = {}
    for v in ("cav", "kr", "lics", "lpnmr"):
        m = venues_ge == v
        if int(np.sum(m)) > 5 and len(np.unique(yw[m])) == 2:
            out[v] = round(float(roc_auc_score(yw[m], pw[m])), 5)
    return out


def run_session21_wp1_tabicl_models(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session21_dm.yaml",
) -> dict[str, Any]:
    """Build augmented zero-leakage folds and run both TabICL v2 models across L1/L2_legacy/L2_true."""
    t_total = time.perf_counter()
    eff_cfg = cfg if cfg is not None else load_config()
    s21 = load_session21_dm_settings(eff_cfg, config_path=config_path)
    m_cfg = s21["tabicl_s21_models"]
    seed = int(s21["seed"])
    id_thresh = int(s21["id_threshold"])
    set_global_determinism(seed, use_gpu=torch.cuda.is_available())

    out_dir = Path(s21["artifacts_s21_dir"])
    models_dir = Path(s21["models_s21_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    use_gpu = bool(m_cfg.get("use_gpu_if_available", True)) and torch.cuda.is_available()
    device = "cuda" if use_gpu else "cpu"
    n_est = int(m_cfg.get("n_estimators", 8))
    max_corr = float(m_cfg.get("max_corr_prune", 0.97))
    pure_top_k = int(m_cfg.get("pure_top_k_features", 130))
    s2_top_k_dm = int(m_cfg.get("stage2_top_k_dm_features", 80))
    w_worth = float(m_cfg.get("reconcile_w_worth", 0.35))
    w_gain = float(m_cfg.get("reconcile_w_gain", 0.25))
    pure_ge_w = float(m_cfg.get("pure_ge713_blend_weight", 0.55))

    _LOGGER.info("Session 21 WP1 starting | device=%s | n_estimators=%d", device, n_est)

    # 1. Load symmetrically cleaned frames + external scholarly caches for unlabeled DBLP Sub-Block & 4-Layer Graph
    t_prep = time.perf_counter()
    tr_clean_p = s21["project_root"] / str(m_cfg.get("clean_v20_train_path", "artifacts/session20_fast/train_clean_v20.parquet"))
    te_clean_p = s21["project_root"] / str(m_cfg.get("clean_v20_test_path", "artifacts/session20_fast/test_clean_v20.parquet"))
    train_df = pd.read_parquet(tr_clean_p)
    test_df = pd.read_parquet(te_clean_p)
    n_tr = len(train_df)
    n_te = len(test_df)

    enr_df = pd.read_parquet(s21["external_enrichment_path"])
    v3_df = pd.read_parquet(s21["deep_enrichment_v3_path"])
    v4_df = pd.read_parquet(s21["deep_enrichment_v4_path"])
    v5_df = pd.read_parquet(s21["deep_enrichment_v5_path"])

    def _align_ext(df: pd.DataFrame) -> pd.DataFrame:
        tr_p = df[df["split"] == "train"].sort_values("row_idx").reset_index(drop=True)
        te_p = df[df["split"] == "test"].sort_values("row_idx").reset_index(drop=True)
        return pd.concat([tr_p, te_p], ignore_index=True)

    enr_all = _align_ext(enr_df)
    v3_all = _align_ext(v3_df)
    v4_all = _align_ext(v4_df)
    v5_all = _align_ext(v5_df)

    seg = segment_dblp_subblocks(train_df, test_df, enr_all, v5_all)
    s20_cfg = load_session20_settings(eff_cfg)
    s15_cfg = load_session15_dm_settings(eff_cfg)
    dm8_ctx = build_dm_v8_context(train_df, test_df, s15_cfg)
    frozen_embs = load_all_frozen_embeddings(s20_cfg, n_tr=n_tr, n_te=n_te)
    ids_all_3090 = np.concatenate([
        train_df["id"].to_numpy(dtype=np.int64),
        test_df["id"].to_numpy(dtype=np.int64),
    ])
    venues_all = np.concatenate([
        train_df["venue"].fillna("unknown").astype(str).str.strip().str.lower().to_numpy(dtype=object),
        test_df["venue"].fillna("unknown").astype(str).str.strip().str.lower().to_numpy(dtype=object),
    ])
    graph_ctx = build_4layer_unlabeled_graphs(
        frozen_embs_all=frozen_embs,
        author_entities=dm8_ctx["author_entities"],
        joint_bib_cocit_tfidf=dm8_ctx["joint_bib_cocit_tfidf"],
        v4_all=v4_all,
        subblock_ids=seg["subblock_ids"],
        ids_all=ids_all_3090,
        venues_all=venues_all,
    )
    y_all_df = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all_df = train_df["id"].to_numpy(dtype=np.int64)
    ge_mask_all = ids_all_df >= id_thresh
    ids_ge = ids_all_df[ge_mask_all]
    y_ge = y_all_df[ge_mask_all]
    fzm_ge = train_df["is_non_paper_header"].to_numpy(dtype=bool)[ge_mask_all]
    venues_ge = venues_all[:n_tr][ge_mask_all]

    # 2. Load 5 cached non-LLM encoders
    enc_names = list(m_cfg.get("stage2_cached_encoders", []))
    enc_map = _load_5_cached_encoders_all_layers(enc_names, s21["model_search_dirs"])
    enc_X_te, enc_feat_names = _build_encoder_block_matrix(enc_map, enc_names, "test")
    enc_X_by_layer = {
        lk: _build_encoder_block_matrix(enc_map, enc_names, lk)[0]
        for lk in ("l1", "l2_legacy", "l2_true")
    }
    _LOGGER.info("Prepared DBLP Sub-Block, 4-Layer Graph & 5 cached encoders (%d cols) in %.2fs", len(enc_feat_names), time.perf_counter() - t_prep)

    # 3. Helper to build fold-augmented matrices for each layer (strictly zero-leakage)
    layer_paths = {
        "l1": s21["project_root"] / str(m_cfg["dm_v11_l1_path"]),
        "l2_legacy": s21["project_root"] / str(m_cfg["dm_v11_l2_legacy_path"]),
        "l2_true": s21["project_root"] / str(m_cfg["dm_v11_l2_true_path"]),
    }
    sb_m = float(m_cfg.get("subblock_te_m", 3.0))
    sb_if = int(m_cfg.get("subblock_inner_folds", 5))
    mg_alphas = tuple(float(a) for a in m_cfg.get("multigraph_alphas", [0.15, 0.35, 0.60]))
    mg_iters = int(m_cfg.get("multigraph_n_iters", 15))
    mg_if = int(m_cfg.get("multigraph_inner_folds", 5))

    leakage_audit: dict[str, float] = {}
    aug_cache: dict[str, list[dict[str, Any]]] = {}

    t_aug = time.perf_counter()
    for lk, z_path in layer_paths.items():
        with np.load(z_path, allow_pickle=True) as z:
            n_folds_tot = int(z["n_folds"][0])
            dm_names = [str(c) for c in z["feature_names"].tolist()]
            ids_all_z = z["ids_all"].astype(np.int64)
            y_all_z = z["y_all"].astype(np.int64)
            g2ge = z["global_to_ge"].astype(np.int64)
            assert np.array_equal(ids_all_z, ids_all_df), f"ID mismatch in {z_path}"

            if lk == "l1" and bool(m_cfg.get("l1_repeat_0_only", True)):
                fold_indices = [i for i in range(n_folds_tot) if int(z[f"repeat_idx_{i}"]) == 0]
            else:
                fold_indices = list(range(n_folds_tot))

            layer_folds: list[dict[str, Any]] = []
            for f_pos, f_idx in enumerate(fold_indices):
                tr_idx = z[f"train_idx_{f_idx}"].astype(np.int64)
                va_idx = z[f"val_idx_{f_idx}"].astype(np.int64)
                X_dm_tr = z[f"X_tr_{f_idx}"].astype(np.float32)
                X_dm_va = z[f"X_va_{f_idx}"].astype(np.float32)
                X_dm_te = z[f"X_te_{f_idx}"].astype(np.float32)

                sb_tr, sb_va, sb_te, sb_names = compute_subblock_fold_features(
                    seg, y_all_z, venues_all, tr_idx, va_idx, n_tr,
                    te_smoothing_m=sb_m, inner_te_folds=sb_if, seed=seed + f_pos,
                )
                mg_tr, mg_va, mg_te, mg_names = compute_multigraph_fold_features(
                    graph_ctx, y_all_z, tr_idx, va_idx, n_tr,
                    alphas=mg_alphas, n_iters=mg_iters, inner_folds=mg_if, seed=seed + 100 + f_pos,
                )
                # Keep compact high-signal multigraph columns (*_worth, *_gain, *_p1, *_p5)
                keep_mg = [j for j, c in enumerate(mg_names) if c.endswith(("_worth", "_gain", "_p1", "_p5"))]
                mg_names_k = [mg_names[j] for j in keep_mg]
                mg_tr_k, mg_va_k, mg_te_k = mg_tr[:, keep_mg], mg_va[:, keep_mg], mg_te[:, keep_mg]

                # Exact validation label-perturbation leakage check on L1 Fold 0
                if lk == "l1" and f_pos == 0:
                    y_pert = y_all_z.copy()
                    y_pert[va_idx] = 6 - y_pert[va_idx]
                    _, sb_va_p, sb_te_p, _ = compute_subblock_fold_features(
                        seg, y_pert, venues_all, tr_idx, va_idx, n_tr,
                        te_smoothing_m=sb_m, inner_te_folds=sb_if, seed=seed + f_pos,
                    )
                    _, mg_va_p, mg_te_p, _ = compute_multigraph_fold_features(
                        graph_ctx, y_pert, tr_idx, va_idx, n_tr,
                        alphas=mg_alphas, n_iters=mg_iters, inner_folds=mg_if, seed=seed + 100 + f_pos,
                    )
                    leakage_audit["dblp_subblock_val_perturbation_delta"] = float(
                        max(np.max(np.abs(sb_va - sb_va_p)), np.max(np.abs(sb_te - sb_te_p)))
                    )
                    leakage_audit["multilayer_graph_val_perturbation_delta"] = float(
                        max(np.max(np.abs(mg_va - mg_va_p)), np.max(np.abs(mg_te - mg_te_p)))
                    )
                    assert leakage_audit["dblp_subblock_val_perturbation_delta"] == 0.0
                    assert leakage_audit["multilayer_graph_val_perturbation_delta"] == 0.0

                is_ge_tr = (ids_all_z[tr_idx] >= id_thresh).astype(np.float32)[:, None]
                is_ge_va = np.ones((len(va_idx), 1), dtype=np.float32)
                is_ge_te = np.ones((n_te, 1), dtype=np.float32)

                # Filter out legacy LOO-computed dm_v11 columns that induce LOO-inversion in TabICL v2's
                # cross-row self-attention (replaced cleanly by 5-fold inner-OOF sb_* and mg_*!)
                clean_dm_idx = np.array(
                    [j for j, nm in enumerate(dm_names) if not any(nm.startswith(p) for p in _LOO_POISON_PREFIXES)],
                    dtype=np.int64,
                )
                dm_names_clean = [dm_names[j] for j in clean_dm_idx]
                X_tr_aug = np.hstack([X_dm_tr[:, clean_dm_idx], sb_tr, mg_tr_k, is_ge_tr]).astype(np.float32)
                X_va_aug = np.hstack([X_dm_va[:, clean_dm_idx], sb_va, mg_va_k, is_ge_va]).astype(np.float32)
                X_te_aug = np.hstack([X_dm_te[:, clean_dm_idx], sb_te, mg_te_k, is_ge_te]).astype(np.float32)
                aug_names = dm_names_clean + sb_names + mg_names_k + ["is_ge713_flag"]

                sel_pure = _select_top_k_noncollinear_infold(
                    X_tr_aug, y_all_z[tr_idx], ids_all_z[tr_idx], aug_names,
                    top_k=pure_top_k, max_corr=max_corr, id_threshold=id_thresh,
                )
                sel_s2_dm = sel_pure[: min(s2_top_k_dm, len(sel_pure))]

                layer_folds.append({
                    "f_pos": f_pos,
                    "tr_idx": tr_idx,
                    "va_idx": va_idx,
                    "va_ge": g2ge[va_idx],
                    "tr_ge_mask": ids_all_z[tr_idx] >= id_thresh,
                    "tr_ge_pos": g2ge[tr_idx[ids_all_z[tr_idx] >= id_thresh]],
                    "y_tr": y_all_z[tr_idx],
                    "X_tr_pure": X_tr_aug[:, sel_pure],
                    "X_va_pure": X_va_aug[:, sel_pure],
                    "X_te_pure": X_te_aug[:, sel_pure],
                    "X_tr_s2dm": X_tr_aug[:, sel_s2_dm],
                    "X_va_s2dm": X_va_aug[:, sel_s2_dm],
                    "X_te_s2dm": X_te_aug[:, sel_s2_dm],
                    "n_aug_cols": len(aug_names),
                    "n_pure_cols": len(sel_pure),
                    "n_s2_dm_cols": len(sel_s2_dm),
                })
            aug_cache[lk] = layer_folds
    _LOGGER.info("Built zero-leakage augmented folds (L1/L2_legacy/L2_true) in %.2fs | leakage=%s", time.perf_counter() - t_aug, leakage_audit)

    # -----------------------------------------------------------------------
    # Model 1: tabicl_v2_pure_dm_v12 (Pure Tabular 0-Encoder, 0-LLM)
    # -----------------------------------------------------------------------
    t_m1 = time.perf_counter()
    pure_oof: dict[str, np.ndarray] = {}
    pure_te: dict[str, np.ndarray] = {}
    for lk in ("l1", "l2_legacy", "l2_true"):
        folds = aug_cache[lk]
        oof_ge = np.zeros((len(ids_ge), 5), dtype=np.float64)
        te_acc = np.zeros((n_te, 5), dtype=np.float64)
        for fd in folds:
            X_ev = np.vstack([fd["X_va_pure"], fd["X_te_pure"]])
            n_va = len(fd["va_ge"])

            # Domain-clean ge713 view (0 iclp prior shift)
            ge_m = fd["tr_ge_mask"]
            p_ge_view = _fit_predict_tabicl_triple(
                fd["X_tr_pure"][ge_m], fd["y_tr"][ge_m], X_ev,
                device=device, n_estimators=n_est, seed=seed + 10 * fd["f_pos"],
                w_worth=w_worth, w_gain=w_gain,
            )
            # Full-2494 view (with is_ge713_flag for extra kr/lpnmr knowledge)
            p_all_view = _fit_predict_tabicl_triple(
                fd["X_tr_pure"], fd["y_tr"], X_ev,
                device=device, n_estimators=n_est, seed=seed + 50 + 10 * fd["f_pos"],
                w_worth=w_worth, w_gain=w_gain,
            )
            p_blend = _sanitize_p5(softmax(
                pure_ge_w * np.log(p_ge_view) + (1.0 - pure_ge_w) * np.log(p_all_view), axis=1
            ))
            oof_ge[fd["va_ge"]] = p_blend[:n_va]
            te_acc += p_blend[n_va:] / float(len(folds))
        pure_oof[lk] = _sanitize_p5(oof_ge)
        pure_te[lk] = _sanitize_p5(te_acc)
    wall_m1 = round(time.perf_counter() - t_m1, 2)

    m1_l1_metrics = evaluate_model_predictions(ids_ge, y_ge, fzm_ge, pure_oof["l1"], n_trials=1000, seed=seed)
    m1_l2_metrics = evaluate_model_predictions(ids_ge, y_ge, fzm_ge, pure_oof["l2_legacy"], n_trials=1000, seed=seed)
    m1_l2t_metrics = evaluate_model_predictions(ids_ge, y_ge, fzm_ge, pure_oof["l2_true"], n_trials=1000, seed=seed)
    m1_l1_metrics["venue_aucs"] = _compute_venue_aucs(y_ge, pure_oof["l1"], venues_ge)
    m1_l2t_metrics["venue_aucs"] = _compute_venue_aucs(y_ge, pure_oof["l2_true"], venues_ge)

    pw_l1, mu_l1 = probs_to_p_worth_and_mu(pure_oof["l1"])
    pw_te, mu_te = probs_to_p_worth_and_mu(pure_te["l1"])
    pw_l2, mu_l2 = probs_to_p_worth_and_mu(pure_oof["l2_legacy"])
    pw_l2t, mu_l2t = probs_to_p_worth_and_mu(pure_oof["l2_true"])
    res_m1 = ModelResult(
        name="tabicl_v2_pure_dm_v12",
        family="tabular_foundation_tabicl_v2_pure",
        formulation="incontext_5class_plus_worth_plus_gain_top130_dm_v11_sb_mg",
        oof_probs_l1=pure_oof["l1"],
        oof_p_worth_l1=pw_l1,
        oof_mu_gain_l1=mu_l1,
        test_probs_l1=pure_te["l1"],
        test_p_worth_l1=pw_te,
        test_mu_gain_l1=mu_te,
        oof_probs_l2=pure_oof["l2_legacy"],
        oof_p_worth_l2=pw_l2,
        oof_mu_gain_l2=mu_l2,
        metrics_l1=m1_l1_metrics,
        metrics_l2=m1_l2_metrics,
        wall_seconds=wall_m1,
        params={
            "n_estimators": n_est,
            "top_k": pure_top_k,
            "max_corr_prune": max_corr,
            "pure_ge713_blend_weight": pure_ge_w,
            "l2_true_metrics": m1_l2t_metrics,
        },
    )
    save_model_result(res_m1, models_dir)
    np.savez_compressed(
        models_dir / "tabicl_v2_pure_dm_v12_l2_true.npz",
        oof_probs_l2_true=pure_oof["l2_true"],
        oof_p_worth_l2_true=pw_l2t,
        oof_mu_gain_l2_true=mu_l2t,
        test_probs_l2_true=pure_te["l2_true"],
    )
    _LOGGER.info(
        "DONE tabicl_v2_pure_dm_v12 in %.1fs | L1 AUC=%.5f | L1 298=%.5f | CalLL=%.5f | L2_leg=%.5f | L2_true=%.5f (AUC=%.5f)",
        wall_m1, m1_l1_metrics["binary_auc"], m1_l1_metrics["mean_298"], m1_l1_metrics["logloss_cal"],
        m1_l2_metrics["mean_298"], m1_l2t_metrics["mean_298"], m1_l2t_metrics["binary_auc"],
    )

    # -----------------------------------------------------------------------
    # Model 2: tabicl_v2_stage2_nonllm (Stage-2 In-Context Non-LLM, 0-LLM)
    # -----------------------------------------------------------------------
    t_m2 = time.perf_counter()
    s2_oof: dict[str, np.ndarray] = {}
    s2_te: dict[str, np.ndarray] = {}
    for lk in ("l1", "l2_legacy", "l2_true"):
        folds = aug_cache[lk]
        enc_layer_mat = enc_X_by_layer[lk]
        oof_ge = np.zeros((len(ids_ge), 5), dtype=np.float64)
        te_acc = np.zeros((n_te, 5), dtype=np.float64)
        for fd in folds:
            ge_m = fd["tr_ge_mask"]
            tr_ge_pos = fd["tr_ge_pos"]
            va_ge_pos = fd["va_ge"]
            y_tr_ge = fd["y_tr"][ge_m]

            X_tr_s2 = np.hstack([enc_layer_mat[tr_ge_pos], fd["X_tr_s2dm"][ge_m]]).astype(np.float32)
            X_va_s2 = np.hstack([enc_layer_mat[va_ge_pos], fd["X_va_s2dm"]]).astype(np.float32)
            X_te_s2 = np.hstack([enc_X_te, fd["X_te_s2dm"]]).astype(np.float32)
            X_ev_s2 = np.vstack([X_va_s2, X_te_s2])
            n_va = len(va_ge_pos)

            p_ev = _fit_predict_tabicl_triple(
                X_tr_s2, y_tr_ge, X_ev_s2,
                device=device, n_estimators=n_est, seed=seed + 300 + 10 * fd["f_pos"],
                w_worth=w_worth, w_gain=w_gain,
            )
            oof_ge[va_ge_pos] = p_ev[:n_va]
            te_acc += p_ev[n_va:] / float(len(folds))
        s2_oof[lk] = _sanitize_p5(oof_ge)
        s2_te[lk] = _sanitize_p5(te_acc)
    wall_m2 = round(time.perf_counter() - t_m2, 2)

    m2_l1_metrics = evaluate_model_predictions(ids_ge, y_ge, fzm_ge, s2_oof["l1"], n_trials=1000, seed=seed)
    m2_l2_metrics = evaluate_model_predictions(ids_ge, y_ge, fzm_ge, s2_oof["l2_legacy"], n_trials=1000, seed=seed)
    m2_l2t_metrics = evaluate_model_predictions(ids_ge, y_ge, fzm_ge, s2_oof["l2_true"], n_trials=1000, seed=seed)
    m2_l1_metrics["venue_aucs"] = _compute_venue_aucs(y_ge, s2_oof["l1"], venues_ge)
    m2_l2t_metrics["venue_aucs"] = _compute_venue_aucs(y_ge, s2_oof["l2_true"], venues_ge)

    pw2_l1, mu2_l1 = probs_to_p_worth_and_mu(s2_oof["l1"])
    pw2_te, mu2_te = probs_to_p_worth_and_mu(s2_te["l1"])
    pw2_l2, mu2_l2 = probs_to_p_worth_and_mu(s2_oof["l2_legacy"])
    pw2_l2t, mu2_l2t = probs_to_p_worth_and_mu(s2_oof["l2_true"])
    res_m2 = ModelResult(
        name="tabicl_v2_stage2_nonllm",
        family="stage2_v13_tabicl_v2_nonllm",
        formulation="incontext_stage2_5encoders_31cols_plus_top80_dm_v11_sb_mg",
        oof_probs_l1=s2_oof["l1"],
        oof_p_worth_l1=pw2_l1,
        oof_mu_gain_l1=mu2_l1,
        test_probs_l1=s2_te["l1"],
        test_p_worth_l1=pw2_te,
        test_mu_gain_l1=mu2_te,
        oof_probs_l2=s2_oof["l2_legacy"],
        oof_p_worth_l2=pw2_l2,
        oof_mu_gain_l2=mu2_l2,
        metrics_l1=m2_l1_metrics,
        metrics_l2=m2_l2_metrics,
        wall_seconds=wall_m2,
        params={
            "n_estimators": n_est,
            "n_encoder_cols": len(enc_feat_names),
            "n_dm_cols": s2_top_k_dm,
            "total_cols": len(enc_feat_names) + s2_top_k_dm,
            "encoders": enc_names,
            "l2_true_metrics": m2_l2t_metrics,
        },
    )
    save_model_result(res_m2, models_dir)
    np.savez_compressed(
        models_dir / "tabicl_v2_stage2_nonllm_l2_true.npz",
        oof_probs_l2_true=s2_oof["l2_true"],
        oof_p_worth_l2_true=pw2_l2t,
        oof_mu_gain_l2_true=mu2_l2t,
        test_probs_l2_true=s2_te["l2_true"],
    )
    _LOGGER.info(
        "DONE tabicl_v2_stage2_nonllm in %.1fs | L1 AUC=%.5f | L1 298=%.5f | CalLL=%.5f | L2_leg=%.5f | L2_true=%.5f (AUC=%.5f)",
        wall_m2, m2_l1_metrics["binary_auc"], m2_l1_metrics["mean_298"], m2_l1_metrics["logloss_cal"],
        m2_l2_metrics["mean_298"], m2_l2t_metrics["mean_298"], m2_l2t_metrics["binary_auc"],
    )

    # Orthogonality vs S19 GBDT peers
    s19_m_dir = s21["project_root"] / "artifacts" / "session19_dm" / "models"
    lgbm_pure = load_model_result("lgbm_v12_domain_routed_tabular", s19_m_dir)
    lgbm_s2 = load_model_result("lgbm_v12_residual_nonllm", s19_m_dir)
    with np.load(s19_m_dir / "lgbm_v12_domain_routed_tabular_l2_true.npz") as z:
        lgbm_pure_l2t = evaluate_model_predictions(ids_ge, y_ge, fzm_ge, z["oof_probs_l2_true"], n_trials=1000, seed=seed)
    with np.load(s19_m_dir / "lgbm_v12_residual_nonllm_l2_true.npz") as z:
        lgbm_s2_l2t = evaluate_model_predictions(ids_ge, y_ge, fzm_ge, z["oof_probs_l2_true"], n_trials=1000, seed=seed)

    summary = {
        "session": "session21_dm",
        "zero_llm": True,
        "zero_finetuning": True,
        "device": device,
        "total_wall_seconds": round(time.perf_counter() - t_total, 2),
        "leakage_checks": leakage_audit,
        "dblp_subblock_stats": seg["stats"],
        "multilayer_graph_stats": graph_ctx["stats"],
        "models": [
            {
                "name": "tabicl_v2_pure_dm_v12",
                "family": "tabular_foundation_tabicl_v2_pure",
                "n_cols": pure_top_k,
                "l1_auc": round(float(m1_l1_metrics["binary_auc"]), 5),
                "l1_cal_ll": round(float(m1_l1_metrics["logloss_cal"]), 5),
                "l1_mean_298": round(float(m1_l1_metrics["mean_298"]), 5),
                "l1_p10_298": round(float(m1_l1_metrics["p10_298"]), 5),
                "l2_leg_mean_298": round(float(m1_l2_metrics["mean_298"]), 5),
                "l2_true_mean_298": round(float(m1_l2t_metrics["mean_298"]), 5),
                "l2_true_auc": round(float(m1_l2t_metrics["binary_auc"]), 5),
                "venue_aucs": m1_l1_metrics["venue_aucs"],
                "spearman_vs_lgbm_pure_oof": round(float(spearmanr(mu_l1, lgbm_pure.oof_mu_gain_l1).statistic), 5),
                "spearman_vs_lgbm_pure_test": round(float(spearmanr(mu_te, lgbm_pure.test_mu_gain_l1).statistic), 5),
                "wall_seconds": wall_m1,
            },
            {
                "name": "tabicl_v2_stage2_nonllm",
                "family": "stage2_v13_tabicl_v2_nonllm",
                "n_cols": len(enc_feat_names) + s2_top_k_dm,
                "l1_auc": round(float(m2_l1_metrics["binary_auc"]), 5),
                "l1_cal_ll": round(float(m2_l1_metrics["logloss_cal"]), 5),
                "l1_mean_298": round(float(m2_l1_metrics["mean_298"]), 5),
                "l1_p10_298": round(float(m2_l1_metrics["p10_298"]), 5),
                "l2_leg_mean_298": round(float(m2_l2_metrics["mean_298"]), 5),
                "l2_true_mean_298": round(float(m2_l2t_metrics["mean_298"]), 5),
                "l2_true_auc": round(float(m2_l2t_metrics["binary_auc"]), 5),
                "venue_aucs": m2_l1_metrics["venue_aucs"],
                "spearman_vs_lgbm_s2_oof": round(float(spearmanr(mu2_l1, lgbm_s2.oof_mu_gain_l1).statistic), 5),
                "spearman_vs_lgbm_s2_test": round(float(spearmanr(mu2_te, lgbm_s2.test_mu_gain_l1).statistic), 5),
                "wall_seconds": wall_m2,
            },
        ],
        "s19_baselines_for_table1": {
            "lgbm_v12_domain_routed_tabular": {
                "l1_auc": round(float(lgbm_pure.metrics_l1["binary_auc"]), 5),
                "l1_cal_ll": round(float(lgbm_pure.metrics_l1["logloss_cal"]), 5),
                "l1_mean_298": round(float(lgbm_pure.metrics_l1["mean_298"]), 5),
                "l2_leg_mean_298": round(float(lgbm_pure.metrics_l2["mean_298"]), 5),
                "l2_true_mean_298": round(float(lgbm_pure_l2t["mean_298"]), 5),
                "l2_true_auc": round(float(lgbm_pure_l2t["binary_auc"]), 5),
            },
            "lgbm_v12_residual_nonllm": {
                "l1_auc": round(float(lgbm_s2.metrics_l1["binary_auc"]), 5),
                "l1_cal_ll": round(float(lgbm_s2.metrics_l1["logloss_cal"]), 5),
                "l1_mean_298": round(float(lgbm_s2.metrics_l1["mean_298"]), 5),
                "l2_leg_mean_298": round(float(lgbm_s2.metrics_l2["mean_298"]), 5),
                "l2_true_mean_298": round(float(lgbm_s2_l2t["mean_298"]), 5),
                "l2_true_auc": round(float(lgbm_s2_l2t["binary_auc"]), 5),
            },
        },
    }
    (out_dir / "wp1_tabicl_models_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    out = run_session21_wp1_tabicl_models()
    print(json.dumps(out, indent=2))
