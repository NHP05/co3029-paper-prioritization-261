"""Session 8 WP1: Full-2494 Zero-Leakage Stage-2 Bridge v4 (<= 210 curated cols)."""

from __future__ import annotations

import argparse
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from src.features.citation_graph import (
    _resolve_enrichment_splits,
    compute_within_venue_citation_features,
)
from src.features.doi_forensics import build_doi_forensic_features
from src.features.dual_view_clean import (
    _build_fold_weights,
    compute_clean_dual_view_block,
    prepare_clean_dual_view_context,
)
from src.features.itemset_rules import (
    _CAR_COLUMNS,
    _mine_and_score_fold,
    build_session3_itemset_matrices,
)
from src.features.nested_oof_cache import (
    _compute_author_component_ids,
    build_or_load_session3_nested_oof_cache,
    get_fold_dense_matrices,
)
from src.models.catboost_models import _prepare_v3_cat_frames
from src.optimization.cv_splitter import (
    _build_strata,
    build_layer1_splits,
    build_layer2_author_group_splits,
)
from src.utils.config import ProjectConfig, load_config, resolve_project_root
from src.utils.hardware_runtime import RuntimeProfile, detect_hardware_profile
from src.utils.io_cleaner import build_duplicate_group_ids, clean_dataframe, load_raw_datasets

_LOGGER = logging.getLogger(__name__)

_DEEP_V3_NUMERIC_COLS: tuple[str, ...] = (
    "has_cited_venues",
    "has_citing_venues",
    "n_cited_venues_matched",
    "n_citing_venues_matched",
    "cited_ai_ml_venue_ratio",
    "citing_ai_ml_venue_ratio",
    "cited_pure_theory_hw_ratio",
    "citing_pure_theory_hw_ratio",
    "cited_verif_fm_ratio",
    "citing_verif_fm_ratio",
    "cited_ai_minus_theory_ratio",
    "citing_ai_minus_theory_ratio",
    "has_author_profile",
    "first_auth_h_index",
    "last_auth_h_index",
    "max_auth_h_index",
    "mean_auth_h_index",
    "max_auth_i10_index",
    "max_auth_2yr_citedness",
    "mean_auth_works_count",
    "mean_auth_ai_ml_share",
    "max_auth_ai_ml_share",
    "mean_auth_theory_share",
    "author_ai_minus_theory_share",
)

_DEEP_V3_TE_STRING_COLS: tuple[str, ...] = (
    "citing_topics_top5",
    "author_career_topics_summary",
    "cited_venues_top5",
    "citing_venues_top5",
)

_WITHIN_VY_8_COLS: tuple[str, ...] = (
    "cit_pctl_in_vy",
    "cit_infl_pctl_in_vy",
    "cit_zscore_in_vy",
    "cit_refs_pctl_in_vy",
    "cit_pages_pctl_in_vy",
    "cit_recent2y_pctl_in_vy",
    "cit_is_top10pct_in_vy",
    "cit_is_zero_and_old",
)

# 94 curated Session 3 cols (45 Block A + 64 Block B + 94 S3 + 7 CARs = 210 max)
_BLOCK_C_S3_CURATED_COLS: tuple[str, ...] = (
    # Recovered coauthor graph & LP (27)
    "auth_is_missing",
    "auth_n_authors",
    "auth_is_all_caps",
    "auth_has_leading_comma",
    "auth_first_freq",
    "auth_last_freq",
    "auth_max_freq",
    "auth_mean_freq",
    "graph_pagerank_max",
    "graph_pagerank_mean",
    "graph_deg_cent_max",
    "graph_wdeg_max",
    "graph_core_max",
    "graph_comp_size_max",
    "graph_comm_size_max",
    "oof_graph_lp_p1",
    "oof_graph_lp_p2",
    "oof_graph_lp_p3",
    "oof_graph_lp_p4",
    "oof_graph_lp_p5",
    "oof_graph_lp_gain",
    "oof_graph_lp_worth",
    "oof_graph_dist_diff",
    "oof_graph_te_gain_m10_mean",
    "oof_graph_te_worth_m10_mean",
    "oof_graph_te_av_gain_m10_mean",
    "oof_graph_te_av_worth_m10_mean",
    # DOI forensics (15)
    "kr_track_num_norm",
    "doi_year_gap",
    "has_doi_year",
    "doi_prefix_freq",
    "springer_isbn_freq",
    "sub_venue_freq",
    "is_corrupted_ceur",
    "is_s2",
    "is_non_paper_header",
    "is_cav",
    "is_lics",
    "is_kr",
    "is_lpnmr",
    "is_iclp",
    "is_eptcs_in_cav",
    # Temporal & block (22)
    "paper_age",
    "blk_size",
    "blk_span",
    "blk_rel_pos",
    "blk_dist_to_end",
    "blk_dist_to_start",
    "blk_is_tail_92",
    "oof_te_vy_gain",
    "oof_te_vy_worth",
    "oof_te_svy_gain",
    "oof_te_svy_worth",
    "oof_loc_idnn_gain_k3",
    "oof_loc_idnn_worth_k3",
    "oof_loc_idnn_shrunk_gain_k3",
    "oof_loc_idnn_shrunk_worth_k3",
    "oof_loc_idnn_gain_k7",
    "oof_loc_idnn_worth_k7",
    "oof_loc_idnn_shrunk_gain_k7",
    "oof_loc_idnn_shrunk_worth_k7",
    "oof_blk_dist_to_nearest_L5",
    "oof_blk_dist_to_nearest_L1",
    "oof_blk_nearest_L5_minus_L1",
    # Citation scalars & OOF probes (15)
    "cit_log_cited_by",
    "cit_citations_per_year",
    "cit_influential_ratio",
    "cit_log_n_refs",
    "cit_biblio_pages",
    "cit_has_abstract_or_tldr",
    "cit_recovered_n_authors",
    "cit_n_topics",
    "cit_recent_2y_share",
    "oof_cit_dir_mean_gain",
    "oof_cit_dir_worth_rate",
    "oof_cit_cos_L5_minus_L1",
    "oof_cit_knn_gain_k15",
    "oof_cit_ridge_gain",
    "oof_cit_nbsvm_worth",
    # Compact text & abstract OOF probes (15)
    "txt_len_chars",
    "txt_len_words",
    "txt_all_caps_tokens",
    "txt_has_colon",
    "txt_is_short_paper",
    "txt_is_invited_talk",
    "txt_persona_net_score",
    "oof_cos_global_L5_minus_L1",
    "oof_cos_venue_L5_minus_L1",
    "oof_cos_subvenue_L45_minus_L1",
    "oof_lin_ridge_gain",
    "oof_lin_logreg_worth",
    "oof_lin_ord_mu",
    "oof_lin_nbsvm_worth",
    "oof_abs_ridge_gain",
)


def _normalize_layer_name(layer: str) -> str:
    low = str(layer).strip().lower()
    if low in {"layer1", "l1"}:
        return "layer1"
    if low in {"layer2", "l2"}:
        return "layer2"
    raise ValueError(f"Unsupported layer '{layer}'; expected 'layer1'/'l1' or 'layer2'/'l2'.")


def load_session8_settings(
    cfg: ProjectConfig | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load Session 8 YAML settings and resolve all paths without hardcoding."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    if config_path is None:
        yaml_path = root / "configs" / "session8.yaml"
    else:
        p = Path(config_path)
        yaml_path = p if p.is_absolute() else (root / p)

    if not yaml_path.exists():
        raise FileNotFoundError(f"Session 8 config YAML not found: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in {yaml_path}, got {type(raw)}")

    paths_cfg = dict(raw.get("paths", {}) or {})
    cv_cfg = dict(raw.get("cv", {}) or {})

    def _res(key: str, default: str) -> Path:
        val = raw.get(key, paths_cfg.get(key, default))
        p = Path(str(val))
        return p if p.is_absolute() else (root / p)

    return {
        "raw": raw,
        "yaml_path": yaml_path,
        "project_root": root,
        "seed": int(raw.get("seed", cv_cfg.get("seed", 42))),
        "id_threshold": int(raw.get("id_threshold", cv_cfg.get("id_threshold", 713))),
        "n_splits": int(cv_cfg.get("n_splits", raw.get("n_splits", 5))),
        "n_repeats": int(cv_cfg.get("n_repeats", raw.get("n_repeats", 5))),
        "w_lt713": float(raw.get("w_lt713", cv_cfg.get("w_lt713", 0.75))),
        "dup_weight": float(raw.get("dup_weight", cv_cfg.get("dup_weight", 0.5))),
        "inner_val_frac": float(raw.get("inner_val_frac", cv_cfg.get("inner_val_frac", 0.15))),
        "n_sim_trials": int(cv_cfg.get("n_sim_trials", raw.get("n_sim_trials", 1000))),
        "target_eval_n": int(cv_cfg.get("target_eval_n", raw.get("target_eval_n", 298))),
        "artifacts_dir": _res("artifacts_dir", "artifacts/session1"),
        "artifacts_s3_dir": _res("artifacts_s3_dir", "artifacts/session3"),
        "artifacts_s7_dir": _res("artifacts_s7_dir", "artifacts/session7"),
        "artifacts_s8_dir": _res("artifacts_s8_dir", "artifacts/session8"),
        "models_s7_dir": _res("models_s7_dir", "artifacts/session7/models"),
        "models_s8_dir": _res("models_s8_dir", "artifacts/session8/models"),
        "models_s8_final_dir": _res("models_s8_final_dir", "artifacts/session8/models_final"),
        "external_enrichment_path": _res(
            "external_enrichment_path", "data/external/scholarly_enrichment.parquet"
        ),
        "deep_enrichment_v3_path": _res(
            "deep_enrichment_v3_path", "data/external/deep_scholarly_v3.parquet"
        ),
        "dual_view_clean_l1_path": _res(
            "dual_view_clean_l1_path", "artifacts/session7/dual_view_clean_l1.npz"
        ),
        "dual_view_clean_l2_path": _res(
            "dual_view_clean_l2_path", "artifacts/session7/dual_view_clean_l2.npz"
        ),
        "stage2_v4": dict(raw.get("stage2_v4", {}) or {}),
        "models_s8": dict(raw.get("models_s8", {}) or {}),
        "ltr_298": dict(raw.get("ltr_298", {}) or {}),
        "enrichment_v3": dict(raw.get("enrichment_v3", {}) or {}),
        "optimization_s8": dict(raw.get("optimization_s8", {}) or {}),
        "blending": dict(raw.get("blending", {}) or {}),
    }


def _short_enc_key(enc_name: str) -> str:
    low = enc_name.lower()
    if "rag" in low:
        return "rag"
    if "modernbert" in low:
        return "modernbert"
    if "e5" in low:
        return "e5"
    if "bge" in low:
        return "bge"
    return low


def _build_block_a_v4_arrays(
    primary_encoders: Sequence[str],
    summary_only_encoders: Sequence[str],
    models_s7_dir: Path,
    layer: str,
) -> dict[str, Any]:
    """Load Session 7 Stage-1 encoder v3 OOF & test arrays and assemble 45 Block A cols."""
    norm_layer = _normalize_layer_name(layer)
    use_all2494 = norm_layer == "layer1"
    all_encs = list(primary_encoders) + list(summary_only_encoders)
    enc_data: dict[str, dict[str, np.ndarray]] = {}
    n_oof: int | None = None
    n_test: int | None = None

    for enc_name in all_encs:
        npz_path = Path(models_s7_dir) / f"{enc_name}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing Session 7 Stage-1 encoder artifact: {npz_path}")
        with np.load(npz_path, allow_pickle=False) as zf:
            if use_all2494:
                oof_logits = zf["oof_logits_all2494_l1"].astype(np.float64)
                oof_probs = zf["oof_probs_all2494_l1"].astype(np.float64)
                oof_p_worth = zf["oof_p_worth_all2494_l1"].astype(np.float64)
                oof_mu_gain = zf["oof_mu_gain_all2494_l1"].astype(np.float64)
            else:
                oof_logits = zf["oof_logits_l2"].astype(np.float64)
                oof_probs = zf["oof_probs_l2"].astype(np.float64)
                oof_p_worth = zf["oof_p_worth_l2"].astype(np.float64)
                oof_mu_gain = zf["oof_mu_gain_l2"].astype(np.float64)

            test_logits = zf["test_logits_l1"].astype(np.float64)
            test_probs = zf["test_probs_l1"].astype(np.float64)
            test_p_worth = zf["test_p_worth_l1"].astype(np.float64)
            test_mu_gain = zf["test_mu_gain_l1"].astype(np.float64)

        if n_oof is None:
            n_oof = int(oof_probs.shape[0])
            n_test = int(test_probs.shape[0])
        elif oof_probs.shape[0] != n_oof or test_probs.shape[0] != n_test:
            raise ValueError(f"Shape mismatch in {npz_path}: {oof_probs.shape}, {test_probs.shape}")

        enc_data[str(enc_name)] = {
            "oof_logits": oof_logits - np.mean(oof_logits, axis=1, keepdims=True),
            "oof_probs": oof_probs,
            "oof_p_worth": oof_p_worth,
            "oof_mu_gain": oof_mu_gain,
            "test_logits": test_logits - np.mean(test_logits, axis=1, keepdims=True),
            "test_probs": test_probs,
            "test_p_worth": test_p_worth,
            "test_mu_gain": test_mu_gain,
        }

    assert n_oof is not None and n_test is not None

    def _assemble_split(split_prefix: str) -> tuple[np.ndarray, list[str]]:
        cols: list[str] = []
        mats: list[np.ndarray] = []
        prim_mu: dict[str, np.ndarray] = {}
        prim_lpw: list[np.ndarray] = []
        prim_ent: list[np.ndarray] = []

        for enc_name in primary_encoders:
            d = enc_data[str(enc_name)]
            logits = d[f"{split_prefix}_logits"]
            probs = np.clip(d[f"{split_prefix}_probs"], 1e-12, 1.0)
            probs = probs / np.sum(probs, axis=1, keepdims=True)
            pw = np.clip(d[f"{split_prefix}_p_worth"], 1e-5, 1.0 - 1e-5)
            mu = np.clip(d[f"{split_prefix}_mu_gain"], 0.0, 1.0)
            logit_pw = np.log(pw / (1.0 - pw))
            entropy = -np.sum(probs * np.log(probs), axis=1)

            for c in range(1, 6):
                cols.append(f"s2_enc_{enc_name}_logit_c{c}")
            cols.extend(
                [
                    f"s2_enc_{enc_name}_logit_pworth",
                    f"s2_enc_{enc_name}_mu_gain",
                    f"s2_enc_{enc_name}_entropy",
                ]
            )
            mats.append(np.column_stack([logits, logit_pw, mu, entropy]).astype(np.float32))
            prim_mu[_short_enc_key(str(enc_name))] = mu
            prim_lpw.append(logit_pw)
            prim_ent.append(entropy)

        for enc_name in summary_only_encoders:
            d = enc_data[str(enc_name)]
            pw = np.clip(d[f"{split_prefix}_p_worth"], 1e-5, 1.0 - 1e-5)
            mu = np.clip(d[f"{split_prefix}_mu_gain"], 0.0, 1.0)
            logit_pw = np.log(pw / (1.0 - pw))
            cols.extend([f"s2_enc_{enc_name}_logit_pworth", f"s2_enc_{enc_name}_mu_gain"])
            mats.append(np.column_stack([logit_pw, mu]).astype(np.float32))

        mu_mat = np.column_stack([prim_mu[_short_enc_key(str(e))] for e in primary_encoders])
        lpw_mat = np.column_stack(prim_lpw)
        ent_mat = np.column_stack(prim_ent)

        bge_mu = prim_mu["bge"]
        rag_mu = prim_mu["rag"]
        mb_mu = prim_mu["modernbert"]
        e5_mu = prim_mu["e5"]

        cons_cols = [
            "s2_enc_mu_mean",
            "s2_enc_mu_std",
            "s2_enc_mu_min",
            "s2_enc_mu_max",
            "s2_enc_pworth_logit_mean",
            "s2_enc_pworth_logit_std",
            "s2_enc_entropy_mean",
            "s2_enc_bge_minus_rag_mu",
            "s2_enc_bge_minus_modernbert_mu",
            "s2_enc_bge_minus_e5_mu",
            "s2_enc_rag_minus_e5_mu",
        ]
        cons_mat = np.column_stack(
            [
                np.mean(mu_mat, axis=1),
                np.std(mu_mat, axis=1),
                np.min(mu_mat, axis=1),
                np.max(mu_mat, axis=1),
                np.mean(lpw_mat, axis=1),
                np.std(lpw_mat, axis=1),
                np.mean(ent_mat, axis=1),
                bge_mu - rag_mu,
                bge_mu - mb_mu,
                bge_mu - e5_mu,
                rag_mu - e5_mu,
            ]
        ).astype(np.float32)
        cols.extend(cons_cols)
        mats.append(cons_mat)
        out = np.nan_to_num(np.hstack(mats), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return out, cols

    block_a_oof, block_a_cols = _assemble_split("oof")
    block_a_test, block_a_cols_te = _assemble_split("test")
    assert block_a_cols == block_a_cols_te

    # 4-encoder equal-weighted consensus baseline for residual_bc
    def _consensus_base(split_prefix: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p_sum = np.zeros(n_oof if split_prefix == "oof" else n_test, dtype=np.float64)
        mu_sum = np.zeros_like(p_sum)
        probs_sum = np.zeros((len(p_sum), 5), dtype=np.float64)
        w = 1.0 / max(1, len(primary_encoders))
        for enc_name in primary_encoders:
            d = enc_data[str(enc_name)]
            p_sum += w * d[f"{split_prefix}_p_worth"]
            mu_sum += w * d[f"{split_prefix}_mu_gain"]
            probs_sum += w * d[f"{split_prefix}_probs"]
        probs_sum = np.clip(probs_sum, 1e-6, None)
        probs_sum /= np.sum(probs_sum, axis=1, keepdims=True)
        return np.clip(p_sum, 0.0, 1.0), np.clip(mu_sum, 0.0, 1.0), probs_sum

    base_p_oof, base_mu_oof, base_probs_oof = _consensus_base("oof")
    base_p_te, base_mu_te, base_probs_te = _consensus_base("test")

    return {
        "block_a_oof": block_a_oof,
        "block_a_test": block_a_test,
        "block_a_cols": block_a_cols,
        "base_p_oof": base_p_oof,
        "base_mu_oof": base_mu_oof,
        "base_probs_oof": base_probs_oof,
        "base_p_test": base_p_te,
        "base_mu_test": base_mu_te,
        "base_probs_test": base_probs_te,
    }


def _tokenize_comma_field(val: Any) -> list[str]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return []
    raw = str(val).strip()
    if not raw:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for part in raw.split(","):
        tok = " ".join(part.strip().lower().split())
        if tok and tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def _build_inner_cv_splits(
    fit_idx: np.ndarray,
    y_fit: np.ndarray,
    inner_groups: np.ndarray,
    inner_strata: np.ndarray,
    n_inner_folds: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    n_fit = len(fit_idx)
    g_fit = np.asarray(inner_groups)[fit_idx]
    s_fit = np.asarray(inner_strata)[fit_idx]
    k_eff = min(int(n_inner_folds), int(np.unique(g_fit).shape[0]), n_fit)
    if k_eff < 2:
        k_eff = min(int(n_inner_folds), n_fit)
        skf = StratifiedKFold(n_splits=k_eff, shuffle=True, random_state=int(seed))
        return [(np.asarray(tr, dtype=np.int64), np.asarray(va, dtype=np.int64)) for tr, va in skf.split(fit_idx, y_fit)]

    for cand_strata in (s_fit, y_fit.astype(np.int64)):
        try:
            sgkf = StratifiedGroupKFold(n_splits=k_eff, shuffle=True, random_state=int(seed))
            splits = [
                (np.asarray(tr, dtype=np.int64), np.asarray(va, dtype=np.int64))
                for tr, va in sgkf.split(fit_idx, cand_strata, g_fit)
            ]
            if all(len(tr) > 0 and len(va) > 0 for tr, va in splits):
                return splits
        except Exception:
            continue

    skf = StratifiedKFold(n_splits=k_eff, shuffle=True, random_state=int(seed))
    return [(np.asarray(tr, dtype=np.int64), np.asarray(va, dtype=np.int64)) for tr, va in skf.split(fit_idx, y_fit)]


def _fit_predict_multi_token_te(
    fit_tokens_by_col: dict[str, list[list[str]]],
    fit_idx: np.ndarray,
    fit_weights: np.ndarray,
    y_fit: np.ndarray,
    eval_tokens_by_col: dict[str, list[list[str]]],
    eval_indices: list[np.ndarray],
    te_cols: Sequence[str],
    m_smooth: float,
) -> list[np.ndarray]:
    w_fit = np.asarray(fit_weights, dtype=np.float64)
    w_sum = float(np.sum(w_fit))
    g_fit = (y_fit.astype(np.float64) - 1.0) / 4.0
    worth_fit = (y_fit > 1).astype(np.float64)
    prior_g = float(np.sum(w_fit * g_fit) / max(w_sum, 1e-12))
    prior_w = float(np.sum(w_fit * worth_fit) / max(w_sum, 1e-12))
    m_val = float(m_smooth)

    tok_gain_maps: dict[str, dict[str, float]] = {}
    tok_worth_maps: dict[str, dict[str, float]] = {}

    for col in te_cols:
        col_tokens = fit_tokens_by_col[col]
        cnt_w: defaultdict[str, float] = defaultdict(float)
        sum_wg: defaultdict[str, float] = defaultdict(float)
        sum_ww: defaultdict[str, float] = defaultdict(float)
        for pos, r_idx in enumerate(fit_idx.tolist()):
            wt = float(w_fit[pos])
            g_v = float(g_fit[pos])
            w_v = float(worth_fit[pos])
            for tok in col_tokens[r_idx]:
                cnt_w[tok] += wt
                sum_wg[tok] += wt * g_v
                sum_ww[tok] += wt * w_v

        g_map: dict[str, float] = {}
        w_map: dict[str, float] = {}
        for tok, tw in cnt_w.items():
            denom = tw + m_val
            g_map[tok] = (sum_wg[tok] + m_val * prior_g) / denom
            w_map[tok] = (sum_ww[tok] + m_val * prior_w) / denom
        tok_gain_maps[col] = g_map
        tok_worth_maps[col] = w_map

    outputs: list[np.ndarray] = []
    n_out_cols = len(te_cols) * 2
    for ev_idx in eval_indices:
        n_ev = len(ev_idx)
        mat = np.empty((n_ev, n_out_cols), dtype=np.float32)
        for c_i, col in enumerate(te_cols):
            g_map = tok_gain_maps[col]
            w_map = tok_worth_maps[col]
            ev_toks = eval_tokens_by_col[col]
            g_col = np.empty(n_ev, dtype=np.float32)
            w_col = np.empty(n_ev, dtype=np.float32)
            for row_i, r_idx in enumerate(ev_idx.tolist()):
                toks = ev_toks[r_idx]
                if not toks:
                    g_col[row_i] = prior_g
                    w_col[row_i] = prior_w
                else:
                    g_col[row_i] = float(np.mean([g_map.get(t, prior_g) for t in toks]))
                    w_col[row_i] = float(np.mean([w_map.get(t, prior_w) for t in toks]))
            mat[:, 2 * c_i] = g_col
            mat[:, 2 * c_i + 1] = w_col
        outputs.append(mat)
    return outputs


def compute_deep_v3_te_fold_block(
    fit_idx: np.ndarray,
    fit_weights: np.ndarray,
    eval_batches: Sequence[np.ndarray],
    is_test_batch: Sequence[bool],
    tr_tokens: dict[str, list[list[str]]],
    te_tokens: dict[str, list[list[str]]],
    te_cols: Sequence[str],
    y_all: np.ndarray,
    inner_groups: np.ndarray,
    inner_strata: np.ndarray,
    te_m_smooth: float = 10.0,
    inner_cv_folds: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, list[np.ndarray], list[str]]:
    """Compute strictly inner-OOF smoothed target encodings on Deep v3 string lists."""
    fit_idx_arr = np.asarray(fit_idx, dtype=np.int64)
    w_fit = np.asarray(fit_weights, dtype=np.float64)
    y_fit = np.asarray(y_all, dtype=np.int64)[fit_idx_arr]

    col_names: list[str] = []
    for col in te_cols:
        col_names.extend([f"dv3_te_{col}_gain", f"dv3_te_{col}_worth"])

    # 1. Inner-OOF for fit_idx rows (never in-sample)
    inner_splits = _build_inner_cv_splits(
        fit_idx=fit_idx_arr,
        y_fit=y_fit,
        inner_groups=inner_groups,
        inner_strata=inner_strata,
        n_inner_folds=inner_cv_folds,
        seed=seed,
    )
    x_tr_te = np.zeros((len(fit_idx_arr), len(col_names)), dtype=np.float32)
    for in_tr_pos, in_va_pos in inner_splits:
        in_tr_idx = fit_idx_arr[in_tr_pos]
        in_va_idx = fit_idx_arr[in_va_pos]
        [va_mat] = _fit_predict_multi_token_te(
            fit_tokens_by_col=tr_tokens,
            fit_idx=in_tr_idx,
            fit_weights=w_fit[in_tr_pos],
            y_fit=y_fit[in_tr_pos],
            eval_tokens_by_col=tr_tokens,
            eval_indices=[in_va_idx],
            te_cols=te_cols,
            m_smooth=te_m_smooth,
        )
        x_tr_te[in_va_pos] = va_mat

    # 2. Full fit_idx stats for outer val / test batches
    ev_outs: list[np.ndarray] = []
    for ev_idx, is_te in zip(eval_batches, is_test_batch):
        ev_arr = np.asarray(ev_idx, dtype=np.int64)
        ev_src = te_tokens if is_te else tr_tokens
        [mat] = _fit_predict_multi_token_te(
            fit_tokens_by_col=tr_tokens,
            fit_idx=fit_idx_arr,
            fit_weights=w_fit,
            y_fit=y_fit,
            eval_tokens_by_col=ev_src,
            eval_indices=[ev_arr],
            te_cols=te_cols,
            m_smooth=te_m_smooth,
        )
        ev_outs.append(mat)
    return x_tr_te, ev_outs, col_names


def _augment_itemset_matrices_with_deep_v3(
    struct_tr: np.ndarray,
    struct_te: np.ndarray,
    struct_names: list[str],
    v3_tr: pd.DataFrame,
    v3_te: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Augment Session 3 structural items with unlabeled AUTHOR_AREA= and CITING_VENUE_GROUP= items."""
    n_tr = len(v3_tr)
    v3_all = pd.concat([v3_tr, v3_te], ignore_index=True)

    has_prof = v3_all["has_author_profile"].fillna(0).to_numpy(dtype=int) == 1
    ai_sh = v3_all["mean_auth_ai_ml_share"].fillna(0.0).to_numpy(dtype=np.float32)
    th_sh = v3_all["mean_auth_theory_share"].fillna(0.0).to_numpy(dtype=np.float32)

    is_ai_ml = has_prof & (ai_sh > th_sh) & (ai_sh >= 0.25)
    is_theory = has_prof & (th_sh > ai_sh) & (th_sh >= 0.25)
    is_balanced = has_prof & (~is_ai_ml) & (~is_theory)

    has_cit_v = v3_all["has_citing_venues"].fillna(0).to_numpy(dtype=int) == 1
    c_ai = v3_all["citing_ai_ml_venue_ratio"].fillna(0.0).to_numpy(dtype=np.float32)
    c_th = v3_all["citing_pure_theory_hw_ratio"].fillna(0.0).to_numpy(dtype=np.float32)
    c_vf = v3_all["citing_verif_fm_ratio"].fillna(0.0).to_numpy(dtype=np.float32)

    extra_cols: dict[str, np.ndarray] = {
        "AUTHOR_AREA=AI_ML": is_ai_ml,
        "AUTHOR_AREA=THEORY": is_theory,
        "AUTHOR_AREA=BALANCED": is_balanced,
        "AUTHOR_AREA=NONE": ~has_prof,
        "CITING_VENUE_GROUP=AI_ML": has_cit_v & (c_ai >= 0.25),
        "CITING_VENUE_GROUP=PURE_THEORY": has_cit_v & (c_th >= 0.25),
        "CITING_VENUE_GROUP=VERIF_FM": has_cit_v & (c_vf >= 0.25),
        "CITING_VENUE_GROUP=NONE": ~has_cit_v,
    }

    # Add top frequent author career topic items (unlabeled)
    row_areas: list[set[str]] = []
    area_cnt: Counter[str] = Counter()
    for raw in v3_all["author_career_topics_summary"].fillna("").tolist():
        toks = set(_tokenize_comma_field(raw)[:2])
        row_areas.append(toks)
        for t in toks:
            area_cnt[t] += 1
    top_areas = [t for t, c in sorted(area_cnt.items(), key=lambda kv: (-kv[1], kv[0])) if c >= 25][:20]
    for t in top_areas:
        extra_cols[f"AUTHOR_AREA={t}"] = np.array([t in s for s in row_areas], dtype=bool)

    extra_names = list(extra_cols.keys())
    extra_mat = np.column_stack([extra_cols[k] for k in extra_names]).astype(bool)
    aug_tr = np.hstack([struct_tr, extra_mat[:n_tr]]).astype(bool)
    aug_te = np.hstack([struct_te, extra_mat[n_tr:]]).astype(bool)
    return aug_tr, aug_te, list(struct_names) + extra_names


def compute_upgraded_cars_fold_block(
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    struct_tr: np.ndarray,
    struct_te: np.ndarray,
    tok_tr: csr_matrix,
    tok_te: csr_matrix,
    struct_names: list[str],
    tok_names: np.ndarray,
    y_all: np.ndarray,
    inner_groups: np.ndarray,
    inner_strata: np.ndarray,
    min_support: float,
    min_lift: float,
    max_len: int,
    top_terms: int,
    inner_cv_folds: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly leak-free inner-OOF upgraded FP-Growth CARs for fit_idx, val_idx, test."""
    fit_idx_arr = np.asarray(fit_idx, dtype=np.int64)
    val_idx_arr = np.asarray(val_idx, dtype=np.int64)
    y_arr = np.asarray(y_all, dtype=np.int64)
    y_fit = y_arr[fit_idx_arr]

    inner_splits = _build_inner_cv_splits(
        fit_idx=fit_idx_arr,
        y_fit=y_fit,
        inner_groups=inner_groups,
        inner_strata=inner_strata,
        n_inner_folds=inner_cv_folds,
        seed=seed + 77,
    )
    x_tr_car = np.zeros((len(fit_idx_arr), len(_CAR_COLUMNS)), dtype=np.float32)
    for in_tr_pos, in_va_pos in inner_splits:
        in_tr_idx = fit_idx_arr[in_tr_pos]
        in_va_idx = fit_idx_arr[in_va_pos]
        outputs, _, _ = _mine_and_score_fold(
            struct_tr=struct_tr[in_tr_idx],
            tok_tr=tok_tr[in_tr_idx],
            struct_names=struct_names,
            tok_names=tok_names,
            y_tr=y_arr[in_tr_idx],
            eval_pairs=[(struct_tr[in_va_idx], tok_tr[in_va_idx])],
            min_support=min_support,
            min_lift=min_lift,
            max_len=max_len,
            top_terms=top_terms,
        )
        x_tr_car[in_va_pos] = outputs[0]

    outer_outputs, _, _ = _mine_and_score_fold(
        struct_tr=struct_tr[fit_idx_arr],
        tok_tr=tok_tr[fit_idx_arr],
        struct_names=struct_names,
        tok_names=tok_names,
        y_tr=y_fit,
        eval_pairs=[
            (struct_tr[val_idx_arr], tok_tr[val_idx_arr]),
            (struct_te, tok_te),
        ],
        min_support=min_support,
        min_lift=min_lift,
        max_len=max_len,
        top_terms=top_terms,
    )
    return x_tr_car, outer_outputs[0], outer_outputs[1]


def _extract_clean_text_side_array(
    df: pd.DataFrame,
    v3_df: pd.DataFrame,
    text_cols: Sequence[str],
) -> np.ndarray:
    """Extract clean non-empty text strings aligned to df (fallback 'none')."""
    cols_data: list[list[str]] = []
    for col in text_cols:
        if col in v3_df.columns:
            raw_vals = v3_df[col].fillna("").astype(str).tolist()
        elif col in df.columns:
            raw_vals = df[col].fillna("").astype(str).tolist()
        else:
            raise KeyError(f"Requested text_feature '{col}' not found in df or deep_scholarly_v3.")
        cleaned = [" ".join(s.strip().split()) if s and s.strip() else "none" for s in raw_vals]
        cols_data.append(cleaned)
    return np.column_stack(cols_data).astype(str)


def _save_stage2_v4_cache_npz(cache: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "layer": np.array([cache["layer"]]),
        "n_folds": np.array([cache["n_folds"]], dtype=np.int64),
        "feature_names": np.array(cache["feature_names"], dtype=str),
        "block_a_cols": np.array(cache["block_a_cols"], dtype=str),
        "block_b_cols": np.array(cache["block_b_cols"], dtype=str),
        "block_c_cols": np.array(cache["block_c_cols"], dtype=str),
        "block_a_mask": np.asarray(cache["block_a_mask"], dtype=bool),
        "block_b_mask": np.asarray(cache["block_b_mask"], dtype=bool),
        "block_c_mask": np.asarray(cache["block_c_mask"], dtype=bool),
        "residual_feature_names": np.array(cache["residual_feature_names"], dtype=str),
        "residual_col_indices": np.asarray(cache["residual_col_indices"], dtype=np.int64),
        "cat_feature_names": np.array(cache["cat_feature_names"], dtype=str),
        "text_feature_names": np.array(cache["text_feature_names"], dtype=str),
        "cat_tr": np.asarray(cache["cat_tr"], dtype=str),
        "cat_te": np.asarray(cache["cat_te"], dtype=str),
        "text_tr": np.asarray(cache["text_tr"], dtype=str),
        "text_te": np.asarray(cache["text_te"], dtype=str),
        "global_to_ge": np.asarray(cache["global_to_ge"], dtype=np.int64),
        "base_p_ge": np.asarray(cache["base_p_ge"], dtype=np.float64),
        "base_mu_ge": np.asarray(cache["base_mu_ge"], dtype=np.float64),
        "base_probs_ge": np.asarray(cache["base_probs_ge"], dtype=np.float64),
        "base_p_te": np.asarray(cache["base_p_te"], dtype=np.float64),
        "base_mu_te": np.asarray(cache["base_mu_te"], dtype=np.float64),
        "base_probs_te": np.asarray(cache["base_probs_te"], dtype=np.float64),
    }
    for k, fold in enumerate(cache["folds"]):
        payload[f"train_idx_{k}"] = np.asarray(fold["train_idx"], dtype=np.int64)
        payload[f"val_idx_{k}"] = np.asarray(fold["val_idx"], dtype=np.int64)
        payload[f"train_weights_{k}"] = np.asarray(fold["train_weights"], dtype=np.float32)
        payload[f"full_train_pos_{k}"] = np.asarray(fold["full_train_pos"], dtype=np.int64)
        payload[f"X_tr_{k}"] = np.asarray(fold["X_tr"], dtype=np.float32)
        payload[f"X_va_{k}"] = np.asarray(fold["X_va"], dtype=np.float32)
        payload[f"X_te_{k}"] = np.asarray(fold["X_te"], dtype=np.float32)
    np.savez_compressed(path, **payload)


def _load_stage2_v4_cache_npz(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as zf:
        layer = str(zf["layer"][0])
        n_folds = int(zf["n_folds"][0])
        feature_names = [str(c) for c in zf["feature_names"].tolist()]
        block_a_cols = [str(c) for c in zf["block_a_cols"].tolist()]
        block_b_cols = [str(c) for c in zf["block_b_cols"].tolist()]
        block_c_cols = [str(c) for c in zf["block_c_cols"].tolist()]
        block_a_mask = zf["block_a_mask"].astype(bool)
        block_b_mask = zf["block_b_mask"].astype(bool)
        block_c_mask = zf["block_c_mask"].astype(bool)
        residual_feature_names = [str(c) for c in zf["residual_feature_names"].tolist()]
        residual_col_indices = zf["residual_col_indices"].astype(np.int64)
        cat_feature_names = [str(c) for c in zf["cat_feature_names"].tolist()]
        text_feature_names = [str(c) for c in zf["text_feature_names"].tolist()]
        cat_tr = zf["cat_tr"].astype(str)
        cat_te = zf["cat_te"].astype(str)
        text_tr = zf["text_tr"].astype(str)
        text_te = zf["text_te"].astype(str)
        global_to_ge = zf["global_to_ge"].astype(np.int64)
        base_p_ge = zf["base_p_ge"].astype(np.float64)
        base_mu_ge = zf["base_mu_ge"].astype(np.float64)
        base_probs_ge = zf["base_probs_ge"].astype(np.float64)
        base_p_te = zf["base_p_te"].astype(np.float64)
        base_mu_te = zf["base_mu_te"].astype(np.float64)
        base_probs_te = zf["base_probs_te"].astype(np.float64)

        folds: list[dict[str, Any]] = []
        for k in range(n_folds):
            folds.append(
                {
                    "fold_k": k,
                    "train_idx": zf[f"train_idx_{k}"].astype(np.int64),
                    "val_idx": zf[f"val_idx_{k}"].astype(np.int64),
                    "train_weights": zf[f"train_weights_{k}"].astype(np.float32),
                    "full_train_pos": zf[f"full_train_pos_{k}"].astype(np.int64),
                    "X_tr": zf[f"X_tr_{k}"].astype(np.float32),
                    "X_va": zf[f"X_va_{k}"].astype(np.float32),
                    "X_te": zf[f"X_te_{k}"].astype(np.float32),
                }
            )

    return {
        "layer": layer,
        "n_folds": n_folds,
        "cache_path": str(path),
        "feature_names": feature_names,
        "block_a_cols": block_a_cols,
        "block_b_cols": block_b_cols,
        "block_c_cols": block_c_cols,
        "block_a_mask": block_a_mask,
        "block_b_mask": block_b_mask,
        "block_c_mask": block_c_mask,
        "residual_feature_names": residual_feature_names,
        "residual_col_indices": residual_col_indices,
        "cat_feature_names": cat_feature_names,
        "text_feature_names": text_feature_names,
        "cat_tr": cat_tr,
        "cat_te": cat_te,
        "text_tr": text_tr,
        "text_te": text_te,
        "global_to_ge": global_to_ge,
        "base_p_ge": base_p_ge,
        "base_mu_ge": base_mu_ge,
        "base_probs_ge": base_probs_ge,
        "base_p_te": base_p_te,
        "base_mu_te": base_mu_te,
        "base_probs_te": base_probs_te,
        "folds": folds,
    }


def get_stage2_v4_fold_data(
    cache: dict[str, Any],
    fold_k: int,
    view: str = "full",
) -> dict[str, Any]:
    """Return fold matrices, indices, and weights for 'full' or 'residual' view."""
    fold = cache["folds"][int(fold_k)]
    if view == "full":
        pos = np.asarray(fold["full_train_pos"], dtype=np.int64)
        return {
            "X_tr": fold["X_tr"][pos],
            "X_va": fold["X_va"],
            "X_te": fold["X_te"],
            "col_names": list(cache["feature_names"]),
            "train_idx": fold["train_idx"][pos],
            "val_idx": fold["val_idx"],
            "train_weights": fold["train_weights"][pos],
        }
    if view == "residual":
        r_idx = np.asarray(cache["residual_col_indices"], dtype=np.int64)
        return {
            "X_tr": fold["X_tr"][:, r_idx],
            "X_va": fold["X_va"][:, r_idx],
            "X_te": fold["X_te"][:, r_idx],
            "col_names": list(cache["residual_feature_names"]),
            "train_idx": fold["train_idx"],
            "val_idx": fold["val_idx"],
            "train_weights": fold["train_weights"],
        }
    raise ValueError(f"Unsupported Stage-2 v4 view '{view}'; expected 'full' or 'residual'.")


def build_or_load_stage2_full2494_cache(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    layer: str = "layer1",
    config_path: str | Path = "configs/session8.yaml",
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Build or load the Session 8 Full-2494 zero-leakage Stage-2 bridge (<= 210 cols)."""
    norm_layer = _normalize_layer_name(layer)
    suffix = "l1" if norm_layer == "layer1" else "l2"

    active_cfg = cfg if cfg is not None else load_config(config_path)
    active_profile = profile or detect_hardware_profile()
    s8 = load_session8_settings(active_cfg, config_path=config_path)

    cache_path = Path(s8["artifacts_s8_dir"]) / f"stage2_full2494_{suffix}.npz"
    if cache_path.exists() and not force_rebuild:
        _LOGGER.info("Loading cached Stage-2 v4 full-2494 features from %s", cache_path)
        return _load_stage2_v4_cache_npz(cache_path)

    s2_cfg = dict(s8["stage2_v4"])
    max_total_cols = int(s2_cfg["max_total_cols"])
    primary_encoders = [str(e) for e in s2_cfg["primary_encoders"]]
    summary_only_encoders = [str(e) for e in s2_cfg["summary_only_encoders"]]
    te_m_smooth = float(s2_cfg["te_m_smooth"])
    inner_cv_folds = int(s2_cfg["inner_cv_folds"])
    w_lt713 = float(s2_cfg.get("w_lt713", s8["w_lt713"]))
    dup_weight = float(s2_cfg.get("dup_weight", s8["dup_weight"]))
    car_min_support = float(s2_cfg["car_min_support"])
    car_min_lift = float(s2_cfg["car_min_lift"])
    car_max_len = int(s2_cfg["car_max_len"])
    car_top_terms = int(s2_cfg["car_top_terms"])
    car_cols = [str(c) for c in s2_cfg["car_cols"]]
    cat_feature_names = [str(c) for c in s2_cfg["cat_features"]]
    text_feature_names = [str(c) for c in s2_cfg["text_features"]]

    id_thresh = int(s8["id_threshold"])
    seed = int(s8["seed"])
    n_splits = int(s8["n_splits"])

    train_raw, test_raw, _ = load_raw_datasets(active_cfg)
    train_df = clean_dataframe(train_raw, is_train=True, id_threshold=id_thresh)
    test_df = clean_dataframe(test_raw, is_train=False, id_threshold=id_thresh)

    n_train = len(train_df)
    n_test = len(test_df)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    dup_groups = build_duplicate_group_ids(train_df)
    strata_all = _build_strata(train_df)
    author_comps = _compute_author_component_ids(train_df)

    ge_global_idx = np.flatnonzero(ids_all >= id_thresh).astype(np.int64)
    global_to_ge = np.full(n_train, -1, dtype=np.int64)
    global_to_ge[ge_global_idx] = np.arange(len(ge_global_idx), dtype=np.int64)

    # 1. Outer fold splits
    if norm_layer == "layer1":
        raw_splits = build_layer1_splits(
            train_df=train_df,
            n_splits=n_splits,
            n_repeats=1,
            seed=seed,
            w_lt713=w_lt713,
            id_threshold=id_thresh,
        )
        inner_groups = dup_groups
    else:
        raw_splits = build_layer2_author_group_splits(
            train_df=train_df,
            n_splits=n_splits,
            seed=seed,
            w_lt713=w_lt713,
            id_threshold=id_thresh,
        )
        inner_groups = author_comps

    raw_fold_weights = _build_fold_weights(raw_splits, dup_groups, dup_weight)

    # 2. Block A (45 cols)
    block_a_bundle = _build_block_a_v4_arrays(
        primary_encoders=primary_encoders,
        summary_only_encoders=summary_only_encoders,
        models_s7_dir=Path(s8["models_s7_dir"]),
        layer=norm_layer,
    )
    block_a_cols = list(block_a_bundle["block_a_cols"])
    if norm_layer == "layer1":
        base_p_ge = block_a_bundle["base_p_oof"][ge_global_idx]
        base_mu_ge = block_a_bundle["base_mu_oof"][ge_global_idx]
        base_probs_ge = block_a_bundle["base_probs_oof"][ge_global_idx]
    else:
        base_p_ge = block_a_bundle["base_p_oof"]
        base_mu_ge = block_a_bundle["base_mu_oof"]
        base_probs_ge = block_a_bundle["base_probs_oof"]

    # 3. Deep Scholarly v3 + Base Enrichment + DOI Forensics
    deep_v3_all = pd.read_parquet(Path(s8["deep_enrichment_v3_path"]))
    v3_tr, v3_te = _resolve_enrichment_splits(train_df, test_df, deep_v3_all, active_cfg)

    s1_enr_all = pd.read_parquet(Path(s8["external_enrichment_path"]))
    enr_tr, enr_te = _resolve_enrichment_splits(train_df, test_df, s1_enr_all, active_cfg)
    doi_tr, doi_te = build_doi_forensic_features(train_df, test_df, active_cfg)

    # Block B.1: 24 Deep v3 numeric cols (unlabeled)
    v3_num_cols = list(_DEEP_V3_NUMERIC_COLS)
    x_v3_num_tr = np.nan_to_num(
        v3_tr[v3_num_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float32)
    x_v3_num_te = np.nan_to_num(
        v3_te[v3_num_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float32)

    # Block B.2: Tokenized Deep v3 strings for 8 fold-local inner-OOF TE cols
    te_str_cols = list(_DEEP_V3_TE_STRING_COLS)
    tr_tokens = {
        col: [_tokenize_comma_field(v) for v in v3_tr[col].tolist()] for col in te_str_cols
    }
    te_tokens = {
        col: [_tokenize_comma_field(v) for v in v3_te[col].tolist()] for col in te_str_cols
    }

    # Block B.3: 8 unlabeled within-(venue, year) citation signals
    wv_tr_df, wv_te_df = compute_within_venue_citation_features(
        train_df, test_df, enr_tr, enr_te, cfg=active_cfg
    )
    wv_cols = list(_WITHIN_VY_8_COLS)
    x_wv_tr = np.nan_to_num(
        wv_tr_df[wv_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float32)
    x_wv_te = np.nan_to_num(
        wv_te_df[wv_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float32)

    # Block B.4: 24 Clean Dual-View features
    dv_npz_path = Path(
        s8["dual_view_clean_l1_path"] if norm_layer == "layer1" else s8["dual_view_clean_l2_path"]
    )
    dv_fold_mats: list[dict[str, np.ndarray]] = []
    dv_cols: list[str] = []
    need_dv_recompute = not dv_npz_path.exists()
    if not need_dv_recompute:
        with np.load(dv_npz_path, allow_pickle=False) as zf:
            dv_cols = [str(c) for c in zf["feature_names"].tolist()]
            for k, sp in enumerate(raw_splits):
                if not (
                    np.array_equal(zf[f"train_idx_{k}"].astype(np.int64), sp.train_idx)
                    and np.array_equal(zf[f"val_idx_{k}"].astype(np.int64), sp.val_idx)
                ):
                    need_dv_recompute = True
                    break
                dv_fold_mats.append(
                    {
                        "X_tr": zf[f"X_tr_{k}"].astype(np.float32),
                        "X_va": zf[f"X_va_{k}"].astype(np.float32),
                        "X_te": zf[f"X_te_{k}"].astype(np.float32),
                    }
                )

    if need_dv_recompute:
        _LOGGER.info(
            "Recomputing clean dual-view features for %s to guarantee exact 0%% group overlap alignment.",
            norm_layer,
        )
        dv_ctx = prepare_clean_dual_view_context(
            cfg=active_cfg,
            config_path=active_cfg.project_root / "configs" / "session7.yaml",
            train_df=train_df,
            test_df=test_df,
        )
        test_idx_arr = np.arange(n_test, dtype=np.int64)

        def _compute_dv_fold(k: int, sp: Any, w_fit: np.ndarray) -> tuple[int, list[np.ndarray], list[str]]:
            outs, cols = compute_clean_dual_view_block(
                fit_idx=sp.train_idx,
                fit_weights=w_fit,
                eval_idx_batches=[sp.train_idx, sp.val_idx, test_idx_arr],
                is_test_batch=[False, False, True],
                ctx=dv_ctx,
            )
            return k, outs, cols

        n_workers = min(int(active_profile.n_jobs), len(raw_splits), 5)
        if n_workers > 1:
            dv_res = Parallel(n_jobs=n_workers, prefer="threads")(
                delayed(_compute_dv_fold)(k, sp, w_fit)
                for k, (sp, w_fit) in enumerate(zip(raw_splits, raw_fold_weights))
            )
        else:
            dv_res = [
                _compute_dv_fold(k, sp, w_fit)
                for k, (sp, w_fit) in enumerate(zip(raw_splits, raw_fold_weights))
            ]
        dv_res.sort(key=lambda item: item[0])
        dv_cols = list(dv_res[0][2])
        dv_fold_mats = [
            {
                "X_tr": outs[0].astype(np.float32),
                "X_va": outs[1].astype(np.float32),
                "X_te": outs[2].astype(np.float32),
            }
            for _, outs, _ in dv_res
        ]

    # 4. Block C: Session 3 nested OOF cache + Upgraded CO3029 CARs
    s3_cache = build_or_load_session3_nested_oof_cache(
        active_cfg,
        active_profile,
        w_lt713=w_lt713,
        dup_weight=dup_weight,
        layer=norm_layer,
    )
    if norm_layer == "layer1":
        s3_folds = [f for f in s3_cache["folds"] if int(f["repeat_idx"]) == 0]
    else:
        s3_folds = list(s3_cache["folds"])
    if len(s3_folds) != len(raw_splits):
        raise ValueError(f"Session 3 fold count mismatch: {len(s3_folds)} vs {len(raw_splits)}")

    for k, (sp, s3_f) in enumerate(zip(raw_splits, s3_folds)):
        if not (
            np.array_equal(np.asarray(s3_f["train_idx"], dtype=np.int64), sp.train_idx)
            and np.array_equal(np.asarray(s3_f["val_idx"], dtype=np.int64), sp.val_idx)
        ):
            raise AssertionError(f"Session 3 {norm_layer} fold {k} split alignment mismatch.")

    s3_avail_set = set(str(c) for c in s3_cache["feature_names"])
    s3_c_cols = [c for c in _BLOCK_C_S3_CURATED_COLS if c in s3_avail_set]

    base_struct_tr, base_struct_te, base_struct_names, tok_tr, tok_te, tok_names = (
        build_session3_itemset_matrices(
            train_df=train_df,
            test_df=test_df,
            doi_train_df=doi_tr,
            doi_test_df=doi_te,
            enrichment_df=s1_enr_all,
        )
    )
    aug_struct_tr, aug_struct_te, aug_struct_names = _augment_itemset_matrices_with_deep_v3(
        base_struct_tr, base_struct_te, base_struct_names, v3_tr, v3_te
    )

    # 5. CatBoost categorical + text side-arrays (aligned to full train_df & test_df)
    cat_tr_df, cat_te_df = _prepare_v3_cat_frames(
        cfg=active_cfg,
        train_df=train_df,
        test_df=test_df,
        s6={"external_enrichment_path": str(s8["external_enrichment_path"])},
        cat_cols=cat_feature_names,
        doi_train_df=doi_tr,
        doi_test_df=doi_te,
        enrichment_df=s1_enr_all,
    )
    cat_tr = cat_tr_df[cat_feature_names].astype(str).to_numpy(dtype=str)
    cat_te = cat_te_df[cat_feature_names].astype(str).to_numpy(dtype=str)
    text_tr = _extract_clean_text_side_array(train_df, v3_tr, text_feature_names)
    text_te = _extract_clean_text_side_array(test_df, v3_te, text_feature_names)

    # 6. Build all 5 folds cleanly
    te_col_names: list[str] = []
    for col in te_str_cols:
        te_col_names.extend([f"dv3_te_{col}_gain", f"dv3_te_{col}_worth"])

    block_b_cols = v3_num_cols + te_col_names + wv_cols + dv_cols
    block_c_cols = s3_c_cols + car_cols

    # Trim Block C S3 cols if needed to satisfy max_total_cols strictly
    budget_c_s3 = max_total_cols - len(block_a_cols) - len(block_b_cols) - len(car_cols)
    if budget_c_s3 < 0:
        raise ValueError(
            f"Block A ({len(block_a_cols)}) + Block B ({len(block_b_cols)}) + CAR ({len(car_cols)}) "
            f"exceeds max_total_cols={max_total_cols}."
        )
    if len(s3_c_cols) > budget_c_s3:
        s3_c_cols = s3_c_cols[:budget_c_s3]
        block_c_cols = s3_c_cols + car_cols

    feature_names = block_a_cols + block_b_cols + block_c_cols
    n_total = len(feature_names)
    if n_total > max_total_cols:
        raise ValueError(f"Total cols {n_total} exceeds max_total_cols={max_total_cols}.")

    block_a_mask = np.zeros(n_total, dtype=bool)
    block_b_mask = np.zeros(n_total, dtype=bool)
    block_c_mask = np.zeros(n_total, dtype=bool)
    n_a = len(block_a_cols)
    n_b = len(block_b_cols)
    block_a_mask[:n_a] = True
    block_b_mask[n_a : n_a + n_b] = True
    block_c_mask[n_a + n_b :] = True
    residual_col_indices = np.flatnonzero(~block_a_mask).astype(np.int64)
    residual_feature_names = [feature_names[int(i)] for i in residual_col_indices]

    test_idx_arr = np.arange(n_test, dtype=np.int64)
    folds_out: list[dict[str, Any]] = []

    for k, (sp, w_fit_raw, s3_f, dv_m) in enumerate(
        zip(raw_splits, raw_fold_weights, s3_folds, dv_fold_mats)
    ):
        tr_raw_idx = np.asarray(sp.train_idx, dtype=np.int64)
        va_idx = np.asarray(sp.val_idx, dtype=np.int64)

        # Remove any lt713 row sharing a duplicate group with val_idx (strict 0% dup overlap)
        val_dup_set = set(dup_groups[va_idx].tolist())
        keep_mask = np.array(
            [int(dup_groups[r]) not in val_dup_set for r in tr_raw_idx.tolist()],
            dtype=bool,
        )
        keep_pos = np.flatnonzero(keep_mask).astype(np.int64)
        tr_idx = tr_raw_idx[keep_pos]
        tr_w = np.asarray(w_fit_raw, dtype=np.float32)[keep_pos]

        overlap = set(dup_groups[tr_idx].tolist()) & val_dup_set
        if overlap:
            raise AssertionError(f"Fold {k} ({norm_layer}) duplicate leakage detected: {overlap}")

        # Block A
        va_ge_local = global_to_ge[va_idx]
        if np.any(va_ge_local < 0):
            raise ValueError(f"Fold {k} val_idx has id < {id_thresh}.")
        if norm_layer == "layer1":
            full_train_pos = np.arange(len(tr_idx), dtype=np.int64)
            x_tr_a = block_a_bundle["block_a_oof"][tr_idx]
            x_va_a = block_a_bundle["block_a_oof"][va_idx]
        else:
            full_train_pos = np.flatnonzero(ids_all[tr_idx] >= id_thresh).astype(np.int64)
            x_tr_a = np.zeros((len(tr_idx), n_a), dtype=np.float32)
            tr_ge_global = tr_idx[full_train_pos]
            tr_ge_local = global_to_ge[tr_ge_global]
            if np.any(tr_ge_local < 0):
                raise ValueError(f"Fold {k} L2 has unmapped ge713 index.")
            x_tr_a[full_train_pos] = block_a_bundle["block_a_oof"][tr_ge_local]
            x_va_a = block_a_bundle["block_a_oof"][va_ge_local]
        x_te_a = block_a_bundle["block_a_test"]

        # Block B.2: 8 Deep v3 inner-OOF TE cols
        x_tr_te, [x_va_te, x_te_te], te_cols_got = compute_deep_v3_te_fold_block(
            fit_idx=tr_idx,
            fit_weights=tr_w,
            eval_batches=[va_idx, test_idx_arr],
            is_test_batch=[False, True],
            tr_tokens=tr_tokens,
            te_tokens=te_tokens,
            te_cols=te_str_cols,
            y_all=y_all,
            inner_groups=inner_groups,
            inner_strata=strata_all,
            te_m_smooth=te_m_smooth,
            inner_cv_folds=inner_cv_folds,
            seed=seed + 100 + k,
        )
        assert te_cols_got == te_col_names

        # Block B combined
        x_tr_b = np.hstack(
            [x_v3_num_tr[tr_idx], x_tr_te, x_wv_tr[tr_idx], dv_m["X_tr"][keep_pos]]
        ).astype(np.float32)
        x_va_b = np.hstack(
            [x_v3_num_tr[va_idx], x_va_te, x_wv_tr[va_idx], dv_m["X_va"]]
        ).astype(np.float32)
        x_te_b = np.hstack(
            [x_v3_num_te, x_te_te, x_wv_te, dv_m["X_te"]]
        ).astype(np.float32)

        # Block C.1: Session 3 curated cols
        x_tr_s3_raw, x_va_s3, x_te_s3, s3_got = get_fold_dense_matrices(
            s3_cache, int(s3_f["fold_k"]), feature_mask=s3_c_cols
        )
        assert s3_got == s3_c_cols
        x_tr_s3 = x_tr_s3_raw[keep_pos]

        # Block C.2: 7 Upgraded FP-Growth CARs (inner-OOF on tr_idx)
        x_tr_car, x_va_car, x_te_car = compute_upgraded_cars_fold_block(
            fit_idx=tr_idx,
            val_idx=va_idx,
            struct_tr=aug_struct_tr,
            struct_te=aug_struct_te,
            tok_tr=tok_tr,
            tok_te=tok_te,
            struct_names=aug_struct_names,
            tok_names=tok_names,
            y_all=y_all,
            inner_groups=inner_groups,
            inner_strata=strata_all,
            min_support=car_min_support,
            min_lift=car_min_lift,
            max_len=car_max_len,
            top_terms=car_top_terms,
            inner_cv_folds=inner_cv_folds,
            seed=seed + 200 + k,
        )

        x_tr_c = np.hstack([x_tr_s3, x_tr_car]).astype(np.float32)
        x_va_c = np.hstack([x_va_s3, x_va_car]).astype(np.float32)
        x_te_c = np.hstack([x_te_s3, x_te_car]).astype(np.float32)

        x_tr = np.nan_to_num(np.hstack([x_tr_a, x_tr_b, x_tr_c]), nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32
        )
        x_va = np.nan_to_num(np.hstack([x_va_a, x_va_b, x_va_c]), nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32
        )
        x_te = np.nan_to_num(np.hstack([x_te_a, x_te_b, x_te_c]), nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32
        )
        assert x_tr.shape[1] == n_total and x_va.shape[1] == n_total and x_te.shape[1] == n_total

        folds_out.append(
            {
                "fold_k": k,
                "train_idx": tr_idx,
                "val_idx": va_idx,
                "train_weights": tr_w,
                "full_train_pos": full_train_pos,
                "X_tr": x_tr,
                "X_va": x_va,
                "X_te": x_te,
            }
        )

    cache = {
        "layer": norm_layer,
        "n_folds": len(folds_out),
        "cache_path": str(cache_path),
        "feature_names": feature_names,
        "block_a_cols": block_a_cols,
        "block_b_cols": block_b_cols,
        "block_c_cols": block_c_cols,
        "block_a_mask": block_a_mask,
        "block_b_mask": block_b_mask,
        "block_c_mask": block_c_mask,
        "residual_feature_names": residual_feature_names,
        "residual_col_indices": residual_col_indices,
        "cat_feature_names": cat_feature_names,
        "text_feature_names": text_feature_names,
        "cat_tr": cat_tr,
        "cat_te": cat_te,
        "text_tr": text_tr,
        "text_te": text_te,
        "global_to_ge": global_to_ge,
        "base_p_ge": base_p_ge,
        "base_mu_ge": base_mu_ge,
        "base_probs_ge": base_probs_ge,
        "base_p_te": block_a_bundle["base_p_test"],
        "base_mu_te": block_a_bundle["base_mu_test"],
        "base_probs_te": block_a_bundle["base_probs_test"],
        "folds": folds_out,
    }
    _save_stage2_v4_cache_npz(cache, cache_path)
    _LOGGER.info(
        "Built Stage-2 v4 Full-2494 cache (%s): %d cols (A=%d, B=%d, C=%d), saved to %s",
        norm_layer,
        len(feature_names),
        len(block_a_cols),
        len(block_b_cols),
        len(block_c_cols),
        cache_path,
    )
    return cache


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Session 8 Stage-2 Full-2494 Bridge caches.")
    parser.add_argument("--config", type=str, default="configs/session8.yaml", help="YAML config path.")
    parser.add_argument("--force-rebuild", action="store_true", help="Rebuild cached .npz files.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    profile = detect_hardware_profile()

    for layer_name in ("layer1", "layer2"):
        c = build_or_load_stage2_full2494_cache(
            cfg=cfg,
            profile=profile,
            layer=layer_name,
            config_path=args.config,
            force_rebuild=bool(args.force_rebuild),
        )
        print(
            f"[{layer_name}] cols={len(c['feature_names'])} "
            f"(A={len(c['block_a_cols'])}, B={len(c['block_b_cols'])}, C={len(c['block_c_cols'])}) "
            f"fold0_tr={len(c['folds'][0]['train_idx'])} "
            f"fold0_full_tr={len(c['folds'][0]['full_train_pos'])} "
            f"fold0_va={len(c['folds'][0]['val_idx'])} "
            f"path={c['cache_path']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
