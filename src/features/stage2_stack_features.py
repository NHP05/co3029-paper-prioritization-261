"""WP1: Zero-leakage Stage-2 Encoder-to-Tabular Feature Bridge & Stratified 298-Batch Grouping."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from src.features.citation_graph import (
    WITHIN_VENUE_CITATION_COLS,
    compute_within_venue_citation_features,
    load_enrichment_split,
)
from src.features.nested_oof_cache import (
    _compute_author_component_ids,
    build_or_load_session3_nested_oof_cache,
    get_fold_dense_matrices,
)
from src.features.scientific_embeddings import (
    compute_dual_view_oof_block,
    prepare_dual_view_embeddings_context,
)
from src.optimization.cv_splitter import _build_strata
from src.utils.config import ProjectConfig, load_config, resolve_project_root
from src.utils.hardware_runtime import RuntimeProfile, detect_hardware_profile
from src.utils.io_cleaner import build_duplicate_group_ids, clean_dataframe, load_raw_datasets

_LOGGER = logging.getLogger(__name__)

_BLOCK_C_CITATION_COLS: tuple[str, ...] = (
    # Within-(venue, year) citation signals (9)
    "cit_pctl_in_vy",
    "cit_infl_pctl_in_vy",
    "cit_zscore_in_vy",
    "cit_refs_pctl_in_vy",
    "cit_pages_pctl_in_vy",
    "cit_recent2y_pctl_in_vy",
    "cit_is_top10pct_in_vy",
    "cit_is_zero_and_old",
    "cited_ai_ml_ratio",
    # Compact citation SVD (8)
    "cit_svd_0",
    "cit_svd_1",
    "cit_svd_2",
    "cit_svd_3",
    "cit_svd_4",
    "cit_svd_5",
    "cit_svd_6",
    "cit_svd_7",
    # Unlabeled citation scalars (9)
    "cit_log_cited_by",
    "cit_citations_per_year",
    "cit_influential_ratio",
    "cit_log_n_refs",
    "cit_biblio_pages",
    "cit_has_abstract_or_tldr",
    "cit_recovered_n_authors",
    "cit_n_topics",
    "cit_recent_2y_share",
    # Top fold-local citation OOF features (12)
    "oof_cit_dir_mean_gain",
    "oof_cit_dir_worth_rate",
    "oof_cit_cos_L5",
    "oof_cit_cos_L45",
    "oof_cit_cos_L5_minus_L1",
    "oof_cit_knn_gain_k15",
    "oof_cit_knn_worth_k15",
    "oof_cit_ridge_gain",
    "oof_cit_logreg_worth",
    "oof_cit_nbsvm_worth",
    "oof_cit_te_topic_gain_mean",
    "oof_cit_te_topic_worth_mean",
)

_BLOCK_C_GRAPH_AUTHOR_COLS: tuple[str, ...] = (
    # Recovered author stats (8)
    "auth_is_missing",
    "auth_n_authors",
    "auth_is_all_caps",
    "auth_has_leading_comma",
    "auth_first_freq",
    "auth_last_freq",
    "auth_max_freq",
    "auth_mean_freq",
    # Coauthor topology (7)
    "graph_pagerank_max",
    "graph_pagerank_mean",
    "graph_deg_cent_max",
    "graph_wdeg_max",
    "graph_core_max",
    "graph_comp_size_max",
    "graph_comm_size_max",
    # Fold-local recovered coauthor LP & graph OOF (12)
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
)

_BLOCK_C_TEMPORAL_BLOCK_COLS: tuple[str, ...] = (
    "sub_venue_freq",
    "doi_prefix_freq",
    "springer_isbn_freq",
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
)

_BLOCK_C_DOI_COLS: tuple[str, ...] = (
    "kr_track_num_norm",
    "doi_year_gap",
    "has_doi_year",
    "is_corrupted_ceur",
    "is_s2",
    "is_non_paper_header",
    "is_cav",
    "is_lics",
    "is_kr",
    "is_lpnmr",
    "is_iclp",
    "is_eptcs_in_cav",
)

_BLOCK_C_TEXT_ABS_COLS: tuple[str, ...] = (
    "txt_len_chars",
    "txt_len_words",
    "txt_all_caps_tokens",
    "txt_has_colon",
    "txt_is_short_paper",
    "txt_is_invited_talk",
    "txt_persona_net_score",
    "abs_word_len",
    "oof_cos_global_L5_minus_L1",
    "oof_cos_venue_L5_minus_L1",
    "oof_cos_subvenue_L45_minus_L1",
    "oof_knn_gain_k10",
    "oof_knn_worth_k10",
    "oof_lin_ridge_gain",
    "oof_lin_logreg_worth",
    "oof_lin_ord_mu",
    "oof_lin_nbsvm_worth",
    "oof_lin_nbsvm_high",
    "oof_lin_cnb_worth",
    "oof_abs_cos_global_L5_minus_L1",
    "oof_abs_cos_venue_L5_minus_L1",
    "oof_abs_knn_gain_k15",
    "oof_abs_knn_worth_k15",
    "oof_abs_ridge_gain",
    "oof_abs_logreg_worth",
    "oof_abs_ord_mu",
    "oof_abs_nbsvm_worth",
)


def load_session6_settings(
    cfg: ProjectConfig | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load Session 6 YAML settings and resolve all relative paths under project_root."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    if config_path is None:
        yaml_path = root / "configs" / "session6.yaml"
    else:
        p = Path(config_path)
        yaml_path = p if p.is_absolute() else (root / p)

    if not yaml_path.exists():
        raise FileNotFoundError(f"Session 6 config YAML not found: {yaml_path}")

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
        "blending_reg_lambda": float(
            raw.get("blending_reg_lambda", (raw.get("blending", {}) or {}).get("reg_lambda", 0.012))
        ),
        "artifacts_dir": _res("artifacts_dir", "artifacts/session1"),
        "artifacts_s3_dir": _res("artifacts_s3_dir", "artifacts/session3"),
        "artifacts_s4_dir": _res("artifacts_s4_dir", "artifacts/session4"),
        "artifacts_s5_dir": _res("artifacts_s5_dir", "artifacts/session5"),
        "artifacts_s6_dir": _res("artifacts_s6_dir", "artifacts/session6"),
        "models_s4_dir": _res("models_s4_dir", "artifacts/session4/models"),
        "models_s5_dir": _res("models_s5_dir", "artifacts/session5/models"),
        "models_s6_dir": _res("models_s6_dir", "artifacts/session6/models"),
        "models_s6_final_dir": _res("models_s6_final_dir", "artifacts/session6/models_final"),
        "external_enrichment_path": _res(
            "external_enrichment_path", "data/external/scholarly_enrichment.parquet"
        ),
        "stage2_features": dict(raw.get("stage2_features", {}) or {}),
        "dual_view_embeddings": dict(raw.get("dual_view_embeddings", {}) or {}),
        "ltr_298": dict(raw.get("ltr_298", {}) or {}),
        "models_s6": dict(raw.get("models_s6", {}) or {}),
    }


def apply_encoder_logit_jitter(
    X_tr: np.ndarray,
    col_names: Sequence[str],
    std: float,
    seed: int,
) -> np.ndarray:
    """Apply zero-mean Gaussian jitter strictly to Block A (`enc_*` or `s2_enc_*`) columns during tree fitting."""
    X_out = np.array(X_tr, dtype=np.float32, copy=True)
    if float(std) <= 0.0 or X_out.shape[0] == 0:
        return X_out
    block_a_idx = np.array(
        [i for i, c in enumerate(col_names) if str(c).startswith(("enc_", "s2_enc_"))],
        dtype=np.int64,
    )
    if len(block_a_idx) == 0:
        return X_out
    rng = np.random.default_rng(int(seed))
    noise = rng.normal(loc=0.0, scale=float(std), size=(X_out.shape[0], len(block_a_idx))).astype(
        np.float32
    )
    X_out[:, block_a_idx] += noise
    return X_out


def compute_group_weights_from_counts(
    row_weights: np.ndarray,
    group_counts: Sequence[int],
) -> np.ndarray:
    """Aggregate per-row weights into per-group mean weights for XGBRanker."""
    w = np.asarray(row_weights, dtype=np.float32)
    grp_w = np.empty(len(group_counts), dtype=np.float32)
    pos = 0
    for gi, cnt in enumerate(group_counts):
        c = int(cnt)
        grp_w[gi] = float(np.mean(w[pos : pos + c])) if c > 0 else 1.0
        pos += c
    return grp_w


def build_stratified_298_groups(
    venues: np.ndarray,
    y_labels: np.ndarray,
    row_weights: np.ndarray,
    group_size: int = 298,
    n_perms: int = 3,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Build deterministic stratified cross-venue groups of ~298 papers across n_perms permutations.

    Returns `(idx_aug, y_aug, w_aug, group_counts)` so callers can slice `X[idx_aug]` cleanly.
    """
    v_arr = np.asarray([str(v).strip().lower() for v in venues], dtype=object)
    y_arr = np.asarray(y_labels, dtype=np.int64)
    w_arr = np.asarray(row_weights, dtype=np.float32)
    n = len(v_arr)
    if n == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float32),
            [],
        )

    n_groups = max(1, int(round(float(n) / max(1.0, float(group_size)))))
    n_perms_eff = max(1, int(n_perms))

    # Build finest valid stratification keys (venue_label -> venue -> uniform fallback)
    vy_keys = np.array([f"{v}_{int(y)}" for v, y in zip(v_arr, y_arr)], dtype=object)
    _, vy_counts = np.unique(vy_keys, return_counts=True)
    _, v_counts = np.unique(v_arr, return_counts=True)

    idx_chunks: list[np.ndarray] = []
    group_counts: list[int] = []

    for p in range(n_perms_eff):
        rng = np.random.default_rng(int(seed) + p * 101)
        if n_groups == 1 or n < 2:
            perm_idx = rng.permutation(n).astype(np.int64)
            idx_chunks.append(perm_idx)
            group_counts.append(int(n))
            continue

        if int(np.min(vy_counts)) >= n_groups:
            strat = vy_keys
        elif int(np.min(v_counts)) >= n_groups:
            strat = v_arr
        else:
            strat = y_arr

        _, s_counts = np.unique(strat, return_counts=True)
        if len(s_counts) >= 2 and int(np.min(s_counts)) >= n_groups:
            skf = StratifiedKFold(n_splits=n_groups, shuffle=True, random_state=int(seed) + p * 101)
            for _, g_idx in skf.split(np.zeros(n, dtype=np.int8), strat):
                g_perm = rng.permutation(g_idx).astype(np.int64)
                idx_chunks.append(g_perm)
                group_counts.append(int(len(g_perm)))
        else:
            perm_all = rng.permutation(n).astype(np.int64)
            for g_idx in np.array_split(perm_all, n_groups):
                idx_chunks.append(g_idx.astype(np.int64))
                group_counts.append(int(len(g_idx)))

    idx_aug = np.concatenate(idx_chunks).astype(np.int64)
    return idx_aug, y_arr[idx_aug], w_arr[idx_aug], group_counts


def _build_block_a_arrays(
    stage1_encoders: Sequence[str],
    top3_encoders: Sequence[str],
    top3_weights: Sequence[float],
    models_s5_dir: Path,
    layer: str,
) -> dict[str, Any]:
    """Load Stage-1 encoder OOF & test predictions and assemble Block A + top-3 consensus arrays."""
    suffix = "l1" if layer == "layer1" else "l2"
    enc_data: dict[str, dict[str, np.ndarray]] = {}
    n_ge: int | None = None
    n_test: int | None = None

    for enc_name in stage1_encoders:
        npz_path = Path(models_s5_dir) / f"{enc_name}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing Stage-1 encoder artifact: {npz_path}")
        with np.load(npz_path, allow_pickle=False) as zf:
            oof_logits = zf[f"oof_logits_{suffix}"].astype(np.float64)
            oof_probs = zf[f"oof_probs_{suffix}"].astype(np.float64)
            oof_p_worth = zf[f"oof_p_worth_{suffix}"].astype(np.float64)
            oof_mu_gain = zf[f"oof_mu_gain_{suffix}"].astype(np.float64)

            test_logits = zf["test_logits_l1"].astype(np.float64)
            test_probs = zf["test_probs_l1"].astype(np.float64)
            test_p_worth = zf["test_p_worth_l1"].astype(np.float64)
            test_mu_gain = zf["test_mu_gain_l1"].astype(np.float64)

        if n_ge is None:
            n_ge = oof_probs.shape[0]
            n_test = test_probs.shape[0]
        elif oof_probs.shape[0] != n_ge or test_probs.shape[0] != n_test:
            raise ValueError(f"Shape mismatch in {npz_path}: got {oof_probs.shape}, {test_probs.shape}")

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

    assert n_ge is not None and n_test is not None

    def _assemble_split(split_prefix: str) -> tuple[np.ndarray, list[str]]:
        cols: list[str] = []
        mats: list[np.ndarray] = []
        all_pw: list[np.ndarray] = []
        all_mu: list[np.ndarray] = []
        top3_pw: list[np.ndarray] = []
        top3_mu: list[np.ndarray] = []

        for enc_name in stage1_encoders:
            d = enc_data[str(enc_name)]
            logits = d[f"{split_prefix}_logits"]
            probs = np.clip(d[f"{split_prefix}_probs"], 1e-12, 1.0)
            probs = probs / np.sum(probs, axis=1, keepdims=True)
            pw = np.clip(d[f"{split_prefix}_p_worth"], 1e-5, 1.0 - 1e-5)
            mu = np.clip(d[f"{split_prefix}_mu_gain"], 0.0, 1.0)
            logit_pw = np.log(pw / (1.0 - pw))
            entropy = -np.sum(probs * np.log(probs), axis=1)

            for j in range(5):
                cols.append(f"enc_{enc_name}_logit_{j}")
            cols.extend(
                [
                    f"enc_{enc_name}_logit_worth",
                    f"enc_{enc_name}_mu_gain",
                    f"enc_{enc_name}_entropy",
                ]
            )
            block = np.column_stack([logits, logit_pw, mu, entropy]).astype(np.float32)
            mats.append(block)
            all_pw.append(pw)
            all_mu.append(mu)
            if str(enc_name) in set(top3_encoders):
                top3_pw.append(pw)
                top3_mu.append(mu)

        pw_all_mat = np.column_stack(all_pw)
        mu_all_mat = np.column_stack(all_mu)
        pw_top3_mat = np.column_stack(top3_pw)
        mu_top3_mat = np.column_stack(top3_mu)

        cons_cols = [
            "enc_all4_p_worth_mean",
            "enc_all4_p_worth_std",
            "enc_all4_p_worth_min",
            "enc_all4_p_worth_max",
            "enc_all4_mu_gain_mean",
            "enc_all4_mu_gain_std",
            "enc_all4_mu_gain_min",
            "enc_all4_mu_gain_max",
            "enc_top3_p_worth_mean",
            "enc_top3_p_worth_std",
            "enc_top3_p_worth_min",
            "enc_top3_p_worth_max",
            "enc_top3_mu_gain_mean",
            "enc_top3_mu_gain_std",
            "enc_top3_mu_gain_min",
            "enc_top3_mu_gain_max",
        ]
        cons_mat = np.column_stack(
            [
                np.mean(pw_all_mat, axis=1),
                np.std(pw_all_mat, axis=1),
                np.min(pw_all_mat, axis=1),
                np.max(pw_all_mat, axis=1),
                np.mean(mu_all_mat, axis=1),
                np.std(mu_all_mat, axis=1),
                np.min(mu_all_mat, axis=1),
                np.max(mu_all_mat, axis=1),
                np.mean(pw_top3_mat, axis=1),
                np.std(pw_top3_mat, axis=1),
                np.min(pw_top3_mat, axis=1),
                np.max(pw_top3_mat, axis=1),
                np.mean(mu_top3_mat, axis=1),
                np.std(mu_top3_mat, axis=1),
                np.min(mu_top3_mat, axis=1),
                np.max(mu_top3_mat, axis=1),
            ]
        ).astype(np.float32)
        cols.extend(cons_cols)
        mats.append(cons_mat)
        out_mat = np.nan_to_num(np.hstack(mats), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return out_mat, cols

    block_a_oof, block_a_cols = _assemble_split("oof")
    block_a_test, block_a_cols_te = _assemble_split("test")
    assert block_a_cols == block_a_cols_te

    # Weighted top-3 encoder consensus base predictions for View S2-Residual
    w_arr = np.asarray(top3_weights, dtype=np.float64)
    w_arr = w_arr / np.sum(w_arr)

    def _weighted_base(split_prefix: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p_sum = np.zeros(n_ge if split_prefix == "oof" else n_test, dtype=np.float64)
        mu_sum = np.zeros_like(p_sum)
        probs_sum = np.zeros((len(p_sum), 5), dtype=np.float64)
        for enc_name, wt in zip(top3_encoders, w_arr):
            d = enc_data[str(enc_name)]
            p_sum += wt * d[f"{split_prefix}_p_worth"]
            mu_sum += wt * d[f"{split_prefix}_mu_gain"]
            probs_sum += wt * d[f"{split_prefix}_probs"]
        probs_sum = np.clip(probs_sum, 1e-6, None)
        probs_sum /= np.sum(probs_sum, axis=1, keepdims=True)
        return (
            np.clip(p_sum, 0.0, 1.0),
            np.clip(mu_sum, 0.0, 1.0),
            probs_sum,
        )

    base_p_oof, base_mu_oof, base_probs_oof = _weighted_base("oof")
    base_p_te, base_mu_te, base_probs_te = _weighted_base("test")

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


def _select_block_b_col_indices(
    dv_cols: list[str],
    encoders: Sequence[str],
    views: Sequence[str],
    ridge_alphas: Sequence[float],
) -> tuple[np.ndarray, list[str]]:
    """Select the 36 curated Block B columns (<= 36) from compute_dual_view_oof_block."""
    name_to_idx = {str(c): i for i, c in enumerate(dv_cols)}
    top_ridge_alpha = float(ridge_alphas[-1]) if ridge_alphas else 5.0

    # Locate top_m token dynamically in case top_m_proto != 2
    sel_cols: list[str] = []
    sel_idx: list[int] = []
    for enc_name in encoders:
        for view in views:
            prefix = f"oof_dv_{enc_name}_{view}"
            topm_col = next(
                (c for c in dv_cols if c.startswith(f"{prefix}_diff_top") and c.endswith("_L5_L1")),
                f"{prefix}_diff_top2_L5_L1",
            )
            ridge_col = f"{prefix}_ridge_a{top_ridge_alpha:g}_gain"
            if ridge_col not in name_to_idx:
                ridge_col = next((c for c in dv_cols if c.startswith(f"{prefix}_ridge_a")), ridge_col)

            wanted = [
                f"{prefix}_max_sim_proto_L5",
                f"{prefix}_max_sim_proto_L1",
                f"{prefix}_diff_proto_L5_L1",
                topm_col,
                ridge_col,
                f"{prefix}_logreg_worth",
            ]
            for col in wanted:
                if col not in name_to_idx:
                    raise KeyError(f"Expected Block B dual-view column '{col}' not found.")
                sel_cols.append(col)
                sel_idx.append(name_to_idx[col])
    return np.asarray(sel_idx, dtype=np.int64), sel_cols


def _compute_one_fold_block_b(
    fold_k: int,
    tr_idx_full: np.ndarray,
    va_idx_full: np.ndarray,
    tr_w_full: np.ndarray,
    layer: str,
    inner_groups: np.ndarray,
    inner_strata: np.ndarray,
    seed: int,
    dv_ctx: dict[str, Any],
    encoders: Sequence[str],
    views: Sequence[str],
    ridge_alphas: Sequence[float],
) -> dict[str, Any]:
    """Compute strictly leak-free nested OOF Block B features for outer fold k."""
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=int(seed) + 1000 + int(fold_k))
    n_tr = len(tr_idx_full)
    b_idx: np.ndarray | None = None
    b_cols: list[str] = []
    x_tr_b: np.ndarray | None = None

    for in_tr_pos, in_va_pos in sgkf.split(tr_idx_full, inner_strata[tr_idx_full], inner_groups[tr_idx_full]):
        in_tr_idx = tr_idx_full[in_tr_pos]
        in_tr_w = tr_w_full[in_tr_pos]
        in_va_idx = tr_idx_full[in_va_pos]

        batches_out, dv_cols = compute_dual_view_oof_block(
            fit_idx=in_tr_idx,
            fit_weights=in_tr_w,
            eval_idx_batches=[in_va_idx],
            is_test_batch=[False],
            ctx=dv_ctx,
        )
        if b_idx is None:
            b_idx, b_cols = _select_block_b_col_indices(dv_cols, encoders, views, ridge_alphas)
            x_tr_b = np.zeros((n_tr, len(b_idx)), dtype=np.float32)
        assert x_tr_b is not None
        x_tr_b[in_va_pos] = batches_out[0][:, b_idx]

    assert x_tr_b is not None and b_idx is not None
    outer_batches, outer_cols = compute_dual_view_oof_block(
        fit_idx=tr_idx_full,
        fit_weights=tr_w_full,
        eval_idx_batches=[va_idx_full, np.arange(int(dv_ctx["n_test"]), dtype=np.int64)],
        is_test_batch=[False, True],
        ctx=dv_ctx,
    )
    outer_b_idx, outer_b_cols = _select_block_b_col_indices(outer_cols, encoders, views, ridge_alphas)
    assert outer_b_cols == b_cols

    return {
        "fold_k": int(fold_k),
        "b_cols": b_cols,
        "X_tr_b_full": x_tr_b,
        "X_va_b": outer_batches[0][:, outer_b_idx],
        "X_te_b": outer_batches[1][:, outer_b_idx],
    }


def _select_block_c_cols(
    available_cols: Sequence[str],
    within_vy_cols: Sequence[str],
    car_cols: Sequence[str],
    max_block_c_cols: int,
) -> tuple[list[str], list[str], list[str]]:
    """Assemble deterministic Block C column list split into (all_c_cols, s3_c_cols, wv_c_cols)."""
    avail_set = set(str(c) for c in available_cols)
    wv_set = set(str(c) for c in within_vy_cols)
    ordered = (
        list(_BLOCK_C_CITATION_COLS)
        + list(_BLOCK_C_GRAPH_AUTHOR_COLS)
        + list(_BLOCK_C_TEMPORAL_BLOCK_COLS)
        + list(_BLOCK_C_DOI_COLS)
        + list(_BLOCK_C_TEXT_ABS_COLS)
        + [str(c) for c in car_cols]
    )
    selected: list[str] = []
    s3_cols: list[str] = []
    wv_cols: list[str] = []
    seen: set[str] = set()
    for col in ordered:
        if col in seen:
            continue
        if col in avail_set:
            s3_cols.append(col)
        elif col in wv_set:
            wv_cols.append(col)
        else:
            raise KeyError(f"Curated Block C column '{col}' missing from Session 3 cache and within-vy.")
        seen.add(col)
        selected.append(col)

    if len(selected) > int(max_block_c_cols):
        raise ValueError(
            f"Curated Block C has {len(selected)} cols, exceeding limit {max_block_c_cols}."
        )
    return selected, s3_cols, wv_cols


def assemble_stage2_fold_from_components(
    *,
    fold_k: int,
    tr_idx_full: np.ndarray,
    va_idx_full: np.ndarray,
    tr_w_full: np.ndarray,
    ids_all: np.ndarray,
    id_threshold: int,
    global_to_ge: np.ndarray,
    block_a_oof: np.ndarray,
    block_a_test: np.ndarray,
    block_a_cols: list[str],
    base_p_oof: np.ndarray,
    base_mu_oof: np.ndarray,
    base_probs_oof: np.ndarray,
    base_p_test: np.ndarray,
    base_mu_test: np.ndarray,
    base_probs_test: np.ndarray,
    X_tr_b_full: np.ndarray,
    X_va_b: np.ndarray,
    X_te_b: np.ndarray,
    block_b_cols: list[str],
    X_tr_c_full: np.ndarray,
    X_va_c: np.ndarray,
    X_te_c: np.ndarray,
    block_c_cols: list[str],
) -> dict[str, Any]:
    """Align Stage-2 fold rows strictly to id >= id_threshold and combine Blocks A + B + C."""
    tr_idx_f = np.asarray(tr_idx_full, dtype=np.int64)
    va_idx_f = np.asarray(va_idx_full, dtype=np.int64)
    tr_w_f = np.asarray(tr_w_full, dtype=np.float32)

    tr_ge_pos = np.flatnonzero(ids_all[tr_idx_f] >= int(id_threshold)).astype(np.int64)
    tr_idx_s2 = tr_idx_f[tr_ge_pos]
    tr_w_s2 = tr_w_f[tr_ge_pos]

    if not np.all(ids_all[va_idx_f] >= int(id_threshold)):
        raise ValueError(f"Fold {fold_k} val_idx contains rows with id < {id_threshold}.")

    tr_ge_idx = global_to_ge[tr_idx_s2]
    va_ge_idx = global_to_ge[va_idx_f]
    if np.any(tr_ge_idx < 0) or np.any(va_ge_idx < 0):
        raise ValueError(f"Fold {fold_k} contains unmapped ge713 indices.")

    X_tr_a = block_a_oof[tr_ge_idx]
    X_va_a = block_a_oof[va_ge_idx]
    X_te_a = block_a_test

    X_tr_b = X_tr_b_full[tr_ge_pos]
    X_tr_c = X_tr_c_full[tr_ge_pos]

    X_tr = np.nan_to_num(
        np.hstack([X_tr_a, X_tr_b, X_tr_c]), nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float32)
    X_va = np.nan_to_num(
        np.hstack([X_va_a, X_va_b, X_va_c]), nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float32)
    X_te = np.nan_to_num(
        np.hstack([X_te_a, X_te_b, X_te_c]), nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float32)

    feature_names = list(block_a_cols) + list(block_b_cols) + list(block_c_cols)
    assert X_tr.shape[1] == len(feature_names)
    assert X_va.shape[1] == len(feature_names)
    assert X_te.shape[1] == len(feature_names)

    return {
        "fold_k": int(fold_k),
        "train_idx": tr_idx_s2,
        "val_idx": va_idx_f,
        "train_weights": tr_w_s2,
        "X_tr": X_tr,
        "X_va": X_va,
        "X_te": X_te,
        "base_p_tr": base_p_oof[tr_ge_idx].astype(np.float64),
        "base_mu_tr": base_mu_oof[tr_ge_idx].astype(np.float64),
        "base_probs_tr": base_probs_oof[tr_ge_idx].astype(np.float64),
        "base_p_va": base_p_oof[va_ge_idx].astype(np.float64),
        "base_mu_va": base_mu_oof[va_ge_idx].astype(np.float64),
        "base_probs_va": base_probs_oof[va_ge_idx].astype(np.float64),
        "base_p_te": base_p_test.astype(np.float64),
        "base_mu_te": base_mu_test.astype(np.float64),
        "base_probs_te": base_probs_test.astype(np.float64),
    }


def _save_stage2_cache_npz(cache: dict[str, Any], path: Path) -> None:
    """Persist Stage-2 feature cache cleanly to compressed .npz without pickle."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "layer": np.array([cache["layer"]]),
        "n_folds": np.array([cache["n_folds"]], dtype=np.int64),
        "feature_names": np.array(cache["feature_names"], dtype=str),
        "block_a_cols": np.array(cache["block_a_cols"], dtype=str),
        "block_b_cols": np.array(cache["block_b_cols"], dtype=str),
        "block_c_cols": np.array(cache["block_c_cols"], dtype=str),
        "residual_feature_names": np.array(cache["residual_feature_names"], dtype=str),
        "residual_col_indices": np.asarray(cache["residual_col_indices"], dtype=np.int64),
        "base_p_te": np.asarray(cache["top3_base_p_worth_test"], dtype=np.float64),
        "base_mu_te": np.asarray(cache["top3_base_mu_gain_test"], dtype=np.float64),
        "base_probs_te": np.asarray(cache["top3_base_probs_test"], dtype=np.float64),
        "top3_base_p_worth_oof": np.asarray(cache["top3_base_p_worth_oof"], dtype=np.float64),
        "top3_base_mu_gain_oof": np.asarray(cache["top3_base_mu_gain_oof"], dtype=np.float64),
        "top3_base_probs_oof": np.asarray(cache["top3_base_probs_oof"], dtype=np.float64),
    }
    for k, fold in enumerate(cache["folds"]):
        payload[f"train_idx_{k}"] = np.asarray(fold["train_idx"], dtype=np.int64)
        payload[f"val_idx_{k}"] = np.asarray(fold["val_idx"], dtype=np.int64)
        payload[f"train_weights_{k}"] = np.asarray(fold["train_weights"], dtype=np.float32)
        payload[f"X_tr_{k}"] = np.asarray(fold["X_tr"], dtype=np.float32)
        payload[f"X_va_{k}"] = np.asarray(fold["X_va"], dtype=np.float32)
        payload[f"X_te_{k}"] = np.asarray(fold["X_te"], dtype=np.float32)
        payload[f"base_p_tr_{k}"] = np.asarray(fold["base_p_tr"], dtype=np.float64)
        payload[f"base_mu_tr_{k}"] = np.asarray(fold["base_mu_tr"], dtype=np.float64)
        payload[f"base_probs_tr_{k}"] = np.asarray(fold["base_probs_tr"], dtype=np.float64)
        payload[f"base_p_va_{k}"] = np.asarray(fold["base_p_va"], dtype=np.float64)
        payload[f"base_mu_va_{k}"] = np.asarray(fold["base_mu_va"], dtype=np.float64)
        payload[f"base_probs_va_{k}"] = np.asarray(fold["base_probs_va"], dtype=np.float64)
    np.savez_compressed(path, **payload)


def _load_stage2_cache_npz(path: Path) -> dict[str, Any]:
    """Load Stage-2 feature cache from compressed .npz without pickle."""
    with np.load(path, allow_pickle=False) as zf:
        layer = str(zf["layer"][0])
        n_folds = int(zf["n_folds"][0])
        feature_names = [str(c) for c in zf["feature_names"].tolist()]
        block_a_cols = [str(c) for c in zf["block_a_cols"].tolist()]
        block_b_cols = [str(c) for c in zf["block_b_cols"].tolist()]
        block_c_cols = [str(c) for c in zf["block_c_cols"].tolist()]
        residual_feature_names = [str(c) for c in zf["residual_feature_names"].tolist()]
        residual_col_indices = zf["residual_col_indices"].astype(np.int64)
        base_p_te = zf["base_p_te"].astype(np.float64)
        base_mu_te = zf["base_mu_te"].astype(np.float64)
        base_probs_te = zf["base_probs_te"].astype(np.float64)
        top3_base_p_oof = zf["top3_base_p_worth_oof"].astype(np.float64)
        top3_base_mu_oof = zf["top3_base_mu_gain_oof"].astype(np.float64)
        top3_base_probs_oof = zf["top3_base_probs_oof"].astype(np.float64)

        folds: list[dict[str, Any]] = []
        for k in range(n_folds):
            folds.append(
                {
                    "fold_k": k,
                    "train_idx": zf[f"train_idx_{k}"].astype(np.int64),
                    "val_idx": zf[f"val_idx_{k}"].astype(np.int64),
                    "train_weights": zf[f"train_weights_{k}"].astype(np.float32),
                    "X_tr": zf[f"X_tr_{k}"].astype(np.float32),
                    "X_va": zf[f"X_va_{k}"].astype(np.float32),
                    "X_te": zf[f"X_te_{k}"].astype(np.float32),
                    "base_p_tr": zf[f"base_p_tr_{k}"].astype(np.float64),
                    "base_mu_tr": zf[f"base_mu_tr_{k}"].astype(np.float64),
                    "base_probs_tr": zf[f"base_probs_tr_{k}"].astype(np.float64),
                    "base_p_va": zf[f"base_p_va_{k}"].astype(np.float64),
                    "base_mu_va": zf[f"base_mu_va_{k}"].astype(np.float64),
                    "base_probs_va": zf[f"base_probs_va_{k}"].astype(np.float64),
                    "base_p_te": base_p_te,
                    "base_mu_te": base_mu_te,
                    "base_probs_te": base_probs_te,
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
        "residual_feature_names": residual_feature_names,
        "residual_col_indices": residual_col_indices,
        "top3_base_p_worth_oof": top3_base_p_oof,
        "top3_base_mu_gain_oof": top3_base_mu_oof,
        "top3_base_probs_oof": top3_base_probs_oof,
        "top3_base_p_worth_test": base_p_te,
        "top3_base_mu_gain_test": base_mu_te,
        "top3_base_probs_test": base_probs_te,
        "folds": folds,
    }


def get_stage2_fold_views(
    cache: dict[str, Any],
    fold_k: int,
    view: str = "full",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Return `(X_tr, X_va, X_te, col_names)` for `'full'` (View S2-Full) or `'residual'` (View S2-Residual)."""
    fold = cache["folds"][int(fold_k)]
    if view == "full":
        return (
            fold["X_tr"],
            fold["X_va"],
            fold["X_te"],
            list(cache["feature_names"]),
        )
    if view == "residual":
        idx = cache["residual_col_indices"]
        return (
            fold["X_tr"][:, idx],
            fold["X_va"][:, idx],
            fold["X_te"][:, idx],
            list(cache["residual_feature_names"]),
        )
    raise ValueError(f"Unsupported Stage-2 view '{view}'; expected 'full' or 'residual'.")


def build_or_load_stage2_cache(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    layer: str = "layer1",
    config_path: str | Path = "configs/session6.yaml",
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Build or load the zero-leakage Stage-2 feature bridge (`<= 220` cols) for layer1 or layer2."""
    if layer not in {"layer1", "layer2"}:
        raise ValueError(f"Unsupported layer '{layer}'; expected 'layer1' or 'layer2'.")

    active_cfg = cfg if cfg is not None else load_config(config_path)
    active_profile = profile or detect_hardware_profile()
    s6 = load_session6_settings(active_cfg, config_path=config_path)

    suffix = "l1" if layer == "layer1" else "l2"
    cache_path = Path(s6["artifacts_s6_dir"]) / f"stage2_features_{suffix}.npz"
    if cache_path.exists() and not force_rebuild:
        _LOGGER.info("Loading cached Stage-2 features from %s", cache_path)
        return _load_stage2_cache_npz(cache_path)

    s2_cfg = dict(s6["stage2_features"])
    max_total_cols = int(s2_cfg.get("max_total_cols", 220))
    max_block_b_cols = int(s2_cfg.get("max_block_b_cols", 36))
    max_block_c_cols = int(s2_cfg.get("max_block_c_cols", 138))
    stage1_encoders = [str(e) for e in s2_cfg["stage1_encoders"]]
    top3_encoders = [str(e) for e in s2_cfg["top3_consensus_encoders"]]
    top3_weights = [float(w) for w in s2_cfg["top3_consensus_weights"]]
    car_cols = [str(c) for c in s2_cfg["car_cols"]]

    dv_cfg = dict(s6["dual_view_embeddings"])
    dv_encoders = list(dv_cfg.get("encoders", {}).keys())
    dv_views = list(dv_cfg.get("views", ["view_t", "view_f"]))
    dv_ridge_alphas = [float(a) for a in dv_cfg.get("ridge_alphas", [1.5, 5.0])]

    w_lt713 = float(s6["w_lt713"])
    dup_weight = float(s6["dup_weight"])
    id_thresh = int(s6["id_threshold"])
    seed = int(s6["seed"])

    train_raw, test_raw, _ = load_raw_datasets(active_cfg)
    train_df = clean_dataframe(train_raw, is_train=True, id_threshold=id_thresh)
    test_df = clean_dataframe(test_raw, is_train=False, id_threshold=id_thresh)

    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    ge_global_idx = np.flatnonzero(ids_all >= id_thresh).astype(np.int64)
    global_to_ge = np.full(len(train_df), -1, dtype=np.int64)
    global_to_ge[ge_global_idx] = np.arange(len(ge_global_idx), dtype=np.int64)

    # 1. Block A: Stage-1 fine-tuned encoder OOF & test logits/probs/consensus
    block_a_bundle = _build_block_a_arrays(
        stage1_encoders=stage1_encoders,
        top3_encoders=top3_encoders,
        top3_weights=top3_weights,
        models_s5_dir=Path(s6["models_s5_dir"]),
        layer=layer,
    )
    block_a_cols = list(block_a_bundle["block_a_cols"])

    # 2. Load Session 3 nested OOF cache & align exactly to Repeat-0 (L1) or Author-GroupKFold (L2)
    s3_cache = build_or_load_session3_nested_oof_cache(
        active_cfg,
        active_profile,
        w_lt713=w_lt713,
        dup_weight=dup_weight,
        layer=layer,
    )
    if layer == "layer1":
        raw_folds = [f for f in s3_cache["folds"] if int(f["repeat_idx"]) == 0]
    else:
        raw_folds = list(s3_cache["folds"])
    if len(raw_folds) != int(s6["n_splits"]):
        raise ValueError(f"Expected {s6['n_splits']} folds for {layer}, got {len(raw_folds)}.")

    # 3. Block C selection (strictly deterministic, zero label dependence)
    avail_c_budget = min(max_block_c_cols, max_total_cols - len(block_a_cols) - max_block_b_cols)
    block_c_cols, s3_c_cols, wv_c_cols = _select_block_c_cols(
        available_cols=s3_cache["feature_names"],
        within_vy_cols=WITHIN_VENUE_CITATION_COLS,
        car_cols=car_cols,
        max_block_c_cols=avail_c_budget,
    )
    wv_tr_mat: np.ndarray | None = None
    wv_te_mat: np.ndarray | None = None
    if wv_c_cols:
        enr_df = pd.read_parquet(Path(s6["external_enrichment_path"]))
        from src.features.citation_graph import _resolve_enrichment_splits

        enr_tr, enr_te = _resolve_enrichment_splits(train_df, test_df, enr_df, active_cfg)
        wv_tr_df, wv_te_df = compute_within_venue_citation_features(
            train_df, test_df, enr_tr, enr_te, cfg=active_cfg
        )
        wv_tr_mat = wv_tr_df[wv_c_cols].to_numpy(dtype=np.float32)
        wv_te_mat = wv_te_df[wv_c_cols].to_numpy(dtype=np.float32)

    # 4. Block B: Fold-local Dual-View embedding OOF context & parallel fold build
    dv_ctx = prepare_dual_view_embeddings_context(
        train_df=train_df,
        test_df=test_df,
        cfg=active_cfg,
        profile=active_profile,
        config_path=s6["yaml_path"],
    )
    inner_groups = (
        _compute_author_component_ids(train_df)
        if layer == "layer2"
        else build_duplicate_group_ids(train_df)
    )
    inner_strata = _build_strata(train_df)

    n_workers = min(int(active_profile.n_jobs), len(raw_folds), 5)
    if n_workers > 1:
        b_results = Parallel(n_jobs=n_workers, prefer="threads")(
            delayed(_compute_one_fold_block_b)(
                fold_k=k,
                tr_idx_full=np.asarray(raw_folds[k]["train_idx"], dtype=np.int64),
                va_idx_full=np.asarray(raw_folds[k]["val_idx"], dtype=np.int64),
                tr_w_full=np.asarray(raw_folds[k]["train_weights"], dtype=np.float32),
                layer=layer,
                inner_groups=inner_groups,
                inner_strata=inner_strata,
                seed=seed,
                dv_ctx=dv_ctx,
                encoders=dv_encoders,
                views=dv_views,
                ridge_alphas=dv_ridge_alphas,
            )
            for k in range(len(raw_folds))
        )
    else:
        b_results = [
            _compute_one_fold_block_b(
                fold_k=k,
                tr_idx_full=np.asarray(raw_folds[k]["train_idx"], dtype=np.int64),
                va_idx_full=np.asarray(raw_folds[k]["val_idx"], dtype=np.int64),
                tr_w_full=np.asarray(raw_folds[k]["train_weights"], dtype=np.float32),
                layer=layer,
                inner_groups=inner_groups,
                inner_strata=inner_strata,
                seed=seed,
                dv_ctx=dv_ctx,
                encoders=dv_encoders,
                views=dv_views,
                ridge_alphas=dv_ridge_alphas,
            )
            for k in range(len(raw_folds))
        ]
    b_results.sort(key=lambda d: int(d["fold_k"]))
    block_b_cols = list(b_results[0]["b_cols"])
    if len(block_b_cols) > max_block_b_cols:
        raise ValueError(f"Block B has {len(block_b_cols)} cols > max {max_block_b_cols}.")

    feature_names = block_a_cols + block_b_cols + block_c_cols
    if len(feature_names) > max_total_cols:
        raise ValueError(f"Stage-2 total cols {len(feature_names)} > max {max_total_cols}.")

    residual_col_indices = np.arange(len(block_a_cols), len(feature_names), dtype=np.int64)
    residual_feature_names = block_b_cols + block_c_cols

    s3_pos_map = {col: idx for idx, col in enumerate(s3_c_cols)}
    wv_pos_map = {col: len(s3_c_cols) + idx for idx, col in enumerate(wv_c_cols)}
    c_reorder = np.array(
        [s3_pos_map[c] if c in s3_pos_map else wv_pos_map[c] for c in block_c_cols],
        dtype=np.int64,
    )

    stage2_folds: list[dict[str, Any]] = []
    for k, raw_fold in enumerate(raw_folds):
        s3_fold_idx = int(raw_fold["fold_k"])
        x_tr_s3, x_va_s3, x_te_s3, c_cols_got = get_fold_dense_matrices(
            s3_cache, s3_fold_idx, feature_mask=s3_c_cols
        )
        assert c_cols_got == s3_c_cols

        if wv_tr_mat is not None and wv_te_mat is not None:
            tr_f_idx = np.asarray(raw_fold["train_idx"], dtype=np.int64)
            va_f_idx = np.asarray(raw_fold["val_idx"], dtype=np.int64)
            x_tr_c = np.hstack([x_tr_s3, wv_tr_mat[tr_f_idx]])[:, c_reorder]
            x_va_c = np.hstack([x_va_s3, wv_tr_mat[va_f_idx]])[:, c_reorder]
            x_te_c = np.hstack([x_te_s3, wv_te_mat])[:, c_reorder]
        else:
            x_tr_c, x_va_c, x_te_c = x_tr_s3, x_va_s3, x_te_s3

        fold_dict = assemble_stage2_fold_from_components(
            fold_k=k,
            tr_idx_full=raw_fold["train_idx"],
            va_idx_full=raw_fold["val_idx"],
            tr_w_full=raw_fold["train_weights"],
            ids_all=ids_all,
            id_threshold=id_thresh,
            global_to_ge=global_to_ge,
            block_a_oof=block_a_bundle["block_a_oof"],
            block_a_test=block_a_bundle["block_a_test"],
            block_a_cols=block_a_cols,
            base_p_oof=block_a_bundle["base_p_oof"],
            base_mu_oof=block_a_bundle["base_mu_oof"],
            base_probs_oof=block_a_bundle["base_probs_oof"],
            base_p_test=block_a_bundle["base_p_test"],
            base_mu_test=block_a_bundle["base_mu_test"],
            base_probs_test=block_a_bundle["base_probs_test"],
            X_tr_b_full=b_results[k]["X_tr_b_full"],
            X_va_b=b_results[k]["X_va_b"],
            X_te_b=b_results[k]["X_te_b"],
            block_b_cols=block_b_cols,
            X_tr_c_full=x_tr_c,
            X_va_c=x_va_c,
            X_te_c=x_te_c,
            block_c_cols=block_c_cols,
        )
        stage2_folds.append(fold_dict)

    cache = {
        "layer": layer,
        "n_folds": len(stage2_folds),
        "cache_path": str(cache_path),
        "feature_names": feature_names,
        "block_a_cols": block_a_cols,
        "block_b_cols": block_b_cols,
        "block_c_cols": block_c_cols,
        "residual_feature_names": residual_feature_names,
        "residual_col_indices": residual_col_indices,
        "top3_base_p_worth_oof": block_a_bundle["base_p_oof"],
        "top3_base_mu_gain_oof": block_a_bundle["base_mu_oof"],
        "top3_base_probs_oof": block_a_bundle["base_probs_oof"],
        "top3_base_p_worth_test": block_a_bundle["base_p_test"],
        "top3_base_mu_gain_test": block_a_bundle["base_mu_test"],
        "top3_base_probs_test": block_a_bundle["base_probs_test"],
        "folds": stage2_folds,
    }
    _save_stage2_cache_npz(cache, cache_path)
    _LOGGER.info(
        "Built Stage-2 cache (%s): %d cols (A=%d, B=%d, C=%d), saved to %s",
        layer,
        len(feature_names),
        len(block_a_cols),
        len(block_b_cols),
        len(block_c_cols),
        cache_path,
    )
    return cache
