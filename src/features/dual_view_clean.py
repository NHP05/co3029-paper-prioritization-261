"""Session 7 Clean Leak-Free Dual-View Probe Engine (24 Curated Columns).

Fixes the Session 5 ``dual_view_oof_block_141cols`` in-sample probe leakage bug
(``logloss_raw = 2.5699, T = 4.0``) by:
1. Using inner ``StratifiedGroupKFold`` OOF strictly inside ``fit_idx`` whenever an
   evaluation batch overlaps ``fit_idx`` (and fitting on full ``fit_idx`` only for
   disjoint validation/test batches).
2. Folding-weighted mean centering every ``(encoder, view)`` representation strictly
   inside each fit fold via ``fold_weighted_center_embeddings(..., center=True)``.
3. Curating exactly 24 strongly regularized columns (``logreg_C=0.2``, ``ridge_alpha=20.0``,
   contrastive L5-vs-L1 KMeans prototypes, view-contrast, and cross-encoder consensus).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.features.scientific_embeddings import (
    _compute_prototype_similarity_features,
    _fit_class_prototypes,
    _l2_normalize_rows,
    _safe_fit_predict_logreg_dense,
    build_or_load_session5_dual_view_embeddings,
    fold_weighted_center_embeddings,
)
from src.models.base import evaluate_model_predictions, ordinal_gt_to_probs, probs_to_p_worth_and_mu
from src.optimization.cv_splitter import (
    _build_strata,
    build_layer1_splits,
    build_layer2_author_group_splits,
)
from src.utils.config import ProjectConfig, load_config, resolve_project_root
from src.utils.io_cleaner import build_duplicate_group_ids, clean_dataframe, load_raw_datasets

_LOGGER = logging.getLogger(__name__)


def load_session7_dual_view_clean_settings(
    cfg: ProjectConfig | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load Session 7 YAML configuration and ``dual_view_clean`` settings without hardcoding."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    if config_path is None:
        yaml_path = root / "configs" / "session7.yaml"
    else:
        p = Path(config_path)
        yaml_path = p if p.is_absolute() else (root / p)

    if not yaml_path.exists():
        raise FileNotFoundError(f"Session 7 config YAML not found: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in {yaml_path}, got {type(raw)}")

    dv_cfg = dict(raw.get("dual_view_clean", {}) or {})
    if not dv_cfg:
        raise KeyError(f"Missing 'dual_view_clean' section in {yaml_path}")

    paths_cfg = dict(raw.get("paths", {}) or {})
    cv_cfg = dict(raw.get("cv", {}) or {})

    def _res(key: str, default: str) -> Path:
        val = raw.get(key, paths_cfg.get(key, default))
        p = Path(str(val))
        return p if p.is_absolute() else (root / p)

    encoders = [str(e) for e in dv_cfg["encoders"]]
    views = [str(v) for v in dv_cfg["views"]]
    if len(views) < 2:
        raise ValueError(f"dual_view_clean.views must contain at least 2 views, got {views}")

    return {
        "raw": raw,
        "yaml_path": yaml_path,
        "project_root": root,
        "artifacts_dir": _res("artifacts_dir", "artifacts/session1"),
        "artifacts_s7_dir": _res("artifacts_s7_dir", "artifacts/session7"),
        "embeddings_s5_dir": _res("embeddings_s5_dir", "artifacts/session5/embeddings"),
        "seed": int(raw.get("seed", 42)),
        "id_threshold": int(raw.get("id_threshold", 713)),
        "n_splits": int(cv_cfg.get("n_splits", 5)),
        "w_lt713": float(raw.get("w_lt713", cv_cfg.get("w_lt713", 0.75))),
        "dup_weight": float(raw.get("dup_weight", cv_cfg.get("dup_weight", 0.5))),
        "n_sim_trials": int(cv_cfg.get("n_sim_trials", 1000)),
        "target_eval_n": int(cv_cfg.get("target_eval_n", 298)),
        "max_cols": int(dv_cfg["max_cols"]),
        "logreg_C": float(dv_cfg["logreg_C"]),
        "ridge_alpha": float(dv_cfg["ridge_alpha"]),
        "inner_cv_folds": int(dv_cfg["inner_cv_folds"]),
        "prototype_k_l5": int(dv_cfg["prototype_k_l5"]),
        "prototype_k_l1": int(dv_cfg["prototype_k_l1"]),
        "top_m_proto": int(dv_cfg["top_m_proto"]),
        "max_cal_logloss": float(dv_cfg["max_cal_logloss"]),
        "temp_min": float(dv_cfg["temp_min"]),
        "temp_max": float(dv_cfg["temp_max"]),
        "encoders": encoders,
        "views": views,
    }


def _load_cached_s5_embedding_npz(
    npz_path: Path,
    expected_train_ids: np.ndarray,
    expected_test_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    with np.load(npz_path, allow_pickle=False) as zf:
        x_tr = zf["X_train"].astype(np.float32)
        x_te = zf["X_test"].astype(np.float32)
        tr_ids = zf["train_ids"].astype(np.int64)
        te_ids = zf["test_ids"].astype(np.int64)

    if len(tr_ids) != len(expected_train_ids) or not np.array_equal(tr_ids, expected_train_ids):
        tr_map = {int(pid): i for i, pid in enumerate(tr_ids.tolist())}
        x_tr = np.vstack([x_tr[tr_map[int(pid)]] for pid in expected_train_ids.tolist()]).astype(np.float32)
    if len(te_ids) != len(expected_test_ids) or not np.array_equal(te_ids, expected_test_ids):
        te_map = {int(pid): i for i, pid in enumerate(te_ids.tolist())}
        x_te = np.vstack([x_te[te_map[int(pid)]] for pid in expected_test_ids.tolist()]).astype(np.float32)
    return _l2_normalize_rows(x_tr), _l2_normalize_rows(x_te)


def get_clean_dual_view_feature_names(encoders: list[str] | tuple[str, ...]) -> list[str]:
    """Return the exact 24 curated column names in deterministic order."""
    cols: list[str] = []
    for enc in encoders:
        cols.extend(
            [
                f"dv_{enc}_ord_mu_c02",
                f"dv_{enc}_worth_c02",
                f"dv_{enc}_ridge_a20",
                f"dv_{enc}_proto_diff_l5_l1",
                f"dv_{enc}_vt_minus_vf_proto_diff",
            ]
        )
    for enc in encoders:
        cols.append(f"dv_{enc}_vt_ridge_a20")
    cols.extend(
        [
            "dv_cons_ord_mu_mean",
            "dv_cons_ord_mu_std",
            "dv_cons_worth_mean",
            "dv_cons_ridge_mean",
            "dv_cons_proto_diff_mean",
            "dv_cons_proto_diff_std",
        ]
    )
    return cols


def prepare_clean_dual_view_context(
    cfg: ProjectConfig | None = None,
    config_path: str | Path | None = None,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Load cleaned train/test frames and cached Session 5 dual-view embeddings."""
    if cfg is None:
        cfg = load_config(config_path or "configs/session7.yaml")
    s7 = load_session7_dual_view_clean_settings(cfg, config_path=config_path)
    s1_dir: Path = s7["artifacts_dir"]
    id_thresh = int(s7["id_threshold"])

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

    train_ids = train_df["id"].to_numpy(dtype=np.int64)
    test_ids = test_df["id"].to_numpy(dtype=np.int64)
    emb_dir: Path = s7["embeddings_s5_dir"]

    embeddings: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    missing_cache = False
    for enc in s7["encoders"]:
        embeddings[enc] = {}
        for view in s7["views"]:
            npz_path = emb_dir / f"{enc}__{view}.npz"
            if npz_path.exists():
                x_tr, x_te = _load_cached_s5_embedding_npz(npz_path, train_ids, test_ids)
                embeddings[enc][view] = {"tr": x_tr, "te": x_te}
            else:
                missing_cache = True
                break
        if missing_cache:
            break

    if missing_cache:
        s5_embs, _ = build_or_load_session5_dual_view_embeddings(
            cfg=cfg,
            train_df=train_df,
            test_df=test_df,
            force_rebuild=False,
        )
        embeddings = {
            enc: {view: s5_embs[enc][view] for view in s7["views"]}
            for enc in s7["encoders"]
        }

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    g_train_all = (y_all.astype(np.float64) - 1.0) / 4.0
    dup_groups = build_duplicate_group_ids(train_df)
    strata_all = _build_strata(train_df)

    return {
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "seed": int(s7["seed"]),
        "train_df": train_df,
        "test_df": test_df,
        "embeddings": embeddings,
        "encoders": list(s7["encoders"]),
        "views": list(s7["views"]),
        "y_all": y_all,
        "g_train_all": g_train_all,
        "dup_groups": dup_groups,
        "strata_all": strata_all,
        "dual_view_clean_cfg": {
            "max_cols": int(s7["max_cols"]),
            "logreg_C": float(s7["logreg_C"]),
            "ridge_alpha": float(s7["ridge_alpha"]),
            "inner_cv_folds": int(s7["inner_cv_folds"]),
            "prototype_k_l5": int(s7["prototype_k_l5"]),
            "prototype_k_l1": int(s7["prototype_k_l1"]),
            "top_m_proto": int(s7["top_m_proto"]),
        },
        "settings": s7,
    }


def _safe_fit_predict_ridge(
    x_fit: np.ndarray,
    g_fit: np.ndarray,
    w_fit: np.ndarray,
    x_eval_list: list[np.ndarray],
    alpha: float,
    seed: int,
) -> list[np.ndarray]:
    if x_fit.shape[0] == 0:
        return [np.zeros(x.shape[0], dtype=np.float32) for x in x_eval_list]
    reg = Ridge(alpha=float(alpha), random_state=int(seed))
    reg.fit(x_fit, g_fit, sample_weight=w_fit)
    return [
        reg.predict(x_ev).astype(np.float32) if x_ev.shape[0] > 0 else np.empty(0, dtype=np.float32)
        for x_ev in x_eval_list
    ]


def _fit_and_predict_clean_features_disjoint(
    fit_idx_arr: np.ndarray,
    w_fit: np.ndarray,
    y_fit: np.ndarray,
    g_fit: np.ndarray,
    eval_batches_raw: list[tuple[np.ndarray, bool]],
    ctx: dict[str, Any],
    dv_cfg: dict[str, Any],
) -> list[np.ndarray]:
    """Fit centering, prototypes, Ridge, and ordinal LogReg on fit_idx_arr ONLY and predict eval batches."""
    encoders: list[str] = list(ctx["encoders"])
    views: list[str] = list(ctx["views"])
    view_t_name, view_f_name = views[0], views[1]
    emb_store = ctx["embeddings"]

    logreg_c = float(dv_cfg["logreg_C"])
    ridge_alpha = float(dv_cfg["ridge_alpha"])
    proto_k_l5 = int(dv_cfg["prototype_k_l5"])
    proto_k_l1 = int(dv_cfg["prototype_k_l1"])
    top_m_proto = int(dv_cfg["top_m_proto"])
    seed = int(ctx.get("seed", 42))

    n_batches = len(eval_batches_raw)
    if n_batches == 0:
        return []

    mask_l5 = y_fit == 5
    mask_l1 = y_fit == 1

    per_enc_5cols: dict[str, list[np.ndarray]] = {enc: [] for enc in encoders}
    per_enc_vt_ridge: dict[str, list[np.ndarray]] = {enc: [] for enc in encoders}

    for enc in encoders:
        x_tr_vt = emb_store[enc][view_t_name]["tr"]
        x_te_vt = emb_store[enc][view_t_name]["te"]
        x_tr_vf = emb_store[enc][view_f_name]["tr"]
        x_te_vf = emb_store[enc][view_f_name]["te"]

        raw_ev_vt = [
            (x_te_vt[ev_idx] if is_te else x_tr_vt[ev_idx])
            for ev_idx, is_te in eval_batches_raw
        ]
        raw_ev_vf = [
            (x_te_vf[ev_idx] if is_te else x_tr_vf[ev_idx])
            for ev_idx, is_te in eval_batches_raw
        ]

        x_fit_vt_c, ev_vt_c, _ = fold_weighted_center_embeddings(
            x_fit=x_tr_vt[fit_idx_arr],
            fit_weights=w_fit,
            eval_arrays=raw_ev_vt,
            center=True,
        )
        x_fit_vf_c, ev_vf_c, _ = fold_weighted_center_embeddings(
            x_fit=x_tr_vf[fit_idx_arr],
            fit_weights=w_fit,
            eval_arrays=raw_ev_vf,
            center=True,
        )

        x_fit_dv = _l2_normalize_rows(np.hstack([x_fit_vt_c, x_fit_vf_c]))
        ev_dv = [
            _l2_normalize_rows(np.hstack([vt, vf]))
            if vt.shape[0] > 0
            else np.empty((0, x_fit_dv.shape[1]), dtype=np.float32)
            for vt, vf in zip(ev_vt_c, ev_vf_c)
        ]

        # 1-2. Ordinal LogReg(C=logreg_C) on centered dual_view -> ord_mu_c02 & worth_c02
        non_empty_dv = [x for x in ev_dv if x.shape[0] > 0]
        ord_preds: list[list[np.ndarray]] = []
        for k_thresh in (1, 2, 3, 4):
            y_ord = (y_fit > k_thresh).astype(np.int32)
            if non_empty_dv:
                preds_ne = _safe_fit_predict_logreg_dense(
                    x_fit_dv, y_ord, w_fit, non_empty_dv, c_val=logreg_c, seed=seed
                )
            else:
                preds_ne = []
            it = iter(preds_ne)
            ord_preds.append(
                [next(it) if x.shape[0] > 0 else np.empty(0, dtype=np.float32) for x in ev_dv]
            )

        # 3. Ridge(alpha=ridge_alpha) on centered dual_view
        dv_ridge_preds = _safe_fit_predict_ridge(
            x_fit_dv, g_fit, w_fit, ev_dv, alpha=ridge_alpha, seed=seed
        )

        # 4. Contrastive KMeans prototypes on centered dual_view
        pl5_dv = _fit_class_prototypes(x_fit_dv[mask_l5], w_fit[mask_l5], proto_k_l5, seed=seed)
        pl1_dv = _fit_class_prototypes(x_fit_dv[mask_l1], w_fit[mask_l1], proto_k_l1, seed=seed)

        # 5. View-contrast prototypes: proto_diff(view_t) - proto_diff(view_f)
        pl5_vt = _fit_class_prototypes(x_fit_vt_c[mask_l5], w_fit[mask_l5], proto_k_l5, seed=seed)
        pl1_vt = _fit_class_prototypes(x_fit_vt_c[mask_l1], w_fit[mask_l1], proto_k_l1, seed=seed)
        pl5_vf = _fit_class_prototypes(x_fit_vf_c[mask_l5], w_fit[mask_l5], proto_k_l5, seed=seed)
        pl1_vf = _fit_class_prototypes(x_fit_vf_c[mask_l1], w_fit[mask_l1], proto_k_l1, seed=seed)

        # 6. Standalone view_t Ridge(alpha=ridge_alpha)
        vt_ridge_preds = _safe_fit_predict_ridge(
            x_fit_vt_c, g_fit, w_fit, ev_vt_c, alpha=ridge_alpha, seed=seed
        )

        for b_idx in range(n_batches):
            n_ev = ev_dv[b_idx].shape[0]
            if n_ev == 0:
                per_enc_5cols[enc].append(np.empty((0, 5), dtype=np.float32))
                per_enc_vt_ridge[enc].append(np.empty((0, 1), dtype=np.float32))
                continue

            p_gt = np.column_stack([ord_preds[t][b_idx] for t in range(4)]).astype(np.float32)
            p_gt = np.minimum.accumulate(p_gt, axis=1)
            ord_mu = (0.25 * p_gt.sum(axis=1)).astype(np.float32)
            worth = p_gt[:, 0].astype(np.float32)
            ridge_dv = dv_ridge_preds[b_idx].astype(np.float32)

            proto_dv = _compute_prototype_similarity_features(
                ev_dv[b_idx], pl5_dv, pl1_dv, top_m=top_m_proto
            )[2]
            proto_vt = _compute_prototype_similarity_features(
                ev_vt_c[b_idx], pl5_vt, pl1_vt, top_m=top_m_proto
            )[2]
            proto_vf = _compute_prototype_similarity_features(
                ev_vf_c[b_idx], pl5_vf, pl1_vf, top_m=top_m_proto
            )[2]
            vt_minus_vf = (proto_vt - proto_vf).astype(np.float32)

            mat_5 = np.column_stack([ord_mu, worth, ridge_dv, proto_dv, vt_minus_vf]).astype(np.float32)
            per_enc_5cols[enc].append(mat_5)
            per_enc_vt_ridge[enc].append(vt_ridge_preds[b_idx][:, None].astype(np.float32))

    outputs: list[np.ndarray] = []
    for b_idx in range(n_batches):
        n_ev = eval_batches_raw[b_idx][0].shape[0]
        if n_ev == 0:
            n_cols = len(encoders) * 6 + 6
            outputs.append(np.empty((0, n_cols), dtype=np.float32))
            continue

        enc_mats = [per_enc_5cols[enc][b_idx] for enc in encoders]
        vt_mats = [per_enc_vt_ridge[enc][b_idx] for enc in encoders]

        ord_mu_stack = np.column_stack([m[:, 0] for m in enc_mats]).astype(np.float32)
        worth_stack = np.column_stack([m[:, 1] for m in enc_mats]).astype(np.float32)
        ridge_stack = np.column_stack([m[:, 2] for m in enc_mats]).astype(np.float32)
        proto_stack = np.column_stack([m[:, 3] for m in enc_mats]).astype(np.float32)

        cons_mat = np.column_stack(
            [
                np.mean(ord_mu_stack, axis=1),
                np.std(ord_mu_stack, axis=1),
                np.mean(worth_stack, axis=1),
                np.mean(ridge_stack, axis=1),
                np.mean(proto_stack, axis=1),
                np.std(proto_stack, axis=1),
            ]
        ).astype(np.float32)

        mat = np.hstack(enc_mats + vt_mats + [cons_mat]).astype(np.float32)
        mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        outputs.append(mat)

    return outputs


def _build_inner_cv_splits(
    fit_idx_arr: np.ndarray,
    y_fit: np.ndarray,
    ctx: dict[str, Any],
    n_inner_folds: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build StratifiedGroupKFold splits strictly inside fit_idx_arr."""
    n_fit = len(fit_idx_arr)
    groups_all = ctx.get("groups_all", ctx.get("dup_groups"))
    groups_fit = (
        np.asarray(groups_all, dtype=np.int64)[fit_idx_arr]
        if groups_all is not None
        else np.arange(n_fit, dtype=np.int64)
    )
    strata_all = ctx.get("strata_all")
    strata_fit = (
        np.asarray(strata_all)[fit_idx_arr]
        if strata_all is not None
        else y_fit.astype(str)
    )

    n_unique_groups = int(np.unique(groups_fit).shape[0])
    k_eff = min(int(n_inner_folds), n_unique_groups, n_fit)
    if k_eff < 2:
        raise ValueError(f"Need at least 2 inner folds/groups for clean dual-view OOF, got {k_eff}.")

    # Prefer StratifiedGroupKFold on venue+Label; fallback to Label-only if small strata prevent k_eff splits
    for cand_strata in (strata_fit, y_fit.astype(np.int64)):
        try:
            sgkf = StratifiedGroupKFold(n_splits=k_eff, shuffle=True, random_state=int(seed) + 17)
            splits = [(np.asarray(tr, dtype=np.int64), np.asarray(va, dtype=np.int64)) for tr, va in sgkf.split(fit_idx_arr, cand_strata, groups_fit)]
            if all(len(tr) > 0 and len(va) > 0 for tr, va in splits):
                return splits
        except Exception:
            continue

    skf = StratifiedKFold(n_splits=k_eff, shuffle=True, random_state=int(seed) + 17)
    return [
        (np.asarray(tr, dtype=np.int64), np.asarray(va, dtype=np.int64))
        for tr, va in skf.split(fit_idx_arr, y_fit)
    ]


def compute_clean_dual_view_block(
    fit_idx: np.ndarray,
    fit_weights: np.ndarray,
    eval_idx_batches: list[np.ndarray],
    is_test_batch: list[bool],
    ctx: dict[str, Any],
) -> tuple[list[np.ndarray], list[str]]:
    """Compute strictly leak-free 24-column Session 7 clean dual-view features.

    For any evaluation rows overlapping ``fit_idx``, features are generated strictly via
    inner ``StratifiedGroupKFold`` OOF inside ``fit_idx`` so no sample's probe feature
    is ever predicted by a model trained on itself. For disjoint validation or test
    batches, probes and prototypes are fitted on full ``fit_idx``.
    """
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

    dv_cfg = ctx.get("dual_view_clean_cfg")
    if dv_cfg is None:
        s7_defaults = load_session7_dual_view_clean_settings()
        dv_cfg = {
            "max_cols": s7_defaults["max_cols"],
            "logreg_C": s7_defaults["logreg_C"],
            "ridge_alpha": s7_defaults["ridge_alpha"],
            "inner_cv_folds": s7_defaults["inner_cv_folds"],
            "prototype_k_l5": s7_defaults["prototype_k_l5"],
            "prototype_k_l1": s7_defaults["prototype_k_l1"],
            "top_m_proto": s7_defaults["top_m_proto"],
        }
        encoders = list(ctx.get("encoders", s7_defaults["encoders"]))
    else:
        encoders = list(ctx.get("encoders", ["specter2", "bge_large", "e5_large_v2"]))

    col_names = get_clean_dual_view_feature_names(encoders)
    max_cols = int(dv_cfg["max_cols"])
    if len(col_names) > max_cols:
        raise ValueError(f"Generated {len(col_names)} columns exceeding max_cols={max_cols}")

    n_cols = len(col_names)
    fit_pos_map = {int(r): pos for pos, r in enumerate(fit_idx_arr.tolist())}

    need_inner_oof = False
    disjoint_batches: list[tuple[int, np.ndarray, np.ndarray, bool]] = []
    batch_in_fit_masks: list[np.ndarray] = []

    for b_idx, (ev_raw, is_te) in enumerate(zip(eval_idx_batches, is_test_batch)):
        ev_arr = np.asarray(ev_raw, dtype=np.int64)
        if is_te or len(ev_arr) == 0:
            in_mask = np.zeros(len(ev_arr), dtype=bool)
            batch_in_fit_masks.append(in_mask)
            if len(ev_arr) > 0:
                disjoint_batches.append((b_idx, np.arange(len(ev_arr), dtype=np.int64), ev_arr, bool(is_te)))
        else:
            in_mask = np.array([int(r) in fit_pos_map for r in ev_arr.tolist()], dtype=bool)
            batch_in_fit_masks.append(in_mask)
            if bool(np.any(in_mask)):
                need_inner_oof = True
            out_pos = np.flatnonzero(~in_mask).astype(np.int64)
            if len(out_pos) > 0:
                disjoint_batches.append((b_idx, out_pos, ev_arr[out_pos], False))

    # 1. Inner StratifiedGroupKFold OOF for any rows inside fit_idx
    inner_oof_mat: np.ndarray | None = None
    if need_inner_oof:
        inner_splits = _build_inner_cv_splits(
            fit_idx_arr=fit_idx_arr,
            y_fit=y_fit,
            ctx=ctx,
            n_inner_folds=int(dv_cfg["inner_cv_folds"]),
            seed=seed,
        )
        inner_sum = np.zeros((len(fit_idx_arr), n_cols), dtype=np.float64)
        inner_cnt = np.zeros(len(fit_idx_arr), dtype=np.float64)

        for in_tr_pos, in_va_pos in inner_splits:
            in_tr_idx = fit_idx_arr[in_tr_pos]
            in_va_idx = fit_idx_arr[in_va_pos]
            [va_mat] = _fit_and_predict_clean_features_disjoint(
                fit_idx_arr=in_tr_idx,
                w_fit=w_fit[in_tr_pos],
                y_fit=y_fit[in_tr_pos],
                g_fit=g_fit[in_tr_pos],
                eval_batches_raw=[(in_va_idx, False)],
                ctx=ctx,
                dv_cfg=dv_cfg,
            )
            inner_sum[in_va_pos] += va_mat.astype(np.float64)
            inner_cnt[in_va_pos] += 1.0

        if not np.all(inner_cnt > 0):
            raise RuntimeError("Some fit_idx rows did not receive inner OOF predictions.")
        inner_oof_mat = (inner_sum / inner_cnt[:, None]).astype(np.float32)

    # 2. Full-fit predictions for strictly disjoint val / test rows
    disjoint_preds_map: dict[tuple[int, int], np.ndarray] = {}
    if disjoint_batches:
        raw_req = [(ev_sub_idx, is_te) for _, _, ev_sub_idx, is_te in disjoint_batches]
        disjoint_mats = _fit_and_predict_clean_features_disjoint(
            fit_idx_arr=fit_idx_arr,
            w_fit=w_fit,
            y_fit=y_fit,
            g_fit=g_fit,
            eval_batches_raw=raw_req,
            ctx=ctx,
            dv_cfg=dv_cfg,
        )
        for (b_idx, out_pos, _, _), mat in zip(disjoint_batches, disjoint_mats):
            disjoint_preds_map[(b_idx, len(out_pos))] = mat

    # 3. Assemble final per-batch output matrices in original row order
    outputs: list[np.ndarray] = []
    for b_idx, (ev_raw, is_te) in enumerate(zip(eval_idx_batches, is_test_batch)):
        ev_arr = np.asarray(ev_raw, dtype=np.int64)
        n_ev = len(ev_arr)
        if n_ev == 0:
            outputs.append(np.empty((0, n_cols), dtype=np.float32))
            continue

        in_mask = batch_in_fit_masks[b_idx]
        if is_te or not bool(np.any(in_mask)):
            mat = disjoint_preds_map[(b_idx, n_ev)]
            outputs.append(mat.astype(np.float32))
            continue

        if bool(np.all(in_mask)):
            assert inner_oof_mat is not None
            pos_list = [fit_pos_map[int(r)] for r in ev_arr.tolist()]
            outputs.append(inner_oof_mat[pos_list].astype(np.float32))
            continue

        assert inner_oof_mat is not None
        out_mat = np.empty((n_ev, n_cols), dtype=np.float32)
        in_pos = np.flatnonzero(in_mask).astype(np.int64)
        out_pos = np.flatnonzero(~in_mask).astype(np.int64)
        fit_positions = [fit_pos_map[int(r)] for r in ev_arr[in_pos].tolist()]
        out_mat[in_pos] = inner_oof_mat[fit_positions]
        out_mat[out_pos] = disjoint_preds_map[(b_idx, len(out_pos))]
        outputs.append(out_mat)

    return outputs, col_names


def _build_fold_weights(
    splits: list[Any],
    dup_groups: np.ndarray,
    dup_weight: float,
) -> list[np.ndarray]:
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


def _build_all2494_weights(
    train_df: pd.DataFrame,
    dup_groups: np.ndarray,
    w_lt713: float,
    dup_weight: float,
    id_threshold: int,
) -> np.ndarray:
    ids = train_df["id"].to_numpy(dtype=np.int64)
    w = np.where(ids < int(id_threshold), float(w_lt713), 1.0).astype(np.float64)
    if dup_weight < 1.0:
        counts: dict[int, int] = {}
        for pos in range(len(train_df)):
            gid = int(dup_groups[pos])
            seen_c = counts.get(gid, 0)
            if seen_c > 0:
                w[pos] *= dup_weight
            counts[gid] = seen_c + 1
    return w


def run_dual_view_clean_ablation(
    cfg: ProjectConfig | None = None,
    config_path: str | Path | None = None,
    output_path: str | Path | None = None,
    n_trials: int | None = None,
) -> dict[str, Any]:
    """Evaluate clean 24-col dual-view block on Layer 1 & Layer 2 CV and save Stage-2 NPZs."""
    if cfg is None:
        cfg = load_config(config_path or "configs/session7.yaml")
    s7 = load_session7_dual_view_clean_settings(cfg, config_path=config_path)
    ctx = prepare_clean_dual_view_context(cfg=cfg, config_path=config_path)

    train_df: pd.DataFrame = ctx["train_df"]
    test_df: pd.DataFrame = ctx["test_df"]
    id_thresh = int(s7["id_threshold"])
    seed = int(s7["seed"])
    n_splits = int(s7["n_splits"])
    w_lt713 = float(s7["w_lt713"])
    dup_weight = float(s7["dup_weight"])
    logreg_c = float(s7["logreg_C"])
    eval_trials = int(n_trials if n_trials is not None else s7["n_sim_trials"])
    target_eval_n = int(s7["target_eval_n"])

    splits_l1 = build_layer1_splits(
        train_df=train_df,
        n_splits=n_splits,
        n_repeats=1,
        seed=seed,
        w_lt713=w_lt713,
        id_threshold=id_thresh,
    )
    splits_l2 = build_layer2_author_group_splits(
        train_df=train_df,
        n_splits=n_splits,
        seed=seed,
        w_lt713=w_lt713,
        id_threshold=id_thresh,
    )

    dup_groups = ctx["dup_groups"]
    y_all = ctx["y_all"]
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    ge_mask = ids_all >= id_thresh
    ge_idx = np.flatnonzero(ge_mask).astype(np.int64)
    ids_ge = ids_all[ge_mask]
    y_ge = y_all[ge_mask]
    fzm_ge = train_df["is_non_paper_header"].to_numpy(dtype=int)[ge_mask] == 1
    test_idx = np.arange(len(test_df), dtype=np.int64)
    all_2494_idx = np.arange(len(train_df), dtype=np.int64)
    all_2494_weights = _build_all2494_weights(train_df, dup_groups, w_lt713, dup_weight, id_thresh)

    out_dir: Path = s7["artifacts_s7_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    # Full-2494 inner-OOF X_tr (2494, 24) and full-2494-fit X_te (596, 24) for Stage-2 Session 8
    [x_tr_2494, x_te_full], feat_names = compute_clean_dual_view_block(
        fit_idx=all_2494_idx,
        fit_weights=all_2494_weights,
        eval_idx_batches=[all_2494_idx, test_idx],
        is_test_batch=[False, True],
        ctx=ctx,
    )
    n_cols = len(feat_names)
    if n_cols > int(s7["max_cols"]):
        raise AssertionError(f"Expected n_cols <= {s7['max_cols']}, got {n_cols}")

    def _eval_and_save_layer(
        layer_tag: str,
        splits: list[Any],
        npz_path: Path,
    ) -> dict[str, Any]:
        fold_weights = _build_fold_weights(splits, dup_groups, dup_weight)
        oof_probs_sum = np.zeros((len(train_df), 5), dtype=np.float64)
        oof_counts = np.zeros(len(train_df), dtype=np.float64)
        test_probs_folds: list[np.ndarray] = []

        npz_payload: dict[str, Any] = {
            "feature_names": np.asarray(feat_names),
            "X_tr": x_tr_2494.astype(np.float32),
            "X_te": x_te_full.astype(np.float32),
            "n_folds": np.asarray([len(splits)], dtype=np.int64),
        }

        x_tr_layer = x_tr_2494.copy()
        for f_idx, (sp, w_fit) in enumerate(zip(splits, fold_weights)):
            [oof_fit, oof_va, oof_te], _ = compute_clean_dual_view_block(
                fit_idx=sp.train_idx,
                fit_weights=w_fit,
                eval_idx_batches=[sp.train_idx, sp.val_idx, test_idx],
                is_test_batch=[False, False, True],
                ctx=ctx,
            )

            # For L2, update ge713 rows of X_tr with strictly author-group-disjoint val features
            if layer_tag == "layer2_author_group":
                x_tr_layer[sp.val_idx] = oof_va

            scaler = StandardScaler()
            x_fit_scaled = scaler.fit_transform(oof_fit).astype(np.float32)
            x_va_scaled = scaler.transform(oof_va).astype(np.float32)
            x_te_scaled = scaler.transform(oof_te).astype(np.float32)

            y_fit = y_all[sp.train_idx]
            ord_va_cols = []
            ord_te_cols = []
            for k_thresh in (1, 2, 3, 4):
                y_ord = (y_fit > k_thresh).astype(np.int32)
                p_va, p_te = _safe_fit_predict_logreg_dense(
                    x_fit_scaled,
                    y_ord,
                    w_fit,
                    [x_va_scaled, x_te_scaled],
                    c_val=logreg_c,
                    seed=seed,
                )
                ord_va_cols.append(p_va)
                ord_te_cols.append(p_te)

            probs_va = ordinal_gt_to_probs(np.column_stack(ord_va_cols).astype(np.float64))
            probs_te = ordinal_gt_to_probs(np.column_stack(ord_te_cols).astype(np.float64))
            oof_probs_sum[sp.val_idx] += probs_va
            oof_counts[sp.val_idx] += 1.0
            test_probs_folds.append(probs_te)

            npz_payload[f"train_idx_{f_idx}"] = sp.train_idx.astype(np.int64)
            npz_payload[f"val_idx_{f_idx}"] = sp.val_idx.astype(np.int64)
            npz_payload[f"train_weights_{f_idx}"] = w_fit.astype(np.float32)
            npz_payload[f"X_tr_{f_idx}"] = oof_fit.astype(np.float32)
            npz_payload[f"X_va_{f_idx}"] = oof_va.astype(np.float32)
            npz_payload[f"X_te_{f_idx}"] = oof_te.astype(np.float32)

        if layer_tag == "layer2_author_group":
            npz_payload["X_tr"] = x_tr_layer.astype(np.float32)

        safe_counts = np.maximum(oof_counts[:, None], 1.0)
        oof_probs = oof_probs_sum / safe_counts
        probs_ge = oof_probs[ge_idx]
        probs_ge = np.clip(probs_ge, 1e-6, None)
        probs_ge /= np.sum(probs_ge, axis=1, keepdims=True)
        p_worth_ge, mu_gain_ge = probs_to_p_worth_and_mu(probs_ge)

        test_probs = np.mean(np.stack(test_probs_folds, axis=0), axis=0)
        test_probs = np.clip(test_probs, 1e-6, None)
        test_probs /= np.sum(test_probs, axis=1, keepdims=True)
        test_p_worth, test_mu_gain = probs_to_p_worth_and_mu(test_probs)

        npz_payload["oof_probs_ge"] = probs_ge.astype(np.float64)
        npz_payload["oof_p_worth_ge"] = p_worth_ge.astype(np.float64)
        npz_payload["oof_mu_gain_ge"] = mu_gain_ge.astype(np.float64)
        npz_payload["test_probs"] = test_probs.astype(np.float64)
        npz_payload["test_p_worth"] = test_p_worth.astype(np.float64)
        npz_payload["test_mu_gain"] = test_mu_gain.astype(np.float64)
        np.savez_compressed(npz_path, **npz_payload)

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
            target_eval_n=target_eval_n,
        )
        return {
            "layer": layer_tag,
            "representation": "dual_view_clean",
            "n_cols": n_cols,
            "feature_names": feat_names,
            "npz_path": str(npz_path),
            "metrics": metrics,
        }

    l1_npz = out_dir / "dual_view_clean_l1.npz"
    l2_npz = out_dir / "dual_view_clean_l2.npz"
    l1_res = _eval_and_save_layer("layer1_repeat0", splits_l1, l1_npz)
    l2_res = _eval_and_save_layer("layer2_author_group", splits_l2, l2_npz)

    l1_ll_cal = float(l1_res["metrics"]["logloss_cal"])
    l1_temp = float(l1_res["metrics"]["temperature"])
    if not (l1_ll_cal < float(s7["max_cal_logloss"])):
        raise AssertionError(
            f"Clean dual-view L1 logloss_cal={l1_ll_cal:.4f} >= max_cal_logloss={s7['max_cal_logloss']}"
        )
    if not (float(s7["temp_min"]) <= l1_temp <= float(s7["temp_max"])):
        raise AssertionError(
            f"Clean dual-view L1 temperature={l1_temp:.4f} outside [{s7['temp_min']}, {s7['temp_max']}]"
        )

    # Load Session 5 reference for direct before/after comparison if present
    s5_dv_path = cfg.project_root / "artifacts" / "session5" / "dual_view_ablation.json"
    s5_ref: dict[str, Any] = {}
    if s5_dv_path.exists():
        s5_raw = json.loads(s5_dv_path.read_text(encoding="utf-8"))
        s5_ref = {
            "l1": (s5_raw.get("layer1_repeat0", {}) or {}).get("dual_view_oof_block_141cols", {}),
            "l2": (s5_raw.get("layer2_author_group", {}) or {}).get("dual_view_oof_block_141cols", {}),
        }

    payload = {
        "n_cols": n_cols,
        "feature_names": feat_names,
        "config": {
            "encoders": s7["encoders"],
            "views": s7["views"],
            "max_cols": int(s7["max_cols"]),
            "logreg_C": logreg_c,
            "ridge_alpha": float(s7["ridge_alpha"]),
            "inner_cv_folds": int(s7["inner_cv_folds"]),
            "prototype_k_l5": int(s7["prototype_k_l5"]),
            "prototype_k_l1": int(s7["prototype_k_l1"]),
            "top_m_proto": int(s7["top_m_proto"]),
            "n_splits": n_splits,
            "n_sim_trials": eval_trials,
        },
        "layer1_repeat0": l1_res,
        "layer2_author_group": l2_res,
        "session5_buggy_reference": s5_ref,
        "artifacts": {
            "l1_npz": str(l1_npz),
            "l2_npz": str(l2_npz),
        },
    }

    ablation_path = (
        Path(output_path) if output_path is not None else (out_dir / "dual_view_clean_ablation.json")
    )
    ablation_path.parent.mkdir(parents=True, exist_ok=True)
    ablation_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _LOGGER.info(
        "Saved clean dual-view ablation (%d cols): L1 298=%.5f AUC=%.4f CalLL=%.4f T=%.4f | L2 298=%.5f",
        n_cols,
        l1_res["metrics"]["mean_298"],
        l1_res["metrics"]["binary_auc"],
        l1_ll_cal,
        l1_temp,
        l2_res["metrics"]["mean_298"],
    )
    return payload


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Session 7 Clean Dual-View Ablation.")
    parser.add_argument("--config", type=str, default="configs/session7.yaml", help="YAML config path.")
    parser.add_argument("--output", type=str, default=None, help="Optional JSON output path.")
    parser.add_argument("--n-trials", type=int, default=None, help="Override 298-split trials.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    res = run_dual_view_clean_ablation(
        cfg=cfg,
        config_path=args.config,
        output_path=args.output,
        n_trials=args.n_trials,
    )
    print(
        json.dumps(
            {
                "n_cols": res["n_cols"],
                "l1_metrics": res["layer1_repeat0"]["metrics"],
                "l2_metrics": res["layer2_author_group"]["metrics"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
