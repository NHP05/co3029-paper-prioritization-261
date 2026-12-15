"""Session 18 WP2.2: 4 Pure Data Mining v11 Models (0 Generative LLMs, w_lt713=0.50,
3-Seed [42, 1042, 2042], 3-Layer CV: L1, L2_legacy, L2_true_author_group).

Models trained on ``artifacts/session18_dm/dm_v11_features_{l1,l2_legacy,l2_true}.npz``:
1. ``lgbm_v11_dm_hurdle_sep`` — Pure Tabular dm_v11 (0 fine-tuned encoder, 0 LLM)
2. ``catboost_v11_dm_ordinal_struct`` — Pure Tabular dm_v11 + 11 native cat_features (incl. arxiv_primary_cat, oa_type_cat, page_bucket_cat) + HTML-clean text_features
3. ``lgbm_v11_residual_nonllm`` — Stage-2 Residual 100% Non-LLM on 4 Non-LLM Encoder Consensus (v11_v4_3seed, ce_bge_v5, bge_v5_swa, bge_v3)
4. ``catboost_v11_residual_nonllm`` — Stage-2 Multi-Class/Residual CatBoost 100% Non-LLM (distinct tree family from LightGBM)
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import time
from typing import Any, Sequence

from catboost import CatBoostClassifier, Pool
import numpy as np
import pandas as pd

from src.features.dm_v11_pages_arxiv_and_idlag import (
    build_or_load_dm_v11_caches,
    load_session18_dm_settings,
)
from src.models.base import load_model_result
from src.models.dm_v8_pure_nonllm_models import (
    _apply_w_lt713_mask,
    _assemble_cb_df,
    _eval_and_build_result,
    _load_consensus_probs,
    _normalize_probs,
    _probs_to_cum_logit,
    _stratified_inner_split,
    _train_lgbm_hurdle_on_cache,
    _train_lgbm_ordinal_on_cache,
)
from src.models.dm_v9_models import _train_multi_seed_avg
from src.models.dm_v10_models import (
    _load_block_a_nonllm_matrices,
    _train_catboost_stage2_nonllm_on_cache,
)
from src.utils.config import ProjectConfig, load_config
from src.utils.hardware_runtime import RuntimeProfile, detect_hardware_profile

_LOGGER = logging.getLogger(__name__)


def _train_catboost_pure_dm_v11_on_cache(
    cache_npz: Any,
    *,
    w_lt713: float,
    id_thresh: int,
    params_cfg: dict[str, Any],
    seed: int,
    n_jobs: int,
    max_folds: int = 10,
    use_gpu: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Train Pure Tabular 5-class CatBoost on dm_v11 + native cat_features (incl. arXiv/page/type) + HTML-clean text."""
    n_folds_all = int(np.asarray(cache_npz["n_folds"]).ravel()[0])
    n_folds = min(n_folds_all, int(max_folds))
    ids_all = cache_npz["ids_all"].astype(np.int64)
    y_all = cache_npz["y_all"].astype(np.int64)
    g2ge = cache_npz["global_to_ge"].astype(np.int64)
    n_ge = int(np.sum(g2ge >= 0))

    cat_tr_all = cache_npz["cat_tr"]
    cat_te_all = cache_npz["cat_te"]
    text_tr_raw = cache_npz["text_tr"][:, :3]
    text_te_raw = cache_npz["text_te"][:, :3]
    text_tr_all = np.empty_like(text_tr_raw, dtype=object)
    text_te_all = np.empty_like(text_te_raw, dtype=object)
    for r in range(text_tr_raw.shape[0]):
        text_tr_all[r, 0] = str(text_tr_raw[r, 0] or "")[:200]
        text_tr_all[r, 1] = str(text_tr_raw[r, 1] or "")[:360]
        text_tr_all[r, 2] = str(text_tr_raw[r, 2] or "")[:200]
    for r in range(text_te_raw.shape[0]):
        text_te_all[r, 0] = str(text_te_raw[r, 0] or "")[:200]
        text_te_all[r, 1] = str(text_te_raw[r, 1] or "")[:360]
        text_te_all[r, 2] = str(text_te_raw[r, 2] or "")[:200]

    n_num = int(cache_npz["X_tr_0"].shape[1])
    num_cols = [f"f_{i}" for i in range(n_num)]
    cat_cols = [str(x) for x in cache_npz["cat_feature_names"]]
    text_cols = [str(x) for x in cache_npz["text_feature_names"]][:3]
    n_te = len(cat_te_all)

    oof_sum = np.zeros((n_ge, 5), dtype=np.float64)
    oof_cnt = np.zeros(n_ge, dtype=np.float64)
    te_sum = np.zeros((n_te, 5), dtype=np.float64)

    iters = int(params_cfg.get("iterations", 1200))
    lr = float(params_cfg.get("learning_rate", 0.040))
    depth = int(params_cfg.get("depth", 5))
    l2_reg = float(params_cfg.get("l2_leaf_reg", 14.0))
    es = int(params_cfg.get("early_stopping_rounds", 80))
    task_type = "GPU" if use_gpu else "CPU"

    for fi in range(n_folds):
        tr_idx = cache_npz[f"train_idx_{fi}"].astype(np.int64)
        va_idx = cache_npz[f"val_idx_{fi}"].astype(np.int64)
        X_tr_raw = cache_npz[f"X_tr_{fi}"].astype(np.float32)
        X_va_raw = cache_npz[f"X_va_{fi}"].astype(np.float32)
        X_te_raw = cache_npz[f"X_te_{fi}"].astype(np.float32)

        keep_m, w_tr = _apply_w_lt713_mask(tr_idx, ids_all, id_thresh, w_lt713)
        tr_eff = tr_idx[keep_m]
        va_ge = g2ge[va_idx]
        X_tr_use = X_tr_raw[keep_m]
        y_tr = y_all[tr_eff] - 1

        in_tr, in_va = _stratified_inner_split(y_tr + 1, val_frac=0.15, seed=seed + 37 * fi)
        df_tr = _assemble_cb_df(
            X_tr_use[in_tr], cat_tr_all[tr_eff[in_tr]], text_tr_all[tr_eff[in_tr]], num_cols, cat_cols, text_cols
        )
        df_iv = _assemble_cb_df(
            X_tr_use[in_va], cat_tr_all[tr_eff[in_va]], text_tr_all[tr_eff[in_va]], num_cols, cat_cols, text_cols
        )
        df_va = _assemble_cb_df(X_va_raw, cat_tr_all[va_idx], text_tr_all[va_idx], num_cols, cat_cols, text_cols)
        df_te = _assemble_cb_df(X_te_raw, cat_te_all, text_te_all, num_cols, cat_cols, text_cols)

        p_tr = Pool(df_tr, label=y_tr[in_tr], weight=w_tr[in_tr], cat_features=cat_cols, text_features=text_cols)
        p_iv = Pool(df_iv, label=y_tr[in_va], weight=w_tr[in_va], cat_features=cat_cols, text_features=text_cols)
        p_va = Pool(df_va, cat_features=cat_cols, text_features=text_cols)
        p_te = Pool(df_te, cat_features=cat_cols, text_features=text_cols)

        cb = CatBoostClassifier(
            loss_function="MultiClass",
            eval_metric="MultiClass",
            iterations=iters,
            learning_rate=lr,
            depth=depth,
            l2_leaf_reg=l2_reg,
            random_seed=seed + 100 * fi,
            task_type=task_type,
            thread_count=int(n_jobs),
            verbose=False,
        )
        try:
            cb.fit(p_tr, eval_set=p_iv, early_stopping_rounds=es, verbose=False)
        except Exception:
            cb = CatBoostClassifier(
                loss_function="MultiClass",
                eval_metric="MultiClass",
                iterations=iters,
                learning_rate=lr,
                depth=depth,
                l2_leaf_reg=l2_reg,
                random_seed=seed + 100 * fi,
                task_type="CPU",
                thread_count=int(n_jobs),
                verbose=False,
            )
            cb.fit(p_tr, eval_set=p_iv, early_stopping_rounds=es, verbose=False)

        oof_sum[va_ge] += _normalize_probs(cb.predict_proba(p_va))
        oof_cnt[va_ge] += 1.0
        te_sum += _normalize_probs(cb.predict_proba(p_te)) / float(n_folds)

    return _normalize_probs(oof_sum / np.maximum(oof_cnt[:, None], 1.0)), _normalize_probs(te_sum)


def train_all_session18_dm_v11_models(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    config_path: str | Path = "configs/session18_dm.yaml",
    *,
    force_retrain: bool = False,
) -> dict[str, Any]:
    """Train or load all 4 Session 18 Pure Data Mining v11 models (0 LLMs, L1 + L2_legacy + L2_true)."""
    if cfg is None:
        cfg = load_config(config_path=config_path)
    eff_prof = profile or detect_hardware_profile()
    s18 = load_session18_dm_settings(cfg=cfg, config_path=config_path)
    s18_dir = Path(s18["artifacts_s18_dir"])
    models_dir = Path(s18["models_s18_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    summary_p = s18_dir / "wp2_dm_v11_models_summary.json"

    build_or_load_dm_v11_caches(cfg=cfg, config_path=config_path, force_rebuild=False)

    seed = int(s18["seed"])
    id_thresh = int(s18["id_threshold"])
    train_df = pd.read_parquet(Path(s18["artifacts_dir"]) / "train_clean.parquet")
    doi_tr = pd.read_parquet(Path(s18["artifacts_dir"]) / "doi_forensics_train.parquet")
    ge_mask = train_df["id"].to_numpy(dtype=np.int64) >= id_thresh
    ids_ge = train_df.loc[ge_mask, "id"].to_numpy(dtype=np.int64)
    y_ge = train_df.loc[ge_mask, "Label"].to_numpy(dtype=np.int64)
    venues_ge = train_df.loc[ge_mask, "venue"].fillna("").astype(str).to_numpy()
    sub_venues_ge = (
        doi_tr.loc[ge_mask, "sub_venue"].fillna("").astype(str).to_numpy()
        if "sub_venue" in doi_tr.columns
        else None
    )
    fzm_ge = (
        (train_df.loc[ge_mask, "is_non_paper_header"].to_numpy() == 1)
        if "is_non_paper_header" in train_df.columns
        else np.zeros(len(ids_ge), dtype=bool)
    )

    l1_npz = np.load(s18_dir / "dm_v11_features_l1.npz", allow_pickle=True)
    l2_leg_npz = np.load(s18_dir / "dm_v11_features_l2_legacy.npz", allow_pickle=True)
    l2_true_npz = np.load(s18_dir / "dm_v11_features_l2_true.npz", allow_pickle=True)

    m_cfg = dict(s18["dm_v11_models"])
    w_lt713 = float(m_cfg.get("w_lt713", 0.50))
    seeds_3 = [int(x) for x in m_cfg.get("seeds_3", [42, 1042, 2042])]
    n_jobs = int(eff_prof.n_jobs)
    use_gpu = bool(eff_prof.use_gpu)

    common_eval_kw = dict(
        ids_ge=ids_ge,
        y_ge=y_ge,
        fzm_ge=fzm_ge,
        venues_ge=venues_ge,
        sub_venues_ge=sub_venues_ge,
        seed=seed,
        models_dir=models_dir,
    )
    model_rows: list[dict[str, Any]] = []

    def _maybe_load(nm: str) -> dict[str, Any] | None:
        if (not force_retrain) and (models_dir / f"{nm}.npz").exists() and (models_dir / f"{nm}_l2_true.npz").exists():
            res = load_model_result(nm, models_dir)
            m1, m2 = res.metrics_l1, res.metrics_l2
            return {
                "name": nm,
                "family": res.family,
                "formulation": res.formulation,
                "l1_mean_298": round(float(m1.get("mean_298", 0.0)), 5),
                "l1_p10_298": round(float(m1.get("p10_298", 0.0)), 5),
                "l1_auc": round(float(m1.get("binary_auc", 0.0)), 5),
                "l1_cal_ll": round(float(m1.get("logloss_cal", 0.0)), 5),
                "l2_legacy_mean_298": round(float(m2.get("mean_298", 0.0)), 5),
                "l2_legacy_auc": round(float(m2.get("binary_auc", 0.0)), 5),
                "l2_true_mean_298": round(float(m2.get("l2_true_mean_298", 0.0)), 5),
                "l2_true_auc": round(float(m2.get("l2_true_binary_auc", 0.0)), 5),
                "l2_true_cal_ll": round(float(m2.get("l2_true_logloss_cal", 0.0)), 5),
                "subvenue_aucs": m1.get("subvenue_aucs", {}),
                "wall_seconds": round(float(res.wall_seconds), 2),
            }
        return None

    # 1. lgbm_v11_dm_hurdle_sep (Pure Tabular dm_v11 — 0 fine-tuned encoder, 0 LLM, 3 seeds)
    nm = "lgbm_v11_dm_hurdle_sep"
    cached = _maybe_load(nm)
    if cached:
        model_rows.append(cached)
    else:
        t0 = time.perf_counter()
        o1, te = _train_multi_seed_avg(
            _train_lgbm_hurdle_on_cache, seeds_3, l1_npz, w_lt713=w_lt713, id_thresh=id_thresh, params_cfg=m_cfg["lgbm_hurdle"], n_jobs=n_jobs
        )
        o2, _ = _train_multi_seed_avg(
            _train_lgbm_hurdle_on_cache, seeds_3, l2_leg_npz, w_lt713=w_lt713, id_thresh=id_thresh, params_cfg=m_cfg["lgbm_hurdle"], n_jobs=n_jobs
        )
        o2t, _ = _train_multi_seed_avg(
            _train_lgbm_hurdle_on_cache, seeds_3, l2_true_npz, w_lt713=w_lt713, id_thresh=id_thresh, params_cfg=m_cfg["lgbm_hurdle"], n_jobs=n_jobs
        )
        _, row = _eval_and_build_result(
            name=nm,
            family="gbdt_lgbm_hurdle_v11",
            formulation="pure_tabular_dm_v11_hurdle_sep_3seed_0llm",
            oof_l1=o1,
            test_l1=te,
            oof_l2_leg=o2,
            oof_l2_true=o2t,
            wall_s=time.perf_counter() - t0,
            params={"w_lt713": w_lt713, "seeds": seeds_3, "zero_llm": True, "zero_block_a": True},
            **common_eval_kw,
        )
        model_rows.append(row)

    # 2. catboost_v11_dm_ordinal_struct (Pure Tabular dm_v11 + 11 native cat + HTML-clean text, 0 LLM)
    nm = "catboost_v11_dm_ordinal_struct"
    cached = _maybe_load(nm)
    if cached:
        model_rows.append(cached)
    else:
        t0 = time.perf_counter()
        cb_cfg = dict(m_cfg["catboost_pure"])
        max_f = int(cb_cfg.get("max_l1_folds", 10))
        o1, te = _train_multi_seed_avg(
            _train_catboost_pure_dm_v11_on_cache,
            seeds_3,
            l1_npz,
            w_lt713=w_lt713,
            id_thresh=id_thresh,
            params_cfg=cb_cfg,
            n_jobs=n_jobs,
            max_folds=max_f,
            use_gpu=use_gpu,
        )
        o2, _ = _train_multi_seed_avg(
            _train_catboost_pure_dm_v11_on_cache,
            seeds_3,
            l2_leg_npz,
            w_lt713=w_lt713,
            id_thresh=id_thresh,
            params_cfg=cb_cfg,
            n_jobs=n_jobs,
            max_folds=5,
            use_gpu=use_gpu,
        )
        o2t, _ = _train_multi_seed_avg(
            _train_catboost_pure_dm_v11_on_cache,
            seeds_3,
            l2_true_npz,
            w_lt713=w_lt713,
            id_thresh=id_thresh,
            params_cfg=cb_cfg,
            n_jobs=n_jobs,
            max_folds=5,
            use_gpu=use_gpu,
        )
        _, row = _eval_and_build_result(
            name=nm,
            family="gbdt_catboost_dm_v11",
            formulation="pure_tabular_dm_v11_catboost_11cat_3text_3seed_0llm",
            oof_l1=o1,
            test_l1=te,
            oof_l2_leg=o2,
            oof_l2_true=o2t,
            wall_s=time.perf_counter() - t0,
            params={"w_lt713": w_lt713, "seeds": seeds_3, "zero_llm": True, "zero_block_a": True},
            **common_eval_kw,
        )
        model_rows.append(row)

    # Strictly Non-LLM 4-Encoder Consensus Pillars for Stage-2 v11
    cons_names = [str(m) for m in m_cfg["residual_nonllm_consensus_models"]]
    for cm in cons_names:
        if "llm_" in cm.lower():
            raise ValueError(f"Session 18 forbids any LLM inside consensus: {cm}")

    # 3. lgbm_v11_residual_nonllm (Stage-2 Residual 100% Non-LLM on dm_v11)
    nm = "lgbm_v11_residual_nonllm"
    cached = _maybe_load(nm)
    if cached:
        model_rows.append(cached)
    else:
        t0 = time.perf_counter()
        c_l1, c_te, c_l2, c_l2t = _load_consensus_probs(
            cons_names,
            search_dirs=s18["model_search_dirs"],
            s15_models_dir=models_dir,
        )
        b1_tr = _probs_to_cum_logit(c_l1)
        b1_te = _probs_to_cum_logit(c_te)
        b2_tr = _probs_to_cum_logit(c_l2)
        b2t_tr = _probs_to_cum_logit(c_l2t)

        o1, te = _train_multi_seed_avg(
            _train_lgbm_ordinal_on_cache,
            seeds_3,
            l1_npz,
            w_lt713=0.0,
            id_thresh=id_thresh,
            params_cfg=m_cfg["lgbm_residual"],
            n_jobs=n_jobs,
            init_score_ge=b1_tr,
            init_score_te=b1_te,
        )
        o2, _ = _train_multi_seed_avg(
            _train_lgbm_ordinal_on_cache,
            seeds_3,
            l2_leg_npz,
            w_lt713=0.0,
            id_thresh=id_thresh,
            params_cfg=m_cfg["lgbm_residual"],
            n_jobs=n_jobs,
            init_score_ge=b2_tr,
            init_score_te=b1_te,
        )
        o2t, _ = _train_multi_seed_avg(
            _train_lgbm_ordinal_on_cache,
            seeds_3,
            l2_true_npz,
            w_lt713=0.0,
            id_thresh=id_thresh,
            params_cfg=m_cfg["lgbm_residual"],
            n_jobs=n_jobs,
            init_score_ge=b2t_tr,
            init_score_te=b1_te,
        )
        _, row = _eval_and_build_result(
            name=nm,
            family="stage2_v11_residual_nonllm",
            formulation="residual_on_4_nonllm_encoders_dm_v11_3seed_0llm",
            oof_l1=o1,
            test_l1=te,
            oof_l2_leg=o2,
            oof_l2_true=o2t,
            wall_s=time.perf_counter() - t0,
            params={"consensus_models": cons_names, "seeds": seeds_3, "zero_llm": True},
            **common_eval_kw,
        )
        model_rows.append(row)

    # 4. catboost_v11_residual_nonllm (Stage-2 CatBoost Multi-Class 100% Non-LLM on Block A + dm_v11)
    nm = "catboost_v11_residual_nonllm"
    cached = _maybe_load(nm)
    if cached:
        model_rows.append(cached)
    else:
        t0 = time.perf_counter()
        ba_l1, ba_te, ba_l2, ba_l2t = _load_block_a_nonllm_matrices(
            cons_names, search_dirs=s18["model_search_dirs"], primary_dir=models_dir
        )
        cb_r_cfg = dict(m_cfg["catboost_residual"])
        max_f = int(cb_r_cfg.get("max_l1_folds", 10))
        o1, te = _train_multi_seed_avg(
            _train_catboost_stage2_nonllm_on_cache,
            seeds_3,
            l1_npz,
            ba_l1,
            ba_te,
            id_thresh=id_thresh,
            params_cfg=cb_r_cfg,
            n_jobs=n_jobs,
            max_folds=max_f,
            use_gpu=use_gpu,
        )
        o2, _ = _train_multi_seed_avg(
            _train_catboost_stage2_nonllm_on_cache,
            seeds_3,
            l2_leg_npz,
            ba_l2,
            ba_te,
            id_thresh=id_thresh,
            params_cfg=cb_r_cfg,
            n_jobs=n_jobs,
            max_folds=5,
            use_gpu=use_gpu,
        )
        o2t, _ = _train_multi_seed_avg(
            _train_catboost_stage2_nonllm_on_cache,
            seeds_3,
            l2_true_npz,
            ba_l2t,
            ba_te,
            id_thresh=id_thresh,
            params_cfg=cb_r_cfg,
            n_jobs=n_jobs,
            max_folds=5,
            use_gpu=use_gpu,
        )
        _, row = _eval_and_build_result(
            name=nm,
            family="stage2_v11_catboost_nonllm",
            formulation="stage2_catboost_on_4_nonllm_encoders_dm_v11_3seed_0llm",
            oof_l1=o1,
            test_l1=te,
            oof_l2_leg=o2,
            oof_l2_true=o2t,
            wall_s=time.perf_counter() - t0,
            params={"block_a_models": cons_names, "seeds": seeds_3, "zero_llm": True},
            **common_eval_kw,
        )
        model_rows.append(row)

    summary = {
        "session": "session18_dm",
        "zero_llm": True,
        "w_lt713": w_lt713,
        "seeds_3": seeds_3,
        "models": model_rows,
    }
    summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Session 18 WP2.2: 4 Pure Data Mining v11 Models (0 LLMs)")
    parser.add_argument("--config", type=str, default="configs/session18_dm.yaml")
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--force-cpu", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
    prof = detect_hardware_profile(force_cpu=bool(args.force_cpu))
    summary = train_all_session18_dm_v11_models(config_path=args.config, profile=prof, force_retrain=bool(args.force_retrain))
    for r in summary["models"]:
        sv = r.get("subvenue_aucs", {})
        print(
            f"[S18 WP2.2] {r['name']:32s} | L1={r['l1_mean_298']:.5f} AUC={r['l1_auc']:.5f} "
            f"CalLL={r['l1_cal_ll']:.5f} | L2l={r['l2_legacy_mean_298']:.5f} L2t={r['l2_true_mean_298']:.5f} "
            f"| cav={sv.get('cav_main', 0):.4f} lics={sv.get('lics_main', 0):.4f} lp={sv.get('lpnmr_main', 0):.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
