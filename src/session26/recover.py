"""Recreate S21 cells with original offline settings, retaining probabilities."""
from pathlib import Path
import logging
import numpy as np
import pandas as pd
from typing import Any
from threadpoolctl import threadpool_limits
from src.optimization.s21_pure_dm_tabicl_ensemble import (load_config,load_session21_dm_settings,
    _find_model_dir,load_model_result,_sanitize_p5,_run_pool_nested_cv)

_LOGGER=logging.getLogger(__name__)
ROOT=Path("artifacts/session26_ld4")

def recover():
    ROOT.mkdir(exist_ok=True)
    eff_cfg=load_config()
    s21=load_session21_dm_settings(eff_cfg,config_path='configs/session21_dm.yaml')
    opt_cfg=s21['optimization_s21_dm']
    seed=42
    # Load symmetrically cleaned v20 frames (aligned with dm_v11 ge713 IDs)
    m_cfg = s21["tabicl_s21_models"]
    train_df = pd.read_parquet(s21["project_root"] / str(m_cfg["clean_v20_train_path"]))
    test_df = pd.read_parquet(s21["project_root"] / str(m_cfg["clean_v20_test_path"]))
    sub_df = pd.read_csv(eff_cfg.sample_sub_path)
    sub_ids = sub_df["id"].to_numpy(dtype=np.int64)

    ge_mask = train_df["id"].to_numpy(dtype=np.int64) >= int(s21["id_threshold"])
    train_ge_df = train_df.loc[ge_mask].reset_index(drop=True)
    ids_ge = train_ge_df["id"].to_numpy(dtype=np.int64)
    y_ge = train_ge_df["Label"].to_numpy(dtype=np.int64)
    fzm_ge = train_ge_df["is_non_paper_header"].to_numpy(dtype=bool)
    venues_ge = train_ge_df["venue"].fillna("unknown").astype(str).str.strip().str.lower().to_numpy(dtype=object)
    years_ge = train_ge_df["year"].to_numpy(dtype=np.int64)
    strata_ge = np.array([f"{v}_{int(yi > 1)}" for v, yi in zip(venues_ge, y_ge)], dtype=object)

    ids_te = test_df["id"].to_numpy(dtype=np.int64)
    assert np.array_equal(ids_te, sub_ids), "Test IDs do not match Submission.csv order!"
    fzm_te = test_df["is_non_paper_header"].to_numpy(dtype=bool)
    venues_te = test_df["venue"].fillna("unknown").astype(str).str.strip().str.lower().to_numpy(dtype=object)
    years_te = test_df["year"].to_numpy(dtype=np.int64)

    # Load all 13 candidate models (all 100% Non-LLM!)
    loaded: dict[str, dict[str, Any]] = {}
    for nm in opt_cfg["candidate_models"]:
        d = _find_model_dir(nm, s21["model_search_dirs"])
        if d is None:
            raise FileNotFoundError(f"Required Session 21 model '{nm}' not found in search dirs.")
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
        loaded[nm] = {
            "name": nm,
            "family": res.family,
            "source_dir": str(d),
            "p_l1": p_l1,
            "p_te": p_te,
            "p_l2": p_l2,
            "p_l2t": p_l2t,
            "l1_auc": round(float(res.metrics_l1.get("binary_auc", 0.0)), 5),
            "l1_298": round(float(res.metrics_l1.get("mean_298", 0.0)), 5),
        }

    # Evaluate both Pools x 5 Strategies
    stage2_set = set(opt_cfg["stage2_model_names"])
    stage2_cap = float(opt_cfg["stage2_weight_cap"])
    pool_outputs: dict[str, dict[str, Any]] = {}
    all_cells: list[dict[str, Any]] = []
    for p_name, p_models in opt_cfg["pool_modes"].items():
        _LOGGER.info("Evaluating Pool '%s' (%d models) ...", p_name, len(p_models))
        p_res = _run_pool_nested_cv(
            p_name, p_models, loaded,
            stage2_set=stage2_set, stage2_cap=stage2_cap,
            y_ge=y_ge, ids_ge=ids_ge, fzm_ge=fzm_ge,
            venues_ge=venues_ge, years_ge=years_ge,
            venues_te=venues_te, years_te=years_te,
            strata_ge=strata_ge, opt_cfg=opt_cfg, seed=seed,
        )
        pool_outputs[p_name] = p_res
        for st_name, c_obj in p_res["cells"].items():
            all_cells.append(c_obj)
            _LOGGER.info(
                "  %s | %-28s | AUC=%.5f | CalLL=%.5f | L1=%.5f | L2t=%.5f | LPNMR=%.4f (+%.4f) | S2=%.1f%% | Sel=%.5f",
                p_name, st_name, c_obj["l1_at_k1"]["binary_auc"], c_obj["l1_at_k1"]["cal_ll"],
                c_obj["l1_at_k1"]["mean_298"], c_obj["l2_true_at_k1"]["mean_298"],
                c_obj["l1_at_k1"]["venue_aucs"]["lpnmr"], c_obj["lpnmr_offset"]["lpnmr_auc_delta"],
                100.0 * c_obj["stage2_share_mean"], c_obj["sel_score"],
            )

    # Identify overall winning cell across both pools + best Stage-1-only cell
    best_overall = max(all_cells, key=lambda c: c["sel_score"])
    p1_name = "dm_v13_pure_nonllm_stage1_plus_tabicl"
    p2_name = "dm_v13_pure_nonllm_elite_capped_s2"
    best_p1 = max(pool_outputs[p1_name]["cells"].values(), key=lambda c: c["sel_score"])
    best_p2 = max(pool_outputs[p2_name]["cells"].values(), key=lambda c: c["sel_score"])


    data={}
    for name,c in [('s21',best_p2),('s21h',best_p1)]:
        print(name,c['strategy'],c['l1_at_k1'],c['l2_true_at_k1'],flush=True)
        data[name]=np.vstack([c['_oof_probs'],c['_test_probs']])
        data[name+'_author']=c['_l2t_probs']
    np.savez_compressed(ROOT/'s21.npz',ids=ids_ge,test=ids_te,**data)

if __name__=='__main__':
    with threadpool_limits(1): recover()
