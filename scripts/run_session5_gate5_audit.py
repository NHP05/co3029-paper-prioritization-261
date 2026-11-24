"""Session 5 Gate 5 Independent Audit & Signal Verification Script.

Reads ``configs/session5.yaml`` with zero hardcoded paths or hyperparameters, evaluates:
1. Single-model Session 5 Full-LLRD encoders vs Session 4 ``ft_scibert_coral`` (L1 & L2).
2. Enrichment v2 parity & coverage + within-venue citation ablation + Dual-View ablation.
3. ``s5_encoders_only_calibration``: strict nested (``strict_nested_calibration=True``) vs
   legacy in-sample calibration (``strict_nested_calibration=False``) on the 4 S5 encoders.
4. ``stage1_cross_family_blend``: 4 S5 Full-LLRD encoders + Session 4 diverse ``models_final``
   panel comparing S4-panel-only strict nested vs S5+S4 strict nested Plug-in (1.0, 1.0) vs
   S5+S4 strict nested Risk-Averse (kappa*, gamma_scale*), with L1 (1,000 x 298-split),
   L2 (Author-GroupKFold), OOF Kept % vs Test Kept %, and ``stage1_correlation_matrix.csv``.

Writes ``artifacts/session5/gate5_summary.json`` (or ``--output`` path).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd
import yaml

from src.models.base import ModelResult, evaluate_model_predictions, load_model_result
from src.optimization.blending import (
    DirichletSimplexBlender,
    _normalize_probs,
    compute_prediction_correlation_matrix,
    evaluate_layer2_ensemble,
    evaluate_nested_meta_cv,
)
from src.optimization.postprocess import compute_train_test_prior_shift_audit
from src.utils.config import ProjectConfig, load_config
from src.utils.io_cleaner import clean_dataframe, load_raw_datasets

_S4_DIVERSE_PANEL_DEFAULT: tuple[str, ...] = (
    "lgbm_v2_ordinal",
    "lgbm_v2_hurdle",
    "catboost_v2_ordinal",
    "xgb_v2_ordinal",
    "xgb_v2_multiclass",
    "dense_v2_ord_compact",
    "sparse_v2_ordinal_logreg",
    "sparse_v2_ridge_nbsvm",
    "emb_ordinal_logreg_ridge",
)

_S4_GBDT_NAMES: tuple[str, ...] = (
    "lgbm_v2_ordinal",
    "lgbm_v2_hurdle",
    "catboost_v2_ordinal",
    "xgb_v2_ordinal",
    "xgb_v2_multiclass",
)


def _load_s5_yaml(cfg: ProjectConfig, config_path: Path | None = None) -> dict[str, Any]:
    target = config_path or (cfg.project_root / "configs" / "session5.yaml")
    if not target.exists():
        raise FileNotFoundError(f"Session 5 config YAML not found: {target}")
    with target.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in {target}, got {type(raw)}")
    return raw


def _resolve_path(cfg: ProjectConfig, raw: dict[str, Any], key: str, default_rel: str) -> Path:
    paths_cfg = dict(raw.get("paths", {}) or {})
    val = raw.get(key, paths_cfg.get(key, default_rel))
    p = Path(str(val))
    return p if p.is_absolute() else (cfg.project_root / p)


def _read_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, dict) else {}


def _load_train_and_test_arrays(
    cfg: ProjectConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    s1_dir = cfg.project_root / "artifacts" / "session1"
    tr_clean_p = s1_dir / "train_clean.parquet"
    te_clean_p = s1_dir / "test_clean.parquet"
    if tr_clean_p.exists() and te_clean_p.exists():
        train_df = pd.read_parquet(tr_clean_p)
        test_df = pd.read_parquet(te_clean_p)
    else:
        raw_tr, raw_te, _ = load_raw_datasets(cfg)
        train_df = clean_dataframe(raw_tr, is_train=True, id_threshold=cfg.id_threshold)
        test_df = clean_dataframe(raw_te, is_train=False, id_threshold=cfg.id_threshold)

    ge_mask = train_df["id"].to_numpy(dtype=np.int64) >= int(cfg.id_threshold)
    ids_ge = train_df.loc[ge_mask, "id"].to_numpy(dtype=np.int64)
    y_ge = train_df.loc[ge_mask, "Label"].to_numpy(dtype=np.int64)
    fzm_ge = train_df.loc[ge_mask, "is_non_paper_header"].to_numpy(dtype=bool)
    venues_ge = train_df.loc[ge_mask, "venue"].fillna("unknown").astype(str).to_numpy()
    fzm_test = test_df["is_non_paper_header"].to_numpy(dtype=bool)
    return train_df, test_df, ge_mask, ids_ge, y_ge, fzm_ge, venues_ge, fzm_test


def _load_model_with_fallback(
    name: str, primary_dir: Path, fallback_dir: Path | None = None
) -> ModelResult | None:
    for d in (primary_dir, fallback_dir):
        if d is not None and (d / f"{name}.json").exists() and (d / f"{name}.npz").exists():
            return load_model_result(name, d)
    return None


def _slice_ge_result(res: ModelResult, ge_mask: np.ndarray) -> ModelResult:
    def _sl(arr: np.ndarray) -> np.ndarray:
        return arr[ge_mask] if arr.shape[0] == len(ge_mask) else arr

    return ModelResult(
        name=res.name,
        family=res.family,
        formulation=res.formulation,
        oof_probs_l1=_sl(res.oof_probs_l1),
        oof_p_worth_l1=_sl(res.oof_p_worth_l1),
        oof_mu_gain_l1=_sl(res.oof_mu_gain_l1),
        test_probs_l1=res.test_probs_l1,
        test_p_worth_l1=res.test_p_worth_l1,
        test_mu_gain_l1=res.test_mu_gain_l1,
        oof_probs_l2=_sl(res.oof_probs_l2),
        oof_p_worth_l2=_sl(res.oof_p_worth_l2),
        oof_mu_gain_l2=_sl(res.oof_mu_gain_l2),
        metrics_l1=res.metrics_l1,
        metrics_l2=res.metrics_l2,
        wall_seconds=res.wall_seconds,
        peak_rss_mb=res.peak_rss_mb,
        params=res.params,
    )


def _predict_test_from_meta(
    meta: dict[str, Any],
    panel_results: list[ModelResult],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    blender = DirichletSimplexBlender()
    te_probs_list = [_normalize_probs(r.test_probs_l1) for r in panel_results]
    te_p_list = [np.clip(np.asarray(r.test_p_worth_l1, dtype=np.float64), 0.0, 1.0) for r in panel_results]
    te_mu_list = [np.clip(np.asarray(r.test_mu_gain_l1, dtype=np.float64), 0.0, 1.0) for r in panel_results]

    sx_probs = blender.blend_probs(te_probs_list, weights=meta["weights_probs_vec"])
    sx_p, sx_mu = blender.blend_channels(
        te_p_list,
        te_mu_list,
        weights_p=meta["weights_p_vec"],
        weights_mu=meta["weights_mu_vec"],
    )
    strat = str(meta.get("meta_strategy", "l1_simplex"))
    stacker = meta.get("logit_stacker")
    if stacker is not None and strat != "l1_simplex":
        stk_p5, stk_pw, stk_mu = stacker.predict(te_probs_list, te_p_list, te_mu_list)
        if strat == "l2_logit_stacker":
            return stk_p5, stk_pw, stk_mu
        return (
            _normalize_probs(0.5 * sx_probs + 0.5 * stk_p5),
            0.5 * sx_p + 0.5 * stk_pw,
            0.5 * sx_mu + 0.5 * stk_mu,
        )
    return sx_probs, sx_p, sx_mu


def _evaluate_panel_variant(
    *,
    panel_results: list[ModelResult],
    ids_ge: np.ndarray,
    y_ge: np.ndarray,
    fzm_ge: np.ndarray,
    venues_ge: np.ndarray,
    train_ge_df: pd.DataFrame,
    test_df: pd.DataFrame,
    fzm_test: np.ndarray,
    common_kwargs: dict[str, Any],
    strict_nested_calibration: bool,
    optimize_risk_aversion: bool,
    kappa_grid: tuple[float, ...],
    gamma_scale_grid: tuple[float, ...],
    n_trials: int,
    seed: int,
    target_eval_n: int,
) -> dict[str, Any]:
    meta = evaluate_nested_meta_cv(
        **common_kwargs,
        results=panel_results,
        strict_nested_calibration=strict_nested_calibration,
        optimize_risk_aversion=optimize_risk_aversion,
        q_weight_kappa_grid=kappa_grid,
        gamma_scale_grid=gamma_scale_grid,
    )
    l2_metrics = evaluate_layer2_ensemble(
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=fzm_ge,
        results=panel_results,
        weights_probs=meta["weights_probs_vec"],
        weights_p=meta["weights_p_vec"],
        weights_mu=meta["weights_mu_vec"],
        temperature=meta["temperature"],
        use_overrides=meta["use_overrides"],
        n_trials=n_trials,
        seed=seed,
        target_eval_n=target_eval_n,
        postprocessor=meta["post_primary"],
        meta_strategy=meta["meta_strategy"],
        logit_stacker=meta["logit_stacker"],
    )

    post_prim = meta["post_primary"]
    use_ovr = bool(meta.get("use_overrides", True))
    preds = meta["predictions"]

    oof_prios = post_prim.transform(
        preds["nested_oof_probs_raw"],
        p_worth_override=preds["nested_oof_p_ovr_raw"] if use_ovr else None,
        mu_gain_override=preds["nested_oof_mu_ovr_raw"] if use_ovr else None,
        force_zero_mask=fzm_ge,
    )
    te_probs_raw, te_p_raw, te_mu_raw = _predict_test_from_meta(meta, panel_results)
    test_prios = post_prim.transform(
        te_probs_raw,
        p_worth_override=te_p_raw if use_ovr else None,
        mu_gain_override=te_mu_raw if use_ovr else None,
        force_zero_mask=fzm_test,
    )
    te_p_cal = (
        post_prim.calibrate_p_worth(te_p_raw)
        if use_ovr
        else np.clip(1.0 - te_probs_raw[:, 0], 0.0, 1.0)
    )
    oof_p_eval = (
        preds["nested_oof_p_ovr"]
        if use_ovr
        else np.clip(1.0 - preds["nested_oof_probs_cal"][:, 0], 0.0, 1.0)
    )
    prior_shift_df = compute_train_test_prior_shift_audit(
        train_ge_df=train_ge_df,
        test_df=test_df,
        oof_p_worth=oof_p_eval,
        test_p_worth=te_p_cal,
        oof_prios=oof_prios,
        test_prios=test_prios,
    )

    return {
        "n_models": len(panel_results),
        "model_names": [r.name for r in panel_results],
        "calibration_source": meta["calibration_source"],
        "meta_strategy": meta["meta_strategy"],
        "winning_channel_mode": meta["winning_channel_mode"],
        "temperature": float(meta["temperature"]),
        "platt_p": meta["platt_p"],
        "affine_mu": meta["affine_mu"],
        "q_weight_kappa": float(meta["q_weight_kappa"]),
        "gamma_scale": float(meta["gamma_scale"]),
        "risk_aversion_audit": {
            k: v
            for k, v in (meta.get("risk_aversion_audit", {}) or {}).items()
            if k != "candidates"
        },
        "risk_aversion_candidates": list(
            (meta.get("risk_aversion_audit", {}) or {}).get("candidates", [])
        ),
        "weights_probs": meta["weights_probs"],
        "nested_primary": meta["nested_primary"],
        "nested_hedge": meta["nested_hedge"],
        "layer2_primary": l2_metrics,
        "oof_kept_pct_298": float(meta["nested_primary"]["mean_kept_pct"]),
        "oof_kept_pct_full": float(100.0 * np.mean(oof_prios > 0.0)),
        "test_kept_pct": float(100.0 * np.mean(test_prios > 0.0)),
        "test_n_kept": int(np.sum(test_prios > 0.0)),
        "prior_shift_audit": prior_shift_df.to_dict(orient="records"),
    }


def run_session5_gate5_audit(
    config_path: str | Path = "configs/session5.yaml",
    output_path: str | Path | None = None,
    skeleton_check: bool = False,
) -> dict[str, Any]:
    """Execute Gate 5 independent audit from YAML config and return structured summary."""
    cfg_path = Path(config_path)
    if not cfg_path.is_absolute():
        cfg_path = _PROJECT_ROOT / cfg_path
    cfg = load_config(cfg_path)
    raw = _load_s5_yaml(cfg, cfg_path)

    artifacts_s5_dir = _resolve_path(cfg, raw, "artifacts_s5_dir", "artifacts/session5")
    models_s5_dir = _resolve_path(cfg, raw, "models_s5_dir", "artifacts/session5/models")
    models_s4_final_dir = _resolve_path(
        cfg, raw, "models_s4_final_dir", "artifacts/session4/models_final"
    )
    models_s4_dir = _resolve_path(cfg, raw, "models_s4_dir", "artifacts/session4/models")
    enr_audit_path = _resolve_path(
        cfg, raw, "enrichment_audit_path", "data/external/enrichment_audit.json"
    )
    out_file = (
        Path(output_path)
        if output_path is not None
        else (artifacts_s5_dir / "gate5_summary.json")
    )

    cal_cfg = dict(raw.get("calibration_s5", raw.get("blending", {})) or {})
    ft_cfg = dict(raw.get("finetuned_encoders_s5", {}) or {})
    encoder_names = list((ft_cfg.get("models", {}) or {}).keys())

    enrichment_audit = _read_json_if_exists(enr_audit_path)
    citation_ablation = _read_json_if_exists(artifacts_s5_dir / "citation_ablation.json")
    dual_view_ablation = _read_json_if_exists(artifacts_s5_dir / "dual_view_ablation.json")
    if not dual_view_ablation:
        dual_view_ablation = _read_json_if_exists(artifacts_s5_dir / "dual_view_probe.json")
    env_audit = _read_json_if_exists(artifacts_s5_dir / "env_audit.json")

    available_s5_models = [
        name
        for name in encoder_names
        if (models_s5_dir / f"{name}.json").exists() and (models_s5_dir / f"{name}.npz").exists()
    ]
    s4_panel_available = [
        name
        for name in _S4_DIVERSE_PANEL_DEFAULT
        if (models_s4_final_dir / f"{name}.json").exists()
        or (models_s4_dir / f"{name}.json").exists()
    ]

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(cfg_path),
        "skeleton_check": bool(skeleton_check),
        "configured_s5_encoders": encoder_names,
        "available_s5_encoders": available_s5_models,
        "s4_panel_models": s4_panel_available,
        "calibration_config": cal_cfg,
        "env_audit": env_audit,
        "enrichment_audit": enrichment_audit,
        "citation_ablation": citation_ablation,
        "dual_view_ablation": dual_view_ablation,
        "encoder_leaderboard": [],
        "s5_encoders_only_calibration": {},
        "stage1_cross_family_blend": {},
        "mean_s5_vs_s4_gbdt_spearman": None,
        "stage1_correlation_matrix_path": str(artifacts_s5_dir / "stage1_correlation_matrix.csv"),
    }

    if skeleton_check:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    train_df, test_df, ge_mask, ids_ge, y_ge, fzm_ge, venues_ge, fzm_test = (
        _load_train_and_test_arrays(cfg)
    )
    train_ge_df = train_df.loc[ge_mask].reset_index(drop=True)
    n_ge = int(np.sum(ge_mask))
    n_trials_full = int(cfg.n_sim_trials)

    baseline_scibert = _load_model_with_fallback(
        "ft_scibert_coral", models_s4_final_dir, models_s4_dir
    )

    def _summarize_single(res: ModelResult, role: str) -> dict[str, Any]:
        ge_res = _slice_ge_result(res, ge_mask)
        m_l1 = dict(ge_res.metrics_l1 or {})
        m_l2 = dict(ge_res.metrics_l2 or {})
        if not m_l1:
            m_l1 = evaluate_model_predictions(
                ids_ge=ids_ge,
                y_ge=y_ge,
                force_zero_ge=fzm_ge,
                probs=ge_res.oof_probs_l1,
                p_worth=ge_res.oof_p_worth_l1,
                mu_gain=ge_res.oof_mu_gain_l1,
                n_trials=min(n_trials_full, 200),
                seed=int(cfg.seed),
                use_overrides=False,
                target_eval_n=int(cfg.target_eval_n),
            )
        if not m_l2:
            m_l2 = evaluate_model_predictions(
                ids_ge=ids_ge,
                y_ge=y_ge,
                force_zero_ge=fzm_ge,
                probs=ge_res.oof_probs_l2,
                p_worth=ge_res.oof_p_worth_l2,
                mu_gain=ge_res.oof_mu_gain_l2,
                n_trials=min(n_trials_full, 200),
                seed=int(cfg.seed),
                use_overrides=False,
                target_eval_n=int(cfg.target_eval_n),
            )
        return {
            "name": res.name,
            "role": role,
            "family": res.family,
            "formulation": res.formulation,
            "l1": m_l1,
            "l2": m_l2,
        }

    if baseline_scibert is not None:
        summary["encoder_leaderboard"].append(_summarize_single(baseline_scibert, "s4_baseline"))

    s5_ge_results: list[ModelResult] = []
    for name in available_s5_models:
        res = load_model_result(name, models_s5_dir)
        summary["encoder_leaderboard"].append(_summarize_single(res, "s5_candidate"))
        ge_res = _slice_ge_result(res, ge_mask)
        assert len(ge_res.oof_probs_l1) == n_ge
        s5_ge_results.append(ge_res)

    s4_ge_results: list[ModelResult] = []
    for name in _S4_DIVERSE_PANEL_DEFAULT:
        res = _load_model_with_fallback(name, models_s4_final_dir, models_s4_dir)
        if res is not None:
            ge_res = _slice_ge_result(res, ge_mask)
            assert len(ge_res.oof_probs_l1) == n_ge
            s4_ge_results.append(ge_res)

    kappa_grid = tuple(float(x) for x in cal_cfg.get("q_weight_kappa_grid", (1.0,)))
    gamma_grid = tuple(float(x) for x in cal_cfg.get("gamma_scale_grid", (1.0,)))
    common_kwargs: dict[str, Any] = {
        "ids_ge": ids_ge,
        "y_ge": y_ge,
        "force_zero_ge": fzm_ge,
        "reg_lambda": float(cal_cfg.get("reg_lambda", 0.012)),
        "n_meta_folds": int(cal_cfg.get("n_meta_folds", 5)),
        "n_trials": n_trials_full,
        "seed": int(cfg.seed),
        "target_eval_n": int(cfg.target_eval_n),
        "require_both_mean_and_p10": bool(cal_cfg.get("require_both_mean_and_p10", True)),
        "mu_loss": str(cal_cfg.get("mu_loss", "huber_rank")),
        "try_logit_stacking": bool(cal_cfg.get("try_logit_stacking", True)),
        "logit_stacker_Cs": tuple(
            float(x) for x in cal_cfg.get("logit_stacker_Cs", (0.0005, 0.001, 0.003, 0.01))
        ),
        "logit_stacker_ridge_alphas": tuple(
            float(x) for x in cal_cfg.get("logit_stacker_ridge_alphas", (100.0, 300.0, 1000.0))
        ),
        "venue_labels": venues_ge,
    }

    if s5_ge_results:
        strict_s5 = _evaluate_panel_variant(
            panel_results=s5_ge_results,
            ids_ge=ids_ge,
            y_ge=y_ge,
            fzm_ge=fzm_ge,
            venues_ge=venues_ge,
            train_ge_df=train_ge_df,
            test_df=test_df,
            fzm_test=fzm_test,
            common_kwargs=common_kwargs,
            strict_nested_calibration=True,
            optimize_risk_aversion=bool(cal_cfg.get("optimize_risk_aversion", True)),
            kappa_grid=kappa_grid,
            gamma_scale_grid=gamma_grid,
            n_trials=n_trials_full,
            seed=int(cfg.seed),
            target_eval_n=int(cfg.target_eval_n),
        )
        legacy_s5 = _evaluate_panel_variant(
            panel_results=s5_ge_results,
            ids_ge=ids_ge,
            y_ge=y_ge,
            fzm_ge=fzm_ge,
            venues_ge=venues_ge,
            train_ge_df=train_ge_df,
            test_df=test_df,
            fzm_test=fzm_test,
            common_kwargs=common_kwargs,
            strict_nested_calibration=False,
            optimize_risk_aversion=False,
            kappa_grid=(1.0,),
            gamma_scale_grid=(1.0,),
            n_trials=n_trials_full,
            seed=int(cfg.seed),
            target_eval_n=int(cfg.target_eval_n),
        )
        summary["s5_encoders_only_calibration"] = {
            "strict_nested": strict_s5,
            "legacy_insample": legacy_s5,
        }

    if s4_ge_results and s5_ge_results:
        combined_panel = s5_ge_results + s4_ge_results
        s4_only_res = _evaluate_panel_variant(
            panel_results=s4_ge_results,
            ids_ge=ids_ge,
            y_ge=y_ge,
            fzm_ge=fzm_ge,
            venues_ge=venues_ge,
            train_ge_df=train_ge_df,
            test_df=test_df,
            fzm_test=fzm_test,
            common_kwargs=common_kwargs,
            strict_nested_calibration=True,
            optimize_risk_aversion=False,
            kappa_grid=(1.0,),
            gamma_scale_grid=(1.0,),
            n_trials=n_trials_full,
            seed=int(cfg.seed),
            target_eval_n=int(cfg.target_eval_n),
        )
        s5_s4_plugin = _evaluate_panel_variant(
            panel_results=combined_panel,
            ids_ge=ids_ge,
            y_ge=y_ge,
            fzm_ge=fzm_ge,
            venues_ge=venues_ge,
            train_ge_df=train_ge_df,
            test_df=test_df,
            fzm_test=fzm_test,
            common_kwargs=common_kwargs,
            strict_nested_calibration=True,
            optimize_risk_aversion=False,
            kappa_grid=(1.0,),
            gamma_scale_grid=(1.0,),
            n_trials=n_trials_full,
            seed=int(cfg.seed),
            target_eval_n=int(cfg.target_eval_n),
        )
        s5_s4_risk = _evaluate_panel_variant(
            panel_results=combined_panel,
            ids_ge=ids_ge,
            y_ge=y_ge,
            fzm_ge=fzm_ge,
            venues_ge=venues_ge,
            train_ge_df=train_ge_df,
            test_df=test_df,
            fzm_test=fzm_test,
            common_kwargs=common_kwargs,
            strict_nested_calibration=True,
            optimize_risk_aversion=bool(cal_cfg.get("optimize_risk_aversion", True)),
            kappa_grid=kappa_grid,
            gamma_scale_grid=gamma_grid,
            n_trials=n_trials_full,
            seed=int(cfg.seed),
            target_eval_n=int(cfg.target_eval_n),
        )

        corr_mats = compute_prediction_correlation_matrix(combined_panel)
        mu_spearman = corr_mats["mu_spearman"]
        corr_csv_path = artifacts_s5_dir / "stage1_correlation_matrix.csv"
        corr_csv_path.parent.mkdir(parents=True, exist_ok=True)
        mu_spearman.to_csv(corr_csv_path)

        s5_names = [r.name for r in s5_ge_results if r.name in mu_spearman.index]
        gbdt_names = [n for n in _S4_GBDT_NAMES if n in mu_spearman.columns]
        mean_s5_gbdt_spearman = (
            float(mu_spearman.loc[s5_names, gbdt_names].to_numpy(dtype=np.float64).mean())
            if s5_names and gbdt_names
            else None
        )
        summary["mean_s5_vs_s4_gbdt_spearman"] = mean_s5_gbdt_spearman
        summary["stage1_cross_family_blend"] = {
            "s4_panel_only": s4_only_res,
            "s5_plus_s4_plugin": s5_s4_plugin,
            "s5_plus_s4_risk_averse": s5_s4_risk,
        }

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Session 5 Gate 5 independent audit.")
    parser.add_argument("--config", type=str, default="configs/session5.yaml", help="YAML config path.")
    parser.add_argument("--output", type=str, default=None, help="Output gate5_summary.json path.")
    parser.add_argument(
        "--skeleton-check",
        action="store_true",
        help="Validate YAML and artifact availability without requiring trained Wave 2/3 models.",
    )
    args = parser.parse_args(argv)
    summary = run_session5_gate5_audit(
        config_path=args.config,
        output_path=args.output,
        skeleton_check=bool(args.skeleton_check),
    )
    print(
        json.dumps(
            {
                "available_s5_encoders": summary["available_s5_encoders"],
                "n_leaderboard_rows": len(summary["encoder_leaderboard"]),
                "has_s5_only_cal": bool(summary["s5_encoders_only_calibration"]),
                "has_stage1_blend": bool(summary["stage1_cross_family_blend"]),
                "mean_s5_vs_s4_gbdt_spearman": summary["mean_s5_vs_s4_gbdt_spearman"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
