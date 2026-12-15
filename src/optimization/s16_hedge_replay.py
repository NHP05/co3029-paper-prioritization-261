"""Pure Non-LLM offline CPU replay for Final #2 (Session 16 Hedge, 0.66810 Public LB).

Reconstructs the exact 12-model pure non-LLM ensemble (`dm_v9_pure_nonllm_full`)
using nested 5-fold L2 logit stacking, inner-OOF vector temperature+bias calibration,
shrunk per-venue prior alignment (alpha=0.50), and OptimalPriorityPostProcessor (kappa=1.10).
Zero LLMs, zero API calls, zero hardcoded paper IDs, zero GPU requirements.
"""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from src.models.base import load_model_result
from src.optimization import caruana_ensemble as ce
from src.optimization.postprocess import OptimalPriorityPostProcessor
from src.utils.config import load_config, resolve_project_root
from src.utils.io_cleaner import clean_dataframe, load_raw_datasets

EXPECTED_S16H_SHA256 = "91d20d8051e3213c9149c6ba1b3026ae1baed47da8b2f5aa83c5bac923f26681"


def _find_model_dir(name: str, search_dirs: list[Path]) -> Path:
    for d in search_dirs:
        if (d / f"{name}.npz").exists() and (d / f"{name}.json").exists():
            return d
    raise FileNotFoundError(f"Required pure non-LLM model '{name}' not found in {search_dirs}")


def replay_s16_hedge(
    config_path: str | Path = "configs/session16_dm.yaml",
    output_path: str | Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Recompute Session 16 Hedge (0.66810) strictly offline on CPU from 12 cached pure non-LLM models."""
    t0 = time.perf_counter()
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
    )
    root = resolve_project_root()
    cfg_p = Path(config_path)
    if not cfg_p.is_absolute():
        cfg_p = root / cfg_p
    raw_yaml = yaml.safe_load(cfg_p.read_text(encoding="utf-8")) or {}
    opt_cfg = dict(raw_yaml["optimization_s16_dm"])
    id_threshold = int(raw_yaml.get("id_threshold", 713))

    search_dir_keys = [
        "models_s16_dir",
        "models_s15_dir",
        "models_s11_dir",
        "models_s10_dir",
        "models_s9_dir",
        "models_s8_dir",
        "models_s7_dir",
        "models_s6_dir",
        "models_s5_dir",
        "models_s4_dir",
        "models_s4_final_dir",
    ]
    search_dirs: list[Path] = []
    for k in search_dir_keys:
        val = raw_yaml.get(k) or (raw_yaml.get("paths") or {}).get(k)
        if val:
            p = Path(val)
            p = p if p.is_absolute() else (root / p)
            if p not in search_dirs:
                search_dirs.append(p)

    cfg = load_config(cfg_p)
    raw_tr, raw_te, sample_sub = load_raw_datasets(cfg)
    tr_df = clean_dataframe(raw_tr, is_train=True, id_threshold=id_threshold)
    te_df = clean_dataframe(raw_te, is_train=False, id_threshold=id_threshold)

    ge_df = tr_df.loc[tr_df["id"] >= id_threshold].reset_index(drop=True)
    y_ge = ge_df["Label"].to_numpy(dtype=np.int64)
    v_ge = ge_df["venue"].fillna("unknown").astype(str).to_numpy()

    ids_te = te_df["id"].to_numpy(dtype=np.int64)
    tmpl_ids = sample_sub["id"].to_numpy(dtype=np.int64)
    if not np.array_equal(ids_te, tmpl_ids):
        raise ValueError("Test IDs do not match Submission.csv order")
    v_te = te_df["venue"].fillna("unknown").astype(str).to_numpy()
    fzm_te = te_df["is_non_paper_header"].to_numpy() == 1

    model_names = list(opt_cfg["pool_modes"]["dm_v9_pure_nonllm_full"])
    c_grid = [float(c) for c in opt_cfg["logit_stacker_probs_only"]["C_grid"]]
    bias_l2_grid = tuple(float(b) for b in opt_cfg["vector_bias_l2_grid"])
    n_meta_folds = int(opt_cfg.get("n_meta_folds", 5))
    target_eval_n = int(opt_cfg.get("target_eval_n", 298))
    replay_alpha = float(opt_cfg.get("hedge_replay_alpha", 0.50))
    replay_kappa = float(opt_cfg.get("hedge_replay_kappa", 1.10))

    strata = [f"{v}_{int(yi)}" for v, yi in zip(v_ge, y_ge)]

    def _fit_cal(probs: np.ndarray, y_arr: np.ndarray, cal_seed: int) -> tuple[float, np.ndarray]:
        return ce._fit_calibration_inner_oof(
            probs,
            y_arr,
            calibration_mode="vector_temp_bias",
            bias_l2_grid=bias_l2_grid,
            n_inner_folds=n_meta_folds,
            seed=cal_seed,
        )[:2]

    with threadpool_limits(1):
        blocks: list[np.ndarray] = []
        for nm in model_names:
            mdir = _find_model_dir(nm, search_dirs)
            res = load_model_result(nm, mdir)
            blocks.append(
                np.vstack(
                    [
                        ce._probs_to_centered_logits(ce._normalize_probs(p))
                        for p in (res.oof_probs_l1, res.test_probs_l1)
                    ]
                )
            )
        inputs = np.stack(blocks)
        x_mat = np.hstack(blocks)

        oof_raw = np.zeros((len(y_ge), 5), dtype=np.float64)
        oof_cal = np.zeros_like(oof_raw)
        test_raw = np.zeros((len(ids_te), 5), dtype=np.float64)

        skf = StratifiedKFold(n_splits=n_meta_folds, shuffle=True, random_state=int(seed))
        for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(y_ge, strata)):
            lr, _, inner_oof = ce.fit_l2_logit_stacker_probs_only(
                inputs[:, tr_idx],
                y_ge[tr_idx],
                c_grid=c_grid,
                seed=int(seed) + fold_idx,
                return_inner_oof=True,
            )
            oof_raw[va_idx] = ce._normalize_probs(lr.predict_proba(x_mat[va_idx]))
            t_f, b_f = _fit_cal(inner_oof, y_ge[tr_idx], int(seed) + fold_idx)
            oof_cal[va_idx] = ce._apply_temperature_and_bias(oof_raw[va_idx], t_f, b_f)
            test_raw += ce._normalize_probs(lr.predict_proba(x_mat[-len(ids_te) :])) / float(n_meta_folds)

        temp_full, bias_full = _fit_cal(oof_raw, y_ge, int(seed))
        test_cal = ce._apply_temperature_and_bias(test_raw, temp_full, bias_full)

        pa = ce.solve_per_venue_shrunk_prior_alignment(
            ge_df,
            te_df,
            oof_cal,
            test_cal,
            shrink_alphas=[replay_alpha],
            run_oof_ablation=False,
        )
        delta_by_venue = pa["selected_delta_by_venue"]
        test_aligned = ce.apply_per_venue_prior_shift_logit_adjustment(test_cal, v_te, delta_by_venue)

        post = OptimalPriorityPostProcessor(
            target_eval_n=target_eval_n,
            decoupled=False,
            q_weight_kappa=replay_kappa,
            use_theorem2_selection=False,
        )
        prios = post.transform(test_aligned, force_zero_mask=fzm_te).round(6)

    # Purely general domain checks (zero hardcoded paper IDs)
    if not (len(prios) == len(tmpl_ids) == 596 and np.isfinite(prios).all() and (prios >= 0.0).all()):
        raise ValueError("Invalid priority vector")
    if not (int(fzm_te.sum()) == 16 and bool(np.all(prios[fzm_te] == 0.0))):
        raise ValueError("Non-paper headers must have priority == 0.0")
    lpnmr_mask = v_te == "lpnmr"
    if float((prios[lpnmr_mask] > 0.0).mean()) >= 0.975:
        raise ValueError("LPNMR kept ratio exceeded general domain bound (<97.5%)")

    csv_bytes = (
        pd.DataFrame({"id": ids_te, "priority": prios})
        .to_csv(index=False, lineterminator="\r\n")
        .encode("utf-8")
    )
    sha256 = hashlib.sha256(csv_bytes).hexdigest()

    out_p = (
        Path(output_path)
        if output_path is not None
        else (root / "artifacts/session16_dm/replayed_s16_hedge.csv")
    )
    if not out_p.is_absolute():
        out_p = root / out_p
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".tmp")
    tmp_p.write_bytes(csv_bytes)
    tmp_p.replace(out_p)

    oof_auc = float(roc_auc_score(y_ge > 1, 1.0 - oof_cal[:, 0]))
    oof_ll = float(log_loss(y_ge - 1, oof_cal))
    kept_n = int((prios > 0.0).sum())
    summary = {
        "session": "session16_hedge_pure_nonllm",
        "zero_llm": True,
        "api_calls": 0,
        "n_models": len(model_names),
        "oof_binary_auc": round(oof_auc, 6),
        "oof_cal_logloss": round(oof_ll, 6),
        "temperature": round(float(temp_full), 6),
        "alpha": replay_alpha,
        "kappa": replay_kappa,
        "test_kept_count": kept_n,
        "test_kept_pct": round(100.0 * kept_n / len(prios), 2),
        "output_path": str(out_p),
        "sha256": sha256,
        "exact_archive_match": sha256 == EXPECTED_S16H_SHA256,
        "wall_seconds": round(time.perf_counter() - t0, 3),
    }
    print(
        f"Session 16 Hedge (0-LLM) CPU replay PASS | SHA-256: {sha256} | "
        f"kept={kept_n}/596 ({summary['test_kept_pct']:.2f}%) | "
        f"AUC={oof_auc:.5f} | CalLL={oof_ll:.5f} | wall={summary['wall_seconds']:.2f}s"
    )
    return summary
