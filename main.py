"""Production single-command CLI for the CO3029 Paper Ranking Pipeline (Sessions 1–11)."""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import yaml

from scripts.build_report_pdf import build_report_pdf
from scripts.generate_session2_audit_xlsx import generate_session2_audit_workbook
from scripts.generate_session2_figures import generate_all_session2_figures
from scripts.generate_session4_audit_xlsx import generate_session4_audit_workbook
from scripts.generate_session4_figures import generate_all_session4_figures
from scripts.generate_session6_audit_xlsx import generate_session6_audit_workbook
from scripts.generate_session6_figures import generate_session6_figures
from scripts.generate_session8_audit_xlsx import generate_session8_audit_workbook
from scripts.generate_session8_figures import generate_session8_figures
from scripts.generate_session9_audit_xlsx import generate_session9_audit_workbook
from scripts.generate_session9_figures import generate_session9_figures
from scripts.generate_session10_audit_xlsx import generate_session10_audit_workbook
from scripts.generate_session10_figures import generate_session10_figures
from scripts.generate_session11_audit_xlsx import generate_session11_audit_workbook
from scripts.generate_session11_figures import generate_all_session11_figures
from src.features.pipeline import run_session1_feature_pipeline
from src.utils.config import ProjectConfig, load_config
from src.utils.doc_synchronizer import sync_all_docs
from src.utils.hardware_runtime import (
    RuntimeProfile,
    detect_hardware_profile,
    resource_monitor,
    set_global_determinism,
)


def _configure_logging(verbose: bool = True) -> logging.Logger:
    level = logging.INFO if verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    return logging.getLogger("main")


def _resolve_profile(
    profile_arg: str,
    force_cpu_flag: bool = False,
    device_arg: str = "auto",
) -> RuntimeProfile:
    if force_cpu_flag or profile_arg in ("laptop", "cpu") or device_arg == "cpu":
        return detect_hardware_profile(force_cpu=True)
    return detect_hardware_profile(force_cpu=False)


def _resolve_config(
    mode: str, config_arg: str | None, seed: int
) -> tuple[ProjectConfig, Path | None, dict[str, Any]]:
    root = Path(__file__).resolve().parent
    if config_arg is not None:
        p = Path(config_arg)
        cfg_file = p if p.is_absolute() else (root / p)
        cfg = load_config(cfg_file)
    else:
        default_yaml = "session1.yaml" if mode == "session1" else "session4.yaml"
        cand = root / "configs" / default_yaml
        if not cand.exists() and mode != "session1":
            cand = root / "configs" / "session2.yaml"
        cfg_file = cand if cand.exists() else None
        cfg = load_config(cfg_file)

    raw_yaml: dict[str, Any] = {}
    if cfg_file is not None and cfg_file.exists():
        loaded = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
        if isinstance(loaded, dict):
            raw_yaml = loaded

    if int(cfg.seed) != int(seed):
        cfg = replace(cfg, seed=int(seed))
    return cfg, cfg_file, raw_yaml


def _is_session21_dm_mode(cfg_file: Path | str | None, raw_yaml: dict[str, Any] | None = None) -> bool:
    if cfg_file is not None:
        p = Path(cfg_file)
        if "session21" in p.name.lower():
            return True
        if raw_yaml is None and p.exists():
            loaded = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            raw_yaml = loaded if isinstance(loaded, dict) else {}
    ry = raw_yaml or {}
    return bool("artifacts_s21_dir" in ry or "optimization_s21_dm" in ry or "tabicl_s21_models" in ry)


def _is_session20_fast_mode(cfg_file: Path | str | None, raw_yaml: dict[str, Any] | None = None) -> bool:
    if _is_session21_dm_mode(cfg_file, raw_yaml):
        return False
    if cfg_file is not None:
        p = Path(cfg_file)
        if "session20" in p.name.lower():
            return True
        if raw_yaml is None and p.exists():
            loaded = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            raw_yaml = loaded if isinstance(loaded, dict) else {}
    ry = raw_yaml or {}
    return bool("artifacts_s20_dir" in ry or "optimization_s20" in ry or "models_s20" in ry)


def _is_session19_dm_mode(cfg_file: Path | str | None, raw_yaml: dict[str, Any] | None = None) -> bool:
    if _is_session21_dm_mode(cfg_file, raw_yaml):
        cfg_path_str = str(cfg_file) if cfg_file is not None else "configs/session21_dm.yaml"
        return _run_session21_dm_mode(
            cfg=cfg,
            profile=profile,
            mode=args.mode,
            logger=logger,
            skip_docs=args.skip_docs,
            config_path=cfg_path_str,
        )

    if _is_session20_fast_mode(cfg_file, raw_yaml):
        return False
    if cfg_file is not None:
        p = Path(cfg_file)
        if "session19" in p.name.lower():
            return True
        if raw_yaml is None and p.exists():
            loaded = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            raw_yaml = loaded if isinstance(loaded, dict) else {}
    ry = raw_yaml or {}
    return bool("artifacts_s19_dir" in ry or "optimization_s19_dm" in ry or "dm_v12_models" in ry)


def _is_session18_dm_mode(cfg_file: Path | str | None, raw_yaml: dict[str, Any] | None = None) -> bool:
    if _is_session21_dm_mode(cfg_file, raw_yaml):
        cfg_path_str = str(cfg_file) if cfg_file is not None else "configs/session21_dm.yaml"
        return _run_session21_dm_mode(
            cfg=cfg,
            profile=profile,
            mode=args.mode,
            logger=logger,
            skip_docs=args.skip_docs,
            config_path=cfg_path_str,
        )

    if _is_session20_fast_mode(cfg_file, raw_yaml):
        cfg_path_str = str(cfg_file) if cfg_file is not None else "configs/session20_fast.yaml"
        return _run_session20_fast_mode(
            cfg=cfg,
            profile=profile,
            mode=args.mode,
            logger=logger,
            skip_docs=args.skip_docs,
            config_path=cfg_path_str,
        )

    if _is_session19_dm_mode(cfg_file, raw_yaml):
        return False
    if cfg_file is not None:
        p = Path(cfg_file)
        if "session18" in p.name.lower():
            return True
        if raw_yaml is None and p.exists():
            loaded = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            raw_yaml = loaded if isinstance(loaded, dict) else {}
    ry = raw_yaml or {}
    return bool("artifacts_s18_dir" in ry or "optimization_s18_dm" in ry or "dm_v11_features" in ry)


def _is_session17_dm_mode(cfg_file: Path | str | None, raw_yaml: dict[str, Any] | None = None) -> bool:
    if _is_session19_dm_mode(cfg_file, raw_yaml) or _is_session18_dm_mode(cfg_file, raw_yaml):
        return False
    if cfg_file is not None:
        p = Path(cfg_file)
        if "session17" in p.name.lower():
            return True
        if raw_yaml is None and p.exists():
            loaded = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            raw_yaml = loaded if isinstance(loaded, dict) else {}
    ry = raw_yaml or {}
    return bool("artifacts_s17_dir" in ry or "optimization_s17_dm" in ry or "dm_v10_features" in ry)


def _is_session16_dm_mode(cfg_file: Path | str | None, raw_yaml: dict[str, Any] | None = None) -> bool:
    if _is_session19_dm_mode(cfg_file, raw_yaml) or _is_session18_dm_mode(cfg_file, raw_yaml) or _is_session17_dm_mode(cfg_file, raw_yaml):
        return False
    if cfg_file is not None:
        p = Path(cfg_file)
        if "session16" in p.name.lower():
            return True
        if raw_yaml is None and p.exists():
            loaded = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            raw_yaml = loaded if isinstance(loaded, dict) else {}
    ry = raw_yaml or {}
    return bool("artifacts_s16_dir" in ry or "optimization_s16_dm" in ry or "dm_v9_features" in ry)


def _is_session15_dm_mode(cfg_file: Path | str | None, raw_yaml: dict[str, Any] | None = None) -> bool:
    if (
        _is_session19_dm_mode(cfg_file, raw_yaml)
        or _is_session18_dm_mode(cfg_file, raw_yaml)
        or _is_session17_dm_mode(cfg_file, raw_yaml)
        or _is_session16_dm_mode(cfg_file, raw_yaml)
    ):
        return False
    if cfg_file is not None:
        p = Path(cfg_file)
        if "session15" in p.name.lower():
            return True
        if raw_yaml is None and p.exists():
            loaded = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            raw_yaml = loaded if isinstance(loaded, dict) else {}
    ry = raw_yaml or {}
    return bool("artifacts_s15_dir" in ry or "optimization_s15_dm" in ry or "dm_v8_features" in ry)


def _is_session11_mode(cfg_file: Path | str | None, raw_yaml: dict[str, Any] | None = None) -> bool:
    if cfg_file is not None:
        p = Path(cfg_file)
        if p.name in {
            "session1.yaml",
            "session2.yaml",
            "session3.yaml",
            "session4.yaml",
            "session5.yaml",
            "session6.yaml",
            "session7.yaml",
            "session8.yaml",
            "session9.yaml",
            "session10.yaml",
        }:
            return False
        if "session11" in p.name.lower():
            return True
        if raw_yaml is None and p.exists():
            loaded = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            raw_yaml = loaded if isinstance(loaded, dict) else {}
    ry = raw_yaml or {}
    return bool(
        "artifacts_s11_dir" in ry
        or "optimization_s11" in ry
        or "finetuned_encoders_s11" in ry
        or "stage2_v6" in ry
    )


def _is_session10_mode(cfg_file: Path | str | None, raw_yaml: dict[str, Any] | None = None) -> bool:
    if _is_session11_mode(cfg_file, raw_yaml):
        return False
    if cfg_file is not None:
        p = Path(cfg_file)
        if p.name in {
            "session1.yaml",
            "session2.yaml",
            "session3.yaml",
            "session4.yaml",
            "session5.yaml",
            "session6.yaml",
            "session7.yaml",
            "session8.yaml",
            "session9.yaml",
        }:
            return False
        if "session10" in p.name.lower():
            return True
        if raw_yaml is None and p.exists():
            loaded = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            raw_yaml = loaded if isinstance(loaded, dict) else {}
    ry = raw_yaml or {}
    return bool(
        "pure_tabular_v5" in ry
        or "optimization_s10" in ry
        or "finetuned_encoders_s10" in ry
        or "artifacts_s10_dir" in ry
    )


def _is_session9_mode(cfg_file: Path | str | None, raw_yaml: dict[str, Any] | None = None) -> bool:
    if _is_session10_mode(cfg_file, raw_yaml):
        return False
    if cfg_file is not None:
        p = Path(cfg_file)
        if p.name in {
            "session1.yaml",
            "session2.yaml",
            "session3.yaml",
            "session4.yaml",
            "session5.yaml",
            "session6.yaml",
            "session7.yaml",
            "session8.yaml",
        }:
            return False
        if raw_yaml is None and p.exists():
            loaded = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            raw_yaml = loaded if isinstance(loaded, dict) else {}
    ry = raw_yaml or {}
    return bool(
        "artifacts_s9_dir" in ry or "optimization_s9" in ry or "finetuned_encoders_s9" in ry
    )


def _is_session8_mode(cfg_file: Path | None, raw_yaml: dict[str, Any]) -> bool:
    if _is_session9_mode(cfg_file, raw_yaml):
        return False
    if cfg_file is not None and cfg_file.name in {
        "session1.yaml",
        "session2.yaml",
        "session3.yaml",
        "session4.yaml",
        "session5.yaml",
        "session6.yaml",
        "session7.yaml",
    }:
        return False
    return bool("artifacts_s8_dir" in raw_yaml or "optimization_s8" in raw_yaml)


def _is_session6_mode(cfg_file: Path | None, raw_yaml: dict[str, Any]) -> bool:
    if _is_session8_mode(cfg_file, raw_yaml):
        return False
    if cfg_file is not None and cfg_file.name in {
        "session1.yaml",
        "session2.yaml",
        "session3.yaml",
        "session4.yaml",
        "session5.yaml",
    }:
        return False
    return bool("artifacts_s6_dir" in raw_yaml or "optimization_s6" in raw_yaml)


def _is_session4_mode(cfg_file: Path | None, raw_yaml: dict[str, Any]) -> bool:
    if cfg_file is not None and cfg_file.name in {"session1.yaml", "session2.yaml", "session3.yaml"}:
        return False
    if _is_session8_mode(cfg_file, raw_yaml) or _is_session6_mode(cfg_file, raw_yaml):
        return False
    return bool("artifacts_s4_dir" in raw_yaml or "optimization_s4" in raw_yaml)


def _print_hardware_banner(profile: RuntimeProfile, seed: int, mode: str) -> None:
    print(f"=== Paper Ranking Pipeline | mode={mode} | seed={seed} ===")
    print(
        f"profile={profile.profile_name} | os={profile.os_name} | "
        f"cores={profile.physical_cores}/{profile.logical_cores} | "
        f"ram={profile.available_ram_gb:.2f}/{profile.total_ram_gb:.2f} GB | "
        f"device={profile.device} ({profile.gpu_name}, {profile.gpu_vram_gb:.2f} GB) | "
        f"n_jobs={profile.n_jobs} | mem_budget={profile.memory_budget_gb:.2f} GB"
    )


def _ensure_session1_cache(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    logger: logging.Logger,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    s1_dir = cfg.project_root / "artifacts" / "session1"
    required = [
        s1_dir / "train_clean.parquet",
        s1_dir / "test_clean.parquet",
        s1_dir / "doi_forensics_train.parquet",
        s1_dir / "doi_forensics_test.parquet",
        s1_dir / "X_train_dense.parquet",
        s1_dir / "X_test_dense.parquet",
        s1_dir / "X_train_sparse.npz",
        s1_dir / "X_test_sparse.npz",
        s1_dir / "session1_summary.json",
    ]
    if not force_rebuild and all(p.exists() for p in required):
        logger.info("Verified Session 1 feature cache in %s", s1_dir)
        return {"summary": json.loads((s1_dir / "session1_summary.json").read_text(encoding="utf-8"))}

    logger.info("Building Session 1 feature cache in %s ...", s1_dir)
    return run_session1_feature_pipeline(cfg=cfg, profile=profile, logger=logger)


def _run_session1_mode(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    logger: logging.Logger,
    skip_docs: bool,
) -> int:
    out = run_session1_feature_pipeline(cfg=cfg, profile=profile, logger=logger)
    summary = out["summary"]
    ablation_df = out["ablation_df"]
    layer2_df = out["layer2_df"]

    cols_show = [
        "feature_name",
        "n_features",
        "mean_298",
        "std_298",
        "p10_298",
        "mean_Q",
        "mean_R",
        "mean_kept_pct",
        "binary_auc",
        "spearman_rho",
        "oof_logloss_cal",
    ]
    print("\n=== Layer 1 (5x5 Repeated StratifiedGroupKFold) Pillar Ablation ===")
    print(ablation_df[cols_show].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== Layer 2 (Author-GroupKFold, 0% First/Last Author Overlap) ===")
    print(layer2_df[cols_show].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    oracle = summary["oracle_ceiling"]
    print(
        f"\nOracle Keep-All={oracle['keep_all_mean_298']:.4f} | "
        f"Oracle Cut={oracle['oracle_mean_298']:.4f}"
    )

    if not skip_docs:
        sync_all_docs(cfg=cfg, summary=summary, profile=profile)

    required_files = [
        Path(p)
        for p in summary["artifacts"].values()
        if str(p) != summary["artifacts"]["artifacts_dir"]
    ]
    missing = [str(p) for p in required_files if not p.exists()]
    if missing:
        raise RuntimeError(f"Missing expected artifact files: {missing}")

    print(
        f"\nSession 1 complete in {summary['resources']['total_wall_seconds']:.2f}s | "
        f"peak RSS={summary['resources']['peak_rss_mb']:.1f} MB | "
        f"artifacts={cfg.artifacts_dir}"
    )
    return 0


def _resolve_callable(module_path: str, candidate_names: tuple[str, ...]) -> Callable[..., Any]:
    mod = importlib.import_module(module_path)
    for attr in candidate_names:
        fn = getattr(mod, attr, None)
        if callable(fn):
            return fn
    raise AttributeError(f"None of {candidate_names} found in {module_path}")


def _train_all_7_families_session2(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    logger: logging.Logger,
    force_rebuild_cache: bool = False,
) -> list[Any]:
    from src.features.nested_oof_cache import build_or_load_nested_oof_cache
    from src.models import xgb_models
    from src.models.bagging_models import train_bagging_models
    from src.models.base import load_session2_settings
    from src.models.catboost_models import run_catboost_models
    from src.models.graph_lp_model import train_graph_lp_model
    from src.models.lgbm_models import run_lgbm_models
    from src.models.neural_kernel_models import train_neural_kernel_models
    from src.models.sparse_linear import run_sparse_linear_models

    s2 = load_session2_settings(cfg)
    models_dir = Path(s2["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    w_lt713 = float(s2["w_lt713"])
    dup_weight = float(s2["dup_weight"])

    with resource_monitor("nested_oof_cache", logger=logger):
        cache_l1 = build_or_load_nested_oof_cache(
            cfg, profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer1", force_rebuild=force_rebuild_cache
        )
        cache_l2 = build_or_load_nested_oof_cache(
            cfg, profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer2", force_rebuild=force_rebuild_cache
        )

    all_results: list[Any] = []
    all_results.extend(run_sparse_linear_models(cfg, profile, out_dir=models_dir))
    all_results.extend(run_catboost_models(cfg, profile, cache_l1=cache_l1, cache_l2=cache_l2, out_dir=models_dir))
    all_results.extend(run_lgbm_models(cfg, profile, cache_l1=cache_l1, cache_l2=cache_l2, out_dir=models_dir))
    xgb_fn = getattr(xgb_models, "run_xgb_models", None) or getattr(xgb_models, "train_xgb_models")
    all_results.extend(xgb_fn(cfg, profile, cache_l1=cache_l1, cache_l2=cache_l2, out_dir=models_dir))
    all_results.extend(train_neural_kernel_models(cfg, profile, cache_l1, cache_l2, out_dir=models_dir))
    all_results.extend(train_bagging_models(cfg, profile, cache_l1, cache_l2, out_dir=models_dir))
    all_results.extend(train_graph_lp_model(cfg, profile, cache_l1=cache_l1, cache_l2=cache_l2, out_dir=models_dir))
    return all_results


def _train_all_8_families_session4(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    logger: logging.Logger,
    s4_settings: dict[str, Any],
    force_rebuild_cache: bool = False,
) -> list[Any]:
    from src.features.nested_oof_cache import build_or_load_session3_nested_oof_cache

    models_dir = Path(s4_settings.get("models_s4_dir", s4_settings.get("models_dir", cfg.project_root / "artifacts" / "session4" / "models")))
    models_dir.mkdir(parents=True, exist_ok=True)
    w_lt713 = float(s4_settings.get("w_lt713", 0.75))
    dup_weight = float(s4_settings.get("dup_weight", 0.5))

    with resource_monitor("session3_nested_oof_cache", logger=logger):
        cache_l1 = build_or_load_session3_nested_oof_cache(
            cfg, profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer1", force_rebuild=force_rebuild_cache
        )
        cache_l2 = build_or_load_session3_nested_oof_cache(
            cfg, profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer2", force_rebuild=force_rebuild_cache
        )

    all_results: list[Any] = []
    runners: list[tuple[str, tuple[str, ...], dict[str, Any]]] = [
        (
            "src.models.finetuned_encoder",
            ("run_session4_finetuned_encoder", "train_session4_finetuned_encoder", "run_finetuned_encoder"),
            {"cfg": cfg, "profile": profile, "cache_l1": cache_l1, "cache_l2": cache_l2, "out_dir": models_dir},
        ),
        (
            "src.models.embedding_learners",
            ("run_session4_embedding_learners", "train_session4_embedding_learners", "run_embedding_learners"),
            {"cfg": cfg, "profile": profile, "cache_l1": cache_l1, "cache_l2": cache_l2, "out_dir": models_dir},
        ),
        (
            "src.models.sparse_linear",
            ("run_session4_sparse_v2_models",),
            {"cfg": cfg, "profile": profile, "cache_l1": cache_l1, "cache_l2": cache_l2, "out_dir": models_dir},
        ),
        (
            "src.models.catboost_models",
            ("run_session4_catboost_v2_models",),
            {"cfg": cfg, "profile": profile, "cache_l1": cache_l1, "cache_l2": cache_l2, "out_dir": models_dir},
        ),
        (
            "src.models.lgbm_models",
            ("run_session4_lgbm_v2_models",),
            {"cfg": cfg, "profile": profile, "cache_l1": cache_l1, "cache_l2": cache_l2, "out_dir": models_dir},
        ),
        (
            "src.models.xgb_models",
            ("run_session4_xgb_v2_models",),
            {"cfg": cfg, "profile": profile, "cache_l1": cache_l1, "cache_l2": cache_l2, "out_dir": models_dir},
        ),
        (
            "src.models.graph_lp_model",
            ("run_session4_graph_lp_v2_model",),
            {"cfg": cfg, "profile": profile, "cache_l1": cache_l1, "cache_l2": cache_l2, "out_dir": models_dir},
        ),
        (
            "src.models.bagging_models",
            ("run_session4_bagging_v2_models",),
            {"cfg": cfg, "profile": profile, "cache_l1": cache_l1, "cache_l2": cache_l2, "out_dir": models_dir},
        ),
    ]

    for mod_path, fn_names, kwargs in runners:
        fn = _resolve_callable(mod_path, fn_names)
        with resource_monitor(f"train_{mod_path.split('.')[-1]}", logger=logger):
            res = fn(**kwargs)
            if isinstance(res, list):
                all_results.extend(res)
            elif res is not None:
                all_results.append(res)

    return all_results


def _run_session2_report_generation(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    logger: logging.Logger,
    skip_docs: bool = False,
) -> dict[str, Any]:
    s2_dir = cfg.project_root / "artifacts" / "session2"
    ens_path = s2_dir / "ensemble_summary.json"
    summary_payload: dict[str, Any] = {"session": "session2_ensemble_and_report"}
    if ens_path.exists():
        summary_payload["ensemble"] = json.loads(ens_path.read_text(encoding="utf-8"))

    with resource_monitor("generate_figures", logger=logger):
        fig_paths = generate_all_session2_figures(cfg=cfg)
        logger.info("Generated %d Session 2 figures.", len(fig_paths))

    with resource_monitor("generate_audit_xlsx", logger=logger):
        xlsx_path, xlsx_info = generate_session2_audit_workbook(cfg=cfg, recalculate=True)
        logger.info("Generated %s (formulas=%s, errors=%s)", xlsx_path, xlsx_info.get("formula_count"), xlsx_info.get("error_count"))

    pdf_info: dict[str, Any] = {}
    report_md = cfg.project_root / "reports" / "REPORT.md"
    if report_md.exists():
        with resource_monitor("build_report_pdf", logger=logger):
            pdf_info = build_report_pdf(md_path=report_md, pdf_path=cfg.project_root / "reports" / "REPORT.pdf")
            logger.info("Built REPORT.pdf (%s pages, %s chars)", pdf_info.get("num_pages"), pdf_info.get("total_chars"))

    if not skip_docs:
        sync_all_docs(cfg=cfg, summary=summary_payload, profile=profile)

    return {"figures": [str(p) for p in fig_paths], "xlsx": xlsx_info, "pdf": pdf_info}


def _run_session4_report_generation(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    logger: logging.Logger,
    skip_docs: bool = False,
) -> dict[str, Any]:
    s4_dir = cfg.project_root / "artifacts" / "session4"
    ens_path = s4_dir / "ensemble_summary.json"
    summary_payload: dict[str, Any] = {"session": "session4_ensemble_and_report"}
    if ens_path.exists():
        summary_payload["ensemble"] = json.loads(ens_path.read_text(encoding="utf-8"))

    with resource_monitor("generate_session4_figures", logger=logger):
        fig_paths = generate_all_session4_figures(cfg=cfg)
        logger.info("Generated %d Session 4 figures.", len(fig_paths))

    with resource_monitor("generate_session4_audit_xlsx", logger=logger):
        xlsx_path, xlsx_info = generate_session4_audit_workbook(cfg=cfg, recalculate=True)
        logger.info(
            "Generated %s (formulas=%s, errors=%s, none=%s)",
            xlsx_path,
            xlsx_info.get("formula_count"),
            xlsx_info.get("error_count"),
            xlsx_info.get("none_cached_count"),
        )

    pdf_info: dict[str, Any] = {}
    report_md = cfg.project_root / "reports" / "REPORT.md"
    if report_md.exists():
        with resource_monitor("build_report_pdf", logger=logger):
            pdf_info = build_report_pdf(md_path=report_md, pdf_path=cfg.project_root / "reports" / "REPORT.pdf")
            logger.info("Built REPORT.pdf (%s pages, %s chars)", pdf_info.get("num_pages"), pdf_info.get("total_chars"))
    else:
        logger.warning("Skipping REPORT.pdf build because %s does not exist.", report_md)

    if not skip_docs:
        sync_all_docs(cfg=cfg, summary=summary_payload, profile=profile)

    return {"figures": [str(p) for p in fig_paths], "xlsx": xlsx_info, "pdf": pdf_info}


def _run_session6_train(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    logger: logging.Logger,
    config_path: str | Path,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    from src.models.catboost_models import run_session6_catboost_v3_models
    from src.models.embedding_learners import run_session6_dual_view_embedding_learner
    from src.models.graph_lp_model import run_session6_graph_lp_v3_model
    from src.models.harmonic_dcg_net import run_session6_harmonic_dcg_net
    from src.models.lgbm_models import run_session6_lgbm_v3_models
    from src.models.sparse_linear import run_session6_sparse_v3_models
    from src.models.xgb_models import run_session6_xgb_v3_models
    from src.optimization.iterative_search import run_session6_optimization_loop

    _ensure_session1_cache(cfg, profile, logger, force_rebuild=force_rebuild)

    with resource_monitor("session6_wp1_lgbm_v3", logger=logger):
        run_session6_lgbm_v3_models(
            cfg=cfg, profile=profile, config_path=config_path, force_rebuild=force_rebuild
        )
    with resource_monitor("session6_wp1_xgb_v3", logger=logger):
        run_session6_xgb_v3_models(
            cfg=cfg, profile=profile, config_path=config_path, force_rebuild=force_rebuild
        )
    with resource_monitor("session6_wp1_catboost_v3", logger=logger):
        run_session6_catboost_v3_models(
            cfg=cfg, profile=profile, config_path=config_path, force_rebuild=force_rebuild
        )

    with resource_monitor("session6_wp2_harmonic_dcg_net", logger=logger):
        run_session6_harmonic_dcg_net(
            cfg=cfg, profile=profile, config_path=config_path, force_rebuild=force_rebuild
        )
    with resource_monitor("session6_wp2_sparse_v3", logger=logger):
        run_session6_sparse_v3_models(cfg=cfg, profile=profile, config_path=config_path)
    with resource_monitor("session6_wp2_graph_lp_v3", logger=logger):
        run_session6_graph_lp_v3_model(cfg=cfg, profile=profile, config_path=config_path)
    with resource_monitor("session6_wp2_dual_view_emb", logger=logger):
        run_session6_dual_view_embedding_learner(cfg=cfg, profile=profile, config_path=config_path)

    with resource_monitor("session6_wp3_optimization_train", logger=logger):
        summary = run_session6_optimization_loop(
            cfg=cfg, profile=profile, config_path=config_path, eval_only=False
        )
    return summary


def _run_session6_evaluate(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    logger: logging.Logger,
    config_path: str | Path,
) -> dict[str, Any]:
    from src.optimization.iterative_search import run_session6_optimization_loop

    _ensure_session1_cache(cfg, profile, logger, force_rebuild=False)
    with resource_monitor("session6_wp3_evaluate_only", logger=logger):
        return run_session6_optimization_loop(
            cfg=cfg, profile=profile, config_path=config_path, eval_only=True
        )


def _run_session6_report_generation(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    logger: logging.Logger,
    config_path: str | Path,
    skip_docs: bool = False,
) -> dict[str, Any]:
    s6_dir = cfg.project_root / "artifacts" / "session6"
    ens_path = s6_dir / "ensemble_summary.json"
    summary_payload: dict[str, Any] = {"session": "session6_ensemble_and_report"}
    if ens_path.exists():
        summary_payload["ensemble"] = json.loads(ens_path.read_text(encoding="utf-8"))

    with resource_monitor("generate_session6_figures", logger=logger):
        fig_paths = generate_session6_figures(cfg=cfg, config_path=config_path)
        logger.info("Generated %d Session 6 figures.", len(fig_paths))

    with resource_monitor("generate_session6_audit_xlsx", logger=logger):
        xlsx_path, xlsx_info = generate_session6_audit_workbook(
            cfg=cfg, config_path=config_path, recalculate=True
        )
        logger.info(
            "Generated %s (formulas=%s, errors=%s, none=%s)",
            xlsx_path,
            xlsx_info.get("formula_count"),
            xlsx_info.get("error_count"),
            xlsx_info.get("none_cached_count"),
        )

    pdf_info: dict[str, Any] = {}
    report_md = cfg.project_root / "reports" / "REPORT.md"
    if report_md.exists():
        with resource_monitor("build_report_pdf", logger=logger):
            pdf_info = build_report_pdf(
                md_path=report_md, pdf_path=cfg.project_root / "reports" / "REPORT.pdf"
            )
            logger.info(
                "Built REPORT.pdf (%s pages, %s chars)",
                pdf_info.get("num_pages"),
                pdf_info.get("total_chars"),
            )
    else:
        logger.warning("Skipping REPORT.pdf build because %s does not exist.", report_md)

    if not skip_docs:
        sync_all_docs(cfg=cfg, summary=summary_payload, profile=profile)

    return {"figures": [str(p) for p in fig_paths], "xlsx": xlsx_info, "pdf": pdf_info}


_SESSION8_WP12_MODELS: tuple[str, ...] = (
    "lgbm_v4_ordinal_full2494",
    "lgbm_v4_hurdle_full2494",
    "lgbm_v4_residual_bc",
    "xgb_v4_ordinal_full2494",
    "xgb_v4_multiclass_full2494",
    "catboost_v4_ordinal_full2494",
    "catboost_v4_multiclass_full2494",
    "venue_specialist_routed_v4",
    "harmonic_dcg_net_v4",
    "graph_lp_v4_6layer",
    "sparse_v4_ordinal_logreg",
    "sparse_v4_ridge_nbsvm",
)


def _run_session8_report_generation(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    logger: logging.Logger,
    config_path: str | Path,
    skip_docs: bool = False,
    compile_pdf: bool = True,
) -> dict[str, Any]:
    s8_dir = cfg.project_root / "artifacts" / "session8"
    ens_path = s8_dir / "ensemble_summary.json"
    summary_payload: dict[str, Any] = {"session": "session8_ensemble_and_report"}
    if ens_path.exists():
        summary_payload["ensemble"] = json.loads(ens_path.read_text(encoding="utf-8"))

    with resource_monitor("generate_session8_figures", logger=logger):
        fig_paths = generate_session8_figures(cfg=cfg, config_path=config_path)
        logger.info("Generated %d Session 8 figures.", len(fig_paths))

    with resource_monitor("generate_session8_audit_xlsx", logger=logger):
        xlsx_path, xlsx_info = generate_session8_audit_workbook(
            cfg=cfg, config_path=config_path, recalculate=True
        )
        logger.info(
            "Generated %s (formulas=%s, errors=%s, none=%s)",
            xlsx_path,
            xlsx_info.get("formula_count"),
            xlsx_info.get("error_count"),
            xlsx_info.get("none_cached_count"),
        )

    pdf_info: dict[str, Any] = {}
    if compile_pdf:
        report_md = cfg.project_root / "reports" / "REPORT.md"
        if report_md.exists():
            with resource_monitor("build_report_pdf", logger=logger):
                pdf_info = build_report_pdf(
                    md_path=report_md, pdf_path=cfg.project_root / "reports" / "REPORT.pdf"
                )
                logger.info(
                    "Built REPORT.pdf (%s pages, %s chars)",
                    pdf_info.get("num_pages"),
                    pdf_info.get("total_chars"),
                )
        else:
            logger.warning("Skipping REPORT.pdf build because %s does not exist.", report_md)

    if not skip_docs:
        sync_all_docs(cfg=cfg, summary=summary_payload, profile=profile)

    return {"figures": [str(p) for p in fig_paths], "xlsx": xlsx_info, "pdf": pdf_info}


def _run_session8_mode(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    mode: str,
    logger: logging.Logger,
    skip_docs: bool,
    config_path: str | Path,
    force_rebuild: bool = False,
) -> int:
    from src.features.stage2_full2494_bridge import (
        build_or_load_stage2_full2494_cache,
        load_session8_settings,
    )
    from src.models.base import load_model_result
    from src.models.catboost_models import run_session8_catboost_v4_models
    from src.models.graph_lp_model import run_session8_graph_lp_v4_model
    from src.models.harmonic_dcg_net import run_session8_harmonic_dcg_net_v4
    from src.models.lgbm_models import run_session8_lgbm_v4_models
    from src.models.sparse_linear import run_session8_sparse_v4_models
    from src.models.venue_specialists import run_session8_venue_specialists
    from src.models.xgb_models import run_session8_xgb_v4_models
    from src.optimization.iterative_search import run_session8_optimization_loop

    if mode == "report":
        _run_session8_report_generation(
            cfg=cfg,
            profile=profile,
            logger=logger,
            config_path=config_path,
            skip_docs=skip_docs,
            compile_pdf=True,
        )
        return 0

    _ensure_session1_cache(cfg, profile, logger, force_rebuild=force_rebuild)

    if mode == "evaluate":
        with resource_monitor("session8_wp3_evaluate_only", logger=logger):
            summary = run_session8_optimization_loop(
                cfg=cfg, profile=profile, config_path=config_path, eval_only=True
            )
        print(
            f"Session 8 Evaluate complete | "
            f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
            f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
            f"l2={summary['layer2_ensemble']['mean_298']:.5f} | "
            f"test_kept={summary['anti_drift_primary']['test_kept_pct']:.2f}% | "
            f"hedge_kept={summary['anti_drift_hedge']['test_kept_pct']:.2f}% | "
            f"cal_src={summary['calibration_source']}"
        )
        return 0

    # --mode train / full
    s8 = load_session8_settings(cfg, config_path=config_path)
    models_s8_dir = Path(s8["models_s8_dir"])
    with resource_monitor("session8_stage2_full2494_bridge", logger=logger):
        build_or_load_stage2_full2494_cache(
            cfg=cfg, profile=profile, layer="layer1", config_path=config_path, force_rebuild=force_rebuild
        )
        build_or_load_stage2_full2494_cache(
            cfg=cfg, profile=profile, layer="layer2", config_path=config_path, force_rebuild=force_rebuild
        )

    cached_ok = all(
        (models_s8_dir / f"{m}.json").exists() and (models_s8_dir / f"{m}.npz").exists()
        for m in _SESSION8_WP12_MODELS
    )
    if (not force_rebuild) and (not profile.use_gpu) and cached_ok:
        logger.info("CPU/Laptop profile: reloading all %d cached Session 8 models from %s", len(_SESSION8_WP12_MODELS), models_s8_dir)
        for m in _SESSION8_WP12_MODELS:
            load_model_result(m, models_s8_dir)
    else:
        with resource_monitor("session8_wp1_lgbm_v4", logger=logger):
            run_session8_lgbm_v4_models(cfg=cfg, profile=profile, config_path=config_path, force_rebuild=force_rebuild)
        with resource_monitor("session8_wp1_xgb_v4", logger=logger):
            run_session8_xgb_v4_models(cfg=cfg, profile=profile, config_path=config_path, force_rebuild=force_rebuild)
        with resource_monitor("session8_wp1_catboost_v4", logger=logger):
            run_session8_catboost_v4_models(cfg=cfg, profile=profile, config_path=config_path, force_rebuild=force_rebuild)
        with resource_monitor("session8_wp2_venue_specialists_v4", logger=logger):
            run_session8_venue_specialists(cfg=cfg, profile=profile, config_path=config_path, force_rebuild=force_rebuild)
        with resource_monitor("session8_wp2_harmonic_dcg_net_v4", logger=logger):
            run_session8_harmonic_dcg_net_v4(cfg=cfg, profile=profile, config_path=config_path, force_rebuild=force_rebuild)
        with resource_monitor("session8_wp2_graph_lp_v4", logger=logger):
            run_session8_graph_lp_v4_model(cfg=cfg, profile=profile, config_path=config_path, force_rebuild=force_rebuild)
        with resource_monitor("session8_wp2_sparse_v4", logger=logger):
            run_session8_sparse_v4_models(cfg=cfg, profile=profile, config_path=config_path, force_rebuild=force_rebuild)

    with resource_monitor("session8_wp3_optimization_train", logger=logger):
        summary = run_session8_optimization_loop(
            cfg=cfg, profile=profile, config_path=config_path, eval_only=False
        )
    print(
        f"Session 8 {mode.capitalize()} complete | "
        f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
        f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
        f"l2={summary['layer2_ensemble']['mean_298']:.5f} | "
        f"test_kept={summary['anti_drift_primary']['test_kept_pct']:.2f}% | "
        f"cal_src={summary['calibration_source']}"
    )
    _run_session8_report_generation(
        cfg=cfg,
        profile=profile,
        logger=logger,
        config_path=config_path,
        skip_docs=skip_docs,
        compile_pdf=(mode == "full"),
    )
    return 0


def _run_session9_report_generation(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    logger: logging.Logger,
    config_path: str | Path,
    skip_docs: bool = False,
    compile_pdf: bool = True,
) -> dict[str, Any]:
    from src.optimization.caruana_ensemble import load_session9_settings

    s9_settings = load_session9_settings(cfg, config_path=config_path)
    s9_dir = Path(s9_settings["artifacts_s9_dir"])
    ens_path = s9_dir / "ensemble_summary.json"
    summary_payload: dict[str, Any] = {"session": "session9_ensemble_and_report"}
    if ens_path.exists():
        summary_payload["ensemble"] = json.loads(ens_path.read_text(encoding="utf-8"))

    with resource_monitor("generate_session9_figures", logger=logger):
        fig_paths = generate_session9_figures(cfg=cfg, config_path=config_path)
        logger.info("Generated %d Session 9 figures.", len(fig_paths))

    with resource_monitor("generate_session9_audit_xlsx", logger=logger):
        xlsx_path, xlsx_info = generate_session9_audit_workbook(
            cfg=cfg, config_path=config_path, recalculate=True
        )
        logger.info(
            "Generated %s (formulas=%s, errors=%s, none=%s)",
            xlsx_path,
            xlsx_info.get("formula_count"),
            xlsx_info.get("error_count"),
            xlsx_info.get("none_cached_count"),
        )

    pdf_info: dict[str, Any] = {}
    if compile_pdf:
        report_md = cfg.project_root / "reports" / "REPORT.md"
        if report_md.exists():
            with resource_monitor("build_report_pdf", logger=logger):
                pdf_info = build_report_pdf(
                    md_path=report_md, pdf_path=cfg.project_root / "reports" / "REPORT.pdf"
                )
                logger.info(
                    "Built REPORT.pdf (%s pages, %s chars)",
                    pdf_info.get("num_pages"),
                    pdf_info.get("total_chars"),
                )
        else:
            logger.warning("Skipping REPORT.pdf build because %s does not exist.", report_md)

    if not skip_docs:
        sync_profile = profile if isinstance(profile, RuntimeProfile) else detect_hardware_profile()
        sync_all_docs(cfg=cfg, summary=summary_payload, profile=sync_profile)

    return {"figures": [str(p) for p in fig_paths], "xlsx": xlsx_info, "pdf": pdf_info}


def _run_session9_mode(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    mode: str,
    logger: logging.Logger,
    skip_docs: bool,
    config_path: str | Path,
    force_rebuild: bool = False,
) -> int:
    from src.models.deberta_encoders import train_or_load_session9_all_encoders
    from src.optimization.caruana_ensemble import (
        load_session9_settings,
        run_session9_caruana_pipeline,
    )

    s9_settings = load_session9_settings(cfg, config_path=config_path)
    s9_dir = Path(s9_settings["artifacts_s9_dir"])

    if mode == "report":
        with resource_monitor("session9_stage1_encoders_verify", logger=logger):
            train_or_load_session9_all_encoders(
                cfg=cfg,
                profile=profile,
                config_path=config_path,
                force_rebuild=False,
                skip_existing_on_gpu=True,
            )
        eval_only_flag = (s9_dir / "optimization_log.json").exists()
        with resource_monitor("session9_caruana_pipeline", logger=logger):
            summary = run_session9_caruana_pipeline(
                cfg=cfg,
                profile=profile,
                config_path=config_path,
                eval_only=eval_only_flag,
            )
        print(
            f"Session 9 Report pipeline complete | "
            f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
            f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
            f"l2={summary['layer2_ensemble']['mean_298']:.5f} | "
            f"cal_ll={summary['nested_primary']['logloss_cal']:.5f} | "
            f"gate_passed={summary['gate_passed']} | "
            f"delta_test_align={summary['delta_test_align']:.5f}"
        )
        _run_session9_report_generation(
            cfg=cfg,
            profile=profile,
            logger=logger,
            config_path=config_path,
            skip_docs=skip_docs,
            compile_pdf=True,
        )
        return 0

    _ensure_session1_cache(cfg, profile, logger, force_rebuild=force_rebuild)

    if mode == "evaluate":
        with resource_monitor("session9_stage1_encoders_load", logger=logger):
            train_or_load_session9_all_encoders(
                cfg=cfg,
                profile=profile,
                config_path=config_path,
                force_rebuild=False,
                skip_existing_on_gpu=True,
            )
        with resource_monitor("session9_caruana_evaluate_only", logger=logger):
            summary = run_session9_caruana_pipeline(
                cfg=cfg, profile=profile, config_path=config_path, eval_only=True
            )
        print(
            f"Session 9 Evaluate complete | "
            f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
            f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
            f"l2={summary['layer2_ensemble']['mean_298']:.5f} | "
            f"cal_ll={summary['nested_primary']['logloss_cal']:.5f} | "
            f"test_kept={summary['forensic_primary']['test_kept_pct']:.2f}% | "
            f"hedge_kept={summary['forensic_hedge']['test_kept_pct']:.2f}% | "
            f"cal_src={summary['calibration_source']}"
        )
        return 0

    # --mode train / full
    with resource_monitor("session9_stage1_encoders", logger=logger):
        train_or_load_session9_all_encoders(
            cfg=cfg,
            profile=profile,
            config_path=config_path,
            force_rebuild=force_rebuild,
            skip_existing_on_gpu=not force_rebuild,
        )

    with resource_monitor("session9_caruana_train", logger=logger):
        summary = run_session9_caruana_pipeline(
            cfg=cfg, profile=profile, config_path=config_path, eval_only=False
        )
    print(
        f"Session 9 {mode.capitalize()} complete | "
        f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
        f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
        f"l2={summary['layer2_ensemble']['mean_298']:.5f} | "
        f"cal_ll={summary['nested_primary']['logloss_cal']:.5f} | "
        f"gate_passed={summary['gate_passed']} | "
        f"cal_src={summary['calibration_source']}"
    )
    _run_session9_report_generation(
        cfg=cfg,
        profile=profile,
        logger=logger,
        config_path=config_path,
        skip_docs=skip_docs,
        compile_pdf=(mode == "full"),
    )
    return 0


def _run_session10_report_generation(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    logger: logging.Logger,
    config_path: str | Path,
    skip_docs: bool = False,
    compile_pdf: bool = True,
) -> dict[str, Any]:
    from src.optimization.caruana_ensemble import load_session10_settings

    s10_settings = load_session10_settings(cfg, config_path=config_path)
    s10_dir = Path(s10_settings["artifacts_s10_dir"])
    ens_path = s10_dir / "ensemble_summary.json"
    summary_payload: dict[str, Any] = {"session": "session10_direction_b_ceiling"}
    if ens_path.exists():
        summary_payload["ensemble"] = json.loads(ens_path.read_text(encoding="utf-8"))

    with resource_monitor("generate_session10_figures", logger=logger):
        fig_paths = generate_session10_figures(cfg=cfg, config_path=config_path)
        logger.info("Generated %d Session 10 figures.", len(fig_paths))

    with resource_monitor("generate_session10_audit_xlsx", logger=logger):
        xlsx_path, xlsx_info = generate_session10_audit_workbook(
            cfg=cfg, config_path=config_path, recalculate=True
        )
        logger.info(
            "Generated %s (formulas=%s, errors=%s, none=%s)",
            xlsx_path,
            xlsx_info.get("formula_count"),
            xlsx_info.get("error_count"),
            xlsx_info.get("none_cached_count"),
        )

    pdf_info: dict[str, Any] = {}
    if compile_pdf:
        report_md = cfg.project_root / "reports" / "REPORT.md"
        if report_md.exists():
            with resource_monitor("build_report_pdf", logger=logger):
                pdf_info = build_report_pdf(
                    md_path=report_md, pdf_path=cfg.project_root / "reports" / "REPORT.pdf"
                )
                logger.info(
                    "Built REPORT.pdf (%s pages, %s chars)",
                    pdf_info.get("num_pages"),
                    pdf_info.get("total_chars"),
                )
        else:
            logger.warning("Skipping REPORT.pdf build because %s does not exist.", report_md)

    if not skip_docs:
        sync_profile = profile if isinstance(profile, RuntimeProfile) else detect_hardware_profile()
        sync_all_docs(cfg=cfg, summary=summary_payload, profile=sync_profile)

    return {"figures": [str(p) for p in fig_paths], "xlsx": xlsx_info, "pdf": pdf_info}


def _run_session10_mode(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    mode: str,
    logger: logging.Logger,
    skip_docs: bool,
    config_path: str | Path,
    force_rebuild: bool = False,
) -> int:
    from src.models.deberta_encoders import train_or_load_session10_all_encoders
    from src.models.pure_tabular_v5_models import run_session10_pure_tabular_v5_models
    from src.optimization.caruana_ensemble import (
        load_session10_settings,
        run_session10_caruana_pipeline,
    )

    s10_settings = load_session10_settings(cfg, config_path=config_path)
    s10_dir = Path(s10_settings["artifacts_s10_dir"])

    if mode == "report":
        with resource_monitor("session10_wp1_pure_tabular_v5_verify", logger=logger):
            run_session10_pure_tabular_v5_models(
                cfg=cfg,
                profile=profile,
                config_path=config_path,
                force_rebuild=False,
                skip_existing=True,
            )
        with resource_monitor("session10_wp2_encoders_verify", logger=logger):
            train_or_load_session10_all_encoders(
                cfg=cfg,
                profile=profile,
                config_path=config_path,
                force_rebuild=False,
                skip_existing_on_gpu=True,
            )
        eval_only_flag = (s10_dir / "optimization_log.json").exists()
        with resource_monitor("session10_caruana_pipeline", logger=logger):
            summary = run_session10_caruana_pipeline(
                cfg=cfg,
                profile=profile,
                config_path=config_path,
                eval_only=eval_only_flag,
            )
        print(
            f"Session 10 Report pipeline complete | "
            f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
            f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
            f"l2={summary['layer2_ensemble']['mean_298']:.5f} | "
            f"cal_ll={summary['nested_primary']['logloss_cal']:.5f} | "
            f"gate_passed={summary['gate_passed']} | "
            f"alpha*={summary['selected_alpha']:.2f} | "
            f"delta_test_align={summary['delta_test_align']:.5f}"
        )
        _run_session10_report_generation(
            cfg=cfg,
            profile=profile,
            logger=logger,
            config_path=config_path,
            skip_docs=skip_docs,
            compile_pdf=True,
        )
        return 0

    _ensure_session1_cache(cfg, profile, logger, force_rebuild=force_rebuild)

    if mode == "evaluate":
        with resource_monitor("session10_wp1_pure_tabular_v5_load", logger=logger):
            run_session10_pure_tabular_v5_models(
                cfg=cfg,
                profile=profile,
                config_path=config_path,
                force_rebuild=False,
                skip_existing=True,
            )
        with resource_monitor("session10_wp2_encoders_load", logger=logger):
            train_or_load_session10_all_encoders(
                cfg=cfg,
                profile=profile,
                config_path=config_path,
                force_rebuild=False,
                skip_existing_on_gpu=True,
            )
        with resource_monitor("session10_caruana_evaluate_only", logger=logger):
            summary = run_session10_caruana_pipeline(
                cfg=cfg, profile=profile, config_path=config_path, eval_only=True
            )
        print(
            f"Session 10 Evaluate complete | "
            f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
            f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
            f"l2={summary['layer2_ensemble']['mean_298']:.5f} | "
            f"cal_ll={summary['nested_primary']['logloss_cal']:.5f} | "
            f"test_kept={summary['forensic_primary']['test_kept_pct']:.2f}% | "
            f"hedge_kept={summary['forensic_hedge']['test_kept_pct']:.2f}% | "
            f"alpha*={summary['selected_alpha']:.2f} | "
            f"cal_src={summary['calibration_source']}"
        )
        return 0

    # --mode train / full
    with resource_monitor("session10_wp1_pure_tabular_v5", logger=logger):
        run_session10_pure_tabular_v5_models(
            cfg=cfg,
            profile=profile,
            config_path=config_path,
            force_rebuild=force_rebuild,
            skip_existing=not force_rebuild,
        )
    with resource_monitor("session10_wp2_encoders", logger=logger):
        train_or_load_session10_all_encoders(
            cfg=cfg,
            profile=profile,
            config_path=config_path,
            force_rebuild=force_rebuild,
            skip_existing_on_gpu=not force_rebuild,
        )

    with resource_monitor("session10_caruana_train", logger=logger):
        summary = run_session10_caruana_pipeline(
            cfg=cfg, profile=profile, config_path=config_path, eval_only=False
        )
    print(
        f"Session 10 {mode.capitalize()} complete | "
        f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
        f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
        f"l2={summary['layer2_ensemble']['mean_298']:.5f} | "
        f"cal_ll={summary['nested_primary']['logloss_cal']:.5f} | "
        f"gate_passed={summary['gate_passed']} | "
        f"alpha*={summary['selected_alpha']:.2f} | "
        f"cal_src={summary['calibration_source']}"
    )
    _run_session10_report_generation(
        cfg=cfg,
        profile=profile,
        logger=logger,
        config_path=config_path,
        skip_docs=skip_docs,
        compile_pdf=(mode == "full"),
    )
    return 0


def _run_session11_report_generation(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    logger: logging.Logger,
    config_path: str | Path,
    skip_docs: bool = False,
    compile_pdf: bool = True,
) -> dict[str, Any]:
    from src.optimization.caruana_ensemble import load_session11_settings

    s11_settings = load_session11_settings(cfg, config_path=config_path)
    s11_dir = Path(s11_settings["artifacts_s11_dir"])
    ens_path = s11_dir / "ensemble_summary.json"
    summary_payload: dict[str, Any] = {"session": "session11_cross_encoder_and_venue_meta"}
    if ens_path.exists():
        summary_payload["ensemble"] = json.loads(ens_path.read_text(encoding="utf-8"))

    with resource_monitor("generate_session11_figures", logger=logger):
        fig_paths = generate_all_session11_figures(cfg=cfg, config_path=config_path)
        logger.info("Generated %d Session 11 figures.", len(fig_paths))

    with resource_monitor("generate_session11_audit_xlsx", logger=logger):
        xlsx_path, xlsx_info = generate_session11_audit_workbook(
            cfg=cfg, config_path=config_path, recalculate=True
        )
        logger.info(
            "Generated %s (formulas=%s, errors=%s, none=%s)",
            xlsx_path,
            xlsx_info.get("formula_count"),
            xlsx_info.get("error_count"),
            xlsx_info.get("none_cached_count"),
        )

    pdf_info: dict[str, Any] = {}
    if compile_pdf:
        report_md = cfg.project_root / "reports" / "REPORT.md"
        if report_md.exists():
            with resource_monitor("build_report_pdf", logger=logger):
                pdf_info = build_report_pdf(
                    md_path=report_md, pdf_path=cfg.project_root / "reports" / "REPORT.pdf"
                )
                logger.info(
                    "Built REPORT.pdf (%s pages, %s chars)",
                    pdf_info.get("num_pages"),
                    pdf_info.get("total_chars"),
                )
        else:
            logger.warning("Skipping REPORT.pdf build because %s does not exist.", report_md)

    if not skip_docs:
        sync_profile = profile if isinstance(profile, RuntimeProfile) else detect_hardware_profile()
        sync_all_docs(cfg=cfg, summary=summary_payload, profile=sync_profile)

    return {"figures": [str(p) for p in fig_paths], "xlsx": xlsx_info, "pdf": pdf_info}


def _run_session11_mode(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    mode: str,
    logger: logging.Logger,
    skip_docs: bool,
    config_path: str | Path,
    force_rebuild: bool = False,
) -> int:
    from src.features.stage2_full2494_bridge_v6 import build_or_load_stage2_full2494_v6_cache
    from src.models.deberta_encoders import train_or_load_session11_all_encoders
    from src.models.stage2_v6_models import run_session11_stage2_v6_models
    from src.optimization.caruana_ensemble import (
        load_session11_settings,
        run_session11_caruana_pipeline,
    )

    s11_settings = load_session11_settings(cfg, config_path=config_path)
    s11_dir = Path(s11_settings["artifacts_s11_dir"])

    if mode == "evaluate":
        with resource_monitor("session11_caruana_evaluate_only", logger=logger):
            summary = run_session11_caruana_pipeline(
                cfg=cfg, profile=profile, config_path=config_path, eval_only=True
            )
        print(
            f"Session 11 Evaluate complete | "
            f"calibration_source={summary['calibration_source']} | "
            f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
            f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
            f"l2={summary['layer2_ensemble']['mean_298']:.5f} | "
            f"cal_ll={summary['nested_primary']['logloss_cal']:.5f} | "
            f"test_kept={summary['forensic_primary']['test_kept_pct']:.2f}% | "
            f"hedge_kept={summary['forensic_hedge']['test_kept_pct']:.2f}% | "
            f"alpha*={summary['selected_alpha']:.2f} | "
            f"gate_passed={summary['gate_passed']}"
        )
        return 0

    if mode == "report":
        eval_only_flag = (s11_dir / "optimization_log.json").exists()
        with resource_monitor("session11_caruana_pipeline", logger=logger):
            summary = run_session11_caruana_pipeline(
                cfg=cfg,
                profile=profile,
                config_path=config_path,
                eval_only=eval_only_flag,
            )
        print(
            f"Session 11 Report pipeline complete | "
            f"calibration_source={summary['calibration_source']} | "
            f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
            f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
            f"l2={summary['layer2_ensemble']['mean_298']:.5f} | "
            f"cal_ll={summary['nested_primary']['logloss_cal']:.5f} | "
            f"alpha*={summary['selected_alpha']:.2f} | "
            f"gate_passed={summary['gate_passed']}"
        )
        _run_session11_report_generation(
            cfg=cfg,
            profile=profile,
            logger=logger,
            config_path=config_path,
            skip_docs=skip_docs,
            compile_pdf=True,
        )
        return 0

    # --mode train / full
    _ensure_session1_cache(cfg, profile, logger, force_rebuild=force_rebuild)

    with resource_monitor("session11_wp1_encoders", logger=logger):
        train_or_load_session11_all_encoders(
            cfg=cfg,
            profile=profile,
            config_path=config_path,
            force_rebuild=force_rebuild,
            skip_existing_on_gpu=not force_rebuild,
        )
    with resource_monitor("session11_wp2_stage2_bridge_v6", logger=logger):
        build_or_load_stage2_full2494_v6_cache(
            cfg=cfg, profile=profile, layer="layer1", config_path=config_path, force_rebuild=force_rebuild
        )
        build_or_load_stage2_full2494_v6_cache(
            cfg=cfg, profile=profile, layer="layer2", config_path=config_path, force_rebuild=force_rebuild
        )
    with resource_monitor("session11_wp2_stage2_v6_models", logger=logger):
        run_session11_stage2_v6_models(
            cfg=cfg,
            profile=profile,
            config_path=config_path,
            force_rebuild=force_rebuild,
            skip_existing=not force_rebuild,
        )
    with resource_monitor("session11_wp3_caruana_train", logger=logger):
        summary = run_session11_caruana_pipeline(
            cfg=cfg, profile=profile, config_path=config_path, eval_only=False
        )
    print(
        f"Session 11 {mode.capitalize()} complete | "
        f"calibration_source={summary['calibration_source']} | "
        f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
        f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
        f"l2={summary['layer2_ensemble']['mean_298']:.5f} | "
        f"cal_ll={summary['nested_primary']['logloss_cal']:.5f} | "
        f"test_kept={summary['forensic_primary']['test_kept_pct']:.2f}% | "
        f"hedge_kept={summary['forensic_hedge']['test_kept_pct']:.2f}% | "
        f"alpha*={summary['selected_alpha']:.2f} | "
        f"gate_passed={summary['gate_passed']}"
    )
    _run_session11_report_generation(
        cfg=cfg,
        profile=profile,
        logger=logger,
        config_path=config_path,
        skip_docs=skip_docs,
        compile_pdf=(mode == "full"),
    )
    return 0


def _run_session15_dm_report_generation(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    logger: logging.Logger,
    config_path: str | Path,
    skip_docs: bool = False,
    compile_pdf: bool = True,
) -> dict[str, Any]:
    from scripts.generate_session15_dm_audit_xlsx import generate_session15_dm_audit_workbook
    from scripts.generate_session15_dm_figures import generate_all_session15_dm_figures
    from src.optimization.caruana_ensemble import load_session15_dm_settings

    s15_settings = load_session15_dm_settings(cfg, config_path=config_path)
    s15_dir = Path(s15_settings["artifacts_s15_dir"])
    ens_path = s15_dir / "ensemble_summary.json"
    summary_payload: dict[str, Any] = {"session": "session15_dm_core_breakthrough"}
    if ens_path.exists():
        summary_payload["ensemble"] = json.loads(ens_path.read_text(encoding="utf-8"))

    with resource_monitor("generate_session15_dm_figures", logger=logger):
        fig_paths = generate_all_session15_dm_figures(cfg=cfg, config_path=config_path)
        logger.info("Generated %d Session 15 DM figures.", len(fig_paths))

    with resource_monitor("generate_session15_dm_audit_xlsx", logger=logger):
        xlsx_path, xlsx_info = generate_session15_dm_audit_workbook(
            cfg=cfg, config_path=config_path, recalculate=True
        )
        logger.info(
            "Generated %s (formulas=%s, errors=%s, none=%s)",
            xlsx_path,
            xlsx_info.get("formula_count"),
            xlsx_info.get("error_count"),
            xlsx_info.get("none_cached_count"),
        )

    pdf_info: dict[str, Any] = {}
    if compile_pdf:
        report_md = cfg.project_root / "reports" / "REPORT.md"
        if report_md.exists():
            with resource_monitor("build_report_pdf", logger=logger):
                pdf_info = build_report_pdf(
                    md_path=report_md, pdf_path=cfg.project_root / "reports" / "REPORT.pdf"
                )
                logger.info(
                    "Built REPORT.pdf (%s pages, %s chars)",
                    pdf_info.get("num_pages"),
                    pdf_info.get("total_chars"),
                )
        else:
            logger.warning("Skipping REPORT.pdf build because %s does not exist.", report_md)

    if not skip_docs:
        sync_profile = profile if isinstance(profile, RuntimeProfile) else detect_hardware_profile()
        sync_all_docs(cfg=cfg, summary=summary_payload, profile=sync_profile)

    return {"figures": [str(p) for p in fig_paths], "xlsx": xlsx_info, "pdf": pdf_info}


def _run_session21_dm_report_generation(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    logger: logging.Logger,
    config_path: str | Path,
    skip_docs: bool = False,
    compile_pdf: bool = True,
) -> dict[str, Any]:
    from scripts.generate_session21_audit_xlsx import generate_session21_audit_workbook
    from scripts.generate_session21_figures import generate_all_session21_figures
    from src.models.s21_tabicl_fusion_models import load_session21_dm_settings

    s21_settings = load_session21_dm_settings(cfg, config_path=config_path)
    s21_dir = Path(s21_settings["artifacts_s21_dir"])
    ens_path = s21_dir / "ensemble_summary.json"
    summary_payload: dict[str, Any] = {"session": "session21_dm"}
    if ens_path.exists():
        summary_payload["ensemble"] = json.loads(ens_path.read_text(encoding="utf-8"))

    with resource_monitor("generate_session21_figures", logger=logger):
        fig_paths = generate_all_session21_figures(cfg=cfg, config_path=config_path)
        logger.info("Generated %d Session 21 figures.", len(fig_paths))

    with resource_monitor("generate_session21_audit_xlsx", logger=logger):
        xlsx_path, xlsx_info = generate_session21_audit_workbook(
            cfg=cfg, config_path=config_path, recalculate=True
        )
        logger.info(
            "Generated %s (formulas=%s, errors=%s, none=%s)",
            xlsx_path,
            xlsx_info.get("formula_count"),
            xlsx_info.get("error_count"),
            xlsx_info.get("none_cached_count"),
        )

    pdf_info: dict[str, Any] = {}
    if compile_pdf:
        report_md = cfg.project_root / "reports" / "REPORT.md"
        if report_md.exists():
            with resource_monitor("build_report_pdf", logger=logger):
                pdf_info = build_report_pdf(
                    md_path=report_md, pdf_path=cfg.project_root / "reports" / "REPORT.pdf"
                )
                logger.info(
                    "Built REPORT.pdf (%s pages, %s chars)",
                    pdf_info.get("num_pages"),
                    pdf_info.get("total_chars"),
                )
        else:
            logger.warning("Skipping REPORT.pdf build because %s does not exist.", report_md)

    if not skip_docs:
        sync_profile = profile if isinstance(profile, RuntimeProfile) else detect_hardware_profile()
        sync_all_docs(cfg=cfg, summary=summary_payload, profile=sync_profile)

    return {"figures": [str(p) for p in fig_paths], "xlsx": xlsx_info, "pdf": pdf_info}


def _run_session21_dm_mode(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    mode: str,
    logger: logging.Logger,
    skip_docs: bool,
    config_path: str | Path,
) -> int:
    from src.models.s21_tabicl_fusion_models import run_session21_wp1_tabicl_models
    from src.optimization.s21_pure_dm_tabicl_ensemble import run_session21_pure_dm_tabicl_pipeline

    if mode == "evaluate":
        with resource_monitor("session21_dm_evaluate_only", logger=logger):
            summary = run_session21_pure_dm_tabicl_pipeline(
                cfg=cfg,
                config_path=config_path,
                finalize_submissions=False,
            )
        p = summary["primary_submission"]
        h = summary["hedge_submission"]
        print(
            f"Session 21 Pure Non-LLM + TabICL v2 Evaluate complete (0 LLMs, 0 fine-tuning) | "
            f"primary={p['pool']}/{p['strategy']} (L1={p['l1_final']['mean_298']:.5f}, AUC={p['l1_final']['binary_auc']:.5f}, "
            f"CalLL={p['l1_final']['cal_ll']:.5f}, L2_true={p['l2_true_final']['mean_298']:.5f}, kept={p['forensics']['kept_pct']:.2f}%) | "
            f"hedge={h['pool']}/{h['strategy']} (L1={h['l1_final']['mean_298']:.5f}, AUC={h['l1_final']['binary_auc']:.5f}, "
            f"CalLL={h['l1_final']['cal_ll']:.5f}, L2_true={h['l2_true_final']['mean_298']:.5f}, kept={h['forensics']['kept_pct']:.2f}%)"
        )
        return 0

    if mode == "report":
        _run_session21_dm_report_generation(
            cfg=cfg,
            profile=profile,
            logger=logger,
            config_path=config_path,
            skip_docs=skip_docs,
            compile_pdf=True,
        )
        return 0

    with resource_monitor("session21_dm_wp1_tabicl", logger=logger):
        run_session21_wp1_tabicl_models(cfg=cfg, config_path=config_path)
    with resource_monitor("session21_dm_wp2_fusion", logger=logger):
        summary = run_session21_pure_dm_tabicl_pipeline(
            cfg=cfg,
            config_path=config_path,
            finalize_submissions=(mode == "full"),
        )
    p = summary["primary_submission"]
    h = summary["hedge_submission"]
    print(
        f"Session 21 Pure Non-LLM + TabICL v2 {mode.capitalize()} complete (0 LLMs, 0 fine-tuning) | "
        f"primary_L1={p['l1_final']['mean_298']:.5f} (AUC={p['l1_final']['binary_auc']:.5f}, kept={p['forensics']['kept_pct']:.2f}%) | "
        f"hedge_L1={h['l1_final']['mean_298']:.5f} (AUC={h['l1_final']['binary_auc']:.5f}, kept={h['forensics']['kept_pct']:.2f}%)"
    )
    _run_session21_dm_report_generation(
        cfg=cfg,
        profile=profile,
        logger=logger,
        config_path=config_path,
        skip_docs=skip_docs,
        compile_pdf=(mode == "full"),
    )
    return 0


def _run_session20_fast_report_generation(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    logger: logging.Logger,
    config_path: str | Path,
    skip_docs: bool = False,
    compile_pdf: bool = True,
) -> dict[str, Any]:
    from scripts.generate_session20_audit_xlsx import generate_session20_audit_workbook
    from scripts.generate_session20_figures import generate_all_session20_figures
    from src.features.s20_clean10f_pipeline import load_session20_settings

    s20_settings = load_session20_settings(cfg, config_path=config_path)
    s20_dir = Path(s20_settings["artifacts_s20_dir"])
    ens_path = s20_dir / "ensemble_summary.json"
    summary_payload: dict[str, Any] = {"session": "session20_fast"}
    if ens_path.exists():
        summary_payload["ensemble"] = json.loads(ens_path.read_text(encoding="utf-8"))

    with resource_monitor("generate_session20_figures", logger=logger):
        fig_paths = generate_all_session20_figures(cfg=cfg, config_path=config_path)
        logger.info("Generated %d Session 20 figures.", len(fig_paths))

    with resource_monitor("generate_session20_audit_xlsx", logger=logger):
        xlsx_path, xlsx_info = generate_session20_audit_workbook(
            cfg=cfg, config_path=config_path, recalculate=True
        )
        logger.info(
            "Generated %s (formulas=%s, errors=%s, none=%s)",
            xlsx_path,
            xlsx_info.get("formula_count"),
            xlsx_info.get("error_count"),
            xlsx_info.get("none_cached_count"),
        )

    pdf_info: dict[str, Any] = {}
    if compile_pdf:
        report_md = cfg.project_root / "reports" / "REPORT.md"
        if report_md.exists():
            with resource_monitor("build_report_pdf", logger=logger):
                pdf_info = build_report_pdf(
                    md_path=report_md, pdf_path=cfg.project_root / "reports" / "REPORT.pdf"
                )
                logger.info(
                    "Built REPORT.pdf (%s pages, %s chars)",
                    pdf_info.get("num_pages"),
                    pdf_info.get("total_chars"),
                )
        else:
            logger.warning("Skipping REPORT.pdf build because %s does not exist.", report_md)

    if not skip_docs:
        sync_profile = profile if isinstance(profile, RuntimeProfile) else detect_hardware_profile()
        sync_all_docs(cfg=cfg, summary=summary_payload, profile=sync_profile)

    return {"figures": [str(p) for p in fig_paths], "xlsx": xlsx_info, "pdf": pdf_info}


def _run_session20_fast_mode(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    mode: str,
    logger: logging.Logger,
    skip_docs: bool,
    config_path: str | Path,
) -> int:
    from src.features.s20_clean10f_pipeline import run_wp1_clean10f_pipeline
    raise RuntimeError('Session 20 zero-ft models were superseded by Session 23 (configs/session23_ld1.yaml).')
    from src.optimization.s20_clean10f_ensemble import run_session20_clean10f_ensemble

    if mode == "evaluate":
        with resource_monitor("session20_fast_evaluate_only", logger=logger):
            summary = run_session20_clean10f_ensemble(
                cfg=cfg,
                config_path=config_path,
                finalize_submissions=False,
            )
        p = summary["primary_submission"]
        h = summary["hedge_submission"]
        print(
            f"Session 20 Fast Zero-FT Evaluate complete (0 LLMs, 0 fine-tuning) | "
            f"primary={p['branch']} (10F_298={p['l1_10f']['mean_298']:.5f}, AUC={p['l1_10f']['binary_auc']:.5f}, "
            f"CalLL={p['l1_10f']['cal_ll']:.5f}, L2_true={p['l2_true']['mean_298']:.5f}, kept={p['forensics']['kept_pct']:.2f}%) | "
            f"hedge={h['branch']} (10F_298={h['l1_10f']['mean_298']:.5f}, AUC={h['l1_10f']['binary_auc']:.5f}, "
            f"CalLL={h['l1_10f']['cal_ll']:.5f}, L2_true={h['l2_true']['mean_298']:.5f}, kept={h['forensics']['kept_pct']:.2f}%)"
        )
        return 0

    if mode == "report":
        _run_session20_fast_report_generation(
            cfg=cfg,
            profile=profile,
            logger=logger,
            config_path=config_path,
            skip_docs=skip_docs,
            compile_pdf=True,
        )
        return 0

    with resource_monitor("session20_fast_wp1_clean10f", logger=logger):
        run_wp1_clean10f_pipeline(cfg=cfg, config_path=config_path)
    with resource_monitor("session20_fast_wp2_6models", logger=logger):
        run_wp2_all_6_models(cfg=cfg, config_path=config_path)
    with resource_monitor("session20_fast_wp3_ensemble", logger=logger):
        summary = run_session20_clean10f_ensemble(
            cfg=cfg,
            config_path=config_path,
            finalize_submissions=(mode == "full"),
        )
    p = summary["primary_submission"]
    h = summary["hedge_submission"]
    print(
        f"Session 20 Fast Zero-FT {mode.capitalize()} complete (0 LLMs, 0 fine-tuning) | "
        f"primary_10F_298={p['l1_10f']['mean_298']:.5f} (AUC={p['l1_10f']['binary_auc']:.5f}, kept={p['forensics']['kept_pct']:.2f}%) | "
        f"hedge_10F_298={h['l1_10f']['mean_298']:.5f} (AUC={h['l1_10f']['binary_auc']:.5f}, kept={h['forensics']['kept_pct']:.2f}%)"
    )
    _run_session20_fast_report_generation(
        cfg=cfg,
        profile=profile,
        logger=logger,
        config_path=config_path,
        skip_docs=skip_docs,
        compile_pdf=(mode == "full"),
    )
    return 0


def _run_session19_dm_report_generation(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    logger: logging.Logger,
    config_path: str | Path,
    skip_docs: bool = False,
    compile_pdf: bool = True,
) -> dict[str, Any]:
    from scripts.generate_session19_dm_audit_xlsx import generate_session19_dm_audit_workbook
    from scripts.generate_session19_dm_figures import generate_all_session19_dm_figures
    from src.optimization.caruana_ensemble import load_session19_dm_settings

    s19_settings = load_session19_dm_settings(cfg, config_path=config_path)
    s19_dir = Path(s19_settings["artifacts_s19_dir"])
    ens_path = s19_dir / "ensemble_summary.json"
    summary_payload: dict[str, Any] = {"session": "session19_pure_dm_v12_zero_llm"}
    if ens_path.exists():
        summary_payload["ensemble"] = json.loads(ens_path.read_text(encoding="utf-8"))

    with resource_monitor("generate_session19_dm_figures", logger=logger):
        fig_paths = generate_all_session19_dm_figures(cfg=cfg, config_path=config_path)
        logger.info("Generated %d Session 19 Pure DM v12 figures.", len(fig_paths))

    with resource_monitor("generate_session19_dm_audit_xlsx", logger=logger):
        xlsx_path, xlsx_info = generate_session19_dm_audit_workbook(
            cfg=cfg, config_path=config_path, recalculate=True
        )
        logger.info(
            "Generated %s (formulas=%s, errors=%s, none=%s)",
            xlsx_path,
            xlsx_info.get("formula_count"),
            xlsx_info.get("error_count"),
            xlsx_info.get("none_cached_count"),
        )

    pdf_info: dict[str, Any] = {}
    if compile_pdf:
        report_md = cfg.project_root / "reports" / "REPORT.md"
        if report_md.exists():
            with resource_monitor("build_report_pdf", logger=logger):
                pdf_info = build_report_pdf(
                    md_path=report_md, pdf_path=cfg.project_root / "reports" / "REPORT.pdf"
                )
                logger.info(
                    "Built REPORT.pdf (%s pages, %s chars)",
                    pdf_info.get("num_pages"),
                    pdf_info.get("total_chars"),
                )
        else:
            logger.warning("Skipping REPORT.pdf build because %s does not exist.", report_md)

    if not skip_docs:
        sync_profile = profile if isinstance(profile, RuntimeProfile) else detect_hardware_profile()
        sync_all_docs(cfg=cfg, summary=summary_payload, profile=sync_profile)

    return {"figures": [str(p) for p in fig_paths], "xlsx": xlsx_info, "pdf": pdf_info}


def _run_session19_dm_mode(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    mode: str,
    logger: logging.Logger,
    skip_docs: bool,
    config_path: str | Path,
) -> int:
    from src.optimization.caruana_ensemble import (
        load_session19_dm_settings,
        run_session19_dm_caruana_pipeline,
    )

    s19_settings = load_session19_dm_settings(cfg, config_path=config_path)
    s19_dir = Path(s19_settings["artifacts_s19_dir"])

    prev_finalized = False
    ens_summary_p = s19_dir / "ensemble_summary.json"
    if ens_summary_p.exists():
        try:
            prev_finalized = bool(json.loads(ens_summary_p.read_text(encoding="utf-8")).get("finalized_submissions", False))
        except Exception:
            prev_finalized = False

    if mode == "evaluate":
        with resource_monitor("session19_dm_caruana_evaluate_only", logger=logger):
            summary = run_session19_dm_caruana_pipeline(
                cfg=cfg,
                profile=profile,
                config_path=config_path,
                eval_only=True,
                allow_below_benchmark=prev_finalized,
            )
        l2t = summary.get("layer2_true_author_ensemble", {}) or {}
        print(
            f"Session 19 Pure DM v12 Evaluate complete (0 LLMs) | "
            f"gamma*={summary.get('primary_selection_gamma', 0.0):.2f} | "
            f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
            f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
            f"l2_leg={summary['layer2_ensemble']['mean_298']:.5f} | "
            f"l2_true={l2t.get('mean_298', 0.0):.5f} | "
            f"lpnmr={summary['nested_primary'].get('subvenue_lpnmr_main', 0.0):.4f} | "
            f"cal_ll={summary['nested_primary']['logloss_cal']:.5f} | "
            f"test_kept={summary['forensic_primary']['test_kept_pct']:.2f}% | "
            f"hedge_kept={summary['forensic_hedge']['test_kept_pct']:.2f}% | "
            f"hedge_branch={summary.get('hedge_branch_selected', '')} | "
            f"alpha*={summary['selected_alpha']:.2f} | "
            f"gate_passed={summary['gate_passed']}"
        )
        return 0

    if mode == "report":
        eval_only_flag = (s19_dir / "optimization_log.json").exists()
        with resource_monitor("session19_dm_caruana_pipeline", logger=logger):
            summary = run_session19_dm_caruana_pipeline(
                cfg=cfg,
                profile=profile,
                config_path=config_path,
                eval_only=eval_only_flag,
                allow_below_benchmark=prev_finalized,
            )
        l2t = summary.get("layer2_true_author_ensemble", {}) or {}
        print(
            f"Session 19 Pure DM v12 Report pipeline complete (0 LLMs) | "
            f"gamma*={summary.get('primary_selection_gamma', 0.0):.2f} | "
            f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
            f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
            f"l2_leg={summary['layer2_ensemble']['mean_298']:.5f} | "
            f"l2_true={l2t.get('mean_298', 0.0):.5f} | "
            f"lpnmr={summary['nested_primary'].get('subvenue_lpnmr_main', 0.0):.4f} | "
            f"cal_ll={summary['nested_primary']['logloss_cal']:.5f} | "
            f"alpha*={summary['selected_alpha']:.2f} | "
            f"gate_passed={summary['gate_passed']}"
        )
        _run_session19_dm_report_generation(
            cfg=cfg, profile=profile, logger=logger, config_path=config_path, skip_docs=skip_docs, compile_pdf=True
        )
        return 0

    logger.info("Session 19 100%% Pure Non-LLM Data Mining v12 pipeline (0 Generative LLMs).")
    with resource_monitor("session19_dm_caruana_train", logger=logger):
        summary = run_session19_dm_caruana_pipeline(
            cfg=cfg, profile=profile, config_path=config_path, eval_only=False
        )
    l2t = summary.get("layer2_true_author_ensemble", {}) or {}
    print(
        f"Session 19 Pure DM v12 {mode.capitalize()} complete (0 LLMs) | "
        f"gamma*={summary.get('primary_selection_gamma', 0.0):.2f} | "
        f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
        f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
        f"l2_leg={summary['layer2_ensemble']['mean_298']:.5f} | "
        f"l2_true={l2t.get('mean_298', 0.0):.5f} | "
        f"lpnmr={summary['nested_primary'].get('subvenue_lpnmr_main', 0.0):.4f} | "
        f"cal_ll={summary['nested_primary']['logloss_cal']:.5f} | "
        f"test_kept={summary['forensic_primary']['test_kept_pct']:.2f}% | "
        f"hedge_kept={summary['forensic_hedge']['test_kept_pct']:.2f}% | "
        f"hedge_branch={summary.get('hedge_branch_selected', '')} | "
        f"alpha*={summary['selected_alpha']:.2f} | "
        f"gate_passed={summary['gate_passed']}"
    )
    _run_session19_dm_report_generation(
        cfg=cfg, profile=profile, logger=logger, config_path=config_path, skip_docs=skip_docs, compile_pdf=(mode == "full")
    )
    return 0


def _run_session18_dm_report_generation(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    logger: logging.Logger,
    config_path: str | Path,
    skip_docs: bool = False,
    compile_pdf: bool = True,
) -> dict[str, Any]:
    from scripts.generate_session18_dm_audit_xlsx import generate_session18_dm_audit_workbook
    from scripts.generate_session18_dm_figures import generate_all_session18_dm_figures
    from src.optimization.caruana_ensemble import load_session18_dm_settings

    s18_settings = load_session18_dm_settings(cfg, config_path=config_path)
    s18_dir = Path(s18_settings["artifacts_s18_dir"])
    ens_path = s18_dir / "ensemble_summary.json"
    summary_payload: dict[str, Any] = {"session": "session18_pure_dm_v11_zero_llm"}
    if ens_path.exists():
        summary_payload["ensemble"] = json.loads(ens_path.read_text(encoding="utf-8"))

    with resource_monitor("generate_session18_dm_figures", logger=logger):
        fig_paths = generate_all_session18_dm_figures(cfg=cfg, config_path=config_path)
        logger.info("Generated %d Session 18 Pure DM v11 figures.", len(fig_paths))

    with resource_monitor("generate_session18_dm_audit_xlsx", logger=logger):
        xlsx_path, xlsx_info = generate_session18_dm_audit_workbook(
            cfg=cfg, config_path=config_path, recalculate=True
        )
        logger.info(
            "Generated %s (formulas=%s, errors=%s, none=%s)",
            xlsx_path,
            xlsx_info.get("formula_count"),
            xlsx_info.get("error_count"),
            xlsx_info.get("none_cached_count"),
        )

    pdf_info: dict[str, Any] = {}
    if compile_pdf:
        report_md = cfg.project_root / "reports" / "REPORT.md"
        if report_md.exists():
            with resource_monitor("build_report_pdf", logger=logger):
                pdf_info = build_report_pdf(
                    md_path=report_md, pdf_path=cfg.project_root / "reports" / "REPORT.pdf"
                )
                logger.info(
                    "Built REPORT.pdf (%s pages, %s chars)",
                    pdf_info.get("num_pages"),
                    pdf_info.get("total_chars"),
                )
        else:
            logger.warning("Skipping REPORT.pdf build because %s does not exist.", report_md)

    if not skip_docs:
        sync_profile = profile if isinstance(profile, RuntimeProfile) else detect_hardware_profile()
        sync_all_docs(cfg=cfg, summary=summary_payload, profile=sync_profile)

    return {"figures": [str(p) for p in fig_paths], "xlsx": xlsx_info, "pdf": pdf_info}


def _run_session18_dm_mode(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    mode: str,
    logger: logging.Logger,
    skip_docs: bool,
    config_path: str | Path,
) -> int:
    from src.optimization.caruana_ensemble import (
        load_session18_dm_settings,
        run_session18_dm_caruana_pipeline,
    )

    s18_settings = load_session18_dm_settings(cfg, config_path=config_path)
    s18_dir = Path(s18_settings["artifacts_s18_dir"])

    prev_finalized = False
    ens_summary_p = s18_dir / "ensemble_summary.json"
    if ens_summary_p.exists():
        try:
            prev_finalized = bool(json.loads(ens_summary_p.read_text(encoding="utf-8")).get("finalized_submissions", False))
        except Exception:
            prev_finalized = False

    if mode == "evaluate":
        with resource_monitor("session18_dm_caruana_evaluate_only", logger=logger):
            summary = run_session18_dm_caruana_pipeline(
                cfg=cfg,
                profile=profile,
                config_path=config_path,
                eval_only=True,
                allow_below_benchmark=prev_finalized,
            )
        l2t = summary.get("layer2_true_author_ensemble", {}) or {}
        print(
            f"Session 18 Pure DM v11 Evaluate complete (0 LLMs) | "
            f"gamma*={summary.get('primary_selection_gamma', 0.0):.2f} | "
            f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
            f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
            f"l2_leg={summary['layer2_ensemble']['mean_298']:.5f} | "
            f"l2_true={l2t.get('mean_298', 0.0):.5f} | "
            f"lpnmr={summary['nested_primary'].get('subvenue_lpnmr_main', 0.0):.4f} | "
            f"cal_ll={summary['nested_primary']['logloss_cal']:.5f} | "
            f"test_kept={summary['forensic_primary']['test_kept_pct']:.2f}% | "
            f"hedge_kept={summary['forensic_hedge']['test_kept_pct']:.2f}% | "
            f"alpha*={summary['selected_alpha']:.2f} | "
            f"gate_passed={summary['gate_passed']}"
        )
        return 0

    if mode == "report":
        eval_only_flag = (s18_dir / "optimization_log.json").exists()
        with resource_monitor("session18_dm_caruana_pipeline", logger=logger):
            summary = run_session18_dm_caruana_pipeline(
                cfg=cfg,
                profile=profile,
                config_path=config_path,
                eval_only=eval_only_flag,
                allow_below_benchmark=prev_finalized,
            )
        l2t = summary.get("layer2_true_author_ensemble", {}) or {}
        print(
            f"Session 18 Pure DM v11 Report pipeline complete (0 LLMs) | "
            f"gamma*={summary.get('primary_selection_gamma', 0.0):.2f} | "
            f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
            f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
            f"l2_leg={summary['layer2_ensemble']['mean_298']:.5f} | "
            f"l2_true={l2t.get('mean_298', 0.0):.5f} | "
            f"lpnmr={summary['nested_primary'].get('subvenue_lpnmr_main', 0.0):.4f} | "
            f"cal_ll={summary['nested_primary']['logloss_cal']:.5f} | "
            f"alpha*={summary['selected_alpha']:.2f} | "
            f"gate_passed={summary['gate_passed']}"
        )
        _run_session18_dm_report_generation(
            cfg=cfg, profile=profile, logger=logger, config_path=config_path, skip_docs=skip_docs, compile_pdf=True
        )
        return 0

    logger.info("Session 18 100%% Pure Non-LLM Data Mining v11 pipeline (0 Generative LLMs).")
    with resource_monitor("session18_dm_caruana_train", logger=logger):
        summary = run_session18_dm_caruana_pipeline(
            cfg=cfg, profile=profile, config_path=config_path, eval_only=False
        )
    l2t = summary.get("layer2_true_author_ensemble", {}) or {}
    print(
        f"Session 18 Pure DM v11 {mode.capitalize()} complete (0 LLMs) | "
        f"gamma*={summary.get('primary_selection_gamma', 0.0):.2f} | "
        f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
        f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
        f"l2_leg={summary['layer2_ensemble']['mean_298']:.5f} | "
        f"l2_true={l2t.get('mean_298', 0.0):.5f} | "
        f"lpnmr={summary['nested_primary'].get('subvenue_lpnmr_main', 0.0):.4f} | "
        f"cal_ll={summary['nested_primary']['logloss_cal']:.5f} | "
        f"test_kept={summary['forensic_primary']['test_kept_pct']:.2f}% | "
        f"hedge_kept={summary['forensic_hedge']['test_kept_pct']:.2f}% | "
        f"alpha*={summary['selected_alpha']:.2f} | "
        f"gate_passed={summary['gate_passed']}"
    )
    _run_session18_dm_report_generation(
        cfg=cfg, profile=profile, logger=logger, config_path=config_path, skip_docs=skip_docs, compile_pdf=(mode == "full")
    )
    return 0


def _run_session17_dm_report_generation(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    logger: logging.Logger,
    config_path: str | Path,
    skip_docs: bool = False,
    compile_pdf: bool = True,
) -> dict[str, Any]:
    from scripts.generate_session17_dm_audit_xlsx import generate_session17_dm_audit_workbook
    from scripts.generate_session17_dm_figures import generate_all_session17_dm_figures
    from src.optimization.caruana_ensemble import load_session17_dm_settings

    s17_settings = load_session17_dm_settings(cfg, config_path=config_path)
    s17_dir = Path(s17_settings["artifacts_s17_dir"])
    ens_path = s17_dir / "ensemble_summary.json"
    summary_payload: dict[str, Any] = {"session": "session17_dm_v10_richv4_encoders"}
    if ens_path.exists():
        summary_payload["ensemble"] = json.loads(ens_path.read_text(encoding="utf-8"))

    with resource_monitor("generate_session17_dm_figures", logger=logger):
        fig_paths = generate_all_session17_dm_figures(cfg=cfg, config_path=config_path)
        logger.info("Generated %d Session 17 DM figures.", len(fig_paths))

    with resource_monitor("generate_session17_dm_audit_xlsx", logger=logger):
        xlsx_path, xlsx_info = generate_session17_dm_audit_workbook(
            cfg=cfg, config_path=config_path, recalculate=True
        )
        logger.info(
            "Generated %s (formulas=%s, errors=%s, none=%s)",
            xlsx_path,
            xlsx_info.get("formula_count"),
            xlsx_info.get("error_count"),
            xlsx_info.get("none_cached_count"),
        )

    pdf_info: dict[str, Any] = {}
    if compile_pdf:
        report_md = cfg.project_root / "reports" / "REPORT.md"
        if report_md.exists():
            with resource_monitor("build_report_pdf", logger=logger):
                pdf_info = build_report_pdf(
                    md_path=report_md, pdf_path=cfg.project_root / "reports" / "REPORT.pdf"
                )
                logger.info(
                    "Built REPORT.pdf (%s pages, %s chars)",
                    pdf_info.get("num_pages"),
                    pdf_info.get("total_chars"),
                )
        else:
            logger.warning("Skipping REPORT.pdf build because %s does not exist.", report_md)

    if not skip_docs:
        sync_profile = profile if isinstance(profile, RuntimeProfile) else detect_hardware_profile()
        sync_all_docs(cfg=cfg, summary=summary_payload, profile=sync_profile)

    return {"figures": [str(p) for p in fig_paths], "xlsx": xlsx_info, "pdf": pdf_info}


def _run_session17_dm_mode(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    mode: str,
    logger: logging.Logger,
    skip_docs: bool,
    config_path: str | Path,
) -> int:
    from src.optimization.caruana_ensemble import (
        load_session17_dm_settings,
        run_session17_dm_caruana_pipeline,
    )

    s17_settings = load_session17_dm_settings(cfg, config_path=config_path)
    s17_dir = Path(s17_settings["artifacts_s17_dir"])

    prev_finalized = False
    ens_summary_p = s17_dir / "ensemble_summary.json"
    if ens_summary_p.exists():
        try:
            prev_finalized = bool(json.loads(ens_summary_p.read_text(encoding="utf-8")).get("finalized_submissions", False))
        except Exception:
            prev_finalized = False

    if mode == "evaluate":
        with resource_monitor("session17_dm_caruana_evaluate_only", logger=logger):
            summary = run_session17_dm_caruana_pipeline(
                cfg=cfg,
                profile=profile,
                config_path=config_path,
                eval_only=True,
                allow_below_benchmark=prev_finalized,
            )
        l2t = summary.get("layer2_true_author_ensemble", {}) or {}
        print(
            f"Session 17 DM v10 Evaluate complete | "
            f"calibration_mode={summary.get('calibration_mode')} | "
            f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
            f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
            f"l2_leg={summary['layer2_ensemble']['mean_298']:.5f} | "
            f"l2_true={l2t.get('mean_298', 0.0):.5f} | "
            f"lpnmr={summary['nested_primary'].get('subvenue_lpnmr_main', 0.0):.4f} | "
            f"cal_ll={summary['nested_primary']['logloss_cal']:.5f} | "
            f"test_kept={summary['forensic_primary']['test_kept_pct']:.2f}% | "
            f"hedge_kept={summary['forensic_hedge']['test_kept_pct']:.2f}% | "
            f"alpha*={summary['selected_alpha']:.2f} | "
            f"gate_passed={summary['gate_passed']}"
        )
        return 0

    if mode == "report":
        eval_only_flag = (s17_dir / "optimization_log.json").exists()
        with resource_monitor("session17_dm_caruana_pipeline", logger=logger):
            summary = run_session17_dm_caruana_pipeline(
                cfg=cfg,
                profile=profile,
                config_path=config_path,
                eval_only=eval_only_flag,
                allow_below_benchmark=prev_finalized,
            )
        l2t = summary.get("layer2_true_author_ensemble", {}) or {}
        print(
            f"Session 17 DM v10 Report pipeline complete | "
            f"calibration_mode={summary.get('calibration_mode')} | "
            f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
            f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
            f"l2_leg={summary['layer2_ensemble']['mean_298']:.5f} | "
            f"l2_true={l2t.get('mean_298', 0.0):.5f} | "
            f"lpnmr={summary['nested_primary'].get('subvenue_lpnmr_main', 0.0):.4f} | "
            f"cal_ll={summary['nested_primary']['logloss_cal']:.5f} | "
            f"alpha*={summary['selected_alpha']:.2f} | "
            f"gate_passed={summary['gate_passed']}"
        )
        _run_session17_dm_report_generation(
            cfg=cfg, profile=profile, logger=logger, config_path=config_path, skip_docs=skip_docs, compile_pdf=True
        )
        return 0

    logger.info("Session 17 Data Mining v10 + rich_v4 Non-LLM Encoders pipeline (0 LLM training hours).")
    with resource_monitor("session17_dm_caruana_train", logger=logger):
        summary = run_session17_dm_caruana_pipeline(
            cfg=cfg, profile=profile, config_path=config_path, eval_only=False
        )
    l2t = summary.get("layer2_true_author_ensemble", {}) or {}
    print(
        f"Session 17 DM v10 {mode.capitalize()} complete | "
        f"calibration_mode={summary.get('calibration_mode')} | "
        f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
        f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
        f"l2_leg={summary['layer2_ensemble']['mean_298']:.5f} | "
        f"l2_true={l2t.get('mean_298', 0.0):.5f} | "
        f"lpnmr={summary['nested_primary'].get('subvenue_lpnmr_main', 0.0):.4f} | "
        f"cal_ll={summary['nested_primary']['logloss_cal']:.5f} | "
        f"test_kept={summary['forensic_primary']['test_kept_pct']:.2f}% | "
        f"hedge_kept={summary['forensic_hedge']['test_kept_pct']:.2f}% | "
        f"alpha*={summary['selected_alpha']:.2f} | "
        f"gate_passed={summary['gate_passed']}"
    )
    _run_session17_dm_report_generation(
        cfg=cfg, profile=profile, logger=logger, config_path=config_path, skip_docs=skip_docs, compile_pdf=(mode == "full")
    )
    return 0


def _run_session16_dm_report_generation(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    logger: logging.Logger,
    config_path: str | Path,
    skip_docs: bool = False,
    compile_pdf: bool = True,
) -> dict[str, Any]:
    from scripts.generate_session16_dm_audit_xlsx import generate_session16_dm_audit_workbook
    from scripts.generate_session16_dm_figures import generate_all_session16_dm_figures
    from src.optimization.caruana_ensemble import load_session16_dm_settings

    s16_settings = load_session16_dm_settings(cfg, config_path=config_path)
    s16_dir = Path(s16_settings["artifacts_s16_dir"])
    ens_path = s16_dir / "ensemble_summary.json"
    summary_payload: dict[str, Any] = {"session": "session16_dm_v9_labs_and_hdg_meta"}
    if ens_path.exists():
        summary_payload["ensemble"] = json.loads(ens_path.read_text(encoding="utf-8"))

    with resource_monitor("generate_session16_dm_figures", logger=logger):
        fig_paths = generate_all_session16_dm_figures(cfg=cfg, config_path=config_path)
        logger.info("Generated %d Session 16 DM figures.", len(fig_paths))

    with resource_monitor("generate_session16_dm_audit_xlsx", logger=logger):
        xlsx_path, xlsx_info = generate_session16_dm_audit_workbook(
            cfg=cfg, config_path=config_path, recalculate=True
        )
        logger.info(
            "Generated %s (formulas=%s, errors=%s, none=%s)",
            xlsx_path,
            xlsx_info.get("formula_count"),
            xlsx_info.get("error_count"),
            xlsx_info.get("none_cached_count"),
        )

    pdf_info: dict[str, Any] = {}
    if compile_pdf:
        report_md = cfg.project_root / "reports" / "REPORT.md"
        if report_md.exists():
            with resource_monitor("build_report_pdf", logger=logger):
                pdf_info = build_report_pdf(
                    md_path=report_md, pdf_path=cfg.project_root / "reports" / "REPORT.pdf"
                )
                logger.info(
                    "Built REPORT.pdf (%s pages, %s chars)",
                    pdf_info.get("num_pages"),
                    pdf_info.get("total_chars"),
                )
        else:
            logger.warning("Skipping REPORT.pdf build because %s does not exist.", report_md)

    if not skip_docs:
        sync_profile = profile if isinstance(profile, RuntimeProfile) else detect_hardware_profile()
        sync_all_docs(cfg=cfg, summary=summary_payload, profile=sync_profile)

    return {"figures": [str(p) for p in fig_paths], "xlsx": xlsx_info, "pdf": pdf_info}


def _run_session16_dm_mode(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    mode: str,
    logger: logging.Logger,
    skip_docs: bool,
    config_path: str | Path,
) -> int:
    from src.optimization.caruana_ensemble import (
        load_session16_dm_settings,
        run_session16_dm_caruana_pipeline,
    )

    s16_settings = load_session16_dm_settings(cfg, config_path=config_path)
    s16_dir = Path(s16_settings["artifacts_s16_dir"])

    if mode == "evaluate":
        with resource_monitor("session16_dm_caruana_evaluate_only", logger=logger):
            summary = run_session16_dm_caruana_pipeline(
                cfg=cfg, profile=profile, config_path=config_path, eval_only=True
            )
        l2t = summary.get("layer2_true_author_ensemble", {}) or {}
        print(
            f"Session 16 DM v9 Evaluate complete | "
            f"calibration_mode={summary.get('calibration_mode')} | "
            f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
            f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
            f"l2_leg={summary['layer2_ensemble']['mean_298']:.5f} | "
            f"l2_true={l2t.get('mean_298', 0.0):.5f} | "
            f"lpnmr={summary['nested_primary'].get('subvenue_lpnmr_main', 0.0):.4f} | "
            f"cal_ll={summary['nested_primary']['logloss_cal']:.5f} | "
            f"test_kept={summary['forensic_primary']['test_kept_pct']:.2f}% | "
            f"hedge_kept={summary['forensic_hedge']['test_kept_pct']:.2f}% | "
            f"alpha*={summary['selected_alpha']:.2f} | "
            f"gate_passed={summary['gate_passed']}"
        )
        return 0

    if mode == "report":
        eval_only_flag = (s16_dir / "optimization_log.json").exists()
        with resource_monitor("session16_dm_caruana_pipeline", logger=logger):
            summary = run_session16_dm_caruana_pipeline(
                cfg=cfg,
                profile=profile,
                config_path=config_path,
                eval_only=eval_only_flag,
            )
        l2t = summary.get("layer2_true_author_ensemble", {}) or {}
        print(
            f"Session 16 DM v9 Report pipeline complete | "
            f"calibration_mode={summary.get('calibration_mode')} | "
            f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
            f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
            f"l2_leg={summary['layer2_ensemble']['mean_298']:.5f} | "
            f"l2_true={l2t.get('mean_298', 0.0):.5f} | "
            f"lpnmr={summary['nested_primary'].get('subvenue_lpnmr_main', 0.0):.4f} | "
            f"cal_ll={summary['nested_primary']['logloss_cal']:.5f} | "
            f"alpha*={summary['selected_alpha']:.2f} | "
            f"gate_passed={summary['gate_passed']}"
        )
        _run_session16_dm_report_generation(
            cfg=cfg,
            profile=profile,
            logger=logger,
            config_path=config_path,
            skip_docs=skip_docs,
            compile_pdf=True,
        )
        return 0

    logger.info("Session 16 Data Mining v9 meta-ensemble & metric-direct post-processing (0 LLM GPU hours).")
    with resource_monitor("session16_dm_caruana_train", logger=logger):
        summary = run_session16_dm_caruana_pipeline(
            cfg=cfg, profile=profile, config_path=config_path, eval_only=False
        )
    l2t = summary.get("layer2_true_author_ensemble", {}) or {}
    print(
        f"Session 16 DM v9 {mode.capitalize()} complete | "
        f"calibration_mode={summary.get('calibration_mode')} | "
        f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
        f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
        f"l2_leg={summary['layer2_ensemble']['mean_298']:.5f} | "
        f"l2_true={l2t.get('mean_298', 0.0):.5f} | "
        f"lpnmr={summary['nested_primary'].get('subvenue_lpnmr_main', 0.0):.4f} | "
        f"cal_ll={summary['nested_primary']['logloss_cal']:.5f} | "
        f"test_kept={summary['forensic_primary']['test_kept_pct']:.2f}% | "
        f"hedge_kept={summary['forensic_hedge']['test_kept_pct']:.2f}% | "
        f"alpha*={summary['selected_alpha']:.2f} | "
        f"gate_passed={summary['gate_passed']}"
    )
    _run_session16_dm_report_generation(
        cfg=cfg,
        profile=profile,
        logger=logger,
        config_path=config_path,
        skip_docs=skip_docs,
        compile_pdf=(mode == "full"),
    )
    return 0


def _run_session15_dm_mode(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    mode: str,
    logger: logging.Logger,
    skip_docs: bool,
    config_path: str | Path,
) -> int:
    from src.optimization.caruana_ensemble import (
        load_session15_dm_settings,
        run_session15_dm_caruana_pipeline,
    )

    s15_settings = load_session15_dm_settings(cfg, config_path=config_path)
    s15_dir = Path(s15_settings["artifacts_s15_dir"])

    if mode == "evaluate":
        with resource_monitor("session15_dm_caruana_evaluate_only", logger=logger):
            summary = run_session15_dm_caruana_pipeline(
                cfg=cfg, profile=profile, config_path=config_path, eval_only=True
            )
        l2t = summary.get("layer2_true_author_ensemble", {}) or {}
        print(
            f"Session 15 DM v8 Evaluate complete | "
            f"calibration_mode={summary.get('calibration_mode')} | "
            f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
            f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
            f"l2_leg={summary['layer2_ensemble']['mean_298']:.5f} | "
            f"l2_true={l2t.get('mean_298', 0.0):.5f} | "
            f"lpnmr={summary['nested_primary'].get('subvenue_lpnmr_main', 0.0):.4f} | "
            f"cal_ll={summary['nested_primary']['logloss_cal']:.5f} | "
            f"test_kept={summary['forensic_primary']['test_kept_pct']:.2f}% | "
            f"hedge_kept={summary['forensic_hedge']['test_kept_pct']:.2f}% | "
            f"alpha*={summary['selected_alpha']:.2f} | "
            f"gate_passed={summary['gate_passed']}"
        )
        return 0

    if mode == "report":
        eval_only_flag = (s15_dir / "optimization_log.json").exists()
        with resource_monitor("session15_dm_caruana_pipeline", logger=logger):
            summary = run_session15_dm_caruana_pipeline(
                cfg=cfg,
                profile=profile,
                config_path=config_path,
                eval_only=eval_only_flag,
            )
        l2t = summary.get("layer2_true_author_ensemble", {}) or {}
        print(
            f"Session 15 DM v8 Report pipeline complete | "
            f"calibration_mode={summary.get('calibration_mode')} | "
            f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
            f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
            f"l2_leg={summary['layer2_ensemble']['mean_298']:.5f} | "
            f"l2_true={l2t.get('mean_298', 0.0):.5f} | "
            f"lpnmr={summary['nested_primary'].get('subvenue_lpnmr_main', 0.0):.4f} | "
            f"cal_ll={summary['nested_primary']['logloss_cal']:.5f} | "
            f"alpha*={summary['selected_alpha']:.2f} | "
            f"gate_passed={summary['gate_passed']}"
        )
        _run_session15_dm_report_generation(
            cfg=cfg,
            profile=profile,
            logger=logger,
            config_path=config_path,
            skip_docs=skip_docs,
            compile_pdf=True,
        )
        return 0

    logger.info("Session 15 Data Mining v8 meta-ensemble & clean A/B evaluation (0 LLM GPU hours).")
    with resource_monitor("session15_dm_caruana_train", logger=logger):
        summary = run_session15_dm_caruana_pipeline(
            cfg=cfg, profile=profile, config_path=config_path, eval_only=False
        )
    l2t = summary.get("layer2_true_author_ensemble", {}) or {}
    print(
        f"Session 15 DM v8 {mode.capitalize()} complete | "
        f"calibration_mode={summary.get('calibration_mode')} | "
        f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
        f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
        f"l2_leg={summary['layer2_ensemble']['mean_298']:.5f} | "
        f"l2_true={l2t.get('mean_298', 0.0):.5f} | "
        f"lpnmr={summary['nested_primary'].get('subvenue_lpnmr_main', 0.0):.4f} | "
        f"cal_ll={summary['nested_primary']['logloss_cal']:.5f} | "
        f"test_kept={summary['forensic_primary']['test_kept_pct']:.2f}% | "
        f"hedge_kept={summary['forensic_hedge']['test_kept_pct']:.2f}% | "
        f"alpha*={summary['selected_alpha']:.2f} | "
        f"gate_passed={summary['gate_passed']}"
    )
    _run_session15_dm_report_generation(
        cfg=cfg,
        profile=profile,
        logger=logger,
        config_path=config_path,
        skip_docs=skip_docs,
        compile_pdf=(mode == "full"),
    )
    return 0



def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CO3029 Paper Ranking End-to-End Pipeline.")
    parser.add_argument(
        "--mode",
        choices=["full", "train", "evaluate", "report", "session1"],
        default="full",
        help="Execution mode (default: full).",
    )
    parser.add_argument(
        "--profile",
        choices=["auto", "laptop", "pc", "cpu", "gpu"],
        default="auto",
        help="Hardware runtime profile (laptop/cpu forces CPU; auto/pc/gpu uses CUDA GPU if available).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Optional explicit device override (auto detects CUDA availability at runtime).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Global deterministic random seed.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional output CSV path for evaluate/replay modes (defaults to config-defined destination).",
    )
    parser.add_argument(
        "--force-cpu",
        "--cpu",
        dest="force_cpu",
        action="store_true",
        help="Alias for --profile cpu (force CPU execution).",
    )
    parser.add_argument("--force-rebuild", action="store_true", help="Force rebuild feature/OOF caches.")
    parser.add_argument("--skip-docs", action="store_true", help="Skip documentation sync hook.")
    args = parser.parse_args(argv)

    if args.config and Path(args.config).stem == "session27_ld5":
        from src.session27.pipeline import run
        return run(args)

    if args.config and Path(args.config).stem == "session26_ld4":
        from src.session26.pipeline import run
        return run(args)

    if args.config and Path(args.config).stem == "session25_ld3":
        from src.session25.pipeline import run
        return run(args)

    if args.config and Path(args.config).stem == "session24_last_dance":
        from src.session24.pipeline import run
        return run(args)

    if args.config and Path(args.config).stem == "session23_ld1":
        from src.session23.pipeline import run
        return run(args)

    if args.config and Path(args.config).stem == "session16_dm" and args.mode == "evaluate":
        from src.optimization.s16_hedge_replay import replay_s16_hedge

        replay_s16_hedge(
            config_path=args.config,
            output_path=args.output,
            seed=int(args.seed),
        )
        return 0

    logger = _configure_logging(verbose=True)
    profile = _resolve_profile(args.profile, force_cpu_flag=args.force_cpu, device_arg=args.device)
    cfg, cfg_file, raw_yaml = _resolve_config(args.mode, args.config, seed=args.seed)
    set_global_determinism(cfg.seed, use_gpu=profile.use_gpu)
    _print_hardware_banner(profile, cfg.seed, args.mode)

    if args.mode == "session1":
        return _run_session1_mode(cfg=cfg, profile=profile, logger=logger, skip_docs=args.skip_docs)

    if _is_session21_dm_mode(cfg_file, raw_yaml):
        cfg_path_str = str(cfg_file) if cfg_file is not None else "configs/session21_dm.yaml"
        return _run_session21_dm_mode(
            cfg=cfg,
            profile=profile,
            mode=args.mode,
            logger=logger,
            skip_docs=args.skip_docs,
            config_path=cfg_path_str,
        )

    if _is_session20_fast_mode(cfg_file, raw_yaml):
        cfg_path_str = str(cfg_file) if cfg_file is not None else "configs/session20_fast.yaml"
        return _run_session20_fast_mode(
            cfg=cfg,
            profile=profile,
            mode=args.mode,
            logger=logger,
            skip_docs=args.skip_docs,
            config_path=cfg_path_str,
        )

    if _is_session19_dm_mode(cfg_file, raw_yaml):
        cfg_path_str = str(cfg_file) if cfg_file is not None else "configs/session19_dm.yaml"
        return _run_session19_dm_mode(
            cfg=cfg,
            profile=profile,
            mode=args.mode,
            logger=logger,
            skip_docs=args.skip_docs,
            config_path=cfg_path_str,
        )

    if _is_session18_dm_mode(cfg_file, raw_yaml):
        cfg_path_str = str(cfg_file) if cfg_file is not None else "configs/session18_dm.yaml"
        return _run_session18_dm_mode(
            cfg=cfg,
            profile=profile,
            mode=args.mode,
            logger=logger,
            skip_docs=args.skip_docs,
            config_path=cfg_path_str,
        )

    if _is_session17_dm_mode(cfg_file, raw_yaml):
        cfg_path_str = str(cfg_file) if cfg_file is not None else "configs/session17_dm.yaml"
        return _run_session17_dm_mode(
            cfg=cfg,
            profile=profile,
            mode=args.mode,
            logger=logger,
            skip_docs=args.skip_docs,
            config_path=cfg_path_str,
        )

    if _is_session16_dm_mode(cfg_file, raw_yaml):
        cfg_path_str = str(cfg_file) if cfg_file is not None else "configs/session16_dm.yaml"
        return _run_session16_dm_mode(
            cfg=cfg,
            profile=profile,
            mode=args.mode,
            logger=logger,
            skip_docs=args.skip_docs,
            config_path=cfg_path_str,
        )

    if _is_session15_dm_mode(cfg_file, raw_yaml):
        cfg_path_str = str(cfg_file) if cfg_file is not None else "configs/session15_dm.yaml"
        return _run_session15_dm_mode(
            cfg=cfg,
            profile=profile,
            mode=args.mode,
            logger=logger,
            skip_docs=args.skip_docs,
            config_path=cfg_path_str,
        )

    if _is_session11_mode(cfg_file, raw_yaml):
        cfg_path_str = str(cfg_file) if cfg_file is not None else "configs/session11.yaml"
        return _run_session11_mode(
            cfg=cfg,
            profile=profile,
            mode=args.mode,
            logger=logger,
            skip_docs=args.skip_docs,
            config_path=cfg_path_str,
            force_rebuild=args.force_rebuild,
        )

    if _is_session10_mode(cfg_file, raw_yaml):
        cfg_path_str = str(cfg_file) if cfg_file is not None else "configs/session10.yaml"
        return _run_session10_mode(
            cfg=cfg,
            profile=profile,
            mode=args.mode,
            logger=logger,
            skip_docs=args.skip_docs,
            config_path=cfg_path_str,
            force_rebuild=args.force_rebuild,
        )

    if _is_session9_mode(cfg_file, raw_yaml):
        cfg_path_str = str(cfg_file) if cfg_file is not None else "configs/session9.yaml"
        return _run_session9_mode(
            cfg=cfg,
            profile=profile,
            mode=args.mode,
            logger=logger,
            skip_docs=args.skip_docs,
            config_path=cfg_path_str,
            force_rebuild=args.force_rebuild,
        )

    if _is_session8_mode(cfg_file, raw_yaml):
        cfg_path_str = str(cfg_file) if cfg_file is not None else "configs/session8.yaml"
        return _run_session8_mode(
            cfg=cfg,
            profile=profile,
            mode=args.mode,
            logger=logger,
            skip_docs=args.skip_docs,
            config_path=cfg_path_str,
            force_rebuild=args.force_rebuild,
        )

    if _is_session6_mode(cfg_file, raw_yaml):
        cfg_path_str = str(cfg_file) if cfg_file is not None else "configs/session6.yaml"
        if args.mode == "train":
            summary = _run_session6_train(
                cfg=cfg,
                profile=profile,
                logger=logger,
                config_path=cfg_path_str,
                force_rebuild=args.force_rebuild,
            )
            print(
                f"Session 6 Train complete | "
                f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
                f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
                f"l2={summary['layer2_ensemble']['mean_298']:.5f} | "
                f"cal_src={summary['calibration_source']}"
            )
            return 0

        if args.mode == "evaluate":
            summary = _run_session6_evaluate(
                cfg=cfg, profile=profile, logger=logger, config_path=cfg_path_str
            )
            print(
                f"Session 6 Evaluate complete | "
                f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
                f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
                f"l2={summary['layer2_ensemble']['mean_298']:.5f} | "
                f"test_kept={summary['anti_drift_primary']['test_kept_pct']:.2f}% | "
                f"cal_src={summary['calibration_source']}"
            )
            return 0

        if args.mode == "report":
            _run_session6_report_generation(
                cfg=cfg,
                profile=profile,
                logger=logger,
                config_path=cfg_path_str,
                skip_docs=args.skip_docs,
            )
            return 0

        # --mode full (Session 6): train -> evaluate -> report
        _run_session6_train(
            cfg=cfg,
            profile=profile,
            logger=logger,
            config_path=cfg_path_str,
            force_rebuild=args.force_rebuild,
        )
        summary = _run_session6_evaluate(
            cfg=cfg, profile=profile, logger=logger, config_path=cfg_path_str
        )
        print(
            f"Session 6 Full pipeline complete | "
            f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
            f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
            f"l2={summary['layer2_ensemble']['mean_298']:.5f} | "
            f"cal_src={summary['calibration_source']}"
        )
        _run_session6_report_generation(
            cfg=cfg,
            profile=profile,
            logger=logger,
            config_path=cfg_path_str,
            skip_docs=args.skip_docs,
        )
        return 0

    is_s4 = _is_session4_mode(cfg_file, raw_yaml)

    if not is_s4:
        from src.models.base import load_session2_settings
        from src.optimization.iterative_search import (
            rebuild_final_artifacts_from_saved,
            run_autonomous_optimization_loop,
        )

        s2 = load_session2_settings(cfg, config_path=cfg_file)
        models_dir = Path(s2["models_dir"])

        if args.mode == "train":
            _ensure_session1_cache(cfg, profile, logger, force_rebuild=args.force_rebuild)
            results = _train_all_7_families_session2(cfg, profile, logger, force_rebuild_cache=args.force_rebuild)
            print(f"Trained and saved {len(results)} Session 2 models to {models_dir}")
            return 0

        if args.mode == "evaluate":
            _ensure_session1_cache(cfg, profile, logger, force_rebuild=False)
            summary = rebuild_final_artifacts_from_saved(cfg=cfg, profile=profile, s2_settings=s2)
            print(
                f"Evaluate complete | "
                f"nested_primary={summary['nested_primary']['mean_298']:.4f} | "
                f"full_primary={summary['full_primary']['mean_298']:.4f} | "
                f"full_hedge={summary['full_hedge']['mean_298']:.4f} | "
                f"l2={summary['layer2_ensemble']['mean_298']:.4f}"
            )
            _run_session2_report_generation(cfg, profile, logger, skip_docs=args.skip_docs)
            return 0

        if args.mode == "report":
            _run_session2_report_generation(cfg, profile, logger, skip_docs=args.skip_docs)
            return 0

        _ensure_session1_cache(cfg, profile, logger, force_rebuild=args.force_rebuild)
        base_results = _train_all_7_families_session2(cfg, profile, logger, force_rebuild_cache=args.force_rebuild)
        summary = run_autonomous_optimization_loop(
            cfg=cfg, profile=profile, base_results=base_results, s2_settings=s2, dry_run=False
        )
        print(
            f"Session 2 full optimization complete | "
            f"nested_primary={summary['nested_primary']['mean_298']:.4f} | "
            f"full_primary={summary['full_primary']['mean_298']:.4f} | "
            f"full_hedge={summary['full_hedge']['mean_298']:.4f} | "
            f"l2={summary['layer2_ensemble']['mean_298']:.4f}"
        )
        _run_session2_report_generation(cfg, profile, logger, skip_docs=args.skip_docs)
        return 0

    # Session 4 mode (default for full/train/evaluate/report)
    from src.optimization import iterative_search as s4_iter

    load_s4_fn = getattr(s4_iter, "load_session4_settings", None)
    if callable(load_s4_fn):
        s4_settings = load_s4_fn(cfg, config_path=cfg_file)
    else:
        s4_settings = dict(raw_yaml)

    models_s4_dir = Path(
        s4_settings.get("models_s4_dir", s4_settings.get("models_dir", cfg.project_root / "artifacts" / "session4" / "models"))
    )

    if args.mode == "train":
        _ensure_session1_cache(cfg, profile, logger, force_rebuild=args.force_rebuild)
        results = _train_all_8_families_session4(
            cfg, profile, logger, s4_settings=s4_settings, force_rebuild_cache=args.force_rebuild
        )
        print(f"Trained and saved {len(results)} Session 4 models to {models_s4_dir}")
        return 0

    if args.mode == "evaluate":
        _ensure_session1_cache(cfg, profile, logger, force_rebuild=False)
        rebuild_s4_fn = getattr(s4_iter, "rebuild_session4_artifacts_from_saved")
        summary = rebuild_s4_fn(cfg=cfg, profile=profile, s4_settings=s4_settings)
        print(
            f"Session 4 Evaluate complete | "
            f"nested_primary={summary['nested_primary']['mean_298']:.4f} | "
            f"full_primary={summary['full_primary']['mean_298']:.4f} | "
            f"full_hedge={summary['full_hedge']['mean_298']:.4f} | "
            f"l2={summary['layer2_ensemble']['mean_298']:.4f}"
        )
        _run_session4_report_generation(cfg, profile, logger, skip_docs=args.skip_docs)
        return 0

    if args.mode == "report":
        _run_session4_report_generation(cfg, profile, logger, skip_docs=args.skip_docs)
        return 0

    # --mode full (Session 4)
    _ensure_session1_cache(cfg, profile, logger, force_rebuild=args.force_rebuild)
    base_results = _train_all_8_families_session4(
        cfg, profile, logger, s4_settings=s4_settings, force_rebuild_cache=args.force_rebuild
    )
    run_s4_fn = getattr(s4_iter, "run_session4_autonomous_optimization")
    summary = run_s4_fn(cfg=cfg, profile=profile, base_results=base_results, s4_settings=s4_settings)
    print(
        f"Session 4 full optimization complete | "
        f"nested_primary={summary['nested_primary']['mean_298']:.4f} | "
        f"full_primary={summary['full_primary']['mean_298']:.4f} | "
        f"full_hedge={summary['full_hedge']['mean_298']:.4f} | "
        f"l2={summary['layer2_ensemble']['mean_298']:.4f}"
    )
    _run_session4_report_generation(cfg, profile, logger, skip_docs=args.skip_docs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
