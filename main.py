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


def _resolve_profile(profile_arg: str, force_cpu_flag: bool = False) -> RuntimeProfile:
    if force_cpu_flag or profile_arg == "laptop":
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


def _is_session13_m5_mode(cfg_file: Path | str | None, raw_yaml: dict[str, Any] | None = None) -> bool:
    if cfg_file is not None:
        p = Path(cfg_file)
        if "session13" in p.name.lower():
            return True
        if raw_yaml is None and p.exists():
            loaded = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            raw_yaml = loaded if isinstance(loaded, dict) else {}
    ry = raw_yaml or {}
    return bool("artifacts_s13_dir" in ry or "optimization_s13_m5" in ry or "llm_vocab_m5" in ry)


def _is_session12_5_m5_mode(cfg_file: Path | str | None, raw_yaml: dict[str, Any] | None = None) -> bool:
    if _is_session13_m5_mode(cfg_file, raw_yaml):
        return False
    if cfg_file is not None:
        p = Path(cfg_file)
        if "session12_5" in p.name.lower():
            return True
        if raw_yaml is None and p.exists():
            loaded = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            raw_yaml = loaded if isinstance(loaded, dict) else {}
    ry = raw_yaml or {}
    return bool("artifacts_s12_5_dir" in ry or "optimization_s12_5_m5" in ry)


def _is_session12_m5_mode(cfg_file: Path | str | None, raw_yaml: dict[str, Any] | None = None) -> bool:
    if _is_session13_m5_mode(cfg_file, raw_yaml) or _is_session12_5_m5_mode(cfg_file, raw_yaml):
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
            "session10.yaml",
            "session11.yaml",
        }:
            return False
        if "session12" in p.name.lower() or "m5" in p.name.lower():
            return True
        if raw_yaml is None and p.exists():
            loaded = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            raw_yaml = loaded if isinstance(loaded, dict) else {}
    ry = raw_yaml or {}
    return bool(
        "artifacts_s12_dir" in ry
        or "optimization_s12_m5" in ry
        or "llm_qlora_m5" in ry
    )


def _is_session11_mode(cfg_file: Path | str | None, raw_yaml: dict[str, Any] | None = None) -> bool:
    if _is_session12_5_m5_mode(cfg_file, raw_yaml) or _is_session12_m5_mode(cfg_file, raw_yaml):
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


def _run_session12_m5_report_generation(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    logger: logging.Logger,
    config_path: str | Path,
    skip_docs: bool = False,
    compile_pdf: bool = True,
) -> dict[str, Any]:
    from scripts.generate_session12_m5_audit_xlsx import generate_session12_m5_audit_workbook
    from scripts.generate_session12_m5_figures import generate_all_session12_m5_figures
    from src.optimization.caruana_ensemble import load_session12_m5_settings

    s12_settings = load_session12_m5_settings(cfg, config_path=config_path)
    s12_dir = Path(s12_settings["artifacts_s12_dir"])
    ens_path = s12_dir / "ensemble_summary.json"
    summary_payload: dict[str, Any] = {"session": "session12_m5_llm_qlora"}
    if ens_path.exists():
        summary_payload["ensemble"] = json.loads(ens_path.read_text(encoding="utf-8"))

    with resource_monitor("generate_session12_m5_figures", logger=logger):
        fig_paths = generate_all_session12_m5_figures(cfg=cfg, config_path=config_path)
        logger.info("Generated %d Method-5 / Session 12 figures.", len(fig_paths))

    with resource_monitor("generate_session12_m5_audit_xlsx", logger=logger):
        xlsx_path, xlsx_info = generate_session12_m5_audit_workbook(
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


def _run_session12_m5_mode(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    mode: str,
    logger: logging.Logger,
    skip_docs: bool,
    config_path: str | Path,
    force_rebuild: bool = False,
) -> int:
    from src.optimization.caruana_ensemble import (
        load_session12_m5_settings,
        run_session12_m5_caruana_pipeline,
    )

    s12_settings = load_session12_m5_settings(cfg, config_path=config_path)
    s12_dir = Path(s12_settings["artifacts_s12_dir"])

    if mode == "evaluate":
        with resource_monitor("session12_m5_caruana_evaluate_only", logger=logger):
            summary = run_session12_m5_caruana_pipeline(
                cfg=cfg, profile=profile, config_path=config_path, eval_only=True
            )
        print(
            f"Method-5 / Session 12 Evaluate complete | "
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
        eval_only_flag = (s12_dir / "optimization_log.json").exists()
        with resource_monitor("session12_m5_caruana_pipeline", logger=logger):
            summary = run_session12_m5_caruana_pipeline(
                cfg=cfg,
                profile=profile,
                config_path=config_path,
                eval_only=eval_only_flag,
            )
        print(
            f"Method-5 / Session 12 Report pipeline complete | "
            f"calibration_source={summary['calibration_source']} | "
            f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
            f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
            f"l2={summary['layer2_ensemble']['mean_298']:.5f} | "
            f"cal_ll={summary['nested_primary']['logloss_cal']:.5f} | "
            f"alpha*={summary['selected_alpha']:.2f} | "
            f"gate_passed={summary['gate_passed']}"
        )
        _run_session12_m5_report_generation(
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
    if profile.use_gpu:
        from src.models.llm_qlora_ranker import train_or_load_session12_all_llms

        with resource_monitor("session12_m5_wp2_llm_qlora", logger=logger):
            train_or_load_session12_all_llms(
                cfg=cfg,
                profile=profile,
                config_path=config_path,
                force_retrain=bool(force_rebuild),
            )
    else:
        logger.info("CPU/Laptop profile: using cached M5 LLM .npz/.json artifacts without loading LLM weights.")

    with resource_monitor("session12_m5_wp3_caruana_train", logger=logger):
        summary = run_session12_m5_caruana_pipeline(
            cfg=cfg, profile=profile, config_path=config_path, eval_only=False
        )
    print(
        f"Method-5 / Session 12 {mode.capitalize()} complete | "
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
    _run_session12_m5_report_generation(
        cfg=cfg,
        profile=profile,
        logger=logger,
        config_path=config_path,
        skip_docs=skip_docs,
        compile_pdf=(mode == "full"),
    )
    return 0


def _run_session12_5_m5_mode(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    mode: str,
    logger: logging.Logger,
    skip_docs: bool,
    config_path: str | Path,
) -> int:
    from src.optimization.caruana_ensemble import (
        load_session12_5_m5_settings,
        run_session12_5_m5_caruana_pipeline,
    )

    s12_5 = load_session12_5_m5_settings(cfg, config_path=config_path)
    s12_5_dir = Path(s12_5["artifacts_s12_5_dir"])

    if mode == "evaluate":
        with resource_monitor("session12_5_m5_caruana_evaluate_only", logger=logger):
            summary = run_session12_5_m5_caruana_pipeline(
                cfg=cfg,
                profile=profile,
                config_path=config_path,
                eval_only=True,
            )
        print(
            f"Method-5 / Session 12.5 Evaluate complete | "
            f"calibration_source={summary['calibration_source']} | "
            f"calibration_mode={summary.get('calibration_mode')} | "
            f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
            f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
            f"l2={summary['layer2_ensemble']['mean_298']:.5f} | "
            f"cal_ll={summary['nested_primary']['logloss_cal']:.5f} | "
            f"q_gap_100={summary.get('exp_actual_q_gap_at_100pct', 0.0):.5f} | "
            f"test_kept={summary['forensic_primary']['test_kept_pct']:.2f}% | "
            f"hedge_kept={summary['forensic_hedge']['test_kept_pct']:.2f}% | "
            f"alpha*={summary['selected_alpha']:.2f} | "
            f"gate_passed={summary['gate_passed']}"
        )
        return 0

    if mode == "report":
        eval_only_flag = (s12_5_dir / "optimization_log.json").exists()
        with resource_monitor("session12_5_m5_caruana_pipeline", logger=logger):
            summary = run_session12_5_m5_caruana_pipeline(
                cfg=cfg,
                profile=profile,
                config_path=config_path,
                eval_only=eval_only_flag,
            )
        print(
            f"Method-5 / Session 12.5 Report pipeline complete | "
            f"calibration_mode={summary.get('calibration_mode')} | "
            f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
            f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
            f"l2={summary['layer2_ensemble']['mean_298']:.5f} | "
            f"cal_ll={summary['nested_primary']['logloss_cal']:.5f} | "
            f"q_gap_100={summary.get('exp_actual_q_gap_at_100pct', 0.0):.5f} | "
            f"alpha*={summary['selected_alpha']:.2f} | "
            f"gate_passed={summary['gate_passed']}"
        )
        s12_base_cfg = cfg.project_root / "configs" / "session12_m5.yaml"
        _run_session12_m5_report_generation(
            cfg=load_config(s12_base_cfg) if s12_base_cfg.exists() else cfg,
            profile=profile,
            logger=logger,
            config_path=s12_base_cfg if s12_base_cfg.exists() else config_path,
            skip_docs=skip_docs,
            compile_pdf=True,
        )
        return 0

    # --mode train / full (CPU-only from cached S12 LLM artifacts, 0 GPU retraining)
    with resource_monitor("session12_5_m5_caruana_train", logger=logger):
        summary = run_session12_5_m5_caruana_pipeline(
            cfg=cfg, profile=profile, config_path=config_path, eval_only=False
        )
    print(
        f"Method-5 / Session 12.5 {mode.capitalize()} complete | "
        f"calibration_mode={summary.get('calibration_mode')} | "
        f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
        f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
        f"l2={summary['layer2_ensemble']['mean_298']:.5f} | "
        f"cal_ll={summary['nested_primary']['logloss_cal']:.5f} | "
        f"q_gap_100={summary.get('exp_actual_q_gap_at_100pct', 0.0):.5f} | "
        f"alpha*={summary['selected_alpha']:.2f} | "
        f"gate_passed={summary['gate_passed']}"
    )
    s12_base_cfg = cfg.project_root / "configs" / "session12_m5.yaml"
    _run_session12_m5_report_generation(
        cfg=load_config(s12_base_cfg) if s12_base_cfg.exists() else cfg,
        profile=profile,
        logger=logger,
        config_path=s12_base_cfg if s12_base_cfg.exists() else config_path,
        skip_docs=skip_docs,
        compile_pdf=(mode == "full"),
    )
    return 0


def _run_session13_m5_report_generation(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    logger: logging.Logger,
    config_path: str | Path,
    skip_docs: bool = False,
    compile_pdf: bool = True,
) -> dict[str, Any]:
    from scripts.generate_session13_m5_audit_xlsx import generate_session13_m5_audit_workbook
    from scripts.generate_session13_m5_figures import generate_all_session13_m5_figures
    from src.optimization.caruana_ensemble import load_session13_m5_settings

    s13_settings = load_session13_m5_settings(cfg, config_path=config_path)
    s13_dir = Path(s13_settings["artifacts_s13_dir"])
    ens_path = s13_dir / "ensemble_summary.json"
    summary_payload: dict[str, Any] = {"session": "session13_m5_vocab_logit_llm"}
    if ens_path.exists():
        summary_payload["ensemble"] = json.loads(ens_path.read_text(encoding="utf-8"))

    with resource_monitor("generate_session13_m5_figures", logger=logger):
        fig_paths = generate_all_session13_m5_figures(cfg=cfg, config_path=config_path)
        logger.info("Generated %d Method-5 / Session 13 figures.", len(fig_paths))

    with resource_monitor("generate_session13_m5_audit_xlsx", logger=logger):
        xlsx_path, xlsx_info = generate_session13_m5_audit_workbook(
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


def _run_session13_m5_mode(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    mode: str,
    logger: logging.Logger,
    skip_docs: bool,
    config_path: str | Path,
    force_rebuild: bool = False,
) -> int:
    from src.optimization.caruana_ensemble import (
        load_session13_m5_settings,
        run_session13_m5_caruana_pipeline,
    )

    s13_settings = load_session13_m5_settings(cfg, config_path=config_path)
    s13_dir = Path(s13_settings["artifacts_s13_dir"])

    if mode == "evaluate":
        with resource_monitor("session13_m5_caruana_evaluate_only", logger=logger):
            summary = run_session13_m5_caruana_pipeline(
                cfg=cfg, profile=profile, config_path=config_path, eval_only=True
            )
        print(
            f"Method-5 / Session 13 Evaluate complete | "
            f"calibration_mode={summary.get('calibration_mode')} | "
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
        eval_only_flag = (s13_dir / "optimization_log.json").exists()
        with resource_monitor("session13_m5_caruana_pipeline", logger=logger):
            summary = run_session13_m5_caruana_pipeline(
                cfg=cfg,
                profile=profile,
                config_path=config_path,
                eval_only=eval_only_flag,
            )
        print(
            f"Method-5 / Session 13 Report pipeline complete | "
            f"calibration_mode={summary.get('calibration_mode')} | "
            f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
            f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
            f"l2={summary['layer2_ensemble']['mean_298']:.5f} | "
            f"cal_ll={summary['nested_primary']['logloss_cal']:.5f} | "
            f"alpha*={summary['selected_alpha']:.2f} | "
            f"gate_passed={summary['gate_passed']}"
        )
        _run_session13_m5_report_generation(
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
    if profile.use_gpu:
        from src.models.llm_vocab_logit_ranker import (
            build_wp2_s13_comparison,
            train_or_load_session13_all_llms,
        )

        with resource_monitor("session13_m5_wp2_vocab_logit_llms", logger=logger):
            train_or_load_session13_all_llms(
                cfg=cfg,
                profile=profile,
                config_path=config_path,
                force_retrain=bool(force_rebuild),
                include_nemotron_seed2=True,
            )
            build_wp2_s13_comparison(cfg=cfg, config_path=config_path)
    else:
        logger.info("CPU/Laptop profile: using cached M5-S13 .npz/.json artifacts without touching ../llmmodels.")

    with resource_monitor("session13_m5_wp3_caruana_train", logger=logger):
        summary = run_session13_m5_caruana_pipeline(
            cfg=cfg, profile=profile, config_path=config_path, eval_only=False
        )
    print(
        f"Method-5 / Session 13 {mode.capitalize()} complete | "
        f"calibration_mode={summary.get('calibration_mode')} | "
        f"nested_primary={summary['nested_primary']['mean_298']:.5f} | "
        f"nested_hedge={summary['nested_hedge']['mean_298']:.5f} | "
        f"l2={summary['layer2_ensemble']['mean_298']:.5f} | "
        f"cal_ll={summary['nested_primary']['logloss_cal']:.5f} | "
        f"test_kept={summary['forensic_primary']['test_kept_pct']:.2f}% | "
        f"hedge_kept={summary['forensic_hedge']['test_kept_pct']:.2f}% | "
        f"alpha*={summary['selected_alpha']:.2f} | "
        f"gate_passed={summary['gate_passed']}"
    )
    _run_session13_m5_report_generation(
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
        choices=["auto", "laptop", "pc"],
        default="auto",
        help="Hardware runtime profile (laptop forces CPU; auto/pc uses CUDA GPU if available).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Global deterministic random seed.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument(
        "--force-cpu",
        "--cpu",
        dest="force_cpu",
        action="store_true",
        help="Alias for --profile laptop (force CPU execution).",
    )
    parser.add_argument("--force-rebuild", action="store_true", help="Force rebuild feature/OOF caches.")
    parser.add_argument("--skip-docs", action="store_true", help="Skip README/Uptodate/requirement sync.")
    args = parser.parse_args(argv)

    logger = _configure_logging(verbose=True)
    profile = _resolve_profile(args.profile, force_cpu_flag=args.force_cpu)
    cfg, cfg_file, raw_yaml = _resolve_config(args.mode, args.config, seed=args.seed)
    set_global_determinism(cfg.seed, use_gpu=profile.use_gpu)
    _print_hardware_banner(profile, cfg.seed, args.mode)

    if args.mode == "session1":
        return _run_session1_mode(cfg=cfg, profile=profile, logger=logger, skip_docs=args.skip_docs)

    if _is_session13_m5_mode(cfg_file, raw_yaml):
        cfg_path_str = str(cfg_file) if cfg_file is not None else "configs/session13_m5.yaml"
        return _run_session13_m5_mode(
            cfg=cfg,
            profile=profile,
            mode=args.mode,
            logger=logger,
            skip_docs=args.skip_docs,
            config_path=cfg_path_str,
            force_rebuild=args.force_rebuild,
        )

    if _is_session12_5_m5_mode(cfg_file, raw_yaml):
        cfg_path_str = str(cfg_file) if cfg_file is not None else "configs/session12_5_m5.yaml"
        return _run_session12_5_m5_mode(
            cfg=cfg,
            profile=profile,
            mode=args.mode,
            logger=logger,
            skip_docs=args.skip_docs,
            config_path=cfg_path_str,
        )

    if _is_session12_m5_mode(cfg_file, raw_yaml):
        cfg_path_str = str(cfg_file) if cfg_file is not None else "configs/session12_m5.yaml"
        return _run_session12_m5_mode(
            cfg=cfg,
            profile=profile,
            mode=args.mode,
            logger=logger,
            skip_docs=args.skip_docs,
            config_path=cfg_path_str,
            force_rebuild=args.force_rebuild,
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
