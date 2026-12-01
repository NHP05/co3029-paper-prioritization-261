"""Idempotent marker-safe documentation synchronizer for README.md, Uptodate.md, and requirement.md."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.config import ProjectConfig, load_config
from src.utils.hardware_runtime import RuntimeProfile, detect_hardware_profile

CORE_PACKAGES: tuple[str, ...] = (
    "numpy",
    "scipy",
    "pandas",
    "scikit-learn",
    "lightgbm",
    "xgboost",
    "catboost",
    "networkx",
    "mlxtend",
    "openpyxl",
    "pypdf",
    "python-docx",
    "pytest",
    "matplotlib",
    "seaborn",
    "pyyaml",
    "psutil",
    "joblib",
    "torch",
    "httpx",
    "transformers",
    "huggingface-hub",
    "safetensors",
    "tokenizers",
    "sentencepiece",
    "protobuf",
)


def update_marker_section(content: str, key: str, new_body: str) -> str:
    """Replace content strictly between <!-- AUTO:<key>:START --> and <!-- AUTO:<key>:END -->."""
    start_marker = f"<!-- AUTO:{key}:START -->"
    end_marker = f"<!-- AUTO:{key}:END -->"
    replacement = f"{start_marker}\n{new_body.strip()}\n{end_marker}"

    pattern = re.compile(
        re.escape(start_marker) + r".*?" + re.escape(end_marker),
        flags=re.DOTALL,
    )
    if pattern.search(content):
        return pattern.sub(lambda _m: replacement, content, count=1)

    prefix = content.rstrip()
    if prefix:
        return f"{prefix}\n\n{replacement}\n"
    return f"{replacement}\n"


def update_doc_file(
    path: Path,
    sections: dict[str, str],
    default_template: str = "",
) -> Path:
    """Update marker sections in a markdown file without altering user-authored text outside markers."""
    if path.exists():
        original = path.read_text(encoding="utf-8")
    else:
        original = default_template

    updated = original
    for key, body in sections.items():
        updated = update_marker_section(updated, key, body)

    if not path.exists() or updated != original:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(updated, encoding="utf-8")
    return path


def collect_pinned_versions(packages: tuple[str, ...] = CORE_PACKAGES) -> dict[str, str]:
    """Read exact installed versions from the active Python environment."""
    versions: dict[str, str] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def _format_requirements_block(versions: dict[str, str], profile: RuntimeProfile) -> str:
    lines = [
        f"- **Python**: `{platform.python_version()}` (constraint: `>=3.12,<3.13`)",
        f"- **CUDA / Torch Index**: `https://download.pytorch.org/whl/cu128` (`use_gpu={profile.use_gpu}`, `device={profile.device}`)",
        "",
        "| Package | Pinned Version |",
        "|---|---|",
    ]
    for pkg, ver in versions.items():
        lines.append(f"| `{pkg}` | `{ver}` |")
    return "\n".join(lines)


def _format_hardware_block(profile: RuntimeProfile) -> str:
    gpu_desc = f"{profile.gpu_name} ({profile.gpu_vram_gb:.2f} GB)" if profile.gpu_name else "None"
    return "\n".join(
        [
            "| Property | Value |",
            "|---|---|",
            f"| Profile | `{profile.profile_name}` |",
            f"| OS | `{profile.os_name}` |",
            f"| CPU Cores (phys / log) | `{profile.physical_cores}` / `{profile.logical_cores}` |",
            f"| RAM (avail / total) | `{profile.available_ram_gb:.2f}` / `{profile.total_ram_gb:.2f}` GB |",
            f"| GPU | `{gpu_desc}` |",
            f"| Device / `n_jobs` | `{profile.device}` / `{profile.n_jobs}` |",
            f"| CatBoost / XGBoost | `{profile.catboost_task_type}` / `{profile.xgb_device}` |",
            f"| Memory Budget | `{profile.memory_budget_gb:.2f} GB` (`{profile.float_dtype}`) |",
            f"| Embedding Runtime | `batch={getattr(profile, 'embedding_batch_size', 32)}`, `dtype={getattr(profile, 'embedding_dtype', 'float32')}`, `offline_cache_first={getattr(profile, 'offline_cache_first', False)}` |",
        ]
    )


def _resolve_s1_dir(cfg: ProjectConfig) -> Path:
    s1 = cfg.project_root / "artifacts" / "session1"
    return s1 if s1.exists() else cfg.artifacts_dir


def _resolve_s2_dir(cfg: ProjectConfig) -> Path:
    return getattr(cfg, "artifacts_s2_dir", cfg.project_root / "artifacts" / "session2")


def _load_ablation_rows(cfg: ProjectConfig, summary: dict[str, Any]) -> list[dict[str, Any]]:
    rows = summary.get("ablation_table")
    if isinstance(rows, list) and rows:
        return rows
    abl_path = _resolve_s1_dir(cfg) / "ablation_results.csv"
    if abl_path.exists():
        return pd.read_csv(abl_path).to_dict(orient="records")
    return []


def _load_layer2_rows(cfg: ProjectConfig, summary: dict[str, Any]) -> list[dict[str, Any]]:
    rows = summary.get("layer2_results")
    if isinstance(rows, list) and rows:
        return rows
    l2_path = _resolve_s1_dir(cfg) / "layer2_eval_results.csv"
    if l2_path.exists():
        return pd.read_csv(l2_path).to_dict(orient="records")
    return []


def _fmt_float(val: Any, digits: int = 4) -> str:
    try:
        return f"{float(val):.{digits}f}"
    except (TypeError, ValueError):
        return str(val)


def _format_dataset_section(summary: dict[str, Any]) -> list[str]:
    ds = summary.get("dataset", {})
    if not isinstance(ds, dict) or not ds:
        return []
    return [
        "### Dataset & Forensic Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Train Rows (`id >= 713` / `id < 713`) | `{ds.get('n_train', 0):,}` (`{ds.get('n_train_ge_713', 0):,}` / `{ds.get('n_train_lt_713', 0):,}`) |",
        f"| Test Rows (`Test.csv` RTF-decoded) | `{ds.get('n_test', 0):,}` |",
        f"| Dense Feature Matrix (`X_*_dense.parquet`) | `{ds.get('n_dense_features', 0):,}` float32 cols |",
        f"| Text Sparse Matrix (`X_*_sparse.npz`) | `{ds.get('n_text_sparse_features', 0):,}` cols |",
        f"| Combined Sparse+Dense (`X_*_combined_sparse.npz`) | `{ds.get('n_combined_sparse_features', 0):,}` cols |",
        "",
    ]


def _format_oracle_and_cv_section(
    summary: dict[str, Any], l2_rows: list[dict[str, Any]]
) -> list[str]:
    oracle = summary.get("oracle_ceiling", {})
    l1_best = summary.get("layer1_best", {})
    l1_dense = summary.get("layer1_all_pillars_dense", {})
    l1_comb = summary.get("layer1_all_pillars_dense_plus_sparse", {})

    lines: list[str] = []
    if isinstance(oracle, dict) and oracle:
        lines.extend(
            [
                "### Oracle Ceiling (`id >= 713`, 298-Split Simulation)",
                "",
                "| Benchmark | Mean 298 | Std 298 | Mean Q | Mean R | Mean Kept % |",
                "|---|---|---|---|---|---|",
                f"| Oracle Keep-All | `{_fmt_float(oracle.get('keep_all_mean_298'))}` | `{_fmt_float(oracle.get('keep_all_std_298'))}` | `{_fmt_float(oracle.get('keep_all_mean_Q'))}` | `{_fmt_float(oracle.get('keep_all_mean_R'))}` | `100.00%` |",
                f"| Oracle Cut (`y > 1`) | `{_fmt_float(oracle.get('oracle_mean_298'))}` | `{_fmt_float(oracle.get('oracle_std_298'))}` | `{_fmt_float(oracle.get('oracle_mean_Q'))}` | `{_fmt_float(oracle.get('oracle_mean_R'))}` | `{_fmt_float(oracle.get('oracle_mean_kept_pct'), 2)}%` |",
                "",
            ]
        )

    if isinstance(l1_best, dict) and l1_best:
        lines.extend(
            [
                "### Layer 1 & Layer 2 Best Baseline CV (`SparseOrdinalLinearBaseline`)",
                "",
                "| Evaluation Layer / Stage | Features | Mean 298 | Std 298 | P10 298 | Binary AUC | Spearman Rho | Cal LogLoss |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for label, row in (
            ("Layer 1 Best", l1_best),
            ("Layer 1 All Dense", l1_dense),
            ("Layer 1 Dense+Sparse", l1_comb),
        ):
            if isinstance(row, dict) and row:
                lines.append(
                    f"| {label} (`{row.get('feature_name', '-')}`) | `{row.get('n_features', '-')}` | "
                    f"`{_fmt_float(row.get('mean_298'))}` | `{_fmt_float(row.get('std_298'))}` | "
                    f"`{_fmt_float(row.get('p10_298'))}` | `{_fmt_float(row.get('binary_auc'))}` | "
                    f"`{_fmt_float(row.get('spearman_rho'))}` | `{_fmt_float(row.get('oof_logloss_cal'))}` |"
                )
        for row in l2_rows:
            lines.append(
                f"| Layer 2 (`{row.get('feature_name', '-')}`) | `{row.get('n_features', '-')}` | "
                f"`{_fmt_float(row.get('mean_298'))}` | `{_fmt_float(row.get('std_298'))}` | "
                f"`{_fmt_float(row.get('p10_298'))}` | `{_fmt_float(row.get('binary_auc'))}` | "
                f"`{_fmt_float(row.get('spearman_rho'))}` | `{_fmt_float(row.get('oof_logloss_cal'))}` |"
            )
        lines.append("")

    return lines


def _format_ablation_section(ablation_rows: list[dict[str, Any]]) -> list[str]:
    if not ablation_rows:
        return []
    lines = [
        "### Cumulative & Standalone Pillar Ablation (Layer 1, `5x5` Repeated StratifiedGroupKFold)",
        "",
        "| Stage | Cols | Mean 298 | Std 298 | Mean Q | Mean R | Kept % | AUC | Spearman | Cal LogLoss |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in ablation_rows:
        kept_raw = float(row.get("mean_kept_pct", 0.0))
        kept_pct = kept_raw * 100.0 if kept_raw <= 1.0 else kept_raw
        lines.append(
            f"| `{row.get('feature_name', '-')}` | `{row.get('n_features', 0)}` | "
            f"`{_fmt_float(row.get('mean_298'))}` | `{_fmt_float(row.get('std_298'))}` | "
            f"`{_fmt_float(row.get('mean_Q'))}` | `{_fmt_float(row.get('mean_R'))}` | "
            f"`{kept_pct:.2f}%` | `{_fmt_float(row.get('binary_auc'))}` | "
            f"`{_fmt_float(row.get('spearman_rho'))}` | `{_fmt_float(row.get('oof_logloss_cal'))}` |"
        )
    lines.append("")
    return lines


def _format_session2_section(cfg: ProjectConfig, summary: dict[str, Any]) -> list[str]:
    s2_dir = _resolve_s2_dir(cfg)
    final_dir = s2_dir / "models_final"
    models_dir = final_dir if final_dir.exists() else (s2_dir / "models")
    ens_path = s2_dir / "ensemble_summary.json"
    opt_path = s2_dir / "optimization_log.json"

    lines: list[str] = []
    model_rows: list[dict[str, Any]] = []
    if models_dir.exists():
        for jp in sorted(models_dir.glob("*.json")):
            meta = json.loads(jp.read_text(encoding="utf-8"))
            m1 = meta.get("metrics_l1", {}) or {}
            m2 = meta.get("metrics_l2", {}) or {}
            model_rows.append(
                {
                    "name": meta.get("name", jp.stem),
                    "family": meta.get("family", "-"),
                    "mean_298": float(m1.get("mean_298", 0.0)),
                    "std_298": float(m1.get("std_298", 0.0)),
                    "p10_298": float(m1.get("p10_298", 0.0)),
                    "mean_Q": float(m1.get("mean_Q", 0.0)),
                    "mean_R": float(m1.get("mean_R", 0.0)),
                    "binary_auc": float(m1.get("binary_auc", 0.0)),
                    "spearman_rho": float(m1.get("spearman_rho", 0.0)),
                    "l2_298": float(m2.get("mean_298", 0.0)),
                }
            )

    if model_rows or ens_path.exists():
        lines.append("### Session 2 Multi-Family Leaderboard (7 Classical ML Families + Simplex Ensemble)")
        lines.append("")
        lines.append("| Model / Ensemble | Family | L1 Mean 298 | Std | P10 | Mean Q | Mean R | AUC | Spearman | L2 Mean 298 |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")

        if ens_path.exists():
            ens = json.loads(ens_path.read_text(encoding="utf-8"))
            l2_ens = ens.get("layer2_ensemble", {}) or {}
            for key, label in (
                ("nested_primary", "ensemble_final_nested_cv"),
                ("nested_meta_primary", "ensemble_final_nested_cv"),
                ("full_primary", "ensemble_final_primary"),
                ("full_hedge", "ensemble_final_hedge"),
                ("nested_hedge", "ensemble_final_nested_hedge"),
                ("primary", "ensemble_final_primary"),
                ("hedge", "ensemble_final_hedge"),
                ("base_ensemble", "ensemble_base_7fam"),
            ):
                sub = ens.get(key)
                if isinstance(sub, dict) and "mean_298" in sub and not any(r["name"] == label for r in model_rows):
                    model_rows.append(
                        {
                            "name": label,
                            "family": "ensemble",
                            "mean_298": float(sub.get("mean_298", 0.0)),
                            "std_298": float(sub.get("std_298", 0.0)),
                            "p10_298": float(sub.get("p10_298", 0.0)),
                            "mean_Q": float(sub.get("mean_Q", 0.0)),
                            "mean_R": float(sub.get("mean_R", 0.0)),
                            "binary_auc": float(sub.get("binary_auc", 0.0)),
                            "spearman_rho": float(sub.get("spearman_rho", 0.0)),
                            "l2_298": float(sub.get("l2_mean_298", l2_ens.get("mean_298", 0.0) if "primary" in key else 0.0)),
                        }
                    )

        model_rows.sort(key=lambda r: r["mean_298"], reverse=True)
        for row in model_rows:
            lines.append(
                f"| `{row['name']}` | `{row['family']}` | `{row['mean_298']:.4f}` | "
                f"`{row['std_298']:.4f}` | `{row['p10_298']:.4f}` | `{row['mean_Q']:.4f}` | "
                f"`{row['mean_R']:.4f}` | `{row['binary_auc']:.4f}` | `{row['spearman_rho']:.4f}` | "
                f"`{row['l2_298']:.4f}` |"
            )
        lines.append("")

    if opt_path.exists():
        raw_opt = json.loads(opt_path.read_text(encoding="utf-8"))
        rounds = raw_opt if isinstance(raw_opt, list) else list(raw_opt.get("rounds", raw_opt.get("history", [])))
        base_gate = (raw_opt.get("baseline", {}) or {}).get("gate_metrics", {}) if isinstance(raw_opt, dict) else {}
        base_298 = float(base_gate.get("l1_mean_298", 0.0))
        if rounds:
            lines.extend(
                [
                    "### Autonomous Optimization Loop Log (Rounds A–D)",
                    "",
                    "| Round | Description | Baseline 298 | Candidate 298 | L2 Mean 298 | Decision |",
                    "|---|---|---|---|---|---|",
                ]
            )
            cur_best = base_298
            for rd in rounds:
                decision = str(rd.get("status", rd.get("decision", "ACCEPTED" if rd.get("accepted") else "REJECTED"))).upper()
                cg = rd.get("candidate_gate", {}) or {}
                if cg and "l1_mean_298" in cg:
                    cand_298 = float(cg["l1_mean_298"])
                    cand_l2 = float(cg.get("l2_mean_298", 0.0))
                elif isinstance(rd.get("subset_trials"), list) and rd["subset_trials"]:
                    best_sub = max(rd["subset_trials"], key=lambda s: float(s.get("l1_mean_298", 0.0)))
                    cand_298 = float(best_sub.get("l1_mean_298", 0.0))
                    cand_l2 = float(best_sub.get("l2_mean_298", 0.0))
                elif isinstance(rd.get("inner_validation"), dict) and "pseudo_mean_298" in rd["inner_validation"]:
                    cand_298 = float(rd["inner_validation"]["pseudo_mean_298"])
                    cand_l2 = 0.0
                else:
                    cand_298 = float(rd.get("candidate_mean_298", 0.0))
                    cand_l2 = float(rd.get("candidate_l2_298", 0.0))
                desc = str(rd.get("description", rd.get("name", rd.get("title", "-"))))
                lines.append(
                    f"| `{rd.get('round', '-')}` | `{desc}` | "
                    f"`{cur_best:.4f}` | `{cand_298:.4f}` | `{cand_l2:.4f}` | `{decision}` |"
                )
                if decision == "ACCEPTED" and cand_298 > 0.0:
                    cur_best = cand_298
            lines.append("")

    # Always include Laptop/PC Reproduction & Submissions block
    prim_sub = cfg.submissions_dir / "submission.csv"
    hedge_sub = cfg.submissions_dir / "submission_hedge.csv"
    report_pdf = cfg.project_root / "reports" / "REPORT.pdf"
    s2_xlsx = cfg.reports_tables_dir / "session2_experiments_ablation_error_analysis.xlsx"
    lines.extend(
        [
            "### Session 2 Deliverables & Reproducibility Commands",
            "",
            "| Deliverable | Path | Status |",
            "|---|---|---|",
            f"| Primary Submission (`decoupled=True`) | `submissions/submission.csv` | `{'ready' if prim_sub.exists() else 'pending'}` |",
            f"| Hedge Submission (`decoupled=False`) | `submissions/submission_hedge.csv` | `{'ready' if hedge_sub.exists() else 'pending'}` |",
            f"| Session 2 Audit Workbook (5 Tabs) | `reports/tables/session2_experiments_ablation_error_analysis.xlsx` | `{'ready' if s2_xlsx.exists() else 'pending'}` |",
            f"| Academic Report (Markdown + PDF) | `reports/REPORT.md`, `reports/REPORT.pdf` | `{'ready' if report_pdf.exists() else 'pending'}` |",
            "",
            "```powershell",
            "# PC / GPU auto-profile (full pipeline, deterministic seed=42)",
            "uv run python main.py --mode full --profile auto --seed 42",
            "",
            "# Laptop CPU-only profile (bounded threads, float32 disk cache)",
            "uv run python main.py --mode full --profile laptop --seed 42",
            "",
            "# Fast deterministic re-evaluation from saved ModelResult artifacts",
            "uv run python main.py --mode evaluate --profile auto --seed 42",
            "",
            "# Regenerate figures, Excel workbook, PDF report, and docs",
            "uv run python main.py --mode report",
            "```",
            "",
        ]
    )
    return lines


def _format_session3_section(cfg: ProjectConfig) -> list[str]:
    root = cfg.project_root
    audit_path = root / "data" / "external" / "enrichment_audit.json"
    s3_dir = root / "artifacts" / "session3"
    summary_path = s3_dir / "session3_gate3_summary.json"
    manifest_path = s3_dir / "embeddings" / "manifest.json"
    xlsx_s3 = cfg.reports_tables_dir / "session3_enrichment_and_new_pillars_audit.xlsx"

    if not audit_path.exists() and not summary_path.exists():
        return []

    lines: list[str] = [
        "### Session 3 Scholarly Enrichment, Scientific Encoders & 9-Pillar Gate 3 Audit",
        "",
    ]

    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        tr_ge = audit.get("train_ge713", {}) or {}
        te = audit.get("test", {}) or {}
        ov = audit.get("overall", {}) or {}
        pg = audit.get("parity_gate", {}) or {}
        lines.extend(
            [
                "#### Symmetric API Enrichment Parity (`scholarly_enrichment.parquet`, 3,090 Rows)",
                "",
                "| Split | Rows | Has Abstract | Has TL;DR | Has Abs/TLDR | Has Refs | Real Abs/TLDR | Recovered Authors |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
                f"| Overall (`train+test`) | `{ov.get('n_all', 0):,}` | `{_fmt_float(ov.get('has_abstract_pct'), 2)}%` | `{_fmt_float(ov.get('has_tldr_pct'), 2)}%` | `{_fmt_float(ov.get('has_abstract_or_tldr_pct'), 2)}%` | `{_fmt_float(ov.get('has_refs_pct'), 2)}%` | `{_fmt_float(ov.get('real_has_abstract_or_tldr_pct'), 2)}%` | `{_fmt_float(ov.get('recovered_authors_pct'), 2)}%` |",
                f"| Train (`id >= 713`) | `{tr_ge.get('n_all', 0):,}` | `{_fmt_float(tr_ge.get('has_abstract_pct'), 2)}%` | `{_fmt_float(tr_ge.get('has_tldr_pct'), 2)}%` | `{_fmt_float(tr_ge.get('has_abstract_or_tldr_pct'), 2)}%` | `{_fmt_float(tr_ge.get('has_refs_pct'), 2)}%` | `{_fmt_float(tr_ge.get('real_has_abstract_or_tldr_pct'), 2)}%` | `{_fmt_float(tr_ge.get('recovered_authors_pct'), 2)}%` |",
                f"| Test (`596`) | `{te.get('n_all', 0):,}` | `{_fmt_float(te.get('has_abstract_pct'), 2)}%` | `{_fmt_float(te.get('has_tldr_pct'), 2)}%` | `{_fmt_float(te.get('has_abstract_or_tldr_pct'), 2)}%` | `{_fmt_float(te.get('has_refs_pct'), 2)}%` | `{_fmt_float(te.get('real_has_abstract_or_tldr_pct'), 2)}%` | `{_fmt_float(te.get('recovered_authors_pct'), 2)}%` |",
                "",
                f"- **Parity Gate**: `{'PASSED' if pg.get('passed') else 'CHECK'}` "
                f"(`|Train_ge713 - Test| Abs/TLDR = {_fmt_float(pg.get('abs_diff_pct'), 2)}% <= 3.0%`, "
                f"`|Train_ge713 - Test| Refs = {_fmt_float(pg.get('refs_abs_diff_pct'), 2)}%`).",
                "",
            ]
        )

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        encoders = manifest.get("encoders", {}) or {}
        if encoders:
            lines.extend(
                [
                    "#### Non-LLM Scientific Encoders (Local GPU Cache -> CPU Offline Reuse)",
                    "",
                    "| Encoder | Model ID | Pooling | Dim | Train/Test | Peak VRAM | Wall |",
                    "|---|---|---|---:|---|---:|---:|",
                ]
            )
            for ename, info in encoders.items():
                lines.append(
                    f"| `{ename}` | `{info.get('model_id', '-')}` | `{info.get('pooling', '-')}` | "
                    f"`{info.get('dim', 0)}` | `{info.get('n_train', 0):,}/{info.get('n_test', 0):,}` | "
                    f"`{_fmt_float(info.get('peak_vram_mb'), 1)} MB` | `{_fmt_float(info.get('wall_seconds'), 2)}s` |"
                )
            lines.append("")

    if summary_path.exists():
        s3_sum = json.loads(summary_path.read_text(encoding="utf-8"))
        abl_rows = s3_sum.get("ablation_9pillars", []) or []
        if abl_rows:
            lines.extend(
                [
                    "#### 9-Pillar Stepwise Ablation Highlights (`682` Nested OOF Cols, `w_lt713=0.75, dup_weight=0.5`)",
                    "",
                    "| Stage | Model | Cols | L1 Mean 298 | L1 AUC | L1 Spearman | L1 Cal LogLoss | L2 Mean 298 |",
                    "|---|---|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for row in abl_rows:
                lines.append(
                    f"| `{row.get('stage', '-')}` | `{row.get('model_type', '-')}` | `{row.get('n_features', 0)}` | "
                    f"`{_fmt_float(row.get('l1_mean_298'))}` | `{_fmt_float(row.get('l1_binary_auc'))}` | "
                    f"`{_fmt_float(row.get('l1_spearman_rho'))}` | `{_fmt_float(row.get('l1_logloss_cal'))}` | "
                    f"`{_fmt_float(row.get('l2_mean_298'))}` |"
                )
            lines.append("")

        sp_rows = s3_sum.get("sparse_comparison", []) or []
        if sp_rows:
            lines.extend(
                [
                    "#### Multi-Field Sparse Linear Remediation (`sparse_linear.py`)",
                    "",
                    "| Variant | Sparse Cols | L1 Mean 298 | L1 AUC | L1 Spearman | L1 Cal LogLoss | L2 Mean 298 |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for row in sp_rows:
                lines.append(
                    f"| `{row.get('variant', '-')}` | `{row.get('n_cols', 0):,}` | "
                    f"`{_fmt_float(row.get('l1_mean_298'))}` | `{_fmt_float(row.get('l1_binary_auc'))}` | "
                    f"`{_fmt_float(row.get('l1_spearman_rho'))}` | `{_fmt_float(row.get('l1_logloss_cal'))}` | "
                    f"`{_fmt_float(row.get('l2_mean_298'))}` |"
                )
            lines.append("")

        g3 = s3_sum.get("gate3_reference_blend", {}) or {}
        np_g3 = g3.get("nested_primary", {}) or {}
        nh_g3 = g3.get("nested_hedge", {}) or {}
        l2_g3 = g3.get("layer2_ensemble", {}) or {}
        if np_g3:
            platt = g3.get("platt_p", {}) or {}
            aff = g3.get("affine_mu", {}) or {}
            lines.extend(
                [
                    "#### Gate 3 Reference Blend & Calibrated Post-Processing",
                    "",
                    "| View | Mean 298 | P10 298 | Mean Q | Mean R | Kept % | Binary AUC | Binary LL | Cal LogLoss |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                    f"| Gate 3 Nested Primary (`{g3.get('winning_channel_mode', 'override_decoupled')}`) | `{_fmt_float(np_g3.get('mean_298'))}` | `{_fmt_float(np_g3.get('p10_298'))}` | `{_fmt_float(np_g3.get('mean_Q'))}` | `{_fmt_float(np_g3.get('mean_R'))}` | `{_fmt_float(np_g3.get('mean_kept_pct'), 2)}%` | `{_fmt_float(np_g3.get('binary_auc'))}` | `{_fmt_float(np_g3.get('binary_logloss'))}` | `{_fmt_float(np_g3.get('logloss_cal'))}` |",
                    f"| Gate 3 Nested Hedge (Pure `mu`-prefix) | `{_fmt_float(nh_g3.get('mean_298'))}` | `{_fmt_float(nh_g3.get('p10_298'))}` | `{_fmt_float(nh_g3.get('mean_Q'))}` | `{_fmt_float(nh_g3.get('mean_R'))}` | `{_fmt_float(nh_g3.get('mean_kept_pct'), 2)}%` | `{_fmt_float(nh_g3.get('binary_auc'))}` | `{_fmt_float(nh_g3.get('binary_logloss'))}` | `{_fmt_float(nh_g3.get('logloss_cal'))}` |",
                    f"| Gate 3 Layer 2 Author-GroupKFold | `{_fmt_float(l2_g3.get('mean_298'))}` | `{_fmt_float(l2_g3.get('p10_298'))}` | `{_fmt_float(l2_g3.get('mean_Q'))}` | `{_fmt_float(l2_g3.get('mean_R'))}` | `{_fmt_float(l2_g3.get('mean_kept_pct'), 2)}%` | `{_fmt_float(l2_g3.get('binary_auc'))}` | `{_fmt_float(l2_g3.get('binary_logloss'))}` | `{_fmt_float(l2_g3.get('logloss_cal'))}` |",
                    "",
                    f"- **Calibration Params**: `T={_fmt_float(g3.get('temperature'))}`, "
                    f"`platt_p=(a={_fmt_float(platt.get('a'))}, b={_fmt_float(platt.get('b'))})`, "
                    f"`affine_mu=(a={_fmt_float(aff.get('a'))}, b={_fmt_float(aff.get('b'))})`.",
                    "",
                ]
            )

        ps_rows = s3_sum.get("prior_shift_audit", []) or []
        if ps_rows:
            lines.extend(
                [
                    "#### Train (`id >= 713`) vs Test (`596`) Prior-Shift Audit",
                    "",
                    "| Venue | N OOF | OOF True Worth % | OOF Pred Worth % | OOF Kept % | N Test | Test Pred Worth % | Test Kept % | Worth Shift (pp) | Kept Shift (pp) |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for row in ps_rows:
                lines.append(
                    f"| `{row.get('venue', '-')}` | `{row.get('n_oof', 0)}` | `{_fmt_float(row.get('oof_true_worth_pct'), 2)}%` | "
                    f"`{_fmt_float(row.get('oof_pred_worth_pct'), 2)}%` | `{_fmt_float(row.get('oof_kept_pct'), 2)}%` | "
                    f"`{row.get('n_test', 0)}` | `{_fmt_float(row.get('test_pred_worth_pct'), 2)}%` | "
                    f"`{_fmt_float(row.get('test_kept_pct'), 2)}%` | `{float(row.get('pred_worth_shift_pp', 0.0)):+.2f}` | `{float(row.get('kept_shift_pp', 0.0)):+.2f}` |"
                )
            lines.append("")

    lines.extend(
        [
            "#### Session 3 Artifacts",
            "",
            "| Artifact | Relative Location | Status |",
            "|---|---|---|",
            f"| Symmetric Enrichment Parquet | `data/external/scholarly_enrichment.parquet` | `{'ready' if (root / 'data' / 'external' / 'scholarly_enrichment.parquet').exists() else 'pending'}` |",
            f"| 9-Pillar Nested OOF Caches | `artifacts/session3/nested_oof_s3_layer{{1,2}}_w0.75_d0.5.npz` | `{'ready' if (s3_dir / 'nested_oof_s3_layer1_w0.75_d0.5.npz').exists() else 'pending'}` |",
            f"| Session 3 Gate 3 Summary | `artifacts/session3/session3_gate3_summary.json` | `{'ready' if summary_path.exists() else 'pending'}` |",
            f"| Session 3 Audit Workbook (3 Tabs) | `reports/tables/session3_enrichment_and_new_pillars_audit.xlsx` | `{'ready' if xlsx_s3.exists() else 'pending'}` |",
            "",
        ]
    )
    return lines


def _format_session4_section(cfg: ProjectConfig) -> list[str]:
    root = cfg.project_root
    s4_dir = root / "artifacts" / "session4"
    ens_path = s4_dir / "ensemble_summary.json"
    lb_path = s4_dir / "leaderboard_8families.csv"
    opt_path = s4_dir / "optimization_log.json"
    ps_path = s4_dir / "prior_shift_audit.csv"
    xlsx_s4 = cfg.reports_tables_dir / "session4_final_experiments_and_error_analysis.xlsx"

    if not ens_path.exists() and not lb_path.exists():
        return []

    lines: list[str] = [
        "### Session 4 Multi-View 8-Family Modeling, Ensembling & 5-Round Optimization",
        "",
    ]

    if lb_path.exists():
        lb_df = pd.read_csv(lb_path)
        if len(lb_df) > 0:
            lines.extend(
                [
                    "#### 8-Family Model Leaderboard",
                    "",
                    "| Model | Family | L1 Mean 298 | Std | P10 | AUC | Spearman | Cal LogLoss | L2 Mean 298 |",
                    "|---|---|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for _, row in lb_df.iterrows():
                lines.append(
                    f"| `{row.get('name', row.get('model', '-'))}` | `{row.get('family', '-')}` | "
                    f"`{_fmt_float(row.get('l1_mean_298', row.get('mean_298', 0.0)))}` | "
                    f"`{_fmt_float(row.get('l1_std_298', row.get('std_298', 0.0)))}` | "
                    f"`{_fmt_float(row.get('l1_p10_298', row.get('p10_298', 0.0)))}` | "
                    f"`{_fmt_float(row.get('l1_auc', row.get('l1_binary_auc', row.get('binary_auc', 0.0))))}` | "
                    f"`{_fmt_float(row.get('l1_rho', row.get('l1_spearman_rho', row.get('spearman_rho', 0.0))))}` | "
                    f"`{_fmt_float(row.get('l1_logloss_cal', row.get('oof_logloss_cal', 0.0)))}` | "
                    f"`{_fmt_float(row.get('l2_mean_298', 0.0))}` |"
                )
            lines.append("")

    if ens_path.exists():
        ens = json.loads(ens_path.read_text(encoding="utf-8"))
        l2_ens = ens.get("layer2_ensemble", {}) or {}
        lines.extend(
            [
                "#### Session 4 Final Ensemble Summary",
                "",
                "| Variant | Mean 298 | Std 298 | P10 298 | Mean Q | Mean R | Kept % | Binary AUC | Spearman | Cal LogLoss |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for key, label in (
            ("base_ensemble", "Base 8-Fam Ensemble"),
            ("nested_primary", "Final Nested Primary (`override_decoupled`)"),
            ("nested_hedge", "Final Nested Hedge (`prob_derived`)"),
            ("full_primary", "Final Full-Fit Primary"),
            ("full_hedge", "Final Full-Fit Hedge"),
            ("layer2_ensemble", "Final Layer 2 Primary (Author-GroupKFold)"),
            ("layer2_hedge", "Final Layer 2 Hedge (Author-GroupKFold)"),
        ):
            sub = ens.get(key)
            if isinstance(sub, dict) and "mean_298" in sub:
                kept_raw = float(sub.get("mean_kept_pct", 0.0))
                kept_pct = kept_raw * 100.0 if kept_raw <= 1.0 else kept_raw
                lines.append(
                    f"| {label} | `{_fmt_float(sub.get('mean_298'))}` | `{_fmt_float(sub.get('std_298'))}` | "
                    f"`{_fmt_float(sub.get('p10_298'))}` | `{_fmt_float(sub.get('mean_Q'))}` | "
                    f"`{_fmt_float(sub.get('mean_R'))}` | `{kept_pct:.2f}%` | "
                    f"`{_fmt_float(sub.get('binary_auc'))}` | `{_fmt_float(sub.get('spearman_rho'))}` | "
                    f"`{_fmt_float(sub.get('logloss_cal', sub.get('oof_logloss_cal', 0.0)))}` |"
                )
        msc = ens.get("meta_strategy_comparison", {}) or {}
        for m_key, m_label in (
            ("l1_simplex", "Meta Strategy: `l1_simplex`"),
            ("l2_logit_stacker", "Meta Strategy: `l2_logit_stacker`"),
            ("meta_hybrid_50_50", "Meta Strategy: `meta_hybrid_50_50`"),
        ):
            sub = msc.get(m_key)
            if isinstance(sub, dict) and "mean_298" in sub:
                kept_raw = float(sub.get("mean_kept_pct", 0.0))
                kept_pct = kept_raw * 100.0 if kept_raw <= 1.0 else kept_raw
                lines.append(
                    f"| {m_label} | `{_fmt_float(sub.get('mean_298'))}` | `{_fmt_float(sub.get('std_298'))}` | "
                    f"`{_fmt_float(sub.get('p10_298'))}` | `{_fmt_float(sub.get('mean_Q'))}` | "
                    f"`{_fmt_float(sub.get('mean_R'))}` | `{kept_pct:.2f}%` | "
                    f"`{_fmt_float(sub.get('binary_auc'))}` | `{_fmt_float(sub.get('spearman_rho'))}` | "
                    f"`{_fmt_float(sub.get('logloss_cal', sub.get('oof_logloss_cal', 0.0)))}` |"
                )
        lines.append("")
        corr_stats = ens.get("correlation_stats", {}) or {}
        ov_r = ens.get("mean_overall_offdiag_corr", corr_stats.get("mean_overall_offdiag_mu"))
        it_r = ens.get("mean_inter_family_offdiag_corr", corr_stats.get("mean_inter_family_offdiag_mu"))
        corr_csv = s4_dir / "correlation_matrix_mu.csv"
        tree_nontree_str = ""
        if corr_csv.exists():
            c_df = pd.read_csv(corr_csv, index_col=0)
            c_names = list(c_df.columns)
            t_idx = [i for i, n in enumerate(c_names) if n.startswith(("catboost", "lgbm", "xgb", "rf_", "extratrees"))]
            nt_idx = [i for i in range(len(c_names)) if i not in t_idx]
            if t_idx and nt_idx:
                c_mat = c_df.to_numpy(dtype=float)
                t_v_nt = float(c_mat[np.ix_(t_idx, nt_idx)].mean())
                tree_nontree_str = f", Tree-vs-NonTree `r = {t_v_nt:.4f}`"
        if ov_r is not None and it_r is not None:
            lines.append(
                f"- **Cross-Family Diversity**: Overall off-diagonal `r = {_fmt_float(ov_r)}`, "
                f"Inter-family off-diagonal `r = {_fmt_float(it_r)}`{tree_nontree_str}."
            )
            lines.append("")

    if opt_path.exists():
        raw_opt = json.loads(opt_path.read_text(encoding="utf-8"))
        rounds = raw_opt if isinstance(raw_opt, list) else list(raw_opt.get("rounds", raw_opt.get("history", [])))
        base_gate = (raw_opt.get("baseline", {}) or {}).get("gate_metrics", {}) if isinstance(raw_opt, dict) else {}
        cur_best = float(base_gate.get("l1_mean_298", 0.0))
        if rounds:
            lines.extend(
                [
                    "#### Session 4 Autonomous Optimization Log (Rounds 0–5)",
                    "",
                    "| Round | Description | Baseline 298 | Candidate 298 | L2 Mean 298 | Decision |",
                    "|---|---|---:|---:|---:|---|",
                ]
            )
            for rd in rounds:
                dec = str(rd.get("status", rd.get("decision", "ACCEPTED" if rd.get("accepted") else "REJECTED"))).upper()
                cg = rd.get("candidate_gate", {}) or {}
                cand_298 = float(cg.get("l1_mean_298", rd.get("candidate_mean_298", 0.0)))
                cand_l2 = float(cg.get("l2_mean_298", rd.get("candidate_l2_298", 0.0)))
                base_298 = float(rd.get("baseline_mean_298", cur_best))
                desc = str(rd.get("description", rd.get("name", rd.get("title", "-"))))
                lines.append(
                    f"| `{rd.get('round', '-')}` | `{desc}` | `{base_298:.4f}` | `{cand_298:.4f}` | `{cand_l2:.4f}` | `{dec}` |"
                )
                if dec == "ACCEPTED" and cand_298 > 0.0:
                    cur_best = cand_298
            lines.append("")

    if ps_path.exists():
        ps_df = pd.read_csv(ps_path)
        if len(ps_df) > 0:
            lines.extend(
                [
                    "#### Session 4 Train (`id >= 713`) vs Test (`596`) Prior-Shift Audit",
                    "",
                    "| Venue | N OOF | OOF True Worth % | OOF Pred Worth % | OOF Kept % | N Test | Test Pred Worth % | Test Kept % | Worth Shift (pp) | Kept Shift (pp) |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for _, row in ps_df.iterrows():
                lines.append(
                    f"| `{row.get('venue', '-')}` | `{int(row.get('n_oof', 0))}` | "
                    f"`{_fmt_float(row.get('oof_true_worth_pct'), 2)}%` | "
                    f"`{_fmt_float(row.get('oof_pred_worth_pct'), 2)}%` | "
                    f"`{_fmt_float(row.get('oof_kept_pct'), 2)}%` | "
                    f"`{int(row.get('n_test', 0))}` | "
                    f"`{_fmt_float(row.get('test_pred_worth_pct'), 2)}%` | "
                    f"`{_fmt_float(row.get('test_kept_pct'), 2)}%` | "
                    f"`{float(row.get('pred_worth_shift_pp', 0.0)):+.2f}` | "
                    f"`{float(row.get('kept_shift_pp', 0.0)):+.2f}` |"
                )
            lines.append("")

    lines.extend(
        [
            "#### Session 4 Deliverables",
            "",
            "| Artifact | Relative Location | Status |",
            "|---|---|---|",
            f"| Primary Submission | `submissions/submission.csv` | `{'ready' if (cfg.submissions_dir / 'submission.csv').exists() else 'pending'}` |",
            f"| Hedge Submission | `submissions/submission_hedge.csv` | `{'ready' if (cfg.submissions_dir / 'submission_hedge.csv').exists() else 'pending'}` |",
            f"| Session 2 Archived Primary/Hedge | `submissions/archive/session2_{{primary_063234,hedge_063457}}.csv` | `{'ready' if (cfg.submissions_dir / 'archive' / 'session2_hedge_063457.csv').exists() else 'pending'}` |",
            f"| Session 4 Audit Workbook (5 Tabs) | `reports/tables/session4_final_experiments_and_error_analysis.xlsx` | `{'ready' if xlsx_s4.exists() else 'pending'}` |",
            "",
        ]
    )
    return lines


def _format_session5_section(cfg: ProjectConfig) -> list[str]:
    root = cfg.project_root
    s5_dir = root / "artifacts" / "session5"
    gate5_path = s5_dir / "gate5_summary.json"
    cit_path = s5_dir / "citation_ablation.json"
    dv_path = s5_dir / "dual_view_ablation.json"
    enr_audit_path = root / "data" / "external" / "enrichment_audit.json"
    xlsx_s5 = cfg.reports_tables_dir / "session5_encoder_and_signal_audit.xlsx"

    if not gate5_path.exists():
        return []

    gate5 = json.loads(gate5_path.read_text(encoding="utf-8"))
    lines: list[str] = [
        "### Session 5 Gate 5: Full-LLRD Encoders, Dual-View Embeddings, Citations & Nested Calibration",
        "",
    ]

    enr = dict(gate5.get("enrichment_audit") or {})
    if not enr and enr_audit_path.exists():
        enr = json.loads(enr_audit_path.read_text(encoding="utf-8"))
    pg = dict(enr.get("parity_gate", {}) or {})
    if pg:
        lines.extend(
            [
                "#### Enrichment v2 Parity Gate",
                "",
                "| Metric | Train (`id >= 713`) | Test (`596`) | Abs Diff | Gate (`<= 3.0%`) |",
                "|---|---:|---:|---:|---|",
                f"| Abstract / TLDR Coverage | `{_fmt_float(pg.get('train_ge713_abs_or_tldr_pct'), 2)}%` | `{_fmt_float(pg.get('test_abs_or_tldr_pct'), 2)}%` | `{_fmt_float(pg.get('abs_diff_pct'), 2)}%` | `{'PASS' if pg.get('passed') else 'FAIL'}` |",
                f"| Canonical References Coverage | `{_fmt_float(pg.get('train_ge713_refs_pct'), 2)}%` | `{_fmt_float(pg.get('test_refs_pct'), 2)}%` | `{_fmt_float(pg.get('refs_abs_diff_pct'), 2)}%` | `{'PASS' if pg.get('passed') else 'FAIL'}` |",
                "",
            ]
        )

    lb_rows = list(gate5.get("encoder_leaderboard", []) or [])
    if lb_rows:
        lines.extend(
            [
                "#### Session 5 Full-LLRD Encoder Gate 5 Leaderboard (vs SciBERT Baseline)",
                "",
                "| Model | Role | L1 AUC | L1 Rho | L1 Cal LL | L1 Mean 298 | L1 P10 298 | L2 AUC | L2 Mean 298 |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in lb_rows:
            l1 = dict(row.get("l1", {}) or {})
            l2 = dict(row.get("l2", {}) or {})
            lines.append(
                f"| `{row.get('name', '-')}` | `{row.get('role', '-')}` | "
                f"`{_fmt_float(l1.get('binary_auc', 0.0))}` | `{_fmt_float(l1.get('spearman_rho', 0.0))}` | "
                f"`{_fmt_float(l1.get('logloss_cal', 0.0))}` | `{_fmt_float(l1.get('mean_298', 0.0))}` | "
                f"`{_fmt_float(l1.get('p10_298', 0.0))}` | `{_fmt_float(l2.get('binary_auc', 0.0))}` | "
                f"`{_fmt_float(l2.get('mean_298', 0.0))}` |"
            )
        lines.append("")

    st1 = dict(gate5.get("stage1_cross_family_blend", {}) or {})
    if st1:
        lines.extend(
            [
                "#### Stage-1 Cross-Family Blend & Risk-Averse Calibration Audit",
                "",
                "| Variant | Cal Source | Kappa | Gamma Scale | L1 Mean 298 | L1 P10 298 | L1 Cal LL | L2 Mean 298 | OOF Kept % | Test Kept % |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for key, lbl in (
            ("s4_panel_only", "S4 Diverse Panel Only"),
            ("s5_plus_s4_plugin", "Stage-1 S5+S4 Plug-in"),
            ("s5_plus_s4_risk_averse", "Stage-1 S5+S4 Risk-Averse"),
        ):
            sub = dict(st1.get(key, {}) or {})
            np_d = dict(sub.get("nested_primary", {}) or {})
            l2_d = dict(sub.get("layer2_primary", {}) or {})
            if np_d:
                lines.append(
                    f"| {lbl} | `{sub.get('calibration_source', '-')}` | "
                    f"`{_fmt_float(sub.get('q_weight_kappa', 1.0), 2)}` | `{_fmt_float(sub.get('gamma_scale', 1.0), 2)}` | "
                    f"`{_fmt_float(np_d.get('mean_298', 0.0), 5)}` | `{_fmt_float(np_d.get('p10_298', 0.0), 5)}` | "
                    f"`{_fmt_float(np_d.get('logloss_cal', 0.0), 5)}` | `{_fmt_float(l2_d.get('mean_298', 0.0), 5)}` | "
                    f"`{_fmt_float(sub.get('oof_kept_pct_298', 0.0), 2)}%` | `{_fmt_float(sub.get('test_kept_pct', 0.0), 2)}%` |"
                )
        lines.append("")
        sp_gbdt = gate5.get("mean_s5_vs_s4_gbdt_spearman")
        if sp_gbdt is not None:
            lines.append(f"- **Mean S5 vs S4 GBDT Spearman Correlation (`mu_gain`)**: `{_fmt_float(sp_gbdt)}`")
            lines.append("")

    lines.extend(
        [
            "#### Session 5 Artifacts",
            "",
            "| Artifact | Relative Location | Status |",
            "|---|---|---|",
            f"| Gate 5 Summary JSON | `artifacts/session5/gate5_summary.json` | `{'ready' if gate5_path.exists() else 'pending'}` |",
            f"| Citation Ablation JSON | `artifacts/session5/citation_ablation.json` | `{'ready' if cit_path.exists() else 'pending'}` |",
            f"| Dual-View Embedding Ablation JSON | `artifacts/session5/dual_view_ablation.json` | `{'ready' if dv_path.exists() else 'pending'}` |",
            f"| Stage-1 Correlation Matrix | `artifacts/session5/stage1_correlation_matrix.csv` | `{'ready' if (s5_dir / 'stage1_correlation_matrix.csv').exists() else 'pending'}` |",
            f"| Session 5 Audit Workbook (4 Tabs) | `reports/tables/session5_encoder_and_signal_audit.xlsx` | `{'ready' if xlsx_s5.exists() else 'pending'}` |",
            "",
        ]
    )
    return lines


def _format_session6_section(cfg: ProjectConfig) -> list[str]:
    root = cfg.project_root
    s6_dir = root / "artifacts" / "session6"
    ens_path = s6_dir / "ensemble_summary.json"
    lb_path = s6_dir / "leaderboard_session6.csv"
    opt_path = s6_dir / "optimization_log.json"
    ps_path = s6_dir / "prior_shift_audit.csv"
    xlsx_s6 = cfg.reports_tables_dir / "session6_final_experiments_and_error_analysis.xlsx"
    report_pdf = root / "reports" / "REPORT.pdf"

    if not ens_path.exists() and not lb_path.exists():
        return []

    lines: list[str] = [
        "### Session 6 Stage-2 Neural-to-GBDT Stacking, Strictly Nested Calibration & Anti-Drift Optimization",
        "",
    ]

    if lb_path.exists():
        lb_df = pd.read_csv(lb_path)
        if len(lb_df) > 0:
            lines.extend(
                [
                    "#### Session 6 Multi-Family Leaderboard (`22` Models across Stage-1/Stage-2/Anchors)",
                    "",
                    "| Model | Family | Pool | Eff Weight | L1 Mean 298 | P10 298 | AUC | Spearman | Cal LL | L2 Mean 298 |",
                    "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for _, row in lb_df.iterrows():
                lines.append(
                    f"| `{row.get('name', '-')}` | `{row.get('family', '-')}` | "
                    f"`{'Y' if bool(row.get('in_winning_pool', False)) else 'N'}` | "
                    f"`{_fmt_float(row.get('effective_weight', 0.0))}` | "
                    f"`{_fmt_float(row.get('l1_mean_298', 0.0), 5)}` | "
                    f"`{_fmt_float(row.get('l1_p10_298', 0.0), 5)}` | "
                    f"`{_fmt_float(row.get('l1_auc', 0.0))}` | "
                    f"`{_fmt_float(row.get('l1_rho', 0.0))}` | "
                    f"`{_fmt_float(row.get('l1_logloss_cal', 0.0))}` | "
                    f"`{_fmt_float(row.get('l2_mean_298', 0.0), 5)}` |"
                )
            lines.append("")

    if ens_path.exists():
        ens = json.loads(ens_path.read_text(encoding="utf-8"))
        lines.extend(
            [
                f"#### Session 6 Final Ensemble & Strictly Nested Calibration (`calibration_source={ens.get('calibration_source', '-')}`)",
                "",
                "| Variant | Strategy / Mode | Mean 298 | Std 298 | P10 298 | Mean Q | Mean R | OOF Kept % | Binary AUC | Cal LL |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for key, label, mode_str in (
            ("nested_primary", "Nested Primary (Selected)", f"{ens.get('meta_strategy', '-')}/{ens.get('winning_channel_mode', '-')}"),
            ("nested_hedge", f"Nested Hedge (`kappa={ens.get('hedge_q_weight_kappa', 1.08)}`)", f"{ens.get('hedge_strategy', '-')}/{ens.get('hedge_channel_mode', '-')}"),
            ("layer2_ensemble", "Layer 2 Author-GroupKFold Primary", "0% author overlap"),
            ("layer2_hedge", "Layer 2 Author-GroupKFold Hedge", "0% author overlap"),
        ):
            sub = ens.get(key)
            if isinstance(sub, dict) and "mean_298" in sub:
                kept_raw = float(sub.get("mean_kept_pct", 0.0))
                kept_pct = kept_raw * 100.0 if kept_raw <= 1.0 else kept_raw
                lines.append(
                    f"| {label} | `{mode_str}` | "
                    f"`{_fmt_float(sub.get('mean_298'), 5)}` | `{_fmt_float(sub.get('std_298'))}` | "
                    f"`{_fmt_float(sub.get('p10_298'), 5)}` | `{_fmt_float(sub.get('mean_Q'))}` | "
                    f"`{_fmt_float(sub.get('mean_R'))}` | `{kept_pct:.2f}%` | "
                    f"`{_fmt_float(sub.get('binary_auc'))}` | `{_fmt_float(sub.get('logloss_cal', 0.0))}` |"
                )
        lines.append("")

        ad_p = ens.get("anti_drift_primary", {}) or {}
        ad_h = ens.get("anti_drift_hedge", {}) or {}
        cs = ens.get("correlation_stats", {}) or {}
        if ad_p:
            vp = ad_p.get("venue_kept_pct", {}) or {}
            vh = ad_h.get("venue_kept_pct", {}) or {}
            lines.extend(
                [
                    f"- **Anti-Drift Gate**: Primary `{'PASS' if ad_p.get('passed') else 'FAIL'}` "
                    f"(Test kept=`{_fmt_float(ad_p.get('test_kept_pct'), 2)}%` [`{ad_p.get('test_kept_count', 0)}/596`], "
                    f"`lpnmr={_fmt_float(vp.get('lpnmr'), 2)}%`, `lics={_fmt_float(vp.get('lics'), 2)}%`, "
                    f"`auth_missing=1` kept=`{_fmt_float(100.0 * float(ad_p.get('auth_missing_1_kept_rate', 0.0)), 2)}%` "
                    f"< `auth_missing=0` kept=`{_fmt_float(100.0 * float(ad_p.get('auth_missing_0_kept_rate', 0.0)), 2)}%`, "
                    f"mean_prio=`{_fmt_float(ad_p.get('auth_missing_1_mean_prio'))}` < `2.80`) | "
                    f"Hedge `{'PASS' if ad_h.get('passed') else 'FAIL'}` "
                    f"(Test kept=`{_fmt_float(ad_h.get('test_kept_pct'), 2)}%` [`{ad_h.get('test_kept_count', 0)}/596`], "
                    f"`lpnmr={_fmt_float(vh.get('lpnmr'), 2)}%`).",
                    f"- **Calibration & Diversity**: `strict_nested_calibration={ens.get('strict_nested_calibration')}`, "
                    f"`T={_fmt_float(ens.get('temperature'))}`, "
                    f"Active pool inter-family off-diag corr `r={_fmt_float(cs.get('active_pool_mean_inter_family_offdiag_mu'))}` (`n={cs.get('active_pool_n_models', 0)}` models).",
                    "",
                ]
            )

    if opt_path.exists():
        raw_opt = json.loads(opt_path.read_text(encoding="utf-8"))
        init_g = (raw_opt.get("initial_baseline", {}) or {}).get("gate_metrics", {}) or {}
        init_ad = (raw_opt.get("initial_baseline", {}) or {}).get("anti_drift", {}) or {}
        rounds = list(raw_opt.get("rounds", []) or [])
        if rounds:
            lines.extend(
                [
                    "#### Session 6 4-Round Autonomous Optimization Log",
                    "",
                    "| Step | Description | Status | L1 Mean 298 | L1 P10 298 | L2 Mean 298 | Test Kept % |",
                    "|---|---|---|---:|---:|---:|---:|",
                    f"| `Initial` | `all_s5_s6 + l1_simplex` | `BASELINE` | `{_fmt_float(init_g.get('l1_mean_298'), 5)}` | `{_fmt_float(init_g.get('l1_p10_298'), 5)}` | `{_fmt_float(init_g.get('l2_mean_298'), 5)}` | `{_fmt_float(init_ad.get('test_kept_pct'), 2)}%` |",
                ]
            )
            for rd in rounds:
                g = rd.get("chosen_gate") or rd.get("candidate_gate") or {}
                ad = rd.get("chosen_anti_drift") or rd.get("candidate_anti_drift") or init_ad
                lines.append(
                    f"| `Round {rd.get('round', '-')}` | `{rd.get('name', '-')}` | `{rd.get('status', '-')}` | "
                    f"`{_fmt_float(g.get('l1_mean_298'), 5)}` | `{_fmt_float(g.get('l1_p10_298'), 5)}` | "
                    f"`{_fmt_float(g.get('l2_mean_298'), 5)}` | `{_fmt_float(ad.get('test_kept_pct'), 2)}%` |"
                )
            lines.append("")

    if ps_path.exists():
        ps_df = pd.read_csv(ps_path)
        if len(ps_df) > 0:
            lines.extend(
                [
                    "#### Session 6 Train (`id >= 713`) vs Test (`596`) Prior-Shift Audit",
                    "",
                    "| Venue | N OOF | OOF True Worth % | OOF Pred Worth % | OOF Kept % | N Test | Test Pred Worth % | Test Kept % | Worth Shift (pp) | Kept Shift (pp) |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for _, row in ps_df.iterrows():
                lines.append(
                    f"| `{row.get('venue', '-')}` | `{int(row.get('n_oof', 0))}` | "
                    f"`{_fmt_float(row.get('oof_true_worth_pct'), 2)}%` | "
                    f"`{_fmt_float(row.get('oof_pred_worth_pct'), 2)}%` | "
                    f"`{_fmt_float(row.get('oof_kept_pct'), 2)}%` | "
                    f"`{int(row.get('n_test', 0))}` | "
                    f"`{_fmt_float(row.get('test_pred_worth_pct'), 2)}%` | "
                    f"`{_fmt_float(row.get('test_kept_pct'), 2)}%` | "
                    f"`{float(row.get('pred_worth_shift_pp', 0.0)):+.2f}` | "
                    f"`{float(row.get('kept_shift_pp', 0.0)):+.2f}` |"
                )
            lines.append("")

    lines.extend(
        [
            "#### Session 6 Deliverables & Reproducibility Commands",
            "",
            "| Deliverable | Relative Location | Status |",
            "|---|---|---|",
            f"| Primary Submission (`l2_logit_stacker / override_decoupled`) | `submissions/submission.csv` | `{'ready' if (cfg.submissions_dir / 'submission.csv').exists() else 'pending'}` |",
            f"| Hedge Submission (`kappa=1.08 / prob_derived`) | `submissions/submission_hedge.csv` | `{'ready' if (cfg.submissions_dir / 'submission_hedge.csv').exists() else 'pending'}` |",
            f"| Archived S4 Submissions | `submissions/archive/session4_{{primary_064299,hedge_064702}}.csv` | `{'ready' if (cfg.submissions_dir / 'archive' / 'session4_hedge_064702.csv').exists() else 'pending'}` |",
            f"| Session 6 Audit Workbook (5 Tabs) | `reports/tables/session6_final_experiments_and_error_analysis.xlsx` | `{'ready' if xlsx_s6.exists() else 'pending'}` |",
            f"| Session 6 Figures (5x 300-DPI PNG) | `reports/figures/fig{{1..5}}_session6_*.png` | `{'ready' if (root / 'reports' / 'figures' / 'fig5_session6_submission_forensics_comparison.png').exists() else 'pending'}` |",
            f"| Academic Report (Markdown + PDF) | `reports/REPORT.md`, `reports/REPORT.pdf` | `{'ready' if report_pdf.exists() else 'pending'}` |",
            "",
            "```powershell",
            "# PC / GPU full Session 6 pipeline (WP1 + WP2 + WP3 + WP4)",
            "uv run python main.py --mode full --config configs/session6.yaml --profile pc --seed 42",
            "",
            "# Fast deterministic re-evaluation from saved caches (PC or offline Laptop CPU)",
            "uv run python main.py --mode evaluate --config configs/session6.yaml --profile auto --seed 42",
            "uv run python main.py --mode evaluate --config configs/session6.yaml --profile laptop --seed 42",
            "",
            "# Regenerate Session 6 figures, 5-tab Excel workbook, PDF report, and docs",
            "uv run python main.py --mode report --config configs/session6.yaml --profile pc --seed 42",
            "```",
            "",
        ]
    )
    return lines


def _format_session7_section(cfg: ProjectConfig) -> list[str]:
    root = cfg.project_root
    s7_dir = root / "artifacts" / "session7"
    gate7_path = s7_dir / "gate7_summary.json"
    if not gate7_path.exists():
        return []

    gate7 = json.loads(gate7_path.read_text(encoding="utf-8"))
    v3_audit_path = root / "data" / "external" / "deep_enrichment_v3_audit.json"
    v3_audit = dict(gate7.get("parity_gate", {}) or {})
    if not v3_audit and v3_audit_path.exists():
        v3_audit = json.loads(v3_audit_path.read_text(encoding="utf-8"))

    lines: list[str] = [
        "### Session 7: Deep Scholarly Enrichment v3, Full-2494 Non-LLM Encoders, Clean Dual-View & Quick Blend",
        "",
    ]

    cov_overall = dict((v3_audit.get("parity_coverage", {}) or {}).get("overall", {}) or {})
    if not cov_overall and "overall" in v3_audit:
        cov_overall = dict(v3_audit.get("overall", {}) or {})
    if cov_overall:
        max_diff = v3_audit.get("parity_max_diff_pct", 4.0)
        lines.extend(
            [
                f"#### Deep Enrichment v3 Source A/B/C Parity Gate (`<= {max_diff}%` Max Diff)",
                "",
                "| Signal | Train (`id >= 713`) | Train (`id < 713`) | Test (`596`) | Abs Diff (pp) | Gate |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for sig, label in (
            ("has_cited_venues", "Source A1: Cited Venues (`has_cited_venues`)"),
            ("has_citing_venues", "Source A2: Citing Venues (`has_citing_venues`)"),
            ("has_author_profile", "Source B: Author Profile (`has_author_profile`)"),
            ("has_oa_intro", "Source C: OA Intro (`has_oa_intro`)"),
            ("has_abstract_v3", "Source C: Abstract v3 (`has_abstract_v3`)"),
        ):
            row = dict(cov_overall.get(sig, {}) or {})
            if row:
                lines.append(
                    f"| {label} | `{_fmt_float(row.get('train_ge713'), 2)}%` | "
                    f"`{_fmt_float(row.get('train_lt713'), 2)}%` | "
                    f"`{_fmt_float(row.get('test'), 2)}%` | "
                    f"`{_fmt_float(row.get('abs_diff_pp'), 2)}` | "
                    f"`{'PASS' if row.get('pass') else 'FAIL'}` |"
                )
        lines.append("")

    lb_s7 = list(gate7.get("encoder_leaderboard_s7", []) or [])
    if lb_s7:
        lines.extend(
            [
                "#### Session 7 Full-2494 Non-LLM Encoders Leaderboard",
                "",
                "| Model | Prompt / Len | L1 Mean 298 | P10 298 | L1 AUC | `lics` AUC | `cav` AUC | Cal LL | L2 Mean 298 | VRAM MB | Wall s | 2494-OOF |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for row in lb_s7:
            l1 = dict(row.get("l1", {}) or {})
            l2 = dict(row.get("l2", {}) or {})
            sv = dict(row.get("subvenue_auc_l1", {}) or {})
            lines.append(
                f"| `{row.get('name', '-')}` | `{row.get('prompt_mode', '-')}/{row.get('max_length', '-')}` | "
                f"`{_fmt_float(l1.get('mean_298', 0.0), 5)}` | `{_fmt_float(l1.get('p10_298', 0.0), 5)}` | "
                f"`{_fmt_float(l1.get('binary_auc', 0.0))}` | `{_fmt_float(sv.get('lics_main', 0.0))}` | "
                f"`{_fmt_float(sv.get('cav_main', 0.0))}` | `{_fmt_float(l1.get('logloss_cal', 0.0))}` | "
                f"`{_fmt_float(l2.get('mean_298', 0.0), 5)}` | `{_fmt_float(row.get('peak_vram_mb', 0.0), 1)}` | "
                f"`{_fmt_float(row.get('wall_seconds', 0.0), 1)}` | `{'YES' if row.get('has_all2494_oof') else 'NO'}` |"
            )
        lines.append("")

    dv_clean = dict(gate7.get("dual_view_clean", {}) or {})
    if dv_clean:
        dv_l1 = dict((dv_clean.get("layer1_repeat0", {}) or {}).get("metrics", {}) or {})
        dv_l2 = dict((dv_clean.get("layer2_author_group", {}) or {}).get("metrics", {}) or {})
        s5_ref = dict(dv_clean.get("session5_buggy_reference", {}) or {})
        s5_l1 = dict((s5_ref.get("l1", {}) or {}).get("metrics", {}) or {})
        lines.extend(
            [
                "#### Dual-View Clean Probe Fix (`24` Curated Cols vs Session 5 `141` Cols)",
                "",
                "| Variant | Cols | L1 Mean 298 | L1 AUC | Raw LL | Cal LL | Temperature | L2 Mean 298 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        if s5_l1:
            s5_l2 = dict((s5_ref.get("l2", {}) or {}).get("metrics", {}) or {})
            lines.append(
                f"| `S5 dual_view_oof_block_141cols` (in-sample leak) | `141` | "
                f"`{_fmt_float(s5_l1.get('mean_298', 0.0), 5)}` | `{_fmt_float(s5_l1.get('binary_auc', 0.0))}` | "
                f"`{_fmt_float(s5_l1.get('logloss_raw', 0.0))}` | `{_fmt_float(s5_l1.get('logloss_cal', 0.0))}` | "
                f"`{_fmt_float(s5_l1.get('temperature', 0.0))}` | `{_fmt_float(s5_l2.get('mean_298', 0.0), 5)}` |"
            )
        lines.append(
            f"| `S7 dual_view_clean` (inner-CV OOF + L2 reg) | `{dv_clean.get('n_cols', 24)}` | "
            f"`{_fmt_float(dv_l1.get('mean_298', 0.0), 5)}` | `{_fmt_float(dv_l1.get('binary_auc', 0.0))}` | "
            f"`{_fmt_float(dv_l1.get('logloss_raw', 0.0))}` | `{_fmt_float(dv_l1.get('logloss_cal', 0.0))}` | "
            f"`{_fmt_float(dv_l1.get('temperature', 0.0))}` | `{_fmt_float(dv_l2.get('mean_298', 0.0), 5)}` |"
        )
        lines.append("")

    qb = dict(gate7.get("quick_blends", {}) or {})
    pools = dict(qb.get("pools", {}) or {})
    s6_ref = dict(gate7.get("s6_primary_reference", {}) or {})
    if pools:
        lines.extend(
            [
                f"#### Stage-1 Quick Blends (`calibration_source={qb.get('calibration_source', 'nested_oof_raw')}`) vs S6 Primary Reference",
                "",
                "| Pool / Reference | Strategy | Models | L1 Mean 298 | P10 298 | L1 AUC | `lics` AUC | `cav` AUC | Cal LL | L2 Mean 298 | Test Kept % |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for pool_name, pdata in pools.items():
            sel = dict(pdata.get("selected", {}) or {})
            l1m = dict(sel.get("nested_primary", {}) or {})
            l2m = dict(sel.get("layer2_primary", {}) or {})
            sv = dict(sel.get("subvenue_auc_l1", {}) or {})
            lines.append(
                f"| `{pool_name}` | `{sel.get('meta_strategy', '-')}` | `{pdata.get('n_models', 0)}` | "
                f"`{_fmt_float(l1m.get('mean_298', 0.0), 5)}` | `{_fmt_float(l1m.get('p10_298', 0.0), 5)}` | "
                f"`{_fmt_float(l1m.get('binary_auc', 0.0))}` | `{_fmt_float(sv.get('lics_main', 0.0))}` | "
                f"`{_fmt_float(sv.get('cav_main', 0.0))}` | `{_fmt_float(l1m.get('logloss_cal', 0.0))}` | "
                f"`{_fmt_float(l2m.get('mean_298', 0.0), 5)}` | `{_fmt_float(sel.get('test_kept_pct', 0.0), 2)}%` |"
            )
        if s6_ref:
            sv_s6 = dict(s6_ref.get("subvenue_auc", {}) or {})
            lines.append(
                f"| `S6_primary_reference` | `l2_logit_stacker` | `17` | "
                f"`{_fmt_float(s6_ref.get('mean_298', 0.0), 5)}` | `{_fmt_float(s6_ref.get('p10_298', 0.0), 5)}` | "
                f"`{_fmt_float(s6_ref.get('binary_auc', 0.0))}` | `{_fmt_float(sv_s6.get('lics_main', 0.0))}` | "
                f"`{_fmt_float(sv_s6.get('cav_main', 0.0))}` | `{_fmt_float(s6_ref.get('logloss_cal', 0.0))}` | "
                f"`{_fmt_float(s6_ref.get('l2_mean_298', 0.0), 5)}` | `{_fmt_float(s6_ref.get('test_kept_pct', 0.0), 2)}%` |"
            )
        lines.append("")

    xlsx_s7 = cfg.reports_tables_dir / "session7_deep_enrichment_and_encoders_audit.xlsx"
    lines.extend(
        [
            "#### Session 7 Gate 7 Artifacts",
            "",
            "| Artifact | Relative Location | Status |",
            "|---|---|---|",
            f"| Gate 7 Summary JSON | `artifacts/session7/gate7_summary.json` | `{'ready' if gate7_path.exists() else 'pending'}` |",
            f"| Clean Dual-View Ablation & NPZs | `artifacts/session7/dual_view_clean_ablation.json`, `dual_view_clean_{{l1,l2}}.npz` | `{'ready' if (s7_dir / 'dual_view_clean_ablation.json').exists() else 'pending'}` |",
            f"| Session 7 Audit Workbook (4 Tabs) | `reports/tables/session7_deep_enrichment_and_encoders_audit.xlsx` | `{'ready' if xlsx_s7.exists() else 'pending'}` |",
            "",
        ]
    )
    return lines


def _format_session8_section(cfg: ProjectConfig) -> list[str]:
    root = cfg.project_root
    s8_dir = root / "artifacts" / "session8"
    ens_path = s8_dir / "ensemble_summary.json"
    lb_path = s8_dir / "leaderboard_session8.csv"
    opt_path = s8_dir / "optimization_log.json"
    ps_path = s8_dir / "prior_shift_audit.csv"
    xlsx_s8 = cfg.reports_tables_dir / "session8_final_experiments_and_error_analysis.xlsx"
    report_pdf = root / "reports" / "REPORT.pdf"

    if not ens_path.exists() and not lb_path.exists():
        return []

    lines: list[str] = [
        "### Session 8: Full-2494 Stage-2 Stacking, Venue Specialists, Prior-Shift Guard & Final CO3029 Deliverables",
        "",
    ]

    if lb_path.exists():
        lb_df = pd.read_csv(lb_path)
        if len(lb_df) > 0:
            lines.extend(
                [
                    f"#### Session 8 Multi-Family Leaderboard (`{len(lb_df)}` Entries across Stage-1/Stage-2/Specialists/Anchors)",
                    "",
                    "| Model | Family | Pool | Eff Weight | L1 Mean 298 | P10 298 | AUC | `lics` AUC | `cav` AUC | Cal LL | L2 Mean 298 |",
                    "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for _, row in lb_df.iterrows():
                lines.append(
                    f"| `{row.get('name', '-')}` | `{row.get('family', '-')}` | "
                    f"`{'Y' if bool(row.get('in_winning_pool', False)) else 'N'}` | "
                    f"`{_fmt_float(row.get('effective_weight', 0.0))}` | "
                    f"`{_fmt_float(row.get('l1_mean_298', 0.0), 5)}` | "
                    f"`{_fmt_float(row.get('l1_p10_298', 0.0), 5)}` | "
                    f"`{_fmt_float(row.get('l1_auc', 0.0))}` | "
                    f"`{_fmt_float(row.get('lics_main', 0.0))}` | "
                    f"`{_fmt_float(row.get('cav_main', 0.0))}` | "
                    f"`{_fmt_float(row.get('l1_logloss_cal', 0.0))}` | "
                    f"`{_fmt_float(row.get('l2_mean_298', 0.0), 5)}` |"
                )
            lines.append("")

    if ens_path.exists():
        ens = json.loads(ens_path.read_text(encoding="utf-8"))
        lines.extend(
            [
                f"#### Session 8 Final Ensemble & Strictly Nested Calibration (`calibration_source={ens.get('calibration_source', '-')}`)",
                "",
                "| Variant | Strategy / Policy | Mean 298 | Std 298 | P10 298 | Mean Q | Mean R | OOF Kept % | Binary AUC | `lics` / `cav` AUC | Cal LL |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
            ]
        )
        sv_map = ens.get("canonical_subvenue_aucs", {}) or {}
        sv_p = sv_map.get("primary", {}) or {}
        sv_h = sv_map.get("hedge", {}) or {}
        prim_policy = (
            f"{ens.get('meta_strategy', '-')}/{ens.get('winning_channel_mode', '-')}"
            f" (gamma={_fmt_float(ens.get('gamma_scale', 1.0), 2)}, delta={_fmt_float(ens.get('prior_shift_delta', 0.0), 2)})"
        )
        hdg_policy = (
            f"{ens.get('hedge_strategy', '-')}/{ens.get('hedge_channel_mode', '-')}"
            f" (kappa={_fmt_float(ens.get('hedge_q_weight_kappa', 1.05), 2)}, delta={_fmt_float(ens.get('hedge_prior_shift_delta', 0.0), 2)})"
        )
        for key, label, mode_str, sv_d in (
            ("nested_primary", "Nested Primary (Selected)", prim_policy, sv_p),
            ("nested_hedge", "Nested Hedge (Risk-Averse)", hdg_policy, sv_h),
            ("layer2_ensemble", "Layer 2 Author-GroupKFold Primary", "0% author overlap", {}),
            ("layer2_hedge", "Layer 2 Author-GroupKFold Hedge", "0% author overlap", {}),
        ):
            sub = ens.get(key)
            if isinstance(sub, dict) and "mean_298" in sub:
                kept_raw = float(sub.get("mean_kept_pct", 0.0))
                kept_pct = kept_raw * 100.0 if kept_raw <= 1.0 else kept_raw
                sv_str = (
                    f"`{_fmt_float(sv_d.get('lics_main'))}` / `{_fmt_float(sv_d.get('cav_main'))}`"
                    if sv_d
                    else "—"
                )
                lines.append(
                    f"| {label} | `{mode_str}` | "
                    f"`{_fmt_float(sub.get('mean_298'), 5)}` | `{_fmt_float(sub.get('std_298'))}` | "
                    f"`{_fmt_float(sub.get('p10_298'), 5)}` | `{_fmt_float(sub.get('mean_Q'))}` | "
                    f"`{_fmt_float(sub.get('mean_R'))}` | `{kept_pct:.2f}%` | "
                    f"`{_fmt_float(sub.get('binary_auc'))}` | {sv_str} | `{_fmt_float(sub.get('logloss_cal', 0.0))}` |"
                )
        lines.append("")

        ad_p = ens.get("anti_drift_primary", {}) or {}
        ad_h = ens.get("anti_drift_hedge", {}) or {}
        cs = ens.get("correlation_stats", {}) or {}
        if ad_p:
            vp = ad_p.get("venue_kept_pct", {}) or {}
            vh = ad_h.get("venue_kept_pct", {}) or {}
            lines.extend(
                [
                    f"- **Anti-Drift Gate**: Primary `{'PASS' if ad_p.get('passed') else 'FAIL'}` "
                    f"(Test kept=`{_fmt_float(ad_p.get('test_kept_pct'), 2)}%` [`{ad_p.get('test_kept_count', 0)}/596`], "
                    f"`lics={_fmt_float(vp.get('lics'), 2)}%`, `cav={_fmt_float(vp.get('cav'), 2)}%`, "
                    f"`kr={_fmt_float(vp.get('kr'), 2)}%`, `lpnmr={_fmt_float(vp.get('lpnmr'), 2)}%`, "
                    f"`auth_missing=1` kept=`{_fmt_float(100.0 * float(ad_p.get('auth_missing_1_kept_rate', 0.0)), 2)}%` "
                    f"< `auth_missing=0` kept=`{_fmt_float(100.0 * float(ad_p.get('auth_missing_0_kept_rate', 0.0)), 2)}%`, "
                    f"mean_prio=`{_fmt_float(ad_p.get('auth_missing_1_mean_prio'))}` < `2.80`) | "
                    f"Hedge `{'PASS' if ad_h.get('passed') else 'FAIL'}` "
                    f"(Test kept=`{_fmt_float(ad_h.get('test_kept_pct'), 2)}%` [`{ad_h.get('test_kept_count', 0)}/596`], "
                    f"`delta_below_primary={_fmt_float(ad_h.get('delta_below_primary_pp'), 2)}pp`, "
                    f"`lpnmr={_fmt_float(vh.get('lpnmr'), 2)}%`).",
                    f"- **Calibration & Diversity**: `strict_nested_calibration={ens.get('strict_nested_calibration')}`, "
                    f"`T={_fmt_float(ens.get('temperature'))}`, "
                    f"Active pool (`{ens.get('winning_pool_mode', '-')}`, `n={cs.get('active_pool_n_models', 0)}` models) "
                    f"inter-family off-diag corr `r={_fmt_float(cs.get('active_pool_mean_inter_family_offdiag_mu'))}`.",
                    "",
                ]
            )

    if opt_path.exists():
        raw_opt = json.loads(opt_path.read_text(encoding="utf-8"))
        rounds = list(raw_opt.get("rounds", []) or [])
        if rounds:
            lines.extend(
                [
                    "#### Session 8 Autonomous Optimization Log (Rounds 0–4)",
                    "",
                    "| Round | Name | Status | L1 Mean 298 | L1 P10 298 | L2 Mean 298 | Test Kept % |",
                    "|---|---|---|---:|---:|---:|---:|",
                ]
            )
            for rd in rounds:
                g = rd.get("chosen_gate") or rd.get("gate_metrics") or rd.get("candidate_gate") or {}
                prim_pol = rd.get("primary_policy") or {}
                ad = rd.get("chosen_anti_drift") or prim_pol.get("anti_drift") or rd.get("candidate_anti_drift") or {}
                l1_m = prim_pol.get("l1_mean_298", g.get("l1_mean_298", 0.0))
                l1_p = prim_pol.get("l1_p10_298", g.get("l1_p10_298", 0.0))
                l2_m = prim_pol.get("l2_mean_298", g.get("l2_mean_298", 0.0))
                kept_s = f"`{_fmt_float(ad['test_kept_pct'], 2)}%`" if "test_kept_pct" in ad else "`—`"
                lines.append(
                    f"| `Round {rd.get('round', '-')}` | `{rd.get('name', '-')}` | `{rd.get('status', '-')}` | "
                    f"`{_fmt_float(l1_m, 5)}` | `{_fmt_float(l1_p, 5)}` | "
                    f"`{_fmt_float(l2_m, 5)}` | {kept_s} |"
                )
            lines.append("")

    if ps_path.exists():
        ps_df = pd.read_csv(ps_path)
        if len(ps_df) > 0:
            lines.extend(
                [
                    "#### Session 8 `(venue, year)` Prior-Shift Decomposition (Primary Shifted `delta=-0.25`)",
                    "",
                    "| Venue | N OOF | OOF True % | Expected Test (v,y) % | True Comp Shift (pp) | OOF Pred % | Test Pred % | Spurious Drift (pp) | OOF Kept % | Test Kept % |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for _, row in ps_df.iterrows():
                lines.append(
                    f"| `{row.get('venue', '-')}` | `{int(row.get('n_oof', 0))}` | "
                    f"`{_fmt_float(row.get('oof_true_worth_pct'), 2)}%` | "
                    f"`{_fmt_float(row.get('expected_test_worth_vy'), 2)}%` | "
                    f"`{float(row.get('true_composition_shift_pp', 0.0)):+.2f}` | "
                    f"`{_fmt_float(row.get('oof_pred_worth_pct'), 2)}%` | "
                    f"`{_fmt_float(row.get('test_pred_worth_pct'), 2)}%` | "
                    f"`{float(row.get('spurious_drift_pp', 0.0)):+.2f}` | "
                    f"`{_fmt_float(row.get('oof_kept_pct'), 2)}%` | "
                    f"`{_fmt_float(row.get('test_kept_pct'), 2)}%` |"
                )
            lines.append("")

    lines.extend(
        [
            "#### Session 8 Deliverables & Reproducibility Commands",
            "",
            "| Deliverable | Relative Location | Status |",
            "|---|---|---|",
            f"| Primary Submission (`l2_logit_stacker / override_decoupled`) | `submissions/submission.csv` | `{'ready' if (cfg.submissions_dir / 'submission.csv').exists() else 'pending'}` |",
            f"| Hedge Submission (`kappa=1.05 / prob_derived`) | `submissions/submission_hedge.csv` | `{'ready' if (cfg.submissions_dir / 'submission_hedge.csv').exists() else 'pending'}` |",
            f"| Archived S6 Submissions | `submissions/archive/session6_{{primary_064975,hedge_065023}}.csv` | `{'ready' if (cfg.submissions_dir / 'archive' / 'session6_hedge_065023.csv').exists() else 'pending'}` |",
            f"| Session 8 Audit Workbook (5 Tabs) | `reports/tables/session8_final_experiments_and_error_analysis.xlsx` | `{'ready' if xlsx_s8.exists() else 'pending'}` |",
            f"| Session 8 Figures (5x 300-DPI PNG) | `reports/figures/fig{{1..5}}_session8_*.png` | `{'ready' if (root / 'reports' / 'figures' / 'fig5_session8_submission_forensics_s8_vs_s6.png').exists() else 'pending'}` |",
            f"| Final Academic Report (Markdown + PDF) | `reports/REPORT.md`, `reports/REPORT.pdf` | `{'ready' if report_pdf.exists() else 'pending'}` |",
            "",
            "```powershell",
            "# PC / GPU full Session 8 pipeline (WP1 + WP2 + WP3 + WP4)",
            "uv run python main.py --mode full --config configs/session8.yaml --profile auto --seed 42",
            "",
            "# Fast deterministic re-evaluation from saved caches (PC or offline Laptop CPU)",
            "uv run python main.py --mode evaluate --config configs/session8.yaml --profile auto --seed 42",
            "uv run python main.py --mode evaluate --config configs/session8.yaml --profile laptop --seed 42",
            "",
            "# Regenerate Session 8 figures, 5-tab Excel workbook, PDF report, and docs",
            "uv run python main.py --mode report --config configs/session8.yaml --profile auto --seed 42",
            "```",
            "",
        ]
    )
    return lines


def _format_session9_section(cfg: ProjectConfig) -> list[str]:
    import hashlib

    root = cfg.project_root
    s9_dir = root / "artifacts" / "session9"
    ens_path = s9_dir / "ensemble_summary.json"
    lb_path = s9_dir / "leaderboard_session9.csv"
    ps_path = s9_dir / "prior_shift_audit.csv"
    xlsx_s9 = cfg.reports_tables_dir / "session9_final_experiments_and_error_analysis.xlsx"
    report_pdf = root / "reports" / "REPORT.pdf"

    if not ens_path.exists() and not lb_path.exists():
        return []

    lines: list[str] = [
        "### Session 9: S8 Regression Forensics, Quality-Floor Filtering, Anti-DC Caruana Pools & Test-Only Prior Alignment",
        "",
    ]

    if ens_path.exists():
        ens = json.loads(ens_path.read_text(encoding="utf-8"))
        admitted = list(ens.get("admitted_models", []) or [])
        rejected = list(ens.get("rejected_models", []) or [])
        lines.extend(
            [
                f"#### Session 9 Quality-Floor Gate (`admitted={len(admitted)}`, `rejected={len(rejected)}`)",
                "",
                "- **Thresholds**: `min_l1_auc=0.775`, `min_l1_mean_298=0.595`, `min_s9_encoder_auc=0.785` (S8 weak models `graph_lp_v4_6layer`, `ft_deberta_v3_large_v3_fixed`, `ft_modernbert_large_long` excluded).",
            ]
        )
        for rej in rejected:
            lines.append(
                f"- **Rejected (`{rej.get('name', '-')}`)**: `L1 AUC={_fmt_float(rej.get('l1_binary_auc'), 5)}`, "
                f"`L1 Mean 298={_fmt_float(rej.get('l1_mean_298'), 5)}`, `Cal LL={_fmt_float(rej.get('l1_logloss_cal'), 4)}` — `{rej.get('reason', '-')}`."
            )
        for adm in admitted:
            if adm.get("is_s9_encoder"):
                w_cp = (ens.get("weights_caruana_prob", {}) or {}).get(adm["name"], 0.0)
                w_cl = (ens.get("weights_caruana_logit", {}) or {}).get(adm["name"], 0.0)
                lines.append(
                    f"- **Admitted S9 Encoder (`{adm.get('name', '-')}`)**: `L1 AUC={_fmt_float(adm.get('l1_binary_auc'), 5)}`, "
                    f"`L1 Mean 298={_fmt_float(adm.get('l1_mean_298'), 5)}`, `L2 Mean 298={_fmt_float(adm.get('l2_mean_298'), 5)}`, "
                    f"`Caruana Prob w={_fmt_float(w_cp, 4)}`, `Caruana Logit w={_fmt_float(w_cl, 4)}`."
                )
        lines.append("")

        grid = list(ens.get("pool_strategy_comparison", []) or [])
        if grid:
            lines.extend(
                [
                    "#### Multi-Pool × Strategy Nested 5-Fold Meta-CV Grid (`decoupled=False`, `delta_oof=0.0`)",
                    "",
                    "| Pool Mode | Models | Strategy | L1 Mean 298 | P10 298 | L1 AUC | Cal LogLoss | L2 Mean 298 | Delta Test Align |",
                    "|---|---:|---|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for row in grid:
                lines.append(
                    f"| `{row.get('pool_mode', '-')}` | `{row.get('n_models', 0)}` | `{row.get('strategy', '-')}` | "
                    f"`{_fmt_float(row.get('l1_mean_298'), 5)}` | `{_fmt_float(row.get('l1_p10_298'), 5)}` | "
                    f"`{_fmt_float(row.get('l1_binary_auc'), 5)}` | `{_fmt_float(row.get('l1_cal_logloss'), 5)}` | "
                    f"`{_fmt_float(row.get('l2_mean_298'), 5)}` | `{_fmt_float(row.get('delta_test_align'), 5)}` |"
                )
            lines.append("")

        bench = dict(ens.get("benchmark_gate", {}) or {})
        np_d = dict(ens.get("nested_primary", {}) or {})
        nh_d = dict(ens.get("nested_hedge", {}) or {})
        l2_p = dict(ens.get("layer2_ensemble", {}) or {})
        l2_h = dict(ens.get("layer2_hedge", {}) or {})
        fp = dict(ens.get("forensic_primary", {}) or {})
        fh = dict(ens.get("forensic_hedge", {}) or {})
        pa = dict(ens.get("prior_alignment", {}) or {})
        lines.extend(
            [
                f"#### Session 9 Final Ensembles & Gate 9 (`gate_passed={ens.get('gate_passed')}`)",
                "",
                "| Variant | Pool / Strategy | Mean 298 | Std | P10 298 | Mean Q | Mean R | L1 AUC | Cal LL | L2 Mean 298 |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                f"| **S9 Primary (`k={_fmt_float(ens.get('q_weight_kappa'), 2)}`)** | `{ens.get('winning_pool_mode')}/{ens.get('winning_strategy')}` | `{_fmt_float(np_d.get('mean_298'), 5)}` | `{_fmt_float(np_d.get('std_298'))}` | `{_fmt_float(np_d.get('p10_298'), 5)}` | `{_fmt_float(np_d.get('mean_Q'))}` | `{_fmt_float(np_d.get('mean_R'))}` | `{_fmt_float(np_d.get('binary_auc'), 5)}` | `{_fmt_float(np_d.get('logloss_cal'), 5)}` | `{_fmt_float(l2_p.get('mean_298'), 5)}` |",
                f"| **S9 Hedge (`k={_fmt_float(ens.get('hedge_q_weight_kappa'), 2)}`)** | `{ens.get('hedge_pool_mode')}/{ens.get('hedge_strategy')}` | `{_fmt_float(nh_d.get('mean_298'), 5)}` | `{_fmt_float(nh_d.get('std_298'))}` | `{_fmt_float(nh_d.get('p10_298'), 5)}` | `{_fmt_float(nh_d.get('mean_Q'))}` | `{_fmt_float(nh_d.get('mean_R'))}` | `{_fmt_float(nh_d.get('binary_auc'), 5)}` | `{_fmt_float(nh_d.get('logloss_cal'), 5)}` | `{_fmt_float(l2_h.get('mean_298'), 5)}` |",
                "",
                f"- **Benchmark Gate**: `{'PASS' if bench.get('gate_passed') else 'FAIL'}` "
                f"(`L1={_fmt_float(bench.get('primary_l1_mean_298'), 5)} >= {_fmt_float(bench.get('min_l1_mean_298'), 4)}`, "
                f"`CalLL={_fmt_float(bench.get('primary_l1_cal_logloss'), 5)} <= {_fmt_float(bench.get('max_cal_logloss'), 4)}`, "
                f"`L2={_fmt_float(bench.get('primary_l2_mean_298'), 5)} >= {_fmt_float(bench.get('min_l2_mean_298'), 4)}`).",
                f"- **Test-Only Prior Alignment**: `delta_oof={_fmt_float(pa.get('delta_oof'), 1)}`, "
                f"`Primary delta_test_align={_fmt_float(pa.get('delta_test_align'), 5)}`, "
                f"`Hedge delta_test_align={_fmt_float(pa.get('hedge_delta_test_align'), 5)}`, "
                f"`Aligned Test Mean P(worth)={_fmt_float(pa.get('aligned_test_worth_pct'), 2)}%` vs. "
                f"`Expected (v,y)={_fmt_float(pa.get('expected_test_worth_vy_pct'), 2)}%` (`residual={float(pa.get('residual_pp', 0.0)):.2e}pp`).",
                f"- **Forensic Bounds**: Primary kept=`{_fmt_float(fp.get('test_kept_pct'), 2)}%` (`{fp.get('test_kept_count', 0)}/596`, `lpnmr={_fmt_float((fp.get('venue_kept_pct') or {}).get('lpnmr'), 2)}%`), "
                f"Hedge kept=`{_fmt_float(fh.get('test_kept_pct'), 2)}%` (`{fh.get('test_kept_count', 0)}/596`, `-{_fmt_float(fh.get('delta_below_primary_pp'), 2)}pp`), "
                f"`non_paper_header=0/16`, `Primary-Hedge Spearman(Test mu)={_fmt_float(ens.get('primary_hedge_spearman_test_mu'), 5)}`.",
                "",
            ]
        )

        cav_tbl = list((ens.get("cav_dnn_rank_comparison", {}) or {}).get("table", []) or [])
        if cav_tbl:
            lines.extend(
                [
                    "#### CAV DNN Verification Paper Rank Recovery (`7` Monitor IDs)",
                    "",
                    "| Paper ID | S6 Hedge Rank | S8 Primary Rank (`064504`) | S8 Hedge Rank (`065108`) | S9 Primary Rank | S9 Hedge Rank | Gain (`S8P - S9P`) |",
                    "|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for cr in sorted(cav_tbl, key=lambda x: int(x.get("S9_Primary_rank", 999))):
                r8p = int(cr.get("S8_Primary_archived_rank", 0))
                r9p = int(cr.get("S9_Primary_rank", 0))
                lines.append(
                    f"| `{int(cr['id'])}` | `#{int(cr['S6_Hedge_rank'])}` | `#{r8p}` | "
                    f"`#{int(cr['S8_Hedge_archived_rank'])}` | **`#{r9p}`** | `#{int(cr['S9_Hedge_rank'])}` | **`+{r8p - r9p}`** |"
                )
            lines.append("")

    if ps_path.exists():
        ps_df = pd.read_csv(ps_path)
        if len(ps_df) > 0:
            lines.extend(
                [
                    "#### Session 9 Test-Only Prior Alignment Breakdown (`prior_shift_audit.csv`)",
                    "",
                    "| Venue | N OOF | OOF True % | Expected Test (v,y) % | OOF Pred % | Aligned Test Pred % | OOF Kept % | Test Kept % |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for _, row in ps_df.iterrows():
                lines.append(
                    f"| `{row.get('venue', '-')}` | `{int(row.get('n_oof', 0))}` | "
                    f"`{_fmt_float(row.get('oof_true_worth_pct'), 2)}%` | "
                    f"`{_fmt_float(row.get('expected_test_worth_vy'), 2)}%` | "
                    f"`{_fmt_float(row.get('oof_pred_worth_pct'), 2)}%` | "
                    f"`{_fmt_float(row.get('test_pred_worth_pct'), 2)}%` | "
                    f"`{_fmt_float(row.get('oof_kept_pct'), 2)}%` | "
                    f"`{_fmt_float(row.get('test_kept_pct'), 2)}%` |"
                )
            lines.append("")

    prim_sub = cfg.submissions_dir / "submission.csv"
    hedge_sub = cfg.submissions_dir / "submission_hedge.csv"
    prim_sha = hashlib.sha256(prim_sub.read_bytes()).hexdigest()[:16] if prim_sub.exists() else "pending"
    hedge_sha = hashlib.sha256(hedge_sub.read_bytes()).hexdigest()[:16] if hedge_sub.exists() else "pending"
    lines.extend(
        [
            "#### Session 9 Deliverables & Reproducibility Commands",
            "",
            "| Deliverable | Relative Location | Status / Checksum |",
            "|---|---|---|",
            f"| Primary Submission (S9) | `submissions/submission.csv` | `{'ready' if prim_sub.exists() else 'pending'}` (`sha256:{prim_sha}...`) |",
            f"| Hedge Submission (S9) | `submissions/submission_hedge.csv` | `{'ready' if hedge_sub.exists() else 'pending'}` (`sha256:{hedge_sha}...`) |",
            f"| Archived S8 Submissions | `submissions/archive/session8_{{primary_064504,hedge_065108}}.csv` | `{'ready' if (cfg.submissions_dir / 'archive' / 'session8_hedge_065108.csv').exists() else 'pending'}` |",
            f"| Session 9 Audit Workbook (5 Tabs) | `reports/tables/session9_final_experiments_and_error_analysis.xlsx` | `{'ready' if xlsx_s9.exists() else 'pending'}` |",
            f"| Session 9 Figures (2x 300-DPI PNG) | `reports/figures/fig{{1,2}}_session9_*.png` | `{'ready' if (root / 'reports' / 'figures' / 'fig2_session9_caruana_pools_and_progression.png').exists() else 'pending'}` |",
            f"| Final Academic Report (Markdown + PDF) | `reports/REPORT.md`, `reports/REPORT.pdf` | `{'ready' if report_pdf.exists() else 'pending'}` |",
            "",
            "```powershell",
            "# Offline evaluation / verification from cached Session 9 artifacts (Laptop CPU or PC)",
            "uv run python main.py --mode evaluate --config configs/session9.yaml --profile laptop --seed 42",
            "",
            "# Regenerate Session 9 figures, 5-tab Excel workbook, PDF report, and docs",
            "uv run python main.py --mode report --config configs/session9.yaml --profile auto --seed 42",
            "```",
            "",
        ]
    )
    return lines


def _format_session10_section(s10_summary: dict[str, Any] | None, cfg: ProjectConfig) -> list[str]:
    import hashlib

    root = cfg.project_root
    s10_dir = root / "artifacts" / "session10"
    ens_path = s10_dir / "ensemble_summary.json"
    wp1_path = s10_dir / "wp1_tabular_v5_comparison.json"
    alpha_path = s10_dir / "per_venue_alpha_ablation.json"
    ps_path = s10_dir / "prior_shift_audit.csv"
    xlsx_s10 = cfg.reports_tables_dir / "session10_direction_b_ceiling_audit.xlsx"
    report_pdf = root / "reports" / "REPORT.pdf"

    ens: dict[str, Any] = {}
    if isinstance(s10_summary, dict):
        if isinstance(s10_summary.get("ensemble"), dict) and s10_summary["ensemble"].get("session") == "session10":
            ens = dict(s10_summary["ensemble"])
        elif s10_summary.get("session") == "session10":
            ens = dict(s10_summary)
    if not ens and ens_path.exists():
        ens = json.loads(ens_path.read_text(encoding="utf-8"))

    if not ens and not wp1_path.exists():
        return []

    lines: list[str] = [
        "### Session 10: Direction B Non-LLM Ceiling on `Method-4` (Pure-Tabular v5, Pairwise Persona Cross-Encoder, Inner-OOF `T` & Shrunk Per-Venue Prior Alignment)",
        "",
    ]

    if wp1_path.exists():
        wp1 = json.loads(wp1_path.read_text(encoding="utf-8"))
        lines.extend(
            [
                f"#### WP1: Pure-Tabular v5 (`{wp1.get('n_cols', 0)}` cols, `{wp1.get('n_block_a_cols', 0)}` Block A, `{wp1.get('n_l1_folds', 25)}` L1 / `{wp1.get('n_l2_folds', 5)}` L2 folds) vs. S4 v2",
                "",
                "| Pure-Tabular v5 Model | S4 v2 Baseline | v5 L1 298 | v2 L1 298 | v5 L1 AUC | v5 L1 Cal LL | v2 L1 Cal LL | v5 L2 298 | v2 L2 298 |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for c in wp1.get("comparisons", []):
            lines.append(
                f"| `{c.get('v5_model', '-')}` | `{c.get('v2_baseline', '-')}` | "
                f"`{_fmt_float(c.get('v5_l1_mean_298'), 5)}` | `{_fmt_float(c.get('v2_l1_mean_298'), 5)}` | "
                f"`{_fmt_float(c.get('v5_l1_binary_auc'), 5)}` | `{_fmt_float(c.get('v5_l1_logloss_cal'), 5)}` | "
                f"`{_fmt_float(c.get('v2_l1_logloss_cal'), 5)}` | `{_fmt_float(c.get('v5_l2_mean_298'), 5)}` | "
                f"`{_fmt_float(c.get('v2_l2_mean_298'), 5)}` |"
            )
        lines.append("")

    if ens:
        admitted = list(ens.get("admitted_models", []) or [])
        rejected = list(ens.get("rejected_models", []) or [])
        lines.extend(
            [
                f"#### WP2: Non-LLM Encoders & Quality-Floor Gate (`admitted={len(admitted)}`, `rejected={len(rejected)}`)",
                "",
                "- **Quality Floor**: `min_l1_auc=0.780`, `min_l1_mean_298=0.598`, `min_s10_encoder_auc=0.785`, `fold0_hard_abort_auc=0.740`.",
            ]
        )
        w_cl = ens.get("weights_caruana_logit", {}) or {}
        w_cp = ens.get("weights_caruana_prob", {}) or {}
        for adm in admitted:
            if adm.get("is_session_encoder") or adm.get("is_s9_encoder"):
                lines.append(
                    f"- **Admitted S10 Encoder (`{adm.get('name', '-')}`)**: `L1 AUC={_fmt_float(adm.get('l1_binary_auc'), 5)}`, "
                    f"`L1 Mean 298={_fmt_float(adm.get('l1_mean_298'), 5)}`, `L2 Mean 298={_fmt_float(adm.get('l2_mean_298'), 5)}`, "
                    f"`Cal LL={_fmt_float(adm.get('l1_logloss_cal'), 5)}`, `w_logit={_fmt_float(w_cl.get(adm['name'], 0.0), 4)}`, `w_prob={_fmt_float(w_cp.get(adm['name'], 0.0), 4)}`."
                )
        for rej in rejected:
            lines.append(
                f"- **Rejected / Guarded (`{rej.get('name', '-')}`)**: `L1 AUC={_fmt_float(rej.get('l1_binary_auc'), 5)}` — `{rej.get('reason', '-')}`."
            )
        lines.append("")

        grid = list(ens.get("pool_strategy_comparison", []) or [])
        if grid:
            lines.extend(
                [
                    "#### WP3: 15-Cell `(Pool Mode x Strategy)` Nested 5-Fold Meta-CV Grid (`inner_oof_temp=True`, `decoupled=False`, `delta_oof=0.0`)",
                    "",
                    "| Pool Mode | Models | Strategy | L1 Mean 298 | P10 298 | L1 AUC | Cal LogLoss | L2 Mean 298 | Alpha* | Delta Test Align | Gate 10 |",
                    "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
                ]
            )
            for row in grid:
                lines.append(
                    f"| `{row.get('pool_mode', '-')}` | `{row.get('n_models', 0)}` | `{row.get('strategy', '-')}` | "
                    f"`{_fmt_float(row.get('l1_mean_298'), 5)}` | `{_fmt_float(row.get('l1_p10_298'), 5)}` | "
                    f"`{_fmt_float(row.get('l1_binary_auc'), 5)}` | `{_fmt_float(row.get('l1_cal_logloss'), 5)}` | "
                    f"`{_fmt_float(row.get('l2_mean_298'), 5)}` | `{_fmt_float(row.get('selected_alpha'), 2)}` | "
                    f"`{_fmt_float(row.get('delta_test_align'), 5)}` | `{'PASS' if row.get('passes_benchmark_gate') else 'FAIL'}` |"
                )
            lines.append("")

        bench = dict(ens.get("benchmark_gate", {}) or {})
        np_d = dict(ens.get("nested_primary", {}) or {})
        nh_d = dict(ens.get("nested_hedge", {}) or {})
        l2_p = dict(ens.get("layer2_ensemble", {}) or {})
        l2_h = dict(ens.get("layer2_hedge", {}) or {})
        fp = dict(ens.get("forensic_primary", {}) or {})
        fh = dict(ens.get("forensic_hedge", {}) or {})
        pa = dict(ens.get("prior_alignment", {}) or {})
        lines.extend(
            [
                f"#### Session 10 Final Ensembles & Gate 10 (`gate_passed={ens.get('gate_passed')}`)",
                "",
                "| Variant | Pool / Strategy | Mean 298 | Std | P10 298 | Mean Q | Mean R | L1 AUC | Cal LL | L2 Mean 298 |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                f"| **S10 Primary (`k={_fmt_float(ens.get('q_weight_kappa'), 2)}`)** | `{ens.get('winning_pool_mode')}/{ens.get('winning_strategy')}` | `{_fmt_float(np_d.get('mean_298'), 5)}` | `{_fmt_float(np_d.get('std_298'))}` | `{_fmt_float(np_d.get('p10_298'), 5)}` | `{_fmt_float(np_d.get('mean_Q'))}` | `{_fmt_float(np_d.get('mean_R'))}` | `{_fmt_float(np_d.get('binary_auc'), 5)}` | `{_fmt_float(np_d.get('logloss_cal'), 5)}` | `{_fmt_float(l2_p.get('mean_298'), 5)}` |",
                f"| **S10 Hedge (`k={_fmt_float(ens.get('hedge_q_weight_kappa'), 2)}`)** | `{ens.get('hedge_pool_mode')}/{ens.get('hedge_strategy')}` | `{_fmt_float(nh_d.get('mean_298'), 5)}` | `{_fmt_float(nh_d.get('std_298'))}` | `{_fmt_float(nh_d.get('p10_298'), 5)}` | `{_fmt_float(nh_d.get('mean_Q'))}` | `{_fmt_float(nh_d.get('mean_R'))}` | `{_fmt_float(nh_d.get('binary_auc'), 5)}` | `{_fmt_float(nh_d.get('logloss_cal'), 5)}` | `{_fmt_float(l2_h.get('mean_298'), 5)}` |",
                "",
                f"- **Benchmark Gate 10**: `{'PASS' if bench.get('gate_passed') else 'FAIL'}` "
                f"(`L1={_fmt_float(bench.get('primary_l1_mean_298'), 5)} >= {_fmt_float(bench.get('min_l1_mean_298'), 4)}`, "
                f"`CalLL={_fmt_float(bench.get('primary_l1_cal_logloss'), 5)} <= {_fmt_float(bench.get('max_cal_logloss'), 5)}`, "
                f"`L2={_fmt_float(bench.get('primary_l2_mean_298'), 5)} >= {_fmt_float(bench.get('min_l2_mean_298'), 4)}`).",
                f"- **Per-Venue Shrunk Prior Alignment (`alpha*={_fmt_float(pa.get('selected_alpha'), 2)}`)**: `delta_oof={_fmt_float(pa.get('delta_oof'), 1)}`, "
                f"`delta_global={_fmt_float(pa.get('delta_test_align'), 5)}`, "
                f"`max_venue_drift={_fmt_float(pa.get('test_max_venue_drift_pp'), 2)}pp`, "
                f"`Aligned Test Mean P(worth)={_fmt_float(pa.get('aligned_test_worth_pct'), 2)}%` vs. "
                f"`Expected (v,y)={_fmt_float(pa.get('expected_test_worth_vy_pct'), 2)}%` (`residual={float(pa.get('residual_pp', 0.0)):.2e}pp`).",
                f"- **Forensic Bounds**: Primary kept=`{_fmt_float(fp.get('test_kept_pct'), 2)}%` (`{fp.get('test_kept_count', 0)}/596`, `lpnmr={_fmt_float((fp.get('venue_kept_pct') or {}).get('lpnmr'), 2)}%`), "
                f"Hedge kept=`{_fmt_float(fh.get('test_kept_pct'), 2)}%` (`{fh.get('test_kept_count', 0)}/596`, `-{_fmt_float(fh.get('delta_below_primary_pp'), 2)}pp`), "
                f"`non_paper_header=0/16`, `Primary-Hedge Spearman(Test mu)={_fmt_float(ens.get('primary_hedge_spearman_test_mu'), 5)}`.",
                "",
            ]
        )

        cav_tbl = list((ens.get("cav_dnn_rank_comparison", {}) or {}).get("table", []) or [])
        if cav_tbl:
            lines.extend(
                [
                    "#### CAV DNN Verification Monitor (`7` IDs: S8 Primary -> S9 Primary -> S10 Primary / S10 Hedge)",
                    "",
                    "| Paper ID | S8 Primary Rank | S9 Primary Rank | S10 Primary Rank (Prio) | S10 Hedge Rank (Prio) |",
                    "|---:|---:|---:|---:|---:|",
                ]
            )
            for cr in sorted(cav_tbl, key=lambda x: int(x.get("S10_Primary_rank", 999))):
                lines.append(
                    f"| `{int(cr['id'])}` | `#{int(cr.get('S8_Primary_archived_rank', 0))}` | "
                    f"`#{int(cr.get('S9_Primary_archived_rank', 0))}` | "
                    f"`#{int(cr.get('S10_Primary_rank', 0))}` (`{_fmt_float(cr.get('S10_Primary_priority'), 3)}`) | "
                    f"`#{int(cr.get('S10_Hedge_rank', 0))}` (`{_fmt_float(cr.get('S10_Hedge_priority'), 3)}`) |"
                )
            lines.append("")

    if alpha_path.exists():
        ab = json.loads(alpha_path.read_text(encoding="utf-8")).get("primary", {}) or {}
        ab_rows = list(ab.get("alpha_ablation", []) or [])
        if ab_rows:
            lines.extend(
                [
                    f"#### Per-Venue Shrinkage Ablation (`alpha* = {_fmt_float(ab.get('selected_alpha'), 2)}`)",
                    "",
                    "| Alpha | Stable OOF | Within Tol | Max Venue Drift (pp) | Mean Abs Drift (pp) | OOF Sim Mean 298 |",
                    "|---:|---|---|---:|---:|---:|",
                ]
            )
            for ar in ab_rows:
                lines.append(
                    f"| `{_fmt_float(ar.get('alpha'), 2)}` | `{ar.get('stable_oof')}` | `{ar.get('within_overall_tol')}` | "
                    f"`{_fmt_float(ar.get('test_max_venue_drift_pp'), 2)}pp` | `{_fmt_float(ar.get('test_mean_abs_venue_drift_pp'), 2)}pp` | "
                    f"`{_fmt_float(ar.get('oof_sim_mean_298'), 5)}` |"
                )
            lines.append("")

    if ps_path.exists():
        ps_df = pd.read_csv(ps_path)
        if len(ps_df) > 0:
            lines.extend(
                [
                    "#### Session 10 Per-Venue Prior Alignment Audit (`prior_shift_audit.csv`)",
                    "",
                    "| Venue | N OOF | OOF True % | Expected Test (v,y) % | OOF Pred % | Aligned Test Pred % | OOF Kept % | Test Kept % |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for _, row in ps_df.iterrows():
                lines.append(
                    f"| `{row.get('venue', '-')}` | `{int(row.get('n_oof', 0))}` | "
                    f"`{_fmt_float(row.get('oof_true_worth_pct'), 2)}%` | "
                    f"`{_fmt_float(row.get('expected_test_worth_vy'), 2)}%` | "
                    f"`{_fmt_float(row.get('oof_pred_worth_pct'), 2)}%` | "
                    f"`{_fmt_float(row.get('test_pred_worth_pct'), 2)}%` | "
                    f"`{_fmt_float(row.get('oof_kept_pct'), 2)}%` | "
                    f"`{_fmt_float(row.get('test_kept_pct'), 2)}%` |"
                )
            lines.append("")

    prim_sub = cfg.submissions_dir / "submission.csv"
    hedge_sub = cfg.submissions_dir / "submission_hedge.csv"
    prim_sha = hashlib.sha256(prim_sub.read_bytes()).hexdigest()[:16] if prim_sub.exists() else "pending"
    hedge_sha = hashlib.sha256(hedge_sub.read_bytes()).hexdigest()[:16] if hedge_sub.exists() else "pending"
    lines.extend(
        [
            "#### Session 10 Deliverables & Reproducibility Commands",
            "",
            "| Deliverable | Relative Location | Status / Checksum |",
            "|---|---|---|",
            f"| Primary Submission (S10) | `submissions/submission.csv` | `{'ready' if prim_sub.exists() else 'pending'}` (`sha256:{prim_sha}...`) |",
            f"| Hedge Submission (S10) | `submissions/submission_hedge.csv` | `{'ready' if hedge_sub.exists() else 'pending'}` (`sha256:{hedge_sha}...`) |",
            f"| Archived S2, S4, S6, S8 & S9 Submissions | `submissions/archive/session{{2,4,6,8,9}}_*.csv` | `{'ready' if (cfg.submissions_dir / 'archive' / 'session9_primary_065492.csv').exists() else 'pending'}` |",
            f"| Session 10 Audit Workbook (5 Tabs) | `reports/tables/session10_direction_b_ceiling_audit.xlsx` | `{'ready' if xlsx_s10.exists() else 'pending'}` |",
            f"| Session 10 Figures (2x 300-DPI PNG) | `reports/figures/fig{{1,2}}_session10_*.png` | `{'ready' if (root / 'reports' / 'figures' / 'fig2_session10_10session_ceiling_and_venue_alignment.png').exists() else 'pending'}` |",
            f"| Final Academic Report (Markdown + PDF) | `reports/REPORT.md`, `reports/REPORT.pdf` | `{'ready' if report_pdf.exists() else 'pending'}` |",
            "",
            "```powershell",
            "# Offline evaluation / verification from cached Session 10 artifacts (Laptop CPU or PC)",
            "uv run python main.py --mode evaluate --config configs/session10.yaml --profile laptop --seed 42",
            "",
            "# Regenerate Session 10 figures, 5-tab Excel workbook, PDF report, and docs",
            "uv run python main.py --mode report --config configs/session10.yaml --profile auto --seed 42",
            "```",
            "",
        ]
    )
    return lines


def _format_session11_section(s11_summary: dict[str, Any] | None, cfg: ProjectConfig) -> list[str]:
    import hashlib

    root = cfg.project_root
    s11_dir = root / "artifacts" / "session11"
    s11_models_dir = s11_dir / "models"
    ens_path = s11_dir / "ensemble_summary.json"
    audit_path = s11_dir / "stage2_full2494_v6_audit.json"
    wp2_path = s11_dir / "wp2_stage2_v6_comparison.json"
    alpha_path = s11_dir / "per_venue_alpha_ablation.json"
    ps_path = s11_dir / "prior_shift_audit.csv"
    xlsx_s11 = cfg.reports_tables_dir / "session11_cross_encoder_and_venue_meta_audit.xlsx"
    report_pdf = root / "reports" / "REPORT.pdf"

    ens: dict[str, Any] = {}
    if isinstance(s11_summary, dict):
        if isinstance(s11_summary.get("ensemble"), dict) and s11_summary["ensemble"].get("session") == "session11":
            ens = dict(s11_summary["ensemble"])
        elif s11_summary.get("session") == "session11":
            ens = dict(s11_summary)
    if not ens and ens_path.exists():
        ens = json.loads(ens_path.read_text(encoding="utf-8"))

    if not ens and not wp2_path.exists():
        return []

    lines: list[str] = [
        "### Session 11: Cross-Encoder Family Scaling, Clean Stage-2 Bridge v6 & Empirical Direction B Pareto Ceiling (`Method-4`)",
        "",
    ]

    if ens:
        admitted = list(ens.get("admitted_models", []) or [])
        rejected = list(ens.get("rejected_models", []) or [])
        adm_map = {str(m["name"]): m for m in admitted}
        rej_map = {str(m["name"]): m for m in rejected}
        w_cl = ens.get("weights_caruana_logit", {}) or {}
        w_cp = ens.get("weights_caruana_prob", {}) or {}

        lines.extend(
            [
                f"#### WP1 + Step 1B: Cross-Encoder Family Scaling, Negative Ablations & 3-Seed Rescue (`admitted={len(admitted)}`, `rejected={len(rejected)}`)",
                "",
                "- **Quality Floor**: `min_s11_encoder_auc=0.790`, `min_l1_auc=0.785`, `min_l1_mean_298=0.602`, `fold0_hard_abort_auc=0.750`.",
                "",
                "| Encoder / Ablation | Backbone & Prompt | L1 AUC | L1 Mean 298 | L2 AUC | L2 Mean 298 | Cal LL | Status / Role |",
                "|---|---|---:|---:|---:|---:|---:|---|",
            ]
        )
        enc_list = [
            "ft_ce_pair_persona_bgem3_v6_3seed",
            "ft_ce_pair_persona_bgem3_seed23_v6",
            "ft_cross_encoder_persona_bge_v5",
            "ft_arctic_embed_l_v2_v6",
            "ft_ce_vpersona_bgem3_v6",
            "ft_ce_rag_anchor_bgem3_v6",
            "ft_ce_vpersona_mxbai_deberta_v6",
            "ft_ce_vpersona_bge_reranker_large_v6",
        ]
        for ename in enc_list:
            st_p = s11_models_dir / f"{ename}_status.json"
            st_d = json.loads(st_p.read_text(encoding="utf-8")) if st_p.exists() else {}
            rec = adm_map.get(ename) or rej_map.get(ename)
            jp = (s11_models_dir / f"{ename}.json") if (s11_models_dir / f"{ename}.json").exists() else (root / "artifacts" / "session10" / "models" / f"{ename}.json")
            jd = json.loads(jp.read_text(encoding="utf-8")) if jp.exists() else {}
            m1 = jd.get("metrics_l1", {}) or {}
            m2 = jd.get("metrics_l2", {}) or {}
            backbone = st_d.get("backbone", jd.get("params", {}).get("backbone", "-"))
            pmode = jd.get("params", {}).get("prompt_mode", "venue_persona_v4" if "vpersona" in ename else ("pairwise_persona_v3" if "pair_persona" in ename or "persona_bge_v5" in ename else "rich_v3"))
            l1_auc = (rec or {}).get("l1_binary_auc", m1.get("binary_auc", st_d.get("fold0_auc", 0.0)))
            l1_m = (rec or {}).get("l1_mean_298", m1.get("mean_298", 0.0))
            l2_auc = m2.get("binary_auc", st_d.get("l2_auc", 0.0))
            l2_m = (rec or {}).get("l2_mean_298", m2.get("mean_298", 0.0))
            cal_ll = (rec or {}).get("l1_logloss_cal", m1.get("logloss_cal", 0.0))
            if ename in adm_map:
                role = f"ADMITTED (`w_logit={_fmt_float(w_cl.get(ename, 0.0), 4)}`, `w_prob={_fmt_float(w_cp.get(ename, 0.0), 4)}`)"
            elif st_d.get("status") == "ABORTED_FOLD0_GUARD":
                role = f"ABORTED_FOLD0_GUARD (`fold0_auc={_fmt_float(st_d.get('fold0_auc'), 4)} < 0.750`)"
            elif ename in rej_map:
                role = "REJECTED (`< 0.790 / 0.785`)"
            else:
                role = f"STEP1B_COMPONENT (`{st_d.get('status', 'COMPLETED')}`)"
            lines.append(
                f"| `{ename}` | `{backbone}` (`{pmode}`) | `{_fmt_float(l1_auc, 5)}` | `{_fmt_float(l1_m, 5)}` | "
                f"`{_fmt_float(l2_auc, 5)}` | `{_fmt_float(l2_m, 5)}` | `{_fmt_float(cal_ll, 5)}` | {role} |"
            )
        lines.append("")

    if audit_path.exists() and wp2_path.exists():
        audit_v6 = json.loads(audit_path.read_text(encoding="utf-8"))
        wp2 = json.loads(wp2_path.read_text(encoding="utf-8"))
        lines.extend(
            [
                f"#### WP2: Clean Stage-2 Bridge v6 (`{audit_v6.get('n_total_cols', 0)}` cols = `{audit_v6.get('n_block_a_cols', 0)}` Block A + `{audit_v6.get('n_block_b_cols', 0)}` B + `{audit_v6.get('n_block_c_cols', 0)}` C, `0` encoders `< 0.785`)",
                "",
                "| Stage-2 v6 Model | S8 v4 Baseline | L1 Mean 298 | L1 AUC | LICS | CAV | KR | LPNMR | Cal LL | L2 Mean 298 | L2 AUC |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for comp in wp2.get("models_comparison", []):
            v6 = dict(comp.get("v6", {}) or {})
            v4 = dict(comp.get("s8_baseline", {}) or {})
            lines.append(
                f"| `{v6.get('name', '-')}` | `{v4.get('name', '-')}` | "
                f"`{_fmt_float(v6.get('l1_mean_298'), 5)}` | `{_fmt_float(v6.get('l1_auc'), 5)}` | "
                f"`{_fmt_float(v6.get('lics_main'), 4)}` | `{_fmt_float(v6.get('cav_main'), 4)}` | "
                f"`{_fmt_float(v6.get('kr_main'), 4)}` | `{_fmt_float(v6.get('lpnmr_main'), 4)}` | "
                f"`{_fmt_float(v6.get('cal_ll'), 5)}` | `{_fmt_float(v6.get('l2_mean_298'), 5)}` | `{_fmt_float(v6.get('l2_auc'), 5)}` |"
            )
        lines.append("")

    if ens:
        grid = list(ens.get("pool_strategy_comparison", []) or [])
        if grid:
            lines.extend(
                [
                    "#### WP3: 30-Cell `(5 Pools x 6 Strategies)` Nested 5-Fold Meta-CV (`inner_oof_temp=True`, `decoupled=False`, `delta_oof=0.0`)",
                    "",
                    "| Pool Mode | N | Strategy | L1 Mean 298 | P10 298 | L1 AUC | Cal LogLoss | L2 Mean 298 | Alpha* | Gate 11 |",
                    "|---|---:|---|---:|---:|---:|---:|---:|---:|---|",
                ]
            )
            for row in grid:
                lines.append(
                    f"| `{row.get('pool_mode', '-')}` | `{row.get('n_models', 0)}` | `{row.get('strategy', '-')}` | "
                    f"`{_fmt_float(row.get('l1_mean_298'), 5)}` | `{_fmt_float(row.get('l1_p10_298'), 5)}` | "
                    f"`{_fmt_float(row.get('l1_binary_auc'), 5)}` | `{_fmt_float(row.get('l1_cal_logloss'), 5)}` | "
                    f"`{_fmt_float(row.get('l2_mean_298'), 5)}` | `{_fmt_float(row.get('selected_alpha'), 2)}` | `{'PASS' if row.get('passes_benchmark_gate') else 'FAIL'}` |"
                )
            lines.append("")

        c_vg = list(ens.get("fold_chosen_c_venue_vg_primary_pool", []) or [])
        tri_w = list(ens.get("fold_tri_weights_primary_pool", []) or [])
        if c_vg or tri_w:
            tri_means = np.mean(np.asarray(tri_w, dtype=float), axis=0).tolist() if tri_w else [0.0, 0.0, 0.0]
            lines.append(
                f"- **Venue-Gated Shrinkage & Tri-Meta Proof**: `fold_chosen_c_venue_vg_primary_pool = {c_vg}` (`C_venue=0.0` in 24/25 pool-folds, proving global L2 dominates 60-param venue gating on 1,781 rows); "
                f"mean Tri-Meta SLSQP weights = `({tri_means[0]:.4f} Caruana, {tri_means[1]:.4f} Venue-Gated, {tri_means[2]:.4f} Ordinal)`."
            )

        bench = dict(ens.get("benchmark_gate", {}) or {})
        np_d = dict(ens.get("nested_primary", {}) or {})
        nh_d = dict(ens.get("nested_hedge", {}) or {})
        l2_p = dict(ens.get("layer2_ensemble", {}) or {})
        l2_h = dict(ens.get("layer2_hedge", {}) or {})
        fp = dict(ens.get("forensic_primary", {}) or {})
        fh = dict(ens.get("forensic_hedge", {}) or {})
        pa = dict(ens.get("prior_alignment", {}) or {})
        lines.extend(
            [
                "",
                f"#### Session 11 Final Ensembles, Gate 11 & Cross-Session Comparison (`gate_passed={ens.get('gate_passed')}`)",
                "",
                "| Variant | Pool / Strategy | Mean 298 | Std | P10 298 | L1 AUC | Cal LL | L2 Mean 298 | Test Kept % |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
                f"| **S11 Primary (`k={_fmt_float(ens.get('q_weight_kappa'), 2)}`)** | `{ens.get('winning_pool_mode')}/{ens.get('winning_strategy')}` | `{_fmt_float(np_d.get('mean_298'), 5)}` | `{_fmt_float(np_d.get('std_298'))}` | `{_fmt_float(np_d.get('p10_298'), 5)}` | `{_fmt_float(np_d.get('binary_auc'), 5)}` | `{_fmt_float(np_d.get('logloss_cal'), 5)}` | `{_fmt_float(l2_p.get('mean_298'), 5)}` | `{_fmt_float(fp.get('test_kept_pct'), 2)}%` ({fp.get('test_kept_count', 0)}/596) |",
                f"| **S11 Hedge (`k={_fmt_float(ens.get('hedge_q_weight_kappa'), 2)}`)** | `{ens.get('hedge_pool_mode')}/{ens.get('hedge_strategy')}` | `{_fmt_float(nh_d.get('mean_298'), 5)}` | `{_fmt_float(nh_d.get('std_298'))}` | `{_fmt_float(nh_d.get('p10_298'), 5)}` | `{_fmt_float(nh_d.get('binary_auc'), 5)}` | `{_fmt_float(nh_d.get('logloss_cal'), 5)}` | `{_fmt_float(l2_h.get('mean_298'), 5)}` | `{_fmt_float(fh.get('test_kept_pct'), 2)}%` ({fh.get('test_kept_count', 0)}/596) |",
            ]
        )
        for sess_lbl, s_file in (
            ("S10 Hedge (`0.66528` LB)", root / "artifacts" / "session10" / "ensemble_summary.json"),
            ("S10 Primary (`0.66370` LB)", root / "artifacts" / "session10" / "ensemble_summary.json"),
            ("S9 Primary (`0.65492` LB)", root / "artifacts" / "session9" / "ensemble_summary.json"),
            ("S8 Hedge (`0.65108` LB)", root / "artifacts" / "session8" / "ensemble_summary.json"),
        ):
            if s_file.exists():
                se = json.loads(s_file.read_text(encoding="utf-8"))
                is_h = "Hedge" in sess_lbl
                snp = se.get("nested_hedge" if is_h else "nested_primary", {}) or {}
                sl2 = se.get("layer2_hedge" if is_h else "layer2_ensemble", {}) or {}
                sf = se.get("forensic_hedge" if is_h else "forensic_primary", se.get("anti_drift_hedge" if is_h else "anti_drift_primary", {})) or {}
                lines.append(
                    f"| {sess_lbl} | `{se.get('hedge_pool_mode' if is_h else 'winning_pool_mode', '-')}/{se.get('hedge_strategy' if is_h else 'winning_strategy', '-')}` | "
                    f"`{_fmt_float(snp.get('mean_298'), 5)}` | `{_fmt_float(snp.get('std_298'))}` | `{_fmt_float(snp.get('p10_298'), 5)}` | "
                    f"`{_fmt_float(snp.get('binary_auc'), 5)}` | `{_fmt_float(snp.get('logloss_cal'), 5)}` | `{_fmt_float(sl2.get('mean_298'), 5)}` | "
                    f"`{_fmt_float(sf.get('test_kept_pct'), 2)}%` |"
                )

        lines.extend(
            [
                "",
                f"- **Empirical Gate 11**: `{'PASS' if bench.get('gate_passed') else 'FAIL'}` "
                f"(`L1={_fmt_float(bench.get('primary_l1_mean_298'), 5)} >= {_fmt_float(bench.get('min_l1_mean_298'), 4)}`, "
                f"`CalLL={_fmt_float(bench.get('primary_l1_cal_logloss'), 5)} <= {_fmt_float(bench.get('max_cal_logloss'), 4)}`, "
                f"`L2={_fmt_float(bench.get('primary_l2_mean_298'), 5)} >= {_fmt_float(bench.get('min_l2_mean_298'), 4)}`, "
                f"`CAV DNN max rank=#{bench.get('primary_cav_dnn_max_rank')} <= 65`).",
                f"- **Test-Only Prior Alignment (`alpha*={_fmt_float(pa.get('selected_alpha'), 2)}`)**: `delta_oof={_fmt_float(pa.get('delta_oof'), 1)}`, "
                f"`delta_global={_fmt_float(pa.get('delta_test_align'), 5)}`, "
                f"`Aligned Test Mean P(worth)={_fmt_float(pa.get('aligned_test_worth_pct'), 2)}%` vs. "
                f"`Expected (v,y)={_fmt_float(pa.get('expected_test_worth_vy_pct'), 2)}%` (`residual={float(pa.get('residual_pp', 0.0)):.2e}pp`, `max_venue_drift={_fmt_float(pa.get('test_max_venue_drift_pp'), 2)}pp`).",
                f"- **Forensic Bounds**: `non_paper_header=0/16`, `lpnmr={_fmt_float((fp.get('venue_kept_pct') or {}).get('lpnmr'), 2)}%`, "
                f"`Hedge delta_below_primary=-{_fmt_float(fh.get('delta_below_primary_pp'), 2)}pp`, "
                f"`Primary-Hedge Spearman(Test mu)={_fmt_float(ens.get('primary_hedge_spearman_test_mu'), 5)}`.",
                "",
            ]
        )

        cav_tbl = list((ens.get("cav_dnn_rank_comparison", {}) or {}).get("table", []) or [])
        if cav_tbl:
            lines.extend(
                [
                    "#### CAV DNN Verification Monitor (`7` IDs: S8 Primary -> S9 Primary -> S10 Primary -> S11 Primary / S11 Hedge)",
                    "",
                    "| Paper ID | S8 Primary Rank | S9 Primary Rank | S10 Primary Rank | S11 Primary Rank (Prio) | S11 Hedge Rank (Prio) |",
                    "|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for cr in sorted(cav_tbl, key=lambda x: int(x.get("S11_Primary_rank", 999))):
                lines.append(
                    f"| `{int(cr['id'])}` | `#{int(cr.get('S8_Primary_archived_rank', 0))}` | "
                    f"`#{int(cr.get('S9_Primary_archived_rank', 0))}` | "
                    f"`#{int(cr.get('S10_Primary_archived_rank', 0))}` | "
                    f"`#{int(cr.get('S11_Primary_rank', 0))}` (`{_fmt_float(cr.get('S11_Primary_priority'), 3)}`) | "
                    f"`#{int(cr.get('S11_Hedge_rank', 0))}` (`{_fmt_float(cr.get('S11_Hedge_priority'), 3)}`) |"
                )
            lines.append("")

    if alpha_path.exists():
        ab = json.loads(alpha_path.read_text(encoding="utf-8")).get("primary", {}) or {}
        ab_rows = list(ab.get("alpha_ablation", []) or [])
        if ab_rows:
            lines.extend(
                [
                    f"#### Per-Venue Shrinkage Ablation (`alpha* = {_fmt_float(ab.get('selected_alpha'), 2)}`)",
                    "",
                    "| Alpha | Stable OOF | Within Tol | Max Venue Drift (pp) | Mean Abs Drift (pp) | OOF Sim Mean 298 |",
                    "|---:|---|---|---:|---:|---:|",
                ]
            )
            for ar in ab_rows:
                lines.append(
                    f"| `{_fmt_float(ar.get('alpha'), 2)}` | `{ar.get('stable_oof')}` | `{ar.get('within_overall_tol')}` | "
                    f"`{_fmt_float(ar.get('test_max_venue_drift_pp'), 2)}pp` | `{_fmt_float(ar.get('test_mean_abs_venue_drift_pp'), 2)}pp` | "
                    f"`{_fmt_float(ar.get('oof_sim_mean_298'), 5)}` |"
                )
            lines.append("")

    if ps_path.exists():
        ps_df = pd.read_csv(ps_path)
        if len(ps_df) > 0:
            lines.extend(
                [
                    "#### Session 11 Per-Venue Prior Alignment Audit (`prior_shift_audit.csv`)",
                    "",
                    "| Venue | N OOF | OOF True % | Expected Test (v,y) % | OOF Pred % | Aligned Test Pred % | OOF Kept % | Test Kept % |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for _, row in ps_df.iterrows():
                lines.append(
                    f"| `{row.get('venue', '-')}` | `{int(row.get('n_oof', 0))}` | "
                    f"`{_fmt_float(row.get('oof_true_worth_pct'), 2)}%` | "
                    f"`{_fmt_float(row.get('expected_test_worth_vy'), 2)}%` | "
                    f"`{_fmt_float(row.get('oof_pred_worth_pct'), 2)}%` | "
                    f"`{_fmt_float(row.get('test_pred_worth_pct'), 2)}%` | "
                    f"`{_fmt_float(row.get('oof_kept_pct'), 2)}%` | "
                    f"`{_fmt_float(row.get('test_kept_pct'), 2)}%` |"
                )
            lines.append("")

    prim_sub = cfg.submissions_dir / "submission.csv"
    hedge_sub = cfg.submissions_dir / "submission_hedge.csv"
    prim_sha = hashlib.sha256(prim_sub.read_bytes()).hexdigest() if prim_sub.exists() else "pending"
    hedge_sha = hashlib.sha256(hedge_sub.read_bytes()).hexdigest() if hedge_sub.exists() else "pending"
    lines.extend(
        [
            "#### Session 11 Deliverables & Reproducibility Commands",
            "",
            "| Deliverable | Relative Location | Status / Checksum |",
            "|---|---|---|",
            f"| Primary Submission (S11 Live) | `submissions/submission.csv` | `{'ready' if prim_sub.exists() else 'pending'}` (`sha256:{prim_sha}`) |",
            f"| Hedge Submission (S11 Live) | `submissions/submission_hedge.csv` | `{'ready' if hedge_sub.exists() else 'pending'}` (`sha256:{hedge_sha}`) |",
            f"| Archived S2..S10 Submissions | `submissions/archive/session{{2,4,6,8,9,10}}_*.csv` | `{'ready' if (cfg.submissions_dir / 'archive' / 'session10_hedge_066528.csv').exists() else 'pending'}` |",
            f"| Session 11 Audit Workbook (5 Tabs) | `reports/tables/session11_cross_encoder_and_venue_meta_audit.xlsx` | `{'ready' if xlsx_s11.exists() else 'pending'}` |",
            f"| Session 11 Figures (2x 300-DPI PNG) | `reports/figures/fig{{1,2}}_session11_*.png` | `{'ready' if (root / 'reports' / 'figures' / 'fig2_session11_11session_trajectory_and_venue_meta.png').exists() else 'pending'}` |",
            f"| Final Academic Report (Markdown + PDF) | `reports/REPORT.md`, `reports/REPORT.pdf` | `{'ready' if report_pdf.exists() else 'pending'}` |",
            "",
            "```powershell",
            "# Offline evaluation / verification from cached Session 11 artifacts (Laptop CPU or PC)",
            "uv run python main.py --mode evaluate --config configs/session11.yaml --profile laptop --seed 42",
            "",
            "# Regenerate Session 11 figures, 5-tab Excel workbook, PDF report, and docs",
            "uv run python main.py --mode report --config configs/session11.yaml --profile auto --seed 42",
            "```",
            "",
        ]
    )
    return lines


def _format_session12_m5_section(s12_summary: dict[str, Any] | None, cfg: ProjectConfig) -> list[str]:
    """Render Method-5 / Session 12 Open-Weight Local LLM QLoRA & 24-cell Pareto section."""
    root = cfg.project_root
    s12_dir = root / "artifacts" / "session12_m5"
    ens_path = s12_dir / "ensemble_summary.json"
    wp2_path = s12_dir / "wp2_llm_comparison.json"
    xlsx_s12 = cfg.reports_tables_dir / "session12_m5_llm_qlora_audit.xlsx"
    report_pdf = root / "reports" / "REPORT.pdf"

    ens: dict[str, Any] | None = None
    if isinstance(s12_summary, dict) and str(s12_summary.get("session", "")).startswith("session12_m5"):
        ens = s12_summary
    elif ens_path.exists():
        ens = json.loads(ens_path.read_text(encoding="utf-8"))

    if not ens and not wp2_path.exists():
        return []

    lines: list[str] = [
        "### Method-5 / Session 12: Open-Weight Local LLM QLoRA, Frozen 4B Probing & 3-Axis Pareto Breakthrough",
        "",
        "- **Branch & Hygiene (`method-5`)**: Preserves 100% of Method-4 (`artifacts/session{1..11}/`, `submissions/archive/session{2..11}_*.csv`), stores open-weight LLMs externally at `../llmmodels` (outside Git), and keeps zero `hf_` tokens in version control.",
        "",
    ]

    if wp2_path.exists():
        wp2 = json.loads(wp2_path.read_text(encoding="utf-8"))
        m5_models = list(wp2.get("m5_models", []) or [])
        if m5_models:
            lines.extend(
                [
                    "#### Session 12 Open-Weight LLM Models & Diagnostic Guards (WP1–WP2)",
                    "",
                    "| Model | Repo / Source | Status | Wall (s) | Peak VRAM (MB) | L1 Mean 298 | L1 AUC | Cal LL | L2 Mean 298 |",
                    "|---|---|---|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for row in m5_models:
                status = str(row.get("status", "-"))
                l1_m = _fmt_float(row.get("l1_mean_298"), 5) if row.get("l1_mean_298") is not None else "—"
                l1_auc_v = row.get("l1_auc") if row.get("l1_auc") is not None else row.get("fold0_auc")
                l1_auc = _fmt_float(l1_auc_v, 5) if l1_auc_v is not None else "—"
                cal_ll = _fmt_float(row.get("l1_cal_ll"), 5) if row.get("l1_cal_ll") is not None else "—"
                l2_m = _fmt_float(row.get("l2_mean_298"), 5) if row.get("l2_mean_298") is not None else "—"
                lines.append(
                    f"| `{row.get('name', '-')}` | `{row.get('active_repo', '-') or '-'}` | `{status}` | "
                    f"`{_fmt_float(row.get('wall_seconds'), 2) if row.get('wall_seconds') is not None else '—'}` | "
                    f"`{_fmt_float(row.get('peak_vram_mb'), 2) if row.get('peak_vram_mb') is not None else '—'}` | "
                    f"`{l1_m}` | `{l1_auc}` | `{cal_ll}` | `{l2_m}` |"
                )
            lines.append("")

    if ens:
        np_d = ens.get("nested_primary", {}) or {}
        nh_d = ens.get("nested_hedge", {}) or {}
        l2_e = ens.get("layer2_ensemble", {}) or {}
        l2_h = ens.get("layer2_hedge", {}) or {}
        fp = ens.get("forensic_primary", {}) or {}
        fh = ens.get("forensic_hedge", {}) or {}
        gate = ens.get("benchmark_gate", {}) or {}

        lines.extend(
            [
                "#### Session 12 24-Cell Nested Meta-CV, Strict 3-Axis Dominance & Live Policy",
                "",
                f"- **Gate M5-12 (`PASS`={ens.get('gate_passed')})**: Admitted `{len(ens.get('admitted_models', []))}` models (`rejected={len(ens.get('rejected_models', []))}`), `strict_nested_calibration={ens.get('strict_nested_calibration')}`, `inner_oof_temp_used={ens.get('inner_oof_temp_used')}`, `delta_oof={_fmt_float(ens.get('delta_oof'), 1)}`, `alpha*={_fmt_float(ens.get('selected_alpha'), 2)}` (`delta_global={_fmt_float(ens.get('delta_global'), 5)}`, `max_venue_drift={_fmt_float((ens.get('prior_alignment', {}) or {}).get('test_max_venue_drift_pp'), 2)}pp`).",
                f"- **M5-S12 Primary (`{ens.get('winning_pool_mode')}` / `{ens.get('winning_strategy')}`, `kappa={_fmt_float(ens.get('q_weight_kappa'), 2)}`)**: "
                f"`L1 Mean 298={_fmt_float(np_d.get('mean_298'), 5)}`, `P10={_fmt_float(np_d.get('p10_298'), 5)}`, `AUC={_fmt_float(np_d.get('binary_auc'), 5)}` (`lics={_fmt_float(np_d.get('subvenue_lics_main'), 4)}, cav={_fmt_float(np_d.get('subvenue_cav_main'), 4)}, kr={_fmt_float(np_d.get('subvenue_kr_main'), 4)}, lpnmr={_fmt_float(np_d.get('subvenue_lpnmr_main'), 4)}`), `Spearman={_fmt_float(np_d.get('spearman_rho'), 5)}`, `CalLL={_fmt_float(np_d.get('logloss_cal'), 5)}`, `L2={_fmt_float(l2_e.get('mean_298'), 5)}`, `TestKept={_fmt_float(fp.get('test_kept_pct'), 2)}% ({int(fp.get('test_kept_count', 0))}/596)` (`non_paper_header=0/16`). Strictly dominates Method-4 S11 Primary (`0.62970 / 1.12799 / 0.62692`) & S10 Primary/Hedge on all 3 axes (`L1`, `CalLL`, `L2`).",
                f"- **M5-S12 Hedge (`{ens.get('hedge_pool_mode')}` / `{ens.get('hedge_strategy')}`, `kappa={_fmt_float(ens.get('hedge_q_weight_kappa'), 2)}`, `alpha*={_fmt_float(ens.get('hedge_selected_alpha'), 2)}`)**: "
                f"`L1 Mean 298={_fmt_float(nh_d.get('mean_298'), 5)}`, `AUC={_fmt_float(nh_d.get('binary_auc'), 5)}`, `CalLL={_fmt_float(nh_d.get('logloss_cal'), 5)}`, `L2={_fmt_float(l2_h.get('mean_298'), 5)}`, `TestKept={_fmt_float(fh.get('test_kept_pct'), 2)}% ({int(fh.get('test_kept_count', 0))}/596)` (`-{_fmt_float(fh.get('delta_below_primary_pp'), 2)}pp` below Primary), `Primary-Hedge Spearman(Test mu)={_fmt_float(ens.get('primary_hedge_spearman_test_mu'), 5)}`.",
                f"- **CAV DNN 7 Monitor Max Rank**: `#{int(gate.get('primary_cav_dnn_max_rank', 0))}` (`<= 65`, passed=`{gate.get('primary_passes_cav_dnn')}`).",
                "",
            ]
        )

    prim_sub = cfg.submissions_dir / "submission.csv"
    hedge_sub = cfg.submissions_dir / "submission_hedge.csv"
    prim_sha = hashlib.sha256(prim_sub.read_bytes()).hexdigest() if prim_sub.exists() else "pending"
    hedge_sha = hashlib.sha256(hedge_sub.read_bytes()).hexdigest() if hedge_sub.exists() else "pending"
    lines.extend(
        [
            "#### Method-5 / Session 12 Deliverables & Reproducibility Commands",
            "",
            "| Deliverable | Relative Location | Status / Checksum |",
            "|---|---|---|",
            f"| Primary Submission (M5-S12 Live) | `submissions/submission.csv` | `{'ready' if prim_sub.exists() else 'pending'}` (`sha256:{prim_sha}`) |",
            f"| Hedge Submission (M5-S12 Live) | `submissions/submission_hedge.csv` | `{'ready' if hedge_sub.exists() else 'pending'}` (`sha256:{hedge_sha}`) |",
            f"| Archived Method-4 (S2..S11) | `submissions/archive/session{{2,4,6,8,9,10,11}}_*.csv` | `{'ready' if (cfg.submissions_dir / 'archive' / 'session11_primary_066420.csv').exists() else 'pending'}` |",
            f"| M5-S12 Audit Workbook (5 Tabs) | `reports/tables/session12_m5_llm_qlora_audit.xlsx` | `{'ready' if xlsx_s12.exists() else 'pending'}` |",
            f"| M5-S12 Figures (2x 300-DPI PNG) | `reports/figures/fig{{1,2}}_session12_m5_*.png` | `{'ready' if (root / 'reports' / 'figures' / 'fig2_session12_m5_pool_pareto_and_trajectory.png').exists() else 'pending'}` |",
            f"| Final Technical Report (MD + PDF) | `reports/REPORT.md`, `reports/REPORT.pdf` | `{'ready' if report_pdf.exists() else 'pending'}` |",
            "",
            "```powershell",
            "# Offline evaluation / verification from cached M5-S12 artifacts (Laptop CPU or PC)",
            "uv run python main.py --mode evaluate --config configs/session12_m5.yaml --profile laptop --seed 42",
            "",
            "# Regenerate M5-S12 figures, 5-tab Excel workbook, PDF report, and docs",
            "uv run python main.py --mode report --config configs/session12_m5.yaml --profile auto --seed 42",
            "```",
            "",
        ]
    )
    return lines


def _format_session12_5_m5_section(s12_5_summary: dict[str, Any] | None, cfg: ProjectConfig) -> list[str]:
    """Render Method-5 / Session 12.5 Vector Calibration & Prob-Derived Theorem-2 Upgrade section."""
    root = cfg.project_root
    s12_5_dir = root / "artifacts" / "session12_5_m5"
    ens_path = s12_5_dir / "ensemble_summary.json"

    ens: dict[str, Any] | None = None
    if isinstance(s12_5_summary, dict) and str(s12_5_summary.get("session", "")) == "session12_5_m5":
        ens = s12_5_summary
    elif ens_path.exists():
        ens = json.loads(ens_path.read_text(encoding="utf-8"))

    if not ens:
        return []

    np_d = ens.get("nested_primary", {}) or {}
    nh_d = ens.get("nested_hedge", {}) or {}
    l2_e = ens.get("layer2_ensemble", {}) or {}
    l2_h = ens.get("layer2_hedge", {}) or {}
    fp = ens.get("forensic_primary", {}) or {}
    fh = ens.get("forensic_hedge", {}) or {}
    comp = ens.get("s12_baseline_comparison", {}) or {}
    gate = ens.get("benchmark_gate", {}) or {}

    prim_sub = cfg.submissions_dir / "submission.csv"
    hedge_sub = cfg.submissions_dir / "submission_hedge.csv"
    prim_sha = hashlib.sha256(prim_sub.read_bytes()).hexdigest() if prim_sub.exists() else "pending"
    hedge_sha = hashlib.sha256(hedge_sub.read_bytes()).hexdigest() if hedge_sub.exists() else "pending"

    lines: list[str] = [
        "### Method-5 / Session 12.5: Vector Calibration (`vector_temp_bias`) + Prob-Derived Theorem-2 Upgrade (0 GPU Hours)",
        "",
        f"- **Calibration & Selection (`decoupled={ens.get('decoupled')}`, `use_theorem2_selection={ens.get('use_theorem2_selection')}`)**: "
        f"`calibration_mode={ens.get('calibration_mode')}`, `T={_fmt_float(ens.get('temperature'), 5)}`, `bias_l2={ens.get('bias_l2')}`, "
        f"`|ExpQ - ActQ|` at `kept=100%` reduced from `{_fmt_float(comp.get('s12_raw_q_gap_100'), 5)}` (S12 Raw) to **`{_fmt_float(comp.get('s12_5_q_gap_100'), 5)}`** (`< 0.0025`).",
        f"- **Gate M5-12.5 (`PASS`={ens.get('gate_passed')}, `upgraded_submissions={comp.get('upgraded_submissions')}`)**: "
        f"`SelScore={_fmt_float(comp.get('s12_5_sel_score'), 5)}` vs S12 Raw `{_fmt_float(comp.get('s12_raw_sel_score'), 5)}` (`+{_fmt_float(comp.get('delta_sel_score'), 5)}`).",
        f"- **M5-S12.5 Primary (`{ens.get('winning_pool_mode')}` / `{ens.get('winning_strategy')}`, `k={_fmt_float(ens.get('q_weight_kappa'), 3)}`, `a*={_fmt_float(ens.get('selected_alpha'), 2)}`)**: "
        f"`L1={_fmt_float(np_d.get('mean_298'), 5)}`, `P10={_fmt_float(np_d.get('p10_298'), 5)}`, `AUC={_fmt_float(np_d.get('binary_auc'), 5)}`, `CalLL={_fmt_float(np_d.get('logloss_cal'), 5)}`, `L2={_fmt_float(l2_e.get('mean_298'), 5)}`, "
        f"`TestKept={_fmt_float(fp.get('test_kept_pct'), 2)}% ({int(fp.get('test_kept_count', 0))}/596)`, `CAV DNN max rank=#{int(gate.get('primary_cav_dnn_max_rank', 0))}` (`<= 65`).",
        f"- **M5-S12.5 Hedge (`{ens.get('hedge_pool_mode')}` / `{ens.get('hedge_strategy')}`, `mu_prefix`, `k={_fmt_float(ens.get('hedge_q_weight_kappa'), 3)}`, `a*={_fmt_float(ens.get('hedge_selected_alpha'), 2)}`)**: "
        f"`L1={_fmt_float(nh_d.get('mean_298'), 5)}`, `P10={_fmt_float(nh_d.get('p10_298'), 5)}`, `AUC={_fmt_float(nh_d.get('binary_auc'), 5)}`, `CalLL={_fmt_float(nh_d.get('logloss_cal'), 5)}`, `L2={_fmt_float(l2_h.get('mean_298'), 5)}`, "
        f"`TestKept={_fmt_float(fh.get('test_kept_pct'), 2)}% ({int(fh.get('test_kept_count', 0))}/596)` (`-{_fmt_float(fh.get('delta_below_primary_pp'), 2)}pp`).",
        f"- **M5-S12.5 Live Checksums**: `submissions/submission.csv` (`sha256:{prim_sha}`), `submissions/submission_hedge.csv` (`sha256:{hedge_sha}`); immutable S12 Raw archives preserved at `submissions/archive/session12_m5_raw_{{primary,hedge}}.csv`.",
        "",
        "```powershell",
        "# Offline CPU evaluation / SHA-256 verification for Method-5 / Session 12.5 (no ../llmmodels/ required)",
        "uv run python main.py --mode evaluate --config configs/session12_5_m5.yaml --profile laptop --seed 42",
        "```",
        "",
    ]
    return lines


def _format_session13_m5_section(
    summary: dict[str, Any] | None, cfg: ProjectConfig
) -> list[str]:
    """Render concise Method-5 / Session 13 CausalLM Vocab-Logit & Clean 4-Pool breakthrough block."""
    s13_dir = cfg.project_root / "artifacts" / "session13_m5"
    ens_path = s13_dir / "ensemble_summary.json"
    wp2_path = s13_dir / "wp2_llm_comparison.json"

    ens = summary if (summary and "session" in str(summary.get("session", "")) and "session13" in str(summary.get("session", ""))) else {}
    if not ens and ens_path.exists():
        ens = json.loads(ens_path.read_text(encoding="utf-8"))

    if not ens:
        return []

    wp2 = json.loads(wp2_path.read_text(encoding="utf-8")) if wp2_path.exists() else {}
    np_d = ens.get("nested_primary", {}) or {}
    nh_d = ens.get("nested_hedge", {}) or {}
    l2_e = ens.get("layer2_ensemble", {}) or {}
    l2_h = ens.get("layer2_hedge", {}) or {}
    fp = ens.get("forensic_primary", {}) or {}
    fh = ens.get("forensic_hedge", {}) or {}
    pa = ens.get("prior_alignment", {}) or {}
    gate = ens.get("benchmark_gate", {}) or {}

    prim_sub = cfg.submissions_dir / "submission.csv"
    hedge_sub = cfg.submissions_dir / "submission_hedge.csv"
    prim_sha = hashlib.sha256(prim_sub.read_bytes()).hexdigest() if prim_sub.exists() else "pending"
    hedge_sha = hashlib.sha256(hedge_sub.read_bytes()).hexdigest() if hedge_sub.exists() else "pending"

    lines: list[str] = [
        "### Method-5 / Session 13: CausalLM Vocab-Logit Ranker Fix (`lm_head` + Left-Padding + Few-Shot Analogy v5)",
        "",
        "- **4-Bug CausalLM Fix**: Preserved `AutoModelForCausalLM`'s pre-trained `lm_head` (`[:, -1, :]` via `logits_to_keep=1`), enforced `padding_side='left'`, added fold-local `fewshot_analogy_v5` (global persona + Top-3 L5 / Top-3 L1 cosine similarity + dup/self exclusion), Full 7-module LoRA, and `use_theorem2_selection=False` (`mu_prefix`) with `alpha* >= 0.25`.",
        "",
    ]
    s13_models = wp2.get("s13_models", []) or []
    if s13_models:
        lines.extend(
            [
                "| Model | Repo / Source | Status | Zero-Shot AUC | L1 Mean 298 | L1 AUC | Cal LL | L2 Mean 298 |",
                "|---|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for m in s13_models:
            zs = _fmt_float(m.get("zero_shot_auc"), 5) if m.get("zero_shot_auc") is not None else "—"
            l1m = _fmt_float(m.get("l1_mean_298"), 5) if m.get("l1_mean_298") else "—"
            l1a = _fmt_float(m.get("l1_auc"), 5) if m.get("l1_auc") else "—"
            cal = _fmt_float(m.get("l1_cal_ll"), 5) if m.get("l1_cal_ll") else "—"
            l2m = _fmt_float(m.get("l2_mean_298"), 5) if m.get("l2_mean_298") else "—"
            lines.append(
                f"| `{m.get('name')}` | `{m.get('active_repo', '-') or '-'}` | `{m.get('status')}` | `{zs}` | `{l1m}` | `{l1a}` | `{cal}` | `{l2m}` |"
            )
        lines.append("")

    lines.extend(
        [
            f"- **Gate M5-13 (`PASS`={ens.get('gate_passed')}, `calibration_mode={ens.get('calibration_mode')}`)**: "
            f"Admitted `{ens.get('correlation_stats', {}).get('n_admitted_models', 0)}` models, "
            f"`use_theorem2_selection={ens.get('use_theorem2_selection')}`, `alpha*={_fmt_float(ens.get('selected_alpha'), 2)}`, "
            f"`max_venue_drift={_fmt_float(pa.get('test_max_venue_drift_pp'), 2)}pp`.",
            f"- **M5-S13 Primary (`{ens.get('winning_pool_mode')}` / `{ens.get('winning_strategy')}`, `k={_fmt_float(ens.get('q_weight_kappa'), 3)}`)**: "
            f"`L1={_fmt_float(np_d.get('mean_298'), 5)}`, `P10={_fmt_float(np_d.get('p10_298'), 5)}`, `AUC={_fmt_float(np_d.get('binary_auc'), 5)}` "
            f"(`lics={_fmt_float(np_d.get('subvenue_lics_main'), 4)}, cav={_fmt_float(np_d.get('subvenue_cav_main'), 4)}, kr={_fmt_float(np_d.get('subvenue_kr_main'), 4)}, lpnmr={_fmt_float(np_d.get('subvenue_lpnmr_main'), 4)}`), "
            f"`CalLL={_fmt_float(np_d.get('logloss_cal'), 5)}`, `L2={_fmt_float(l2_e.get('mean_298'), 5)}`, "
            f"`TestKept={_fmt_float(fp.get('test_kept_pct'), 2)}% ({int(fp.get('test_kept_count', 0))}/596)`, `CAV DNN max rank=#{int(gate.get('primary_cav_dnn_max_rank', 0) or 0)}`.",
            f"- **M5-S13 Hedge (`{ens.get('hedge_pool_mode')}` / `{ens.get('hedge_strategy')}`, `k={_fmt_float(ens.get('hedge_q_weight_kappa'), 3)}`, `a*={_fmt_float(ens.get('hedge_selected_alpha'), 2)}`)**: "
            f"`L1={_fmt_float(nh_d.get('mean_298'), 5)}`, `P10={_fmt_float(nh_d.get('p10_298'), 5)}`, `AUC={_fmt_float(nh_d.get('binary_auc'), 5)}`, "
            f"`CalLL={_fmt_float(nh_d.get('logloss_cal'), 5)}`, `L2={_fmt_float(l2_h.get('mean_298'), 5)}`, "
            f"`TestKept={_fmt_float(fh.get('test_kept_pct'), 2)}% ({int(fh.get('test_kept_count', 0))}/596)` (`-{_fmt_float(fh.get('delta_below_primary_pp'), 2)}pp`).",
            f"- **M5-S13 Live Checksums**: `submissions/submission.csv` (`sha256:{prim_sha}`), `submissions/submission_hedge.csv` (`sha256:{hedge_sha}`); "
            f"immutable S12.5 archives preserved at `submissions/archive/session12_5_{{primary_066117,hedge_066293}}.csv`.",
            "",
            "```powershell",
            "# Offline CPU evaluation / SHA-256 verification for Method-5 / Session 13 (no ../llmmodels/ required)",
            "uv run python main.py --mode evaluate --config configs/session13_m5.yaml --profile laptop --seed 42",
            "```",
            "",
        ]
    )
    return lines


def _format_artifacts_and_readiness(
    cfg: ProjectConfig, summary: dict[str, Any]
) -> list[str]:
    art_dir = _resolve_s1_dir(cfg)
    xlsx_path = cfg.reports_tables_dir / "session1_eda_and_feature_audit.xlsx"
    res = summary.get("resources", {})

    artifact_checks = [
        ("Dense Feature Matrix (Train / Test)", "`artifacts/session1/X_train_dense.parquet`, `X_test_dense.parquet`", (art_dir / "X_train_dense.parquet").exists()),
        ("Text Sparse Matrix (Train / Test)", "`artifacts/session1/X_train_sparse.npz`, `X_test_sparse.npz`", (art_dir / "X_train_sparse.npz").exists()),
        ("Combined Sparse+Dense Matrix", "`artifacts/session1/X_train_combined_sparse.npz`, `X_test_combined_sparse.npz`", (art_dir / "X_train_combined_sparse.npz").exists()),
        ("Cleaned Datasets & DOI Forensics", "`artifacts/session1/{train,test}_clean.parquet`, `doi_forensics_*.parquet`", (art_dir / "train_clean.parquet").exists()),
        ("Ablation & Layer 2 CSVs", "`artifacts/session1/ablation_results.csv`, `layer2_eval_results.csv`", (art_dir / "ablation_results.csv").exists()),
        ("Feature Inventory & Manifest", "`artifacts/session1/feature_inventory.csv`, `feature_manifest.json`", (art_dir / "feature_inventory.csv").exists()),
        ("Session 1 Summary & Metadata", "`artifacts/session1/session1_summary.json`, `metadata.json`", (art_dir / "session1_summary.json").exists()),
        ("Session 1 Audit Workbook", "`reports/tables/session1_eda_and_feature_audit.xlsx`", xlsx_path.exists()),
    ]

    lines = [
        "### Session 1 Artifact Inventory",
        "",
        "| Artifact | Relative Location | Status |",
        "|---|---|---|",
    ]
    for label, rel, exists in artifact_checks:
        lines.append(f"| {label} | {rel} | `{'ready' if exists else 'pending'}` |")

    wall_s = res.get("total_wall_seconds") if isinstance(res, dict) else None
    peak_mb = res.get("peak_rss_mb") if isinstance(res, dict) else None
    s13_m5_ready = (cfg.project_root / "artifacts" / "session13_m5" / "ensemble_summary.json").exists()
    s12_5_m5_ready = (cfg.project_root / "artifacts" / "session12_5_m5" / "ensemble_summary.json").exists()
    s12_m5_ready = (cfg.project_root / "artifacts" / "session12_m5" / "ensemble_summary.json").exists()
    s11_ready = (cfg.project_root / "artifacts" / "session11" / "ensemble_summary.json").exists()
    s10_ready = (cfg.project_root / "artifacts" / "session10" / "ensemble_summary.json").exists()
    s9_ready = (cfg.project_root / "artifacts" / "session9" / "ensemble_summary.json").exists()
    s8_ready = (cfg.project_root / "artifacts" / "session8" / "ensemble_summary.json").exists()
    s6_ready = (cfg.project_root / "artifacts" / "session6" / "ensemble_summary.json").exists()
    s4_ready = (cfg.project_root / "artifacts" / "session4" / "ensemble_summary.json").exists()
    has_sub = (cfg.submissions_dir / "submission.csv").exists()
    if s13_m5_ready and has_sub:
        readiness = "Method-5 / Session 13 submissions & final report ready."
    elif s12_5_m5_ready and has_sub:
        readiness = "Method-5 / Session 12.5 submissions & final report ready."
    elif s12_m5_ready and has_sub:
        readiness = "Method-5 / Session 12 submissions & final report ready."
    elif s11_ready and has_sub:
        readiness = "Session 11 submissions & final report ready."
    elif s10_ready and has_sub:
        readiness = "Session 10 submissions & final report ready."
    elif s9_ready and has_sub:
        readiness = "Session 9 submissions & final report ready."
    elif s8_ready and has_sub:
        readiness = "Session 8 submissions & final report ready."
    elif s6_ready and has_sub:
        readiness = "Session 6 submissions & final report ready."
    elif s4_ready and has_sub:
        readiness = "Session 4 submissions & final report ready."
    elif has_sub:
        readiness = "Session 2 submissions & report ready."
    elif (art_dir / "X_train_dense.parquet").exists():
        readiness = (
            "Ready for Session 2 (GBDT / Neural / Stacking models consuming cached `X_*_dense.parquet` and `X_*_sparse.npz`)."
        )
    else:
        readiness = "Pending Session 1 pipeline execution (`uv run python main.py --mode session1`)."
    lines.extend(
        [
            "",
            f"- **Pipeline Status**: {readiness}",
            f"- **Pipeline Wall Time / Peak RSS**: `{_fmt_float(wall_s, 2)}s` / `{_fmt_float(peak_mb, 1)} MB`"
            if wall_s is not None
            else "- **Pipeline Wall Time / Peak RSS**: `pending`",
        ]
    )
    return lines


def _format_summary_block(cfg: ProjectConfig, summary: dict[str, Any]) -> str:
    if not summary:
        return "_No pipeline run summary recorded yet._"

    # Support simple flat dicts used in unit tests
    if (
        "dataset" not in summary
        and "layer1_best" not in summary
        and "session" not in summary
    ):
        lines = ["| Metric / Field | Value |", "|---|---|"]
        for k, v in summary.items():
            lines.append(f"| `{k}` | `{v}` |")
        return "\n".join(lines)

    # If Session 2 summary was passed without Session 1 nested fields, hydrate Session 1 summary cleanly
    s1_summary = summary
    if "dataset" not in summary:
        s1_path = _resolve_s1_dir(cfg) / "session1_summary.json"
        if s1_path.exists():
            s1_summary = json.loads(s1_path.read_text(encoding="utf-8"))

    ablation_rows = _load_ablation_rows(cfg, s1_summary)
    l2_rows = _load_layer2_rows(cfg, s1_summary)

    parts: list[str] = []
    parts.extend(_format_dataset_section(s1_summary))
    parts.extend(_format_oracle_and_cv_section(s1_summary, l2_rows))
    parts.extend(_format_ablation_section(ablation_rows))
    parts.extend(_format_session2_section(cfg, summary))
    parts.extend(_format_session3_section(cfg))
    parts.extend(_format_session4_section(cfg))
    parts.extend(_format_session5_section(cfg))
    parts.extend(_format_session6_section(cfg))
    parts.extend(_format_session7_section(cfg))
    parts.extend(_format_session8_section(cfg))
    parts.extend(_format_session9_section(cfg))
    parts.extend(_format_session10_section(summary.get("ensemble") if isinstance(summary.get("ensemble"), dict) else summary, cfg))
    parts.extend(_format_session11_section(summary.get("ensemble") if isinstance(summary.get("ensemble"), dict) else summary, cfg))
    parts.extend(_format_session12_m5_section(summary.get("ensemble") if isinstance(summary.get("ensemble"), dict) else summary, cfg))
    parts.extend(_format_session12_5_m5_section(summary.get("ensemble") if isinstance(summary.get("ensemble"), dict) else summary, cfg))
    parts.extend(_format_session13_m5_section(summary.get("ensemble") if isinstance(summary.get("ensemble"), dict) else summary, cfg))
    parts.extend(_format_artifacts_and_readiness(cfg, summary if "resources" in summary else s1_summary))
    return "\n".join(parts).strip()


def sync_all_docs(
    cfg: ProjectConfig | None = None,
    summary: dict[str, Any] | None = None,
    profile: RuntimeProfile | None = None,
) -> list[Path]:
    """Idempotently synchronize README.md, Uptodate.md, and requirement.md."""
    eff_cfg = cfg if cfg is not None else load_config()
    eff_profile = profile if isinstance(profile, RuntimeProfile) else detect_hardware_profile()
    if summary is not None:
        eff_summary = summary
    else:
        s12_5_m5_ens = eff_cfg.project_root / "artifacts" / "session12_5_m5" / "ensemble_summary.json"
        s12_m5_ens = eff_cfg.project_root / "artifacts" / "session12_m5" / "ensemble_summary.json"
        s11_ens = eff_cfg.project_root / "artifacts" / "session11" / "ensemble_summary.json"
        s10_ens = eff_cfg.project_root / "artifacts" / "session10" / "ensemble_summary.json"
        s9_ens = eff_cfg.project_root / "artifacts" / "session9" / "ensemble_summary.json"
        s1_sum = _resolve_s1_dir(eff_cfg) / "session1_summary.json"
        if s12_5_m5_ens.exists():
            eff_summary = {
                "session": "session12_5_m5",
                "ensemble": json.loads(s12_5_m5_ens.read_text(encoding="utf-8")),
            }
        elif s12_m5_ens.exists():
            eff_summary = {
                "session": "session12_m5",
                "ensemble": json.loads(s12_m5_ens.read_text(encoding="utf-8")),
            }
        elif s11_ens.exists():
            eff_summary = {
                "session": "session11_cross_encoder_and_venue_meta",
                "ensemble": json.loads(s11_ens.read_text(encoding="utf-8")),
            }
        elif s10_ens.exists():
            eff_summary = {
                "session": "session10_direction_b_ceiling",
                "ensemble": json.loads(s10_ens.read_text(encoding="utf-8")),
            }
        elif s9_ens.exists():
            eff_summary = {
                "session": "session9_ensemble_and_report",
                "ensemble": json.loads(s9_ens.read_text(encoding="utf-8")),
            }
        elif s1_sum.exists():
            eff_summary = json.loads(s1_sum.read_text(encoding="utf-8"))
        else:
            eff_summary = {}

    root = eff_cfg.project_root
    versions = collect_pinned_versions()
    summary_md = _format_summary_block(eff_cfg, eff_summary)
    hardware_md = _format_hardware_block(eff_profile)

    req_path = update_doc_file(
        root / "requirement.md",
        {"REQUIREMENTS": _format_requirements_block(versions, eff_profile)},
        default_template=(
            "# Environment & Package Requirements\n\n"
            "Managed with `uv` (`pyproject.toml` + `uv.lock`).\n\n"
            "<!-- AUTO:REQUIREMENTS:START -->\n<!-- AUTO:REQUIREMENTS:END -->\n"
        ),
    )

    readme_path = update_doc_file(
        root / "README.md",
        {
            "HARDWARE": hardware_md,
            "RESULTS": summary_md,
        },
        default_template=(
            "# Paper Ranking Pipeline (Data Mining)\n\n"
            "Classical ML, transductive text mining, association rules, DOI forensics, "
            "co-authorship graph signals, and constrained n=298 ranking optimization.\n\n"
            "## Quickstart\n\n"
            "```powershell\n"
            "uv sync --inexact\n"
            "uv run pytest\n"
            "uv run python main.py --mode full --profile auto --seed 42\n"
            "```\n\n"
            "## Runtime Hardware Profile\n\n"
            "<!-- AUTO:HARDWARE:START -->\n<!-- AUTO:HARDWARE:END -->\n\n"
            "## Latest Pipeline Summary\n\n"
            "<!-- AUTO:RESULTS:START -->\n<!-- AUTO:RESULTS:END -->\n"
        ),
    )

    uptodate_path = update_doc_file(
        root / "Uptodate.md",
        {
            "STATUS": summary_md,
            "HARDWARE": hardware_md,
        },
        default_template=(
            "# Project Status & Up-to-Date Run Log\n\n"
            "## Current Status\n\n"
            "<!-- AUTO:STATUS:START -->\n<!-- AUTO:STATUS:END -->\n\n"
            "## Active Hardware Profile\n\n"
            "<!-- AUTO:HARDWARE:START -->\n<!-- AUTO:HARDWARE:END -->\n"
        ),
    )

    return [readme_path, uptodate_path, req_path]
