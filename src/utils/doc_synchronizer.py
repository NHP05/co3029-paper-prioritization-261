"""Idempotent marker-safe documentation synchronizer for README.md, Uptodate.md, and requirement.md."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.config import ProjectConfig
from src.utils.hardware_runtime import RuntimeProfile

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
    s4_ready = (cfg.project_root / "artifacts" / "session4" / "ensemble_summary.json").exists()
    readiness = (
        "Session 4 submissions & final report ready."
        if s4_ready and (cfg.submissions_dir / "submission.csv").exists()
        else (
            "Session 2 submissions & report ready."
            if (cfg.submissions_dir / "submission.csv").exists()
            else (
                "Ready for Session 2 (GBDT / Neural / Stacking models consuming cached `X_*_dense.parquet` and `X_*_sparse.npz`)."
                if (art_dir / "X_train_dense.parquet").exists()
                else "Pending Session 1 pipeline execution (`uv run python main.py --mode session1`)."
            )
        )
    )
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
    parts.extend(_format_artifacts_and_readiness(cfg, summary if "resources" in summary else s1_summary))
    return "\n".join(parts).strip()


def sync_all_docs(
    cfg: ProjectConfig,
    summary: dict[str, Any],
    profile: RuntimeProfile,
) -> list[Path]:
    """Idempotently synchronize README.md, Uptodate.md, and requirement.md."""
    root = cfg.project_root
    versions = collect_pinned_versions()
    summary_md = _format_summary_block(cfg, summary)
    hardware_md = _format_hardware_block(profile)

    req_path = update_doc_file(
        root / "requirement.md",
        {"REQUIREMENTS": _format_requirements_block(versions, profile)},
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
