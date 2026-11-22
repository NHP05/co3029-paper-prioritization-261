"""Project configuration dataclass and YAML loader with dynamic root resolution."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


def resolve_project_root() -> Path:
    """Resolve project root from PROJECT_ROOT env var or repository structure."""
    env_root = os.environ.get("PROJECT_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


def _resolve_rel(root: Path, rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (root / p)


@dataclass
class ProjectConfig:
    """Centralized configuration for paths, CV, feature mining, and ensembles."""

    project_root: Path = field(default_factory=resolve_project_root)

    # Paths
    train_path: Path = field(init=False)
    test_path: Path = field(init=False)
    sample_sub_path: Path = field(init=False)
    baseline_sub_path: Path = field(init=False)
    artifacts_dir: Path = field(init=False)
    reports_tables_dir: Path = field(init=False)
    submissions_dir: Path = field(init=False)

    # Core / CV
    seed: int = 42
    id_threshold: int = 713
    n_splits: int = 5
    n_repeats: int = 5
    w_lt713: float = 0.5
    n_sim_trials: int = 1000
    target_eval_n: int = 298

    # Text mining & OOF meta
    word_ngram_range: tuple[int, int] = (1, 3)
    word_min_df: int = 2
    char_ngram_range: tuple[int, int] = (3, 5)
    char_min_df: int = 3
    bm25_k1: float = 1.2
    bm25_b: float = 0.75
    svd_dim: int = 50
    nmf_dim: int = 20
    lda_dim: int = 15
    skm_clusters: int = 12
    knn_ks: list[int] = field(default_factory=lambda: [1, 3, 5, 10])

    # Itemset / CAR mining
    car_min_support: float = 0.008
    car_min_lift: float = 1.4
    car_max_len: int = 3
    car_top_terms: int = 80

    # Graph forensics
    te_m_values: list[int] = field(default_factory=lambda: [5, 10])
    lp_alpha: float = 0.6
    lp_iters: int = 6
    anchor_l5_min: int = 2
    anchor_l1_min: int = 3
    anchor_l1_rate: float = 0.70

    # Temporal / block
    venue_year_te_m: int = 15
    local_nn_ks: list[int] = field(default_factory=lambda: [3, 7])

    # Baseline linear regularization
    baseline_dense_C: float = 0.05
    baseline_sparse_C: float = 0.5

    # Optional overrides used during construction
    _raw_paths: dict[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.project_root = Path(self.project_root).resolve()
        paths = self._raw_paths

        self.train_path = _resolve_rel(
            self.project_root, paths.get("train_path", "data/raw/train.csv")
        )

        primary_test = _resolve_rel(
            self.project_root, paths.get("test_path", "data/raw/Test.csv")
        )
        fallback_test = _resolve_rel(
            self.project_root, paths.get("test_fallback_path", "data/raw/test.csv")
        )
        alt_root_test = _resolve_rel(self.project_root, "test.csv")
        if primary_test.exists():
            self.test_path = primary_test
        elif fallback_test.exists():
            self.test_path = fallback_test
        elif alt_root_test.exists():
            self.test_path = alt_root_test
        else:
            self.test_path = primary_test

        self.sample_sub_path = _resolve_rel(
            self.project_root, paths.get("sample_sub_path", "data/raw/Submission.csv")
        )

        baseline_candidates = paths.get(
            "baseline_sub_candidates",
            [
                "submissions/submission_064833_baseline.csv",
                "submission/submission_064833_baseline.csv",
                "submissions/submission.csv",
                "submission.csv",
            ],
        )
        chosen_baseline: Path | None = None
        for cand in baseline_candidates:
            cand_path = _resolve_rel(self.project_root, cand)
            if cand_path.exists():
                chosen_baseline = cand_path
                break
        if chosen_baseline is None:
            chosen_baseline = _resolve_rel(
                self.project_root,
                baseline_candidates[0] if baseline_candidates else "submissions/submission_064833_baseline.csv",
            )
        self.baseline_sub_path = chosen_baseline

        self.artifacts_dir = _resolve_rel(
            self.project_root, paths.get("artifacts_dir", "artifacts/session1")
        )
        self.reports_tables_dir = _resolve_rel(
            self.project_root, paths.get("reports_tables_dir", "reports/tables")
        )
        self.submissions_dir = _resolve_rel(
            self.project_root, paths.get("submissions_dir", "submissions")
        )

        self.word_ngram_range = (int(self.word_ngram_range[0]), int(self.word_ngram_range[1]))
        self.char_ngram_range = (int(self.char_ngram_range[0]), int(self.char_ngram_range[1]))
        self.knn_ks = [int(k) for k in self.knn_ks]
        self.te_m_values = [int(m) for m in self.te_m_values]
        self.local_nn_ks = [int(k) for k in self.local_nn_ks]

    # Convenient aliases for itemset settings
    @property
    def min_support(self) -> float:
        return self.car_min_support

    @property
    def min_lift(self) -> float:
        return self.car_min_lift

    @property
    def max_len(self) -> int:
        return self.car_max_len

    @property
    def top_terms(self) -> int:
        return self.car_top_terms

    def ensure_output_dirs(self) -> None:
        """Create writable output directories if they do not exist."""
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.reports_tables_dir.mkdir(parents=True, exist_ok=True)
        self.submissions_dir.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly dictionary with stringified paths."""
        raw = asdict(self)
        raw.pop("_raw_paths", None)
        for k, v in list(raw.items()):
            if isinstance(v, Path):
                raw[k] = str(v)
        return raw


def load_config(config_path: str | Path | None = None) -> ProjectConfig:
    """Load ProjectConfig from YAML (defaults to configs/session1.yaml under project_root)."""
    root = resolve_project_root()

    if config_path is None:
        candidate = root / "configs" / "session1.yaml"
        cfg_file = candidate if candidate.exists() else None
    else:
        p = Path(config_path)
        if not p.is_absolute() and not p.exists():
            p = root / p
        if not p.exists():
            raise FileNotFoundError(f"Config file not found: {p}")
        cfg_file = p

    data: dict[str, Any] = {}
    if cfg_file is not None:
        with cfg_file.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected mapping in config YAML {cfg_file}, got {type(loaded)}")
        data = loaded

    paths_cfg = dict(data.get("paths", {}) or {})
    cv_cfg = dict(data.get("cv", {}) or {})
    text_cfg = dict(data.get("text", {}) or {})
    itemset_cfg = dict(data.get("itemsets", {}) or {})
    graph_cfg = dict(data.get("graph", {}) or {})
    temporal_cfg = dict(data.get("temporal", {}) or {})
    models_cfg = dict(data.get("models", {}) or {})

    return ProjectConfig(
        project_root=root,
        seed=int(data.get("seed", cv_cfg.get("seed", 42))),
        id_threshold=int(data.get("id_threshold", cv_cfg.get("id_threshold", 713))),
        n_splits=int(cv_cfg.get("n_splits", data.get("n_splits", 5))),
        n_repeats=int(cv_cfg.get("n_repeats", data.get("n_repeats", 5))),
        w_lt713=float(cv_cfg.get("w_lt713", data.get("w_lt713", 0.5))),
        n_sim_trials=int(cv_cfg.get("n_sim_trials", data.get("n_sim_trials", 1000))),
        target_eval_n=int(cv_cfg.get("target_eval_n", data.get("target_eval_n", 298))),
        word_ngram_range=tuple(text_cfg.get("word_ngram_range", (1, 3))),
        word_min_df=int(text_cfg.get("word_min_df", 2)),
        char_ngram_range=tuple(text_cfg.get("char_ngram_range", (3, 5))),
        char_min_df=int(text_cfg.get("char_min_df", 3)),
        bm25_k1=float(text_cfg.get("bm25_k1", 1.2)),
        bm25_b=float(text_cfg.get("bm25_b", 0.75)),
        svd_dim=int(text_cfg.get("svd_dim", 50)),
        nmf_dim=int(text_cfg.get("nmf_dim", 20)),
        lda_dim=int(text_cfg.get("lda_dim", 15)),
        skm_clusters=int(text_cfg.get("skm_clusters", 12)),
        knn_ks=list(text_cfg.get("knn_ks", [1, 3, 5, 10])),
        car_min_support=float(itemset_cfg.get("min_support", 0.008)),
        car_min_lift=float(itemset_cfg.get("min_lift", 1.4)),
        car_max_len=int(itemset_cfg.get("max_len", 3)),
        car_top_terms=int(itemset_cfg.get("top_terms", 80)),
        te_m_values=list(graph_cfg.get("te_m_values", [5, 10])),
        lp_alpha=float(graph_cfg.get("lp_alpha", 0.6)),
        lp_iters=int(graph_cfg.get("lp_iters", 6)),
        anchor_l5_min=int(graph_cfg.get("anchor_l5_min", 2)),
        anchor_l1_min=int(graph_cfg.get("anchor_l1_min", 3)),
        anchor_l1_rate=float(graph_cfg.get("anchor_l1_rate", 0.70)),
        venue_year_te_m=int(temporal_cfg.get("venue_year_te_m", 15)),
        local_nn_ks=list(temporal_cfg.get("local_nn_ks", [3, 7])),
        baseline_dense_C=float(models_cfg.get("baseline_dense_C", data.get("baseline_dense_C", 0.05))),
        baseline_sparse_C=float(models_cfg.get("baseline_sparse_C", data.get("baseline_sparse_C", 0.5))),
        _raw_paths=paths_cfg,
    )
