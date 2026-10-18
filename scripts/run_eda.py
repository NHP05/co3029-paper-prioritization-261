"""Script to execute Exploratory Data Analysis (EDA) and export figures/tables for the CO3029 Report."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data.loader import DataLoader
from src.data.preprocessor import DataPreprocessor
from src.features.clustering_miner import ClusteringMiner
from src.features.coauthorship_miner import CoauthorshipMiner
from src.features.text_embeddings import TextEmbeddingExtractor
from src.utils.logger import get_logger
from src.utils.system_env import load_all_configs, resolve_path, set_global_seed


def run_eda() -> dict[str, Path]:
    """Run full EDA, save summary tables to reports/tables/ and plots to reports/figures/."""
    config = load_all_configs()
    set_global_seed(int(config.get("project", {}).get("seed", 42)))
    logger = get_logger("co3029.eda")

    fig_dir = resolve_path(config.get("paths", {}).get("figures_dir", "reports/figures"))
    tbl_dir = resolve_path(config.get("paths", {}).get("tables_dir", "reports/tables"))
    fig_dir.mkdir(parents=True, exist_ok=True)
    tbl_dir.mkdir(parents=True, exist_ok=True)

    loader = DataLoader(config)
    train_df, test_df, _ = loader.load_all(save_processed=True)

    prep = DataPreprocessor(config)
    train_proc, test_proc = prep.fit_transform(train_df, test_df)
    y_train = train_proc["Label"].to_numpy(dtype=np.int32)

    # 1. Missing Value & Dataset Overview Table
    missing_summary = pd.DataFrame(
        {
            "Column": train_df.columns,
            "Train_Missing_Count": [int(train_df[c].isna().sum()) for c in train_df.columns],
            "Train_Missing_Pct": [round(float(train_df[c].isna().mean() * 100), 2) for c in train_df.columns],
            "Test_Missing_Count": [
                int(test_df[c].isna().sum()) if c in test_df.columns else 0
                for c in train_df.columns
            ],
            "Test_Missing_Pct": [
                round(float(test_df[c].isna().mean() * 100), 2) if c in test_df.columns else 0.0
                for c in train_df.columns
            ],
        }
    )
    missing_table_path = tbl_dir / "missing_value_summary.csv"
    missing_summary.to_csv(missing_table_path, index=False)

    # 2. Venue vs Label Crosstab & Covariate Shift Table
    venue_ct = pd.crosstab(train_proc["venue"], train_proc["Label"])
    venue_ct["Train_Total"] = venue_ct.sum(axis=1)
    venue_ct["Train_Read_Rate_y_ge_2"] = (
        (venue_ct.get(2, 0) + venue_ct.get(3, 0) + venue_ct.get(4, 0) + venue_ct.get(5, 0))
        / venue_ct["Train_Total"]
    ).round(4)
    venue_ct["Train_Mean_Label"] = train_proc.groupby("venue")["Label"].mean().round(4)
    test_venue_counts = test_proc["venue"].value_counts()
    venue_ct["Test_Total"] = [int(test_venue_counts.get(v, 0)) for v in venue_ct.index]
    venue_table_path = tbl_dir / "label_venue_distribution.csv"
    venue_ct.reset_index().to_csv(venue_table_path, index=False)

    # 3. Plot: Label Distribution & Venue Covariate Shift
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    lbl_counts = train_proc["Label"].value_counts().sort_index()
    colors = ["#d95f02", "#7570b3", "#66a61e", "#1b9e77", "#e7298a"]
    bars = axes[0].bar(lbl_counts.index.astype(str), lbl_counts.values, color=colors, edgecolor="black")
    axes[0].set_title("Training Set Label Distribution (N = 2,494)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Priority Label (1 = Do Not Read, 5 = Must Read)")
    axes[0].set_ylabel("Number of Papers")
    for bar, cnt in zip(bars, lbl_counts.values):
        pct = cnt / len(train_proc) * 100
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 15,
            f"{cnt}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axes[0].set_ylim(0, max(lbl_counts.values) * 1.18)

    venue_comp = pd.DataFrame(
        {
            "Train (%)": train_proc["venue"].value_counts(normalize=True) * 100,
            "Test (%)": test_proc["venue"].value_counts(normalize=True) * 100,
        }
    ).fillna(0.0)
    venue_comp.plot(kind="bar", ax=axes[1], color=["#2b83ba", "#fdae61"], edgecolor="black")
    axes[1].set_title("Venue Distribution & Covariate Shift (Train vs. Test)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Publication Venue")
    axes[1].set_ylabel("Percentage of Split (%)")
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].legend(loc="upper right")

    plt.tight_layout()
    label_fig_path = fig_dir / "label_distribution.png"
    plt.savefig(label_fig_path, dpi=200)
    plt.close(fig)

    # 4. Plot: K-Means Elbow & Silhouette Curve on y >= 4 Semantic Embeddings
    emb_ext = TextEmbeddingExtractor(config)
    emb_ext.fit(train_proc, test_proc)
    tr_embs = emb_ext.transform(train_proc)

    c_miner = ClusteringMiner(config)
    elbow_df = c_miner.compute_elbow_and_silhouette(
        tr_embs, y_train, k_values=[2, 4, 6, 8, 10, 12, 14, 16]
    )
    elbow_table_path = tbl_dir / "kmeans_elbow_table.csv"
    elbow_df.to_csv(elbow_table_path, index=False)

    fig, ax1 = plt.subplots(figsize=(8, 4.8))
    ax1.plot(elbow_df["k"], elbow_df["inertia"], "o-", color="#1f78b4", linewidth=2, label="Inertia (WCSS)")
    ax1.set_xlabel("Number of Core Topic Clusters (K) on Papers with y >= 4")
    ax1.set_ylabel("Within-Cluster Sum of Squares (Inertia)", color="#1f78b4")
    ax1.tick_params(axis="y", labelcolor="#1f78b4")

    ax2 = ax1.twinx()
    ax2.plot(elbow_df["k"], elbow_df["silhouette_score"], "s--", color="#e31a1c", linewidth=2, label="Silhouette Score")
    ax2.set_ylabel("Silhouette Score", color="#e31a1c")
    ax2.tick_params(axis="y", labelcolor="#e31a1c")

    plt.title("K-Means Clustering Elbow & Silhouette Analysis (Core Papers y >= 4)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    elbow_fig_path = fig_dir / "kmeans_elbow_silhouette.png"
    plt.savefig(elbow_fig_path, dpi=200)
    plt.close(fig)

    # 5. Export Top Co-authorship Itemsets & Association Rules
    co_miner = CoauthorshipMiner(config)
    co_miner.fit(train_proc, y_train)
    rules_df = co_miner.get_top_association_rules(top_n=25)
    rules_table_path = tbl_dir / "top_coauthorship_rules.csv"
    rules_df.to_csv(rules_table_path, index=False)

    logger.info(f"EDA artifacts exported to {fig_dir} and {tbl_dir}")
    return {
        "missing_table": missing_table_path,
        "venue_table": venue_table_path,
        "elbow_table": elbow_table_path,
        "rules_table": rules_table_path,
        "label_figure": label_fig_path,
        "elbow_figure": elbow_fig_path,
    }


if __name__ == "__main__":
    run_eda()
