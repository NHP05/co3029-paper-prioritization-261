# Paper Ranking Pipeline (Data Mining)

Classical ML, transductive text mining, association rules, DOI forensics, co-authorship graph signals, and constrained n=298 ranking optimization.

## Quickstart

```powershell
uv sync --inexact
uv run pytest
uv run python main.py
```

## Runtime Hardware Profile

<!-- AUTO:HARDWARE:START -->
| Property | Value |
|---|---|
| Profile | `workstation_cpu` |
| OS | `Windows 11` |
| CPU Cores (phys / log) | `20` / `20` |
| RAM (avail / total) | `17.86` / `31.72` GB |
| GPU | `NVIDIA GeForce RTX 5070 Ti (15.89 GB)` |
| Device / `n_jobs` | `cpu` / `16` |
| CatBoost / XGBoost | `CPU` / `cpu` |
| Memory Budget | `12.50 GB` (`float32`) |
| Embedding Runtime | `batch=16`, `dtype=float32`, `offline_cache_first=True` |
<!-- AUTO:HARDWARE:END -->

## Latest Pipeline Summary

<!-- AUTO:RESULTS:START -->
### Dataset & Forensic Summary

| Metric | Value |
|---|---|
| Train Rows (`id >= 713` / `id < 713`) | `2,494` (`1,781` / `713`) |
| Test Rows (`Test.csv` RTF-decoded) | `596` |
| Dense Feature Matrix (`X_*_dense.parquet`) | `268` float32 cols |
| Text Sparse Matrix (`X_*_sparse.npz`) | `29,801` cols |
| Combined Sparse+Dense (`X_*_combined_sparse.npz`) | `30,069` cols |

### Oracle Ceiling (`id >= 713`, 298-Split Simulation)

| Benchmark | Mean 298 | Std 298 | Mean Q | Mean R | Mean Kept % |
|---|---|---|---|---|---|
| Oracle Keep-All | `0.5804` | `0.0172` | `0.4090` | `1.0000` | `100.00%` |
| Oracle Cut (`y > 1`) | `0.7550` | `0.0133` | `0.6066` | `1.0000` | `59.42%` |

### Layer 1 & Layer 2 Best Baseline CV (`SparseOrdinalLinearBaseline`)

| Evaluation Layer / Stage | Features | Mean 298 | Std 298 | P10 298 | Binary AUC | Spearman Rho | Cal LogLoss |
|---|---|---|---|---|---|---|---|
| Layer 1 Best (`06_cum_all_pillars_dense`) | `268` | `0.6139` | `0.0195` | `0.5883` | `0.8098` | `0.6155` | `1.2319` |
| Layer 1 All Dense (`06_cum_all_pillars_dense`) | `268` | `0.6139` | `0.0195` | `0.5883` | `0.8098` | `0.6155` | `1.2319` |
| Layer 1 Dense+Sparse (`10_all_pillars_dense_plus_sparse`) | `30069` | `0.5999` | `0.0198` | `0.5749` | `0.7770` | `0.5849` | `1.2797` |
| Layer 2 (`layer2_all_pillars_dense`) | `268` | `0.5952` | `0.0200` | `0.5698` | `0.7931` | `0.5872` | `1.3071` |
| Layer 2 (`layer2_all_pillars_dense_plus_sparse`) | `30069` | `0.5913` | `0.0200` | `0.5658` | `0.7605` | `0.5573` | `1.3055` |

### Cumulative & Standalone Pillar Ablation (Layer 1, `5x5` Repeated StratifiedGroupKFold)

| Stage | Cols | Mean 298 | Std 298 | Mean Q | Mean R | Kept % | AUC | Spearman | Cal LogLoss |
|---|---|---|---|---|---|---|---|---|---|
| `01_pillar3_doi_forensics` | `20` | `0.5220` | `0.0220` | `0.3542` | `0.9948` | `95.74%` | `0.6453` | `0.3091` | `1.3857` |
| `02_cum_plus_text_dense` | `136` | `0.6030` | `0.0197` | `0.4647` | `0.8597` | `71.28%` | `0.7908` | `0.5915` | `1.2647` |
| `03_cum_plus_oof_text_meta` | `164` | `0.6126` | `0.0196` | `0.4800` | `0.8476` | `68.11%` | `0.8008` | `0.6132` | `1.2329` |
| `04_cum_plus_itemset_cars` | `171` | `0.6135` | `0.0196` | `0.4803` | `0.8503` | `68.16%` | `0.8006` | `0.6133` | `1.2334` |
| `05_cum_plus_coauthor_graph` | `241` | `0.6108` | `0.0196` | `0.4762` | `0.8530` | `68.74%` | `0.8041` | `0.6096` | `1.2389` |
| `06_cum_all_pillars_dense` | `268` | `0.6139` | `0.0195` | `0.4795` | `0.8543` | `68.45%` | `0.8098` | `0.6155` | `1.2319` |
| `07_standalone_text_sparse` | `29801` | `0.5979` | `0.0201` | `0.4615` | `0.8506` | `71.31%` | `0.7728` | `0.5810` | `1.2919` |
| `08_standalone_coauthor_graph` | `70` | `0.5263` | `0.0217` | `0.3632` | `0.9579` | `92.32%` | `0.6282` | `0.2797` | `1.4180` |
| `09_standalone_temporal_block` | `27` | `0.5741` | `0.0224` | `0.4452` | `0.8100` | `68.83%` | `0.7301` | `0.4808` | `1.3049` |
| `10_all_pillars_dense_plus_sparse` | `30069` | `0.5999` | `0.0198` | `0.4680` | `0.8366` | `69.31%` | `0.7770` | `0.5849` | `1.2797` |

### Session 2 Multi-Family Leaderboard (7 Classical ML Families + Simplex Ensemble)

| Model / Ensemble | Family | L1 Mean 298 | Std | P10 | Mean Q | Mean R | AUC | Spearman | L2 Mean 298 |
|---|---|---|---|---|---|---|---|---|---|
| `ensemble_final_primary` | `ensemble` | `0.6202` | `0.0192` | `0.5951` | `0.5053` | `0.8041` | `0.8115` | `0.6182` | `0.6078` |
| `ensemble_final_nested_cv` | `ensemble` | `0.6201` | `0.0191` | `0.5950` | `0.5051` | `0.8042` | `0.8108` | `0.6181` | `0.6078` |
| `lgbm_ordinal` | `lgbm` | `0.6176` | `0.0196` | `0.5926` | `0.5093` | `0.7858` | `0.8103` | `0.6208` | `0.6040` |
| `ensemble_final_nested_hedge` | `ensemble` | `0.6164` | `0.0196` | `0.5910` | `0.5188` | `0.7604` | `0.8108` | `0.6202` | `0.0000` |
| `ensemble_final_hedge` | `ensemble` | `0.6163` | `0.0197` | `0.5905` | `0.5190` | `0.7599` | `0.8112` | `0.6206` | `0.0000` |
| `lgbm_hurdle` | `lgbm` | `0.6161` | `0.0195` | `0.5907` | `0.5028` | `0.7968` | `0.8104` | `0.6194` | `0.6055` |
| `xgb_ordinal` | `xgb` | `0.6158` | `0.0195` | `0.5908` | `0.5077` | `0.7837` | `0.8090` | `0.6196` | `0.6020` |
| `catboost_ordinal` | `catboost` | `0.6146` | `0.0199` | `0.5891` | `0.5071` | `0.7813` | `0.8067` | `0.6154` | `0.6018` |
| `xgb_multiclass` | `xgb` | `0.6140` | `0.0195` | `0.5889` | `0.5084` | `0.7761` | `0.8091` | `0.6162` | `0.6057` |
| `catboost_multiclass` | `catboost` | `0.6131` | `0.0197` | `0.5874` | `0.5155` | `0.7576` | `0.8062` | `0.6111` | `0.5999` |
| `coral_mlp` | `neural_kernel` | `0.6116` | `0.0201` | `0.5850` | `0.5228` | `0.7380` | `0.8015` | `0.6077` | `0.5940` |
| `rf_multiclass` | `bagging` | `0.6092` | `0.0198` | `0.5834` | `0.5110` | `0.7553` | `0.7954` | `0.5957` | `0.6023` |
| `extratrees_ordinal` | `bagging` | `0.6086` | `0.0198` | `0.5830` | `0.5072` | `0.7622` | `0.7929` | `0.5924` | `0.6011` |
| `rbf_svm_ordinal` | `neural_kernel` | `0.6007` | `0.0200` | `0.5752` | `0.4581` | `0.8738` | `0.7933` | `0.6002` | `0.5770` |
| `sparse_ordinal_logreg` | `sparse_linear` | `0.5928` | `0.0204` | `0.5670` | `0.4605` | `0.8333` | `0.7618` | `0.5586` | `0.5887` |
| `sparse_ridge_nbsvm` | `sparse_linear` | `0.5918` | `0.0202` | `0.5660` | `0.4480` | `0.8732` | `0.7683` | `0.5697` | `0.5897` |
| `sparse_calibrated_svc` | `sparse_linear` | `0.5875` | `0.0201` | `0.5614` | `0.4382` | `0.8926` | `0.7571` | `0.5667` | `0.5851` |
| `multirel_graph_lp` | `graph_lp` | `0.5640` | `0.0204` | `0.5383` | `0.4059` | `0.9257` | `0.7013` | `0.4746` | `0.5568` |

### Autonomous Optimization Loop Log (Rounds A–D)

| Round | Description | Baseline 298 | Candidate 298 | L2 Mean 298 | Decision |
|---|---|---|---|---|---|
| `A` | `w_lt713_and_dup_weight` | `0.6192` | `0.6201` | `0.6078` | `ACCEPTED` |
| `B` | `feature_pruning_gain` | `0.6201` | `0.6201` | `0.6077` | `REJECTED` |
| `C` | `multiseed_bagging_hyperreg` | `0.6201` | `0.6195` | `0.6096` | `REJECTED` |
| `D` | `transductive_soft_pseudo_labeling` | `0.6201` | `0.5857` | `0.0000` | `REJECTED` |

### Session 2 Deliverables & Reproducibility Commands

| Deliverable | Path | Status |
|---|---|---|
| Primary Submission (`decoupled=True`) | `submissions/submission.csv` | `ready` |
| Hedge Submission (`decoupled=False`) | `submissions/submission_hedge.csv` | `ready` |
| Session 2 Audit Workbook (5 Tabs) | `reports/tables/session2_experiments_ablation_error_analysis.xlsx` | `ready` |
| Academic Report (Markdown + PDF) | `reports/REPORT.md`, `reports/REPORT.pdf` | `ready` |

```powershell
# PC / GPU auto-profile (full pipeline, deterministic seed=42)
uv run python main.py --mode full --profile auto --seed 42

# Laptop CPU-only profile (bounded threads, float32 disk cache)
uv run python main.py --mode full --profile laptop --seed 42

# Fast deterministic re-evaluation from saved ModelResult artifacts
uv run python main.py --mode evaluate --profile auto --seed 42

# Regenerate figures, Excel workbook, PDF report, and docs
uv run python main.py --mode report
```

### Session 3 Scholarly Enrichment, Scientific Encoders & 9-Pillar Gate 3 Audit

#### Symmetric API Enrichment Parity (`scholarly_enrichment.parquet`, 3,090 Rows)

| Split | Rows | Has Abstract | Has TL;DR | Has Abs/TLDR | Has Refs | Real Abs/TLDR | Recovered Authors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Overall (`train+test`) | `3,090` | `80.19%` | `73.75%` | `93.43%` | `88.90%` | `95.30%` | `97.77%` |
| Train (`id >= 713`) | `1,781` | `82.37%` | `72.26%` | `93.43%` | `92.98%` | `95.37%` | `97.70%` |
| Test (`596`) | `596` | `82.21%` | `74.83%` | `95.30%` | `94.30%` | `96.55%` | `98.83%` |

- **Parity Gate**: `PASSED` (`|Train_ge713 - Test| Abs/TLDR = 1.87% <= 3.0%`, `|Train_ge713 - Test| Refs = 1.32%`).

#### Non-LLM Scientific Encoders (Local GPU Cache -> CPU Offline Reuse)

| Encoder | Model ID | Pooling | Dim | Train/Test | Peak VRAM | Wall |
|---|---|---|---:|---|---:|---:|
| `specter2` | `allenai/specter2_base` | `cls` | `768` | `2,494/596` | `819.2 MB` | `53.74s` |
| `bge_large` | `BAAI/bge-large-en-v1.5` | `cls` | `1024` | `2,494/596` | `1434.0 MB` | `123.87s` |
| `scibert` | `allenai/scibert_scivocab_uncased` | `mean` | `768` | `2,494/596` | `819.3 MB` | `47.94s` |

#### 9-Pillar Stepwise Ablation Highlights (`682` Nested OOF Cols, `w_lt713=0.75, dup_weight=0.5`)

| Stage | Model | Cols | L1 Mean 298 | L1 AUC | L1 Spearman | L1 Cal LogLoss | L2 Mean 298 |
|---|---|---:|---:|---:|---:|---:|---:|
| `01_s2_meta_graph` | `ordinal_logreg` | `265` | `0.6126` | `0.8011` | `0.6072` | `1.2108` | `0.6066` |
| `01_s2_meta_graph` | `lgbm_ordinal` | `265` | `0.6147` | `0.8078` | `0.6178` | `1.2029` | `0.6046` |
| `02_plus_abstract_text` | `ordinal_logreg` | `391` | `0.6151` | `0.8047` | `0.6208` | `1.2210` | `0.6089` |
| `02_plus_abstract_text` | `lgbm_ordinal` | `391` | `0.6179` | `0.8102` | `0.6270` | `1.1920` | `0.6123` |
| `03_plus_citations` | `ordinal_logreg` | `469` | `0.6103` | `0.7974` | `0.6067` | `1.2101` | `0.6098` |
| `03_plus_citations` | `lgbm_ordinal` | `469` | `0.6151` | `0.8089` | `0.6242` | `1.1957` | `0.6108` |
| `04_plus_specter2` | `ordinal_logreg` | `536` | `0.6153` | `0.8022` | `0.6175` | `1.2100` | `0.6115` |
| `04_plus_specter2` | `lgbm_ordinal` | `536` | `0.6183` | `0.8127` | `0.6283` | `1.1947` | `0.6122` |
| `05_plus_bge_large` | `ordinal_logreg` | `603` | `0.6133` | `0.7995` | `0.6114` | `1.2042` | `0.6110` |
| `05_plus_bge_large` | `lgbm_ordinal` | `603` | `0.6187` | `0.8125` | `0.6270` | `1.1917` | `0.6098` |
| `06_plus_scibert_all_9pillars` | `ordinal_logreg` | `682` | `0.6134` | `0.7974` | `0.6093` | `1.2050` | `0.6102` |
| `06_plus_scibert_all_9pillars` | `lgbm_ordinal` | `682` | `0.6187` | `0.8109` | `0.6256` | `1.1934` | `0.6098` |
| `07_compact_all_9pillars` | `ordinal_logreg` | `355` | `0.6172` | `0.8127` | `0.6223` | `1.1966` | `0.6073` |
| `07_compact_all_9pillars` | `lgbm_ordinal` | `355` | `0.6177` | `0.8153` | `0.6271` | `1.1957` | `0.6127` |
| `standalone_abstract_text` | `ordinal_logreg` | `126` | `0.5892` | `0.7521` | `0.5387` | `1.2706` | `0.5895` |
| `standalone_abstract_text` | `lgbm_ordinal` | `126` | `0.5915` | `0.7591` | `0.5468` | `1.2660` | `0.5887` |
| `standalone_citations` | `ordinal_logreg` | `78` | `0.5720` | `0.7025` | `0.4381` | `1.3351` | `0.5683` |
| `standalone_citations` | `lgbm_ordinal` | `78` | `0.5685` | `0.7081` | `0.4385` | `1.3328` | `0.5678` |
| `standalone_embeddings_oof` | `ordinal_logreg` | `213` | `0.5912` | `0.7558` | `0.5386` | `1.2627` | `0.5891` |
| `standalone_embeddings_oof` | `lgbm_ordinal` | `213` | `0.5901` | `0.7627` | `0.5474` | `1.2647` | `0.5918` |
| `standalone_raw_all3_embeddings` | `raw_emb_ord_logreg` | `2560` | `0.5941` | `0.7576` | `0.5381` | `1.3002` | `0.5878` |

#### Multi-Field Sparse Linear Remediation (`sparse_linear.py`)

| Variant | Sparse Cols | L1 Mean 298 | L1 AUC | L1 Spearman | L1 Cal LogLoss | L2 Mean 298 |
|---|---:|---:|---:|---:|---:|---:|
| `s2_title_only_ord_logreg` | `39,997` | `0.5928` | `0.7618` | `0.5586` | `1.2892` | `0.5887` |
| `s3_unif_sparse_ordinal_logreg` | `119,083` | `0.5986` | `0.7709` | `0.5729` | `1.2818` | `0.5943` |
| `s3_unif_sparse_calibrated_svc` | `119,083` | `0.5937` | `0.7661` | `0.5734` | `1.3132` | `0.5869` |
| `s3_unif_sparse_ridge_nbsvm` | `119,083` | `0.5972` | `0.7785` | `0.5733` | `1.2971` | `0.5947` |
| `s3_tuned_sparse_ordinal_logreg` | `119,083` | `0.6000` | `0.7707` | `0.5684` | `1.2820` | `0.5920` |
| `s3_tuned_sparse_calibrated_svc` | `119,083` | `0.5962` | `0.7682` | `0.5770` | `1.3017` | `0.5897` |
| `s3_tuned_sparse_ridge_nbsvm` | `119,083` | `0.5937` | `0.7766` | `0.5759` | `1.3064` | `0.5878` |

#### Gate 3 Reference Blend & Calibrated Post-Processing

| View | Mean 298 | P10 298 | Mean Q | Mean R | Kept % | Binary AUC | Binary LL | Cal LogLoss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gate 3 Nested Primary (`override_decoupled`) | `0.6196` | `0.5943` | `0.5151` | `0.7784` | `59.09%` | `0.8161` | `0.5073` | `1.1803` |
| Gate 3 Nested Hedge (Pure `mu`-prefix) | `0.6192` | `0.5934` | `0.5187` | `0.7694` | `58.41%` | `0.8163` | `0.5100` | `1.1803` |
| Gate 3 Layer 2 Author-GroupKFold | `0.6154` | `0.5901` | `0.5120` | `0.7725` | `59.17%` | `0.8083` | `0.5144` | `1.1988` |

- **Calibration Params**: `T=0.9183`, `platt_p=(a=1.2424, b=-0.0022)`, `affine_mu=(a=1.2102, b=-0.0582)`.

#### Train (`id >= 713`) vs Test (`596`) Prior-Shift Audit

| Venue | N OOF | OOF True Worth % | OOF Pred Worth % | OOF Kept % | N Test | Test Pred Worth % | Test Kept % | Worth Shift (pp) | Kept Shift (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cav` | `657` | `54.34%` | `53.89%` | `50.99%` | `221` | `56.74%` | `55.20%` | `+2.86` | `+4.21` |
| `kr` | `404` | `71.78%` | `72.73%` | `83.42%` | `151` | `73.82%` | `85.43%` | `+1.09` | `+2.01` |
| `lics` | `604` | `52.32%` | `51.77%` | `45.03%` | `187` | `51.75%` | `47.06%` | `-0.02` | `+2.03` |
| `lpnmr` | `116` | `81.90%` | `83.80%` | `91.38%` | `37` | `87.66%` | `97.30%` | `+3.86` | `+5.92` |
| `ALL` | `1781` | `59.40%` | `59.39%` | `58.96%` | `596` | `61.42%` | `62.92%` | `+2.03` | `+3.96` |

#### Session 3 Artifacts

| Artifact | Relative Location | Status |
|---|---|---|
| Symmetric Enrichment Parquet | `data/external/scholarly_enrichment.parquet` | `ready` |
| 9-Pillar Nested OOF Caches | `artifacts/session3/nested_oof_s3_layer{1,2}_w0.75_d0.5.npz` | `ready` |
| Session 3 Gate 3 Summary | `artifacts/session3/session3_gate3_summary.json` | `ready` |
| Session 3 Audit Workbook (3 Tabs) | `reports/tables/session3_enrichment_and_new_pillars_audit.xlsx` | `ready` |

### Session 4 Multi-View 8-Family Modeling, Ensembling & 5-Round Optimization

#### 8-Family Model Leaderboard

| Model | Family | L1 Mean 298 | Std | P10 | AUC | Spearman | Cal LogLoss | L2 Mean 298 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `lgbm_v2_ordinal` | `lgbm_v2` | `0.6223` | `0.0198` | `0.5956` | `0.8111` | `0.6289` | `1.1939` | `0.6121` |
| `xgb_v2_multiclass` | `xgb_v2` | `0.6205` | `0.0198` | `0.5940` | `0.8106` | `0.6258` | `1.1981` | `0.6099` |
| `lgbm_v2_hurdle` | `lgbm_v2` | `0.6199` | `0.0195` | `0.5948` | `0.8140` | `0.6252` | `1.1983` | `0.6095` |
| `dense_v2_ord_compact` | `sparse_linear_v2` | `0.6191` | `0.0193` | `0.5944` | `0.8139` | `0.6236` | `1.2120` | `0.6073` |
| `xgb_v2_ordinal` | `xgb_v2` | `0.6180` | `0.0194` | `0.5928` | `0.8132` | `0.6233` | `1.2051` | `0.6148` |
| `catboost_v2_ordinal` | `catboost_v2` | `0.6180` | `0.0194` | `0.5928` | `0.8136` | `0.6252` | `1.1922` | `0.6097` |
| `dense_v2_ord_compact_strongL2` | `sparse_linear_v2` | `0.6172` | `0.0195` | `0.5923` | `0.8127` | `0.6223` | `1.1966` | `0.6073` |
| `dense_v2_ord_meta_abs` | `sparse_linear_v2` | `0.6167` | `0.0193` | `0.5920` | `0.8034` | `0.6203` | `1.2478` | `0.5901` |
| `catboost_v2_multiclass` | `catboost_v2` | `0.6160` | `0.0197` | `0.5907` | `0.8109` | `0.6210` | `1.1960` | `0.6105` |
| `rf_v2_multiclass` | `bagging_v2` | `0.6117` | `0.0200` | `0.5856` | `0.8008` | `0.6076` | `1.2024` | `0.6041` |
| `extratrees_v2_ordinal` | `bagging_v2` | `0.6088` | `0.0202` | `0.5823` | `0.7976` | `0.6014` | `1.2066` | `0.6035` |
| `sparse_v2_ordinal_logreg` | `sparse_linear_v2` | `0.6003` | `0.0200` | `0.5750` | `0.7709` | `0.5693` | `1.2811` | `0.5921` |
| `emb_ordinal_logreg_ridge` | `embedding_learners` | `0.5973` | `0.0204` | `0.5706` | `0.7560` | `0.5386` | `1.3228` | `0.5912` |
| `sparse_v2_calibrated_svc` | `sparse_linear_v2` | `0.5966` | `0.0200` | `0.5712` | `0.7685` | `0.5778` | `1.2992` | `0.5892` |
| `xgb_v2_rank_ndcg` | `xgb_v2` | `0.5939` | `0.0196` | `0.5685` | `0.7533` | `0.5451` | `1.3077` | `0.5892` |
| `sparse_v2_ridge_nbsvm` | `sparse_linear_v2` | `0.5938` | `0.0202` | `0.5680` | `0.7762` | `0.5769` | `1.3066` | `0.5877` |
| `emb_rbf_svm_ordinal` | `embedding_learners` | `0.5895` | `0.0200` | `0.5637` | `0.7572` | `0.5438` | `1.3220` | `0.5626` |
| `ft_scibert_coral` | `finetuned_encoder` | `0.5887` | `0.0205` | `0.5621` | `0.7539` | `0.5320` | `1.3004` | `0.5916` |
| `emb_coral_mlp` | `embedding_learners` | `0.5863` | `0.0210` | `0.5594` | `0.7607` | `0.5423` | `1.2940` | `0.5819` |
| `graph_lp_v2_4layer` | `graph_lp_v2` | `0.5733` | `0.0207` | `0.5464` | `0.7122` | `0.4759` | `1.3447` | `0.5747` |

#### Session 4 Final Ensemble Summary

| Variant | Mean 298 | Std 298 | P10 298 | Mean Q | Mean R | Kept % | Binary AUC | Spearman | Cal LogLoss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Final Nested Primary (`override_decoupled`) | `0.6230` | `0.0195` | `0.5974` | `0.5178` | `0.7832` | `59.05%` | `0.8170` | `0.6319` | `1.1712` |
| Final Nested Hedge (`prob_derived`) | `0.6218` | `0.0196` | `0.5960` | `0.5243` | `0.7652` | `57.32%` | `0.8165` | `0.6336` | `1.1712` |
| Final Full-Fit Primary | `0.6242` | `0.0195` | `0.5987` | `0.5200` | `0.7821` | `58.88%` | `0.8206` | `0.6368` | `1.1575` |
| Final Full-Fit Hedge | `0.6247` | `0.0194` | `0.5992` | `0.5268` | `0.7686` | `57.24%` | `0.8202` | `0.6385` | `1.1575` |
| Final Layer 2 Primary (Author-GroupKFold) | `0.6178` | `0.0198` | `0.5918` | `0.5150` | `0.7730` | `58.79%` | `0.8090` | `0.6198` | `1.1815` |
| Final Layer 2 Hedge (Author-GroupKFold) | `0.6155` | `0.0200` | `0.5897` | `0.5211` | `0.7529` | `57.00%` | `0.8091` | `0.6217` | `1.1815` |
| Meta Strategy: `l1_simplex` | `0.6218` | `0.0194` | `0.5966` | `0.5164` | `0.7824` | `59.16%` | `0.8185` | `0.6325` | `1.1784` |
| Meta Strategy: `l2_logit_stacker` | `0.6214` | `0.0194` | `0.5961` | `0.5225` | `0.7676` | `57.60%` | `0.8145` | `0.6310` | `1.1740` |
| Meta Strategy: `meta_hybrid_50_50` | `0.6230` | `0.0195` | `0.5974` | `0.5178` | `0.7832` | `59.05%` | `0.8170` | `0.6319` | `1.1712` |

- **Cross-Family Diversity**: Overall off-diagonal `r = 0.9026`, Inter-family off-diagonal `r = 0.8969`, Tree-vs-NonTree `r = 0.9008`.

#### Session 4 Autonomous Optimization Log (Rounds 0–5)

| Round | Description | Baseline 298 | Candidate 298 | L2 Mean 298 | Decision |
|---|---|---:|---:|---:|---|
| `0` | `base_8family_meta_selection` | `0.6223` | `0.6223` | `0.6174` | `ACCEPTED` |
| `1` | `w_lt713_and_dup_weight_sweep` | `0.6223` | `0.6220` | `0.6151` | `REJECTED` |
| `2` | `fold_local_gbdt_feature_selection` | `0.6223` | `0.0000` | `0.0000` | `ACCEPTED` |
| `3` | `multiseed_bagging_top4_families` | `0.6223` | `0.6223` | `0.6168` | `REJECTED` |
| `4` | `venue_calibrated_prior_alignment` | `0.6223` | `0.0000` | `0.0000` | `REJECTED` |
| `5` | `conservative_transductive_pseudo_labeling` | `0.6223` | `0.0000` | `0.0000` | `REJECTED` |

#### Session 4 Train (`id >= 713`) vs Test (`596`) Prior-Shift Audit

| Venue | N OOF | OOF True Worth % | OOF Pred Worth % | OOF Kept % | N Test | Test Pred Worth % | Test Kept % | Worth Shift (pp) | Kept Shift (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cav` | `657` | `54.34%` | `53.84%` | `50.53%` | `221` | `56.71%` | `54.30%` | `+2.88` | `+3.77` |
| `kr` | `404` | `71.78%` | `72.51%` | `83.17%` | `151` | `73.51%` | `84.77%` | `+1.00` | `+1.60` |
| `lics` | `604` | `52.32%` | `51.95%` | `45.36%` | `187` | `52.04%` | `48.66%` | `+0.10` | `+3.30` |
| `lpnmr` | `116` | `81.90%` | `83.71%` | `91.38%` | `37` | `87.81%` | `97.30%` | `+4.11` | `+5.92` |
| `ALL` | `1781` | `59.40%` | `59.38%` | `58.84%` | `596` | `61.43%` | `62.92%` | `+2.06` | `+4.08` |

#### Session 4 Deliverables

| Artifact | Relative Location | Status |
|---|---|---|
| Primary Submission | `submissions/submission.csv` | `ready` |
| Hedge Submission | `submissions/submission_hedge.csv` | `ready` |
| Session 2 Archived Primary/Hedge | `submissions/archive/session2_{primary_063234,hedge_063457}.csv` | `ready` |
| Session 4 Audit Workbook (5 Tabs) | `reports/tables/session4_final_experiments_and_error_analysis.xlsx` | `ready` |

### Session 5 Gate 5: Full-LLRD Encoders, Dual-View Embeddings, Citations & Nested Calibration

#### Enrichment v2 Parity Gate

| Metric | Train (`id >= 713`) | Test (`596`) | Abs Diff | Gate (`<= 3.0%`) |
|---|---:|---:|---:|---|
| Abstract / TLDR Coverage | `93.43%` | `95.30%` | `1.87%` | `PASS` |
| Canonical References Coverage | `92.98%` | `94.30%` | `1.32%` | `PASS` |

#### Session 5 Full-LLRD Encoder Gate 5 Leaderboard (vs SciBERT Baseline)

| Model | Role | L1 AUC | L1 Rho | L1 Cal LL | L1 Mean 298 | L1 P10 298 | L2 AUC | L2 Mean 298 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ft_scibert_coral` | `s4_baseline` | `0.7539` | `0.5320` | `1.3004` | `0.5887` | `0.5621` | `0.7560` | `0.5916` |
| `ft_specter2_full` | `s5_candidate` | `0.7650` | `0.5619` | `1.2423` | `0.5979` | `0.5712` | `0.7658` | `0.5930` |
| `ft_deberta_v3_base_title_meta` | `s5_candidate` | `0.7747` | `0.5585` | `1.2570` | `0.5922` | `0.5650` | `0.7735` | `0.5909` |
| `ft_bge_large_full` | `s5_candidate` | `0.7905` | `0.6125` | `1.1986` | `0.6123` | `0.5870` | `0.7938` | `0.6118` |
| `ft_deberta_v3_large_full` | `s5_candidate` | `0.7419` | `0.5001` | `1.3007` | `0.5774` | `0.5495` | `0.7357` | `0.5744` |

#### Stage-1 Cross-Family Blend & Risk-Averse Calibration Audit

| Variant | Cal Source | Kappa | Gamma Scale | L1 Mean 298 | L1 P10 298 | L1 Cal LL | L2 Mean 298 | OOF Kept % | Test Kept % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S4 Diverse Panel Only | `nested_oof_raw` | `1.00` | `1.00` | `0.62240` | `0.59691` | `1.17554` | `0.61347` | `59.18%` | `63.26%` |
| Stage-1 S5+S4 Plug-in | `nested_oof_raw` | `1.00` | `1.00` | `0.62333` | `0.59804` | `1.15589` | `0.62150` | `58.20%` | `61.91%` |
| Stage-1 S5+S4 Risk-Averse | `nested_oof_raw` | `0.85` | `1.10` | `0.62463` | `0.59961` | `1.15589` | `0.61855` | `62.16%` | `65.94%` |

- **Mean S5 vs S4 GBDT Spearman Correlation (`mu_gain`)**: `0.8132`

#### Session 5 Artifacts

| Artifact | Relative Location | Status |
|---|---|---|
| Gate 5 Summary JSON | `artifacts/session5/gate5_summary.json` | `ready` |
| Citation Ablation JSON | `artifacts/session5/citation_ablation.json` | `ready` |
| Dual-View Embedding Ablation JSON | `artifacts/session5/dual_view_ablation.json` | `ready` |
| Stage-1 Correlation Matrix | `artifacts/session5/stage1_correlation_matrix.csv` | `ready` |
| Session 5 Audit Workbook (4 Tabs) | `reports/tables/session5_encoder_and_signal_audit.xlsx` | `ready` |

### Session 6 Stage-2 Neural-to-GBDT Stacking, Strictly Nested Calibration & Anti-Drift Optimization

#### Session 6 Multi-Family Leaderboard (`22` Models across Stage-1/Stage-2/Anchors)

| Model | Family | Pool | Eff Weight | L1 Mean 298 | P10 298 | AUC | Spearman | Cal LL | L2 Mean 298 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `lgbm_v2_ordinal` | `lgbm_v2` | `Y` | `0.0756` | `0.62235` | `0.59564` | `0.8111` | `0.6289` | `1.1939` | `0.61207` |
| `lgbm_v3_residual_boost` | `lgbm_v3` | `Y` | `0.0659` | `0.62062` | `0.59467` | `0.8001` | `0.6256` | `1.2120` | `0.61202` |
| `lgbm_v2_hurdle` | `lgbm_v2` | `Y` | `0.0631` | `0.61986` | `0.59483` | `0.8140` | `0.6252` | `1.1983` | `0.60948` |
| `dense_v2_ord_compact` | `sparse_linear_v2` | `Y` | `0.1269` | `0.61914` | `0.59442` | `0.8139` | `0.6236` | `1.2120` | `0.60733` |
| `xgb_v2_ordinal` | `xgb_v2` | `Y` | `0.0527` | `0.61797` | `0.59284` | `0.8132` | `0.6233` | `1.2051` | `0.61481` |
| `catboost_v2_ordinal` | `catboost_v2` | `Y` | `0.0671` | `0.61796` | `0.59276` | `0.8136` | `0.6252` | `1.1922` | `0.60973` |
| `lgbm_v3_hurdle_298rank` | `lgbm_v3` | `N` | `0.0000` | `0.61508` | `0.58936` | `0.8011` | `0.6233` | `1.2281` | `0.61413` |
| `lgbm_v3_ordinal_stack` | `lgbm_v3` | `N` | `0.0000` | `0.61476` | `0.58909` | `0.8017` | `0.6272` | `1.2054` | `0.61353` |
| `xgb_v3_ordinal_stack` | `xgb_v3` | `N` | `0.0000` | `0.61248` | `0.58665` | `0.7966` | `0.6214` | `1.2333` | `0.61003` |
| `xgb_v3_multiclass_stack` | `xgb_v3` | `N` | `0.0000` | `0.61240` | `0.58631` | `0.7936` | `0.6154` | `1.2087` | `0.61143` |
| `ft_bge_large_full` | `finetuned_encoder_s5` | `Y` | `0.1209` | `0.61226` | `0.58703` | `0.7905` | `0.6125` | `1.1986` | `0.61176` |
| `catboost_v3_multiclass_stack` | `catboost_v3` | `N` | `0.0000` | `0.61147` | `0.58509` | `0.7968` | `0.6187` | `1.1993` | `0.61605` |
| `catboost_v3_ordinal_stack` | `catboost_v3` | `N` | `0.0000` | `0.60958` | `0.58376` | `0.7962` | `0.6243` | `1.2605` | `0.61217` |
| `harmonic_dcg_net_v3` | `neural_stage2_v3` | `N` | `0.0000` | `0.60792` | `0.58114` | `0.7939` | `0.5929` | `1.2109` | `0.60394` |
| `sparse_v3_ordinal_logreg` | `sparse_linear_v3` | `Y` | `0.0429` | `0.60049` | `0.57477` | `0.7725` | `0.5754` | `1.2832` | `0.59207` |
| `sparse_v3_ridge_nbsvm` | `sparse_linear_v3` | `Y` | `0.0540` | `0.60030` | `0.57427` | `0.7789` | `0.5749` | `1.2947` | `0.59319` |
| `ft_specter2_full` | `finetuned_encoder_s5` | `Y` | `0.0480` | `0.59786` | `0.57122` | `0.7650` | `0.5619` | `1.2423` | `0.59296` |
| `emb_v3_dual_view_logreg_ridge` | `embedding_learners_v3` | `Y` | `0.0921` | `0.59376` | `0.56631` | `0.7550` | `0.5465` | `1.2813` | `0.58818` |
| `ft_deberta_v3_base_title_meta` | `finetuned_encoder_s5` | `Y` | `0.0972` | `0.59221` | `0.56504` | `0.7747` | `0.5585` | `1.2570` | `0.59091` |
| `ft_deberta_v3_large_full` | `finetuned_encoder_s5` | `Y` | `0.0517` | `0.57739` | `0.54948` | `0.7419` | `0.5001` | `1.3007` | `0.57435` |
| `graph_lp_v3_5layer` | `graph_lp_v3` | `Y` | `0.0419` | `0.57586` | `0.54951` | `0.7188` | `0.4776` | `1.3413` | `0.57995` |
| `xgb_v3_298rank_ndcg` | `xgb_v3` | `N` | `0.0000` | `0.57039` | `0.54412` | `0.7187` | `0.4989` | `1.3267` | `0.57817` |

#### Session 6 Final Ensemble & Strictly Nested Calibration (`calibration_source=nested_oof_raw`)

| Variant | Strategy / Mode | Mean 298 | Std 298 | P10 298 | Mean Q | Mean R | OOF Kept % | Binary AUC | Cal LL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Nested Primary (Selected) | `l2_logit_stacker/override_decoupled` | `0.62425` | `0.0195` | `0.59921` | `0.5263` | `0.7683` | `57.78%` | `0.8238` | `1.1551` |
| Nested Hedge (`kappa=1.08`) | `l2_logit_stacker/prob_derived` | `0.62252` | `0.0199` | `0.59698` | `0.5432` | `0.7303` | `53.71%` | `0.8238` | `0.0000` |
| Layer 2 Author-GroupKFold Primary | `0% author overlap` | `0.62082` | `0.0197` | `0.59505` | `0.5218` | `0.7675` | `58.04%` | `0.8209` | `1.1438` |
| Layer 2 Author-GroupKFold Hedge | `0% author overlap` | `0.62197` | `0.0199` | `0.59524` | `0.5351` | `0.7438` | `55.36%` | `0.8207` | `1.1438` |

- **Anti-Drift Gate**: Primary `PASS` (Test kept=`61.58%` [`367/596`], `lpnmr=97.30%`, `lics=45.99%`, `auth_missing=1` kept=`53.66%` < `auth_missing=0` kept=`62.16%`, mean_prio=`2.4290` < `2.80`) | Hedge `PASS` (Test kept=`59.56%` [`355/596`], `lpnmr=94.59%`).
- **Calibration & Diversity**: `strict_nested_calibration=True`, `T=1.0020`, Active pool inter-family off-diag corr `r=0.8575` (`n=14` models).

#### Session 6 4-Round Autonomous Optimization Log

| Step | Description | Status | L1 Mean 298 | L1 P10 298 | L2 Mean 298 | Test Kept % |
|---|---|---|---:|---:|---:|---:|
| `Initial` | `all_s5_s6 + l1_simplex` | `BASELINE` | `0.61762` | `0.59245` | `0.61500` | `61.24%` |
| `Round 1` | `anti_double_counting_pool_and_meta_strategy` | `ACCEPTED` | `0.62425` | `0.59921` | `0.62082` | `61.58%` |
| `Round 2` | `reg_lambda_and_mu_loss_sweep` | `REJECTED` | `0.62425` | `0.59921` | `0.62082` | `61.24%` |
| `Round 3` | `risk_averse_cutoff_and_anti_drift` | `REJECTED` | `0.62425` | `0.59921` | `0.62082` | `61.58%` |
| `Round 4` | `multiseed_bagging_top_stage2` | `REJECTED` | `0.62416` | `0.59836` | `0.62104` | `61.91%` |

#### Session 6 Train (`id >= 713`) vs Test (`596`) Prior-Shift Audit

| Venue | N OOF | OOF True Worth % | OOF Pred Worth % | OOF Kept % | N Test | Test Pred Worth % | Test Kept % | Worth Shift (pp) | Kept Shift (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cav` | `657` | `54.34%` | `53.44%` | `49.92%` | `221` | `56.60%` | `53.39%` | `+3.16` | `+3.47` |
| `kr` | `404` | `71.78%` | `73.80%` | `81.68%` | `151` | `74.37%` | `84.11%` | `+0.57` | `+2.42` |
| `lics` | `604` | `52.32%` | `51.71%` | `43.71%` | `187` | `52.34%` | `45.99%` | `+0.63` | `+2.28` |
| `lpnmr` | `116` | `81.90%` | `83.38%` | `91.38%` | `37` | `87.63%` | `97.30%` | `+4.25` | `+5.92` |
| `ALL` | `1781` | `59.40%` | `59.42%` | `57.72%` | `596` | `61.69%` | `61.58%` | `+2.27` | `+3.86` |

#### Session 6 Deliverables & Reproducibility Commands

| Deliverable | Relative Location | Status |
|---|---|---|
| Primary Submission (`l2_logit_stacker / override_decoupled`) | `submissions/submission.csv` | `ready` |
| Hedge Submission (`kappa=1.08 / prob_derived`) | `submissions/submission_hedge.csv` | `ready` |
| Archived S4 Submissions | `submissions/archive/session4_{primary_064299,hedge_064702}.csv` | `ready` |
| Session 6 Audit Workbook (5 Tabs) | `reports/tables/session6_final_experiments_and_error_analysis.xlsx` | `ready` |
| Session 6 Figures (5x 300-DPI PNG) | `reports/figures/fig{1..5}_session6_*.png` | `ready` |
| Academic Report (Markdown + PDF) | `reports/REPORT.md`, `reports/REPORT.pdf` | `ready` |

```powershell
# PC / GPU full Session 6 pipeline (WP1 + WP2 + WP3 + WP4)
uv run python main.py --mode full --config configs/session6.yaml --profile pc --seed 42

# Fast deterministic re-evaluation from saved caches (PC or offline Laptop CPU)
uv run python main.py --mode evaluate --config configs/session6.yaml --profile auto --seed 42
uv run python main.py --mode evaluate --config configs/session6.yaml --profile laptop --seed 42

# Regenerate Session 6 figures, 5-tab Excel workbook, PDF report, and docs
uv run python main.py --mode report --config configs/session6.yaml --profile pc --seed 42
```

### Session 7: Deep Scholarly Enrichment v3, Full-2494 Non-LLM Encoders, Clean Dual-View & Quick Blend

#### Deep Enrichment v3 Source A/B/C Parity Gate (`<= 4.0%` Max Diff)

| Signal | Train (`id >= 713`) | Train (`id < 713`) | Test (`596`) | Abs Diff (pp) | Gate |
|---|---:|---:|---:|---:|---|
| Source A1: Cited Venues (`has_cited_venues`) | `88.94%` | `71.95%` | `90.44%` | `1.50` | `PASS` |
| Source A2: Citing Venues (`has_citing_venues`) | `89.22%` | `60.59%` | `88.59%` | `0.63` | `PASS` |
| Source B: Author Profile (`has_author_profile`) | `97.36%` | `96.63%` | `98.83%` | `1.47` | `PASS` |
| Source C: OA Intro (`has_oa_intro`) | `66.98%` | `69.57%` | `67.95%` | `0.97` | `PASS` |
| Source C: Abstract v3 (`has_abstract_v3`) | `83.27%` | `73.07%` | `82.89%` | `0.38` | `PASS` |

#### Session 7 Full-2494 Non-LLM Encoders Leaderboard

| Model | Prompt / Len | L1 Mean 298 | P10 298 | L1 AUC | `lics` AUC | `cav` AUC | Cal LL | L2 Mean 298 | VRAM MB | Wall s | 2494-OOF |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ft_bge_large_v3` | `rich_v3/512` | `0.61992` | `0.59461` | `0.8098` | `0.7368` | `0.7490` | `1.1662` | `0.61072` | `6210.3` | `4346.8` | `YES` |
| `ft_deberta_v3_large_v3_fixed` | `rich_v3/512` | `0.58232` | `0.55460` | `0.7446` | `0.6349` | `0.7015` | `1.2867` | `0.58069` | `8089.6` | `11683.0` | `YES` |
| `ft_modernbert_large_long` | `rich_v3/1024` | `0.59579` | `0.57042` | `0.7630` | `0.6829` | `0.7104` | `1.2690` | `0.60264` | `7940.9` | `8696.2` | `YES` |
| `ft_rag_contrastive_bge_v3` | `rag_rich_v3/512` | `0.61051` | `0.58485` | `0.7878` | `0.7074` | `0.7293` | `1.2130` | `0.61297` | `6224.0` | `2678.1` | `YES` |
| `ft_e5_large_v3` | `rich_v3/512` | `0.59928` | `0.57278` | `0.7786` | `0.6885` | `0.7282` | `1.2451` | `0.60420` | `6210.3` | `2989.3` | `YES` |

#### Dual-View Clean Probe Fix (`24` Curated Cols vs Session 5 `141` Cols)

| Variant | Cols | L1 Mean 298 | L1 AUC | Raw LL | Cal LL | Temperature | L2 Mean 298 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S5 dual_view_oof_block_141cols` (in-sample leak) | `141` | `0.56409` | `0.7033` | `2.5699` | `1.5113` | `4.0000` | `0.56432` |
| `S7 dual_view_clean` (inner-CV OOF + L2 reg) | `24` | `0.58884` | `0.7469` | `1.2682` | `1.2677` | `1.0463` | `0.59036` |

#### Stage-1 Quick Blends (`calibration_source=nested_oof_raw`) vs S6 Primary Reference

| Pool / Reference | Strategy | Models | L1 Mean 298 | P10 298 | L1 AUC | `lics` AUC | `cav` AUC | Cal LL | L2 Mean 298 | Test Kept % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S4_anchors_only` | `l1_simplex` | `5` | `0.62189` | `0.59734` | `0.8177` | `0.7304` | `0.7832` | `1.1825` | `0.61306` | `65.10%` |
| `S7_5encoders_only` | `l1_simplex` | `5` | `0.61982` | `0.59459` | `0.8098` | `0.7360` | `0.7516` | `1.1614` | `0.61996` | `62.58%` |
| `S7_quick_blend_5enc_plus_s4` | `l2_logit_stacker` | `10` | `0.62941` | `0.60434` | `0.8257` | `0.7480` | `0.7846` | `1.1407` | `0.62260` | `64.26%` |
| `S7_quick_blend_4strong_plus_s4` | `l2_logit_stacker` | `9` | `0.62828` | `0.60351` | `0.8241` | `0.7439` | `0.7851` | `1.1410` | `0.62405` | `64.93%` |
| `S7_quick_blend_4strong_plus_s4_plus_s5bge` | `l2_logit_stacker` | `10` | `0.62782` | `0.60300` | `0.8240` | `0.7434` | `0.7854` | `1.1427` | `0.62391` | `63.09%` |
| `S7_quick_blend_5enc_plus_s4_plus_s5bge` | `l2_logit_stacker` | `11` | `0.62821` | `0.60343` | `0.8261` | `0.7515` | `0.7828` | `1.1429` | `0.62214` | `66.11%` |
| `S7_quick_blend_best_subset` | `l2_logit_stacker` | `10` | `0.62941` | `0.60434` | `0.8257` | `0.7480` | `0.7846` | `1.1407` | `0.62260` | `64.26%` |
| `S6_primary_reference` | `l2_logit_stacker` | `17` | `0.62425` | `0.59921` | `0.8238` | `0.7413` | `0.7833` | `1.1551` | `0.62082` | `61.58%` |

#### Session 7 Gate 7 Artifacts

| Artifact | Relative Location | Status |
|---|---|---|
| Gate 7 Summary JSON | `artifacts/session7/gate7_summary.json` | `ready` |
| Clean Dual-View Ablation & NPZs | `artifacts/session7/dual_view_clean_ablation.json`, `dual_view_clean_{l1,l2}.npz` | `ready` |
| Session 7 Audit Workbook (4 Tabs) | `reports/tables/session7_deep_enrichment_and_encoders_audit.xlsx` | `ready` |

### Session 8: Full-2494 Stage-2 Stacking, Venue Specialists, Prior-Shift Guard & Final CO3029 Deliverables

#### Session 8 Multi-Family Leaderboard (`26` Entries across Stage-1/Stage-2/Specialists/Anchors)

| Model | Family | Pool | Eff Weight | L1 Mean 298 | P10 298 | AUC | `lics` AUC | `cav` AUC | Cal LL | L2 Mean 298 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ENSEMBLE_S8_PRIMARY` | `ensemble_s8` | `Y` | `1.0000` | `0.62660` | `0.60142` | `0.8254` | `0.7511` | `0.7818` | `1.1559` | `0.62362` |
| `ENSEMBLE_S8_HEDGE` | `ensemble_s8` | `Y` | `1.0000` | `0.62493` | `0.59912` | `0.8251` | `0.7486` | `0.7833` | `1.1484` | `0.62238` |
| `lgbm_v3_residual_boost` | `lgbm_v3` | `Y` | `0.0565` | `0.62062` | `0.59467` | `0.8001` | `0.7143` | `0.7528` | `1.2120` | `0.61202` |
| `ft_bge_large_v3` | `finetuned_encoder_s7` | `Y` | `0.1652` | `0.61992` | `0.59461` | `0.8098` | `0.7368` | `0.7490` | `1.1662` | `0.61072` |
| `lgbm_v2_hurdle` | `lgbm_v2` | `N` | `0.0000` | `0.61986` | `0.59483` | `0.8140` | `0.7225` | `0.7755` | `1.1983` | `0.60948` |
| `xgb_v4_multiclass_full2494` | `xgb_v4` | `N` | `0.0000` | `0.61928` | `0.59449` | `0.8072` | `0.7346` | `0.7539` | `1.1917` | `0.62188` |
| `dense_v2_ord_compact` | `sparse_linear_v2` | `Y` | `0.1616` | `0.61914` | `0.59442` | `0.8137` | `0.7291` | `0.7758` | `1.2120` | `0.60733` |
| `catboost_v4_ordinal_full2494` | `catboost_v4` | `N` | `0.0000` | `0.61904` | `0.59393` | `0.8066` | `0.7272` | `0.7535` | `1.2043` | `0.61866` |
| `catboost_v4_multiclass_full2494` | `catboost_v4` | `N` | `0.0000` | `0.61871` | `0.59192` | `0.8110` | `0.7412` | `0.7550` | `1.1760` | `0.62072` |
| `lgbm_v4_residual_bc` | `lgbm_v4` | `Y` | `0.0608` | `0.61806` | `0.59202` | `0.8111` | `0.7246` | `0.7689` | `1.1760` | `0.62528` |
| `xgb_v2_ordinal` | `xgb_v2` | `Y` | `0.1044` | `0.61797` | `0.59284` | `0.8132` | `0.7213` | `0.7755` | `1.2051` | `0.61481` |
| `catboost_v2_ordinal` | `catboost_v2` | `N` | `0.0000` | `0.61796` | `0.59276` | `0.8136` | `0.7204` | `0.7770` | `1.1922` | `0.60973` |
| `lgbm_v4_ordinal_full2494` | `lgbm_v4` | `N` | `0.0000` | `0.61764` | `0.59201` | `0.8136` | `0.7381` | `0.7650` | `1.1858` | `0.62012` |
| `venue_specialist_routed_v4` | `venue_specialists_v4` | `N` | `0.0000` | `0.61762` | `0.59216` | `0.8082` | `0.7302` | `0.7594` | `1.2207` | `0.61929` |
| `lgbm_v2_ordinal` | `lgbm_v2` | `N` | `0.0000` | `0.61690` | `0.59135` | `0.8115` | `0.7198` | `0.7749` | `1.1942` | `0.60984` |
| `xgb_v4_ordinal_full2494` | `xgb_v4` | `N` | `0.0000` | `0.61582` | `0.58945` | `0.8078` | `0.7342` | `0.7545` | `1.2001` | `0.61985` |
| `lgbm_v4_hurdle_full2494` | `lgbm_v4` | `N` | `0.0000` | `0.61512` | `0.58959` | `0.8137` | `0.7387` | `0.7650` | `1.1799` | `0.62012` |
| `ft_bge_large_full` | `finetuned_encoder_s5` | `N` | `0.0000` | `0.61226` | `0.58703` | `0.7903` | `0.6945` | `0.7360` | `1.1986` | `0.61176` |
| `harmonic_dcg_net_v4` | `neural_stage2_v4` | `Y` | `0.0633` | `0.61127` | `0.58399` | `0.8013` | `0.7235` | `0.7423` | `1.1854` | `0.61455` |
| `ft_rag_contrastive_bge_v3` | `finetuned_encoder_s7` | `Y` | `0.0639` | `0.61051` | `0.58485` | `0.7876` | `0.7074` | `0.7293` | `1.2130` | `0.61297` |
| `ft_e5_large_v3` | `finetuned_encoder_s7` | `Y` | `0.0477` | `0.59928` | `0.57278` | `0.7784` | `0.6885` | `0.7282` | `1.2451` | `0.60420` |
| `sparse_v4_ridge_nbsvm` | `sparse_linear_v4` | `Y` | `0.0563` | `0.59609` | `0.57064` | `0.7778` | `0.6681` | `0.7405` | `1.3097` | `0.59022` |
| `ft_modernbert_large_long` | `finetuned_encoder_s7` | `Y` | `0.0790` | `0.59579` | `0.57042` | `0.7620` | `0.6829` | `0.7104` | `1.2690` | `0.60264` |
| `sparse_v4_ordinal_logreg` | `sparse_linear_v4` | `N` | `0.0000` | `0.59458` | `0.56837` | `0.7634` | `0.6509` | `0.7232` | `1.2872` | `0.58944` |
| `ft_deberta_v3_large_v3_fixed` | `finetuned_encoder_s7` | `Y` | `0.0668` | `0.58232` | `0.55460` | `0.7448` | `0.6349` | `0.7015` | `1.2867` | `0.58069` |
| `graph_lp_v4_6layer` | `graph_lp_v4` | `Y` | `0.0745` | `0.57195` | `0.54491` | `0.6979` | `0.5552` | `0.6378` | `1.3562` | `0.57024` |

#### Session 8 Final Ensemble & Strictly Nested Calibration (`calibration_source=nested_oof_raw`)

| Variant | Strategy / Policy | Mean 298 | Std 298 | P10 298 | Mean Q | Mean R | OOF Kept % | Binary AUC | `lics` / `cav` AUC | Cal LL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| Nested Primary (Selected) | `l2_logit_stacker/override_decoupled (gamma=0.95, delta=-0.25)` | `0.62660` | `0.0194` | `0.60142` | `0.5330` | `0.7613` | `56.50%` | `0.8254` | `0.7511` / `0.7818` | `1.1559` |
| Nested Hedge (Risk-Averse) | `l2_logit_stacker/prob_derived (kappa=1.05, delta=-0.05)` | `0.62493` | `0.0196` | `0.59912` | `0.5472` | `0.7297` | `53.37%` | `0.8251` | `0.7486` / `0.7833` | `1.1484` |
| Layer 2 Author-GroupKFold Primary | `0% author overlap` | `0.62362` | `0.0198` | `0.59782` | `0.5394` | `0.7404` | `54.63%` | `0.8217` | — | `1.1492` |
| Layer 2 Author-GroupKFold Hedge | `0% author overlap` | `0.62238` | `0.0197` | `0.59706` | `0.5424` | `0.7313` | `53.87%` | `0.8217` | — | `1.1390` |

- **Anti-Drift Gate**: Primary `PASS` (Test kept=`59.40%` [`354/596`], `lics=41.71%`, `cav=51.58%`, `kr=83.44%`, `lpnmr=97.30%`, `auth_missing=1` kept=`48.78%` < `auth_missing=0` kept=`60.18%`, mean_prio=`2.4211` < `2.80`) | Hedge `PASS` (Test kept=`57.89%` [`345/596`], `delta_below_primary=1.51pp`, `lpnmr=97.30%`).
- **Calibration & Diversity**: `strict_nested_calibration=True`, `T=1.0050`, Active pool (`top_pruned_cross_family`, `n=12` models) inter-family off-diag corr `r=0.8447`.

#### Session 8 Autonomous Optimization Log (Rounds 0–4)

| Round | Name | Status | L1 Mean 298 | L1 P10 298 | L2 Mean 298 | Test Kept % |
|---|---|---|---:|---:|---:|---:|
| `Round 0` | `round0_baseline_s7_s8_only_simplex` | `BASELINE` | `0.62166` | `0.59653` | `0.62159` | `—` |
| `Round 1` | `anti_double_counting_pool_and_meta` | `ACCEPTED` | `0.62574` | `0.60013` | `0.62320` | `—` |
| `Round 2` | `reg_and_prior_shift_decomposition` | `REJECTED` | `0.62574` | `0.60013` | `0.62320` | `—` |
| `Round 3` | `calibrated_prior_drift_guard` | `ACCEPTED` | `0.62660` | `0.60142` | `0.62362` | `59.40%` |
| `Round 4` | `multiseed_stability_check` | `REJECTED` | `0.62654` | `0.60148` | `0.62338` | `59.06%` |

#### Session 8 `(venue, year)` Prior-Shift Decomposition (Primary Shifted `delta=-0.25`)

| Venue | N OOF | OOF True % | Expected Test (v,y) % | True Comp Shift (pp) | OOF Pred % | Test Pred % | Spurious Drift (pp) | OOF Kept % | Test Kept % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cav` | `657` | `54.34%` | `53.56%` | `-0.78` | `49.36%` | `52.62%` | `+4.03` | `48.55%` | `51.58%` |
| `kr` | `404` | `71.78%` | `73.19%` | `+1.40` | `70.26%` | `70.79%` | `-0.87` | `79.70%` | `83.44%` |
| `lics` | `604` | `52.32%` | `51.95%` | `-0.37` | `46.91%` | `46.50%` | `-0.03` | `42.55%` | `41.71%` |
| `lpnmr` | `116` | `81.90%` | `85.11%` | `+3.21` | `80.98%` | `85.20%` | `+1.01` | `90.52%` | `97.30%` |
| `ALL` | `1781` | `59.40%` | `59.98%` | `+0.58` | `55.33%` | `57.33%` | `+1.42` | `56.32%` | `59.40%` |

#### Session 8 Deliverables & Reproducibility Commands

| Deliverable | Relative Location | Status |
|---|---|---|
| Primary Submission (`l2_logit_stacker / override_decoupled`) | `submissions/submission.csv` | `ready` |
| Hedge Submission (`kappa=1.05 / prob_derived`) | `submissions/submission_hedge.csv` | `ready` |
| Archived S6 Submissions | `submissions/archive/session6_{primary_064975,hedge_065023}.csv` | `ready` |
| Session 8 Audit Workbook (5 Tabs) | `reports/tables/session8_final_experiments_and_error_analysis.xlsx` | `ready` |
| Session 8 Figures (5x 300-DPI PNG) | `reports/figures/fig{1..5}_session8_*.png` | `ready` |
| Final Academic Report (Markdown + PDF) | `reports/REPORT.md`, `reports/REPORT.pdf` | `ready` |

```powershell
# PC / GPU full Session 8 pipeline (WP1 + WP2 + WP3 + WP4)
uv run python main.py --mode full --config configs/session8.yaml --profile auto --seed 42

# Fast deterministic re-evaluation from saved caches (PC or offline Laptop CPU)
uv run python main.py --mode evaluate --config configs/session8.yaml --profile auto --seed 42
uv run python main.py --mode evaluate --config configs/session8.yaml --profile laptop --seed 42

# Regenerate Session 8 figures, 5-tab Excel workbook, PDF report, and docs
uv run python main.py --mode report --config configs/session8.yaml --profile auto --seed 42
```

### Session 9: S8 Regression Forensics, Quality-Floor Filtering, Anti-DC Caruana Pools & Test-Only Prior Alignment

#### Session 9 Quality-Floor Gate (`admitted=21`, `rejected=1`)

- **Thresholds**: `min_l1_auc=0.775`, `min_l1_mean_298=0.595`, `min_s9_encoder_auc=0.785` (S8 weak models `graph_lp_v4_6layer`, `ft_deberta_v3_large_v3_fixed`, `ft_modernbert_large_long` excluded).
- **Rejected (`ft_bge_reranker_large_v4`)**: `L1 AUC=0.74135`, `L1 Mean 298=0.57651`, `Cal LL=1.3184` — `L1 binary_auc 0.74135 < min_l1_auc 0.77500; L1 mean_298 0.57651 < min_l1_mean_298 0.59500; Session encoder L1 binary_auc 0.74135 < min_encoder_auc 0.78500`.
- **Admitted S9 Encoder (`ft_bge_m3_long1024_v4`)**: `L1 AUC=0.78695`, `L1 Mean 298=0.60932`, `L2 Mean 298=0.61037`, `Caruana Prob w=0.0561`, `Caruana Logit w=0.0476`.

#### Multi-Pool × Strategy Nested 5-Fold Meta-CV Grid (`decoupled=False`, `delta_oof=0.0`)

| Pool Mode | Models | Strategy | L1 Mean 298 | P10 298 | L1 AUC | Cal LogLoss | L2 Mean 298 | Delta Test Align |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `full_quality_filtered` | `21` | `caruana_prob_blend` | `0.62511` | `0.59982` | `0.82398` | `1.14350` | `0.62176` | `-0.02666` |
| `full_quality_filtered` | `21` | `caruana_logit_geom_blend` | `0.62603` | `0.60085` | `0.82484` | `1.14453` | `0.62368` | `-0.06007` |
| `full_quality_filtered` | `21` | `l2_logit_stacker_probs_only` | `0.62209` | `0.59740` | `0.81937` | `1.14508` | `0.62369` | `-0.08010` |
| `full_quality_filtered` | `21` | `hybrid_caruana_logit_50_50` | `0.62495` | `0.60029` | `0.82307` | `1.13977` | `0.62243` | `-0.05426` |
| `anti_dc_11` | `11` | `caruana_prob_blend` | `0.62432` | `0.59914` | `0.82443` | `1.14302` | `0.62268` | `-0.03709` |
| `anti_dc_11` | `11` | `caruana_logit_geom_blend` | `0.62494` | `0.59961` | `0.82524` | `1.14349` | `0.62336` | `-0.05726` |
| `anti_dc_11` | `11` | `l2_logit_stacker_probs_only` | `0.62447` | `0.59916` | `0.82093` | `1.14339` | `0.62353` | `-0.08690` |
| `anti_dc_11` | `11` | `hybrid_caruana_logit_50_50` | `0.62542` | `0.60075` | `0.82411` | `1.13781` | `0.62276` | `-0.05341` |
| `anti_dc_9_tight` | `9` | `caruana_prob_blend` | `0.62432` | `0.59914` | `0.82443` | `1.14302` | `0.62268` | `-0.03709` |
| `anti_dc_9_tight` | `9` | `caruana_logit_geom_blend` | `0.62494` | `0.59961` | `0.82524` | `1.14349` | `0.62336` | `-0.05726` |
| `anti_dc_9_tight` | `9` | `l2_logit_stacker_probs_only` | `0.62472` | `0.59955` | `0.82309` | `1.14218` | `0.62299` | `-0.07933` |
| `anti_dc_9_tight` | `9` | `hybrid_caruana_logit_50_50` | `0.62505` | `0.60020` | `0.82520` | `1.13763` | `0.62332` | `-0.05121` |

#### Session 9 Final Ensembles & Gate 9 (`gate_passed=True`)

| Variant | Pool / Strategy | Mean 298 | Std | P10 298 | Mean Q | Mean R | L1 AUC | Cal LL | L2 Mean 298 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **S9 Primary (`k=0.98`)** | `anti_dc_11/hybrid_caruana_logit_50_50` | `0.62605` | `0.0194` | `0.60113` | `0.5309` | `0.7641` | `0.82411` | `1.13781` | `0.62335` |
| **S9 Hedge (`k=1.06`)** | `anti_dc_9_tight/l2_logit_stacker_probs_only` | `0.62462` | `0.0196` | `0.59943` | `0.5417` | `0.7387` | `0.82309` | `1.14218` | `0.62204` |

- **Benchmark Gate**: `PASS` (`L1=0.62605 >= 0.6260`, `CalLL=1.13781 <= 1.1407`, `L2=0.62335 >= 0.6224`).
- **Test-Only Prior Alignment**: `delta_oof=0.0`, `Primary delta_test_align=-0.05341`, `Hedge delta_test_align=-0.07933`, `Aligned Test Mean P(worth)=59.98%` vs. `Expected (v,y)=59.98%` (`residual=1.42e-14pp`).
- **Forensic Bounds**: Primary kept=`58.39%` (`348/596`, `lpnmr=94.59%`), Hedge kept=`56.21%` (`335/596`, `-2.18pp`), `non_paper_header=0/16`, `Primary-Hedge Spearman(Test mu)=0.99880`.

#### CAV DNN Verification Paper Rank Recovery (`7` Monitor IDs)

| Paper ID | S6 Hedge Rank | S8 Primary Rank (`064504`) | S8 Hedge Rank (`065108`) | S9 Primary Rank | S9 Hedge Rank | Gain (`S8P - S9P`) |
|---:|---:|---:|---:|---:|---:|---:|
| `1648` | `#19` | `#24` | `#15` | **`#10`** | `#11` | **`+14`** |
| `1627` | `#14` | `#37` | `#21` | **`#13`** | `#15` | **`+24`** |
| `1710` | `#15` | `#29` | `#16` | **`#16`** | `#16` | **`+13`** |
| `1837` | `#18` | `#26` | `#12` | **`#17`** | `#18` | **`+9`** |
| `1747` | `#10` | `#39` | `#20` | **`#20`** | `#20` | **`+19`** |
| `1925` | `#46` | `#63` | `#45` | **`#46`** | `#45` | **`+17`** |
| `751` | `#66` | `#80` | `#65` | **`#62`** | `#62` | **`+18`** |

#### Session 9 Test-Only Prior Alignment Breakdown (`prior_shift_audit.csv`)

| Venue | N OOF | OOF True % | Expected Test (v,y) % | OOF Pred % | Aligned Test Pred % | OOF Kept % | Test Kept % |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cav` | `657` | `54.34%` | `53.56%` | `52.06%` | `55.15%` | `48.25%` | `50.68%` |
| `kr` | `404` | `71.78%` | `73.19%` | `71.58%` | `72.30%` | `79.95%` | `83.44%` |
| `lics` | `604` | `52.32%` | `51.95%` | `50.87%` | `50.50%` | `44.70%` | `40.11%` |
| `lpnmr` | `116` | `81.90%` | `85.11%` | `81.82%` | `86.54%` | `91.38%` | `94.59%` |
| `ALL` | `1781` | `59.40%` | `59.98%` | `58.02%` | `59.98%` | `57.05%` | `58.39%` |

#### Session 9 Deliverables & Reproducibility Commands

| Deliverable | Relative Location | Status / Checksum |
|---|---|---|
| Primary Submission (S9) | `submissions/submission.csv` | `ready` (`sha256:fe0dd80feb77931b...`) |
| Hedge Submission (S9) | `submissions/submission_hedge.csv` | `ready` (`sha256:d2f66d65a860bdec...`) |
| Archived S8 Submissions | `submissions/archive/session8_{primary_064504,hedge_065108}.csv` | `ready` |
| Session 9 Audit Workbook (5 Tabs) | `reports/tables/session9_final_experiments_and_error_analysis.xlsx` | `ready` |
| Session 9 Figures (2x 300-DPI PNG) | `reports/figures/fig{1,2}_session9_*.png` | `ready` |
| Final Academic Report (Markdown + PDF) | `reports/REPORT.md`, `reports/REPORT.pdf` | `ready` |

```powershell
# Offline evaluation / verification from cached Session 9 artifacts (Laptop CPU or PC)
uv run python main.py --mode evaluate --config configs/session9.yaml --profile laptop --seed 42

# Regenerate Session 9 figures, 5-tab Excel workbook, PDF report, and docs
uv run python main.py --mode report --config configs/session9.yaml --profile auto --seed 42
```

### Session 10: Direction B Non-LLM Ceiling on `Method-4` (Pure-Tabular v5, Pairwise Persona Cross-Encoder, Inner-OOF `T` & Shrunk Per-Venue Prior Alignment)

#### WP1: Pure-Tabular v5 (`240` cols, `0` Block A, `25` L1 / `5` L2 folds) vs. S4 v2

| Pure-Tabular v5 Model | S4 v2 Baseline | v5 L1 298 | v2 L1 298 | v5 L1 AUC | v5 L1 Cal LL | v2 L1 Cal LL | v5 L2 298 | v2 L2 298 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `dense_v5_ord_compact_deepv3` | `dense_v2_ord_compact` | `0.61947` | `0.61914` | `0.81121` | `1.19312` | `1.21203` | `0.60941` | `0.60733` |
| `catboost_v5_ordinal_deepv3` | `catboost_v2_ordinal` | `0.61871` | `0.61796` | `0.81496` | `1.19290` | `1.19217` | `0.60675` | `0.60973` |
| `lgbm_v5_ordinal_deepv3` | `lgbm_v2_ordinal` | `0.61668` | `0.61690` | `0.81567` | `1.19068` | `1.19418` | `0.61156` | `0.60984` |
| `lgbm_v5_hurdle_deepv3` | `lgbm_v2_hurdle` | `0.61616` | `0.61986` | `0.81567` | `1.19381` | `1.19834` | `0.61165` | `0.60948` |
| `xgb_v5_ordinal_deepv3` | `xgb_v2_ordinal` | `0.61768` | `0.61797` | `0.81549` | `1.20127` | `1.20508` | `0.61009` | `0.61481` |

#### WP2: Non-LLM Encoders & Quality-Floor Gate (`admitted=26`, `rejected=2`)

- **Quality Floor**: `min_l1_auc=0.780`, `min_l1_mean_298=0.598`, `min_s10_encoder_auc=0.785`, `fold0_hard_abort_auc=0.740`.
- **Admitted S10 Encoder (`ft_bge_large_v5_compact_swa`)**: `L1 AUC=0.81059`, `L1 Mean 298=0.61860`, `L2 Mean 298=0.61691`, `Cal LL=1.16463`, `w_logit=0.2330`, `w_prob=0.2834`.
- **Admitted S10 Encoder (`ft_bge_m3_long1024_v5_2seed`)**: `L1 AUC=0.79371`, `L1 Mean 298=0.60950`, `L2 Mean 298=0.61217`, `Cal LL=1.21520`, `w_logit=0.0000`, `w_prob=0.0000`.
- **Admitted S10 Encoder (`ft_cross_encoder_persona_bge_v5`)**: `L1 AUC=0.80754`, `L1 Mean 298=0.61651`, `L2 Mean 298=0.60521`, `Cal LL=1.19723`, `w_logit=0.2738`, `w_prob=0.2747`.
- **Rejected / Guarded (`ft_gte_large_long1024_v5`)**: `L1 AUC=0.73170` — `OPTIONAL_SKIPPED (ABORTED_FOLD0_GUARD: Fold-0 Early Guard abort: ge713 AUC=0.7317 < 0.7400 after fallback lr_encoder=8.0e-6)`.
- **Rejected / Guarded (`ft_e5_large_v3`)**: `L1 AUC=0.77858` — `L1 binary_auc 0.77858 < min_l1_auc 0.78000`.

#### WP3: 15-Cell `(Pool Mode x Strategy)` Nested 5-Fold Meta-CV Grid (`inner_oof_temp=True`, `decoupled=False`, `delta_oof=0.0`)

| Pool Mode | Models | Strategy | L1 Mean 298 | P10 298 | L1 AUC | Cal LogLoss | L2 Mean 298 | Alpha* | Delta Test Align | Gate 10 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| `anti_dc_v5_core` | `12` | `caruana_prob_blend` | `0.62942` | `0.60423` | `0.82796` | `1.13264` | `0.62565` | `0.35` | `-0.01771` | `PASS` |
| `anti_dc_v5_core` | `12` | `caruana_logit_geom_blend` | `0.62927` | `0.60399` | `0.82890` | `1.13242` | `0.62552` | `0.35` | `-0.04366` | `PASS` |
| `anti_dc_v5_core` | `12` | `l2_logit_stacker_probs_only` | `0.63003` | `0.60486` | `0.82825` | `1.13202` | `0.62486` | `0.35` | `-0.09047` | `PASS` |
| `anti_dc_v5_core` | `12` | `ordinal_logit_meta_stacker` | `0.62699` | `0.60134` | `0.82725` | `1.14476` | `0.62551` | `0.00` | `-0.09945` | `FAIL` |
| `anti_dc_v5_core` | `12` | `hybrid_caruana_ordinal_logit_50_50` | `0.63019` | `0.60473` | `0.82936` | `1.12884` | `0.62433` | `0.00` | `-0.05533` | `PASS` |
| `anti_dc_v5_plus_v2_anchors` | `17` | `caruana_prob_blend` | `0.63092` | `0.60591` | `0.83037` | `1.13155` | `0.62649` | `0.50` | `-0.01470` | `PASS` |
| `anti_dc_v5_plus_v2_anchors` | `17` | `caruana_logit_geom_blend` | `0.63114` | `0.60604` | `0.83028` | `1.13243` | `0.62578` | `0.35` | `-0.05002` | `PASS` |
| `anti_dc_v5_plus_v2_anchors` | `17` | `l2_logit_stacker_probs_only` | `0.62937` | `0.60419` | `0.82913` | `1.12959` | `0.62570` | `0.35` | `-0.09663` | `PASS` |
| `anti_dc_v5_plus_v2_anchors` | `17` | `ordinal_logit_meta_stacker` | `0.62995` | `0.60478` | `0.82935` | `1.13266` | `0.62730` | `0.00` | `-0.12322` | `PASS` |
| `anti_dc_v5_plus_v2_anchors` | `17` | `hybrid_caruana_ordinal_logit_50_50` | `0.63064` | `0.60592` | `0.83059` | `1.12644` | `0.62658` | `0.00` | `-0.05810` | `PASS` |
| `full_quality_v5` | `26` | `caruana_prob_blend` | `0.62998` | `0.60470` | `0.82999` | `1.13238` | `0.62633` | `0.35` | `-0.01705` | `PASS` |
| `full_quality_v5` | `26` | `caruana_logit_geom_blend` | `0.63030` | `0.60558` | `0.82978` | `1.13450` | `0.62596` | `0.35` | `-0.05194` | `PASS` |
| `full_quality_v5` | `26` | `l2_logit_stacker_probs_only` | `0.62657` | `0.60186` | `0.82743` | `1.13161` | `0.62757` | `0.70` | `-0.08840` | `FAIL` |
| `full_quality_v5` | `26` | `ordinal_logit_meta_stacker` | `0.62765` | `0.60210` | `0.82723` | `1.13553` | `0.62668` | `0.35` | `-0.10450` | `PASS` |
| `full_quality_v5` | `26` | `hybrid_caruana_ordinal_logit_50_50` | `0.62965` | `0.60456` | `0.82951` | `1.12810` | `0.62604` | `0.00` | `-0.05486` | `PASS` |

#### Session 10 Final Ensembles & Gate 10 (`gate_passed=True`)

| Variant | Pool / Strategy | Mean 298 | Std | P10 298 | Mean Q | Mean R | L1 AUC | Cal LL | L2 Mean 298 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **S10 Primary (`k=1.00`)** | `anti_dc_v5_plus_v2_anchors/caruana_logit_geom_blend` | `0.63114` | `0.0191` | `0.60604` | `0.5381` | `0.7644` | `0.83028` | `1.13243` | `0.62578` |
| **S10 Hedge (`k=1.06`)** | `anti_dc_v5_plus_v2_anchors/l2_logit_stacker_probs_only` | `0.62928` | `0.0192` | `0.60397` | `0.5395` | `0.7562` | `0.82913` | `1.12959` | `0.62470` |

- **Benchmark Gate 10**: `PASS` (`L1=0.63114 >= 0.6270`, `CalLL=1.13243 <= 1.13780`, `L2=0.62578 >= 0.6240`).
- **Per-Venue Shrunk Prior Alignment (`alpha*=0.35`)**: `delta_oof=0.0`, `delta_global=-0.05002`, `max_venue_drift=1.06pp`, `Aligned Test Mean P(worth)=59.98%` vs. `Expected (v,y)=59.98%` (`residual=1.57e-03pp`).
- **Forensic Bounds**: Primary kept=`57.72%` (`344/596`, `lpnmr=94.59%`), Hedge kept=`55.87%` (`333/596`, `-1.85pp`), `non_paper_header=0/16`, `Primary-Hedge Spearman(Test mu)=0.99494`.

#### CAV DNN Verification Monitor (`7` IDs: S8 Primary -> S9 Primary -> S10 Primary / S10 Hedge)

| Paper ID | S8 Primary Rank | S9 Primary Rank | S10 Primary Rank (Prio) | S10 Hedge Rank (Prio) |
|---:|---:|---:|---:|---:|
| `1648` | `#24` | `#10` | `#12` (`9.117`) | `#12` (`9.105`) |
| `1627` | `#37` | `#13` | `#15` (`8.836`) | `#18` (`8.792`) |
| `1710` | `#29` | `#16` | `#19` (`8.453`) | `#16` (`8.883`) |
| `1747` | `#39` | `#20` | `#36` (`7.915`) | `#22` (`8.628`) |
| `1837` | `#26` | `#17` | `#37` (`7.893`) | `#15` (`8.961`) |
| `1925` | `#63` | `#46` | `#54` (`6.888`) | `#49` (`7.478`) |
| `751` | `#80` | `#62` | `#64` (`6.148`) | `#62` (`6.527`) |

#### Per-Venue Shrinkage Ablation (`alpha* = 0.35`)

| Alpha | Stable OOF | Within Tol | Max Venue Drift (pp) | Mean Abs Drift (pp) | OOF Sim Mean 298 |
|---:|---|---|---:|---:|---:|
| `0.00` | `True` | `True` | `1.63pp` | `1.07pp` | `0.63481` |
| `0.35` | `True` | `True` | `1.06pp` | `0.69pp` | `0.63456` |
| `0.50` | `True` | `True` | `0.82pp` | `0.53pp` | `0.63422` |
| `0.70` | `False` | `True` | `0.49pp` | `0.32pp` | `0.63369` |

#### Session 10 Per-Venue Prior Alignment Audit (`prior_shift_audit.csv`)

| Venue | N OOF | OOF True % | Expected Test (v,y) % | OOF Pred % | Aligned Test Pred % | OOF Kept % | Test Kept % |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cav` | `657` | `54.34%` | `53.56%` | `52.65%` | `54.62%` | `47.18%` | `48.42%` |
| `kr` | `404` | `71.78%` | `73.19%` | `71.22%` | `72.27%` | `78.22%` | `80.79%` |
| `lics` | `604` | `52.32%` | `51.95%` | `51.40%` | `51.39%` | `44.70%` | `42.78%` |
| `lpnmr` | `116` | `81.90%` | `85.11%` | `81.42%` | `85.34%` | `88.79%` | `94.59%` |
| `ALL` | `1781` | `59.40%` | `59.98%` | `58.31%` | `59.98%` | `56.09%` | `57.72%` |

#### Session 10 Deliverables & Reproducibility Commands

| Deliverable | Relative Location | Status / Checksum |
|---|---|---|
| Primary Submission (S10) | `submissions/submission.csv` | `ready` (`sha256:fe0dd80feb77931b...`) |
| Hedge Submission (S10) | `submissions/submission_hedge.csv` | `ready` (`sha256:d2f66d65a860bdec...`) |
| Archived S2, S4, S6, S8 & S9 Submissions | `submissions/archive/session{2,4,6,8,9}_*.csv` | `ready` |
| Session 10 Audit Workbook (5 Tabs) | `reports/tables/session10_direction_b_ceiling_audit.xlsx` | `ready` |
| Session 10 Figures (2x 300-DPI PNG) | `reports/figures/fig{1,2}_session10_*.png` | `ready` |
| Final Academic Report (Markdown + PDF) | `reports/REPORT.md`, `reports/REPORT.pdf` | `ready` |

```powershell
# Offline evaluation / verification from cached Session 10 artifacts (Laptop CPU or PC)
uv run python main.py --mode evaluate --config configs/session10.yaml --profile laptop --seed 42

# Regenerate Session 10 figures, 5-tab Excel workbook, PDF report, and docs
uv run python main.py --mode report --config configs/session10.yaml --profile auto --seed 42
```

### Session 11: Cross-Encoder Family Scaling, Clean Stage-2 Bridge v6 & Empirical Direction B Pareto Ceiling (`Method-4`)

#### WP1 + Step 1B: Cross-Encoder Family Scaling, Negative Ablations & 3-Seed Rescue (`admitted=28`, `rejected=4`)

- **Quality Floor**: `min_s11_encoder_auc=0.790`, `min_l1_auc=0.785`, `min_l1_mean_298=0.602`, `fold0_hard_abort_auc=0.750`.

| Encoder / Ablation | Backbone & Prompt | L1 AUC | L1 Mean 298 | L2 AUC | L2 Mean 298 | Cal LL | Status / Role |
|---|---|---:|---:|---:|---:|---:|---|
| `ft_ce_pair_persona_bgem3_v6_3seed` | `BAAI/bge-reranker-v2-m3` (`pairwise_persona_v3`) | `0.80772` | `0.61580` | `0.81089` | `0.61725` | `1.19195` | ADMITTED (`w_logit=0.0000`, `w_prob=0.0000`) |
| `ft_ce_pair_persona_bgem3_seed23_v6` | `BAAI/bge-reranker-v2-m3` (`pairwise_persona_v3`) | `0.80223` | `0.61567` | `0.81183` | `0.61834` | `1.20391` | STEP1B_COMPONENT (`COMPLETED`) |
| `ft_cross_encoder_persona_bge_v5` | `BAAI/bge-reranker-v2-m3` (`pairwise_persona_v3`) | `0.80754` | `0.61651` | `0.79304` | `0.60521` | `1.19723` | ADMITTED (`w_logit=0.2800`, `w_prob=0.2602`) |
| `ft_arctic_embed_l_v2_v6` | `Snowflake/snowflake-arctic-embed-l-v2.0` (`rich_v3`) | `0.79377` | `0.60915` | `0.78457` | `0.60930` | `1.20068` | ADMITTED (`w_logit=0.0000`, `w_prob=0.0000`) |
| `ft_ce_vpersona_bgem3_v6` | `BAAI/bge-reranker-v2-m3` (`venue_persona_v4`) | `0.77156` | `0.60138` | `0.77391` | `0.59944` | `1.25215` | REJECTED (`< 0.790 / 0.785`) |
| `ft_ce_rag_anchor_bgem3_v6` | `BAAI/bge-reranker-v2-m3` (`venue_rag_cross_v4`) | `0.76338` | `0.59340` | `0.75236` | `0.59026` | `1.26910` | REJECTED (`< 0.790 / 0.785`) |
| `ft_ce_vpersona_mxbai_deberta_v6` | `mixedbread-ai/mxbai-rerank-large-v1` (`venue_persona_v4`) | `0.75372` | `0.58660` | `0.74280` | `0.57967` | `1.29054` | REJECTED (`< 0.790 / 0.785`) |
| `ft_ce_vpersona_bge_reranker_large_v6` | `BAAI/bge-reranker-large` (`venue_persona_v4`) | `0.70123` | `0.00000` | `0.00000` | `0.00000` | `0.00000` | ABORTED_FOLD0_GUARD (`fold0_auc=0.7012 < 0.750`) |

#### WP2: Clean Stage-2 Bridge v6 (`210` cols = `45` Block A + `82` B + `83` C, `0` encoders `< 0.785`)

| Stage-2 v6 Model | S8 v4 Baseline | L1 Mean 298 | L1 AUC | LICS | CAV | KR | LPNMR | Cal LL | L2 Mean 298 | L2 AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lgbm_v6_residual_bc_clean` | `lgbm_v4_residual_bc` | `0.62595` | `0.82014` | `0.7599` | `0.7979` | `0.8583` | `0.9363` | `1.14823` | `0.62242` | `0.81923` |
| `catboost_v6_multiclass_clean` | `catboost_v4_multiclass_full2494` | `0.61827` | `0.81487` | `0.7539` | `0.7900` | `0.8524` | `0.9338` | `1.17387` | `0.62196` | `0.81583` |
| `xgb_v6_multiclass_clean` | `xgb_v4_multiclass_full2494` | `0.62188` | `0.81157` | `0.7581` | `0.7860` | `0.8422` | `0.9343` | `1.18421` | `0.61839` | `0.81254` |
| `venue_specialist_routed_v6` | `venue_specialist_routed_v4` | `0.62333` | `0.81294` | `0.7533` | `0.7856` | `0.8518` | `0.9263` | `1.19820` | `0.62345` | `0.81785` |

#### WP3: 30-Cell `(5 Pools x 6 Strategies)` Nested 5-Fold Meta-CV (`inner_oof_temp=True`, `decoupled=False`, `delta_oof=0.0`)

| Pool Mode | N | Strategy | L1 Mean 298 | P10 298 | L1 AUC | Cal LogLoss | L2 Mean 298 | Alpha* | Gate 11 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `anti_dc_v6_pure` | `13` | `caruana_logit_geom_blend` | `0.62676` | `0.60177` | `0.82795` | `1.13450` | `0.62717` | `0.50` | `FAIL` |
| `anti_dc_v6_pure` | `13` | `l2_logit_stacker_probs_only` | `0.62856` | `0.60417` | `0.82649` | `1.13553` | `0.62784` | `0.00` | `FAIL` |
| `anti_dc_v6_pure` | `13` | `ordinal_logit_meta_stacker` | `0.62733` | `0.60268` | `0.82712` | `1.14516` | `0.62485` | `0.00` | `FAIL` |
| `anti_dc_v6_pure` | `13` | `venue_gated_logit_stacker` | `0.62856` | `0.60417` | `0.82649` | `1.13553` | `0.62784` | `0.00` | `FAIL` |
| `anti_dc_v6_pure` | `13` | `hybrid_caruana_venue_gated_50_50` | `0.62781` | `0.60292` | `0.82796` | `1.13181` | `0.62662` | `0.35` | `FAIL` |
| `anti_dc_v6_pure` | `13` | `tri_meta_calibrated_blend` | `0.62715` | `0.60241` | `0.82751` | `1.13278` | `0.62669` | `0.35` | `FAIL` |
| `anti_dc_v6_plus_v2_anchors` | `18` | `caruana_logit_geom_blend` | `0.62923` | `0.60429` | `0.82971` | `1.13629` | `0.62857` | `0.25` | `FAIL` |
| `anti_dc_v6_plus_v2_anchors` | `18` | `l2_logit_stacker_probs_only` | `0.62899` | `0.60444` | `0.82825` | `1.13241` | `0.62909` | `0.00` | `FAIL` |
| `anti_dc_v6_plus_v2_anchors` | `18` | `ordinal_logit_meta_stacker` | `0.62696` | `0.60162` | `0.82883` | `1.13593` | `0.62819` | `0.25` | `FAIL` |
| `anti_dc_v6_plus_v2_anchors` | `18` | `venue_gated_logit_stacker` | `0.62899` | `0.60444` | `0.82825` | `1.13241` | `0.62909` | `0.00` | `FAIL` |
| `anti_dc_v6_plus_v2_anchors` | `18` | `hybrid_caruana_venue_gated_50_50` | `0.62793` | `0.60299` | `0.82976` | `1.13001` | `0.62635` | `0.50` | `FAIL` |
| `anti_dc_v6_plus_v2_anchors` | `18` | `tri_meta_calibrated_blend` | `0.62885` | `0.60417` | `0.82923` | `1.13229` | `0.62670` | `0.00` | `FAIL` |
| `anti_dc_v6_plus_clean_s2` | `21` | `caruana_logit_geom_blend` | `0.62944` | `0.60407` | `0.82951` | `1.13597` | `0.62865` | `0.00` | `FAIL` |
| `anti_dc_v6_plus_clean_s2` | `21` | `l2_logit_stacker_probs_only` | `0.62672` | `0.60196` | `0.82783` | `1.13289` | `0.62841` | `0.00` | `FAIL` |
| `anti_dc_v6_plus_clean_s2` | `21` | `ordinal_logit_meta_stacker` | `0.62741` | `0.60230` | `0.82827` | `1.13627` | `0.62888` | `0.25` | `FAIL` |
| `anti_dc_v6_plus_clean_s2` | `21` | `venue_gated_logit_stacker` | `0.62672` | `0.60196` | `0.82783` | `1.13289` | `0.62841` | `0.00` | `FAIL` |
| `anti_dc_v6_plus_clean_s2` | `21` | `hybrid_caruana_venue_gated_50_50` | `0.62668` | `0.60223` | `0.82939` | `1.13011` | `0.62683` | `0.50` | `FAIL` |
| `anti_dc_v6_plus_clean_s2` | `21` | `tri_meta_calibrated_blend` | `0.62813` | `0.60348` | `0.82904` | `1.13170` | `0.62739` | `0.35` | `FAIL` |
| `anti_dc_v6_elite_tight` | `17` | `caruana_logit_geom_blend` | `0.62919` | `0.60390` | `0.83084` | `1.13352` | `0.62552` | `0.25` | `FAIL` |
| `anti_dc_v6_elite_tight` | `17` | `l2_logit_stacker_probs_only` | `0.63053` | `0.60577` | `0.82900` | `1.12998` | `0.62818` | `0.35` | `FAIL` |
| `anti_dc_v6_elite_tight` | `17` | `ordinal_logit_meta_stacker` | `0.62838` | `0.60323` | `0.82966` | `1.13495` | `0.62660` | `0.50` | `FAIL` |
| `anti_dc_v6_elite_tight` | `17` | `venue_gated_logit_stacker` | `0.63053` | `0.60577` | `0.82900` | `1.12998` | `0.62818` | `0.35` | `FAIL` |
| `anti_dc_v6_elite_tight` | `17` | `hybrid_caruana_venue_gated_50_50` | `0.63066` | `0.60590` | `0.83060` | `1.12731` | `0.62723` | `0.00` | `PASS` |
| `anti_dc_v6_elite_tight` | `17` | `tri_meta_calibrated_blend` | `0.63024` | `0.60548` | `0.83037` | `1.12799` | `0.62703` | `0.00` | `PASS` |
| `full_quality_v6` | `28` | `caruana_logit_geom_blend` | `0.62986` | `0.60511` | `0.83080` | `1.13360` | `0.62574` | `0.00` | `FAIL` |
| `full_quality_v6` | `28` | `l2_logit_stacker_probs_only` | `0.62669` | `0.60180` | `0.82788` | `1.13213` | `0.62867` | `0.25` | `FAIL` |
| `full_quality_v6` | `28` | `ordinal_logit_meta_stacker` | `0.62751` | `0.60256` | `0.82780` | `1.13627` | `0.62700` | `0.00` | `FAIL` |
| `full_quality_v6` | `28` | `venue_gated_logit_stacker` | `0.62619` | `0.60127` | `0.82799` | `1.13212` | `0.62887` | `0.50` | `FAIL` |
| `full_quality_v6` | `28` | `hybrid_caruana_venue_gated_50_50` | `0.62844` | `0.60360` | `0.83001` | `1.12899` | `0.62745` | `0.35` | `FAIL` |
| `full_quality_v6` | `28` | `tri_meta_calibrated_blend` | `0.62986` | `0.60527` | `0.83011` | `1.13079` | `0.62776` | `0.00` | `FAIL` |

- **Venue-Gated Shrinkage & Tri-Meta Proof**: `fold_chosen_c_venue_vg_primary_pool = [0.0, 0.0, 0.0, 0.0, 0.0]` (`C_venue=0.0` in 24/25 pool-folds, proving global L2 dominates 60-param venue gating on 1,781 rows); mean Tri-Meta SLSQP weights = `(0.4949 Caruana, 0.5051 Venue-Gated, 0.0000 Ordinal)`.

#### Session 11 Final Ensembles, Gate 11 & Cross-Session Comparison (`gate_passed=True`)

| Variant | Pool / Strategy | Mean 298 | Std | P10 298 | L1 AUC | Cal LL | L2 Mean 298 | Test Kept % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **S11 Primary (`k=1.04`)** | `anti_dc_v6_elite_tight/tri_meta_calibrated_blend` | `0.62970` | `0.0191` | `0.60471` | `0.83037` | `1.12799` | `0.62692` | `58.22%` (347/596) |
| **S11 Hedge (`k=1.08`)** | `anti_dc_v6_plus_clean_s2/venue_gated_logit_stacker` | `0.62637` | `0.0196` | `0.60136` | `0.82783` | `1.13289` | `0.62542` | `56.88%` (339/596) |
| S10 Hedge (`0.66528` LB) | `anti_dc_v5_plus_v2_anchors/l2_logit_stacker_probs_only` | `0.62928` | `0.0192` | `0.60397` | `0.82913` | `1.12959` | `0.62470` | `55.87%` |
| S10 Primary (`0.66370` LB) | `anti_dc_v5_plus_v2_anchors/caruana_logit_geom_blend` | `0.63114` | `0.0191` | `0.60604` | `0.83028` | `1.13243` | `0.62578` | `57.72%` |
| S9 Primary (`0.65492` LB) | `anti_dc_11/hybrid_caruana_logit_50_50` | `0.62605` | `0.0194` | `0.60113` | `0.82411` | `1.13781` | `0.62335` | `58.39%` |
| S8 Hedge (`0.65108` LB) | `-/l2_logit_stacker` | `0.62493` | `0.0196` | `0.59912` | `0.82507` | `1.14842` | `0.62238` | `57.89%` |

- **Empirical Gate 11**: `PASS` (`L1=0.62970 >= 0.6295`, `CalLL=1.12799 <= 1.1290`, `L2=0.62692 >= 0.6265`, `CAV DNN max rank=#63 <= 65`).
- **Test-Only Prior Alignment (`alpha*=0.00`)**: `delta_oof=0.0`, `delta_global=-0.06173`, `Aligned Test Mean P(worth)=59.98%` vs. `Expected (v,y)=59.98%` (`residual=0.00e+00pp`, `max_venue_drift=1.59pp`).
- **Forensic Bounds**: `non_paper_header=0/16`, `lpnmr=94.59%`, `Hedge delta_below_primary=-1.34pp`, `Primary-Hedge Spearman(Test mu)=0.99735`.

#### CAV DNN Verification Monitor (`7` IDs: S8 Primary -> S9 Primary -> S10 Primary -> S11 Primary / S11 Hedge)

| Paper ID | S8 Primary Rank | S9 Primary Rank | S10 Primary Rank | S11 Primary Rank (Prio) | S11 Hedge Rank (Prio) |
|---:|---:|---:|---:|---:|---:|
| `1648` | `#24` | `#10` | `#12` | `#10` (`9.199`) | `#12` (`9.202`) |
| `1627` | `#37` | `#13` | `#15` | `#15` (`8.923`) | `#17` (`8.952`) |
| `1710` | `#29` | `#16` | `#19` | `#18` (`8.724`) | `#16` (`9.049`) |
| `1837` | `#26` | `#17` | `#37` | `#21` (`8.543`) | `#11` (`9.235`) |
| `1747` | `#39` | `#20` | `#36` | `#27` (`8.385`) | `#24` (`8.688`) |
| `1925` | `#63` | `#46` | `#54` | `#48` (`7.451`) | `#44` (`7.768`) |
| `751` | `#80` | `#62` | `#64` | `#63` (`6.444`) | `#62` (`6.735`) |

#### Per-Venue Shrinkage Ablation (`alpha* = 0.00`)

| Alpha | Stable OOF | Within Tol | Max Venue Drift (pp) | Mean Abs Drift (pp) | OOF Sim Mean 298 |
|---:|---|---|---:|---:|---:|
| `0.00` | `True` | `True` | `1.59pp` | `1.12pp` | `0.63459` |
| `0.25` | `True` | `True` | `1.20pp` | `0.84pp` | `0.63443` |
| `0.35` | `True` | `True` | `1.04pp` | `0.72pp` | `0.63437` |
| `0.50` | `True` | `True` | `0.80pp` | `0.56pp` | `0.63422` |

#### Session 11 Per-Venue Prior Alignment Audit (`prior_shift_audit.csv`)

| Venue | N OOF | OOF True % | Expected Test (v,y) % | OOF Pred % | Aligned Test Pred % | OOF Kept % | Test Kept % |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cav` | `657` | `54.34%` | `53.56%` | `52.66%` | `55.15%` | `46.27%` | `51.13%` |
| `kr` | `404` | `71.78%` | `73.19%` | `71.37%` | `71.85%` | `77.23%` | `80.13%` |
| `lics` | `604` | `52.32%` | `51.95%` | `51.48%` | `51.02%` | `43.38%` | `41.71%` |
| `lpnmr` | `116` | `81.90%` | `85.11%` | `81.86%` | `85.72%` | `87.93%` | `94.59%` |
| `ALL` | `1781` | `59.40%` | `59.98%` | `58.41%` | `59.98%` | `55.03%` | `58.22%` |

#### Session 11 Deliverables & Reproducibility Commands

| Deliverable | Relative Location | Status / Checksum |
|---|---|---|
| Primary Submission (S11 Live) | `submissions/submission.csv` | `ready` (`sha256:fe0dd80feb77931b83b03634022f40911d931aaa4e55ceba66843e141f33d502`) |
| Hedge Submission (S11 Live) | `submissions/submission_hedge.csv` | `ready` (`sha256:d2f66d65a860bdeca12876fd1b1b0646f7e70853c6f01a3f8f1dbd574f7fb043`) |
| Archived S2..S10 Submissions | `submissions/archive/session{2,4,6,8,9,10}_*.csv` | `ready` |
| Session 11 Audit Workbook (5 Tabs) | `reports/tables/session11_cross_encoder_and_venue_meta_audit.xlsx` | `ready` |
| Session 11 Figures (2x 300-DPI PNG) | `reports/figures/fig{1,2}_session11_*.png` | `ready` |
| Final Academic Report (Markdown + PDF) | `reports/REPORT.md`, `reports/REPORT.pdf` | `ready` |

```powershell
# Offline evaluation / verification from cached Session 11 artifacts (Laptop CPU or PC)
uv run python main.py --mode evaluate --config configs/session11.yaml --profile laptop --seed 42

# Regenerate Session 11 figures, 5-tab Excel workbook, PDF report, and docs
uv run python main.py --mode report --config configs/session11.yaml --profile auto --seed 42
```

### Method-5 / Session 12: Open-Weight Local LLM QLoRA, Frozen 4B Probing & 3-Axis Pareto Breakthrough

- **Branch & Hygiene (`method-5`)**: Preserves 100% of Method-4 (`artifacts/session{1..11}/`, `submissions/archive/session{2..11}_*.csv`), stores open-weight LLMs externally at `../llmmodels` (outside Git), and keeps zero `hf_` tokens in version control.

#### Session 12 Open-Weight LLM Models & Diagnostic Guards (WP1–WP2)

| Model | Repo / Source | Status | Wall (s) | Peak VRAM (MB) | L1 Mean 298 | L1 AUC | Cal LL | L2 Mean 298 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `llm_nemotron_rerank_1b_v2` | `nvidia/llama-nemotron-rerank-1b-v2` | `COMPLETED` | `10346.05` | `4675.57` | `0.61232` | `0.80458` | `1.19719` | `0.61543` |
| `llm_nemotron_rerank_1b_v2_venue_rag` | `nvidia/llama-nemotron-rerank-1b-v2` | `ABORTED_FOLD0_GUARD` | `—` | `—` | `—` | `0.72646` | `—` | `—` |
| `llm_qwen3_reranker_4b_qlora` | `Qwen/Qwen3-Reranker-4B` | `ABORTED_FOLD0_GUARD` | `—` | `—` | `—` | `0.71450` | `—` | `—` |
| `llm_gemma4_e4b_qlora` | `-` | `NOT_RUN` | `—` | `—` | `—` | `—` | `—` | `—` |
| `llm_qwen3_reranker_4b_probe` | `Qwen/Qwen3-Reranker-4B` | `COMPLETED` | `394.10` | `8772.74` | `0.58271` | `0.73050` | `1.32688` | `0.58339` |
| `llm_qwen3_4b_instruct_probe` | `Qwen/Qwen3-4B-Instruct-2507` | `COMPLETED` | `397.17` | `8775.42` | `0.57783` | `0.72644` | `1.33964` | `0.57577` |
| `lgbm_v7_llm4b_fusion` | `Qwen/Qwen3-Reranker-4B + Qwen/Qwen3-4B-Instruct-2507` | `COMPLETED` | `45.00` | `0.00` | `0.59363` | `0.75407` | `1.27474` | `0.59298` |

#### Session 12 24-Cell Nested Meta-CV, Strict 3-Axis Dominance & Live Policy

- **Gate M5-12 (`PASS`=True)**: Admitted `20` models (`rejected=6`), `strict_nested_calibration=True`, `inner_oof_temp_used=True`, `delta_oof=0.0`, `alpha*=0.35` (`delta_global=-0.08327`, `max_venue_drift=1.01pp`).
- **M5-S12 Primary (`m5_llm_full_clean` / `venue_gated_logit_stacker`, `kappa=1.04`)**: `L1 Mean 298=0.63192`, `P10=0.60708`, `AUC=0.83275` (`lics=0.7604, cav=0.7913, kr=0.8503, lpnmr=0.9116`), `Spearman=0.67202`, `CalLL=1.12618`, `L2=0.62767`, `TestKept=57.72% (344/596)` (`non_paper_header=0/16`). Strictly dominates Method-4 S11 Primary (`0.62970 / 1.12799 / 0.62692`) & S10 Primary/Hedge on all 3 axes (`L1`, `CalLL`, `L2`).
- **M5-S12 Hedge (`m5_llm_plus_s10_elite` / `caruana_logit_geom_blend`, `kappa=1.10`, `alpha*=0.00`)**: `L1 Mean 298=0.62833`, `AUC=0.83229`, `CalLL=1.13067`, `L2=0.62333`, `TestKept=55.87% (333/596)` (`-1.85pp` below Primary), `Primary-Hedge Spearman(Test mu)=0.99563`.
- **CAV DNN 7 Monitor Max Rank**: `#62` (`<= 65`, passed=`True`).

#### Method-5 / Session 12 Deliverables & Reproducibility Commands

| Deliverable | Relative Location | Status / Checksum |
|---|---|---|
| Primary Submission (M5-S12 Live) | `submissions/submission.csv` | `ready` (`sha256:fe0dd80feb77931b83b03634022f40911d931aaa4e55ceba66843e141f33d502`) |
| Hedge Submission (M5-S12 Live) | `submissions/submission_hedge.csv` | `ready` (`sha256:d2f66d65a860bdeca12876fd1b1b0646f7e70853c6f01a3f8f1dbd574f7fb043`) |
| Archived Method-4 (S2..S11) | `submissions/archive/session{2,4,6,8,9,10,11}_*.csv` | `ready` |
| M5-S12 Audit Workbook (5 Tabs) | `reports/tables/session12_m5_llm_qlora_audit.xlsx` | `ready` |
| M5-S12 Figures (2x 300-DPI PNG) | `reports/figures/fig{1,2}_session12_m5_*.png` | `ready` |
| Final Technical Report (MD + PDF) | `reports/REPORT.md`, `reports/REPORT.pdf` | `ready` |

```powershell
# Offline evaluation / verification from cached M5-S12 artifacts (Laptop CPU or PC)
uv run python main.py --mode evaluate --config configs/session12_m5.yaml --profile laptop --seed 42

# Regenerate M5-S12 figures, 5-tab Excel workbook, PDF report, and docs
uv run python main.py --mode report --config configs/session12_m5.yaml --profile auto --seed 42
```

### Method-5 / Session 12.5: Vector Calibration (`vector_temp_bias`) + Prob-Derived Theorem-2 Upgrade (0 GPU Hours)

- **Calibration & Selection (`decoupled=False`, `use_theorem2_selection=True`)**: `calibration_mode=vector_temp_bias`, `T=0.97211`, `bias_l2=0.02`, `|ExpQ - ActQ|` at `kept=100%` reduced from `0.00342` (S12 Raw) to **`0.00185`** (`< 0.0025`).
- **Gate M5-12.5 (`PASS`=True, `upgraded_submissions=True`)**: `SelScore=0.85608` vs S12 Raw `0.85513` (`+0.00095`).
- **M5-S12.5 Primary (`m5_llm_full_clean` / `l2_logit_stacker_probs_only`, `k=1.055`, `a*=0.00`)**: `L1=0.63271`, `P10=0.60755`, `AUC=0.83283`, `CalLL=1.12579`, `L2=0.62724`, `TestKept=57.38% (342/596)`, `CAV DNN max rank=#63` (`<= 65`).
- **M5-S12.5 Hedge (`m5_llm_full_clean` / `hybrid_caruana_l2_logit_50_50`, `mu_prefix`, `k=1.095`, `a*=0.25`)**: `L1=0.62960`, `P10=0.60442`, `AUC=0.83360`, `CalLL=1.12302`, `L2=0.62490`, `TestKept=55.70% (332/596)` (`-1.68pp`).
- **M5-S12.5 Live Checksums**: `submissions/submission.csv` (`sha256:fe0dd80feb77931b83b03634022f40911d931aaa4e55ceba66843e141f33d502`), `submissions/submission_hedge.csv` (`sha256:d2f66d65a860bdeca12876fd1b1b0646f7e70853c6f01a3f8f1dbd574f7fb043`); immutable S12 Raw archives preserved at `submissions/archive/session12_m5_raw_{primary,hedge}.csv`.

```powershell
# Offline CPU evaluation / SHA-256 verification for Method-5 / Session 12.5 (no ../llmmodels/ required)
uv run python main.py --mode evaluate --config configs/session12_5_m5.yaml --profile laptop --seed 42
```

### Method-5 / Session 13: CausalLM Vocab-Logit Ranker Fix (`lm_head` + Left-Padding + Few-Shot Analogy v5)

- **4-Bug CausalLM Fix**: Preserved `AutoModelForCausalLM`'s pre-trained `lm_head` (`[:, -1, :]` via `logits_to_keep=1`), enforced `padding_side='left'`, added fold-local `fewshot_analogy_v5` (global persona + Top-3 L5 / Top-3 L1 cosine similarity + dup/self exclusion), Full 7-module LoRA, and `use_theorem2_selection=False` (`mu_prefix`) with `alpha* >= 0.25`.

| Model | Repo / Source | Status | Zero-Shot AUC | L1 Mean 298 | L1 AUC | Cal LL | L2 Mean 298 |
|---|---|---|---:|---:|---:|---:|---:|
| `llm_qwen3_4b_instruct_vocab_v2` | `Qwen/Qwen3-4B-Instruct-2507` | `COMPLETED` | `0.68518` | `0.61411` | `0.80036` | `1.19812` | `0.61400` |
| `llm_qwen3_reranker_4b_vocab_v2` | `Qwen/Qwen3-Reranker-4B` | `ABORTED_FOLD0_GUARD` | `0.63868` | `—` | `—` | `—` | `—` |
| `llm_qwen3_reranker_8b_qlora_v2` | `Qwen/Qwen3-Reranker-8B` | `SKIPPED_4B_BELOW_0815` | `—` | `—` | `—` | `—` | `—` |
| `llm_nemotron_rerank_1b_v2_2seed` | `nvidia/llama-nemotron-rerank-1b-v2` | `COMPLETED` | `—` | `0.61525` | `0.80766` | `1.18641` | `0.61848` |
| `llm_nemotron_rerank_1b_v2` | `nvidia/llama-nemotron-rerank-1b-v2` | `COMPLETED` | `—` | `0.61232` | `0.80458` | `1.19719` | `0.61543` |

- **Gate M5-13 (`PASS`=False, `calibration_mode=vector_temp_bias`)**: Admitted `21` models, `use_theorem2_selection=False`, `alpha*=0.50`, `max_venue_drift=0.73pp`.
- **M5-S13 Primary (`m5_s13_llm_plus_s10_clean` / `hybrid_caruana_l2_logit_50_50`, `k=1.100`)**: `L1=0.62771`, `P10=0.60271`, `AUC=0.83333` (`lics=0.7603, cav=0.7937, kr=0.8495, lpnmr=0.9018`), `CalLL=1.12198`, `L2=0.62540`, `TestKept=56.04% (334/596)`, `CAV DNN max rank=#60`.
- **M5-S13 Hedge (`m5_s13_llm_plus_s10_plus_v6res` / `l2_logit_stacker_probs_only`, `k=1.120`, `a*=0.25`)**: `L1=0.62787`, `P10=0.60230`, `AUC=0.83286`, `CalLL=1.12461`, `L2=0.62485`, `TestKept=54.53% (325/596)` (`-1.51pp`).
- **M5-S13 Live Checksums**: `submissions/submission.csv` (`sha256:fe0dd80feb77931b83b03634022f40911d931aaa4e55ceba66843e141f33d502`), `submissions/submission_hedge.csv` (`sha256:d2f66d65a860bdeca12876fd1b1b0646f7e70853c6f01a3f8f1dbd574f7fb043`); immutable S12.5 archives preserved at `submissions/archive/session12_5_{primary_066117,hedge_066293}.csv`.

```powershell
# Offline CPU evaluation / SHA-256 verification for Method-5 / Session 13 (no ../llmmodels/ required)
uv run python main.py --mode evaluate --config configs/session13_m5.yaml --profile laptop --seed 42
```

### Session 1 Artifact Inventory

| Artifact | Relative Location | Status |
|---|---|---|
| Dense Feature Matrix (Train / Test) | `artifacts/session1/X_train_dense.parquet`, `X_test_dense.parquet` | `ready` |
| Text Sparse Matrix (Train / Test) | `artifacts/session1/X_train_sparse.npz`, `X_test_sparse.npz` | `ready` |
| Combined Sparse+Dense Matrix | `artifacts/session1/X_train_combined_sparse.npz`, `X_test_combined_sparse.npz` | `ready` |
| Cleaned Datasets & DOI Forensics | `artifacts/session1/{train,test}_clean.parquet`, `doi_forensics_*.parquet` | `ready` |
| Ablation & Layer 2 CSVs | `artifacts/session1/ablation_results.csv`, `layer2_eval_results.csv` | `ready` |
| Feature Inventory & Manifest | `artifacts/session1/feature_inventory.csv`, `feature_manifest.json` | `ready` |
| Session 1 Summary & Metadata | `artifacts/session1/session1_summary.json`, `metadata.json` | `ready` |
| Session 1 Audit Workbook | `reports/tables/session1_eda_and_feature_audit.xlsx` | `ready` |

- **Pipeline Status**: Method-5 / Session 13 submissions & final report ready.
- **Pipeline Wall Time / Peak RSS**: `103.68s` / `926.7 MB`
<!-- AUTO:RESULTS:END -->
