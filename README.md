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
| Profile | `desktop_gpu` |
| OS | `Windows 11` |
| CPU Cores (phys / log) | `20` / `20` |
| RAM (avail / total) | `16.73` / `31.72` GB |
| GPU | `NVIDIA GeForce RTX 5070 Ti (15.89 GB)` |
| Device / `n_jobs` | `cuda` / `16` |
| CatBoost / XGBoost | `GPU` / `cuda` |
| Memory Budget | `11.71 GB` (`float32`) |
| Embedding Runtime | `batch=64`, `dtype=bfloat16`, `offline_cache_first=False` |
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
| Overall (`train+test`) | `3,090` | `79.71%` | `73.75%` | `93.27%` | `88.48%` | `95.13%` | `97.77%` |
| Train (`id >= 713`) | `1,781` | `82.03%` | `72.26%` | `93.26%` | `92.59%` | `95.20%` | `97.70%` |
| Test (`596`) | `596` | `81.88%` | `74.83%` | `95.13%` | `93.96%` | `96.38%` | `98.83%` |

- **Parity Gate**: `PASSED` (`|Train_ge713 - Test| Abs/TLDR = 1.87% <= 3.0%`, `|Train_ge713 - Test| Refs = 1.37%`).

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

- **Pipeline Status**: Session 4 submissions & final report ready.
- **Pipeline Wall Time / Peak RSS**: `103.68s` / `926.7 MB`
<!-- AUTO:RESULTS:END -->
