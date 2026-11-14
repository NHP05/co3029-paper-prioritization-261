# Method 4 (Level 3): Scale-Aligned Dinkelbach + MC298-MBR & 31-Model Multi-Modal Stacker
## Signal Breakthrough, Dynamic k-NN Reranking, Hierarchical Venue×Embedding Probes, 60-Feature High-SNR Distillation & LOO Hat-Matrix Calibration

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Branch Method-4](https://img.shields.io/badge/git%20branch-Method--4-brightgreen.svg)]()
[![Validation Gates](https://img.shields.io/badge/43%2F43%20Tests-PASSED-success.svg)]()
[![Base Models](https://img.shields.io/badge/31%2F31%20Base%20Models-ACTIVE-blueviolet.svg)]()

Unified **`Method-4 Level 3 Refactor`** for the **CO3029 Data Mining Paper Prioritization Challenge**:
> *"Your task is to build a method that recommends what researchers should read next by assigning a priority to every paper in the test collection."*

---

## 1. System Architecture (`Method-4` Level 3)

The system enforces **100% Read-Only & Immutability on `data/raw/`**, writes cleaned records into `data/processed/`, and executes a 100% zero-leakage, 8-fold Target-Domain Cross-Validation pipeline across **31 heterogeneous base models** (`skipped_models: {}`):

```mermaid
flowchart TD
    subgraph Immutable Raw & Processed Data Layer
        A["data/raw/train.csv & Test.csv (100% READ-ONLY)"] --> B["RTFCleaner & Preprocessor (Unicode, Venue Normalization, Author Canonicalization)"]
        B --> C["data/processed/train_clean.parquet & test_clean.parquet"]
        C --> D["Scholarly Enrichment (Strict <= 2025 Temporal Isolation)"]
    end

    subgraph Level 3 Signal Engineering (M2-M5, Strictly Inside Each Fold)
        D --> G1["8 Frozen Neural Embedding Views (qwen3_instr, qwen3_doc, pplx_4b, zembed_4b, sciembed_149m, specter2_prox, specter2_cls, ultrabert_380m)"]
        D --> G2["M3: Dynamic Per-Candidate k-NN Anchors Cross-Encoder (Top-5 Elite Pos + Top-5 Hard Neg via zerank-2 & Qwen3-Reranker-4B, 14,256 Cached Pairs)"]
        D --> G3["M2: Author Entity Resolution, Venue-Prior Bayesian LOO Target Encoding, 2-Hop Co-Author Graph & Author-Topic Affinity"]
        D --> G4["M4: Hierarchical Venue x Embedding Interaction Hyperplanes [Z, I(v=cav)Z, I(v=lics)Z, I(v=kr)Z, I(v=lpnmr)Z] (520 Full Features)"]
        G1 & G2 & G3 & G4 --> G5["M5: High-SNR Feature Distiller (520 -> 60 Canonical Domain Features Across 6 Semantic Families)"]
    end

    subgraph 31 Heterogeneous Base Models & Hybrid MC-298 Meta-Stacker
        G5 --> H1["Tree & TabPFN Models (60 High-SNR Features): LightGBM (5), CatBoost (4), XGBoost (4), TabPFN v2 (2)"]
        G4 --> H2["Linear & Tabular ICL Models (520 Features): Linear/Ridge/RBF-LOO/MLP Probes (6), TabICLv2 (2), TabM-CORN (1)"]
        G1 & G5 --> H3["Multi-Modal RBF Kernel Models (7): Concat-8 RBF, Target-Multimodal RBF+Tab60, Qwen3-Instr/Doc, PPLX-4B, ZEmbed-4B, Calibrated SVC (Exact LOO Hat-Matrix Calibration)"]
        H1 & H2 & H3 --> H4["Convex Non-Negative Simplex Meta-Stacker (Strictly Target-1781 LOFO OOF, Active Support Hybrid MC-298)"]
    end

    subgraph Target-1781 LOFO Calibration & Scale-Aligned Dinkelbach + MC298-MBR
        H4 --> I1["Cross-Venn-Abers Hybrid Calibration (smooth_alpha=0.70, PAVA Monotonicity on Target-1781 OOF)"]
        I1 --> J1["Scale-Aligned Dinkelbach Solver (Hypergeometric Position Weights w_r^298)"]
        J1 --> J2["MC298-MBR Solver (B=500 Posterior Label Scenarios)"]
        J2 --> K1["submissions/submission.csv (m* = 388 Active, 208 Excluded, min gap = 0.001266 >= 1e-4)"]
    end
```

---

## 2. Level 3 Milestones & TabPFN CUDA OOM Resolution (M1)

### 2.1. M1 Technical Audit: TabPFN v2 CUDA OOM (`38.63 GiB`) & Gated Fallback Resolution
1. **Why `TabPFN-2.5 gated/unauthenticated; falling back to ungated ModelVersion.V2` Appears:**
   - `PriorLabs/tabpfn_2_5` weights on HuggingFace Hub are gated behind an interactive license token, whereas `ModelVersion.V2` (`tabpfn-v2-classifier.ckpt`) is completely ungated and cached locally. Our `_build_tabpfn_classifier` wrapper in `src/models/tabular_dl_trainers.py` automatically detects the absence of a gated HF token and falls back cleanly to `ModelVersion.V2`. This is a normal `[INFO]` diagnostic, not a failure.
2. **Why `CUDA out of memory. Tried to allocate 38.63 GiB` Occurred Previously & How It Was Fixed:**
   - Passing all 2,182 test/val rows in a single unbatched forward pass with 256 features caused TabPFN's self-attention tensor across `(n_estimators=8, N_train + N_test, d)` to request `38.63 GiB` on the 16 GiB RTX 5070 Ti.
   - **Resolution in `src/models/tabular_dl_trainers.py` & `src/features/feature_distillation.py`:**
     - Distilled the input matrix to **60 High-SNR domain features** (`max_features=96` cap, `n_estimators=4`).
     - Implemented `_predict_proba_tabpfn_batched(clf, X_eval, batch_size=128)` with automatic halving down to `batch_size=16` and explicit `reclaim_memory()` (`gc.collect()` + `torch.cuda.empty_cache()`) between folds.
     - **Result:** Both `tabpfn_binary` (`0.59064`) and `tabpfn_multiclass` (`0.59556`) execute 100% on CUDA (`skipped_models: {}`, **31/31 base models active**).

---

## 3. Empirical Performance & 5-Milestone Ablation Progression

### 3.1. Headline Out-of-Fold Metrics (`Method-4` Level 3)
- **All-Train Pooled OOF Score (`N = 2,494`):** **`0.62339`** ($Q = 0.49464, R = 0.84276$)
- **Target-Domain Pooled OOF Score (`N = 1,781`, Scale-Aligned):** **`0.60004`** ($Q = 0.48909, R = 0.77609, m^* = 1,101$)
- **1,000-Run Stratified MC-298 Mean Score:** **`0.60291`** ($\pm 0.01190$, Median = **`0.60259`**, P90 = **`0.61829`**)
- **Stage 1 Survival OOF ROC-AUC ($y \ge 2$, All-2494):** **`0.78481`** (Target-1781 Calibrated = **`0.77550`**)
- **Active Base Models:** **`31 / 31`** (`skipped_models: {}`, Nested $w_{\text{hist}}^* = 1.000$)

### 3.2. Level 3 5-Milestone Ablation Table (`reports/tables/ablation_table.csv`)

| Milestone / Step | Features | Target-1781 AUC ($y \ge 2$) | Target-1781 WCRC | MC-298 Mean | MC-298 P90 | Active $m^*$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **M1:** `M1_tabpfn_safe_baseline_geometry_domain` | 23 | `0.74292` | `0.58645` | `0.58992` | `0.60407` | 1,178 |
| **M2:** `M2_plus_author_entity_venue_eb_graph` | 37 | `0.74845` | `0.59011` | `0.59372` | `0.60751` | 1,192 |
| **M3:** `M3_plus_dynamic_knn_cross_encoder` | 48 | `0.74862` | `0.59008` | `0.59357` | `0.60748` | 1,176 |
| **M4:** `M4_plus_hierarchical_venue_x_emb_probes` | 60 | `0.75858` | `0.59039` | `0.59352` | `0.60869` | 1,155 |
| **M5:** `M5_distilled_60_calibrated_31model_stack` | 60 / 520 | **`0.77550`** | **`0.60004`** | **`0.60291`** | **`0.61829`** | 1,101 |

### 3.3. Top Base Models on Target-1781 OOF (`reports/tables/base_model_summary.csv`)

| Rank | Base Model | Family | Target-1781 WCRC (Aligned) | Target $Q$ | Target $R$ | Target AUC ($y \ge 2$) | Mean Meta Weight |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | `tab_ridge_target` | Linear Probe (520 feat) | **`0.60444`** | `0.50344` | `0.75614` | `0.75571` | `0.18008` |
| 2 | `linear_ridge` | Linear Probe (520 feat) | **`0.60141`** | `0.49966` | `0.75520` | `0.75483` | `0.11514` |
| 3 | `tabicl_multiclass` | TabICLv2 (520 feat) | **`0.59934`** | `0.48672` | `0.77977` | `0.77507` | `0.07746` |
| 4 | `krr_qwen3_instr_rbf` | Kernel MultiModal (LOO) | **`0.59864`** | `0.47942` | `0.79679` | `0.77186` | `0.25333` |
| 5 | `krr_concat8_rbf_tgt` | Kernel MultiModal + Tab60 | **`0.59695`** | `0.48284` | `0.78166` | **`0.77578`** | `0.02305` |
| 6 | `tabpfn_multiclass` | TabPFN v2 (60 Distilled) | **`0.59556`** | `0.49365` | `0.75047` | `0.75253` | `0.05087` |
| 7 | `tab_krr_rbf` | Tabular RBF (LOO, 520 feat) | **`0.59332`** | `0.47065` | `0.80246` | `0.75969` | `0.02516` |
| 8 | `krr_concat8_rbf_w` | Kernel MultiModal (LOO) | **`0.59192`** | `0.47844` | `0.77599` | `0.77349` | `0.02522` |

---

## 4. Final Submission Diagnostics (`submissions/submission.csv`)

- **Total Rows:** `596` (`0` NaNs, `100%` ID alignment with `data/raw/Submission.csv`)
- **Active Recommended Papers ($p > 0$):** **`388 / 596`** (`65.10%`, priority range `[0.500000, 0.990000]`, uniform spacing `min_gap = 0.001266 >= 1e-4`)
- **Excluded Papers ($p = 0.0$):** **`208 / 596`** (including all `16 / 16` structural frontmatter records quarantined at `0.00000000`; genuine paper `id=1372` preserved at `0.819070 > 0.50`)

### 4.1. Active Selection Breakdown by Target Venue (`Test-596`)

| Venue | Total Papers | Active ($p > 0$) | Active Rate | Frontmatter Quarantined | Mean Active Priority |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`lpnmr`** | 37 | **36** | `97.30%` | 0 | `0.86170` |
| **`kr`** | 151 | **131** | `86.75%` | 7 | `0.81245` |
| **`lics`** | 187 | **102** | `54.55%` | 0 | `0.65252` |
| **`cav`** | 221 | **119** | `53.85%` | 9 | `0.71471` |
| **Total** | **596** | **388** | **`65.10%`** | **16** | **`0.74499`** |

### 4.2. Top-15 Highest-Priority Papers in `submissions/submission.csv`

| Rank | Paper ID | Venue | Year | Priority | Title |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `1343` | `LPNMR` | 2022 | `0.990000` | *xASP: An Explanation Generation System for Answer Set Programming.* |
| 2 | `1626` | `CAV` | 2023 | `0.988734` | *The Vehicle Tutorial: Neural Network Verification with Vehicle.* |
| 3 | `1700` | `CAV` | 2022 | `0.987468` | *Neural Network Robustness as a Verification Property: A Principled Case Study.* |
| 4 | `1877` | `CAV` | 2020 | `0.986202` | *An Abstraction-Based Framework for Neural Network Verification.* |
| 5 | `1143` | `KR` | 2018 | `0.984935` | *Omission-Based Abstraction for Answer Set Programs.* |
| 6 | `979` | `KR` | 2020 | `0.983669` | *Explainable Planning Using Answer Set Programming.* |
| 7 | `3035` | `LICS` | 2016 | `0.982403` | *Unifying Logical and Statistical AI.* |
| 8 | `1083` | `KR` | 2018 | `0.981137` | *Knowledge-Based Transfer Learning Explanation.* |
| 9 | `1747` | `CAV` | 2022 | `0.979871` | *VPN: Verification of Poisoning in Neural Networks.* |
| 10 | `1006` | `KR` | 2019 | `0.978605` | *Local vs. Global Interpretability of Machine Learning Models in Type 2 Diabetes Mellitus Screening.* |
| 11 | `1627` | `CAV` | 2023 | `0.977338` | *Supporting Standardization of Neural Networks Verification with VNNLIB and CoCoNet.* |
| 12 | `1082` | `KR` | 2018 | `0.976072` | *A General Approach to Reasoning with Probabilities - Extended Abstract.* |
| 13 | `1305` | `LPNMR` | 2022 | `0.974806` | *Statistical Statements in Probabilistic Logic Programming.* |
| 14 | `1920` | `CAV` | 2020 | `0.973540` | *Verification of Deep Convolutional Neural Networks Using ImageStars.* |
| 15 | `989` | `KR` | 2020 | `0.972274` | *Neuro-Symbolic Probabilistic Argumentation Machines.* |

---

## 5. Automated Test Suite (`43/43` Green)

All **43 Automated Tests** in `tests/` pass 100% green:
```text
tests/test_cpu_cache_portability.py (2 passed)
tests/test_cross_encoder_reranker.py (5 passed)
tests/test_distillation_and_calibration.py (10 passed)
tests/test_frontmatter_rules.py (4 passed)
tests/test_hierarchical_probes.py (5 passed)
tests/test_memory_lifecycle.py (3 passed)
tests/test_metric_and_dinkelbach.py (4 passed)
tests/test_raw_immutability.py (3 passed)
tests/test_submission_contract.py (2 passed)
tests/test_zero_hardcoding_ast.py (1 passed)
tests/test_zero_leakage_fold_isolation.py (4 passed)
======================== 43 passed in 21.82s ========================
```

---

## 6. Dual Hardware Optimization & Execution Commands

### Primary Workstation (`Intel Core Ultra 7 265K + RTX 5070 Ti 16GB VRAM`)
```powershell
$env:HF_HOME="C:\.cache\huggingface"; $env:TORCH_HOME="C:\.cache\torch"; $env:UV_CACHE_DIR="C:\.cache\uv"

# 1. Run full end-to-end training and inference
python main.py --mode all --output submissions/submission.csv

# 2. Run inference only (loads cached models and executes Dinkelbach + MBR)
python main.py --mode infer --output submissions/submission.csv

# 3. Run full 43-test suite
python -m pytest -v
```

### Portable Laptop APU (`AMD Ryzen 7 8845HS + Radeon 780M`)
```powershell
python main.py --mode infer --cpu-replay --output submissions/submission.csv
```
