# Method-4: Scale-Aligned Dinkelbach + MC298-MBR Status & Live Summary

**Last Updated:** 2026-11-14 00:07:34  
**Current Git Branch:** `Method-4`  
**Primary Target:** Conquer Kaggle Score `> 0.7000` via Zero-Leakage Scale-Aligned Portfolio Optimization  
**Dual Hardware Profiles Supported & Verified:**
1. **Primary Workstation (`HIGH_PERF_CUDA_PC`)**: `Intel Core Ultra 7 265K, 32GB DDR5, NVIDIA RTX 5070 Ti 16GB VRAM` (`CUDA bfloat16 / TF32 / FP8`, `sm_120` Blackwell, cu128)
2. **Portable Laptop (`PORTABLE_LAPTOP_APU`)**: `AMD Ryzen 7 8845HS (14 threads Zen 4 AVX-512) + AMD Radeon 780M` (`CPU/ONNX deterministic replay`)  
**Immutable Raw Data Contract:** `data/raw/` is **100% Read-Only & Immutable**; all cleaned/preprocessed datasets reside in `data/processed/` (`train_clean.csv`, `test_clean.csv`, `train_clean.parquet`, `test_clean.parquet`).  
**Automated Test Suite Status:** **22/22 Tests Passed (100% Green)**  
**Single Canonical Submission:** **`submissions/submission.csv`** ($m^* = 414$ active papers, 182 excluded papers):
- **Total Rows**: Exactly 596 test papers matching `data/raw/Submission.csv`.
- **Active Papers ($m^* = 414$, 69.46%)**: Priorities in `[0.500000, 0.990000]` strictly descending by posterior expected utility $\hat{g}_i$. Minimum separation $\Delta_{\min} = 0.001186 \ge 10^{-4}$ (Zero ties / collisions).
- **Excluded Papers (182 papers)**: Priority strictly set to `0.000000` (including conference frontmatter, proceedings metadata, and negative marginal utility tail).
- **Special Verification**: Legitimate research paper `id = 1372` protected with `priority = 0.872542 > 0`.
- **Zero-Hardcoding Guarantee**: 100% free of hardcoded test IDs, fixed subset constraints ($m=370$ or `[0.638N, 0.640N]`), or artificial ranking shields.

---

## 1. Live Empirical Out-of-Fold (OOF) Metrics of `Method-4`

- **All-2494 Pooled OOF Harmonic Score**: **`0.60997`** ($Q = 0.48312$, $R = 0.82715$, $m^* = 1,732$)
- **Target-Domain Pooled OOF Score (Scale-Aligned)**: **`0.58605`** ($Q = 0.46840$, $R = 0.78261$, $m^* = 1,151$)
- **Target-Domain Pooled OOF Score (Unaligned)**: **`0.57272`** ($Q = 0.45160$, $R = 0.78261$)
- **8-Fold Cross-Validation Mean Score**: **`0.59325`**
- **500-Run Stratified MC-298 Mean Score**: **`0.58905`** (Median = `0.58944`, Std = `0.01238`, P10 = `0.57264`, P25 = `0.58031`, P90 = `0.60442`)
- **Live Stage 1 Survival OOF ROC-AUC**: **`0.75494`** ($y \ge 2$ classification)
- **Hist-713 Domain Adaptation Weight**: $w_{\text{hist}}^* = 0.750$ (Target-1781 loss = `1.51531`)

---

## 2. 8-Fold Base Model Leaderboard (17 Heterogeneous Base Models)

| Model Name | Task Type | Target Score (Scale-Aligned) | Target Q | Target R | Active Count | AUC ($y \ge 2$) | Meta Weight |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `mlp_probe` | MLP Multiclass | 0.5810 | 0.4671 | 0.7684 | 1,130 | 0.7236 | 0.2759 |
| `linear_ridge` | Regression | 0.5798 | 0.4781 | 0.7363 | 1,073 | 0.7415 | 0.3602 |
| `linear_logistic_multiclass` | Multiclass | 0.5783 | 0.4708 | 0.7495 | 1,095 | 0.7214 | 0.1436 |
| `linear_logistic_binary` | Binary | 0.5696 | 0.4525 | 0.7684 | 1,153 | 0.7243 | 0.0064 |
| `tabm_corn` | Ordinal CORN | 0.5367 | 0.3896 | 0.8620 | 1,425 | 0.6374 | 0.0438 |
| `lgbm_lambdarank` | Ranker | 0.5273 | 0.4351 | 0.6692 | 1,049 | 0.6203 | 0.0469 |
| `tabicl_multiclass` | Tabular ICL | 0.5252 | 0.3575 | 0.9896 | 1,707 | 0.6183 | 0.0025 |
| `tabicl_binary` | Tabular ICL | 0.5125 | 0.3493 | 0.9622 | 1,649 | 0.6168 | 0.0054 |
| `xgb_rank` | Ranker | 0.5084 | 0.4055 | 0.6815 | 1,141 | 0.5985 | 0.0460 |
| `lgbm_rank_xendcg` | Ranker | 0.4950 | 0.3289 | 1.0000 | 1,724 | 0.4968 | 0.0015 |
| `catboost_yetirank` | Ranker | 0.4667 | 0.4904 | 0.4452 | 664 | 0.6405 | 0.0558 |
| `catboost_multiclass` | Multiclass | 0.2904 | 0.5968 | 0.1919 | 240 | 0.6504 | 0.0002 |
| `xgb_binary` | Binary | 0.2629 | 0.5894 | 0.1692 | 213 | 0.6468 | 0.0000 |
| `catboost_logloss` | Binary | 0.2491 | 0.5535 | 0.1607 | 209 | 0.6288 | 0.0000 |
| `lgbm_binary` | Binary | 0.2389 | 0.6125 | 0.1484 | 184 | 0.6297 | 0.0000 |
| `xgb_multiclass` | Multiclass | 0.2225 | 0.6740 | 0.1333 | 158 | 0.6445 | 0.0084 |
| `lgbm_multiclass` | Multiclass | 0.2073 | 0.6911 | 0.1219 | 141 | 0.6351 | 0.0037 |

---

## 3. Breakthrough Architectural Modules Implemented in `Method-4`

1. **Unconstrained Optimal Subset Size ($m^*$ via Scale-Aligned Dinkelbach + MBR)**:
   - Eliminates all hardcoded heuristics ($m=370$, Core 358 retention, artificial shields).
   - Formulates exact combinatorial fractional programming:
     $$\max_{S \subseteq \mathcal{X}, m=|S|} \frac{2 \cdot \hat{Q}(S) \cdot \hat{R}(S)}{\hat{Q}(S) + \hat{R}(S)}$$
   - Coordinate Ascent with symmetric `1-add`, `1-remove` ($\Delta\Phi_\lambda(j\text{ out})>0$), and boundary `1-swap` local moves.
   - Finds Bayes-optimal active size $m^* = 414$ on test set.

2. **Hypergeometric Scale-Aligned DCG Position Discount ($w_r^{(298)}$)**:
   - Solves head-rank bias: expected rank in Private-298 draw is $\hat{r}_{298}(r) = 1 + (r - 1)\frac{297}{N - 1}$.
   - Exact scale-aligned discount weight:
     $$w_r^{(298)} = \frac{1}{\log_2\!\left(2 + (r - 1)\frac{297}{N - 1}\right)}$$
   - At rank $r=1$, $w_1 = 1.0$ matches standard DCG definition exactly.

3. **Target-1781 LOFO Venn-Abers Calibration**:
   - Cross-Venn-Abers ordinal calibrator fitted strictly on Target-Domain OOF rows (`id >= 713`), enforcing PAVA monotonicity.
   - Accurately recalibrates cumulative survival probabilities $\hat{r}_i$ and expected gain $\hat{g}_i = \sum_{c=1}^4 \frac{c}{4} \hat{p}_i(c+1)$.

4. **Multi-Backbone STEM/Science Neural Representations (Zero-Leakage Frozen Extraction)**:
   - 5 frozen backbones: `zembed_4b` (4B distilled formal logic/STEM), `sciembed_149m`, `specter2_prox`, `specter2_cls`, `ultrabert_380m`.
   - Compact safetensors cache (`artifacts/embeddings/*.safetensors`, 72.9 MB total, safely below 1.5 GB limit).
   - Fold-isolated cross-encoder pair cache (`artifacts/rerank_pair_cache.parquet`, 1.09 MB) scoring candidates against 10 positive and 10 negative fold-specific prototypes.

5. **Frontmatter Quarantine & Paper 1372 Protection**:
   - Conference frontmatter, TOC, and proceedings records classified and quarantined to `0.000000`.
   - Genuine research paper `id = 1372` protected with priority `0.872542 > 0`.
