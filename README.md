# CO3029 Data Mining — Scientific Paper Reading-Priority Ranking

End-to-end, leak-free, **100% non-generative (0-LLM, 0-API)** Data Mining pipeline for ranking academic papers by personalized reading priority under the `HarmonicDCG@298` metric.

---

## Final Competition Results (Public & Private Leaderboard — Rules.txt §5 & §7)

- **Official Final Kaggle Private Standing:** **Rank `#18`** (`▼ 2` from Public `#16`, `89` total submissions, Final Counted Private Score **`0.64226`**).
- **3 Official Selected Submissions on Kaggle:**

| Slot | Session / Pipeline | 0-LLM Reproducible in Clean Repo | Kept / 596 | Public LB | Private LB | Gap (`Pub - Priv`) | Archive / Exact SHA-256 |
|---|---|---|---:|---:|---:|---:|---|
| **Selected #1 (Counted -> Rank `#18`)** | `Session 13 Hedge` (`2-LLM Vocab-Logit`, historical) | No *(local LLMs purged in S18)* | `325` (`54.53%`) | `0.66876` | **`0.64226`** | `+0.02650` | `submissions/archive/session13_hedge_066876.csv` |
| **Selected #2 (0-LLM Hedge)** | **`Session 16 Hedge`** (`DM v9 OpenAlex v4`) | **YES (100% Offline CPU)** | `327` (`54.87%`) | `0.66810` | **`0.63971`** | `+0.02839` | `submissions/archive/session16_hedge_066810.csv` (`91d20d8051e3213c...`) |
| **Selected #3 (0-LLM Primary, Live)** | **`Session 23 LD1`** (`Strict 10F + Expected HDG`) | **YES (100% Offline CPU)** | `332` (`55.70%`) | `0.66842` | **`0.63549`** | `+0.03293` | `submissions/archive/session23_ld1_066842.csv` (`2181ccd4cb25614b...`) |

- **Post-Competition Shake-Up Finding (`41` tracked milestones):** Mean Public `0.65932` vs Mean Private `0.63598` (mean gap `+0.02333`, `std = 0.00725`). Inside the high-scoring tier (`Public >= 0.660`, $n=29$), `Spearman(Public LB, Private LB) = 0.1924`, whereas **`Spearman(CV L2_true_author_group, Private LB) = 0.5760`** (`n=17`, **3.0x stronger** generalization correlation than Public LB).
- **Default Live Output:** `submissions/submission.csv` reproduces **Selected #3 (`S23 LD1`, `0.66842` Pub / `0.63549` Priv)** bit-for-bit (`single_best_submission_only: true`), and `configs/session16_dm.yaml` reproduces **Selected #2 (`S16 Hedge`, `0.66810` Pub / `0.63971` Priv)** bit-for-bit on CPU in `~1.7s`.

---

## 1. Input Files, External Public Data & Pretrained Models (`Rules.txt` §5.1 & §7)

### 1.1 Official Competition Inputs (`data/raw/` — Immutable)
- `data/raw/train.csv` — `2,494` labeled papers (`713` legacy `id < 713` across `iclp`/`kr` + `1,781` target-domain `id >= 713` across `cav`, `kr`, `lics`, `lpnmr`; `Label ∈ {1..5}`, `73` non-paper proceedings headers all labeled `1`).
- `data/raw/Test.csv` — `596` hidden test papers (`cav`, `kr`, `lics`, `lpnmr`, including `16` non-paper proceedings headers).
- `data/raw/Submission.csv` — canonical `596`-row `id,priority` submission template.

### 1.2 Publicly Accessible External Datasets (Symmetric, Unlabeled, Permanently Cached in `data/external/`)
All metadata enrichment queries were executed identically on `train + test` (`3,090` records) using only public bibliographic keys (`DOI`, normalized `title`, `year`, `venue`) — **zero label usage (`delta == 0.0`)** and parity-checked (`|Train_ge713 - Test| <= 3.0pp`):
1. **OpenAlex API** (`https://api.openalex.org`, CC0): abstracts/inverted indexes, OpenAlex author IDs (`author_oa_ids`), institutional affiliations (`institutions`, `country_codes`), research concepts, keywords, FWCI, citation percentiles, referenced-work titles, and biblio page counts (`data/external/scholarly_enrichment.parquet`, `deep_scholarly_v3.parquet`, `deep_scholarly_v4.parquet`, `deep_scholarly_v5_struct.parquet`, `author_profiles.parquet`).
2. **Semantic Scholar Academic Graph API** (`https://api.semanticscholar.org`, ODC-BY) & **Crossref / OpenCitations / arXiv APIs** (public metadata): supplementary abstracts, TLDRs, co-citation links, and arXiv subject categories (`cs.LO`, `cs.AI`, `cs.FL`, `cs.PL`, etc.).
3. **Official Proceedings Tables of Contents** (Springer LNCS / KR Proceedings public TOCs): official session/track section headers (`data/external/dblp_official_tracks_v22.parquet`).

### 1.3 Public Pretrained Non-Generative Models (Open Weights, Commercial-Safe)
- `BAAI/bge-large-en-v1.5` (335M, MIT), `BAAI/bge-m3` (568M, MIT), `BAAI/bge-reranker-v2-m3` (568M, Apache-2.0), `Snowflake/snowflake-arctic-embed-l-v2.0` (568M, Apache-2.0), `intfloat/multilingual-e5-large-instruct` (560M, MIT), `allenai/specter2_base` (110M, Apache-2.0), `jingang/TabICL` v2 (Apache-2.0, tabular in-context model).
- **Zero Generative LLMs** (`0` local generative weights, `0` external LLM APIs in either final submission).

---

## 2. Environment Setup & Determinism (`Rules.txt` §5.2)

- **Python**: `3.12` (`>=3.12,<3.13`, managed by [`uv`](https://docs.astral.sh/uv/) with pinned [`uv.lock`](uv.lock) and [`pyproject.toml`](pyproject.toml)).
- **Core Packages**: `numpy>=2.0`, `pandas>=2.2`, `scipy>=1.15`, `scikit-learn>=1.6`, `lightgbm>=4.6`, `xgboost>=3.0`, `catboost>=1.2.10`, `mlxtend>=0.23.4`, `networkx>=3.4`, `tabicl>=2.2.1`, `torch>=2.10`, `transformers>=4.46`, `pyyaml`, `openpyxl`, `matplotlib`, `seaborn`, `pytest`.
- **Determinism**: Global `seed = 42` (`PYTHONHASHSEED=42`, `random`, `numpy`, `torch`, `cudnn.deterministic=True`, `threadpool_limits(1)` during deterministic offline replay).
- **Hardware Auto-Detection**: Runtime device (`cuda` vs `cpu`) and worker threads (`os.cpu_count()`) are dynamically detected by `src/utils/hardware_runtime.py` (`--profile {auto,laptop,pc,cpu,gpu}` / `--device {auto,cpu,cuda}`).

```powershell
# 1. Install exact pinned environment from uv.lock
uv sync --frozen

# 2. Verify test suite (33 core unit, zero-leakage, zero-hardcode, and offline SHA-256 replay tests)
uv run pytest -v
```

---

## 3. Exact Commands to Reproduce Submissions (`Rules.txt` §5.3)

### 3.1 Offline CPU Replay (Zero Network, Zero GPU — Bit-for-Bit SHA-256 Verified)

**Final #1 — Session 23 (`0.66842` Public LB, writes `submissions/submission.csv`):**
```powershell
$env:HF_HUB_OFFLINE="1"
$env:CUDA_VISIBLE_DEVICES="-1"
$env:OPENAI_API_KEY=""
$env:GOOGLE_API_KEY=""
$env:GEMINI_API_KEY=""
uv run --offline --no-sync python main.py --mode evaluate --config configs/session23_ld1.yaml --profile cpu --seed 42
if ($LASTEXITCODE) { throw "Final #1 replay failed" }
Get-FileHash submissions/submission.csv -Algorithm SHA256
# Expected: 2181CCD4CB25614BCC03BD6B170CDAA0C8F625AAC111E6C8515D12B6F2EFCF17
```

**Final #2 — Session 16 Hedge (`0.66810` Public LB, full 12-model nested stacker + calibration + prior alignment):**
```powershell
$env:HF_HUB_OFFLINE="1"
$env:CUDA_VISIBLE_DEVICES="-1"
$env:OPENAI_API_KEY=""
$env:GOOGLE_API_KEY=""
$env:GEMINI_API_KEY=""
uv run --offline --no-sync python main.py --mode evaluate --config configs/session16_dm.yaml --profile cpu --seed 42 --output artifacts/session16_dm/replayed_s16_hedge.csv
if ($LASTEXITCODE) { throw "Final #2 replay failed" }
Get-FileHash artifacts/session16_dm/replayed_s16_hedge.csv -Algorithm SHA256
# Expected: 91D20D8051E3213C9149C6BA1B3026AE1BAED47DA8B2F5AA83C5BAC923F26681
```

### 3.2 Full From-Scratch Training & Report Figure Generation Commands
```powershell
# Final #1 (Session 23 Clean 10-Fold + True Author-Group L2 + Exact Expected HarmonicDCG)
uv run python main.py --mode full --config configs/session23_ld1.yaml --profile auto --seed 42

# Final #2 (Session 16 Pure Non-LLM Data Mining v9 Meta-Ensemble)
uv run python main.py --mode full --config configs/session16_dm.yaml --profile auto --seed 42

# Regenerate the 4 publication-grade 300-DPI Overleaf report figures offline
uv run --offline --no-sync python scripts/build_overleaf_figures.py
```

### 3.3 Clean Repository Structure
- `configs/` — Minimal active configs only (`session23_ld1.yaml`, `session16_dm.yaml`).
- `data/raw/` — Immutable official competition files (`train.csv`, `Test.csv`, `Submission.csv`).
- `data/external/` — Permanent symmetric public enrichment `.parquet` caches.
- `artifacts/` — Heavy/intermediate session artifacts ignored via `.gitignore`; ONLY the minimal offline CPU replay bundles for `S23 LD1` (2 files) and `S16 Hedge` (12 non-LLM model files) remain tracked.
- `scripts/` — `build_overleaf_figures.py` (self-contained 300-DPI figure generator).
- `reports/` — `reports/overleaf/` (complete zero-error Overleaf LaTeX project + figures + `hcmut.png`) and `reports/overleaf_co3029_report.zip`.
- `submissions/` — Live `submission.csv` (`S23 LD1`) and immutable `submissions/archive/`.
- `tests/` — 8 core test modules (`33` passing tests).

---

## 4. CO3029 Course Pillar Mapping & Architecture Overview

| CO3029 Pillar | Implementation Modules | Role in Pipeline |
|---|---|---|
| **Data Cleaning & Forensics** | `src/utils/io_cleaner.py`, `src/features/doi_forensics.py`, `src/features/temporal_block.py` | Symmetric RTF/UTF-8 decoding, HTML unescape, non-paper header detection (`73/73` train Label 1, `16/596` test zeroed), duplicate-group resolution, venue/track/proceedings structure |
| **Frequent Itemsets & Association Rules** | `src/features/itemset_rules.py` (`mlxtend.frequent_patterns.fpgrowth`, `association_rules`) | Strictly inner-fold FP-Growth Class Association Rules (`CARs`) mining high-lift title/venue/topic itemsets (`min_support=0.008`, `min_lift=1.4`) |
| **Clustering & Unsupervised Structure** | `src/features/text_mining.py`, `src/features/dm_v10_reftitle_embeddings.py`, `src/features/dblp_subblock_segmentation.py` | Spherical K-Means topic clusters (`K=12`), multi-prototype `K=5` semantic clustering, SVD/NMF/LDA latent factors, DBLP proceedings sub-block segmentation |
| **Graph Mining** | `src/features/coauthor_graph.py`, `src/features/citation_graph.py`, `src/features/multilayer_graph_diffusion.py`, `src/models/graph_lp_model.py` | Entity-resolved `author_oa_id` co-author & bipartite/tripartite Paper-Author-Institution-Citation Personalized PageRank & Label Propagation |
| **Classification & Regression / LTR** | `src/models/{lgbm,xgb,catboost,sparse_linear,bagging,neural_kernel,harmonic_dcg_net,deberta_encoders,dm_v8..v12}_*.py`, `src/session23/{encoders,learners,contrast,meta}.py` | Multi-head 5-class / binary / ordinal / Huber / LambdaRank / YetiRank / Kernel Ridge-SVR / TabICL v2 / fine-tuned non-LLM encoder models |
| **Calibration & Metric-Direct Decision** | `src/optimization/{metrics,cv_splitter,postprocess,caruana_ensemble,s16_hedge_replay}.py`, `src/session23/decision.py` | Strictly nested inner-OOF vector temperature+bias calibration, shrunk per-venue prior alignment, exact Monte Carlo expected `HarmonicDCG@298` subset selection |

---

## 5. Local Validation Procedure & Expected Results (`Rules.txt` §5.4)

1. **Layer 1 (`L1` 5x5 Repeated StratifiedGroupKFold / Strict Single-Split 10-Fold on `id >= 713`, `n = 1,781`)**: Grouped by `duplicate_group`, stratified by `(venue, Label)`, with `id < 713` (`713` rows) restricted exclusively to training folds (`delta == 0.0` label-perturbation leakage check).
2. **Layer 2 (`L2_true_author_group`, 5-Fold Connected-Component Split on `author_oa_ids`)**: Guarantees zero overlapping authors between train and validation folds to test unseen-author generalization.
3. **Exact Competition Metric Simulation**: `1,000` blind 596-paper draws split into two `298`-paper halves (`2,000` evaluations, `seed=42`) computing `Mean HarmonicDCG@298`, `P10`, `Q` (normalized DCG), `R` (recall of `Label > 1`), Binary `AUC`, Conditional `Spearman rho`, and Calibrated 5-class `LogLoss`.

| Model / Ensemble | CV Protocol | Binary AUC | Cond. Spearman | Cal LogLoss | Mean `HDG@298` | `P10` | `L2_true` `HDG@298` | Public LB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Oracle (Keep-All vs Exact Cut) | Theoretical (`id >= 713`) | `1.00000` | `1.00000` | `0.00000` | `0.5804` / `0.7550` | — | — | — |
| Session 1 Linear Baseline | L1 5x5 | `0.7512` | — | — | `0.5941` | — | — | `0.60953` |
| **Final #2: Session 16 Hedge (0-LLM)** | L1 5-Fold Nested (12 models) | **`0.83171`** | `0.59717` | `1.12571` | **`0.63198`** | `0.60749` | `0.62768` | **`0.66810`** |
| **Final #1: Session 23 LD1 (0-LLM)** | Strict 10-Fold + Late Fusion | **`0.82840`** | **`0.59974`** | `1.13661` | **`0.62806`** | `0.60290` | **`0.6215+`** | **`0.66842`** |

---

## 6. Execution Environment, Runtime & Limitations (`Rules.txt` §5.5)

- **Hardware-Agnostic Execution Requirements:** Standard Python `3.12` (`uv`) environment supporting **100% offline CPU replay** on any multi-core CPU ($\ge 16$ GB RAM recommended for full feature/model training; $\ge 8$ GB RAM for offline replay) and optional CUDA GPU acceleration ($\ge 12$ GB VRAM) for full encoder fine-tuning. Device selection (`cuda` vs `cpu`) and worker threads are dynamically auto-detected at runtime via `src/utils/hardware_runtime.py`.
- **Runtime Estimates:**
  - Offline CPU replay of **Selected #3 (`S23 LD1`)**: **`< 2 seconds`** (CPU-only).
  - Offline CPU replay of **Selected #2 (`S16 Hedge`)** from 12 cached pure non-LLM models: **`~1.7 seconds`** (CPU-only).
  - Full `uv run pytest -v` verification suite (`33` core tests): **`~30 seconds`** (CPU-only).
  - Full from-scratch encoder fine-tuning + tabular/kernel/TabICL training: **`~2–4 hours`** on a CUDA GPU ($\ge 12$ GB VRAM).
- **Known Limitations:**
  - Public and Private LB each evaluate a single `298`-paper half (`SD ≈ 0.019` across random 298-splits; observed mean `Pub - Priv = +0.02333`), causing weak correlation inside the high-scoring tier (`Spearman(Public, Private) = 0.1924` vs `Spearman(L2_true, Private) = 0.5760`).
  - Full from-scratch retraining of neural encoders requires downloading public HuggingFace checkpoints once (after which `local_files_only=True` / `HF_HUB_OFFLINE=1` runs offline); offline submission replay requires zero downloads and zero GPU.
  - If this GitHub repository is set to private during course grading, grant read collaborator access to the course instructor (`tuvn@hcmut.edu.vn`) per `Rules.txt` §5.
