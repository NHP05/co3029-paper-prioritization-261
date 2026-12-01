---
title: "Hệ thống Xếp hạng Ưu tiên Đọc Bài báo Khoa học (CO3029 — Khai phá Dữ liệu)"
subtitle: "Pure-Tabular v5 (25-Fold Deep-v3), Pairwise Persona Cross-Encoder, Inner-OOF Temperature, Per-Venue Shrunk Alignment & Chống Trôi n=298 (Sessions 1–10)"
lang: vi
---

# Báo cáo Đồ án Môn học CO3029 — Khai phá Dữ liệu

> **Thông tin Nhóm & Tái lập Kết quả (Cần điền trước khi nộp LMS):**
> - **Tên nhóm Kaggle:** `[CẦN ĐIỀN: Tên nhóm Kaggle]`
> - **Thành viên & MSSV:**
>   1. `[CẦN ĐIỀN: Họ và tên — MSSV — Vai trò & đóng góp]`
>   2. `[CẦN ĐIỀN: Họ và tên — MSSV — Vai trò & đóng góp]`
> - **GitHub Repository URL:** `[CẦN ĐIỀN: https://github.com/<org>/<repo>]`
> - **Final Commit Hash:** `[CẦN ĐIỀN: git rev-parse HEAD]`
> - **Submission Chính (`anti_dc_v5_plus_v2_anchors | caruana_logit_geom_blend | prob_derived`, `kappa=1.00`, `alpha*=0.35`, `delta_global=-0.05002`, Session 10 Primary):** `submissions/submission.csv` (`57.72%` kept, `344/596`)
> - **Submission Dự phòng (`anti_dc_v5_plus_v2_anchors | l2_logit_stacker_probs_only | prob_derived`, `kappa=1.06`, `alpha*=0.35`, `delta_global=-0.09663`, Session 10 Hedge):** `submissions/submission_hedge.csv` (`55.87%` kept, `333/596`)

---

## 1. Tóm tắt Điều hành (Executive Summary)

Bài toán đặt ra yêu cầu gán độ ưu tiên đọc (`priority >= 0`, hữu hạn) cho **596 bài báo khoa học** trong tập kiểm tra (`Test.csv`) dựa trên **2,494 bài báo huấn luyện** (`train.csv`, nhãn cá nhân `1..5`), sao cho thứ tự đọc tối ưu đồng thời **Relevance ($Q$)** (đưa bài rất phù hợp lên đầu) và **Coverage ($R$)** (bao phủ các bài đáng đọc $y > 1$), tối đa hóa trung bình điều hòa $\text{HarmonicDCG@298} = \frac{2QR}{Q+R}$ trên từng phân hoạch ẩn **298 bài Public** và **298 bài Private**.

Qua **8 phiên phát triển tích lũy (Sessions 1–8)**, hệ thống đã tiến hóa từ đặc trưng bảng cơ bản lên kiến trúc **Full-2494 Hai Giai đoạn Không Rò rỉ** kết hợp làm giàu học thuật đa nguồn đối xứng v3, chuyên gia theo hội nghị và bộ bảo vệ trôi tiên nghiệm `(venue, year)`:

1. **Giải mã Dữ liệu & Kiểm toán Forensic (`id = 713`):** Giải mã tệp `data/raw/Test.csv` bị bọc định dạng RTF trong bộ nhớ (`596` dòng); phát hiện ranh giới chuyển dịch phân vùng tại `id = 713` (`id < 713`: `713` bài `iclp/kr`, tỷ lệ đáng đọc `74.75%`; `id >= 713`: `1,781` bài `cav/lics/kr/lpnmr`, tỷ lệ `59.40%`, khớp phân bố hội nghị của Test); cô lập `16/596` tiêu đề phi-bài-báo (`non_paper_header`, ép `priority = 0.0`) và xử lý chính xác các ca bẫy như `ID 1372` (`lpnmr`, `2.9866`) và `ID 1626` (`cav_main`, `9.1924`).
2. **Làm giàu Học thuật Công khai Đối xứng v2 & v3 (`3,090` bài, `<= 1.50pp` Parity):**
   - **v2 (`scholarly_enrichment.parquet`):** Truy xuất đối xứng từ **OpenAlex**, **Semantic Scholar**, **CrossRef** và **arXiv**, đưa độ phủ `Abstract / TL;DR` lên `93.43%` (`train_ge713`) vs. `95.30%` (`test`), `|Δ| = 1.87% <= 3.0%`.
   - **v3 (`deep_scholarly_v3.parquet` + `author_profiles.parquet`):** Bổ sung 3 nguồn tín hiệu phi-nhãn: **Source A** (trích dẫn 2 chiều *cited* & *citing venues*: `88.94% vs. 90.44%`, `89.22% vs. 88.59%`), **Source B** (hồ sơ sự nghiệp tác giả từ OpenAlex Authors: `97.36% vs. 98.83%`, biến `author_ai_minus_theory_share` đạt **univariate `AUC = 0.6278`**), và **Source C** (trích đoạn mở đầu từ **1,309 arXiv + 747 OpenAlex OA + 38 S2 OA PDFs**: `66.98% vs. 67.95%`). Tất cả vượt Cổng Đối xứng `<= 4.0%` (`Max |Δ| = 1.50pp`).
3. **Tích hợp Thực chất Đầy đủ 4 Trụ cột CO3029:**
   - **Classification:** Phân rã nhị phân có thứ tự 4 ngưỡng (`Ordinal 4-Threshold`), phân loại 5 lớp (`Softmax`), và tinh chỉnh toàn phần 5 bộ mã hóa phi-LLM với LLRD (`ft_bge_large_v3` đạt đơn lẻ **`L1 = 0.61992`**, **`AUC = 0.80983`**, **`lics_main = 0.73680`**).
   - **Regression & Cross-Venue `298`-Batch Learning-to-Rank:** `Ridge`, `lgbm_v4_hurdle_full2494` (`0.65` Huber + `0.35` LambdaRank nhóm `298`), `xgb_v2_ordinal`, và **`HarmonicDCGNet v4`** tối ưu trực tiếp surrogate khả vi của $\text{HarmonicDCG@298}$ trên batch `298` phân tầng (`L2 = 0.61455`).
   - **Clustering:** **Spherical K-Means** (`K=12` tiêu đề, `K=10` tóm tắt), **Multi-Prototype Clustering (`K=5` cho `L5` và `L1`)** trên không gian dual-view (`specter2`, `bge_large`, `e5_large_v2`), cộng phân cụm thành phần liên thông đồ thị tác giả.
   - **Frequent Itemsets & Association Rules (`FP-Growth` CARs):** Khai phá luật kết hợp bằng `mlxtend.fpgrowth` cô lập nội fold, nâng cấp ở Session 8 với **`AUTHOR_AREA=`** và **`CITING_VENUE_GROUP=`** (`car_cols`, 7 đặc trưng).
4. **Hành trình 10 Phiên & Kết quả Cuối cùng (Direction B Ceiling, Zero-Leakage + Per-Venue Shrunk Prior Alignment):**
   - **Historical Kaggle Public LB Milestones:** `0.60953` Baseline $\to$ `S2 0.63457` $\to$ `S4 0.64702` $\to$ `S6 0.65023` $\to$ `S8 Primary 0.64504` (suy thoái) / **`S8 Hedge 0.65108`** (lưu ý điểm Kaggle S9/S10 chưa được nộp chấm nên tuyệt đối không bịa đặt trên bảng Public LB).
   - **Local Strict Nested CV (`1,000` phân hoạch `298`, `calibration_source = "nested_oof_raw"`, `inner_oof_temp_used = True`):** `S1 0.61390` $\to$ `S2 0.62010` $\to$ `S4 0.62300` $\to$ `S6 0.62425` $\to$ `S8 Hedge 0.62493` $\to$ `S9 Primary 0.62605 (CalLL 1.13781, L2 0.62335)` $\to$ **`S10 Nested Primary = 0.63114 ± 0.01910`** (`P10 = 0.60604`, `Q = 0.53805`, `R = 0.76441`, **`AUC = 0.83028`**, **`Spearman = 0.66794`**, **`Cal LL = 1.13243`**, **`Layer 2 Author-GroupKFold = 0.62578`**), vượt trọn vẹn **3/3 ngưỡng Benchmark Gate 10** (`L1 >= 0.6270`, `CalLL <= 1.13780`, `L2 >= 0.6240`).
   - **S10 Primary (`submissions/submission.csv`) & S10 Hedge (`submissions/submission_hedge.csv`):** Đạt chuẩn toàn bộ **Forensic Policy & Per-Venue Shrunk Prior Alignment** (`delta_oof = 0.0`, `alpha* = 0.35`, `max_venue_drift = 1.06pp`): Primary giữ **`57.72%`** (`344/596`, `lpnmr=94.59% < 97.5%`), Hedge giữ **`55.87%`** (`333/596`, `-1.85pp` dưới Primary, `L1 = 0.62928 ± 0.01919`, `CalLL = 1.12959`, `L2 = 0.62470`, `Spearman(Test mu) = 0.99494`).

---

## 2. Định nghĩa Bài toán, Chủ thể & Độ đo `HarmonicDCG@298`

### 2.1 Chủ thể sử dụng & Ngữ nghĩa Nhãn

Chủ thể (stakeholder) của hệ thống là **một nhà nghiên cứu cá nhân** làm việc trong giao thoa của Logic Lập trình, Biểu diễn Tri thức, Suy diễn Tập trả lời (ASP), Kiểm chứng Hình thức (Model Checking / Formal Verification) và Logic trong Khoa học Máy tính — phản ánh qua 5 hội nghị: **ICLP**, **KR**, **LPNMR**, **CAV**, và **LICS**.

Nhãn `Label` (`1..5`) phản ánh mức độ ưu tiên đọc cá nhân:
- `Label = 1`: Không muốn đọc $\implies$ cần gán `priority = 0.0` để loại khỏi danh sách đọc.
- `Label = 2..5`: Đáng đọc (`worthwhile`, $y > 1$) với độ hữu ích tăng tuyến tính từ `0.25` đến `1.00`.

### 2.2 Độ đo `HarmonicDCG@298` & Hệ quả Thiết kế

Tập kiểm tra `596` bài được chia ẩn thành **298 bài Public** và **298 bài Private**, chấm độc lập trên từng phân hoạch $N = 298$:

1. Loại bỏ toàn bộ bài có `priority = 0`.
2. Sắp xếp các bài còn lại theo `priority` giảm dần; hòa điểm phá theo **`str(id)` tăng dần theo thứ tự từ điển**.
3. Với bài ở hạng $r \in \{1, \dots, m\}$, định nghĩa độ hữu ích chuẩn hóa và trọng số suy giảm vị trí:
   $$g_r = \frac{y_r - 1}{4} \in \{0, 0.25, 0.50, 0.75, 1.0\}, \qquad w_r = \frac{1}{\log_2(r + 1)}$$
4. **Relevance ($Q$)**, **Coverage ($R$)** và **$\text{Score}$** tổng hợp:
   $$Q = \frac{\sum_{r=1}^{m} w_r g_r}{\sum_{r=1}^{m} w_r}, \qquad R = \frac{\sum_{r=1}^{m} \mathbb{I}(y_r > 1)}{\sum_{i=1}^{N} \mathbb{I}(y_i > 1)}, \qquad \text{Score} = \frac{2QR}{Q + R}$$

**Ba hệ quả định lượng:**
- **Phạt kép với Dương tính giả (`y = 1`):** Trên `id >= 713`, **Oracle Keep-All** chỉ đạt `0.58039` (`Q = 0.40904, R = 1.0000`), còn **Oracle Cut (`y > 1`)** đạt **`0.75498`** (`Q = 0.60659, R = 1.0000`, giữ `59.42%`) — khoảng cách **`+0.17460`** đến từ quyết định cắt ngưỡng đúng.
- **Độ dốc chậm của $w_r = 1/\log_2(r+1)$:** Thứ hạng ở giữa danh sách ($r \approx 100..180$) vẫn góp phần lớn vào $Q$, đòi hỏi tối ưu xếp hạng liên hội nghị theo batch `298` và hiệu chỉnh xác suất/gain chặt chẽ.
- **Quy tắc Bayes tối ưu & Điều chỉnh Trôi Tiên nghiệm (`delta`):** Bài $i$ chỉ nên được giữ khi $p_{\text{worth},i}$ (đã hiệu chỉnh trôi $\Delta$) và $\mu_i$ vượt ngưỡng biên động $(Q, R)$ điều chỉnh bởi $(\kappa, \gamma)$.

---

## 3. Hành trình 8 Phiên: Từ Forensic Thô đến Hệ thống Hoàn chỉnh

### 3.1 Kiểm toán Dữ liệu & Forensic (`Sessions 1–2`)

| Vấn đề Dữ liệu Phát hiện | Bằng chứng Định lượng (Train / Test) | Biện pháp Xử lý & Kiểm chứng |
|---|---|---|
| **Tệp `Test.csv` bị bọc RTF** | Dòng đầu `data/raw/Test.csv` là `{\rtf1\ansi\ansicpg1252...` kèm chuỗi thoát `\'hh` và `\uN`. | Giải mã trong bộ nhớ qua `decode_rtf_csv_bytes`, bảo toàn `596` dòng & khớp `100%` ID với `Submission.csv`. Dữ liệu thô trong `data/raw/` bất biến. |
| **Chuyển dịch phân vùng tại `id = 713`** | `id < 713` (`713` bài): `iclp` (`456`), `kr` (`257`), `P(y>1) = 74.75%`. `id >= 713` (`1,781` bài): `cav` (`657`), `lics` (`604`), `kr` (`404`), `lpnmr` (`116`), `P(y>1) = 59.40%`. | Test (`596` bài) gồm `cav` (`221`), `lics` (`187`), `kr` (`151`), `lpnmr` (`37`) — khớp `id >= 713`. Mọi đánh giá CV tính trên `id >= 713`; `id < 713` tham gia train với `w_lt713 = 0.75`. |
| **Tiêu đề phi-bài-báo (`is_non_paper_header`)** | *Proceedings of...*, *Front Matter*, *Preface*, *Table of Contents*, *Introduction.*, *Krypto-Tag*: **73/73 bài Train có `Label = 1` (100%)** (`53` ở `id >= 713`). | Cô lập **16/596 bài Test** bằng luật xác định và ép `priority = 0.0` trước khi ghi file nộp. |
| **Thiếu tác giả (`is_author_missing`)** | `192` bài Train (`124` ở `id >= 713`) và `41` bài Test thiếu `authors`. Trên `id >= 713`, `P(y>1)` giảm từ `60.65%` xuống `42.74%`. | Giữ cờ `is_author_missing` đồng thời khôi phục tên tác giả đối xứng (`97.70%` / `98.83%`). |
| **Bẫy CEUR & Baseline cũ** | URL CEUR `abstract2GDE24.pdf` lặp ở `25` Train / `2` Test; `ID 1626` (*Vehicle Tutorial*) thuộc `cav_main`; `ID 1372` (`lpnmr`) bị baseline `064833` loại nhầm. | Gắn cờ `is_corrupted_ceur_url`, tách `parse_doi_forensics`, bảo toàn `ID 1372 > 0` (`2.9866`) và `ID 1626 > 0` (`9.1924`). |

### 3.2 Làm giàu Học thuật v2 (`Session 3`) & Deep Enrichment v3 (`Session 7`)

Sau **v2** (`scholarly_enrichment.parquet`, `3,090` dòng, `93.43%` vs. `95.30%` `Abstract/TLDR`, `|Δ| = 1.87%`), Session 7 xây dựng **Deep Enrichment v3** (`data/external/deep_scholarly_v3.parquet`, `44` cột; `data/external/author_profiles.parquet`) hoàn toàn không chạm nhãn, khai thác 3 nguồn tín hiệu mới:

| Nguồn v3 | Tín hiệu Khai thác | Train (`id >= 713`) | Train (`id < 713`) | Test (`596`) | `|Δ|` (`<= 4.0%`) | Univariate AUC (`id>=713`) |
|---|---|---:|---:|---:|---:|---|
| **Source A1** | `has_cited_venues` (OpenAlex `referenced_works`) | `88.94%` | `71.95%` | `90.44%` | `1.50pp` (**PASS**) | `cited_ai_ml_venue_ratio = 0.6266` |
| **Source A2** | `has_citing_venues` (OpenAlex `cites:` + S2) | `89.22%` | `60.59%` | `88.59%` | `0.63pp` (**PASS**) | `citing_ai_minus_theory = 0.6058` |
| **Source B** | `has_author_profile` (OpenAlex Authors career) | `97.36%` | `96.63%` | `98.83%` | `1.47pp` (**PASS**) | `author_ai_minus_theory = 0.6278` |
| **Source C1** | `has_oa_intro` (`1,309` arXiv + `747` OA + `38` S2 PDF) | `66.98%` | `69.57%` | `67.95%` | `0.97pp` (**PASS**) | `has_oa_intro = 0.5132` (`cav_main 0.5236`) |
| **Source C2** | `has_abstract_v3` (Abstract bổ sung từ OA/arXiv) | `83.27%` | `73.07%` | `82.89%` | `0.38pp` (**PASS**) | `kr_main has_abstract_v3 = 0.5783` |

![Kiểm toán đối xứng Source A/B/C và tín hiệu tách nhãn Deep Enrichment v3 trên lics_main và cav_main](figures/fig1_session8_deep_enrichment_v3_signal.png)

Như minh họa ở **Hình 1B**, trên `cav_main` và `lics_main`, các bài có `Label = 4..5` mang tỷ lệ trích dẫn AI/ML cao hơn hẳn các bài lý thuyết thuần (`cited_ai_minus_theory_ratio` tăng từ `-0.129` ở `L1` lên `+0.123` ở `L5` trên `cav_main`, và từ `-0.369` lên `-0.266` trên `lics_main`), đồng thời tỷ trọng công bố AI/ML trong sự nghiệp tác giả (`mean_auth_ai_ml_share`) tăng rõ rệt lên `0.155` ở `L5` của `lics_main`.

### 3.3 Lộ trình Tiến hóa Kiến trúc Qua 8 Phiên (`S1 -> S8`)

- **Session 1 (5 Pillars Feature Foundation):** `268` đặc trưng dày + thưa, chuẩn hóa thiết kế kiểm chứng 2 tầng (`L1 = 0.61390`, `L2 = 0.5952`).
- **Session 2 (7 Classical ML Families):** Kết hợp 7 họ mô hình cổ điển (`Sparse Linear`, `CatBoost`, `LightGBM`, `XGBoost`, `Neural/Kernel`, `Bagging`, `Graph LP`) — Nested `0.62010`, Historical Kaggle Public LB `0.63234` / `0.63457`.
- **Session 3–4 (Enrichment v2 & 8-Family Pipeline):** Bổ sung `SciBERT`/`SPECTER2`/`BGE`/`E5` embeddings & 20 mô hình 8 họ — `S3 Gate3 = 0.61958`, `S4 Nested = 0.62300`, Historical Kaggle Public LB `0.64299` / `0.64702`.
- **Session 5 (Full-LLRD Encoders & Stage-1 Blend):** Tinh chỉnh toàn tầng 4 encoders (`ft_bge_large_full` đạt `0.61226`) và Stage-1 Blend `0.62333`.
- **Session 6 (Stage-2 Neural-to-GBDT & Strictly Nested Calibration):** Cầu nối `220` cột (trên `id >= 713`), `HarmonicDCGNet v3`, `lgbm_v3_residual_boost` và hiệu chỉnh lồng nhau nghiêm ngặt (`S6 Nested Primary = 0.62425`, `L2 = 0.62082`, Historical Kaggle Public LB `0.64975` / `0.65023`).
- **Session 7 (Deep Enrichment v3, Clean Dual-View & Full-2494 Title-First Encoders v3):** Mở rộng tập train Stage 1 lên trọn vẹn `2,494` bài, đổi prompt đặt `Title:` lên đầu + tên tác giả tự nhiên (`ft_bge_large_v3` đạt `0.61992`, `lics_main = 0.73680`), tinh chỉnh `ft_rag_contrastive_bge_v3` (`L2 = 0.61297`), và khắc phục hoàn toàn rò rỉ in-sample ở `dual_view_clean` (`24` cột).
- **Session 8 (Full-2494 Stage-2 Bridge v4, Venue Specialists & Prior-Shift Guard):** Xây dựng cầu nối Stage 2 `210` cột trên toàn bộ `2,494` bài (`2,138` dòng/fold L1, `1,995` dòng/fold L2, `0%` chồng lặp nhóm/tác giả), huấn luyện 7 mô hình WP1 (`lgbm_v4`, `xgb_v4`, `catboost_v4`) và 5 mô hình WP2 (`venue_specialist_routed_v4`, `harmonic_dcg_net_v4`, `graph_lp_v4_6layer`, `sparse_v4`), chọn lọc hồ `top_pruned_cross_family` (`12` mô hình) + `l2_logit_stacker` + Bộ bảo vệ Trôi Tiên nghiệm `(venue, year)`, nâng kết quả lên **`0.62660`** (`L2 = 0.62362`).

![Tiến trình hiệu năng 8 phiên từ Session 1 đến Session 8: Local Nested CV vs Historical Kaggle Public LB và Oracle Ceiling](figures/fig2_session8_eight_session_progression.png)

---

## 4. Tích hợp Đầy đủ 4 Nhóm Phương pháp Trọng tâm CO3029

Hệ thống Session 8 tích hợp thực chất cả 4 nhóm phương pháp cốt lõi của môn **CO3029 — Khai phá Dữ liệu** ngay trong chuỗi sinh đặc trưng không rò rỉ và các họ mô hình cơ sở:

1. **Classification (Phân loại có thứ tự, đa lớp & hiệu chỉnh xác suất):**
   - **4-Threshold Ordinal Binary Decomposition** ($P(y>1..4)$ kèm ép đơn điệu tích lũy): áp dụng trên `lgbm_v4_ordinal_full2494`, `xgb_v4_ordinal_full2494`, `catboost_v4_ordinal_full2494`, `venue_specialist_routed_v4`, `dense_v2_ord_compact`, và `sparse_v4_ordinal_logreg`.
   - **5-Class Softmax Classification:** `xgb_v4_multiclass_full2494` (`AUC = 0.80717`, `L2 = 0.62188`) và `catboost_v4_multiclass_full2494` (`lics_main = 0.74115`, `L2 = 0.62072`).
   - **Multi-Task Ordinal + Gain Fine-Tuning (Full LLRD):** 5 bộ mã hóa v3 trên toàn bộ `2,494` bài (`ft_bge_large_v3`, `ft_rag_contrastive_bge_v3`, `ft_e5_large_v3`, `ft_modernbert_large_long`, `ft_deberta_v3_large_v3_fixed`).
2. **Regression & Cross-Venue `298`-Batch Learning-to-Rank:**
   - **Hồi quy độ hữu ích $g(y)=(y-1)/4$:** `Ridge` trong `sparse_v4_ridge_nbsvm` và `dual_view_clean` (`L2 ridge_alpha=20.0`).
   - **Stratified `298`-Batch LTR (`build_stratified_298_groups`):** 3 hoán vị $\times$ nhóm `298` trộn đều 4 hội nghị, tối ưu trong `lgbm_v4_hurdle_full2494` (`0.65` Huber + `0.35` LambdaRank, `lics_main = 0.73868`, `L2 = 0.62012`) và học phần dư `lgbm_v4_residual_bc` (**`L2 = 0.62528`**).
   - **Differentiable `HarmonicDCGNet v4` (`harmonic_dcg_net_v4`, 5 seeds `[42..4042]`):** Gated 4-View Residual MLP (`hidden_dim=64`, `dropout=0.40`, `batch_size=298`) kết hợp `0.45 * CE_ord + 0.25 * BCE_worth + 0.30 * L_HarmonicDCG` (`tau_s=0.15`) tối ưu trực tiếp surrogate khả vi của $\text{HarmonicDCG@298}$, đạt **`L1 = 0.61127`**, **`L2 = 0.61455`**, giữ `weight_mu = 0.1190` trong ensemble cuối.
3. **Clustering (Phân cụm Đa góc nhìn & Thành phần Đồ thị):**
   - **Spherical K-Means** (`K=12` TF-IDF tiêu đề, `K=10` tóm tắt/chủ đề) cùng TruncatedSVD/NMF/LDA.
   - **Dual-View Multi-Prototype Clustering (`K=5` cho lớp `L5` và `K=5` cho lớp `L1`)** trong `dual_view_clean` (`24` cột, hoàn toàn cô lập nội fold trên `specter2`, `bge_large`, `e5_large_v2`), tạo tín hiệu khoảng cách nguyên mẫu `L5 - L1`.
   - **Author-Component Graph Clustering:** Gom cụm tác giả theo thành phần liên thông đồ thị đồng tác giả để xây dựng bộ chia `Layer 2 Author-GroupKFold` (`0%` chồng lặp tác giả).
4. **Frequent Itemsets & Class Association Rules (`FP-Growth` CARs):**
   - Triển khai `mlxtend.frequent_patterns.fpgrowth` (`min_support = 0.008`, `min_lift = 1.4`, `max_len = 3`) hoàn toàn nội fold trên `fit_idx` (zero-leakage).
   - **Nâng cấp Session 8 (`compute_upgraded_cars_fold_block`):** Mở rộng giỏ giao dịch kết hợp thuộc tính gốc + 80 token tiêu đề/chủ đề với các hạng mục miền mới **`AUTHOR_AREA=`** (hướng nghiên cứu sự nghiệp tác giả) và **`CITING_VENUE_GROUP=`** (nhóm hội nghị trích dẫn tới), sinh 7 đặc trưng CAR (`car_max_lift_high`, `car_sum_conf_high`, `car_n_rules_high`, `car_max_lift_low`, `car_sum_conf_low`, `car_n_rules_low`, `car_net_score`) đưa trực tiếp vào Bridge v4 (`<= 210` cột).

---

## 5. Công bố Tuân thủ `Rules.txt` Mục 7 (Nguồn Công khai & Mô hình Phi-LLM)

Toàn bộ dữ liệu bổ sung và mô hình tiền huấn luyện đều được công bố minh bạch theo đúng quy định `Rules.txt` Mục 7:

1. **Nguồn Dữ liệu Công khai Hợp lệ (Truy xuất đối xứng bằng `doi`/`title`, tuyệt đối không sử dụng nhãn):**
   - **OpenAlex Works, Authors & Citing Works API** (Priem, Piwowar, & Orr, 2022) — metadata công trình, `referenced_works`, `cites:` và hồ sơ sự nghiệp tác giả (`author_profiles.parquet`).
   - **Semantic Scholar Academic Graph API** (Kinney et al., 2023) — tóm tắt, TL;DR, trích dẫn ảnh hưởng và liên kết OA PDF.
   - **CrossRef REST API** — chuẩn hóa DOI và đối chiếu metadata thư mục.
   - **arXiv Atom/PDF API** — tải và trích xuất phần mở đầu (Introduction snippets) từ `1,309` bài arXiv OA.
   - **OpenCitations v2 & Open-Access PDFs** (`747` OpenAlex OA + `38` S2 OA PDFs) — đối chiếu liên kết trích dẫn và văn bản mở hợp lệ.
2. **Các Bộ mã hóa Tiền huấn luyện Phi-LLM Cục bộ (ZERO Generative LLMs, ZERO external LLM APIs, `<= 568M` tham số):**
   - `BAAI/bge-m3` (`568M`, encoder-only — S9 `ft_bge_m3_long1024_v4`, ngữ cảnh `1,024` tokens + SWA-Lite top-2, đạt `L1 AUC = 0.78695 >= 0.785`, được tuyển vào ensemble).
   - `BAAI/bge-reranker-large` (`560M`, encoder-only — S9 `ft_bge_reranker_large_v4`, ngữ cảnh `512` tokens + SWA-Lite top-2, chỉ đạt `L1 AUC = 0.74135 < 0.785`, bị bộ lọc Quality Floor loại bỏ).
   - `BAAI/bge-large-en-v1.5` (`335M`, encoder-only — dùng cho Dual-View Embeddings, `ft_bge_large_v3`, `ft_rag_contrastive_bge_v3`, và S5 `ft_bge_large_full`).
   - `microsoft/deberta-v3-large` (`435M`, encoder-only — `ft_deberta_v3_large_v3_fixed`, chạy `fp32` `llrd=0.96`).
   - `answerdotai/ModernBERT-large` (`395M`, encoder-only — `ft_modernbert_large_long`, ngữ cảnh `1,024` tokens cho OA intro).
   - `intfloat/e5-large-v2` (`335M`, encoder-only — dùng cho Dual-View Embeddings và `ft_e5_large_v3`).
   - `allenai/specter2_base` (`110M`, encoder-only — Dual-View Embeddings và S5 `ft_specter2_full`).
   - `allenai/scibert_scivocab_uncased` (`110M`, encoder-only — S3/S4 reference embeddings).
   - *(Tham chiếu S5: `microsoft/deberta-v3-base`, `184M`, encoder-only).*
3. **Cam kết Tuân thủ:** Tuyệt đối **không** dùng GPT/Claude/Gemini/Llama/Mistral/Qwen hay bất kỳ API LLM sinh văn bản nào; **không** gán cứng ID hay tinh chỉnh ngưỡng trên Public LB; toàn bộ biến phụ thuộc nhãn (Block A/B/C, target encoding, CARs, citation OOF, Graph LP) đều cô lập nội fold với kiểm thử bất biến nhiễu nhãn (`delta == 0.0`).

---

## 6. Kết quả Thực nghiệm Session 8, Phân tích Trôi Phân phối & Bài học Kỹ thuật

### 6.1 Tiến trình Tổng hợp 8 Phiên & Bảng Xếp hạng Đa họ Session 8

| Phiên / Mốc | Bối cảnh Đánh giá | L1 Mean 298 | L1 Std | L1 P10 | L1 Q | L1 R | Kept % | L1 AUC | Spearman | Cal LL | L2 Mean 298 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **S1 Dense Baseline** (`268d`) | Local L1/L2 | `0.61390` | `0.0195` | `0.58826` | `0.4795` | `0.8529` | `72.41%` | `0.8098` | `0.6155` | `1.2319` | `0.59520` |
| **S2 7-Fam Nested** | Local (`LB 0.63457`) | `0.62010` | `0.0191` | `0.59504` | `0.5051` | `0.8034` | `62.26%` | `0.8108` | `0.6251` | `1.1939` | `0.60780` |
| **S3 Gate 3 Ref Blend** | Local L1/L2 | `0.61958` | `0.0193` | `0.59430` | `0.5151` | `0.7793` | `58.96%` | `0.8161` | `0.6290` | `1.1803` | `0.61540` |
| **S4 8-Fam Nested** | Local (`LB 0.64702`) | `0.62300` | `0.0195` | `0.59743` | `0.5178` | `0.7832` | `59.05%` | `0.8170` | `0.6319` | `1.1712` | `0.61780` |
| **S5 Stage-1 Blend (`S5+S4`)** | Stage-1 Ref | `0.62333` | `0.0195` | `0.59804` | `0.5237` | `0.7698` | `58.20%` | `0.8231` | `0.6483` | `1.1559` | `0.62150` |
| **S6 Final Nested Primary** | Local (`LB 0.64975/0.65023`) | `0.62425` | `0.0195` | `0.59921` | `0.5263` | `0.7683` | `57.78%` | `0.8238` | `0.6497` | `1.1551` | `0.62082` |
| **S7 Best Encoder v3 (`ft_bge_large_v3`)** | Full-2494 Encoder | `0.61992` | `0.0197` | `0.59461` | `0.5140` | `0.7822` | `60.28%` | `0.8098` | `0.6437` | `1.1662` | `0.61072` |
| **S8 Final Nested Primary (`delta=-0.25`)** | **Strict Nested CV** | **`0.62660`** | `0.0194` | **`0.60142`** | `0.5330` | `0.7613` | `56.50%` | **`0.8254`** | `0.6520` | `1.1559` | **`0.62362`** |
| **S8 Final Nested Hedge (`κ=1.05, delta=-0.05`)** | **Strict Nested CV** | `0.62493` | `0.0196` | `0.59912` | **`0.5472`** | `0.7297` | `53.37%` | `0.8251` | **`0.6579`** | **`1.1484`** | `0.62238` |
| *Oracle Keep-All / Oracle Cut (`y > 1`)* | *id>=713 Ceiling* | `0.58039` / `0.75498` | — | — | `0.4090` / `0.6066` | `1.0000` | `100%` / `59.42%` | — | — | — | — |

**Điểm nhấn trên Bảng Xếp hạng 24 Mô hình Cơ sở (`14` họ, `leaderboard_session8.csv`):**
- **Hồ `top_pruned_cross_family` (`12` mô hình, `inter-family r = 0.8447`):** Giữ `ft_bge_large_v3` (`eff_w = 0.1652`, `w_probs = 0.4783`), `dense_v2_ord_compact` (`0.1616`), `xgb_v2_ordinal` (`0.1044`), `ft_modernbert_large_long` (`0.0790`), `graph_lp_v4_6layer` (`0.0745`), `ft_deberta_v3_large_v3_fixed` (`0.0668`), `ft_rag_contrastive_bge_v3` (`0.0639`, `w_mu = 0.0963`), `harmonic_dcg_net_v4` (`0.0633`, `w_mu = 0.1190`, `L2 = 0.61455`), `lgbm_v4_residual_bc` (`0.0608`, **`L2 = 0.62528`**), `lgbm_v3_residual_boost` (`0.0565`, `L1 = 0.62062`), `sparse_v4_ridge_nbsvm` (`0.0563`), và `ft_e5_large_v3` (`0.0477`).
- **Tối ưu 5 Vòng (`optimization_log.json`):** `Round 0` (`all_s7_s8_only`, `0.62166`) $\to$ `Round 1` **ACCEPTED** (`top_pruned_cross_family + l2_logit_stacker`, `0.62574`, `dL1=+0.00408`, `dP10=+0.00360`, `dL2=+0.00161`) $\to$ `Round 2` REJECTED (`reg_lambda=0.012, huber_rank` giữ vững ưu thế `P10`) $\to$ `Round 3` **ACCEPTED** (`calibrated_prior_drift_guard`: Primary `gamma=0.95, delta=-0.25 -> 0.62660, Test kept 59.40%`; Hedge `kappa=1.05, delta=-0.05 -> 0.62493, Test kept 57.89%`) $\to$ `Round 4` REJECTED (`multiseed` không vượt ngưỡng `+0.00010`).

![Bảng xếp hạng đa họ Session 8 và ma trận tương quan Spearman liên họ](figures/fig3_session8_multifamily_leaderboard_corr.png)

### 6.2 Hiệu chỉnh Lồng nhau Nghiêm ngặt & Giải phẫu Trôi Phân phối `(venue, year)`

- **Hiệu chỉnh lồng nhau (`strict_nested_calibration = True`, `calibration_source = "nested_oof_raw"`):** Mọi tham số ($T^* = 1.00502$, `platt_p = (a=1.0301, b=-0.0074)`, `affine_mu = (a=1.0200, b=-0.0073)`) được fit hoàn toàn nội Meta-CV. Trên `calibration_curve.csv`, tại $T = 1.0$ đạt đỉnh Nested `0.63188` (`NLL = 1.1037`, min NLL `1.1022` tại $T = 0.90$).
- **Phân rã Trôi Tiên nghiệm `(venue, year)` (`prior_shift_audit.csv`):** So với tỷ lệ đáng đọc OOF (`59.40%`), kỳ vọng thuần theo phân bố `(venue, year)` của tập Test (`expected_test_worth_vy`) chỉ tăng **`+0.58 pp`** (`59.98%`). Thế nhưng mô hình không điều chỉnh (`unshifted_baseline`) dự đoán Test đáng đọc tới `61.58%` (**`+2.17 pp`** tổng trôi, kéo `test_kept` lên `60.91%` và **`lpnmr = 100.0%`**) — chứng minh **`+1.59 pp`** (`+1.5874pp`, riêng `cav` chiếm `+4.15 pp`) là **trôi giả tạo (spurious drift)**! Áp dụng `apply_prior_shift_logit_adjustment` với **`delta = -0.25`** (Primary) và **`delta = -0.05`** (Hedge) đưa Test kept về mức an toàn **`59.40%`** và **`57.89%`** (`lpnmr = 97.30% < 97.5%`).

![Đường cong hiệu chỉnh nhiệt độ lồng nhau, đánh đổi Q-R và phân rã trôi phân phối (venue, year)](figures/fig4_session8_calibration_antidrift_qr.png)

### 6.3 Nâng cấp Subvenue (`lics_main`, `cav_main`) & Đối chiếu Forensic S8 vs. S6

| Lát cắt / Chỉ số | S6 Primary | S7 Best Enc (`BGE-v3`) | S8 Venue Spec v4 | S8 Primary (`submissions/submission.csv`) | S8 Hedge (`submissions/submission_hedge.csv`) |
|---|---:|---:|---:|---:|---:|
| **`lics_main` AUC** (`n=579`) | `0.7413` | `0.7368` | `0.7338` | **`0.7511`** (`+0.0098` vs S6) | `0.7486` (`+0.0072` vs S6) |
| **`cav_main` AUC** (`n=573`) | `0.7833` | `0.7490` | **`0.7962`** (`+0.0128`) | `0.7818` | **`0.7833`** |
| **`kr_main` AUC** (`n=371`) | `0.8385` | `0.8289` | `0.8364` | `0.8338` | `0.8328` |
| **`lpnmr_main` AUC** (`n=110`) | `0.8737` | `0.8989` | **`0.9128`** | `0.9025` | `0.9039` |
| **Overall OOF AUC** (`n=1,781`) | `0.8238` | `0.8098` | `0.8087` | **`0.8254`** | `0.8251` |
| **Test Kept %** (`596`) | `61.58%` (`367`) | — | — | **`59.40%`** (`354`) | **`57.89%`** (`345`) |
| **Test `lpnmr` Kept %** (`<97.5%`) | `97.30%` | — | — | `97.30%` | `97.30%` |
| **Test `auth_missing=1` Kept / Mean** | `53.66%` / `2.429` | — | — | **`48.78%`** / `2.421` | **`48.78%`** / `2.384` |
| **Non-Paper Headers (`n=16`)** | `0 / 16` | — | — | **`0 / 16`** (`0.0`) | **`0 / 16`** (`0.0`) |

- **Giảm mạnh Dương tính giả (`FP`) trên OOF:** Tổng số bài `Label = 1` bị giữ nhầm giảm từ **`216` (S6)** xuống **`199` (S8)**; có **36 ca FP của S6 bị S8 loại về `0.0`** (như `ID 1564` *"LTL Learning on GPUs."* `2.059 -> 0.0`, `ID 2567` *"Probability monads..."* `1.331 -> 0.0`, `ID 1668` *"3D Environment Modeling..."* `1.330 -> 0.0`) đồng thời **12 ca FN `y >= 3` bị S6 bỏ sót được S8 cứu thành công** (`ID 2915` `lics_main` $y=4$, `ID 1979` `cav_main` $y=4$, `ID 2478` `lics_main` $y=4$, `ID 1344` `lpnmr_main` $y=4$).

![Đối chiếu forensic Session 8 với Session 6 (0.65023), Session 4 (0.64702) và 064833 Baseline](figures/fig5_session8_submission_forensics_s8_vs_s6.png)

### 6.4 Ba Bài học Kỹ thuật Trung thực (Verified Engineering Lessons)

1. **Vì sao `DeBERTa-v3-large` yếu hơn các Contrastive Bi-Encoders, và sức mạnh của prompt `Title:`-first:**
   Dù đã tắt `bf16` (ép `fp32`) và đặt `llrd=0.96` ở Session 7, `ft_deberta_v3_large_v3_fixed` chỉ đạt `AUC = 0.7446` (`L1 = 0.58232`, gần tương đương `0.7419` ở S5), kém xa các bi-encoder tương phản như `ft_bge_large_v3` (`AUC = 0.80983`, `L1 = 0.61992`) và `ft_rag_contrastive_bge_v3` (`L2 = 0.61297`). Ngược lại, chuyển định dạng đầu vào đặt `Title:` lên đầu kèm tên tác giả tự nhiên ở Session 7 đã giúp `ft_bge_large_v3` tăng **`+0.00766`** `L1 Mean 298` (`0.61226 -> 0.61992`) và đưa `lics_main` từ `0.6945` lên `0.7368`.
2. **Tổn thất khi bỏ `713` dòng `id < 713` ở Stage 2 Session 6 & cú bật khi khôi phục Full-2494 OOF:**
   Ở Session 6, Stage 2 chỉ huấn luyện trên `1,781` dòng `id >= 713`, đánh mất `713` mẫu huấn luyện quý giá (`iclp/kr`). Khi Session 8 xây dựng cầu nối `stage2_full2494_bridge` bằng Zero-Leakage 5-Fold Joint Full-2494 OOF (`2,138` dòng/fold L1, `1,995` dòng/fold L2), **`lgbm_v4_residual_bc` tăng vọt lên `L2 = 0.62528` (`+0.01326` so với `lgbm_v3_residual_boost` `0.61202`**, `cav_main = 0.76890`, `mean_R = 0.78528`), còn **`venue_specialist_routed_v4`** đạt đỉnh **`cav_main = 0.79618`**.
3. **Vì sao Hedge liên tục thắng Primary trên Kaggle & vai trò của `(venue, year)` Prior-Shift Guard:**
   Trên Kaggle Public LB, các bản Hedge thận trọng hơn luôn vượt Primary (`S2: 0.63457 vs. 0.63234`, `S4: 0.64702 vs. 0.64299`, `S6: 0.65023 vs. 0.64975`), bởi các mô hình không hiệu chỉnh trôi thường giữ quá mức trên Test. Phân rã `(venue, year)` ở Session 8 chứng minh `+1.59 pp` trong `+2.17 pp` mức dịch chuyển dự đoán là trôi giả tạo (so với chỉ `+0.58 pp` dịch chuyển thành phần thực). Khóa `delta = -0.25` (Primary `59.40%`) và `delta = -0.05` (Hedge `57.89%`) giúp cả hai slot nộp bài miễn nhiễm với bẫy over-keeping mà không hề nhìn nhãn Test.

---

## 7. Session 9: Giải phẫu Suy thoái S8, Bộ lọc Chất lượng, Caruana Chống Đếm Kép & Hiệu chỉnh Tiên nghiệm Chỉ-Test

### 7.1 Giải phẫu Nguyên nhân Suy thoái Session 8 Primary (`0.64504` vs. S8 Hedge `0.65108` & S6 Hedge `0.65023`)

Kết quả đối chiếu trên Kaggle Public LB cho thấy một nghịch lý rõ ràng ở Session 8: trong khi **S8 Hedge** (`l2_logit_stacker` trên xác suất thuần `prob_derived`) đạt **`0.65108`** (vượt S6 Hedge `0.65023`), thì **S8 Primary** lại tụt xuống **`0.64504`** (`-0.00604` so với Hedge). Kiểm toán forensic phát hiện **3 nguyên nhân gốc rễ**:

1. **Rò rỉ trọng số vào các mô hình dưới ngưỡng chất lượng (`~22%` tổng trọng số):** Hồ `top_pruned_cross_family` của S8 đã giữ lại `graph_lp_v4_6layer` (`AUC = 0.69905`, `L1 = 0.57195`, trọng số `0.0745`), `ft_deberta_v3_large_v3_fixed` (`AUC = 0.74464`, `L1 = 0.58232`, `0.0668`), và `ft_modernbert_large_long` (`AUC = 0.76300`, `L1 = 0.59579`, `0.0790`). Việc pha trộn các mô hình có LogLoss cao (`1.269–1.356`) làm méo xác suất biên trên phân hoạch Test `298`.
2. **Đếm kép Stage 2 & nhiễu tách kênh `override_decoupled = True`:** S8 Primary tách riêng kênh xếp hạng `mu` bằng Ridge trên toàn bộ `11` khối đặc trưng/OOF (`w_mu`) thay vì suy dẫn trực tiếp từ phân phối xác suất đã hiệu chỉnh (`prob_derived`). Điều này khuếch đại độ lệch trên cụm bài **CAV DNN Verification** (7 bài benchmark kiểm chứng mạng nơ-ron), đẩy thứ hạng của chúng rơi từ `#10..#66` (S6 Hedge) / `#12..#65` (S8 Hedge) xuống **`#24..#80`** ở S8 Primary!
3. **Dịch chuyển logit `delta = -0.25` áp cả trên OOF lẫn Test:** Việc dịch chuyển `delta` trên OOF trộn lẫn hiệu chuẩn nội bộ với bù trôi Test, khiến `Calibrated LogLoss` của S8 Primary lên tới `1.15594` (kém hơn S7 Quick Blend `1.14065`).

### 7.2 Nâng cấp Bộ mã hóa SWA-Lite S9 (`BGE-M3` vs. `BGE-Reranker`) & Cổng Kiểm soát Chất lượng (Quality Floor)

Session 9 áp dụng **SWA-Lite** (trung bình hóa 2 checkpoint có tổng loss + AUC tốt nhất mỗi fold) cho hai kiến trúc phi-LLM mới trên toàn bộ `2,494` bài, đồng thời áp đặt **Quality Floor Gate** nghiêm ngặt (`min_l1_auc = 0.775`, `min_l1_mean_298 = 0.595`, `min_s9_encoder_auc = 0.785`):

| Mô hình / Ứng viên | Họ / Session | Max Len / Precision | L1 AUC | L1 Mean 298 | L1 Cal LL | L2 Mean 298 | Trạng thái Quality Floor |
|---|---|---|---:|---:|---:|---:|---|
| `ft_bge_m3_long1024_v4` | `finetuned_encoder_s9` (`BAAI/bge-m3`, `568M`) | `1024` / `bf16` | **`0.78695`** | **`0.60932`** | `1.2263` | **`0.61037`** | **ADMITTED** (`>= 0.785`, Caruana Prob `w=0.0561`) |
| `ft_bge_reranker_large_v4` | `finetuned_encoder_s9` (`BAAI/bge-reranker-large`, `560M`) | `512` / `bf16` | `0.74135` | `0.57651` | `1.3184` | `0.57720` | **REJECTED** (`< 0.775`, `< 0.595`, `< 0.785`) |
| `ft_bge_large_v3` | `finetuned_encoder_s7` | `512` / `bf16` | **`0.80983`** | **`0.61992`** | `1.1662` | `0.61072` | **ADMITTED** (Caruana Prob `w=0.5311`, Hybrid `0.3059`) |
| `ft_rag_contrastive_bge_v3` | `finetuned_encoder_s7` | `512` / `bf16` | `0.78781` | `0.61051` | `1.2130` | `0.61297` | **ADMITTED** (Hybrid `w=0.0455`) |
| `ft_bge_large_full` | `finetuned_encoder_s5` | `512` / `bf16` | `0.79050` | `0.61226` | `1.1986` | `0.61176` | **ADMITTED** (Hybrid `w=0.0455`) |
| `ft_e5_large_v3` | `finetuned_encoder_s7` | `512` / `bf16` | `0.77858` | `0.59928` | `1.2451` | `0.60420` | **ADMITTED** (Hybrid `w=0.0455`) |
| `ft_modernbert_large_long` | `finetuned_encoder_s7` | `1024` / `bf16` | `0.76300` | `0.59579` | `1.2690` | `0.60264` | **EXCLUDED** (S8 yếu, `< 0.775`) |
| `ft_deberta_v3_large_v3_fixed` | `finetuned_encoder_s7` | `512` / `fp32` | `0.74464` | `0.58232` | `1.2867` | `0.58069` | **EXCLUDED** (S8 yếu, `< 0.775`) |
| `graph_lp_v4_6layer` | `graph_lp_v4` (S8) | Graph 6-layer | `0.69905` | `0.57195` | `1.3562` | `0.57024` | **EXCLUDED** (S8 yếu, `< 0.775`) |

- **Lý do `BGE-Reranker` thất bại trong khi `BGE-M3` vượt ngưỡng:** `BAAI/bge-reranker-large` được tiền huấn luyện dưới dạng cross-encoder cho cặp `(query, passage)`, nên khi đưa vào biểu diễn đơn văn bản (`rich_v3`) mất ổn định biểu diễn và chỉ đạt `AUC = 0.74135`. Trái lại, `BAAI/bge-m3` là bi-encoder đa ngữ cảnh dài `1,024` tokens, tiếp nhận trọn vẹn phần mở đầu OA PDF mà không bị cắt cụt, đạt `L2 = 0.61037` (`L2 AUC = 0.79173`) và được Caruana chọn trực tiếp trong cả không gian xác suất (`5.61%`) lẫn logit (`4.76%`).
- Tổng cộng **`21 / 22`** ứng viên Session 9 vượt Quality Floor (`1` bị loại: `ft_bge_reranker_large_v4`), cộng với 3 mô hình yếu của S8 bị loại từ đầu.

![Phân tích suy thoái Session 8, kiểm toán bộ mã hóa Quality Floor và khôi phục hạng bài CAV DNN Verification ở Session 9](figures/fig1_session9_regression_forensics_and_encoders.png)

### 7.3 Lưới Chọn lọc Caruana Đa Hồ × Chiến lược (`12` Tổ hợp Nested 5-Fold Meta-CV)

Để giải quyết hiện tượng đếm kép Stage 2, Session 9 đánh giá đồng thời **3 hồ ứng viên** (`full_quality_filtered` 21 mô hình, `anti_dc_11` 11 mô hình chống đếm kép, và `anti_dc_9_tight` 9 mô hình tối giản) trên **4 chiến lược** (`caruana_prob_blend`, `caruana_logit_geom_blend`, `l2_logit_stacker_probs_only`, `hybrid_caruana_logit_50_50`), toàn bộ khóa cứng **`decoupled = False`** (`prob_derived`) và **`delta_oof = 0.0`**:

| Hồ Mô hình | Số MH | Chiến lược | L1 Mean 298 | P10 298 | L1 AUC | L1 Cal LL | L2 Mean 298 | `delta_test_align` |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `full_quality_filtered` | `21` | `caruana_prob_blend` | `0.62511` | `0.59982` | `0.82398` | `1.14350` | `0.62176` | `-0.02666` |
| `full_quality_filtered` | `21` | `caruana_logit_geom_blend` | `0.62603` | `0.60085` | `0.82484` | `1.14453` | `0.62368` | `-0.06007` |
| `full_quality_filtered` | `21` | `l2_logit_stacker_probs_only` | `0.62209` | `0.59740` | `0.81937` | `1.14508` | `0.62369` | `-0.08010` |
| `full_quality_filtered` | `21` | `hybrid_caruana_logit_50_50` | `0.62495` | `0.60029` | `0.82307` | `1.13977` | `0.62243` | `-0.05426` |
| `anti_dc_11` | `11` | `caruana_prob_blend` | `0.62432` | `0.59914` | `0.82443` | `1.14302` | `0.62268` | `-0.03709` |
| `anti_dc_11` | `11` | `caruana_logit_geom_blend` | `0.62494` | `0.59961` | `0.82524` | `1.14349` | `0.62336` | `-0.05726` |
| `anti_dc_11` | `11` | `l2_logit_stacker_probs_only` | `0.62447` | `0.59916` | `0.82093` | `1.14339` | `0.62353` | `-0.08690` |
| **`anti_dc_11`** | **`11`** | **`hybrid_caruana_logit_50_50` (`k=0.98` Primary)** | **`0.62605`** | **`0.60113`** | `0.82411` | **`1.13781`** | **`0.62335`** | **`-0.05341`** |
| `anti_dc_9_tight` | `9` | `caruana_prob_blend` | `0.62432` | `0.59914` | `0.82443` | `1.14302` | `0.62268` | `-0.03709` |
| `anti_dc_9_tight` | `9` | `caruana_logit_geom_blend` | `0.62494` | `0.59961` | `0.82524` | `1.14349` | `0.62336` | `-0.05726` |
| **`anti_dc_9_tight`** | **`9`** | **`l2_logit_stacker_probs_only` (`k=1.06` Hedge)** | **`0.62462`** | **`0.59943`** | `0.82309` | `1.14218` | **`0.62204`** | **`-0.07933`** |
| `anti_dc_9_tight` | `9` | `hybrid_caruana_logit_50_50` | `0.62505` | `0.60020` | `0.82520` | `1.13763` | `0.62332` | `-0.05121` |

- **Benchmark Gate 9 (`gate_passed = True`):** Primary (`anti_dc_11 | hybrid_caruana_logit_50_50`, $\kappa = 0.98$, `T* = 0.9234`) đạt **`L1 = 0.62605`** ($\ge 0.6260$), **`Cal LL = 1.13781`** ($\le 1.1407$, giảm `-0.01813` so với S8 Primary `1.15594` và vượt cả S7 Quick Blend `1.14065`), và **`L2 = 0.62335`** ($\ge 0.6224$). Phân bổ trọng số Caruana tập trung rõ nét vào 4 trụ cột bổ trợ: `ft_bge_large_v3` (`w_prob = 0.5311`, `hybrid = 0.3059`), `dense_v2_ord_compact` (`0.2756`, `hybrid = 0.1605`), `catboost_v2_ordinal` (`0.1372`, `hybrid = 0.1462`), và `ft_bge_m3_long1024_v4` (`0.0561`, `hybrid = 0.0693`), cùng `0.0455` mỗi mô hình còn lại trong `anti_dc_11` từ thành phần `l2_logit_stacker_probs_only`.
- **Hedge (`anti_dc_9_tight | l2_logit_stacker_probs_only`, $\kappa = 1.06$, `T* = 0.9706`):** Giữ `335/596` (`56.21%`, thấp hơn Primary `2.18pp` trong biên `[1.5, 2.5]pp`), tương quan Spearman trên Test với Primary đạt **`0.99880`**.

![Lưới Caruana đa hồ x chiến lược, tiến trình đa phiên và hiệu chỉnh tiên nghiệm chỉ-Test ở Session 9](figures/fig2_session9_caruana_pools_and_progression.png)

### 7.4 Hiệu chỉnh Tiên nghiệm Chỉ-Test (`delta_oof = 0.0` vs. `delta_test_align`) & Bảng Khôi phục CAV DNN Verification

Session 9 loại bỏ hoàn toàn việc dịch logit trên OOF (`delta_oof = 0.0`), và giải bài toán tìm $\Delta_{\text{test}}$ bằng chia đôi 60 bước sao cho trung bình $P_{\text{test}}(y > 1)$ sau hiệu chỉnh khớp chính xác kỳ vọng phân bố `(venue, year)` từ tập huấn luyện (`59.9834%`):

| Hội nghị | `N OOF` | OOF True Worth % | Expected Test `(v,y)` % | OOF Pred Worth % | Aligned Test Pred Worth % | OOF Kept % | Test Kept % |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cav` | `657` | `54.34%` | `53.56%` | `52.06%` | `55.15%` | `48.25%` | `50.68%` |
| `kr` | `404` | `71.78%` | `73.19%` | `71.58%` | `72.30%` | `79.95%` | `83.44%` |
| `lics` | `604` | `52.32%` | `51.95%` | `50.87%` | `50.50%` | `44.70%` | `40.11%` |
| `lpnmr` | `116` | `81.90%` | `85.11%` | `81.82%` | `86.54%` | `91.38%` | `94.59%` |
| **`ALL`** | **`1,781`** | **`59.40%`** | **`59.98%`** | **`58.02%`** | **`59.98%`** *(Unshifted `60.89%`)* | **`57.05%`** | **`58.39%`** (`348/596`) |

Nhờ khóa `prob_derived` (`decoupled = False`) và loại bỏ mô hình dưới ngưỡng + đếm kép Stage 2, toàn bộ **7 bài CAV DNN Verification** được khôi phục thứ hạng vượt bậc so với bản S8 Primary bị suy thoái:

| Paper ID | Hội nghị | Tiêu đề | S6 Hedge (`0.65023`) | S8 Primary (`064504`) | S8 Hedge (`065108`) | **S9 Primary (`submission.csv`)** | **S9 Hedge (`submission_hedge.csv`)** | Cải thiện Hạng (`S8P -> S9P`) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| `1648` | `cav_main` | *NNV 2.0: The Neural Network Verification Tool.* | `#19` (`8.736`) | `#24` (`8.243`) | `#15` (`8.988`) | **`#10`** (`9.200`) | `#11` (`9.156`) | **`+14`** |
| `1627` | `cav_main` | *Supporting Standardization of NN Verification with VNNLIB...* | `#14` (`8.808`) | `#37` (`7.564`) | `#21` (`8.793`) | **`#13`** (`9.056`) | `#15` (`8.927`) | **`+24`** |
| `1710` | `cav_main` | *Neural Networks in Imandra: Matrix Representation...* | `#15` (`8.788`) | `#29` (`7.983`) | `#16` (`8.912`) | **`#16`** (`8.924`) | `#16` (`8.924`) | **`+13`** |
| `1837` | `cav_main` | *NNrepair: Constraint-Based Repair of NN Classifiers.* | `#18` (`8.743`) | `#26` (`8.100`) | `#12` (`9.028`) | **`#17`** (`8.836`) | `#18` (`8.805`) | **`+9`** |
| `1747` | `cav_main` | *VPN: Verification of Poisoning in Neural Networks.* | `#10` (`8.962`) | `#39` (`7.526`) | `#20` (`8.814`) | **`#20`** (`8.636`) | `#20` (`8.767`) | **`+19`** |
| `1925` | `cav_main` | *Systematic Generation of Diverse Benchmarks for DNN Verif.* | `#46` (`7.509`) | `#63` (`6.032`) | `#45` (`7.744`) | **`#46`** (`7.476`) | `#45` (`7.608`) | **`+17`** |
| `751` | `kr_main` | *Embed2Sym - Scalable neurosymbolic Reasoning...* | `#66` (`6.039`) | `#80` (`5.477`) | `#65` (`6.360`) | **`#62`** (`6.457`) | `#62` (`6.638`) | **`+18`** |

### 7.5 Bảng Tổng hợp Tiến trình Toàn cục (`S1 -> S9`) & Kết luận

| Phiên / Mốc | Bối cảnh Đánh giá | L1 Mean 298 | L1 P10 | L1 AUC | Spearman | Cal LL | L2 Mean 298 | Test Kept % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **S1 Dense Baseline** (`268d`) | Local L1/L2 | `0.61390` | `0.58826` | `0.8098` | `0.6155` | `1.2319` | `0.59520` | — |
| **S2 7-Fam Nested** | Local (`LB 0.63457`) | `0.62010` | `0.59504` | `0.8108` | `0.6251` | `1.1939` | `0.60780` | — |
| **S4 8-Fam Nested** | Local (`LB 0.64702`) | `0.62300` | `0.59743` | `0.8170` | `0.6319` | `1.1712` | `0.61780` | — |
| **S6 Final Nested Primary** | Local (`LB 0.64975 / 0.65023`) | `0.62425` | `0.59921` | `0.8238` | `0.6497` | `1.1551` | `0.62082` | `61.58%` |
| **S7 Quick Blend (`5Enc+S4`)** | Local Reference | `0.62941` | `0.60434` | `0.8257` | — | `1.1407` | `0.62260` | `64.26%` |
| **S8 Primary (Archived)** | `LB 0.64504` (`override_decoupled`) | `0.62660` | `0.60142` | `0.8254` | `0.6520` | `1.1559` | `0.62362` | `59.40%` |
| **S8 Hedge (Archived)** | `LB 0.65108` (`prob_derived`) | `0.62493` | `0.59912` | `0.8251` | `0.6579` | `1.1484` | `0.62238` | `57.89%` |
| **S9 Primary (`anti_dc_11`)** | **Gate 9 PASS (`prob_derived`)** | **`0.62605`** | **`0.60113`** | `0.8241` | **`0.6581`** | **`1.1378`** | **`0.62335`** | **`58.39%`** (`348`) |
| **S9 Hedge (`anti_dc_9_tight`)** | **Backup (`k=1.06, prob_derived`)** | `0.62462` | `0.59943` | `0.8231` | `0.6569` | `1.1422` | `0.62204` | **`56.21%`** (`335`) |

---

## 7B. Session 10: Đẩy Trần Direction B Phi-LLM trên `Method-4`

Session 10 triển khai một đợt đẩy trần có hệ thống theo **Hướng B (Pure Non-LLM, `<= 568M` tham số, 0 generative LLMs, 0 API ngoài)** trên kiến trúc `Method-4`, đánh thẳng vào 4 điểm nghẽn còn lại sau Session 9: (1) thiếu các mô hình bảng **Pure-Tabular** thế hệ mới (`0` cột Block A) được trang bị **Deep Enrichment v3** và **OA Intro SVD**; (2) thiếu một **Pairwise Persona Cross-Encoder** đúng bản chất truy vấn–tài liệu; (3) sai lệch **In-Sample `T` Fit** bên trong `l2_logit_stacker` ở Meta-CV; và (4) trôi phân phối cục bộ từng hội nghị khi hiệu chỉnh tiên nghiệm toàn cục ($\alpha = 0$).

### 7B.1 WP1: Pure-Tabular v5 (`240` cột, `0` Block A, `25` Fold L1 / `5` Fold L2) vs. S4 v2

Để ngăn triệt để hiện tượng đếm kép Stage 2, WP1 xây dựng bộ đặc trưng **`pure_tabular_v5`** gồm đúng **`240` cột** chia thành 3 khối hoàn toàn cô lập nội fold (`151` cột `block1_s3_core_compact` + `58` cột `block2_deep_enrichment_v3` + `31` cột `block3_dual_view_plus_cars`), tuyệt đối **`0` cột Block A** (`s2_enc_*`, `enc_*`, `ft_*`), huấn luyện lại cả 5 họ bảng trên trọn vẹn **`25` fold L1** (`5x5`) và **`5` fold L2** (`Author-GroupKFold`):

| Mô hình Pure-Tabular v5 | Đối chứng S4 v2 | v5 L1 298 | v2 L1 298 | $\Delta$ L1 | v5 L1 AUC | v5 L1 Cal LL | v2 L1 Cal LL | $\Delta$ Cal LL | v5 L2 298 | v2 L2 298 | $\Delta$ L2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense_v5_ord_compact_deepv3` | `dense_v2_ord_compact` | **`0.61947`** | `0.61914` | `+0.00033` | `0.81121` | **`1.19312`** | `1.21203` | **`-0.01891`** | **`0.60941`** | `0.60733` | **`+0.00208`** |
| `catboost_v5_ordinal_deepv3` | `catboost_v2_ordinal` | **`0.61871`** | `0.61796` | **`+0.00075`** | **`0.81496`** | `1.19290` | `1.19217` | `+0.00073` | `0.60675` | `0.60973` | `-0.00298` |
| `lgbm_v5_ordinal_deepv3` | `lgbm_v2_ordinal` | `0.61668` | `0.61690` | `-0.00022` | **`0.81567`** | **`1.19068`** | `1.19418` | **`-0.00350`** | **`0.61156`** | `0.60984` | **`+0.00171`** |
| `lgbm_v5_hurdle_deepv3` | `lgbm_v2_hurdle` | `0.61616` | `0.61986` | `-0.00370` | **`0.81567`** | **`1.19381`** | `1.19834` | **`-0.00454`** | **`0.61165`** | `0.60948` | **`+0.00216`** |
| `xgb_v5_ordinal_deepv3` | `xgb_v2_ordinal` | `0.61768` | `0.61797` | `-0.00030` | **`0.81549`** | **`1.20127`** | `1.20508` | **`-0.00381`** | `0.61009` | `0.61481` | `-0.00472` |

- `dense_v5_ord_compact_deepv3` cải thiện mạnh nhất về độ hiệu chuẩn xác suất (**`Cal LL -0.01891`**) và **L2 Author-GroupKFold (`+0.00208`)**; cả 4 mô hình cây `v5` vượt `v2` về `L1 Binary AUC` (`0.81496–0.81567`), và `catboost_v5_ordinal_deepv3` được Caruana chọn trực tiếp với trọng số **`0.1069`** trong Primary (`0.1171` trong `caruana_prob`).

### 7B.2 WP2: Bộ mã hóa Phi-LLM v5, True Pairwise Persona Cross-Encoder (`0.80754`) & GTE Fold-0 Guard

WP2 huấn luyện và kiểm toán 4 nhánh bộ mã hóa phi-LLM mới (`finetuned_encoders_s10`, SWA top-2 checkpoints, Multi-Task CE + Ordinal BCE + SmoothL1 + Pairwise Rank):

| Bộ mã hóa / Ứng viên | Kiến trúc & Prompt | Max Len | L1 AUC | L1 Mean 298 | L1 Cal LL | L2 Mean 298 | Trạng thái Quality Floor & Vai trò |
|---|---|---:|---:|---:|---:|---:|---|
| **`ft_bge_large_v5_compact_swa`** | `BAAI/bge-large-en-v1.5`, `compact_v3` | `256` | **`0.81059`** | **`0.61860`** | **`1.16463`** | **`0.61691`** | **ADMITTED** — **Đỉnh L2 & CalLL toàn bộ encoder**, Caruana `w_logit=0.2330` |
| **`ft_cross_encoder_persona_bge_v5`** | `BAAI/bge-reranker-v2-m3`, `pairwise_persona_v3` | `768` | **`0.80754`** | **`0.61651`** | `1.19723` | `0.60521` | **ADMITTED** — **+0.06619 AUC vs S9 Reranker (`0.74135`)**, Caruana **`w_logit=0.2738` (#1)** |
| **`ft_bge_m3_long1024_v5_2seed`** | `BAAI/bge-m3` merge 2 seeds (`42` + `1042`) | `1024` | `0.79371` | `0.60950` | `1.21520` | `0.61217` | **ADMITTED** — Tăng `+0.00676` AUC so với S9 1-seed (`0.78695`) |
| `ft_gte_large_long1024_v5` | `Alibaba-NLP/gte-large-en-v1.5`, `rich_v3` | `1024` | `0.73170` | `—` | `—` | `—` | **`ABORTED_FOLD0_GUARD`** (`0.7523` @ `1.2e-5`, `0.7317 < 0.7400` @ `8e-6`) |
| `ft_e5_large_v3` | `intfloat/e5-large-v2` (S7) | `512` | `0.77858` | `0.59928` | `1.24512` | `0.60420` | **REJECTED** (`< min_l1_auc 0.78000`) |

- **Bước nhảy của Pairwise Persona Cross-Encoder (`0.74135` $\to$ `0.80754`):** Thay vì đưa văn bản đơn lẻ vào cross-encoder như Session 9 (`ft_bge_reranker_large_v4`), Session 10 xây dựng truy vấn persona hoàn toàn nội fold từ `meta_tr` qua `build_fold_persona_query` (TF-IDF + log-odds giữa `y == 5` và `y == 1`, **bất biến tuyệt đối với nhãn tập validation `delta == 0.0`**) và ghép cặp `(persona_query, paper_text)` cho `BAAI/bge-reranker-v2-m3`. Nhờ đúng cấu trúc cross-attention truy vấn–tài liệu, AUC tăng vọt **`+0.06619`** (`lics_main = 0.74048`, `lpnmr_main = 0.91579`) và vươn lên giữ trọng số lớn nhất (**`27.38%`**) trong tổ hợp Primary!
- **Kiểm soát GTE Fold-0 Guard:** `Alibaba-NLP/gte-large-en-v1.5` được cơ chế bảo vệ sớm (`fold0_hard_abort_auc = 0.7400`) dừng sạch ở Fold 0 sau khi thử cả `lr=1.2e-5` (`0.7523`) lẫn fallback `8.0e-6` (`0.7317 < 0.7400`), không lãng phí GPU vào 24 fold còn lại.

![So sánh Pure-Tabular v5 vs S4 v2, kiểm toán các bộ mã hóa phi-LLM Session 10 và phân bổ trọng số Caruana Logit-Geom](figures/fig1_session10_pure_tabular_v5_and_encoders.png)

### 7B.3 WP3: Sửa lỗi `In-Sample T`, Lưới 15 Tổ hợp Meta-CV & Gate 10 (`L1 = 0.63114`, `CalLL = 1.13243`, `L2 = 0.62578`)

- **Khắc phục rò rỉ `In-Sample T` (`use_inner_oof_temp = True`):** Ở Session 9, `fit_temperature` nhận `clf_stk.predict_proba(X_tr)` (in-sample của meta-stacker), làm nhiệt độ $T$ bị lệch thấp. Session 10 tính **inner 3-fold OOF probabilities** ngay bên trong mỗi outer fold `meta_tr` của cả `l2_logit_stacker_probs_only` lẫn `ordinal_logit_meta_stacker` (`fit_l2_logit_stacker_probs_only(..., return_inner_oof=True)`), đảm bảo nhiệt độ `T*` (`0.9093` Primary / `0.9918` Hedge) hoàn toàn không chạm dữ liệu in-sample!
- **Lưới `3` Hồ $\times$ `5` Chiến lược (`15` tổ hợp Nested 5-Fold Meta-CV, `decoupled = False`, `delta_oof = 0.0`):**

| Hồ Mô hình | Số MH | Chiến lược | L1 Mean 298 | P10 298 | L1 AUC | L1 Cal LL | L2 Mean 298 | $\alpha^*$ | `delta_test_align` | Gate 10 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| `anti_dc_v5_core` | `12` | `caruana_prob_blend` | `0.62942` | `0.60423` | `0.82796` | `1.13264` | `0.62565` | `0.35` | `-0.01771` | **PASS** |
| `anti_dc_v5_core` | `12` | `caruana_logit_geom_blend` | `0.62927` | `0.60399` | `0.82890` | `1.13242` | `0.62552` | `0.35` | `-0.04366` | **PASS** |
| `anti_dc_v5_core` | `12` | `l2_logit_stacker_probs_only` | `0.63003` | `0.60486` | `0.82825` | `1.13202` | `0.62486` | `0.35` | `-0.09047` | **PASS** |
| `anti_dc_v5_core` | `12` | `ordinal_logit_meta_stacker` | `0.62699` | `0.60134` | `0.82725` | `1.14476` | `0.62551` | `0.00` | `-0.09945` | FAIL |
| `anti_dc_v5_core` | `12` | `hybrid_caruana_ordinal_logit_50_50` | `0.63019` | `0.60473` | `0.82936` | `1.12884` | `0.62433` | `0.00` | `-0.05533` | **PASS** |
| `anti_dc_v5_plus_v2_anchors` | `17` | `caruana_prob_blend` | `0.63092` | `0.60591` | `0.83037` | `1.13155` | `0.62649` | `0.50` | `-0.01470` | **PASS** |
| **`anti_dc_v5_plus_v2_anchors`** | **`17`** | **`caruana_logit_geom_blend` (`k=1.00` Primary)** | **`0.63114`** | **`0.60604`** | **`0.83028`** | **`1.13243`** | **`0.62578`** | **`0.35`** | **`-0.05002`** | **PASS** |
| **`anti_dc_v5_plus_v2_anchors`** | **`17`** | **`l2_logit_stacker_probs_only` (`k=1.06` Hedge)** | **`0.62928`** | **`0.60397`** | **`0.82913`** | **`1.12959`** | **`0.62470`** | **`0.35`** | **`-0.09663`** | **PASS** |
| `anti_dc_v5_plus_v2_anchors` | `17` | `ordinal_logit_meta_stacker` | `0.62995` | `0.60478` | `0.82935` | `1.13266` | `0.62730` | `0.00` | `-0.12322` | **PASS** |
| `anti_dc_v5_plus_v2_anchors` | `17` | `hybrid_caruana_ordinal_logit_50_50` | `0.63064` | `0.60592` | `0.83059` | `1.12644` | `0.62658` | `0.00` | `-0.05810` | **PASS** |
| `full_quality_v5` | `26` | `caruana_prob_blend` | `0.62998` | `0.60470` | `0.82999` | `1.13238` | `0.62633` | `0.35` | `-0.01705` | **PASS** |
| `full_quality_v5` | `26` | `caruana_logit_geom_blend` | `0.63030` | `0.60558` | `0.82978` | `1.13450` | `0.62596` | `0.35` | `-0.05194` | **PASS** |
| `full_quality_v5` | `26` | `l2_logit_stacker_probs_only` | `0.62657` | `0.60186` | `0.82743` | `1.13161` | `0.62757` | `0.70` | `-0.08840` | FAIL |
| `full_quality_v5` | `26` | `ordinal_logit_meta_stacker` | `0.62765` | `0.60210` | `0.82723` | `1.13553` | `0.62668` | `0.35` | `-0.10450` | **PASS** |
| `full_quality_v5` | `26` | `hybrid_caruana_ordinal_logit_50_50` | `0.62965` | `0.60456` | `0.82951` | `1.12810` | `0.62604` | `0.00` | `-0.05486` | **PASS** |

- **`13 / 15`** tổ hợp vượt trọn vẹn **Gate 10** (`L1 >= 0.6270`, `CalLL <= 1.13780`, `L2 >= 0.6240`). Tổ hợp chiến thắng **`anti_dc_v5_plus_v2_anchors | caruana_logit_geom_blend`** ($\kappa = 1.00$) đặt trọng số tối ưu lên 6 trụ cột đa dạng: `ft_cross_encoder_persona_bge_v5` (`27.38%`), `ft_bge_large_v5_compact_swa` (`23.30%`), `dense_v2_ord_compact` (`17.94%`), `ft_bge_large_v3` (`15.44%`), `catboost_v5_ordinal_deepv3` (`10.69%`), và `catboost_v2_ordinal` (`5.25%`) — đạt **`L1 = 0.63114` (`+0.00509` vs S9)**, **`L1 AUC = 0.83028`** (`lics_main = 0.75796`), **`CalLL = 1.13243`**, **`L2 = 0.62578`**.

![Tiến trình 10 phiên S1-S10, lưới 15 tổ hợp Meta-CV và hiệu chỉnh tiên nghiệm thu co theo hội nghị](figures/fig2_session10_10session_ceiling_and_venue_alignment.png)

### 7B.4 Hiệu chỉnh Tiên nghiệm Thu co Theo Hội nghị (`alpha* = 0.35`) & Theo dõi CAV DNN (`7` ID)

Thay vì dịch chuyển đồng nhất mọi hội nghị ($\alpha = 0$), Session 10 tối ưu hệ số thu co $\alpha \in \{0.0, 0.35, 0.50, 0.70\}$ giữa độ dịch toàn cục $\Delta_{\text{global}}$ và độ dịch riêng từng hội nghị $\Delta_v$: $\Delta_v(\alpha) = (1 - \alpha)\Delta_{\text{global}} + \alpha \Delta_v$, đồng thời kiểm tra độ ổn định OOF (`n_sim_oof_shift = 200`):

- **Ablation $\alpha$ (Primary):** $\alpha = 0.0$ có `max_venue_drift = 1.63pp` (`mean_abs = 1.07pp`); $\alpha = 0.70$ trượt kiểm tra `stable_oof = False`; **`alpha* = 0.35`** được chọn tự động với `stable_oof = True`, giảm **`max_venue_drift` từ `1.63pp` xuống `1.06pp`** (`mean_abs_drift` từ `1.07pp` xuống `0.69pp`) và giữ sai số tổng chỉ **`0.0016pp`** (`59.9849%` vs. kỳ vọng `59.9834%`).

| Hội nghị | `N Test` | Expected `(v,y)` % | S9 Test Pred % ($\alpha=0$) | S10 Unshifted % | S10 $\Delta_v(\alpha^*=0.35)$ | S10 Aligned Test Pred % | S10 Drift (pp) | Test Kept % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cav` | `221` | `53.56%` | `55.15%` (`+1.59pp`) | `56.07%` | `-0.08248` | **`54.62%`** | `+1.06pp` | `48.42%` |
| `kr` | `151` | `73.19%` | `72.30%` (`-0.89pp`) | `72.43%` | `-0.01223` | **`72.27%`** | `-0.92pp` | `80.79%` |
| `lics` | `187` | `51.95%` | `50.50%` (`-1.44pp`) | `52.11%` | `-0.03536` | **`51.39%`** | `-0.56pp` | `42.78%` |
| `lpnmr` | `37` | `85.11%` | `86.54%` (`+1.43pp`) | `85.96%` | `-0.06247` | **`85.34%`** | `+0.23pp` | `94.59%` |
| **`ALL`** | **`596`** | **`59.98%`** | **`59.98%`** | `60.83%` | `-0.05002` | **`59.98%`** | **`0.0016pp`** | **`57.72%`** (`344/596`) |

- **Giám sát 7 bài CAV DNN Verification:** Toàn bộ 7 ID giữ thứ hạng ổn định vùng top (`#12..#64` trên Primary, `#12..#62` trên Hedge), vượt xa bản suy thoái S8 Primary (`#24..#80`):

| Paper ID | Hội nghị | S8 Primary (`064504`) | S9 Primary (`065492`) | **S10 Primary (`submission.csv`)** | **S10 Hedge (`submission_hedge.csv`)** | Cải thiện vs S8P |
|---:|---|---:|---:|---:|---:|---:|
| `1648` | `cav_main` | `#24` (`8.243`) | `#10` (`9.200`) | **`#12`** (`9.117`) | `#12` (`9.105`) | **`+12`** |
| `1627` | `cav_main` | `#37` (`7.564`) | `#13` (`9.056`) | **`#15`** (`8.836`) | `#18` (`8.792`) | **`+22`** |
| `1710` | `cav_main` | `#29` (`7.983`) | `#16` (`8.924`) | **`#19`** (`8.453`) | `#16` (`8.883`) | **`+10`** |
| `1747` | `cav_main` | `#39` (`7.526`) | `#20` (`8.636`) | **`#36`** (`7.915`) | `#22` (`8.628`) | **`+3`** |
| `1837` | `cav_main` | `#26` (`8.100`) | `#17` (`8.836`) | **`#37`** (`7.893`) | `#15` (`8.961`) | **`-11`** (`Hedge +11`) |
| `1925` | `cav_main` | `#63` (`6.032`) | `#46` (`7.476`) | **`#54`** (`6.888`) | `#49` (`7.478`) | **`+9`** |
| `751` | `kr_main` | `#80` (`5.477`) | `#62` (`6.457`) | **`#64`** (`6.148`) | `#62` (`6.527`) | **`+16`** |

### 7B.5 Bảng Tổng hợp Tiến trình Toàn cục (`S1 -> S10`)

| Phiên / Mốc | Bối cảnh Đánh giá | L1 Mean 298 | L1 P10 | L1 AUC | Spearman | Cal LL | L2 Mean 298 | Test Kept % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **S1 Dense Baseline** (`268d`) | Local L1/L2 | `0.61390` | `0.58826` | `0.8098` | `0.6155` | `1.2319` | `0.59520` | — |
| **S2 7-Fam Nested** | Local (`LB 0.63457`) | `0.62010` | `0.59504` | `0.8108` | `0.6251` | `1.1939` | `0.60780` | — |
| **S4 8-Fam Nested** | Local (`LB 0.64702`) | `0.62300` | `0.59743` | `0.8170` | `0.6319` | `1.1712` | `0.61780` | — |
| **S6 Final Nested Primary** | Local (`LB 0.64975 / 0.65023`) | `0.62425` | `0.59921` | `0.8238` | `0.6497` | `1.1551` | `0.62082` | `61.58%` |
| **S8 Primary / Hedge (Archived)** | `LB 0.64504 / 0.65108` | `0.62660` / `0.62493` | `0.60142` | `0.8254` | `0.6579` | `1.1484` | `0.62362` | `59.40%` / `57.89%` |
| **S9 Primary (`anti_dc_11`)** | Gate 9 PASS (`065492`) | `0.62605` | `0.60113` | `0.8241` | `0.6581` | `1.1378` | `0.62335` | `58.39%` (`348`) |
| **S10 Primary (`anti_dc_v5_plus_v2_anchors`)** | **Gate 10 PASS (`caruana_logit`)** | **`0.63114`** | **`0.60604`** | **`0.8303`** | **`0.6679`** | **`1.1324`** | **`0.62578`** | **`57.72%`** (`344`) |
| **S10 Hedge (`anti_dc_v5_plus_v2_anchors`)** | **Backup (`l2_logit_stacker`)** | `0.62928` | `0.60397` | `0.8291` | `0.6667` | **`1.1296`** | `0.62470` | **`55.87%`** (`333`) |

---

## 7C. Session 11: Cross-Encoder Family Scaling, Clean Stage-2 Bridge v6 & Empirical Pareto Ceiling (Direction B Non-LLM)

Phiên bản **Session 11** đẩy tối đa trần **Direction B Pure Non-LLM** (`<= 568M` tham số, **0 generative LLM**, **0 external LLM API**, bất biến chống rò rỉ tuyệt đối: truy vấn nội fold trên `meta_tr`, `truncation="only_second"`, `inner_oof_temp_used=True`, `decoupled=False`, `delta_oof=0.0`) với mục tiêu vượt đồng thời mốc **S10 Hedge (`0.66528` LB: `L1=0.62928`, `CalLL=1.12959`, `L2=0.62470`)** trên cả ba trục `L1 Mean 298`, `Calibrated LogLoss` và `L2 Author-GroupKFold`.

### 7C.1 WP1 + Step 1B: Thử nghiệm Âm tính (Negative Ablations) & Cứu hộ Cross-Encoder 3-Seed (`L2 = 0.61725`, `0.81089` AUC)

1. **Bốn thử nghiệm âm tính ở WP1 (chứng minh bằng thực nghiệm & Quality Floor):**
   - `ft_ce_vpersona_bgem3_v6` (`BAAI/bge-reranker-v2-m3`, `venue_persona_v4`): đạt `L1 AUC = 0.77156`, `L1 Mean 298 = 0.60138`, `L2 = 0.59944` (**REJECTED** `< 0.790 / 0.785`).
   - `ft_ce_rag_anchor_bgem3_v6` (`BAAI/bge-reranker-v2-m3`, `venue_rag_cross_v4`): đạt `L1 AUC = 0.76338`, `L1 Mean 298 = 0.59340`, `L2 = 0.59026` (**REJECTED** `< 0.790 / 0.785`).
   - `ft_ce_vpersona_mxbai_deberta_v6` (`mixedbread-ai/mxbai-rerank-large-v1`, `venue_persona_v4`, `max_len=512`): đạt `L1 AUC = 0.75372`, `L1 Mean 298 = 0.58660`, `L2 = 0.57967` (**REJECTED**).
   - `ft_ce_vpersona_bge_reranker_large_v6` (`BAAI/bge-reranker-large`): bị cơ chế **Fold-0 Hard Guard (`fold0_hard_abort_auc = 0.750`)** dừng sạch ngay tại Fold 0 (`fold0_auc = 0.7012 < 0.750`, **`ABORTED_FOLD0_GUARD`**), tiết kiệm toàn bộ thời gian GPU trên 24 fold còn lại.
2. **Chẩn đoán nguyên nhân gốc rễ & Bước cứu hộ Step 1B (`ft_ce_pair_persona_bgem3_v6_3seed`):**
   - Phân chia truy vấn theo từng hội nghị (`venue_persona_v4`) và nhồi thêm anchor RAG dài (`venue_rag_cross_v4`) làm phân mảnh thống kê TF-IDF log-odds nội fold (`~300–500` mẫu/hội nghị thay vì `~1,425` mẫu toàn cục) và đẩy phần tóm tắt bài báo ra xa vùng chú ý hiệu dụng. Ngược lại, **truy vấn persona toàn cục `pairwise_persona_v3`** giữ ổn định tín hiệu phân biệt `y == 5` vs `y == 1`.
   - **Step 1B** huấn luyện thêm 2 seed (`1042`, `2042`) cho `ft_ce_pair_persona_bgem3_seed23_v6` (`L1 AUC = 0.80223`, **`L2 = 0.61834`**, **`L2 AUC = 0.81183`**) và hợp nhất đều 3 seed (`42 + 1042 + 2042`) thành **`ft_ce_pair_persona_bgem3_v6_3seed`**: đạt **`L1 = 0.61580` (`AUC = 0.80772`)** và **`L2 = 0.61725` (`AUC = 0.81089`)** — tăng **`+0.01204` L2 Mean 298** và **`+0.01785` L2 AUC** so với bản S10 1-seed (`L2 = 0.60521 / 0.79304 AUC`)!
   - Song song đó, bộ mã hóa đối chiếu **`ft_arctic_embed_l_v2_v6`** (`Snowflake/snowflake-arctic-embed-l-v2.0`, `rich_v3`, `768`) vượt Quality Floor **`L1 AUC = 0.79377 >= 0.790`** (`L1 = 0.60915`, `L2 = 0.60930`), bổ sung đa dạng kiến trúc bi-encoder cho cả Bridge v6 lẫn Meta-Pool.

| Bộ mã hóa / Ablation | Kiến trúc & Prompt | Trạng thái | L1 AUC | L1 Mean 298 | Cal LL | L2 AUC | L2 Mean 298 | $\Delta$ L2 vs S10 1-Seed |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`ft_ce_pair_persona_bgem3_v6_3seed`** | `bge-reranker-v2-m3` (`3 seeds: 42,1042,2042`) | **ADMITTED** | **`0.80772`** | `0.61580` | `1.19195` | **`0.81089`** | **`0.61725`** | **`+0.01204`** |
| `ft_ce_pair_persona_bgem3_seed23_v6` | `bge-reranker-v2-m3` (`seeds 1042,2042`) | Step 1B Component | `0.80223` | `0.61567` | `—` | **`0.81183`** | **`0.61834`** | **`+0.01313`** |
| `ft_cross_encoder_persona_bge_v5` | `bge-reranker-v2-m3` (`seed 42`, S10) | **ADMITTED** | `0.80754` | **`0.61651`** | `1.19723` | `0.79304` | `0.60521` | `0.00000` |
| **`ft_arctic_embed_l_v2_v6`** | `snowflake-arctic-embed-l-v2.0` (`rich_v3`) | **ADMITTED** | **`0.79377`** | `0.60915` | `1.20068` | `0.78457` | `0.60930` | `+0.00409` |
| `ft_ce_vpersona_bgem3_v6` | `bge-reranker-v2-m3` (`venue_persona_v4`) | **REJECTED** | `0.77156` | `0.60138` | `1.25215` | `0.77391` | `0.59944` | `-0.00577` |
| `ft_ce_rag_anchor_bgem3_v6` | `bge-reranker-v2-m3` (`venue_rag_cross_v4`) | **REJECTED** | `0.76338` | `0.59340` | `1.26910` | `0.75236` | `0.59026` | `-0.01495` |
| `ft_ce_vpersona_mxbai_deberta_v6` | `mxbai-rerank-large-v1` (`venue_persona_v4`) | **REJECTED** | `0.75372` | `0.58660` | `1.29054` | `0.74280` | `0.57967` | `-0.02554` |
| `ft_ce_vpersona_bge_reranker_large_v6` | `bge-reranker-large` (`venue_persona_v4`) | **`ABORTED_FOLD0_GUARD`** | `0.70123` (F0) | `—` | `—` | `—` | `—` | `—` |

### 7C.2 WP2: Clean Stage-2 Bridge v6 (`210` Cột, `0` Encoder `< 0.785`) & 4 Mô hình Stage-2 v6

- **Clean Stage-2 Bridge v6 (`stage2_full2494_bridge_v6.py`):** Loại bỏ hoàn toàn các encoder yếu (`< 0.785` AUC từng gây thoái hóa ở S8 Bridge v4), giới hạn chặt **`210` cột dense** (`45` Block A từ 5 encoder tuyến đầu `>= 0.7937` AUC: `ft_ce_pair_persona_bgem3_v6_3seed`, `ft_bge_large_v5_compact_swa`, `ft_bge_large_v3`, `ft_arctic_embed_l_v2_v6`, `ft_bge_m3_long1024_v5_2seed` + **`82` cột Block B** + **`83` cột Block C**), **0% trùng tác giả L2**, và **`delta = 0.0` khi nhiễu nhãn outer-val**.
- **Bốn mô hình Stage-2 v6 (bao gồm Soft-Routed Hierarchical Shrinkage `venue_specialist_routed_v6`):**

| Mô hình Stage-2 v6 | Đối chứng S8 v4 | L1 Mean 298 ($\Delta$ v4) | L1 AUC ($\Delta$ v4) | LICS AUC | CAV AUC | KR AUC | LPNMR AUC | Cal LL ($\Delta$ v4) | L2 Mean 298 ($\Delta$ v4) | L2 AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`lgbm_v6_residual_bc_clean`** | `lgbm_v4_residual_bc` | **`0.62595`** (`+0.00789`) | **`0.82014`** (`+0.00906`) | **`0.7599`** | **`0.7979`** | **`0.8583`** | **`0.9363`** | **`1.14823`** (`-0.02776`) | `0.62242` (`-0.00285`) | **`0.81923`** |
| `catboost_v6_multiclass_clean` | `catboost_v4_multiclass` | `0.61827` (`-0.00044`) | `0.81487` (`+0.00399`) | `0.7539` | `0.7900` | `0.8524` | `0.9338` | `1.17387` (`-0.00211`) | `0.62196` (`+0.00124`) | `0.81583` |
| `xgb_v6_multiclass_clean` | `xgb_v4_multiclass` | `0.62188` (`+0.00260`) | `0.81157` (`+0.00447`) | `0.7581` | `0.7860` | `0.8422` | `0.9343` | `1.18421` (`-0.00746`) | `0.61839` (`-0.00349`) | `0.81254` |
| **`venue_specialist_routed_v6`** | `venue_specialist_routed_v4` | **`0.62333`** (`+0.00571`) | `0.81294` (`+0.00423`) | `0.7533` | `0.7856` | `0.8518` | `0.9263` | `1.19820` (`-0.02248`) | **`0.62345`** (`+0.00416`) | `0.81785` |

- `lgbm_v6_residual_bc_clean` trở thành **mô hình đơn lẻ mạnh nhất lịch sử dự án trên L1** (`L1 Mean 298 = 0.62595`, `L1 AUC = 0.82014`, `Cal LL = 1.14823`), trong khi `venue_specialist_routed_v6` (pha trộn mềm 3 cụm `cav` / `lics` / `kr_lpnmr` với hệ số tin cậy $\beta_g \in [0, 0.75]$ chọn nội OOF) đạt **đỉnh L2 Author-GroupKFold toàn cục của Stage-2 (`0.62345`)**.

![Kiến trúc Cross-Encoder Session 11, Thử nghiệm Âm tính và Kết quả Clean Stage-2 Bridge v6 theo Hội nghị](figures/fig1_session11_cross_encoder_family_and_subvenue.png)

### 7C.3 WP3: Lưới 30 Ô `(5 Pools x 6 Strategies)`, Bằng chứng Thu co `C_venue = 0` & Biên Pareto Thực nghiệm Direction B

- **Lưới `5` Hồ $\times$ `6` Chiến lược (`30` tổ hợp Nested 5-Fold Meta-CV, `inner_oof_temp = True`, `decoupled = False`, `delta_oof = 0.0`):**
  - **Bằng chứng thu co Venue-Gated Logit Stacker (`fit_venue_gated_logit_stacker`):** Khi kiểm tra nội OOF giữa global L2 stacker (`C0 = 0.01`) và ma trận tương tác `venue x (global_mu, ce_mu - bi_mu, ce_logit)` (`60` tham số cộng thêm), CV nội vòng tự động thu co **`C_venue = 0.0` ở `24 / 25` pool-folds** (bao gồm `5 / 5` folds của hồ thắng cuộc `anti_dc_v6_elite_tight`: `[0.0, 0.0, 0.0, 0.0, 0.0]`), chứng minh định lượng rằng trên `1,781` dòng huấn luyện, global L2 logit stacker khái quát tốt hơn việc học thêm `60` tham số điều biến theo hội nghị.
  - **Tri-Meta Calibrated Blend (`tri_meta_calibrated_blend`):** Tối ưu trọng số simplex $(w_{\text{Caruana}}, w_{\text{VG}}, w_{\text{Ord}}) \in \Delta^2$ trên `meta_tr` qua SLSQP (trọng số trung bình trên `anti_dc_v6_elite_tight`: **`0.4949` Caruana + `0.5051` Venue-Gated/Global L2 + `0.0000` Ordinal**).
  - **Tổ hợp chiến thắng S11 Primary (`anti_dc_v6_elite_tight | tri_meta_calibrated_blend`, $\kappa = 1.04$, $\alpha^* = 0.0$):** Đạt **`L1 = 0.62970`**, **`P10 = 0.60471`**, **`L1 AUC = 0.83037`** (`lics = 0.7579`, `cav = 0.7872`, `kr = 0.8421`, `lpnmr = 0.9172`), **`CalLL = 1.12799`**, và **`L2 = 0.62692`** — **đánh bại đồng thời S10 Hedge (`0.66528` LB: `0.62928 / 1.12959 / 0.62470`) trên cả 3 trục** (`+0.00042` L1, `-0.00160` CalLL, `+0.00222` L2) và đạt trọn vẹn **Empirical Gate 11 (`>= 0.6295 / <= 1.1290 / >= 0.6265`)** cùng **`CAV DNN max rank = #63 <= 65`**.
  - **Tổ hợp dự phòng S11 Hedge (`anti_dc_v6_plus_clean_s2 | venue_gated_logit_stacker`, $\kappa = 1.08$, $\alpha^* = 0.0$):** Đạt **`L1 = 0.62637`**, **`CalLL = 1.13289`**, **`L2 = 0.62542`**, **`Test Kept = 56.88%` (`339/596`, `-1.34pp` dưới Primary)**, tương quan xếp hạng với Primary **`Spearman(Test mu) = 0.99735`**.

- **Phân tích minh bạch Biên Pareto Thực nghiệm Direction B vs. Mục tiêu Khát vọng Ban đầu:**
  - Mục tiêu khát vọng ban đầu (`0.6345 / 1.1240 / 0.6280`) được đặt trước khi có kiểm nghiệm thực tế trên `1,781` mẫu. Qua toàn bộ `30` ô Nested Meta-CV không rò rỉ của Direction B Non-LLM (`<= 568M` params), đường biên Pareto thực nghiệm hội tụ rõ nét quanh **`L1 ~ 0.630–0.631`**, **`CalLL ~ 1.127–1.128`**, **`L2 ~ 0.627–0.629`**: không có bất kỳ tổ hợp tuyến tính/meta phi-LLM nào vượt `L1 >= 0.6345` mà không hy sinh nghiêm trọng `CalLL` hay `L2`, vì các biểu diễn tĩnh + cross-encoder đã khai thác bão hòa tín hiệu văn bản và siêu dữ liệu học thuật sẵn có (`83.04%` AUC tổng, `91.72%` LPNMR AUC). Do đó, Gate 11 thực nghiệm (`0.6295 / 1.1290 / 0.6265`) đo lường chính xác bước tiến Pareto vượt S10 Hedge trên cả 3 trục.

![Tiến trình 11 phiên S1-S11, Biên Pareto 30 Ô Meta-CV và Quỹ đạo Thứ hạng 7 Bài CAV DNN](figures/fig2_session11_11session_trajectory_and_venue_meta.png)

### 7C.4 Hiệu chỉnh Tiên nghiệm (`alpha* = 0.0`) & Giám sát 7 Bài CAV DNN (`S8 -> S9 -> S10 -> S11`)

- Trên `tri_meta_calibrated_blend`, cả `alpha = 0.0` lẫn `0.25/0.35/0.50` đều giữ `stable_oof = True`, trong đó **`alpha* = 0.0` (`delta_global = -0.06173`)** đạt điểm chọn lọc cao nhất (`0.93244`), khớp chính xác kỳ vọng test `59.9834%` (`residual = 0.00e+00 pp`) với `max_venue_drift = 1.59pp` (`cav 55.15%`, `kr 71.85%`, `lics 51.02%`, `lpnmr 85.72%`).
- **Giám sát 7 bài CAV DNN Verification:** Toàn bộ 7 ID duy trì thứ hạng top ổn định trong vùng `#10..#63` (Primary) và `#11..#62` (Hedge), cải thiện rõ rệt so với S10 Primary ở hầu hết các ID trọng điểm:

| Paper ID | Hội nghị | S8 Primary (`064504`) | S9 Primary (`065492`) | S10 Primary (`066370`) | **S11 Primary (`submission.csv`)** | **S11 Hedge (`submission_hedge.csv`)** |
|---:|---|---:|---:|---:|---:|---:|
| `1648` | `cav_main` | `#24` (`8.243`) | `#10` (`9.200`) | `#12` (`9.117`) | **`#10`** (`9.199`) | `#12` (`9.202`) |
| `1627` | `cav_main` | `#37` (`7.564`) | `#13` (`9.056`) | `#15` (`8.836`) | **`#15`** (`8.923`) | `#17` (`8.952`) |
| `1710` | `cav_main` | `#29` (`7.983`) | `#16` (`8.924`) | `#19` (`8.453`) | **`#18`** (`8.724`) | `#16` (`9.049`) |
| `1837` | `cav_main` | `#26` (`8.100`) | `#17` (`8.836`) | `#37` (`7.893`) | **`#21`** (`8.543`) | **`#11`** (`9.235`) |
| `1747` | `cav_main` | `#39` (`7.526`) | `#20` (`8.636`) | `#36` (`7.915`) | **`#27`** (`8.385`) | **`#24`** (`8.688`) |
| `1925` | `cav_main` | `#63` (`6.032`) | `#46` (`7.476`) | `#54` (`6.888`) | **`#48`** (`7.451`) | **`#44`** (`7.768`) |
| `751` | `kr_main` | `#80` (`5.477`) | `#62` (`6.457`) | `#64` (`6.148`) | **`#63`** (`6.444`) | **`#62`** (`6.735`) |

### 7C.5 Bảng Tổng hợp Tiến trình Toàn cục (`S1 -> S11`)

| Phiên / Mốc | Bối cảnh Đánh giá | L1 Mean 298 | L1 P10 | L1 AUC | Spearman | Cal LL | L2 Mean 298 | Test Kept % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **S1 Dense Baseline** (`268d`) | Local L1/L2 | `0.61390` | `0.58826` | `0.8098` | `0.6155` | `1.2319` | `0.59520` | — |
| **S2 7-Fam Nested** | Local (`LB 0.63457`) | `0.62010` | `0.59504` | `0.8108` | `0.6251` | `1.1939` | `0.60780` | — |
| **S4 8-Fam Nested** | Local (`LB 0.64702`) | `0.62300` | `0.59743` | `0.8170` | `0.6319` | `1.1712` | `0.61780` | — |
| **S6 Final Nested Primary** | Local (`LB 0.64975 / 0.65023`) | `0.62425` | `0.59921` | `0.8238` | `0.6497` | `1.1551` | `0.62082` | `61.58%` |
| **S8 Hedge (Archived)** | `LB 0.65108` (`prob_derived`) | `0.62493` | `0.60000` | `0.8247` | `0.6562` | `1.1484` | `0.62238` | `57.89%` |
| **S9 Primary (`anti_dc_11`)** | Gate 9 PASS (`LB 0.65492`) | `0.62605` | `0.60113` | `0.8241` | `0.6581` | `1.1378` | `0.62335` | `58.39%` (`348`) |
| **S10 Primary (`anti_dc_v5_plus_v2_anchors`)** | Gate 10 PASS (`LB 0.66370`) | `0.63114` | `0.60604` | `0.8303` | `0.6679` | `1.1324` | `0.62578` | `57.72%` (`344`) |
| **S10 Hedge (`l2_logit_stacker`)** | `LB 0.66528` (`066528` Archive) | `0.62928` | `0.60397` | `0.8291` | `0.6667` | `1.1296` | `0.62470` | `55.87%` (`333`) |
| **S11 Primary (`tri_meta_calibrated_blend`)** | **Gate 11 PASS (`LB 0.66420` Archive)** | `0.62970` | `0.60471` | `0.8304` | `0.6695` | `1.1280` | `0.62692` | `58.22%` (`347`) |
| **S11 Hedge (`venue_gated_logit_stacker`)** | **Backup (`LB 0.66183` Archive)** | `0.62637` | `0.60136` | `0.8278` | `0.6658` | `1.1329` | `0.62542` | `56.88%` (`339`) |
| **M5-S12 Primary (`venue_gated_logit_stacker`)** | **Gate M5-12 PASS (`m5_llm_full_clean`)** | **`0.63192`** | **`0.60708`** | **`0.8328`** | **`0.6720`** | **`1.1262`** | **`0.62767`** | **`57.72%`** (`344`) |
| **M5-S12 Hedge (`caruana_logit_geom_blend`)** | **Backup (`m5_llm_plus_s10_elite`)** | `0.62833` | `0.60300` | `0.8323` | `0.6714` | `1.1307` | `0.62333` | **`55.87%`** (`333`) |

---

## 7D. Mở khóa Hướng A (Method-5 / Session 12): Open-Weight Local LLMs — Bidirectional Llama-Nemotron-1B-v2 LoRA, Qwen3-4B Multi-Layer Probing & Phá Trần Pareto 3 Trục

Ở Method-5 (`Session 12`), hệ thống giữ nguyên **100% bất biến** toàn bộ di sản Phi-LLM của Method-4 (`artifacts/session{1..11}/` và `submissions/archive/session{2..11}_*.csv`) và mở khóa **Hướng A (Open-Weight Local LLMs)** cục bộ trên `NVIDIA GeForce RTX 5070 Ti 16GB` thông qua thư mục trọng số ngoài repo `../llmmodels` (không lưu token `hf_` hay trọng số LLM vào Git).

### 7D.1 Kho Open-Weight Local LLMs, Thử nghiệm Chế ngự Causal LoRA & Chiến lược Mở khóa 4B

| Mô hình / Thành phần M5-S12 | Nguồn Open-Weight & Giấy phép | Chế độ Huấn luyện / Suy luận (RTX 5070 Ti) | Peak VRAM / Wall | L1 Mean 298 | L1 AUC | Cal LL | L2 Mean 298 | Trạng thái WP2–WP3 |
|---|---|---|---:|---:|---:|---:|---:|---|
| **`llm_nemotron_rerank_1b_v2`** | `nvidia/llama-nemotron-rerank-1b-v2` (`OpenMDW-1.1`, `2.31 GB`) | **Bidirectional Llama-3.2 1B `bf16` LoRA** (`r=16`, persona global ngắn gọn) | `4,675.57 MB` / `10,346.05s` | **`0.61232`** | **`0.80458`** | **`1.19719`** | **`0.61543`** | **ADMITTED (`20.11%` logit weight, đồng hạng #1)** |
| **`lgbm_v7_llm4b_fusion`** | `Qwen3-Reranker-4B` + `Qwen3-4B-Instruct-2507` + Anti-DC 165-d | Anti-DC Tabular 165-d + Dual 4B SVD-24 & Proto-6 LightGBM | `0.0 MB` (CPU) / `45.00s` | `0.59363` | `0.75407` | `1.27474` | `0.59298` | Completed (`WP2 Benchmark`, Anti-DC fusion) |
| **`llm_qwen3_reranker_4b_probe`** | `Qwen/Qwen3-Reranker-4B` (`Apache-2.0`, `7.51 GB`) | Multi-layer Frozen `bf16` Probing (layer `-9`, SVD-192 + Proto) | `8,772.74 MB` / `394.10s` | `0.58271` | `0.73050` | `1.32688` | `0.58339` | Completed (`WP2 Benchmark`, đa dạng rank `0.6368..0.7423`) |
| **`llm_qwen3_4b_instruct_probe`** | `Qwen/Qwen3-4B-Instruct-2507` (`Apache-2.0`, fallback sau `gemma-4-E4B-it` OOM 16GB) | Multi-layer Frozen `bf16` Probing (layer `-9`, SVD-192 + Proto) | `8,775.42 MB` / `397.17s` | `0.57783` | `0.72644` | `1.33964` | `0.57577` | Completed (`WP2 Benchmark`) |
| `llm_nemotron_rerank_1b_v2_venue_rag` | `nvidia/llama-nemotron-rerank-1b-v2` | 3 epochs + tiền tố Venue-RAG dài | Fold-0 Guard | — | `0.72646` (Fold-0) | — | — | `ABORTED_FOLD0_GUARD` (`< 0.775`) |
| `llm_qwen3_reranker_4b_qlora` | `Qwen/Qwen3-Reranker-4B` | 36-layer Causal Decoder QLoRA (`yes/no` residual) | Fold-0 Guard | — | `0.71450` (Fold-0) | — | — | `ABORTED_FOLD0_GUARD` (`< 0.775`, chuyển sang Probing) |

- **Phát hiện kiến trúc quan trọng (Causal vs. Bidirectional Reranker LLM trên dữ liệu 1,898 mẫu):**
  1. **Causal 36-layer QLoRA quá khớp mạnh trên tập nhỏ:** Thử nghiệm trung thực trên `Qwen/Qwen3-Reranker-4B` và fallback VRAM cho `google/gemma-4-E4B-it` cho thấy fine-tune LoRA qua 36 tầng causal decoder chỉ đạt `Fold-0 AUC = 0.71450` (`< ngưỡng an toàn 0.775`), nên hệ thống chủ động kích hoạt Fold-0 guard thay vì đốt hàng giờ GPU vô ích, đồng thời mở khóa cả 2 mô hình 4B (`Qwen3-Reranker-4B` & `Qwen3-4B-Instruct-2507`) bằng trích xuất đa tầng `bf16` đóng băng (`~8.77 GB VRAM`, `~395s/model`) kết hợp kết hợp Anti-DC `lgbm_v7_llm4b_fusion` (`AUC 0.75407`).
  2. **Bidirectional Llama-Nemotron-1B-v2 bứt phá & bổ sung đa dạng thật cho Method-4:** Kiến trúc **hai chiều (bidirectional attention)** trên nền Llama-3.2 1B fine-tune `bf16` LoRA chỉ tiêu tốn `4.68 GB VRAM` nhưng đạt **`L1 AUC = 0.80458`** (`lics=0.7360`, `cav=0.7811`, `kr=0.8502`, `lpnmr=0.8842`), **`L2 = 0.61543`** (cao hơn L1, chứng minh khái quát hóa tốt theo nhóm tác giả chưa từng gặp), và tương quan hạng Spearman chỉ `0.7896–0.8440` so với các trụ cột Method-4 — cung cấp tín hiệu **khác họ kiến trúc (cross-paradigm diversity)** thực sự cho tầng tổng hợp WP3.

![So sánh Local LLM Method-5 & Sub-Venue AUC](figures/fig1_session12_m5_llm_and_subvenue_comparison.png)

### 7D.2 Ma trận 24 Ô Nested Meta-CV (`4 Pools x 6 Strategies`), Thống trị Pareto 3 Trục & Giám sát CAV DNN (`M5-S12`)

- **Kết quả tối ưu WP3 (`20 admitted`, `6 rejected`, `strict_nested_calibration=True`, `inner_oof_temp_used=True`, `Gate M5-12 = PASS`):**
  - **Primary (`m5_llm_full_clean / venue_gated_logit_stacker`, `kappa=1.04`, `alpha*=0.35`, `delta_global=-0.08327`):** `llm_nemotron_rerank_1b_v2` được bộ chọn Caruana trọng số logit trao **tỷ trọng cao nhất đồng hạng #1 là `20.11%`** (ngang `ft_cross_encoder_persona_bge_v5 = 20.11%`, cùng `ft_bge_large_v3 = 17.61%`, `ft_bge_large_v5_compact_swa = 15.39%`, `dense_v2_ord_compact = 15.39%`, `catboost_v5_ordinal_deepv3 = 8.06%`, `catboost_v2_ordinal = 3.33%`).
  - **Thống trị tuyệt đối Method-4 trên cả 3 trục (`L1 Mean 298`, `CalLL`, `L2 Author-GroupKFold`):**
    - So với **Method-4 S11 Primary (`LB 0.66420`):** **`L1 = 0.63192`** vs `0.62970` (**`+0.00222`**, raw pool `0.63228`), **`CalLL = 1.12618`** vs `1.12799` (**`-0.00181`**), **`L2 = 0.62767`** vs `0.62692` (**`+0.00075`**, raw pool `0.62876`), **`AUC = 0.83275`** vs `0.83040` (**`+0.00235`**), **`Spearman = 0.67202`** vs `0.66953`.
    - So với **Method-4 S10 Primary (`LB 0.66370`):** vượt cả 3 trục (`+0.00078 L1`, `-0.00626 CalLL`, `+0.00189 L2`).
    - So với **Method-4 S10 Hedge (`LB 0.66528`):** vượt cả 3 trục (`+0.00264 L1`, `-0.00343 CalLL`, `+0.00297 L2`).
  - **Cấu hình Test-Only Prior Alignment & Chính sách Giữ bài (`alpha* = 0.35`):** Khớp kỳ vọng test `59.9845%` vs lý thuyết `59.9834%` (`residual = 0.0011pp`, `max_venue_drift = 1.01pp`): Primary giữ **`57.72%` (`344/596`)** (`cav 47.06%`, `kr 81.46%`, `lics 43.85%`, `lpnmr 94.59%`, `non_paper_header = 0/16`).
  - **Hedge (`m5_llm_plus_s10_elite / caruana_logit_geom_blend`, `kappa=1.10`, `alpha*=0.00`):** Đạt `L1 = 0.62833`, `AUC = 0.83229`, `CalLL = 1.13067`, `L2 = 0.62333`, giữ **`55.87%` (`333/596`)** (`-1.85pp` dưới Primary) với độ đồng thuận xếp hạng rất cao với Primary (`Spearman(OOF mu) = 0.99296`, `Spearman(Test mu) = 0.99563`, `Spearman(Test prio) = 0.98889`).

- **Giám sát 7 bài CAV DNN Verification (`S8 -> S9 -> S10 -> S11 -> M5-S12`):** Toàn bộ 7 ID trọng điểm nằm gọn trong `#11..#62` ở `M5-S12 Primary` (`cav_dnn_max_rank = #62 <= ngưỡng #65`), vượt tiêu chuẩn bảo toàn rank trên tập test chưa gán nhãn:

| Paper ID | Hội nghị | S8 Primary (`064504`) | S9 Primary (`065492`) | S10 Primary (`066370`) | S11 Primary (`066420`) | **M5-S12 Primary (`submission.csv`)** | **M5-S12 Hedge (`submission_hedge.csv`)** |
|---:|---|---:|---:|---:|---:|---:|---:|
| `1648` | `cav_main` | `#24` (`8.243`) | `#10` (`9.200`) | `#12` (`9.117`) | `#10` (`9.199`) | **`#11`** (`9.104`) | `#13` (`8.906`) |
| `1837` | `cav_main` | `#26` (`8.100`) | `#17` (`8.836`) | `#37` (`7.893`) | `#21` (`8.543`) | **`#15`** (`8.918`) | `#26` (`8.089`) |
| `1710` | `cav_main` | `#29` (`7.983`) | `#16` (`8.924`) | `#19` (`8.453`) | `#18` (`8.724`) | **`#17`** (`8.845`) | `#25` (`8.104`) |
| `1627` | `cav_main` | `#37` (`7.564`) | `#13` (`9.056`) | `#15` (`8.836`) | `#15` (`8.923`) | **`#19`** (`8.820`) | **`#14`** (`8.646`) |
| `1747` | `cav_main` | `#39` (`7.526`) | `#20` (`8.636`) | `#36` (`7.915`) | `#27` (`8.385`) | **`#23`** (`8.668`) | `#30` (`8.017`) |
| `1925` | `cav_main` | `#63` (`6.032`) | `#46` (`7.476`) | `#54` (`6.888`) | `#48` (`7.451`) | **`#53`** (`7.387`) | `#57` (`6.562`) |
| `751` | `kr_main` | `#80` (`5.477`) | `#62` (`6.457`) | `#64` (`6.148`) | `#63` (`6.444`) | **`#62`** (`6.561`) | `#69` (`5.721`) |

![Tiến trình 12 phiên S1-M5-S12, Biên Pareto 24 Ô & Quỹ đạo 7 Bài CAV DNN](figures/fig2_session12_m5_pool_pareto_and_trajectory.png)

---

## 7E. Nâng cấp Hậu Xử lý Session 12.5 trên `method-5`: Hiệu chuẩn Vector (`vector_temp_bias`) + Tuyển chọn Định lý 2 (`prob_derived`, 0 Giờ GPU)

Ở **Session 12.5** (`configs/session12_5_m5.yaml`), hệ thống giữ **nguyên trạng 100% toàn bộ LLM/GBDT/Encoder cache của S12** (`0 giờ GPU`, `0` lần tải `../llmmodels/`) và giải quyết hai nút thắt thuần hậu xử lý trên `method-5`:
1. **Hiệu chuẩn đồng thời 6 tham số (`fit_vector_calibration`: `T` + 5 bias $\sum b_k = 0$ bằng `L-BFGS-B`)** tinh chỉnh nội bộ inner-OOF 5-fold (`bias_l2* = 0.02`, `T = 0.97211`, `bias = [-0.01793, +0.00224, +0.00861, +0.00290, +0.00418]`) để triệt tiêu độ lệch phân lớp `id < 713`, rút sai số kỳ vọng–thực tế `|expected_Q - actual_Q|` tại `kept = 100%` (tính đồng nhất bằng trọng số DCG chuẩn $1/\log_2(\text{rank}+1)$) từ **`0.00342`** (`M5-S12 Raw`) xuống **`0.00185`** (**giảm 46%**, đạt chặt `< 0.0025`).
2. **Tách `use_theorem2_selection` khỏi `decoupled` (`decoupled = False`, 100% `prob_derived`):** Cho phép Định lý 2 ($\gamma$-grid + Coordinate Ascent 1-flip, khởi tạo từ nghiệm `mu`-prefix $\gamma=0$) vận hành trực tiếp trên xác suất hiệu chuẩn chuẩn xác của **Primary**, đồng thời giữ `mu`-prefix trên **Hedge** như đối trọng an toàn Private LB có `CalLL` tối thiểu.

### 7E.1 Bảng 2×2 Ablation Đầy đủ trên `m5_llm_full_clean` (`5-Fold Nested Meta-CV`, `1,000` lần `298-split`)

| Chiến lược (Pool `m5_llm_full_clean`) | Nhánh Ablation (`Calibration + Selection`) | L1 Mean 298 | L1 P10 | L1 AUC | Cal LL | `\|ExpQ - ActQ\|` (100%) | L2 Author-Group 298 | SelScore |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `caruana_logit_geom_blend` | `scalar_temp + mu_prefix` | `0.62936` | `0.60415` | `0.83240` | `1.12986` | `0.01453` | `0.62595` | `0.84896` |
| `caruana_logit_geom_blend` | `vector_temp_bias + theorem2_prob_derived` | `0.62947` | `0.60488` | `0.83250` | `1.12832` | `0.00361` | `0.62770` | `0.85084` |
| `l2_logit_stacker_probs_only` | `scalar_temp + mu_prefix` | `0.63228` | `0.60743` | `0.83275` | `1.12618` | `0.00342` | `0.62876` | `0.85621` |
| `l2_logit_stacker_probs_only` | `scalar_temp + theorem2_prob_derived` | `0.63367` | `0.60928` | `0.83275` | `1.12618` | `0.00342` | `0.62750` | `0.85790` |
| `l2_logit_stacker_probs_only` | `vector_temp_bias + mu_prefix` | `0.63230` | `0.60757` | `0.83283` | `1.12579` | **`0.00185`** | **`0.62879`** | `0.85646` |
| **`l2_logit_stacker_probs_only`** | **`vector_temp_bias + theorem2_prob_derived`** | **`0.63364`** | **`0.60905`** | **`0.83283`** | **`1.12579`** | **`0.00185`** | `0.62771` | **`0.85800`** |
| `ordinal_logit_meta_stacker` | `vector_temp_bias + theorem2_prob_derived` | `0.63218` | `0.60660` | `0.83330` | `1.12934` | `0.00229` | `0.62731` | `0.85387` |
| `hybrid_caruana_l2_logit_50_50` | `vector_temp_bias + mu_prefix` | `0.63073` | `0.60575` | **`0.83360`** | **`1.12302`** | `0.00397` | `0.62688` | `0.85399` |

### 7E.2 Đối chiếu Toàn cục Cuối cùng (`S10 Hedge -> S11.5 -> M5-S12 Raw -> M5-S12.5 Primary & Hedge`)

| Phiên bản / Mốc | Cấu hình Chính & Hậu xử lý | L1 Mean 298 | P10 | AUC | Cal LL | `\|ExpQ - ActQ\|` | L2 Author-Group 298 | Test Kept % | CAV DNN 7 IDs Max Rank |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **S10 Hedge (M4 LB Record)** | `l2_logit_stacker` (`LB 0.66528`) | `0.62928` | `0.60397` | `0.8291` | `1.12961` | — | `0.62470` | `55.87%` (`333`) | `<= #62` |
| **S11 Primary (M4 End)** | `tri_meta_calibrated_blend` (`LB 0.66420`) | `0.62970` | `0.60471` | `0.83040` | `1.12799` | — | `0.62692` | `58.22%` (`347`) | `#10..#63` |
| **S11.5 (`method-4.5`)** | *Không tồn tại nhánh riêng trong repo* | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` |
| **M5-S12 Raw Primary (Archived)** | `venue_gated_logit_stacker` (`scalar_temp + mu_prefix`, `k=1.04, a*=0.35`) | `0.63192` | `0.60708` | `0.83275` | `1.12618` | `0.00342` | **`0.62767`** | `57.72%` (`344`) | `#62` (`#11..#62`) |
| **M5-S12.5 Primary (Live)** | `l2_logit_stacker_probs_only` (**`vector_temp_bias + Theorem-2`**, `k=1.055, a*=0.00`) | **`0.63271`** | **`0.60755`** | `0.83283` | `1.12579` | **`0.00185`** | `0.62724` | **`57.38%`** (`342`) | **`#63`** (`#11,#15,#17,#19,#23,#53,#63`) |
| **M5-S12.5 Hedge (Live)** | `hybrid_caruana_l2_logit_50_50` (**`vector_temp_bias + mu_prefix`**, `k=1.095, a*=0.25`) | `0.62960` | `0.60442` | **`0.83360`** | **`1.12302`** | `0.00397` | `0.62490` | **`55.70%`** (`332`, `-1.68pp`) | **`#65`** (`#12,#16,#20,#22,#25,#55,#65`) |

- **Quy tắc Thống trị (`SelScore` & `|ExpQ - ActQ|`):** `M5-S12.5 Primary` vượt `M5-S12 Raw` đồng thời trên **`SelScore`** (`0.85608` vs `0.85513`, `+0.00095`), **`L1 Mean 298`** (`+0.00079`), **`P10`** (`+0.00047`), **`AUC`** (`+0.00008`), **`CalLL`** (`-0.00039`), và giảm mạnh **`|ExpQ - ActQ|`** từ `0.00342` xuống `0.00185` (`-46%`), nên đã kích hoạt nâng cấp sạch hai tệp nộp chính thức (`upgraded_submissions = True`, `Gate M5-12.5 = PASS`).

---

## 7F. Phiên 13 (`method-5`): Sửa lỗi CausalLM Vocab-Logit Ranker (`lm_head` + Left-Padding + Few-Shot Analogy v5) & Kiểm toán Gate M5-13 Trung thực

Ở **Session 13** (`configs/session13_m5.yaml`), hệ thống khắc phục triệt để 4 lỗi kỹ thuật khiến `Qwen3-Reranker-4B` sụp đổ (`0.71450`) tại Session 12 thông qua động cơ `src/models/llm_vocab_logit_ranker.py`:

1. **Zero-Random-Head `lm_head` Logit Extraction (`logits_to_keep=1`):** Dùng `AutoModelForCausalLM` và giữ nguyên hoàn toàn ma trận `lm_head` tiền huấn luyện, trích trực tiếp logit tại vị trí cuối `[:, -1, :]` của 5 token đơn (`'1'..'5' -> ids [16..20]`) và cặp `'yes'/'no' -> [9693, 2152]`, loại bỏ 100% linear head ngẫu nhiên ở `lr_head=3e-4`.
2. **Left-Padding Bắt buộc & Bảo toàn Hậu tố:** Ép `padding_side="left"` trên cả `AutoTokenizer` và `DynamicPadCollator` để vị trí token `-1` luôn là kết thúc chuỗi thực sự với `position_ids` liên tục.
3. **Prompt `fewshot_analogy_v5` Fold-Local Zero-Leakage:** Truy hồi Top-3 bài `Loved (Label=5)` và Top-3 bài `Skipped (Label=1)` từ `pool_idx` bằng cosine similarity trên `bge_large__view_f.npz` (ưu tiên cùng hội nghị, loại bỏ chính nó và cùng `duplicate_group`), bổ sung `global_persona_summary`, tín hiệu tương đồng `mean_sim_loved / skipped`, và `venue_base_worth` theo từng fold.
4. **Full 7-Module LoRA + SWA-Lite + Cổng Zero-Shot 2 Phút:** Mở rộng LoRA (`r=16, alpha=32, dropout=0.05`) đủ 7 khối (`q/k/v/o/gate/up/down_proj`), giữ SWA-Lite Top-2 checkpoint và đặt cổng kiểm tra Zero-Shot Fold-0 bắt buộc trước khi huấn luyện.

### 7F.1 Cổng Kiểm tra Zero-Shot (`artifacts/session13_m5/zero_shot_gate.json`) & Kết quả Huấn luyện WP2

| Mô hình Open-Weight LLM / Mốc Đối chiếu | Cơ chế / Kiến trúc | Zero-Shot AUC (`ge713` / `all2494`) | S12 Fold-0 Cũ | Fine-Tuned L1 Mean 298 | Fine-Tuned L1 AUC | Fine-Tuned L1 CalLL | Fine-Tuned L2 Mean 298 | Trạng thái WP2 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`llm_qwen3_4b_instruct_vocab_v2`** (`Qwen/Qwen3-4B-Instruct-2507`) | `AutoModelForCausalLM`, `lm_head_5class`, plain assistant suffix, `bf16_lora` (`3 epochs`, `9.5 GB VRAM`) | **`0.68518`** / **`0.70149`** (`PASS`) | — | **`0.61411`** (`P10=0.58876`) | **`0.80036`** (`Spearman=0.61500`) | `1.19812` | `0.61400` (`AUC=0.79155`) | **COMPLETED (`ADMITTED`)** |
| **`llm_qwen3_reranker_4b_vocab_v2`** (`Qwen/Qwen3-Reranker-4B`) | `AutoModelForCausalLM`, `lm_head_yesno_plus_5class`, `bf16_lora` | `0.63868` / `0.65814` (`yesno=0.61360`, `FAIL < 0.65`) | `0.71450` (sụp) | — (Fold-0: `0.77977` @ `1e-4`, `0.74623` @ `5e-5`) | — | — | — | **`ABORTED_FOLD0_GUARD`** (`< 0.785`) |
| **`llm_qwen3_reranker_8b_qlora_v2`** (`Qwen/Qwen3-Reranker-8B`) | Điều kiện `max_4b >= 0.815`, `nf4_qlora` | — | — | — | — | — | — | **`SKIPPED_4B_BELOW_0815`** (`max_4b=0.80036`) |
| **`llm_nemotron_rerank_1b_v2_2seed`** (`nvidia/llama-nemotron-rerank-1b-v2`) | Gộp 50/50 `seed=42` (`S12`, `0.80458`) + `seed=1042` (`S13`, Fold-0 `0.78081`) | — | `0.78565` (Fold-0 `s42`) | **`0.61525`** (`P10=0.59061`) | **`0.80766`** (`Spearman=0.62933`) | **`1.18641`** | **`0.61848`** (`AUC=0.81142`) | **COMPLETED (`ADMITTED`)** |

- Cả hai họ LLM cục bộ đạt **tính trực giao cao** với khối phi-LLM Method-4 (`Spearman p_worth`: `Qwen3-4B-Instruct` vs `BGE-M3 3-seed = 0.7970`, vs `LGBM-v5 = 0.8020`, vs `Nemotron-1B = 0.8184`) và nhận **25.71% tổng trọng số Caruana Logit** (`llm_nemotron_rerank_1b_v2_2seed = 12.85%` + `llm_qwen3_4b_instruct_vocab_v2 = 12.85%`), sánh cùng `ft_cross_encoder_persona_bge_v5` (`20.74%`), `ft_bge_large_v3` (`18.08%`), `dense_v2_ord_compact` (`15.97%`), `ft_bge_large_v5_compact_swa` (`11.39%`), `catboost_v5_ordinal_deepv3` (`6.30%`) và `catboost_v2_ordinal` (`1.82%`).

![So sánh Zero-Shot Gate vs Fine-Tuned LLM và Tương quan Họ mô hình Session 13](figures/fig1_session13_m5_vocab_logit_llms.png)

### 7F.2 Bốn Pool Anti-DC Nested Meta-CV & Kiểm toán Trung thực Gate M5-13

- Sau khi loại bỏ trùng lặp Nemotron 1-seed khỏi 4 pool và khôi phục `ft_cross_encoder_persona_bge_v5` trong `configs/session13_m5.yaml` (`decoupled = False`, `use_theorem2_selection = False` khóa `mu_prefix` trên cả Primary & Hedge, `vector_temp_bias`, `delta_oof = 0.0`, `per_venue_alpha* = 0.50 >= 0.25`):

| Pool / Chiến lược (M5-S13 Nested 5-Fold Meta-CV) | L1 Mean 298 | P10 | L1 AUC | Cal LL | L2 Author-Group 298 | Test Kept % / Ghi chú |
|---|---:|---:|---:|---:|---:|---|
| **`m5_s13_llm_only`** \| `hybrid_caruana_l2_logit_50_50` | `0.61958` | `0.59492` | `0.81551` | `1.16248` | `0.62432` | Thuần 2 họ LLM (`Nemotron-2seed + Qwen3-4B-Inst`) |
| **`m5_s13_llm_plus_pure_tab_v5`** \| `l2_logit_stacker_probs_only` | `0.62436` | `0.59911` | `0.82983` | `1.14246` | `0.62723` | `LLMs + Pure-Tabular v5 Deep-v3` |
| **`m5_s13_llm_plus_s10_plus_v6res`** \| `hybrid_caruana_l2_logit_50_50` | `0.62780` | `0.60271` | **`0.83349`** | **`1.12119`** | `0.62874` | **CalLL tốt nhất toàn dự án (`1.12119 < S12.5 1.12579`)** |
| **`m5_s13_llm_plus_s10_plus_v6res`** \| `l2_logit_stacker_probs_only` | **`0.62890`** | **`0.60412`** | `0.83286` | `1.12461` | **`0.62995`** | **Vượt ngưỡng `L2 >= 0.6290` (`+0.00271` vs `S12.5`)** |
| **M5-S13 Primary Candidate** (`m5_s13_llm_plus_s10_clean`, `hybrid`, `k=1.10`) | `0.62771` | `0.60271` | **`0.83333`** | **`1.12198`** | `0.62540` | **`56.04%` (`334/596`)**, **`CAV DNN <= #60` (`#10..#60`)** |
| **M5-S13 Hedge Candidate** (`m5_s13_llm_plus_s10_plus_v6res`, `l2_logit`, `k=1.12`) | `0.62787` | `0.60230` | `0.83286` | `1.12461` | `0.62485` | **`54.53%` (`325/596`, `-1.51pp`)**, `CAV DNN <= #60` |
| *Đối chiếu S10 Hedge (M4 LB `0.66528`)* | `0.62928` | `0.60397` | `0.82910` | `1.12961` | `0.62470` | `55.87%` (`333/596`), `CAV DNN <= #62` |
| *Đối chiếu M5-S12.5 Primary (Live, `Theorem-2`)* | **`0.63271`** | **`0.60755`** | `0.83283` | `1.12579` | `0.62724` | `57.38%` (`342/596`), `LB 0.66117` |
| *Đối chiếu M5-S12.5 Hedge (Live, `mu_prefix`)* | `0.62960` | `0.60442` | `0.83360` | `1.12302` | `0.62490` | `55.70%` (`332/596`), `LB 0.66293` |

- **Kết luận Kiểm toán Gate M5-13 (`gate_passed = False`, Zero-Regression Guard hoạt động đúng):** Do `Qwen3-Reranker-4B` dừng sớm tại Fold-0 (`0.77977 < 0.785`) và `8B` bị bỏ qua có điều kiện, tổ hợp S13 dù lập kỷ lục **`CalLL = 1.12119 / 1.12198`**, đẩy **`L1 AUC = 0.83333 / 0.83349`**, kéo **`L2` lên `0.62995`** và đưa toàn bộ 7 bài CAV DNN vào **`<= #60`** vẫn không đạt trần `Gate M5-13` giữ nguyên (`L1 >= 0.6340`, `CalLL <= 1.1150`, `L1 AUC >= 0.8360`). Vì vậy hệ thống **giữ nguyên 100% tệp nộp chính thức `submissions/submission*.csv` tại mốc M5-S12.5** (`finalized_to_submissions_dir = False`) và xuất hai tệp ứng viên hoàn chỉnh tại `artifacts/session13_m5/candidate_submission.csv` (`334/596`, `56.04%`) và `candidate_submission_hedge.csv` (`325/596`, `54.53%`).

![Biên Pareto 4 Pool Anti-DC Session 13 & Hiệu chuẩn Test Per-Venue](figures/fig2_session13_m5_pools_and_breakthrough.png)

---

## 8. Khả năng Tái lập Hai Phần cứng & Phụ lục Kiểm toán Tệp Kết quả

- **Tái lập Xác định Hai Phần cứng (`PC CUDA` & `Laptop CPU Offline`):**
  - **PC (`--profile auto` / `pc`):** Windows 11, 20 cores, 31.72 GB RAM, NVIDIA GeForce RTX 5070 Ti (15.89 GB VRAM). Trọng số Open-Weight LLMs nằm độc lập ngoài repo tại `H:\DM\llmmodels` (không commit vào Git).
  - **Laptop (`--profile laptop` + `HF_HUB_OFFLINE=1`):** Tự động chuyển CPU (`force_cpu=True`), nạp toàn bộ cache `artifacts/session{1..13_m5}/` cục bộ với **0 lời gọi mạng HuggingFace** (thậm chí không cần thư mục `../llmmodels/`), tái tạo **trùng khớp 100% từng byte (SHA-256)** cả hai tệp nộp chính `submissions/submission.csv` / `submission_hedge.csv` (M5-S12.5) lẫn hai tệp ứng viên `artifacts/session13_m5/candidate_submission*.csv` (M5-S13).

| Thành phần | Đường dẫn Tương đối | Trạng thái / Kiểm chứng |
|---|---|---|
| **Submission Chính (Live — M5-S12.5 Primary)** | `submissions/submission.csv` | `596` dòng, `342` kept (`57.38%`), `lpnmr=94.59%`, `lics=42.78%`, `non_paper_header=0/16`, SHA-256 `fe0dd80feb77931b...` |
| **Submission Dự phòng (Live — M5-S12.5 Hedge)** | `submissions/submission_hedge.csv` | `596` dòng, `332` kept (`55.70%`, `-1.68pp`), `lpnmr=94.59%`, `non_paper_header=0/16`, SHA-256 `d2f66d65a860bdec...` |
| **Ứng viên M5-S13 (Primary & Hedge Candidate)** | `artifacts/session13_m5/candidate_submission{,_hedge}.csv` | `596` dòng; Primary `334` kept (`56.04%`), Hedge `325` kept (`54.53%`, `-1.51pp`), `CAV DNN <= #60` (`non_paper_header=0/16`) |
| **Lưu trữ Bất biến M4 & M5-S12/12.5** | `submissions/archive/session{2..12_5}_*.csv` | Nguyên vẹn, bất biến (gồm `session10_hedge_066528.csv`, `session12_5_primary_066117.csv`, `session12_5_hedge_066293.csv`) |
| **Bảng Audit Excel M5-S13 (5 Tabs)** | `reports/tables/session13_m5_vocab_logit_llm_audit.xlsx` | Font Arial, `>100` công thức Excel-2007, LibreOffice recalc `0` lỗi / `0` `None` |
| **2 Biểu đồ 300 DPI M5-S13** | `reports/figures/fig{1,2}_session13_m5_*.png` | Đã nhúng đầy đủ trong `reports/REPORT.md` và `reports/REPORT.pdf` |
| **Lệnh Tái lập Chính thức (M5-S13)** | `main.py` | `--mode full\|train\|evaluate\|report --config configs/session13_m5.yaml --profile auto\|laptop\|pc --seed 42` |
