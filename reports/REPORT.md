---
title: "Hệ thống Xếp hạng Ưu tiên Đọc Bài báo Khoa học (CO3029 — Khai phá Dữ liệu)"
subtitle: "Làm giàu Học thuật v3, Bộ mã hóa Full-2494 Phi-LLM, Stacking Hai Giai đoạn Full-2494, Chuyên gia Hội nghị & Chốt Chống Trôi Phân phối n=298 (Sessions 1–8)"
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
> - **Submission Chính (`l2_logit_stacker / override_decoupled`, `delta=-0.25`, Session 8 Primary):** `submissions/submission.csv` (`59.40%` kept)
> - **Submission Dự phòng (`l2_logit_stacker / prob_derived`, `kappa=1.05`, `delta=-0.05`, Session 8 Hedge):** `submissions/submission_hedge.csv` (`57.89%` kept)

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
4. **Hành trình 8 Phiên & Kết quả Cuối cùng (Zero-Leakage + Prior-Shift Guard):**
   - **Historical Kaggle Public LB Milestones:** `0.60953` Baseline $\to$ `S2 0.63457` $\to$ `S4 0.64702` $\to$ `S6 0.65023` (lưu ý điểm Kaggle S8 chưa được nộp chấm nên tuyệt đối không bịa đặt trên bảng Public LB).
   - **Local Strict Nested CV (`1,000` phân hoạch `298`, `calibration_source = "nested_oof_raw"`):** `S1 0.61390` $\to$ `S2 0.62010` $\to$ `S3 0.61958` $\to$ `S4 0.62300` $\to$ `S5 0.62333` $\to$ `S6 0.62425` $\to$ `S7 Best Encoder 0.61992` $\to$ **`S8 Nested Primary = 0.62660 ± 0.01938`** (`P10 = 0.60142`, `Q = 0.53301`, `R = 0.76129`, **`AUC = 0.82538`**, **`lics_main = 0.75114`**, **`Cal LL = 1.15594`**) và **`Layer 2 Author-GroupKFold = 0.62362`** (`AUC = 0.82167`), trong khi `venue_specialist_routed_v4` đẩy **`cav_main = 0.79618`** và `lgbm_v4_residual_bc` đạt **`L2 = 0.62528`**.
   - **S8 Primary (`submissions/submission.csv`) & S8 Hedge (`submissions/submission_hedge.csv`):** Đạt chuẩn toàn bộ **Anti-Drift Gate**: Primary giữ **`59.40%`** (`354/596`, `lics=41.71%`, `lpnmr=97.30% < 97.5%`), Hedge giữ **`57.89%`** (`345/596`, thấp hơn Primary `1.51pp`, `L1 = 0.62493 ± 0.01965`, `L2 = 0.62238`, `cav_main = 0.78328`, `Spearman = 0.65792`).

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
2. **Các Bộ mã hóa Tiền huấn luyện Phi-LLM Cục bộ (ZERO Generative LLMs, ZERO external LLM APIs, `<= 435M` tham số):**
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

## 7. Khả năng Tái lập Hai Phần cứng & Phụ lục Kiểm toán Tệp Kết quả

- **Tái lập Xác định Hai Phần cứng (`PC CUDA` & `Laptop CPU Offline`):**
  - **PC (`--profile auto` / `pc`):** Windows 11, 20 cores, 31.72 GB RAM, NVIDIA GeForce RTX 5070 Ti (15.89 GB VRAM).
  - **Laptop (`--profile laptop` + `HF_HUB_OFFLINE=1`):** Tự động chuyển CPU (`force_cpu=True`), nạp cache `artifacts/session{5,6,7,8}/` cục bộ với **RAM < 6 GB**, tái tạo **trùng khớp 100% từng byte (SHA-256)** cả `submissions/submission.csv` lẫn `submissions/submission_hedge.csv`.

| Thành phần | Đường dẫn Tương đối | Trạng thái / Kiểm chứng |
|---|---|---|
| **Submission Chính (S8 Primary)** | `submissions/submission.csv` | `596` dòng, `354` kept (`59.40%`), `lpnmr=97.30%`, `lics=41.71%`, `non_paper_header=0/16` |
| **Submission Dự phòng (S8 Hedge)** | `submissions/submission_hedge.csv` | `596` dòng, `345` kept (`57.89%`, `-1.51pp`), `lpnmr=97.30%`, `non_paper_header=0/16` |
| **Lưu trữ S2, S4 & S6** | `submissions/archive/session{2,4,6}_*.csv` | Nguyên vẹn, bất biến (`0.63234..0.65023`) |
| **Bảng Audit Excel S8 (5 Tabs)** | `reports/tables/session8_final_experiments_and_error_analysis.xlsx` | Font Arial, `3,069` công thức Excel-2007, LibreOffice recalc `0` lỗi / `0` `None` |
| **5 Biểu đồ 300 DPI S8** | `reports/figures/fig{1..5}_session8_*.png` | Đã nhúng đầy đủ trong `reports/REPORT.md` và `reports/REPORT.pdf` |
| **Lệnh Tái lập Chính thức** | `main.py` | `--mode full\|train\|evaluate\|report --config configs/session8.yaml --profile auto\|laptop\|pc --seed 42` |
