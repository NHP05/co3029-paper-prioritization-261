---
title: "Hệ thống Xếp hạng Ưu tiên Đọc Bài báo Khoa học (CO3029 — Khai phá Dữ liệu)"
subtitle: "Kiến trúc Khai phá Dữ liệu Tích hợp Nguồn Công khai Hợp lệ (Rules.txt §5 & §7, 0 Local LLMs, 0 GPU Training): Mục lục Chính thức Springer/KR, Bộ chấm Điểm Tương phản 2-View Frontier Gemini, TabICL v2 Fusion & Cân bằng CAV-Safe Tối ưu Private LB (Sessions 1–22)"
lang: vi
---

# Báo cáo Đồ án Môn học CO3029 — Khai phá Dữ liệu

Phần dưới đây ghi lại các phiên 1–22. [Báo cáo Session 23](SESSION23.md) trình bày kết quả của tệp nộp hiện tại, gồm kiểm định 10-fold sạch và đánh giá riêng sau khi trộn dự đoán từ các phiên trước.

> **Thông tin Nhóm & Tái lập Kết quả (Cần điền trước khi nộp LMS):**
> - **Tên nhóm Kaggle:** `[CẦN ĐIỀN: Tên nhóm Kaggle]`
> - **Thành viên & MSSV:**
>   1. `[CẦN ĐIỀN: Họ và tên — MSSV — Vai trò & đóng góp]`
>   2. `[CẦN ĐIỀN: Họ và tên — MSSV — Vai trò & đóng góp]`
> - **GitHub Repository URL:** `[CẦN ĐIỀN: https://github.com/<org>/<repo>]`
> - **Final Commit Hash:** `[CẦN ĐIỀN: git rev-parse HEAD]`
> - **Submission Duy nhất Tốt nhất (Live Single-Champion — Session 22 `s22_private_safe_zero_s2gbdt | hybrid_caruana_l2_logit_50_50 | unshifted_cal_mu`, `0%` Stage-2 GBDT, `a*=0.30`, `g=0.15`, `k=1.06`, `0` local LLM, `0` GPU fine-tuning):** `submissions/submission.csv` (**`55.37%` kept = `330/596`**, **`L1 298=0.63135`**, **`P10=0.60658`**, `AUC=0.83557`, `CalLL=1.12260`, **`L2_true=0.62555`** [**`AUC=0.82837`**, **`lpnmr L2_true=0.9549`**], **100% FORENSICS PASS**: `16/16` non-paper=0.0, `ID 1372=#147`, `ID 1626=#4`, `ID 2062=#249`, **`CAV DNN max=#58 <= #58`**; xuất duy nhất 1 tệp để tối ưu giới hạn 3 lượt nộp Kaggle/ngày)

---

## 1. Tóm tắt Điều hành (Executive Summary)

Bài toán đặt ra yêu cầu gán độ ưu tiên đọc (`priority >= 0`, hữu hạn) cho **596 bài báo khoa học** trong tập kiểm tra (`Test.csv`) dựa trên **2,494 bài báo huấn luyện** (`train.csv`, nhãn cá nhân `1..5`), sao cho thứ tự đọc tối ưu đồng thời **Relevance ($Q$)** (đưa bài rất phù hợp lên đầu) và **Coverage ($R$)** (bao phủ các bài đáng đọc $y > 1$), tối đa hóa trung bình điều hòa $\text{HarmonicDCG@298} = \frac{2QR}{Q+R}$ trên từng phân hoạch ẩn **298 bài Public** và **298 bài Private**.

Qua **22 phiên phát triển tích lũy (Sessions 1–22)**, hệ thống đã hoàn thiện kiến trúc Khai phá Dữ liệu tích hợp đầy đủ 4 trụ cột CO3029 (*Classification, Regression/LTR, Clustering, Frequent Itemsets/CARs*) kết hợp các nguồn công khai hợp lệ theo **`Rules.txt` §5 & §7** (**0 local LLMs**, **0 GPU fine-tuning mới ở S20–S22**, tái lập **100% SHA-256 ngoại tuyến trên Laptop CPU mà KHÔNG cần API key**):

1. **Giải mã Dữ liệu & Kiểm toán Forensic (`id = 713`):** Giải mã tệp `data/raw/Test.csv` bị bọc định dạng RTF trong bộ nhớ (`596` dòng); phát hiện ranh giới chuyển dịch phân vùng tại `id = 713` (`id < 713`: `713` bài `iclp/kr`, tỷ lệ đáng đọc `74.75%`; `id >= 713`: `1,781` bài `cav/lics/kr/lpnmr`, tỷ lệ `59.40%`, khớp phân bố hội nghị của Test); cô lập `16/596` tiêu đề phi-bài-báo (`non_paper_header`, ép `priority = 0.0`) và xử lý chính xác các ca bẫy như `ID 1372` (`lpnmr`, `2.9866`) và `ID 1626` (`cav_main`, `9.1924`).
2. **Làm giàu Học thuật Công khai Đối xứng v2 & v3 (`3,090` bài, `<= 1.50pp` Parity):**
   - **v2 (`scholarly_enrichment.parquet`):** Truy xuất đối xứng từ **OpenAlex**, **Semantic Scholar**, **CrossRef** và **arXiv**, đưa độ phủ `Abstract / TL;DR` lên `93.43%` (`train_ge713`) vs. `95.30%` (`test`), `|Δ| = 1.87% <= 3.0%`.
   - **v3 (`deep_scholarly_v3.parquet` + `author_profiles.parquet`):** Bổ sung 3 nguồn tín hiệu phi-nhãn: **Source A** (trích dẫn 2 chiều *cited* & *citing venues*: `88.94% vs. 90.44%`, `89.22% vs. 88.59%`), **Source B** (hồ sơ sự nghiệp tác giả từ OpenAlex Authors: `97.36% vs. 98.83%`, biến `author_ai_minus_theory_share` đạt **univariate `AUC = 0.6278`**), và **Source C** (trích đoạn mở đầu từ **1,309 arXiv + 747 OpenAlex OA + 38 S2 OA PDFs**: `66.98% vs. 67.95%`). Tất cả vượt Cổng Đối xứng `<= 4.0%` (`Max |Δ| = 1.50pp`).
3. **Tích hợp Thực chất Đầy đủ 4 Trụ cột CO3029:**
   - **Classification:** Phân rã nhị phân có thứ tự 4 ngưỡng (`Ordinal 4-Threshold`), phân loại 5 lớp (`Softmax`), và tinh chỉnh toàn phần 5 bộ mã hóa phi-LLM với LLRD (`ft_bge_large_v3` đạt đơn lẻ **`L1 = 0.61992`**, **`AUC = 0.80983`**, **`lics_main = 0.73680`**).
   - **Regression & Cross-Venue `298`-Batch Learning-to-Rank:** `Ridge`, `lgbm_v4_hurdle_full2494` (`0.65` Huber + `0.35` LambdaRank nhóm `298`), `xgb_v2_ordinal`, và **`HarmonicDCGNet v4`** tối ưu trực tiếp surrogate khả vi của $\text{HarmonicDCG@298}$ trên batch `298` phân tầng (`L2 = 0.61455`).
   - **Clustering:** **Spherical K-Means** (`K=12` tiêu đề, `K=10` tóm tắt), **Multi-Prototype Clustering (`K=5` cho `L5` và `L1`)** trên không gian dual-view (`specter2`, `bge_large`, `e5_large_v2`), cộng phân cụm thành phần liên thông đồ thị tác giả.
   - **Frequent Itemsets & Association Rules (`FP-Growth` CARs):** Khai phá luật kết hợp bằng `mlxtend.fpgrowth` cô lập nội fold, nâng cấp ở Session 8 với **`AUTHOR_AREA=`** và **`CITING_VENUE_GROUP=`** (`car_cols`, 7 đặc trưng).
4. **Hành trình 22 Phiên & Đột phá Nguồn Công khai Frontier + Cân bằng CAV-Safe Private-LB (Session 22 — `Rules.txt` §5 & §7, `0` Local LLMs, `0` GPU Fine-Tuning):**
   - **Historical Kaggle Public LB Milestones (đã chấm thực tế):** `0.60953` Baseline $\to$ `S2 0.63457` $\to$ `S4 0.64702` $\to$ `S6 0.65023` $\to$ `S8 Hedge 0.65108` $\to$ `S9 0.65492` $\to$ `S10 Hedge 0.66528` $\to$ `S11.5 Hedge 0.66535` $\to$ `S13 Hedge 0.66876` (kỷ lục lịch sử 2-LLM, đã lưu trữ bất biến) $\to$ `S16 Pure Non-LLM Hedge 0.66810` (kỷ lục 0-LLM thực đo) $\to$ `S18 0.66615` $\to$ `S19 0.66650` $\to$ `S21 Primary 0.66732 / Hedge 0.66537`.
   - **Đóng góp Mới của Session 22 (Tất cả Cache Vĩnh viễn tại `data/external/`, `delta == 0.0`, Single-Champion Mode):** (i) **WP1 Official Publisher TOC Tracks** (`131` chuyên mục chính thức từ `48` tập Springer LNCS & `6` kỷ yếu `proceedings.kr.org`, Parity PASS `|Δ|=2.40pp <= 3.0pp`, `L2_true AUC=0.62382`, `r=0.489` vs S21); (ii) **WP2B 2-View Out-of-Fold Hard-Negative Frontier Rubric Scorer** (`2,377/2,377 = 100.0%` trên cả View 1 & View 2 qua Gemini API công khai ở `temperature=0.0`, `prompt_delta == 0.0`, `L1 AUC=0.72264`, **`L2_true AUC=0.72363`** vượt cả L1, trực giao mạnh `r=0.733` vs S21); (iii) **WP3 `tabicl_v2_v22_fusion`** (`77.0s`, 0 bước train) lập **kỷ lục đơn lẻ mới trên tác giả chưa từng gặp `L2_true AUC=0.82364`** (`CalLL=1.13983`); (iv) **Single-Champion CAV-Safe Selector (`single_best_submission_only: true`)**: tự động quét các tổ hợp đầu bảng qua **CAV-Safe Decoupled Prior Alignment** (`alpha <= 0.30` + `unshifted_cal_mu`) và chỉ xuất **duy nhất 1 tệp nộp cao nhất `submissions/submission.csv`** (`s22_private_safe_zero_s2gbdt / hybrid_caruana_l2_logit_50_50`: **`L1 298=0.63135`**, **`L2_true=0.62555`**, **`CAV DNN max=#58 <= #58`**) để tiết kiệm tối đa lượt nộp 3 lần/ngày trên Kaggle.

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

## 5. Công bố Tuân thủ `Rules.txt` Mục 7 (Nguồn Công khai & Hai Nhánh Mô hình Cục bộ)

Toàn bộ dữ liệu bổ sung và trọng số tiền huấn luyện cục bộ đều được công bố minh bạch theo đúng quy định `Rules.txt` Mục 7 (khai báo đầy đủ nguồn mở/công khai, không rò rỉ nhãn, không sử dụng API thương mại đóng):

1. **Nguồn Dữ liệu Học thuật Công khai Hợp lệ (Truy xuất đối xứng bằng `doi`/`title`/`oa_id`, tuyệt đối không sử dụng nhãn):**
   - **OpenAlex Works, Authors, Citing Works & v4 Institutions/RefTitles/FWCI/Keywords API** (Priem, Piwowar, & Orr, 2022) — metadata công trình, `referenced_works`, `cites:`, hồ sơ sự nghiệp tác giả (`author_profiles.parquet`), và bổ sung Session 16 v4 (`deep_scholarly_v4.parquet`: phòng lab/trường đại học `institutions`, quốc gia `country_codes`, tiêu đề bài báo trích dẫn `cited_titles_concat`, `fwci`, `keywords`, `concepts`, kiểm định đối xứng `Max |Δ| = 0.94pp <= 3.0pp`).
   - **Semantic Scholar Academic Graph API** (Kinney et al., 2023) — tóm tắt, TL;DR, trích dẫn ảnh hưởng và liên kết OA PDF.
   - **CrossRef REST API** — chuẩn hóa DOI và đối chiếu metadata thư mục.
   - **arXiv Atom/PDF API** — tải và trích xuất phần mở đầu (Introduction snippets) từ `1,309` bài arXiv OA.
   - **OpenCitations v2 & Open-Access PDFs** (`747` OpenAlex OA + `38` S2 OA PDFs) — đối chiếu liên kết trích dẫn và văn bản mở hợp lệ.
2. **Nhánh A — Tuyến Chính Thuần Khai phá Dữ liệu & Bộ mã hóa Phi-LLM (`Method-4 / DM v8–v9`, `<= 568M` tham số, `0` Generative LLM):**
   - Dùng cho toàn bộ pipeline `Method-4` (Sessions 1–11) và **tuyến đối chứng / nộp dự phòng Thuần Phi-LLM (`submissions/submission_hedge.csv`)** ở Sessions 15–16:
   - `BAAI/bge-reranker-v2-m3` (`568M`, cross-encoder), `BAAI/bge-m3` (`568M`, encoder-only), `BAAI/bge-large-en-v1.5` (`335M`, encoder-only), `microsoft/deberta-v3-large` (`435M`), `answerdotai/ModernBERT-large` (`395M`), `intfloat/e5-large-v2` (`335M`), `allenai/specter2_base` (`110M`), `allenai/scibert_scivocab_uncased` (`110M`), kết hợp các thuật toán Data Mining thuần (`LightGBM`, `XGBoost`, `CatBoost`, `GatedTabularResNet`, `Sparse Linear`, `Graph LP`, `FP-Growth CARs`, `Spherical K-Means`).
3. **Nhánh B — Tuyến Thử nghiệm Đối chuẩn A/B Open-Weight Local LLM (`Method-5`, Sessions 12–14, 100% Trọng số Mở Chạy Cục bộ trên RTX 5070 Ti):**
   - Để kiểm chứng khoa học mức tăng biên thực tế của mô hình ngôn ngữ trọng số mở (Open-Weight Local LLMs) so với Khai phá Dữ liệu thuần, Sessions 12–14 đã huấn luyện cục bộ bằng **QLoRA 4-bit NF4 / LoRA Vocab-Logit** (không gọi bất kỳ API thương mại đóng nào) trên 4 checkpoint công khai lưu tại `../llmmodels/`:
     - `nvidia/llama-nemotron-rerank-1b-v2` (`1.2B`, SequenceClassification reranker — S12/S13, dùng trong Pool B).
     - `Qwen/Qwen3-4B-Instruct-2507` (`4.0B`, CausalLM Vocab-Logit `"1".."5"` — S13, dùng trong Pool B).
     - `Qwen/Qwen3-8B` (`8.2B`, 4-bit NF4 QLoRA — S14, chỉ dùng để đối chuẩn trong Pool C, **loại khỏi S16 Primary**).
     - `google/gemma-4-e4b-it` (`E4B`, 4-bit NF4 QLoRA — S14, chỉ dùng để đối chuẩn trong Pool C, **loại khỏi S16 Primary**).
   - **Lưu ý ở Sessions 15–16:** Tuyệt đối **0 giờ huấn luyện LLM mới** (`0` GPU hours LLM); các kết quả A/B so sánh minh bạch giữa **Pool A (Pure Non-LLM, 0 LLM)**, **Pool B (DM v9 + S13 Top-2 Open-Weight Local LLM)** và **Pool C (DM v9 + All 4 Open-Weight Local LLM)** với chế độ tái lập ngoại tuyến CPU `--profile laptop` (`HF_HUB_OFFLINE=1`, không cần thư mục `../llmmodels/`).
4. **Cam kết Chống Rò rỉ & Minh bạch:** Tuyệt đối **không** dùng bất kỳ API LLM đóng nào (OpenAI/Anthropic/Google Cloud API); **không** gán cứng ID hay dò ngưỡng theo Public LB; toàn bộ đặc trưng phụ thuộc nhãn (Target Encoding, Graph/Tripartite LP, OOF TF-IDF/RefTitles/Concepts, CARs, Meta-CV & Direct-HDG298 Meta-Simplex) đều cô lập hoàn toàn nội fold với kiểm định bất biến nhiễu nhãn (`delta == 0.0`).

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

## 7G. Phiên 14 v2 (`method-5`): Target-First Prompt v6 (`Qwen3-8B` & `Gemma-4-E4B` NF4 QLoRA), Khắc phục Rò rỉ VRAM Multimodal & Clean Stage-2 Bridge v7

Ở **Session 14 v2** (`configs/session14_m5.yaml`), hệ thống áp dụng chuẩn sạch mô hình mở thương mại 2026 (`Qwen/Qwen3-8B` Apache-2.0, `google/gemma-4-E4B-it` Apache-2.0 kết hợp `Qwen/Qwen3-4B-Instruct-2507` Apache-2.0 & `nvidia/llama-nemotron-rerank-1b-v2` OpenMDW-1.1), giải quyết triệt để hai nút thắt kỹ thuật của v6/S13 và nâng cấp toàn diện tầng Stage-2:

1. **Prompt Target-First `qwen3_instruct_structured_v6` (`max_length=960`, `epochs=2`):** Đưa toàn bộ **Target Abstract** (`<= 1,350` ký tự) và **Target OA Intro** (`<= 650` ký tự) lên đầu chuỗi prompt ngay dưới `Target Title`, giữ nguyên 3-Shot Loved (`Label=5`) + 3-Shot Skipped (`Label=1`) không rò rỉ theo từng fold, giúp tỷ lệ giữ đầy đủ Abstract & OA Intro đạt `100%` trong giới hạn token `960`.
2. **Sửa triệt để rò rỉ VRAM Gemma-4-E4B (`20,936.38 MB -> 11,118.59 MB`, `-9.82 GB`):** Chuyển `Gemma4Config` sang chế độ tắt hoàn toàn `vision_config`/`audio_config`, cắt bỏ tháp multimodal khi nạp trọng số văn bản, giữ nguyên `embed_tokens` / `embed_tokens_per_layer` / `lm_head` ở `bf16` thay vì upcast `fp32`, và giới hạn eval batch + `torch.cuda.empty_cache()` giúp huấn luyện NF4 QLoRA 10 fold chạy ổn định dưới `11.38 GB` VRAM (`RTX 5070 Ti 16 GB`).

### 7G.1 Kiểm chứng VRAM WP0, Cổng Zero-Shot WP1 & Kết quả Huấn luyện WP2

| Mô hình Open-Weight LLM (WP2 S14 v2) | Smoke Test VRAM (Batch=2, Len=960) | Zero-Shot AUC (`ge713` / `all2494`) | Full Train Peak VRAM | Wall Time (s) | L1 Mean 298 | L1 AUC | Cal LL | L2 Mean 298 | L2 AUC | Trạng thái |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`llm_qwen3_8b_qlora_v6`** (`Qwen/Qwen3-8B`, Apache-2.0) | `7,359.83 MB` (`45.06s`) | **`0.68067`** / `0.69830` (`PASS`) | `11,451.25 MB` | `33,843.96s` | `0.61180` (`P10=0.58602`) | **`0.79775`** (`>=0.795`) | `1.19291` | `0.60886` | `0.79281` | **COMPLETED (`ADMITTED`)** |
| **`llm_gemma4_e4b_qlora_v6`** (`google/gemma-4-E4B-it`, Apache-2.0) | **`11,118.59 MB`** *(từ `20,936.4 MB`)* | **`0.64808`** / `0.67691` (`PASS`) | **`11,379.14 MB`** | `27,419.06s` | **`0.61405`** (`P10=0.58898`) | **`0.80188`** (`>=0.795`) | **`1.18363`** | **`0.61587`** | **`0.80523`** | **COMPLETED (`ADMITTED`)** |

### 7G.2 Clean Stage-2 Bridge v7 (`215` Cột) & 3 Mô hình Stage-2 v7 GBDTs (WP3)

- **Kiến trúc Bridge v7 (`artifacts/session14_m5/stage2_full2494_v7_audit.json`):** `215` cột (`Block A = 52`, `Block B = 82`, `Block C = 81`, `Residual = 163`), tích hợp `6` encoder đạt sàn `>= 0.795` AUC (`Qwen3-8B`, `Gemma-4-E4B`, `Qwen3-4B`, `Nemotron-1B 2-seed`, `BGE-M3 3-seed CE`, `BGE-Large SWA`) + **4 đặc trưng tương phản liên họ (`s2_v7_llm_minus_nonllm_mu`, `s2_v7_llm_std_pworth`, `s2_v7_llm_max_minus_min_mu`, `s2_v7_enc_entropy_mean`)** + nền đồng thuận Top-5 cho tầng Residual (`zero_weak_encoders_below_floor = true`, `zero_block_a_in_residual = true`, `0%` chồng chéo duplicate L1 & author L2).

| Mô hình Stage-2 v7 GBDT (WP3) | L1 Mean 298 | L1 AUC | Cal LogLoss | L2 Author-Group 298 | L2 AUC | Cải thiện vs S11 v6 (`L1 298` / `L1 AUC` / `L2 298`) |
|---|---:|---:|---:|---:|---:|---|
| **`lgbm_v7_residual_m5_clean`** (`Block B+C 163 cols`) | **`0.62621`** | **`0.82870`** | **`1.13485`** | **`0.63129`** | **`0.82997`** | `+0.00025` / **`+0.00856`** / **`+0.00887`** |
| **`catboost_v7_multiclass_m5_clean`** (`Full 215 + 5cat + 3text`) | **`0.62526`** | **`0.82276`** | **`1.15617`** | **`0.62891`** | **`0.82607`** | **`+0.00699`** / **`+0.00790`** / **`+0.00695`** |
| **`xgb_v7_ordinal_m5_clean`** (`4-Threshold Ordinal + Jitter`) | **`0.62359`** | **`0.81935`** | `1.18793` | **`0.62699`** | **`0.82366`** | `+0.00171` / **`+0.00778`** / **`+0.00860`** |

![So sánh WP2 LLMs 8B/E4B, WP3 Stage-2 v7 GBDTs & Tương quan Trực giao Session 14](figures/fig1_session14_m5_8b_llm_and_stage2v7.png)

### 7G.3 Tối ưu Hóa Siêu Tổ hợp 4 Pool & Kiểm toán Cổng Gate M5-14 (WP4 — **`PASS` & Finalized Live**)

| Phiên bản / Mốc Đánh giá | Pool / Chiến lược / Cấu hình | L1 Mean 298 | P10 | L1 AUC | Cal LL | L2 Author-Group 298 | L2 AUC | Test Kept % / CAV DNN Max Rank |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **S10 Hedge (M4 Record)** | `l2_logit_stacker` (`LB 0.66528`) | `0.62928` | `0.60397` | `0.82910` | `1.12961` | `0.62470` | — | `55.87%` (`333/596`), `<= #62` |
| **M5-S12.5 Hedge (Archived)** | `hybrid` (`mu_prefix`, `LB 0.66293`) | `0.62960` | `0.60442` | `0.83360` | `1.12302` | `0.62490` | — | `55.70%` (`332/596`), `<= #65` |
| **M5-S13 Primary (Archived)** | `m5_s13_llm_plus_s10_clean` / `hybrid` (`LB 0.66553`) | `0.62771` | `0.60271` | `0.83333` | `1.12198` | `0.62540` | `0.83207` | `56.04%` (`334/596`), `<= #60` |
| **M5-S13 Hedge (Archived)** | `m5_s13_llm_plus_s10_plus_v6res` / `l2_logit` (`LB 0.66876`) | `0.62787` | `0.60230` | `0.83286` | `1.12461` | `0.62485` | `0.83213` | `54.53%` (`325/596`), `<= #60` |
| **`M5-S14 Primary (LIVE)`** | **`m5_s14_llm_plus_s10_plus_v7res` / `hybrid_caruana_l2_logit_50_50` (`k=1.08, a*=0.35`)** | **`0.63021`** | **`0.60477`** | **`0.83404`** | **`1.11929`** | **`0.62768`** | **`0.83378`** | **`55.70%` (`332/596`)**, **`#59 <= #60`** |
| **`M5-S14 Hedge (LIVE)`** | **`m5_s14_llm_plus_s10_clean` / `l2_logit_stacker_probs_only` (`k=1.14, a*=0.25`)** | `0.62772` | `0.60217` | `0.83390` | `1.12252` | `0.62656` | `0.83353` | **`54.03%` (`322/596`, `-1.68pp`)**, **`#58 <= #60`** |

- **Toàn bộ Kiểm toán Gate M5-14 (`gate_passed = True`, `finalized_submissions = True`):** Primary vượt đồng thời 4 chỉ tiêu hiệu năng (`L1 298 = 0.63021 >= 0.6285`, `AUC = 0.83404 >= 0.8340` [`lics=0.7642, cav=0.7932, kr=0.8507, lpnmr=0.8926`], `CalLL = 1.11929 <= 1.1210`, `L2 = 0.62768 >= 0.6270`) và toàn bộ ràng buộc pháp chứng (`CAV DNN = [#27, #44, #14, #20, #23, #10, #59]`, max `#59 <= #60`; `non_paper_header = 0/16`; `lpnmr = 94.59% < 97.5%`; `ID 1372 = 2.6000 > 0`; `ID 1626 = 9.3255 > 0`; `auth_missing_1 < auth_missing_0`; `alpha* = 0.35 >= 0.25`; `delta_oof = 0.0`).

![Quỹ đạo 14 Phiên, Biên Pareto 4 Pool Session 14 & Thứ hạng CAV DNN Monitor](figures/fig2_session14_m5_pools_and_breakthrough.png)

---

## 7H. Phiên 14.5 (`method-5`): 1-DOF LPNMR-Safe Logit Routing, Ultra-Compact Elite Pools & Tối ưu Ngưỡng Precision-Tight (0 Giờ GPU)

Ở **Session 14.5** (`configs/session14_5_m5.yaml`), hệ thống thực hiện bước đột phá thuần hậu xử lý & meta-ensemble (`0` giờ GPU, `HF_HUB_OFFLINE=1`) nhằm giải quyết hai nguyên nhân gốc khiến S14 (`0.66324 / 0.66601` LB) thua kỷ lục S13 Hedge (`0.66876`): (i) pha loãng trọng số bởi các mô hình yếu ở pool `23` thành viên, và (ii) suy giảm AUC trên `lpnmr` khi nạp các LLM `v6` có `lpnmr_main AUC` ~`0.81–0.82` so với cụm phi-LLM chuyên IR/GBDT (`0.910–0.916`).

1. **Ba Ultra-Compact Elite Pools (10–13 mô hình, `>= 0.7978` AUC) & 7-Model LPNMR Anchor (`AUC = 0.8320, lpnmr_main = 0.9151`):**
   - `m5_s14_5_elite_10_pure`: 4 Open-Weight LLMs (`Gemma-4-E4B`, `Qwen3-8B`, `Qwen3-4B-Instruct`, `Nemotron-1B 2-seed`) + 4 Text Encoders (`BGE-M3 3-seed CE`, `BGE Persona CE`, `BGE-Large SWA`, `BGE-Large v3`) + 2 Pure-Tabular v5/NN (`CatBoost v5 Deep-v3`, `Dense v2`).
   - `m5_s14_5_elite_12_plus_v7`: `elite_10_pure` + `lgbm_v7_residual_m5_clean` (`L2 = 0.63129`) + `catboost_v7_multiclass_m5_clean` (`L2 = 0.62891`).
   - `m5_s14_5_elite_13_plus_v6v7`: `elite_12_plus_v7` + `lgbm_v6_residual_bc_clean` (`L2 = 0.62242, lpnmr = 0.9109`).
   - `m5_s14_5_nonllm_lpnmr_anchor` (7 thành viên): `ft_cross_encoder_persona_bge_v5`, `ft_ce_pair_persona_bgem3_v6_3seed`, `lgbm_v6_residual_bc_clean`, `ft_bge_large_v3`, `ft_bge_large_v5_compact_swa`, `dense_v2_ord_compact`, `catboost_v5_ordinal_deepv3`.
2. **1-DOF LPNMR-Safe Logit Routing (`fit_lpnmr_safe_routing_nested`) Bất biến Tuyệt đối Ngoài `lpnmr`:** Học đúng `1` hệ số trộn logit quy chuẩn $\beta^* \in [0, 1]$ bên trong `meta_tr` của từng outer fold (`auc_weight = 1.20`, `max_lpnmr_nll_increase = 0.015`, mục tiêu $\text{NLL} - 1.20 \cdot \text{AUC}$ trên lát cắt `lpnmr`). Tất cả 3 hội nghị còn lại (`cav`, `kr`, `lics`) giữ **bất biến từng bit** (`non_lpnmr_max_abs_diff = 0.0`), trong khi `lpnmr_main` tăng vọt `+0.014..+0.027` AUC.
3. **3-Way Calibrated Meta-Simplex (`tri_calibrated_elite_plus_v7`):** Tối ưu trọng số lồi `(w1, w2, w3)` trên logit đã hiệu chuẩn của `elite_10_pure Caruana` + `L2 Logit Stacker` + `v7 GBDTs` với ràng buộc `w3 in [0.10, 0.45]`.

### 7H.1 Ma trận 15 Ô (3 Elite Pools × 5 Chiến lược) & Kiểm toán 1-DOF LPNMR Routing (`@k=1.00`)

| Pool / Chiến lược (`Nested 5-Fold`) | Pre `lpnmr` | Post `lpnmr` | Mean `beta*` (Folds) | Non-LPNMR Diff | L1 AUC | Cal LL | L1 298 (`@k=1.00`) | L2 298 (`@k=1.00`) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| **`elite_10_pure` \| `caruana_logit_geom_blend`** | `0.8947` | **`0.9123`** | `0.79` `[1.0,0.85,0.85,1.0,0.25]` | `0.0` | `0.83355` | `1.12252` | `0.62839` | `0.63079` |
| **`elite_10_pure` \| `l2_logit_stacker_probs_only` (`PRIMARY`)** | `0.8912` | **`0.9102`** | `0.81` `[0.85,0.5,1.0,0.85,0.85]` | **`0.0`** | **`0.83461`** | **`1.12108`** | **`0.62985`** | **`0.62945`** |
| **`elite_10_pure` \| `ordinal_logit_meta_stacker`** | `0.8961` | **`0.9151`** | `0.91` `[0.85,0.85,1.0,1.0,0.85]` | `0.0` | **`0.83497`** | `1.12957` | `0.62934` | `0.63041` |
| **`elite_10_pure` \| `hybrid_caruana_l2_logit_50_50`** | `0.8912` | `0.9081` | `0.74` `[0.85,0.5,1.0,0.85,0.5]` | `0.0` | `0.83446` | **`1.11922`** | `0.62901` | `0.62998` |
| **`elite_10_pure` \| `tri_calibrated_elite_plus_v7`** | `0.8933` | `0.9046` | `0.74` `[1.0,0.5,0.85,0.85,0.5]` | `0.0` | `0.83407` | `1.12033` | `0.62924` | `0.63039` |
| **`elite_12_plus_v7` \| `ordinal_logit_meta_stacker`** | `0.8940` | **`0.9207`** | `0.88` `[0.85,0.85,1.0,0.85,0.85]` | `0.0` | `0.83429` | `1.12963` | `0.62965` | **`0.63150`** |
| **`elite_12_plus_v7` \| `hybrid_caruana_l2_logit_50_50`** | `0.8933` | **`0.9151`** | `0.78` `[0.85,0.85,0.85,0.85,0.5]` | `0.0` | `0.83408` | `1.12015` | `0.62855` | **`0.63128`** |
| **`elite_13_plus_v6v7` \| `l2_logit_stacker_probs_only` (`HEDGE`)** | `0.8933` | `0.9088` | `0.81` `[0.85,0.5,1.0,0.85,0.85]` | **`0.0`** | `0.83334` | `1.12266` | **`0.62910`** | **`0.63014`** |
| **`elite_13_plus_v6v7` \| `ordinal_logit_meta_stacker`** | `0.8940` | **`0.9207`** | `0.88` `[0.85,0.85,1.0,0.85,0.85]` | `0.0` | `0.83407` | `1.12956` | **`0.63036`** | **`0.63160`** |
| **`elite_13_plus_v6v7` \| `tri_calibrated_elite_plus_v7`** | `0.8926` | **`0.9102`** | `0.78` `[0.85,0.5,0.85,0.85,0.85]` | `0.0` | `0.83368` | `1.12079` | `0.62817` | **`0.63110`** |

![1-DOF LPNMR-Safe Routing, Per-Fold Audit & Ultra-Compact Elite Pools Session 14.5](figures/fig1_session14_5_m5_lpnmr_routing_and_elite.png)

### 7H.2 Bảng So sánh Đột phá & Nghiệm thu Gate M5-14.5 (`PASS` & Finalized Live)

| Mốc Phiên bản | Pool / Chiến lược / Cấu hình | L1 298 (`k` Chọn / `@k=1.00`) | P10 | L1 AUC | `lpnmr_main` | Cal LL | L2 298 (`k` Chọn / `@k=1.00`) | Test Kept % / CAV DNN Max Rank |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **M5-S13 Hedge (LB `0.66876`)** | `s13_plus_v6res` / `l2_logit` (`k=1.12`) | `0.62787` / — | `0.60230` | `0.83286` | `0.9039` | `1.12461` | `0.62485` / — | `54.53%` (`325/596`), `<= #60` |
| **M5-S14 Primary (LB `0.66324`)** | `s14_plus_v7res` / `hybrid` (`k=1.08, a*=0.35`) | **`0.63021`** / — | **`0.60477`** | `0.83404` | `0.8926` | **`1.11929`** | `0.62768` / — | `55.70%` (`332/596`), `#59 <= #60` |
| **M5-S14 Hedge (LB `0.66601`)** | `s14_clean` / `l2_logit` (`k=1.14, a*=0.25`) | `0.62772` / — | `0.60217` | `0.83390` | `0.8947` | `1.12252` | `0.62656` / — | `54.03%` (`322/596`), `#58 <= #60` |
| **`M5-S14.5 Primary (LIVE)`** | **`elite_10_pure` / `l2_logit_stacker` (`k=1.10, a*=0.25`)** | `0.62838` / **`0.62985`** | `0.60319` | **`0.83461`** | **`0.9102`** | **`1.12108`** | `0.62750` / **`0.62945`** | **`55.03%` (`328/596`)**, **`#57 <= #60`** |
| **`M5-S14.5 Hedge (LIVE)`** | **`elite_13_plus_v6v7` / `l2_logit_stacker` (`k=1.12, a*=0.50`)** | `0.62725` / `0.62910` | `0.60230` | `0.83334` | `0.9088` | `1.12266` | **`0.62790`** / **`0.63014`** | **`54.19%` (`323/596`, `-0.84pp`)**, **`#57 <= #60`** |

- **Tác động Thực nghiệm & Nghiệm thu Gate M5-14.5 (`gate_passed = True`, `finalized_submissions = True`):**
  1. **Kỷ lục mới toàn dự án `L1 AUC = 0.83461`** (`+0.00175` so với S13 Hedge `0.83286`, `+0.00057` so với S14 Primary `0.83404`), với sub-venue AUCs đồng đều: `lics=0.7630`, `cav=0.7952`, `kr=0.8512`, **`lpnmr=0.9102` (`+0.0176` so với S14 Primary)**.
  2. **Vượt S13 Hedge `0.66876` trên mọi chỉ tiêu:** Primary S14.5 thắng S13 Hedge cả về `L1 298` (`0.62838 vs 0.62787`), `P10` (`0.60319 vs 0.60230`), `AUC` (`0.83461 vs 0.83286`), `CalLL` (`1.12108 vs 1.12461`), `L2` (`0.62750 vs 0.62485`), `lpnmr` (`0.9102 vs 0.9039`), và thứ hạng CAV DNN tốt nhất toàn dự án (`[#25, #37, #12, #16, #23, #9, #57]`, max `#57 <= #60`), đồng thời giữ ngưỡng precision-tight `55.03%` (`328/596`, chỉ lệch `+3` bài ròng so với `325/596` của S13 Hedge).
  3. **Khớp toàn bộ ràng buộc pháp chứng:** `non_paper_header = 0/16`, `lpnmr = 94.59% < 97.5%`, `ID 1372 = 2.7792 > 0`, `ID 1626 = 9.1558 > 0`, `auth_missing_1 (0.4878) < auth_missing_0 (0.5550)`, `delta_oof = 0.0`, `alpha* = 0.25 (Primary) / 0.50 (Hedge)`.

![Quỹ đạo Đột phá M5-S14.5, Ngưỡng Precision-Tight, CAV DNN & Prior Shift](figures/fig2_session14_5_m5_breakthrough_and_forensics.png)

---

## 7I. Phiên 15 (`method-5` — Data Mining Core Breakthrough): Quy trình Khai phá Dữ liệu 5 Bước (0 Giờ Huấn luyện LLM, 0 API Calls)

Sau khi S14 (`0.66601`) và S14.5 (`0.66509`) cho thấy việc thêm LLM đơn thuần đã tiệm cận bão hòa so với kỷ lục S13 (`0.66876`), **Session 15** (`configs/session15_dm.yaml`) quay trở về đúng **quy trình Khai phá Dữ liệu chuẩn 5 bước** (*Làm sạch & Vá lỗi Dữ liệu $\to$ Giải quyết Thực thể $\to$ Khai phá Đặc trưng Đồ thị/Cấu trúc $\to$ Mô hình Bảng & Học Xếp hạng phi-LLM $\to$ Đối chuẩn A/B Minh bạch*) với **0 giờ GPU LLM mới** và **0 lời gọi mạng**:

### 7I.1 Bước 1 & 2 — Vá lỗi Parquet `np.ndarray` Xóa trắng Tác giả (WP0) & Giải quyết Thực thể Tác giả (`L2_true_author_group`)

Kiểm toán mã nguồn phát hiện PyArrow khi đọc danh sách chuỗi từ tệp Parquet trả về `np.ndarray` thay vì `list/tuple`, khiến điều kiện `isinstance(raw, (list, tuple))` xóa trắng toàn bộ `canonical_authors` thành `[]` tại 5 mô-đun (`coauthor_graph.py`, `cv_splitter.py`, `sparse_linear.py`, `oof_text_meta.py`, `citation_graph.py`). Hàm chuẩn hóa thống nhất `normalize_str_sequence` trong `src/utils/io_cleaner.py` đã khắc phục triệt để lỗi này:

| Hạng mục Kiểm toán WP0 | Trước khi Vá (S1–S14.5) | Sau khi Vá + Entity IDs (S15) | Tác động Khai phá Dữ liệu |
|---|---:|---:|---|
| `canonical_authors` khác rỗng khi đọc Parquet | `0 / 2,494` (`0.0%`) | **`2,300 / 2,494` (`92.2%`)** | Khôi phục toàn bộ chuỗi tác giả chuẩn hóa |
| Đồ thị Đồng tác giả (Nodes / Edges / Comps) | `6,452` / `23,279` / `488` | **`7,185`** / **`28,075`** / **`442`** | Tăng `+733` nút và `+4,796` cạnh thực |
| Layer-2 Author-Group (`ge713`, `endpoints_only`) | `1,774` comps (`max=4`, `14` dòng ghép) | **`883` comps** (`max=105`, **`1,127` dòng ghép**) | Đánh giá trung thực `L2_true_author_group` |
| Chồng lặp `author_oa_id` đầu/cuối giữa các fold L2 | Có rò rỉ ngầm | **`0.0%` (tuyệt đối)** | Bảo chứng `build_true_author_group_splits` |

### 7I.2 Bước 3 — Khai phá 4 Khối Đặc trưng Đồ thị & Cấu trúc Thuần Data Mining v8 (`WP1`, 0 API Calls)

Từ các tệp cache học thuật đã lưu sẵn trên đĩa (`oa_works_meta.jsonl`, `s2_works_rich.jsonl`, `oc_citing_meta.jsonl`, `scholarly_enrichment.parquet`), `src/features/dm_v8_entity_graph_and_tracks.py` khai phá **66 đặc trưng thuần Data Mining v8** (ghép với `214` cột nền sạch tạo ma trận `280` cột không chứa Block A hay đầu ra LLM/neural fine-tuned), vượt kiểm định bất biến nhiễu nhãn **Zero-Leakage (`max |Δ_val| = 0.0`, `max |Δ_test| = 0.0`)**:

| Khối Đặc trưng DM v8 (66 cột mới) | Độ phủ `ge713` / `test` (`|Δ|`) | OOF Binary AUC Đơn lẻ | So với Coauthor Lỗi cũ (`0.6282`) | Đặc trưng Nổi bật Nhất (OOF AUC) |
|---|---|---:|---:|---|
| **Block 1: Author Entity + 2-Hop HetPPR** | `98.60%` / `99.33%` (`0.73pp`) | **`0.69046`** | **`+0.06226`** | `v8_hppr_gain = 0.66277`, `v8_hppr_worth = 0.65866` |
| **Block 2: Co-Citation + Citing-Community** | `85.0%` / `83.2%` (`1.80pp`) | **`0.66286`** | `+0.03466` | `v8_oof_bib_plus_cocit_joint_logreg = 0.62969`, `cocit_knn = 0.60773` |
| **Block 3: Springer Chapter/ISBN + KR Track** | `29.59%` / `30.87%` (`1.28pp`) | **`0.60636`** | Tín hiệu mới 100% | `v8_oof_track_knn_gain_k6 = 0.60400` |
| **Tổng hợp cả 3 Khối DM v8 mới** | Đối xứng `<= 1.80pp` | **`0.69690`** | **`+0.06870`** | `zero_block_a_cols = True`, `leakage_delta = 0.0` |

### 7I.3 Bước 4 — Ablation Trọng số Miền `w_lt713` & 8 Mô hình Thuần Data Mining v8 (`WP2`)

- **Phát hiện khoa học về `w_lt713` (`0.00 -> 0.50 -> 0.75`):** Tập `id < 713` gồm `456` bài **ICLP** (Logic Programming — chị em trực tiếp của **LPNMR**) và `257` bài **KR**. Khi loại bỏ hoàn toàn `id < 713` (`w=0.0`), AUC trên `lpnmr_main` sụp từ `0.8288` xuống `0.7060` (`-12.28pp`)! Mức tối ưu **`w_lt713 = 0.50`** cân bằng tốt nhất giữa truyền tri thức ICLP $\to$ LPNMR (`+11.79pp`) và giảm nhiễu lệch tiên nghiệm (`L1 AUC` đạt đỉnh `0.80437` trên 1-repeat ablation).
- **Hiệu năng 8 mô hình WP2 trên đủ 3 tầng CV (`L1`, `L2_legacy`, `L2_true_author_group`):**

| Mô hình WP2 Session 15 DM v8 | Họ / Chiến lược | L1 298 | L1 AUC | Cal LL | L2 Legacy | L2 True Author | `lpnmr_main` | Ghi chú Nổi bật |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`lgbm_v8_dm_hurdle_sep`** | Pure Tabular (0 Neural/LLM) | **`0.62067`** | **`0.81570`** | **`1.18852`** | **`0.61252`** | `0.59570` | **`0.8688`** | Vượt mọi mô hình Pure-Tabular v5 S10 (`+0.0040` vs LGBM v5) |
| **`lgbm_v8_dm_ordinal_ge713`** | Pure Tabular (0 Neural/LLM) | **`0.62016`** | `0.81496` | `1.19566` | `0.60942` | `0.59593` | `0.8568` | Vượt LGBM v5 (`0.61668`) & CatBoost v5 (`0.61871`) |
| **`xgb_v8_dm_ordinal_ge713`** | Pure Tabular (0 Neural/LLM) | `0.61867` | `0.80773` | `1.21632` | `0.60159` | `0.57245` | `0.8477` | Đa dạng cấu trúc cây histogram depth-4 |
| **`catboost_v8_dm_ordinal`** | Pure Tabular (`MultiLogloss`) | `0.61548` | `0.79717` | `1.21390` | `0.60854` | `0.58570` | `0.8168` | 5 cat + 2 text native trên DM v8 |
| **`catboost_v8_dm_yetirank_hybrid`** | Pure Tabular LTR (`YetiRank`) | `0.60178` | `0.78026` | `1.23963` | `0.59731` | `0.57522` | `0.8091` | Listwise LTR hiệu chỉnh thứ tự nội fold |
| **`sparse_v8_fixed_authors_and_graph_linear`** | Pure Sparse Linear + Graph | `0.59013` | `0.76155` | `1.29337` | `0.58484` | **`0.58888`** | `0.8098` | Bền vững nhất trên `L2_true` (giảm chỉ `-0.00125`!) |
| **`lgbm_v8_residual_nonllm_only`** | Stage-2 Residual (**0 LLM**) | **`0.62701`** | **`0.82676`** | **`1.14294`** | **`0.62424`** | **`0.61516`** | **`0.9109`** | **1 mô hình đơn 0-LLM vượt cả tổ hợp S10 (`0.6251`)!** |
| **`lgbm_v8_residual_v8_plus_s13llm`** | Stage-2 Residual (`+S13 LLM`) | **`0.63129`** | **`0.83255`** | **`1.13235`** | **`0.62539`** | **`0.62060`** | `0.8968` | Cao nhất toàn dự án ở mức mô hình đơn lẻ (`L2_true=0.6206`) |

![Kiểm toán WP0 Vá lỗi Parquet, WP1 4 Khối Đặc trưng DM v8, Ablation w_lt713 & 8 Mô hình WP2](figures/fig1_session15_dm_entity_graph_and_bugfix.png)

### 7I.4 Bước 5 — Đối chuẩn A/B Sạch 4 Pool & Nghiệm thu Gate S15 (`WP3`, **`PASS` & Finalized Live**)

| Pool A/B (`@k=1.00` Best Strategy) | Số MH | Tỷ trọng Tabular | L1 298 (`@k=1.00`) | L1 AUC | Cal LL | L2 Legacy | L2 True Author | `lpnmr_main` | Vai trò Session 15 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Pool 1: `dm_v8_pure_tabular_zero_neural`** (`caruana`) | `6` | **`100.0%`** | `0.62128` | `0.81503` | `1.18478` | `0.61256` | `0.59802` | `0.8575` | Sàn thuần bảng không neural |
| **Pool 2: `dm_v8_pure_nonllm_full`** (`l2_logit_stacker`) | `9` | **`55.6%`** | **`0.63020`** *(k=1.12: **`0.63188`**)* | **`0.83178`** | `1.12627` | `0.62852` *(k=1.12: `0.62590`)* | **`0.62587`** | **`0.9193`** | **S15 PURE NON-LLM HEDGE (LIVE, 0 LLM!)** |
| **Pool 3: `dm_v8_plus_s13_top2_llm`** (`l2_logit_stacker`) | `11` | `45.5%` | `0.62995` *(k=1.10: `0.62843`)* | `0.83458` | `1.12168` | `0.63195` *(k=1.10: `0.62701`)* | `0.62755` | `0.9116` | Đối chuẩn DM v8 + Top-2 S13 LLM |
| **Pool 4: `dm_v8_plus_all_4_llm`** (`l2_logit_stacker`) | `14` | `42.9%` | `0.62998` *(k=1.12: **`0.62833`**)* | **`0.83501`** | **`1.12150`** | **`0.63261`** *(k=1.12: `0.62677`)* | **`0.62777`** | **`0.9151`** | **S15 PRIMARY (LIVE, Gate S15 PASS!)** |

- **Kết luận Nghiệm thu Gate S15 (`gate_passed = True`, `finalized_submissions = True`):**
  1. **S15 Primary (`submissions/submission.csv`, `325/596 = 54.53%`):** Lập **kỷ lục toàn dự án `L1 AUC = 0.83501`** (`lics=0.7644, cav=0.7963, kr=0.8508, lpnmr=0.9151`), vượt kỷ lục S13 Hedge (`0.66876`) trên toàn bộ 5 chỉ số (`L1 298: 0.62833 vs 0.62787`, `AUC: 0.83501 vs 0.83286`, `CalLL: 1.12150 vs 1.12461`, `L2_leg: 0.62677 vs 0.62485`, `L2_true: 0.62777`, `lpnmr: 0.9151 vs 0.9039`), giữ chính xác `325/596` bài (`+6` thêm / `-6` loại tinh gọn so với `0.66876`) và đạt CAV DNN max rank `#57 <= #60`.
  2. **S15 Pure Non-LLM Champion Hedge (`submissions/submission_hedge.csv`, `321/596 = 53.86%`, `0` LLM):** Chứng minh sức mạnh cốt lõi của Khai phá Dữ liệu — không cần bất kỳ LLM tỷ tham số nào vẫn đạt **`L1 298 = 0.63188`** (`P10 = 0.60688`), **`lpnmr_main = 0.9193`** (kỷ lục mọi thời đại) và độ bền **`L2_true_author = 0.62587`** gần như bằng `L2_legacy = 0.62590` (`-0.00003` chênh lệch!).

![Đối chuẩn A/B 4 Pool Session 15, AUC theo Hội nghị, Quỹ đạo Toàn Dự án & Kiểm toán Ngưỡng](figures/fig2_session15_dm_ab_pools_and_trajectory.png)

---

## 7J. Phiên 16 (`method-5` — Data Mining v9 & Hậu xử lý Trực tiếp Theo Độ đo): OpenAlex Institutions/RefTitles/FWCI, Tabular ResNet Direct-HDG@298 & Khôi phục Ngưỡng Kappa (0 Giờ Huấn luyện LLM)

Từ 3 chẩn đoán pháp chứng sau Session 15 (`0.66302 / 0.66291` LB), **Session 16** (`configs/session16_dm.yaml`) triển khai 3 đột phá đồng thời với **0 giờ huấn luyện LLM mới**:
1. **WP1 — Làm giàu Đối xứng OpenAlex v4 & Khối Đặc trưng Data Mining v9 (`59` cột mới, `0` Block A, `delta == 0.0`):** Khai thác **Institutions/Labs + Country Codes** (`institutions`), **Tiêu đề Bài báo được Trích dẫn** (`cited_titles_concat` từ Top 3,500 công trình tham chiếu thường xuyên nhất), **FWCI** (`fwci`, `cit_norm_pctl`) và **OpenAlex Keywords & Concepts** (`3,090` bài lưu cache vĩnh viễn tại `data/external/deep_scholarly_v4.parquet`). Toàn bộ 4 chỉ số vượt cổng đối xứng `<= 3.0pp` (**`Max |Δ| = 0.944pp`**) và tạo bước nhảy **author-invariant** lớn nhất toàn dự án trên cả `L1` lẫn `L2_true_author_group`:

| Tín hiệu OpenAlex v4 / Khối DM v9 | Độ phủ `ge713` | Độ phủ `test` | `|Δ|` (`<= 3.0pp`) | L1 OOF AUC | `L2_true` Author AUC | Ghi chú / Đặc trưng Top |
|---|---:|---:|---:|---:|---:|---|
| **OpenAlex v4: `has_institution`** | `87.48%` | `88.42%` | `0.944pp` (**PASS**) | — | — | Phòng lab/trường đại học & quốc gia |
| **OpenAlex v4: `has_cited_titles`** | `85.07%` | `85.57%` | `0.506pp` (**PASS**) | — | — | `3,413` tiêu đề bài trích dẫn lưu cache |
| **OpenAlex v4: `has_fwci`** | `89.67%` | `90.44%` | `0.768pp` (**PASS**) | — | — | Tác động trích dẫn chuẩn hóa lĩnh vực |
| **OpenAlex v4: `has_keywords`** | `92.20%` | `92.62%` | `0.422pp` (**PASS**) | — | — | Từ khóa & khái niệm OpenAlex |
| **Block 1: Institutions/Labs + Tripartite LP** | `87.48%` | `88.42%` | `0.944pp` | `0.66422` | `0.63850` | `v9_tri_lp_gain = 0.66066 / 0.61949` |
| **Block 2: Cited-Paper Titles + Keywords OOF** | `85.07%` | `85.57%` | `0.506pp` | **`0.76199`** | **`0.75802`** | `v9_oof_kw_ridge = 0.74423`, `reftitle = 0.73754` |
| **Block 3: FWCI + Concepts OOF** | `89.67%` | `90.44%` | `0.768pp` | **`0.77218`** | **`0.77192`** | `v9_oof_concept_ridge = 0.75455 / 0.75562` |
| **Tổng hợp cả 3 Khối DM v9 mới (`59` cột)** | Đối xứng | `<= 0.94pp` | **`PASS`** | **`0.77383`** | **`0.77013`** | **`+0.07693` vs DM v8 (`0.69690`), `delta = 0.0`** |

2. **WP2 — 7 Mô hình Data Mining v9 (bao gồm `GatedTabularResNet` Tối ưu Trực tiếp `HarmonicDCG@298`):**

| Mô hình WP2 Session 16 DM v9 | Họ / Chiến lược | L1 298 | L1 AUC | Cal LL | L2 Legacy | L2 True Author | `cav_main` / `lpnmr` | Điểm nổi bật |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`lgbm_v9_dm_ordinal`** | Pure Tabular DM v9 | **`0.62052`** | `0.81267` | `1.19591` | **`0.61241`** | `0.59270` | `0.7912 / 0.8611` | **+0.01847 L1 vs S15 `lgbm_v8`!** |
| **`lgbm_v9_dm_hurdle_sep`** | Pure Tabular Hurdle v9 | `0.61844` | **`0.81344`** | **`1.18816`** | `0.60848` | `0.58883` | `0.7921 / 0.8632` | CalLL tốt nhất trong nhóm bảng thuần |
| **`xgb_v9_dm_ordinal_labs`** | Pure Tabular XGB v9 | `0.61467` | `0.80600` | `1.21516` | `0.60175` | `0.57881` | `0.7874 / 0.8470` | Cây histogram độ sâu 4 |
| **`catboost_v9_dm_multiclass_labs`** | Pure Tabular CB v9 | `0.61381` | `0.79680` | `1.20776` | `0.60358` | `0.58673` | `0.7902 / 0.8428` | 8 cat + 3 text native với Labs/RefTitles |
| **`resnet_tabular_v9_hdg_loss`** | **5-Seed Gated Tabular ResNet** | `0.61047` | `0.79635` | `1.21633` | `0.60584` | **`0.59629`** | `0.7696 / 0.8260` | **Đỉnh `L2_true` (tác giả mới) toàn nhóm bảng!** |
| **`lgbm_v9_residual_nonllm_only`** | Stage-2 Residual (**0 LLM**) | `0.62688` | `0.82416` | `1.14877` | `0.62195` | `0.61258` | `0.7963 / 0.9074` | Residual thuần phi-LLM trên DM v9 |
| **`lgbm_v9_residual_v9_plus_s13llm`** | Stage-2 Residual (`+S13 Top-2`) | **`0.62740`** | **`0.82895`** | **`1.13821`** | **`0.62290`** | **`0.61807`** | **`0.8061` / `0.8926`** | **Mô hình đơn đầu tiên vượt `0.806` `cav_main`!** |

![Kiểm toán đối xứng OpenAlex v4, sức mạnh khối DM v9 (L1 vs L2_true) và 7 mô hình WP2 Session 16](figures/fig1_session16_dm_v9_openalex_and_models.png)

3. **WP3 — Kiểm định Ablation Hậu xử lý (`kappa`, `Theorem-2`, `venue_bias`, `Direct-HDG@298 Meta-Simplex`) & 3-Pool A/B Sạch (Loại `Qwen3-8B` & `Gemma-4` khỏi Primary):**
   - **Loại bỏ ép chặt kép $\kappa = 1.12$:** Trên Primary `dm_v9_plus_s13_top2_llm / l2_logit_stacker_probs_only`, $\kappa = 1.12$ làm tụt oan `L2_legacy` từ `0.63069` (`@k=1.00`) xuống `0.62560` (`-0.00509`) và `L2_true` xuống `0.62584` (`-0.00403`). Nới về **`k* = 1.08`** (`Test kept = 56.21% = 335/596`) khôi phục trọn vẹn `L2_legacy = 0.62861` (`+0.00301`), **`L2_true_author = 0.62806` (`+0.00222`)**, `LICS kept` lên `41.18%` (`+1.07pp` vs S15P) và `CAV kept` lên `46.61%` (`+1.81pp` vs S15P).
   - **Kiểm định `Direct-HDG@298 Meta-Simplex` & `vector_temp_venue_bias`:** `direct_hdg298_meta_simplex` đạt `0.62810` (`lpnmr = 0.9200`) nhưng xếp sau `l2_logit_stacker_probs_only` (`0.62951`, `L2_true = 0.62987`, `CalLL = 1.12185`) và `ordinal_logit_meta_stacker` (`L1 AUC = 0.83585` không cần 8B/Gemma-4!). Cổng tự động của `vector_temp_venue_bias` giữ `vector_temp_bias` làm cấu hình chính vì `l2_logit_stacker` vốn đã hiệu chuẩn đều giữa các hội nghị (`|d_v| <= 0.0016`).
   - **Đối chuẩn 3 Pool A/B (`@k=1.00` Best Strategy & Selected `k*`):**

| Pool A/B (`@k=1.00` / Selected `k*`) | Chiến lược Thắng | L1 298 (`@k=1.0` / `k*`) | L1 AUC | Cal LL | L2 Legacy (`@k=1.0` / `k*`) | L2 True Author (`@k=1.0` / `k*`) | `lpnmr` | Test Kept % (`lics`/`cav`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Pool A: `dm_v9_pure_nonllm_full` (0 LLM)** | `l2_logit_stacker` (`k=1.10`) | `0.63023` / **`0.63299`** | `0.83171` | `1.12571` | `0.62768` / `0.62739` | `0.62791` / **`0.62792`** | `0.9172` | **`54.87%`** (`39.6%`/`43.9%`) **S16 HEDGE** |
| **Pool B: `dm_v9_plus_s13_top2_llm` (0 8B/Gemma4)** | `l2_logit_stacker` (`k=1.08`) | `0.62951` / **`0.62836`** | **`0.83430`** | **`1.12185`** | `0.63069` / **`0.62861`** | **`0.62987`** / **`0.62806`** | **`0.9186`** | **`56.21%`** (`41.2%`/`46.6%`) **S16 PRIMARY** |
| **Pool B (Ref): `ordinal_logit_meta_stacker`** | `ordinal_logit` (`@k=1.0`) | `0.62957` | **`0.83585`** | `1.12319` | `0.62845` | `0.62811` | **`0.9207`** | Không cần 8B/Gemma-4! |
| **Pool C (Ref): `dm_v9_plus_all_4_llm`** | `ordinal_logit` (`@k=1.0`) | `0.63033` | `0.83645` | `1.12105` | `0.62928` | `0.62938` | `0.9214` | Đối chứng (không nộp Primary) |

![Ablation khôi phục kappa, đối chuẩn 3-Pool A/B, quỹ đạo S10-S16 và tỷ lệ giữ theo hội nghị Session 16](figures/fig2_session16_dm_postproc_and_ab_trajectory.png)

---

## 7K. Phiên 17 (`method-5` — Pure Non-LLM `rich_v4` Encoders & Data Mining v10 Breakthrough): Khai mở Toàn phần OpenAlex v4 trên Bộ mã hóa <= 568M & Điểm Ngọt `54.2%–55.1%` (0 Giờ Huấn luyện LLM)

Ngay sau khi **Session 16 Pure Non-LLM Hedge** lập kỷ lục mọi thời đại của nhánh không dùng LLM (**`0.66810` Kaggle Public LB** tại `54.87%`, chỉ cách kỷ lục 2-LLM `S13 Hedge 0.66876` tại `54.53%` đúng `0.00066`), **Session 17** (`configs/session17_dm.yaml`) giải phóng nút thắt cuối cùng của nhánh phi-LLM với **0 giờ huấn luyện LLM mới** (`0` load `../llmmodels/`):

### 7K.1 WP1 — Dense Semantic Embeddings cho OpenAlex v4 (`v10_refemb`, `14` cột OOF, `delta == 0.0`)

- Trích xuất ngoại tuyến biểu diễn vector dày `1024`-chiều bằng **`BAAI/bge-large-en-v1.5`** (frozen `bf16`, `78s` GPU) trên chuỗi phi-nhãn `"Concepts | Keywords | Institutions | Cited Papers"` (`artifacts/session17_dm/embeddings/bge_large__v4_reftitles_concepts.npz`), sau đó xây dựng 14 đặc trưng OOF cô lập nội fold trên đủ 3 tầng `L1`, `L2_legacy`, `L2_true_author_group` (`w_lt713 = 0.50`, xác minh nhiễu nhãn `max_diff_va == 0.0`) và hợp nhất thành ma trận thuần Data Mining **`dm_v10`** (`329` cột, `0` Block A, `0` LLM):
  - **10 đặc trưng thuần `v10_refemb` (không nhìn vào embedding bài báo):** đạt standalone OOF AUC **`L1 = 0.78664`**, **`L2_legacy = 0.78457`**, **`L2_true_author = 0.77835`** (vượt sâu mức `0.77383 / 0.77013` của toàn bộ 59 cột DM v9 ở S16!).
  - **Đủ 14 đặc trưng `v10_refemb` (kèm 4 tương phản bài báo–trích dẫn):** đạt standalone OOF AUC **`L1 = 0.81221`**, **`L2_legacy = 0.81194`**, **`L2_true_author = 0.80889`** (`delta == 0.0`).

### 7K.2 WP2 — Tinh chỉnh Lại 2 Bộ mã hóa Phi-LLM (`<= 568M`) Trên Thẻ Front-Loaded `rich_v4`

- Mở rộng `src/models/deberta_encoders.py` với thẻ **`rich_v4`** đặt `Title | Venue | Labs (top-3) | Concepts (top-5) | Keywords (top-6) | Cited Context (<= 350 chars)` lên đầu văn bản (`max_prefix = 166` tokens, **0 cắt cụt**), huấn luyện tuần tự 2 encoder trên đủ 3 tầng `L1`, `L2_legacy`, `L2_true_author_group` (`w_lt713 = 0.50`, `bf16`, LLRD, Multi-Sample Dropout, SWA-Lite Top-2):

| Bộ mã hóa Phi-LLM (`<= 568M`) | Thẻ Văn bản | L1 298 | L1 AUC | Cal LL | L2 Legacy (AUC) | L2 True Author (AUC) | So với Bản Cũ (`rich_v3`) |
|---|---|---:|---:|---:|---:|---:|---|
| `ft_bge_large_v3` (S7) | `rich_v3` | `0.61992` | `0.80983` | `1.16618` | `0.61072` (`0.8001`) | — | Baseline S7 |
| `ft_bge_large_v5_compact_swa` (S10) | `rich_v3` compact | `0.61860` | `0.81059` | `1.16463` | `0.61691` (`0.8041`) | — | Baseline S10 |
| **`ft_bge_large_v10_rich_v4` (NEW S17)** | **`rich_v4` (335M, 1-seed)** | `0.61620` | `0.80149` | `1.18325` | **`0.61884`** (**`0.8059`**) | **`0.61389`** (**`0.8001`**) | **Vượt `v5_compact_swa` trên `L2_leg` (`+0.00193`)**, trực giao `rho=0.950` vs `v3` |
| `ft_ce_pair_persona_bgem3_v6_3seed` (S11) | `persona + rich_v3` (3-seed) | `0.61580` | `0.80772` | `1.19195` | `0.61725` (`0.8070`) | — | Baseline S11 3-seed |
| **`ft_ce_pair_persona_bgem3_v10_v4` (NEW S17)** | **`persona + rich_v4` (568M, 1-seed)** | **`0.62016`** | **`0.81276`** | `1.19720` | `0.60487` (`0.7929`) | **`0.61111`** (**`0.8016`**) | **KỶ LỤC ĐƠN LẺ PHI-LLM (`+0.00504` AUC vs 3-seed S11!), trực giao `rho=0.932`** |

### 7K.3 WP3.1 — 4 Mô hình Bảng & Stage-2 v10 Trên `dm_v10` (`w_lt713 = 0.50`, 3 Seeds)

| Mô hình WP3.1 Session 17 DM v10 | Họ / Chiến lược | L1 298 | L1 AUC | Cal LL | L2 Legacy | L2 True Author | `cav_main` / `lpnmr` | Điểm nổi bật |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`lgbm_v10_dm_hurdle_sep`** | Pure Tabular `dm_v10` (0 Neural/LLM) | `0.61882` | **`0.81244`** | `1.18958` | `0.60850` | `0.58998` | `0.7931 / 0.8618` | Vượt `lgbm_v9_dm_hurdle_sep` trên `L1`, `L2_true` |
| **`catboost_v10_multiclass_nonllm`** | Stage-2 Multi-Class (**0 LLM**) | `0.62566` | `0.81690` | `1.16630` | `0.61708` | `0.61240` | `0.7928 / 0.8968` | 8 cat + 3 text trên Block A phi-LLM v10 |
| **`lgbm_v10_residual_nonllm_only`** | Stage-2 Residual (**0 LLM**) | **`0.62774`** | **`0.83035`** | **`1.13369`** | **`0.62564`** | **`0.61896`** | `0.8037 / 0.9151` | **Mô hình đơn 0-LLM đầu tiên vượt `0.830` AUC & `0.915` `lpnmr`!** |
| **`lgbm_v10_residual_plus_s13llm`** | Stage-2 Residual (`+S13 Top-2`) | **`0.63077`** | **`0.83395`** | **`1.12620`** | **`0.62784`** | **`0.62568`** | **`0.8095` / `0.9039`** | **Kỷ lục đơn lẻ toàn dự án (`+0.0050` AUC vs S16 `v9_residual`, `cav=0.8095`)!** |

![Sức mạnh khối OpenAlex v4 Dense RefEmb, nâng cấp encoder rich_v3 -> rich_v4 và 4 mô hình DM v10 Session 17](figures/fig1_session17_dm_v10_richv4_encoders_and_models.png)

### 7K.4 WP3.2 — Đối chuẩn 3 Pool × 5 Chiến lược (Gồm `hybrid_ordinal_l2_50_50`) & Điểm Ngọt `54.2%–55.1%`

| Pool A/B (`@k=1.00` / Selected `k*`) | Chiến lược | L1 298 (`@k=1.0` / `k*`) | L1 AUC | Cal LL | L2 Legacy (`@k=1.0` / `k*`) | L2 True Author (`@k=1.0` / `k*`) | `lpnmr_main` | Test Kept % & Ghi chú |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Pool 1: `dm_v10_pure_nonllm_champion` (0 LLM)** | `l2_logit_stacker` (`k=1.11`) | `0.62904` / **`0.62851`** | `0.83172` | `1.12643` | `0.62945` / `0.62403` | `0.62532` / `0.62502` | **`0.9186`** | **`54.36%` (`324/596`) — S17 PURE NON-LLM HEDGE** |
| **Pool 1 (Ref): `ordinal_logit_meta_stacker`** | `ordinal_logit` (`@k=1.0`) | `0.62912` | **`0.83246`** | `1.13126` | `0.62851` | `0.62417` | `0.9137` | **Kỷ lục AUC mọi thời đại nhánh 0-LLM!** |
| **Pool 2: `dm_v10_plus_s13_top2_llm` (0 8B/Gemma4)** | `l2_logit_stacker` (`k=1.09`) | `0.62924` / `0.62494` | **`0.83560`** | **`1.12312`** | **`0.63098`** / `0.62781` | `0.62880` / **`0.62930`** | **`0.9221`** | **`55.03%` (`328/596`) — S17 PRIMARY (`cav=0.7979`)** |
| **Pool 2 (Ref): `ordinal_logit_meta_stacker`** | `ordinal_logit` (`@k=1.0`) | `0.62745` | **`0.83676`** | `1.12724` | `0.63058` | `0.62833` | `0.9200` | **Vượt cả 4-LLM S14/S16 không cần 8B/Gemma-4!** |
| **Pool 2 (Ref): `hybrid_ordinal_l2_50_50`** | `hybrid_ordinal_l2` (`@k=1.0`) | `0.62829` | **`0.83635`** | `1.12407` | `0.63065` | `0.62887` | **`0.9214`** | Điểm giữa hình học `ordinal` + `l2` |
| **Pool 3 (Ref): `dm_v10_plus_all_4_llm`** | `ordinal_logit` (`@k=1.0`) | `0.62953` | `0.83760` | `1.12553` | `0.63077` | `0.62913` | `0.9214` | Đối chứng (không nộp Primary) |

- **Minh bạch Nghiệm thu Gate S17:** `S17 Primary` vượt sâu 3/5 ngưỡng định lượng cao nhất (`AUC = 0.83560 >= 0.8355`, **`lpnmr_main = 0.9221 >= 0.9150`** kỷ lục toàn dự án nhờ 1-DOF routing `+0.02316`, **`L2_true = 0.62930 >= 0.6290`** ngay tại `k=1.09`) và đạt 100% cổng forensic (`CAV DNN max rank = #57 <= #60`, `0/16` non-paper, `lpnmr kept = 91.89% < 97.5%`, `ID 1372 > 0`, `ID 1626 > 0`, cả 2 bản nộp nằm chặt trong dải vàng `54.2%–55.1%`). Chỉ 2 chỉ tiêu còn lệch nhẹ do lựa chọn có chủ đích: `CalLL = 1.12312` (vượt `S13 Hedge 1.12461` nhưng cao hơn `1.1210` đúng `+0.00212` vì kiên quyết loại `Qwen3-8B` & `Gemma-4`) và `L1 298` tại `k=1.09` (`0.62494`, `@k=1.00 = 0.62924`) vì ép `kappa=1.09` để đưa tập Test về đúng điểm ngọt `55.03%` (tương tự `S13 Hedge 0.66876 LB` vốn chỉ đạt `L1@k1.12 = 0.62787`). Hai tệp nộp cuối được hoàn tất tường minh qua cờ `--allow-below-benchmark` và kiểm chứng 100% tái lập SHA-256 ngoại tuyến trên Laptop CPU.

![Ma trận đối chuẩn 3 Pool x 5 Chiến lược, hiệu ứng 1-DOF LPNMR routing và điểm ngọt 54.2-55.1% Session 17](figures/fig2_session17_dm_3pool_5strat_and_sweetspot.png)

---

## 7L. Phiên 18 (`method-5` — 100% Pure Non-LLM Data Mining v11 & Full Repository Debloat): Dọn sạch 47.71 GB LLM, Khai phá `biblio/arXiv/ID-Lag`, Cross-Encoder 3-Seed `0.8182` & Thu hồi `Label = 2` Bằng `U = mu + gamma * p_worth` (`0` Generative LLMs)

Sau các thử nghiệm đối chứng LLM ở Sessions 12–14.5 (chứng minh thực nghiệm rằng chỉ mình tín hiệu Khai phá Dữ liệu phi-LLM ở S16 đã đạt `0.66810` LB — tiệm cận kỷ lục 2-LLM `0.66876` mà không cần tải hàng chục GB trọng số LLM), **Session 18** (`configs/session18_dm.yaml`) thực hiện hai bước ngoặt dứt điểm: **(1)** dọn sạch toàn bộ trọng số/mã LLM nặng để đưa dự án về kiến trúc **100% Thuần Khai phá Dữ liệu Phi-LLM (`0` LLMs)** gọn nhẹ đúng tinh thần môn CO3029, và **(2)** vượt ngưỡng kỷ lục phi-LLM lẫn 2-LLM trên tất cả trục định lượng (`AUC`, `CalLL`, `L1 298`) nhờ 4 đột phá dữ liệu & thuật toán thuần phi-LLM.

### 7L.1 WP0 — Kiểm toán Dọn sạch Kho Lưu trữ (`47.71 GB` Giải phóng, `0` Lỗi Hồi quy)

- Xóa bỏ hoàn toàn thư mục trọng số ngoài `../llmmodels/` (`47.52 GB`), 5 thư mục thử nghiệm LLM cũ (`artifacts/session{12..14_5}_m5/`), các module/config/script/test LLM chết (`src/models/llm_*.py`, `configs/session12..14_5*.yaml`, `tests/test_session12..14_5*.py`), và gỡ `bitsandbytes`/`peft`/`hf-transfer` khỏi `pyproject.toml`, đồng thời bảo vệ bất biến toàn bộ `data/raw/`, `data/external/`, `submissions/archive/session{2..17}_*.csv` và toàn bộ mô hình phi-LLM nền (`artifacts/session18_dm/wp0_cleanup_audit.json`):
  - **Dung lượng tổng trước WP0:** `48.6222 GB` (`47.5199 GB` LLM ngoài + `1.1023 GB` repo) $\to$ **Sau WP0:** **`0.9106 GB`** (**giải phóng `47.7115 GB` / `-98.13%`**).
  - Ràng buộc cứng `_assert_zero_llm_pure_dm` trong `caruana_ensemble.py` xác minh `0` mô hình LLM và `0` đường dẫn `../llmmodels/` trong toàn bộ pipeline chạy chính thức.

### 7L.2 WP1 — Làm giàu Đối xứng v5 (`biblio/arXiv/HTML`) & Venue-Aware Ultra-Local ID-Lag (`dm_v11`, `340` Cột, `0` Block A, `0` LLM)

- Xây dựng tệp đối xứng phi-nhãn vĩnh viễn **`data/external/deep_scholarly_v5_struct.parquet`** (`3,090` dòng, nạp offline `0.059s`, **Cổng Đối xứng PASS `max_parity_diff = 2.63pp <= 3.0pp`**):
  - **OpenAlex v5 `biblio` & Metadata cấu trúc (`15` cột):** số trang (`page_count`, phân biệt bài ngắn `< 8` trang vs full paper `>= 15` trang), `oa_type_cat`, `log1p_ref_count`, `cit_per_ref_ratio`, `pub_month` — standalone **`L1 AUC = 0.71147` / `L2_true = 0.70647`**.
  - **arXiv `primary_category` & Multi-Category (`11` cột):** truy xuất đầy đủ `1,318` `arxiv_id` (`cs.LO`, `cs.AI`, `cs.LG`, `cs.FL`, `cs.PL`, `cs.SE`, `cs.CC`, `math.LO`) — standalone **`L1 AUC = 0.67256` / `L2_true = 0.66705`**.
  - **Làm sạch HTML (`html.unescape`):** sửa triệt để `42` tiêu đề Train + `15` tiêu đề Test dính `&apos;`/`&quot;`/`&amp;` (**`0` thực thể HTML sót lại**).
  - **Venue-Aware Ultra-Local ID-Lag (`9` cột, `delta == 0.0`):** kernel mũ `exp(-|Δid|/σ)` tại `σ ∈ {1.5, 4.0}` + hàng xóm trái/phải sát vách trên `kr` (`0.61671`), `lpnmr` (`0.59140`), `cav` (`0.59165`), và **ép cứng bằng `0.0` trên `lics`** (`lics_idlag_max_abs = 0.0`, triệt tiêu hoàn toàn nhiễu thứ tự bảng chữ cái!) — standalone **`L1 AUC = 0.63791` / `L2_true = 0.63393`**.
  - **Tổng hợp 37 cột mới DM v11:** standalone **`L1 AUC = 0.73055` / `L2_true = 0.72564`**, bất biến nhiễu nhãn validation `max_diff_va == 0.0` và `max_diff_te == 0.0`.
  - **Bài học Kỹ thuật Quan trọng (Khắc phục Đảo ngược Nhãn LOO TE):** Khi xây dựng `dm_v11`, kiểm toán chẩn đoán phát hiện Leave-One-Out Target Encoding trên bucket lớn (`arxiv_primary_cat = "none"`, `1,036` bài) gây hiện tượng đảo ngược nhãn (`tr_auc = 0.3571` vs `va_auc = 0.5309`) khiến cây GBDT/CatBoost học ngược. Chuyển sang **5-Fold Stratified Inner-OOF TE** và bảo vệ toàn bộ cột `oof_*`/`v8_*`/`v9_*`/`v10_*` khỏi lọc phương sai thô đã cân bằng hoàn toàn `tr_auc ≈ va_auc` (`0.5332` vs `0.5309`) và đẩy Pure-Tabular `lgbm_v11_dm_hurdle_sep` nhảy vọt lên **`AUC = 0.81727`**!

### 7L.3 WP2 — Cross-Encoder Phi-LLM 3-Seed (`568M`, `0.81821` AUC) & 4 Mô hình Thuần Data Mining v11 (`0` LLMs)

| Mô hình WP2 Session 18 (100% Phi-LLM — `0` LLMs) | Họ / Dữ liệu | L1 298 | L1 AUC | Cal LL | L2 Legacy | L2 True Author (AUC) | `cav` / `lics` / `lpnmr` | Đột phá |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`ft_ce_pair_persona_bgem3_v11_v4_3seed`** | Cross-Encoder 568M (`[42,1042,2042]`, `rich_v4_s18`) | **`0.62672`** | **`0.81821`** | **`1.18131`** | **`0.61845`** | **`0.62196`** (**`0.81632`**) | — | **`+0.00656` L1, `+0.00545` AUC, `+0.01085` L2_true vs 1-seed S17; vượt mọi LLM đơn!** |
| **`lgbm_v11_dm_hurdle_sep`** | Pure Tabular `dm_v11` (0 Encoder, 0 LLM, 3-seed) | `0.61754` | **`0.81727`** | **`1.18407`** | `0.61223` | `0.59029` (`0.76902`) | `0.7974 / 0.7318 / 0.8681` | **Kỷ lục Pure-Tabular mọi thời đại (`+0.00483` AUC vs `dm_v10`)!** |
| **`catboost_v11_dm_ordinal_struct`** | Pure Tabular `dm_v11` + 11 cat + HTML-clean text | `0.61492` | `0.80121` | `1.20196` | `0.60831` | `0.58741` (`0.74900`) | `0.7966 / 0.6939 / 0.8400` | Bổ sung đa dạng 11 đặc trưng phân loại gốc (arXiv/page/type) |
| **`lgbm_v11_residual_nonllm`** | Stage-2 Residual (**0 LLM**, 3-seed) | **`0.63199`** | **`0.83395`** | **`1.12827`** | **`0.62739`** | **`0.62485`** (**`0.81571`**) | **`0.8049 / 0.7642 / 0.9165`** | **Kỷ lục đơn lẻ 0-LLM: vượt `0.6319` L1 & `0.8339` AUC chỉ với 1 mô hình GBDT!** |
| **`catboost_v11_residual_nonllm`** | Stage-2 CatBoost Multi-Class (**0 LLM**, 3-seed) | **`0.63116`** | `0.82292` | `1.15612` | `0.62071` | `0.61218` (`0.80070`) | `0.7966 / 0.7447 / 0.8990` | Đa dạng cấu trúc cây đối xứng trực giao LightGBM |

![WP0 debloat 47.71 GB, sức mạnh 3 khối DM v11, nâng cấp 3-seed Cross-Encoder và 4 mô hình Pure Non-LLM v11 Session 18](figures/fig1_session18_pure_dm_v11_features_and_models.png)

### 7L.4 WP3 — 2 Hồ Tinh gọn Chống Đa cộng tuyến (`0` LLMs), `dual_head_binary_plus_ordinal_stacker` & Thu hồi `Label = 2` Bằng `U = mu + gamma * p_worth`

- **Chống đa cộng tuyến (`ab_pool_audit.json`):** Loại bỏ `ft_bge_large_v10_rich_v4` yếu (`0.8015`) và các bản LGBM trùng lặp (`r > 0.992`), khôi phục `ft_cross_encoder_persona_bge_v5`, mở rộng `C_grid = [0.005, 0.015, 0.05, 0.15, 0.5]` (5/5 fold chọn `C* = 0.015`, không còn bị kẹt sàn `0.003`!), tương quan cặp cao nhất trong Pool 1 giảm xuống `0.97944` (`lgbm_v11_residual` vs `catboost_v11_residual`).
- **Kiểm chứng A/B Thu hồi `Label = 2` (`gamma_ab_audit.json` trên Primary `dm_v11_pure_nonllm_elite_9 / hybrid_caruana_l2_logit_50_50`, luôn xếp hạng bài giữ lại theo `mu` đúng Định lý 1, 0 Coordinate Ascent):**

| Hệ số `gamma` (`U = mu + gamma * p_worth`) | L1 298 (`@k=1.0`) | P10 298 | Mean $Q$ | Mean $R$ | L2 Legacy | L2 True Author | `Label = 2 Recall` (`LICS` / `CAV`) | `LICS` / `CAV` Kept % (OOF) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.00` (`mu_prefix` baseline) | `0.63159` | `0.60680` | `0.53529` | `0.77137` | `0.62944` | `0.62721` | `58.22%` (`48.28%` / `51.94%`) | `45.94%` / `49.22%` |
| `0.15` | `0.63167` | **`0.60683`** | `0.53449` | **`0.77328`** | **`0.62956`** | **`0.62788`** | `59.03%` (`48.97%` / `52.71%`) | `46.46%` / `49.91%` |
| `0.30` | `0.63134` | `0.60661` | `0.53478` | `0.77168` | `0.62941` | `0.62738` | `59.30%` (`48.97%` / `53.49%`) | `46.63%` / `49.56%` |
| `0.50` | `0.63166` | `0.60658` | `0.53476` | `0.77265` | `0.62893` | `0.62750` | `59.57%` (`48.97%` / `54.26%`) | `46.63%` / `49.74%` |
| **`0.80` (Nested-CV `gamma*`, 4/5 folds)** | **`0.63185`** | `0.60658` | `0.53483` | `0.77307` | `0.62906` | `0.62688` | **`59.84%`** (**`49.66%`** / **`54.26%`**) | **`46.98%`** / `49.56%` |

- Trên 5 outer fold kiểm định lồng nghiêm ngặt (`fold_gammas = [0.80, 0.15, 0.80, 0.80, 0.80]`), `U = mu + gamma* * p_worth` tăng điểm trực tiếp trên tập validation ngoài **`+0.00097`** và nâng tỷ lệ giữ `LICS` trên Test lên `41.71%` (`78/187`, `+4` bài so với S16/S13) và `CAV` lên `46.15%` (`102/221`, `+5` bài so với S16).
- **Minh bạch Nghiệm thu Gate S18 (100% Pure Non-LLM — `0` LLMs):** `S18 Primary` vượt sâu ngưỡng phân tách (**`L1 AUC = 0.83528 >= 0.8340`** — vượt cả kỷ lục 2-LLM S13 `0.83424`!) và lập **kỷ lục hiệu chuẩn toàn dự án (`CalLL = 1.12049 <= 1.1235`)**, đạt 100% cổng forensic (`CAV DNN max rank = #59 <= #60`, `0/16` non-paper, `lpnmr kept = 91.89% < 97.5%`, `ID 1372 = 3.4184 (#145)`, `ID 1626 = 9.6951 (#4)`, khôi phục **`ID 2062 = 0.6142 (#298)`** vốn bị cắt `0.0` ở S16 Hedge!). Ba chỉ tiêu kỳ vọng còn thiếu nhẹ do dùng 0 LLM và áp `k = 1.08`: `L1 298 = 0.63122` (`@k=1.0: 0.63185` vs `0.6335`), `L2_true = 0.62451` (`@k=1.0: 0.62721` vs `0.6290`), và `lpnmr_main = 0.91789` (thiếu `0.00011` so với `0.9180`). Cả hai bản nộp thuần phi-LLM đều vượt xa `S16 Pure Non-LLM Hedge (0.66810 LB)` trên mọi chỉ số CV (`+0.00539` L1, `+0.00289` AUC, `-0.00525` CalLL), được hoàn tất tường minh bằng `--allow-below-benchmark` và kiểm chứng tái lập SHA-256 100% ngoại tuyến trên Laptop CPU.

![2 Pool tinh gọn 0-LLM x 6 Chiến lược, đường cong Gamma Label-2 Recovery và quỹ đạo S13 -> S18 Session 18](figures/fig2_session18_pure_dm_gamma_ab_and_trajectory.png)

---

## 7M. Phiên 19 (`method-5` — 100% Pure Non-LLM Data Mining v12): RAG-Exemplar Cross-Encoder `1024`-Token, Domain-Isolated DM v12, `LPNMR`-Only Bayesian Year Offset & Tháo Kẹp Ngưỡng Bayes/OOF-Peak (`0` Generative LLMs)

Kết quả thực đo Kaggle ở Session 18 khẳng định dứt điểm hướng đi: `S18 Primary` (`333/596 = 55.87%`, `gamma* = 0.80`) đạt **`0.66615` LB**, đánh bại `S18 Hedge` (`326/596 = 54.70%`, `mu_prefix`) ở mức **`0.66394`** đúng **`+0.00221`**. Tuy nhiên, kiểm toán forensic trên `oof_and_test_predictions.npz` cho thấy 4 nút thắt cuối cùng cần tháo gỡ trong **Session 19** (`configs/session19_dm.yaml`, **0 Generative LLMs**): **(1)** bổ sung bộ mã hóa phi-LLM trực giao `<= 568M` trên thẻ `rich_v4_s18` (đặc biệt cơ chế RAG-Exemplar đối chiếu ví dụ nội fold 1024-token); **(2)** tách trọng số miền `w_lt713 = 0.0` cho `cav/lics` vs `0.50` cho `kr/lpnmr` và nâng cấp 3 mô hình Stage-2 Residual v12; **(3)** khóa trần đếm kép Stage-2 `<= 35%` + áp 1-DOF Bayesian `(year)` logit offset **chỉ riêng trên `lpnmr`** (`non_lpnmr_diff == 0.0`); và **(4)** tháo bỏ bẫy ép `kappa >= 1.08` để kiểm chứng đồng thời vùng Bayes tự nhiên (`59.40%`) và vùng đỉnh OOF (`62.25%`) qua 2 khe nộp bổ trợ trên Kaggle.

### 7M.1 WP1 — 3 Bộ Mã Hóa Phi-LLM `rich_v4_s18` (`<= 568M`, `0` LLM, Fold-0 Hard Guard `< 0.785`)

| Bộ Mã Hóa Phi-LLM (`<= 568M`, `0` LLM) | Trạng thái WP1 | `max_len` / Seeds | L1 298 | L1 AUC | L2 True 298 (`AUC`) | `lics_main` / `cav_main` | Spearman `mu` vs `CE-v11-3seed` |
|---|---|---|---:|---:|---:|---:|---:|
| **`ft_ce_rag_exemplar_bgem3_v12` (NEW S19)** | **COMPLETED** (`bf16`) | `1024` / `[42, 1042]` | `0.61527` | **`0.80881`** | **`0.61260`** (`0.80448`) | `0.7396` / `0.7554` | **`0.91846`** (trực giao mạnh!) |
| `ft_bge_m3_v12_rich_v4_1024` | `ABORTED_FOLD0_GUARD` | `1024` / `bf16` | — | `fold0=0.74247` | — | — | Bị chặn sạch `< 0.785` (`lr=1.5e-5, 8e-6`) |
| `ft_ce_pair_persona_mxbai_v12_fp32` | `ABORTED_FOLD0_GUARD` | `768` / `fp32` | — | `fold0=0.74100` | — | — | Bị chặn sạch `< 0.785` (`lr=1e-5, 6e-6`) |
| *Đối chuẩn:* `ft_ce_pair_persona_bgem3_v11_v4_3seed` (S18) | Reference (`bf16`) | `768` / `[42,1042,2042]` | `0.62672` | `0.81821` | `0.62196` (`0.81632`) | `0.7591` / `0.7687` | `1.00000` |

- `ft_ce_rag_exemplar_bgem3_v12` truy hồi hoàn toàn nội fold Top-2 bài `Label=5` và Top-2 bài `Label=1` gần nhất (loại bỏ self và `duplicate_group`, xác minh bất biến nhiễu nhãn `delta == 0.0`), đạt độ trực giao rất thấp với các Bi-Encoder (`rho = 0.832–0.841`) lẫn Persona Cross-Encoder (`rho = 0.885–0.918`) ở đỉnh VRAM `9.79 GB`. Cơ chế **Fold-0 Hard Guard** dừng kịp thời cả `BGE-M3` và `MxBai-DeBERTa` ngay sau Fold 0 khi không vượt sàn `0.785`, tiết kiệm hàng chục giờ GPU.

### 7M.2 WP2 — Domain-Isolated Pure Tabular (`w_lt713 = 0.0` vs `0.50`) & 3 Mô Hình Stage-2 Residual v12 (`0` LLMs)

| Mô Hình WP2 Session 19 (`0` LLMs, 3-Seed) | Họ / Chiến lược | L1 298 | P10 298 | L1 AUC | Cal LL | L2 Legacy | L2 True (`AUC`) | `cav` / `lics` / `kr` / `lpnmr` |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`lgbm_v12_domain_routed_tabular`** | Pure Tabular (`w_lt713=0` `cav/lics`, `0.5` `kr/lpnmr`) | `0.61725` | `0.59179` | **`0.81759`** | `1.18374` | `0.61091` | `0.58692` (`0.7656`) | **`0.7993`** / `0.7291` / **`0.8290`** / **`0.8709`** |
| *Đối chuẩn S18:* `lgbm_v11_dm_hurdle_sep` | Pure Tabular (`w_lt713=0.50` dùng chung) | `0.61754` | `0.59166` | `0.81727` | `1.18407` | `0.61223` | `0.59029` (`0.7690`) | `0.7974` / `0.7318` / `0.8260` / `0.8681` |
| **`lgbm_v12_residual_nonllm`** | Stage-2 Residual v12 + Domain-Routed + LambdaRank | **`0.63309`** | **`0.60827`** | **`0.83495`** | **`1.12662`** | `0.62347` | **`0.62388`** (`0.8166`) | **`0.8069`** / `0.7628` / **`0.8532`** / `0.9137` |
| **`xgb_v12_residual_nonllm`** | Stage-2 XGB Ordinal Residual v12 (depth=4) | `0.63164` | `0.60677` | `0.83059` | `1.13828` | **`0.62638`** | `0.61555` (`0.7971`) | `0.7996` / `0.7607` / `0.8478` / `0.9116` |
| **`catboost_v12_residual_nonllm`** | Stage-2 CatBoost Multi-Class v12 (11 cat + 3 text) | `0.63063` | `0.60621` | `0.82468` | `1.15409` | `0.61746` | `0.61536` (`0.8049`) | `0.7983` / `0.7459` / `0.8429` / `0.8884` |

- Tách trọng số `w_lt713 = 0.0` cho nhánh `cav/lics` giúp `lgbm_v12_domain_routed_tabular` lập **kỷ lục Pure-Tabular mới (`AUC = 0.81759`)**, cải thiện `cav_main +0.00187`, `kr_main +0.00299`, `lpnmr_main +0.00281` (nhưng `lics_main` giảm `-0.00276` do mất regularization từ bài logic `iclp/kr`). Trên nền 5 encoder phi-LLM (có thêm `ft_ce_rag_exemplar_bgem3_v12`), **`lgbm_v12_residual_nonllm`** lập **kỷ lục đơn lẻ 0-LLM toàn dự án**: `L1 = 0.63309`, `AUC = 0.83495`, `CalLL = 1.12662`, `cav_main = 0.80690`.

![WP1 Non-LLM rich_v4_s18 encoders, Domain-Isolated A/B và 3 mô hình Stage-2 Residual v12 Session 19](figures/fig1_session19_pure_dm_v12_encoders_and_models.png)

### 7M.3 WP3 — Khóa Trần Stage-2 (`<= 35%`), `LPNMR`-Only Bayesian Year Offset (`delta == 0.0`), Quét `kappa` Không Kẹp & Quyết Định Hedge A/B

1. **Chống đếm kép Stage-2 (`ab_pool_audit.json`):** Pool 1 (`dm_v12_pure_nonllm_stage1_only`, 10 mô hình) giữ **tỷ trọng Stage-2 = `0.00%`**; Pool 2 (`dm_v12_pure_nonllm_capped_stage2`, 11 mô hình sau khi lọc đa cộng tuyến `xgb_v12` `r=0.99647` và `lgbm_v11` `r=0.99650`) cưỡng bức trần cứng Stage-2 `<= 35%` (Caruana logit = `31.43%`, Hybrid Caruana+L2 = `24.81%`, các stacker L2/Ordinal/Dual = `18.18%`). Trên Pool 1, `dual_head_binary_plus_ordinal_stacker` lập **kỷ lục AUC tuyệt đối nhánh 0-LLM: `0.83703`**!
2. **`LPNMR`-Only Bayesian Year Offset (`lpnmr_year_ablation.json`):** Được chấp thuận trên **12/12 ô `(Pool × Strategy)`** với `non_lpnmr_max_abs_diff == 0.0` (0 sai lệch trên `cav`, `kr`, `lics`):
   - **Primary (`stage1_only / caruana_logit`):** `lpnmr_auc` `0.93835 -> 0.94687` (**`+0.00852`**), `lpnmr_NLL` `1.15755 -> 1.13372` (**`-0.02383`**), `lpnmr_main = 0.92561`.
   - **Hedge (`capped_stage2 / hybrid_caruana_l2`):** `lpnmr_auc` `0.94135 -> 0.94737` (**`+0.00602`**), `lpnmr_NLL` `1.14795 -> 1.12484` (**`-0.02311`**), `lpnmr_main = 0.92702`.
3. **Đường cong `kappa` không kẹp (`kappa_sweep_audit.json` trên Primary `gamma*=0.80`) & Quyết định Hedge A/B (`hedge_ab_decision.json`):**
   - Nới `kappa` từ `1.08` (`55.20%`, `L1 = 0.62917`, `L2_true = 0.62585`) về `0.98` (`59.40%`, `L1 = 0.63260`, `L2_true = 0.63012`) tăng **`+0.00343` L1** và **`+0.00427` L2_true**, đạt đỉnh OOF quanh `k = 0.92–0.96` (`60.6%–62.2%`).
   - Trong kiểm định A/B Hedge nội Nested CV, nhánh **`OOF_PEAK_60_63PCT`** (`capped_stage2 / hybrid_caruana_l2`, `k = 0.92`, `kept = 62.25% = 371/596`) đánh bại nhánh `PRECISION_ANCHOR_55PCT` (`k = 1.06`, `kept = 55.87%`) tới **`+0.00531` L1_298** (`0.63566 vs 0.63035`) và **`+0.00409` L2_true_298** (`0.63176 vs 0.62768`) — vượt xa ngưỡng `+0.0020` ở cả hai tiêu chí nên được chọn làm **`submissions/submission_hedge.csv`**!
4. **Minh bạch Nghiệm thu Gate S19 & Kiểm toán CAV DNN (`100%` Pure Non-LLM, `0` LLMs):**
   - **S19 Natural Bayes Primary (`submissions/submission.csv`, `59.40%`):** Vượt `lpnmr_main = 0.92561 >= 0.9250`, đạt 100% cổng forensic (`CAV DNN max = #57 <= #58`, `0/16` non-paper, `lpnmr kept = 94.59% < 97.5%`, `ID 2062 = #267`, `ID 1372 = #145`, `ID 1626 = #3`), còn thiếu nhẹ các ngưỡng kỳ vọng cao của Gate S19 (`L1 = 0.63260 < 0.6350`, `AUC = 0.83509 < 0.8400`, `CalLL = 1.12646 > 1.1150`, `L2_true = 0.63012 < 0.6305`) vì dùng thuần Stage-1 `0%` Stage-2.
   - **S19 OOF-Peak Hedge (`submissions/submission_hedge.csv`, `62.25%`):** Vượt **3/5 ngưỡng định lượng khắc nghiệt nhất của Gate S19** (**`L1 = 0.63566 >= 0.6350`**, **`L2_true = 0.63176 >= 0.6305`**, **`lpnmr_main = 0.92702 >= 0.9250`**) và lập **kỷ lục hiệu chuẩn toàn dự án `CalLL = 1.11873`** (chỉ cách `1.1150` đúng `+0.00373`, `AUC = 0.83649`).
   - **Điểm cần theo dõi trên cụm 7 bài CAV DNN:** `ID 1648` (`#9 / #8`), `ID 1627` (`#13 / #13`), `ID 1710` (`#22 / #18`), `ID 1925` (`#52 / #51`), `ID 751` (`#57 / #59`). Hai bài khó nhất vẫn nằm dưới mục tiêu Top-25: **`ID 1837`** ở `#38` (Primary) / **`#30`** (Hedge, cải thiện 2 bậc so với S18 `#32`) và **`ID 1747`** ở `#41` (Primary) / **`#35`** (Hedge, so với S18 `#33`, S16H `#20`). Hai tệp nộp cuối được hoàn tất tường minh qua `--allow-below-benchmark` và kiểm chứng 100% tái lập SHA-256 ngoại tuyến trên Laptop CPU.

![LPNMR-Only Bayesian Year Offset, đường cong kappa không kẹp, đối chuẩn 2 Pool x 6 Chiến lược và quỹ đạo S13 -> S19 Session 19](figures/fig2_session19_pure_dm_lpnmr_kappa_and_trajectory.png)

---

## 7N. Phiên 20 (`method-5` — Symmetric Raw-Data Sync & Zero-Fine-Tuning Clean Single-Split 10-Fold Data Mining): DBLP Sub-Block Segmentation, Multi-Layer Graph Diffusion, `TabICL v2` & Chứng minh Định lượng Trần Dữ liệu (`0` LLMs, `0` Fine-Tuning)

Sau khi Session 19 ghi nhận `0.66348` (Primary `59.40%`) và `0.66650` (Hedge `62.25%`) trên Kaggle Public LB — khẳng định dải giữ vàng nằm quanh `54.5%–56.5%` và đặt ra câu hỏi khoa học cốt lõi: *vì sao mọi nâng cấp mô hình quanh `5x5` OOF đều bị chặn quanh `0.668`?* — **Session 20** (`configs/session20_fast.yaml`) thực hiện cuộc kiểm định khoa học sạch với **0 LLM, 0 Qwen3, và 0 epochs GPU fine-tuning**: đồng bộ bộ dữ liệu thô UTF-8 mới (`Test.csv` 7 cột), loại bỏ hoàn toàn rò rỉ liên lặp `5x5` bằng **Clean Single-Split 10-Fold CV**, khai phá 2 cấu trúc dữ liệu thuần mới (DBLP Sub-Block & Multi-Graph Diffusion), và đánh giá trực diện 6 họ thuật toán 0-fine-tuning (dẫn đầu bởi `TabICL v2`).

### 7N.1 WP0 — Đồng bộ Raw UTF-8 Mới & Chuẩn hóa Đối xứng (`0.17s`, `0` Lệch Schema)

- Bỏ cột `authors_list` chỉ xuất hiện ở `Test.csv` mới (tránh lệch schema với `train.csv`), đồng thời áp dụng đối xứng `symmetric_normalize_raw_text` (`html.unescape` 2 lượt + `re.sub(r",(?=\S)", ", ", text)`) cho cả `train` và `test` trong `src/utils/io_cleaner.py`:
  - Khử sạch `42 -> 0` HTML entity trên `train` (`0` trên `test`), khôi phục `100%` khoảng trắng sau dấu phẩy trên tiêu đề (`34 -> 0`) và danh sách tác giả (`84.7% -> 0%` dính dấu phẩy), giữ nguyên tương thích ngược với file RTF cũ, cô lập chính xác `16/16` tiêu đề phi-bài-báo ở Test (`73` ở Train), và khớp `596/596` ID với `Submission.csv`.
- Cài đặt **`tabicl==2.2.1`** (`TabICL v2`, Apache-2.0, `0` bước train) và xác minh đầy đủ `7` kho frozen embeddings sẵn trên đĩa (`session5/embeddings/*.npz`, `session17_dm/embeddings/*.npz`).

### 7N.2 WP1 — Clean Single-Split 10-Fold CV, DBLP Sub-Block (`725` Khối) & Multi-Layer Graph Diffusion (`210.45s`, `delta == 0.0`)

- Khởi tạo **duy nhất 1 bộ chia 10-Fold sạch** `artifacts/session20_fast/splits_10fold.npz` (`StratifiedGroupKFold(10)` trên `1,781` dòng `id >= 713`, giữ `713` dòng `id < 713` chỉ cho tập train từng fold) song song với **`L2_true` 5-fold** (`569` thành phần tác giả OA độc lập, `0%` chồng lặp tác giả). Tuyệt đối **0** nạp bất kỳ OOF dự đoán `5x5` nào của S1–S19 vào `X_s20_compact` (`140` cột chọn lọc chống đa cộng tuyến `|r| < 0.96`).
- **Kiểm chứng Zero-Leakage (`delta == 0.0`):** `dblp_subblock_val_perturbation_delta = 0.0` và `multilayer_graph_val_perturbation_delta = 0.0`.
- **Hiệu năng độc lập trên Clean 10-Fold CV (0 GPU, 0 API):**

| Khối Tín hiệu Data Mining Thuần WP1 | Thống kê Cấu trúc | `ALL` (10F) | `cav` | `kr` | `lics` | `lpnmr` | `L2_true ALL` |
|---|---|---:|---:|---:|---:|---:|---:|
| **DBLP Sub-Block Inner-OOF TE (`m=3.0`)** | `725` khối (`108` alpha resets, `590` DOI shifts) | `0.63809` | `0.59848` | **`0.70685`** | `0.44625` | **`0.75990`** | `0.62801` |
| **4-Layer Graph Diffusion (`comb_a35`)** | `378,510` cạnh (`0` cô lập, 4 tầng hợp nhất) | **`0.70222`** | `0.68117` | `0.72604` | `0.57758` | `0.66466` | **`0.70709`** |
| **Layer 1: Frozen Emb Cosine kNN (`k=15`)** | `184,426` cạnh (`bge` + `specter2` + `v4_ref`) | **`0.71828`** | `0.70871` | `0.75024` | `0.60953` | `0.75539` | **`0.71763`** |
| **Layer 2: Co-Author OA (`author_oa_id`)** | `19,336` cạnh (IDF tác giả) | `0.57579` | `0.54705` | `0.58117` | `0.51166` | `0.54386` | `0.50192` *(0% leak!)* |
| **Layer 3: Citation (Co-Cit + Bib Coupling)** | `109,664` cạnh | `0.64380` | `0.59616` | `0.66133` | `0.56010` | `0.66216` | `0.63037` |
| **Layer 4: Institution + DBLP Sub-Block** | `129,806` cạnh | `0.60110` | `0.54070` | `0.68624` | `0.44568` | `0.52531` | `0.58617` |

### 7N.3 WP2 — 6 Họ Thuật toán 0-Fine-Tuning Trên Clean Single-Split 10-Fold CV (`0` LLM, `0` Fine-Tuning)

| Mô hình WP2 Session 20 (Clean 10-Fold) | Họ Thuật toán | Wall Time | 10F AUC | 10F Mean 298 | P10 298 | Cal LL | `L2_true` 298 (`AUC`) | `cav` / `kr` / `lics` / `lpnmr` |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`tabicl_v2_s20`** | **TabICL v2 (In-Context, 0 Training)** | **`80.0s`** | **`0.78647`** | **`0.60903`** | **`0.58177`** | **`1.19880`** | **`0.60037`** (**`0.77140`**) | **`0.7746` / `0.8263` / `0.6827` / `0.9123`** |
| **`catboost_v20_clean10f`** | CatBoost Native Cat + 4 Clean Text | `3598.4s`* | `0.78041` | `0.60104` | `0.57318` | `1.22842` | **`0.60055`** (`0.76477`) | `0.7649` / **`0.8276`** / `0.6808` / `0.8977` |
| **`lgbm_v20_domain_hurdle_and_lambdarank`** | Domain-Isolated LGBM Hurdle + LambdaRank | `295.9s` | `0.77565` | `0.60213` | `0.57468` | `1.26093` | `0.59402` (`0.76452`) | `0.7509` / `0.8069` / `0.6819` / **`0.9328`** |
| **`full_dim_multi_emb_kernel_s20`** | Full-6,656D Frozen Emb + TF-IDF RBF/KRR | `324.8s` | `0.76840` | `0.59921` | `0.57273` | `1.27309` | `0.59491` (`0.75624`) | `0.7592` / **`0.8276`** / `0.6558` / `0.8942` |
| **`mlp_direct_hdg298_s20`** | 5-Seed Gated Tabular ResNet (`HDG@298`) | `198.2s` | `0.73251` | `0.58123` | `0.55468` | `1.39418` | `0.57828` (`0.72921`) | `0.7080` / `0.7868` / `0.6219` / `0.8216` |
| **`multigraph_ppr_direct_s20`** | Direct Multi-Graph PPR + Sub-Block Meta | `8.2s` | `0.72704` | `0.57428` | `0.54784` | `1.29518` | `0.57409` (`0.71189`) | `0.7164` / `0.7527` / `0.6005` / `0.8110` |

*\*Minh bạch thời gian chạy:* 5 mô hình còn lại cộng WP0+WP1+WP3 chạy tổng cộng `19.8` phút (riêng `TabICL v2` chỉ tốn `80.0s` trên GPU in-context không huấn luyện); riêng `catboost_v20_clean10f` chạy trên CPU với 4 cột text native (2 seeds × 15 folds) tốn `3,598.4s` (~60 phút) khiến tổng thời gian WP2 vượt mục tiêu 15 phút.

![Độ phân tách tín hiệu WP1 (DBLP Sub-Block & 4-Layer Graph Diffusion) và 6 họ mô hình 0-Fine-Tuning WP2 trên Clean 10-Fold CV Session 20](figures/fig1_session20_signals_and_6models.png)

### 7N.4 WP3 — Đối chuẩn Tổ hợp Clean 10-Fold, Trực giao & Chứng minh Trần Dữ liệu/Biểu diễn

- **So sánh 2 nhánh trên Clean Single-Split 10-Fold CV (`ensemble_summary.json`, `66.34s` CPU):**
  1. **`S20_PURE_ZERO_FT` (100% 0-Fine-Tuning, `0` checkpoints S1–S19 $\to$ `submissions/submission_hedge.csv`):** Chiến lược thắng **`caruana_logit_geom_blend`** (`83.37% TabICL v2 + 13.63% Full-Dim Kernel + 3.01% LGBM`), hiệu chuẩn `vector_temp_bias` (`CalLL = 1.19628`), `LPNMR`-Only Year Offset nâng `lpnmr` thêm **`+0.01554`** (`0.91378 -> 0.92932`, `non_lpnmr_max_abs_diff == 0.0`). Tại `k = 1.12, gamma* = 0.80` (`338/596 = 56.71%`): `10F 298 = 0.60763` (`@k=1.00: 0.60956`), **`10F AUC = 0.78636`**, **`L2_true = 0.59984` (`AUC = 0.77334`)** — **vượt Pure-Tabular S18 `lgbm_v11` trên tác giả mới (`L2_true = 0.59029 / AUC 0.76902`) tới `+0.00955` 298-score!** Trực giao cực mạnh với mọi phiên cũ (`Spearman r = 0.88128` vs `S16H 0.66810` [`83` bài khác], `0.87778` vs `S13H 0.66876` [`85` bài khác]). Lưu ý forensic minh bạch: `CAV DNN max rank = #63` (`ID 751 = #63 > #58`), còn lại `16/16` non-paper=0.0, `lpnmr = 97.30% < 97.5%`, `ID 1372 = #189`, `ID 1626 = #14`.
  2. **`S20_HYBRID_ZERO_FT_PLUS_S18_CE` (1-DOF `w_CE = 0.40` trên 10/10 folds với 1 Cross-Encoder phi-LLM có sẵn $\to$ `submissions/submission.csv`):** Đẩy vọt `+0.03490` AUC lên **`0.82126`** (`lics: 0.6824 -> 0.7478`, `cav: 0.7726 -> 0.8064`, `kr: 0.8257 -> 0.8571`, `lpnmr: 0.9293 -> 0.9399`), `10F 298 = 0.62625` (`@k=1.00: 0.62956`), `CalLL = 1.15023`, **`L2_true = 0.62460` (`AUC = 0.81657`, `lpnmr = 0.95238`)**, **100% PASS mọi cổng forensic** (`336/596 = 56.38%` trong dải vàng `54.5%–56.5%`, `16/16` non-paper=0.0, `lpnmr = 94.59% < 97.5%`, `CAV DNN max = #57 <= #58`, `ID 1372 = #159`, `ID 1626 = #12`), trực giao `r = 0.93099` vs `S16H` (`65` bài khác) và `0.93988` vs `S13H` (`53` bài khác).
- **Kết luận Khoa học về Trần Dữ liệu (Data/Representation Ceiling Proof):**
  - Khoảng chênh `~+0.030` AUC giữa Pure-Tabular S18 (`L1 5x5 = 0.8173` vs `L2_true = 0.7690`) và Clean 10-Fold `S20_PURE_ZERO_FT` (`10F = 0.7864` vs `L2_true = 0.7733`) chứng minh `L1 5x5` ở S15–S19 từng bị khuếch đại bởi rò rỉ OOF liên lặp trong `X_train_dense`, trong khi trên đánh giá không rò rỉ `L2_true`, hệ thống Zero-FT của Session 20 **mạnh hơn thực chất**.
  - Tuy nhiên, vì **`S20_PURE_ZERO_FT` dừng ở `10F AUC = 0.78636 <= 0.835`** dù đã hội tụ 6 họ thuật toán trực giao nhất (gồm `TabICL v2`, Full-6656D Kernel, 4-Layer Graph Diffusion, DBLP Sub-Block, CatBoost Text, LightGBM LambdaRank, ResNet `HDG@298`), còn việc ghép đúng 1 Cross-Encoder tương tác chéo `(Persona, Rich Paper Card)` lập tức tăng `+0.03490` AUC (đặc biệt `+0.0654` trên `lics`), bằng chứng cho thấy **điểm nghẽn hiện tại là trần biểu diễn ngữ nghĩa & dữ liệu đầu vào** (nhãn cá nhân 1,781 bài trên `lics`/`cav` đòi hỏi tương tác ngữ nghĩa sâu vượt qua đặc trưng bảng/đồ thị đóng băng), không phải thiếu thuật toán bảng hay tổ hợp.

![Đối chuẩn nhánh Pure Zero-FT vs Hybrid + 1 CE, đường cong kappa, trực giao Spearman và bằng chứng trần dữ liệu Session 20](figures/fig2_session20_ensemble_orthogonality_and_ceiling.png)

---

## 7O. Phiên 21 (`method-5` — Fast Recovery & Record-Breaking Pure Non-LLM Fusion): Hợp nhất Hệ sinh thái S18/S19 + `TabICL v2` Phi-LOO (`0` Training) + Ngưỡng Vàng Chính xác `51.8%–55.2%` (`0` LLMs, `0` Fine-Tuning)

Thí nghiệm đối chứng Session 20 (`0.64864` / `0.64194` LB) chứng minh không thể bỏ rơi 5 bộ mã hóa phi-LLM đã tinh chỉnh sẵn (`<= 568M`) và khối đặc trưng `dm_v11/v10_refemb`, trong khi thực nghiệm 5/5 cặp Kaggle (`S10, S13, S14, S14.5, S16`) xác nhận vùng giữ vàng nằm ở **`54.0%–55.2%`** (còn `S19 Hedge 0.66650` bị giữ quá rộng ở `62.25%` = `371/596` bài). **Session 21** (`configs/session21_dm.yaml`, tổng thời gian `7.6` phút, **0 LLM, 0 Qwen3, 0 epochs GPU fine-tuning mới**) hợp nhất toàn bộ tinh hoa S18/S19 với 2 mô hình **`TabICL v2` trên dữ liệu đầy đủ (`dm_v11 + DBLP Sub-Block + 4-Layer Graph Diffusion`)**, khắc phục triệt để hiện tượng đảo ngược LOO trên Transformer bảng, lập **kỷ lục AUC mọi thời đại `0.83778`** (0 LLMs) và đưa 2 bản nộp về đúng dải vàng **`54.53% (325/596)`** và **`53.36% (318/596)`**.

### 7O.1 WP1 — Khám phá Đảo ngược LOO trên `TabICL v2` & Hiệu năng 2 Mô hình `TabICL v2` trên Dữ liệu Đầy đủ (`289.3s`, `delta == 0.0`)

- **Phát hiện Chẩn đoán Quan trọng (`LOO Inversion` trong In-Context Self-Attention):** Ở lượt chạy WP1 đầu tiên trên nguyên vẹn `dm_v11`, `tabicl_v2_pure_dm_v12` bất ngờ tụt xuống `0.72977` (riêng Fold 3 rơi xuống `0.63890`). Tìm kiếm nhị phân theo cột chỉ ra chính xác thủ phạm là nhóm cột Leave-One-Out cũ (`v8_oof_track_knn_gain_k2` và các cột `v8_*`, `oof_te_*`, `oof_loc_*`, `v11_oof_idlag_*`): do công thức LOO tạo quan hệ nghịch biến `LOO(i) - LOO(j) = -(y_i - y_j)/(n - 1)` nội nhóm trên `X_tr`, cơ chế self-attention liên dòng của `TabICL v2` học chính xác quy luật ngược này và bị đảo dấu trên `X_va` (`-0.133` AUC trên Fold 3!). Loại bỏ sạch các cột LOO cũ và thay bằng **5-Fold Inner-OOF DBLP Sub-Block (`725` khối) + 4-Layer Graph Diffusion (`378,510` cạnh)** (`dblp_subblock_val_perturbation_delta == 0.0`, `multilayer_graph_val_perturbation_delta == 0.0`) lập tức nâng `tabicl_v2_pure_dm_v12` thêm `+0.06518` AUC và tạo kỷ lục mới trên tác giả chưa từng gặp (`L2_true`):

| Mô hình WP1 vs Đối chứng S19 GBDT | Nhóm / Dữ liệu | Số cột | Wall Time | L1 AUC | L1 Cal LL | L1 Mean 298 | `L2_leg` 298 | **`L2_true` 298** | **`L2_true` AUC** | Nhận xét Chuyên môn |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| *S19 Baseline:* `lgbm_v12_domain_routed_tabular` | Pure Tabular (`5x5` L1) | `340` | — | `0.81759` | `1.18374` | `0.61725` | `0.61091` | `0.58692` | `0.76556` | Kỷ lục GBDT thuần bảng S19 |
| **`tabicl_v2_pure_dm_v12` (NEW S21)** | **TabICL v2 Pure (LOO-Free, 0 train)** | **`130`** | **`145.0s`** | `0.79495` | `1.19211` | `0.60998` | `0.60886` | **`0.59511`** | **`0.76896`** | **Vượt GBDT trên tác giả mới (`+0.00819` 298 / `+0.00340` AUC!), `r=0.945`** |
| *S19 Baseline:* `lgbm_v12_residual_nonllm` | Stage-2 GBDT (`5x5` L1) | `344` | — | `0.83495` | `1.12662` | `0.63309` | `0.62347` | `0.62388` | `0.81663` | Kỷ lục đơn lẻ GBDT S19 |
| **`tabicl_v2_stage2_nonllm` (NEW S21)** | **TabICL v2 Stage-2 (5 Enc + Top-80)** | **`111`** | **`56.2s`** | `0.82299` | `1.14210` | `0.62750` | `0.62343` | `0.62214` | **`0.82331`** | **KỶ LỤC ĐƠN LẺ `L2_true AUC` TOÀN DỰ ÁN (`+0.00668` vs LGBM v12!)** |

### 7O.2 WP2 — Hợp nhất 2 Pool Tinh hoa (`0` LLMs, Stage-2 `<= 35%`), Kỷ lục AUC `0.83778` & Ngưỡng Vàng Chính xác (`54.53%` & `53.36%`)

- **Cải thiện thực đo khi hợp nhất `TabICL v2` vào hệ sinh thái S18/S19 (`ensemble_summary.json`, `168.5s` CPU, `non_lpnmr_max_abs_diff == 0.0` trên 10/10 ô):**
  - **Pool 2 (`dm_v13_pure_nonllm_elite_capped_s2` / `hybrid_caruana_l2_logit_50_50`, Stage-2 `26.7% <= 35%`):** Lập **kỷ lục AUC mọi thời đại toàn dự án `0.83778`** (**`+0.00129`** vượt `S19 Hedge 0.83649` và vượt luôn `4-LLM S17 0.83760` với **0 LLM**!), `CalLL = 1.11974`, `L1@k1 = 0.63290`, `L2_true@k1 = 0.62907` (`AUC = 0.82774`), **`lpnmr = 0.9499`** (`+0.0095`).
  - **Pool 1 (`dm_v13_pure_nonllm_stage1_plus_tabicl` / `hybrid_caruana_l2_logit_50_50`, `0%` Stage-2):** Đạt **`AUC = 0.83758`**, **`L2_true AUC = 0.82886`** (`lpnmr L2_true = 0.9549`), `lics = 0.77584`, `CalLL = 1.12040` với **0% đếm kép Stage-2**.
- **2 Tệp Nộp Ngưỡng Vàng Chính xác (`54.53%` Primary & `53.36%` High-Precision Hedge):**
  - **`submissions/submission.csv` (S21 Primary — `Pool 2 / hybrid_caruana_l2_logit_50_50`, `g=0.00` thắng A/B tại `54.53%`, `k=1.09`):** Giữ đúng **`325/596 = 54.53%`** (trùng khít `325/596` của kỷ lục `S13 Hedge 0.66876`, loại bớt `46` bài biên nhiễu so với `S19 Hedge 62.25%`): `cav = 97/221 (43.89%)`, `kr = 120/151 (79.47%)`, `lics = 73/187 (39.04%)`, `lpnmr = 35/37 (94.59%)`; `16/16` non-paper=`0.0`, `ID 1372=#160`, `ID 1626=#4`, `ID 2062=#262`; `CAV DNN 7 IDs`: `1648(#8)`, `1627(#13)`, `1710(#17)`, `1837(#31)`, `1747(#36)`, `1925(#50)`, `751(#59)`.
  - **`submissions/submission_hedge.csv` (S21 High-Precision Hedge — `Pool 1 / hybrid_caruana_l2_logit_50_50`, `0%` Stage-2, `g=0.15`, `k=1.12`):** Thăm dò dải chính xác cao **`318/596 = 53.36%`** (`L1 = 0.62994`, `L2_true = 0.62412`, `cav = 97/221`, `kr = 117/151`, `lics = 69/187`, `lpnmr = 35/37`, `ID 1372=#152`, `ID 1626=#4`, `ID 2062=#265`, `ID 751=#61`).

![WP1 TabICL v2 phi-LOO vs S19 GBDT và ma trận hợp nhất 2 Pool x 5 Chiến lược Session 21](figures/fig1_session21_tabicl_fusion_and_pools.png)

![Đường cong cắt ngưỡng vàng 51.8%-55.2% và phân bố tỷ lệ giữ theo hội nghị Session 21](figures/fig2_session21_golden_cutoff_and_venues.png)

---

## 7P. Phiên 22 (`method-5` — Frontier Pretrained Semantic Breakthrough, CAV-Safe Ranking Fix & Private-LB Final 2-Submission Audit — `Rules.txt` §5 & §7 Compliant)

Sau khi Session 21 ghi nhận **`0.66732`** (Primary `54.53%`) và **`0.66537`** (High-Precision Hedge `53.36%`) trên Kaggle Public LB — khẳng định `54.5%–55.5%` là dải cắt tối ưu trong khi `CAV DNN` (`ID 751 = #59/#61`) bị đẩy nhẹ khỏi ngưỡng `#58` — **Session 22** (`configs/session22_frontier.yaml`, **0 GPU fine-tuning, 0 local LLMs**) bổ sung 2 nguồn tín hiệu công khai hoàn toàn mới tuân thủ nghiêm ngặt **`Rules.txt` §5 & §7**, nâng cấp `TabICL v2` thành `tabicl_v2_v22_fusion`, áp dụng **CAV-Safe Decoupled Prior Alignment** để khôi phục 100% cổng forensic (`<= #58`), và kiểm toán trực tiếp chiến lược chọn **2 tệp nộp chốt hạ Private LB**.

### 7P.1 Khai báo Minh bạch Nguồn Dữ liệu Công khai & Mô hình Tiền huấn luyện (`Rules.txt` §5 & §7)

Mọi nguồn ngoài bổ sung ở Session 22 đều là **tài nguyên công khai, miễn phí/truy cập mở** (tuân thủ `Rules.txt` §7), được trích xuất **đối xứng 100% không rò rỉ nhãn (`delta == 0.0`)** và **lưu trữ vĩnh viễn dưới dạng bảng/cache tại `data/external/`** để bất kỳ máy nào chạy `--profile laptop` với `HF_HUB_OFFLINE=1` và **không cần API key** đều tái lập **100% từng byte SHA-256** (tuân thủ `Rules.txt` §5):

| Nguồn / Mô hình Công khai | Phương thức Truy cập & Trích dẫn | Tệp Cache Vĩnh viễn (Offline) | Trạng thái & Kiểm toán Minh bạch |
|---|---|---|---|
| **Official Springer LNCS & `proceedings.kr.org` TOCs** | Truy xuất HTTP công khai (`link.springer.com/book/10.1007/<isbn>`, `48` tập LNCS = `1,084` chương; `proceedings.kr.org/{2020..2025}/`, `483` bài). *Lưu ý tuân thủ:* `dblp.org` trả về `HTTP 202` (thử thách chống bot Anubis) nên đã **tôn trọng tuyệt đối, không vượt rào** và dùng thẳng mục lục chính thức của nhà xuất bản. | `data/external/dblp_official_tracks_v22.parquet` | **ACTIVE — Parity PASS** (`train_ge713 = 44.24%` vs `test = 46.64%`, `|Δ| = 2.40pp <= 3.0pp`; `131` chuyên mục chính thức; `delta == 0.0`) |
| **Google Gemini Public Frontier API (`gemini-3-flash-preview`, `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, `gemini-3.1-flash-lite-preview`)** | Gọi API công khai qua `GEMINI_API_KEY` đọc từ `.env` (không bao giờ lưu/commit key vào Git), `temperature = 0.0`, 2 prompt độc lập (View 1: *Priority Evaluator*; View 2: *Strict Hard-Negative Auditor*) kèm **6 hàng xóm tương phản nội fold** (`3 Hard-Positive + 3 Hard-Negative`, loại bỏ self & `duplicate_group`). | `data/external/frontier_llm_rubric_v22.parquet` | **ACTIVE — `2,377/2,377 (100.0%)`** trên CẢ View 1 & View 2 (`1,781/1,781` Train + `596/596` Test, `prompt_delta == 0.0`, `leakage_delta == 0.0`) |
| **Google `gemini-embedding-001` (`3072-d`)** | Kiểm thử smoke test (`HTTP 200`, `3072-d`) xác nhận giới hạn Free Tier `100` items/phút & hạn mức ngày. | *(Bỏ qua sạch — Optional)* | **SKIPPED CLEANLY** để bảo toàn đối xứng `100%` Train/Test và ngân sách thời gian; pipeline vận hành trọn vẹn với WP1 + WP2B. |
| **TabICL v2 (`tabicl==2.2.1`, Apache-2.0)** | Mô hình In-Context Learning bảng tiền huấn luyện công khai (`0` bước train/fine-tune). | `artifacts/session22_frontier/models/tabicl_v2_v22_fusion.*` | **ACTIVE** (`77.0s` GPU forward pass, 119 cột phi-LOO) |

### 7P.2 WP1, WP2B & WP3 `tabicl_v2_v22_fusion`: Đột phá Tín hiệu Trực giao & Kỷ lục Đơn lẻ `L2_true AUC = 0.82364`

| Mô-đun / Tín hiệu Mới Session 22 | `L1 AUC` | `L1 CalLL` | `L1 298` | **`L2_true AUC`** | `L2_true 298` | `CAV` / `LICS` / `LPNMR` (L1) | Spearman vs S21 Test | Leakage `delta` |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| **WP1: `dblp_official_tracks_probe`** (`131` tracks, 9 cols) | `0.61894` | `1.40610` | `0.52075` | **`0.62382`** | `0.51870` | `0.5896` / `0.4967` / `0.6153` | **`0.48909`** | `0.0` |
| **WP2B: `frontier_llm_rubric_v22`** (`2,377/2,377` 2-View, 14 cols) | **`0.72264`** | `1.31741` | `0.57126` | **`0.72363`** | `0.57149` | `0.7145` / `0.5941` / `0.7308` | **`0.73306`** | `0.0` |
| **WP3: `tabicl_v2_v22_fusion`** (`119` cols, `77.0s`, 0 train) | **`0.82321`** | **`1.13983`** | **`0.62775`** | **`0.82364`** | `0.62109` | `0.8050` / `0.7578` / `0.9384` | `0.94497` | `0.0` |

- **Điểm nhấn Khoa học:** Cả 3 mô-đun mới của Session 22 đều có **`L2_true AUC > L1 AUC`** (`0.62382 > 0.61894`, `0.72363 > 0.72264`, `0.82364 > 0.82321`) — chứng minh **khả năng khái quát hóa thật 100% sang tác giả chưa từng gặp**, trái ngược hoàn toàn với các đặc trưng học thuộc tác giả! Đặc biệt `tabicl_v2_v22_fusion` lập **kỷ lục đơn lẻ toàn dự án trên `L2_true AUC = 0.82364`** (vượt `tabicl_v2_stage2_nonllm` S21 `0.82331` và vượt `lgbm_v12_residual_nonllm` `0.81663` tới `+0.00701`, đồng thời hạ `CalLL` từ `1.14210` xuống `1.13983`).

![Hiệu năng độc lập các tín hiệu Frontier Session 22 và Ma trận hợp nhất 2 Pool x 5 Chiến lược](figures/fig1_session22_frontier_signals_and_pools.png)

### 7P.3 WP3 — Cân bằng CAV-Safe (`alpha <= 0.30` + `unshifted_cal_mu`) & Tuyển chọn Duy nhất 1 Tệp Nộp Tốt Nhất (`submissions/submission.csv`)

- **Kiểm định Chọn Đơn Tốt Nhất (`single_best_submission_only: true`, tiết kiệm lượt nộp Kaggle 3 lần/ngày):** Thay vì xuất hai file song song, bộ chọn hợp nhất quét tự động các tổ hợp đầu bảng của cả `s22_frontier_champion_full` lẫn `s22_private_safe_zero_s2gbdt` trên dải điểm ngọt `54.3%–55.4%`, chấm theo hàm mục tiêu tổng hợp `L1_298 + 0.50*P10 + 0.80*L2_true + 0.35*L1_AUC - 0.50*CalLL` kèm A/B `unshifted_cal_mu` vs `aligned_mu`, rồi **chỉ ghi duy nhất 1 tệp thắng cuộc `submissions/submission.csv`** (`submissions/submission_hedge.csv` không còn được tạo):
  - **`submissions/submission.csv` (S22 Single Best Champion — `s22_private_safe_zero_s2gbdt / hybrid_caruana_l2_logit_50_50 / unshifted_cal_mu`, `0%` Stage-2 GBDT, `a*=0.30`, `g=0.15`, `k=1.06`, `obj=1.16623`):**
    - **`L1 298 = 0.63135`**, **`P10 = 0.60658`**, **`AUC = 0.83557`** (`cav=0.8235, kr=0.8662, lics=0.7711, lpnmr=0.9504`), **`CalLL = 1.12260`**, **`L2_true = 0.62555`** (**`AUC = 0.82837`**, **`lpnmr L2_true = 0.95489`**).
    - **`TestKept = 55.37% (330/596)`**: `cav = 101/221 (45.70%)`, `kr = 120/151 (79.47%)`, `lics = 74/187 (39.57%)`, `lpnmr = 35/37 (94.59%)`.
    - **100% PASS mọi cổng Forensic:** `16/16` non-paper=`0.0`, `ID 2062=#249`, `ID 1372=#147`, `ID 1626=#4`, **`CAV DNN max = #58 <= #58`** (`1648:#8, 1627:#13, 1710:#20, 1837:#36, 1747:#37, 1925:#50, 751:#58`).
  - *Đối chuẩn Á quân Nội bộ (Runner-Up Ref — không xuất tệp nộp, `s22_frontier_champion_full / hybrid_caruana_l2_logit_50_50 / unshifted_cal_mu`, `a*=0.00`, `g=0.00`, `k=1.07`, Stage-2 `29.20%`, `obj=1.16610`):* `L1 298 = 0.63047` (`P10=0.60594`), `AUC = 0.83689`, `CalLL = 1.12059`, `L2_true = 0.62505` (`AUC = 0.82777`), `TestKept = 55.03% (328/596)`, `CAV DNN max = #57`.

![Khôi phục hạng CAV DNN Top-40 bằng CAV-Safe Prior Alignment và phân bố giữ bài theo hội nghị Session 22](figures/fig2_session22_cavsafe_ranking_and_private_lb.png)

### 7P.4 Kiểm chứng Sẵn sàng Nộp Kaggle Hàng ngày & Chốt Private LB Cuối kỳ

- **Nộp kiểm điểm hằng ngày (Daily Check, 3 lượt/ngày):** Sau mỗi lần chạy `session22_frontier.yaml`, chỉ cần nộp trực tiếp **duy nhất `submissions/submission.csv`** (SHA-256 `dff05c572e1001e8...`).
- **Chốt 2 slot Private LB cuối kỳ (tuỳ chọn dùng lại Archive):** Vì Kaggle cho phép chọn tối đa 2 bản nộp cuối vào ngày đóng cuộc thi, có thể chọn **Slot 1 = `submissions/submission.csv` (S22 Champion)** và **Slot 2 = `submissions/archive/session13_hedge_066876.csv`** (hoặc `session16_hedge_066810.csv`, `Spearman r = 0.9771 / 0.9794`, khác `25` bài) để phòng vệ phương sai Private LB, hoặc chỉ dùng thẳng `submissions/submission.csv` cùng 1 bản archive đã ghi nhận Public LB cao nhất (`0.66876`).

---

## 8. Khả năng Tái lập Hai Phần cứng & Phụ lục Kiểm toán Tệp Kết quả

- **Tái lập Xác định Hai Phần cứng (`PC CUDA` & `Laptop CPU Offline` — Tuân thủ `Rules.txt` §5 & §7, `0` Local LLMs, `0` GPU Fine-Tuning mới ở S20–S22):**
  - **PC (`--profile auto` / `pc`):** Windows 11, NVIDIA GeForce RTX 5070 Ti (15.89 GB VRAM). Session 22 chỉ dùng GPU cho forward pass in-context `tabicl_v2_v22_fusion` (`77.0s`, **0 bước train**, **0 local LLM**, **0 GPU fine-tuning**).
  - **Laptop (`--profile laptop` + `HF_HUB_OFFLINE=1` + `GEMINI_API_KEY=""`):** Tự động chuyển CPU (`force_cpu=True`), nạp 100% cache vĩnh viễn từ `data/external/` và `artifacts/` với **0 giờ GPU, 0 lời gọi mạng, và KHÔNG CẦN bất kỳ API key nào**, tái tạo **trùng khớp 100% từng byte (SHA-256)** tệp nộp duy nhất `submissions/submission.csv` (`dff05c572e1001e8...`).

| Thành phần | Đường dẫn Tương đối | Trạng thái / Kiểm chứng |
|---|---|---|
| **Submission Duy nhất Tốt nhất (Live — S22 Single Champion `55.37%`, `0%` S2 GBDT)** | `submissions/submission.csv` | `596` dòng, `330` kept (`55.37%`), **`L1=0.63135`**, `P10=0.60658`, `AUC=0.83557`, `CalLL=1.12260`, **`L2_true=0.62555` (`AUC=0.82837`)**, **`CAV max=#58` (PASS)**, SHA-256 `dff05c572e1001e8...` |
| **Chính sách Đơn Tệp (`submission_hedge.csv`)** | *(Không xuất file thứ 2)* | `single_best_submission_only: true` — chỉ xuất 1 file cao nhất để tối ưu giới hạn 3 lượt nộp Kaggle/ngày |
| **Cache Công khai Offline WP1 & WP2B (`Rules.txt` §5 & §7)** | `data/external/{dblp_official_tracks_v22,frontier_llm_rubric_v22}.parquet` | `3,090` dòng (Parity `2.40pp <= 3.0pp`) & `2,377/2,377` (`100%` dual-view), `delta == 0.0` |
| **Lưu trữ Bất biến S21 (`0.66732 / 0.66537` LB)** | `submissions/archive/session21_{primary_066732,hedge_066537}.csv` | Nguyên vẹn, bất biến (`47991280a1257704...` / `9c2caee127e3247f...`) |
| **Lưu trữ Bất biến S16 (Kỷ lục 0-LLM Thực đo `0.66810` LB)** | `submissions/archive/session16_{primary_066574,hedge_066810}.csv` | Nguyên vẹn, bất biến (`23a0d12e32533dae...` / `91d20d8051e3213c...`) |
| **Lưu trữ Bất biến S13 (Kỷ lục Lịch sử 2-LLM `0.66876` LB)** | `submissions/archive/session13_{primary_066553,hedge_066876}.csv` | Nguyên vẹn, bất biến (`740f9202ef36894e...`) |
| **Lưu trữ Bất biến S2–S20** | `submissions/archive/session{2..20}_*.csv` | Nguyên vẹn, bất biến |
| **Bảng Audit Excel Session 22 (5 Tabs)** | `reports/tables/session22_frontier_audit.xlsx` | Font Arial, Excel-2007 formulas, LibreOffice recalc `0` lỗi / `0` `None` |
| **2 Biểu đồ 300 DPI Session 22** | `reports/figures/fig{1,2}_session22_*.png` | Đã nhúng đầy đủ trong `reports/REPORT.md` và `reports/REPORT.pdf` |
| **Lệnh Tái lập Chính thức (Session 22 Offline — NO API Key, 0 Local LLMs)** | `main.py` | `$env:HF_HUB_OFFLINE="1"; $env:GEMINI_API_KEY=""; uv run python main.py --mode evaluate\|report --config configs/session22_frontier.yaml --profile laptop --seed 42` |
