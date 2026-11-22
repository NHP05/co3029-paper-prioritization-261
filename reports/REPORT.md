---
title: "Hệ thống Xếp hạng Ưu tiên Đọc Bài báo Khoa học (CO3029 — Khai phá Dữ liệu)"
subtitle: "Làm giàu Tri thức Học thuật Đối xứng, 8 Họ Mô hình Đa góc nhìn, Hợp nhất Meta-Hybrid & Tối ưu Hóa Thứ hạng Ràng buộc n=298"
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
> - **Submission Chính (`meta_hybrid_50_50 / override_decoupled`):** `submissions/submission.csv` (`[CẦN ĐIỀN: Kaggle Submission ID]`)
> - **Submission Dự phòng (`meta_hybrid_50_50 / prob_derived`):** `submissions/submission_hedge.csv` (`[CẦN ĐIỀN: Kaggle Submission ID]`)

---

## 1. Tóm tắt Điều hành (Executive Summary)

Bài toán đặt ra yêu cầu xây dựng hệ thống gán độ ưu tiên đọc (`priority >= 0`) cho **596 bài báo khoa học** trong tập kiểm tra (`Test.csv`) dựa trên **2,494 bài báo huấn luyện** (`train.csv`, nhãn `1..5`), sao cho thứ tự đọc vừa đưa các bài phù hợp lên đầu (**Relevance $Q$**) vừa bao phủ tốt các bài đáng đọc (**Coverage $R$**), tối đa hóa trung bình điều hòa $\text{Score} = \frac{2QR}{Q+R}$ trên từng phân hoạch ẩn **298 bài Public** và **298 bài Private**.

Qua 4 giai đoạn phát triển tích lũy (Sessions 1–4), hệ thống đã giải quyết triệt để nút thắt cổ chai của siêu dữ liệu ngắn và đạt bước nhảy vọt về cả năng lực phân biệt, hiệu chỉnh xác suất lẫn khả năng tổng quát hóa qua tác giả mới:

1. **Giải mã dữ liệu & Khai phá chuyển dịch phân vùng (`id = 713`):** Giải mã tệp `data/raw/Test.csv` bị bọc định dạng RTF trong bộ nhớ (`596` dòng); nhận diện sự phân tách phân phối rõ rệt tại `id = 713` (`id < 713`: `713` bài `iclp/kr`, tỷ lệ đáng đọc `74.75%`; `id >= 713`: `1,781` bài `cav/lics/kr/lpnmr`, tỷ lệ `59.40%`, khớp hoàn toàn với phân bố hội nghị của Test).
2. **Làm giàu Học thuật Công khai Đối xứng (`scholarly_enrichment.parquet`, 3,090 bài):** Truy xuất đối xứng hoàn toàn bằng siêu dữ liệu công khai (không sử dụng nhãn) từ **OpenAlex**, **Semantic Scholar**, **CrossRef**, **arXiv** và **DBLP** (truy xuất ngày `2026-11-22`), nâng tỷ lệ có Abstract/TL;DR lên **`93.26%`** trên `train_ge713` (`95.20%` bài thực) và **`95.13%`** trên `test` (`96.38%` bài thực), tỷ lệ có danh sách tài liệu tham khảo đạt **`92.59%` vs. `93.96%`**, và khôi phục tác giả đạt **`97.70%` vs. `98.83%`** — vượt qua Cổng Đối xứng (`|Δ| Abs/TLDR = 1.87% <= 3.0%`).
3. **Kiến trúc 9 Trụ cột Đặc trưng Không Rò rỉ (`682` cột dày + `119,083` cột thưa đa trường):** Kết hợp 3 bộ mã hóa khoa học phi-LLM cục bộ (`allenai/specter2_base`, `BAAI/bge-large-en-v1.5`, `allenai/scibert_scivocab_uncased`, $\le 335\text{M}$ tham số) cùng đồ thị trích dẫn (Pillar 7), khai phá tóm tắt (Pillar 8), embedding consensus (Pillar 9) và 6 trụ cột gốc trong bộ nhớ đệm lồng nhau 2 lớp **Zero-Leakage Nested OOF Cache** (`355` cột rút gọn `view_compact_dense` và `682` cột đầy đủ `view_all_dense`).
4. **Tích hợp đầy đủ 4 Nhóm Phương pháp CO3029 & 8 Họ Mô hình (`20` Mô hình):** Kết hợp thực chất **Classification**, **Regression & Learning-to-Rank**, **Clustering** (`SphericalKMeans`/SVD/NMF/LDA), **Frequent Itemsets & Class Association Rules** (`FP-Growth` trên từ khóa + OpenAlex Topics + Cited Works) cùng **4-Layer Graph Label Propagation**, **Fine-Tuned SciBERT CORAL** (chỉ mở khóa 4 tầng cuối, bfloat16) và bộ ba họ GBDT/Bagging/Linear.
5. **Tiến trình Hiệu năng Tích lũy (Sessions 1 $\to$ 2 $\to$ 3 $\to$ 4) dưới Kiểm chứng Không Rò rỉ (`id >= 713`):**
   - **Kaggle Public Baseline:** `0.60953` | **Prior Best Baseline (`submission_064833_baseline.csv`):** `0.64833` (trên 1 phân hoạch đơn Public, tồn tại các lỗi cấu trúc được phân tích ở Mục 6.5).
   - **Session 1 Dense Baseline (`268` cols):** L1 `0.6139 ± 0.0195` (`AUC = 0.8098`, `Spearman rho = 0.6155`, `Cal LL = 1.2319`), L2 Author-GroupKFold `0.5952`.
   - **Session 2 (7 Họ, 14 mô hình, chưa có enrichment):** Nested Primary `0.6201 ± 0.0191` (`AUC = 0.8108`, `Cal LL = 1.1939`), L2 `0.6078`, Hedge `0.6164` (Kaggle Hedge archive `0.63457`).
   - **Session 3 Gate 3 (9 Trụ cột, Reference Blend):** Nested Primary `0.6196` (`AUC = 0.8161`, `Cal LL = 1.1803`), L2 `0.6154`.
   - **Session 4 Final (`8` Họ, `20` mô hình, Round 2 `top_180` được chấp nhận, `meta_hybrid_50_50`):**
     - **Nested Meta-CV Primary (`override_decoupled`):** **`0.62300 ± 0.01948`** (`P10 = 0.59743`, `Q = 0.51776`, `R = 0.78321`, `kept = 59.05%`, **`AUC = 0.81703`**, **`Spearman rho = 0.63185`**, **`Cal LL = 1.17118`**).
     - **Nested Meta-CV Hedge (`prob_derived`):** **`0.62182 ± 0.01956`** (`P10 = 0.59603`, `Q = 0.52433`, `R = 0.76521`, `kept = 57.32%`, `AUC = 0.81649`, `rho = 0.63361`).
     - **Full-Fit Primary / Hedge:** **`0.62424`** (`AUC = 0.82057`, `Cal LL = 1.15751`) / **`0.62474`** (`AUC = 0.82017`, `rho = 0.63847`).
     - **Layer 2 Author-GroupKFold (`0%` chồng lặp tác giả đầu/cuối):** Primary **`0.61775`** (`AUC = 0.80904`, `rho = 0.61977`, tăng **`+0.02255`** so với Session 1 và **`+0.00995`** so với Session 2!), Hedge **`0.61545`** (`AUC = 0.80908`).
     - **Oracle Ceiling (`id >= 713`):** Keep-All `0.5804` | Cut (`y > 1`) `0.7550`.

---

## 2. Định nghĩa Bài toán & Hiểu biết Miền Nghiên cứu

### 2.1 Chủ thể sử dụng & Nhu cầu thực tế

Chủ thể (stakeholder) của hệ thống là **một nhà nghiên cứu cá nhân** làm việc trong các lĩnh vực Logic Lập trình, Biểu diễn Tri thức, Suy diễn Tập trả lời (ASP), Kiểm chứng Hình thức (Formal Verification / Model Checking) và Logic trong Khoa học Máy tính — phản ánh qua 5 hội nghị cốt lõi trong tập dữ liệu: **ICLP**, **KR**, **LPNMR**, **CAV**, và **LICS**.

Nhãn `Label` trong tập huấn luyện (`1..5`) biểu diễn **mức độ ưu tiên đọc cá nhân hóa**, không phải đánh giá chất lượng học thuật phổ quát:
- `Label = 1`: **Không muốn đọc** (cần lọc bỏ khỏi danh sách đọc với `priority = 0.0`).
- `Label = 2..5`: **Đáng đọc (worthwhile)** với mức độ quan tâm tăng dần (`5` là ưu tiên cao nhất).

Đầu vào gốc cho mỗi bài báo gồm siêu dữ liệu thư mục: `id`, `title`, `venue`, `year`, `authors`, `doi` (được bổ sung hợp lệ từ API học thuật công khai ở Session 3). Đầu ra bắt buộc là tệp CSV `id,priority` cho đủ **596** bài kiểm tra với `priority` hữu hạn, không âm (`>= 0`).

### 2.2 Phân tích Độ đo Đánh giá & Hệ quả Thực tiễn

Tập kiểm tra 596 bài được chia ẩn thành **298 bài Public** và **298 bài Private**, chấm độc lập trên từng phân hoạch `N = 298`:

1. Loại bỏ toàn bộ các bài có `priority = 0`.
2. Sắp xếp các bài còn lại theo `priority` giảm dần; nếu hòa điểm, phá hòa theo **`str(id)` tăng dần theo thứ tự từ điển**.
3. Với bài ở vị trí xếp hạng $r \in \{1, \dots, m\}$, định nghĩa độ hữu ích chuẩn hóa và trọng số vị trí:
   $$g_r = \frac{y_r - 1}{4} \in \{0, 0.25, 0.50, 0.75, 1.0\}, \qquad w_r = \frac{1}{\log_2(r + 1)}$$
4. **Relevance ($Q$)** và **Coverage ($R$)** được kết hợp bằng **Trung bình Điều hòa (Harmonic Mean)**:
   $$Q = \frac{\sum_{r=1}^{m} w_r g_r}{\sum_{r=1}^{m} w_r}, \qquad R = \frac{\sum_{r=1}^{m} \mathbb{I}(y_r > 1)}{\sum_{i=1}^{N} \mathbb{I}(y_i > 1)}, \qquad \text{Score} = \frac{2QR}{Q + R}$$

**Hai hệ quả toán học chi phối thiết kế hệ thống:**
- **Phạt kép với Dương tính giả (`y = 1` lọt vào danh sách):** Bài `Label = 1` đóng góp $g_r = 0$ vào tử số của $Q$ nhưng vẫn cộng $w_r$ vào mẫu số, làm loãng $Q$ mà không tăng $R$. Trên `id >= 713`, **Oracle Keep-All** chỉ đạt `0.5804` (`Q = 0.4090, R = 1.0000`), trong khi **Oracle Cut (`y > 1`)** đạt **`0.7550`** (`Q = 0.6066, R = 1.0000`, giữ `59.42%`) — **chênh lệch `+0.1746` điểm**.
- **Độ dốc chậm của trọng số vị trí $w_r = 1/\log_2(r+1)$:** Tại $r=1$ có $w_1 = 1.0$ và tại $r=150$ vẫn có $w_{150} \approx 0.138$. Vì vậy hệ thống phải hiệu chỉnh xác suất chính xác trên toàn bộ dải ~`57%–63%` bài được giữ lại, và tách biệt rõ kênh *lọc đáng đọc* ($p_{\text{worth}} = P(y>1|x)$) khỏi kênh *xếp hạng độ hữu ích kỳ vọng* ($\mu = \mathbb{E}[g(y)|x]$).

---

## 3. Phân tích Dữ liệu Khám phá (EDA), Làm sạch & Làm giàu Đối xứng

### 3.1 Làm sạch Dữ liệu & Bằng chứng Forensic

| Vấn đề Dữ liệu Phát hiện | Bằng chứng Định lượng (Train / Test) | Biện pháp Xử lý & Kiểm chứng |
|---|---|---|
| **Tệp `Test.csv` bị bọc RTF** | Dòng đầu `data/raw/Test.csv` là `{\rtf1\ansi\ansicpg1252...` kèm chuỗi thoát `\'hh` và `\uN`. | Giải mã trong bộ nhớ qua `decode_rtf_csv_bytes` (`src/utils/io_cleaner.py`), bảo toàn 596 dòng & khớp 100% ID với `Submission.csv`. Không chỉnh sửa file thô. |
| **Chuyển dịch phân vùng tại `id = 713`** | `id < 713` (713 bài): chỉ có `iclp` (456), `kr` (257); `P(y>1) = 74.75%`. `id >= 713` (1,781 bài): `cav` (657), `lics` (604), `kr` (404), `lpnmr` (116); `P(y>1) = 59.40%`. | Test (596 bài) gồm `cav` (221), `lics` (187), `kr` (151), `lpnmr` (37) — **khớp hoàn toàn chế độ `id >= 713`**. Chỉ đánh giá CV trên `id >= 713`; đưa `id < 713` vào train với trọng số $w_{<713} = 0.75$. |
| **Tiêu đề phi-bài-báo (`is_non_paper_header`)** | *Proceedings of...*, *Front Matter*, *Preface*, *Table of Contents*, *Introduction.*, *Krypto-Tag*: **73/73 bài Train có `Label = 1` (100%)** (`53` ở `id >= 713`). | Phát hiện **16/596 bài Test** thuộc nhóm này bằng biểu thức chính quy xác định và cưỡng bức `priority = 0.0` trước tối ưu tập chọn. |
| **Thiếu tác giả (`is_author_missing`)** | `192` bài Train (`124` ở `id >= 713`) và `41` bài Test thiếu `authors`. Trên `id >= 713`, `P(y>1)` giảm từ **`60.65%`** xuống **`42.74%`**. | Ghi nhận cờ `is_author_missing` trước khi điền khuyết, đồng thời khôi phục `97.70%` / `98.83%` tác giả từ API học thuật công khai để nối lại đồ thị đồng tác giả. |
| **URL CEUR bị hỏng dùng chung** | `https://ceur-ws.org/Vol-3799/abstract2GDE24.pdf` lặp ở **25 bài Train** và **2 bài Test** khác nhau. | Gắn cờ `is_corrupted_ceur_url` và xóa URL khỏi `clean_doi` để không gom nhầm vào cùng `dup_group`. |
| **Bẫy phân loại `cavs` vs `cav_main`** | `ID 1626` (*"The Vehicle Tutorial: Neural Network Verification with Vehicle"*) chứa từ khóa `Vehicle` nhưng thuộc `cav_main`. | Hàm `parse_doi_forensics` kiểm tra kết hợp tiền tố DOI và ngữ cảnh hội nghị, giữ `is_cavs = 0.0` (kiểm thử trong `tests/test_cleaning_and_forensics.py`). |

### 3.2 Làm giàu Học thuật Công khai Đối xứng (`Rules.txt` Mục 7)

Để khắc phục trần thông tin khi chỉ nhìn tiêu đề ngắn (đặc biệt trên `lics` và `cav`), Session 3 thực hiện truy xuất đối xứng bằng kịch bản xác định (ngày `2026-11-22T05:38:17Z`) cho toàn bộ **3,090 bài (2,494 Train + 596 Test)** chỉ dựa trên DOI/tiêu đề công khai (tuyệt đối không chạm nhãn), kết hợp từ:
- **Semantic Scholar Academic Graph API** (`1,886` abstract + `419` TL;DR-only),
- **OpenAlex Works API** (`575` abstract bổ sung, đồng thời cung cấp chủ đề `topics_json`, tổ chức `institutions_json`, tài liệu tham khảo `canonical_refs_json`, và tác giả khôi phục `recovered_authors_json`),
- **CrossRef API** (`2` abstract bổ sung), **arXiv API** (`6` truy vấn), và **DBLP** (`1` truy vấn).

| Phân tập | Số dòng | Bài thực | Có Abstract | Có TL;DR | Có Abs/TLDR | Bài thực Abs/TLDR | Có Tài liệu TK (`Refs`) | Khôi phục Tác giả |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Tổng (`train+test`)** | `3,090` | `3,001` | `79.71%` | `73.75%` | `93.27%` | `95.13%` | `88.48%` | `97.77%` |
| **Train (`id >= 713`)** | `1,781` | `1,728` | `82.03%` | `72.26%` | `93.26%` | `95.20%` | `92.59%` | `97.70%` |
| **Test (`596`)** | `596` | `580` | `81.88%` | `74.83%` | `95.13%` | `96.38%` | `93.96%` | `98.83%` |

- **Kiểm định Cổng Đối xứng (Parity Gate):** `|Train_ge713 - Test| Abs/TLDR = 1.87% <= 3.0%` và `|Train_ge713 - Test| Refs = 1.37%`, không có sai lệch nguồn giữa Train và Test, `0` giá trị null trên cột trọng yếu, và **`0` tự tham chiếu (self-citation leak)**.

![Chuyển dịch phân vùng hội nghị và kiểm toán đối xứng làm giàu dữ liệu](figures/fig1_distribution_shift_and_enrichment_parity.png)

### 3.3 Phân bố Nhãn & Chênh lệch Tiên nghiệm

Trên toàn tập Train (`2,494` bài), phân bố nhãn là `{1: 903, 2: 514, 3: 438, 4: 367, 5: 272}` (`63.79%` đáng đọc). Khi tách hai chế độ:
- `id < 713` (`n = 713`): `{1: 180, 2: 143, 3: 121, 4: 124, 5: 145}` — `Label = 5` chiếm **20.34%**.
- `id >= 713` (`n = 1,781`): `{1: 723, 2: 371, 3: 317, 4: 243, 5: 127}` — `Label = 1` chiếm **40.60%**, `Label = 5` chỉ còn **7.13%**.

---

## 4. Tri thức Miền & Phát hiện Dữ liệu (Quan sát vs. Giả định)

| Chủ đề | Quan sát Thực chứng (Observation) | Giả định Thiết kế (Assumption) | Kiểm chứng & Hệ quả Trong Hệ thống |
|---|---|---|---|
| **Chuyển dịch `id = 713`** | `id < 713` chỉ có `iclp/kr` (`74.75%` worth); `id >= 713` và `Test` cùng chứa `cav/lics/kr/lpnmr` (`59.40%` worth). | `Test` lấy mẫu từ cùng phân phối với `id >= 713`; dữ liệu `id < 713` vẫn cung cấp thông tin ngữ nghĩa bổ trợ ở trọng số thấp. | Mọi điểm CV chỉ tính trên `id >= 713`; kiểm chứng cặp `(w_lt713, dup_weight)` ở **Round 1** xác nhận `(0.75, 0.5)` tối ưu nhất (`(0.75, 1.0)` làm `L2` giảm `-0.00231` nên bị từ chối). |
| **Khôi phục tác giả & `auth_missing`** | `is_author_missing=1` trên `id >= 713` có tỷ lệ worth thấp hơn (`42.74% < 60.65%`), nhưng API khôi phục được tên tác giả cho `97.70%` Train và `98.83%` Test. | Cờ `is_author_missing` phản ánh lỗi biên mục nguồn/chủ đề hẹp, còn tên tác giả khôi phục giúp nối đồ thị đồng tác giả cho các bài khuyết. | Giữ `is_author_missing` làm đặc trưng gốc đồng thời dùng `recovered_authors` trong đồ thị đồng tác giả (`98.68%/99.33%`) và mô hình cây. |
| **Tóm tắt & Tài liệu tham khảo** | Bổ sung `abstract_text` giúp mô hình tuyến tính và LightGBM tăng vọt từ `0.6126/0.6147` lên `0.6151/0.6179` (`AUC` tăng `+0.0024`–`+0.0036`); bộ nhớ rút gọn `355` cột (`07_compact`) đạt `L2 = 0.6127`. | Khi có tóm tắt + trích dẫn, các mô hình tuyến tính dày và GBDT có thể phân biệt chính xác bài lý thuyết `lics/cav` ngắn tiêu đề. | Đưa thêm 3 mô hình `dense_v2_ord_*` và tối ưu tập đặc trưng `top_180` ở **Round 2**, giúp Nested L1 nhảy lên **`0.62300`** (`AUC = 0.81703`, `L2 = 0.61775`). |
| **Bất đồng pha ở bộ nhớ `682` cột** | Đưa trực tiếp toàn bộ `682` cột vào `LogReg` hoặc `XGB/LGBM` gây cộng tuyến nhẹ ở một số mô hình (`L1 = 0.6187` vs. `top_180` / `compact`). | Giảm chiều cục bộ theo từng fold (Gain selection hoặc L2 mạnh `C=0.005–0.015`) giúp giữ tín hiệu mượt mà không quá khớp. | Kiểm chứng trực tiếp trong **Round 2**: `top_180` trên `lgbm_v2_ordinal` và `xgb_v2_multiclass` đạt `dL1 = +0.00072, dP10 = +0.00068, dL2 = +0.00034` (**ACCEPTED**). |
| **Sai sót của Baseline `0.64833` & `0.63457`** | `0.64833` loại nhầm `ID 1372` (`lpnmr`), gán priority cao cho `auth_missing=1` (`2.8304 > 2.5316`), và tạo đuôi bước `0.0864`; Session 2 Hedge (`0.63457`) bỏ sót nhiều bài ngắn `lics/cav` chưa có abstract. | Kết hợp biểu diễn đa góc nhìn (Semantic + Biblio + Dense + Multimodal GBDT) với hiệu chỉnh nhiệt độ Platt+Affine sẽ sửa cả hai nhóm lỗi một cách tự nhiên không cần gán cứng. | Xác thực định lượng trên Test `596`: `ID 1372` được khôi phục (`3.3762`), `60` bài `lics/cav` được giải cứu so với `063457`/`064833`, `lpnmr` giữ tự nhiên `36/37 (97.30% < 100%)`. |

---

## 5. Thiết kế Giải pháp & Cài đặt

### 5.1 Tích hợp Thực chất 4 Nhóm Phương pháp Trọng tâm CO3029

Hệ thống khai thác trực tiếp cả **4 nhóm phương pháp** trong chương trình CO3029 như nền tảng tính điểm ưu tiên:

1. **Classification (Phân loại có thứ tự & đa lớp):**
   - Áp dụng đồng thời hai công thức: (i) **4-threshold Ordinal Binary Decomposition** ($P(y>1..4)$ kết hợp tích lũy đơn điệu `np.minimum.accumulate`) trong `lgbm_v2_ordinal`, `xgb_v2_ordinal`, `catboost_v2_ordinal`, `dense_v2_ord_*`, `sparse_v2_ordinal_logreg`, `sparse_v2_calibrated_svc`, `emb_ordinal_logreg_ridge`, `emb_rbf_svm_ordinal`, `extratrees_v2_ordinal`, cùng **CORAL Ordinal Loss** trong `ft_scibert_coral` và `emb_coral_mlp`; và (ii) **5-class Softmax** trong `catboost_v2_multiclass`, `xgb_v2_multiclass`, `rf_v2_multiclass`.
2. **Regression & Learning-to-Rank (Hồi quy & Xếp hạng):**
   - `Ridge` hồi quy trực tiếp độ hữu ích $g(y) = (y-1)/4$ trong `sparse_v2_ridge_nbsvm` và `emb_ordinal_logreg_ridge`.
   - `lgbm_v2_hurdle` kết hợp phân loại $p_{\text{worth}}$ với **Huber Regressor** (`0.65`) + **LGBMRanker (`lambdarank`)** (`0.35`) nhóm theo `(venue, year)` trên $y \ge 2$ và hiệu chỉnh Isotonic trên `inner_val`.
   - `xgb_v2_rank_ndcg` tối ưu trực tiếp **`XGBRanker(objective="rank:ndcg")`** nhóm theo `(venue, year)` trên mức liên quan `y - 1`, hiệu chỉnh kênh $\mu$ qua Isotonic Regression và xác suất 5 lớp qua Logistic 4 ngưỡng nội bộ.
3. **Clustering & Giảm chiều Ngữ nghĩa (Clustering / Latent Topic Structure):**
   - Trong `src/features/text_mining.py`, `abstract_mining.py`, và `scientific_embeddings.py`: áp dụng **Spherical K-Means ($K=12$)** trên TF-IDF tiêu đề (`cosine silhouette = 0.1507`), **Spherical K-Means ($K=10$)** trên tóm tắt + chủ đề, **Spherical K-Means ($K=12$)** trên 3 không gian embedding khoa học, cùng **TruncatedSVD**, **NMF**, **LDA** để tạo đặc trưng khoảng cách tới tâm cụm nghiên cứu và cụm chủ đề tiềm ẩn.
4. **Frequent Itemsets & Association Rules (`FP-Growth` CARs):**
   - Trong `src/features/itemset_rules.py`, sử dụng `mlxtend.frequent_patterns.fpgrowth` và `association_rules` (`min_support = 0.008`, `min_lift = 1.4`, `max_len = 3`) **chạy hoàn toàn bên trong từng fold huấn luyện** trên các giao dịch kết hợp thuộc tính gốc (`VENUE`, `SUBVENUE`, `DOI_PREFIX`, `AUTH_MISS`, `top-80 TERM`) với **60 `TOPIC=`** từ OpenAlex và **80 `REF=`** từ tài liệu tham khảo chuẩn hóa (`181` mục ứng viên), tổng hợp thành 7 đặc trưng xác suất/confidence/lift lớp High ($y \ge 4$) và Low ($y = 1$) không rò rỉ nhãn (`car_net_score` đạt `AUC = 0.6966` đơn lẻ).

### 5.2 Kiến trúc 9 Trụ cột, Encoder Khoa học Phi-LLM & Kiểm toán Tuân thủ (`Rules.txt`)

- **3 Bộ mã hóa khoa học cục bộ (Pretrained Non-LLM Scientific Encoders, $\le 335\text{M}$ tham số):**
  1. `allenai/specter2_base` (`768`-d, `[CLS]` pooling, `53.74s` GPU, `819.2 MB` VRAM)
  2. `BAAI/bge-large-en-v1.5` (`1024`-d, `[CLS]` pooling, `123.87s` GPU, `1,434.0 MB` VRAM)
  3. `allenai/scibert_scivocab_uncased` (`768`-d, mean pooling, `47.94s` GPU, `819.3 MB` VRAM)
  Toàn bộ vector embedding được chuẩn hóa $L_2$ (`[0.9999999, 1.0000001]`) và lưu cache tại `artifacts/session3/embeddings/*.npz`, hỗ trợ nạp lại offline trên CPU laptop (`HF_HUB_OFFLINE=1` + `force_cpu=True` trong `5.36s`) không cần mạng hay GPU.
- **Công bố Minh bạch Transductive & Kiểm toán Tuân thủ:** Không dùng bất kỳ mô hình sinh ngôn ngữ (Generative LLM) hay API chấm điểm nào (`openai`, `anthropic`, `google.genai`, `litellm`, `ollama` = `0` kết quả grep); không gán cứng ID Public LB. Các biến không nhãn dùng chung trên toàn bộ 3,090 bản ghi gồm: từ điển TF-IDF/BM25/SVD/NMF/LDA/SphericalKMeans, khoảng cách ID trong `(venue, year)`, đồ thị đồng tác giả/tổ chức/trích dẫn không nhãn, và 4 lớp ma trận chuyển trong `graph_lp_v2_4layer` (chỉ kẹp nhãn `sp.train_idx` trong mỗi fold).

### 5.3 Kiến trúc 8 Họ Mô hình (20 Mô hình) & Hợp nhất `meta_hybrid_50_50`

Session 4 mở rộng từ 7 họ / 14 mô hình (Session 2) lên **8 họ / 20 mô hình** đa góc nhìn trên `nested_oof_s3_layer{1,2}_w0.75_d0.5.npz`:

1. **Họ 1 — Multi-Field Sparse & Dense Linear (`sparse_linear_v2`, 6 mô hình):** 3 mô hình trên ma trận thưa 10 khối chuẩn hóa $L_2$ (`119,083` cột gồm title/abstract/BM25/refs/topics/authors/meta: `sparse_v2_ordinal_logreg`, `sparse_v2_calibrated_svc`, `sparse_v2_ridge_nbsvm`) + 3 mô hình hồi quy logistic có thứ tự dày chuẩn hóa theo fold (`dense_v2_ord_compact`, `dense_v2_ord_compact_strongL2`, `dense_v2_ord_meta_abs`).
2. **Họ 2 — Exclusive Embedding Learners (`embedding_learners`, 3 mô hình):** Dùng thuần không gian ngữ nghĩa (`specter2` được **trừ trung bình nội fold `tr_idx`** trước khi chuẩn hóa $L_2$ để phá vỡ nón bất đẳng hướng không gây rò rỉ, ghép `bge_large`, `scibert`, `cit_svd(32)` và one-hot metadata): `emb_ordinal_logreg_ridge`, `emb_rbf_svm_ordinal` (kèm Platt scaling nội fold), `emb_coral_mlp` (Residual CORAL-MLP trên CUDA).
3. **Họ 3 — Fine-Tuned Scientific Encoder (`finetuned_encoder`, 1 mô hình):** `ft_scibert_coral` (`allenai/scibert_scivocab_uncased`, đóng băng embedding + tầng `0..7`, chỉ tinh chỉnh tầng `8..11` + CORAL 4 ngưỡng + auxiliary MSE gain head trên văn bản cấu trúc `[VENUE]|[SUBVENUE]|[TOPICS]|[TITLE]|[ABSTRACT]`, `bfloat16`, hỗ trợ nạp offline trên laptop CPU).
4. **Họ 4 — Multimodal CatBoost (`catboost_v2`, 2 mô hình):** Kết hợp trực tiếp 4 cột văn bản (`clean_title`, `clean_authors_recovered`, `tldr_or_abstract_snippet`, `topics_text`) + 5 cột hạng mục + `355` đặc trưng dày `view_compact_dense`: `catboost_v2_ordinal`, `catboost_v2_multiclass`.
5. **Họ 5 — Conservative LightGBM (`lgbm_v2`, 2 mô hình):** `lgbm_v2_ordinal` (sau Round 2 dùng `top_180` đặc trưng theo fold) và `lgbm_v2_hurdle`.
6. **Họ 6 — XGBoost + NDCG Ranker (`xgb_v2`, 3 mô hình):** `xgb_v2_ordinal`, `xgb_v2_multiclass` (`top_180` sau Round 2), và `xgb_v2_rank_ndcg`.
7. **Họ 7 — 4-Layer Semi-Supervised Graph LP (`graph_lp_v2`, 1 mô hình):** `graph_lp_v2_4layer` thuần truyền lan nhãn trên 4 đồ thị không nhãn (`A_cite` bibliographic coupling + trích dẫn trực tiếp, `A_specter` cosine k-NN, `A_coauth` tác giả khôi phục + tổ chức, `A_block` lân cận `(venue, year)`).
8. **Họ 8 — Pruned Bagging Trees (`bagging_v2`, 2 mô hình):** Loại bỏ các cột đa cộng tuyến `|r| > 0.96` không nhãn: `rf_v2_multiclass`, `extratrees_v2_ordinal`.

**Hợp nhất Hai Tầng & Chiến lược Dual-Slot (`Primary` vs. `Hedge`):**
- **Tầng 1 (`DirichletSimplexBlender`, `reg_lambda = 0.012`, `mu_loss = "huber_rank"`):** Tối ưu trọng số lồi trên đơn hình cho cả 3 kênh: phân phối 5 lớp ($w_{\text{probs}}$), xác suất đáng đọc ($w_p$), và độ hữu ích kết hợp MSE Huber + Spearman rank ($w_\mu$).
- **Tầng 2 (`LogitSpaceStacker`):** Chuyển xác suất 5 lớp về log-prob quy tâm, kết hợp $\text{logit}(p_{\text{worth}})$ và $\mu_{\text{gain}}$, giải `LogisticRegression` ($C \in \{5\cdot 10^{-4}, 10^{-3}, 3\cdot 10^{-3}, 0.01\}$) và `Ridge` ($\alpha \in \{100, 300, 1000\}$) bằng 3-fold CV nội bộ.
- **Meta-Hybrid 50/50 (`meta_hybrid_50_50`):** Tổ hợp 50% Tầng 1 và 50% Tầng 2 được chọn tự động bên trong Nested 5-Fold Meta-CV vì vượt trội cả `l1_simplex` lẫn `l2_logit_stacker` trên cả 3 tiêu chí (`mean_298`, `p10_298`, và `Cal LogLoss`).
- **Cơ chế Cổng `require_both_mean_and_p10 = True` (`Primary` vs. `Hedge`):** Chọn `override_decoupled` làm **Primary (`submissions/submission.csv`)** khi nó thắng `prob_derived` trên **cả** `mean_298` (`0.62300 > 0.62182`) và `p10_298` (`0.59743 >= 0.59603`), đồng thời giữ `prob_derived` làm **Hedge (`submissions/submission_hedge.csv`)** với $Q$ cao hơn (`0.52433` vs. `0.51776`) và giữ ít hơn (`61.07%` vs. `62.92%` trên Test).

### 5.4 Tái lập Thực nghiệm bằng 1 Câu lệnh

```powershell
# Đồng bộ môi trường từ uv.lock (bảo toàn PyTorch 2.11.0+cu128)
uv sync --inexact

# Chạy toàn bộ bộ kiểm thử tự động (Zero-Leakage, Metric, Parity, E2E Submission)
uv run pytest -v

# Chạy toàn bộ pipeline Session 4 (PC CUDA tự nhận GPU; Laptop dùng --profile laptop)
uv run python main.py --mode full --profile auto --seed 42
uv run python main.py --mode full --profile laptop --seed 42

# Tái tạo xác định 100% submission & báo cáo từ model artifacts đã lưu
uv run python main.py --mode evaluate --profile auto --seed 42
uv run python main.py --mode report --config configs/session4.yaml --seed 42
```

---

## 6. Đánh giá Phương pháp, Phân tích Lỗi & Công bằng

### 6.1 Thiết kế Kiểm chứng 3 Tầng (Validation Protocol)

1. **Layer 1 (`5x5` Repeated `StratifiedGroupKFold` trên `id >= 713`):** 25 fold phân tầng theo `Label`, cô lập nhóm trùng tiêu đề (`dup_group`) vào cùng 1 fold; bổ sung `id < 713` vào tập train với `w_lt713 = 0.75`. Đánh giá bằng **1,000 lần mô phỏng mù 298-split**.
2. **Layer 2 (`5-Fold Author-GroupKFold`, `0%` chồng lặp tác giả đầu/cuối):** Bảo đảm không tác giả đầu hoặc cuối nào ở tập kiểm chứng từng xuất hiện trong tập train của fold đó.
3. **Nested 5-Fold Meta-CV:** Fit toàn bộ trọng số trộn, stacker, nhiệt độ $T$, Platt $(a_p, b_p)$ và Affine $(a_\mu, b_\mu)$ trên 4/5 dữ liệu OOF `id >= 713` và chấm mù trên 1/5 còn lại.

### 6.2 Nghiên cứu Cắt bỏ 9 Trụ cột (Session 3 Gate 3 Ablation, `682` Cột)

| Cấu hình Đặc trưng (`01 -> 07`) | Cột | LogReg L1 `298` | LGBM L1 `298` | LGBM AUC | LGBM Rho | LGBM Cal LL | LGBM L2 `298` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `01_s2_meta_graph` (Session 2 baseline) | 265 | `0.6126` | `0.6147` | `0.8078` | `0.6178` | `1.2029` | `0.6046` |
| `02_plus_abstract_text` (+ Pillar 8) | 391 | `0.6151` | `0.6179` | `0.8102` | `0.6270` | `1.1920` | `0.6123` |
| `03_plus_citations` (+ Pillar 7) | 469 | `0.6103` | `0.6151` | `0.8089` | `0.6242` | `1.1957` | `0.6108` |
| `04_plus_specter2` (+ Pillar 9a) | 536 | `0.6153` | `0.6183` | `0.8127` | **`0.6283`** | `1.1947` | `0.6122` |
| `05_plus_bge_large` (+ Pillar 9b) | 603 | `0.6133` | **`0.6187`** | `0.8125` | `0.6270` | **`1.1917`** | `0.6098` |
| `06_plus_scibert_all_9pillars` (Full 9P) | 682 | `0.6134` | `0.6187` | `0.8109` | `0.6256` | `1.1934` | `0.6098` |
| `07_compact_all_9pillars` (Compact 9P) | 355 | **`0.6172`** | `0.6177` | **`0.8153`** | `0.6271` | `1.1957` | **`0.6127`** |
| `standalone_abstract_text` | 126 | `0.5892` | `0.5915` | `0.7591` | `0.5468` | `1.2660` | `0.5887` |
| `standalone_citations` | 78 | `0.5720` | `0.5685` | `0.7081` | `0.4385` | `1.3328` | `0.5678` |
| `standalone_embeddings_oof` | 213 | `0.5912` | `0.5901` | `0.7627` | `0.5474` | `1.2647` | `0.5918` |

**Cải thiện Biểu diễn Thưa Đa trường (`sparse_linear.py`, `119,083` cột):** Bổ sung các khối `abstract_tfidf` (`40,000`), `abstract_bm25` (`7,928`), `refs_tfidf` (`23,643`), `topics_inst` (`2,368`), `authors` (`7,167`), `authors_x_venue` (`8,081`) và `cat_meta` (`95`) bên cạnh tiêu đề (`29,801`) giúp mô hình tuyến tính thưa tăng rõ rệt so với Session 2:

| Biến thể Sparse Linear | Số cột | L1 Mean 298 | L1 AUC | L1 Spearman | L1 Cal LL | L2 Mean 298 |
|---|---:|---:|---:|---:|---:|---:|
| `s2_title_only_ord_logreg` (Session 2) | `39,997` | `0.5928` | `0.7618` | `0.5586` | `1.2892` | `0.5887` |
| `s3_unif_sparse_ordinal_logreg` | `119,083` | `0.5986` | `0.7709` | `0.5729` | `1.2818` | `0.5943` |
| `s3_unif_sparse_ridge_nbsvm` | `119,083` | `0.5972` | **`0.7785`** | `0.5733` | `1.2971` | **`0.5947`** |
| `s3_tuned_sparse_ordinal_logreg` | `119,083` | **`0.6000`** | `0.7707` | `0.5684` | **`1.2820`** | `0.5920` |
| `s3_tuned_sparse_calibrated_svc` | `119,083` | `0.5962` | `0.7682` | **`0.5770`** | `1.3017` | `0.5897` |

![Tiến trình hiệu năng qua 4 phiên thực nghiệm Session 1 đến Session 4](figures/fig2_multisession_progression.png)

### 6.3 Bảng Xếp hạng 8 Họ Mô hình (`20` Mô hình), Đa dạng & Vòng lặp Tối ưu 5 Vòng

| Mô hình / Chiến lược Meta | Họ | $w_{\text{probs}}$ | $w_p$ | $w_\mu$ | L1 Mean 298 | Std | P10 | AUC | Rho | Cal LL | L2 Mean 298 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`s4_full_hedge` (`prob_derived`)** | Ensemble | — | — | — | **`0.6247`** | `0.0194` | **`0.5992`** | `0.8202` | **`0.6385`** | **`1.1575`** | `0.6155` |
| **`s4_full_primary` (`override_decoupled`)** | Ensemble | — | — | — | **`0.6242`** | `0.0195` | `0.5987` | **`0.8206`** | `0.6368` | **`1.1575`** | **`0.6178`** |
| **`s4_nested_primary` (`meta_hybrid_50_50`)** | Ensemble | — | — | — | **`0.6230`** | `0.0195` | **`0.5974`** | **`0.8170`** | `0.6319` | **`1.1712`** | **`0.6178`** |
| **`s4_nested_hedge` (`prob_derived`)** | Ensemble | — | — | — | `0.6218` | `0.0196` | `0.5960` | `0.8165` | `0.6336` | `1.1712` | `0.6155` |
| `meta_l1_simplex` (Nested CV) | Meta | — | — | — | `0.6218` | `0.0194` | `0.5966` | `0.8185` | `0.6325` | `1.1784` | — |
| `meta_l2_logit_stacker` (Nested CV) | Meta | — | — | — | `0.6214` | `0.0194` | `0.5961` | `0.8145` | `0.6310` | `1.1740` | — |
| **`lgbm_v2_ordinal`** (`top_180`) | `lgbm_v2` | `0.1844` | `0.1178` | `0.0914` | **`0.6223`** | `0.0198` | `0.5956` | `0.8111` | `0.6289` | `1.1939` | `0.6121` |
| **`xgb_v2_multiclass`** (`top_180`) | `xgb_v2` | `0.0287` | `0.0467` | `0.0776` | `0.6205` | `0.0198` | `0.5940` | `0.8106` | `0.6258` | `1.1981` | `0.6099` |
| **`lgbm_v2_hurdle`** | `lgbm_v2` | `0.0000` | `0.1044` | `0.0808` | `0.6199` | `0.0195` | `0.5948` | **`0.8140`** | `0.6252` | `1.1983` | `0.6095` |
| **`dense_v2_ord_compact`** | `sparse_linear_v2` | `0.1505` | **`0.2609`** | `0.1206` | `0.6191` | `0.0193` | `0.5944` | `0.8139` | `0.6236` | `1.2120` | `0.6073` |
| **`xgb_v2_ordinal`** | `xgb_v2` | `0.0000` | `0.0653` | `0.0703` | `0.6180` | `0.0194` | `0.5928` | `0.8132` | `0.6233` | `1.2051` | **`0.6148`** |
| **`catboost_v2_ordinal`** | `catboost_v2` | **`0.2665`** | `0.1544` | `0.0842` | `0.6180` | `0.0194` | `0.5928` | `0.8136` | `0.6252` | **`1.1922`** | `0.6097` |
| **`dense_v2_ord_compact_strongL2`** | `sparse_linear_v2` | `0.0700` | `0.0492` | `0.0936` | `0.6172` | `0.0195` | `0.5923` | `0.8127` | `0.6223` | `1.1966` | `0.6073` |
| **`dense_v2_ord_meta_abs`** | `sparse_linear_v2` | `0.2177` | `0.2011` | **`0.1602`** | `0.6167` | `0.0193` | `0.5920` | `0.8034` | `0.6203` | `1.2478` | `0.5901` |
| **`catboost_v2_multiclass`** | `catboost_v2` | `0.0186` | `0.0000` | `0.0611` | `0.6160` | `0.0197` | `0.5907` | `0.8109` | `0.6210` | `1.1960` | `0.6105` |
| **`rf_v2_multiclass`** | `bagging_v2` | `0.0368` | `0.0000` | `0.0339` | `0.6117` | `0.0200` | `0.5856` | `0.8008` | `0.6076` | `1.2024` | `0.6041` |
| **`extratrees_v2_ordinal`** | `bagging_v2` | `0.0050` | `0.0000` | `0.0301` | `0.6088` | `0.0202` | `0.5823` | `0.7976` | `0.6014` | `1.2066` | `0.6035` |
| **`sparse_v2_ordinal_logreg`** | `sparse_linear_v2` | `0.0000` | `0.0000` | `0.0000` | `0.6003` | `0.0200` | `0.5750` | `0.7709` | `0.5693` | `1.2811` | `0.5921` |
| **`emb_ordinal_logreg_ridge`** | `embedding_learners` | `0.0216` | `0.0000` | `0.0000` | `0.5973` | `0.0204` | `0.5706` | `0.7560` | `0.5386` | `1.3228` | `0.5912` |
| **`sparse_v2_calibrated_svc`** | `sparse_linear_v2` | `0.0000` | `0.0000` | `0.0118` | `0.5966` | `0.0200` | `0.5712` | `0.7685` | `0.5778` | `1.2992` | `0.5892` |
| **`xgb_v2_rank_ndcg`** | `xgb_v2` | `0.0000` | `0.0000` | `0.0436` | `0.5939` | `0.0196` | `0.5685` | `0.7533` | `0.5451` | `1.3077` | `0.5892` |
| **`sparse_v2_ridge_nbsvm`** | `sparse_linear_v2` | `0.0000` | `0.0000` | `0.0078` | `0.5938` | `0.0202` | `0.5680` | `0.7762` | `0.5769` | `1.3066` | `0.5877` |
| **`emb_rbf_svm_ordinal`** | `embedding_learners` | `0.0000` | `0.0000` | `0.0000` | `0.5895` | `0.0200` | `0.5637` | `0.7572` | `0.5438` | `1.3220` | `0.5626` |
| **`ft_scibert_coral`** | `finetuned_encoder` | `0.0000` | `0.0000` | `0.0205` | `0.5887` | `0.0205` | `0.5621` | `0.7539` | `0.5320` | `1.3004` | `0.5916` |
| **`emb_coral_mlp`** | `embedding_learners` | `0.0000` | `0.0000` | `0.0125` | `0.5863` | `0.0210` | `0.5594` | `0.7607` | `0.5423` | `1.2940` | `0.5819` |
| **`graph_lp_v2_4layer`** | `graph_lp_v2` | `0.0000` | `0.0000` | `0.0000` | `0.5733` | `0.0207` | `0.5464` | `0.7122` | `0.4759` | `1.3447` | `0.5747` |

**Phân tích Đa dạng Tương quan (`correlation_matrix_mu.csv`):**
- Tương quan Pearson ngoài đường chéo trung bình trên toàn 20 mô hình là **`0.9026`**, liên họ là **`0.8969`** (giảm mạnh từ mức `0.9339` của Session 2).
- Khi phân rã giữa nhóm cây (9 mô hình `catboost/lgbm/xgb/rf/extratrees`) và nhóm phi-cây (11 mô hình `sparse+dense+emb+scibert+graph`): tương quan **nội bộ nhóm cây** rất cao (`0.9668`), tương quan **nội bộ nhóm phi-cây** thấp hơn rõ rệt (`0.8640`), và tương quan **chéo Tree-vs-NonTree** đạt **`0.9008`**. Chính sự bổ trợ giữa các mô hình tuyến tính dày mượt (`dense_v2_ord_*`, tổng `w_probs = 0.4383`), GBDT (`catboost_v2_ordinal` `0.2665` + `lgbm_v2_ordinal` `0.1844`), và các mô hình semantic (`ft_scibert_coral`, `emb_coral_mlp`, `xgb_v2_rank_ndcg`) giúp `meta_hybrid_50_50` đẩy `Cal LogLoss` xuống **`1.1712`** (`1.1575` Full-Fit) và `L2 Author-GroupKFold` lên **`0.61775`**.

**Nhật ký Tối ưu Tự động 5 Vòng (Rounds 0–5, `check_accept_reject_gate`):**

| Vòng | Giả thuyết Tối ưu | Baseline `298` | Ứng viên `298` | L2 `298` | Quyết định & Bằng chứng |
|---|---|---:|---:|---:|---|
| **Round 0** | `base_8family_meta_selection` (`meta_hybrid_50_50`) | — | `0.62227` | `0.61741` | **ACCEPTED** (`P10 = 0.59675`, thắng cả `l1_simplex` `0.62060` và `l2_logit_stacker` `0.62107`) |
| **Round 1** | Quét `(w_lt713, dup_weight)` trên 5 cấu hình | `0.62227` | `0.62200` | `0.61510` | **REJECTED** (`(0.75, 1.0)` giảm `dL1=-0.00028, dL2=-0.00231`; giữ nguyên `(0.75, 0.5)`) |
| **Round 2** | Chọn lọc đặc trưng nội fold cho GBDT (`top_180/260/compact`) | `0.62227` | **`0.62300`** | **`0.61775`** | **ACCEPTED** (`top_180` cho `lgbm_v2_ordinal` + `xgb_v2_multiclass`: `dL1=+0.00072, dP10=+0.00068, dL2=+0.00034`) |
| **Round 3** | Multi-seed bagging (`[42..4042]`) cho Top-4 họ đa dạng | `0.62300` | `0.62226` | `0.61680` | **REJECTED** (`dL1=-0.00074, dP10=-0.00060, dL2=-0.00095`) |
| **Round 4** | Hiệu chỉnh tiên nghiệm theo hội nghị ($\lambda_v \in \{2, 8, 25\}$) | `0.62300` | `0.62283` | `0.61768` | **REJECTED** (không có $\lambda_v$ nào cải thiện đồng thời NLL và Gate) |
| **Round 5** | Transductive Soft Pseudo-Labeling ($w \in \{0.15, 0.25\}$) | Inner `0.58913` | Inner `0.58916` | — | **REJECTED** tại inner unlabeled holdout (không vượt ngưỡng gate) |

![Bảng xếp hạng 8 họ mô hình và ma trận tương quan Session 4](figures/fig3_8family_leaderboard_and_corr_heatmap.png)

### 6.4 Hiệu chỉnh Xác suất, Đánh đổi $Q$–$R$ & Kiểm toán Chuyển dịch Tiên nghiệm

- **Độ nhạy Nhiệt độ ($T$, `calibration_curve.csv`):** Tại $T = 0.90$, OOF Multinomial NLL đạt cực tiểu **`1.1576`** (`Brier_worth = 0.1689`) và đường cong prob-derived đạt đỉnh **`mean_298 = 0.6251`** (`kept = 57.01%`, $Q=0.5284, R=0.7666$); giá trị liên tục tối ưu của `full_primary` là `T* = 0.9143` (`Cal LogLoss = 1.1575`). Ngược lại, nếu không hiệu chỉnh và làm phẳng xác suất ($T = 3.0$), mô hình giữ tới `96.62%` và điểm tụt xuống `0.5698` (`-0.0553`).
- **Đường cong Đánh đổi $Q$–$R$ (`cutoff_tradeoff.csv`):** Trên danh sách đơn `N = 1,781`, giữ `34.98%` cho `Q = 0.6032, R = 0.5198` (`Score = 0.5584`); giữ `97.02%` cho `R = 1.0000, Q = 0.3737` (`Score = 0.5441`); đỉnh toàn danh sách nằm ở `55.98%` (`Score = 0.6100`, `expected_Score` đạt đỉnh `0.6184` tại `60.02%`). Khi áp dụng Coordinate Ascent + Theorem 3 scaling cho phân hoạch `N = 298`, Nested Primary đạt **`0.62300`** (`Q = 0.51776, R = 0.78321, kept = 59.05%`).

**Kiểm toán Chuyển dịch Tiên nghiệm Train (`id >= 713`) vs. Test (`596`) (`prior_shift_audit.csv`):**

| Hội nghị | $N_{\text{OOF}}$ | OOF True Worth | OOF Pred Worth | OOF Kept | $N_{\text{Test}}$ | Test Pred Worth | Test Kept | Worth Shift (pp) | Kept Shift (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cav` | `657` | `54.34%` | `53.84%` | `50.53%` | `221` | `56.71%` | `54.30%` | `+2.88` | `+3.77` |
| `kr` | `404` | `71.78%` | `72.51%` | `83.17%` | `151` | `73.51%` | `84.77%` | `+1.00` | `+1.60` |
| `lics` | `604` | `52.32%` | `51.95%` | `45.36%` | `187` | `52.04%` | `48.66%` | `+0.10` | `+3.30` |
| `lpnmr` | `116` | `81.90%` | `83.71%` | `91.38%` | `37` | `87.81%` | **`97.30%`** | `+4.11` | `+5.92` |
| **`ALL`** | **`1,781`** | **`59.40%`** | **`59.38%`** | **`58.84%`** | **`596`** | **`61.43%`** | **`62.92%`** | **`+2.06`** | **`+4.08`** |

![Hiệu chỉnh nhiệt độ và đường cong đánh đổi Q-R Session 4](figures/fig4_calibration_and_cutoff_tradeoff.png)

### 6.5 Phân tích Lỗi OOF & Đối chiếu Forensic với `063457` (S2 Hedge) & `064833` (Old Baseline)

**Hiệu năng theo Lát cắt OOF (`id >= 713`, `oof_error_analysis.csv`):**
- **Theo Hội nghị:** `lpnmr` (`AUC = 0.9118`, `Score = 0.7787`, `kept = 91.38%`) và `kr` (`AUC = 0.8433`, `Score = 0.6946`, `kept = 83.17%`) rất sắc nét; `cav` (`AUC = 0.8152`, `Score = 0.5967`, `kept = 50.53%`) và `lics` (`AUC = 0.7409`, `Score = 0.4961`, `kept = 45.36%`) đều tăng mạnh `AUC` và `Score` so với Session 2 (`cav 0.8031`, `lics 0.7400`).
- **Theo Thiếu Tác giả (`is_author_missing`):** Nhóm `auth_missing = 1` (`n=124`) đạt `AUC = 0.9633` trên OOF, với `kept = 45.16% < 59.87%` và `mean_priority = 1.4693 < 1.9036`. Trên Test (`n=41` bài khuyết tác giả), Session 4 giữ **`51.22%`** (`< 63.78%` của nhóm đủ tác giả) và hạ điểm trung bình xuống `2.3729` (so với `2.8304` của `064833`).
- **Ca lỗi OOF tiêu biểu:** Các ca Dương tính giả (FP) vẫn tập trung ở bài đề xuất công cụ kỹ thuật trùng từ khóa mạnh (ví dụ `ID 1091` *"ExactLearner: A Tool for Exact Learning of EL Ontologies"*, `ID 1763` *"PAYNT: A Tool for Inductive Synthesis of Probabilistic Programs"*, `ID 1727` *"Trainify..."*); trong khi các ca Âm tính giả (FN) là bài lý thuyết thuần túy rất trừu tượng như `ID 3049` (*"Duality in Computer Science"*, $y=5$) hoặc `ID 2521` (*"Curry and Howard Meet Borel"*, $y=4$).

**Đối chiếu Định lượng `submissions/submission.csv` (Session 4 Primary) với `063457` (`session2_hedge_063457.csv`) và `064833` (`submission_064833_baseline.csv`):**
- **Khác biệt tổng thể:** Giữ `375/596` (`62.92%`) trên Primary và `364/596` (`61.07%`) trên Hedge; chênh lệch `MAE = 0.9094` (`97` quyết định giữ/bỏ khác biệt) so với `064833`, và `MAE = 0.4378` (`80` quyết định khác biệt) so với `063457`.
- **Tỷ lệ giữ theo từng hội nghị (Primary vs. `063457` vs. `064833`):**
  - `cav` (`221` bài): `54.30%` vs. `52.94%` vs. `54.30%`
  - `kr` (`151` bài): `84.77%` vs. `83.44%` vs. `78.15%`
  - `lics` (`187` bài): **`48.66%`** vs. `40.11%` vs. `52.41%` (khôi phục chọn lọc các bài `lics` chất lượng nhờ ngữ cảnh tóm tắt + `SciBERT/SPECTER2/BGE`!)
  - `lpnmr` (`37` bài): **`36/37 (97.30% < 100%)`** trên cả Primary và Hedge (loại bỏ hoàn toàn hiện tượng giữ `100%` thiếu phân biệt), giữ vững `16/16` non-paper headers = `0.0000` (`ID 1032`, `ID 1182`), khôi phục `ID 1372` (`0.0000 -> 3.3762`) và bảo toàn `ID 1626` (`9.9597`).
- **Giải cứu 60 bài `LICS`/`CAV` nhờ Enrichment + 8 Họ:** So với `063457` và `064833`, Session 4 Primary giải cứu chọn lọc **60 bài `lics`/`cav` thực** bị ít nhất một trong hai baseline trước cắt về `0.0`:

| ID | Hội nghị | `064833` | `063457` (S2) | **S4 Primary** | Tiêu đề bài báo được giải cứu |
|---:|:---:|---:|---:|---:|---|
| `2408` | `lics` | `2.2711` | `0.0000` | **`2.5674`** | *Are Targeted Messages More Effective?* |
| `2061` | `cav` | `0.0000` | `0.9917` | **`2.4389`** | *Cooperative Perception in Connected Vehicle Traffic under Field-of-View and Participation Variations.* |
| `2449` | `lics` | `0.0000` | `1.4091` | **`2.0988`** | *Symmetries of Graphs and Structures that Fail to Interpret a Finite Thing.* |
| `2492` | `lics` | `0.0000` | `1.0076` | **`2.0207`** | *Evidential Decision Theory via Partial Markov Categories.* |
| `1644` | `cav` | `2.4819` | `0.0000` | **`1.6668`** | *Certifying the Fairness of KNN in the Presence of Dataset Bias.* |
| `1972` | `cav` | `0.0000` | `0.5304` | **`1.6655`** | *Semi-quantitative Abstraction and Analysis of Chemical Reaction Networks.* |
| `2275` | `cav` | `0.0000` | `1.3643` | **`1.5370`** | *Investigating Safety of a Radiotherapy Machine Using System Models with Pluggable Checkers.* |
| `2639` | `lics` | `2.6408` | `0.0000` | **`1.3240`** | *Living without Beth and Craig: Definitions and Interpolants in the Guarded and Two-Variable Fragments.* |
| `2262` | `cav` | `2.1005` | `0.0000` | **`1.2271`** | *Falsification of Dynamical Systems - An Industrial Perspective.* |
| `1986` | `cav` | `0.0000` | `0.5190` | **`1.1388`** | *Automated Hypersafety Verification.* |

![Đối chiếu forensic submission Session 4 với 063457 và 064833](figures/fig5_forensic_submission_comparison.png)

### 6.6 Kiểm toán Rò rỉ, Chống Overfitting LB, Bất định Private LB & Phần cứng Kép

1. **Zero-Leakage Verification:** Tất cả đặc trưng có nhãn (Pillars 4–9), chọn đặc trưng `top_180` (Round 2), centering embedding `mu_sp` (Family 2), Platt scaling nội bộ (`emb_rbf_svm_ordinal`), và truyền lan nhãn `graph_lp_v2_4layer` đều cô lập nghiêm ngặt trong `sp.train_idx`. Kiểm thử `label_perturbation_invariance` đạt sai khác `0.0` (`atol=1e-6` / `1e-12`).
2. **Chống Leaderboard Overfitting & Độ bất định Private LB (`±0.0195`):** Toàn bộ 20 mô hình và `meta_hybrid_50_50` được quyết định bằng Nested 5-Fold Meta-CV + Layer 2 Author-GroupKFold. Với kích thước phân hoạch `N = 298`, độ lệch chuẩn lấy mẫu tự nhiên là **`±0.0195`** (ngay cả Oracle Cut cũng có `±0.0133`). Do đó duy trì song song `submission.csv` (`override_decoupled`, `Nested = 0.62300`) và `submission_hedge.csv` (`prob_derived`, `Nested = 0.62182`, `Full = 0.62474`) là cơ chế phòng hộ tối ưu cho Private LB.
3. **Tính di động Hai Cấu hình Phần cứng (`desktop_gpu` vs. `laptop_cpu`):**
   - **PC (`desktop_gpu`):** Windows 11, Intel 20 cores / 20 threads, 31.72 GB RAM, **NVIDIA GeForce RTX 5070 Ti (15.89 GB VRAM)**, PyTorch `2.11.0+cu128`, `n_jobs=16`, `batch=64`, `bfloat16` — chạy GPU cho SciBERT fine-tuning (`427.57s`), `emb_coral_mlp` (`67.45s`), CatBoost (`1533.15s`), XGBoost (`152.93s`).
   - **Laptop (`--profile laptop` / `laptop_cpu`, e.g. Ryzen 7 8845HS 16 GB class):** Tự động kích hoạt chế độ CPU (`n_jobs <= 6`, `prefer_disk_cache=True`, `offline_cache_first=True`, `float32`), nạp trực tiếp cache embedding `artifacts/session3/embeddings/*.npz` (`5.36s` CPU offline) và `ft_scibert_coral.{json,npz}` đã lưu mà không cần GPU hay kết nối mạng.

---

## 7. Kết luận, Hạn chế & Hướng Phát triển

### 7.1 Tổng kết Kết quả

Hệ thống Session 4 đã hoàn thiện trọn vẹn quy trình Khai phá Dữ liệu từ giải mã RTF, kiểm toán đối xứng dữ liệu học thuật công khai (`93.26%` vs. `95.13%`), kiến trúc 9 trụ cột không rò rỉ (`682` cột dày + `119,083` cột thưa), tích hợp thực chất 4 nhóm phương pháp CO3029 (Classification, Regression/LTR, Clustering Spherical K-Means, Frequent Itemsets/Association Rules FP-Growth) cùng **8 họ / 20 mô hình** và hợp nhất `meta_hybrid_50_50`. Kết quả đạt **`0.62300 ± 0.01948`** (Nested Primary, `AUC = 0.81703`, `Spearman = 0.63185`, `Cal LL = 1.17118`) và **`0.61775`** trên **Layer 2 Author-GroupKFold** (`+0.02255` so với Session 1, `+0.00995` so với Session 2), vượt rõ rệt Kaggle Public Baseline (`0.60953`) và sẵn sàng tái lập xác định 100% qua `main.py`.

### 7.2 Hạn chế & Hướng Mở rộng

1. **Giới hạn kích thước mẫu huấn luyện đồng phân phối (`1,781` bài `id >= 713`):** Dù làm giàu từ khóa, abstract và trích dẫn giúp giảm mạnh `Cal LogLoss` (`1.2319 -> 1.1712`) và nâng `Layer 2` lên `0.61775`, tương quan giữa các họ mô hình vẫn ở mức `0.8969` do cùng dựa trên tập 1,781 nhãn cá nhân.
2. **Độ khó vốn có của `lics` (`AUC = 0.7409`) và `298`-split variance (`±0.0195`):** Các bài toán lý thuyết thuần túy vẫn khó phân biệt khi chưa có toàn văn (full text) hay biểu thức toán học đầy đủ.
3. **Hướng phát triển tiếp theo:** Khai thác biểu diễn đa trích dẫn có hướng theo ngữ cảnh câu trích dẫn (citation context) và mô hình hóa thứ tự thời gian sở thích đọc theo năm để nâng thêm phân biệt trên nhóm lý thuyết `lics_main`.

### 7.3 Tài liệu Tham khảo & Công bố Nguồn Dữ liệu Công khai

1. **OpenAlex Works API** (Priem, Piwowar, & Orr, 2022): Nguồn mở tri thức học thuật dùng đối xứng để truy xuất abstract, chủ đề nghiên cứu (`topics_json`), tổ chức (`institutions_json`), tài liệu tham khảo (`canonical_refs_json`) và tác giả khôi phục (`recovered_authors_json`), truy xuất ngày `2026-11-22`.
2. **Semantic Scholar Academic Graph API** (Kinney et al., 2023): Nguồn mở truy xuất đối xứng abstract (`1,886` bài) và tóm tắt TL;DR (`419` bài TL;DR-only), truy xuất ngày `2026-11-22`.
3. **CrossRef REST API, arXiv OAI/API & DBLP**: Nguồn đối chiếu DOI và metadata bổ sung hoàn toàn công khai.
4. **Pretrained Non-LLM Scientific Encoders ($\le 335\text{M}$ tham số, chạy cục bộ offline):**
   - **SPECTER2 (`allenai/specter2_base`, 110M):** Singh et al. (2023), *SciRepEval: A Multi-Format Benchmark for Scientific Document Representations*.
   - **BGE-Large (`BAAI/bge-large-en-v1.5`, 335M):** Xiao et al. (2023), *C-Pack: Packaged Resources To Advance General Chinese Embedding*.
   - **SciBERT (`allenai/scibert_scivocab_uncased`, 110M):** Beltagy, Lo, & Cohan (2019), *SciBERT: A Pretrained Language Model for Scientific Text* (EMNLP).
5. **Thuật toán & Thư viện Nền tảng:**
   - **CORAL Ordinal Regression:** Cao, Mirjalili, & Raschka (2020), *Rank Consistent Ordinal Regression for Neural Networks*, Pattern Recognition Letters.
   - **FP-Growth & Association Rules:** Han, Pei, & Yin (2000), *Mining Frequent Patterns without Candidate Generation* (SIGMOD); cài đặt qua `mlxtend`.
   - **GBDT Libraries:** LightGBM (Ke et al., 2017), XGBoost (Chen & Guestrin, 2016), CatBoost (Prokhorenkova et al., 2018).

---

## 8. Phụ lục: Cấu hình 8 Họ Mô hình & Bảng Kiểm toán Tệp Kết quả

### 8.1 Tóm tắt Siêu tham số Cốt lõi (`configs/session4.yaml`)

| Họ Mô hình | Thành phần / Mô hình | Siêu tham số Chính (`configs/session4.yaml`) | Kênh Đầu vào |
|---|---|---|---|
| **1. `sparse_linear_v2`** | `sparse_v2_{ordinal_logreg,calibrated_svc,ridge_nbsvm}` + `dense_v2_ord_{compact,compact_strongL2,meta_abs}` | 10-block $L_2$ sparse (`119,083` cột); `dense_v2_ord`: `SimpleImputer(median) + StandardScaler` nội fold, `C in {0.015, 0.005}` | Ma trận thưa đa trường (`119,083`d) + `355`d / `391`d dày |
| **2. `embedding_learners`** | `emb_{ordinal_logreg_ridge,rbf_svm_ordinal,coral_mlp}` | Fold-internal `mu_sp` centering (`tr_idx` only); LogReg+Ridge, RBF-SVC+Platt nội fold, Residual CORAL-MLP (`192 -> 64`) | `specter2` + `bge_large` + `scibert` + `cit_svd(32)` + OHE |
| **3. `finetuned_encoder`** | `ft_scibert_coral` | `allenai/scibert_scivocab_uncased`, mở khóa `layer 8..11`, `max_length=320`, `lr_enc=2e-5`, `lr_head=3e-4`, `bfloat16`, CORAL + `0.35*MSE` | Văn bản cấu trúc `[VENUE]\|[SUBVENUE]\|[TOPICS]\|[TITLE]\|[ABSTRACT]` |
| **4. `catboost_v2`** | `catboost_v2_{ordinal,multiclass}` | `depth=5`, `l2_leaf_reg=12.0`, `lr=0.04`, `iterations=900`, `early_stopping=80` | `355`d dày + `4` text_features + `5` cat_features |
| **5. `lgbm_v2`** | `lgbm_v2_{ordinal,hurdle}` | `num_leaves=19`, `max_depth=4`, `min_child_samples=30`, `extra_trees=True`, `reg_alpha=1.5`, `reg_lambda=8.0`; Round 2 `top_180` | `view_all_dense` (`682`d -> `top_180`) & `view_compact_dense` (`355`d) |
| **6. `xgb_v2`** | `xgb_v2_{ordinal,multiclass,rank_ndcg}` | `max_depth=4`, `min_child_weight=16..18`, `colsample=0.45`, `reg_lambda=10.0`; `XGBRanker(rank:ndcg)` + Isotonic | `view_compact_dense` (`355`d) & `top_180` (`682`d) |
| **7. `graph_lp_v2`** | `graph_lp_v2_4layer` | 4 lớp chuyển không nhãn `(A_cite, A_specter, A_coauth, A_block)`, chỉ kẹp nhãn `sp.train_idx` | Đồ thị 3,090 nút |
| **8. `bagging_v2`** | `rf_v2_multiclass`, `extratrees_v2_ordinal` | Loại bỏ đa cộng tuyến không nhãn `|r| > 0.96`; `400` cây, `max_depth=12..14`, `min_samples_leaf=5` | `view_compact_dense` (pruned) |

### 8.2 Danh mục Tệp Kết quả & Kiểm chứng Toàn vẹn SHA-256

| Thành phần | Đường dẫn Tương đối | Trạng thái / Kiểm chứng |
|---|---|---|
| **Submission Chính** | `submissions/submission.csv` | `596` dòng, `375` kept (`62.92%`), SHA-256 `cb391845f3c2758e...` |
| **Submission Dự phòng** | `submissions/submission_hedge.csv` | `596` dòng, `364` kept (`61.07%`), SHA-256 `a96391161a719dd5...` |
| **Lưu trữ Session 2** | `submissions/archive/session2_{primary_063234,hedge_063457}.csv` | Nguyên vẹn, không bị ghi đè |
| **Bảng Audit Excel (5 Tabs)** | `reports/tables/session4_final_experiments_and_error_analysis.xlsx` | `3,390` công thức Excel-2007, LibreOffice recalc `0` lỗi / `0` `None` |
| **5 Biểu đồ 300 DPI** | `reports/figures/fig{1..5}_*.png` | Đã nhúng đầy đủ trong `reports/REPORT.md` và `reports/REPORT.pdf` |
| **Tài liệu Đồng bộ** | `README.md`, `Uptodate.md`, `requirement.md` | Đồng bộ lũy đẳng (idempotent SHA-256) qua `doc_synchronizer.py` |

### 8.3 Chi tiết Độ phủ Làm giàu Học thuật Theo Hội nghị (`enrichment_audit.json`)

| Hội nghị | $N_{\text{Train}\ge 713}$ | Train Abs/TLDR | Train Refs | Train Rec. Auth | $N_{\text{Test}}$ | Test Abs/TLDR | Test Refs | Test Rec. Auth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cav` | `657` | `95.59%` | `94.22%` | `97.41%` | `221` | `97.74%` | `95.48%` | `99.55%` |
| `kr` | `404` | `89.36%` | `82.18%` | `97.52%` | `151` | `91.39%` | `83.44%` | `96.03%` |
| `lics` | `604` | `98.51%` | `97.85%` | `98.34%` | `187` | `100.00%` | `100.00%` | `100.00%` |
| `lpnmr` | `116` | `66.38%` | `92.24%` | `96.55%` | `37` | `70.27%` | `97.30%` | `100.00%` |
