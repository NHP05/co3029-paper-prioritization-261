# Session 24 · Tệp nộp cuối của CO3029

**[submission.csv](../submissions/submission.csv)** giữ **332/596** bài (55.70%). Chọn **S24 và S16H** trong hai ô Final Submissions. Điểm Public và Private của S24 chưa được cung cấp. Các số đo CV dưới đây dùng nhãn train. Mục tiêu 0,672 chưa được xác nhận.

SHA-256 của [bản khóa](../submissions/archive/session24_last_dance_final.csv) là `5fdd98b73cf053fb2f58aaaf2547cb7ccff57cebd9e6514705a3c2c997af13a2`.

**Unified · stage1 · F25M50** đạt AUC 0.835221, ρ dương 0.600685, Mean 0.630679, P10 0.606100 và CalLL 1.122396. So với S23, chênh lệch lần lượt là +0.006818, +0.000946, +0.002488, +0.003060, -0.014217. CalLL thấp hơn là tốt hơn.

## 1. Thiết kế và quy trình

Nhà nghiên cứu cần đọc sớm các bài có ích và vẫn bao phủ đủ chủ đề. Hệ thống ước lượng xác suất p của nhãn trên 1 và lợi ích g có điều kiện trên nhóm đó. Kỳ vọng μ = p × g xác định thứ tự. Điểm HarmonicDCG là 2QR/(Q+R), với Q là lợi ích chiết khấu trung bình trên bài giữ lại và R là độ phủ các bài có nhãn trên 1.

Mỗi lượt lấy 596 trong 1.781 bài có nhãn với ID từ 713, chọn một lần rồi chia thành hai nửa rời nhau, mỗi nửa 298 bài. Cả lưới dùng chung 1.000 lượt với seed 42. Mean và P10 được tính trên 2.000 nửa. Các lượt dùng lại bài nên không phải 2.000 mẫu thống kê độc lập.

### WP1 · Huấn luyện toàn bộ encoder

Giữ nguyên thẻ rich_v4_s23, gồm tiêu đề, hội nghị, năm, mục xuất bản, số trang, arXiv, tác giả và đơn vị, chủ đề, từ khóa, tóm tắt, trích dẫn và mở đầu. Reranker ghép truy vấn tương phản theo hội nghị từ tập huấn luyện với thẻ, giới hạn 768 token và chỉ cắt vế hai. Hai bi-encoder dùng 512 token. Mỗi lần đổi nhãn tập giữ lại, truy vấn vẫn trùng khớp.

Tất cả lớp và embedding nhận gradient. AdamW dùng hệ số giảm theo lớp 0,92, tốc độ đỉnh 1,5×10⁻⁵ cho BGE và 2,5×10⁻⁵ cho SPECTER2, đầu dự đoán 1,5×10⁻⁴, weight decay 0,02, warmup 10% rồi cosine, bfloat16 và dropout 5 lần. Sau 4 epoch, lấy trung bình hai checkpoint có loss huấn luyện thấp nhất. Hàm mất mát gồm 50% focal (γ = 1,5), 25% biên AUC theo cặp, 15% Huber chỉ trên nhãn dương và 10% cross-entropy thứ bậc.

Điều kiện đi tiếp ở fold 0 là AUC ≥ 0,780. Điều kiện vào nhóm trộn là AUC toàn bộ năm fold ≥ 0,785. Số giây cộng các lượt chạy thực tế, gồm cả kiểm tra tác giả khi có. VRAM ghi theo đỉnh bộ nhớ PyTorch cấp phát.

| Encoder | Fold 0 | AUC 5F | ρ dương | Mean | P10 | CalLL | GiB | Giây | Kết luận |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BGE reranker v2 M3 | 0.79312 | 0.79371 | 0.47418 | 0.59923 | 0.57342 | 1.25979 | 12.23000 | 4415 | admitted |
| BGE-large | 0.75909 | — | — | — | — | — | 9.74000 | 171 | below pilot threshold |
| SPECTER2 | 0.79210 | 0.80425 | 0.54788 | 0.61315 | 0.58714 | 1.26424 | 4.64000 | 559 | admitted |

| Encoder | Seed | AUC | ρ dương | Mean | P10 | CalLL |
| --- | --- | --- | --- | --- | --- | --- |
| BGE reranker v2 M3 | 42 | 0.78938 | 0.47296 | 0.59815 | 0.57210 | 1.27062 |
| BGE reranker v2 M3 | 1042 | 0.78938 | 0.46088 | 0.59116 | 0.56423 | 1.28074 |
| BGE reranker v2 M3 | L2 tác giả | 0.75808 | 0.42064 | 0.58026 | 0.55255 | 1.31094 |
| SPECTER2 | 42 | 0.80425 | 0.54788 | 0.61315 | 0.58714 | 1.26424 |
| SPECTER2 | L2 tác giả | 0.78474 | 0.52308 | 0.60095 | 0.57414 | 1.28192 |

S23 chỉ cập nhật hai lớp trên cùng. S24 cũng thay tập giữ lại, chiều dài biểu diễn qua các lớp và loss, nên chênh lệch không thể quy hoàn toàn cho việc mở khóa các lớp.

### WP2 · Kiểm định độc lập

Mỗi fold mới ghép đúng hai fold S23 liền kề. Dự đoán 10-fold cũ có thể đã học từ nửa còn lại của cặp. Vì vậy, kiểm định nghiêm ngặt huấn luyện lại cả bảy họ mô hình S23 sau khi loại toàn bộ cặp. Các đặc trưng có nhãn dùng 5 fold bên trong, loại đồng thời nhóm kiểm định và nhóm đang mã hóa. Các phép kiểm tra đổi nhãn và tách nhóm trùng lặp được lưu cùng kết quả. Các hàng strict dùng cùng chính sách 328 bài với γ = 0,628. Tổ hợp kiểm định dùng trung bình logit có trọng số bằng nhau, không học từ nhãn của fold ngoài.

| Mô hình | AUC | ρ dương | Mean 298 | P10 | CalLL |
| --- | --- | --- | --- | --- | --- |
| clean10_dual | 0.78243 | 0.54818 | 0.59946 | 0.57194 | 1.20717 |
| clean10_unified | 0.78047 | 0.55017 | 0.60063 | 0.57390 | 1.20823 |
| author_dual | 0.76863 | 0.52358 | 0.59724 | 0.57076 | 1.23137 |
| author_unified | 0.76586 | 0.52524 | 0.59592 | 0.56917 | 1.23582 |
| paired_dual | 0.78491 | 0.54450 | 0.60111 | 0.57354 | 1.20386 |
| paired_unified | 0.78242 | 0.54338 | 0.59950 | 0.57285 | 1.20839 |
| paired_base | 0.78413 | 0.54488 | 0.60061 | 0.57355 | 1.20485 |
| S24_strict_clean | 0.81846 | 0.57485 | 0.61724 | 0.59178 | 1.15915 |
| author_base | 0.76753 | 0.52487 | 0.59692 | 0.57032 | 1.23243 |
| author_plus | 0.79441 | 0.54664 | 0.60673 | 0.58107 | 1.19995 |

L2 tách liên thông tác giả theo OpenAlex, sau đó dùng S2 hoặc tên chuẩn hóa khi thiếu định danh. Các hàng author chỉ gồm mô hình có dự đoán đúng các fold tác giả này. Không suy diễn L2 của cả tổ hợp lịch sử từ điểm đó.

### WP3 · Trộn muộn và chọn bài

Nguồn thứ nhất gồm hai đầu dự đoán sạch của S23. Nguồn thứ hai là các encoder S24 đạt cả hai ngưỡng. Nguồn thứ ba gồm năm encoder lịch sử, Dense, CatBoost ordinal, LightGBM định tuyến theo miền và TabICL. Đã chạy cả phương án có và không có TabICL Stage‑2. Nhánh trộn ít trọng số dùng S21 Stage‑1 + TabICL được tái tạo riêng, S23 mixed_dual, S23 clean_dual và nhóm encoder mới nếu đủ điều kiện. S16H có mô hình cây phần dư Stage‑2 nên chỉ được dùng đối chiếu. Không dùng đặc trưng rubric S22, LLM sinh nội dung, dịch vụ mạng hay nhãn test.

Dual dùng Caruana và logistic L2 cho p, hồi quy có điều chuẩn kết hợp tương quan thứ hạng và MSE cho g. Unified trộn đều Caruana và logistic đa lớp trong không gian logit. 50/50 lấy trung bình logit của hai nhánh. Late tìm trọng số lồi trong các phần huấn luyện. Các biến thể clean và mixed co kết quả về đầu S23 tương ứng theo cùng một tỷ lệ cho mọi bài. Hậu tố 20 nghĩa là 20%. Mức co clean là 10, 15, 20, 25 hoặc 30%. Mức co mixed là 25, 40, 55, 70 hoặc 80%. Sau thử nghiệm seed 42 không có tệp hợp lệ, chúng tôi mở rộng lưới trọng số chung và giữ nguyên các ngưỡng. F25 hoặc F50 là tỷ trọng 25% hoặc 50% của phép trộn đã thêm encoder mới, phần còn lại dùng mô hình đối chứng cùng kiến trúc. Sau đó trộn logit với S23 unified sạch (C15, C20, C25) hoặc mixed (M40, M50, M60) theo phần trăm ghi ở cuối. Các thử nghiệm này dùng cùng dự đoán kiểm định, nên kết quả lựa chọn có thể thiên lệch lạc quan.

Năm fold ngoài được giữ riêng trong khi huấn luyện tầng trộn. Dự đoán ngoài mẫu của năm fold trong dùng để hiệu chỉnh nhiệt độ và độ lệch lớp. Hiệu chỉnh Bayesian theo năm chỉ tác động LPNMR. Kiểm tra đổi nhãn áp dụng cho tầng trộn khi giữ nguyên dự đoán cơ sở. Các nguồn lịch sử được tạo trên những cách chia khác nhau và có thể đã học từ dòng khác trong fold ngoài. Vì vậy đây là **mixed-fold**, không phải đánh giá sạch của toàn bộ pipeline.

Δ OOF = 0.0. Δ ngoài LPNMR = 0.0. Tỷ trọng GBDT Stage‑2 lịch sử bằng 0. Cận trên tỷ trọng Stage‑2 của phương án chọn là 7.51%, đã tính phần gián tiếp của S23.

Xét 21,024 cấu hình, có 4,175 cấu hình đạt mọi điều kiện. Cực đại hóa Mean + 0,50 × P10 + 0,45 × AUC + 0,35 × ρ dương − 0,55 × CalLL. Điểm được chọn là 0.902500.

## 2. Kết quả và giới hạn

| Phiên | Public | AUC | ρ dương | Mean 298 | P10 | CalLL |
| --- | --- | --- | --- | --- | --- | --- |
| S13H | 0.66876 | 0.83286 | — | 0.62787 | 0.60230 | 1.12461 |
| S16H | 0.66810 | 0.83171 | 0.59717 | 0.63299 | 0.60814 | 1.12571 |
| S21P | 0.66732 | 0.83778 | 0.59735 | 0.62942 | 0.60445 | 1.11974 |
| S23 | 0.66842 | 0.82840 | 0.59974 | 0.62819 | 0.60304 | 1.13661 |
| S24 | — | 0.83522 | 0.60068 | 0.63068 | 0.60610 | 1.12240 |

Điểm lịch sử lấy từ hồ sơ dự án và xác nhận S23 của nhóm. Cách chia và chính sách giữ bài của các phiên khác nhau. Điểm S24 là ước lượng sau khi chọn trên cùng lưới CV. Chênh lệch nhỏ có thể đảo chiều trên 298 bài ẩn.

| Mô hình | AUC | ρ dương | Mean 298 | P10 | CalLL | Điểm | Đủ điều kiện |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dual · stage1 | 0.83746 | 0.60091 | 0.63344 | 0.60824 | 1.11807 | 0.90980 | Không |
| Dual · stage1 · F50M60 | 0.83410 | 0.60232 | 0.62944 | 0.60459 | 1.12366 | 0.89988 | Có |
| Unified · stage1 | 0.83849 | 0.59830 | 0.63344 | 0.60905 | 1.11825 | 0.90966 | Không |
| Unified · stage1 · F25M50 | 0.83522 | 0.60068 | 0.63068 | 0.60610 | 1.12240 | 0.90250 | Có |
| Late · anchors | 0.83717 | 0.59812 | 0.63202 | 0.60738 | 1.12027 | 0.90563 | Không |
| 50/50 · stage1 | 0.83833 | 0.60094 | 0.63373 | 0.60939 | 1.11673 | 0.91180 | Không |
| 50/50 · stage1 · F25C20 | 0.83489 | 0.60055 | 0.62995 | 0.60576 | 1.12198 | 0.90164 | Có |

Mỗi họ có một dòng tốt nhất theo mục tiêu và thêm dòng tốt nhất hợp lệ nếu khác. Lưới đầy đủ có cả các cấu hình bị loại.

Ở bốn dòng cực đại chưa áp điều kiện, ID 751 lần lượt đứng hạng 60, 61, 62 và 60 theo thứ tự Dual, Unified, Late và 50/50. Cả bốn đều vượt giới hạn 58. Unified và Late còn có tương quan trên nhóm dương thấp hơn S23. Không điều chỉnh thủ công hạng của bài nào.

| Mô hình | AUC | ρ dương | Mean 298 | P10 | CalLL |
| --- | --- | --- | --- | --- | --- |
| 50/50 · stage1 | 0.83833 | 0.60094 | 0.63373 | 0.60939 | 1.11673 |
| 50/50 · tab2 | 0.83827 | 0.60060 | 0.63341 | 0.60900 | 1.11726 |
| Unified · stage1 | 0.83849 | 0.59830 | 0.63344 | 0.60905 | 1.11825 |
| Unified · tab2 | 0.83842 | 0.59767 | 0.63354 | 0.60929 | 1.11888 |
| Dual · stage1 | 0.83746 | 0.60091 | 0.63344 | 0.60824 | 1.11807 |
| Dual · tab2 | 0.83745 | 0.60123 | 0.63313 | 0.60822 | 1.11809 |

![Kết quả huấn luyện và kiểm định các nguồn](figures/fig1_session24_final_3world_fusion_and_llrd.png)

| Mô hình | AUC | ρ dương | Mean 298 | P10 | CalLL |
| --- | --- | --- | --- | --- | --- |
| Đối chứng không thêm encoder S24 | 0.83558 | 0.60007 | 0.63122 | 0.60668 | 1.12159 |
| Tổ hợp cuối | 0.83522 | 0.60068 | 0.63068 | 0.60610 | 1.12240 |

Điểm tổng hợp của đối chứng là 0.903717, chênh lệch so với tệp khóa là +0.001217. Đối chứng nằm ngoài lưới chọn ba nguồn. Kết quả này chưa cho thấy việc thêm encoder mới cải thiện điểm tổng hợp. F25M50 trộn logit của Unified có encoder mới (12,5%), Unified đối chứng (37,5%) và S23 mixed_unified (50%).

## 3. Sai số và vùng biên

Độ bất đồng σ là độ lệch chuẩn tổng thể của p từ LightGBM 2, XGBoost 2, CatBoost 1, Kernel 2, MLP 2, TabICL 2 và kernel tương phản. Tính riêng 1.781 giá trị ngoài mẫu và 596 giá trị test. Bất đồng giữa mô hình không đo được toàn bộ bất định của nhãn.

Với p trong [0,48, 0,65], trung vị σ là 0.05866. Nhóm thấp có 145 bài, tỷ lệ dương 55.17%. Nhóm cao có 145 bài, tỷ lệ dương 58.62%.

Quy tắc chọn là U = μ + γ × (p đã điều chỉnh − λσ). Lưới dùng γ ∈ {0, 0,35, 0,628, 0,80}, λ ∈ {0, 0,10, 0,20}, α ∈ {0, 0,15, 0,25} và k từ 325 đến 332. α điều chỉnh logit theo chênh lệch tỷ lệ dương từng hội nghị, dùng tỷ lệ của phần train tương ứng. Các bài được chọn luôn xếp theo 10μ gốc.

Phương án cuối dùng γ = 0.35, λ = 0.0, α = 0.0, k = 332. Ngưỡng U là 0.447343.

| λ | Mean cố định | P10 cố định | Mean tối ưu lại | P10 tối ưu lại | γ mới | α mới | k mới |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.00000 | 0.63068 | 0.60610 | 0.63068 | 0.60610 | 0.35000 | 0.00000 | 332 |
| 0.10000 | 0.63068 | 0.60604 | 0.63079 | 0.60583 | 0.00000 | 0.00000 | 332 |
| 0.20000 | 0.63064 | 0.60600 | 0.63079 | 0.60583 | 0.00000 | 0.00000 | 332 |

Bảng so sánh giữ cố định các tham số còn lại và thử tối ưu lại trong cùng mô hình. Không áp dụng phạt chỉ vì kỳ vọng nó sẽ có lợi.

### Trường hợp nhầm lẫn trên train

| Loại | ID | Nhãn | p | σ | Tiêu đề |
| --- | --- | --- | --- | --- | --- |
| FP | 1146 | 1 | 0.97653 | 0.01987 | iCon: A Diagrammatic Theorem Prover for Ontologies. |
| FP | 1763 | 1 | 0.95937 | 0.02213 | PAYNT: A Tool for Inductive Synthesis of Probabilistic Programs. |
| FP | 2609 | 1 | 0.95934 | 0.06058 | Symbolic Time and Space Tradeoffs for Probabilistic Verification. |
| FP | 1096 | 1 | 0.95395 | 0.03345 | Combining the Causal Judgments of Experts with Possibly Different Focus Areas. |
| FP | 1091 | 1 | 0.95105 | 0.03255 | ExactLearner: A Tool for Exact Learning of EL Ontologies. |
| FN | 1926 | 4 | 0.32215 | 0.06358 | The Move Prover. |
| FN | 1580 | 4 | 0.33411 | 0.04384 | Towards Benchmarking of Solidity Verification Tools. |
| FN | 2731 | 4 | 0.33651 | 0.07278 | Extended Kripke lemma and decidability for hypersequent substructural logics. |
| FN | 2521 | 4 | 0.35177 | 0.03574 | Curry and Howard Meet Borel. |
| FN | 1041 | 4 | 0.36958 | 0.07174 | Intelligent Clustering as a Means to Improve K-means Based Horizontal Attacks. |

### Trường hợp sát ngưỡng và sáu bài được đánh dấu từ S22

Các hàng này chỉ có dự đoán. Không gán nhãn đúng sai và không sửa điểm theo ID.

| ID | Hội nghị | p | g | σ | U − ngưỡng | Hạng |
| --- | --- | --- | --- | --- | --- | --- |
| 3005 | lics | 0.58519 | 0.41444 | 0.07617 | 0.00000 | 330 |
| 2524 | lics | 0.59198 | 0.40556 | 0.04343 | -0.00007 | — |
| 2437 | lics | 0.60224 | 0.39374 | 0.06824 | 0.00057 | 332 |
| 912 | kr | 0.57750 | 0.42133 | 0.04821 | -0.00190 | — |
| 1178 | kr | 0.55156 | 0.46529 | 0.05309 | 0.00233 | 314 |
| 1586 | cav | 0.58809 | 0.41625 | 0.03032 | 0.00328 | 328 |
| 2409 | lics | 0.59005 | 0.40236 | 0.05614 | -0.00341 | — |
| 3008 | lics | 0.59467 | 0.39619 | 0.05314 | -0.00361 | — |
| 2847 | lics | 0.58684 | 0.42227 | 0.03221 | 0.00586 | 326 |
| 2900 | lics | 0.56886 | 0.42522 | 0.06400 | -0.00635 | — |
| 1964 | cav | 0.58754 | 0.42239 | 0.02301 | 0.00647 | 325 |
| 2205 | cav | 0.61745 | 0.39981 | 0.05553 | 0.01563 | 327 |
| 1791 | cav | 0.61309 | 0.39718 | 0.04219 | 0.01075 | 329 |
| 2305 | lics | 0.61859 | 0.38900 | 0.03896 | 0.00980 | 331 |
| 2161 | cav | 0.62158 | 0.43649 | 0.06380 | 0.04152 | 299 |

## 4. Tệp nộp và hai lựa chọn Private

Đủ 596 ID theo đúng mẫu, mọi điểm không âm và hữu hạn, 16/16 tiêu đề đầu mục bằng 0. ID 1372 hạng 141, ID 1626 hạng 5.

| Hội nghị | Giữ | Tổng | Tỷ lệ |
| --- | --- | --- | --- |
| cav | 103 | 221 | 46.61% |
| kr | 118 | 151 | 78.15% |
| lics | 76 | 187 | 40.64% |
| lpnmr | 35 | 37 | 94.59% |

| ID | Hội nghị | S23 | S24 | Tăng hạng |
| --- | --- | --- | --- | --- |
| 1648 | cav | 7 | 9 | -2 |
| 1627 | cav | 20 | 14 | 6 |
| 1925 | cav | 43 | 44 | -1 |
| 1747 | cav | 54 | 41 | 13 |
| 1710 | cav | 30 | 24 | 6 |
| 1837 | cav | 47 | 37 | 10 |
| 751 | kr | 53 | 58 | -5 |

ID 751 thuộc KR. Bảy ID chỉ là kiểm tra sau xếp hạng. Toàn bộ mô hình bị loại nếu một trong bảy hạng vượt 58.

| Đối chiếu | ρ toàn bộ | ρ cùng giữ | Cùng giữ | Thêm | Bỏ | Khác biệt |
| --- | --- | --- | --- | --- | --- | --- |
| S23 | 0.98892 | 0.99517 | 324 | 8 | 8 | 16 |
| S16H | 0.97264 | 0.98665 | 313 | 19 | 14 | 33 |
| S13H | 0.97569 | 0.98097 | 315 | 17 | 10 | 27 |

**Đánh dấu S24 và S16H (0.66810).** Trong hai tệp thuần không dùng mô hình sinh đã chấm, S16H cho độ khác biệt tập giữ lớn hơn hoặc ít tương quan hơn khi bằng nhau. Đây là cách đa dạng hóa rủi ro ở vùng biên, không bảo đảm điểm Private cao nhất. S13H dùng mô hình sinh nên chỉ làm mốc lịch sử. Các hệ số toàn bộ dùng hạng trung bình cho các điểm 0 đồng hạng.

![Tiến trình, hạng theo dõi và đa dạng hai lựa chọn](figures/fig2_session24_24session_progression_and_private_lb.png)

## 5. Tái lập ngoại tuyến

Chạy tại thư mục gốc với môi trường đã cài theo uv.lock. Chế độ evaluate tính lại tập giữ và thứ tự từ xác suất đã lưu, kiểm tra hợp đồng dữ liệu và đối chiếu SHA-256. Không cần chạy huấn luyện.

```powershell
$env:HF_HUB_OFFLINE="1"
$env:GEMINI_API_KEY=""
$env:OPENAI_API_KEY=""
uv run --offline --no-sync python main.py --mode evaluate --config configs/session24_last_dance.yaml --profile laptop --seed 42
```

Bản S23 đã khóa có SHA-256 `2181ccd4cb25614bcc03bd6b170cdaa0c8f625aac111e6c8515d12b6f2efcf17`. Đã xác nhận trùng từng byte trên CPU ngoại tuyến.

[Tóm tắt](../artifacts/session24_last_dance/ensemble_summary_s24.json) · [Dự đoán](../artifacts/session24_last_dance/oof_and_test_predictions_s24.npz) · [Lưới](../artifacts/session24_last_dance/grid_s24.csv) · [Bảng kiểm định](tables/session24_last_dance_final_audit.xlsx) · [Kiểm thử](../tests/test_session24_last_dance_final.py)

Kết quả kiểm thử toàn dự án gồm 149 đạt, 4 bỏ qua, 0 lỗi và 16 cảnh báo trong 3.069,21 giây với `uv run pytest -v` trên bản sao cô lập để tránh ghi đè tệp nộp. Một kiểm thử cần tệp hedge, ba kiểm thử cần bộ nhớ đệm lịch sử đã loại bỏ. Sau khi hoàn tất hai fold tác giả cuối, cả 6 kiểm thử S24 đều đạt tại thư mục gốc trong 49,46 giây.

## [REPORT_TODO_DEC22] · Hạn LMS 22/12/2026

- [ ] Điền [CẦN ĐIỀN tên nhóm Kaggle], họ tên, MSSV, đóng góp từng thành viên, mã và giờ nộp hai tệp đã chọn, điểm Public S24, điểm Private và hạng cuối. Ghi rõ ngày khóa Kaggle 15/12.

- [ ] Cập nhật tiêu đề, phụ đề, tóm tắt, mục 7Q về S23, 7R về S24 và mục 8 về tái lập trong REPORT.md. Soát bảy tiêu chí của [Rules.txt](../docs/specs/Rules.txt), bốn phương pháp CO3029 và các thử nghiệm thất bại.

- [ ] Ghép [SESSION23.md](SESSION23.md), báo cáo này, hai hình 300 DPI, bảng Excel năm trang, lưới, NPZ, JSON, mã băm CSV khóa và kết quả kiểm thử. Nêu rõ giới hạn của mixed-fold và L2.

- [ ] Điền [CẦN ĐIỀN URL GitHub] và mã commit nguồn lấy từ `git rev-parse HEAD`. Kiểm tra mã, uv.lock, cấu hình, dữ liệu được phép chia sẻ và hai tệp tái lập từ bản clone sạch. Mời tuvn@hcmut.edu.vn nếu kho riêng tư.

- [ ] Dựng lại REPORT.pdf từ REPORT.md, kiểm tra ảnh, bảng, phông chữ, liên kết và mã băm. Đẩy bản báo cáo lên GitHub và nộp LMS trước hạn 22/12/2026.
