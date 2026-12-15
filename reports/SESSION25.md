# Session 25 · Last Dance 3

**C_specter** giữ 332/596. [Tệp nộp](../submissions/submission.csv) và [bản khóa](../submissions/archive/session25_ld3_final.csv) có SHA-256 `6300bc1bc0a7a1c9a658aef3f6fcac2e1f4fa719272481e0c98531ca8576c140`. Điểm Public LD3 chưa có.

S24 đạt 0,66528, giảm 0,00314 so với S23. Chỉ từ điểm tổng hợp chưa thể kết luận bài nào làm thay đổi điểm. Không dùng điểm Public làm nhãn hoặc chỉnh riêng ID.

| Phiên | AUC | CondRho | Mean298 | P10 | CalLL |
| --- | --- | --- | --- | --- | --- |
| S23 mixed_unified | 0.828403 | 0.599739 | 0.628191 | 0.603040 | 1.136613 |
| S24 F25M50 | 0.835221 | 0.600685 | 0.630679 | 0.606100 | 1.122396 |
| S25 C_specter | 0.836995 | 0.603882 | 0.631377 | 0.606797 | 1.115496 |

## 1. Encoder khoa học

Dùng nguyên rich_v4_s23 và năm cặp fold liền kề của S23. Kiểm tra nhóm trùng lặp, đổi nhãn rồi so thẻ. L2_true tách thành phần liên thông tác giả. Mở toàn bộ lớp, AdamW giảm theo lớp 0,92, bf16, 512 token, bốn epoch, dropout năm lần và trung bình hai checkpoint có loss train thấp nhất. Loss gồm 50% CE tích lũy trên bốn ngưỡng thứ bậc, 30% BCE và 20% Huber trên nhóm dương.

SPECTER2 và SciBERT dùng batch 16, LR 2,5e-5. BGE-large dùng batch 8 tích lũy hai lần, LR 1,5e-5. LR đầu dự đoán 1,5e-4. Pilot dùng AUC đầu nhị phân thô. Chỉ ứng viên tốt nhất từ 0,790 trở lên chạy tiếp. Ngưỡng toàn bộ ứng viên phụ là AUC ≥ 0,795, CondRho ≥ 0,540 và CalLL ≤ 1,22.

| Encoder | AUC fold 0 | GiB | Giây | Quyết định |
| --- | --- | --- | --- | --- |
| specter | 0.797296 | 4.640000 | 1330 | admitted |
| scibert | 0.791404 | 4.640000 | 565 | admitted |
| bge | 0.767800 | 9.740000 | 171 | below pilot threshold |

| Encoder | AUC | CondRho | Mean298 | P10 | CalLL |
| --- | --- | --- | --- | --- | --- |
| specter 42 | 0.810628 | 0.564570 | 0.615628 | 0.590435 | 1.197374 |
| specter 1042 | 0.815567 | 0.559259 | 0.624384 | 0.598961 | 1.191090 |
| specter 2042 | 0.811148 | 0.559240 | 0.617880 | 0.593238 | 1.190695 |
| specter thô | 0.816681 | 0.569562 | 0.621334 | 0.595896 | 1.243973 |
| specter tổng hợp | 0.816955 | 0.568135 | 0.621036 | 0.595810 | 1.177778 |
| specter L2 tác giả | 0.794486 | 0.539737 | 0.610203 | 0.584087 | 1.218202 |
| scibert 42 | 0.801541 | 0.542626 | 0.613634 | 0.586262 | 1.202452 |
| scibert thô | 0.802499 | 0.537741 | 0.610413 | 0.583601 | 1.248389 |
| scibert tổng hợp | 0.801541 | 0.542626 | 0.613634 | 0.586262 | 1.202452 |
| scibert L2 tác giả | 0.776007 | 0.488419 | 0.595840 | 0.568898 | 1.251215 |
| S24 focal | 0.804248 | 0.547885 | 0.613154 | 0.587138 | 1.264244 |
| 75% mới + 25% focal | 0.815519 | 0.568559 | 0.619891 | 0.594402 | 1.181322 |

| Phương án khoa học | AUC | CondRho | Mean298 | P10 | CalLL |
| --- | --- | --- | --- | --- | --- |
| specter_only | 0.816955 | 0.568135 | 0.621036 | 0.595810 | 1.177778 |
| seed_weighted | 0.816693 | 0.569703 | 0.621189 | 0.595864 | 1.173620 |
| equal_backbones | 0.814815 | 0.565952 | 0.620762 | 0.594914 | 1.176152 |

Sau khi cả hai backbone vượt ngưỡng, so sánh trộn đều từng backbone với trộn logit theo số seed. Chọn 75% SPECTER2 và 25% SciBERT theo điểm tổng hợp paired. Ở L2 mỗi backbone có một seed nên dùng tỷ lệ 50/50. AUC pilot là xác suất nhị phân thô, các ngưỡng 5F áp dụng sau bước giải mã chung.

Kết quả thô giữ xác suất nhị phân và gain từ hai đầu riêng. Sau khi khảo sát seed 42 với nhiệt độ 1 đến 2, chọn 1,5 cho logits nhị phân và thứ bậc. Lấy trung bình đều hai ước lượng p và hai ước lượng gain rồi điều chỉnh phân phối lớp dương để khớp kỳ vọng. Cố định cách giải mã này cho các seed còn lại và L2. Điểm seed 42 có ảnh hưởng từ lựa chọn này.

Tương quan p giữa nhánh mới và S24 focal là 0.95867. Quyết định theo điểm tổng hợp paired là loại S24 focal. Không dùng S24 focal CE, mô hình sinh nội dung hoặc API.

## 2. Kiểm định sạch và kiểm định tác giả

| Giao thức | Thành phần | AUC | CondRho | Mean298 | P10 | CalLL |
| --- | --- | --- | --- | --- | --- | --- |
| paired | base | 0.784126 | 0.544882 | 0.600608 | 0.573553 | 1.204848 |
| paired | new | 0.816693 | 0.569703 | 0.621189 | 0.595864 | 1.173620 |
| paired | AB_C | 0.816789 | 0.583116 | 0.621121 | 0.596088 | 1.156814 |
| paired | C_specter | 0.818289 | 0.585373 | 0.622313 | 0.597066 | 1.153719 |
| paired | C12 | 0.817993 | 0.583434 | 0.622407 | 0.597302 | 1.155601 |
| paired | C12_low | 0.815700 | 0.581893 | 0.620118 | 0.594714 | 1.158405 |
| paired | C12_high | 0.818792 | 0.583123 | 0.623769 | 0.598304 | 1.155203 |
| paired | D | 0.809236 | 0.574902 | 0.617187 | 0.591705 | 1.167911 |
| paired | D12 | 0.810245 | 0.576292 | 0.617569 | 0.592270 | 1.166386 |
| author | base | 0.767529 | 0.524874 | 0.596920 | 0.570320 | 1.232426 |
| author | new | 0.792094 | 0.529549 | 0.607228 | 0.580875 | 1.218301 |
| author | AB_C | 0.792621 | 0.548410 | 0.612075 | 0.586390 | 1.202353 |
| author | C_specter | 0.797654 | 0.559891 | 0.614043 | 0.589026 | 1.191779 |
| author | C12 | 0.793742 | 0.548390 | 0.612058 | 0.586352 | 1.201890 |
| author | C12_low | 0.791515 | 0.548353 | 0.611670 | 0.585990 | 1.203156 |
| author | C12_high | 0.794654 | 0.547126 | 0.612079 | 0.586109 | 1.202109 |
| author | D | 0.786035 | 0.544934 | 0.607830 | 0.581399 | 1.208763 |
| author | D12 | 0.786834 | 0.545652 | 0.608336 | 0.582663 | 1.207826 |

base gồm hai đầu S23 đã huấn luyện lại theo cặp hoặc tách tác giả. new là nhánh mới. Các hàng còn lại chỉ đo phần có dự đoán đúng cách chia. AB_C trộn đều logit khoa học và base, C12 dùng tỷ lệ 15/12, D dùng 15/35 sau khi bỏ các thành phần lịch sử và giả định ba nhánh ngang nhau. Không gán điểm của các phép chiếu này cho toàn bộ mô hình. Mọi hàng dùng k = 328 và γ = 0,628.

C12_low và C12_high dùng tỷ lệ 10/12 và 20/12. D12 dùng 15/32. C_nested chỉ có phép chiếu chung AB_C vì trọng số học từ mixed CV không thể dùng để báo điểm sạch.

## 3. Trộn muộn trên nhiều cách chia fold

Trên từng fold ngoài, năm fold trong tạo dự đoán để hiệu chỉnh nhiệt độ và độ lệch từng lớp. Không dùng nhãn fold ngoài. Đổi nhãn fold ngoài cho chênh lệch 0 khi cố định các dự đoán nguồn. Hiệu chỉnh Bayesian theo năm chỉ áp dụng cho LPNMR, chênh lệch ngoài LPNMR bằng 0. Các mô hình lịch sử có thể đã thấy dòng khác của fold ngoài. Đây là mixed CV.

A và B lần lượt xét 816 và 42 bộ trọng số bước 0,05 cho bốn nguồn gồm khoa học, năm encoder cũ, Clean10 và bốn mô hình bảng tầng một có TabICL. Hai nhóm lịch sử dùng trọng số softmax của 40 AUC + 18 CondRho − 16 CalLL trên phần huấn luyện. Clean10 trộn đều hai đầu sạch S23. B bỏ nhóm bảng. Mỗi bộ trọng số được chọn trên phần huấn luyện theo 0,45 AUC + 0,35 CondRho − 0,55 CalLL. Đánh giá đầu năm lớp và trung bình logit 50/50 với đầu kép.

C và C12 chạy Caruana + logistic L2 và đầu kép trên chín nguồn lịch sử cùng giao thức 5×5. Chỉ ba trọng số nối các cách chia theo thứ tự khoa học, 5×5, Clean10. C4 chạy hai đầu trên bốn nguồn đã hiệu chỉnh. C_direct tái hiện phép ghép trực tiếp S24 sau khi bỏ CE, dành riêng cho đối chiếu. Trọng số C4 và C_direct là trung bình hệ số chuẩn hóa của các đầu, có dự trữ 15% Clean10.

D chọn ba tỷ trọng C, S23 mixed_dual, S16H trong fold huấn luyện. D_reference dùng đúng S16H gốc với hai GBDT phần dư v8 và v9 nên không đủ điều kiện nộp. D huấn luyện lại cùng stack Hedge sau khi loại hai nguồn đó. Không dùng S16 Primary. Sàn Clean10 ở D bằng 0,15 wC + 0,20 wS23.

Sau khi C12 chỉ vượt ngưỡng Mean ở hai chính sách trong lượt đầu với SPECTER2, đã thử thêm C12_low và C12_high với 10% và 20% khoa học. C_nested chọn tỷ trọng khoa học từ 10 đến 25% và Clean10 từ 12, 15, 20% trong fold huấn luyện rồi hiệu chỉnh bằng dự đoán nội bộ. D12 dùng C12 thay C và áp sàn 0,12 wC12 + 0,20 wS23 ≥ 0,12. Việc thử thêm cấu hình trên cùng CV có thể làm kết quả lạc quan.

D_nested dùng C_nested làm đầu vào thứ nhất với cùng cận dưới như D12. Các hàng có hậu tố reference đều chứa S16H nguyên bản, chỉ phục vụ đối chiếu. Bảng hiện cấu hình tốt nhất hợp lệ trong mỗi nhánh, hoặc cấu hình đạt điểm cao nhất qua kiểm tra tệp nếu có và ghi rõ khi bị loại.

C_specter lặp lại C_nested chỉ với ba seed SPECTER2 trong nhánh khoa học. Trong bảng kiểm định sạch, hàng C_specter trộn đều logit SPECTER2 với base theo đúng cách chia. Đây là đối chứng về khả năng bổ sung thông tin của SciBERT sau khi mô hình này đã vượt ngưỡng riêng.

| Nhánh | AUC | CondRho | Mean298 | P10 | CalLL | Tỷ trọng trung bình | Sàn Clean10 | Đủ điều kiện |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A_unified | 0.830528 | 0.600900 | 0.628790 | 0.604524 | 1.124982 | 24.0% / 47.0% / 15.0% / 14.0% | 0.150000 | Loại |
| A | 0.830503 | 0.601515 | 0.628954 | 0.603694 | 1.124473 | 24.0% / 47.0% / 15.0% / 14.0% | 0.150000 | Loại |
| B_unified | 0.828443 | 0.603228 | 0.628512 | 0.603692 | 1.127742 | 27.0% / 58.0% / 15.0% / 0.0% | 0.150000 | Loại |
| B | 0.828366 | 0.603377 | 0.628516 | 0.603761 | 1.127075 | 27.0% / 58.0% / 15.0% / 0.0% | 0.150000 | Loại |
| C_direct | 0.835987 | 0.602091 | 0.631083 | 0.606333 | 1.119116 | 12.6% / 42.1% / 20.4% / 25.0% | 0.150000 | Loại |
| C4 | 0.832094 | 0.601875 | 0.628450 | 0.603646 | 1.122701 | 19.0% / 38.5% / 22.2% / 20.4% | 0.150000 | Loại |
| C_nested | 0.836723 | 0.602947 | 0.630885 | 0.606260 | 1.116497 | 22.0% / 66.0% / 12.0% | 0.120000 | Đạt |
| C12_low | 0.836438 | 0.602078 | 0.630116 | 0.605334 | 1.118460 | 10.0% / 78.0% / 12.0% | 0.120000 | Loại |
| C12_high | 0.836613 | 0.603659 | 0.630681 | 0.605904 | 1.117897 | 20.0% / 68.0% / 12.0% | 0.120000 | Đạt |
| C12 | 0.836513 | 0.602942 | 0.630284 | 0.605838 | 1.118001 | 15.0% / 73.0% / 12.0% | 0.120000 | Loại |
| C | 0.835986 | 0.602848 | 0.629981 | 0.605723 | 1.118912 | 15.0% / 70.0% / 15.0% | 0.150000 | Loại |
| D | 0.835541 | 0.602517 | 0.630066 | 0.605667 | 1.117711 | 70.0% / 10.0% / 20.0% | 0.120000 | Loại |
| D_reference | 0.835463 | 0.602266 | 0.630117 | 0.605322 | 1.117872 | 72.0% / 9.0% / 19.0% | 0.122500 | Loại |
| D12 | 0.835587 | 0.601962 | 0.629820 | 0.605499 | 1.117837 | 74.0% / 16.0% / 10.0% | 0.120000 | Loại |
| D_nested | 0.835594 | 0.602921 | 0.629831 | 0.605074 | 1.117350 | 64.0% / 22.0% / 14.0% | 0.120000 | Loại |
| D_nested_reference | 0.835731 | 0.602795 | 0.629900 | 0.605346 | 1.117162 | 67.0% / 20.0% / 13.0% | 0.120000 | Loại |
| C_specter | 0.836995 | 0.603882 | 0.631377 | 0.606797 | 1.115496 | 24.0% / 64.0% / 12.0% | 0.120000 | Đạt |
| C_specter no_s25_ft | 0.835629 | 0.600217 | 0.630450 | 0.605666 | 1.120149 | — | — | Đối chứng |

| Fold | Nhánh chọn | Trọng số theo thứ tự trên | Trọng số 5 encoder của A/B |
| --- | --- | --- | --- |
| 0 | C_specter | 25.0% / 63.0% / 12.0% | 38.5% / 34.1% / 8.7% / 12.6% / 6.0% |
| 1 | C_specter | 25.0% / 63.0% / 12.0% | 35.5% / 36.6% / 6.0% / 16.9% / 5.1% |
| 2 | C_specter | 25.0% / 63.0% / 12.0% | 35.1% / 25.0% / 11.3% / 21.6% / 7.0% |
| 3 | C_specter | 20.0% / 68.0% / 12.0% | 40.6% / 36.3% / 5.7% / 12.6% / 4.9% |
| 4 | C_specter | 25.0% / 63.0% / 12.0% | 31.6% / 29.5% / 10.4% / 17.7% / 10.8% |

Thứ tự năm encoder là `ft_bge_large_v5_compact_swa`, `ft_bge_large_v3`, `ft_cross_encoder_persona_bge_v5`, `ft_ce_pair_persona_bgem3_v11_v4_3seed`, `ft_ce_rag_exemplar_bgem3_v12`. Nhóm bảng gồm `dense_v2_ord_compact`, `catboost_v5_ordinal_deepv3`, `lgbm_v12_domain_routed_tabular`, `tabicl_v2_pure_dm_v12`.

Chọn theo Mean + 0,50 P10 + 0,45 AUC + 0,35 CondRho − 0,55 CalLL. C_specter tăng 0.005949 điểm tổng hợp và 0.000927 Mean298 so với no_s25_ft ở cùng chính sách. no_s25_ft bỏ hẳn nhánh khoa học. Với C_specter, no_specter và no_s25_ft trùng nhau.

## 4. Biên và thứ hạng

Mỗi nhánh thử 64 chính sách trên 1.000 mẫu 596 bài, mỗi mẫu chia thành hai nửa 298 bài. γ ∈ {0, 0,35, 0,628, 0,80}, α ∈ {0, 0,15}, k từ 325 đến 332. Chọn theo μ + γp đã điều chỉnh, xếp hạng bằng 10μ gốc. Phương án chọn γ = 0.8, α = 0.0, k = 332. Các mẫu dùng lại bài nên chênh lệch nhỏ có thể đảo chiều.

Hạng theo thứ tự 1648, 1627, 1710, 1747, 1837, 1925, 751. Sáu bài CAV phải trong top 55 và 751 thuộc KR phải trong top 65. Hai cột đồng thuận liệt kê các ID được giữ khi cả hai mốc đều bỏ và ngược lại. Chỉ dùng để chẩn đoán.

| Nhánh | k | Δ S23 | Δ S16H | broke_both_drop | broke_both_keep | Hạng | Δ LD3 | ρ LD3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A_unified | 332 | 34 | 33 | 1989, 2102, 1534, 2437, 2205, 885, 2397, 1629, 1723 | 828, 1135, 2676, 2430 | 8/12/19/30/29/39/62 | 14 | 0.989707 |
| A | 331 | 35 | 32 | 1989, 1534, 2437, 2205, 885, 2397, 1629 | 2898, 828, 2947, 1135, 2471, 2430 | 8/12/19/33/30/39/62 | 17 | 0.988248 |
| B_unified | 332 | 36 | 35 | 1989, 2102, 1534, 2734, 2437, 2205, 885, 2397, 1629, 1723 | 2898, 1349, 828, 1135, 2430 | 7/16/20/42/37/35/64 | 20 | 0.983394 |
| B | 332 | 34 | 33 | 1989, 1534, 2734, 2437, 2205, 885, 2397, 1629, 1723 | 2898, 1349, 1135, 2430 | 7/18/20/42/37/35/66 | 22 | 0.982334 |
| C_direct | 326 | 36 | 31 | 1989, 1534, 2437, 2205, 2305, 1723 | 2796, 828, 2144, 2848, 1988, 2676, 2430 | 9/11/16/27/28/36/60 | 10 | 0.992620 |
| C4 | 331 | 45 | 36 | 1989, 2102, 1534, 2017, 2437, 1859, 2205, 885, 2305, 1629, 1723 | 2796, 828, 2947, 2471, 1988, 2676, 2933, 2052, 2430 | 9/11/18/27/28/38/60 | 13 | 0.989461 |
| C_nested | 332 | 32 | 29 | 1989, 1534, 2437, 2205, 2305, 1723 | 2796, 1988, 2676, 2430 | 8/12/18/26/29/37/62 | 6 | 0.995682 |
| C12_low | 331 | 35 | 26 | 1989, 1534, 2437, 2205, 2305, 2153, 1723 | 2796, 1988, 2430 | 9/12/17/30/28/40/60 | 13 | 0.990144 |
| C12_high | 325 | 33 | 32 | 1989, 1534, 2437, 2205, 2305, 1723 | 2898, 2796, 828, 1988, 2676, 2430 | 9/12/18/28/31/39/62 | 7 | 0.995068 |
| C12 | 330 | 32 | 29 | 1989, 1534, 2437, 2205, 2305, 1723 | 2796, 1988, 2676, 2430 | 9/12/17/30/29/40/61 | 8 | 0.994011 |
| C | 330 | 32 | 29 | 1989, 1534, 2437, 2205, 2305, 1723 | 2796, 1988, 2676, 2430 | 9/12/18/30/29/38/60 | 8 | 0.994034 |
| D | 331 | 33 | 26 | 1989, 1534, 2437, 2205, 2305, 1723 | 2796, 1988, 2430 | 9/11/17/29/27/39/61 | 9 | 0.992797 |
| D_reference | 332 | 32 | 27 | 1989, 1534, 2437, 2205, 2305, 1723 | 2796, 1988, 2430 | 9/11/17/29/27/39/60 | 10 | 0.992253 |
| D12 | 330 | 30 | 29 | 1989, 1534, 2437, 2205, 2305, 1723 | 2796, 1988, 2430 | 9/12/17/33/30/39/60 | 8 | 0.993667 |
| D_nested | 331 | 27 | 28 | 1989, 2437, 2205, 2305, 1723 | 2796, 2430 | 9/12/17/33/31/39/61 | 11 | 0.991962 |
| D_nested_reference | 331 | 27 | 28 | 1989, 2437, 2205, 2305, 1723 | 2796, 2430 | 9/12/17/33/30/39/61 | 11 | 0.992090 |
| C_specter | 332 | 38 | 31 | 1989, 2102, 1534, 2437, 2205, 885, 2305, 1723 | 2898, 2796, 828, 1988, 2676, 2430 | 8/12/18/26/27/38/62 | 0 | 1.000000 |

Giữ {'cav': 105, 'kr': 120, 'lics': 71, 'lpnmr': 36}. 16/16 tiêu đề bằng 0. ID 1372 hạng 167, 1626 hạng 4.

### Định hướng LD4

Nếu LD3 đạt từ mốc S23 (0,66842), ưu tiên C_nested có SciBERT cho thử nghiệm kế tiếp. Nhánh này khác sáu quyết định giữ bài và vượt các ngưỡng. Nếu LD3 dưới S23, đặc biệt từ 0,66528 trở xuống, ưu tiên nghiên cứu D_nested đã loại hai GBDT phần dư. D_nested khác 11 quyết định giữ bài và giảm bất đồng với hai mốc lịch sử, nhưng Mean298 còn dưới ngưỡng. Phương án dự phòng hiện đủ điều kiện là C12_high với 325 bài. B khác 22 quyết định nhưng ID 751 hạng 66 và AUC thấp. Không dùng nhãn suy đoán từ Public để sửa từng bài.

## 5. Tái lập CPU

[Cấu hình](../configs/session25_ld3.yaml) · [Mã nguồn](../src/session25/) · [Dự đoán](../artifacts/session25_ld3/oof_and_test_predictions_s25.npz) · [Tóm tắt](../artifacts/session25_ld3/ensemble_summary_s25.json) · [Lưới](../artifacts/session25_ld3/grid.csv) · [Kiểm thử](../tests/test_session25_ld3.py)

Tái lập dùng Python 3.12, uv.lock, mẫu ID, ba bản khóa S16H, S23, S24 và các tệp S25. Huấn luyện lại cần thêm thẻ và metadata S23, phân hoạch, bảng dự đoán S24, cache mô hình S16 và trọng số Hugging Face cục bộ.

```powershell
$env:HF_HUB_OFFLINE="1"
$env:CUDA_VISIBLE_DEVICES="-1"
$env:GEMINI_API_KEY=""
$env:GOOGLE_API_KEY=""
$env:OPENAI_API_KEY=""
uv run --offline --no-sync python main.py --mode evaluate --config configs/session25_ld3.yaml --profile laptop --seed 42
if ($LASTEXITCODE) { throw "S25 replay failed" }
Get-FileHash submissions/submission.csv -Algorithm SHA256
```

Tái lập CPU ngoại tuyến trùng từng byte. Lệnh `uv run pytest -v tests/test_session25_ld3.py` đạt 6/6 trong 214,22 giây. Kiểm thử chặn kết nối mạng, tính lại dự đoán trộn, đối chứng và điểm trên 2.000 nửa mẫu. Bộ S24 đạt 6/6 khi kiểm tra trên bản lưu trữ.

Báo cáo LMS hạn 22/12/2026 sẽ cập nhật riêng sau khi có kết quả Kaggle.
