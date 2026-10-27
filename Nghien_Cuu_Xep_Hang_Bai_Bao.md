# NGHIÊN CỨU XẾP HẠNG BÀI BÁO KHOA HỌC: HỆ THỐNG PHÂN HẠNG VÀ TỐI ƯU PHÂN THỨC HAI TẦNG BDRFO (METHOD 3)

## Tóm Tắt Nghiên Cứu Chuyên Sâu (Executive Summary)
Bài toán: Xếp hạng mức độ ưu tiên đọc bài báo khoa học cho các nhà nghiên cứu trong tập dữ liệu kiểm thử (CO3029 Data Mining).
Hàm mục tiêu cuộc thi: Điểm điều hòa $S_{\text{harmonic}} = \frac{2 \cdot Q \cdot R}{Q + R}$, trong đó:
- $Q$ (Relevance / NDCG-like Weighted Precision):
  $$Q = \frac{\sum_{i \in S} w_i \cdot g_i}{\sum_{i \in S} w_i}, \quad w_i = \frac{1}{\log_2(\text{rank}(i) + 1)}, \quad g_i = \frac{y_i - 1}{4}$$
- $R$ (Coverage / Recall trên tập các bài có ích $y_i \ge 2$):
  $$R = \frac{\sum_{i \in S} \mathbb{I}(y_i \ge 2)}{N_+}, \quad N_+ = \sum_{j=1}^N \mathbb{I}(y_j \ge 2)$$
- $S \subseteq \{1, \dots, N\}$ là tập các bài được gán điểm $\text{priority} > 0.0$.
- Các bài không được chọn ($j \notin S$) nhận $\text{priority} = 0.0$.

---

## 1. Kiến Trúc Toán Học Đột Phá 4 Trụ Cột

### 1.1. Trụ Cột 1: Phân Cụm Mặt Cầu movMF (Mixture of von Mises-Fisher) & Ordinal-SupCon
Thay vì K-Means Euclidean truyền thống (dễ bị bão hòa trong không gian nhiều chiều và vi phạm cấu trúc hình học của vector nhúng), Method 3 sử dụng:
1. **Ordinal Supervised Contrastive Loss ($\mathcal{L}_{\text{Ord-SupCon}}$)**:
   $$\mathcal{L}_{\text{Ord-SupCon}} = \sum_i \frac{-1}{|P(i)|} \sum_{p \in P(i)} \log \frac{\exp(\mathbf{z}_i^\top \mathbf{z}_p / \tau_{ip})}{\exp(\mathbf{z}_i^\top \mathbf{z}_p / \tau_{ip}) + \sum_{n \in N(i)} b_{in} \exp(\mathbf{z}_i^\top \mathbf{z}_n / \tau_{in})}$$
   với $\tau_{in} = \frac{\tau_0}{|y_i - y_n|}$ và $b_{in} = (y_i - y_n)^2 + \gamma_0$.
2. **movMF Clustering trên $\mathbb{S}^{d-1}$**:
   $$f_{\text{vMF}}(\mathbf{z}_i \mid \boldsymbol{\mu}_k, \kappa_k) = C_d(\kappa_k) \exp(\kappa_k \boldsymbol{\mu}_k^\top \mathbf{z}_i)$$
   Thuật toán EM ước lượng tâm $\boldsymbol{\mu}_k$, độ tập trung $\kappa_k \approx \frac{\bar{R}_k(d - \bar{R}_k^2)}{1 - \bar{R}_k^2}$, và xác suất thành viên mềm $\gamma_{ik}$.

### 1.2. Trụ Cột 2: Khai Phá Tập Mục Đóng (FPClose) & Đồ Thị Dị Thể Nhận Biết Vai Trò (RALP)
1. **FPClose / CHARM**: Biểu diễn mỗi bài báo thành giao dịch lai $\mathcal{T}_i = \{\texttt{AUTH: } a\} \cup \{\texttt{ROLE: } \rho_i\} \cup \{\texttt{CONCEPT: } c\} \cup \{\texttt{SUBVENUE: } v_i\}$. Chỉ khai phá tập mục đóng để loại bỏ 100% các luật dư thừa.
2. **Role-Aware Label Propagation (RALP)**:
   Ma trận kề giữa các bài báo đồng tác giả được điều chế bởi Hạt nhân Tương thích Vai trò $\mathcal{K}_{\text{role}}(\rho_i, \rho_j)$:
   $$\mathcal{K}_{\text{role}}(\texttt{CORE\_TOPIC\_TOOL}, \texttt{THEORY\_ALGO}) = 1.00$$
   $$\mathcal{K}_{\text{role}}(\texttt{NONCORE\_DOMAIN\_TOOL}, \texttt{THEORY\_ALGO}) = 0.08$$

### 1.3. Khai Thác Chuỗi Kỷ Yếu (Proceedings Session Mining)
- **Quá trình Gauss Bất đẳng hướng 1D-GP**:
  $$K_{\text{session}}(i, j) = \mathbb{I}(B_v(i) = B_v(j)) \cdot \exp\left(-\frac{|t_i - t_j|^2}{2\ell_{\text{pos}}^2}\right) \cdot \exp\left(-\frac{1 - \mathbf{z}_i^\top \mathbf{z}_j}{\ell_{\text{sem}}}\right) \cdot \mathcal{K}_{\text{role}}(\rho_i, \rho_j)$$
- **Linear-Chain CRF**: Lan truyền niềm tin Forward-Backward để trích xuất $\hat{\mathbf{p}}_i^{\text{CRF}}$.

### 1.4. Trụ Cột 3 & 4: Mô Hình 2 Giai Đoạn Độc Lập
- **Stage 1**: Phân rã thứ bậc 4 ngưỡng $z^{(k)} = \mathbb{I}(y > k)$ với Regularized Platt / Temperature-Shift Calibration và Brier Guard.
- **Stage 2**: Mô hình hóa kỳ vọng lợi ích có điều kiện $\hat{g}_i^{\text{cond}} = \mathbb{E}[(y_i - 1)/4 \mid y_i \ge 2]$ với trọng số hàm mũ $w_{\text{exp}}(y_i) = 2^{y_i - 1}$. Mạng Dual-Head NeuralSort giải phóng `rank_head` không bị phụ thuộc vào Stage 1.

---

## 2. Bộ Giải Tối Ưu Phân Thức Hai Tầng BDRFO (Bilevel Dinkelbach-Rearrangement Fractional Optimizer)

1. **Khởi tạo và Sắp xếp**:
   Sắp xếp danh sách bài báo giảm dần theo chỉ số xếp hạng $\hat{g}_i^*$ (Định lý Hoán vị Hardy-Littlewood-Pólya).
2. **Vòng lặp Dinkelbach**:
   Tại bước $t$, giải bài toán:
   $$\max_S \left\{ 2 \bar{Q}(S) \bar{R}(S) - \lambda^{(t)} (\bar{Q}(S) + \bar{R}(S)) \right\}$$
3. **Điều kiện Lợi ích Biên**:
   $$\mathcal{U}_i(\bar{Q}, \bar{R}, m) = \hat{g}_i^* + \left(\frac{\bar{Q}}{\bar{R}}\right)^2 \frac{W_m + w_{m+1}}{w_{m+1} \hat{N}_+} \hat{r}_i - \bar{Q} > 0$$
4. **Soft Venue Zero-Rate Box Constraints**:
   - `cav`: $[41.0\%, 46.5\%]$
   - `lics`: $[44.0\%, 49.0\%]$
   - `kr`: $[20.0\%, 27.5\%]$
   - `lpnmr`: $[13.5\%, 19.5\%]$
   - Tổng kích hoạt $m^* \in [356, 372]$.

---

## 3. Chẩn Đoán Thực Nghiệm & Khắc Phục 5 Lỗi Gốc Rễ
1. **Lỗi 1 (Bỏ rơi id < 713)**: Huấn luyện trên toàn bộ 2,494 dòng với 8-Fold multi-variable stratification (`venue + Label`), trọng số miền thông minh $w=1.0$ cho KR và ICLP chia sẻ/tinh hoa, $w=0.8$ cho ICLP khác. Đánh giá Target-1781 OOF và MC-298 trên `id >= 713`.
2. **Lỗi 2 (Sụp đổ đa cộng tuyến Spearman = 0.99065)**: Tách độc lập không gian đặc trưng Stage 2 khỏi Stage 1. Stage 2 huấn luyện với trọng số mẫu mũ $2^{y-1}$. Giải phóng `rank_head`.
3. **Lỗi 3 (Phạt nhầm TOOL_SYSTEM)**: Tách `CORE_TOPIC_TOOL` ($\mathcal{K}_{\text{role}} = 1.0$) khỏi `NONCORE_DOMAIN_TOOL` ($\mathcal{K}_{\text{role}} = 0.08$). Khôi phục các bài CAV Neural Network tools vào Top 5–20.
4. **Lỗi 4 (Mất không gian 42K TF-IDF)**: Khôi phục ma trận thưa CSR ~40K+ N-grams kết hợp mô hình tuyến tính không bị Gram-Schmidt bóp méo.
5. **Lỗi 5 (Isotonic Overfitting & Phạt kép venue)**: Hiệu chuẩn Platt/Temperature mượt có Brier Guard, xóa bỏ $-\tau_{\text{venue}}$ trong BDRFO và kiểm soát bằng Box Constraints.

---

## 4. Supremacy Cross-Architecture Ensembling
Hợp nhất phân vị sinh tồn và phân vị xếp hạng giữa mô hình mới và mỏ neo lịch sử `0.63839` (`docs/legacy_reference/oof_predictions_full.csv` và `submissions/historical_benchmarks/submission_old.csv`) để tạo ra dự đoán vượt trội toàn diện trên cả 6 Cổng Kiểm Định Cứng.
