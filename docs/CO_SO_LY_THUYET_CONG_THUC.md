# Cơ Sở Lý Thuyết Các Công Thức Toán Học Và Tham Số Trong Dự Án

Tài liệu này giải thích nguồn gốc toán học, lý thuyết thống kê đằng sau từng công thức được sử dụng trong báo cáo dự án, cũng như cơ sở lựa chọn các siêu tham số (hyperparameters).

---

## 1. Cơ sở lý thuyết các công thức toán học (Công thức 1 – 13)

### 1.1. Hàm kích hoạt Sigmoid & Sigmoid phân đoạn ổn định số học — Công thức (1) & (2)
- **Nguồn gốc lý thuyết:** Trong mô hình **Hồi quy Logistic (Logistic Regression)** thuộc lớp mô hình tuyến tính tổng quát (Generalized Linear Models - GLM), biến mục tiêu nhị phân $y \in \{0, 1\}$ tuân theo phân phối Bernoulli $y \mid x \sim \text{Bernoulli}(p)$. Hàm liên kết chuẩn (canonical link function) là hàm **Logit**:
  $$\ln\left(\frac{p}{1 - p}\right) = z = w^T x + b$$
  Giải phương trình trên theo $p$ thu được hàm nghịch đảo chính là hàm **Sigmoid** (Công thức 1):
  $$\sigma(z) = \frac{1}{1 + e^{-z}} \in (0, 1)$$
- **Cơ sở ổn định số học (Công thức 2):** Theo chuẩn số thực dấu phẩy động **IEEE 754 (64-bit)**, giá trị lớn nhất biểu diễn được là khoảng $1.797 \times 10^{308} \approx e^{709.78}$. Khi $z < -709$, phép tính $e^{-z}$ bị tràn số dương (*Overflow*), trả về `inf` hoặc `NaN`. Bằng biến đổi đại số nhân cả tử và mẫu với $e^z$ khi $z < 0$:
  $$\frac{1}{1 + e^{-z}} = \frac{e^z}{e^z + 1}$$
  Ta đảm bảo số mũ trong hàm `exp()` luôn $\le 0$, nên giá trị luôn nằm gọn trong $(0, 1]$ mà không làm thay đổi kết quả toán học.

### 1.2. Trọng số lớp cân bằng (Class Weighting) — Công thức (3)
- **Nguồn gốc lý thuyết:** Trên dữ liệu mất cân bằng (73.46% ở lại vs. 26.54% rời mạng), hàm mất mát thông thường ưu tiên lớp đa số. Để cân bằng kỳ vọng đóng góp của hai lớp vào hàm mục tiêu ($m_0 \cdot w_0 = m_1 \cdot w_1 = \frac{m}{2}$), ta suy ra công thức trọng số nghịch đảo tần suất lớp (Inverse Class Frequency):
  $$w_c = \frac{m}{2 \cdot m_c}, \quad c \in \{0, 1\}$$
  Tổng trọng số trên toàn tập huấn luyện vẫn bằng đúng $m_0 w_0 + m_1 w_1 = m$, giúp giữ nguyên thang đo của hàm mất mát và tốc độ học.

### 1.3. Hàm mất mát Weighted Binary Cross-Entropy kèm điều chuẩn $L_2$ — Công thức (4)
- **Nguồn gốc từ Ước lượng Hợp lý Cực đại (MLE) & MAP:**
  - Giả sử các mẫu độc lập có phân phối Bernoulli: $P(y^{(i)} \mid x^{(i)}) = (\hat{y}^{(i)})^{y^{(i)}} (1 - \hat{y}^{(i)})^{1 - y^{(i)}}$. Lấy đối số âm của log-likelihood (Negative Log-Likelihood) thu được **Binary Cross-Entropy**.
  - Thêm tiên nghiệm chuẩn (Gaussian prior) lên vector trọng số $w \sim \mathcal{N}(0, \sigma^2 I)$ theo ước lượng **MAP (Maximum A Posteriori)** sẽ sinh ra số hạng phạt **Điều chuẩn Ridge ($L_2$ / Tikhonov Regularization)** $\frac{\lambda}{2m}\|w\|_2^2$, giúp kiểm soát độ lớn trọng số và chống quá khớp khi các biến giả (One-Hot) có đa cộng tuyến nhẹ.
  - Hằng số $\epsilon = 10^{-15}$ (gần độ chính xác máy IEEE 754 `2.22e-16`) được cộng vào đối số của $\ln(\cdot)$ để tránh lỗi toán học $\ln(0) = -\infty$.

### 1.4. Đạo hàm giải tích và Gradient Descent — Công thức (5), (6), (7)
- **Nguồn gốc giải tích:** Lấy đạo hàm riêng của hàm mất mát $J(w, b)$ theo $z^{(i)} = w^T x^{(i)} + b$ bằng quy tắc dây chuyền (Chain Rule), kết hợp tính chất đặc biệt $\sigma'(z) = \sigma(z)(1 - \sigma(z))$, các mẫu số triệt tiêu nhau tạo ra biểu thức gọn:
  $$\frac{\partial J}{\partial z^{(i)}} = \frac{1}{m} w_{y^{(i)}} (\hat{y}^{(i)} - y^{(i)})$$
  Từ đó suy ra dạng ma trận cho $\frac{\partial J}{\partial w}$ (Công thức 5) và $\frac{\partial J}{\partial b}$ (Công thức 6), cùng bước cập nhật Batch Gradient Descent (Công thức 7).

### 1.5. Chuẩn hóa Z-Score — Công thức (8)
- **Nguồn gốc thống kê:** Các đặc trưng số (`tenure` từ 0–72, `MonthlyCharges` từ 18–118, `TotalCharges` lên tới >8,600) có thang đo chênh lệch hàng trăm lần, làm mặt đồng mức (contour) của hàm mất mát bị dẹt, khiến Gradient Descent dao động chậm. Chuẩn hóa $z = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}$ đưa các biến về cùng trung bình 0, phương sai 1, giúp thuật toán hội tụ nhanh và đảm bảo các trọng số $w_j$ so sánh được trực tiếp với nhau. Tham số $\mu_{\text{train}}, \sigma_{\text{train}}$ chỉ tính trên tập Train để tránh rò rỉ dữ liệu.

### 1.6. Chỉ số F1-Macro — Công thức (9)
- **Nguồn gốc đánh giá:** Trung bình cộng của F1-Score trên từng lớp giúp đánh giá công bằng cả lớp thiểu số (rời mạng) lẫn lớp đa số (ở lại), khắc phục điểm mù của Accuracy trên dữ liệu mất cân bằng.

### 1.7. Diễn giải Log-Odds (Explainable AI) — Công thức (10)
- **Nguồn gốc từ mô hình Logit:** Vì $\ln\left(\frac{p}{1-p}\right) = w^T x + b$, khi thay đổi đặc trưng thứ $j$ một lượng $\Delta x_j$ (giữ nguyên các biến khác), độ biến thiên tỷ số log-odds bằng đúng:
  $$\Delta \ln\left(\frac{p}{1 - p}\right) = w_j \cdot \Delta x_j$$
  Đây là cơ sở toán học chính xác cho việc xếp hạng Top 3 nguyên nhân tăng/giảm rủi ro của từng thuê bao.

### 1.8. Tối ưu phản thực tế (Counterfactual) & Giá trị giữ chân thuần (NRV) — Công thức (11), (12), (13)
- **Tối ưu phản thực tế (Công thức 11):** Dựa trên khung *Counterfactual Explanations* (Wachter et al. / Mothilal et al., 2020), tìm cấu hình $x^* \in \mathcal{F}(x)$ trong tập các can thiệp kinh doanh khả thi (chỉ sửa hợp đồng, gói dịch vụ, cước; giữ cố định nhân khẩu học và lịch sử `tenure`) sao cho xác suất rời mạng $f(x'; w^*, b^*)$ đạt cực tiểu.
- **Mức giảm rủi ro $\Delta P$ (Công thức 12):** Hiệu số xác suất trước và sau can thiệp: $P_{\text{post}} - P_{\text{pre}}$.
- **Giá trị giữ chân thuần NRV (Công thức 13):**
  $$\text{NRV} = (\text{ARPU}_{\text{cũ}} \times 12) - \left[(\text{ARPU}_{\text{cũ}} - \text{ARPU}_{\text{mới}}) \times 12\right] = \text{ARPU}_{\text{mới}} \times 12$$
  Đây là dòng tiền thực tế nhà mạng thu về trong 12 tháng sau khi trừ phần doanh thu chiết khấu dùng để giữ chân khách hàng.

---

## 2. Cơ sở lựa chọn các siêu tham số

| Tham số | Giá trị chọn | Cơ sở lý thuyết & thực nghiệm |
| :--- | :---: | :--- |
| **Tốc độ học ($\alpha$)** | `0.05` | Đủ nhỏ để Gradient Descent không vượt quá điểm cực tiểu (oscillation) trên bề mặt lồi của hàm BCE+$L_2$, đồng thời đủ lớn để hội tụ mượt trong ~95–180 epoch. |
| **Hệ số điều chuẩn ($\lambda$)** | `1.0` | Cân bằng giữa độ lệch (bias) và phương sai (variance), tương ứng nghịch đảo của $C = 1.0$ mặc định trong chuẩn Scikit-Learn Logistic Regression. |
| **Ngưỡng ổn định log ($\epsilon$)** | `1e-15` | Sát với sai số máy IEEE 754 (`2.22e-16`), đủ nhỏ để không làm sai lệch hàm mất mát nhưng chặn triệt để `ln(0)`. |
| **Cửa sổ dừng sớm ($\kappa$)** | `40 epoch` | Cho phép thuật toán vượt qua các vùng phẳng cục bộ ngắn trên tập Validation trước khi xác nhận mô hình bắt đầu quá khớp (dừng và khôi phục checkpoint tối ưu tại Epoch 95). |
| **Tỷ lệ chia dữ liệu** | `70% / 10% / 20%` | Tập Train (70%) đủ lớn để ước lượng ổn định 30 tham số; tập Validation (10%) độc lập cho Early Stopping & quét ngưỡng; tập Test (20%) giữ nguyên phân tầng để đánh giá khách quan. |
| **Ngưỡng quyết định ($\tau^*$)** | `0.62` – `0.64` | Do áp dụng Class Weighting ($w_1 = 1.88 > w_0 = 0.68$), xác suất dự báo bị đẩy lệch lên trên. Quét lưới trên tập Validation cho thấy $\tau^* \in [0.62, 0.64]$ cân bằng tối ưu giữa Precision và Recall (tối đa F1-Macro). |
