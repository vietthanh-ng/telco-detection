# Hệ Thống Dự Báo Rời Mạng & Hỗ Trợ Giữ Chân Khách Hàng Viễn Thông

Hệ thống học máy khép kín cho bài toán dự báo nguy cơ khách hàng rời mạng (Customer Churn), giải thích nguyên nhân theo tác động chuẩn hóa (Explainable AI) và mô phỏng chính sách giữ chân có định lượng giá trị kỳ vọng trên tập dữ liệu **IBM Telco Customer Churn** (**7,043 thuê bao**).

**Nhóm 10:** Nguyễn Việt Thành (202517062), Hoàng Trung Kiên (202517020)  
**Giảng viên hướng dẫn:** TS. Đàm Quang Tuấn

---

## 1. Tính năng chính

- **Dự báo rủi ro rời mạng trên dữ liệu mất cân bằng:** Cài đặt mô hình Logistic Regression có trọng số lớp và điều chuẩn $L_2$ bằng NumPy, tích hợp hàm Sigmoid phân đoạn ổn định số học, cơ chế dừng sớm (Early Stopping) và tối ưu ngưỡng quyết định trên tập Validation.
- **Đối chứng thực nghiệm minh bạch:** So sánh trực tiếp với Scikit-Learn (`LogisticRegression`, L-BFGS) và LightGBM trên cùng một phép chia phân tầng 70/10/20 chống rò rỉ dữ liệu (`random_state=42`, chỉ chuẩn hóa trên tập Train).
- **Giải thích mô hình (XAI — chuẩn hóa 1-SD):** Xếp hạng mức độ tác động của đặc trưng theo độ lệch chuẩn ($w_j \cdot \sigma_j$) giúp so sánh công bằng giữa biến liên tục và biến phân loại.
- **Mô phỏng phản thực tế & Giao diện tương tác (Streamlit):** Hiệu chỉnh xác suất bằng công thức prior-odds (giảm Brier Score 18.2%: `0.1572 → 0.1286`), tính Giá trị Giữ chân Thuần kỳ vọng ($\text{NRV}_{\text{exp}}$) qua thanh trượt What-If thời gian thực và hỗ trợ tra cứu toàn bộ 7,043 thuê bao.

---

## 2. Kết quả thực nghiệm

Đánh giá trên tập kiểm thử độc lập (**1,409 thuê bao**, tỷ lệ rời mạng 26.54%), mỗi mô hình được hiệu chỉnh tại ngưỡng $\tau^*$ tối ưu F1-Macro trên tập Validation:

| Mô hình | Ngưỡng ($\tau^*$) | ROC-AUC | PR-AUC | F1-Macro | Độ nhạy (Recall) | Độ chính xác (Precision) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Weighted $L_2$ Logistic (NumPy)** | 0.64 | 0.8586 | 0.6988 | 0.7593 | **68.72%** | 62.23% |
| **Scikit-Learn Logistic (L-BFGS)** | 0.67 | **0.8608** | **0.7014** | 0.7602 | 66.84% | **63.45%** |
| **LightGBM Classifier** | 0.63 | 0.8548 | 0.6818 | **0.7620** | 67.65% | 63.41% |

---

## 3. Hướng dẫn cài đặt và khởi chạy (macOS, Linux & Windows)

**Yêu cầu:** Máy đã cài **Python 3.9+** (có kết nối mạng ở lần chạy đầu tiên để `run.py` tự động cài các thư viện tối thiểu còn thiếu).

### Bước 1: Tải mã nguồn
Bấm nút **Code → Download ZIP** trên GitHub rồi giải nén, hoặc clone bằng Git:
```bash
git clone https://github.com/vietthanh-ng/telco-detection.git
cd telco-detection
```

### Bước 2: Chạy bằng một lệnh duy nhất

#### Trên macOS / Linux (mở **Terminal**)
```bash
# 1. Mở Giao diện Web Streamlit (http://localhost:8501)
python3 run.py

# 2. Sinh toàn bộ 7 đồ thị đánh giá vào thư mục charts/
python3 run.py charts

# 3. Huấn luyện lại mô hình & in bảng đối chứng
python3 run.py train
```

#### Trên Windows (mở **Command Prompt** hoặc **PowerShell**)
```powershell
# 1. Mở Giao diện Web Streamlit (http://localhost:8501)
python run.py

# 2. Sinh toàn bộ 7 đồ thị đánh giá vào thư mục charts\
python run.py charts

# 3. Huấn luyện lại mô hình & in bảng đối chứng
python run.py train
```

> **Lưu ý:**
> - Bấm `Ctrl + C` trong cửa sổ Terminal / PowerShell để tắt giao diện web Streamlit.
> - Nếu muốn cài sẵn toàn bộ thư viện một lần trước khi chạy: `pip install -r requirements.txt`.

---

## 4. Cấu trúc thư mục

```text
├── app/                     # Giao diện web tương tác Streamlit
├── charts/                  # 7 biểu đồ đánh giá sinh trực tiếp từ dữ liệu và mô hình thật
├── data/                    # Tập dữ liệu IBM Telco Customer Churn (7,043 thuê bao)
├── docs/                    # Báo cáo kỹ thuật (paper.pdf) và bảng số liệu đối chứng JSON
├── notebooks/               # Notebook phân tích khám phá dữ liệu (EDA)
├── src/                     # Tiền xử lý, mô hình NumPy LR, huấn luyện, XAI & mô phỏng giữ chân
├── generate_charts.py       # Script sinh lại toàn bộ biểu đồ từ kết quả chạy thật
├── run.py                   # Điểm khởi chạy thống nhất đa nền tảng (tự cài thư viện nếu thiếu)
└── requirements.txt         # Danh sách thư viện Python gọn nhẹ
```

---

## 5. Báo cáo kỹ thuật

- **Báo cáo đầy đủ (PDF — Tiếng Anh, chuẩn IEEE):** [docs/paper.pdf](docs/paper.pdf)
