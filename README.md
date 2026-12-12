# Hệ Thống Dự Báo Rời Mạng & Hỗ Trợ Giữ Chân Khách Hàng Viễn Thông

Hệ thống dự báo sớm nguy cơ khách hàng rời mạng (Customer Churn), giải thích nguyên nhân gốc rễ (Explainable AI) và đề xuất phương án giữ chân kèm mô phỏng hiệu quả tài chính trên dữ liệu **7,043 thuê bao viễn thông**.

**Tác giả:** Nguyễn Việt Thành (202517062), Hoàng Trung Kiên (202517020)

---

## 1. Tính năng chính

1. **Dự báo rủi ro rời mạng:** Đánh giá xác suất rời mạng cho từng thuê bao và phân tầng mức độ rủi ro (`An toàn`, `Cảnh báo`, `Nguy cơ cao`) bằng mô hình Logistic Regression có trọng số lớp & điều chuẩn $L_2$, tối ưu cho dữ liệu mất cân bằng (26.5% rời mạng).
2. **Giải thích nguyên nhân (XAI):** Chỉ rõ các yếu tố chính làm tăng hoặc giảm nguy cơ rời mạng của từng khách hàng.
3. **Đề xuất giữ chân & Mô phỏng phản thực tế:** Gợi ý gói cước/ưu đãi phù hợp, mô phỏng mức giảm rủi ro sau can thiệp, tính toán Giá trị Giữ chân Thuần (NRV) và sinh kịch bản gọi điện cho nhân viên CSKH.
4. **Giao diện web tương tác (Streamlit):** Tra cứu, lọc toàn bộ 7,043 thuê bao theo mức rủi ro, hợp đồng, dịch vụ Internet, mã khách hàng hoặc nhập hồ sơ mới để phân tích tức thì.

---

## 2. Kết quả thực nghiệm

Đánh giá trên tập kiểm thử độc lập (**1,409 thuê bao**, chia phân tầng 70% Train / 10% Validation / 20% Test):

| Mô hình | ROC-AUC | PR-AUC | F1-Macro | Độ nhạy (Recall) | Độ chính xác (Precision) | Độ trễ / mẫu |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Weighted $L_2$ Logistic (Mô hình chính)** | 0.8579 | 0.6980 | 0.7597 | **68.45%** | 62.44% | **0.0037 ms** |
| **Scikit-Learn Logistic (L-BFGS)** | **0.8607** | **0.7015** | **0.7609** | 66.84% | **63.61%** | 0.0302 ms |
| **LightGBM** | 0.8547 | 0.6865 | 0.7465 | 63.37% | 62.37% | 0.1828 ms |

---

## 3. Hướng dẫn cài đặt và khởi chạy (macOS & Windows)

**Yêu cầu duy nhất:** Máy đã cài **Python 3.9+** (có kết nối mạng ở lần chạy đầu tiên để `run.py` tự động cài các thư viện còn thiếu).

### Bước 1: Tải mã nguồn
- Bấm nút **Code → Download ZIP** trên GitHub rồi giải nén ra thư mục `telco-detection-main` (hoặc dùng `git clone https://github.com/vietthanh-ng/telco-detection.git`).

### Bước 2: Chạy dự án

#### Trên macOS / Linux (mở **Terminal**)
```bash
cd ~/Downloads/telco-detection-main

# 1. Mở Giao diện Web Streamlit (http://localhost:8501)
python3 run.py

# 2. Sinh toàn bộ 7 đồ thị thật vào thư mục charts/ và mở xem
python3 run.py charts && open charts/*.png

# 3. Huấn luyện lại & in bảng số liệu đối chứng
python3 run.py train
```

#### Trên Windows (mở **Command Prompt** hoặc **PowerShell**)
```powershell
cd %USERPROFILE%\Downloads\telco-detection-main

# 1. Mở Giao diện Web Streamlit (http://localhost:8501)
python run.py

# 2. Sinh toàn bộ 7 đồ thị thật vào thư mục charts\
python run.py charts

# 3. Huấn luyện lại & in bảng số liệu đối chứng
python run.py train
```

> **Lưu ý:**
> - Nếu bạn giải nén ở thư mục khác, thay đường dẫn sau lệnh `cd` bằng đường dẫn thư mục dự án trên máy bạn.
> - Để tắt giao diện Web Streamlit, bấm `Ctrl + C` trong cửa sổ Terminal / Command Prompt.
> - Nếu muốn cài sẵn toàn bộ thư viện một lần trước khi chạy: `pip install -r requirements.txt`.

---

## 4. Cấu trúc thư mục

```text
├── data/                                # Tập dữ liệu gốc 7,043 thuê bao
├── src/                                 # Tiền xử lý, mô hình, giải thích XAI & đề xuất giữ chân
├── app/                                 # Giao diện web cho nhân viên CSKH (Streamlit)
├── charts/                              # 7 đồ thị sinh từ dữ liệu và mô hình thật
├── docs/                                # Báo cáo khoa học PDF (Việt/Anh) & số liệu đối chứng
├── notebooks/                           # Notebook phân tích dữ liệu (EDA)
├── run.py                               # File khởi chạy thống nhất (tự cài thư viện nếu thiếu)
├── generate_charts.py                   # Script vẽ toàn bộ đồ thị
├── requirements.txt                     # Danh sách thư viện gọn nhẹ
└── Telco_Churn_Presentation_HUST.pptx   # Slide thuyết trình dự án
```

---

## 5. Tài liệu & Báo cáo

- **Báo cáo khoa học (Tiếng Việt):** [docs/IEEE_Paper_VI.pdf](docs/IEEE_Paper_VI.pdf)
- **Báo cáo khoa học (Tiếng Anh):** [docs/IEEE_Paper_EN.pdf](docs/IEEE_Paper_EN.pdf)
- **Slide thuyết trình:** [Telco_Churn_Presentation_HUST.pptx](Telco_Churn_Presentation_HUST.pptx)
