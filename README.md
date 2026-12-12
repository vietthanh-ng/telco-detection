# Hệ Thống Dự Báo Rời Mạng & Hỗ Trợ Giữ Chân Khách Hàng Viễn Thông

Hệ thống dự báo sớm nguy cơ khách hàng rời mạng (Customer Churn), giải thích nguyên nhân gốc rễ (Explainable AI) và đề xuất phương án giữ chân kèm mô phỏng hiệu quả tài chính trên dữ liệu **7,043 thuê bao viễn thông**.

**Tác giả:** Nguyễn Việt Thành (202517062), Hoàng Trung Kiên (202517020)

---

## 1. Tính năng chính

1. **Dự báo rủi ro rời mạng:** Đánh giá xác suất rời mạng cho từng thuê bao và phân tầng mức độ rủi ro (`An toàn`, `Cảnh báo`, `Nguy cơ cao`) bằng mô hình Logistic Regression có trọng số lớp & điều chuẩn $L_2$, tối ưu cho dữ liệu mất cân bằng (26.5% rời mạng).
2. **Giải thích nguyên nhân (XAI):** Chỉ rõ các yếu tố chính làm tăng hoặc giảm nguy cơ rời mạng của từng khách hàng.
3. **Đề xuất giữ chân & Mô phỏng phản thực tế:** Gợi ý gói cước/ưu đãi phù hợp, mô phỏng mức giảm rủi ro sau can thiệp, tính toán Giá trị Giữ chân Thuần (NRV) và sinh kịch bản gọi điện cho nhân viên CSKH.
4. **Giao diện web & API:**
   - **Giao diện Streamlit:** Tra cứu, lọc toàn bộ 7,043 thuê bao theo mức rủi ro, hợp đồng, dịch vụ Internet, mã khách hàng hoặc nhập hồ sơ mới để phân tích tức thì.
   - **API FastAPI:** Cung cấp endpoint `POST /predict-and-retain` sẵn sàng tích hợp vào hệ thống quản lý khách hàng (CRM).

---

## 2. Kết quả thực nghiệm

Đánh giá trên tập kiểm thử độc lập (**1,409 thuê bao**, chia phân tầng 70% Train / 10% Validation / 20% Test):

| Mô hình | ROC-AUC | PR-AUC | F1-Macro | Độ nhạy (Recall) | Độ chính xác (Precision) | Độ trễ / mẫu |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Weighted $L_2$ Logistic (Mô hình chính)** | 0.8579 | 0.6980 | 0.7597 | **68.45%** | 62.44% | **0.0037 ms** |
| **Scikit-Learn Logistic (L-BFGS)** | **0.8607** | **0.7015** | **0.7609** | 66.84% | **63.61%** | 0.0302 ms |
| **LightGBM** | 0.8547 | 0.6865 | 0.7465 | 63.37% | 62.37% | 0.1828 ms |

---

## 3. Khởi chạy nhanh (Tự động cài thư viện nếu thiếu)

Chỉ cần máy có **Python 3.9+**. Không cần cài đặt thủ công — lệnh `run.py` sẽ **tự động kiểm tra và cài đúng các thư viện tối thiểu còn thiếu** ngay lần chạy đầu tiên (dùng được trên cả **macOS, Windows, Linux**):

```bash
# 1. Mở Giao diện Web Streamlit (http://localhost:8501)
python3 run.py

# 2. Sinh toàn bộ 7 đồ thị thật vào thư mục charts/
python3 run.py charts

# 3. Huấn luyện lại & in bảng đối chứng mô hình
python3 run.py train

# 4. Chạy Backend REST API FastAPI (http://localhost:8000/docs)
python3 run.py api
```

*(Trên Windows, thay `python3` bằng `python` nếu cần. Nếu muốn cài sẵn toàn bộ thư viện một lần: `pip install -r requirements.txt`.)*

---

## 4. Cấu trúc thư mục

```text
├── data/                                # Tập dữ liệu gốc 7,043 thuê bao
├── src/                                 # Tiền xử lý, mô hình, giải thích XAI & đề xuất giữ chân
├── api/                                 # Dịch vụ REST API (FastAPI)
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
