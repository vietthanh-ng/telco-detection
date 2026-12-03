# Hệ Thống Dự Báo Rời Mạng & Hỗ Trợ Giữ Chân Khách Hàng Viễn Thông

Hệ thống dự báo sớm nguy cơ khách hàng rời mạng (Customer Churn), giải thích nguyên nhân gốc rễ và đề xuất phương án giữ chân kèm mô phỏng hiệu quả tài chính trên dữ liệu **7,043 thuê bao viễn thông**.

**Tác giả:** Nguyễn Việt Thành, Hoàng Trung Kiên

---

## 1. Tính năng chính

1. **Dự báo rủi ro rời mạng:** Đánh giá xác suất rời mạng cho từng thuê bao và phân tầng mức độ rủi ro (`An toàn`, `Cảnh báo`, `Nguy cơ cao`) bằng mô hình tối ưu cho dữ liệu mất cân bằng (26.5% rời mạng).
2. **Giải thích nguyên nhân (XAI):** Chỉ rõ 3 yếu tố chính làm tăng hoặc giảm nguy cơ rời mạng của từng khách hàng.
3. **Đề xuất giữ chân & Mô phỏng kết quả:** Gợi ý gói cước/ưu đãi phù hợp, mô phỏng mức giảm rủi ro sau can thiệp, tính toán doanh thu bảo toàn ròng và sinh kịch bản gọi điện cho nhân viên CSKH.
4. **Giao diện web & API:**
   - **Giao diện Streamlit:** Tra cứu, lọc toàn bộ 7,043 thuê bao theo mức rủi ro, hợp đồng, dịch vụ Internet, mã khách hàng hoặc nhập hồ sơ mới để phân tích tức thì.
   - **API FastAPI:** Cung cấp endpoint `POST /predict-and-retain` sẵn sàng tích hợp vào hệ thống quản lý khách hàng (CRM).

---

## 2. Kết quả thực nghiệm

Đánh giá trên tập kiểm thử độc lập (**1,407 thuê bao**):

| Mô hình | ROC-AUC | PR-AUC | F1-Macro | Độ nhạy (Recall) | Độ chính xác (Precision) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Mô hình chính)** | 0.8554 | 0.6782 | 0.7518 | **67.56%** | 61.17% |
| **Scikit-Learn Logistic Regression** | **0.8570** | **0.6800** | **0.7533** | 66.22% | **62.22%** |
| **LightGBM** | 0.8561 | 0.6695 | 0.7500 | 65.42% | 61.93% |

---

## 3. Cấu trúc thư mục

```text
├── data/                    # Tập dữ liệu gốc 7,043 thuê bao
├── src/                     # Tiền xử lý, huấn luyện, giải thích mô hình & đề xuất giữ chân
├── api/                     # Dịch vụ REST API (FastAPI)
├── app/                     # Giao diện web cho nhân viên CSKH (Streamlit)
├── charts/                  # Đồ thị sinh ra từ dữ liệu và mô hình thật
├── docs/                    # Báo cáo khoa học PDF (Việt/Anh) & số liệu đối chứng
├── generate_charts.py       # Sinh đồ thị (chạy qua run_charts)
├── run_streamlit.sh / .bat  # Chạy giao diện web một chạm
├── run_charts.sh / .bat     # Sinh đồ thị một chạm
└── requirements.txt         # Danh sách thư viện cần cài đặt
```

---

## 4. Cài đặt và chạy hệ thống

### Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### Khởi chạy nhanh
- **Mở giao diện web Streamlit:** macOS / Linux chạy `./run_streamlit.sh` (nếu chưa có quyền: `chmod +x run_*.sh`), Windows nhấp đúp `run_streamlit.bat`
- **Vẽ lại toàn bộ đồ thị từ dữ liệu thật:** macOS / Linux chạy `./run_charts.sh`, Windows nhấp đúp `run_charts.bat` (ảnh lưu trong thư mục `charts/`)
- Lần chạy đầu tiên script tự cài thư viện từ `requirements.txt` (cần Python 3.9 trở lên).

### Chạy thủ công từng thành phần
```bash
# 1. Giao diện web Streamlit (http://localhost:8501)
python -m streamlit run app/streamlit_app.py --server.port 8501

# 2. Dịch vụ API FastAPI (http://localhost:8000/docs)
python -m uvicorn api.main:app --reload --port 8000

# 3. Chạy lại quá trình huấn luyện & đối chứng mô hình
python src/train.py
```

---

## 5. Tài liệu & Báo cáo

- **Báo cáo khoa học (Tiếng Việt):** [docs/IEEE_Paper_VI.pdf](docs/IEEE_Paper_VI.pdf)
- **Báo cáo khoa học (Tiếng Anh):** [docs/IEEE_Paper_EN.pdf](docs/IEEE_Paper_EN.pdf)
