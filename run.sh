#!/bin/bash
# ==============================================================================
# Script Khoi Chay Du An Telco Churn Intelligence
# Tac gia: Nguyen Viet Thanh (DHBK Ha Noi - HUST & VDT Track DSAI)
# ==============================================================================

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$DIR"

echo "=========================================================================="
echo "TELCO CUSTOMER CHURN INTELLIGENCE & RETENTION COPILOT"
echo "=========================================================================="
echo "Chon che do khoi chay:"
echo "  1) Chay Giao dien Web Streamlit Dashboard (Demo san pham / Thuyet trinh)"
echo "  2) Chay Backend FastAPI (RESTful API Server)"
echo "  3) Chay lai chu trinh Huan luyen & Doi chung mo hinh (Train & Benchmark)"
echo "  4) Thoat"
echo "=========================================================================="
read -p "Nhap lua chon cua ban [1-4] (Mac dinh: 1): " choice
choice=${choice:-1}

PYTHON_CMD="python3"
if ! command -v python3 &> /dev/null; then
    PYTHON_CMD="python"
fi

case $choice in
    1)
        echo "Dang khoi chay Streamlit Dashboard tai http://localhost:8501 ..."
        $PYTHON_CMD -m streamlit run app/streamlit_app.py --server.port 8501 --server.headless true
        ;;
    2)
        echo "Dang khoi chay FastAPI Backend tai http://localhost:8000/docs ..."
        $PYTHON_CMD -m uvicorn api.main:app --reload --port 8000
        ;;
    3)
        echo "Dang chay lai chu trinh thuc nghiem khoa hoc..."
        $PYTHON_CMD src/train.py
        ;;
    4)
        echo "Tam biet!"
        exit 0
        ;;
    *)
        echo "Lua chon khong hop le. Dang khoi chay Streamlit mac dinh..."
        $PYTHON_CMD -m streamlit run app/streamlit_app.py --server.port 8501 --server.headless true
        ;;
esac
