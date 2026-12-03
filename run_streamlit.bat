@echo off
cd /d "%~dp0"
python -c "import streamlit, sklearn, pandas, numpy" >nul 2>&1 || (
  echo Installing required packages ^(first run only^)...
  python -m pip install -r requirements.txt || exit /b 1
)
echo Starting dashboard at http://localhost:8501 ...
python -m streamlit run app/streamlit_app.py --server.port 8501
pause
