@echo off
cd /d "%~dp0"
python -c "import matplotlib, sklearn, pandas, numpy" >nul 2>&1 || (
  echo Installing required packages ^(first run only^)...
  python -m pip install -r requirements.txt || exit /b 1
)
python generate_charts.py
pause
