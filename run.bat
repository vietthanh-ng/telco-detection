@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
setlocal enabledelayedexpansion

title TELCO CUSTOMER CHURN INTELLIGENCE - VIETTEL RETENTION COPILOT

cd /d "%~dp0"

:: Tim Python interpreter phu hop
set "PYTHON_EXE="
if exist "%USERPROFILE%\ai-env\Scripts\python.exe" (
    set "PYTHON_EXE=%USERPROFILE%\ai-env\Scripts\python.exe"
) else if exist "venv\Scripts\python.exe" (
    set "PYTHON_EXE=venv\Scripts\python.exe"
) else if exist ".venv\Scripts\python.exe" (
    set "PYTHON_EXE=.venv\Scripts\python.exe"
) else (
    set "PYTHON_EXE=python"
)

:MENU
cls
echo ==============================================================================
echo        TELCO CUSTOMER CHURN INTELLIGENCE ^& AI RETENTION COPILOT SYSTEM
echo        Tac gia: Nguyen Viet Thanh - DH Bach Khoa Ha Noi (HUST)
echo        Dinh huong: Viettel Digital Talent (VDT) - Track DSAI (AI Engineer)
echo ==============================================================================
echo.
echo  Moi chon che do khoi chay:
echo.
echo    [1] Khoi chay Giao dien Streamlit Web Dashboard (Demo / Thuyet trinh)
echo    [2] Khoi chay Backend FastAPI RESTful Server (Swagger Docs)
echo    [3] Chay lai chu trinh Huan luyen ^& Doi chung mo hinh (Train ^& Benchmark)
echo    [4] Thoat
echo.
echo ==============================================================================
set /p choice="Nhap lua chon cua ban [1-4] (Mac dinh la 1): "
if "%choice%"=="" set choice=1

if "%choice%"=="1" goto RUN_STREAMLIT
if "%choice%"=="2" goto RUN_FASTAPI
if "%choice%"=="3" goto RUN_TRAIN
if "%choice%"=="4" goto EXIT_SCRIPT

echo.
echo [!] Lua chon khong hop le, vui long thu lai.
pause
goto MENU

:RUN_STREAMLIT
cls
echo [INFO] Dang khoi chay Streamlit Dashboard tai: http://localhost:8501 ...
echo [INFO] Nhan Ctrl+C tren cua so nay de dung server.
echo.
"%PYTHON_EXE%" -m streamlit run app/streamlit_app.py --server.port 8501
pause
goto MENU

:RUN_FASTAPI
cls
echo [INFO] Dang khoi chay FastAPI Server tai: http://localhost:8000/docs ...
echo [INFO] Nhan Ctrl+C tren cua so nay de dung server.
echo.
"%PYTHON_EXE%" -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
pause
goto MENU

:RUN_TRAIN
cls
echo [INFO] Dang chay chu trinh Huan luyen, Danh gia va Doi chung mo hinh...
echo.
"%PYTHON_EXE%" src/train.py
echo.
echo [DONE] Hoan tat chu trinh thuc nghiem!
pause
goto MENU

:EXIT_SCRIPT
echo.
echo Cam on ban da su dung he thong. Tam biet!
endlocal
exit /b 0
