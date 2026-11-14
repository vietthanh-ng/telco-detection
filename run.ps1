# ==============================================================================
# Script Khoi Chay Du An Telco Churn Intelligence (PowerShell Windows)
# Tac gia: Nguyen Viet Thanh (DHBK Ha Noi - HUST & VDT Track DSAI AI Engineer)
# ==============================================================================

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

# Tu dong nhan dien moi truong Python
$PythonExe = "python"
if (Test-Path "$env:USERPROFILE\ai-env\Scripts\python.exe") {
    $PythonExe = "$env:USERPROFILE\ai-env\Scripts\python.exe"
} elseif (Test-Path "$ScriptDir\venv\Scripts\python.exe") {
    $PythonExe = "$ScriptDir\venv\Scripts\python.exe"
} elseif (Test-Path "$ScriptDir\.venv\Scripts\python.exe") {
    $PythonExe = "$ScriptDir\.venv\Scripts\python.exe"
}

function Show-Menu {
    Clear-Host
    Write-Host "==============================================================================" -ForegroundColor Cyan
    Write-Host "       TELCO CUSTOMER CHURN INTELLIGENCE & AI RETENTION COPILOT SYSTEM" -ForegroundColor Yellow
    Write-Host "       Tac gia: Nguyen Viet Thanh - DH Bach Khoa Ha Noi (HUST)" -ForegroundColor White
    Write-Host "       Dinh huong: Viettel Digital Talent (VDT) - Track DSAI (AI Engineer)" -ForegroundColor Green
    Write-Host "==============================================================================" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "  Moi ban chon che do khoi chay:" -ForegroundColor White
    Write-Host "    [1] Khoi chay Giao dien Streamlit Web Dashboard (Demo / Thuyet trinh)" -ForegroundColor Magenta
    Write-Host "    [2] Khoi chay Backend FastAPI RESTful Server (Swagger Docs)" -ForegroundColor Blue
    Write-Host "    [3] Chay lai chu trinh Huan luyen & Doi chung mo hinh (Train & Benchmark)" -ForegroundColor Yellow
    Write-Host "    [4] Thoat" -ForegroundColor Gray
    Write-Host ""
    Write-Host "==============================================================================" -ForegroundColor Cyan
}

do {
    Show-Menu
    $choice = Read-Host "Nhap lua chon cua ban [1-4] (Mac dinh la 1)"
    if ([string]::IsNullOrWhiteSpace($choice)) {
        $choice = "1"
    }

    switch ($choice) {
        "1" {
            Clear-Host
            Write-Host "[INFO] Dang khoi chay Streamlit Dashboard tai: http://localhost:8501 ..." -ForegroundColor Green
            Write-Host "[INFO] Nhan Ctrl+C de dung ung dung.`n" -ForegroundColor Gray
            & $PythonExe -m streamlit run app/streamlit_app.py --server.port 8501
            Read-Host "Nhan Enter de quay ve Menu..."
        }
        "2" {
            Clear-Host
            Write-Host "[INFO] Dang khoi chay FastAPI Server tai: http://localhost:8000/docs ..." -ForegroundColor Blue
            Write-Host "[INFO] Nhan Ctrl+C de dung server.`n" -ForegroundColor Gray
            & $PythonExe -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
            Read-Host "Nhan Enter de quay ve Menu..."
        }
        "3" {
            Clear-Host
            Write-Host "[INFO] Dang thuc hien chu trinh Huan luyen va Doi chung mo hinh...`n" -ForegroundColor Yellow
            & $PythonExe src/train.py
            Write-Host "`n[DONE] Hoan tat chu trinh thuc nghiem!" -ForegroundColor Green
            Read-Host "Nhan Enter de quay ve Menu..."
        }
        "4" {
            Write-Host "`nCam on ban da su dung he thong. Tam biet!" -ForegroundColor Cyan
            break
        }
        Default {
            Write-Host "[!] Lua chon khong hop le, vui long thu lai." -ForegroundColor Red
            Start-Sleep -Seconds 1
        }
    }
} while ($choice -ne "4")
