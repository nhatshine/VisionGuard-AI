@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PY=C:\Users\admin\miniforge3\envs\safety-ai\python.exe
if not exist "%PY%" (
    echo Khong tim thay moi truong conda safety-ai tai %PY%. Thu dung python mac dinh...
    set PY=python
)
echo ===============================================================
echo   VisionGuard AI - He thong Canh bao An toan Lao dong Cong truong
echo   Dang khoi dong tai http://127.0.0.1:8000
echo ===============================================================
start "" http://127.0.0.1:8000
"%PY%" -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
pause
