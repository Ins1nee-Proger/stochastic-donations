@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Запускаю сервер API на http://127.0.0.1:8000 ...
start "Donation API" cmd /k python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
timeout /t 3 /nobreak >nul
echo Запускаю веб-інтерфейс...
python -m streamlit run app.py
pause
