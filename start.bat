@echo off
REM SmartSwingAgent — Start backend + frontend
REM Run from the SmartSwingAgent root directory

echo [SmartSwingAgent] Starting...

REM Create required folders
if not exist logs mkdir logs
if not exist data mkdir data
if not exist data\ml_models mkdir data\ml_models

REM Start FastAPI backend in a new window
start "SmartSwing Backend" cmd /k "cd /d %~dp0 && python -m uvicorn backend.api.main:app --host 0.0.0.0 --port 8000 --reload"

REM Wait 2 seconds for backend to initialize
timeout /t 2 /nobreak > nul

REM Start Vite frontend in a new window
start "SmartSwing Frontend" cmd /k "cd /d %~dp0\frontend && npm run dev"

echo.
echo [SmartSwingAgent] Services started:
echo   Backend  ^> http://localhost:8000
echo   Frontend ^> http://localhost:5173
echo   API docs ^> http://localhost:8000/docs
echo.
echo Press any key to start the scheduler (or close this window to skip)
pause > nul

python scheduler.py
