@echo off
title SmartSwingAgent
cd /d "%~dp0"

echo.
echo  =========================================
echo   SmartSwingAgent -- Starting Services
echo  =========================================
echo.

REM Create required folders
if not exist logs        mkdir logs
if not exist data        mkdir data
if not exist data\ml_models mkdir data\ml_models

REM Start backend
echo  [1/3] Starting backend (port 8003)...
start "SmartSwing Backend" cmd /k "cd /d "%~dp0" && uvicorn backend.api.main:app --host 0.0.0.0 --port 8003 --reload"

REM Wait until backend responds
echo  [2/3] Waiting for backend...
:wait_loop
timeout /t 2 /nobreak >nul
curl -s http://localhost:8003/health >nul 2>&1
if errorlevel 1 goto wait_loop
echo         Backend is ready!

REM Start frontend
echo  [3/3] Starting frontend (port 5173)...
start "SmartSwing Frontend" cmd /k "cd /d "%~dp0\frontend" && npm run dev"

REM Give Vite a moment then open browser
timeout /t 3 /nobreak >nul
start http://localhost:5173

echo.
echo  =========================================
echo   Dashboard : http://localhost:5173
echo   API docs  : http://localhost:8003/docs
echo  =========================================
echo.
echo  Tip: Use the "Backfill and Reload" button on the dashboard
echo  after updating BestOptions or StockPriceHistory tables.
echo.
echo  Press any key to also start the scheduler (optional),
echo  or close this window -- services keep running.
pause >nul

python scheduler.py
