@echo off
title FloodLens - UAV Flood Scene Analysis
cd /d "%~dp0"
echo.
echo ============================================
echo FloodLens - UAV Flood Scene Analysis
echo ============================================
echo.
echo Starting FastAPI and loading your trained models...
echo This may take a few minutes on the first run.
echo.
echo Open: http://127.0.0.1:8000
echo.
python -m uvicorn backend.server:app --host 127.0.0.1 --port 8000
pause
