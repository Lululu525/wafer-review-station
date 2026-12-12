@echo off
cd /d "%~dp0"
title Wafer Review Station DEMO - close this window to stop
set "PY=%USERPROFILE%\anaconda3\python.exe"
if not exist "%PY%" set "PY=python"
if not exist ".venv\Scripts\python.exe" (
  echo [First run] Creating environment...
  "%PY%" -m venv --system-site-packages .venv
)
".venv\Scripts\python.exe" -c "import streamlit, plotly, onnxruntime" 2>nul
if errorlevel 1 (
  echo [Setup] Installing streamlit, plotly and onnxruntime. Needs internet, about 1-3 minutes...
  ".venv\Scripts\python.exe" -m pip install --progress-bar off streamlit plotly pillow onnxruntime > setup_log.txt 2>&1
)
set STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
echo Starting... the browser will open http://localhost:8501 in a few seconds.
echo Keep this window open during the demo. Close it to stop.
start "" cmd /c "timeout /t 8 >nul & start http://localhost:8501"
".venv\Scripts\python.exe" -m streamlit run app.py --server.headless true --server.port 8501 > demo_log.txt 2>&1
