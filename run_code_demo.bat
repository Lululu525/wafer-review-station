@echo off
cd /d "%~dp0"
title Wafer code demo (Jupyter) - close this window to stop
rem 優先用裝有 PyTorch 的環境（可以現場推論）；沒有的話用 Anaconda，notebook 會改用預先算好的預測
set "CONDA=%USERPROFILE%\anaconda3"
set "PATH=%CONDA%;%CONDA%\Scripts;%CONDA%\Library\bin;%PATH%"
rem venv 裡沒有 Jupyter 的網頁檔案，指回 Anaconda 的，否則頁面會一片空白
set "JUPYTER_PATH=%CONDA%\share\jupyter"
set "JUPYTERLAB_DIR=%CONDA%\share\jupyter\lab"
set "PY=%USERPROFILE%\Desktop\wafer_gpu\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%CONDA%\python.exe"
echo 使用 Python：%PY%
echo 瀏覽器會自動打開 Jupyter；Demo 期間不要關掉這個視窗。
"%PY%" -m notebook 02_live_demo.ipynb
if errorlevel 1 (
  echo.
  echo [錯誤] Jupyter 沒有啟動成功，請把上面的訊息拍照給組員。
  pause
)
