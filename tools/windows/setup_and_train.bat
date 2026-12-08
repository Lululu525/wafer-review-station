@echo off
cd /d "%~dp0"
set "LOG=%~dp0train_log.txt"
echo START %date% %time% > "%LOG%"
if not exist ".venv\Scripts\python.exe" (
  echo [1/4] creating venv >> "%LOG%"
  "%USERPROFILE%\anaconda3\python.exe" -m venv --system-site-packages .venv >> "%LOG%" 2>&1
)
".venv\Scripts\python.exe" -c "import torch" 2>nul
if errorlevel 1 (
  echo [2/4] installing torch cu126 >> "%LOG%"
  ".venv\Scripts\python.exe" -m pip install --progress-bar off torch --index-url https://download.pytorch.org/whl/cu126 >> "%LOG%" 2>&1
)
echo [3/4] checking GPU >> "%LOG%"
".venv\Scripts\python.exe" -c "import torch;print('torch',torch.__version__,'CUDA',torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" >> "%LOG%" 2>&1
set "WAFER_DATA=%~dp0data\LSWMD.pkl"
set WAFER_IMG=64
set WAFER_EPOCHS=15
set WAFER_NONE_CAP=30000
set WAFER_UNL_N=30000
set "WAFER_OUT=%~dp0artifacts"
set MPLBACKEND=Agg
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
echo [4/4] training >> "%LOG%"
".venv\Scripts\python.exe" run_notebook_as_script.py 01_train_wm811k.ipynb >> "%LOG%" 2>&1
echo FINISHED %date% %time% >> "%LOG%"
