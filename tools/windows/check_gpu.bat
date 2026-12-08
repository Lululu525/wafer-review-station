@echo off
cd /d "%~dp0"
echo ==== nvidia-smi ==== > check_log.txt
nvidia-smi >> check_log.txt 2>&1
echo ==== anaconda python ==== >> check_log.txt
"%USERPROFILE%\anaconda3\python.exe" -c "import sys,numpy,pandas;print(sys.version);print(numpy.__version__,pandas.__version__)" >> check_log.txt 2>&1
"%USERPROFILE%\anaconda3\python.exe" -c "import torch;print(torch.__version__,torch.cuda.is_available())" >> check_log.txt 2>&1
echo ==== py launcher ==== >> check_log.txt
where python >> check_log.txt 2>&1
echo DONE >> check_log.txt
