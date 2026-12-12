@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 啟動遊戲：瀏覽器會打開 http://localhost:8000 ，玩完關掉這個視窗即可。
start "" http://localhost:8000
python -m http.server 8000
