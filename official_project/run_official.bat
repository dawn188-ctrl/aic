@echo off
setlocal
cd /d "%~dp0"

set "NO_PROXY=127.0.0.1,localhost,::1"
set "no_proxy=127.0.0.1,localhost,::1"
set "HTTP_PROXY="
set "HTTPS_PROXY="
set "ALL_PROXY="
set "http_proxy="
set "https_proxy="
set "all_proxy="

echo [AIC] Starting official controller using local .venv (127.0.0.1:5061/5063)...
".venv\Scripts\python.exe" -B main.py %*
pause
endlocal
