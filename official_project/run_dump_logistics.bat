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

set "PY_EXE="
if exist "..\.venv310\python.exe" set "PY_EXE=..\.venv310\python.exe"
if not defined PY_EXE if exist ".venv312\Scripts\python.exe" set "PY_EXE=.venv312\Scripts\python.exe"
if not defined PY_EXE if exist ".venv\Scripts\python.exe" set "PY_EXE=.venv\Scripts\python.exe"

if not defined PY_EXE (
    echo [ERROR] Python interpreter not found. Expected ..\.venv310\python.exe
    pause
    exit /b 1
)

echo [AIC] Factory-Warehouse Multi-Agent Probe (127.0.0.1:9100, read-only)...
echo [AIC] Default: connect mode. For active-connect scene packages, pass --listen.
"%PY_EXE%" -B dump_logistics.py %*
pause
endlocal
