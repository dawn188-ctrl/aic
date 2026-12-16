@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "NO_PROXY=127.0.0.1,localhost,::1"
set "HTTP_PROXY="
set "HTTPS_PROXY="
set "ALL_PROXY="
".venv312\Scripts\python.exe" -B vla_textnav\vla_main.py %*
pause
