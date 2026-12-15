@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "NO_PROXY=127.0.0.1,localhost,::1"
set "HTTP_PROXY="
set "HTTPS_PROXY="
set "ALL_PROXY="

set "APP_PY="
if defined VIRTUAL_ENV if exist "%VIRTUAL_ENV%\Scripts\python.exe" (
    "%VIRTUAL_ENV%\Scripts\python.exe" -c "import metacar_multiagent" >nul 2>&1 && set "APP_PY=%VIRTUAL_ENV%\Scripts\python.exe"
)
if not defined APP_PY if exist ".venv312\Scripts\python.exe" (
    ".venv312\Scripts\python.exe" -c "import metacar_multiagent" >nul 2>&1 && set "APP_PY=%CD%\.venv312\Scripts\python.exe"
)
if not defined APP_PY if exist ".venv_logistics\Scripts\python.exe" (
    ".venv_logistics\Scripts\python.exe" -c "import metacar_multiagent" >nul 2>&1 && set "APP_PY=%CD%\.venv_logistics\Scripts\python.exe"
)
if not defined APP_PY if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import metacar_multiagent" >nul 2>&1 && set "APP_PY=%CD%\.venv\Scripts\python.exe"
)
if not defined APP_PY (
    for /d %%D in ("%CD%\*") do (
        if not defined APP_PY if exist "%%D\.venv312\Scripts\python.exe" (
            "%%D\.venv312\Scripts\python.exe" -c "import metacar_multiagent" >nul 2>&1 && set "APP_PY=%%D\.venv312\Scripts\python.exe"
        )
        if not defined APP_PY (
            for /d %%E in ("%%D\*") do (
                if not defined APP_PY if exist "%%E\.venv312\Scripts\python.exe" (
                    "%%E\.venv312\Scripts\python.exe" -c "import metacar_multiagent" >nul 2>&1 && set "APP_PY=%%E\.venv312\Scripts\python.exe"
                )
            )
        )
    )
)
if not defined APP_PY set "APP_PY=python"

echo Using Python: %APP_PY%
"%APP_PY%" -B "%CD%\logistics\main.py" %*
set "STATUS=%ERRORLEVEL%"
pause
exit /b %STATUS%
