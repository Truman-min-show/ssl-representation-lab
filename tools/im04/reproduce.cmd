@echo off
cd /d "%~dp0" || exit /b 1
if exist "..\..\private\im04\.venv\Scripts\python.exe" (
    "..\..\private\im04\.venv\Scripts\python.exe" reproduce.py %*
    goto finish
)
py -3.11 --version >nul 2>nul
if errorlevel 1 (
    python reproduce.py %*
) else (
    py -3.11 reproduce.py %*
)
:finish
set "rc=%errorlevel%"
pause
exit /b %rc%
