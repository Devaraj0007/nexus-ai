@echo off
setlocal EnableDelayedExpansion
title Nexus Launcher

rem ---------------------------------------------------------------
rem  Nexus — start the backend and the desktop interface.
rem  First run performs setup automatically.
rem ---------------------------------------------------------------

cd /d "%~dp0"

echo.
echo   ==========================================
echo     NEXUS - AI Desktop Operating Environment
echo   ==========================================
echo.

rem ---- 1. Python ------------------------------------------------
if not exist ".venv\Scripts\python.exe" (
    echo   [setup] Creating the Python environment...
    where python >nul 2>nul
    if errorlevel 1 (
        echo   [error] Python is not on PATH. Install Python 3.11+ and try again.
        pause
        exit /b 1
    )
    python -m venv .venv
    if errorlevel 1 (
        echo   [error] Could not create the virtual environment.
        pause
        exit /b 1
    )
    .venv\Scripts\python.exe -m pip install --upgrade pip -q
    echo   [setup] Installing Python dependencies. This takes a few minutes...
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    if errorlevel 1 (
        echo   [error] Dependency installation failed.
        pause
        exit /b 1
    )
    echo   [setup] Downloading the browser engine...
    .venv\Scripts\python.exe -m playwright install chromium
)

rem ---- 2. Configuration -----------------------------------------
if not exist ".env" (
    echo   [setup] Creating .env from the template.
    copy /y ".env.example" ".env" >nul
    echo.
    echo   [note] Add your NVIDIA_API_KEY to .env to enable AI planning.
    echo          Deterministic commands work without it.
    echo.
)

rem ---- 3. Frontend ----------------------------------------------
if not exist "frontend\node_modules" (
    echo   [setup] Installing frontend dependencies...
    where npm >nul 2>nul
    if errorlevel 1 (
        echo   [error] Node.js is not on PATH. Install Node 18+ and try again.
        pause
        exit /b 1
    )
    pushd frontend
    call npm install --no-audit --no-fund
    popd
)

if not exist "frontend\.next" (
    echo   [setup] Building the interface...
    pushd frontend
    call npm run build
    popd
)

rem ---- 4. Launch -------------------------------------------------
echo   [start] Backend  -^> http://127.0.0.1:8000
start "Nexus Backend" /min cmd /c ""%~dp0.venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --app-dir "%~dp0backend""

echo   [start] Waiting for the backend to come up...
set /a tries=0
:waitloop
set /a tries+=1
timeout /t 1 /nobreak >nul
powershell -NoProfile -Command "try{ $null = Invoke-RestMethod http://127.0.0.1:8000/api/health -TimeoutSec 2; exit 0 } catch { exit 1 }" >nul 2>nul
if errorlevel 1 (
    if !tries! lss 30 goto waitloop
    echo   [warn] The backend did not answer in time. Check the Nexus Backend window.
) else (
    echo   [ok]    Backend is healthy.
)

echo   [start] Interface -^> http://localhost:3000
start "Nexus Interface" /min cmd /c "cd /d "%~dp0frontend" && npm run start"

timeout /t 5 /nobreak >nul
start "" http://localhost:3000

echo.
echo   Nexus is running.
echo     Interface : http://localhost:3000
echo     API docs  : http://127.0.0.1:8000/docs
echo.
echo   Close the "Nexus Backend" and "Nexus Interface" windows to stop,
echo   or run stop_nexus.bat.
echo.
pause
