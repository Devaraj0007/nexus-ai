@echo off
title Stop Nexus

echo.
echo   Stopping Nexus...

rem Free the two ports Nexus uses, then close its console windows.
for %%P in (8000 3000) do (
    for /f "tokens=5" %%A in ('netstat -ano ^| findstr ":%%P" ^| findstr "LISTENING"') do (
        echo   [stop] Port %%P - terminating PID %%A
        taskkill /PID %%A /F >nul 2>nul
    )
)

taskkill /FI "WINDOWTITLE eq Nexus Backend*" /F >nul 2>nul
taskkill /FI "WINDOWTITLE eq Nexus Interface*" /F >nul 2>nul

echo   Nexus stopped.
timeout /t 2 /nobreak >nul
