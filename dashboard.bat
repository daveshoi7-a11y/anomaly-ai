@echo off
setlocal
rem Start the dashboard (in WSL Ubuntu) and open it in the browser.
rem Close this window to stop the dashboard.

set "DISTRO=Ubuntu"
set "STREAMLIT=~/.venvs/code-ai/bin/streamlit"
set "PORT=8501"

for /f "delims=" %%i in ('wsl -d %DISTRO% wslpath -a "%~dp0."') do set "WSL_PROJECT=%%i"

echo Starting the dashboard at http://localhost:%PORT%
echo Close this window to stop it.
echo.
if not defined NO_BROWSER start "" cmd /c "timeout /t 8 /nobreak >nul & start http://localhost:%PORT%"
wsl -d %DISTRO% --cd "%WSL_PROJECT%" -- %STREAMLIT% run app.py --server.headless true --server.port %PORT% --browser.gatherUsageStats false
if errorlevel 1 (
    echo.
    echo The dashboard stopped with an error. If the port is busy, it may already be running:
    echo open http://localhost:%PORT% in your browser.
    pause
)
