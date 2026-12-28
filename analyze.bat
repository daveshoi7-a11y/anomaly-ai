@echo off
setlocal
rem Analyze a Python project. Drag a folder onto this file, or double-click it and paste a path.
rem Runs: measure functions -> detect anomalies -> build code search index (in WSL Ubuntu).

set "DISTRO=Ubuntu"
set "PYTHON=~/.venvs/code-ai/bin/python"

set "TARGET=%~1"
if "%TARGET%"=="" set /p "TARGET=Folder to analyze (paste a path or drag the folder here, then press Enter): "
set "TARGET=%TARGET:"=%"
if "%TARGET%"=="" (
    echo No folder given.
    pause
    exit /b 1
)
if not exist "%TARGET%\" (
    echo Not a folder: %TARGET%
    pause
    exit /b 1
)

for /f "delims=" %%i in ('wsl -d %DISTRO% wslpath -a "%TARGET%"') do set "WSL_TARGET=%%i"
for /f "delims=" %%i in ('wsl -d %DISTRO% wslpath -a "%~dp0."') do set "WSL_PROJECT=%%i"

echo.
echo Analyzing: %TARGET%
echo This can take a few minutes for large projects.
echo.
wsl -d %DISTRO% --cd "%WSL_PROJECT%" -- %PYTHON% -W ignore src/pipeline.py --path "%WSL_TARGET%"
if errorlevel 1 (
    echo.
    echo Analysis failed - see the messages above.
    pause
    exit /b 1
)

echo.
if defined NO_DASHBOARD_PROMPT exit /b 0
choice /m "Open the dashboard now"
if errorlevel 2 exit /b 0
call "%~dp0dashboard.bat"
