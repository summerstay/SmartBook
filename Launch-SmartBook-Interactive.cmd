@echo off
setlocal
cd /d "%~dp0"

py -3 code\launch_interactive_viewer.py
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo Launcher failed.
    pause
)

exit /b %EXIT_CODE%
