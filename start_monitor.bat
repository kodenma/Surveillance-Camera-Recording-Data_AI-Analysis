@echo off
setlocal
cd /d "%~dp0"

set "VENV_DIR=%LOCALAPPDATA%\SurveillanceAIMonitor\venv"
if exist "%~dp0.venv\Scripts\pythonw.exe" (
  set "VENV_DIR=%~dp0.venv"
)

if not exist "%VENV_DIR%\Scripts\pythonw.exe" (
  echo [ERROR] Python virtual environment not found.
  echo Please run setup_windows.bat first.
  pause
  exit /b 1
)

if "%~1"=="" (
  start "" "%VENV_DIR%\Scripts\pythonw.exe" "%~dp0yolo_ai_monitor_gui.py"
) else (
  "%VENV_DIR%\Scripts\python.exe" "%~dp0yolo_ai_monitor_gui.py" %*
)
endlocal
