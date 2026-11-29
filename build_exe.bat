@echo off
setlocal
set "APP_DIR=%~dp0"
if "%APP_DIR:~-1%"=="\" set "APP_DIR=%APP_DIR:~0,-1%"
cd /d "%APP_DIR%"

set "VENV_DIR=%LOCALAPPDATA%\SurveillanceAIMonitor\venv"
if exist "%APP_DIR%\.venv\Scripts\python.exe" (
  set "VENV_DIR=%APP_DIR%\.venv"
)

if not exist "%VENV_DIR%\Scripts\python.exe" (
  echo [ERROR] Virtual environment not found. Please run setup_windows.bat first.
  pause
  exit /b 1
)

echo [1/3] Checking PyInstaller...
"%VENV_DIR%\Scripts\pip.exe" install --upgrade pyinstaller

echo [2/3] Building Windows EXE (onedir, --noupx for Torch/OpenVINO DLL safety)...
"%VENV_DIR%\Scripts\pyinstaller.exe" ^
  --noconfirm ^
  --clean ^
  --onedir ^
  --windowed ^
  --noupx ^
  --name "SurveillanceAIMonitor" ^
  --workpath "%TEMP%\SurveillanceAIMonitor_build" ^
  --paths "%APP_DIR%" ^
  --collect-all customtkinter ^
  --collect-all ultralytics ^
  --collect-all openvino ^
  --collect-all cv2 ^
  --collect-submodules surveillance_monitor ^
  --hidden-import PIL._tkinter_finder ^
  --exclude-module pytest ^
  "%APP_DIR%\yolo_ai_monitor_gui.py"

if errorlevel 1 (
  echo [ERROR] PyInstaller build failed.
  pause
  exit /b 1
)

echo [3/3] Running EXE smoke check (--help)...
"%APP_DIR%\dist\SurveillanceAIMonitor\SurveillanceAIMonitor.exe" --help >nul 2>&1
if errorlevel 1 (
  echo [WARNING] Smoke check returned non-zero exit code.
) else (
  echo [OK] EXE smoke check passed!
)

echo.
echo Build succeeded: dist\SurveillanceAIMonitor\SurveillanceAIMonitor.exe
echo IMPORTANT: Copy the ENTIRE dist\SurveillanceAIMonitor folder when moving to another PC.
echo            Do NOT copy only the .exe file without the _internal folder.
pause
endlocal
