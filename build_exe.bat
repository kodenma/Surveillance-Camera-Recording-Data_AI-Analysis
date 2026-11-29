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

echo [1/4] Checking PyInstaller...
"%VENV_DIR%\Scripts\pip.exe" install --upgrade pyinstaller

if /i "%~1"=="--full" goto :BUILD_FULL

echo [2/4] Building ULTRA-LIGHTWEIGHT On-Demand Launcher EXE (~15MB ZIP)...
"%VENV_DIR%\Scripts\pyinstaller.exe" ^
  --noconfirm ^
  --clean ^
  --onedir ^
  --windowed ^
  --noupx ^
  --name "SurveillanceAIMonitor" ^
  --workpath "%TEMP%\SurveillanceAIMonitor_build" ^
  --paths "%APP_DIR%" ^
  --exclude-module torch ^
  --exclude-module torchvision ^
  --exclude-module openvino ^
  --exclude-module ultralytics ^
  --exclude-module cv2 ^
  --exclude-module numpy ^
  --exclude-module scipy ^
  --exclude-module matplotlib ^
  --exclude-module PIL ^
  --exclude-module customtkinter ^
  --exclude-module polars ^
  --exclude-module psutil ^
  --exclude-module requests ^
  --exclude-module pytest ^
  "%APP_DIR%\launcher.py"

if errorlevel 1 (
  echo [ERROR] PyInstaller build failed.
  pause
  exit /b 1
)

echo [3/4] Staging clean app source and license notices into dist\SurveillanceAIMonitor ...
set "DIST_ROOT=%APP_DIR%\dist\SurveillanceAIMonitor"
set "DIST_APP=%DIST_ROOT%\app"
if exist "%DIST_APP%" rmdir /s /q "%DIST_APP%"
mkdir "%DIST_APP%\surveillance_monitor"
copy /y "%APP_DIR%\LICENSE" "%DIST_ROOT%\" >nul
copy /y "%APP_DIR%\THIRD_PARTY_NOTICES.md" "%DIST_ROOT%\" >nul
copy /y "%APP_DIR%\yolo_ai_monitor_gui.py" "%DIST_APP%\" >nul
copy /y "%APP_DIR%\yolo_ai_monitor_gui_beta.py" "%DIST_APP%\" >nul
copy /y "%APP_DIR%\launcher.py" "%DIST_APP%\" >nul
copy /y "%APP_DIR%\requirements.txt" "%DIST_APP%\" >nul
copy /y "%APP_DIR%\LICENSE" "%DIST_APP%\" >nul
copy /y "%APP_DIR%\THIRD_PARTY_NOTICES.md" "%DIST_APP%\" >nul
copy /y "%APP_DIR%\README.md" "%DIST_APP%\" >nul
copy /y "%APP_DIR%\surveillance_monitor\*.py" "%DIST_APP%\surveillance_monitor\" >nul

echo [4/4] Smoke test and creating Release ZIP...
"%APP_DIR%\dist\SurveillanceAIMonitor\SurveillanceAIMonitor.exe" --help >nul 2>&1
if errorlevel 1 (
  echo [WARNING] Smoke check returned non-zero exit code.
) else (
  echo [OK] EXE smoke check passed!
)

if exist "%DIST_APP%\surveillance_monitor\__pycache__" rmdir /s /q "%DIST_APP%\surveillance_monitor\__pycache__"
if exist "%DIST_APP%\__pycache__" rmdir /s /q "%DIST_APP%\__pycache__"

powershell -NoProfile -Command "if (Test-Path '%APP_DIR%\dist\SurveillanceAIMonitor-v2.0.1-win64.zip') { Remove-Item '%APP_DIR%\dist\SurveillanceAIMonitor-v2.0.1-win64.zip' -Force }; Compress-Archive -Path '%APP_DIR%\dist\SurveillanceAIMonitor' -DestinationPath '%APP_DIR%\dist\SurveillanceAIMonitor-v2.0.1-win64.zip' -CompressionLevel Optimal"

echo.
echo Build succeeded:
echo   EXE : dist\SurveillanceAIMonitor\SurveillanceAIMonitor.exe
echo   ZIP : dist\SurveillanceAIMonitor-v2.0.1-win64.zip
echo Note: OpenVINO and NVIDIA CUDA (13/12.8 auto-selected) are downloaded on-demand on first launch or from GUI.
echo       Run "build_exe.bat --full" if you need an offline all-in-one bundle.
pause
exit /b 0

:BUILD_FULL
echo [2/4] Building OFFLINE FULL Windows EXE (includes PyTorch + OpenVINO)...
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
  --exclude-module polars ^
  "%APP_DIR%\yolo_ai_monitor_gui.py"

if errorlevel 1 (
  echo [ERROR] PyInstaller full build failed.
  pause
  exit /b 1
)

echo [3/4] Running full EXE smoke check (--help)...
"%APP_DIR%\dist\SurveillanceAIMonitor\SurveillanceAIMonitor.exe" --help >nul 2>&1
if errorlevel 1 (
  echo [WARNING] Smoke check returned non-zero exit code.
) else (
  echo [OK] Full EXE smoke check passed!
)

echo.
echo Full offline build succeeded: dist\SurveillanceAIMonitor\SurveillanceAIMonitor.exe
pause
endlocal
