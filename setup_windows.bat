@echo off
setlocal
cd /d "%~dp0"

echo ==================================================
echo  Surveillance AI Monitor - Windows Setup
echo ==================================================

set "PY_EXE="
set "PY_ARGS="
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
  set "PY_EXE=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
)
if not defined PY_EXE (
  where py >nul 2>&1
  if %errorlevel%==0 (
    py -3.12 -V >nul 2>&1
    if %errorlevel%==0 (
      set "PY_EXE=py"
      set "PY_ARGS=-3.12"
    )
  )
)
if not defined PY_EXE (
  where python >nul 2>&1
  if %errorlevel%==0 (
    python -V >nul 2>&1
    if %errorlevel%==0 set "PY_EXE=python"
  )
)

if not defined PY_EXE (
  echo [ERROR] Python 3.10-3.12 was not found.
  echo Install Python 3.12 via PowerShell:
  echo   winget install -e --id Python.Python.3.12 --scope user
  pause
  exit /b 1
)

rem Avoid Windows 260-char MAX_PATH issue by placing venv under LOCALAPPDATA
set "VENV_DIR=%LOCALAPPDATA%\SurveillanceAIMonitor\venv"
echo [1/4] Creating Python virtual environment: %VENV_DIR%
if not exist "%VENV_DIR%\Scripts\python.exe" (
  if not exist "%LOCALAPPDATA%\SurveillanceAIMonitor" mkdir "%LOCALAPPDATA%\SurveillanceAIMonitor"
  "%PY_EXE%" %PY_ARGS% -m venv "%VENV_DIR%"
  if errorlevel 1 (
    echo [ERROR] Failed to create virtual environment.
    pause
    exit /b 1
  )
)

echo [2/4] Upgrading pip...
"%VENV_DIR%\Scripts\python.exe" -m pip install --upgrade pip

echo [3/4] Installing PyTorch...
where nvidia-smi >nul 2>&1
if %errorlevel%==0 (
  echo NVIDIA GPU detected. Installing PyTorch with CUDA 12.8...
  "%VENV_DIR%\Scripts\pip.exe" install torch torchvision --index-url https://download.pytorch.org/whl/cu128
) else (
  echo No NVIDIA GPU detected. Installing standard PyTorch...
  "%VENV_DIR%\Scripts\pip.exe" install torch torchvision
)

echo [4/4] Installing dependencies from requirements.txt...
"%VENV_DIR%\Scripts\pip.exe" install -r "%~dp0requirements.txt"
if errorlevel 1 (
  echo [ERROR] Dependency installation failed.
  pause
  exit /b 1
)

echo.
echo ==================================================
echo  Setup completed! Run start_monitor.bat to launch.
echo ==================================================
pause
endlocal
