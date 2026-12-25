@echo off
cd /d "%~dp0"
set "VENV=%LOCALAPPDATA%\DigitVisionEnv"

echo [1/4] Installing Microsoft Visual C++ runtime (click Yes if asked)...
winget install --id Microsoft.VCRedist.2015+.x64 -e --accept-source-agreements --accept-package-agreements

echo [2/4] Creating a clean Python 3.12 environment...
if not exist "%VENV%\Scripts\python.exe" py -3.12 -m venv "%VENV%"
if not exist "%VENV%\Scripts\python.exe" python -m venv "%VENV%"
if not exist "%VENV%\Scripts\python.exe" goto failed

echo [3/4] Installing packages (this can take several minutes)...
"%VENV%\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed

"%VENV%\Scripts\python.exe" -c "import tensorflow as tf; print('TensorFlow', tf.__version__, 'OK')"
if errorlevel 1 goto failed

echo [4/4] Starting DigitVision...
"%VENV%\Scripts\python.exe" -m streamlit run main.py
pause
exit /b

:failed
echo.
echo Setup failed. Restart the computer and run this file again.
echo If it still fails, send a screenshot of this window.
pause
