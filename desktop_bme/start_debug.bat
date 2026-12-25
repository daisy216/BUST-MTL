@echo off
title Breast Diagnosis - Debug

echo ============================================
echo   Debug Mode
echo ============================================
echo.

cd /d "%~dp0"
echo [0] Working dir: %cd%
echo.

set "PYTHON_EXE="
if exist "%~dp0python_runtime\python.exe" (
    set "PYTHON_EXE=%~dp0python_runtime\python.exe"
    echo [1] Bundled Python: %PYTHON_EXE%
) else (
    where python >nul 2>&1 || (echo [FAIL] Python not found & pause & exit /b 1)
    for /f "delims=" %%i in ('where python') do set "PYTHON_EXE=%%i"
    echo [1] System Python: %PYTHON_EXE%
)

echo [2] Python version:
"%PYTHON_EXE%" --version
if errorlevel 1 (echo [FAIL] Python broken & pause & exit /b 1)
echo.

echo [3] Model check:
if exist "%~dp0model\best_multitask.pth" (echo [OK] model\best_multitask.pth) else (echo [FAIL] Missing & pause & exit /b 1)
echo.

echo [4] Starting server...
echo.
echo ********************************************
echo   URL: http://127.0.0.1:61253
echo ********************************************
echo.

"%PYTHON_EXE%" -u server.py --port 61253

echo.
echo [Server stopped]
pause
