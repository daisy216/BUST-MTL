@echo off
title Breast Tumor Diagnosis System

echo ============================================
echo   Breast Tumor Ultrasound Diagnosis System
echo ============================================
echo.

cd /d "%~dp0"

set "PYTHON_EXE="
if exist "%~dp0python_runtime\python.exe" (
    set "PYTHON_EXE=%~dp0python_runtime\python.exe"
    echo [OK] Using bundled Python runtime
) else (
    echo [INFO] Bundled runtime not found, trying system Python...
    where python >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] Python not found.
        pause
        exit /b 1
    )
    for /f "delims=" %%i in ('where python') do set "PYTHON_EXE=%%i"
    echo [OK] Using: %PYTHON_EXE%
)
echo.

if not exist "%~dp0model\best_multitask.pth" (
    echo [ERROR] Model file not found: model\best_multitask.pth
    pause
    exit /b 1
)
echo [OK] Model files found
echo.

echo [Starting] Loading model, please wait...
echo.
echo ********************************************
echo   Open http://127.0.0.1:61253
echo   Press Ctrl+C to stop
echo ********************************************
echo.

start http://127.0.0.1:61253

"%PYTHON_EXE%" -u server.py --port 61253

if errorlevel 1 (
    echo.
    echo [ERROR] Server failed to start!
    pause
)
