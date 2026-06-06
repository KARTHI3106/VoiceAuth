@echo off
setlocal
title VoiceAuth API Server

echo ===============================================================================
echo Starting VoiceAuth API Server...
echo ===============================================================================
echo.

REM Check if venv exists
if not exist venv (
    echo [ERROR] Virtual environment not found!
    echo Please run 'setup_local.bat' first.
    echo.
    pause
    exit /b 1
)

echo Activating virtual environment...
call venv\Scripts\activate.bat

if %errorlevel% neq 0 (
    echo [ERROR] Failed to activate virtual environment.
    pause
    exit /b 1
)

REM Check for FFmpeg
echo Checking for FFmpeg...
ffmpeg -version >nul 2>&1
if %errorlevel% neq 0 (
    echo [WARNING] FFmpeg not found in PATH!
    echo Audio processing may fail.
    echo Please install FFmpeg and add it to your PATH.
    echo.
    echo Download from: https://www.gyan.dev/ffmpeg/builds/
    echo.
)

echo.
echo Server Configuration:
echo   - Port: 8000
echo   - Host: localhost
echo   - Docs: http://localhost:8000/docs
echo.
echo Press Ctrl+C to stop the server.
echo.
echo ===============================================================================
echo.

REM Start the server
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Server failed to start!
    echo Check the error messages above.
    echo.
    pause
    exit /b 1
)

pause
