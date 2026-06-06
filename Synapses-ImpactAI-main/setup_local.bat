@echo off
setlocal
title VoiceAuth - Local Setup

echo ===============================================================================
echo VoiceAuth API - Local Setup Script
echo ===============================================================================
echo.

REM Check for Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is not installed or not in PATH.
    echo Please install Python 3.11+ from https://www.python.org/downloads/
    pause
    exit /b 1
)

echo [1/4] Creating virtual environment...
if not exist venv (
    python -m venv venv
    echo       Created 'venv' directory.
) else (
    echo       'venv' already exists, skipping creation.
)

echo.
echo [2/4] Installing dependencies...
call venv\Scripts\activate.bat
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo [ERROR] Failed to install dependencies.
    pause
    exit /b 1
)

echo.
echo [3/4] Setting up environment...
if not exist .env (
    if exist .env.example (
        copy .env.example .env >nul
        echo       Created .env from template.
    ) else (
        echo [WARNING] .env.example not found. Creating empty .env.
        type nul > .env
    )
) else (
    echo       .env already exists.
)

echo.
echo [4/4] Generating API Key...
python scripts/generate_api_key.py --save

echo.
echo ===============================================================================
echo Setup Complete!
echo ===============================================================================
echo.
echo [IMPORTANT] FFmpeg Requirement:
echo This project requires FFmpeg for audio processing.
echo.
echo 1. Download FFmpeg from: https://gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip
echo 2. Extract the ZIP file.
echo 3. Add the 'bin' folder (containing ffmpeg.exe) to your System PATH.
echo.
echo If you have already done this, you are ready to go!
echo.
echo To run the server: double-click 'run_server.bat'
echo.
pause
