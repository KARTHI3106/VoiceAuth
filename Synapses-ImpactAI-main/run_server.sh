#!/bin/bash

# VoiceAuth API - Run Script (Mac/Linux)

echo "==============================================================================="
echo "Starting VoiceAuth API Server..."
echo "==============================================================================="

# Check if venv exists
if [ ! -d "venv" ]; then
    echo "[ERROR] Virtual environment not found."
    echo "   Please run ./setup_local.sh first."
    exit 1
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Check for FFmpeg
if ! command -v ffmpeg &> /dev/null; then
    echo "[WARNING] FFmpeg is not installed. Audio processing may fail."
    echo "   Install with: brew install ffmpeg"
fi

echo ""
echo "Server Configuration:"
echo "  - Port: 8000"
echo "  - Host: localhost"
echo "  - Docs: http://localhost:8000/docs"
echo ""
echo "Press Ctrl+C to stop the server."
echo ""
echo "==============================================================================="

# Add current directory to PYTHONPATH to fix import errors on some systems
export PYTHONPATH=$PYTHONPATH:.

# Run server with auto-reload
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
