#!/bin/bash

# VoiceAuth API - Mac/Linux Setup Script

echo "==============================================================================="
echo "VoiceAuth API - Setup (Mac/Linux)"
echo "==============================================================================="

# Check for Python 3
if ! command -v python3 &> /dev/null; then
    echo "[ERROR] Python 3 is not installed."
    echo "   Please install Python 3.9+ (brew install python)"
    exit 1
fi

# Check for FFmpeg
if ! command -v ffmpeg &> /dev/null; then
    echo "[WARNING] FFmpeg is not installed."
    echo "   It is required for audio processing."
    echo "   Please install it: brew install ffmpeg"
    echo "   (The script will continue, but audio processing might fail)"
    sleep 3
fi

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# Install dev dependencies
echo "Installing dev dependencies..."
pip install -r requirements-dev.txt

# Generate API Key
echo "Generating API Key..."
export PYTHONPATH=$PYTHONPATH:.
python3 scripts/generate_api_key.py

echo ""
echo "==============================================================================="
echo "[OK] Setup Complete!"
echo "==============================================================================="
echo ""
echo "To start the server, run:"
echo "   ./run_server.sh"
echo ""
