"""
Test script to send MP3 audio to VoiceAuth API.
This script shows you how to:
1. Read an MP3 file
2. Convert it to Base64
3. Send it to the API
4. Get the detection result
"""

import base64
import json
import sys
from pathlib import Path

import requests


def encode_mp3_to_base64(mp3_file_path: str) -> str:
    """
    Read an MP3 file and convert it to Base64.

    Args:
        mp3_file_path: Path to the MP3 file

    Returns:
        Base64-encoded string
    """
    with open(mp3_file_path, "rb") as audio_file:
        audio_bytes = audio_file.read()
        base64_audio = base64.b64encode(audio_bytes).decode("utf-8")
    return base64_audio


def detect_voice(
    mp3_file_path: str,
    language: str = "English",
    api_key: str = None,
    api_url: str = "http://localhost:8000/api/voice-detection",
) -> dict:
    """
    Send MP3 file to VoiceAuth API for detection.

    Args:
        mp3_file_path: Path to MP3 file
        language: One of: Tamil, English, Hindi, Malayalam, Telugu
        api_key: Your API key (from .env file)
        api_url: API endpoint URL

    Returns:
        API response as dictionary
    """
    print(f"\n{'='*60}")
    print(f"VoiceAuth API - Voice Detection Test")
    print(f"{'='*60}\n")

    # Check if file exists
    if not Path(mp3_file_path).exists():
        print(f"[ERROR] File not found: {mp3_file_path}")
        return None

    # Get file size
    file_size = Path(mp3_file_path).stat().st_size
    print(f"File: {mp3_file_path}")
    print(f"Size: {file_size:,} bytes ({file_size / 1024:.2f} KB)")
    print(f"Language: {language}")
    print(f"API URL: {api_url}\n")

    # Encode to Base64
    print("Encoding MP3 to Base64...")
    try:
        audio_base64 = encode_mp3_to_base64(mp3_file_path)
        print(f"[OK] Encoded successfully ({len(audio_base64)} characters)\n")
    except Exception as e:
        print(f"[ERROR] Encoding file: {e}")
        return None

    # Prepare request
    headers = {
        "Content-Type": "application/json",
        "x-api-key": api_key,
    }

    payload = {
        "language": language,
        "audioFormat": "mp3",
        "audioBase64": audio_base64,
    }

    # Send request
    print("Sending request to API...")
    try:
        response = requests.post(api_url, headers=headers, json=payload, timeout=30)

        print(f"Response Status: {response.status_code}\n")

        # Parse response
        result = response.json()

        # Display results
        print(f"{'='*60}")
        print(f"RESULTS")
        print(f"{'='*60}\n")

        if result.get("status") == "success":
            print(f"[OK] Status: {result['status']}")
            print(f"Language: {result['language']}")
            print(f"Classification: {result['classification']}")
            print(f"Confidence: {result['confidenceScore']:.2%}")
            print(f"Explanation: {result['explanation']}\n")
        else:
            print(f"[ERROR] {result.get('message', 'Unknown error')}\n")
            if "details" in result:
                print(f"Details: {json.dumps(result['details'], indent=2)}\n")

        print(f"{'='*60}\n")

        return result

    except requests.exceptions.ConnectionError:
        print("[ERROR] Could not connect to API.")
        print("   Make sure the server is running (run_server.bat)\n")
        return None
    except requests.exceptions.Timeout:
        print("[ERROR] Request timed out (model might be loading)\n")
        return None
    except Exception as e:
        print(f"[ERROR] {e}\n")
        return None


def main():
    """Main function with example usage."""
    print("\n" + "=" * 60)
    print("VoiceAuth API - Test Script")
    print("=" * 60)

    # Check command line arguments
    if len(sys.argv) < 2:
        print("\nUsage:")
        print("  python test_api.py <path_to_mp3> [language] [api_key]\n")
        print("Examples:")
        print('  python test_api.py sample.mp3')
        print('  python test_api.py sample.mp3 Tamil')
        print('  python test_api.py sample.mp3 English sk_test_123456\n')
        print("Supported Languages:")
        print("  - Tamil")
        print("  - English")
        print("  - Hindi")
        print("  - Malayalam")
        print("  - Telugu\n")
        sys.exit(1)

    # Get arguments
    mp3_file = sys.argv[1]
    language = sys.argv[2] if len(sys.argv) > 2 else "English"
    api_key = sys.argv[3] if len(sys.argv) > 3 else None

    # Try to read API key from .env if not provided
    if not api_key:
        try:
            from dotenv import load_dotenv
            import os

            load_dotenv()
            api_key = os.getenv("API_KEYS", "").split(",")[0].strip()
            if api_key:
                print(f"\n[OK] Using API key from .env file: {api_key[:15]}...\n")
        except ImportError:
            print("\n[WARN] python-dotenv not installed.")
            print("   Install it with: pip install python-dotenv")
            print("   Or provide API key as argument.\n")

    if not api_key:
        print("\n[ERROR] No API key provided!")
        print("   Either:")
        print("   1. Add API_KEYS to your .env file, or")
        print("   2. Provide it as argument: python test_api.py sample.mp3 English YOUR_KEY\n")
        sys.exit(1)

    # Run detection
    result = detect_voice(mp3_file, language, api_key)

    # Exit with appropriate code
    if result and result.get("status") == "success":
        sys.exit(0)
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
