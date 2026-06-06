"""
Pytest configuration and fixtures.

Provides shared fixtures for all tests.
"""

import base64
import os
from unittest.mock import MagicMock
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

# Set test environment variables before importing app
os.environ["API_KEYS"] = "sk_test_key_12345,sk_test_key_67890"
os.environ["DEBUG"] = "true"
os.environ["LOG_LEVEL"] = "WARNING"
os.environ["LOG_FORMAT"] = "console"


@pytest.fixture(scope="session")
def test_api_key() -> str:
    """Get a valid test API key."""
    return "sk_test_key_12345"


@pytest.fixture(scope="session")
def invalid_api_key() -> str:
    """Get an invalid API key for testing."""
    return "sk_invalid_key_99999"


@pytest.fixture
def mock_model_loader():
    """Create a mock ModelLoader that doesn't load the actual model."""
    with patch("app.ml.model_loader.ModelLoader") as mock:
        instance = MagicMock()
        instance.is_loaded = True
        instance.device = "cpu"
        instance.get_model.return_value = (MagicMock(), MagicMock())
        instance.health_check.return_value = {
            "model_loaded": True,
            "device": "cpu",
            "model_identifier": "facebook/wav2vec2-base",
        }
        mock.return_value = instance
        yield instance


@pytest.fixture
def sample_audio_array() -> np.ndarray:
    """Generate a sample audio array for testing."""
    # Generate 2 seconds of audio at 16kHz
    duration = 2.0
    sample_rate = 16000
    num_samples = int(duration * sample_rate)

    # Generate a simple sine wave
    t = np.linspace(0, duration, num_samples, dtype=np.float32)
    frequency = 440.0  # A4 note
    audio = np.sin(2 * np.pi * frequency * t).astype(np.float32)

    return audio


@pytest.fixture
def sample_audio_base64() -> str:
    """
    Generate a valid Base64-encoded MP3 for testing.

    Note: This is a minimal valid MP3 header for testing purposes.
    In real tests, you would use actual MP3 files.
    """
    # Minimal MP3 frame header (MPEG Audio Layer 3)
    # This won't play but has valid structure for detection
    mp3_header = bytes([
        0xFF, 0xFB, 0x90, 0x00,  # MPEG Audio frame sync
    ]) + b'\x00' * 500  # Padding to meet minimum size

    # Alternatively, use ID3 header
    id3_header = b'ID3' + b'\x00' * 500

    return base64.b64encode(id3_header).decode('utf-8')


@pytest.fixture
def invalid_base64() -> str:
    """Get an invalid Base64 string for testing."""
    return "not_valid_base64!!@@##"


@pytest.fixture
def app():
    """Create a test FastAPI application."""
    # Import here to avoid issues with environment variables
    from app.main import create_app

    # Create app with mocked model
    with patch("app.main.ModelLoader") as mock_loader:
        mock_instance = MagicMock()
        mock_instance.is_loaded = True
        mock_instance.device = "cpu"
        mock_instance.load_model_async = MagicMock()
        mock_instance.warmup = MagicMock()
        mock_instance.unload_model = MagicMock()
        mock_instance.get_model.return_value = (MagicMock(), MagicMock())
        mock_instance.health_check.return_value = {
            "model_loaded": True,
            "device": "cpu",
            "model_identifier": "facebook/wav2vec2-base",
        }
        mock_loader.return_value = mock_instance

        test_app = create_app()
        test_app.state.model_loader = mock_instance

        yield test_app


@pytest.fixture
def client(app) -> TestClient:
    """Create a test client for the FastAPI application."""
    return TestClient(app)


@pytest.fixture
def authenticated_client(client, test_api_key) -> tuple[TestClient, dict]:
    """Get a test client with authentication headers."""
    headers = {"x-api-key": test_api_key}
    return client, headers


# Markers
def pytest_configure(config):
    """Configure custom pytest markers."""
    config.addinivalue_line("markers", "unit: marks tests as unit tests")
    config.addinivalue_line("markers", "integration: marks tests as integration tests")
    config.addinivalue_line("markers", "slow: marks tests as slow (may load ML model)")
