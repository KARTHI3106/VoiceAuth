"""
Unit tests for AudioProcessor service.
"""

import base64

import numpy as np
import pytest

from app.services.audio_processor import AudioProcessor
from app.utils.exceptions import AudioDecodeError
from app.utils.exceptions import AudioDurationError


class TestAudioProcessor:
    """Test cases for AudioProcessor."""

    @pytest.fixture
    def processor(self) -> AudioProcessor:
        """Create an AudioProcessor instance."""
        return AudioProcessor()

    # -------------------------------------------------------------------------
    # Base64 Decoding Tests
    # -------------------------------------------------------------------------

    def test_decode_valid_base64(self, processor):
        """Test decoding valid Base64 data."""
        original = b"Hello, World! " * 20  # Make it large enough
        encoded = base64.b64encode(original).decode("utf-8")

        result = processor.decode_base64_audio(encoded)

        assert result == original

    def test_decode_base64_with_padding(self, processor):
        """Test decoding Base64 with padding issues."""
        original = b"Test data for padding " * 10
        encoded = base64.b64encode(original).decode("utf-8")

        # Remove padding
        encoded_no_padding = encoded.rstrip("=")

        result = processor.decode_base64_audio(encoded_no_padding)

        assert result == original

    def test_decode_invalid_base64_raises_error(self, processor):
        """Test that invalid Base64 raises AudioDecodeError."""
        invalid = "not_valid_base64!!@@##"

        with pytest.raises(AudioDecodeError):
            processor.decode_base64_audio(invalid)

    def test_decode_too_small_raises_error(self, processor):
        """Test that very small decoded data raises error."""
        small_data = b"tiny"
        encoded = base64.b64encode(small_data).decode("utf-8")

        with pytest.raises(AudioDecodeError):
            processor.decode_base64_audio(encoded)

    # -------------------------------------------------------------------------
    # Audio Normalization Tests
    # -------------------------------------------------------------------------

    def test_normalize_audio_peak(self, processor, sample_audio_array):
        """Test that normalization produces values in [-1, 1]."""
        # Scale audio to have max > 1
        audio = sample_audio_array * 5

        normalized = processor.normalize_audio(audio)

        assert normalized.max() <= 1.0
        assert normalized.min() >= -1.0

    def test_normalize_silent_audio(self, processor):
        """Test normalization of silent audio."""
        silent = np.zeros(16000, dtype=np.float32)

        normalized = processor.normalize_audio(silent)

        # Should return unchanged (all zeros)
        np.testing.assert_array_equal(normalized, silent)

    # -------------------------------------------------------------------------
    # Duration Validation Tests
    # -------------------------------------------------------------------------

    def test_validate_duration_valid(self, processor, sample_audio_array):
        """Test validation of audio with valid duration."""
        duration = processor.validate_audio_duration(sample_audio_array)

        assert 0.5 <= duration <= 30

    def test_validate_duration_too_short(self, processor):
        """Test that too short audio raises error."""
        short_audio = np.zeros(1000, dtype=np.float32)  # ~0.0625s at 16kHz

        with pytest.raises(AudioDurationError) as exc_info:
            processor.validate_audio_duration(short_audio)

        assert "too short" in str(exc_info.value).lower()

    def test_validate_duration_too_long(self, processor):
        """Test that too long audio raises error."""
        # 60 seconds at 16kHz
        long_audio = np.zeros(60 * 16000, dtype=np.float32)

        with pytest.raises(AudioDurationError) as exc_info:
            processor.validate_audio_duration(long_audio)

        assert "too long" in str(exc_info.value).lower()

    # -------------------------------------------------------------------------
    # Metadata Extraction Tests
    # -------------------------------------------------------------------------

    def test_extract_metadata(self, processor, sample_audio_array):
        """Test audio metadata extraction."""
        metadata = processor.extract_audio_metadata(sample_audio_array)

        assert "duration_seconds" in metadata
        assert "num_samples" in metadata
        assert "sample_rate" in metadata
        assert "rms_energy" in metadata
        assert "zero_crossing_rate" in metadata
        assert "peak_amplitude" in metadata

        assert metadata["num_samples"] == len(sample_audio_array)
        assert metadata["sample_rate"] == 16000

    def test_extract_metadata_silent_audio(self, processor):
        """Test metadata for silent audio."""
        silent = np.zeros(16000, dtype=np.float32)

        metadata = processor.extract_audio_metadata(silent)

        assert metadata["rms_energy"] == 0.0
        assert metadata["peak_amplitude"] == 0.0
