"""
Integration tests for VoiceAuth API endpoints.
"""

import pytest
from fastapi import status


class TestHealthEndpoints:
    """Test cases for health check endpoints."""

    def test_health_check(self, client):
        """Test GET /api/health returns healthy status."""
        response = client.get("/api/health")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data
        assert "supported_languages" in data
        assert len(data["supported_languages"]) == 5

    def test_readiness_check(self, client):
        """Test GET /api/ready returns ready status."""
        response = client.get("/api/ready")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert "status" in data

    def test_languages_endpoint(self, client):
        """Test GET /api/languages returns supported languages."""
        response = client.get("/api/languages")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert "languages" in data
        assert "count" in data
        assert data["count"] == 5
        assert "Tamil" in data["languages"]
        assert "English" in data["languages"]
        assert "Hindi" in data["languages"]
        assert "Malayalam" in data["languages"]
        assert "Telugu" in data["languages"]

    def test_api_info(self, client):
        """Test GET /api/ returns API info."""
        response = client.get("/api/")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["name"] == "VoiceAuth API"
        assert "version" in data


class TestAuthenticationEndpoints:
    """Test cases for API key authentication."""

    def test_voice_detection_without_api_key(self, client):
        """Test that requests without API key return 401."""
        response = client.post(
            "/api/voice-detection",
            json={
                "language": "English",
                "audioFormat": "mp3",
                "audioBase64": "test" * 100,
            },
        )

        assert response.status_code == status.HTTP_401_UNAUTHORIZED
        data = response.json()
        assert data["status"] == "error"
        assert "API key" in data["message"]

    def test_voice_detection_with_invalid_api_key(self, client, invalid_api_key):
        """Test that requests with invalid API key return 401."""
        response = client.post(
            "/api/voice-detection",
            headers={"x-api-key": invalid_api_key},
            json={
                "language": "English",
                "audioFormat": "mp3",
                "audioBase64": "test" * 100,
            },
        )

        assert response.status_code == status.HTTP_401_UNAUTHORIZED
        data = response.json()
        assert data["status"] == "error"

    def test_health_no_auth_required(self, client):
        """Test that health endpoints don't require authentication."""
        response = client.get("/api/health")

        # Should succeed without API key
        assert response.status_code == status.HTTP_200_OK


class TestVoiceDetectionValidation:
    """Test cases for voice detection input validation."""

    def test_invalid_language(self, client, test_api_key):
        """Test that invalid language returns 422."""
        response = client.post(
            "/api/voice-detection",
            headers={"x-api-key": test_api_key},
            json={
                "language": "French",  # Not supported
                "audioFormat": "mp3",
                "audioBase64": "test" * 100,
            },
        )

        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
        data = response.json()
        assert data["status"] == "error"

    def test_invalid_audio_format(self, client, test_api_key):
        """Test that invalid audio format returns 422."""
        response = client.post(
            "/api/voice-detection",
            headers={"x-api-key": test_api_key},
            json={
                "language": "English",
                "audioFormat": "wav",  # Not supported
                "audioBase64": "test" * 100,
            },
        )

        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    def test_audio_too_short(self, client, test_api_key):
        """Test that very short audio base64 returns 422."""
        response = client.post(
            "/api/voice-detection",
            headers={"x-api-key": test_api_key},
            json={
                "language": "English",
                "audioFormat": "mp3",
                "audioBase64": "short",  # Too short
            },
        )

        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    def test_missing_required_fields(self, client, test_api_key):
        """Test that missing required fields return 422."""
        response = client.post(
            "/api/voice-detection",
            headers={"x-api-key": test_api_key},
            json={
                "language": "English",
                # Missing audioBase64
            },
        )

        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    def test_valid_request_structure(self, client, test_api_key, sample_audio_base64):
        """Test that a properly structured request is processed."""
        # Note: This will fail at audio processing since our fixture
        # doesn't contain real MP3 data, but it should pass validation
        response = client.post(
            "/api/voice-detection",
            headers={"x-api-key": test_api_key},
            json={
                "language": "Tamil",
                "audioFormat": "mp3",
                "audioBase64": sample_audio_base64,
            },
        )

        # Should either succeed or fail at audio processing (400),
        # not at validation (422) or auth (401)
        assert response.status_code in [
            status.HTTP_200_OK,
            status.HTTP_400_BAD_REQUEST,
            status.HTTP_503_SERVICE_UNAVAILABLE,
        ]


class TestResponseFormat:
    """Test cases for response format compliance."""

    def test_health_response_format(self, client):
        """Test health response has required fields."""
        response = client.get("/api/health")
        data = response.json()

        assert "status" in data
        assert "version" in data
        assert "model_loaded" in data
        assert "supported_languages" in data

    def test_error_response_format(self, client):
        """Test error responses have consistent format."""
        response = client.post(
            "/api/voice-detection",
            json={"language": "English"},  # Missing fields, no auth
        )

        data = response.json()

        assert "status" in data
        assert data["status"] == "error"
        assert "message" in data
