"""
Health check endpoints.

Provides health, readiness, and information endpoints.
"""

from fastapi import APIRouter

from app.api.dependencies import VoiceDetectorDep
from app.models.enums import SupportedLanguage
from app.models.response import HealthResponse
from app.models.response import LanguagesResponse

router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health Check",
    description="Check the health status of the API and ML model.",
)
async def health_check(
    voice_detector: VoiceDetectorDep,
) -> HealthResponse:
    """
    Get health status of the API.

    Returns model loading status, device info, and supported languages.
    """
    health = voice_detector.health_check()

    return HealthResponse(
        status=health["status"],
        version=health["version"],
        model_loaded=health["model_loaded"],
        model_name=health.get("model_name"),
        device=health.get("device"),
        supported_languages=health["supported_languages"],
    )


@router.get(
    "/ready",
    summary="Readiness Check",
    description="Check if the API is ready to accept requests.",
)
async def readiness_check(
    voice_detector: VoiceDetectorDep,
) -> dict:
    """
    Check if API is ready to accept requests.

    Returns ready status based on model availability.
    """
    health = voice_detector.health_check()

    if health["model_loaded"]:
        return {"status": "ready", "message": "API is ready to accept requests"}
    else:
        return {"status": "not_ready", "message": "Model is still loading"}


@router.get(
    "/languages",
    response_model=LanguagesResponse,
    summary="Supported Languages",
    description="Get the list of supported languages for voice detection.",
)
async def supported_languages() -> LanguagesResponse:
    """
    Get list of supported languages.

    Returns all languages supported by the voice detection API.
    """
    languages = SupportedLanguage.values()

    return LanguagesResponse(
        languages=languages,
        count=len(languages),
    )


@router.get(
    "/",
    summary="API Info",
    description="Get basic API information.",
)
async def api_info() -> dict:
    """
    Get basic API information.

    Returns API name, version, and documentation links.
    """
    return {
        "name": "VoiceAuth API",
        "description": "AI-Generated Voice Detection API",
        "version": "1.0.0",
        "documentation": "/docs",
        "supported_languages": SupportedLanguage.values(),
    }
