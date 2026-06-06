"""
Voice detection API endpoint.

Main endpoint for detecting AI-generated vs human voice.
"""

from fastapi import APIRouter
from fastapi import HTTPException
from fastapi import status

from app.api.dependencies import ValidatedApiKey
from app.api.dependencies import VoiceDetectorDep
from app.models.request import VoiceDetectionRequest
from app.models.response import ErrorResponse
from app.models.response import VoiceDetectionResponse
from app.utils.exceptions import AudioDecodeError
from app.utils.exceptions import AudioDurationError
from app.utils.exceptions import AudioFormatError
from app.utils.exceptions import AudioProcessingError
from app.utils.exceptions import InferenceError
from app.utils.exceptions import ModelNotLoadedError
from app.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter()


@router.post(
    "/voice-detection",
    response_model=VoiceDetectionResponse,
    response_model_include={"status", "language", "classification", "confidenceScore", "explanation"},
    responses={
        200: {
            "description": "Successful voice detection",
            "model": VoiceDetectionResponse,
        },
        400: {
            "description": "Invalid audio data",
            "model": ErrorResponse,
        },
        401: {
            "description": "Invalid or missing API key",
            "model": ErrorResponse,
        },
        422: {
            "description": "Validation error",
            "model": ErrorResponse,
        },
        429: {
            "description": "Rate limit exceeded",
            "model": ErrorResponse,
        },
        500: {
            "description": "Internal server error",
            "model": ErrorResponse,
        },
        503: {
            "description": "Model not loaded",
            "model": ErrorResponse,
        },
    },
    summary="Detect AI-Generated Voice",
    description="""
Analyze a voice sample to determine if it's AI-generated or spoken by a human.

**Supported Languages:** Tamil, English, Hindi, Malayalam, Telugu

**Input Requirements:**
- Audio must be Base64-encoded MP3
- Duration: 0.5s to 30s
- One audio sample per request

**Response:**
- Classification: AI_GENERATED or HUMAN
- Confidence score: 0.0 to 1.0
- Human-readable explanation
    """,
)
async def detect_voice(
    request: VoiceDetectionRequest,
    voice_detector: VoiceDetectorDep,
    api_key: ValidatedApiKey,
) -> VoiceDetectionResponse:
    """
    Detect whether a voice sample is AI-generated or human.

    Args:
        request: Voice detection request with audio data
        voice_detector: VoiceDetector service dependency
        api_key: Validated API key from header

    Returns:
        VoiceDetectionResponse with classification result
    """
    try:
        result = await voice_detector.detect(
            audio_base64=request.audioBase64,
            language=request.language,
        )
        return result

    except AudioDecodeError as e:
        logger.warning("Audio decode error", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to decode audio: {e.message}",
        ) from e

    except AudioFormatError as e:
        logger.warning("Audio format error", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid audio format: {e.message}",
        ) from e

    except AudioDurationError as e:
        logger.warning("Audio duration error", error=str(e), details=e.details)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=e.message,
        ) from e

    except AudioProcessingError as e:
        logger.error("Audio processing error", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Audio processing failed: {e.message}",
        ) from e

    except ModelNotLoadedError as e:
        logger.error("Model not loaded", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Voice detection model is not available. Please try again later.",
        ) from e

    except InferenceError as e:
        logger.error("Inference error", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Voice analysis failed. Please try again.",
        ) from e

    except Exception as e:
        logger.exception("Unexpected error in voice detection")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error",
        ) from e
