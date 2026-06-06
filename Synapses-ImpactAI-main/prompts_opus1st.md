# VoiceAuth - AI Voice Detection System
## Agent Build Prompts for Full-Stack Development

---

## 🎯 PROJECT OVERVIEW

**Name:** VoiceAuth - Multi-Language AI Voice Detection API
**Goal:** Build a production-grade REST API that detects AI-generated vs human speech across 5 Indian languages
**Competition:** Hackathon - AI-Generated Voice Detection Challenge

### Core Features:
- Multi-language support: Tamil, English, Hindi, Malayalam, Telugu
- Base64 MP3 audio input processing
- Wav2Vec2-based deepfake detection with fine-tuned classification head
- API key authentication with rate limiting
- Confidence scoring with explainability
- Production-ready FastAPI backend

### Why Wav2Vec2?
- Pre-trained on 960 hours of speech data
- Excellent transfer learning capabilities for audio classification
- Native support in HuggingFace Transformers
- `Wav2Vec2ForSequenceClassification` is purpose-built for this task
- Better than LFM/Qwen for audio - those are primarily text models
- Well-documented with production examples

---

## 📋 BUILD PROMPTS FOR AI AGENT

### PROMPT 1: Project Initialization & Structure

```
Create a professional Python monorepo for an AI Voice Detection API with this structure:

voiceauth/
├── README.md
├── .gitignore
├── .env.example
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
│
├── app/
│   ├── __init__.py
│   ├── main.py                    # FastAPI application entry
│   ├── config.py                  # Settings and environment config
│   │
│   ├── api/
│   │   ├── __init__.py
│   │   ├── routes/
│   │   │   ├── __init__.py
│   │   │   ├── voice_detection.py  # Main detection endpoint
│   │   │   └── health.py           # Health check endpoints
│   │   ├── middleware/
│   │   │   ├── __init__.py
│   │   │   ├── auth.py             # API key validation
│   │   │   ├── rate_limiter.py     # Request rate limiting
│   │   │   └── error_handler.py    # Global error handling
│   │   └── dependencies.py         # FastAPI dependencies
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── request.py              # Pydantic request models
│   │   ├── response.py             # Pydantic response models
│   │   └── enums.py                # Enumerations (languages, classifications)
│   │
│   ├── services/
│   │   ├── __init__.py
│   │   ├── audio_processor.py      # Base64 decode, MP3 to WAV conversion
│   │   ├── voice_detector.py       # ML inference service
│   │   ├── feature_extractor.py    # Audio feature extraction
│   │   └── explainability.py       # Generate detection explanations
│   │
│   ├── ml/
│   │   ├── __init__.py
│   │   ├── model_loader.py         # Load Wav2Vec2 model
│   │   ├── inference.py            # Run model inference
│   │   ├── preprocessing.py        # Audio preprocessing pipeline
│   │   └── classifier.py           # Classification head
│   │
│   └── utils/
│       ├── __init__.py
│       ├── audio_utils.py          # Audio format conversions
│       ├── validators.py           # Input validation helpers
│       ├── logger.py               # Structured logging
│       └── constants.py            # Application constants
│
├── ml_training/
│   ├── __init__.py
│   ├── train.py                    # Fine-tuning script
│   ├── dataset.py                  # Dataset preparation
│   ├── evaluate.py                 # Model evaluation
│   └── config.yaml                 # Training hyperparameters
│
├── tests/
│   ├── __init__.py
│   ├── conftest.py                 # Pytest fixtures
│   ├── unit/
│   │   ├── __init__.py
│   │   ├── test_audio_processor.py
│   │   ├── test_voice_detector.py
│   │   └── test_validators.py
│   ├── integration/
│   │   ├── __init__.py
│   │   └── test_api.py
│   └── fixtures/
│       └── sample_audio/           # Test audio files
│
└── scripts/
    ├── download_model.py           # Download pre-trained model
    ├── generate_api_key.py         # API key generation
    └── benchmark.py                # Performance benchmarking

Include:
- Python 3.11+ compatibility
- Type hints throughout
- Comprehensive docstrings
- .env.example with all required variables
- .gitignore for Python/ML projects
- pyproject.toml with proper metadata
```

---

### PROMPT 2: Requirements & Dependencies

```
Create requirements.txt and requirements-dev.txt with production-grade dependencies:

requirements.txt:
- fastapi>=0.109.0
- uvicorn[standard]>=0.27.0
- pydantic>=2.5.0
- pydantic-settings>=2.1.0
- python-multipart>=0.0.6
- httpx>=0.26.0

# ML Dependencies
- torch>=2.1.0
- torchaudio>=2.1.0
- transformers>=4.36.0
- librosa>=0.10.1
- soundfile>=0.12.1
- numpy>=1.24.0
- scipy>=1.11.0

# Audio Processing
- pydub>=0.25.1
- ffmpeg-python>=0.2.0

# Security & Auth
- python-jose[cryptography]>=3.3.0
- passlib[bcrypt]>=1.7.4

# Rate Limiting & Caching
- slowapi>=0.1.9
- redis>=5.0.0

# Utilities
- python-dotenv>=1.0.0
- structlog>=24.1.0
- tenacity>=8.2.0

requirements-dev.txt:
- pytest>=7.4.0
- pytest-asyncio>=0.23.0
- pytest-cov>=4.1.0
- httpx>=0.26.0
- black>=24.1.0
- ruff>=0.1.0
- mypy>=1.8.0
- pre-commit>=3.6.0

Include a pyproject.toml with:
- Build system configuration
- Tool configurations (black, ruff, mypy, pytest)
- Package metadata
- Entry points for CLI commands
```

---

### PROMPT 3: Core Configuration System

```
Create app/config.py with a robust configuration system using pydantic-settings:

Settings class with:
- API Configuration:
  - APP_NAME: str = "VoiceAuth API"
  - APP_VERSION: str = "1.0.0"
  - DEBUG: bool = False
  - HOST: str = "0.0.0.0"
  - PORT: int = 8000

- Security Configuration:
  - API_KEY_HEADER: str = "x-api-key"
  - API_KEYS: list[str] (comma-separated from env)
  - CORS_ORIGINS: list[str]
  - RATE_LIMIT_REQUESTS: int = 100
  - RATE_LIMIT_PERIOD: int = 60 (seconds)

- ML Configuration:
  - MODEL_NAME: str = "facebook/wav2vec2-base"
  - MODEL_PATH: Optional[str] (for fine-tuned model)
  - DEVICE: str = "cuda" if available else "cpu"
  - MAX_AUDIO_DURATION: int = 30 (seconds)
  - SAMPLE_RATE: int = 16000
  - BATCH_SIZE: int = 1

- Redis Configuration (for rate limiting):
  - REDIS_URL: str = "redis://localhost:6379"
  - REDIS_DB: int = 0

- Logging Configuration:
  - LOG_LEVEL: str = "INFO"
  - LOG_FORMAT: str = "json"

Include:
- Environment variable loading from .env
- Validation for critical settings
- Model validator for API_KEYS parsing
- Singleton pattern for settings access
- Type hints and documentation
```

---

### PROMPT 4: Pydantic Models (Request/Response)

```
Create comprehensive Pydantic models in app/models/:

app/models/enums.py:
- SupportedLanguage enum: TAMIL, ENGLISH, HINDI, MALAYALAM, TELUGU
  - Include display names and ISO codes
- Classification enum: AI_GENERATED, HUMAN
- AudioFormat enum: MP3 (currently only mp3 supported)

app/models/request.py:
- VoiceDetectionRequest:
  - language: SupportedLanguage (required)
  - audioFormat: AudioFormat = AudioFormat.MP3
  - audioBase64: str (required, min_length=100)
  
  Validators:
  - Validate audioBase64 is valid base64
  - Validate decoded audio is valid MP3
  - Validate audio duration is within limits

app/models/response.py:
- VoiceDetectionResponse:
  - status: Literal["success", "error"]
  - language: str
  - classification: Classification
  - confidenceScore: float (ge=0.0, le=1.0)
  - explanation: str

- ErrorResponse:
  - status: Literal["error"] = "error"
  - message: str
  - details: Optional[dict] = None

- HealthResponse:
  - status: str
  - version: str
  - model_loaded: bool
  - supported_languages: list[str]

Include:
- Comprehensive field descriptions
- JSON schema examples for OpenAPI
- Custom validators with helpful error messages
- model_config for serialization settings
```

---

### PROMPT 5: Audio Processing Service

```
Create app/services/audio_processor.py for robust audio handling:

AudioProcessor class:

Methods:
1. decode_base64_audio(base64_string: str) -> bytes:
   - Validate and decode base64 string
   - Handle padding issues
   - Return raw audio bytes
   - Raise AudioDecodeError on failure

2. convert_mp3_to_wav(mp3_bytes: bytes) -> np.ndarray:
   - Use pydub to load MP3 from bytes
   - Convert to WAV format
   - Resample to 16kHz (required by Wav2Vec2)
   - Convert to mono if stereo
   - Return numpy array of audio samples
   - Handle corrupt/invalid audio gracefully

3. validate_audio_duration(audio_array: np.ndarray, sample_rate: int) -> bool:
   - Calculate duration from array length
   - Validate minimum duration (0.5 seconds)
   - Validate maximum duration (30 seconds)
   - Return boolean

4. normalize_audio(audio_array: np.ndarray) -> np.ndarray:
   - Normalize amplitude to [-1, 1] range
   - Handle silence/zero arrays
   - Apply pre-emphasis filter (optional)

5. extract_audio_metadata(audio_array: np.ndarray, sample_rate: int) -> dict:
   - Duration in seconds
   - Number of samples
   - RMS energy level
   - Zero crossing rate
   - Return metadata dict

6. preprocess_for_model(audio_array: np.ndarray) -> torch.Tensor:
   - Convert numpy to torch tensor
   - Add batch dimension
   - Move to appropriate device
   - Return preprocessed tensor

Custom Exceptions:
- AudioDecodeError
- AudioFormatError
- AudioDurationError
- AudioProcessingError

Include:
- Comprehensive error handling
- Memory-efficient processing (streaming for large files)
- Logging at each step
- Type hints throughout
```

---

### PROMPT 6: ML Model Loader & Inference

```
Create the ML pipeline in app/ml/:

app/ml/model_loader.py:
ModelLoader class (Singleton pattern):

Methods:
1. __init__():
   - Initialize model and processor as None
   - Set device from config
   - Initialize loading lock for thread safety

2. load_model():
   - Load Wav2Vec2ForSequenceClassification from HuggingFace or local path
   - Configure for binary classification (2 labels: AI_GENERATED, HUMAN)
   - Load Wav2Vec2FeatureExtractor/Processor
   - Move model to appropriate device (CPU/CUDA)
   - Set model to eval mode
   - Handle download/loading errors gracefully
   - Log model loading success with memory usage

3. get_model() -> tuple[model, processor]:
   - Lazy loading: load if not already loaded
   - Return model and processor
   - Thread-safe access

4. unload_model():
   - Free GPU memory
   - Set references to None
   - Force garbage collection


app/ml/inference.py:
InferenceEngine class:

Methods:
1. __init__(model, processor):
   - Store model and processor references
   - Configure inference parameters

2. predict(audio_tensor: torch.Tensor) -> tuple[Classification, float]:
   - Run inference with torch.no_grad()
   - Get logits from model
   - Apply softmax for probabilities
   - Return classification and confidence score
   - Handle inference errors

3. batch_predict(audio_tensors: list[torch.Tensor]) -> list[tuple]:
   - Batch multiple audio inputs
   - Run batch inference
   - Return list of (classification, confidence) tuples

4. get_hidden_states(audio_tensor: torch.Tensor) -> torch.Tensor:
   - Extract hidden states for explainability
   - Return intermediate representations


app/ml/preprocessing.py:
AudioPreprocessor class:

Methods:
1. __init__(processor: Wav2Vec2Processor):
   - Store processor reference
   - Configure preprocessing parameters

2. preprocess(audio_array: np.ndarray, sample_rate: int) -> dict:
   - Use processor to prepare input for model
   - Handle attention masks
   - Return dict with input_values and attention_mask

3. validate_input(audio_array: np.ndarray) -> bool:
   - Check array shape
   - Check value ranges
   - Check for NaN/Inf values

Include:
- Proper GPU memory management
- Warmup inference on startup
- Performance logging (inference time)
- Error recovery mechanisms
```

---

### PROMPT 7: Voice Detection Service

```
Create app/services/voice_detector.py as the main detection orchestrator:

VoiceDetector class:

Dependencies:
- AudioProcessor
- ModelLoader
- InferenceEngine
- ExplainabilityService

Methods:
1. __init__():
   - Initialize all dependencies
   - Load model on startup (async)
   - Configure detection thresholds

2. async detect(
    audio_base64: str,
    language: SupportedLanguage
   ) -> VoiceDetectionResponse:
   
   Pipeline:
   a. Decode base64 to audio bytes
   b. Convert MP3 to WAV array
   c. Validate audio duration
   d. Normalize audio
   e. Preprocess for model
   f. Run inference
   g. Generate explanation
   h. Build and return response

3. _generate_explanation(
    classification: Classification,
    confidence: float,
    audio_features: dict
   ) -> str:
   
   Generate human-readable explanation based on:
   - Classification result
   - Confidence level
   - Detected audio artifacts
   
   Example explanations:
   - AI_GENERATED (high confidence): "Unnatural pitch consistency, robotic speech patterns, and synthetic formant transitions detected"
   - AI_GENERATED (medium confidence): "Subtle artifacts in voice modulation suggest synthetic generation"
   - HUMAN (high confidence): "Natural speech variations, authentic prosody, and organic voice characteristics detected"
   - HUMAN (medium confidence): "Voice characteristics appear natural with minor processing artifacts"

4. _extract_detection_features(audio_array: np.ndarray) -> dict:
   - Calculate spectral features (MFCC, spectral centroid)
   - Detect unnatural patterns
   - Measure pitch consistency
   - Analyze formant transitions
   - Return feature dict for explanation

5. health_check() -> dict:
   - Check model is loaded
   - Check GPU availability
   - Return health status

Include:
- Comprehensive error handling with specific error types
- Performance metrics logging
- Request tracing with correlation IDs
- Async/await pattern for non-blocking operations
```

---

### PROMPT 8: Explainability Service

```
Create app/services/explainability.py for generating detection explanations:

ExplainabilityService class:

Constants:
AI_INDICATORS = [
    "unnatural pitch consistency",
    "robotic speech patterns",
    "synthetic formant transitions",
    "irregular breathing patterns",
    "mechanical prosody",
    "uniform spectral distribution",
    "absence of micro-variations",
    "artificial voice modulation"
]

HUMAN_INDICATORS = [
    "natural speech variations",
    "authentic prosody",
    "organic voice characteristics",
    "natural breathing patterns",
    "dynamic pitch modulation",
    "genuine emotional inflections",
    "natural micro-pauses",
    "authentic formant patterns"
]

Methods:
1. generate_explanation(
    classification: Classification,
    confidence: float,
    features: dict
   ) -> str:
   
   Logic:
   - Select indicators based on classification
   - Weight by confidence level
   - Combine 2-3 relevant indicators
   - Format as natural language explanation

2. analyze_spectral_features(features: dict) -> list[str]:
   - Analyze MFCC patterns
   - Check spectral consistency
   - Identify anomalies
   - Return list of detected indicators

3. analyze_temporal_features(features: dict) -> list[str]:
   - Analyze pitch trajectory
   - Check for unnatural regularity
   - Detect synthetic patterns
   - Return list of detected indicators

4. confidence_to_descriptor(confidence: float) -> str:
   - 0.9-1.0: "strong evidence of"
   - 0.7-0.9: "likely indicators of"
   - 0.5-0.7: "possible signs of"
   - Return appropriate descriptor

5. format_explanation(
    descriptor: str,
    indicators: list[str]
   ) -> str:
   - Combine descriptor with indicators
   - Ensure grammatically correct output
   - Keep explanation concise (under 100 characters)

Include:
- Language-agnostic explanations (work for all 5 languages)
- Variety in explanation templates
- Consistent explanation format
- Professional, technical language
```

---

### PROMPT 9: API Routes & Endpoints

```
Create FastAPI routes in app/api/routes/:

app/api/routes/voice_detection.py:
Main detection endpoint:

@router.post(
    "/voice-detection",
    response_model=VoiceDetectionResponse,
    responses={
        200: {"description": "Successful detection"},
        400: {"model": ErrorResponse, "description": "Invalid request"},
        401: {"model": ErrorResponse, "description": "Invalid API key"},
        422: {"model": ErrorResponse, "description": "Validation error"},
        429: {"model": ErrorResponse, "description": "Rate limit exceeded"},
        500: {"model": ErrorResponse, "description": "Internal server error"}
    }
)
async def detect_voice(
    request: VoiceDetectionRequest,
    voice_detector: VoiceDetector = Depends(get_voice_detector),
    api_key: str = Depends(validate_api_key)
) -> VoiceDetectionResponse:
    """
    Detect whether a voice sample is AI-generated or human.
    
    Accepts Base64-encoded MP3 audio in one of 5 supported languages:
    Tamil, English, Hindi, Malayalam, Telugu.
    
    Returns classification (AI_GENERATED or HUMAN) with confidence score.
    """
    try:
        result = await voice_detector.detect(
            audio_base64=request.audioBase64,
            language=request.language
        )
        return result
    except AudioProcessingError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Detection failed")
        raise HTTPException(status_code=500, detail="Internal server error")


app/api/routes/health.py:
Health check endpoints:

@router.get("/health")
async def health_check(voice_detector: VoiceDetector = Depends(get_voice_detector)):
    return voice_detector.health_check()

@router.get("/ready")
async def readiness_check():
    # Check all dependencies
    return {"status": "ready"}

@router.get("/languages")
async def supported_languages():
    return {
        "languages": [lang.value for lang in SupportedLanguage],
        "count": len(SupportedLanguage)
    }


Include:
- Comprehensive OpenAPI documentation
- Request/response examples
- Error response models
- Async handlers
- Proper dependency injection
```

---

### PROMPT 10: Authentication Middleware

```
Create app/api/middleware/auth.py for API key authentication:

API Key Validator:

async def validate_api_key(
    x_api_key: str = Header(..., alias="x-api-key")
) -> str:
    """
    Validate API key from request header.
    
    Raises:
        HTTPException 401: If API key is missing or invalid
    """
    settings = get_settings()
    
    if not x_api_key:
        raise HTTPException(
            status_code=401,
            detail="API key is required",
            headers={"WWW-Authenticate": "ApiKey"}
        )
    
    if x_api_key not in settings.API_KEYS:
        logger.warning(f"Invalid API key attempt: {x_api_key[:8]}...")
        raise HTTPException(
            status_code=401,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "ApiKey"}
        )
    
    return x_api_key


API Key Generation Script (scripts/generate_api_key.py):

def generate_api_key(prefix: str = "sk_") -> str:
    """Generate a secure API key."""
    import secrets
    random_bytes = secrets.token_hex(24)
    return f"{prefix}{random_bytes}"

def main():
    key = generate_api_key()
    print(f"Generated API Key: {key}")
    print("\nAdd to your .env file:")
    print(f"API_KEYS={key}")


Include:
- Constant-time comparison to prevent timing attacks
- Rate limiting per API key
- API key validation logging (without exposing full key)
- Support for multiple API keys
```

---

### PROMPT 11: Rate Limiting Middleware

```
Create app/api/middleware/rate_limiter.py:

Using SlowAPI for rate limiting:

from slowapi import Limiter
from slowapi.util import get_remote_address

# Initialize limiter
limiter = Limiter(
    key_func=get_api_key_from_request,
    default_limits=["100/minute"],
    storage_uri=settings.REDIS_URL
)

def get_api_key_from_request(request: Request) -> str:
    """Extract API key for rate limiting key."""
    api_key = request.headers.get("x-api-key", "")
    # Use API key for per-key rate limiting
    return api_key if api_key else get_remote_address(request)


Rate limit decorator for routes:

@router.post("/voice-detection")
@limiter.limit("60/minute")
async def detect_voice(request: Request, ...):
    ...


Custom rate limit exceeded handler:

@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(
        status_code=429,
        content={
            "status": "error",
            "message": "Rate limit exceeded. Please try again later.",
            "retry_after": exc.retry_after
        },
        headers={"Retry-After": str(exc.retry_after)}
    )


Include:
- Per-API-key rate limiting
- Configurable limits from environment
- Redis backend for distributed rate limiting
- Graceful fallback if Redis unavailable
- Rate limit headers in responses (X-RateLimit-*)
```

---

### PROMPT 12: Error Handling Middleware

```
Create app/api/middleware/error_handler.py:

Global exception handlers:

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, 
    exc: RequestValidationError
) -> JSONResponse:
    """Handle Pydantic validation errors."""
    errors = exc.errors()
    return JSONResponse(
        status_code=422,
        content={
            "status": "error",
            "message": "Validation error",
            "details": format_validation_errors(errors)
        }
    )

@app.exception_handler(HTTPException)
async def http_exception_handler(
    request: Request, 
    exc: HTTPException
) -> JSONResponse:
    """Handle HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "status": "error",
            "message": exc.detail
        }
    )

@app.exception_handler(Exception)
async def general_exception_handler(
    request: Request, 
    exc: Exception
) -> JSONResponse:
    """Handle unexpected exceptions."""
    logger.exception("Unhandled exception", exc_info=exc)
    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "message": "Internal server error"
        }
    )


Custom Application Exceptions:

class VoiceAuthException(Exception):
    """Base exception for VoiceAuth."""
    pass

class AudioDecodeError(VoiceAuthException):
    """Failed to decode audio."""
    pass

class AudioFormatError(VoiceAuthException):
    """Invalid audio format."""
    pass

class AudioDurationError(VoiceAuthException):
    """Audio duration out of bounds."""
    pass

class ModelNotLoadedError(VoiceAuthException):
    """ML model not loaded."""
    pass

class InferenceError(VoiceAuthException):
    """Model inference failed."""
    pass


Include:
- Consistent error response format
- Error logging with correlation IDs
- Stack traces in logs (not in responses)
- Specific error messages for debugging
```

---

### PROMPT 13: Main Application Setup

```
Create app/main.py with complete FastAPI application setup:

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from app.config import get_settings
from app.api.routes import voice_detection, health
from app.api.middleware.rate_limiter import limiter
from app.api.middleware.error_handler import (
    validation_exception_handler,
    http_exception_handler,
    general_exception_handler
)
from app.ml.model_loader import ModelLoader
from app.utils.logger import setup_logging


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    logger.info("Starting VoiceAuth API...")
    setup_logging()
    
    # Load ML model
    model_loader = ModelLoader()
    await model_loader.load_model()
    app.state.model_loader = model_loader
    
    # Warmup inference
    logger.info("Warming up model...")
    await warmup_model(model_loader)
    
    logger.info("VoiceAuth API ready!")
    
    yield
    
    # Shutdown
    logger.info("Shutting down VoiceAuth API...")
    model_loader.unload_model()
    logger.info("Shutdown complete")


def create_app() -> FastAPI:
    """Create and configure FastAPI application."""
    settings = get_settings()
    
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description="AI-Generated Voice Detection API supporting Tamil, English, Hindi, Malayalam, Telugu",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json"
    )
    
    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Rate limiter
    app.state.limiter = limiter
    
    # Exception handlers
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(HTTPException, http_exception_handler)
    app.add_exception_handler(Exception, general_exception_handler)
    
    # Routes
    app.include_router(health.router, prefix="/api", tags=["Health"])
    app.include_router(voice_detection.router, prefix="/api", tags=["Voice Detection"])
    
    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG
    )


Include:
- Proper lifespan management
- Model preloading on startup
- Graceful shutdown
- OpenAPI documentation
- CORS configuration
- Health endpoints at /api/health
```

---

### PROMPT 14: ML Training Script (Fine-tuning)

```
Create ml_training/train.py for fine-tuning Wav2Vec2:

Fine-tuning script for AI voice detection:

import torch
from transformers import (
    Wav2Vec2ForSequenceClassification,
    Wav2Vec2FeatureExtractor,
    TrainingArguments,
    Trainer
)
from datasets import load_dataset, Audio
import evaluate


def prepare_dataset(audio_paths: list, labels: list):
    """
    Prepare dataset for training.
    
    Args:
        audio_paths: List of paths to audio files
        labels: List of labels (0=HUMAN, 1=AI_GENERATED)
    """
    # Create HuggingFace dataset
    # Resample to 16kHz
    # Apply feature extractor
    pass


def compute_metrics(eval_pred):
    """Compute accuracy, precision, recall, F1."""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=-1)
    
    accuracy = accuracy_metric.compute(predictions=predictions, references=labels)
    precision = precision_metric.compute(predictions=predictions, references=labels)
    recall = recall_metric.compute(predictions=predictions, references=labels)
    f1 = f1_metric.compute(predictions=predictions, references=labels)
    
    return {
        "accuracy": accuracy["accuracy"],
        "precision": precision["precision"],
        "recall": recall["recall"],
        "f1": f1["f1"]
    }


def train(
    model_name: str = "facebook/wav2vec2-base",
    output_dir: str = "./models/voiceauth",
    num_epochs: int = 10,
    learning_rate: float = 3e-5,
    batch_size: int = 8
):
    """
    Fine-tune Wav2Vec2 for AI voice detection.
    """
    # Load pre-trained model
    model = Wav2Vec2ForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        label2id={"HUMAN": 0, "AI_GENERATED": 1},
        id2label={0: "HUMAN", 1: "AI_GENERATED"}
    )
    
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
    
    # Freeze feature encoder (optional, helps prevent overfitting)
    model.freeze_feature_encoder()
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_steps=500,
        logging_steps=100,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=4
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics
    )
    
    # Train
    trainer.train()
    
    # Save model
    trainer.save_model(output_dir)
    feature_extractor.save_pretrained(output_dir)


Include:
- Support for custom dataset paths
- Mixed precision training
- Checkpoint saving
- Evaluation metrics
- Model freezing options
- Config file support
```

---

### PROMPT 15: Docker Configuration

```
Create Dockerfile and docker-compose.yml for production deployment:

Dockerfile:
FROM python:3.11-slim AS base

# Install system dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN useradd -m -u 1000 appuser

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY --chown=appuser:appuser . .

# Switch to non-root user
USER appuser

# Download model on build (optional)
# RUN python scripts/download_model.py

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]


docker-compose.yml:
version: "3.9"

services:
  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - API_KEYS=${API_KEYS}
      - MODEL_PATH=/app/models
      - REDIS_URL=redis://redis:6379
      - LOG_LEVEL=INFO
    volumes:
      - ./models:/app/models:ro
    depends_on:
      - redis
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/api/health"]
      interval: 30s
      timeout: 10s
      retries: 3

  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"
    volumes:
      - redis_data:/data
    restart: unless-stopped

volumes:
  redis_data:


docker-compose.prod.yml (for production):
- Multi-stage build for smaller image
- Health checks
- Resource limits
- Logging configuration
- Secrets management


Include:
- Multi-stage build for optimization
- GPU support configuration
- Health checks
- Volume mounts for models
- Environment variable handling
```

---

### PROMPT 16: Testing Suite

```
Create comprehensive tests in tests/:

tests/conftest.py:
import pytest
from fastapi.testclient import TestClient
from app.main import create_app

@pytest.fixture
def app():
    return create_app()

@pytest.fixture
def client(app):
    return TestClient(app)

@pytest.fixture
def api_key():
    return "test_api_key_12345"

@pytest.fixture
def valid_audio_base64():
    # Load sample audio and encode to base64
    pass

@pytest.fixture
def mock_voice_detector(mocker):
    # Mock the voice detector for unit tests
    pass


tests/unit/test_audio_processor.py:
class TestAudioProcessor:
    def test_decode_valid_base64(self):
        pass
    
    def test_decode_invalid_base64_raises_error(self):
        pass
    
    def test_convert_mp3_to_wav(self):
        pass
    
    def test_validate_audio_duration_valid(self):
        pass
    
    def test_validate_audio_duration_too_short(self):
        pass
    
    def test_normalize_audio(self):
        pass


tests/integration/test_api.py:
class TestVoiceDetectionAPI:
    def test_detect_valid_request(self, client, api_key, valid_audio_base64):
        response = client.post(
            "/api/voice-detection",
            headers={"x-api-key": api_key},
            json={
                "language": "English",
                "audioFormat": "mp3",
                "audioBase64": valid_audio_base64
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert data["classification"] in ["AI_GENERATED", "HUMAN"]
        assert 0.0 <= data["confidenceScore"] <= 1.0
    
    def test_detect_missing_api_key(self, client, valid_audio_base64):
        response = client.post("/api/voice-detection", json={...})
        assert response.status_code == 401
    
    def test_detect_invalid_api_key(self, client, valid_audio_base64):
        response = client.post(
            "/api/voice-detection",
            headers={"x-api-key": "invalid"},
            json={...}
        )
        assert response.status_code == 401
    
    def test_detect_invalid_language(self, client, api_key, valid_audio_base64):
        response = client.post(
            "/api/voice-detection",
            headers={"x-api-key": api_key},
            json={"language": "French", ...}
        )
        assert response.status_code == 422
    
    def test_health_check(self, client):
        response = client.get("/api/health")
        assert response.status_code == 200


Include:
- Unit tests for each service
- Integration tests for API endpoints
- Mocking for ML model (speed)
- Test fixtures for audio samples
- Coverage configuration (80%+ target)
```

---

### PROMPT 17: Documentation

```
Create comprehensive documentation:

README.md:
# VoiceAuth - AI Voice Detection API

Multi-language AI-generated voice detection API supporting Tamil, English, Hindi, Malayalam, and Telugu.

## Features
- 🎯 Binary classification: AI_GENERATED vs HUMAN
- 🌐 5 language support
- 🔒 API key authentication
- ⚡ Rate limiting
- 📊 Confidence scoring with explanations
- 🐳 Docker deployment ready

## Quick Start

```bash
# Clone repository
git clone https://github.com/your-repo/voiceauth.git
cd voiceauth

# Setup environment
cp .env.example .env
# Edit .env with your API keys

# Install dependencies
pip install -r requirements.txt

# Download model (first time only)
python scripts/download_model.py

# Run server
uvicorn app.main:app --reload
```

## API Usage

### Authentication
All requests require an API key in the header:
```
x-api-key: your_api_key_here
```

### Detect Voice
```bash
curl -X POST https://your-domain.com/api/voice-detection \
  -H "Content-Type: application/json" \
  -H "x-api-key: sk_test_123456789" \
  -d '{
    "language": "Tamil",
    "audioFormat": "mp3",
    "audioBase64": "SUQzBAAAAAAAI1..."
  }'
```

### Response
```json
{
  "status": "success",
  "language": "Tamil",
  "classification": "AI_GENERATED",
  "confidenceScore": 0.91,
  "explanation": "Unnatural pitch consistency and robotic speech patterns detected"
}
```

## Supported Languages
- Tamil
- English
- Hindi
- Malayalam
- Telugu

## Documentation
- [API Reference](docs/API.md)
- [Deployment Guide](docs/DEPLOYMENT.md)
- [Model Training](docs/TRAINING.md)


docs/API.md:
Complete OpenAPI specification with:
- All endpoints
- Request/response schemas
- Error codes
- Rate limits
- Authentication


docs/DEPLOYMENT.md:
- Docker deployment
- Kubernetes (optional)
- Environment configuration
- SSL/TLS setup
- Monitoring


Include:
- Clear examples
- Curl commands
- Error handling guide
- Performance considerations
```

---

### PROMPT 18: Logging & Monitoring

```
Create app/utils/logger.py for structured logging:

import structlog
from app.config import get_settings


def setup_logging():
    """Configure structured logging."""
    settings = get_settings()
    
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.StackInfoRenderer(),
            structlog.dev.set_exc_info,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.JSONRenderer() if settings.LOG_FORMAT == "json"
            else structlog.dev.ConsoleRenderer()
        ],
        wrapper_class=structlog.make_filtering_bound_logger(settings.LOG_LEVEL),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str = None):
    """Get a configured logger instance."""
    return structlog.get_logger(name)


# Request logging middleware
class RequestLoggingMiddleware:
    async def __call__(self, request: Request, call_next):
        request_id = str(uuid.uuid4())
        
        with structlog.contextvars.bound_contextvars(request_id=request_id):
            logger.info(
                "request_started",
                method=request.method,
                path=request.url.path,
                client_ip=request.client.host
            )
            
            start_time = time.time()
            response = await call_next(request)
            duration = time.time() - start_time
            
            logger.info(
                "request_completed",
                status_code=response.status_code,
                duration_ms=round(duration * 1000, 2)
            )
            
            response.headers["X-Request-ID"] = request_id
            return response


Include:
- Request/response logging
- Error logging with stack traces
- Performance metrics
- Correlation IDs
- Log levels from config
```

---

### PROMPT 19: Performance Optimization

```
Implement performance optimizations:

1. Model Optimization (app/ml/model_loader.py):
   - Use torch.compile() for PyTorch 2.0+
   - Enable CUDA optimizations
   - Use half precision (FP16) when possible
   - Implement model caching

2. Audio Processing Optimization (app/services/audio_processor.py):
   - Stream processing for large files
   - Memory-efficient array operations
   - Use numba for compute-intensive operations

3. API Optimization:
   - Connection pooling for Redis
   - Response compression (gzip)
   - Keep-alive connections
   - Async I/O throughout

4. Caching Strategy:
   - Cache model predictions for identical inputs (optional)
   - Cache feature extraction results
   - Use Redis for distributed caching

5. Benchmarking Script (scripts/benchmark.py):
   - Measure inference latency
   - Measure audio processing time
   - Measure API response time
   - Generate performance report


Include:
- Performance logging
- Memory profiling
- GPU utilization monitoring
- Bottleneck identification
```

---

## 🚀 QUICK START CHECKLIST

1. ✅ Initialize project structure (Prompt 1)
2. ✅ Setup dependencies (Prompt 2)
3. ✅ Create configuration system (Prompt 3)
4. ✅ Define Pydantic models (Prompt 4)
5. ✅ Build audio processor (Prompt 5)
6. ✅ Create ML pipeline (Prompt 6)
7. ✅ Build voice detector service (Prompt 7)
8. ✅ Create explainability service (Prompt 8)
9. ✅ Setup API routes (Prompt 9)
10. ✅ Implement authentication (Prompt 10)
11. ✅ Add rate limiting (Prompt 11)
12. ✅ Setup error handling (Prompt 12)
13. ✅ Create main application (Prompt 13)
14. ✅ Create training script (Prompt 14)
15. ✅ Docker configuration (Prompt 15)
16. ✅ Write tests (Prompt 16)
17. ✅ Documentation (Prompt 17)
18. ✅ Logging & monitoring (Prompt 18)
19. ✅ Performance optimization (Prompt 19)

---

## 🎬 DEMO FLOW FOR HACKATHON

1. **Start API**: `docker-compose up -d`
2. **Generate API Key**: `python scripts/generate_api_key.py`
3. **Health Check**: `curl http://localhost:8000/api/health`
4. **Test Detection**: Use provided sample audio
5. **Show Response**: Classification + confidence + explanation
6. **Multi-Language Demo**: Test with Tamil, Hindi, English samples
7. **Show Rate Limiting**: Demonstrate 429 response
8. **Show Invalid Key**: Demonstrate 401 response

---

## 💡 KEY DIFFERENTIATORS

- **Wav2Vec2 Foundation**: State-of-the-art speech model
- **Multi-Language Support**: 5 Indian languages
- **Explainable AI**: Human-readable explanations
- **Production Ready**: Docker, rate limiting, authentication
- **Professional Code**: Type hints, tests, documentation

---

## 🔧 TROUBLESHOOTING

**Model Loading Issues:**
- Check GPU memory availability
- Verify model path in .env
- Try CPU fallback

**Audio Processing Errors:**
- Verify ffmpeg is installed
- Check audio format (must be MP3)
- Validate base64 encoding

**Performance Issues:**
- Enable GPU if available
- Use FP16 precision
- Check audio duration limits

---

*Generated for Hackathon - AI Voice Detection Challenge*
*Last Updated: February 2026*