"""
VoiceAuth API - Main Application Entry Point.

FastAPI application for AI-generated voice detection.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from app.api.middleware.error_handler import setup_exception_handlers
from app.api.middleware.rate_limiter import limiter
from app.api.routes import health
from app.api.routes import voice_detection
from app.config import get_settings
from app.ml.model_loader import ModelLoader
from app.utils.logger import get_logger
from app.utils.logger import setup_logging

# Initialize logging first
setup_logging()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.

    Handles startup and shutdown events:
    - Startup: Load ML model, run warmup
    - Shutdown: Unload model, cleanup
    """
    # =========================================================================
    # STARTUP
    # =========================================================================
    logger.info("Starting VoiceAuth API...")

    # Initialize model loader
    model_loader = ModelLoader()
    app.state.model_loader = model_loader

    # Load ML model
    logger.info("Loading ML model...")
    try:
        await model_loader.load_model_async()
        logger.info("ML model loaded successfully")

        # Run warmup inference
        logger.info("Running model warmup...")
        model_loader.warmup()
        logger.info("Model warmup complete")

    except Exception as e:
        logger.error("Failed to load ML model", error=str(e))
        # Continue without model for health checks
        # Actual detection will fail with proper error

    logger.info("VoiceAuth API is ready!")

    yield

    # =========================================================================
    # SHUTDOWN
    # =========================================================================
    logger.info("Shutting down VoiceAuth API...")

    # Unload model
    if hasattr(app.state, "model_loader"):
        app.state.model_loader.unload_model()

    logger.info("Shutdown complete")


def create_app() -> FastAPI:
    """
    Create and configure the FastAPI application.

    Returns:
        Configured FastAPI application
    """
    settings = get_settings()

    # Create FastAPI app
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description="""
# VoiceAuth - AI Voice Detection API

Detect whether a voice sample is **AI-generated** or **human-spoken** across 5 languages.

## Supported Languages
- Tamil
- English
- Hindi
- Malayalam
- Telugu

## Authentication
All detection requests require an API key in the `x-api-key` header.

## Rate Limiting
Default: 100 requests per minute per API key.
        """,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    # =========================================================================
    # MIDDLEWARE
    # =========================================================================

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list or ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Rate limiting
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

    # =========================================================================
    # EXCEPTION HANDLERS
    # =========================================================================
    setup_exception_handlers(app)

    # =========================================================================
    # ROUTES
    # =========================================================================
    @app.get("/", include_in_schema=False)
    async def root():
        from fastapi.responses import RedirectResponse
        return RedirectResponse(url="/docs")

    app.include_router(
        health.router,
        prefix="/api",
        tags=["Health"],
    )
    app.include_router(
        voice_detection.router,
        prefix="/api",
        tags=["Voice Detection"],
    )
    
    # Federated Learning routes (Phase 2)
    from app.api.routes import federated
    app.include_router(
        federated.router,
        prefix="/api",
        tags=["Federated Learning"],
    )

    return app


# Create application instance
app = create_app()


def main() -> None:
    """Run the application using uvicorn."""
    import uvicorn

    settings = get_settings()

    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level=settings.LOG_LEVEL.lower(),
    )


if __name__ == "__main__":
    main()
