"""Routes package."""

from app.api.routes import health
from app.api.routes import voice_detection

__all__ = [
    "health",
    "voice_detection",
]
