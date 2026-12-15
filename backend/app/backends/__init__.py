"""Inference backend abstraction and factory."""

from __future__ import annotations

from app.backends.base import TranslationBackend
from app.backends.mlx_backend import MlxTranslationBackend
from app.backends.mock_backend import MockTranslationBackend
from app.config import Settings


def create_backend(settings: Settings) -> TranslationBackend:
    """Create a translation backend instance based on application settings."""
    if settings.backend == "mlx":
        return MlxTranslationBackend(model_id=settings.model_id)
    if settings.backend == "mock":
        return MockTranslationBackend(model_id=settings.model_id)
    raise ValueError(
        f"Unsupported PLAMO_BACKEND: {settings.backend!r}. Use 'mlx' or 'mock'."
    )


__all__ = [
    "TranslationBackend",
    "MlxTranslationBackend",
    "MockTranslationBackend",
    "create_backend",
]
