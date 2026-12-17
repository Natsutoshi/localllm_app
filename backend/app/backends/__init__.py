"""Inference backend abstraction and factory."""

from __future__ import annotations

import platform

from app.backends.base import TranslationBackend
from app.backends.cuda_backend import CudaTranslationBackend
from app.backends.mlx_backend import MlxTranslationBackend
from app.backends.mock_backend import MockTranslationBackend
from app.config import Settings


def _resolve_backend_name(configured: str) -> str:
    if configured != "auto":
        return configured
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return "mlx"
    return "cuda"


def create_backend(settings: Settings) -> TranslationBackend:
    """Create a translation backend instance based on application settings."""
    backend_name = _resolve_backend_name(settings.backend)
    if backend_name == "mlx":
        return MlxTranslationBackend(
            model_id=settings.model_id,
            adapter_path=settings.adapter_path,
        )
    if backend_name == "cuda":
        return CudaTranslationBackend(
            model_id=settings.model_id,
            adapter_path=settings.adapter_path,
            use_4bit=settings.cuda_4bit,
        )
    if backend_name == "mock":
        return MockTranslationBackend(
            model_id=settings.model_id,
            adapter_path=settings.adapter_path,
        )
    raise ValueError(
        f"Unsupported PLAMO_BACKEND: {settings.backend!r}. Use 'auto', 'mlx', 'cuda', or 'mock'."
    )


__all__ = [
    "TranslationBackend",
    "CudaTranslationBackend",
    "MlxTranslationBackend",
    "MockTranslationBackend",
    "create_backend",
]
