"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

# Load backend/.env if present
_BACKEND_DIR = Path(__file__).resolve().parent.parent
load_dotenv(_BACKEND_DIR / ".env")


def _parse_origins(raw: str) -> list[str]:
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def _parse_optional_path(raw: str | None) -> str | None:
    if not raw:
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    path = Path(stripped).expanduser()
    if not path.is_absolute():
        path = (_BACKEND_DIR / path).resolve()
    return str(path)


@dataclass(frozen=True)
class Settings:
    backend: str = field(default_factory=lambda: os.getenv("PLAMO_BACKEND", "auto").lower())
    model_id: str = field(
        default_factory=lambda: os.getenv(
            "PLAMO_MODEL_ID", "pfnet/plamo-3-translate-2b-MLX-4bit"
        )
    )
    adapter_path: str | None = field(
        default_factory=lambda: _parse_optional_path(os.getenv("PLAMO_ADAPTER_PATH"))
    )
    cuda_4bit: bool = field(
        default_factory=lambda: os.getenv("PLAMO_CUDA_4BIT", "true").lower()
        in {"1", "true", "yes"}
    )
    prompt_format: str = field(
        default_factory=lambda: os.getenv("PLAMO_PROMPT_FORMAT", "plamo3").lower()
    )
    max_tokens: int = field(
        default_factory=lambda: int(os.getenv("PLAMO_MAX_TOKENS", "2048"))
    )
    chunk_max_chars: int = field(
        default_factory=lambda: int(os.getenv("PLAMO_CHUNK_MAX_CHARS", "1500"))
    )
    cors_origins: list[str] = field(
        default_factory=lambda: _parse_origins(
            os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
        )
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
