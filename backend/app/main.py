"""FastAPI application entrypoint."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.translate import router as translate_router
from app.backends import create_backend
from app.config import Settings, get_settings
from app.services.translator import TranslationService


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    app = FastAPI(
        title="PLaMo Local Translate API",
        version="0.1.0",
        description="Local translation web API powered by PLaMo Translate and Apple MLX",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    backend = create_backend(cfg)
    app.state.settings = cfg
    app.state.translation_service = TranslationService(backend=backend, settings=cfg)

    app.include_router(translate_router)
    return app


app = create_app()
