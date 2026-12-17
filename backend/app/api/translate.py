"""Translation and health REST / SSE API routes."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.core.languages import SUPPORTED_LANGUAGES
from app.schemas.translate import (
    HealthResponse,
    LanguageItem,
    TranslateRequest,
    TranslateResponse,
)
from app.services.translator import TranslationService

router = APIRouter(prefix="/api", tags=["translation"])


def _get_service(request: Request) -> TranslationService:
    return request.app.state.translation_service


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    service = _get_service(request)
    return HealthResponse(
        status="ok",
        backend=service.backend.name,
        model_id=service.backend.model_id,
        model_loaded=service.backend.is_loaded,
        adapter_path=service.backend.adapter_path,
    )


@router.get("/languages", response_model=list[LanguageItem])
async def list_languages() -> list[LanguageItem]:
    return SUPPORTED_LANGUAGES


@router.post("/translate", response_model=TranslateResponse)
async def translate(body: TranslateRequest, request: Request) -> TranslateResponse:
    service = _get_service(request)
    try:
        translated, chunk_count = await asyncio.to_thread(
            service.translate,
            text=body.text,
            target_lang=body.target_lang,
            source_lang=body.source_lang,
            max_tokens=body.max_tokens,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return TranslateResponse(
        translated_text=translated,
        source_lang=body.source_lang,
        target_lang=body.target_lang,
        model_id=service.backend.model_id,
        backend=service.backend.name,
        chunk_count=chunk_count,
    )


@router.post("/translate/stream")
async def translate_stream(body: TranslateRequest, request: Request) -> StreamingResponse:
    service = _get_service(request)

    async def event_generator() -> AsyncIterator[str]:
        try:
            async for token in service.stream_translate(
                text=body.text,
                target_lang=body.target_lang,
                source_lang=body.source_lang,
                max_tokens=body.max_tokens,
            ):
                if await request.is_disconnected():
                    break
                payload = json.dumps({"type": "token", "text": token}, ensure_ascii=False)
                yield f"data: {payload}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
        except Exception as exc:  # noqa: BLE001
            error_payload = json.dumps(
                {"type": "error", "message": str(exc)},
                ensure_ascii=False,
            )
            yield f"data: {error_payload}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
