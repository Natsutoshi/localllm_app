"""Request and response schemas for translation endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class LanguageItem(BaseModel):
    code: str
    name: str
    native_name: str
    plamo2_name: str


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=50000, description="翻訳元テキスト")
    source_lang: str = Field(
        default="auto",
        description="翻訳元の言語コード（'auto' で自動判定）",
    )
    target_lang: str = Field(
        default="ja",
        description="翻訳先の言語コード（例: 'ja', 'en'）",
    )
    max_tokens: int | None = Field(
        default=None,
        ge=1,
        le=8192,
        description="1チャンクあたりの最大生成トークン数（未指定時はデフォルト設定）",
    )


class TranslateResponse(BaseModel):
    translated_text: str
    source_lang: str
    target_lang: str
    model_id: str
    backend: str
    chunk_count: int


class HealthResponse(BaseModel):
    status: str
    backend: str
    model_id: str
    model_loaded: bool
    adapter_path: str | None = None
