"""Prompt builders for PLaMo Translate models (PLaMo 3 PFML3 & PLaMo 2)."""

from __future__ import annotations

from app.core.languages import resolve_plamo2_language_name


def build_translation_prompt(
    text: str,
    target_lang: str,
    source_lang: str = "auto",
    prompt_format: str = "plamo3",
) -> str:
    """Build a model-specific translation prompt.

    Args:
        text: Source text to translate.
        target_lang: Target language code (e.g. "ja", "en").
        source_lang: Source language code, or "auto" for automatic detection.
        prompt_format: Either "plamo3" (PFML3 format) or "plamo2".
    """
    fmt = prompt_format.lower().strip()
    if fmt == "plamo2":
        return _build_plamo2_prompt(text=text, target_lang=target_lang, source_lang=source_lang)
    if fmt == "plamo3":
        return _build_plamo3_prompt(text=text, target_lang=target_lang, source_lang=source_lang)
    raise ValueError(f"Unsupported prompt_format: {prompt_format!r}. Use 'plamo3' or 'plamo2'.")


def _build_plamo3_prompt(text: str, target_lang: str, source_lang: str) -> str:
    """Build PFML3 prompt used by PLaMo-3-Translate models."""
    src_part = ""
    if source_lang and source_lang.lower() != "auto":
        src_part = f"<|plamo:key|>lang<|plamo:val|>{source_lang}"

    return (
        "<|plamo:tag|>dataset<|plamo:msg|>translation"
        f"<|plamo:tag|>input{src_part}<|plamo:msg|>{text}"
        f"<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>{target_lang}<|plamo:msg|>"
    )


def _build_plamo2_prompt(text: str, target_lang: str, source_lang: str) -> str:
    """Build prompt used by PLaMo-2-Translate models."""
    target_name = resolve_plamo2_language_name(target_lang)
    if source_lang and source_lang.lower() != "auto":
        source_name = resolve_plamo2_language_name(source_lang)
        input_header = f"<|plamo:op|>input lang={source_name}"
    else:
        input_header = "<|plamo:op|>input"

    return (
        "<|plamo:op|>dataset\n"
        "translation\n"
        f"{input_header}\n"
        f"{text}\n"
        f"<|plamo:op|>output lang={target_name}\n"
    )
