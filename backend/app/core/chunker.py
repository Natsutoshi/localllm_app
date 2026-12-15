"""Paragraph-aware text chunker for long translation inputs."""

from __future__ import annotations

import re

_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[。！？.!?])\s+")


def split_text_into_chunks(text: str, max_chars: int = 1500) -> list[str]:
    """Split text into chunks preserving paragraph boundaries where possible."""
    normalized = text.replace("\r\n", "\n")
    if len(normalized) <= max_chars:
        return [normalized]

    paragraphs = normalized.split("\n\n")
    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            if current_parts:
                chunks.append("\n\n".join(current_parts))
                current_parts = []
                current_len = 0
            chunks.extend(_split_long_paragraph(paragraph, max_chars))
            continue

        additional_len = len(paragraph) + (2 if current_parts else 0)
        if current_len + additional_len > max_chars and current_parts:
            chunks.append("\n\n".join(current_parts))
            current_parts = [paragraph]
            current_len = len(paragraph)
        else:
            current_parts.append(paragraph)
            current_len += additional_len

    if current_parts:
        chunks.append("\n\n".join(current_parts))

    return chunks


def _split_long_paragraph(paragraph: str, max_chars: int) -> list[str]:
    """Split a single oversized paragraph by sentences, falling back to fixed width."""
    sentences = _SENTENCE_BOUNDARY_RE.split(paragraph)
    chunks: list[str] = []
    buffer = ""

    for sentence in sentences:
        if len(sentence) > max_chars:
            if buffer:
                chunks.append(buffer)
                buffer = ""
            for i in range(0, len(sentence), max_chars):
                chunks.append(sentence[i : i + max_chars])
            continue

        candidate = f"{buffer} {sentence}".strip() if buffer else sentence
        if len(candidate) > max_chars and buffer:
            chunks.append(buffer)
            buffer = sentence
        else:
            buffer = candidate

    if buffer:
        chunks.append(buffer)

    return chunks
