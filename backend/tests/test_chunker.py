"""Tests for paragraph-aware text chunker."""

from __future__ import annotations

from app.core.chunker import split_text_into_chunks


def test_short_text_returns_single_chunk() -> None:
    chunks = split_text_into_chunks("Hello world", max_chars=100)
    assert chunks == ["Hello world"]


def test_splits_on_paragraph_boundaries() -> None:
    text = "Paragraph one.\n\nParagraph two.\n\nParagraph three."
    chunks = split_text_into_chunks(text, max_chars=30)
    assert len(chunks) == 2
    assert chunks[0] == "Paragraph one.\n\nParagraph two."
    assert chunks[1] == "Paragraph three."


def test_splits_oversized_paragraph() -> None:
    long_text = "A" * 120
    chunks = split_text_into_chunks(long_text, max_chars=50)
    assert [len(c) for c in chunks] == [50, 50, 20]
