"""Tests for PLaMo translation prompt builders."""

from __future__ import annotations

import pytest

from app.core.prompt import build_translation_prompt


def test_plamo3_prompt_auto_source() -> None:
    prompt = build_translation_prompt(
        text="Hello world",
        target_lang="ja",
        source_lang="auto",
        prompt_format="plamo3",
    )
    assert prompt == (
        "<|plamo:tag|>dataset<|plamo:msg|>translation"
        "<|plamo:tag|>input<|plamo:msg|>Hello world"
        "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>ja<|plamo:msg|>"
    )


def test_plamo3_prompt_explicit_source() -> None:
    prompt = build_translation_prompt(
        text="こんにちは",
        target_lang="en",
        source_lang="ja",
        prompt_format="plamo3",
    )
    assert "<|plamo:tag|>input<|plamo:key|>lang<|plamo:val|>ja<|plamo:msg|>こんにちは" in prompt
    assert "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>" in prompt


def test_plamo2_prompt() -> None:
    prompt = build_translation_prompt(
        text="こんにちは",
        target_lang="en",
        source_lang="ja",
        prompt_format="plamo2",
    )
    assert "<|plamo:op|>input lang=Japanese" in prompt
    assert "<|plamo:op|>output lang=English" in prompt


def test_invalid_prompt_format() -> None:
    with pytest.raises(ValueError):
        build_translation_prompt(text="hi", target_lang="ja", prompt_format="unknown")
