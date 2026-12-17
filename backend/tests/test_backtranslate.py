"""Tests for back-translation pipeline, caching, and quality filters."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from app.backends.base import TranslationBackend
from app.training.backtranslate import backtranslate_segments, passes_quality_filter
from app.training.config import load_context_config
from app.training.loaders import DocumentSegment


class _CountingFakeBackend(TranslationBackend):
    name = "fake"

    def __init__(self, responses: dict[str, str]) -> None:
        self.model_id = "fake-model"
        self.responses = responses
        self.calls = 0

    @property
    def is_loaded(self) -> bool:
        return True

    def stream_generate(self, prompt: str, max_tokens: int) -> Iterator[str]:
        self.calls += 1
        for key, value in self.responses.items():
            if key in prompt:
                yield value
                return
        yield "Translated synthetic English sentence."


def test_quality_filter_rejects_bad_pairs() -> None:
    assert passes_quality_filter("Hello world", "こんにちは世界", 0.15, 6.0) is True
    assert passes_quality_filter("", "こんにちは", 0.15, 6.0) is False
    assert passes_quality_filter("Same text", "Same text", 0.15, 6.0) is False
    assert passes_quality_filter("Hi <|plamo:tag|>", "こんにちは", 0.15, 6.0) is False
    assert passes_quality_filter("A", "あ" * 100, 0.15, 6.0) is False


def test_backtranslate_uses_authentic_doc_as_target_and_caches(tmp_path: Path) -> None:
    cfg_path = tmp_path / "context.yaml"
    cfg_path.write_text(
        (
            "project:\n  source_lang: en\n  target_lang: ja\n"
            "bucket:\n  documents:\n    doc_lang: ja\n    cache_dir: cache\n"
        ),
        encoding="utf-8",
    )
    cfg = load_context_config(cfg_path)

    doc_text = "本システムは完全ローカル環境で動作する翻訳基盤です。"
    bad_text = "異常タグが出る入力テキストです。"
    segments = [
        DocumentSegment(text=doc_text, source_file="doc.md", segment_index=0),
        DocumentSegment(text=bad_text, source_file="doc.md", segment_index=1),
    ]

    backend = _CountingFakeBackend(
        {
            doc_text: "This system is a translation platform running fully locally.",
            bad_text: "broken <|plamo:op|> output",
        }
    )

    # First run: calls backend and writes cache
    pairs1, stats1 = backtranslate_segments(segments, cfg, backend)
    assert backend.calls == 2
    assert stats1.newly_translated == 2
    assert stats1.cache_hits == 0
    assert stats1.filtered_out == 1
    assert len(pairs1) == 1
    assert pairs1[0].source_text == "This system is a translation platform running fully locally."
    assert pairs1[0].target_text == doc_text

    # Second run: 100% cache hit, zero new backend calls
    pairs2, stats2 = backtranslate_segments(segments, cfg, backend)
    assert backend.calls == 2
    assert stats2.cache_hits == 2
    assert stats2.newly_translated == 0
    assert len(pairs2) == 1
