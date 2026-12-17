"""Tests for parallel, glossary, and monolingual document loaders."""

from __future__ import annotations

import json
from pathlib import Path

from app.training.loaders import (
    load_document_segments,
    load_glossary_pairs,
    load_parallel_pairs,
)


def test_load_parallel_csv_tsv_jsonl(tmp_path: Path) -> None:
    (tmp_path / "sample.csv").write_text(
        "source,target\nHello,こんにちは\nMissingOnly,\n",
        encoding="utf-8",
    )
    (tmp_path / "sample.tsv").write_text(
        "en\tja\nGood night\tおやすみなさい\n",
        encoding="utf-8",
    )
    (tmp_path / "sample.jsonl").write_text(
        json.dumps({"en": "Thank you", "ja": "ありがとうございます"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    pairs, stats = load_parallel_pairs(tmp_path, source_lang="en", target_lang="ja")
    assert stats.files_scanned == 3
    assert stats.records_loaded == 3
    assert stats.records_skipped == 1
    assert [(p.source_text, p.target_text) for p in pairs] == [
        ("Hello", "こんにちは"),
        ("Thank you", "ありがとうございます"),
        ("Good night", "おやすみなさい"),
    ]


def test_load_glossary_yaml_with_examples(tmp_path: Path) -> None:
    (tmp_path / "terms.yaml").write_text(
        (
            "entries:\n"
            "  - source: Fine-tuning\n"
            "    target: ファインチューニング\n"
            "    example_source: We ran LoRA fine-tuning locally.\n"
            "    example_target: ローカル環境でLoRAファインチューニングを実行しました。\n"
            "  - source: IncompleteOnly\n"
        ),
        encoding="utf-8",
    )

    pairs, stats = load_glossary_pairs(tmp_path, source_lang="en", target_lang="ja")
    assert stats.files_scanned == 1
    assert stats.records_loaded == 2
    assert stats.records_skipped == 1
    assert pairs[0].origin == "glossary"
    assert pairs[1].source_text == "We ran LoRA fine-tuning locally."


def test_load_document_segments_cleans_markdown_and_skips_short(tmp_path: Path) -> None:
    (tmp_path / "guide.md").write_text(
        (
            "# タイトル\n\n"
            "これは十分に長い社内マニュアルの段落です。翻訳モデルに文体を学習させます。\n\n"
            "```python\nprint('ignore code block')\n```\n\n"
            "短い\n"
        ),
        encoding="utf-8",
    )

    segments, stats = load_document_segments(tmp_path, chunk_max_chars=120, min_chars=15)
    assert stats.files_scanned == 1
    assert len(segments) == 1
    assert "ignore code block" not in segments[0].text
    assert "社内マニュアル" in segments[0].text
