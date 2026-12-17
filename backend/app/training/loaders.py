"""Loaders for parallel corpora, glossaries, and raw monolingual documents."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

from app.core.chunker import split_text_into_chunks

PairOrigin = Literal["parallel", "glossary", "back_translated"]

_FENCED_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```", re.MULTILINE)
_MD_HEADING_PREFIX_RE = re.compile(r"^#{1,6}\s+")


@dataclass(frozen=True)
class TranslationPair:
    source_text: str
    target_text: str
    origin: PairOrigin
    source_file: str


@dataclass(frozen=True)
class DocumentSegment:
    text: str
    source_file: str
    segment_index: int


@dataclass
class LoadStats:
    files_scanned: int = 0
    records_loaded: int = 0
    records_skipped: int = 0


def _pick_field(row: dict[str, Any], candidates: list[str]) -> str:
    lowered = {str(k).strip().lower(): v for k, v in row.items() if k is not None}
    for key in candidates:
        val = lowered.get(key.lower())
        if val is not None:
            text = str(val).strip()
            if text:
                return text
    return ""


def _iter_files(directory: Path, suffixes: set[str]) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(
        p
        for p in directory.rglob("*")
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in suffixes
    )


def load_parallel_pairs(
    directory: Path,
    source_lang: str,
    target_lang: str,
) -> tuple[list[TranslationPair], LoadStats]:
    """Load parallel translation pairs from CSV, TSV, and JSONL files."""
    stats = LoadStats()
    pairs: list[TranslationPair] = []
    source_keys = ["source", "src", "input", source_lang]
    target_keys = ["target", "tgt", "output", "translation", target_lang]

    for file_path in _iter_files(directory, {".csv", ".tsv", ".jsonl"}):
        stats.files_scanned += 1
        suffix = file_path.suffix.lower()
        rows: list[dict[str, Any]] = []

        if suffix in {".csv", ".tsv"}:
            delimiter = "\t" if suffix == ".tsv" else ","
            with file_path.open("r", encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh, delimiter=delimiter)
                rows = list(reader)
        elif suffix == ".jsonl":
            with file_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    obj = json.loads(stripped)
                    if isinstance(obj, dict):
                        rows.append(obj)

        for row in rows:
            src = _pick_field(row, source_keys)
            tgt = _pick_field(row, target_keys)
            if not src or not tgt:
                stats.records_skipped += 1
                continue
            pairs.append(
                TranslationPair(
                    source_text=src,
                    target_text=tgt,
                    origin="parallel",
                    source_file=str(file_path.name),
                )
            )
            stats.records_loaded += 1

    return pairs, stats


def load_glossary_pairs(
    directory: Path,
    source_lang: str,
    target_lang: str,
) -> tuple[list[TranslationPair], LoadStats]:
    """Load glossary term pairs (and optional example sentences) from CSV, TSV, or YAML."""
    stats = LoadStats()
    pairs: list[TranslationPair] = []
    source_keys = ["source", "term", "src", source_lang]
    target_keys = ["target", "translation", "tgt", target_lang]

    for file_path in _iter_files(directory, {".csv", ".tsv", ".yaml", ".yml"}):
        stats.files_scanned += 1
        suffix = file_path.suffix.lower()
        entries: list[dict[str, Any]] = []

        if suffix in {".csv", ".tsv"}:
            delimiter = "\t" if suffix == ".tsv" else ","
            with file_path.open("r", encoding="utf-8-sig", newline="") as fh:
                entries = list(csv.DictReader(fh, delimiter=delimiter))
        else:
            with file_path.open("r", encoding="utf-8") as fh:
                loaded = yaml.safe_load(fh)
            if isinstance(loaded, list):
                entries = [item for item in loaded if isinstance(item, dict)]
            elif isinstance(loaded, dict):
                raw_entries = loaded.get("entries") or loaded.get("terms") or []
                if isinstance(raw_entries, list):
                    entries = [item for item in raw_entries if isinstance(item, dict)]

        for row in entries:
            src = _pick_field(row, source_keys)
            tgt = _pick_field(row, target_keys)
            if not src or not tgt:
                stats.records_skipped += 1
                continue

            pairs.append(
                TranslationPair(
                    source_text=src,
                    target_text=tgt,
                    origin="glossary",
                    source_file=str(file_path.name),
                )
            )
            stats.records_loaded += 1

            ex_src = _pick_field(row, ["example_source", f"example_{source_lang}"])
            ex_tgt = _pick_field(row, ["example_target", f"example_{target_lang}"])
            if ex_src and ex_tgt:
                pairs.append(
                    TranslationPair(
                        source_text=ex_src,
                        target_text=ex_tgt,
                        origin="glossary",
                        source_file=str(file_path.name),
                    )
                )
                stats.records_loaded += 1

    return pairs, stats


def _clean_document_text(raw_text: str, is_markdown: bool) -> str:
    text = raw_text.replace("\r\n", "\n")
    if is_markdown:
        # Remove fenced code blocks so code snippets are not sent to back-translation.
        text = _FENCED_CODE_BLOCK_RE.sub("\n", text)
        lines = [_MD_HEADING_PREFIX_RE.sub("", line) for line in text.split("\n")]
        text = "\n".join(lines)
    return text.strip()


def _read_document_file(file_path: Path) -> str:
    suffix = file_path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return file_path.read_text(encoding="utf-8")
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError(
                f"PDF ファイル ({file_path.name}) の読み込みには pypdf が必要です。"
                " `backend/.venv/bin/pip install pypdf` を実行してください。"
            ) from exc
        reader = PdfReader(str(file_path))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    return ""


def load_document_segments(
    directory: Path,
    chunk_max_chars: int = 600,
    min_chars: int = 15,
) -> tuple[list[DocumentSegment], LoadStats]:
    """Load monolingual documents (.txt, .md, .pdf) and split them into clean segments."""
    stats = LoadStats()
    segments: list[DocumentSegment] = []

    for file_path in _iter_files(directory, {".txt", ".md", ".pdf"}):
        stats.files_scanned += 1
        raw_text = _read_document_file(file_path)
        cleaned = _clean_document_text(
            raw_text,
            is_markdown=file_path.suffix.lower() == ".md",
        )
        if not cleaned:
            continue

        raw_chunks = split_text_into_chunks(cleaned, max_chars=chunk_max_chars)
        seg_idx = 0
        for chunk in raw_chunks:
            normalized = chunk.strip()
            if len(normalized) < min_chars:
                stats.records_skipped += 1
                continue
            segments.append(
                DocumentSegment(
                    text=normalized,
                    source_file=str(file_path.name),
                    segment_index=seg_idx,
                )
            )
            seg_idx += 1
            stats.records_loaded += 1

    return segments, stats
