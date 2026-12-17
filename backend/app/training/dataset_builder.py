"""Dataset assembly, deduplication, splitting, and JSONL export for mlx_lm.lora."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from app.backends.base import TranslationBackend
from app.backends.cuda_backend import CudaTranslationBackend
from app.backends.mlx_backend import MlxTranslationBackend
from app.backends.mock_backend import MockTranslationBackend
from app.core.prompt import build_translation_prompt
from app.training.backtranslate import BackTranslateStats, backtranslate_segments
from app.training.config import ContextConfig, ResolvedRuntime
from app.training.loaders import (
    LoadStats,
    TranslationPair,
    load_document_segments,
    load_glossary_pairs,
    load_parallel_pairs,
)


@dataclass
class DatasetBuildReport:
    output_dir: Path
    parallel_stats: LoadStats = field(default_factory=LoadStats)
    glossary_stats: LoadStats = field(default_factory=LoadStats)
    documents_stats: LoadStats = field(default_factory=LoadStats)
    backtranslate_stats: BackTranslateStats = field(default_factory=BackTranslateStats)
    dropped_too_long: int = 0
    dropped_duplicates: int = 0
    train_count: int = 0
    valid_count: int = 0
    sample_records: list[dict[str, str]] = field(default_factory=list)


def _create_backtranslate_backend(
    config: ContextConfig,
    runtime: ResolvedRuntime | None = None,
) -> TranslationBackend:
    resolved_runtime = runtime or config.resolve_runtime()
    backend_kind = config.resolve_backtranslate_backend(resolved_runtime)
    model_id = config.resolve_base_model(resolved_runtime)
    if backend_kind == "mock":
        return MockTranslationBackend(model_id=model_id, delay_seconds=0.0)
    if backend_kind == "cuda":
        return CudaTranslationBackend(
            model_id=model_id,
            use_4bit=config.training.cuda.use_4bit,
        )
    return MlxTranslationBackend(model_id=model_id)


def _pair_to_completion_record(pair: TranslationPair, config: ContextConfig) -> dict[str, str]:
    prompt = build_translation_prompt(
        text=pair.source_text,
        source_lang=config.project.source_lang,
        target_lang=config.project.target_lang,
        prompt_format=config.model.prompt_format,
    )
    return {
        "prompt": prompt,
        "completion": pair.target_text,
    }


def _deduplicate_and_filter(
    pairs: list[TranslationPair],
    max_chars: int,
) -> tuple[list[TranslationPair], int, int]:
    seen: set[tuple[str, str]] = set()
    kept: list[TranslationPair] = []
    dropped_too_long = 0
    dropped_duplicates = 0

    for pair in pairs:
        if len(pair.source_text) > max_chars or len(pair.target_text) > max_chars:
            dropped_too_long += 1
            continue
        key = (pair.source_text.strip(), pair.target_text.strip())
        if key in seen:
            dropped_duplicates += 1
            continue
        seen.add(key)
        kept.append(pair)

    return kept, dropped_too_long, dropped_duplicates


def _split_train_valid(
    pairs: list[TranslationPair],
    valid_ratio: float,
    min_valid_samples: int,
    seed: int,
) -> tuple[list[TranslationPair], list[TranslationPair]]:
    """Split pairs into train/valid, prioritizing authentic parallel pairs for valid."""
    if len(pairs) < 2 or (valid_ratio == 0.0 and min_valid_samples == 0):
        return list(pairs), []

    rng = random.Random(seed)
    target_valid = max(min_valid_samples, int(round(len(pairs) * valid_ratio)))
    # Always keep at least 1 sample in train.
    target_valid = min(target_valid, len(pairs) - 1)

    parallel_pool = [p for p in pairs if p.origin == "parallel"]
    other_pool = [p for p in pairs if p.origin != "parallel"]
    rng.shuffle(parallel_pool)
    rng.shuffle(other_pool)

    # Prefer authentic parallel pairs in valid so evaluation measures real translation quality.
    valid_pairs: list[TranslationPair] = []
    take_from_parallel = min(target_valid, len(parallel_pool))
    valid_pairs.extend(parallel_pool[:take_from_parallel])
    remaining_parallel = parallel_pool[take_from_parallel:]

    still_needed = target_valid - len(valid_pairs)
    if still_needed > 0:
        valid_pairs.extend(other_pool[:still_needed])
        remaining_other = other_pool[still_needed:]
    else:
        remaining_other = other_pool

    train_pairs = remaining_parallel + remaining_other
    rng.shuffle(train_pairs)
    return train_pairs, valid_pairs


def _write_jsonl(path: Path, records: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_datasets(
    config: ContextConfig,
    backtranslate_backend: TranslationBackend | None = None,
    dry_run: bool = False,
    runtime: ResolvedRuntime | None = None,
) -> DatasetBuildReport:
    """Collect bucket inputs, run back-translation if enabled, and emit train/valid JSONL."""
    resolved_runtime = runtime or config.resolve_runtime()
    report = DatasetBuildReport(output_dir=config.dataset_output_dir_path)
    all_pairs: list[TranslationPair] = []

    # 1. Parallel corpora
    if config.bucket.parallel.enabled:
        parallel_pairs, report.parallel_stats = load_parallel_pairs(
            directory=config.parallel_dir_path,
            source_lang=config.project.source_lang,
            target_lang=config.project.target_lang,
        )
        if config.bucket.parallel.weight < 1.0 and parallel_pairs:
            rng = random.Random(config.dataset.seed)
            keep_n = max(1, int(round(len(parallel_pairs) * config.bucket.parallel.weight)))
            rng.shuffle(parallel_pairs)
            parallel_pairs = parallel_pairs[:keep_n]
        all_pairs.extend(parallel_pairs)

    # 2. Glossary
    if config.bucket.glossary.enabled and config.bucket.glossary.use_in_training:
        glossary_pairs, report.glossary_stats = load_glossary_pairs(
            directory=config.glossary_dir_path,
            source_lang=config.project.source_lang,
            target_lang=config.project.target_lang,
        )
        all_pairs.extend(glossary_pairs)

    # 3. Monolingual documents -> Back-Translation
    if config.bucket.documents.enabled:
        segments, report.documents_stats = load_document_segments(
            directory=config.documents_dir_path,
            chunk_max_chars=config.bucket.documents.chunk_max_chars,
            min_chars=config.bucket.documents.min_chars,
        )
        if segments:
            bt_backend = backtranslate_backend or _create_backtranslate_backend(
                config, runtime=resolved_runtime
            )
            bt_pairs, report.backtranslate_stats = backtranslate_segments(
                segments=segments,
                config=config,
                backend=bt_backend,
                runtime=resolved_runtime,
            )
            all_pairs.extend(bt_pairs)

    # 4. Deduplicate & enforce length limits
    filtered_pairs, report.dropped_too_long, report.dropped_duplicates = _deduplicate_and_filter(
        pairs=all_pairs,
        max_chars=config.dataset.max_chars,
    )

    if not filtered_pairs:
        return report

    # 5. Split train / valid
    train_pairs, valid_pairs = _split_train_valid(
        pairs=filtered_pairs,
        valid_ratio=config.dataset.valid_ratio,
        min_valid_samples=config.dataset.min_valid_samples,
        seed=config.dataset.seed,
    )

    train_records = [_pair_to_completion_record(p, config) for p in train_pairs]
    valid_records = [_pair_to_completion_record(p, config) for p in valid_pairs]

    report.train_count = len(train_records)
    report.valid_count = len(valid_records)
    report.sample_records = train_records[:2]

    if not dry_run:
        _write_jsonl(config.dataset_output_dir_path / "train.jsonl", train_records)
        if valid_records:
            _write_jsonl(config.dataset_output_dir_path / "valid.jsonl", valid_records)

    return report
