"""Back-translation pipeline with persistent JSONL cache and quality filters."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from app.backends.base import TranslationBackend
from app.core.prompt import build_translation_prompt
from app.training.config import ContextConfig, ResolvedRuntime
from app.training.loaders import DocumentSegment, TranslationPair

_CONTROL_TAG_FRAGMENTS = ("<|plamo:",)


@dataclass
class BackTranslateStats:
    total_segments: int = 0
    cache_hits: int = 0
    newly_translated: int = 0
    filtered_out: int = 0
    pairs_emitted: int = 0


def _segment_cache_key(
    base_model: str,
    prompt_format: str,
    from_lang: str,
    to_lang: str,
    text: str,
) -> str:
    payload = f"{base_model}\0{prompt_format}\0{from_lang}\0{to_lang}\0{text}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _load_cache(cache_file: Path) -> dict[str, str]:
    cache: dict[str, str] = {}
    if not cache_file.exists():
        return cache
    with cache_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                entry = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            key = entry.get("key")
            translated = entry.get("translated")
            if isinstance(key, str) and isinstance(translated, str):
                cache[key] = translated
    return cache


def _append_cache(cache_file: Path, record: dict[str, str]) -> None:
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with cache_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def passes_quality_filter(
    source_text: str,
    target_text: str,
    min_length_ratio: float,
    max_length_ratio: float,
) -> bool:
    """Reject empty, untranslated, control-tag-leaked, or length-anomalous pairs."""
    src = source_text.strip()
    tgt = target_text.strip()
    if not src or not tgt:
        return False

    for marker in _CONTROL_TAG_FRAGMENTS:
        if marker in src or marker in tgt:
            return False

    # Reject verbatim echo (model failed to translate).
    if src == tgt:
        return False

    ratio = len(src) / max(len(tgt), 1)
    if ratio < min_length_ratio or ratio > max_length_ratio:
        return False

    return True


def backtranslate_segments(
    segments: list[DocumentSegment],
    config: ContextConfig,
    backend: TranslationBackend,
    runtime: ResolvedRuntime | None = None,
) -> tuple[list[TranslationPair], BackTranslateStats]:
    """Convert monolingual document segments into synthetic parallel pairs.

    When ``doc_lang == target_lang`` (recommended), the base model translates
    ``target_lang -> source_lang`` so the model's training target (completion)
    remains 100% authentic human-written domain text.
    """
    stats = BackTranslateStats(total_segments=len(segments))
    doc_cfg = config.bucket.documents
    if not segments or doc_cfg.max_pairs == 0:
        return [], stats

    src_lang = config.project.source_lang
    tgt_lang = config.project.target_lang
    doc_lang = doc_cfg.doc_lang

    if doc_lang.lower() == tgt_lang.lower():
        # Standard back-translation: doc (target) -> synthetic source
        from_lang, to_lang = tgt_lang, src_lang
        doc_is_target = True
    elif doc_lang.lower() == src_lang.lower():
        # Forward synthesis fallback: doc (source) -> synthetic target
        from_lang, to_lang = src_lang, tgt_lang
        doc_is_target = False
    else:
        raise ValueError(
            f"bucket.documents.doc_lang ({doc_lang!r}) は project.target_lang ({tgt_lang!r}) "
            f"または project.source_lang ({src_lang!r}) と一致させてください。"
        )

    cache_file = config.backtranslate_cache_dir_path / "back_translated_cache.jsonl"
    cache = _load_cache(cache_file)
    resolved_model = config.resolve_base_model(runtime)

    pairs: list[TranslationPair] = []
    for seg in segments:
        if len(pairs) >= doc_cfg.max_pairs:
            break

        key = _segment_cache_key(
            base_model=resolved_model,
            prompt_format=config.model.prompt_format,
            from_lang=from_lang,
            to_lang=to_lang,
            text=seg.text,
        )

        if key in cache:
            generated = cache[key]
            stats.cache_hits += 1
        else:
            prompt = build_translation_prompt(
                text=seg.text,
                source_lang=from_lang,
                target_lang=to_lang,
                prompt_format=config.model.prompt_format,
            )
            generated = backend.generate(
                prompt=prompt,
                max_tokens=config.model.backtranslate_max_tokens,
            ).strip()
            cache[key] = generated
            _append_cache(
                cache_file,
                {
                    "key": key,
                    "source_file": seg.source_file,
                    "from_lang": from_lang,
                    "to_lang": to_lang,
                    "original": seg.text,
                    "translated": generated,
                },
            )
            stats.newly_translated += 1

        if doc_is_target:
            pair_source, pair_target = generated, seg.text
        else:
            pair_source, pair_target = seg.text, generated

        if not passes_quality_filter(
            source_text=pair_source,
            target_text=pair_target,
            min_length_ratio=doc_cfg.min_length_ratio,
            max_length_ratio=doc_cfg.max_length_ratio,
        ):
            stats.filtered_out += 1
            continue

        pairs.append(
            TranslationPair(
                source_text=pair_source,
                target_text=pair_target,
                origin="back_translated",
                source_file=seg.source_file,
            )
        )
        stats.pairs_emitted += 1

    return pairs, stats
