"""Translation service combining chunking, prompt formatting, and streaming."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator

from app.backends.base import TranslationBackend
from app.config import Settings
from app.core.chunker import split_text_into_chunks
from app.core.prompt import build_translation_prompt


class TranslationService:
    """High-level orchestration for translating short or long text."""

    def __init__(self, backend: TranslationBackend, settings: Settings) -> None:
        self.backend = backend
        self.settings = settings

    def translate(
        self,
        text: str,
        target_lang: str,
        source_lang: str = "auto",
        max_tokens: int | None = None,
    ) -> tuple[str, int]:
        """Translate text synchronously and return (translated_text, chunk_count)."""
        chunks = split_text_into_chunks(text, max_chars=self.settings.chunk_max_chars)
        token_limit = max_tokens or self.settings.max_tokens
        translated_chunks: list[str] = []

        for chunk in chunks:
            prompt = build_translation_prompt(
                text=chunk,
                target_lang=target_lang,
                source_lang=source_lang,
                prompt_format=self.settings.prompt_format,
            )
            translated = self.backend.generate(prompt=prompt, max_tokens=token_limit)
            translated_chunks.append(translated.strip())

        return "\n\n".join(translated_chunks), len(chunks)

    def _stream_sync(
        self,
        text: str,
        target_lang: str,
        source_lang: str,
        max_tokens: int | None,
    ) -> Iterator[str]:
        chunks = split_text_into_chunks(text, max_chars=self.settings.chunk_max_chars)
        token_limit = max_tokens or self.settings.max_tokens

        for idx, chunk in enumerate(chunks):
            if idx > 0:
                yield "\n\n"
            prompt = build_translation_prompt(
                text=chunk,
                target_lang=target_lang,
                source_lang=source_lang,
                prompt_format=self.settings.prompt_format,
            )
            yield from self.backend.stream_generate(prompt=prompt, max_tokens=token_limit)

    async def stream_translate(
        self,
        text: str,
        target_lang: str,
        source_lang: str = "auto",
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        """Run synchronous backend streaming in a worker thread and yield tokens async."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, str | Exception | None]] = asyncio.Queue()

        def worker() -> None:
            try:
                for token in self._stream_sync(
                    text=text,
                    target_lang=target_lang,
                    source_lang=source_lang,
                    max_tokens=max_tokens,
                ):
                    loop.call_soon_threadsafe(queue.put_nowait, ("token", token))
            except Exception as exc:  # noqa: BLE001
                loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, ("done", None))

        worker_task = asyncio.create_task(asyncio.to_thread(worker))
        try:
            while True:
                kind, payload = await queue.get()
                if kind == "token":
                    yield str(payload)
                elif kind == "error":
                    assert isinstance(payload, Exception)
                    raise payload
                elif kind == "done":
                    break
        finally:
            await worker_task
