"""Lightweight mock backend for UI development and automated testing."""

from __future__ import annotations

import re
import time
from collections.abc import Iterator

from app.backends.base import TranslationBackend

_PLAMO3_INPUT_RE = re.compile(
    r"<\|plamo:tag\|>input.*?<\|plamo:msg\|>(.*?)<\|plamo:tag\|>output<\|plamo:key\|>lang<\|plamo:val\|>(.*?)<\|plamo:msg\|>",
    re.DOTALL,
)
_PLAMO2_INPUT_RE = re.compile(
    r"<\|plamo:op\|>input[^\n]*\n(.*?)\n<\|plamo:op\|>output lang=([^\n]+)\n",
    re.DOTALL,
)


class MockTranslationBackend(TranslationBackend):
    """Simulates token streaming without downloading model weights."""

    name = "mock"

    def __init__(
        self,
        model_id: str,
        delay_seconds: float = 0.015,
        adapter_path: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.delay_seconds = delay_seconds
        self.adapter_path = adapter_path

    @property
    def is_loaded(self) -> bool:
        return True

    def stream_generate(self, prompt: str, max_tokens: int) -> Iterator[str]:
        text, target_lang = _extract_source_and_target(prompt)
        simulated = f"[mock -> {target_lang}] {text}"
        tokens = simulated.split(" ")
        for idx, token in enumerate(tokens):
            if idx > 0:
                yield " "
            yield token
            if self.delay_seconds > 0:
                time.sleep(self.delay_seconds)


def _extract_source_and_target(prompt: str) -> tuple[str, str]:
    match3 = _PLAMO3_INPUT_RE.search(prompt)
    if match3:
        return match3.group(1), match3.group(2)
    match2 = _PLAMO2_INPUT_RE.search(prompt)
    if match2:
        return match2.group(1), match2.group(2)
    return prompt, "unknown"
