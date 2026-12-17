"""Abstract interface for LLM inference backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator


class TranslationBackend(ABC):
    """Common interface so MLX, Ollama, llama.cpp, or Mock backends are swappable."""

    name: str
    model_id: str
    adapter_path: str | None = None

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Return True if the underlying model is currently loaded in memory."""

    @abstractmethod
    def stream_generate(self, prompt: str, max_tokens: int) -> Iterator[str]:
        """Yield generated text fragments incrementally for a formatted prompt."""

    def generate(self, prompt: str, max_tokens: int) -> str:
        """Generate full translated text by joining streamed fragments."""
        return "".join(self.stream_generate(prompt=prompt, max_tokens=max_tokens))
