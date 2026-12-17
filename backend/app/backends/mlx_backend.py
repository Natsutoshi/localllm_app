"""Apple Silicon MLX inference backend powered by mlx-lm."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from typing import Any

from app.backends.base import TranslationBackend

_STOP_MARKERS = ("<|plamo:op|>", "<|plamo:tag|>", "<|plamo:eos|>")


class MlxTranslationBackend(TranslationBackend):
    """Runs PLaMo Translate models locally on Apple Silicon via mlx-lm."""

    name = "mlx"

    def __init__(self, model_id: str, adapter_path: str | None = None) -> None:
        self.model_id = model_id
        self.adapter_path = adapter_path
        self._model: Any = None
        self._tokenizer: Any = None
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def _ensure_loaded(self) -> None:
        if self.is_loaded:
            return
        with self._load_lock:
            if self.is_loaded:
                return
            try:
                from mlx_lm import load
            except ImportError as exc:
                raise RuntimeError(
                    "mlx-lm がインストールされていません。"
                    " `backend/.venv/bin/pip install '.[mlx]'` でインストールするか、"
                    "UI確認だけ行う場合は PLAMO_BACKEND=mock を設定してください。"
                ) from exc

            load_kwargs: dict[str, Any] = {
                "tokenizer_config": {"trust_remote_code": True},
            }
            if self.adapter_path:
                load_kwargs["adapter_path"] = self.adapter_path

            self._model, self._tokenizer = load(self.model_id, **load_kwargs)

    def stream_generate(self, prompt: str, max_tokens: int) -> Iterator[str]:
        self._ensure_loaded()
        from mlx_lm import stream_generate as mlx_stream_generate

        # Serialize GPU inference calls to avoid Metal contention on concurrent requests.
        with self._infer_lock:
            accumulated = ""
            for response in mlx_stream_generate(
                self._model,
                self._tokenizer,
                prompt=prompt,
                max_tokens=max_tokens,
            ):
                piece = getattr(response, "text", str(response))
                if not piece:
                    continue

                # Stop cleanly if a model-specific control tag appears in output.
                candidate = accumulated + piece
                stop_hit = False
                for marker in _STOP_MARKERS:
                    idx = candidate.find(marker)
                    if idx != -1:
                        remaining = candidate[len(accumulated) : idx]
                        if remaining:
                            yield remaining
                        stop_hit = True
                        break

                if stop_hit:
                    break

                accumulated = candidate
                yield piece
