"""NVIDIA CUDA / PyTorch inference backend powered by transformers + peft."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from typing import Any

from app.backends.base import TranslationBackend

_STOP_MARKERS = ("<|plamo:op|>", "<|plamo:tag|>", "<|plamo:eos|>")


class CudaTranslationBackend(TranslationBackend):
    """Runs PLaMo Translate models locally on Linux / WSL2 with PyTorch + CUDA."""

    name = "cuda"

    def __init__(
        self,
        model_id: str,
        adapter_path: str | None = None,
        use_4bit: bool = True,
    ) -> None:
        self.model_id = model_id
        self.adapter_path = adapter_path
        self.use_4bit = use_4bit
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
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as exc:
                raise RuntimeError(
                    "PyTorch / transformers がインストールされていません。"
                    " Linux / WSL2 環境では `backend/.venv/bin/pip install -e './backend[cuda,dev]'`"
                    " を実行してください。"
                ) from exc

            tokenizer = AutoTokenizer.from_pretrained(
                self.model_id,
                trust_remote_code=True,
            )

            has_cuda = torch.cuda.is_available()
            dtype = (
                torch.bfloat16
                if has_cuda and torch.cuda.is_bf16_supported()
                else (torch.float16 if has_cuda else torch.float32)
            )

            model_kwargs: dict[str, Any] = {
                "trust_remote_code": True,
                "device_map": "auto" if has_cuda else None,
                "torch_dtype": dtype,
            }

            if self.use_4bit and has_cuda:
                try:
                    from transformers import BitsAndBytesConfig

                    model_kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_compute_dtype=dtype,
                    )
                except ImportError as exc:
                    raise RuntimeError(
                        "4bit 量子化には bitsandbytes が必要です。"
                        " `backend/.venv/bin/pip install bitsandbytes` を実行するか、"
                        "PLAMO_CUDA_4BIT=false を設定してください。"
                    ) from exc

            model = AutoModelForCausalLM.from_pretrained(self.model_id, **model_kwargs)

            if self.adapter_path:
                try:
                    from peft import PeftModel
                except ImportError as exc:
                    raise RuntimeError(
                        "LoRA アダプターの読み込みには peft が必要です。"
                        " `backend/.venv/bin/pip install peft` を実行してください。"
                    ) from exc
                model = PeftModel.from_pretrained(model, self.adapter_path)

            model.eval()
            self._model = model
            self._tokenizer = tokenizer

    def stream_generate(self, prompt: str, max_tokens: int) -> Iterator[str]:
        self._ensure_loaded()
        import torch
        from transformers import TextIteratorStreamer

        with self._infer_lock:
            inputs = self._tokenizer(prompt, return_tensors="pt")
            device = next(self._model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}

            streamer = TextIteratorStreamer(
                self._tokenizer,
                skip_prompt=True,
                skip_special_tokens=False,
            )

            gen_kwargs: dict[str, Any] = {
                **inputs,
                "max_new_tokens": max_tokens,
                "do_sample": False,
                "streamer": streamer,
            }
            if self._tokenizer.eos_token_id is not None:
                gen_kwargs["eos_token_id"] = self._tokenizer.eos_token_id
                gen_kwargs["pad_token_id"] = (
                    self._tokenizer.pad_token_id
                    if self._tokenizer.pad_token_id is not None
                    else self._tokenizer.eos_token_id
                )

            error_holder: list[Exception] = []

            def _run_generate() -> None:
                try:
                    with torch.inference_mode():
                        self._model.generate(**gen_kwargs)
                except Exception as exc:  # noqa: BLE001
                    error_holder.append(exc)
                    streamer.end()

            thread = threading.Thread(target=_run_generate, daemon=True)
            thread.start()

            accumulated = ""
            try:
                for piece in streamer:
                    if not piece:
                        continue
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
            finally:
                thread.join(timeout=5.0)

            if error_holder:
                raise error_holder[0]
