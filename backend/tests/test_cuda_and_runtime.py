"""Tests for Mac (MLX) / Linux (CUDA) runtime switching and CUDA trainer utilities."""

from __future__ import annotations

from pathlib import Path

from app.backends import CudaTranslationBackend, MlxTranslationBackend, create_backend
from app.config import Settings
from app.training.cli import run_cli
from app.training.config import load_context_config
from app.training.cuda_trainer import build_cuda_lora_config, encode_prompt_completion
from app.training.trainer import build_training_config


def test_runtime_and_base_model_resolution(tmp_path: Path) -> None:
    cfg_path = tmp_path / "context.yaml"
    cfg_path.write_text(
        (
            "model:\n"
            "  runtime: auto\n"
            "  mlx_base_model: pfnet/plamo-3-translate-2b-MLX-4bit\n"
            "  cuda_base_model: pfnet/plamo-3-translate-2b\n"
            "  backtranslate_backend: auto\n"
        ),
        encoding="utf-8",
    )
    cfg = load_context_config(cfg_path)

    assert cfg.resolve_runtime(override="mlx") == "mlx"
    assert cfg.resolve_runtime(override="cuda") == "cuda"
    assert cfg.resolve_base_model("mlx") == "pfnet/plamo-3-translate-2b-MLX-4bit"
    assert cfg.resolve_base_model("cuda") == "pfnet/plamo-3-translate-2b"
    assert cfg.resolve_backtranslate_backend("mlx") == "mlx"
    assert cfg.resolve_backtranslate_backend("cuda") == "cuda"

    # Explicit base_model overrides per-runtime defaults
    override_path = tmp_path / "override.yaml"
    override_path.write_text("model:\n  base_model: custom/model\n", encoding="utf-8")
    override_cfg = load_context_config(override_path)
    assert override_cfg.resolve_base_model("mlx") == "custom/model"
    assert override_cfg.resolve_base_model("cuda") == "custom/model"


def test_encode_prompt_completion_masks_prompt_tokens() -> None:
    encoded = encode_prompt_completion(
        prompt_ids=[10, 11, 12],
        completion_ids=[20, 21],
        eos_token_id=2,
        max_seq_length=16,
        mask_prompt=True,
    )
    assert encoded["input_ids"] == [10, 11, 12, 20, 21, 2]
    assert encoded["attention_mask"] == [1, 1, 1, 1, 1, 1]
    assert encoded["labels"] == [-100, -100, -100, 20, 21, 2]

    unmasked = encode_prompt_completion(
        prompt_ids=[10, 11],
        completion_ids=[20, 21],
        eos_token_id=2,
        max_seq_length=4,
        mask_prompt=False,
    )
    assert unmasked["input_ids"] == [10, 11, 20, 21]
    assert unmasked["labels"] == [10, 11, 20, 21]


def test_build_cuda_lora_config_and_cli_runtime_dry_run(tmp_path: Path) -> None:
    parallel_dir = tmp_path / "data" / "context_docs" / "parallel"
    parallel_dir.mkdir(parents=True)
    (parallel_dir / "pairs.csv").write_text(
        "source,target\nHello,こんにちは\nGoodbye,さようなら\n",
        encoding="utf-8",
    )

    cfg_path = tmp_path / "context.yaml"
    cfg_path.write_text(
        (
            "model:\n"
            "  runtime: auto\n"
            "  backtranslate_backend: mock\n"
            "training:\n"
            "  iters: 20\n"
            "  cuda:\n"
            "    use_4bit: true\n"
            "    optim: paged_adamw_8bit\n"
        ),
        encoding="utf-8",
    )
    cfg = load_context_config(cfg_path)

    cuda_cfg = build_cuda_lora_config(cfg)
    assert cuda_cfg["runtime"] == "cuda"
    assert cuda_cfg["model"] == "pfnet/plamo-3-translate-2b"
    assert cuda_cfg["mask_prompt"] is True
    assert cuda_cfg["cuda"]["use_4bit"] is True
    assert cuda_cfg["cuda"]["optim"] == "paged_adamw_8bit"
    assert cuda_cfg["lora_parameters"]["target_modules"] == "all-linear"

    assert build_training_config(cfg, "cuda")["runtime"] == "cuda"
    assert build_training_config(cfg, "mlx")["model"] == "pfnet/plamo-3-translate-2b-MLX-4bit"

    assert run_cli(["--config", str(cfg_path), "--runtime", "cuda", "--step", "all", "--dry-run"]) == 0
    assert run_cli(["--config", str(cfg_path), "--runtime", "mlx", "--step", "all", "--dry-run"]) == 0


def test_create_backend_supports_cuda_and_mlx() -> None:
    cuda_backend = create_backend(
        Settings(backend="cuda", model_id="pfnet/plamo-3-translate-2b", adapter_path="/tmp/a")
    )
    assert isinstance(cuda_backend, CudaTranslationBackend)
    assert cuda_backend.adapter_path == "/tmp/a"

    mlx_backend = create_backend(
        Settings(backend="mlx", model_id="pfnet/plamo-3-translate-2b-MLX-4bit")
    )
    assert isinstance(mlx_backend, MlxTranslationBackend)
