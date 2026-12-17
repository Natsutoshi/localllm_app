"""Unified training dispatcher supporting Mac (MLX) and Linux/WSL2 (CUDA/PEFT)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from app.training.config import ContextConfig, ResolvedRuntime
from app.training.cuda_trainer import build_cuda_lora_config, run_cuda_lora_training


def build_mlx_lora_config(config: ContextConfig) -> dict[str, Any]:
    """Translate ContextConfig into the dict schema accepted by `mlx_lm lora --config`."""
    t = config.training
    return {
        "model": config.resolve_base_model("mlx"),
        "train": True,
        "fine_tune_type": t.fine_tune_type,
        "data": str(config.dataset_output_dir_path),
        "seed": config.dataset.seed,
        "num_layers": t.num_layers,
        "batch_size": t.batch_size,
        "grad_accumulation_steps": t.grad_accumulation_steps,
        "iters": t.iters,
        "val_batches": t.val_batches,
        "learning_rate": t.learning_rate,
        "steps_per_report": t.steps_per_report,
        "steps_per_eval": t.steps_per_eval,
        "save_every": t.save_every,
        "adapter_path": str(config.adapter_output_path),
        "max_seq_length": t.max_seq_length,
        "grad_checkpoint": t.grad_checkpoint,
        "mask_prompt": t.mask_prompt,
        "lora_parameters": {
            "rank": t.lora_parameters.rank,
            "dropout": t.lora_parameters.dropout,
            "scale": t.lora_parameters.scale,
        },
    }


def write_mlx_lora_config(config: ContextConfig) -> Path:
    """Write the generated mlx_lm lora config YAML inside the processed dataset directory."""
    lora_cfg = build_mlx_lora_config(config)
    config.dataset_output_dir_path.mkdir(parents=True, exist_ok=True)
    out_path = config.dataset_output_dir_path / "mlx_lora_config.yaml"
    with out_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(lora_cfg, fh, sort_keys=False, allow_unicode=True)
    return out_path


def run_mlx_lora_training(config: ContextConfig, dry_run: bool = False) -> list[str]:
    """Run `python -m mlx_lm lora --config <generated_yaml>` and return the executed command."""
    train_file = config.dataset_output_dir_path / "train.jsonl"
    if not dry_run and not train_file.exists():
        raise FileNotFoundError(
            f"学習データが見つかりません: {train_file}\n"
            "先に `--step prepare`（または `--step all`）でデータセットを生成してください。"
        )

    lora_config_path = (
        config.dataset_output_dir_path / "mlx_lora_config.yaml"
        if dry_run
        else write_mlx_lora_config(config)
    )
    command = [
        sys.executable,
        "-m",
        "mlx_lm",
        "lora",
        "--config",
        str(lora_config_path),
    ]

    if dry_run:
        return command

    config.adapter_output_path.mkdir(parents=True, exist_ok=True)
    subprocess.run(command, check=True)
    return command


# Backward-compatible alias
run_lora_training = run_mlx_lora_training


def build_training_config(config: ContextConfig, runtime: ResolvedRuntime) -> dict[str, Any]:
    """Return the runtime-specific training configuration dictionary."""
    if runtime == "mlx":
        return build_mlx_lora_config(config)
    if runtime == "cuda":
        return build_cuda_lora_config(config)
    raise ValueError(f"Unsupported runtime: {runtime!r}")


def run_training(
    config: ContextConfig,
    runtime: ResolvedRuntime,
    dry_run: bool = False,
) -> list[str]:
    """Dispatch fine-tuning execution to the resolved Mac (MLX) or Linux (CUDA) trainer."""
    if runtime == "mlx":
        return run_mlx_lora_training(config=config, dry_run=dry_run)
    if runtime == "cuda":
        return run_cuda_lora_training(config=config, dry_run=dry_run)
    raise ValueError(f"Unsupported runtime: {runtime!r}")
