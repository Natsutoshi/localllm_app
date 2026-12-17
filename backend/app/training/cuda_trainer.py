"""Linux / WSL2 (NVIDIA CUDA) LoRA / QLoRA trainer powered by PyTorch + Transformers + PEFT."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from app.training.config import ContextConfig


def build_cuda_lora_config(config: ContextConfig) -> dict[str, Any]:
    """Build a serializable training configuration dict for CUDA LoRA / QLoRA."""
    t = config.training
    c = t.cuda
    return {
        "runtime": "cuda",
        "model": config.resolve_base_model("cuda"),
        "fine_tune_type": t.fine_tune_type,
        "data_dir": str(config.dataset_output_dir_path),
        "adapter_path": str(config.adapter_output_path),
        "seed": config.dataset.seed,
        "iters": t.iters,
        "batch_size": t.batch_size,
        "grad_accumulation_steps": t.grad_accumulation_steps,
        "learning_rate": t.learning_rate,
        "max_seq_length": t.max_seq_length,
        "grad_checkpoint": t.grad_checkpoint,
        "mask_prompt": t.mask_prompt,
        "steps_per_eval": t.steps_per_eval,
        "save_every": t.save_every,
        "lora_parameters": {
            "rank": t.lora_parameters.rank,
            "dropout": t.lora_parameters.dropout,
            "alpha": int(round(t.lora_parameters.scale)),
            "target_modules": c.target_modules,
        },
        "cuda": {
            "use_4bit": c.use_4bit,
            "bnb_4bit_quant_type": c.bnb_4bit_quant_type,
            "bnb_4bit_use_double_quant": c.bnb_4bit_use_double_quant,
            "compute_dtype": c.compute_dtype,
            "optim": c.optim,
            "warmup_ratio": c.warmup_ratio,
            "weight_decay": c.weight_decay,
            "logging_steps": c.logging_steps,
        },
    }


def write_cuda_lora_config(config: ContextConfig) -> Path:
    """Persist the resolved CUDA LoRA training config YAML for reproducibility."""
    cfg_dict = build_cuda_lora_config(config)
    config.dataset_output_dir_path.mkdir(parents=True, exist_ok=True)
    out_path = config.dataset_output_dir_path / "cuda_lora_config.yaml"
    with out_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg_dict, fh, sort_keys=False, allow_unicode=True)
    return out_path


def encode_prompt_completion(
    prompt_ids: list[int],
    completion_ids: list[int],
    eos_token_id: int | None,
    max_seq_length: int,
    mask_prompt: bool = True,
) -> dict[str, list[int]]:
    """Combine tokenized prompt and completion with optional prompt loss masking (-100)."""
    full_ids = list(prompt_ids) + list(completion_ids)
    if eos_token_id is not None and (not full_ids or full_ids[-1] != eos_token_id):
        full_ids.append(eos_token_id)

    if len(full_ids) > max_seq_length:
        full_ids = full_ids[:max_seq_length]

    if mask_prompt:
        prompt_len = min(len(prompt_ids), len(full_ids))
        labels = [-100] * prompt_len + full_ids[prompt_len:]
    else:
        labels = list(full_ids)

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


def _load_jsonl_records(path: Path) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if isinstance(obj, dict) and "prompt" in obj and "completion" in obj:
                records.append({"prompt": str(obj["prompt"]), "completion": str(obj["completion"])})
    return records


def run_cuda_lora_training(config: ContextConfig, dry_run: bool = False) -> list[str]:
    """Run LoRA / QLoRA fine-tuning on Linux / WSL2 using PyTorch + Transformers + PEFT."""
    train_file = config.dataset_output_dir_path / "train.jsonl"
    valid_file = config.dataset_output_dir_path / "valid.jsonl"

    if not dry_run and not train_file.exists():
        raise FileNotFoundError(
            f"学習データが見つかりません: {train_file}\n"
            "先に `--step prepare`（または `--step all`）でデータセットを生成してください。"
        )

    cfg_path = (
        config.dataset_output_dir_path / "cuda_lora_config.yaml"
        if dry_run
        else write_cuda_lora_config(config)
    )
    summary_cmd = ["python", "-m", "app.training.cuda_trainer", "--config", str(cfg_path)]
    if dry_run:
        return summary_cmd

    try:
        import torch
        from torch.utils.data import Dataset
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise RuntimeError(
            "CUDA 学習に必要なパッケージ（torch / transformers / peft / bitsandbytes / accelerate）"
            "が見つかりません。Linux / WSL2 環境で以下を実行してください:\n"
            "  backend/.venv/bin/pip install -e './backend[cuda,dev]'"
        ) from exc

    cuda_cfg = config.training.cuda
    t_cfg = config.training
    base_model = config.resolve_base_model("cuda")

    has_cuda = torch.cuda.is_available()
    if cuda_cfg.compute_dtype == "bf16":
        compute_dtype = torch.bfloat16
    elif cuda_cfg.compute_dtype == "fp16":
        compute_dtype = torch.float16
    else:
        compute_dtype = (
            torch.bfloat16
            if has_cuda and torch.cuda.is_bf16_supported()
            else (torch.float16 if has_cuda else torch.float32)
        )

    print(f"Loading tokenizer & base model: {base_model} (cuda={has_cuda}, dtype={compute_dtype})")
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "torch_dtype": compute_dtype,
        "device_map": "auto" if has_cuda else None,
    }

    if cuda_cfg.use_4bit and has_cuda:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=cuda_cfg.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=cuda_cfg.bnb_4bit_use_double_quant,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    model = AutoModelForCausalLM.from_pretrained(base_model, **model_kwargs)
    model.config.use_cache = False

    if t_cfg.fine_tune_type in {"lora", "dora"}:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        if cuda_cfg.use_4bit and has_cuda:
            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=t_cfg.grad_checkpoint,
            )
        elif t_cfg.grad_checkpoint:
            model.gradient_checkpointing_enable()

        lora_config = LoraConfig(
            r=t_cfg.lora_parameters.rank,
            lora_alpha=int(round(t_cfg.lora_parameters.scale)),
            lora_dropout=t_cfg.lora_parameters.dropout,
            target_modules=cuda_cfg.target_modules,
            bias="none",
            task_type="CAUSAL_LM",
            use_dora=(t_cfg.fine_tune_type == "dora"),
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
    elif t_cfg.grad_checkpoint:
        model.gradient_checkpointing_enable()

    class _JsonlSFTDataset(Dataset):  # type: ignore[type-arg]
        def __init__(self, path: Path) -> None:
            raw_records = _load_jsonl_records(path)
            self._samples = []
            for rec in raw_records:
                p_ids = tokenizer.encode(rec["prompt"], add_special_tokens=False)
                c_ids = tokenizer.encode(rec["completion"], add_special_tokens=False)
                encoded = encode_prompt_completion(
                    prompt_ids=p_ids,
                    completion_ids=c_ids,
                    eos_token_id=tokenizer.eos_token_id,
                    max_seq_length=t_cfg.max_seq_length,
                    mask_prompt=t_cfg.mask_prompt,
                )
                self._samples.append(encoded)

        def __len__(self) -> int:
            return len(self._samples)

        def __getitem__(self, idx: int) -> dict[str, list[int]]:
            return self._samples[idx]

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def _collate_fn(batch: list[dict[str, list[int]]]) -> dict[str, Any]:
        max_len = max(len(item["input_ids"]) for item in batch)
        input_ids = []
        attention_mask = []
        labels = []
        for item in batch:
            pad_len = max_len - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [pad_id] * pad_len)
            attention_mask.append(item["attention_mask"] + [0] * pad_len)
            labels.append(item["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    train_dataset = _JsonlSFTDataset(train_file)
    eval_dataset = _JsonlSFTDataset(valid_file) if valid_file.exists() else None
    has_eval = eval_dataset is not None and len(eval_dataset) > 0

    output_dir = config.adapter_output_path
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = output_dir / "_checkpoints"

    optim_name = cuda_cfg.optim if has_cuda else "adamw_torch"
    training_args = TrainingArguments(
        output_dir=str(checkpoints_dir),
        max_steps=t_cfg.iters,
        per_device_train_batch_size=t_cfg.batch_size,
        per_device_eval_batch_size=t_cfg.batch_size,
        gradient_accumulation_steps=t_cfg.grad_accumulation_steps,
        learning_rate=t_cfg.learning_rate,
        warmup_ratio=cuda_cfg.warmup_ratio,
        weight_decay=cuda_cfg.weight_decay,
        logging_steps=cuda_cfg.logging_steps,
        save_steps=t_cfg.save_every,
        eval_strategy="steps" if has_eval else "no",
        eval_steps=t_cfg.steps_per_eval if has_eval else None,
        bf16=(has_cuda and compute_dtype == torch.bfloat16),
        fp16=(has_cuda and compute_dtype == torch.float16),
        optim=optim_name,
        gradient_checkpointing=t_cfg.grad_checkpoint,
        seed=config.dataset.seed,
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset if has_eval else None,
        data_collator=_collate_fn,
    )

    trainer.train()
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    return summary_cmd
