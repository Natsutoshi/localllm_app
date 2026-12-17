"""Pydantic schema and loader for context.yaml fine-tuning configurations."""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

RuntimeChoice = Literal["auto", "mlx", "cuda"]
ResolvedRuntime = Literal["mlx", "cuda"]


def detect_platform_runtime() -> ResolvedRuntime:
    """Detect the default local training runtime for the current machine."""
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return "mlx"
    return "cuda"


class ProjectConfig(BaseModel):
    name: str = "domain_ja_en"
    source_lang: str = "en"
    target_lang: str = "ja"


class ParallelBucketConfig(BaseModel):
    enabled: bool = True
    dir: str = "parallel"
    weight: float = Field(default=1.0, gt=0.0, le=1.0)


class GlossaryBucketConfig(BaseModel):
    enabled: bool = True
    dir: str = "glossary"
    use_in_training: bool = True
    use_in_inference: bool = True


class DocumentsBucketConfig(BaseModel):
    enabled: bool = True
    dir: str = "documents"
    doc_lang: str = "ja"
    strategy: Literal["back_translate"] = "back_translate"
    cache_dir: str = "data/generated/back_translated"
    max_pairs: int = Field(default=1000, ge=0)
    chunk_max_chars: int = Field(default=600, ge=50, le=4000)
    min_chars: int = Field(default=15, ge=1)
    min_length_ratio: float = Field(default=0.15, gt=0.0)
    max_length_ratio: float = Field(default=6.0, gt=0.0)


class BucketConfig(BaseModel):
    root_dir: str = "data/context_docs"
    parallel: ParallelBucketConfig = Field(default_factory=ParallelBucketConfig)
    glossary: GlossaryBucketConfig = Field(default_factory=GlossaryBucketConfig)
    documents: DocumentsBucketConfig = Field(default_factory=DocumentsBucketConfig)


class DatasetConfig(BaseModel):
    output_dir: str = "data/processed/domain_ja_en"
    valid_ratio: float = Field(default=0.1, ge=0.0, lt=0.5)
    min_valid_samples: int = Field(default=1, ge=0)
    max_chars: int = Field(default=1500, ge=50)
    seed: int = 42


class ModelConfig(BaseModel):
    runtime: RuntimeChoice = "auto"
    base_model: str | None = None
    mlx_base_model: str = "pfnet/plamo-3-translate-2b-MLX-4bit"
    cuda_base_model: str = "pfnet/plamo-3-translate-2b"
    prompt_format: Literal["plamo3", "plamo2"] = "plamo3"
    backtranslate_backend: Literal["auto", "mlx", "cuda", "mock"] = "auto"
    backtranslate_max_tokens: int = Field(default=1024, ge=32, le=8192)


class LoraParametersConfig(BaseModel):
    rank: int = Field(default=8, ge=1)
    dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    scale: float = Field(default=20.0, gt=0.0)


class CudaTrainingConfig(BaseModel):
    use_4bit: bool = True
    bnb_4bit_quant_type: Literal["nf4", "fp4"] = "nf4"
    bnb_4bit_use_double_quant: bool = True
    compute_dtype: Literal["auto", "bf16", "fp16"] = "auto"
    optim: Literal["paged_adamw_8bit", "adamw_torch"] = "paged_adamw_8bit"
    target_modules: str | list[str] = "all-linear"
    warmup_ratio: float = Field(default=0.05, ge=0.0, lt=1.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    logging_steps: int = Field(default=10, ge=1)


class TrainingConfig(BaseModel):
    fine_tune_type: Literal["lora", "dora", "full"] = "lora"
    adapter_path: str = "models/adapters/domain_ja_en"
    mask_prompt: bool = True
    iters: int = Field(default=300, ge=1)
    batch_size: int = Field(default=2, ge=1)
    grad_accumulation_steps: int = Field(default=1, ge=1)
    learning_rate: float = Field(default=1e-5, gt=0.0)
    num_layers: int = Field(default=8, ge=-1)
    steps_per_report: int = Field(default=10, ge=1)
    steps_per_eval: int = Field(default=50, ge=1)
    save_every: int = Field(default=100, ge=1)
    val_batches: int = Field(default=25, ge=-1)
    max_seq_length: int = Field(default=2048, ge=64)
    grad_checkpoint: bool = True
    lora_parameters: LoraParametersConfig = Field(default_factory=LoraParametersConfig)
    cuda: CudaTrainingConfig = Field(default_factory=CudaTrainingConfig)


class ContextConfig(BaseModel):
    """Top-level representation of context.yaml with resolved base directory."""

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    bucket: BucketConfig = Field(default_factory=BucketConfig)
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    base_dir: Path = Field(default_factory=Path.cwd, exclude=True)

    def resolve_path(self, raw_path: str) -> Path:
        path = Path(raw_path)
        if path.is_absolute():
            return path
        return (self.base_dir / path).resolve()

    def resolve_runtime(self, override: RuntimeChoice | None = None) -> ResolvedRuntime:
        selected = override if override is not None else self.model.runtime
        if selected == "auto":
            return detect_platform_runtime()
        return selected

    def resolve_base_model(self, runtime: ResolvedRuntime | None = None) -> str:
        if self.model.base_model:
            return self.model.base_model
        rt = runtime or self.resolve_runtime()
        return self.model.mlx_base_model if rt == "mlx" else self.model.cuda_base_model

    def resolve_backtranslate_backend(
        self, runtime: ResolvedRuntime | None = None
    ) -> Literal["mlx", "cuda", "mock"]:
        if self.model.backtranslate_backend != "auto":
            return self.model.backtranslate_backend
        return runtime or self.resolve_runtime()

    @property
    def bucket_root_path(self) -> Path:
        return self.resolve_path(self.bucket.root_dir)

    @property
    def parallel_dir_path(self) -> Path:
        return self.bucket_root_path / self.bucket.parallel.dir

    @property
    def glossary_dir_path(self) -> Path:
        return self.bucket_root_path / self.bucket.glossary.dir

    @property
    def documents_dir_path(self) -> Path:
        return self.bucket_root_path / self.bucket.documents.dir

    @property
    def backtranslate_cache_dir_path(self) -> Path:
        return self.resolve_path(self.bucket.documents.cache_dir)

    @property
    def dataset_output_dir_path(self) -> Path:
        return self.resolve_path(self.dataset.output_dir)

    @property
    def adapter_output_path(self) -> Path:
        return self.resolve_path(self.training.adapter_path)

    def ensure_bucket_dirs(self) -> list[Path]:
        """Create configured bucket directories if they do not exist."""
        dirs = [
            self.parallel_dir_path,
            self.glossary_dir_path,
            self.documents_dir_path,
        ]
        for directory in dirs:
            directory.mkdir(parents=True, exist_ok=True)
        return dirs


def load_context_config(config_path: str | Path) -> ContextConfig:
    """Load and validate a context.yaml file."""
    path = Path(config_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"設定ファイルが見つかりません: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    if not isinstance(raw, dict):
        raise ValueError(f"context.yaml のルートはマッピングである必要があります: {path}")

    return ContextConfig.model_validate({**raw, "base_dir": path.parent})
