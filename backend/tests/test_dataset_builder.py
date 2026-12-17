"""End-to-end tests for dataset builder, trainer config, and CLI dry-run."""

from __future__ import annotations

import json
from pathlib import Path

from app.training.cli import run_cli
from app.training.config import load_context_config
from app.training.dataset_builder import build_datasets
from app.training.trainer import build_mlx_lora_config


def _setup_sample_workspace(tmp_path: Path) -> Path:
    bucket = tmp_path / "data" / "context_docs"
    (bucket / "parallel").mkdir(parents=True)
    (bucket / "glossary").mkdir(parents=True)
    (bucket / "documents").mkdir(parents=True)

    (bucket / "parallel" / "pairs.csv").write_text(
        (
            "source,target\n"
            "Deploy the service to staging.,サービスをステージング環境へデプロイします。\n"
            "Deploy the service to staging.,サービスをステージング環境へデプロイします。\n"
            "Restart the local server.,ローカルサーバーを再起動してください。\n"
            "Check the application logs.,アプリケーションログを確認してください。\n"
        ),
        encoding="utf-8",
    )
    (bucket / "glossary" / "terms.yaml").write_text(
        "entries:\n  - source: Local LLM\n    target: ローカルLLM\n",
        encoding="utf-8",
    )
    (bucket / "documents" / "manual.md").write_text(
        "この手順書では社内のローカル翻訳モデルの運用方法について詳しく説明します。\n",
        encoding="utf-8",
    )

    cfg_path = tmp_path / "context.yaml"
    cfg_path.write_text(
        (
            "project:\n"
            "  name: test_proj\n"
            "  source_lang: en\n"
            "  target_lang: ja\n"
            "bucket:\n"
            "  root_dir: data/context_docs\n"
            "  documents:\n"
            "    doc_lang: ja\n"
            "    cache_dir: data/generated/bt\n"
            "dataset:\n"
            "  output_dir: data/processed/test_proj\n"
            "  valid_ratio: 0.25\n"
            "  min_valid_samples: 1\n"
            "  seed: 42\n"
            "model:\n"
            "  base_model: pfnet/plamo-3-translate-2b-MLX-4bit\n"
            "  prompt_format: plamo3\n"
            "  backtranslate_backend: mock\n"
            "training:\n"
            "  adapter_path: models/adapters/test_proj\n"
            "  iters: 10\n"
        ),
        encoding="utf-8",
    )
    return cfg_path


def test_build_datasets_merges_dedups_and_emits_pfml3_jsonl(tmp_path: Path) -> None:
    cfg_path = _setup_sample_workspace(tmp_path)
    cfg = load_context_config(cfg_path)

    report = build_datasets(cfg, dry_run=False)
    assert report.parallel_stats.records_loaded == 4
    assert report.glossary_stats.records_loaded == 1
    assert report.documents_stats.records_loaded == 1
    assert report.backtranslate_stats.pairs_emitted == 1
    # 1 duplicate row in pairs.csv should be removed -> 5 unique total
    assert report.dropped_duplicates == 1
    assert report.train_count + report.valid_count == 5
    assert report.valid_count >= 1

    train_path = cfg.dataset_output_dir_path / "train.jsonl"
    valid_path = cfg.dataset_output_dir_path / "valid.jsonl"
    assert train_path.exists()
    assert valid_path.exists()

    first_train = json.loads(train_path.read_text(encoding="utf-8").splitlines()[0])
    assert "<|plamo:tag|>dataset<|plamo:msg|>translation" in first_train["prompt"]
    assert "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>ja<|plamo:msg|>" in first_train["prompt"]
    assert isinstance(first_train["completion"], str) and len(first_train["completion"]) > 0

    # Valid entries should come from authentic parallel pairs first
    valid_completions = [
        json.loads(line)["completion"]
        for line in valid_path.read_text(encoding="utf-8").splitlines()
    ]
    authentic_targets = {
        "サービスをステージング環境へデプロイします。",
        "ローカルサーバーを再起動してください。",
        "アプリケーションログを確認してください。",
    }
    assert all(c in authentic_targets for c in valid_completions)


def test_build_mlx_lora_config_and_cli_dry_run(tmp_path: Path) -> None:
    cfg_path = _setup_sample_workspace(tmp_path)
    cfg = load_context_config(cfg_path)

    lora_cfg = build_mlx_lora_config(cfg)
    assert lora_cfg["model"] == "pfnet/plamo-3-translate-2b-MLX-4bit"
    assert lora_cfg["train"] is True
    assert lora_cfg["mask_prompt"] is True
    assert lora_cfg["iters"] == 10

    rc = run_cli(["--config", str(cfg_path), "--step", "all", "--dry-run"])
    assert rc == 0
    # dry-run should not write train.jsonl
    assert not (cfg.dataset_output_dir_path / "train.jsonl").exists()
