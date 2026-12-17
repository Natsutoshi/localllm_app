"""Tests for context.yaml schema loading and path resolution."""

from __future__ import annotations

from pathlib import Path

from app.training.config import load_context_config


def test_load_repo_context_yaml() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    cfg = load_context_config(repo_root / "context.yaml")
    assert cfg.project.source_lang == "en"
    assert cfg.project.target_lang == "ja"
    assert cfg.bucket_root_path == (repo_root / "data/context_docs").resolve()
    assert cfg.training.mask_prompt is True


def test_ensure_bucket_dirs_creates_subdirectories(tmp_path: Path) -> None:
    yaml_path = tmp_path / "context.yaml"
    yaml_path.write_text(
        "bucket:\n  root_dir: my_bucket\n",
        encoding="utf-8",
    )
    cfg = load_context_config(yaml_path)
    created = cfg.ensure_bucket_dirs()
    assert len(created) == 3
    assert (tmp_path / "my_bucket" / "parallel").is_dir()
    assert (tmp_path / "my_bucket" / "glossary").is_dir()
    assert (tmp_path / "my_bucket" / "documents").is_dir()
