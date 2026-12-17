"""Deterministic fingerprinting for context.yaml and bucket inputs (--if-changed)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.training.config import ContextConfig, ResolvedRuntime

STATE_FILENAME = ".last_run_fingerprint.json"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iter_bucket_files(config: ContextConfig) -> list[Path]:
    files: list[Path] = []
    targets: list[tuple[bool, Path, set[str]]] = [
        (config.bucket.parallel.enabled, config.parallel_dir_path, {".csv", ".tsv", ".jsonl"}),
        (
            config.bucket.glossary.enabled and config.bucket.glossary.use_in_training,
            config.glossary_dir_path,
            {".csv", ".tsv", ".yaml", ".yml"},
        ),
        (config.bucket.documents.enabled, config.documents_dir_path, {".txt", ".md", ".pdf"}),
    ]
    for enabled, directory, suffixes in targets:
        if not enabled or not directory.exists():
            continue
        for p in sorted(directory.rglob("*")):
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in suffixes:
                files.append(p)
    return sorted(set(files))


def compute_training_fingerprint(
    config_path: Path,
    config: ContextConfig,
    runtime: ResolvedRuntime,
) -> str:
    """Compute a SHA-256 fingerprint covering context.yaml, runtime, and all bucket files."""
    digest = hashlib.sha256()
    digest.update(f"runtime:{runtime}\n".encode("utf-8"))
    digest.update(f"base_model:{config.resolve_base_model(runtime)}\n".encode("utf-8"))

    resolved_cfg = config_path.expanduser().resolve()
    if resolved_cfg.exists():
        digest.update(f"config:{_sha256_file(resolved_cfg)}\n".encode("utf-8"))

    bucket_root = config.bucket_root_path
    for file_path in _iter_bucket_files(config):
        try:
            rel = file_path.relative_to(bucket_root).as_posix()
        except ValueError:
            rel = file_path.name
        digest.update(f"file:{rel}:{_sha256_file(file_path)}\n".encode("utf-8"))

    return digest.hexdigest()


def fingerprint_state_path(config: ContextConfig) -> Path:
    return config.dataset_output_dir_path / STATE_FILENAME


def load_last_fingerprint_state(config: ContextConfig) -> dict[str, Any] | None:
    path = fingerprint_state_path(config)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (json.JSONDecodeError, OSError):
        return None


def has_inputs_changed(
    config_path: Path,
    config: ContextConfig,
    runtime: ResolvedRuntime,
    require_adapter_exists: bool = True,
) -> tuple[bool, str]:
    """Return (changed, current_fingerprint)."""
    current = compute_training_fingerprint(config_path, config, runtime)
    last_state = load_last_fingerprint_state(config)
    if last_state is None:
        return True, current

    if last_state.get("fingerprint") != current:
        return True, current

    if require_adapter_exists and not config.adapter_output_path.exists():
        return True, current

    return False, current


def save_fingerprint_state(
    config: ContextConfig,
    fingerprint: str,
    runtime: ResolvedRuntime,
) -> Path:
    path = fingerprint_state_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "fingerprint": fingerprint,
        "runtime": runtime,
        "base_model": config.resolve_base_model(runtime),
        "adapter_path": str(config.adapter_output_path),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path
