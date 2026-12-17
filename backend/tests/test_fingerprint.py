"""Tests for bucket/config fingerprinting and CLI --if-changed skip behavior."""

from __future__ import annotations

from pathlib import Path

from app.training.cli import run_cli
from app.training.config import load_context_config
from app.training.fingerprint import has_inputs_changed, save_fingerprint_state


def _create_workspace(tmp_path: Path) -> tuple[Path, Path]:
    parallel_dir = tmp_path / "data" / "context_docs" / "parallel"
    parallel_dir.mkdir(parents=True)
    csv_file = parallel_dir / "pairs.csv"
    csv_file.write_text("source,target\nHello,こんにちは\nWorld,世界\n", encoding="utf-8")

    cfg_path = tmp_path / "context.yaml"
    cfg_path.write_text(
        (
            "model:\n"
            "  runtime: mlx\n"
            "  backtranslate_backend: mock\n"
            "dataset:\n"
            "  output_dir: data/processed/fp_test\n"
            "training:\n"
            "  adapter_path: models/adapters/fp_test\n"
            "  iters: 5\n"
        ),
        encoding="utf-8",
    )
    return cfg_path, csv_file


def test_fingerprint_detects_bucket_and_config_changes(tmp_path: Path) -> None:
    cfg_path, csv_file = _create_workspace(tmp_path)
    cfg = load_context_config(cfg_path)

    # First check: no saved state -> changed
    changed1, fp1 = has_inputs_changed(cfg_path, cfg, "mlx")
    assert changed1 is True

    # Save fingerprint + create adapter dir -> unchanged
    cfg.adapter_output_path.mkdir(parents=True, exist_ok=True)
    save_fingerprint_state(cfg, fp1, "mlx")
    changed2, fp2 = has_inputs_changed(cfg_path, cfg, "mlx")
    assert changed2 is False
    assert fp2 == fp1

    # Modify a bucket file -> changed
    csv_file.write_text("source,target\nHello,こんにちは\nNew,新規\n", encoding="utf-8")
    changed3, fp3 = has_inputs_changed(cfg_path, cfg, "mlx")
    assert changed3 is True
    assert fp3 != fp1

    # Save new state, then modify context.yaml -> changed
    save_fingerprint_state(cfg, fp3, "mlx")
    cfg_path.write_text(cfg_path.read_text(encoding="utf-8") + "# updated\n", encoding="utf-8")
    changed4, fp4 = has_inputs_changed(cfg_path, cfg, "mlx")
    assert changed4 is True
    assert fp4 != fp3


def test_cli_if_changed_skips_when_unchanged(tmp_path: Path, capsys) -> None:
    cfg_path, _ = _create_workspace(tmp_path)
    cfg = load_context_config(cfg_path)

    _, fp = has_inputs_changed(cfg_path, cfg, "mlx")
    cfg.adapter_output_path.mkdir(parents=True, exist_ok=True)
    save_fingerprint_state(cfg, fp, "mlx")

    # Even with --step all (not dry-run), unchanged inputs should skip cleanly without training.
    rc = run_cli(["--config", str(cfg_path), "--step", "all", "--if-changed"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "[Skip]" in captured.out
