#!/usr/bin/env python3
"""Convenience entrypoint to run the fine-tuning batch from the repository root.

Usage:
    backend/.venv/bin/python scripts/run_finetune.py --config context.yaml --init-dirs
    backend/.venv/bin/python scripts/run_finetune.py --config context.yaml --step prepare --dry-run
    backend/.venv/bin/python scripts/run_finetune.py --config context.yaml --step all
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.training.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
