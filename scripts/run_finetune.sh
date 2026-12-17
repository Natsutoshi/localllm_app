#!/usr/bin/env bash
# Mac (Apple Silicon / MLX) & Linux / WSL2 (NVIDIA CUDA / PyTorch) 共通バッチ学習スクリプト
#
# 主な機能:
#   - OS 自動判別による環境セットアップ (--setup)
#   - 二重起動防止ロック (logs/.finetune.lock、異常終了時の stale lock 自動回収付き)
#   - Mac での学習中スリープ抑止 (caffeinate -ims を自動適用、--no-caffeinate で無効化)
#   - 実行ログのファイル保存 (--log または FINETUNE_LOG=1 で logs/finetune_*.log に保存)
#   - 差分検知 (--if-changed: 前回から変更がない場合はスキップ)
#
# 使い方:
#   ./scripts/run_finetune.sh --setup
#   ./scripts/run_finetune.sh --config context.yaml --init-dirs
#   ./scripts/run_finetune.sh --config context.yaml --step all --dry-run
#   ./scripts/run_finetune.sh --config context.yaml --step all --if-changed --log

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BACKEND_DIR="${REPO_ROOT}/backend"
VENV_DIR="${BACKEND_DIR}/.venv"
VENV_PYTHON="${VENV_DIR}/bin/python"
LOGS_DIR="${REPO_ROOT}/logs"
LOCK_DIR="${LOGS_DIR}/.finetune.lock"

OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"

if [[ "${OS_NAME}" == "Darwin" && "${ARCH_NAME}" == "arm64" ]]; then
  DETECTED_EXTRA="mlx"
else
  DETECTED_EXTRA="cuda"
fi

select_python() {
  if [[ -n "${PYTHON_BIN:-}" ]]; then
    echo "${PYTHON_BIN}"
    return 0
  fi

  local candidates=("python3")
  if [[ "${DETECTED_EXTRA}" == "mlx" ]]; then
    candidates=(
      "python3"
      "/opt/homebrew/bin/python3"
      "/Library/Frameworks/Python.framework/Versions/3.12/bin/python3"
      "/Library/Frameworks/Python.framework/Versions/3.11/bin/python3"
      "/Library/Frameworks/Python.framework/Versions/3.10/bin/python3"
      "/usr/bin/python3"
    )
  fi

  local cand
  for cand in "${candidates[@]}"; do
    if ! command -v "${cand}" >/dev/null 2>&1; then
      continue
    fi
    if [[ "${DETECTED_EXTRA}" == "mlx" ]]; then
      if "${cand}" -c 'import platform, sys; raise SystemExit(0 if platform.machine() == "arm64" and sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
        command -v "${cand}"
        return 0
      fi
    else
      if "${cand}" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
        command -v "${cand}"
        return 0
      fi
    fi
  done

  return 1
}

venv_is_healthy() {
  if [[ ! -x "${VENV_PYTHON}" ]]; then
    return 1
  fi
  if [[ "${DETECTED_EXTRA}" == "mlx" ]]; then
    "${VENV_PYTHON}" -c 'import platform, sys; raise SystemExit(0 if platform.machine() == "arm64" and sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1 || return 1
  else
    "${VENV_PYTHON}" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1 || return 1
  fi

  local py_mm pip_out
  py_mm="$("${VENV_PYTHON}" -c 'import sys; print(f"python {sys.version_info.major}.{sys.version_info.minor}")')" || return 1
  pip_out="$("${VENV_PYTHON}" -m pip --version 2>/dev/null)" || return 1
  [[ "${pip_out}" == *"(${py_mm})"* ]] || return 1

  local py_lib_count
  py_lib_count="$(find "${VENV_DIR}/lib" -maxdepth 1 -type d -name 'python*' 2>/dev/null | wc -l | tr -d ' ')"
  [[ "${py_lib_count}" -eq 1 ]] || return 1

  return 0
}

if [[ "${1:-}" == "--setup" ]]; then
  echo "[Setup] Detected platform: ${OS_NAME} (${ARCH_NAME}) -> extra=[${DETECTED_EXTRA},dev]"
  if ! RESOLVED_PYTHON="$(select_python)"; then
    if [[ "${DETECTED_EXTRA}" == "mlx" ]]; then
      echo "[ERROR] arm64 ネイティブの Python 3.10+ が見つかりませんでした。PYTHON_BIN=/path/to/arm64/python3 を指定して再実行してください。" >&2
    else
      echo "[ERROR] Python 3.10+ が見つかりませんでした。PYTHON_BIN=/path/to/python3 を指定して再実行してください。" >&2
    fi
    exit 1
  fi

  echo "[Setup] Using Python: ${RESOLVED_PYTHON}"
  if [[ -d "${VENV_DIR}" ]] && ! venv_is_healthy; then
    echo "[Setup] 既存の ${VENV_DIR} が破損・別アーキテクチャ混在しているため再作成します..."
    rm -rf "${VENV_DIR}"
  fi

  if [[ ! -x "${VENV_PYTHON}" ]]; then
    echo "[Setup] Creating virtual environment at ${VENV_DIR}..."
    "${RESOLVED_PYTHON}" -m venv "${VENV_DIR}"
  fi

  echo "[Setup] Installing backend dependencies (.[${DETECTED_EXTRA},dev])..."
  "${VENV_PYTHON}" -m pip install -e "${BACKEND_DIR}[${DETECTED_EXTRA},dev]"
  echo "[Setup] 完了しました。"
  exit 0
fi

# Parse wrapper-specific flags; pass all other arguments through to run_finetune.py.
ENABLE_LOG="${FINETUNE_LOG:-0}"
USE_CAFFEINATE=1
USE_LOCK=1
PY_ARGS=()

for arg in "$@"; do
  case "${arg}" in
    --log)
      ENABLE_LOG=1
      ;;
    --no-caffeinate)
      USE_CAFFEINATE=0
      ;;
    --no-lock)
      USE_LOCK=0
      ;;
    *)
      PY_ARGS+=("${arg}")
      ;;
  esac
done

if [[ ${#PY_ARGS[@]} -eq 0 ]]; then
  PY_ARGS=(--config "${REPO_ROOT}/context.yaml" --step all)
fi

if ! venv_is_healthy; then
  echo "[ERROR] 仮想環境 (${VENV_DIR}) が未作成、または破損しています。" >&2
  echo "先に以下でセットアップを実行してください:" >&2
  echo "  ./scripts/run_finetune.sh --setup" >&2
  exit 1
fi

LOCK_ACQUIRED=0
cleanup() {
  if [[ "${LOCK_ACQUIRED}" -eq 1 ]]; then
    rm -rf "${LOCK_DIR}"
  fi
}
trap cleanup EXIT INT TERM

acquire_lock() {
  mkdir -p "${LOGS_DIR}"
  if mkdir "${LOCK_DIR}" 2>/dev/null; then
    echo "$$" > "${LOCK_DIR}/pid"
    LOCK_ACQUIRED=1
    return 0
  fi

  # Check whether the lock belongs to a stale (dead) process.
  if [[ -f "${LOCK_DIR}/pid" ]]; then
    local old_pid
    old_pid="$(cat "${LOCK_DIR}/pid" 2>/dev/null || true)"
    if [[ -n "${old_pid}" ]] && ! kill -0 "${old_pid}" 2>/dev/null; then
      echo "[Lock] 終了済みプロセス (PID=${old_pid}) の古いロックを回収しました。" >&2
      rm -rf "${LOCK_DIR}"
      if mkdir "${LOCK_DIR}" 2>/dev/null; then
        echo "$$" > "${LOCK_DIR}/pid"
        LOCK_ACQUIRED=1
        return 0
      fi
    fi
    echo "[Skip] 別のバッチ学習が実行中のため終了します (PID=${old_pid:-unknown}, lock=${LOCK_DIR})." >&2
  else
    echo "[Skip] 別のバッチ学習が実行中のため終了します (lock=${LOCK_DIR})." >&2
  fi
  exit 0
}

if [[ "${USE_LOCK}" -eq 1 ]]; then
  acquire_lock
fi

CMD=("${VENV_PYTHON}" "${REPO_ROOT}/scripts/run_finetune.py" "${PY_ARGS[@]}")
if [[ "${USE_CAFFEINATE}" -eq 1 && "${OS_NAME}" == "Darwin" ]] && command -v caffeinate >/dev/null 2>&1; then
  CMD=(caffeinate -ims "${CMD[@]}")
fi

if [[ "${ENABLE_LOG}" == "1" ]]; then
  mkdir -p "${LOGS_DIR}"
  TIMESTAMP="$(date '+%Y%m%d_%H%M%S')"
  LOG_FILE="${LOGS_DIR}/finetune_${TIMESTAMP}.log"
  ln -sfn "${LOG_FILE}" "${LOGS_DIR}/latest.log"
  {
    echo "============================================================"
    echo "[Start] $(date '+%Y-%m-%d %H:%M:%S %Z') | Host=$(hostname) | OS=${OS_NAME}/${ARCH_NAME}"
    echo "[Cmd]   ${CMD[*]}"
    echo "============================================================"
  } | tee -a "${LOG_FILE}"

  set +e
  "${CMD[@]}" 2>&1 | tee -a "${LOG_FILE}"
  STATUS=${PIPESTATUS[0]}
  set -e

  {
    echo "============================================================"
    echo "[End]   $(date '+%Y-%m-%d %H:%M:%S %Z') | ExitCode=${STATUS}"
    echo "============================================================"
  } | tee -a "${LOG_FILE}"
  exit "${STATUS}"
else
  "${CMD[@]}"
fi
