#!/usr/bin/env bash
# macOS 用定時バッチ学習スケジューラ登録スクリプト (launchd + pmset)
#
# 使い方:
#   ./scripts/schedule_mac.sh install --hour 3 --minute 0
#   ./scripts/schedule_mac.sh install --hour 3 --minute 0 --apply-pmset
#   ./scripts/schedule_mac.sh install --hour 3 --minute 0 --dry-run
#   ./scripts/schedule_mac.sh status
#   ./scripts/schedule_mac.sh uninstall

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
LABEL="com.localllm.finetune"
PLIST_PATH="${HOME}/Library/LaunchAgents/${LABEL}.plist"
LOGS_DIR="${REPO_ROOT}/logs"

ACTION="${1:-status}"
if [[ $# -gt 0 ]]; then
  shift
fi

HOUR=3
MINUTE=0
CONFIG_PATH="${REPO_ROOT}/context.yaml"
IF_CHANGED=1
APPLY_PMSET=0
DRY_RUN=0

usage() {
  cat <<EOF
Usage:
  $0 install [--hour H] [--minute M] [--config PATH] [--always-run] [--apply-pmset] [--dry-run]
  $0 status
  $0 uninstall

Options:
  --hour H        実行する時 (0-23, default: 3)
  --minute M      実行する分 (0-59, default: 0)
  --config PATH   context.yaml のパス (default: ${REPO_ROOT}/context.yaml)
  --always-run    変更検知 (--if-changed) を付けず毎回学習を実行する
  --apply-pmset   sudo pmset repeat wake を自動で適用する
  --dry-run       ファイルを書き込まず生成予定の plist のみ表示する
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --hour)
      HOUR="$2"
      shift 2
      ;;
    --minute)
      MINUTE="$2"
      shift 2
      ;;
    --config)
      CONFIG_PATH="$2"
      shift 2
      ;;
    --always-run)
      IF_CHANGED=0
      shift
      ;;
    --apply-pmset)
      APPLY_PMSET=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if ! [[ "${HOUR}" =~ ^[0-9]+$ ]] || (( HOUR < 0 || HOUR > 23 )); then
  echo "[ERROR] --hour は 0〜23 の整数で指定してください: ${HOUR}" >&2
  exit 1
fi
if ! [[ "${MINUTE}" =~ ^[0-9]+$ ]] || (( MINUTE < 0 || MINUTE > 59 )); then
  echo "[ERROR] --minute は 0〜59 の整数で指定してください: ${MINUTE}" >&2
  exit 1
fi

# Calculate wake time 2 minutes before scheduled run (handles midnight wrap-around).
TOTAL_MIN=$(( HOUR * 60 + MINUTE - 2 ))
if (( TOTAL_MIN < 0 )); then
  TOTAL_MIN=$(( TOTAL_MIN + 1440 ))
fi
WAKE_HOUR=$(( TOTAL_MIN / 60 ))
WAKE_MIN=$(( TOTAL_MIN % 60 ))
WAKE_TIME_STR="$(printf '%02d:%02d:00' "${WAKE_HOUR}" "${WAKE_MIN}")"
RUN_TIME_STR="$(printf '%02d:%02d' "${HOUR}" "${MINUTE}")"

generate_plist() {
  local if_changed_xml=""
  if [[ "${IF_CHANGED}" -eq 1 ]]; then
    if_changed_xml="    <string>--if-changed</string>"
  fi

  cat <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>${LABEL}</string>

  <key>WorkingDirectory</key>
  <string>${REPO_ROOT}</string>

  <key>ProgramArguments</key>
  <array>
    <string>/bin/bash</string>
    <string>${REPO_ROOT}/scripts/run_finetune.sh</string>
    <string>--config</string>
    <string>${CONFIG_PATH}</string>
    <string>--step</string>
    <string>all</string>
    <string>--log</string>
${if_changed_xml}
  </array>

  <key>StartCalendarInterval</key>
  <dict>
    <key>Hour</key>
    <integer>${HOUR}</integer>
    <key>Minute</key>
    <integer>${MINUTE}</integer>
  </dict>

  <key>EnvironmentVariables</key>
  <dict>
    <key>PATH</key>
    <string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
  </dict>

  <key>StandardOutPath</key>
  <string>${LOGS_DIR}/launchd_stdout.log</string>
  <key>StandardErrorPath</key>
  <string>${LOGS_DIR}/launchd_stderr.log</string>
</dict>
</plist>
EOF
}

case "${ACTION}" in
  install)
    PLIST_CONTENT="$(generate_plist | sed '/^$/N;/^\n$/D')"
    if [[ "${DRY_RUN}" -eq 1 ]]; then
      echo "=== Generated LaunchAgent plist [DRY RUN] (${PLIST_PATH}) ==="
      echo "${PLIST_CONTENT}"
      echo ""
      echo "=== Recommended Wake Schedule (2 min before ${RUN_TIME_STR}) ==="
      echo "sudo pmset repeat wake MTWRFSU ${WAKE_TIME_STR}"
      exit 0
    fi

    if [[ "$(uname -s)" != "Darwin" ]]; then
      echo "[ERROR] このスクリプトは macOS 専用です。Windows/WSL2 では scripts/schedule_windows.ps1 を使ってください。" >&2
      exit 1
    fi

    mkdir -p "${HOME}/Library/LaunchAgents" "${LOGS_DIR}"
    printf '%s\n' "${PLIST_CONTENT}" > "${PLIST_PATH}"

    USER_UID="$(id -u)"
    launchctl bootout "gui/${USER_UID}/${LABEL}" 2>/dev/null || true
    launchctl bootstrap "gui/${USER_UID}" "${PLIST_PATH}"
    echo "[OK] LaunchAgent を登録しました: ${PLIST_PATH}"
    echo "     毎日 ${RUN_TIME_STR} に自動実行されます（学習中は caffeinate によりスリープ抑止）。"

    if [[ "${APPLY_PMSET}" -eq 1 ]]; then
      echo "[pmset] スリープ解除スケジュールを設定します（sudo パスワードが必要です）..."
      sudo pmset repeat wake MTWRFSU "${WAKE_TIME_STR}"
      echo "[OK] 毎日 ${WAKE_TIME_STR} にスリープ自動解除を設定しました。"
    else
      echo ""
      echo "スリープ中から自動起床させるには、以下を実行してください（AC電源接続時）:"
      echo "  sudo pmset repeat wake MTWRFSU ${WAKE_TIME_STR}"
    fi
    ;;

  uninstall)
    if [[ "$(uname -s)" != "Darwin" ]]; then
      echo "[ERROR] このスクリプトは macOS 専用です。" >&2
      exit 1
    fi
    USER_UID="$(id -u)"
    launchctl bootout "gui/${USER_UID}/${LABEL}" 2>/dev/null || true
    rm -f "${PLIST_PATH}"
    echo "[OK] LaunchAgent を解除・削除しました: ${PLIST_PATH}"
    echo "pmset の起床スケジュールも解除する場合は以下を実行してください:"
    echo "  sudo pmset repeat cancel"
    ;;

  status)
    echo "=== LaunchAgent (${LABEL}) ==="
    if [[ -f "${PLIST_PATH}" ]]; then
      echo "plist : ${PLIST_PATH} (exists)"
      if command -v launchctl >/dev/null 2>&1; then
        launchctl list | grep "${LABEL}" || echo "(not loaded in launchctl)"
      fi
    else
      echo "plist : not installed (${PLIST_PATH})"
    fi

    echo ""
    echo "=== pmset Wake Schedule ==="
    if command -v pmset >/dev/null 2>&1; then
      pmset -g sched || true
    else
      echo "(pmset not available)"
    fi

    echo ""
    echo "=== Latest Log ==="
    if [[ -L "${LOGS_DIR}/latest.log" || -f "${LOGS_DIR}/latest.log" ]]; then
      echo "${LOGS_DIR}/latest.log -> $(readlink "${LOGS_DIR}/latest.log" 2>/dev/null || echo "${LOGS_DIR}/latest.log")"
    else
      echo "(no logs yet)"
    fi
    ;;

  *)
    echo "[ERROR] Unknown action: ${ACTION}" >&2
    usage >&2
    exit 1
    ;;
esac
