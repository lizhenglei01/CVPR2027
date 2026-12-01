#!/usr/bin/env bash
set -euo pipefail

# Reproducible OSWorld smoke/full run with the action-level semantic verifier.
# This launcher deliberately bypasses the local HTTP/SOCKS proxy so that the
# DeepSeek API is accessed directly.  OSWorld's local VM remains local.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

MAX_STEPS="${MAX_STEPS:-360}"
INTERVAL="${INTERVAL:-60}"
TASK_ID="${TASK_ID:-080}"
ARM="${ARM:-ours-v2}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_ROOT="${OUT_ROOT:-/media/lzl/Windows-SSD/Windows/WINDOWS/image/task080_runs}"
OUT_DIR="${OUT_DIR:-$OUT_ROOT/task${TASK_ID}_semantic_all_actions_${MAX_STEPS}_direct_${STAMP}}"
ASSET_BASE="${OSWORLD_FILE_BASE_URL:-/media/lzl/EAGET忆捷/image}"

mkdir -p "$OUT_DIR"

echo "任务：Task${TASK_ID}"
echo "步数：$MAX_STEPS"
echo "执行臂：$ARM"
echo "检查点间隔：$INTERVAL"
echo "输出目录：$OUT_DIR"
echo "任务资产：$ASSET_BASE"
echo "网络：直连 DeepSeek，不使用本机代理"

COMPAT_ARGS=()
if [[ "$TASK_ID" == "080" ]]; then
  COMPAT_ARGS+=(--legacy-task080)
fi

exec env \
  -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
  -u http_proxy -u https_proxy -u all_proxy \
  OSWORLD_FILE_BASE_URL="$ASSET_BASE" \
  PYTHONPATH="$REPO_ROOT" \
  "$REPO_ROOT/.venv/bin/python" \
  scripts/python/run_task080_dsh_arm.py \
    --task-id "$TASK_ID" \
    "${COMPAT_ARGS[@]}" \
    --arm "$ARM" \
    --out "$OUT_DIR" \
    --max-steps "$MAX_STEPS" \
    --interval "$INTERVAL" \
    --action-loop-v1 \
    --action-semantic-verifier \
    --model deepseek-v4-flash-vision-exp \
    "$@"
