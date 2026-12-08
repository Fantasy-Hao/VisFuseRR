#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

[[ "${1:-}" != qwen4 ]] || shift
exec env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  vllm serve ./model/Qwen4-35B-A3B-FP8 \
  --served-model-name Qwen4-35B-A3B-FP8 \
  --host 127.0.0.1 --port 8000 \
  --tensor-parallel-size 1 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.9 \
  --trust-remote-code --reasoning-parser qwen4 \
  --limit-mm-per-prompt '{"image":1,"video":0}' "$@"
