#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

exec env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  vllm serve ./model/PaddleOCR-VL-1.8 \
  --served-model-name PaddleOCR-VL-1.8-0.9B \
  --host 127.0.0.1 --port 8118 \
  --trust-remote-code --max-num-batched-tokens 16384 \
  --no-enable-prefix-caching --mm-processor-cache-gb 0 "$@"
