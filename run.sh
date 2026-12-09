#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

usage() {
  cat <<'HELP'
Usage: bash run.sh COMMAND [OPTIONS]

  serve-ocr           Start the optional OCR recognition service
  prepare             Generate AutoDL page summaries and/or OCR Markdown
  encode              Encode queries, images and page text into an NPZ archive
  retrieve            Search with Dense GQR (aliases: retrieve-dense-gqr, retrieve-gqr)
  retrieve-fusion     Search with the fusion baselines
  pointwise           Save scores from a local pointwise reranker
  serve               Start the local listwise service
  listwise            Save listwise rankings and evidence boxes
  rerank              Evaluate saved pointwise or listwise results
  help                Show this overview

Use bash run.sh COMMAND --help for stage options. See README.md for environment setup.

Dataset options:
  --dataset-name mmdocir
  --dataset-name docscope --split test
  --dataset-name longdocurl
  --dataset-name vidore_v3 --subset finance_en --language english

Run prepare --stage summary and prepare --stage ocr with the same dataset options.
Use the same encoder selection for encode, retrieve, retrieve-fusion and reranking.
Use --text-mode vlm, ocr or vlm+ocr to select the page text (default: vlm+ocr).
The visual encoder comes first.

  --embedding-model-name Qwen3-VL-Embedding-8B
  --embedding-model-name jina-embeddings-v4
  --embedding-model-name Qwen3-VL-Embedding-8B --text-embedding-model-name jina-embeddings-v4
  --embedding-model-name jina-embeddings-v4 --text-embedding-model-name Qwen3-VL-Embedding-8B

Examples:
  bash run.sh prepare --dataset-name docscope --split test --stage summary
  bash run.sh retrieve-fusion --dataset-name mmdocir --methods rrf softmax
  bash run.sh rerank listwise --dataset-name mmdocir
HELP
}

run_module() {
  local module="$1" python_bin="${PYTHON:-python}" separator
  shift
  separator="$("$python_bin" -c 'import os; print(os.pathsep)')"
  PYTHONPATH="code${PYTHONPATH:+$separator$PYTHONPATH}" exec "$python_bin" -m "$module" "$@"
}

serve_model() {
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 exec vllm serve "$@"
}

serve_ocr() {
  serve_model ./model/PaddleOCR-VL-1.8 \
    --served-model-name PaddleOCR-VL-1.8-0.9B \
    --host 127.0.0.1 --port 8118 \
    --trust-remote-code --max-num-batched-tokens 16384 \
    --no-enable-prefix-caching --mm-processor-cache-gb 0 "$@"
}

serve_listwise() {
  case "${1:-}" in
    -h|--help)
      printf '%s\n' 'Start the local FP8 vLLM service.' \
        'QWEN38_MODEL_DIR overrides the weights directory. QWEN38_PORT defaults to 8000.'
      return
      ;;
  esac
  if (( $# > 0 )); then
    printf 'Usage: bash run.sh serve\n' >&2
    return 2
  fi

  local model_dir="${QWEN38_MODEL_DIR:-model/Qwen3.8-27B-FP8}"
  if [[ -z "${QWEN38_MODEL_DIR:-}" && ! -d "$model_dir" && -d Qwen3.8-27B-FP8 ]]; then
    model_dir=Qwen3.8-27B-FP8
  fi

  export OMP_NUM_THREADS=8
  serve_model "$model_dir" \
    --served-model-name Qwen/Qwen3.8-27B-FP8 \
    --host 127.0.0.1 --port "${QWEN38_PORT:-8000}" \
    --dtype bfloat16 --tensor-parallel-size 1 --gpu-memory-utilization 0.95 \
    --max-model-len 131072 --max-num-seqs 2 \
    --enable-chunked-prefill --max-num-batched-tokens 8192 \
    --limit-mm-per-prompt '{"image":10,"video":0}' \
    --generation-config vllm --reasoning-parser qwen3
}

command="${1:-help}"
if (( $# > 0 )); then
  shift
fi
case "$command" in
  prepare) run_module retriever.prepare "$@" ;;
  encode) run_module retriever.encode "$@" ;;
  retrieve|retrieve-dense-gqr|retrieve-gqr) run_module retriever.retrieve_gqr "$@" ;;
  retrieve-fusion) run_module retriever.retrieve_fuse "$@" ;;
  serve-ocr) serve_ocr "$@" ;;
  pointwise) run_module reranker.pointwise "$@" ;;
  serve) serve_listwise "$@" ;;
  listwise)
    if [[ "${1:-}" == serve ]]; then
      serve_listwise "${@:2}"
    else
      run_module reranker.listwise "$@"
    fi
    ;;
  rerank) run_module reranker.evaluate "$@" ;;
  help|-h|--help) usage ;;
  *)
    printf 'Unknown command: %s\n' "$command" >&2
    usage >&2
    exit 2
    ;;
esac
