#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

usage() {
  cat <<'HELP'
Usage: bash run.sh COMMAND [OPTIONS]

  serve-ocr           Start the full PaddleOCR page parsing service on the OCR server
  prepare             Generate AutoDL page summaries and/or OCR Markdown
  prepare-reranker    Build or preview SFT/RL rows in per-dataset folders
  encode              Encode queries, images and page text into an NPZ archive
  retrieve            Search with Dense GQR (aliases: retrieve-dense-gqr, retrieve-gqr)
  retrieve-fusion     Search with equal-weight fusion and single-modality baselines
  grid-search         Tune Dense GQR on the selected test set (default: Recall@10)
  pointwise           Save scores from a local pointwise reranker
  serve               Start the local listwise service
  listwise            Save listwise rankings and evidence boxes
  rerank              Evaluate saved pointwise or listwise results
  help                Show this overview

Use bash run.sh COMMAND --help for stage options. See OUTPUT_STRUCTURE.md for artifact paths.

Dataset options:
  Retrieval and reranking inference use the full evaluation sets below.
  --dataset-name mmdocir
  --dataset-name docscope
  --dataset-name longdocurl
  DocScope inference always uses test-unseen (656 answerable queries).
  MMDocIR uses all 1,658 Eval queries; LongDocURL uses all 2,323 queries with evidence pages.
  --dataset-name tat_dqa and --dataset-name vidore_v3 apply only to reranker training data.

Run prepare --stage summary and prepare --stage ocr for the page text needed by each task.
Use --dataset-name vidore_v3 --subset finance_en with prepare-reranker for ViDoRe training data.
Use the same encoder selection for encode, retrieval, grid search and reranking.
Use --text-mode vlm, ocr or vlm+ocr to select the page text (default: vlm+ocr).
The visual encoder comes first.

  --embedding-model-name Qwen3-VL-Embedding-8B
  --embedding-model-name jina-embeddings-v4
  --embedding-model-name Qwen3-VL-Embedding-8B --text-embedding-model-name jina-embeddings-v4
  --embedding-model-name jina-embeddings-v4 --text-embedding-model-name Qwen3-VL-Embedding-8B

Examples:
  bash run.sh prepare --dataset-name docscope --stage summary
  bash run.sh encode --dataset-name docscope --split test-unseen
  bash run.sh retrieve-fusion --dataset-name mmdocir
  bash run.sh grid-search --dataset-name mmdocir --metric recall10
  bash run.sh serve /path/to/checkpoint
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
  exec paddlex --serve --pipeline PaddleOCR-VL-1.8 "$@"
}

serve_listwise() {
  case "${1:-}" in
    -h|--help)
      printf '%s\n' 'Usage: bash run.sh serve MODEL_DIR [VLLM_OPTIONS...]' \
        'LISTWISE_MODEL_DIR can supply the checkpoint when MODEL_DIR is omitted.' \
        'LISTWISE_MODEL_NAME defaults to listwise. LISTWISE_PORT defaults to 8000.'
      return
      ;;
  esac
  local model_dir="${LISTWISE_MODEL_DIR:-}"
  if [[ $# -gt 0 && "$1" != -* ]]; then
    model_dir="$1"
    shift
  fi
  if [[ -z "$model_dir" ]]; then
    printf 'Usage: bash run.sh serve MODEL_DIR [VLLM_OPTIONS...]\n' >&2
    return 2
  fi

  export OMP_NUM_THREADS=8
  serve_model "$model_dir" \
    --served-model-name "${LISTWISE_MODEL_NAME:-listwise}" \
    --host 127.0.0.1 --port "${LISTWISE_PORT:-8000}" \
    --dtype bfloat16 --tensor-parallel-size 1 --gpu-memory-utilization 0.95 \
    --max-model-len 131072 --max-num-seqs 2 \
    --enable-chunked-prefill --max-num-batched-tokens 8192 \
    --limit-mm-per-prompt '{"image":10,"video":0}' \
    --generation-config vllm --reasoning-parser qwen3 "$@"
}

command="${1:-help}"
if (( $# > 0 )); then
  shift
fi
case "$command" in
  prepare) run_module retriever.prepare "$@" ;;
  prepare-reranker) run_module reranker.prepare "$@" ;;
  encode) run_module retriever.encode "$@" ;;
  retrieve|retrieve-dense-gqr|retrieve-gqr) run_module retriever.retrieve_gqr "$@" ;;
  retrieve-fusion) run_module retriever.retrieve_fuse "$@" ;;
  grid-search) run_module retriever.grid_search "$@" ;;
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
