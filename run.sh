#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

usage() {
  cat <<'HELP'
Usage: bash run.sh COMMAND [OPTIONS]

  serve-generation    Start the local page summary service
  serve-ocr           Start the optional OCR recognition service
  prepare             Generate page summaries and/or OCR Markdown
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
  local module="$1" separator
  shift
  separator="$(python -c 'import os; print(os.pathsep)')"
  PYTHONPATH="code${PYTHONPATH:+$separator$PYTHONPATH}" exec python -m "$module" "$@"
}

command="${1:-help}"
if (( $# > 0 )); then
  shift
fi
case "$command" in
  prepare)    run_module retriever.prepare "$@" ;;
  encode)     run_module retriever.encode "$@" ;;
  retrieve|retrieve-dense-gqr|retrieve-gqr) run_module retriever.retrieve_gqr "$@" ;;
  retrieve-fusion) run_module retriever.retrieve_fuse "$@" ;;
  serve-generation) exec bash server.sh "$@" ;;
  serve-ocr) exec bash server_ocr.sh "$@" ;;
  pointwise)  run_module reranker.pointwise "$@" ;;
  serve)     exec bash code/reranker/run_listwise.sh serve "$@" ;;
  listwise)
    if [[ "${1:-}" == serve ]]; then
      exec bash code/reranker/run_listwise.sh "$@"
    fi
    run_module reranker.listwise "$@"
    ;;
  rerank)     run_module reranker.evaluate "$@" ;;
  help|-h|--help) usage ;;
  *)
    printf 'Unknown command: %s\n' "$command" >&2
    usage >&2
    exit 2
    ;;
esac
