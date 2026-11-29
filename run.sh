#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

usage() {
  cat <<'HELP'

# 编码
bash run.sh encode --dataset-name mmdocir \
  --embedding-model-name Qwen3-VL-Embedding-8B
bash run.sh encode --dataset-name docscope --split test \
  --embedding-model-name Qwen3-VL-Embedding-8B
bash run.sh encode --dataset-name longdocurl \
  --embedding-model-name Qwen3-VL-Embedding-8B

# 固定权重检索
bash run.sh retrieve --dataset-name mmdocir \
  --embedding-model-name Qwen3-VL-Embedding-8B --fusion sigmoid-zscore --alpha 0.60 --topk 50
bash run.sh retrieve --dataset-name docscope --split test \
  --embedding-model-name Qwen3-VL-Embedding-8B --fusion sigmoid-zscore --alpha 0.60 --topk 50
bash run.sh retrieve --dataset-name longdocurl \
  --embedding-model-name Qwen3-VL-Embedding-8B --fusion sigmoid-zscore --alpha 0.60 --topk 50

# 网格权重搜索
bash run.sh retrieve --dataset-name mmdocir \
  --embedding-model-name Qwen3-VL-Embedding-8B --fusion sigmoid-zscore --grid-search --topk 50 \
  --embeddings output/retriever/mmdocir/Qwen3VLEmb8B/encode/embeddings.npz \
  --output output/retrieval-grid
bash run.sh retrieve --dataset-name docscope --split test \
  --embedding-model-name Qwen3-VL-Embedding-8B --fusion sigmoid-zscore --grid-search --topk 50 \
  --embeddings output/retriever/docscope/test/Qwen3VLEmb8B/encode/embeddings.npz \
  --output output/retrieval-grid
bash run.sh retrieve --dataset-name longdocurl \
  --embedding-model-name Qwen3-VL-Embedding-8B --fusion sigmoid-zscore --grid-search --topk 50 \
  --embeddings output/retriever/longdocurl/Qwen3VLEmb8B/encode/embeddings.npz \
  --output output/retrieval-grid

# Pointwise 重排
bash run.sh pointwise --dataset-name mmdocir --topk 10 \
  --embedding-model-name Qwen3-VL-Embedding-8B --reranker-model-name Qwen3-VL-Reranker-8B
bash run.sh pointwise --dataset-name docscope --split test --topk 10 \
  --embedding-model-name Qwen3-VL-Embedding-8B --reranker-model-name Qwen3-VL-Reranker-8B
bash run.sh pointwise --dataset-name longdocurl --topk 10 \
  --embedding-model-name Qwen3-VL-Embedding-8B --reranker-model-name Qwen3-VL-Reranker-8B

# Listwise 重排
CUDA_VISIBLE_DEVICES=0 bash run.sh serve
bash run.sh listwise --dataset-name mmdocir --topk 10 \
  --embedding-model-name Qwen3-VL-Embedding-8B
bash run.sh listwise --dataset-name docscope --split test --topk 10 \
  --embedding-model-name Qwen3-VL-Embedding-8B
bash run.sh listwise --dataset-name longdocurl --topk 10 \
  --embedding-model-name Qwen3-VL-Embedding-8B

HELP
}

command="${1:-help}"
if (( $# > 0 )); then
  shift
fi
case "$command" in
  encode)    exec bash code/retriever/run_encode.sh "$@" ;;
  retrieve)  exec bash code/retriever/run_retrieve.sh "$@" ;;
  pointwise) exec bash code/reranker/run_pointwise.sh "$@" ;;
  serve)     exec bash code/reranker/run_listwise.sh serve "$@" ;;
  listwise)  exec bash code/reranker/run_listwise.sh "$@" ;;
  rerank)    exec bash code/reranker/run_rerank.sh "$@" ;;
  help|-h|--help) usage ;;
  *)
    printf 'Unknown command: %s\n' "$command" >&2
    usage >&2
    exit 2
    ;;
esac
