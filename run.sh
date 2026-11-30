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

# 全局权重搜索
bash run.sh retrieve-grid --dataset-name mmdocir --fusion sigmoid-zscore --topk 50
bash run.sh retrieve-grid --dataset-name docscope --split test --fusion sigmoid-zscore --topk 50
bash run.sh retrieve-grid --dataset-name longdocurl --fusion sigmoid-zscore --topk 50

# 查询权重搜索
bash run.sh retrieve-query --dataset-name mmdocir --topk 50
bash run.sh retrieve-query --dataset-name docscope --split test --topk 50
bash run.sh retrieve-query --dataset-name longdocurl --topk 50

# 重排
# Pointwise 推理
bash run.sh pointwise --dataset-name mmdocir --topk 10 \
  --embedding-model-name Qwen3-VL-Embedding-8B --reranker-model-name Qwen3-VL-Reranker-8B
bash run.sh pointwise --dataset-name docscope --split test --topk 10 \
  --embedding-model-name Qwen3-VL-Embedding-8B --reranker-model-name Qwen3-VL-Reranker-8B
bash run.sh pointwise --dataset-name longdocurl --topk 10 \
  --embedding-model-name Qwen3-VL-Embedding-8B --reranker-model-name Qwen3-VL-Reranker-8B

# Pointwise 指标
bash run.sh rerank pointwise --dataset-name mmdocir \
  --candidates output/retriever/mmdocir/Qwen3VLEmb8B/retrieval_grid/topk_candidates.jsonl
bash run.sh rerank pointwise --dataset-name docscope --split test \
  --candidates output/retriever/docscope/test/Qwen3VLEmb8B/retrieval_grid/topk_candidates.jsonl
bash run.sh rerank pointwise --dataset-name longdocurl \
  --candidates output/retriever/longdocurl/Qwen3VLEmb8B/retrieval_grid/topk_candidates.jsonl

# Listwise 推理
CUDA_VISIBLE_DEVICES=0 bash run.sh serve
bash run.sh listwise --dataset-name mmdocir --topk 10 \
  --embedding-model-name Qwen3-VL-Embedding-8B
bash run.sh listwise --dataset-name docscope --split test --topk 10 \
  --embedding-model-name Qwen3-VL-Embedding-8B
bash run.sh listwise --dataset-name longdocurl --topk 10 \
  --embedding-model-name Qwen3-VL-Embedding-8B

# Listwise 指标
bash run.sh rerank listwise --dataset-name mmdocir
bash run.sh rerank listwise --dataset-name docscope --split test
bash run.sh rerank listwise --dataset-name longdocurl

HELP
}

command="${1:-help}"
if (( $# > 0 )); then
  shift
fi
case "$command" in
  encode)    exec bash code/retriever/run_encode.sh "$@" ;;
  retrieve)  exec bash code/retriever/run_retrieve.sh "$@" ;;
  retrieve-grid|retrieve-query)
    export PYTHONPATH="$PWD/code${PYTHONPATH:+:$PYTHONPATH}"
    exec python -m "retriever.search_${command#retrieve-}" "$@"
    ;;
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
