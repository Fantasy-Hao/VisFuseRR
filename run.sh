#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

usage() {
  cat <<'HELP'

CUDA_VISIBLE_DEVICES=0 bash run.sh serve-generation
CUDA_VISIBLE_DEVICES=0 bash run.sh serve-ocr

# 1. 页面摘要
bash run.sh prepare --dataset-name mmdocir --stage summary
bash run.sh prepare --dataset-name docscope --split test --stage summary
bash run.sh prepare --dataset-name longdocurl --stage summary
bash run.sh prepare --dataset-name vidore_v3 --stage summary

# 2. 本地 OCR
source .venv/ocr/bin/activate
bash run.sh prepare --dataset-name mmdocir --stage ocr
bash run.sh prepare --dataset-name docscope --split test --stage ocr
bash run.sh prepare --dataset-name longdocurl --stage ocr
bash run.sh prepare --dataset-name vidore_v3 --stage ocr

# 3. 编码
# Qwen / Qwen
bash run.sh encode --dataset-name mmdocir \
  --embedding-model-name Qwen3-VL-Embedding-8B --text-embedding-model-name Qwen3-VL-Embedding-8B
bash run.sh encode --dataset-name docscope --split test \
  --embedding-model-name Qwen3-VL-Embedding-8B --text-embedding-model-name Qwen3-VL-Embedding-8B
bash run.sh encode --dataset-name longdocurl \
  --embedding-model-name Qwen3-VL-Embedding-8B --text-embedding-model-name Qwen3-VL-Embedding-8B
bash run.sh encode --dataset-name vidore_v3 \
  --embedding-model-name Qwen3-VL-Embedding-8B --text-embedding-model-name Qwen3-VL-Embedding-8B
# Jina / Jina
bash run.sh encode --dataset-name mmdocir \
  --embedding-model-name jina-embeddings-v4 --text-embedding-model-name jina-embeddings-v4
bash run.sh encode --dataset-name docscope --split test \
  --embedding-model-name jina-embeddings-v4 --text-embedding-model-name jina-embeddings-v4
bash run.sh encode --dataset-name longdocurl \
  --embedding-model-name jina-embeddings-v4 --text-embedding-model-name jina-embeddings-v4
bash run.sh encode --dataset-name vidore_v3 \
  --embedding-model-name jina-embeddings-v4 --text-embedding-model-name jina-embeddings-v4
# Qwen / Jina
bash run.sh encode --dataset-name mmdocir \
  --embedding-model-name Qwen3-VL-Embedding-8B --text-embedding-model-name jina-embeddings-v4
bash run.sh encode --dataset-name docscope --split test \
  --embedding-model-name Qwen3-VL-Embedding-8B --text-embedding-model-name jina-embeddings-v4
bash run.sh encode --dataset-name longdocurl \
  --embedding-model-name Qwen3-VL-Embedding-8B --text-embedding-model-name jina-embeddings-v4
bash run.sh encode --dataset-name vidore_v3 \
  --embedding-model-name Qwen3-VL-Embedding-8B --text-embedding-model-name jina-embeddings-v4
# Jina / Qwen
bash run.sh encode --dataset-name mmdocir \
  --embedding-model-name jina-embeddings-v4 --text-embedding-model-name Qwen3-VL-Embedding-8B
bash run.sh encode --dataset-name docscope --split test \
  --embedding-model-name jina-embeddings-v4 --text-embedding-model-name Qwen3-VL-Embedding-8B
bash run.sh encode --dataset-name longdocurl \
  --embedding-model-name jina-embeddings-v4 --text-embedding-model-name Qwen3-VL-Embedding-8B
bash run.sh encode --dataset-name vidore_v3 \
  --embedding-model-name jina-embeddings-v4 --text-embedding-model-name Qwen3-VL-Embedding-8B

# 4. GQR 检索
# Qwen / Qwen
bash run.sh retrieve --dataset-name mmdocir \
  --embedding-model-name Qwen3-VL-Embedding-8B --text-embedding-model-name Qwen3-VL-Embedding-8B
bash run.sh retrieve --dataset-name docscope --split test \
  --embedding-model-name Qwen3-VL-Embedding-8B --text-embedding-model-name Qwen3-VL-Embedding-8B
bash run.sh retrieve --dataset-name longdocurl \
  --embedding-model-name Qwen3-VL-Embedding-8B --text-embedding-model-name Qwen3-VL-Embedding-8B
bash run.sh retrieve --dataset-name vidore_v3 \
  --embedding-model-name Qwen3-VL-Embedding-8B --text-embedding-model-name Qwen3-VL-Embedding-8B
# Jina / Jina
bash run.sh retrieve --dataset-name mmdocir \
  --embedding-model-name jina-embeddings-v4 --text-embedding-model-name jina-embeddings-v4
bash run.sh retrieve --dataset-name docscope --split test \
  --embedding-model-name jina-embeddings-v4 --text-embedding-model-name jina-embeddings-v4
bash run.sh retrieve --dataset-name longdocurl \
  --embedding-model-name jina-embeddings-v4 --text-embedding-model-name jina-embeddings-v4
bash run.sh retrieve --dataset-name vidore_v3 \
  --embedding-model-name jina-embeddings-v4 --text-embedding-model-name jina-embeddings-v4
# Qwen / Jina
bash run.sh retrieve --dataset-name mmdocir \
  --embedding-model-name Qwen3-VL-Embedding-8B --text-embedding-model-name jina-embeddings-v4
bash run.sh retrieve --dataset-name docscope --split test \
  --embedding-model-name Qwen3-VL-Embedding-8B --text-embedding-model-name jina-embeddings-v4
bash run.sh retrieve --dataset-name longdocurl \
  --embedding-model-name Qwen3-VL-Embedding-8B --text-embedding-model-name jina-embeddings-v4
bash run.sh retrieve --dataset-name vidore_v3 \
  --embedding-model-name Qwen3-VL-Embedding-8B --text-embedding-model-name jina-embeddings-v4
# Jina / Qwen
bash run.sh retrieve --dataset-name mmdocir \
  --embedding-model-name jina-embeddings-v4 --text-embedding-model-name Qwen3-VL-Embedding-8B
bash run.sh retrieve --dataset-name docscope --split test \
  --embedding-model-name jina-embeddings-v4 --text-embedding-model-name Qwen3-VL-Embedding-8B
bash run.sh retrieve --dataset-name longdocurl \
  --embedding-model-name jina-embeddings-v4 --text-embedding-model-name Qwen3-VL-Embedding-8B
bash run.sh retrieve --dataset-name vidore_v3 \
  --embedding-model-name jina-embeddings-v4 --text-embedding-model-name Qwen3-VL-Embedding-8B

# 5. 融合对照
# Qwen / Qwen
bash run.sh retrieve-fusion --dataset-name mmdocir \
  --embedding-model-name Qwen3-VL-Embedding-8B --text-embedding-model-name Qwen3-VL-Embedding-8B
bash run.sh retrieve-fusion --dataset-name docscope --split test \
  --embedding-model-name Qwen3-VL-Embedding-8B --text-embedding-model-name Qwen3-VL-Embedding-8B
bash run.sh retrieve-fusion --dataset-name longdocurl \
  --embedding-model-name Qwen3-VL-Embedding-8B --text-embedding-model-name Qwen3-VL-Embedding-8B
bash run.sh retrieve-fusion --dataset-name vidore_v3 \
  --embedding-model-name Qwen3-VL-Embedding-8B --text-embedding-model-name Qwen3-VL-Embedding-8B
# Jina / Jina
bash run.sh retrieve-fusion --dataset-name mmdocir \
  --embedding-model-name jina-embeddings-v4 --text-embedding-model-name jina-embeddings-v4
bash run.sh retrieve-fusion --dataset-name docscope --split test \
  --embedding-model-name jina-embeddings-v4 --text-embedding-model-name jina-embeddings-v4
bash run.sh retrieve-fusion --dataset-name longdocurl \
  --embedding-model-name jina-embeddings-v4 --text-embedding-model-name jina-embeddings-v4
bash run.sh retrieve-fusion --dataset-name vidore_v3 \
  --embedding-model-name jina-embeddings-v4 --text-embedding-model-name jina-embeddings-v4
# Qwen / Jina
bash run.sh retrieve-fusion --dataset-name mmdocir \
  --embedding-model-name Qwen3-VL-Embedding-8B --text-embedding-model-name jina-embeddings-v4
bash run.sh retrieve-fusion --dataset-name docscope --split test \
  --embedding-model-name Qwen3-VL-Embedding-8B --text-embedding-model-name jina-embeddings-v4
bash run.sh retrieve-fusion --dataset-name longdocurl \
  --embedding-model-name Qwen3-VL-Embedding-8B --text-embedding-model-name jina-embeddings-v4
bash run.sh retrieve-fusion --dataset-name vidore_v3 \
  --embedding-model-name Qwen3-VL-Embedding-8B --text-embedding-model-name jina-embeddings-v4
# Jina / Qwen
bash run.sh retrieve-fusion --dataset-name mmdocir \
  --embedding-model-name jina-embeddings-v4 --text-embedding-model-name Qwen3-VL-Embedding-8B
bash run.sh retrieve-fusion --dataset-name docscope --split test \
  --embedding-model-name jina-embeddings-v4 --text-embedding-model-name Qwen3-VL-Embedding-8B
bash run.sh retrieve-fusion --dataset-name longdocurl \
  --embedding-model-name jina-embeddings-v4 --text-embedding-model-name Qwen3-VL-Embedding-8B
bash run.sh retrieve-fusion --dataset-name vidore_v3 \
  --embedding-model-name jina-embeddings-v4 --text-embedding-model-name Qwen3-VL-Embedding-8B

bash run.sh retrieve-fusion --dataset-name mmdocir --methods rrf softmax

HELP
}

run_retriever() {
  local module="$1" separator
  shift
  separator="$(python -c 'import os; print(os.pathsep)')"
  PYTHONPATH="code${PYTHONPATH:+$separator$PYTHONPATH}" exec python -m "retriever.$module" "$@"
}

command="${1:-help}"
if (( $# > 0 )); then
  shift
fi
case "$command" in
  prepare)    run_retriever prepare "$@" ;;
  encode)     run_retriever encode "$@" ;;
  retrieve|retrieve-dense-gqr|retrieve-gqr) run_retriever retrieve_gqr "$@" ;;
  retrieve-fusion) run_retriever retrieve_fuse "$@" ;;
  serve-generation) exec bash server.sh "$@" ;;
  serve-ocr) exec bash server_ocr.sh "$@" ;;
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
