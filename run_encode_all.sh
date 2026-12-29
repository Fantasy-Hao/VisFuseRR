#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1

usage() {
  printf '%s\n' 'Usage: bash run_encode_all.sh [--dry-run|--force]' \
    'Runs all six vlm+ocr inference encoding jobs serially on one visible CUDA device.' \
    'Set ENCODE_LOG_DIR to change the log directory.'
}

dry_run=false
force=false
for option in "$@"; do
  case "$option" in
    --dry-run) dry_run=true ;;
    --force) force=true ;;
    --help|-h) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done

log_dir="${ENCODE_LOG_DIR:-logs/encode-all}"
if ! "$dry_run"; then
  mkdir -p "$log_dir" output/retriever
  exec 9>>output/retriever/.encode-all.lock
  if ! flock -n 9; then
    echo 'Another run_encode_all.sh is already running in this workspace.' >&2
    exit 1
  fi
fi

jobs=(
  'mmdocir Qwen3-VL-Embedding-8B 32 64'
  'mmdocir jina-embeddings-v4 16 32'
  'docscope Qwen3-VL-Embedding-8B 32 64'
  'docscope jina-embeddings-v4 16 32'
  'longdocurl Qwen3-VL-Embedding-8B 32 64'
  'longdocurl jina-embeddings-v4 16 32'
)

status=0
for job in "${jobs[@]}"; do
  read -r dataset model text_batch image_batch <<< "$job"
  selection="$dataset"
  args=(
    --dataset-name "$dataset"
    --embedding-model-name "$model"
    --text-mode vlm+ocr
    --device cuda
    --text-batch-size "$text_batch"
    --image-batch-size "$image_batch"
    --reduce-batch-on-oom
  )
  case "$dataset" in
    docscope)
      args+=(--split test-unseen)
      selection=docscope/test-unseen
      ;;
  esac

  archive="output/retriever/$selection/${model,,}/embeddings.npz"
  marker="$archive.full"
  log="$log_dir/${dataset}_${model,,}.log"
  command=(bash run.sh encode "${args[@]}" --embeddings "$archive")
  if "$dry_run"; then
    printf '%q ' "${command[@]}"
    printf '\n'
    continue
  fi
  if ! "$force" && [[ -s "$archive" && -f "$marker" && ! "$archive" -nt "$marker" ]]; then
    continue
  fi

  rm -f -- "$marker"
  if ! { "${command[@]}" 2>&1 | tee "$log" && [[ -s "$archive" ]] && touch "$marker"; }; then
    printf '[failed] %s / %s. See %s\n' "$selection" "$model" "$log" >&2
    status=1
  fi
done

exit "$status"
