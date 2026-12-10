#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1

usage() {
  printf '%s\n' 'Usage: bash run_encode_all.sh [--dry-run|--force]' \
    'Runs all eight vlm+ocr encoding jobs serially on one visible CUDA device.' \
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
  mkdir -p "$log_dir" output
  exec 9>output/.encode-all.lock
  if ! flock -n 9; then
    echo 'Another run_encode_all.sh is already running in this workspace.' >&2
    exit 1
  fi
fi

# Dataset, encoder, initial text batch, initial image batch.
# MMDocIR Qwen vision batch 100 measured 8.17 pages/s at 71.14 GiB reserved.
# LongDocURL text uses its measured fastest sizes. Its vision sizes follow DocScope.
# ViDoRe V3 starts with the DocScope sizes while its own measurements are pending.
jobs=(
  'mmdocir Qwen3-VL-Embedding-8B 64 128'
  'mmdocir jina-embeddings-v4 16 32'
  'docscope Qwen3-VL-Embedding-8B 64 128'
  'docscope jina-embeddings-v4 16 32'
  'longdocurl Qwen3-VL-Embedding-8B 64 128'
  'longdocurl jina-embeddings-v4 16 32'
  'vidore_v3 Qwen3-VL-Embedding-8B 64 128'
  'vidore_v3 jina-embeddings-v4 16 32'
)

vidore_dir=data/vidore
if [[ ! -d "$vidore_dir" ]]; then
  vidore_dir=data/vidore_v3
fi

failed=()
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
      args+=(--split all)
      selection=docscope/all
      ;;
    vidore_v3)
      args+=(--dataset "$vidore_dir")
      selection=vidore_v3/all/original_language
      ;;
  esac

  archive="output/retriever/$selection/${model,,}/encode/embeddings.npz"
  marker="$archive.full"
  log="$log_dir/${dataset}_${model,,}.log"
  command=(bash run.sh encode "${args[@]}" --embeddings "$archive")
  if "$dry_run"; then
    printf '%q ' "${command[@]}"
    printf '\n'
    continue
  fi
  if ! "$force" && [[ -s "$archive" && -f "$marker" && ! "$archive" -nt "$marker" ]]; then
    printf '[skip] %s / %s already completed\n' "$selection" "$model"
    continue
  fi

  rm -f -- "$marker"
  printf '[start] %s / %s text_bs=%s image_bs=%s\n' "$selection" "$model" "$text_batch" "$image_batch"
  if "${command[@]}" 2>&1 | tee "$log" && [[ -s "$archive" ]] && touch "$marker"; then
    printf '[done] %s\n' "$archive"
  else
    printf '[failed] %s / %s. See %s\n' "$selection" "$model" "$log" >&2
    failed+=("$selection / $model")
  fi
done

if "$dry_run"; then
  exit 0
fi
if (( ${#failed[@]} > 0 )); then
  printf 'Failed encoding jobs:\n' >&2
  printf '  %s\n' "${failed[@]}" >&2
  exit 1
fi
printf 'All eight full encoding jobs completed. Logs are in %s.\n' "$log_dir"
