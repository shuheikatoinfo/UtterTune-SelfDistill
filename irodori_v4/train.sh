#!/usr/bin/env bash
# Train a pronunciation-tag model of Irodori-TTS-v4.1-Small with the pinned upstream trainer.
#   bash irodori_v4/train.sh lora|full TAG_BASE MANIFEST OUTPUT_DIR [more train.py options]
# TAG_BASE is prepare_tag_model.py's output (model.safetensors + tokenizer/). The tag tokenizer is
# copied into OUTPUT_DIR, where the upstream runtime looks for it next to a checkpoint.
# The upstream trainer caches a manifest index next to the manifest it reads.
# TRAIN_ENTRY replaces the upstream train.py as the program that runs it (train_probe.py: memory and speed).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
UPSTREAM=$HERE/upstream
KIND=$1 TAG_BASE=$(cd "$2" && pwd) MANIFEST=$(realpath "$3") OUT=$4
shift 4
case $KIND in lora|full) ;; *) echo "first argument must be lora or full" >&2; exit 2 ;; esac
mkdir -p "$OUT"
cp -r "$TAG_BASE/tokenizer" "$OUT/"
exec "$UPSTREAM/.venv/bin/python" "${TRAIN_ENTRY:-$UPSTREAM/train.py}" \
  --config "$HERE/train_$KIND.yaml" \
  --manifest "$MANIFEST" \
  --init-checkpoint "$TAG_BASE/model.safetensors" \
  --output-dir "$OUT" \
  "$@"
