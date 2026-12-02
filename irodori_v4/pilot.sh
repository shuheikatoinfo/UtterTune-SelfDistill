#!/usr/bin/env bash
# The pilot of DESIGN.md (plumbing only, never reported) and the training probes of its Cost section.
#   GPU_MIB=N bash irodori_v4/pilot.sh STAGE [STAGE ...]
# Stages:
#   probe_lora      40 steps of the LoRA run on the pilot teachers, without activation checkpointing
#   probe_lora_gc   the same with it (the training configurations' setting): peak GPU memory, seconds per step
#   probe_full      30 steps of the full fine-tune run, without it; probe_full_gc with it
#   pilot_listen    only the tagged sentences of LISTEN_CASES (first | discriminating), for the pilot of the same PILOT_TAG
#   pilot_lora      300 steps of the LoRA run, then the checks of DESIGN.md's Pilot section;
#                   TRAIN_OPTIONS adds trainer options (the configurations already checkpoint)
# Every stage writes a new directory under $DATA/v2/irodori_v41/pilot and, with PILOT_TAG set,
# names it with that suffix, so a rerun never overwrites an earlier one.
# GPU_MIB is the GPU memory the job declares. The probes cap PyTorch's share of it at GPU_MIB minus
# CONTEXT_MIB, the CUDA context and library workspaces that PyTorch's allocator does not count.
set -euo pipefail
. "$(dirname "$0")/../scripts/paths.sh"; require_env DATA DATASET_DIR GPU_MIB
HERE=$REPO_ROOT/irodori_v4; PY=$HERE/upstream/.venv/bin/python
W=$DATA/v2/irodori_v41; P=$W/pilot; SUFFIX=${PILOT_TAG:+_$PILOT_TAG}
CONTEXT_MIB=1500
mkdir -p "$W/logs"
say() { echo "[pilot] $1 $(date +%F_%T)" | tee -a "$W/logs/pilot_run.log"; }

train() {  # kind, steps, out dir, trainer options...
  local kind=$1 steps=$2 out=$3; shift 3
  mkdir -p "$out"
  # The trainer writes its manifest index next to the manifest; the copy keeps the pilot teachers' directory unchanged.
  cp "$P/teachers/teachers_filtered.jsonl" "$out/manifest.jsonl"
  # shellcheck disable=SC2086  # TRAIN_OPTIONS is a list of trainer options
  bash "$HERE/train.sh" "$kind" "$W/tag_base" "$out/manifest.jsonl" "$out" --max-steps "$steps" "$@" ${TRAIN_OPTIONS:-}
}
probe() {  # kind, steps, out dir, trainer options...; an out-of-memory stop is a result, kept in probe.json
  local kind=$1 steps=$2 out=$3 log=$4; shift 4
  PROBE_CAP_MIB=$((GPU_MIB - CONTEXT_MIB)) PROBE_REPORT=$out/probe.json TRAIN_ENTRY=$HERE/train_probe.py \
    train "$kind" "$steps" "$out" --log-every 10 --save-every 100000 "$@" > "$log" 2>&1 || echo "[pilot] $out stopped, see $log"
}

listen() {  # case set name; the tagged sentences, synthesized and transcribed (judged by ear; this only records)
  local out=$P/lora_r2$SUFFIX
  "$PY" "$HERE/pilot_checks.py" listen --adapter "$out/checkpoint_0000300" --voices "$DATASET_DIR/shared_voices/latents" \
    --cases "$1" --out "$out/listen_$1" > "$out/check_listen_$1.json" 2> "$W/logs/pilot_listen_$1$SUFFIX.log" || true
}

for stage in "$@"; do
  say "$stage start"
  case $stage in
    probe_lora) probe lora 40 "$P/lora_probe$SUFFIX" "$W/logs/pilot_probe_lora$SUFFIX.log" --no-gradient-checkpointing ;;
    probe_lora_gc) probe lora 40 "$P/lora_probe_gc$SUFFIX" "$W/logs/pilot_probe_lora_gc$SUFFIX.log" --gradient-checkpointing ;;
    probe_full) probe full 30 "$P/full_probe$SUFFIX" "$W/logs/pilot_probe_full$SUFFIX.log" --no-gradient-checkpointing ;;
    probe_full_gc) probe full 30 "$P/full_probe_gc$SUFFIX" "$W/logs/pilot_probe_full_gc$SUFFIX.log" --gradient-checkpointing ;;
    pilot_lora)
      out=$P/lora_r2$SUFFIX
      PROBE_CAP_MIB=$((GPU_MIB - CONTEXT_MIB)) PROBE_REPORT=$out/probe.json TRAIN_ENTRY=$HERE/train_probe.py \
        train lora 300 "$out" --log-every 10 --save-every 100 > "$W/logs/pilot_lora_r2$SUFFIX.log" 2>&1
      # The checks report to files and the log; one failing check does not stop the others.
      "$PY" "$HERE/pilot_checks.py" tokenization --tag-base "$W/tag_base" --manifest "$out/manifest.jsonl" > "$out/check_tokenization.json" || true
      "$PY" "$HERE/pilot_checks.py" loss --log "$W/logs/pilot_lora_r2$SUFFIX.log" > "$out/check_loss.json" || true
      "$PY" "$HERE/pilot_checks.py" lora-caption --adapter "$out/checkpoint_0000300" > "$out/check_lora_caption.json" || true
      listen first; listen discriminating ;;
    pilot_listen) listen "${LISTEN_CASES:-first}" ;;
    *) echo "unknown stage $stage" >&2; exit 2 ;;
  esac
  say "$stage done"
done
