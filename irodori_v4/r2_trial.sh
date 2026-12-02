#!/usr/bin/env bash
# Round 2, stage A (DESIGN.md amendment of round 2): the low-voice pool in full, then a trial of every new
# piece before the long runs. Never reported as a result.
#   GPU_MIB=N bash irodori_v4/r2_trial.sh
# Writes under $DATA/v2/irodori_v41/r2 (low_voices/, trial/) and r2_* logs:
#   trial/teachers/{R,C}     200 rows each of teachers_text_v4_new: set R on rows 0-199 (shared and low
#                            voices in turn), set C on the odd rows of 0-399; then the slow-teacher filter
#   trial/{lora,full}_probe  30 training steps on the trial teachers (train_probe.py: memory, speed, and
#                            how many rows reached the model with a caption)
#   trial/teacher_f0.json    mean F0 of every kept trial teacher, decoded (wavs in trial/teacher_wav)
set -euo pipefail
. "$(dirname "$0")/../scripts/paths.sh"; require_env DATA DATASET_DIR COCONUT_TEST GPU_MIB
HERE=$REPO_ROOT/irodori_v4; PY=$HERE/upstream/.venv/bin/python
W=$DATA/v2/irodori_v41; T=$W/r2/trial; TEXT=$DATASET_DIR/text/teachers_text_v4_new.jsonl
CONTEXT_MIB=1500  # CUDA context and library workspaces, outside PyTorch's allocator (pilot.sh)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$T/teachers"
say() { echo "[r2 trial] $1 $(date +%F_%T)" | tee -a "$W/logs/r2_trial.log"; }

say "low voices"
RUN_NAME=r2 bash "$HERE/run_all.sh" low_voices
say "trial teachers"
"$PY" "$HERE/gen_teachers.py" --text "$TEXT" --voices "$DATASET_DIR/shared_voices/latents" --rows 0:200 \
  --low-voices "$W/r2/low_voices/voice_pool.json" --out-dir "$T/teachers/R" > "$W/logs/r2_trial_teachers_R.log" 2>&1
"$PY" "$HERE/gen_teachers.py" --text "$TEXT" --voices "$DATASET_DIR/shared_voices/latents" --rows 0:400 \
  --captions "$(dirname "$COCONUT_TEST")/train.csv" --captions-exclude "$COCONUT_TEST" --out-dir "$T/teachers/C" \
  > "$W/logs/r2_trial_teachers_C.log" 2>&1
cat "$T/teachers/R/teachers.jsonl" "$T/teachers/C/teachers.jsonl" > "$T/teachers/train_all.jsonl"
"$PY" "$REPO_ROOT/scripts/eval/round3_filter_teachers.py" irodori "$T/teachers/train_all.jsonl" "$T/teachers/train_filtered.jsonl"
for kind in lora full; do
  say "probe $kind"
  out=$T/${kind}_probe; mkdir -p "$out"; cp "$T/teachers/train_filtered.jsonl" "$out/manifest.jsonl"
  PROBE_CAP_MIB=$((GPU_MIB - CONTEXT_MIB)) PROBE_REPORT=$out/probe.json TRAIN_ENTRY=$HERE/train_probe.py \
    bash "$HERE/train.sh" "$kind" "$W/tag_base" "$out/manifest.jsonl" "$out" --max-steps 30 --log-every 10 --save-every 100000 \
    > "$W/logs/r2_trial_probe_$kind.log" 2>&1 || say "probe $kind stopped, see r2_trial_probe_$kind.log"
done
say "teacher F0"
(cd "$HERE" && "$PY" teacher_voice_f0.py --manifest "$T/teachers/train_all.jsonl" --n 1000 --out "$T/teacher_f0.json" \
  --wav-dir "$T/teacher_wav") > "$W/logs/r2_trial_teacher_f0.log" 2>&1
say "done"
