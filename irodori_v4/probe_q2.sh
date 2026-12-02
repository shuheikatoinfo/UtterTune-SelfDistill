#!/usr/bin/env bash
# Short probes of the Q2 failure (DESIGN.md amendment of 2026-12-02; not part of the design's runs).
# Q2's 200 prompts with two models that were not in Q2, scored beside the base clips of the Q2 run:
#   tag_base   the base with the two tag rows added and no training at all
#   lora_s500  the LoRA's first checkpoint
# and the pitch of 240 decoded teachers. Writes only under $DATA/v2/irodori_v41/q2_probe.
set -euo pipefail
. "$(dirname "$0")/../scripts/paths.sh"; require_env DATA DATASET_DIR COCONUT_TEST
HERE=$REPO_ROOT/irodori_v4; PY=$HERE/upstream/.venv/bin/python
METRICS_PY=${METRICS_PY:-$REPO_ROOT/scripts/eval/.venv_metrics/bin/python}
W=$DATA/v2/irodori_v41; O=$W/q2_probe
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$O"
ln -sfn "$W/q2/base" "$O/base"   # the Q2 run's own base clips: the pairing the scorer needs
for spec in "tag_base:$W/tag_base/model.safetensors" "lora_s500:$W/lora/checkpoint_0000500"; do
  "$PY" "$HERE/synthesize_captions.py" --coconut-test "$COCONUT_TEST" --label "${spec%%:*}" --model "${spec#*:}" --out "$O" \
    > "$W/logs/q2_probe_${spec%%:*}.log" 2>&1
done
(cd "$HERE" && "$METRICS_PY" score_captions.py --root "$O" --labels base tag_base lora_s500 --skip-utmos --out "$O/q2_probe.json") \
  > "$W/logs/q2_probe_score.log" 2>&1
(cd "$HERE" && "$PY" teacher_voice_f0.py --manifest "$W/teachers/train_filtered.jsonl" --n 240 --out "$O/teacher_f0.json") \
  > "$W/logs/q2_probe_teacher_f0.log" 2>&1
