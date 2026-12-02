#!/usr/bin/env bash
# The Irodori-TTS-v4.1-Small runs of DESIGN.md, stage by stage, on one local GPU, one job at a time.
#   bash irodori_v4/run_all.sh STAGE [STAGE ...]
# Stages, in order: teachers train_lora train_full validate_lora validate_full q1 q2
#   teachers       section-12 teachers (each text file on its own, as in round 3), slow-teacher filter;
#                  with TEACHERS_MAX_SECONDS the stage stops cleanly after that long (exit 75) and the same
#                  command continues it
#   train_<m>      m = lora | full, 4,000 steps, checkpoints every 500
#   validate_<m>   the 144 validation items at 500 / 1,000 / 2,000 / 4,000 steps, then the round-3 rule
#   q1             the 319 test items: base arms once, the tag arm of each chosen checkpoint, measurement
#   q2             Coco-Nut caption path: base and both chosen checkpoints, scoring
# Needs DATA (work root; everything goes to $DATA/v2/irodori_v41), DATASET_DIR (the released
# UtterTune-SelfDistill-data) and, for q2, COCONUT_TEST (test.csv of the Coco-Nut repository).
set -euo pipefail
. "$(dirname "$0")/../scripts/paths.sh"; require_env DATA DATASET_DIR
HERE=$REPO_ROOT/irodori_v4; PY=$HERE/upstream/.venv/bin/python
METRICS_PY=${METRICS_PY:-$REPO_ROOT/scripts/eval/.venv_metrics/bin/python}
W=$DATA/v2/irodori_v41; ITEMS=$REPO_ROOT/preregistration/items; DERIVED=$REPO_ROOT/data/derived
mkdir -p "$W/logs"
export EVAL_SPEAKERS_JSON=$DATA/eval_speakers/selected_42.json HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
say() { echo "[v41] $1 $(date +%F_%T)" | tee -a "$W/logs/run_all.log"; }
chosen() { "$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['steps'])" "$W/$1/choice.json"; }
checkpoint() {  # model, steps -> the checkpoint the trainer wrote at that step
  local m=$1 s; s=$(printf %07d "$2")
  if [ "$m" = lora ]; then echo "$W/lora/checkpoint_$s"; else echo "$W/full/checkpoint_$s.pt"; fi
}
items() {  # set name -> TEST_DIR TEST_SET ITEM_SPK_JSON ITEM_SPK_CELL
  case $1 in
    sel105) echo "$DERIVED/sel105_routed sel105 $ITEMS/speaker_assignment42_sel105.json SEL105" ;;
    deveasy) echo "$DERIVED/deveasy deveasy $ITEMS/speaker_assignment42_deveasy.json DEVEASY" ;;
    obj319) echo "$DERIVED/obj319_routed obj319 $ITEMS/speaker_assignment42_obj319.json OBJ319" ;;
  esac
}
synthesize() {  # set, out dir, arms..., [--model PATH]
  local set=$1 out=$2; shift 2; read -r td ts aj ac <<<"$(items "$set")"
  TEST_DIR=$td TEST_SET=$ts ITEM_SPK_JSON=$aj ITEM_SPK_CELL=$ac "$PY" "$HERE/synthesize_items.py" --out "$out" --arms "$@" \
    >> "$W/logs/synth_$(basename "$(dirname "$out")")_$(basename "$out").log" 2>&1
}

[ -f "$W/tag_base/model.safetensors" ] || "$PY" "$HERE/prepare_tag_model.py" --out "$W/tag_base" > "$W/logs/tag_base.log" 2>&1

for stage in "$@"; do
  say "$stage start"
  case $stage in
    teachers)
      deadline=$(( $(date +%s) + ${TEACHERS_MAX_SECONDS:-31536000} ))
      for f in teachers_text_v3 teachers_text_v4_new; do
        "$PY" "$HERE/gen_teachers.py" --text "$DATASET_DIR/text/$f.jsonl" --voices "$DATASET_DIR/shared_voices/latents" \
          --out-dir "$W/teachers/$f" --deadline "$deadline" >> "$W/logs/teachers_$f.log" 2>&1 \
          || { code=$?; say "teachers stopped, exit $code ($f)"; exit "$code"; }
      done
      cat "$W/teachers/teachers_text_v3/teachers.jsonl" "$W/teachers/teachers_text_v4_new/teachers.jsonl" > "$W/teachers/train_all.jsonl"
      "$PY" "$REPO_ROOT/scripts/eval/round3_filter_teachers.py" irodori "$W/teachers/train_all.jsonl" "$W/teachers/train_filtered.jsonl" ;;
    train_lora|train_full)
      m=${stage#train_}
      # The trainer writes a manifest index beside the manifest; each model gets its own copy of the teachers' manifest.
      mkdir -p "$W/$m"; cp "$W/teachers/train_filtered.jsonl" "$W/$m/manifest.jsonl"
      bash "$HERE/train.sh" "$m" "$W/tag_base" "$W/$m/manifest.jsonl" "$W/$m" > "$W/logs/train_$m.log" 2>&1 ;;
    validate_lora|validate_full)
      m=${stage#validate_}
      for set in sel105 deveasy; do
        [ -f "$W/val/base/$set/guard_takes.json" ] || synthesize "$set" "$W/val/base/$set" noedit kana
        for s in 500 1000 2000 4000; do
          synthesize "$set" "$W/val/$m/$set/s$s" ours --model "$(checkpoint "$m" "$s")"
        done
      done
      (cd "$HERE" && "$METRICS_PY" choose_checkpoint.py --val-root "$W/val/$m" --out "$W/$m/choice.json") > "$W/logs/choose_$m.log" 2>&1 ;;
    q1)
      [ -f "$W/q1/base/guard_takes.json" ] || synthesize obj319 "$W/q1/base" noedit kana
      for m in lora full; do synthesize obj319 "$W/q1/$m" ours --model "$(checkpoint "$m" "$(chosen "$m")")"; done
      printf '{"lora": {"noedit": "%s", "kana": "%s", "ours": "%s"}, "full": {"noedit": "%s", "kana": "%s", "ours": "%s"}}\n' \
        "$W/q1/base" "$W/q1/base" "$W/q1/lora" "$W/q1/base" "$W/q1/base" "$W/q1/full" > "$W/q1/arms.json"
      ARMS_JSON=$W/q1/arms.json OUT_JSON=$W/q1/reading.json bash "$REPO_ROOT/scripts/eval/measure_obj319_v2.sh" > "$W/logs/q1_measure.log" 2>&1
      (cd "$HERE" && "$METRICS_PY" report_reading.py --reading "$W/q1/reading.json" --arms-json "$W/q1/arms.json" --out "$W/q1/q1.json") > "$W/logs/q1_report.log" 2>&1 ;;
    q2)
      require_env COCONUT_TEST
      "$PY" "$HERE/synthesize_captions.py" --coconut-test "$COCONUT_TEST" --label base --out "$W/q2" > "$W/logs/q2_base.log" 2>&1
      for m in lora full; do
        "$PY" "$HERE/synthesize_captions.py" --coconut-test "$COCONUT_TEST" --label "$m" --model "$(checkpoint "$m" "$(chosen "$m")")" --out "$W/q2" > "$W/logs/q2_$m.log" 2>&1
      done
      (cd "$HERE" && "$METRICS_PY" score_captions.py --root "$W/q2" --labels base lora full --out "$W/q2/q2.json") > "$W/logs/q2_score.log" 2>&1 ;;
    *) echo "unknown stage $stage" >&2; exit 2 ;;
  esac
  say "$stage done"
done
