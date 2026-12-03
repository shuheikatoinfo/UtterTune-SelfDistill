#!/usr/bin/env bash
# The Irodori-TTS-v4.1-Small runs of DESIGN.md, stage by stage, on one local GPU, one job at a time.
#   [RUN_NAME=r2] bash irodori_v4/run_all.sh STAGE [STAGE ...]
# Stages, in order: teachers train_lora train_full validate_lora validate_full q1 q2
#   teachers       section-12 teachers (each text file on its own, as in round 3), slow-teacher filter;
#                  with TEACHERS_MAX_SECONDS the stage stops cleanly after that long (exit 75) and the same
#                  command continues it
#   low_voices     round 2: the pool of low-pitched reference voices (make_low_voices.py)
#   teachers_r2    round 2 in place of `teachers`: set R (shared and low voices in turn), then set C
#                  (caption teachers on the odd rows), both with the pitch condition (PITCH_SPLIT_HZ) of
#                  gen_teachers.py, then the same slow-teacher filter over both
#   train_<m>      m = lora | full, 4,000 steps, checkpoints every 500
#   validate_<m>   the 144 validation items at 500 / 1,000 / 2,000 / 4,000 steps, then the round-3 rule
#   q1             the 319 test items: base arms once, the tag arm of each chosen checkpoint, measurement
#   q2             Coco-Nut caption path: base and both chosen checkpoints, scoring
# Needs DATA (work root; everything goes to $DATA/v2/irodori_v41), DATASET_DIR (the released
# UtterTune-SelfDistill-data) and, for low_voices, teachers_r2 and q2, COCONUT_TEST (test.csv of the
# Coco-Nut repository; its train.csv beside it). RUN_NAME puts a later round's teachers, models and
# model arms under $DATA/v2/irodori_v41/$RUN_NAME and prefixes its logs; the base arms take the same
# inputs in every round, so they are made once, in the work directory itself, and every round reads them.
set -euo pipefail
. "$(dirname "$0")/../scripts/paths.sh"; require_env DATA DATASET_DIR
HERE=$REPO_ROOT/irodori_v4; PY=$HERE/upstream/.venv/bin/python
METRICS_PY=${METRICS_PY:-$REPO_ROOT/scripts/eval/.venv_metrics/bin/python}
W=$DATA/v2/irodori_v41; R=$W${RUN_NAME:+/$RUN_NAME}; LOG=$W/logs/${RUN_NAME:+${RUN_NAME}_}
ITEMS=$REPO_ROOT/preregistration/items; DERIVED=$REPO_ROOT/data/derived
TEXTS="teachers_text_v3 teachers_text_v4_new"
# Mean F0 that splits a male voice from a female one: Q2's pass rule and, in round 2, the teachers' pitch
# condition. 165 Hz was round 1's; round 2 uses 200 Hz (DESIGN.md, r2 items 11 and 12).
PITCH_SPLIT_HZ=$([ "${RUN_NAME:-}" = r2 ] && echo 200 || echo 165)
mkdir -p "$W/logs" "$R"
export EVAL_SPEAKERS_JSON=$DATA/eval_speakers/selected_42.json HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
say() { echo "[v41${RUN_NAME:+ $RUN_NAME}] $1 $(date +%F_%T)" | tee -a "${LOG}run_all.log"; }
chosen() { "$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['steps'])" "$R/$1/choice.json"; }
checkpoint() {  # model, steps -> the checkpoint the trainer wrote at that step
  local m=$1 s; s=$(printf %07d "$2")
  if [ "$m" = lora ]; then echo "$R/lora/checkpoint_$s"; else echo "$R/full/checkpoint_$s.pt"; fi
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
    >> "${LOG}synth_$(basename "$(dirname "$out")")_$(basename "$out").log" 2>&1
}
generate() {  # out dir, log name, deadline, gen_teachers options...: one text file at a time, as in round 3
  local out=$1 log=$2 deadline=$3 f; shift 3
  for f in $TEXTS; do
    "$PY" "$HERE/gen_teachers.py" --text "$DATASET_DIR/text/$f.jsonl" --voices "$DATASET_DIR/shared_voices/latents" \
      --out-dir "$out/$f" --deadline "$deadline" "$@" >> "${LOG}${log}_$f.log" 2>&1 \
      || { code=$?; say "teachers stopped, exit $code ($out/$f)"; exit "$code"; }
  done
}
filter_teachers() {  # manifests... -> $R/teachers/train_all.jsonl and train_filtered.jsonl
  cat "$@" > "$R/teachers/train_all.jsonl"
  "$PY" "$REPO_ROOT/scripts/eval/round3_filter_teachers.py" irodori "$R/teachers/train_all.jsonl" "$R/teachers/train_filtered.jsonl"
}

[ -f "$W/tag_base/model.safetensors" ] || "$PY" "$HERE/prepare_tag_model.py" --out "$W/tag_base" > "$W/logs/tag_base.log" 2>&1

for stage in "$@"; do
  say "$stage start"
  case $stage in
    teachers)
      generate "$R/teachers" teachers "$(( $(date +%s) + ${TEACHERS_MAX_SECONDS:-31536000} ))"
      filter_teachers "$R/teachers/teachers_text_v3/teachers.jsonl" "$R/teachers/teachers_text_v4_new/teachers.jsonl" ;;
    low_voices)
      require_env COCONUT_TEST
      (cd "$HERE" && "$PY" make_low_voices.py --coconut-train "$(dirname "$COCONUT_TEST")/train.csv" \
        --coconut-test "$COCONUT_TEST" --out-dir "$R/low_voices") >> "${LOG}low_voices.log" 2>&1 ;;
    teachers_r2)
      require_env COCONUT_TEST
      deadline=$(( $(date +%s) + ${TEACHERS_MAX_SECONDS:-31536000} ))
      generate "$R/teachers/R" teachers_R "$deadline" --low-voices "$R/low_voices/voice_pool.json" --pitch-split-hz "$PITCH_SPLIT_HZ"
      generate "$R/teachers/C" teachers_C "$deadline" --captions "$(dirname "$COCONUT_TEST")/train.csv" --captions-exclude "$COCONUT_TEST" \
        --pitch-split-hz "$PITCH_SPLIT_HZ"
      filter_teachers "$R"/teachers/{R,C}/teachers_text_v3/teachers.jsonl "$R"/teachers/{R,C}/teachers_text_v4_new/teachers.jsonl ;;
    train_lora|train_full)
      m=${stage#train_}
      # The trainer writes a manifest index beside the manifest; each model gets its own copy of the teachers' manifest.
      mkdir -p "$R/$m"; cp "$R/teachers/train_filtered.jsonl" "$R/$m/manifest.jsonl"
      bash "$HERE/train.sh" "$m" "$W/tag_base" "$R/$m/manifest.jsonl" "$R/$m" > "${LOG}train_$m.log" 2>&1 ;;
    validate_lora|validate_full)
      m=${stage#validate_}
      for set in sel105 deveasy; do
        [ -f "$W/val/base/$set/guard_takes.json" ] || synthesize "$set" "$W/val/base/$set" noedit kana
        for s in 500 1000 2000 4000; do
          synthesize "$set" "$R/val/$m/$set/s$s" ours --model "$(checkpoint "$m" "$s")"
        done
      done
      (cd "$HERE" && "$METRICS_PY" choose_checkpoint.py --val-root "$R/val/$m" --out "$R/$m/choice.json") > "${LOG}choose_$m.log" 2>&1 ;;
    q1)
      [ -f "$W/q1/base/guard_takes.json" ] || synthesize obj319 "$W/q1/base" noedit kana
      mkdir -p "$R/q1"
      for m in lora full; do synthesize obj319 "$R/q1/$m" ours --model "$(checkpoint "$m" "$(chosen "$m")")"; done
      printf '{"lora": {"noedit": "%s", "kana": "%s", "ours": "%s"}, "full": {"noedit": "%s", "kana": "%s", "ours": "%s"}}\n' \
        "$W/q1/base" "$W/q1/base" "$R/q1/lora" "$W/q1/base" "$W/q1/base" "$R/q1/full" > "$R/q1/arms.json"
      ARMS_JSON=$R/q1/arms.json OUT_JSON=$R/q1/reading.json bash "$REPO_ROOT/scripts/eval/measure_obj319_v2.sh" > "${LOG}q1_measure.log" 2>&1
      (cd "$HERE" && "$METRICS_PY" report_reading.py --reading "$R/q1/reading.json" --arms-json "$R/q1/arms.json" --out "$R/q1/q1.json") > "${LOG}q1_report.log" 2>&1 ;;
    q2)
      require_env COCONUT_TEST
      [ -f "$W/q2/base/guard_takes.json" ] || "$PY" "$HERE/synthesize_captions.py" --coconut-test "$COCONUT_TEST" --label base --out "$W/q2" > "$W/logs/q2_base.log" 2>&1
      mkdir -p "$R/q2"; [ "$R" = "$W" ] || ln -sfn "$W/q2/base" "$R/q2/base"  # the scorer pairs every model with these clips
      for m in lora full; do
        "$PY" "$HERE/synthesize_captions.py" --coconut-test "$COCONUT_TEST" --label "$m" --model "$(checkpoint "$m" "$(chosen "$m")")" --out "$R/q2" > "${LOG}q2_$m.log" 2>&1
      done
      (cd "$HERE" && "$METRICS_PY" score_captions.py --root "$R/q2" --labels base lora full --f0-threshold-hz "$PITCH_SPLIT_HZ" --out "$R/q2/q2.json") > "${LOG}q2_score.log" 2>&1 ;;
    *) echo "unknown stage $stage" >&2; exit 2 ;;
  esac
  say "$stage done"
done
