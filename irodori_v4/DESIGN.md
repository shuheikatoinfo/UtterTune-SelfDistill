# Irodori-TTS-v4.1-Small: experiment design

Status: approved by the author on 2026-11-27 and committed before any teacher was generated. Changes
after that are appended as dated amendments at the end, never edited in place.

## Purpose

Add UtterTune's tag control (`<PHON_START>reading'<PHON_END>`) to the public
[Irodori-TTS-v4.1-Small](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small) with the paper's
self-distillation recipe, and release two models: a LoRA adapter and a full fine-tune. This work is
outside the paper; the paper's claims and numbers are unchanged.

Questions:

1. Q1: does the tag set the reading on v4.1-Small, measured as in round 3?
2. Q2: does the edit leave the caption (Voice Design) path intact? v4 shares one ModernBERT-ja
   encoder between the input text and the caption, so changing the text path can move the caption path.
3. Q3: does a LoRA reach the full fine-tune?

## Fixed inputs

| What | Pinned to |
|---|---|
| Base | `Aratako/Irodori-TTS-v4.1-Small` revision `2b28324dc263ed5e6638b3cf3dd94c82ead07b4b` (MIT) |
| Code | Irodori-TTS `f01c08cd40c0afa62a862439a5de12f6dcf62054` (2026-11-18) |
| Text encoder / tokenizer | bundled with the base (ModernBERT-ja-310m, MIT) |
| Carriers | the section-12 carriers of the released text set (the round-3 Irodori input; 22,548 rows) |
| Voices | the released 2,000 shared voices, cycled over carriers, as in round 3 |
| Evaluation inputs | the round-3 files under `data/derived/`, the round-3 voice assignments and seeds |
| Caption set | [Coco-Nut](https://github.com/sarulab-speech/Coco-Nut) test-split prompts (CC BY 4.0) |

Sampling, everywhere: upstream defaults of the pinned code for v4.1-Small (40 RF steps, its CFG
settings). SilentCipher watermark **off** for teachers (a watermark in the training targets would be
learned as part of the speech), **on** in the released inference (upstream default).

## Tag tokens

`<PHON_START>` and `<PHON_END>` are added to the bundled tokenizer as special tokens. Their embedding
rows are initialized to the mean of the existing rows (the transformers default for added tokens; round 3
used N(0, 1), which matched v3's scratch-trained encoder but not a pretrained one). Checked before
training: both tags survive upstream's inference-time rare-token splitter as single ids.

## Teachers (the round-3 rule, unchanged)

The frozen base reads the plain kanji carrier with no caption; a take is kept if it passes the
degeneration guard and the ASR of record hears the target reading; otherwise the seed is bumped, up to
the round-3 take limit; a carrier with no passing take is dropped and logged. Then the slow-teacher
filter (drop when longer than 0.22 s per plain character). The kept take's latent is the teacher for the
tagged sentence.

## Training

Both runs: seed 0, effective batch 64 (32 x 2, as round 3; upstream uses 40 x 2), bf16, gradient clip 1.0,
weight decay 0.01, checkpoints at 500 / 1,000 / 2,000 / 4,000 steps (the round-3 Irodori grid). Loss, target length and condition dropout follow the pinned
upstream v4 configuration rather than round 3's v3-specific fixed 224-frame targets: variable-length
targets, `utterance_mean` RF loss, duration loss weight 1.0 (round 3 used 0.1), text and speaker
condition dropout 0.1 (keeps the unconditional branch that CFG uses trained). Caption dropout has no effect: no teacher has a caption.

| | LoRA | Full fine-tune |
|---|---|---|
| Starting point | upstream `train_v4_small_lora.yaml` | upstream `train_v4_small.yaml` |
| Trained | LoRA r 16, alpha 32 on the DiT attention (`diffusion_attn`); the two tag rows (PEFT `trainable_token_indices`); the duration predictor (upstream's `auto`) | every parameter, including the shared encoder at upstream's encoder learning rate |
| Frozen | everything else, including the shared encoder | nothing |
| Optimizer, LR | AdamW 1e-4 | Muon 1e-5, encoder 1e-5 (round 3's Irodori LR) |
| Schedule | WSD, 100 warm-up steps, then constant | same |

The LoRA targets include the DiT's caption key and value projections, but with no caption in any
teacher they get no gradient and stay at the base; the pilot checks that their LoRA weights stay zero.

If Q2 fails for the full fine-tune, a second full fine-tune with the encoder frozen (except the two
rows) is trained and reported next to it; neither result is dropped.

## Pilot (plumbing only; never reported)

1,000 carriers, LoRA for 300 steps. Passes when: the tags tokenize as single ids through the inference
path; the loss falls; three tag outputs read by ear and by transcript have the tagged reading.

## Checkpoint choice (the round-3 rule, unchanged)

On the 144 validation items (105 selection + 39 side-effect): lowest mean sentence kana CER of the tag
arm; within 0.005 of the best is a tie, broken by the higher mean UTMOSv2; a checkpoint is excluded if it
needed a redraw on more than 2% of the 105 selection items or exhausted the takes on any. Applied to each
model separately.

## Reported measurements

Arms: no edit (base, kanji text), kana (base, kana text), tag (model, tagged text). Same voices, seeds and
degeneration guard as round 3; the guard is the only retry and is disclosed with its counts.

- Q1, reading: the objective test set (319 items), target reading heard and sentence kana CER, per arm,
  with the round-3 contrasts; UTMOSv2 per arm. Never seen by the checkpoint choice.
- Q2, captions: N = 200 Coco-Nut test prompts (the first prompt of each id whose text names exactly
  one of 男性 / 女性, in id order), one fixed neutral sentence, seed fixed per prompt; base, LoRA and full
  fine-tune with identical inputs. Measured: gender agreement (mean F0 of voiced frames against a fixed
  165 Hz threshold), speaking rate in morae per second, UTMOSv2, kana CER. Pass: gender agreement no more
  than 5 points below the base and kana CER no more than 0.01 above it, judged on the point estimates.
  Paired bootstrap 95% intervals of the differences from the base are reported next to them but do not
  decide the pass (with N = 200 they are too wide to).
- Q3: the two models' Q1 numbers side by side.

Not measured: pitch accent (round 3 measured it only by listeners; there is no listening test here, and
the model cards say so); tags combined with captions.

## Release

Both models are released with every number above, favorable or not. The README recommends one: the
model with the lower validation CER (chosen checkpoints) among those that pass Q2, LoRA on a tie
(within 0.005). If none passes Q2, it recommends the one with the smallest drop in gender agreement and
says that the caption path is degraded. An encoder-frozen full fine-tune, if trained, is a candidate
under the same rule; its numbers are always reported, and its weights are released as a third model
only if it is the one recommended. Names: `Irodori-TTS-v4.1-Small-UtterTune-ja-SelfDistill` (LoRA) and
`...-SelfDistill-full` (full fine-tune), MIT.

## Cost (estimates, to be replaced by the pilot's measured rates)

Teacher generation: about 22,548 carriers x takes on one 5090, roughly 8 to 12 hours. Local GPU only;
if the pilot's measured rate puts teacher generation above 24 hours, the author decides on paid GPUs
then. Training: a few hours per model. Evaluation: about an hour per model.

## Amendments

**2026-11-28, before any reported run (the pilot only).**

1. Correction of a count, no change of method. The section-12 carriers are 23,549 rows
   (`teachers_text_v3.jsonl` 4,710 + `teachers_text_v4_new.jsonl` 18,839). The 22,548 written above
   is the number of round-3 Irodori teachers that passed the guard and the reading check on those
   rows (13,901 after the slow-teacher filter). As in round 3, each of the two files is run on its
   own, so row i of a file gets shared voice i mod 2,000 and seed 12,345 + i + 100,000 x take.
2. Settings the table leaves open, as implemented: in the LoRA run the two tag rows belong to the
   pretrained text backbone, so the trainer gives them upstream's backbone rate (AdamW 1e-5, as in
   the full fine-tune), not the adapter's 1e-4. The duration predictor, trained in full beside the
   adapter, holds caption modulation layers that are trained on the no-caption input; Q2's
   speaking rate is where a change of the caption path through it would show.

**2026-12-02, after the runs (pilot, teachers, both trainings, validation, Q1, Q2 all done once).** Measured
numbers are in `irodori_v4/results/`. Nothing in the design body (inputs, rules, N, seeds, grid, pass
criteria) was changed; what differs from the plan is listed here.

1. Cost, measured (replaces the Cost section's estimates). Teachers: 1.10 to 1.92 s per row (the pilot's
   first 1,000 rows 1.92 s, the full run 1.10 s), 7.2 h for all 23,549 rows in one job, against the
   12.6 h extrapolated from the pilot. Training, with activation checkpointing: LoRA 98 min (about
   1.2 s per step, peak reserved GPU memory 7.7 GiB), full fine-tune 124 min (about 1.5 s per step, peak
   reserved 16.5 GiB in the 30-step probe; the job's whole-GPU increment was 17.7 GiB). Validation 82 min
   for both models, Q1 63 min, Q2 35 min. Everything ran on the local RTX 5090 (32 GiB); about 14 h of job time in total.
2. Teachers' source. The released dataset (UtterTune-SelfDistill-data) was read from a local copy; all 33,672
   files of its `SHA256SUMS` matched (including `text/` and `shared_voices/`). Its 42 evaluation voices were
   not used from it: the run uses the round-3 voice file (`EVAL_SPEAKERS_JSON`), whose bytes differ from the
   released `eval_voices/selected_42.json` (different layout; all 42 entries agree in ReazonSpeech file
   name and transcript).
3. Coco-Nut file. The repository's top-level `test.csv` (578 ids, columns `characteristics_prompt_1..5`) is the
   one `synthesize_captions.py` reads; `attribute/test.csv` and `humoresque/test.csv` have other columns.
   The selection rule gives N = 200 (ids 0015 to 2019; 127 name 男性, 73 name 女性).
4. The pilot was run again, and the training configuration gained one line. The first pilot's training stopped
   at step 1 with `CUDA driver error: device not ready` (WSL2). The rerun's 40-step probe then ran out of
   memory at 27.2 GiB allocated (cap 27.5 GiB) at the planned micro-batch of 32, so both training
   configurations now set `gradient_checkpointing: true` (upstream's option: activations are recomputed in
   the backward pass; objective, batch, precision, learning rates and seed are unchanged). It applies to the
   pilot and to both reported trainings; no run without it exists to compare against.
   Tooling added for this: `train_probe.py` (memory cap, peak memory, seconds per step through
   `TRAIN_ENTRY` in `train.sh`), `pilot.sh`, `pilot_checks.py`.
5. Pilot result (never reported as a result). (a) the two tags are one id each (102,400 / 102,401) in 617 of 617
   teacher sentences, on the training path and on the inference path with upstream's rare-token splitter;
   (b) the logged loss falls from 0.984 (mean of the first quarter of logged steps) to 0.882 (last quarter);
   (c) all 24 caption key/value LoRA B matrices are exactly zero after 300 steps; (d) tagged synthesis: the first
   three sentences did not separate the tag from the sentence context (the base read two of them with the tagged
   reading from the plain kanji), so eight sentences whose plain reading differs from the tagged one were added after
   seeing that: the tagged reading is in the transcript for 7 of 8 (the base, plain, 0 of 7 where it differs;
   one case, 一日 as ツイタチ, came out as イタチ). Hearing the clips is left to the author; their locations
   and transcripts are in `results/pilot.json`.
6. Teachers. 22,575 of 23,549 rows were kept (4,521 of 4,710 and 18,054 of 18,839); 974 dropped after five takes
   (all by the reading check, none by length). Takes needed (1 to 5): 21,192 / 932 / 244 / 145 / 62 of the kept.
   The slow-teacher filter kept 15,178 and dropped 7,397 (s per character 10th/50th/90th percentile
   0.174 / 0.205 / 0.275). `gen_teachers.py` gained `--deadline` and `run_all.sh` `TEACHERS_MAX_SECONDS` so that a job
   limit could stop the run cleanly; it was not needed. The filter step runs under the upstream environment's Python.
7. Environment. The Python builds differ from the earlier session's pyenv 3.10.18: both environments use a standalone
   CPython 3.10.18 (uv) with the earlier environments' packages (upstream: torch 2.10.0+cu128; metrics: torch
   2.8.0+cu128). Upstream is at the pinned commit with `upstream.patch` applied.
8. Selection (the round-3 rule, applied as written). LoRA: 4,000 steps (144-item kana CER 0.0993 / 0.0737 / 0.0728 / 0.0651 at
   500 / 1,000 / 2,000 / 4,000; 500 excluded for exhausting the takes on one selection item). Full: 1,000 steps (CER
   0.0721 / 0.0722 / 0.0705 / 0.0689; all four within 0.005 of the best, so a tie broken by UTMOSv2
   2.807 / 2.817 / 2.794 / 2.813). Redraws on the 105 selection items: LoRA 2 / 2 / 1 / 1, full 0 / 0 / 1 / 1.
   The Q1 stage was interrupted once, after its base arms, because the job could not read the checkpoint
   directories; it was continued with the base arms kept (same inputs, seeds, guard), and no number was
   chosen between runs.
9. Q2 outcome. Neither model passes the Q2 rule. Gender agreement (base 0.725): LoRA 0.420, full 0.435, i.e.
   30.5 and 29.0 points below the base against the 5-point limit; kana CER is within the limit (base 0.0003,
   LoRA 0.0003, full 0.0008). For the prompts naming 男性 the agreement is 0.567 (base), 0.087 (LoRA), 0.110 (full);
   mean F0 of the male-prompt clips rises from 172 Hz to 241 and 265 Hz. UTMOSv2 3.08 -> 2.61 / 2.43;
   speaking rate 6.42 -> 6.69 / 6.14 morae per second. Because the full fine-tune fails, the design's
   encoder-frozen third model would be trained; it was not started, since the instruction for this
   run keeps the work at two models and leaves that decision to the author. The LoRA also fails although its
   caption key/value weights are exactly zero in the pilot (c); the cause is not examined here.
10. Investigation of the Q2 result (read-only analyses and one short probe; no training, no change of any
    reported number; files `results/q2_probe.json`, `results/investigation_q2.json`; tooling `probe_q2.sh`,
    `teacher_voice_f0.py`, and `--skip-utmos` in `score_captions.py`).
    - Weights. In the LoRA at 4,000 steps the caption key/value LoRA B matrices are exactly zero. The LoRA does move
      the shared joint attention (wq, wk, wv, wo, gate: 2.6 to 4.4% relative change of the effective weights) and
      the duration predictor (4.5 to 6.1%, its null caption vector 4.5%). In the full fine-tune at 1,000 steps the
      caption-only weights (caption encoder, caption key/value) changed by 0.01 to 0.05%, the rest by 0.1 to 2%.
    - Voices. 99.0% of the 2,000 shared voices have a mean F0 above the Q2 threshold (165 Hz), median 376 Hz; the
      15,178 training rows use 1,743 of them, 98.8% above, median 376 Hz. The 42 evaluation reference voices have a
      median 189 Hz, 62% above. Decoded teachers (240 sampled kept rows): median 356 Hz, 98.3% above 165 Hz. The models'
      Q2 outputs rise: median 186 Hz (base), 269 Hz (LoRA), 323 Hz (full).
    - Probe, Q2's 200 prompts and inputs, base clips of the Q2 run as the pairing: the tag-token base with no
      training gives exactly the base's numbers (gender agreement 0.725, rate 6.42, CER 0.0003, every clip's F0 equal),
      so adding the two tag rows changes nothing by itself; the LoRA at 500 steps already gives gender agreement 0.480
      (-24.5 points, interval -0.315 to -0.175), 7.13 morae per second (+0.71) and CER 0.0000; male-prompt agreement
      0.181, mean F0 of male-prompt clips 217 Hz (base 172 Hz). Whether the shift comes from the high-pitched
      reference voices of every teacher (the voices and the no-caption data are both fixed by this design) or from the
      absence of captions in training, or both, is not separated by these runs.
11. Sensitivity of Q2's gender agreement to the 165 Hz threshold (post hoc, from the stored per-prompt F0; the design's
    rule and the reported numbers are unchanged; `results/q2_threshold_sensitivity.json`). 165 Hz sits low for these
    outputs: the base's male-prompt clips have a median F0 of 160 Hz, so many are counted as female, and the base's
    own agreement is 0.725 at 165 Hz, 0.905 at 200 Hz. The failure does not depend on the threshold: against the base at
    the same threshold, LoRA and full fine-tune lose 17 to 40 points at every threshold from 150 to 220 Hz (30 and 29
    points at 165 Hz; only at 140 Hz, where the base itself agrees on 0.445, is it 5 to 7). Threshold-free, the
    probability that a female-prompt clip has a higher F0 than a male-prompt clip is 0.947 (base), 0.863 (LoRA), 0.830
    (full), 0.933 (LoRA at 500 steps): the ordering is partly kept, so much of the 30 points is the whole F0 range moving
    up (male-prompt median 160 Hz -> 241 / 262 Hz, female 262 -> 324 / 367 Hz), and part is a loss of separation.

**2026-12-02, round 2 (r2), before any r2 teacher or reported run.** A change of design, for the author to
approve before the long runs. Round 1 (all of the above, `results/` outside `results/r2/`, and every
directory of the run except `r2/`) stays as it is and is reported as it is; r2 is a second, separate run.

1. Why. In round 1 neither model passed Q2 (gender agreement 0.420 and 0.435 against the base's 0.725; items 9
   to 11). 99% of the 2,000 shared voices, and so of the teachers, are above 165 Hz, and no teacher had a
   caption. The author chose to remake the teachers with both changes: low-pitched reference voices, and
   caption teachers.
2. Low voices (`make_low_voices.py`). Made the way the shared voices were, by a TTS with no reference audio:
   the frozen base reads one fixed sentence, `それでは、ゆっくり言うね。楽しくて、つい顔がにやけちゃうんだ。もう一度、落ち着いて。`
   (one of the shared voices' anchor sentences; they have no single common sentence, so the calmest one with no
   exclamation was taken), from a Coco-Nut **train** description that names 男性 (each id's first description
   naming exactly one of 男性 / 女性, id order; descriptions whose text also occurs in the test split are left out,
   19 of 5,847; train and test share no id). Seed 40,000 + id, under the degeneracy guard. A candidate is kept when
   its mean F0 over voiced frames (Q2's measure) is below 165 Hz; the first 1,000 kept in id order are the pool.
   Its reference latent is the codec latent of the whole take, as for the shared voices.
3. Set R, reference-voice teachers. All 23,549 rows, each text file on its own as before. Even row i: shared voice
   i mod 2,000 (as in round 1); odd row i: low voice (i // 2) mod 1,000. Seeds, five takes, 0.5 s, the reading check
   and the drop rule are round 1's.
4. Set C, caption teachers. The odd rows (11,774), no reference voice: the base reads the plain carrier from a
   Coco-Nut train description (same selection and test exclusion as item 2, both genders: 3,502 male, 2,326
   female), men and women in turn (odd row i: k = i // 2; male if k is even; description k // 2 of that gender,
   cycled), seed 12,345 + i + 100,000 x take + 1,000,000. Same take, length, reading and drop rules. The manifest
   row carries `caption` and no speaker, so the trainer conditions it on the caption alone: checked on the CPU, the
   pinned dataset gives such a row `has_caption` true and `has_speaker` false (no other utterance is drawn as its
   reference). An odd row thus has two teachers, one per set.
5. The slow-teacher filter, unchanged, over R and C together. Training, unchanged (both configurations, with the
   activation checkpointing of item 4 of the first amendment list above); the configurations already set
   `use_caption_condition: true` with caption dropout 0.1, which now meets captioned rows. The LoRA's caption
   key/value weights now get gradients, so the pilot check (c) "they stay zero" no longer applies to r2.
6. Evaluation, unchanged in inputs, seeds, guard and rules: the checkpoint rule and grid, Q1, and Q2's pass rule
   (165 Hz, N = 200, gender agreement no more than 5 points below the base and kana CER no more than 0.01 above,
   on point estimates). The base arms of validation, Q1 and Q2 are round 1's clips (`val/base`, `q1/base`,
   `q2/base`): their inputs, seeds, guard, code and environment are the same, so they are not made again. Declared
   now as secondary numbers of Q2, reported and never used for the pass: gender agreement at 140, 150, 165, 180,
   190, 200, 210 and 220 Hz with its difference from the base, and the threshold-free AUC (probability that a
   女性-prompt clip has a higher mean F0 than a 男性-prompt clip). If the r2 full fine-tune fails Q2, no
   encoder-frozen model is trained; the author decides.
7. Not changed: the text set, the shared voices and their rows, the tag tokens and tag base, the training
   configurations and steps, the evaluation sets, voices, seeds and guard, every pass and choice rule.
8. Code. `RUN_NAME=r2` makes `run_all.sh` write the teachers, models and model arms under `r2/` with `r2_` logs and
   read the base arms from the run directory; without it the stages are round 1's, except that the Q2 base arm, like
   the validation and Q1 base arms already, is made only when it does not exist. The Coco-Nut selection rule is now
   one function (`coconut_prompts.py`); Q2's 200 prompts are unchanged (checked against round 1's `prompts.json`).
9. Trial (stage A, never reported; `results/r2/pilot.json`, `results/r2/voice_pool.json`; one job, 62 min).
   Low voices: 2,528 male-description candidates tried (none failed the guard), 1,000 kept, 49 min; candidate F0
   10/25/50/75/90th percentiles 133 / 152 / 173 / 208 / 263 Hz, kept 119 / 133 / 147 / 156 / 162 Hz, 8 to 10 s long.
   Mini teachers (teachers_text_v4_new): R rows 0-199 kept 190 of 200 (shared 98, low 92), C odd rows of 0-399 kept
   188 of 200; 1.3 and 1.2 s per row including model loading. Mean F0 of the decoded kept teachers (median, share
   above 165 Hz): shared 375 Hz, 98%; low 153 Hz, 27%; caption 男性 153 Hz, 39%; caption 女性 271 Hz, 100%. The
   slow-teacher filter kept 246 of 378, unevenly: shared 66 of 98, low 45 of 92, caption 男性 66 of 94, caption
   女性 69 of 94 (the low voices speak more slowly; the filter is applied unchanged). Thirty training steps on these:
   1,057 of the 1,920 rows that reached the model carried a caption; LoRA 1.26 s per step, peak reserved 7.1 GiB;
   full fine-tune 1.50 s per step, peak reserved 16.3 GiB.
10. Expected cost on the local GPU. Teachers: about 23,549 + 11,774 rows at 1.1 to 1.2 s, 11 to 12 h (two jobs,
    split by `TEACHERS_MAX_SECONDS`). Training: LoRA about 1.4 h, full fine-tune about 2.1 h. Validation, Q1 and Q2
    without the base arms: about 2 h. In all about 17 h. Extrapolated from the trial and round 1, the training set
    after the filter would be about 21,000 rows (round 1: 15,178): about 7,700 shared-voice, 5,300 low-voice,
    3,900 male-caption and 4,000 female-caption teachers.
11. **2026-12-03, approval and one more rule, before any r2 teacher.** The author approved items 1 to 10 after
    listening to the trial's wavs, except that a 男性-caption teacher at 271 Hz sounded female: in the trial 29% of the
    男性-caption teachers and 5% of the low-voice teachers were above 200 Hz. So a take must also match the voice it
    was asked for: mean F0 (Q2's measure, on the take in memory) at most 200 Hz for a low-voice row (set R, odd rows)
    and for a 男性 caption, above 200 Hz for a 女性 caption; no condition on shared-voice rows. A take that misses is
    redrawn with the next seed, exactly like one that fails the reading check, within the same five takes; a row with
    no take that passes all checks is dropped. 200 Hz lies between the base's Q2 outputs for 男性 prompts (median
    160 Hz) and 女性 prompts (262 Hz). Each kept row records its F0 and how many takes missed on pitch; the
    provenance counts kept rows that needed such a redraw and dropped rows with a pitch miss (`--pitch-split-hz 200`
    in `gen_teachers.py`). Measuring F0 adds about 0.2 s per checked take: teachers about 13 h, the whole of r2 about
    19 h.
12. **2026-12-03, Q2's threshold for r2, before any r2 teacher.** The author moved r2's Q2 pass rule from 165 Hz to
    200 Hz: gender agreement at 200 Hz no more than 5 points below the base, kana CER no more than 0.01 above it, on
    point estimates; N, prompts, seeds and everything else as before. This is decided after seeing round 1's outputs,
    and is recorded as such. Reasons: 165 Hz is badly placed for this model (the base's 男性-prompt clips have a median
    F0 of 160 Hz, so the base itself agrees on 0.725 at 165 Hz and 0.905 at 200 Hz), and the r2 teachers are split at
    200 Hz (item 11), so evaluation and data use one definition. It does not change any verdict seen so far: at 200 Hz
    round 1 still fails (LoRA -38, full -36 points; base 0.905, LoRA 0.525, full 0.545). 165 Hz and the other
    thresholds of item 6, with the AUC, stay as secondary numbers. Round 1's reported pass rule and numbers stay at
    165 Hz; the r2 report puts round 1's 200 Hz numbers beside r2's.
13. **2026-12-04, the r2 run (results in `results/r2/`).** Everything ran once, as items 1 to 12 say; no job was
    resumed except the teachers, which were split at a planned stop (`TEACHERS_MAX_SECONDS`), and nothing was chosen
    again after seeing a result. GPU time: low voices and trial 62 min, teachers 683 + 201 min, LoRA 104 min, full
    fine-tune 132 min, validation 72 min, Q1 73 min, Q2 32 min (about 22.6 h in all). After the author's budget of
    680 min was set (from the second teacher job on), 614 min were used.
    - Teachers: 33,439 kept (R 22,432 of 23,549; C 11,007 of 11,774); 1,780 kept rows needed a redraw for pitch and
      441 dropped rows had a pitch miss among their takes. The slow-teacher filter kept 24,069 (shared 7,417, low
      8,037, 男性 caption 4,363, 女性 caption 4,252). Decoded sample of 1,000 training teachers: 50% above 200 Hz
      (round 1: 99% above 165 Hz); low-voice median 153 Hz, 男性-caption 150 Hz, 女性-caption 264 Hz, shared 361 Hz.
    - Choice: LoRA 4,000 steps (144-item CER 0.0908 / 0.0752 / 0.0714 / 0.0738 at 500 / 1,000 / 2,000 / 4,000; 1,000
      excluded for 3 redraws; 2,000 and 4,000 tied within 0.005, UTMOSv2 2.824 / 2.832). Full: 2,000 steps (CER
      0.0733 / 0.0714 / 0.0651 / 0.0767). Redraws on the 105 selection items: LoRA 0 / 3 / 1 / 2, full 0 / 0 / 2 / 0.
    - Q1 (base arms are round 1's): tag reading accuracy LoRA 0.8401, full 0.8809 (kana 0.9091, no edit 0.5956);
      tag - kana -0.069 [-0.101, -0.039] and -0.028 [-0.061, 0.003]; LoRA - full -0.041 [-0.073, -0.010], p = 0.019.
      Tag-arm redraws: LoRA 2, full 1, none exhausted.
    - Q2 at 200 Hz: base 0.905, LoRA 0.870 (-3.5 points, interval -8.5 to +1.5), full 0.855 (-5.0 points, interval
      -10.5 to +0.5); kana CER 0.0003 / 0.0003 / 0.0002. Both pass by the rule; the full fine-tune sits exactly on
      the 5-point limit (0.855 >= 0.905 - 0.05). Secondary: at 165 Hz LoRA 0.710 and full 0.685 against the base's
      0.725 (-1.5 and -4.0 points); AUC base 0.947, LoRA 0.956, full 0.992. UTMOSv2 3.08 -> 2.74 / 2.65; speaking
      rate 6.42 -> 6.75 / 6.29 morae per second.
