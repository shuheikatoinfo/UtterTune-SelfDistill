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
