#!/usr/bin/env python3
"""Q2 of DESIGN.md: synthesize one fixed sentence from Coco-Nut voice descriptions alone (no reference).

    python synthesize_captions.py --coconut-test COCO_NUT/test.csv --label base|lora|full [--model MODEL] --out O

Prompts: for each id of the Coco-Nut test split in id order, the first of its five descriptions that
names exactly one of 男性 / 女性 (as substrings); ids with none are skipped; the first 200 such ids.
Each prompt k reads NEUTRAL_SENTENCE with seed 7000 + k under the degeneracy guard (redraws counted,
as in every other arm). Every model gets identical inputs.

Writes O/prompts.json (the selected prompts and the gender each names), O/<label>/<k:03d>.wav and
O/<label>/guard_takes.json. Scoring: score_captions.py.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import soundfile as sf

from synthesis import TagTTS, kana_whisper_transcriber

NEUTRAL_SENTENCE = "今日は天気が良かったので、近くの公園まで散歩に行きました。"
N_PROMPTS = 200
SEED_BASE = 7000
GENDER_WORDS = {"男性": "male", "女性": "female"}


def select_prompts(test_csv: Path) -> list[dict]:
    with test_csv.open(encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["id"])
    selected = []
    for row in rows:
        for slot in range(1, 6):
            text = row[f"characteristics_prompt_{slot}"]
            named = [g for word, g in GENDER_WORDS.items() if word in text]
            if len(named) == 1:
                selected.append({"k": len(selected), "id": row["id"], "slot": slot, "caption": text, "gender": named[0]})
                break
        if len(selected) == N_PROMPTS:
            return selected
    raise ValueError(f"only {len(selected)} prompts qualify in {test_csv}")


def main() -> None:
    from degenerate import save_guard_record, synth_valid  # on the path once synthesis is imported

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--coconut-test", type=Path, required=True, help="test.csv of the Coco-Nut repository")
    parser.add_argument("--label", required=True, help="output subdirectory: base, lora, full, ...")
    parser.add_argument("--model", type=Path, help="LoRA adapter directory or full checkpoint; omit for the base release")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    prompts = select_prompts(args.coconut_test)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "prompts.json").write_text(
        json.dumps({"sentence": NEUTRAL_SENTENCE, "seed_base": SEED_BASE, "prompts": prompts}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    out_dir = args.out / args.label
    out_dir.mkdir(exist_ok=True)
    tts = TagTTS(args.model, watermark=False)
    asr = kana_whisper_transcriber()
    records = []
    for p in prompts:
        audio, sr, info = synth_valid(
            lambda seed: tts.synthesize(NEUTRAL_SENTENCE, seed=seed, caption=p["caption"]), SEED_BASE + p["k"], asr=asr
        )
        sf.write(out_dir / f"{p['k']:03d}.wav", audio, sr)
        records.append({"idx": p["k"], "arm": args.label, **info})
        print(f"  [{args.label}] {p['k']:03d} {p['gender']} {len(audio) / sr:.2f}s takes {info['takes']}", flush=True)
    save_guard_record(out_dir / "guard_takes.json", records)
    (out_dir / "model.txt").write_text(tts.model + "\n", encoding="utf-8")
    print(f"DONE -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
