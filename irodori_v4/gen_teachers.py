#!/usr/bin/env python3
"""Self-distilled teachers for Irodori-TTS-v4.1-Small, by the rule of the paper's round 3.

The frozen base reads the PLAIN kanji carrier with no caption, in the voice of one of the released
2,000 shared voices (cycled over the rows of the text file, row i -> voice i mod 2,000). A take is
kept if it lasts at least 0.5 s AND the ASR of record hears the target reading
(scripts/teachers/reading_check.py); otherwise the seed is bumped, up to five takes; a carrier with
no passing take is dropped and logged. The kept take's codec latent is the teacher for the tagged
sentence. The slow-teacher filter is a separate step (scripts/eval/round3_filter_teachers.py).
Same seeds as round 3: seed + row + 100,000 x take. Watermark off: it would be learned.

    python gen_teachers.py --text TEXT.jsonl --voices VOICE_LATENT_DIR --out-dir OUT [--rows 0:1000]

Writes OUT/latents/<row>.pt, OUT/teachers.jsonl (manifest rows for the upstream trainer, plus
`ref_latent_path`, the voice's reference latent, which the patched dataset conditions on),
OUT/dropped.jsonl, and OUT/provenance.json (counts, takes histogram). Rows already in the manifest
or the drop log are skipped, so an interrupted run continues where it stopped. With --deadline
(unix time) a run stops after the row it is on once the deadline has passed, and exits with 75
(EX_TEMPFAIL): the command is run again to continue, for a job whose time limit is shorter than
the whole generation.

Round 2 (DESIGN.md amendment of round 2) adds two plans; with neither option the run is round 1's.
  --low-voices POOL.json   reference-voice teachers (set R): even rows keep shared voice i mod 2,000,
                           odd rows take low voice (i // 2) mod L of the pool (make_low_voices.py).
  --captions TRAIN.csv --captions-exclude TEST.csv
                           caption teachers (set C): only the odd rows, no reference voice, the base
                           reads the carrier from a Coco-Nut train description, men and women in turn
                           (odd row i: k = i // 2, gender male if k is even, description k // 2 of that
                           gender cycled), seed 12,345 + i + 100,000 x take + 1,000,000. The manifest
                           row has `caption` and no speaker, so the trainer conditions on the caption
                           alone (no other utterance is drawn as its reference).
  --pitch-split-hz F       a take must also match the voice it was asked for: mean F0 (scoring.mean_f0,
                           Q2's measure) at most F for a low voice or a 男性 caption, above F for a 女性
                           caption (no condition on shared voices); a take that misses is redrawn like one
                           that fails the reading check. Round 2 uses 200 Hz.
Everything else (takes, length, reading check, drop) is round 1's rule.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts" / "teachers"))

from coconut_prompts import training_prompts
from reading_check import Checker
from scoring import mean_f0_of_audio
from synthesis import TagTTS

MIN_SECONDS = 0.5
MAX_TAKES = 5
SEED = 12345
NUM_VOICES = 2000
CAPTION_SEED_OFFSET = 1_000_000


def read_jsonl(path: Path) -> list[dict]:
    """The rows of a JSONL file; a last line cut short by a killed run is dropped from the file, so the
    run that resumes neither fails on it nor counts the row as done."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").split("\n")
    rows = []
    for number, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if number < len(lines) - 1 and any(rest.strip() for rest in lines[number + 1:]):
                raise
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return rows


def caption_for_row(i: int, by_gender: dict[str, list[dict]]) -> dict:
    """Odd row i's description: men and women in turn, each gender's list cycled."""
    k = i // 2
    prompts = by_gender["male" if k % 2 == 0 else "female"]
    return prompts[(k // 2) % len(prompts)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--text", type=Path, required=True, help="text-set JSONL (word, reading, plain, phon)")
    parser.add_argument("--voices", type=Path, required=True, help="directory of the shared voices' bank_spk_*.pt latents")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--rows", default=None, help="start:stop:step slice of the text rows (default: all)")
    parser.add_argument("--deadline", type=float, default=None, help="unix time after which to stop at a row boundary")
    parser.add_argument("--low-voices", type=Path, default=None, help="voice_pool.json of make_low_voices.py (set R)")
    parser.add_argument("--captions", type=Path, default=None, help="Coco-Nut train.csv: caption teachers on odd rows (set C)")
    parser.add_argument("--captions-exclude", type=Path, default=None, help="Coco-Nut test.csv, whose texts are left out")
    parser.add_argument("--pitch-split-hz", type=float, default=None,
                        help="redraw a low-voice or 男性-caption take above this mean F0, a 女性-caption take at or below it")
    args = parser.parse_args()
    if args.low_voices and args.captions:
        parser.error("--low-voices and --captions make different teacher sets; run them separately")
    if bool(args.captions) != bool(args.captions_exclude):
        parser.error("--captions needs --captions-exclude (the Q2 prompts must stay unseen)")

    voices = sorted(args.voices.glob("bank_spk_*.pt"))[:NUM_VOICES]
    if len(voices) != NUM_VOICES:
        raise SystemExit(f"need {NUM_VOICES} voice latents under {args.voices}, found {len(voices)}")
    rows = read_jsonl(args.text)
    selected = range(len(rows))
    if args.rows:
        selected = selected[slice(*(int(x) if x else None for x in args.rows.split(":")))]
    low_voices: list[Path] = []
    if args.low_voices:
        low_voices = [Path(v["latent_path"]) for v in json.loads(args.low_voices.read_text(encoding="utf-8"))["voices"]]
        if not low_voices:
            raise SystemExit(f"no voices in {args.low_voices}")
    by_gender: dict[str, list[dict]] = {}
    if args.captions:
        selected = [i for i in selected if i % 2 == 1]
        for p in training_prompts(args.captions, args.captions_exclude):
            by_gender.setdefault(p["gender"], []).append(p)

    latent_dir = args.out_dir / "latents"
    latent_dir.mkdir(parents=True, exist_ok=True)
    manifest_path, dropped_path = args.out_dir / "teachers.jsonl", args.out_dir / "dropped.jsonl"
    done = {r["row"] for r in read_jsonl(manifest_path)} | {r["row"] for r in read_jsonl(dropped_path)}
    todo = [i for i in selected if i not in done]
    print(f"[teachers] {len(selected)} rows selected, {len(selected) - len(todo)} already done", flush=True)

    tts = TagTTS(None, watermark=False)
    codec = tts.runtime.codec
    checker = Checker(device=0)
    t0 = time.time()
    stopped_early = False
    with manifest_path.open("a", encoding="utf-8") as manifest, dropped_path.open("a", encoding="utf-8") as dropped:
        for n, i in enumerate(todo):
            if args.deadline is not None and time.time() > args.deadline:
                stopped_early = True
                break
            row = rows[i]
            if by_gender:
                prompt, voice, seed0 = caption_for_row(i, by_gender), None, SEED + i + CAPTION_SEED_OFFSET
                condition = {"caption": prompt["caption"]}
            else:
                prompt, seed0 = None, SEED + i
                voice = low_voices[(i // 2) % len(low_voices)] if low_voices and i % 2 == 1 else voices[i % NUM_VOICES]
                condition = {"ref_latent": voice}
            # Which side of the pitch split the take must fall on; None: no pitch condition.
            want_low = None
            if args.pitch_split_hz is not None:
                if prompt is not None:
                    want_low = prompt["gender"] == "male"
                elif voice in low_voices:
                    want_low = True
            fails = []
            for take in range(MAX_TAKES):
                audio, sr = tts.synthesize(row["plain"], seed=seed0 + 100000 * take, **condition)
                long_enough = audio.size >= int(MIN_SECONDS * sr)
                heard, hyp = checker.heard(audio, sr, row["reading"]) if long_enough else (False, "")
                f0 = None
                if long_enough and heard and want_low is not None:
                    # A take with no voiced frame (NaN) is on neither side and is redrawn.
                    f0 = mean_f0_of_audio(audio, sr)
                    pitch_ok = f0 <= args.pitch_split_hz if want_low else f0 > args.pitch_split_hz
                else:
                    pitch_ok = True
                if long_enough and heard and pitch_ok:
                    break
                fails.append({"take": take, "long_enough": long_enough, "hyp": hyp,
                              **({"f0_hz": round(float(f0), 2)} if f0 is not None else {})})
            else:
                dropped.write(json.dumps({"row": i, "word": row["word"], "plain": row["plain"], "fails": fails}, ensure_ascii=False) + "\n")
                dropped.flush()
                continue
            with torch.inference_mode():
                waveform = torch.from_numpy(audio).view(1, 1, -1).to(codec.device)
                latent = codec.encode_waveform(waveform, sr)[0].detach().cpu().contiguous()
            latent_path = latent_dir / f"{i:07d}.pt"
            torch.save(latent, latent_path)
            if voice is None:
                condition_fields = {"caption": prompt["caption"], "caption_gender": prompt["gender"],
                                    "caption_source": f"coconut-train:{prompt['id']}:{prompt['slot']}"}
            else:
                kind = "low" if voice in low_voices else "shared"
                condition_fields = {"speaker_id": f"{kind}:{voice.stem}", "ref_latent_path": str(voice.resolve())}
            manifest.write(json.dumps({
                "row": i, "text": row["phon"], "latent_path": str(latent_path.resolve()),
                "num_frames": int(latent.shape[0]), **condition_fields, "original_text": row["plain"],
                "target_surface": row["word"], "reading_accented": row["reading"], "take": take, "hyp": hyp,
                **({"f0_hz": round(float(f0), 2), "takes_off_pitch": sum("f0_hz" in f for f in fails)} if f0 is not None else {}),
            }, ensure_ascii=False) + "\n")
            manifest.flush()
            if n % 50 == 0:
                rate = (time.time() - t0) / (n + 1)
                print(f"[teachers] {n + 1}/{len(todo)}  {rate:.2f} s/row  eta {rate * (len(todo) - n - 1) / 3600:.1f} h", flush=True)

    kept, drops = read_jsonl(manifest_path), read_jsonl(dropped_path)
    earlier = args.out_dir / "provenance.json"
    seconds_before = json.loads(earlier.read_text(encoding="utf-8")).get("seconds_total", 0) if earlier.exists() else 0
    provenance = {
        "rule": "first take of at most 5 that lasts >= 0.5 s and in which kana-whisper hears the target reading; "
                + ("odd rows only; no reference; Coco-Nut train caption, men and women in turn; "
                   "seed 12345 + row + 100000 x take + 1000000" if by_gender else
                   ("voice = shared voice (row mod 2000) on even rows, low voice ((row // 2) mod L) on odd rows"
                    if low_voices else "voice = shared voice (row mod 2000)")
                   + "; seed 12345 + row + 100000 x take; no caption")
                + (f"; low-voice and 男性-caption takes need mean F0 <= {args.pitch_split_hz:g} Hz, "
                   f"女性-caption takes > {args.pitch_split_hz:g} Hz" if args.pitch_split_hz is not None else "")
                + "; no watermark",
        "kept_after_pitch_redraw": sum(r.get("takes_off_pitch", 0) > 0 for r in kept),
        "dropped_with_a_pitch_miss": sum(any("f0_hz" in f for f in r.get("fails", [])) for r in drops),
        "condition_counts": dict(Counter(r["speaker_id"].split(":")[0] if "speaker_id" in r else "caption" for r in kept)),
        "low_voices": len(low_voices),
        "text": args.text.name, "rows": args.rows or "all", "kept": len(kept), "dropped": len(drops),
        "takes_hist": dict(sorted(Counter(str(r["take"] + 1) for r in kept).items())),
        "voices": NUM_VOICES, "seconds_this_run": round(time.time() - t0),
        "seconds_total": seconds_before + round(time.time() - t0),
        "complete": not stopped_early,
    }
    (args.out_dir / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[teachers] {'STOPPED at the deadline' if stopped_early else 'DONE'} {provenance}", flush=True)
    if stopped_early:
        sys.exit(75)


if __name__ == "__main__":
    main()
