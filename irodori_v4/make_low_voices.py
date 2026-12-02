#!/usr/bin/env python3
"""Round 2: a pool of low-pitched reference voices for the teachers (DESIGN.md amendment of round 2).

The 2,000 shared voices are almost all high (99% above Q2's 165 Hz). These are made the same way the
shared voices were, by a TTS with no reference audio: the frozen base reads ANCHOR_SENTENCE (one of
the shared voices' anchor sentences) from a Coco-Nut train description that names 男性
(coconut_prompts.training_prompts, id order), seed SEED_BASE + int(id), under the degeneracy guard.
A candidate is kept if its mean F0 over voiced frames (scoring.mean_f0, Q2's measure) is below
F0_LIMIT_HZ and the guard found a valid take; the first MAX_VOICES kept in id order are the pool.

    python make_low_voices.py --coconut-train train.csv --coconut-test test.csv --out-dir OUT

Writes OUT/wav/<id>.wav and OUT/latents/<id>.pt (codec latent of the whole take, as the shared
voices' latents are) for every candidate, OUT/candidates.jsonl (one row per candidate tried) and
OUT/voice_pool.json (the rule, the kept voices in order with their latent paths, F0 summaries).
Candidates already in candidates.jsonl are not tried again, so an interrupted run continues.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from coconut_prompts import training_prompts
from gen_teachers import read_jsonl
from synthesis import TagTTS, kana_whisper_transcriber

ANCHOR_SENTENCE = "それでは、ゆっくり言うね。楽しくて、つい顔がにやけちゃうんだ。もう一度、落ち着いて。"
SEED_BASE = 40000
F0_LIMIT_HZ = 165.0
MAX_VOICES = 1000
CHUNK = 32  # candidates synthesized while the previous chunk's F0 is measured on the CPU


def f0_of(path: str) -> float:
    from scoring import mean_f0

    return mean_f0(path)


def quantiles(values: list[float]) -> list[float]:
    v = np.asarray([x for x in values if np.isfinite(x)])
    return [round(float(np.percentile(v, p)), 1) for p in (10, 25, 50, 75, 90)] if v.size else []


def main() -> None:
    from degenerate import synth_valid  # on the path once synthesis is imported

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--coconut-train", type=Path, required=True)
    parser.add_argument("--coconut-test", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    for sub in ("wav", "latents"):
        (args.out_dir / sub).mkdir(parents=True, exist_ok=True)
    candidates_path = args.out_dir / "candidates.jsonl"
    done = read_jsonl(candidates_path)
    tried = {c["id"] for c in done}
    male = [p for p in training_prompts(args.coconut_train, args.coconut_test) if p["gender"] == "male"]

    def kept_count(rows: list[dict]) -> int:
        return sum(r["kept"] for r in rows)

    todo = [p for p in male if p["id"] not in tried]
    if kept_count(done) < MAX_VOICES and todo:
        tts = TagTTS(None, watermark=False)
        codec, asr = tts.runtime.codec, kana_whisper_transcriber()
        workers = max(1, int(os.environ.get("OMP_NUM_THREADS", "4")) - 1)
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool, \
                candidates_path.open("a", encoding="utf-8") as out:
            pending: list[tuple[dict, object]] = []

            def settle() -> None:
                # Written in id order, so the pool is the first MAX_VOICES kept in id order.
                for record, future in pending:
                    record["f0_hz"] = round(float(future.result()), 2)
                    record["kept"] = bool(record["valid"] and np.isfinite(record["f0_hz"]) and record["f0_hz"] < F0_LIMIT_HZ)
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    done.append(record)
                out.flush()
                pending.clear()

            for start in range(0, len(todo), CHUNK):
                if kept_count(done) >= MAX_VOICES:
                    break
                batch = []
                for p in todo[start:start + CHUNK]:
                    seed = SEED_BASE + int(p["id"])
                    audio, sr, info = synth_valid(lambda s: tts.synthesize(ANCHOR_SENTENCE, seed=s, caption=p["caption"]), seed, asr=asr)
                    wav, latent_path = args.out_dir / "wav" / f"{p['id']}.wav", args.out_dir / "latents" / f"{p['id']}.pt"
                    sf.write(wav, audio, sr)
                    with torch.inference_mode():
                        waveform = torch.from_numpy(audio).view(1, 1, -1).to(codec.device)
                        torch.save(codec.encode_waveform(waveform, sr)[0].detach().cpu().contiguous(), latent_path)
                    record = {**p, "seed": seed, "takes": info["takes"], "valid": info["final_reason"] is None,
                              "seconds": round(len(audio) / sr, 2), "wav": str(wav), "latent_path": str(latent_path)}
                    batch.append((record, pool.submit(f0_of, str(wav))))
                settle()
                pending.extend(batch)
                print(f"[low voices] tried {len(done) + len(pending)}, kept {kept_count(done)}", flush=True)
            settle()

    kept = [r for r in done if r["kept"]][:MAX_VOICES]
    pool_summary = {
        "rule": f"base, no reference, Coco-Nut train description naming 男性 (id order, test texts excluded); "
                f"seed {SEED_BASE} + id, degeneracy guard; kept if mean F0 < {F0_LIMIT_HZ} Hz; first {MAX_VOICES} kept",
        "anchor_sentence": ANCHOR_SENTENCE,
        "male_prompts_available": len(male),
        "candidates_tried": len(done),
        "candidates_invalid_after_guard": sum(not r["valid"] for r in done),
        "kept": len(kept),
        "candidate_f0_hz_q10_25_50_75_90": quantiles([r["f0_hz"] for r in done]),
        "kept_f0_hz_q10_25_50_75_90": quantiles([r["f0_hz"] for r in kept]),
        "kept_seconds_q10_50_90": [quantiles([r["seconds"] for r in kept])[i] for i in (0, 2, 4)] if kept else [],
        "voices": [{"name": f"low_{n:04d}", "id": r["id"], "caption": r["caption"], "f0_hz": r["f0_hz"],
                    "latent_path": r["latent_path"], "wav": r["wav"]} for n, r in enumerate(kept)],
    }
    (args.out_dir / "voice_pool.json").write_text(json.dumps(pool_summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[low voices] DONE kept {len(kept)} of {len(done)} tried", flush=True)


if __name__ == "__main__":
    main()
