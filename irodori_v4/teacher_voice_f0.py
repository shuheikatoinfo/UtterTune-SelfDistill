#!/usr/bin/env python3
"""Mean F0 of the audio behind teacher latents (decoded with the codec), with the voice each was made for.

    python teacher_voice_f0.py --manifest teachers_filtered.jsonl --n 240 --out teacher_f0.json [--wav-dir DIR]

Answers whether the kept teachers keep the pitch of their reference voices: the rows are a seeded
sample of the manifest. Writes, per sampled row, the shared voice (speaker_id), the take number and
the mean F0 (Hz, voiced frames; the Q2 scorer's measure) of the decoded teacher; a caption teacher
(round 2) has no speaker and is recorded with its caption's gender instead.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import tempfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

SAMPLE_SEED = 0


def f0_of(path: str) -> float:
    from scoring import mean_f0

    return mean_f0(path)


def main() -> None:
    import soundfile as sf
    import torch
    from synthesis import TagTTS

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--n", type=int, default=240)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--wav-dir", type=Path, default=None, help="keep the decoded teachers here (for listening)")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.manifest.open(encoding="utf-8") if line.strip()]
    rows = random.Random(SAMPLE_SEED).sample(rows, min(args.n, len(rows)))
    codec = TagTTS(None, watermark=False).runtime.codec
    tmp = args.wav_dir or Path(tempfile.mkdtemp())
    tmp.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, row in enumerate(rows):
        latent = torch.load(row["latent_path"], map_location="cpu")
        with torch.inference_mode():
            audio = codec.decode_latent(latent.unsqueeze(0))[0, 0].float().cpu().numpy()
        # Row numbers restart in each text file, so the sample position keeps the names apart.
        paths.append(str(tmp / f"{k:04d}_row{row['row']}_{'caption' if 'caption' in row else row['speaker_id'].split(':')[0]}.wav"))
        sf.write(paths[-1], audio, codec.sample_rate)
    del codec
    with ProcessPoolExecutor(max_workers=int(os.environ.get("OMP_NUM_THREADS", "4")), mp_context=get_context("spawn")) as pool:
        f0 = list(pool.map(f0_of, paths, chunksize=4))
    args.out.write_text(json.dumps(
        [{"row": r["row"], "speaker_id": r.get("speaker_id"), "caption_gender": r.get("caption_gender"),
          "take": r["take"], "teacher_f0_hz": round(x, 2)} for r, x in zip(rows, f0)],
        indent=1), encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
