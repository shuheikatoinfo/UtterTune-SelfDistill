#!/usr/bin/env python3
"""Synthesize one evaluation item set with Irodori-TTS-v4.1-Small, under the degeneracy guard.

    TEST_DIR=D TEST_SET=S ITEM_SPK_JSON=A ITEM_SPK_CELL=C EVAL_SPEAKERS_JSON=V \
        python synthesize_items.py --arms ours --model MODEL --out O

The same item sets, voices, seeds and guard as the round-3 Irodori runs (irodori/run_blockB1.py);
the environment variables are the ones scripts/eval/measure_reading_all.py reads, so a run and its
measurement name the same items. Arms, each reading its own line file D/test_<S>_<kind>.txt:
    noedit  base release, plain text   (kind "vanilla")
    kana    base release, kana reading (kind "yomi")
    ours    --model (LoRA adapter directory or full checkpoint), tagged text (kind "lora"),
            "/" phrase marks removed
Item i is read by voice A["cells"][C][str(i)][0] of V["selected"], with seed 5000 + i; a degenerate
take is redrawn with the seed bumped by 1000 (scripts/eval/degenerate.py, up to six takes).

Writes O/<arm>/<i:02d>.wav, O/guard_takes.json (one record per item and arm, merged with earlier
runs: idx, arm, takes, rejected, final_reason, hyp) and O/run.json (inputs and settings).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import soundfile as sf

from synthesis import TagTTS, kana_whisper_transcriber

SEED_BASE = 5000
LINE_FILE_KIND = {"noedit": "vanilla", "kana": "yomi", "ours": "lora"}


def read_lines(path: Path) -> list[str]:
    return [line.rstrip("\n") for line in path.open(encoding="utf-8") if line.strip()]


def item_reference_wavs(n_items: int) -> list[str]:
    """Reference wav per item from the voice assignment; every item must have one."""
    cell = json.load(open(os.environ["ITEM_SPK_JSON"]))["cells"][os.environ["ITEM_SPK_CELL"]]
    voices = json.load(open(os.environ["EVAL_SPEAKERS_JSON"]))["selected"]
    missing = [i for i in range(n_items) if str(i) not in cell]
    if missing:
        raise ValueError(f"no voice assigned to items {missing[:10]}")
    return [voices[cell[str(i)][0]]["wav"] for i in range(n_items)]


def model_digest(model: Path) -> str:
    """SHA-256 (first 16 hex) of the weights file, or of the adapter weights of an adapter directory."""
    path = model / "adapter_model.safetensors" if model.is_dir() else model
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


def main() -> None:
    from degenerate import MAX_TAKES, save_guard_record, synth_valid  # on the path once synthesis is imported

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--arms", nargs="+", required=True, help="noedit, kana, ours")
    parser.add_argument("--model", type=Path, help="LoRA adapter directory or full checkpoint for the ours arm")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    unknown = sorted(set(args.arms) - set(LINE_FILE_KIND))
    if unknown:
        parser.error(f"unknown arms {unknown}; choose from {sorted(LINE_FILE_KIND)}")
    if "ours" in args.arms and args.model is None:
        parser.error("--arms ours needs --model")

    test_dir, test_set = Path(os.environ["TEST_DIR"]), os.environ["TEST_SET"]
    texts = {a: read_lines(test_dir / f"test_{test_set}_{LINE_FILE_KIND[a]}.txt") for a in args.arms}
    if "ours" in texts:
        # Reviewed readings may mark a phrase boundary with "/" (ガ'ク/カンセツショー); the tag
        # notation the model was trained on has none, and round 3 removed it the same way.
        texts["ours"] = [line.replace("/", "") for line in texts["ours"]]
    n_items = len(next(iter(texts.values())))
    if any(len(t) != n_items for t in texts.values()):
        raise ValueError(f"line files differ in length: { {a: len(t) for a, t in texts.items()} }")
    ref_wavs = item_reference_wavs(n_items)

    asr = kana_whisper_transcriber()
    records, arm_meta = [], {}
    for arm in args.arms:
        model = args.model if arm == "ours" else None
        tts = TagTTS(model, watermark=False)
        (args.out / arm).mkdir(parents=True, exist_ok=True)
        for i, text in enumerate(texts[arm]):
            audio, sr, info = synth_valid(
                lambda seed: tts.synthesize(text, seed=seed, ref_wav=ref_wavs[i]), SEED_BASE + i, asr=asr
            )
            sf.write(args.out / arm / f"{i:02d}.wav", audio, sr)
            records.append({"idx": i, "arm": arm, **info})
            note = f" guard: {info['takes']} takes {info['rejected']}" if info["takes"] > 1 else ""
            print(f"  [{arm}] {i:02d}/{n_items} {len(audio) / sr:.2f}s{note}", flush=True)
        arm_meta[arm] = {
            "model": tts.model,
            "model_sha256_16": model_digest(model) if model else None,
            "texts": texts[arm],
        }
        del tts

    save_guard_record(args.out / "guard_takes.json", records)
    run_path = args.out / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8")) if run_path.exists() else {"arm_meta": {}}
    run.update({
        "test_set": test_set, "n": n_items, "seed_base": SEED_BASE, "max_takes": MAX_TAKES,
        "sampling": "upstream defaults: 40 steps, cfg text 3.0, speaker 5.0; fp32; no watermark",
        "reference_wavs": ref_wavs,
    })
    run["arm_meta"].update(arm_meta)
    run_path.write_text(json.dumps(run, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"DONE -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
