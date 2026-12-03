"""Clip-level measurements for the Irodori-TTS-v4.1-Small evaluation (run in scripts/eval/.venv_metrics).

* `sentence_cer(hyp, text)`: kana character error rate of a kana-whisper transcript against the
  pyopenjtalk reading of the sentence, by the formula of scripts/eval/round3_choose.py (katakana
  only, ヂ/ヅ/ヴ folded, Levenshtein over reference length, capped at 1).
* `utmos_seeded(files)`: UTMOSv2 per clip, averaged over three fixed seeds. UTMOSv2 scores random
  crops, so one pass moves with the global RNG; three seeds make a mean that a re-run reproduces.
* `mean_f0(path)`: mean F0 (Hz) over voiced frames (librosa pYIN, 60 to 500 Hz).
* `speaking_rate(path, text)`: morae of the sentence per second of the clip with leading and
  trailing silence (40 dB below peak) trimmed.
"""
from __future__ import annotations

import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "eval"))

UTMOS_SEEDS = (0, 1, 2)
_FOLD = str.maketrans({"ヂ": "ジ", "ヅ": "ズ", "ヴ": "ブ"})
_SMALL_KANA = set("ャュョァィゥェォヮ")


def kana_norm(s: str | None) -> str:
    return re.sub(r"[^ァ-ヶー]", "", s or "").translate(_FOLD)


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def kana_reference(text: str) -> str:
    import pyopenjtalk

    return kana_norm(pyopenjtalk.g2p(text, kana=True))


def sentence_cer(hyp: str | None, text: str) -> float:
    ref = kana_reference(text)
    return min(1.0, levenshtein(kana_norm(hyp), ref) / max(1, len(ref)))


def mora_count(text: str) -> int:
    return sum(c not in _SMALL_KANA for c in kana_reference(text))


def utmos_seeded(files: list[str]) -> np.ndarray:
    """UTMOSv2 of each file, shape (len(files), 3): one column per seed of UTMOS_SEEDS."""
    import random

    import torch

    torch.backends.cudnn.enabled = False  # this box's cuDNN fails on some UTMOSv2 conv shapes
    from eval_metrics import utmos

    columns = []
    for seed in UTMOS_SEEDS:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        columns.append(utmos(list(files)))
    return np.array(columns, dtype=float).T


def mean_f0(path: str) -> float:
    import librosa

    audio, sr = librosa.load(path, sr=16000)
    return mean_f0_of_audio(audio, sr)


def mean_f0_of_audio(audio: np.ndarray, sr: int) -> float:
    """mean_f0 of audio in memory: resampled to 16 kHz as librosa.load does for a file."""
    import librosa

    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if int(sr) != 16000:
        audio = librosa.resample(audio, orig_sr=int(sr), target_sr=16000)
        sr = 16000
    f0, voiced, _ = librosa.pyin(audio, fmin=60.0, fmax=500.0, sr=sr, frame_length=1024)
    f0 = f0[voiced & np.isfinite(f0)]
    return float(f0.mean()) if f0.size else float("nan")


def speaking_rate(path: str, text: str) -> float:
    import librosa

    audio, sr = librosa.load(path, sr=16000)
    trimmed, _ = librosa.effects.trim(audio, top_db=40)
    seconds = trimmed.size / sr
    return mora_count(text) / seconds if seconds > 0 else float("nan")
