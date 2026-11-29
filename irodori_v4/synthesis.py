#!/usr/bin/env python3
"""Synthesize with Irodori-TTS-v4.1-Small or a pronunciation-tag model trained from it.

Library: `TagTTS(model)` then `.synthesize(text, seed=..., ref_wav=... | ref_latent=..., caption=...)`.
CLI, one utterance:
    python synthesis.py --text "...<PHON_START>カラ'イ<PHON_END>..." --ref-wav REF.wav \
        [--model MODEL] [--seed 0] [--guard] --out OUT.wav

MODEL is one of
  * nothing: the pinned base release;
  * a LoRA adapter directory (adapter_config.json): applied to the tag-token base, which is built
    once from the pinned base into the user cache (prepare_tag_model.py; deterministic);
  * a full checkpoint (.safetensors, or a trainer .pt) with the tag tokenizer in `tokenizer/` next
    to it or one directory up, the layout the upstream runtime reads.

Sampling is upstream's default for this model: 40 steps, CFG text 3 / caption 3 / speaker 5, length
from the duration predictor, fp32. --guard runs this repository's degeneracy guard
(scripts/eval/degenerate.py): a degenerate take is redrawn with a bumped seed, first valid take kept.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
# The pinned upstream checkout (setup.sh) and this repository's evaluation helpers.
sys.path[:0] = [str(HERE / "upstream"), str(HERE.parent / "scripts" / "eval")]

from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest
from irodori_tts.lora import is_lora_adapter_dir

from prepare_tag_model import BASE_REPO, BASE_REVISION, build_tag_tokenizer, build_tag_weights, download_base

KANA_WHISPER = "sbintuitions/kana-whisper"


def base_weights_path() -> Path:
    return Path(hf_hub_download(BASE_REPO, "model.safetensors", revision=BASE_REVISION))


def tag_base_dir() -> Path:
    """The tag-token base a LoRA adapter applies to, built once into the user cache."""
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    path = cache / "irodori-v4.1-pron-tags" / f"base-{BASE_REVISION[:12]}"
    if not (path / "model.safetensors").exists():
        weights, tokenizer_dir = download_base()
        path.mkdir(parents=True, exist_ok=True)
        build_tag_tokenizer(tokenizer_dir, path / "tokenizer")
        partial = path / "model.safetensors.partial"
        build_tag_weights(weights, partial)
        partial.rename(path / "model.safetensors")
    return path


class TagTTS:
    """One loaded model: the base, the tag-token base with a LoRA adapter, or a full checkpoint."""

    def __init__(self, model: str | Path | None = None, *, watermark: bool = True, device: str = "cuda"):
        """watermark=False skips upstream's SilentCipher watermark (teachers and evaluation run
        without it: a watermark in a teacher would be trained into the model)."""
        self.lora_adapter: str | None = None
        if model is None:
            checkpoint = base_weights_path()
        elif is_lora_adapter_dir(model):
            checkpoint = tag_base_dir() / "model.safetensors"
            self.lora_adapter = str(Path(model).resolve())
        else:
            checkpoint = Path(model)
        self.model = str(model) if model is not None else "base release"
        self.runtime = InferenceRuntime.from_key(
            RuntimeKey(checkpoint=str(checkpoint), model_device=device, codec_device=device)
        )
        if not watermark:
            self.runtime.watermarker.model = None

    def synthesize(
        self,
        text: str,
        *,
        seed: int,
        ref_wav: str | Path | None = None,
        ref_latent: str | Path | None = None,
        caption: str | None = None,
    ) -> tuple[np.ndarray, int]:
        """One take at the upstream sampling defaults. The voice comes from a reference (waveform
        or saved DACVAE latent, T x 32) or, with neither, from the caption alone."""
        if ref_wav is not None and ref_latent is not None:
            raise ValueError("give at most one of ref_wav and ref_latent")
        no_ref = ref_wav is None and ref_latent is None
        if no_ref and caption is None:
            raise ValueError("give a reference voice or a caption")
        result = self.runtime.synthesize(
            SamplingRequest(
                text=text,
                caption=caption,
                ref_wav=None if ref_wav is None else str(ref_wav),
                ref_latent=None if ref_latent is None else str(ref_latent),
                no_ref=no_ref,
                seed=int(seed),
                lora_adapter=self.lora_adapter,
            )
        )
        return result.audio.float().numpy().reshape(-1), result.sample_rate


def kana_whisper_transcriber():
    """kana-whisper as (audio, sr) -> katakana text; audio is resampled by `to_asr_input` and a
    take whisper cannot read comes back as "" instead of raising (`safe_asr`)."""
    import torch
    from asr_audio import to_asr_input
    from degenerate import safe_asr
    from transformers import pipeline

    asr = pipeline(
        "automatic-speech-recognition",
        model=KANA_WHISPER,
        device=0,
        torch_dtype=torch.float16,
        generate_kwargs={"language": "ja", "task": "transcribe"},
    )
    return lambda audio, sr: str(safe_asr(lambda a, r: asr(to_asr_input(a, r))["text"], audio, sr))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--text", required=True)
    parser.add_argument("--ref-wav", help="reference voice as audio")
    parser.add_argument("--ref-latent", help="saved DACVAE latent (.pt, T x 32) of the reference voice")
    parser.add_argument("--caption", help="voice description (Voice Design); with no reference, the only voice condition")
    parser.add_argument("--model", help="LoRA adapter directory or full checkpoint; omit for the base release")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--guard", action="store_true", help="redraw degenerate takes (kana-whisper)")
    parser.add_argument("--no-watermark", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    tts = TagTTS(args.model, watermark=not args.no_watermark)

    def take(seed: int) -> tuple[np.ndarray, int]:
        return tts.synthesize(args.text, seed=seed, ref_wav=args.ref_wav, ref_latent=args.ref_latent, caption=args.caption)

    if args.guard:
        from degenerate import synth_valid

        audio, sr, info = synth_valid(take, args.seed, asr=kana_whisper_transcriber())
        print(f"guard: {info}")
    else:
        audio, sr = take(args.seed)
    sf.write(args.out, audio, sr)
    print(f"wrote {args.out} ({len(audio) / sr:.2f} s)")


if __name__ == "__main__":
    main()
