#!/usr/bin/env python3
"""Build the tag-token base a pronunciation-tag run of Irodori-TTS-v4.1-Small starts from.

    <out>/model.safetensors   the pinned base weights, with the shared text backbone's token
                              embedding grown by the two tag rows
    <out>/tokenizer/          the base's bundled tokenizer with <PHON_START> and <PHON_END> added

This is the layout the upstream trainer and runtime read as an exported checkpoint: the tokenizer
next to the weights and the backbone config embedded in the safetensors metadata. The upstream
code then trains and synthesizes with the tags unchanged. A LoRA adapter trained from this base
needs the same base at inference, and building it is deterministic (no random rows).

    python prepare_tag_model.py --out DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

BASE_REPO = "Aratako/Irodori-TTS-v4.1-Small"
BASE_REVISION = "2b28324dc263ed5e6638b3cf3dd94c82ead07b4b"
BASE_SHA256 = "c85de88c01700cb53538e706f128ebcb1b8513ad21d7d0e75f58bc82cdbf89f6"
BASE_TEXT_VOCAB_SIZE = 102400
TAG_TOKENS = ("<PHON_START>", "<PHON_END>")
TAG_TOKEN_IDS = tuple(BASE_TEXT_VOCAB_SIZE + i for i in range(len(TAG_TOKENS)))
EMBEDDING_KEY = "pretrained_text_backbone.backbone.embeddings.tok_embeddings.weight"
_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def download_base() -> tuple[Path, Path]:
    """The pinned base weights (refused unless the SHA-256 is the published one) and the
    directory of its bundled tokenizer."""
    weights = Path(hf_hub_download(BASE_REPO, "model.safetensors", revision=BASE_REVISION))
    if sha256_of(weights) != BASE_SHA256:
        raise RuntimeError(f"{weights}: SHA-256 is not the pinned base's {BASE_SHA256}")
    for name in _TOKENIZER_FILES:
        tokenizer_file = hf_hub_download(BASE_REPO, f"tokenizer/{name}", revision=BASE_REVISION)
    return weights, Path(tokenizer_file).parent


def build_tag_tokenizer(base_tokenizer_dir: Path, out_dir: Path) -> None:
    """Save the base tokenizer plus the two tags as special tokens (ids 102,400 and 102,401).

    Special, so that each tag matches as one id inside a sentence; upstream's inference-time
    rare-token splitter keeps them as one id too (the pilot checks both paths)."""
    tokenizer = AutoTokenizer.from_pretrained(str(base_tokenizer_dir), use_fast=True)
    if len(tokenizer) != BASE_TEXT_VOCAB_SIZE:
        raise RuntimeError(f"base tokenizer has {len(tokenizer)} ids, expected {BASE_TEXT_VOCAB_SIZE}")
    tokenizer.add_special_tokens({"additional_special_tokens": list(TAG_TOKENS)})
    if tuple(tokenizer.convert_tokens_to_ids(list(TAG_TOKENS))) != TAG_TOKEN_IDS:
        raise RuntimeError(f"tag tokens did not get ids {TAG_TOKEN_IDS}")
    tokenizer.save_pretrained(out_dir)


def build_tag_weights(base_weights: Path, out_path: Path) -> None:
    """Write the base weights with two token-embedding rows appended, each the mean of the
    existing rows, and the vocabulary size raised in both embedded configs. Every other tensor
    is the base's, unchanged.

    The mean (the transformers default for added tokens) puts the new rows where the pretrained
    encoder already has well-behaved inputs; a random draw would start them far off its scale."""
    with safe_open(str(base_weights), framework="pt", device="cpu") as handle:
        metadata = dict(handle.metadata())
    state = load_file(str(base_weights), device="cpu")
    embedding = state[EMBEDDING_KEY]
    if embedding.shape[0] != BASE_TEXT_VOCAB_SIZE:
        raise RuntimeError(f"{EMBEDDING_KEY} has {embedding.shape[0]} rows, expected {BASE_TEXT_VOCAB_SIZE}")
    new_rows = embedding.mean(dim=0, keepdim=True).expand(len(TAG_TOKENS), -1)
    state[EMBEDDING_KEY] = torch.cat([embedding, new_rows], dim=0).contiguous()
    vocab_size = int(state[EMBEDDING_KEY].shape[0])

    model_config = json.loads(metadata["config_json"])
    model_config["text_vocab_size"] = vocab_size
    model_config["caption_vocab_size"] = vocab_size
    encoder_config = json.loads(metadata["text_encoder_config_json"])
    encoder_config["vocab_size"] = vocab_size
    metadata["config_json"] = json.dumps(model_config, ensure_ascii=False)
    metadata["text_encoder_config_json"] = json.dumps(encoder_config, ensure_ascii=False)
    save_file(state, str(out_path), metadata=metadata)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    base_weights, base_tokenizer_dir = download_base()
    build_tag_tokenizer(base_tokenizer_dir, args.out / "tokenizer")
    build_tag_weights(base_weights, args.out / "model.safetensors")
    print(f"wrote {args.out / 'model.safetensors'} and {args.out / 'tokenizer'}")


if __name__ == "__main__":
    main()
