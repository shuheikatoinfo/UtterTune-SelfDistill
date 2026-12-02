"""Gendered voice descriptions from the Coco-Nut corpus (CC BY 4.0), by one rule for every use.

Rule: for each id of a split in id order, the first of its five descriptions that names exactly one
of 男性 / 女性 (as substrings); ids with none are skipped. Q2 takes the first 200 of the test split
(synthesize_captions.py); the round-2 low voices and caption teachers take the train split, less any
description whose text also appears anywhere in the test split, so no Q2 prompt is seen in training.
"""
from __future__ import annotations

import csv
from pathlib import Path

GENDER_WORDS = {"男性": "male", "女性": "female"}
SLOTS = range(1, 6)


def _rows(split_csv: Path) -> list[dict]:
    with split_csv.open(encoding="utf-8") as f:
        return sorted(csv.DictReader(f), key=lambda r: r["id"])


def gendered_prompts(split_csv: Path) -> list[dict]:
    """Every id's first description naming exactly one gender: {"id", "slot", "caption", "gender"}."""
    selected = []
    for row in _rows(split_csv):
        for slot in SLOTS:
            text = row.get(f"characteristics_prompt_{slot}") or ""
            named = [g for word, g in GENDER_WORDS.items() if word in text]
            if len(named) == 1:
                selected.append({"id": row["id"], "slot": slot, "caption": text, "gender": named[0]})
                break
    return selected


def training_prompts(train_csv: Path, test_csv: Path) -> list[dict]:
    """gendered_prompts of the train split, less descriptions whose text occurs in the test split."""
    test_texts = {row.get(f"characteristics_prompt_{slot}") for row in _rows(test_csv) for slot in SLOTS}
    return [p for p in gendered_prompts(train_csv) if p["caption"] not in test_texts]
