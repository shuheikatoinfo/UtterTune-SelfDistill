#!/usr/bin/env python3
"""Q1 and Q3 of DESIGN.md: the 319-item reading table for the v4.1-Small models (run in scripts/eval/.venv_metrics).

    python report_reading.py --reading READING.json --arms-json ARMS.json --out Q1.json

READING.json is scripts/eval/measure_reading_all.py's output for ARMS.json, whose keys are the
models (each with the arms noedit, kana and ours; the two base arms are the same clips for every
model). Per model and arm: target-reading accuracy, sentence kana CER (the measurement's
kana-whisper transcript against the pyopenjtalk reading of the item's kana line), UTMOSv2 (mean over
three seeds) and the guard's redraw counts (guard_takes.json beside the clips). Contrasts, by the
round-3 code (scripts/eval/obj319_contrasts_v2.py: word-clustered bootstrap, exact McNemar): tag -
kana and tag - none per model, and, for Q3, the first model's tag arm minus the second's.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from scoring import UTMOS_SEEDS, sentence_cer, utmos_seeded

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts" / "eval"))
from obj319_contrasts_v2 import ITEMS, components, contrast  # noqa: E402

KANA_LINES = REPO / "data/derived/obj319_routed/test_obj319_yomi.txt"
ARMS = ("noedit", "kana", "ours")


def guard_counts(clip_dir: Path, arm: str) -> dict:
    rows = [r for r in json.loads((clip_dir / "guard_takes.json").read_text(encoding="utf-8")) if r["arm"] == arm]
    return {"redrawn": sum(r["takes"] > 1 for r in rows), "exhausted": sum(bool(r.get("final_reason")) for r in rows)}


def contrast_entry(a: np.ndarray, b: np.ndarray, comps: list) -> dict:
    mean, lo, hi, p, a_only, b_only = contrast(a, b, comps)
    return {"difference": round(float(mean), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "mcnemar_p": float(p), "discordant": [int(a_only), int(b_only)]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reading", type=Path, required=True)
    parser.add_argument("--arms-json", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    kana_lines = [line.rstrip("\n") for line in KANA_LINES.open(encoding="utf-8") if line.strip()]
    items = [json.loads(line) for line in open(ITEMS, encoding="utf-8")]
    comps = components(items)
    n = len(items)
    reading = json.loads(args.reading.read_text(encoding="utf-8"))["backbones"]
    arms_map = {model: {arm: Path(os.path.expandvars(d)) for arm, d in arms.items()}
                for model, arms in json.loads(args.arms_json.read_text(encoding="utf-8")).items()}

    hits, result = {}, {"n_items": n, "utmosv2_seeds": list(UTMOS_SEEDS), "models": {}}
    utmos_cache: dict[Path, float] = {}
    for model, arms in arms_map.items():
        entry = {}
        for arm in ARMS:
            per_item = {p["i"]: p for p in reading[model][arm]["per_item"]}
            if len(per_item) != n:
                raise SystemExit(f"{model}/{arm}: {len(per_item)} of {n} items measured")
            h = np.array([int(per_item[i]["hit"]) for i in range(n)])
            hits[(model, arm)] = h
            clip_dir = arms[arm] / arm
            if clip_dir not in utmos_cache:  # the base arms are shared by the models
                files = [str(clip_dir / f"{i:02d}.wav") for i in range(n)]
                utmos_cache[clip_dir] = float(utmos_seeded(files).mean())
            entry[arm] = {
                "reading_accuracy": round(float(h.mean()), 4),
                "sentence_kana_cer": round(float(np.mean([sentence_cer(per_item[i]["hyp"], kana_lines[i]) for i in range(n)])), 4),
                "utmosv2": round(utmos_cache[clip_dir], 3),
                **guard_counts(arms[arm], arm),
            }
        entry["tag_minus_kana"] = contrast_entry(hits[(model, "ours")], hits[(model, "kana")], comps)
        entry["tag_minus_none"] = contrast_entry(hits[(model, "ours")], hits[(model, "noedit")], comps)
        result["models"][model] = entry
        print(model, json.dumps(entry, ensure_ascii=False), flush=True)
    models = list(arms_map)
    if len(models) >= 2:
        first, second = models[:2]
        result["q3_tag_first_minus_second"] = {"first": first, "second": second,
                                               **contrast_entry(hits[(first, "ours")], hits[(second, "ours")], comps)}
        print("Q3", result["q3_tag_first_minus_second"], flush=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
