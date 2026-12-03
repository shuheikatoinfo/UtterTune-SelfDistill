#!/usr/bin/env python3
"""Q2 of DESIGN.md: score the caption-path clips of synthesize_captions.py (run in scripts/eval/.venv_metrics).

    python score_captions.py --root O --labels base lora full --out Q2.json

Per clip: gender heard (mean F0 of voiced frames above the threshold = female; --f0-threshold-hz, 165 Hz
in round 1, 200 Hz in round 2: DESIGN.md amendment r2 item 12), agreement with the gender
the prompt names, speaking rate (morae per second), UTMOSv2 (mean over three seeds) and sentence
kana CER (the guard's kana-whisper transcript of the kept take). Per model: the means, the guard's
redraw counts and, for every model but the base, the paired differences from the base with a
bootstrap 95% interval over prompts (10,000 resamples, seed 20260901). Pass (DESIGN.md): gender
agreement no more than 5 points below the base and kana CER no more than 0.01 above it, on the
point estimates; the intervals are reported, not used. Secondary numbers, declared before round 2 and
never used for the pass: gender agreement at each F0 threshold of SECONDARY_THRESHOLDS_HZ (and its
difference from the base), and the threshold-free probability that a clip whose prompt names 女性 has
a higher mean F0 than one whose prompt names 男性 (AUC, ties counted half). --skip-utmos leaves UTMOSv2 out (a probe that
needs only the two pass measures; the key is then absent from the report).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scoring import UTMOS_SEEDS, mean_f0, sentence_cer, speaking_rate, utmos_seeded

ROUND1_F0_THRESHOLD_HZ = 165.0
MAX_AGREEMENT_DROP = 0.05
MAX_CER_RISE = 0.01
N_BOOT, BOOT_SEED = 10000, 20260901
SECONDARY_THRESHOLDS_HZ = (140, 150, 165, 180, 190, 200, 210, 220)


def agreement_at(f0: np.ndarray, named_female: np.ndarray, threshold: float) -> float:
    return float(((f0 > threshold) == named_female).mean())


def female_above_male_auc(f0: np.ndarray, named_female: np.ndarray) -> float:
    female, male = f0[named_female][:, None], f0[~named_female][None, :]
    return float(((female > male) + 0.5 * (female == male)).mean())


def paired_interval(diff: np.ndarray) -> list[float]:
    rng = np.random.default_rng(BOOT_SEED)
    means = diff[rng.integers(0, diff.size, (N_BOOT, diff.size))].mean(axis=1)
    return [round(float(x), 4) for x in np.percentile(means, [2.5, 97.5])]


def score_model(root: Path, label: str, prompts: list[dict], sentence: str, with_utmos: bool, threshold_hz: float) -> dict[str, np.ndarray]:
    records = {int(r["idx"]): r for r in json.loads((root / label / "guard_takes.json").read_text(encoding="utf-8"))}
    files = [str(root / label / f"{p['k']:03d}.wav") for p in prompts]
    f0 = np.array([mean_f0(f) for f in files])
    heard_female = f0 > threshold_hz
    named_female = np.array([p["gender"] == "female" for p in prompts])
    return {
        "f0_hz": f0,
        "gender_agreement": (heard_female == named_female).astype(float),
        "morae_per_second": np.array([speaking_rate(f, sentence) for f in files]),
        **({"utmosv2": utmos_seeded(files).mean(axis=1)} if with_utmos else {}),
        "kana_cer": np.array([sentence_cer(records[p["k"]].get("hyp"), sentence) for p in prompts]),
        "takes": np.array([int(records[p["k"]]["takes"]) for p in prompts]),
        "exhausted": np.array([bool(records[p["k"]].get("final_reason")) for p in prompts]),
        "named_female": named_female,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--labels", nargs="+", required=True, help="the base first, then the models")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--f0-threshold-hz", type=float, default=ROUND1_F0_THRESHOLD_HZ,
                        help="mean F0 above which a clip is heard as female (the pass rule's gender agreement)")
    parser.add_argument("--skip-utmos", action="store_true", help="leave UTMOSv2 out (the slowest measure)")
    args = parser.parse_args()
    setup = json.loads((args.root / "prompts.json").read_text(encoding="utf-8"))
    prompts, sentence = setup["prompts"], setup["sentence"]
    metrics = ("gender_agreement", "morae_per_second", "kana_cer") if args.skip_utmos else (
        "gender_agreement", "morae_per_second", "utmosv2", "kana_cer")
    scores = {label: score_model(args.root, label, prompts, sentence, not args.skip_utmos, args.f0_threshold_hz) for label in args.labels}
    base_label = args.labels[0]
    base = scores[base_label]
    base_means = {m: float(np.nanmean(base[m])) for m in metrics}
    result = {
        "n_prompts": len(prompts), "sentence": sentence, "f0_threshold_hz": args.f0_threshold_hz,
        "utmosv2_seeds": None if args.skip_utmos else list(UTMOS_SEEDS), "bootstrap": {"resamples": N_BOOT, "seed": BOOT_SEED},
        "pass_rule": f"gender agreement at {args.f0_threshold_hz:g} Hz >= base - 0.05 and kana CER <= base + 0.01 (point estimates)",
        "secondary": "agreement at other F0 thresholds and a threshold-free AUC; reported, never used for the pass",
        "models": {},
    }
    for label, s in scores.items():
        entry = {m: round(float(np.nanmean(s[m])), 4) for m in metrics}
        entry["redrawn"] = int((s["takes"] > 1).sum())
        entry["exhausted"] = int(s["exhausted"].sum())
        if label != base_label:
            entry["difference_from_base"] = {
                m: {"mean": round(float(np.nanmean(s[m] - base[m])), 4), "ci95": paired_interval(s[m] - base[m])}
                for m in metrics
            }
            entry["passes"] = bool(
                np.nanmean(s["gender_agreement"]) >= base_means["gender_agreement"] - MAX_AGREEMENT_DROP
                and np.nanmean(s["kana_cer"]) <= base_means["kana_cer"] + MAX_CER_RISE
            )
        entry["secondary"] = {
            "agreement_by_threshold_hz": {str(t): round(agreement_at(s["f0_hz"], s["named_female"], t), 4) for t in SECONDARY_THRESHOLDS_HZ},
            "auc_female_f0_above_male": round(female_above_male_auc(s["f0_hz"], s["named_female"]), 4),
        }
        if label != base_label:
            entry["secondary"]["agreement_difference_from_base_by_threshold_hz"] = {
                str(t): round(agreement_at(s["f0_hz"], s["named_female"], t) - agreement_at(base["f0_hz"], base["named_female"], t), 4)
                for t in SECONDARY_THRESHOLDS_HZ
            }
        entry["per_prompt"] = [
            {"k": p["k"], "id": p["id"], "gender": p["gender"], **{m: round(float(s[m][j]), 4) for m in ("f0_hz", *metrics)}, "takes": int(s["takes"][j])}
            for j, p in enumerate(prompts)
        ]
        result["models"][label] = entry
        print(label, {k: v for k, v in entry.items() if k != "per_prompt"}, flush=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
