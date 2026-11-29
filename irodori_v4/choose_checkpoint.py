#!/usr/bin/env python3
"""Apply the round-3 checkpoint rule to one model's validation reads (run in scripts/eval/.venv_metrics).

Rule (registration section 16; DESIGN.md): over the 144 validation items (105 selection + 39
side-effect), the lowest mean sentence kana CER of the tag arm wins; a checkpoint within 0.005 of
the best is a tie, broken by the higher mean UTMOSv2 of the tag arm; a checkpoint is excluded if it
needed a redraw on more than 2% of the 105 selection items (more than 2 items) or exhausted the
takes on any. The CER is read from the guard's kana-whisper transcript of each kept take.

    python choose_checkpoint.py --val-root ROOT --out CHOICE.json

ROOT/<set>/s<steps>/guard_takes.json and ROOT/<set>/s<steps>/ours/<i:02d>.wav, as
synthesize_items.py writes them, for set in sel105 and deveasy. Every checkpoint's UTMOSv2 (mean
over three seeds, with the spread of the three seed means) is computed and recorded, not only for
ties.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from scoring import UTMOS_SEEDS, sentence_cer, utmos_seeded

REPO = Path(__file__).resolve().parent.parent
SETS = {
    "sel105": REPO / "data/derived/sel105_routed/test_sel105_yomi.txt",
    "deveasy": REPO / "data/derived/deveasy/test_deveasy_yomi.txt",
}
TIE = 0.005
MAX_REDRAWS_SEL105 = 2  # 2% of 105


def read_lines(path: Path) -> list[str]:
    return [line.rstrip("\n") for line in path.open(encoding="utf-8") if line.strip()]


def checkpoint_reads(root: Path, label: str, references: dict[str, list[str]]) -> dict | None:
    """Per set, the tag arm's records keyed by item: (cer, takes, exhausted); None if incomplete."""
    per_set = {}
    for name, refs in references.items():
        record = root / name / label / "guard_takes.json"
        if not record.exists():
            return None
        rows = {int(r["idx"]): r for r in json.loads(record.read_text(encoding="utf-8")) if r.get("arm", "ours") == "ours"}
        if len(rows) < len(refs):
            return None
        per_set[name] = {
            i: (sentence_cer(r.get("hyp"), refs[i]), int(r.get("takes", 1)), bool(r.get("final_reason")))
            for i, r in rows.items()
        }
    return per_set


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--val-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    references = {name: read_lines(path) for name, path in SETS.items()}
    labels = sorted(
        {p.name for name in SETS for p in (args.val_root / name).glob("s*") if re.fullmatch(r"s\d+", p.name)},
        key=lambda label: int(label[1:]),
    )
    table = {}
    for label in labels:
        reads = checkpoint_reads(args.val_root, label, references)
        if reads is None:
            print(f"{label}: incomplete, skipped")
            continue
        cers = [v[0] for name in SETS for v in reads[name].values()]
        redraws = sum(v[1] > 1 for v in reads["sel105"].values())
        exhausted = sum(v[2] for v in reads["sel105"].values())
        files = [str(args.val_root / name / label / "ours" / f"{i:02d}.wav") for name in SETS for i in sorted(reads[name])]
        scores = utmos_seeded(files)
        seed_means = scores.mean(axis=0)
        table[label] = {
            "cer144": round(statistics.mean(cers), 4),
            **{f"cer_{name}": round(statistics.mean(v[0] for v in reads[name].values()), 4) for name in SETS},
            "redraw_sel105": redraws,
            "exhausted_sel105": exhausted,
            "eligible": redraws <= MAX_REDRAWS_SEL105 and exhausted == 0,
            "utmosv2_mean": round(float(seed_means.mean()), 3),
            "utmosv2_sd_over_seeds": round(float(seed_means.std(ddof=1)), 3),
        }
        print(label, table[label], flush=True)
    eligible = [label for label in table if table[label]["eligible"]]
    if not eligible:
        raise SystemExit("no eligible checkpoint")
    best = min(table[label]["cer144"] for label in eligible)
    ties = [label for label in eligible if table[label]["cer144"] - best <= TIE]
    choice = max(ties, key=lambda label: table[label]["utmosv2_mean"])
    note = "lowest CER" if len(ties) == 1 else f"tie within {TIE} among {ties}, broken by UTMOSv2"
    result = {
        "rule": "lowest mean sentence kana CER of the tag arm over the 144 validation items; within 0.005 a tie, "
                "broken by higher mean UTMOSv2; excluded if more than 2 of the 105 selection items were redrawn "
                "or any exhausted the takes",
        "utmosv2_seeds": list(UTMOS_SEEDS),
        "table": table, "choice": choice, "steps": int(choice[1:]), "note": note,
    }
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"choice {choice} ({note}) -> {args.out}")


if __name__ == "__main__":
    main()
