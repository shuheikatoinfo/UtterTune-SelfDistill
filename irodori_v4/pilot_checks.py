#!/usr/bin/env python3
"""Plumbing checks of the DESIGN.md pilot that need no GPU (run in the upstream environment).

    python pilot_checks.py tokenization --tag-base DIR --manifest M.jsonl [--rows N]
    python pilot_checks.py lora-caption --adapter DIR
    python pilot_checks.py loss --log TRAIN.log
    python pilot_checks.py listen --adapter DIR --voices LATENT_DIR --out DIR [--cases first|discriminating]   (needs the GPU)

tokenization: <PHON_START> and <PHON_END> are one id each (102,400 and 102,401) in every tagged
  teacher sentence, through the training path (the bundled tokenizer as the trainer loads it) and
  through the inference path (the same tokenizer with upstream's rare-token splitter enabled).
lora-caption: the LoRA weights of the DiT's caption key and value projections are all zero. No
  teacher has a caption, so they get no gradient; the adapter's B matrices start at zero and must
  still be zero.
loss: the trainer's logged loss falls from the first to the last logged window.
listen: three sentences with a tagged reading that differs from the reading of the plain kanji,
  synthesized by the pilot model (tagged) and by the base (plain, for contrast); each wav is
  transcribed with the teachers' ASR of record. Whether the tagged reading is heard is judged by
  ear (the transcript is the pilot's stand-in); the check records both and never fails the run.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "upstream")]

TAG_IDS = {"<PHON_START>": 102400, "<PHON_END>": 102401}
# Written for the pilot, none of them an evaluation item. "first": the plain kanji is read differently
# by the base in the abstract (人気 ニンキ, 市場 シジョー, 一日 イチニチ), but the sentence around 人気 and
# 市場 fixes the tagged reading anyway, so only the third separates the tag from the context.
# "discriminating": each plain word has a different everyday reading from the tagged one, whatever the
# context, so a tagged reading that is heard is the tag at work.
def _case(plain: str, word: str, reading: str) -> dict:
    return {"plain": plain, "tagged": plain.replace(word, f"<PHON_START>{reading}<PHON_END>", 1),
            "reading": reading.replace("'", "")}


LISTEN_CASE_SETS = {
    "first": [
        {"plain": "夜の公園には人気がなく、静かだった。", "tagged": "夜の公園には<PHON_START>ヒトケ<PHON_END>がなく、静かだった。", "reading": "ヒトケ"},
        {"plain": "この市場では毎朝新鮮な魚が売られています。", "tagged": "この<PHON_START>イ'チバ<PHON_END>では毎朝新鮮な魚が売られています。", "reading": "イチバ"},
        {"plain": "来月の一日に新しい仕事が始まります。", "tagged": "来月の<PHON_START>ツ'イタチ<PHON_END>に新しい仕事が始まります。", "reading": "ツイタチ"},
    ],
    "discriminating": [
        _case("今日は朝から雨が降っています。", "今日", "コンニチ"),
        _case("明日の会議は十時から始まります。", "明日", "ミョーニチ"),
        _case("私の家は駅から歩いて五分です。", "家", "ウチ"),
        _case("犯人の行方はまだ分かっていません。", "行方", "ユクカタ"),
        _case("昨日の夜は早く寝ました。", "昨日", "サクジツ"),
        _case("彼女は話すのが上手だ。", "上手", "ウワテ"),
        _case("来月の一日に新しい仕事が始まります。", "一日", "ツ'イタチ"),
        _case("高校の生物の授業は楽しかった。", "生物", "ナマモノ"),
    ],
}
LISTEN_SEED = 0


def check_tokenization(tag_base: Path, manifest: Path, n_rows: int) -> dict:
    from irodori_tts.tokenizer import PretrainedTextTokenizer

    paths = {"training": PretrainedTextTokenizer.from_pretrained(str(tag_base / "tokenizer"), local_files_only=True)}
    paths["inference"] = PretrainedTextTokenizer.from_pretrained(str(tag_base / "tokenizer"), local_files_only=True)
    paths["inference"].enable_rare_token_split()
    rows = [json.loads(line)["text"] for line in manifest.open(encoding="utf-8") if line.strip()][:n_rows]
    result = {"rows_checked": len(rows), "paths": {}}
    for name, tokenizer in paths.items():
        bad = []
        for text in rows:
            ids = tokenizer.encode(text).tolist()
            counts = {tag: ids.count(i) for tag, i in TAG_IDS.items()}
            ordered = ids.index(TAG_IDS["<PHON_START>"]) < ids.index(TAG_IDS["<PHON_END>"]) if all(counts.values()) else False
            if counts != {"<PHON_START>": 1, "<PHON_END>": 1} or not ordered:
                bad.append({"text": text, "counts": counts})
        result["paths"][name] = {"single_id_rows": len(rows) - len(bad), "failures": bad[:5], "ok": not bad}
    result["ok"] = all(p["ok"] for p in result["paths"].values())
    return result


def check_lora_caption(adapter: Path) -> dict:
    from safetensors.torch import load_file

    state = load_file(str(adapter / "adapter_model.safetensors"), device="cpu")
    caption = {k: v for k, v in state.items() if re.search(r"attention\.(wk_caption|wv_caption)\.lora_", k)}
    nonzero = {k: float(v.abs().max()) for k, v in caption.items() if float(v.abs().max()) != 0.0}
    b_keys = [k for k in caption if ".lora_B." in k]
    a_nonzero = {k: float(v.abs().max()) for k, v in caption.items() if ".lora_A." in k}
    return {"caption_kv_tensors": len(caption), "caption_kv_lora_B_tensors": len(b_keys),
            "nonzero_lora_B": {k: v for k, v in nonzero.items() if ".lora_B." in k},
            "lora_A_max_abs_min": min(a_nonzero.values(), default=None),
            "ok": bool(b_keys) and not any(".lora_B." in k for k in nonzero)}


def check_loss(log: Path) -> dict:
    text = log.read_text(encoding="utf-8", errors="replace")
    # The trainer's own log lines ("step=50 loss=0.93 ..."); the progress bar's lines are not these.
    pairs = [(int(m.group(1)), float(m.group(2))) for m in re.finditer(r"(?:^|[\r\n])step=(\d+) loss=([0-9.]+)", text)]
    if len(pairs) < 4:
        return {"ok": False, "logged_points": len(pairs), "note": "too few logged losses to compare"}
    k = max(1, len(pairs) // 4)
    first = sum(v for _, v in pairs[:k]) / k
    last = sum(v for _, v in pairs[-k:]) / k
    return {"logged_points": len(pairs), "first_quarter_mean": round(first, 4), "last_quarter_mean": round(last, 4),
            "steps": [pairs[0][0], pairs[-1][0]], "ok": last < first}


def synthesize_listening_cases(adapter: Path, voices: Path, out: Path, case_set: str) -> dict:
    import soundfile as sf

    sys.path[:0] = [str(HERE), str(HERE.parent / "scripts" / "teachers")]
    from reading_check import Checker, hit
    from synthesis import TagTTS

    out.mkdir(parents=True, exist_ok=True)
    latents = sorted(voices.glob("bank_spk_*.pt"))[: len(LISTEN_CASE_SETS[case_set])]
    checker = Checker(device=0)
    cases = [dict(case, voice=latents[k].stem) for k, case in enumerate(LISTEN_CASE_SETS[case_set])]
    for arm, model, text_key in (("base_plain", None, "plain"), ("pilot_tagged", adapter, "tagged")):
        tts = TagTTS(model, watermark=False)
        for k, case in enumerate(cases):
            audio, sr = tts.synthesize(case[text_key], seed=LISTEN_SEED, ref_latent=latents[k])
            wav = out / f"{k}_{arm}.wav"
            sf.write(wav, audio, sr)
            heard, hyp = checker.heard(audio, sr, case["reading"])
            case[arm] = {"wav": str(wav), "transcript": hyp, "target_reading_in_transcript": bool(heard)}
        del tts
    return {"case_set": case_set, "seed": LISTEN_SEED, "cases": cases, "ok": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="check", required=True)
    t = sub.add_parser("tokenization")
    t.add_argument("--tag-base", type=Path, required=True)
    t.add_argument("--manifest", type=Path, required=True)
    t.add_argument("--rows", type=int, default=1000)
    c = sub.add_parser("lora-caption")
    c.add_argument("--adapter", type=Path, required=True)
    lo = sub.add_parser("loss")
    lo.add_argument("--log", type=Path, required=True)
    s = sub.add_parser("listen")
    s.add_argument("--adapter", type=Path, required=True)
    s.add_argument("--voices", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--cases", choices=sorted(LISTEN_CASE_SETS), default="first")
    args = parser.parse_args()
    if args.check == "tokenization":
        out = check_tokenization(args.tag_base, args.manifest, args.rows)
    elif args.check == "lora-caption":
        out = check_lora_caption(args.adapter)
    elif args.check == "listen":
        out = synthesize_listening_cases(args.adapter, args.voices, args.out, args.cases)
    else:
        out = check_loss(args.log)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    sys.exit(0 if out["ok"] else 1)


if __name__ == "__main__":
    main()
