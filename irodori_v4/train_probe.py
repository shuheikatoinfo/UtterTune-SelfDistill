#!/usr/bin/env python3
"""Run the pinned upstream trainer under a GPU memory cap; record its peak memory and seconds per step.

Used through train.sh (TRAIN_ENTRY=this file), which passes the trainer's own arguments:

    PROBE_CAP_MIB=MiB PROBE_REPORT=OUT.json TRAIN_ENTRY=train_probe.py bash train.sh lora|full ... --max-steps N

The cap (torch's per-process memory fraction) is the GPU memory the job declares; a run that needs
more stops with an out-of-memory error instead of taking memory that was not asked for. The report
is written when the process ends, whether the trainer finished or failed, and holds peak allocated
and reserved memory (the reserved peak is what the declaration has to cover), the time between
optimizer steps, and the error if there was one. The memory cap makes the allocator release cached blocks, so a run that
nears the cap reports a reserved peak near it; the allocated peak is the need. Seconds per step is the median over the steps
after the first five, which include warm-up of the data loader and the allocator. The report also
counts the rows that reached the model with a caption (any caption token unmasked, before the
trainer's caption dropout), so a manifest with caption rows can be seen to put them into batches.
"""
from __future__ import annotations

import atexit
import json
import os
import runpy
import statistics
import sys
import time
from pathlib import Path

import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

UPSTREAM = Path(__file__).resolve().parent / "upstream"
WARMUP_STEPS = 5
MIB = 2**20


def main() -> None:
    report_path, cap_mib = Path(os.environ["PROBE_REPORT"]), float(os.environ["PROBE_CAP_MIB"])
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap_mib * MIB / total))
    max_steps = int(sys.argv[sys.argv.index("--max-steps") + 1])
    stamps: list[float] = []
    register_optimizer_step_post_hook(lambda optimizer, args, kwargs: stamps.append(time.perf_counter()))
    started, error = time.perf_counter(), None

    def write_report() -> None:
        # An optimizer step can be several optimizer.step() calls (Muon for matrices, AdamW for the rest).
        per_step = max(1, round(len(stamps) / max_steps)) if stamps else 1
        step_times = [b - a for a, b in zip(stamps[::per_step], stamps[per_step::per_step])]
        steady = step_times[WARMUP_STEPS:]
        report = {
            "max_steps": max_steps,
            "optimizer_calls": len(stamps),
            "gpu": torch.cuda.get_device_name(0),
            "gpu_total_mib": round(total / MIB),
            "cap_mib": cap_mib,
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / MIB),
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / MIB),
            "seconds_per_step_median": round(statistics.median(steady), 3) if steady else None,
            "seconds_per_step_mean": round(statistics.mean(steady), 3) if steady else None,
            "wall_seconds": round(time.perf_counter() - started),
            "rows_into_model": rows_seen["rows"],
            "rows_with_caption_into_model": rows_seen["with_caption"],
            "error": error,
        }
        report_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(f"[probe] {report}", flush=True)

    sys.path.insert(0, str(UPSTREAM))
    from irodori_tts.model import TextToLatentRFDiT

    rows_seen = {"rows": 0, "with_caption": 0}
    forward = TextToLatentRFDiT.forward

    def counting_forward(self, *args, **kwargs):
        caption_mask = kwargs.get("caption_mask")
        if caption_mask is not None:
            rows_seen["rows"] += int(caption_mask.shape[0])
            rows_seen["with_caption"] += int(caption_mask.any(dim=1).sum())
        return forward(self, *args, **kwargs)

    TextToLatentRFDiT.forward = counting_forward
    atexit.register(write_report)
    sys.argv[0] = str(UPSTREAM / "train.py")
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    except BaseException as exc:  # recorded in the report, then raised again
        error = f"{type(exc).__name__}: {exc}"[:300]
        raise


if __name__ == "__main__":
    main()
