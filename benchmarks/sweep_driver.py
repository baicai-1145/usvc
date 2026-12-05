"""Sequential (GPU-exclusive) sweep driver for the non-sovits baselines.

Each batch point runs in its own detached process (a hard CUDA OOM must not take the driver
down), and backends run strictly one after another so no two runs can contaminate the
other's VRAM peak / timing. Reads/writes benchmarks/results/bk_train.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmarks"))

import torch  # noqa: E402

from baseline_backends import (RESULTS, _merge, summarise_sweep,  # noqa: E402
                               sweep_point)

# ascending ladders: stop as soon as a point reaches >=90% VRAM or OOMs
LADDERS = {
    "ddsp6":      [192, 224],
    "diffusion":  [16, 32, 48, 64, 96, 128, 192, 256],
    "rift_dit":   [8, 16, 32, 48, 64, 96],
    "reflow_vae": [256, 384, 512, 640],
    "rvc":        [16, 24, 32, 48],
}
STEPS, WARMUP = 30, 8


def gpu_free() -> bool:
    import subprocess
    out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"]).decode()
    return len([l for l in out.splitlines() if l.strip()]) == 0


def main(backends):
    card = torch.cuda.get_device_properties(0).total_memory / 2**20
    # a fresh GPU (no leftover context) is required for a trustworthy VRAM peak
    for _ in range(60):
        if gpu_free():
            break
        time.sleep(2)
    else:
        print("WARN: GPU not exclusive at start")

    out = {}
    for b in backends:
        print(f"\n===== {b} ({'%.0f MB card' % card}) =====", flush=True)
        runs, errs = [], []
        for bs in LADDERS[b]:
            if not gpu_free():
                print(f"  batch {bs:>4}: SKIPPED (GPU busy)", flush=True)
                errs.append({"batch_size": bs, "err": "gpu busy at start"})
                continue
            r = sweep_point(b, "data/m4s_bk", bs, STEPS, None, None, 2, WARMUP)
            if r.get("err") or r.get("oom"):
                errs.append(r)
                print(f"  batch {bs:>4}: FAIL{' (OOM)' if r.get('oom') else ''}", flush=True)
                break  # ascending ladder: first failure = ceiling
            runs.append(r)
            print(f"  batch {bs:>4}: {r['ms_per_step']:>7}ms {r['steps_per_s']:>6}step/s "
                  f"{r['samples_per_s']/1000:>7.1f}k samp/s VRAM {r['vram_pct_of_card']}% "
                  f"util {r['gpu_util_mean']}%", flush=True)
            if (r["vram_pct_of_card"] or 0) >= 90:
                print(f"  -> saturated at {r['vram_pct_of_card']}% VRAM", flush=True)
                break
        rep = summarise_sweep(b, card, runs, errs)
        out[b] = rep
        _merge("bk_train.json", {"batch_scaling": {b: rep}})
        bl = rep.get("baseline") or {}
        print(f"  BASELINE batch={rep['baseline_batch']} "
              f"({bl.get('steps_per_s')} step/s, {bl.get('samples_per_s', 0)/1000:.1f}k samp/s, "
              f"VRAM {bl.get('vram_pct_of_card')}%)", flush=True)
    print(json.dumps({b: {"baseline_batch": v["baseline_batch"],
                      "reason": v["baseline_reason"]} for b, v in out.items()}, indent=1))


if __name__ == "__main__":
    bs = sys.argv[1:] or ["ddsp6", "diffusion", "rift_dit", "reflow_vae"]
    main(bs)
