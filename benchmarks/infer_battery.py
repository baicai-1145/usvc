"""One-shot inference battery per backend: RTF + roofline, concurrency, fp32/fp16.

Sequential by design (GPU exclusive). Trains a short checkpoint at the VRAM-saturated batch,
measures, then deletes the checkpoint so disk never accumulates.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "benchmarks"))

RESULTS = REPO / "benchmarks" / "results"
CLIP = REPO / ".tmp" / "clip.wav"

# backend -> saturated batch (from the batch-scaling sweeps)
SAT = {"rvc": 48, "ddsp6": 224, "diffusion": 192, "rift_dit": 96, "reflow_vae": 640}


def run(args, log):
    with open(log, "w") as f:
        p = subprocess.run([sys.executable, str(REPO / "benchmarks" / "baseline_backends.py")] + args,
                           stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    return p.returncode


def main(backends):
    for b in backends:
        bs = SAT[b]
        ck = REPO / ".tmp" / f"ck_{b}.ckpt"
        print(f"\n===== {b} (batch {bs}) =====", flush=True)
        if not ck.exists():
            rc = run(["train", "--ds", "data/m4s_bk", "--backend", b, "--steps", "50",
                      "--batch-size", str(bs), "--warmup", "8", "--save-ckpt", str(ck),
                      "--out", "bk_ckpt.json"], REPO / ".tmp" / f"ck_{b}.log")
            if rc != 0 or not ck.exists():
                print(f"  TRAIN FAILED rc={rc}", flush=True)
                continue
            print(f"  ckpt {ck.stat().st_size/2**30:.2f} GB", flush=True)
        rc = run(["infer", "--backend", b, "--ckpt", str(ck), "--input", str(CLIP),
                  "--out", "bk_infer.json"], REPO / ".tmp" / f"inf_{b}.log")
        print(f"  infer rc={rc}", flush=True)
        rc = run(["concurrency", "--backend", b, "--ckpt", str(ck), "--input", str(CLIP),
                  "--levels", "1,8,32", "--out", "bk_infer.json"], REPO / ".tmp" / f"conc_{b}.log")
        print(f"  concurrency rc={rc}", flush=True)
        rc = run(["precision", "--backend", b, "--ckpt", str(ck), "--input", str(CLIP),
                  "--out", "bk_infer.json"], REPO / ".tmp" / f"prec_{b}.log")
        print(f"  precision rc={rc}", flush=True)
        ck.unlink(missing_ok=True)  # reclaim disk before the next backend
    print("\n=== summary ===")
    d = json.loads((RESULTS / "bk_infer.json").read_text())
    print(json.dumps({k: {kk: (vv.get("ms_total_median"), vv.get("rtf")) if kk == "infer" else "ok"}
                      for k, v in d.items()}, indent=1)[:1500])


if __name__ == "__main__":
    main(sys.argv[1:] or ["rvc", "ddsp6", "diffusion", "reflow_vae"])
