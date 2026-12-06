"""Batch/segment sweep for sovits training: one subprocess per config (VRAM isolation).

Each child runs baseline_train.py with short steps and writes a per-config json;
this driver aggregates into .tmp/trainopt/sweep.json.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def run_config(batch: int, frames: int, steps: int = 40, warmup: int = 15,
               extra: list[str] | None = None, tag: str = "") -> dict:
    name = f"sweep_b{batch}_f{frames}{tag}.json"
    out = Path(".tmp/trainopt") / name
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "benchmarks/baseline_train.py", "--ds", "data/m4s_packed",
           "--steps", str(steps), "--batch-size", str(batch), "--max-frames", str(frames),
           "--warmup", str(warmup), "--num-workers", "4", "--out", f"../../.tmp/trainopt/{name}"]
    if extra:
        cmd += extra
    cmd = [sys.executable, "benchmarks/baseline_train.py", "--ds", "data/m4s_packed",
           "--steps", str(steps), "--batch-size", str(batch), "--max-frames", str(frames),
           "--warmup", str(warmup), "--num-workers", "4", "--out", name]
    if extra:
        cmd += extra
    p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=900)
    res_file = REPO / "benchmarks" / "results" / name
    if not res_file.exists():
        return {"batch": batch, "frames": frames, "error": (p.stderr or p.stdout)[-800:]}
    r = json.loads(res_file.read_text())
    r["batch"] = batch
    r["frames"] = frames
    res_file.unlink()  # keep results/ clean; sweep.json is canonical
    return {k: r.get(k) for k in
            ("batch", "frames", "ms_per_step_median", "ms_per_step_mean", "ms_per_step_std",
             "samples_per_s", "audio_realtime_factor", "vram_peak_mb", "steps_measured",
             "error") if r.get(k) is not None} | ({"gpu_util_mean": r.get("gpu", {}).get("gpu_util_mean")} if r.get("gpu") else {})


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="*", help="b/f pairs like 32x64")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--extra", nargs="*", default=None)
    ap.add_argument("--graph", action="store_true", help="enable cuda_graph_step backend opt")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=".tmp/trainopt/sweep.json")
    a = ap.parse_args()
    rows = []
    for c in a.configs:
        b, f = (int(x) for x in c.split("x"))
        print(f"--- b{b} f{f} ---", flush=True)
        extra = list(a.extra or [])
        if a.graph:
            extra += ["--backend-opts", json.dumps({"cuda_graph_step": True})]
        rows.append(run_config(b, f, a.steps, a.warmup, extra=extra or None, tag=a.tag))
        print(json.dumps(rows[-1]), flush=True)
    out = Path(a.out)
    agg = json.loads(out.read_text()) if out.exists() else []
    agg.extend(rows)
    out.write_text(json.dumps(agg, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
