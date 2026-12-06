"""Profile a captured RVC graph step replay: top CUDA kernels + wall/kernel gap analysis.
Kernel-time-only truth per task-20 methodology: replay has no launch gaps, so the wall
time per replay ~= sum of kernel times; any residual gap is intra-step dependency stalls.

Usage: python benchmarks/profile_rvc_step.py --batch 32 --frames 128 [--out json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmarks"))

import torch

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--frames", type=int, default=128)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    from test_graph_step_rvc import make_module, make_opts, real_batches

    from usvc.train.cuda_graph import GANStepGrapher

    batches = real_batches(a.batch, a.frames, 20)
    module = make_module()
    module._defer_items = True
    og, od = make_opts(module)
    module.optimizers = lambda use_pl_optimizer=True: [og, od]

    grapher = GANStepGrapher(module)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ok = grapher.try_capture(batches[0])
    if not ok:
        print("capture failed")
        sys.exit(1)

    # steady-state wall time
    times = []
    for i in range(a.steps):
        b2 = batches[i % len(batches)]
        grapher._copy_inputs(b2)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            grapher.graph.replay()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    wall_med = sorted(times)[len(times) // 2] * 1000

    # profile replays
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA], record_shapes=False) as prof:
        for i in range(5):
            b2 = batches[i % len(batches)]
            grapher._copy_inputs(b2)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                grapher.graph.replay()
        torch.cuda.synchronize()

    evs = [e for e in prof.key_averages() if e.device_type == torch.autograd.DeviceType.CUDA and e.self_device_time_total > 0]
    total_gpu = sum(e.self_device_time_total for e in evs) / 5  # per replay, us
    top = sorted(evs, key=lambda e: -e.self_device_time_total)[:25]
    rows = [{"kernel": e.key[:110], "us_per_replay": round(e.self_device_time_total / 5, 1),
             "calls_per_replay": round(e.count / 5, 1)} for e in top]

    # family rollup
    fams = {}
    for e in evs:
        k = e.key
        if "conv" in k.lower() or "implicit_gemm" in k or "xmma" in k or "cutlass" in k or "cudnn" in k.lower():
            fam = "conv"
        elif "elementwise" in k or "vectorized" in k or "reduce" in k or "copy" in k.lower():
            fam = "elementwise/copy"
        elif "fft" in k.lower() or "stft" in k.lower():
            fam = "fft"
        elif "adamw" in k.lower() or "fused_adamw" in k.lower():
            fam = "optimizer"
        elif "gemm" in k.lower() or "sgemm" in k or "nvjet" in k:
            fam = "gemm"
        else:
            fam = "other"
        fams[fam] = fams.get(fam, 0) + e.self_device_time_total / 5
    fam_rows = [{"family": k, "us_per_replay": round(v, 1), "pct": round(100 * v / total_gpu, 1)}
                for k, v in sorted(fams.items(), key=lambda kv: -kv[1])]

    out = {
        "config": f"b{a.batch}f{a.frames}",
        "wall_ms_per_replay": round(wall_med, 2),
        "gpu_us_per_replay": round(total_gpu, 1),
        "kernel_coverage_pct": round(100 * total_gpu / (wall_med * 1000), 1),
        "families": fam_rows,
        "top_kernels": rows,
    }
    print(json.dumps(out, indent=1)[:4000])
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
