"""Baseline inference measurement for so-vits: end-to-end RTF + op-level roofline.

Uses the real InferenceEngine (public API only; usvc/ untouched). Three layers:
  1. Wall-clock RTF over repeated conversions of a real clip (steady state, median).
  2. torch.profiler kernel/op GPU times.
  3. usvc's own ShapeCapture (TorchDispatchMode) for exact conv/gemm FLOPs, joined to the
     measured times -> roofline points vs the RTX 3080 Ti limits, ranked by headroom.

Usage:
    python benchmarks/baseline_infer.py --config configs/sovits.yaml --ckpt <exp/last.ckpt> \
        --input <clip.wav> --reps 5
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmarks"))

from baseline_sovits import GpuSampler, RESULTS  # noqa: E402

# RTX 3080 Ti (GA102, sm86) nominal limits.
# FP32 non-TF32 35.6 TFLOPS; TF32 tensor core 71.2; HBM/GDDR6X 912 GB/s
PEAK = {"fp32_tflops": 35.6, "tf32_tflops": 71.2, "bw_gbs": 912.0}


def _peak():
    props = torch.cuda.get_device_properties(0)
    return {"name": props.name, "sm_count": props.multi_processor_count,
            "cc": f"{props.major}.{props.minor}",
            "total_mem_gb": round(props.total_memory / 2**30, 2), "nominal": PEAK}


# kernel-name -> roofline family. Order matters: cuDNN conv kernels are frequently called
# "...implicit_gemm...fprop..." or "cutlass...fprop...", so a bare "gemm"/"cutlass" hint
# misattributes them. Match conv-specific tokens first, then pure gemm tokens.
_CONV_HINTS = ("conv", "convolve", "fprop", "dgrad", "wgrad", "xmma_fprop", "implicit_gemm_fprop")
_GEMM_HINTS = ("gemm", "cublas", "hgmma", "matmul", "cutlass", "xmma_gemm")


def _family(kernel_name: str, op_name: str = "") -> str | None:
    low = kernel_name.lower()
    if any(h in low for h in _CONV_HINTS):
        return "conv"
    if any(h in low for h in _GEMM_HINTS):
        return "gemm"
    low2 = (op_name or "").lower()
    if "conv" in low2:
        return "conv"
    if any(h in low2 for h in _GEMM_HINTS + ("linear", "mm", "bmm", "addmm")):
        return "gemm"
    return None


def build_roofline(op_times: dict, shape_ops, total_us: float) -> dict:
    """Score measured conv/gemm compute against the roofline.

    Attribution caveat (honest by construction): torch.profiler gives KERNEL time, and cuDNN
    implements `aten::convolution` as either a direct conv kernel or an implicit-GEMM
    (`...implicit_gemm...fprop...`, `cutlass...s1688gemm...`) kernel. Both are the SAME conv ops,
    so splitting them into separate "conv" and "gemm" families double-counts the workload.
    We therefore merge every cuDNN compute kernel into ONE `conv_compute` family and score the
    exact ShapeCapture conv FLOPs against that measured time.
    """
    compute_us = 0.0
    compute_kernels = []
    for kname, us in op_times.items():
        if _family(kname) == "conv":      # conv hints include fprop/implicit_gemm/cutlass-gemm
            compute_us += us
            compute_kernels.append((kname, us))

    rows = []
    for op in shape_ops:
        flops = (op.get("flops_per_call") or 0) * op["count"]
        if not flops or _family(op["op"], "") != "conv":
            continue
        rows.append({"op": op["op"], "shape": op["shapes"], "calls": op["count"],
                     "gflops_per_call": round((op.get("flops_per_call") or 0) / 1e9, 3),
                     "total_gflops": round(flops / 1e9, 3)})

    tot_gf = sum(r["total_gflops"] for r in rows)
    achieved = (tot_gf * 1e9) / (compute_us * 1e-6) / 1e12 if compute_us > 0 else 0.0

    return {
        "peak_tf32_tflops": PEAK["tf32_tflops"], "peak_fp32_tflops": PEAK["fp32_tflops"],
        "peak_bw_gbs": PEAK["bw_gbs"], "total_gpu_us": round(total_us, 1),
        "conv_compute": {
            "gpu_us": round(compute_us, 1),
            "pct_of_total_gpu": round(100 * compute_us / total_us, 2) if total_us else 0.0,
            "total_gflops": round(tot_gf, 2),
            "achieved_tflops": round(achieved, 2),
            "pct_of_tf32_peak": round(100 * achieved / PEAK["tf32_tflops"], 2),
            "pct_of_fp32_peak": round(100 * achieved / PEAK["fp32_tflops"], 2),
            "n_kernels": len(compute_kernels),
        },
        "top10_by_total_flops": sorted(rows, key=lambda r: -r["total_gflops"])[:10],
        "attribution": "conv + its cuDNN implicit-GEMM variants are merged into one compute family; "
                       "per-op GPU time is not separable",
    }


def _kernel_table(prof):
    """Measured GPU time per kernel name (µs)."""
    out = {}
    for e in prof.key_averages():
        us = e.self_device_time_total
        if us and us > 0:
            out[e.key] = out.get(e.key, 0.0) + us
    return out


def memory_roofline(kernel_table: dict, total_us: float) -> dict:
    """Bandwidth-side view: elementwise/normalisation kernels are memory bound by definition."""
    ew_us = 0.0
    ew_names = []
    for name, us in kernel_table.items():
        low = name.lower()
        if "elementwise" in low or "reduce" in low or "copy" in low or "add" in low:
            ew_us += us
            ew_names.append((name, us))
    return {"elementwise_us": round(ew_us, 1),
            "elementwise_pct": round(100 * ew_us / total_us, 2) if total_us else 0.0,
            "note": "elementwise/reduce kernels run at the bandwidth roof; if their share is "
                    "large the phase is memory/launch bound and fusing them is the win",
            "top_elementwise": [{"kernel": n, "us": round(u, 1)}
                                for n, u in sorted(ew_names, key=lambda kv: -kv[1])[:10]]}


def run(config: str, ckpt: str, inp: str, reps: int = 5, warmup: int = 2,
        half: bool = False) -> dict:
    from usvc.infer.engine import InferenceEngine

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    eng = InferenceEngine(config, ckpt, device="cuda", half=half)
    import soundfile as sf
    info = sf.info(inp)
    dur = info.frames / info.samplerate

    sampler = GpuSampler()
    sampler.start()
    for _ in range(warmup):
        eng.convert(inp, spk=0, trans=0)
    times = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = eng.convert(inp, spk=0, trans=0)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    gpu = sampler.stop()
    med = statistics.median(times)
    out_s = len(out) / eng.sr

    res = {"config": config, "ckpt": Path(ckpt).name, "input": Path(inp).name,
           "input_dur_s": round(dur, 3), "output_dur_s": round(out_s, 3),
           "sr": eng.sr, "hop": eng.hop, "backend": eng.backend_name, "half": eng.half,
           "reps": reps, "warmup": warmup,
           "ms_total_median": round(med * 1000, 1),
           "ms_total_mean": round(statistics.mean(times) * 1000, 1),
           "ms_total_min": round(min(times) * 1000, 1),
           "ms_total_max": round(max(times) * 1000, 1),
           "rtf": round(med / dur, 4), "x_realtime": round(dur / med, 2),
           "gpu": gpu, "peak": _peak()}

    # ---- shape-captured profiled pass: FLOPs + kernel times ----
    from torch.profiler import ProfilerActivity, profile
    from usvc._profiler.shape_capture import ShapeCapture

    cap = ShapeCapture()
    with cap, profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                      record_shapes=False) as prof:
        eng.convert(inp, spk=0, trans=0)
        torch.cuda.synchronize()

    ktab = _kernel_table(prof)
    total_us = sum(ktab.values())
    res["gpu_kernel_total_us"] = round(total_us, 1)
    res["profiled_pass_median_ratio"] = round(total_us / 1000 / med, 2)

    ops = [{"op": o.op, "shapes": [list(s) for s in o.shapes], "count": o.count,
            "flops_per_call": o.flops_per_call}
           for o in cap.compute_ops if o.flops_per_call]
    res["shape_ops_n"] = len(ops)
    res["roofline"] = build_roofline(ktab, ops, total_us)
    res["memory_roofline"] = memory_roofline(ktab, total_us)

    evs = [e for e in prof.key_averages() if e.self_device_time_total > 0]
    res["time_top15_ops"] = [{"op": e.key, "us": round(e.self_device_time_total, 1),
                              "count": e.count,
                              "pct": round(100 * e.self_device_time_total / total_us, 2)}
                             for e in sorted(evs, key=lambda x: -x.self_device_time_total)[:15]]
    try:
        raw = RESULTS / "infer_trace.txt"
        raw.write_text(prof.key_averages().table(sort_by="self_device_time_total", row_limit=150))
        res["trace_dump"] = str(raw)
    except Exception:
        pass
    return res


def nvtx_stages(config: str, ckpt: str, inp: str, out_dir: Path, name: str) -> dict:
    """Run usvc's own nsys pipeline -> NVTX stage split (extract / run_model / stitch)."""
    import subprocess
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "usvc.cli.profile", "infer", "--config", config,
           "--ckpt", ckpt, "--input", inp, "--output", str(out_dir), "--name", name]
    r = subprocess.run(cmd, capture_output=True, text=True)
    rep_json = out_dir / "report.json"
    if not rep_json.exists():
        return {"error": f"profile failed rc={r.returncode}", "stderr": r.stderr[-1500:]}
    return json.loads(rep_json.read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--nvtx", action="store_true", help="also run the nsys NVTX stage split")
    ap.add_argument("--out", default="infer.json")
    a = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    rep = run(a.config, a.ckpt, a.input, a.reps, a.warmup, a.half)
    if a.nvtx:
        rep["nvtx"] = nvtx_stages(a.config, a.ckpt, a.input, REPO / ".tmp" / "nsys_prof", "sovits_infer")
    print(json.dumps({k: v for k, v in rep.items() if k != "time_top15_ops"}, indent=1)[:5000])
    out = RESULTS / a.out
    old = json.loads(out.read_text()) if out.exists() and out.stat().st_size else {}
    old.update(rep)
    out.write_text(json.dumps(old, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
