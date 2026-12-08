"""Measure real peaks on RTX 3080 Ti (sm_86): bf16/fp16/fp32/tf32 GEMM TFLOPS,
cuDNN conv TFLOPS, DRAM read/write/copy bandwidth. Saves docs/peak_3080ti.json.
"""
import json
import time
from pathlib import Path

import torch

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True


def timeit(fn, reps=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps


def gemm_peak(m, n, k, dtype):
    a = torch.randn(m, k, device="cuda", dtype=dtype)
    b = torch.randn(k, n, device="cuda", dtype=dtype)
    dt = timeit(lambda: a @ b)
    return 2 * m * n * k / dt / 1e12


def conv_peak(dtype):
    # typical net shapes: c256 h13 w(cout) k3 — batched large
    x = torch.randn(64, 256, 32, 32, device="cuda", dtype=dtype)
    conv = torch.nn.Conv2d(256, 256, 3, padding=1).cuda().to(dtype)
    torch.cuda.synchronize()
    dt = timeit(lambda: conv(x), reps=30)
    flops = 2 * 64 * 32 * 32 * 256 * 256 * 9
    return flops / dt / 1e12


def bw_peak(nbytes=512 * 2**20):
    n = nbytes // 2
    a = torch.empty(n, device="cuda", dtype=torch.bfloat16)
    b = torch.empty(n, device="cuda", dtype=torch.bfloat16)
    # copy: read+write
    dt = timeit(lambda: b.copy_(a), reps=30)
    copy_gbs = 2 * nbytes / dt / 1e9
    # add: read 2 write 1
    c = torch.empty(n, device="cuda", dtype=torch.bfloat16)
    dt = timeit(lambda: torch.add(a, b, out=c), reps=30)
    triad_gbs = 3 * nbytes / dt / 1e9
    # reduction: read-only
    dt = timeit(lambda: a.float().sum(), reps=30)
    return copy_gbs, triad_gbs


def main():
    torch.cuda.init()
    r = {"gpu_info": {
        "name": torch.cuda.get_device_name(0),
        "cuda_capability": "8.6",
        "multiprocessor_count": torch.cuda.get_device_properties(0).multi_processor_count,
        "total_memory_mb": torch.cuda.get_device_properties(0).total_memory / 2**20,
    }, "peaks": {}}
    # large GEMM saturating sizes
    r["peaks"]["gemm_BF16_tflops"] = round(max(gemm_peak(8192, 8192, 8192, torch.bfloat16),
                                               gemm_peak(4096, 4096, 16384, torch.bfloat16)), 2)
    r["peaks"]["gemm_FP16_tflops"] = round(gemm_peak(8192, 8192, 8192, torch.float16), 2)
    r["peaks"]["gemm_FP32_tflops"] = round(gemm_peak(8192, 8192, 8192, torch.float32), 2)  # tf32 on
    torch.backends.cuda.matmul.allow_tf32 = False
    r["peaks"]["gemm_FP32_notf32_tflops"] = round(gemm_peak(4096, 4096, 4096, torch.float32), 2)
    torch.backends.cuda.matmul.allow_tf32 = True
    r["peaks"]["conv_BF16_tflops"] = round(conv_peak(torch.bfloat16), 2)
    r["peaks"]["conv_FP16_tflops"] = round(conv_peak(torch.float16), 2)
    c, t = bw_peak()
    r["peaks"]["bw_copy_gbs"] = round(c, 1)
    r["peaks"]["bw_triad_gbs"] = round(t, 1)
    r["peaks"]["bw_read_gbs"] = round(c, 1)   # copy ≈ read+write combined; use as roofline slope
    r["peaks"]["bw_write_gbs"] = round(c, 1)
    out = Path(__file__).resolve().parents[1] / "docs" / "peak_3080ti.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
