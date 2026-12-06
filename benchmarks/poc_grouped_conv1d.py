"""task-21 PoC: validate + microbench Triton NHWC grouped conv1d fwd vs cudnn.

Shapes: disc-S chain at training batch B=96 (=2x48 real+fake stacked):
  layer0 conv(1,16,k15,s1)     T=10240
  layer1 conv(16,64,k41,s4,g4) T=2560
  layer2 conv(64,256,k41,s4,g16) T=640
  layer3 conv(256,1024,k41,s4,g64) T=160   <- dominant
  layer4 conv(1024,1024,k41,s4,g256) T=40
  layer5 conv(1024,1024,k5,s1)  T=40
  conv_post conv(1024,1,k3)     T=40

measures fwd-only kernel time under cuda-graph replay; numerics vs fp32 reference.
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

from usvc._triton.gdisc_conv import conv1d_grouped_fwd


def time_graph(fn, warmup=3, iters=30):
    torch.autograd.graph.set_override_stale_capture_stream(True)
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


LAYERS = [  # (cin, cout, k, stride, groups, t_in)
    (1, 16, 15, 1, 1, 10240),
    (16, 64, 41, 4, 4, 10240),
    (64, 256, 41, 4, 16, 2560),
    (256, 1024, 41, 4, 64, 640),
    (1024, 1024, 41, 4, 256, 160),
    (1024, 1024, 5, 1, 1, 40),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--out", default="benchmarks/results/task21_poc_grouped.json")
    a = ap.parse_args()

    import json
    torch.manual_seed(0)
    dt = torch.bfloat16 if a.dtype == "bf16" else torch.float16
    rows = []

    print(f"{'layer':42s} {'cudnn_ms':>9s} {'triton_ms':>10s} {'speedup':>8s} {'relerr':>9s}")
    for i, (cin, cout, k, stride, G, t_in) in enumerate(LAYERS):
        B = a.batch
        x = torch.randn(B, cin, t_in, device="cuda", dtype=dt)  # NCHW for cudnn
        cpg_in = cin // G
        w = torch.randn(cout, cpg_in, k, device="cuda", dtype=dt) * 0.05
        bias = torch.randn(cout, device="cuda", dtype=dt) * 0.01

        def cudnn_fwd():
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=False):
                F.conv1d(x, w, bias, stride=stride, padding=(k - 1) // 2, groups=G)

        pad = (k - 1) // 2
        ms_cudnn = time_graph(cudnn_fwd)

        xn = x.permute(0, 2, 1).contiguous()  # NHWC

        def triton_fwd():
            conv1d_grouped_fwd(xn, w, stride, pad, bias=bias, leaky_out=True)

        ms_triton = time_graph(triton_fwd)

        # numerics: fp32 reference
        xr = x.float()
        wr = w.float()
        ref = F.conv1d(xr, wr, bias.float(), stride=stride, padding=pad, groups=G)
        ref = F.leaky_relu(ref, 0.1)
        out_t = conv1d_grouped_fwd(xn, w, stride, pad, bias=bias, leaky_out=True).permute(0, 2, 1).float()
        out_c = F.leaky_relu(F.conv1d(x, w, bias, stride=stride, padding=pad, groups=G), 0.1).float()
        rel_t = ((out_t - ref).abs() / (ref.abs() + 1e-3)).max().item()
        rel_c = ((out_c - ref).abs() / (ref.abs() + 1e-3)).max().item()
        rows.append(dict(layer=i, cin=cin, cout=cout, k=k, stride=stride, groups=G, t_in=t_in,
                         cudnn_ms=ms_cudnn, triton_ms=ms_triton, speedup=ms_cudnn / ms_triton,
                         relerr_triton=rel_t, relerr_cudnn=rel_c))
        print(f"l{i} c{cin}->{cout} k{k} s{stride} g{G} T{t_in:6d}   {ms_cudnn:9.3f} {ms_triton:10.3f} "
              f"{ms_cudnn/ms_triton:8.2f}x {rel_t:9.2e} (cudnn {rel_c:.1e})")

    tot_c = sum(r["cudnn_ms"] for r in rows)
    tot_t = sum(r["triton_ms"] for r in rows)
    print(f"\nchain total fwd: cudnn {tot_c:.3f} ms | triton {tot_t:.3f} ms | {tot_c/tot_t:.2f}x")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(rows=rows, total_cudnn=tot_c, total_triton=tot_t), indent=2))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
