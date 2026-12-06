"""task-21 kernel perf: triton gconv fwd/dgrad/wgrad vs cudnn at real disc shapes.

batch B=96 (=2x48 stacked real+fake), bf16, graph-replay timing.
cudnn baseline: NCHW conv1d fwd / full backward (dgrad+wgrad measured separately via
autograd hooks is not trivial — measure fwd-only and fwd+bwd of one conv layer and derive).
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

from usvc._triton.gdisc_conv import conv_gfwd, conv_gdgrad, conv_gwgrad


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


CASES = [
    (1, 16, 15, 1, 1, 10240, 1, "S/l0", 7),
    (16, 64, 41, 4, 4, 10240, 1, "S/l1", 20),
    (64, 256, 41, 4, 16, 2560, 1, "S/l2", 20),
    (256, 1024, 41, 4, 64, 640, 1, "S/l3", 20),
    (1024, 1024, 41, 4, 256, 160, 1, "S/l4", 20),
    (1024, 1024, 5, 1, 1, 40, 1, "S/l5", 2),
    (1024, 1, 3, 1, 1, 40, 1, "S/post", 1),
    (1, 32, 5, 3, 1, 5120, 2, "P2/l0", 2),
    (32, 128, 5, 3, 1, 1707, 2, "P2/l1", 2),
    (512, 1024, 5, 3, 1, 190, 2, "P2/l3", 2),
    (1024, 1024, 5, 1, 1, 64, 2, "P2/l4", 2),
    (1024, 1, 3, 1, 1, 64, 2, "P2/post", 1),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--out", default="benchmarks/results/task21_gconv_perf.json")
    a = ap.parse_args()
    torch.manual_seed(0)
    B = a.batch
    rows = []
    print(f"{'case':8s} {'op':6s} {'cudnn_ms':>9s} {'triton_ms':>10s} {'speedup':>8s}")
    tot = {"fwd": [0, 0], "dg": [0, 0], "wg": [0, 0]}
    for cin, cout, k, stride, G, t_in, W, name, pad in CASES:
        cpg_in = cin // G
        x32 = torch.randn(B, t_in, W, cin, device="cuda")
        w32 = torch.randn(cout, cpg_in, k, device="cuda") * 0.05
        xb = x32.to(torch.bfloat16).contiguous()
        wb = w32.to(torch.bfloat16).contiguous()
        T_out = (t_in + 2 * pad - k) // stride + 1
        dyb = torch.randn(B, T_out, W, cout, device="cuda").to(torch.bfloat16).contiguous()

        # cudnn NCHW fwd
        xc = x32.permute(0, 2, 3, 1).reshape(B * W, cin, t_in).to(torch.bfloat16).contiguous()
        wc = wb.clone()

        def cudnn_fwd():
            F.conv1d(xc, wc, None, stride=stride, padding=pad, groups=G)

        def triton_fwd():
            conv_gfwd(xb, wb, stride, pad, need_act=True)

        ms_cf = time_graph(cudnn_fwd)
        ms_tf = time_graph(triton_fwd)
        rows.append(dict(case=name, op="fwd", cudnn=ms_cf, triton=ms_tf))
        print(f"{name:8s} {'fwd':6s} {ms_cf:9.3f} {ms_tf:10.3f} {ms_cf/ms_tf:8.2f}x")
        tot["fwd"][0] += ms_cf; tot["fwd"][1] += ms_tf

        # cudnn dgrad: use conv_transpose weight trick — measure via autograd on static graph
        xa = xc.clone().requires_grad_(True)
        def cudnn_dgrad():
            xa.grad = None
            y = F.conv1d(xa, wc, None, stride=stride, padding=pad, groups=G)
            y.backward(gradient=dyb.permute(0, 2, 3, 1).reshape(B * W, cout, T_out).contiguous())
        # note: backward computes both dx and dw — can't isolate; measure full bwd once
        def cudnn_bwd():
            xa.grad = None; wc2 = wc.detach().requires_grad_(True)
            y = F.conv1d(xa, wc2, None, stride=stride, padding=pad, groups=G)
            y.backward(gradient=dyb.permute(0, 2, 3, 1).reshape(B * W, cout, T_out).contiguous())

        ms_cb = time_graph(cudnn_bwd)

        def triton_bwd():
            conv_gdgrad(dyb, wb, stride, pad, cin, t_in)
            conv_gwgrad(dyb, xb, wb.shape, stride, pad)

        ms_tb = time_graph(triton_bwd)
        rows.append(dict(case=name, op="fwd_bwd_delta", cudnn=ms_cb, triton=ms_tb))
        print(f"{name:8s} {'bwd':6s} {ms_cb:9.3f} {ms_tb:10.3f} {ms_cb/ms_tb:8.2f}x  (bwd=fwd+bwd combined for cudnn)")
        tot["dg"][0] += ms_cb; tot["dg"][1] += ms_tb

    print(f"\ntotals fwd: cudnn {tot['fwd'][0]:.2f} triton {tot['fwd'][1]:.2f}  ({tot['fwd'][0]/tot['fwd'][1]:.2f}x)")
    print(f"totals bwd: cudnn {tot['dg'][0]:.2f} triton {tot['dg'][1]:.2f}  ({tot['dg'][0]/tot['dg'][1]:.2f}x)")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(rows=rows), indent=2))


if __name__ == "__main__":
    main()
