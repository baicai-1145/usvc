"""task-20: per-stage ResBlock conv-vs-glue anatomy at REAL training shapes.

One ResBlock1 (3 conv pairs, k in {3,7,11}) fwd+bwd at each decoder stage shape
(B, C, T). Kernel-time split: cudnn conv / transpose / elementwise-glue, using
torch.profiler CUDA events. This is the direct input to the fusion ceiling
estimate: glue is what epilogue fusion removes entirely; conv time at
memory-bound stages is what a fused conv can reduce beyond glue removal.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch
import torch.nn.functional as F
from torch.nn import Conv1d
from torch.nn.utils import weight_norm

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

CONV_KW = ("conv", "cudnn", "xmma", "cutlass", "implicit_convolve", "dgrad", "wgrad")
TRANSP_KW = ("nchwtonhwc", "nhwctonchw")


def make_resblock1(C, device="cuda"):
    """ResBlock1 exactly as sovits: 3 pairs, k=(3,7,11), dilations (1,3,5)."""
    from usvc.nn._commons import get_padding, init_weights
    import torch.nn as nn

    class RB(torch.nn.Module):
        def __init__(self):
            super().__init__()
            ks = (3, 7, 11); dils = ((1, 3, 5), (1, 3, 5), (1, 3, 5))
            self.convs1 = nn.ModuleList()
            self.convs2 = nn.ModuleList()
            for k, ds in zip(ks, dils):
                for d in ds:
                    self.convs1.append(weight_norm(Conv1d(C, C, k, 1, dilation=d, padding=get_padding(k, d))))
                for _ in range(3):
                    self.convs2.append(weight_norm(Conv1d(C, C, k, 1, dilation=1, padding=get_padding(k, 1))))

        def forward(self, x):
            for c1, c2 in zip(self.convs1, self.convs2):
                x = c2(F.leaky_relu(c1(F.leaky_relu(x, 0.1)), 0.1)) + x
            return x
    # NOTE: real ResBlock1 uses SAME kernel size within one resblock (3 pairs per
    # resblock, one resblock per kernel size). We model ONE resblock = 3 pairs at k=3.
    return RB().to(device)


def make_real_resblock1(C, k=3, dilations=(1, 3, 5), device="cuda"):
    """Exact clone of sovits ResBlock1: 3 pairs, all kernel size k, dilated (1,3,5)."""
    from usvc.nn._commons import get_padding
    import torch.nn as nn

    class RB(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.convs1 = nn.ModuleList(
                weight_norm(Conv1d(C, C, k, 1, dilation=d, padding=get_padding(k, d))) for d in dilations)
            self.convs2 = nn.ModuleList(
                weight_norm(Conv1d(C, C, k, 1, dilation=1, padding=get_padding(k, 1))) for _ in range(3))

        def forward(self, x):
            for c1, c2 in zip(self.convs1, self.convs2):
                x = c2(F.leaky_relu(c1(F.leaky_relu(x, 0.1)), 0.1)) + x
            return x
    return RB().to(device)


def profile_rb(rb, B, C, T, iters=8, amp=True):
    x0 = torch.randn(B, C, T, device="cuda", requires_grad=True)

    def step():
        x0.grad = None
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if amp else torch.no_grad()
        if amp:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = rb(x0)
                loss = y.float().abs().mean()
        else:
            y = rb(x0)
            loss = y.abs().mean()
        loss.backward()

    for _ in range(4):
        step()
    torch.cuda.synchronize()
    prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA])
    with prof:
        for _ in range(iters):
            step()
        torch.cuda.synchronize()
    evts = prof.key_averages()
    total = conv = transp = glue = 0.0
    glue_names = {}
    for e in evts:
        t = e.self_device_time_total
        if t <= 0:
            continue
        total += t
        kl = e.key.lower()
        if any(w in kl for w in TRANSP_KW):
            transp += t
        elif any(w in kl for w in CONV_KW) or "aten::conv" in kl or "aten::cudnn" in kl:
            conv += t
        else:
            glue += t
            # bucket glue by op
            key = e.key[:60]
            glue_names[key] = glue_names.get(key, 0.0) + t
    return dict(total_us=total / iters, conv_us=conv / iters, transp_us=transp / iters,
                glue_us=glue / iters, glue_top=sorted(glue_names.items(), key=lambda kv: -kv[1])[:8])


def main():
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 48
    # stage shapes: (C, T) after each upsample at segment 20 frames = 10240 samples
    stages = [(256, 640), (128, 1280), (64, 2560), (32, 5120), (16, 10240)]
    out = {}
    print(f"B={B}, ResBlock1 k=3 (one resblock of 3 pairs) fwd+bwd, bf16 autocast")
    print(f"{'C':>4s} {'T':>6s} {'total':>8s} {'conv':>8s} {'transp':>8s} {'glue':>8s} {'glue%':>6s} {'(g+t)%':>7s} {'ceiling':>8s}")
    for C, T in stages:
        rb = make_real_resblock1(C)
        r = profile_rb(rb, B, C, T)
        tot, conv, tr, gl = r["total_us"], r["conv_us"], r["transp_us"], r["glue_us"]
        ceil_ = tot / max(conv - tr, 1)
        print(f"{C:>4d} {T:>6d} {tot:8.0f} {conv:8.0f} {tr:8.0f} {gl:8.0f} {gl/tot*100:5.1f}% {(gl+tr)/tot*100:6.1f}% {ceil_:7.2f}x")
        out[f"C{C}_T{T}"] = r
        del rb
        torch.cuda.empty_cache()
    # also per-kernel-size at the worst stage to see k=7/11 cost structure
    for k in (7, 11):
        C, T = 16, 10240
        rb = make_real_resblock1(C, k=k, dilations=(1, 3, 5) if k == 3 else (tuple(d * (k // 3) or 1 for d in (1, 3, 5))))
        r = profile_rb(rb, B, C, T)
        print(f"k={k} C{C} T{T}: total {r['total_us']:.0f} conv {r['conv_us']:.0f} glue {r['glue_us']:.0f}")
        out[f"k{k}_C{C}_T{T}"] = r
        del rb
        torch.cuda.empty_cache()
    Path(".tmp/task20").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(".tmp/task20/resblock_stage_anatomy.json", "w"), indent=1)
    # glue detail for the biggest stage
    print("\nglue breakdown C16 T10240:", json.dumps(out["C16_T10240"]["glue_top"], indent=1)[:800])


if __name__ == "__main__":
    main()
