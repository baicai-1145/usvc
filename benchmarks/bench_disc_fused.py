"""task-21 perf: fused disc chain fwd+bwd vs eager, graph-replay, training shapes.

Compares per-discriminator instance cost (discS + discP2) and total MPD step contribution.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

from usvc.backends.sovits.model import DiscriminatorS, DiscriminatorP
from usvc._triton.disc_chain import install_fused_discriminator


def time_graph(fn, warmup=3, iters=20):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--seg", type=int, default=10240)
    ap.add_argument("--out", default="benchmarks/results/task21_fused_perf.json")
    a = ap.parse_args()

    torch.manual_seed(42)
    B, T = a.batch, a.seg
    rows = {}
    for cls, kwargs, name in [(DiscriminatorS, dict(), "discS"), (DiscriminatorP, dict(period=2), "discP2"),
                              (DiscriminatorP, dict(period=11), "discP11")]:
        torch.manual_seed(42)
        base = cls(use_spectral_norm=False, **kwargs).cuda().train()
        fused = cls(use_spectral_norm=False, **kwargs).cuda().train()
        fused.load_state_dict(base.state_dict())

        class Shell(torch.nn.Module):
            def __init__(self, d):
                super().__init__()
                self.discriminators = torch.nn.ModuleList([d])
        shell = Shell(fused)
        install_fused_discriminator(shell)

        x = torch.randn(B, 1, T, device="cuda") * 0.5

        def mk(mod):
            def fn():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, fm = mod(x)
                    loss = logits.float().abs().mean()
                    for f in fm:
                        loss = loss + f.float().abs().mean()
                loss.backward()
            return fn

        ms_eager = time_graph(mk(base))
        torch.cuda.empty_cache()
        ms_fused = time_graph(mk(fused))
        rows[name] = dict(eager_ms=ms_eager, fused_ms=ms_fused, speedup=ms_eager / ms_fused)
        print(f"{name}: eager {ms_eager:.2f} ms | fused {ms_fused:.2f} ms | {ms_eager/ms_fused:.2f}x")
        del base, fused, shell
        torch.cuda.empty_cache()

    # estimate MPD total: discS + P(2,3,5,7,11); P-instance cost assumed similar per period (conservative: P2 measured)
    print()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=2))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
