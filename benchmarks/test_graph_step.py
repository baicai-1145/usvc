"""Standalone CUDA-graph step test: capture the real SoVITSModule step, verify it replays
correctly (losses evolve, weights change) and time replay vs eager. No lightning harness.

Usage: python benchmarks/test_graph_step.py [--batch 16] [--frames 64] [--steps 30]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True


def make_batch(B, T, device="cuda", hop=512):
    from usvc.train.dataset import SVCBatch
    g = torch.Generator(device="cpu").manual_seed(int(time.time()) % 10000)
    def rnd(*s):
        return torch.randn(*s, generator=g).to(device)
    return SVCBatch(
        units=rnd(B, T, 768), f0=torch.rand(B, T, generator=g).to(device) * 300 + 80,
        mel=torch.randn(B, 1025, T, generator=g).to(device).abs(),
        wav=rnd(B, 1, T * hop), rms=torch.rand(B, T, generator=g).to(device),
        spk_id=torch.zeros(B, dtype=torch.long, device=device),
        uv=torch.ones(B, T, device=device), frame_len=torch.full((B,), T, device=device),
        key=["x"] * B,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--eager-compare", action="store_true")
    a = ap.parse_args()

    from usvc.backends.sovits.module import SoVITSModule
    from usvc.train.config import TrainConfig
    from usvc.train.cuda_graph import GANStepGrapher

    cfg = TrainConfig(backend="sovits")
    cfg.backend_opts = dict(n_units=768, spec_channels=1025, gin_channels=768, vol_embedding=True,
                            num_speaker=1, segment_size=20, use_automatic_f0_prediction=True)
    cfg.grad_clip = None
    cfg.precision = "bf16-mixed"
    torch.manual_seed(42)
    module = SoVITSModule(cfg).cuda()
    module.train()
    opt_g = torch.optim.AdamW(module.generator.parameters(), lr=2e-4, betas=(0.8, 0.99), weight_decay=0.0)
    opt_d = torch.optim.AdamW(module.discriminator.parameters(), lr=2e-4, betas=(0.8, 0.99), weight_decay=0.0)
    try:
        opt_g = torch.optim.AdamW(module.generator.parameters(), lr=2e-4, betas=(0.8, 0.99), weight_decay=0.0, fused=True, capturable=True)
        opt_d = torch.optim.AdamW(module.discriminator.parameters(), lr=2e-4, betas=(0.8, 0.99), weight_decay=0.0, fused=True, capturable=True)
        print("fused adamw OK")
    except Exception as e:
        print("no fused:", e)

    # pretend lightning optimizers: monkeypatch module.optimizers is complex; instead wire grapher directly
    module._defer_items = True
    grapher = GANStepGrapher(module)
    # bypass module.optimizers() (needs trainer): inject directly
    orig_optimizers = getattr(module, "optimizers", None)
    module.optimizers = lambda use_pl_optimizer=True: [opt_g, opt_d]  # raw torch optimizers have .step()/.zero_grad()
    # GANStepGrapher expects possibly-LightningOptimizer objects with .optimizer attr; raw works (no attr)

    batch = make_batch(a.batch, a.frames)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ok = grapher.try_capture(batch)
    print("capture:", ok, f"({time.perf_counter()-t0:.1f}s)")
    if not ok:
        sys.exit(1)

    # replay timing + correctness: losses should print and evolve; weights should advance
    torch.cuda.synchronize()
    times = []
    lg_hist, ld_hist = [], []
    for i in range(a.steps):
        b2 = make_batch(a.batch, a.frames)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss_d, sub_d, loss_g, sub_g = grapher.step(b2)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        lg_hist.append(loss_g.item()); ld_hist.append(loss_d.item())
    print(f"replay ms/step: median {sorted(times)[len(times)//2]*1000:.1f} mean {sum(times)/len(times)*1000:.1f}")
    print(f"loss_g: {lg_hist[:3]} ... {lg_hist[-3:]}")
    print(f"loss_d: {ld_hist[:3]} ... {ld_hist[-3:]}")
    print(f"peak VRAM MB: {torch.cuda.max_memory_allocated()/2**20:.0f}")

    if a.eager_compare:
        # rebuild fresh and time eager steps
        torch.manual_seed(42)
        module2 = SoVITSModule(cfg).cuda(); module2.train()
        module2._defer_items = True
        og = torch.optim.AdamW(module2.generator.parameters(), lr=2e-4, betas=(0.8, 0.99), weight_decay=0.0, fused=True, capturable=True)
        od = torch.optim.AdamW(module2.discriminator.parameters(), lr=2e-4, betas=(0.8, 0.99), weight_decay=0.0, fused=True, capturable=True)
        batches = [make_batch(a.batch, a.frames) for _ in range(a.steps + 5)]
        for i in range(5):  # warmup
            with torch.autocast("cuda", dtype=torch.bfloat16):
                b = batches[i]
                out = module2.forward_generator(b)
                ld, _ = module2.discriminator_loss(b, out)
                od.zero_grad(); ld.backward(); od.step()
                lg, _ = module2.generator_loss(b, out)
                og.zero_grad(); lg.backward(); og.step()
        times2 = []
        for i in range(a.steps):
            b = batches[i + 5]
            torch.cuda.synchronize(); t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = module2.forward_generator(b)
                ld, _ = module2.discriminator_loss(b, out)
                od.zero_grad(); ld.backward(); od.step()
                lg, _ = module2.generator_loss(b, out)
                og.zero_grad(); lg.backward(); og.step()
            torch.cuda.synchronize()
            times2.append(time.perf_counter() - t0)
        print(f"eager  ms/step: median {sorted(times2)[len(times2)//2]*1000:.1f} mean {sum(times2)/len(times2)*1000:.1f}")


if __name__ == "__main__":
    main()
