"""task-21 measurement phase: discriminator cost anatomy under CUDA-graph-replay.

What is measured (all process-isolated, exclusive GPU, bf16 autocast):
  A. D-loss path fwd+bwd exactly as training:  MPD(real[B,1,T], fake[B,1,T]) -> lsgan loss -> backward
     (T = 10240 = segment_size*hop, the real training segment length)
  B. G-loss D fwd-only path (fm/gan logits) — inference-mode forward of the same chain
  C. Full-step breakdown via torch.profiler: per-kernel-class split for conv1d-grouped (S),
     conv2d (P), elementwise glue, weight-norm recompute — inside a REAL training step (b48/f128)
  D. Isolated per-layer fwd+bwd profile of DiscriminatorS and one DiscriminatorP.

methodology: all timings are CUDA-graph-replay kernel time (launch overhead eliminated,
the training truth per task-20 methodology). eager numbers reported only for reference.

usage: python benchmarks/bench_disc_chain.py --batch 48 --frames 128
"""
from __future__ import annotations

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


def time_graph_replay(fn, warmup=3, iters=20):
    """Capture fn() (no args) into a cuda graph; return mean ms of graph.replay()."""
    torch.autograd.graph.set_override_stale_capture_stream(True)
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    # time
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    start.record()
    for _ in range(iters):
        g.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def time_eager(fn, warmup=3, iters=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def kernel_class_table(prof, label, n_iter):
    evts = prof.key_averages()
    rows = []
    total = 0.0
    for e in evts:
        t = e.self_device_time_total
        if t <= 0:
            continue
        total += t
        rows.append((e.key, t / n_iter, e.count / n_iter))
    rows.sort(key=lambda r: -r[1])
    print(f"\n=== {label}: total device kernel time {total/n_iter/1000:.3f} ms/iter ===")
    print(f"{'kernel':100s} {'us/iter':>9s} {'n/iter':>7s}")
    for k, t, c in rows[:22]:
        print(f"{k[:100]:100s} {t:9.0f} {c:7.1f}")
    out = [{"kernel": k, "us_per_iter": t, "count_per_iter": c} for k, t, c in rows]
    return {"total_us": total / n_iter, "kernels": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--frames", type=int, default=128)
    ap.add_argument("--seg", type=int, default=10240, help="waveform segment length (20 frames x 512 hop)")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--out", default="benchmarks/results/task21_disc_anatomy.json")
    a = ap.parse_args()

    results = {}
    torch.manual_seed(0)

    from usvc.backends.sovits.model import MultiPeriodDiscriminator, DiscriminatorS, DiscriminatorP

    B, T = a.batch, a.seg
    disc = MultiPeriodDiscriminator(use_spectral_norm=False).cuda().train()
    x_real = torch.randn(B, 1, T, device="cuda", requires_grad=True)
    x_fake = torch.randn(B, 1, T, device="cuda", requires_grad=True)

    def d_loss_fwd_bwd():
        import torch.nn.functional as F
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rl, fl, _, _ = disc(x_real, x_fake)
            loss = 0.0
            for dr, df in zip(rl, fl):
                loss = loss + F.mse_loss(dr, torch.ones_like(dr)) + F.mse_loss(df, torch.zeros_like(df))
        loss.backward()

    def g_loss_fwd_only():
        # G-loss D fwd (requires grad through fake input) — forward only, no backward
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rl, fl, rf, ff = disc(x_real.detach(), x_fake)

    # weights need grads
    for p in disc.parameters():
        p.requires_grad_(True)

    ms_eager = time_eager(d_loss_fwd_bwd)
    ms_graph = time_graph_replay(d_loss_fwd_bwd, iters=a.iters)
    ms_gfwd = time_graph_replay(g_loss_fwd_only, iters=a.iters)
    print(f"D-loss fwd+bwd: eager {ms_eager:.2f} ms | graph-replay {ms_graph:.2f} ms")
    print(f"G-loss D fwd-only (graph): {ms_gfwd:.2f} ms")
    print(f"=> disc total per training step (D fwd+bwd + G fwd): ~{ms_graph + ms_gfwd:.2f} ms")
    results["d_loss_fwd_bwd"] = {"eager_ms": ms_eager, "graph_ms": ms_graph}
    results["g_loss_fwd_only_graph_ms"] = ms_gfwd
    results["disc_step_total_ms"] = ms_graph + ms_gfwd
    results["batch"] = B
    results["seg"] = T

    # ---- full training step profile for per-kernel-class attribution ----
    from usvc.backends.sovits.module import SoVITSModule
    from usvc.train.config import TrainConfig
    from benchmarks.test_graph_step import make_batch

    cfg = TrainConfig(backend="sovits")
    cfg.backend_opts = dict(n_units=768, spec_channels=1025, gin_channels=768, vol_embedding=True,
                            num_speaker=1, segment_size=20, use_automatic_f0_prediction=True)
    cfg.grad_clip = None
    torch.manual_seed(42)
    m = SoVITSModule(cfg).cuda().train()
    m._defer_items = True
    og = torch.optim.AdamW(m.generator.parameters(), lr=2e-4, betas=(0.8, 0.99), weight_decay=0.0,
                           fused=True, capturable=True)
    od = torch.optim.AdamW(m.discriminator.parameters(), lr=2e-4, betas=(0.8, 0.99), weight_decay=0.0,
                           fused=True, capturable=True)
    b0 = make_batch(a.batch, a.frames)

    def one_step(batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = m.forward_generator(batch)
            ld, _ = m.discriminator_loss(batch, out)
            od.zero_grad(set_to_none=False); ld.backward(); od.step()
            lg, _ = m.generator_loss(batch, out)
            og.zero_grad(set_to_none=False); lg.backward(); og.step()

    for _ in range(3):
        one_step(b0)
    torch.cuda.synchronize()

    n_prof = 2
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(n_prof):
            one_step(b0)
        torch.cuda.synchronize()
    results["full_step_profile"] = kernel_class_table(prof, f"full step b{a.batch}/f{a.frames} (eager, kernel-time)", n_prof)

    # ---- isolated per-layer breakdown of DiscriminatorS (grouped conv1d) ----
    del m
    torch.cuda.empty_cache()
    ds = DiscriminatorS(use_spectral_norm=False).cuda().train()
    xin = torch.randn(B, 1, T, device="cuda", requires_grad=True)

    def ds_fwd_bwd():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y, fmap = ds(xin)
        loss = 0.0
        for f in fmap:
            loss = loss + f.float().abs().mean()
        loss = loss + y.float().abs().mean()
        loss.backward()

    ms_ds = time_graph_replay(ds_fwd_bwd, iters=a.iters)
    print(f"\nDiscriminatorS alone fwd+bwd (graph): {ms_ds:.2f} ms")
    results["discS_fwd_bwd_graph_ms"] = ms_ds

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof2:
        for _ in range(n_prof):
            ds_fwd_bwd()
        torch.cuda.synchronize()
    results["discS_profile"] = kernel_class_table(prof2, "DiscriminatorS fwd+bwd (eager)", n_prof)

    # ---- isolated DiscriminatorP(2) ----
    dp = DiscriminatorP(2, use_spectral_norm=False).cuda().train()
    xin2 = torch.randn(B, 1, T, device="cuda", requires_grad=True)

    def dp_fwd_bwd():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y, fmap = dp(xin2)
        loss = 0.0
        for f in fmap:
            loss = loss + f.float().abs().mean()
        loss = loss + y.float().abs().mean()
        loss.backward()

    ms_dp = time_graph_replay(dp_fwd_bwd, iters=a.iters)
    print(f"\nDiscriminatorP(2) alone fwd+bwd (graph): {ms_dp:.2f} ms")
    results["discP2_fwd_bwd_graph_ms"] = ms_dp

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof3:
        for _ in range(n_prof):
            dp_fwd_bwd()
        torch.cuda.synchronize()
    results["discP2_profile"] = kernel_class_table(prof3, "DiscriminatorP(2) fwd+bwd (eager)", n_prof)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
