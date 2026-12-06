"""task-20 measurement: precise glue-vs-conv breakdown to validate the 1.2-1.5x fusion estimate.

Two measurements at the real training config:
1. Full training step with record_shapes=True: attribute conv GPU time by input shape
   (channel width x time resolution) to see how much conv time sits at memory-bound
   low-channel waveform-rate stages vs compute-bound ch256 stages.
2. Decoder (Generator) isolated fwd+bwd: cudnn conv kernel time vs total kernel time
   => exact glue fraction inside the part a fused conv+activation+residual kernel
   could ever remove. Same for the discriminators.

Usage: python benchmarks/measure_fusion_ceiling.py --batch 48 --frames 128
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

CONV_KEYWORDS = ("conv", "cudnn", "xmma", "cutlass", "implicit_convolve", "nchw", "nhwc", "dgrad", "wgrad")
TRANSPOSE_KEYS = ("nchwtonhwc", "nhwctonchw")


def is_conv_kernel(name: str) -> bool:
    k = name.lower()
    return any(w in k for w in CONV_KEYWORDS)


def is_transpose(name: str) -> bool:
    return any(w in name.lower() for w in TRANSPOSE_KEYS)


def kernel_events(prof):
    """yield (name, self_us) for device kernels from the chrome trace events."""
    for e in prof.events():
        if e.device_type is not None and str(e.device_type) == "DeviceType.CUDA" and e.self_device_time_total > 0:
            yield e.name, e.self_device_time_total


def summarize_kernels(prof, label, n_steps):
    evts = prof.key_averages()
    total = sum(e.self_device_time_total for e in evts if e.self_device_time_total > 0)
    conv = transp = glue = 0.0
    conv_rows = []
    for e in evts:
        t = e.self_device_time_total
        if t <= 0:
            continue
        if is_transpose(e.key):
            transp += t
        elif is_conv_kernel(e.key):
            conv += t
            conv_rows.append((e.key, t, e.count))
        else:
            glue += t
    out = {
        "label": label,
        "total_us_per_step": total / n_steps,
        "conv_us": conv / n_steps,
        "transpose_us": transp / n_steps,
        "glue_us": glue / n_steps,
        "conv_share": conv / total if total else 0,
        "glue_plus_transpose_share": (glue + transp) / total if total else 0,
    }
    print(f"\n=== {label} (per step) ===")
    print(f"total {total/n_steps/1000:.2f} ms | conv-pure {(conv-transp)/n_steps/1000:.2f} ms | "
          f"transpose {transp/n_steps/1000:.2f} ms | glue {glue/n_steps/1000:.2f} ms")
    print(f"conv(wo transpose) share {(conv-transp)/total*100:.1f}% | eliminable ceiling "
          f"(glue+transpose) {(glue+transp)/total*100:.1f}% => max speedup if conv time UNCHANGED: "
          f"{total/(conv-transp+1e-9):.2f}x (upper bound, assumes ALL glue removable & conv == cudnn)")
    conv_rows.sort(key=lambda r: -r[1])
    print(f"{'conv kernel':90s} {'calls':>6s} {'us/step':>9s}")
    for k, t, c in conv_rows[:12]:
        print(f"{k[:90]:90s} {c:6d} {t/n_steps:9.0f}")
    return out, conv_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--frames", type=int, default=128)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--out", default=".tmp/task20/measure_fusion_ceiling.json")
    a = ap.parse_args()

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
    og = torch.optim.AdamW(m.generator.parameters(), lr=2e-4, betas=(0.8, 0.99), weight_decay=0.0, fused=True)
    od = torch.optim.AdamW(m.discriminator.parameters(), lr=2e-4, betas=(0.8, 0.99), weight_decay=0.0, fused=True)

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

    results = {}

    # ---- measurement 1: full step, shape-attributed conv time ----
    prof = torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=True)
    with prof:
        for _ in range(a.steps):
            one_step(b0)
        torch.cuda.synchronize()
    summ, _ = summarize_kernels(prof, f"full step b{a.batch}/f{a.frames}", a.steps)
    results["full_step"] = summ

    # shape attribution for aten conv ops (cpu-side op events carry shapes; use key_averages with shapes)
    print("\nconv aten ops by input shape (gpu us/step):")
    shape_rows = []
    for e in prof.key_averages(group_by_input_shape=True):
        if e.self_device_time_total > 0 and ("conv" in e.key.lower()):
            shape_rows.append((e.key, str(e.input_shapes), e.self_device_time_total / a.steps, e.count / a.steps))
    shape_rows.sort(key=lambda r: -r[2])
    for k, s, t, c in shape_rows[:20]:
        print(f"  {t:9.0f} us  x{c:.0f}  {k[:40]:40s} {s[:110]}")
    results["conv_by_shape"] = [{"op": k, "shapes": s, "us": t, "calls": c} for k, s, t, c in shape_rows]

    # ---- measurement 2: decoder Generator isolated fwd+bwd ----
    gen = m.generator.dec  # SoVITSModule.generator == SoVITSModel; .dec == NSF-HiFiGAN Generator
    print(f"\ndecoder module: {type(gen).__name__}")
    inter, gin = 192, 768  # configs/sovits.yaml backend_opts
    seg = 20  # segment_size frames: the decoder ALWAYS sees this length regardless of max_frames
    x = torch.randn(a.batch, inter, seg, device="cuda", dtype=torch.float32, requires_grad=True)
    f0 = (torch.rand(a.batch, seg, device="cuda") * 200 + 100)
    g = torch.randn(a.batch, gin, 1, device="cuda")

    def dec_step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            wav = gen(x, f0, g)
            loss = wav.float().abs().mean()
        loss.backward()
        x.grad = None

    for _ in range(3):
        dec_step()
    torch.cuda.synchronize()
    prof2 = torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
    with prof2:
        for _ in range(a.steps):
            dec_step()
        torch.cuda.synchronize()
    summ2, conv_rows2 = summarize_kernels(prof2, "decoder Generator fwd+bwd (isolated)", a.steps)
    results["decoder"] = summ2
    torch.cuda.synchronize()

    # ---- measurement 3: discriminators isolated ----
    try:
        disc = m.discriminator
        if disc is not None:
            wavlen = 20 * 512  # segment_size * hop
            y = torch.randn(a.batch, 1, wavlen, device="cuda", requires_grad=True)
            yh = torch.randn(a.batch, 1, wavlen, device="cuda")

            def disc_step():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y_rs, y_gs, fm_r, fm_g = disc(y, yh.detach())
                    loss = sum(o.float().mean() for o in y_rs + y_gs)
                loss.backward()
                y.grad = None

            for _ in range(3):
                disc_step()
            torch.cuda.synchronize()
            prof3 = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
            with prof3:
                for _ in range(a.steps):
                    disc_step()
                torch.cuda.synchronize()
            summ3, _ = summarize_kernels(prof3, "discriminator fwd+bwd (isolated)", a.steps)
            results["discriminator"] = summ3
    except Exception as ex:
        print(f"discriminator isolated measurement failed: {ex}")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(results, indent=1))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
