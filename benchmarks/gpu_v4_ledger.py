"""GPU-v4 Step-1 ledger: real MFU & bandwidth accounting for all 7 backends.

For each backend at its gpu-v3 tuned config:
  1. capture the full CUDA-graph step (production regime) -> ms/step, x-rt, VRAM
  2. profile N eager steps with shapes -> attribute every CUDA kernel to its
     originating aten op via correlation ids -> per-step FLOPs (exact fwd GEMM/conv,
     2x bwd) and DRAM bytes
  3. report achieved TFLOPS (vs measured peaks in docs/peak_3080ti.json), MFU%,
     effective bandwidth GB/s (vs measured ~817 GB/s copy ceiling), and the top-10
     hottest CUDA kernels / aten ops split into gemm / conv / elementwise /
     copy-transpose / reduce / other.

Usage: python benchmarks/gpu_v4_ledger.py [--backend sovits] [--steps 8] [--json .tmp/ledger.json]
"""
from __future__ import annotations

import argparse
import gzip
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import json
import statistics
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

PEAKS = json.loads((REPO / "docs" / "peak_3080ti.json").read_text())["peaks"]
PEAK_TFLOPS = PEAKS["gemm_BF16_tflops"]      # 70.8 measured
PEAK_BW_GBS = PEAKS["bw_triad_gbs"]          # ~823 measured ceiling

# gpu-v3 tuned (batch, frames) per backend
CONFIGS = {
    "sovits":         dict(batch=40,  frames=256),
    "rvc":            dict(batch=24,  frames=512),
    "rift_dit":       dict(batch=96,  frames=256),
    "ddsp6":          dict(batch=96,  frames=256),
    "diffusion":      dict(batch=128, frames=344),
    "reflow_vae":     dict(batch=256, frames=344),
    "reflow_shallow": dict(batch=192, frames=344),
}
CFG_YAML = {b: REPO / "configs" / f"{b}.yaml" for b in
            ("sovits", "rvc", "ddsp6", "diffusion", "reflow_vae", "reflow_shallow")}
CFG_YAML["rift_dit"] = REPO / "configs" / "rift_dit_pretrain.yaml"

SR, HOP = 44100, 512


# mel layout per backend: gan backends use the [B,C,T] linear posterior spec
# (sovits 1025 / rvc per n_fft config), flow backends consume [B,T,128] mel.
MEL_SPEC = {
    "sovits": 1025, "rvc": 1025,
}


def make_batch(B, T, backend, device="cuda"):
    from usvc.train.dataset import SVCBatch
    g = torch.Generator(device="cpu").manual_seed(int(time.time()) % 10000)
    def rnd(*s):
        return torch.randn(*s, generator=g).to(device)
    if backend in MEL_SPEC:
        mel = torch.randn(B, MEL_SPEC[backend], T, generator=g).to(device).abs()
    else:
        mel = torch.randn(B, T, 128, generator=g).to(device).abs()
    return SVCBatch(
        units=rnd(B, T, 768), f0=torch.rand(B, T, generator=g).to(device) * 300 + 80,
        mel=mel,
        wav=rnd(B, 1, T * HOP), rms=torch.rand(B, T, generator=g).to(device),
        spk_id=torch.zeros(B, dtype=torch.long, device=device),
        uv=torch.ones(B, T, device=device), frame_len=torch.full((B,), T, device=device),
        pitch_token=torch.zeros(B, T, dtype=torch.long, device=device) if backend == "rvc" else None,
        key=["x"] * B,
    )


def build(backend):
    from usvc.train.config import TrainConfig
    cfg = TrainConfig.from_yaml(CFG_YAML[backend])
    cfg.grad_clip = None
    torch.manual_seed(42)
    from usvc.backends import get_backend
    module = get_backend(backend)().build_module(cfg).cuda()
    module.train()
    module._defer_items = True
    return module, cfg


def make_opts(module, is_gan):
    kw = dict(lr=2e-4, betas=(0.8, 0.99), weight_decay=0.0, fused=True, capturable=True)
    if is_gan:
        return (torch.optim.AdamW(module.generator.parameters(), **kw),
                torch.optim.AdamW(module.discriminator.parameters(), **kw))
    return torch.optim.AdamW(module.parameters(), **kw)


def gan_step_body(module, og, od, b):
    out = module.forward_generator(b)
    ld, _ = module.discriminator_loss(b, out)
    od.zero_grad(set_to_none=False); ld.backward(); od.step()
    lg, _ = module.generator_loss(b, out)
    og.zero_grad(set_to_none=False); lg.backward(); og.step()


def flow_step_body(module, opt, b):
    loss, _ = module.forward_loss(b)
    opt.zero_grad(set_to_none=False); loss.backward(); opt.step()


# ---------------- trace analysis ----------------

DTYPE_BYTES = {"float": 4, "half": 2, "bfloat16": 2, "double": 8, "long": 8, "int": 4,
               "bool": 1, "c10::BFloat16": 2, "c10::Half": 2}

def _dtype_bytes(s):
    if not s:
        return 4
    sl = str(s).lower()
    for k, v in DTYPE_BYTES.items():
        if k in sl:
            return v
    return 4


def _numel(shape):
    n = 1
    for d in shape:
        try:
            n *= int(d)
        except Exception:
            return 0
    return n


GEMM_OPS = ("aten::mm", "aten::bmm", "aten::addmm", "aten::matmul", "aten::linear",
            "aten::_addmm_activation")
CONV_OPS = ("aten::convolution", "aten::cudnn_convolution", "aten::_convolution",
            "aten::conv1d", "aten::conv2d", "aten::conv_transpose1d", "aten::conv_transpose2d")
COPY_TRANSPOSE_OPS = ("aten::copy_", "aten::to", "aten::_to_copy", "aten::transpose",
                      "aten::permute", "aten::contiguous", "aten::clone", "aten::cat",
                      "aten::narrow", "aten::slice", "aten::select", "aten::reshape",
                      "aten::view", "aten::expand", "aten::repeat", "aten::unfold")
REDUCE_OPS = ("aten::sum", "aten::mean", "aten::amax", "aten::norm", "aten::_softmax",
              "aten::layer_norm", "aten::native_layer_norm", "aten::group_norm",
              "aten::native_group_norm", "aten::var_mean")


def est_gemm_flops(shapes):
    try:
        mats = [s for s in shapes if s and len(s) >= 2]
        if len(mats) < 2:
            return None
        a, b = mats[0], mats[1]
        if len(a) >= 3 and len(b) >= 3:
            return 2 * a[0] * a[-2] * a[-1] * b[-1]
        return 2 * a[-2] * a[-1] * b[-1]
    except Exception:
        return None


def _parse_int_list(s):
    try:
        return [int(x) for x in str(s).strip("[]").split(",") if x.strip()]
    except Exception:
        return []


def est_conv_flops(shapes, concrete=None, transposed=False):
    """Exact fwd conv flops for the cuDNN leaf ops.

    aten::cudnn_convolution CI layout (after 2 tensor slots):
        [padding, stride, dilation, groups, benchmark, deterministic, allow_tf32]
    aten::cudnn_convolution_transpose CI layout:
        [padding, output_padding, stride, dilation, groups, ...]
    weight dims: regular [Cout, Cin/groups, k...]; transpose [Cin, Cout/groups, k...].
    flops = 2 * B * prod(out_spatial) * Cout * (Cin/groups) * prod(k), exact output
    spatial computed from conv arithmetic."""
    try:
        inp, w = shapes[0], shapes[1]
        if not inp or not w or len(w) < 3:
            return None
        ndim = len(inp) - 2
        stride = [1] * ndim
        pad = [0] * ndim
        dil = [1] * ndim
        outpad = [0] * ndim
        if concrete and len(concrete) >= 6:
            base = 2  # two tensor slots for both cudnn leaf variants
            if transposed:
                pad = _parse_int_list(concrete[base]) or pad
                outpad = _parse_int_list(concrete[base + 1]) or outpad
                stride = _parse_int_list(concrete[base + 2]) or stride
                dil = _parse_int_list(concrete[base + 3]) or dil
            else:
                pad = _parse_int_list(concrete[base]) or pad
                stride = _parse_int_list(concrete[base + 1]) or stride
                dil = _parse_int_list(concrete[base + 2]) or dil
        out_spatial = 1
        for i, d in enumerate(inp[2:]):
            k = int(w[2 + i]) if len(w) > 2 + i else 1
            s = stride[i] if i < len(stride) else 1
            p = pad[i] if i < len(pad) else 0
            dl = dil[i] if i < len(dil) else 1
            op = outpad[i] if i < len(outpad) else 0
            eff = dl * (k - 1) + 1
            if transposed:
                L = (int(d) - 1) * s - 2 * p + eff + op
            else:
                L = (int(d) + 2 * p - eff) // s + 1
            out_spatial *= max(L, 1)
        if transposed:
            # scatter conv: each input position contributes Cin * Cout/groups * prod(k)
            # MACs. weight [Cin, Cout/groups, k...].
            in_spatial = 1
            for d in inp[2:]:
                in_spatial *= int(d)
            return 2 * int(inp[0]) * in_spatial * int(w[0]) * int(w[1]) * _prod(w[2:])
        # regular conv: MACs per output position = (Cin/groups) * prod(k) = w[1] * prod(k)
        flops_per_pos = 2 * int(w[1]) * _prod(w[2:])
        return flops_per_pos * int(w[0]) * int(inp[0]) * out_spatial
    except Exception:
        return None


def _prod(xs):
    n = 1
    for x in xs:
        n *= int(x)
    return n


def est_bytes(shapes, dtypes):
    """DRAM traffic estimate: read every tensor input once + write the largest once
    (outputs aren't in Input Dims). Underestimates multi-output ops, overestimates
    caching wins — a lower bound kept honest for memory-bound ranking."""
    total = 0
    biggest = 0
    for sh, dt in zip(shapes or [], dtypes or []):
        if sh:
            nb = _numel(sh) * _dtype_bytes(dt)
            total += nb
            biggest = max(biggest, nb)
    return total + biggest


def analyze_trace(path):
    """Parse chrome trace: attribute every gpu kernel to the cpu op that launched it,
    via correlation id: kernel -> cuda_runtime launch event -> cpu op (same External id).
    Backward kernels are detected from the autograd node name (e.g. ConvolutionBackward)
    and charged 2x forward flops for gemm/conv (dgrad+wgrad)."""
    raw = gzip.open(path, "rt").read() if str(path).endswith(".gz") else open(path).read()
    ev = json.loads(raw)["traceEvents"]

    # cpu ops indexed by External id (they can nest — keep all, pick deepest match below)
    ops_by_extid = {}
    runtime_by_corr = {}
    for e in ev:
        cat = e.get("cat")
        args = e.get("args") or {}
        if cat == "cpu_op":
            extid = args.get("External id")
            if extid is not None:
                ops_by_extid.setdefault(extid, []).append(e)
        elif cat in ("cuda_runtime", "cuda_driver"):
            corr = args.get("correlation")
            if corr is not None:
                runtime_by_corr[corr] = e

    gpu = [e for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    buckets = {}
    def bucket(cat):
        return buckets.setdefault(cat, {"us": 0.0, "flops": 0, "bytes": 0, "ops": {}})
    total_us = sum(e.get("dur", 0) for e in gpu)
    n_unattr = 0
    for e in gpu:
        corr = (e.get("args") or {}).get("correlation")
        rt = runtime_by_corr.get(corr)
        op = None
        if rt is not None:
            extid = (rt.get("args") or {}).get("External id")
            cands = ops_by_extid.get(extid)
            if cands:
                # deepest (shortest-duration) candidate is the launching op
                op = min(cands, key=lambda c: c.get("dur", 1e9))
        name = op.get("name", "unattributed") if op else "unattributed"
        if op is None:
            n_unattr += 1
        shapes = ((op or {}).get("args") or {}).get("Input Dims") or []
        dtypes = ((op or {}).get("args") or {}).get("Input type") or []
        concrete = ((op or {}).get("args") or {}).get("Concrete Inputs") or []
        dur = e.get("dur", 0)
        low = name.lower()
        is_bwd = "backward" in low
        if e.get("cat") in ("gpu_memcpy", "gpu_memset"):
            f, cat = None, "copy/transpose"
        elif "convolution" in low or "conv2d" in low or "conv1d" in low or "conv_transpose" in low:
            # only leaf ops carry compute: cudnn_convolution/native conv kernels in fwd,
            # convolution_backward in bwd. wrapper ops (conv1d/convolution/_convolution)
            # would double-count the same kernel.
            LEAF_FWD = ("aten::cudnn_convolution", "aten::_conv_depthwise2d", "aten::conv2d",
                        "aten::cudnn_convolution_transpose")
            if is_bwd:
                f = None
                cat = "conv_bwd"
            else:
                tr = name == "aten::cudnn_convolution_transpose"
                f = est_conv_flops(shapes, concrete, transposed=tr) if name in LEAF_FWD else None
                cat = "conv"
        elif name in GEMM_OPS or any(g in low for g in ("::mm", "bmm", "matmul", "addmm", "::linear")):
            # leaf mm/bmm/addmm fire exactly once per gemm in BOTH directions —
            # face-value counting over all steps captures total gemm work correctly.
            f = est_gemm_flops(shapes) if name in ("aten::mm", "aten::bmm", "aten::addmm") else None
            cat = "gemm"
        elif "efficient_attention" in low or "sdpa" in low or "scaled_dot_product" in low:
            # fused attention kernels don't decompose into counted mms; estimate 4BHT²D
            # (fwd) / 2x that (bwd rule). shapes: [q,k,v,...] as [B,H,T,D].
            f = None
            try:
                q = shapes[0]
                if q and len(q) == 4:
                    Bq, Hq, Tq, Dq = [int(x) for x in q]
                    base = 4 * Bq * Hq * Tq * Tq * Dq
                    f = 2 * base if is_bwd else base
            except Exception:
                f = None
            cat = "sdpa"
        elif any(c in low for c in ("copy", "transpose", "permute", "contiguous", "::cat", "clone",
                                    "::to", "narrow", "slice", "select", "::unfold", "repeat")):
            f, cat = None, "copy/transpose"
        elif any(c in low for c in ("layer_norm", "softmax", "group_norm", "::sum", "::mean",
                                    "::amax", "::norm", "var_mean", "instance_norm")):
            f, cat = None, "reduce/norm"
        elif "fft" in low:
            f, cat = None, "fft"
        else:
            f, cat = None, "elementwise/other"
        bk = bucket(cat)
        bk["us"] += dur
        if f:
            bk["flops"] += f
        nb = est_bytes(shapes, dtypes)
        bk["bytes"] += nb
        opkey = f"{name}"
        ent = bk["ops"].setdefault(opkey, {"us": 0.0, "count": 0, "flops": 0, "bytes": 0, "kernel": e["name"]})
        ent["us"] += dur
        ent["count"] += 1
        if f:
            ent["flops"] += f
        ent["bytes"] += nb
    return buckets, total_us, n_unattr


def run_backend(backend, steps=8, timing_steps=30):
    from usvc.train.cuda_graph import FlowStepGrapher, GANStepGrapher
    from usvc.train.gan_module import BaseGANModule

    batch, frames = CONFIGS[backend]["batch"], CONFIGS[backend]["frames"]
    module, cfg = build(backend)
    is_gan = isinstance(module, BaseGANModule)
    opts = make_opts(module, is_gan)
    b0 = make_batch(batch, frames, backend)

    torch.cuda.reset_peak_memory_stats()
    # --- graph capture for production timing ---
    graph_ok = False
    try:
        if is_gan:
            module.optimizers = lambda use_pl_optimizer=True: list(opts)
            gr = GANStepGrapher(module)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                graph_ok = gr.try_capture(b0)
        else:
            module._graph_opt = opts
            gr = FlowStepGrapher(module)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                graph_ok = gr.try_capture(b0)
    except Exception as e:
        print(f"[{backend}] capture exc: {e}")
    print(f"[{backend}] graph capture: {graph_ok}")

    vram_after_capture = torch.cuda.max_memory_allocated() / 2**20
    times = []
    if graph_ok:
        for _ in range(5):
            gr.step(b0)
        torch.cuda.synchronize()
        for _ in range(timing_steps):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            gr.step(b0)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        ms_step = statistics.median(times) * 1000
        mode = "graph-replay"
    else:
        step_fn = (lambda b: gan_step_body(module, opts[0], opts[1], b)) if is_gan \
            else (lambda b: flow_step_body(module, opts, b))
        for _ in range(3):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                step_fn(b0)
        torch.cuda.synchronize()
        for _ in range(timing_steps):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                step_fn(b0)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        ms_step = statistics.median(times) * 1000
        mode = "eager"

    # --- eager profile for kernel/op accounting ---
    # the captured graph's private memory pool (up to ~10GB at these batch sizes)
    # must be fully released before rebuilding — otherwise eager won't fit.
    try:
        gr.static = {}
        gr.graph = None
        gr.loss_tensors = None
    except Exception:
        pass
    del gr, module
    import gc; gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    module, cfg = build(backend)
    module._defer_items = True
    opts = make_opts(module, is_gan)
    step_fn = (lambda b: gan_step_body(module, opts[0], opts[1], b)) if is_gan \
        else (lambda b: flow_step_body(module, opts, b))
    for _ in range(4):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            step_fn(b0)
    torch.cuda.synchronize()
    trace = REPO / ".tmp" / f"ledger_{backend}.json.gz"
    with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=True) as prof:
        for _ in range(steps):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                step_fn(b0)
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(trace))
    buckets, total_gpu_us, n_unattr = analyze_trace(trace)

    per_step_us = total_gpu_us / steps
    # gemm + sdpa are already counted at face value in both directions;
    # conv fwd is exact and bwd ≈ 2x fwd (dgrad+wgrad rule)
    gemm_sdpa = sum(buckets.get(k, {}).get("flops", 0) for k in ("gemm", "sdpa")) / steps
    conv_fwd = buckets.get("conv", {}).get("flops", 0) / steps
    fwd_flops = gemm_sdpa + conv_fwd
    tot_flops = gemm_sdpa + 3 * conv_fwd
    tot_bytes = sum(b["bytes"] for b in buckets.values()) / steps
    tflops = tot_flops / (ms_step * 1e-3) / 1e12
    gbs = tot_bytes / (ms_step * 1e-3) / 1e9
    xrt = batch * frames * HOP / SR / (ms_step / 1000)

    res = {
        "backend": backend, "batch": batch, "frames": frames, "mode": mode,
        "ms_per_step": round(ms_step, 2), "x_realtime": round(xrt, 1),
        "gpu_busy_us_per_step_eager": round(per_step_us, 0),
        "flops_per_step_g": round(tot_flops / 1e9, 2),
        "flops_breakdown_g": {"gemm_sdpa_total": round(gemm_sdpa / 1e9, 2),
                              "conv_fwd_x3": round(3 * conv_fwd / 1e9, 2)},
        "tflops": round(tflops, 2),
        "mfu_pct": round(100 * tflops / PEAK_TFLOPS, 1),
        "gbytes_per_step": round(tot_bytes / 1e9, 3),
        "eff_bw_gbs": round(gbs, 1),
        "bw_pct": round(100 * gbs / PEAK_BW_GBS, 1),
        "vram_mb": round(vram_after_capture, 0), "unattributed_kernels": n_unattr,
        "bucket_us_per_step": {k: round(v["us"] / steps, 0) for k, v in
                               sorted(buckets.items(), key=lambda kv: -kv[1]["us"])},
        "bucket_flops_g": {k: round(v["flops"] / steps / 1e9, 2) for k, v in buckets.items()},
        "bucket_gb_per_step": {k: round(v["bytes"] / steps / 1e9, 3) for k, v in buckets.items()},
    }
    # top-10 op rows by gpu time
    rows = []
    for cat, bk in buckets.items():
        for opkey, ent in bk["ops"].items():
            rows.append((ent["us"] / steps, cat, opkey, ent["count"] // steps,
                         ent["flops"] / steps / 1e9, ent["bytes"] / steps / 1e9, ent["kernel"]))
    rows.sort(reverse=True)
    res["top10"] = [
        {"us_per_step": round(r[0], 1), "cat": r[1], "op": r[2][:80], "calls_per_step": r[3],
         "gflops": round(r[4], 2), "gb": round(r[5], 3), "kernel": r[6][:70]}
        for r in rows[:10]]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default=None)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--json", default=".tmp/ledger_gpuv4.json")
    a = ap.parse_args()

    backends = [a.backend] if a.backend else list(CONFIGS)
    out = {}
    for b in backends:
        try:
            r = run_backend(b, steps=a.steps)
            out[b] = r
            print(f"\n=== {b} b{r['batch']}/f{r['frames']} [{r['mode']}] ===")
            print(f"  {r['ms_per_step']} ms/step  x-rt {r['x_realtime']}  VRAM {r['vram_mb']}MB")
            print(f"  FLOPs/step {r['flops_per_step_g']}G -> {r['tflops']} TFLOPS  MFU {r['mfu_pct']}% of {PEAK_TFLOPS}")
            print(f"  bytes/step {r['gbytes_per_step']}GB -> {r['eff_bw_gbs']} GB/s  ({r['bw_pct']}% of {PEAK_BW_GBS})")
            print(f"  bucket us/step: {r['bucket_us_per_step']}")
            for t in r["top10"][:6]:
                print(f"    {t['us_per_step']:8.1f}us {t['cat']:16s} {t['kernel'][:64]}")
        except Exception as e:
            import traceback; traceback.print_exc()
            out[b] = {"error": str(e)}
    Path(a.json).parent.mkdir(exist_ok=True)
    Path(a.json).write_text(json.dumps(out, indent=1))
    print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
