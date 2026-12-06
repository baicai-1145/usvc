"""Baseline for the non-sovits backends: rvc / ddsp6 / diffusion / rift_dit / reflow_vae.

Measurement only (no usvc/ source touched). Reuses the task-1 sovits harness:
  - `baseline_sovits.stage`  -> symlink subsets, no audio copies
  - `baseline_sovits.du_gb`  -> per-feature disk
  - `GpuSampler`             -> detached nvidia-smi sidecar (in-process sampling deadlocks
                                against PreprocessEngine's ProcessPool fork)
  - preprocessing runs one feature per child process (engine teardown can wedge)
Training drives the real backend module + LightningModule exactly as usvc.cli.train does;
inference drives the real InferenceEngine. Nothing is reimplemented.

Usage:
    python benchmarks/baseline_backends.py preprocess --ds data/m4s_bk --out bk_preprocess.json
    python benchmarks/baseline_backends.py train      --ds data/m4s_bk --backend rvc --steps 200
    python benchmarks/baseline_backends.py infer      --backend rift_dit --ckpt ... --input ...
    python benchmarks/baseline_backends.py all        --ds data/m4s_bk
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmarks"))

from baseline_sovits import (RESULTS, GpuSampler, du_gb, load_meta,  # noqa: E402
                             stage as stage_subset)

BACKENDS = ("rvc", "ddsp6", "diffusion", "rift_dit", "reflow_vae")
# config yaml + default (batch, seg_frames) per backend, from configs/*.yaml
# config yaml per backend (rift_dit ships as a finetune config, no plain rift_dit.yaml)
CFG = {b: REPO / "configs" / f"{b}.yaml" for b in BACKENDS}
CFG["rift_dit"] = REPO / "configs" / "rift_dit_finetune.yaml"


def _feats(name: str):
    from usvc.backends import get_backend
    spec = get_backend(name)().feature_spec({})
    return spec, [fc for fc in (getattr(spec, s) for s in
                                ("mel", "spec", "f0", "rms", "units", "aug_shift", "aug_mel")) if fc]


def feat_key(fc) -> str:
    return f"units/{fc.params.get('kind')}" if fc.kind == "units" else fc.kind


def required_union(backends=BACKENDS):
    """Union of every backend's FeatureConfig, keyed by path_tag (dedupes shared configs)."""
    out = {}
    for b in backends:
        _, fcs = _feats(b)
        for fc in fcs:
            out[fc.path_tag] = fc
    return out


def stage_and_preprocess(ds: Path, n: int = None, reuse_ds: str = None,
                         device="cuda", dtype="fp32") -> dict:
    """Stage (or reuse) the dataset, then compute the union of needed features."""
    if reuse_ds is None:
        assert n, "need --n when not reusing a dataset"
        stage_subset(ds, n)
    meta = load_meta(str(ds))
    audio_h = sum(a.duration for a in meta.audios) / 3600
    union = required_union()

    res = {"dataset": str(ds), "n_clips": len(meta.audios), "audio_h": round(audio_h, 3),
           "device": device, "dtype": dtype, "backends": list(BACKENDS),
           "per_feature": {}}
    have = set()
    for kind_entries in _meta_feature_keys(meta):
        have.add(kind_entries)

    for tag, fc in sorted(union.items()):
        if tag in have:
            gb = du_gb(ds / fc.path_tag)
            res["per_feature"][tag] = {"reused": True, "gb": round(gb, 2), "hash": fc.hash()}
            print(f"  {tag:40s} REUSE  {gb:6.2f}GB", flush=True)
            continue
        child = RESULTS / "_bk_child.json"
        if child.exists():
            child.unlink()
        cmd = [sys.executable, str(Path(__file__).resolve()), "_one",
               "--ds", str(ds), "--tag", tag, "--device", device, "--dtype", dtype,
               "--out", str(child)]
        t0 = time.perf_counter()
        try:
            subprocess.run(cmd, timeout=3600, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            r = json.loads(child.read_text())
        except subprocess.TimeoutExpired:
            r = {"timeout": True, "elapsed_s": round(time.perf_counter() - t0, 1),
                 "gb": round(du_gb(ds / fc.path_tag), 2),
                 "note": "engine teardown wedged; features were written, time is an upper bound"}
        except subprocess.CalledProcessError as e:
            r = {"error": f"rc={e.returncode}"}
        res["per_feature"][tag] = r
        print(f"  {tag:40s} {r.get('elapsed_s','?')}s {r.get('gb','?')}GB "
              f"util={((r.get('gpu') or {}).get('gpu_util_mean'))}%", flush=True)

    feat_gb = sum(du_gb(ds / d) for d in ("mel", "spec", "f0", "rms", "units", "aug_mel", "aug_shift"))
    elapsed = sum(v.get("elapsed_s", 0) or 0 for v in res["per_feature"].values())
    res.update({"elapsed_s": round(elapsed, 1), "features_gb": round(feat_gb, 2),
                "features_gb_per_audio_h": round(feat_gb / audio_h, 2) if audio_h else 0,
                "s_per_audio_h": round(elapsed / audio_h, 2) if audio_h else 0,
                "clips_per_s": round(len(meta.audios) / elapsed, 2) if elapsed else 0,
                "realtime_factor": round(audio_h * 3600 / elapsed, 2) if elapsed else 0})
    return res


def _meta_feature_keys(meta):
    out = []
    for k, v in meta.features.items():
        if k == "units":
            for enc, es in (v or {}).items():
                for e in es:
                    out.append(f"units/{enc}/{e['hash']}")
        else:
            for e in (v if isinstance(v, list) else []):
                out.append(f"{k}/{e['hash']}")
    return out


def run_one_feature(ds: Path, tag: str, device="cuda", dtype="fp32") -> dict:
    """Child-process entry: compute one FeatureConfig through the real PreprocessEngine."""
    from usvc.data.engine import PreprocessEngine
    from usvc.data.feature_config import FeatureSpec

    union = required_union()
    fc = union[tag]
    meta = load_meta(str(ds))
    audio_h = sum(a.duration for a in meta.audios) / 3600
    sampler = GpuSampler()
    sampler.start()
    t0 = time.perf_counter()
    PreprocessEngine(str(ds)).run([FeatureSpec(**{fc.kind: fc})], device=device,
                                  dtype=dtype, force=True)
    el = time.perf_counter() - t0
    gpu = sampler.stop()
    return {"feature": tag, "elapsed_s": round(el, 1),
            "s_per_audio_h": round(el / audio_h, 2) if audio_h else 0,
            "gb": round(du_gb(ds / fc.path_tag), 2),
            "gb_per_audio_h": round(du_gb(ds / fc.path_tag) / audio_h, 2) if audio_h else 0,
            "n_pt": len(list((ds / fc.path_tag).rglob("*.pt")), ),
            "hash": fc.hash(), "gpu": gpu}


# ------------------------------- training -------------------------------

def train_backend(backend: str, ds: str, steps: int, batch_size: int = None,
                  max_frames: int = None, precision: str = None, num_workers: int = 2,
                  warmup: int = 15, save_ckpt: str = None, cuda_graph: bool = False,
                  triton_attention: bool = False, triton_dwconv: bool = False) -> dict:
    """Real backend module + LightningModule, GAN or flow, exactly as usvc.cli.train wires it."""
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import Callback
    from torch.utils.data import DataLoader

    from usvc.backends import get_backend
    from usvc.data.meta import load_meta as _lm
    from usvc.train._resolvers import resolve_feature_hashes
    from usvc.train.config import TrainConfig
    from usvc.train.dataset import svc_collate

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    cfg = TrainConfig.from_yaml(str(CFG[backend]))
    if cuda_graph:
        cfg.backend_opts["cuda_graph_step"] = True
        from usvc.train.config import ScheduleConfig
        cfg.schedule = ScheduleConfig()
    if triton_attention:
        cfg.backend_opts["triton_attention"] = True
    if triton_dwconv:
        cfg.backend_opts["triton_dwconv"] = True

    cfg.dataset_dir = ds
    if batch_size:
        cfg.batch_size = batch_size
    if max_frames:
        cfg.max_frames = max_frames
    if precision:
        cfg.precision = precision
    cfg.num_workers = num_workers
    cfg.max_steps = steps
    cfg.max_epochs = None
    cfg.val_interval = 10**9
    cfg.save_interval = 10**9
    cfg.limit_val_batches = 0
    cfg.exp_dir = str(REPO / ".tmp" / f"exp_{backend}")

    b = get_backend(cfg.backend)()
    meta = _lm(cfg.dataset_dir)
    want = b.feature_spec(dict(cfg.backend_opts or {}))
    uk = want.units.params.get("kind", "contentvec") if want.units else None
    cfg.feature_hashes = resolve_feature_hashes(meta, want, uk)

    dtr = b.build_dataset(cfg.dataset_dir, "train", cfg.feature_hashes)
    dtr.max_frames = cfg.max_frames
    wk = want.units.params.get("kind") if want.units else None
    if wk and getattr(dtr, "encoder_kind", wk) != wk:
        dtr.encoder_kind = wk
        dtr._units_dir = dtr.dataset_dir / "units" / wk / cfg.feature_hashes.get("units", "")

    dl = DataLoader(dtr, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers,
                    persistent_workers=cfg.num_workers > 0, collate_fn=svc_collate,
                    drop_last=True, pin_memory=True)
    module = b.build_module(cfg)

    class StepTimer(Callback):
        def __init__(self, tag=""):
            self.times, self.t0 = [], None
            self.sampler = GpuSampler(
                RESULTS / f"gpu_{backend}_b{cfg.batch_size}_{tag}.csv")

        def on_train_start(self, trainer, pl_module):
            torch.cuda.reset_peak_memory_stats()
            self.sampler.start()

        def on_train_batch_start(self, trainer, pl_module, *a, **k):
            torch.cuda.synchronize()
            self.t0 = time.perf_counter()

        def on_train_batch_end(self, trainer, pl_module, *a, **k):
            torch.cuda.synchronize()
            self.times.append(time.perf_counter() - self.t0)

        def on_train_end(self, trainer, pl_module):
            self.gpu = self.sampler.stop()

    timer = StepTimer(tag=str(steps))
    t_wall = time.perf_counter()
    from usvc.train.gan_module import BaseGANModule
    is_gan = isinstance(module, BaseGANModule)
    trainer = pl.Trainer(
        max_epochs=None, max_steps=steps, accelerator="gpu", devices="auto",
        precision=cfg.precision,
        gradient_clip_val=(None if (is_gan or getattr(module, "_use_cuda_graph", False)) else getattr(cfg, "grad_clip", 1.0)),
        callbacks=[timer], logger=False, enable_checkpointing=False,
        enable_progress_bar=False, num_sanity_val_steps=0, limit_val_batches=0,
        check_val_every_n_epoch=None, enable_model_summary=False, log_every_n_steps=10**9,
    )
    trainer.fit(module, train_dataloaders=dl)
    wall = time.perf_counter() - t_wall
    if save_ckpt:
        Path(save_ckpt).parent.mkdir(parents=True, exist_ok=True)
        trainer.save_checkpoint(save_ckpt, weights_only=False)

    times = timer.times[warmup:] or timer.times
    mean = statistics.mean(times)
    hop = meta.hop
    gen = getattr(module, "generator", None)
    res = {
        "backend": backend, "dataset": ds, "n_clips": len(meta.audios),
        "audio_h": round(sum(a.duration for a in meta.audios) / 3600, 3),
        "is_gan": is_gan, "batch_size": cfg.batch_size, "max_frames": cfg.max_frames,
        "precision": cfg.precision, "global_step": int(trainer.global_step),
        "steps_measured": len(times), "warmup_steps_dropped": warmup,
        "ms_per_step_median": round(statistics.median(times) * 1000, 2),
        "ms_per_step_mean": round(mean * 1000, 2),
        "ms_per_step_std": round(statistics.stdev(times) * 1000, 2) if len(times) > 1 else 0.0,
        "ms_per_step_p10": round(sorted(times)[int(0.10 * len(times))] * 1000, 2),
        "ms_per_step_p90": round(sorted(times)[int(0.90 * len(times))] * 1000, 2),
        "samples_per_s": round(cfg.batch_size * cfg.max_frames * hop / mean, 1),
        "audio_realtime_factor": round(cfg.batch_size * cfg.max_frames * hop / meta.sr / mean, 2),
        "vram_peak_mb": round(torch.cuda.max_memory_allocated() / 2**20, 0),
        # nvidia-smi peak is the REAL device occupancy (torch's allocator misses cuDNN
        # workspaces + context); VRAM saturation must be judged on this number.
        "vram_nvsmi_peak_mb": (getattr(timer, "gpu", None) or {}).get("mem_used_mb_max"),
        "vram_pct_of_card": round(100 * ((getattr(timer, "gpu", None) or {}).get("mem_used_mb_max") or 0)
                                  / (torch.cuda.get_device_properties(0).total_memory / 2**20), 2),
        "params_total_m": round(sum(p.numel() for p in module.parameters()) / 1e6, 2),
        "params_generator_m": round(sum(p.numel() for p in gen.parameters()) / 1e6, 2) if gen else None,
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32, "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cuda_graph_requested": bool(cuda_graph),
        "cuda_graph_active": bool(getattr(module, "_grapher", None)),
        "cuda_graph_failed": bool(getattr(module, "_graph_failed", False)),
        "wall_s": round(wall, 1), "gpu": getattr(timer, "gpu", None) or timer.sampler.stop(),
    }
    return res


# ------------------------------- inference -------------------------------

PEAK = {"fp32_tflops": 35.6, "tf32_tflops": 71.2, "bw_gbs": 912.0}
_CONV_HINTS = ("conv", "convolve", "fprop", "dgrad", "wgrad", "xmma_fprop", "implicit_gemm_fprop")


def _is_conv_kernel(name: str) -> bool:
    low = name.lower()
    return any(h in low for h in _CONV_HINTS)


def infer_backend(backend: str, ckpt: str, inp: str, config: str = None,
                  reps: int = 5, warmup: int = 2, half: bool = False,
                  steps: int = None) -> dict:
    """Real InferenceEngine end-to-end + shape/profiler roofline (top offenders only)."""
    from usvc.infer.engine import InferenceEngine
    from torch.profiler import ProfilerActivity, profile
    from usvc._profiler.shape_capture import ShapeCapture

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    kw = {}
    if steps is not None:
        kw["steps"] = steps
    eng = InferenceEngine(config or str(CFG[backend]), ckpt, device="cuda", half=half)
    import soundfile as sf
    info = sf.info(inp)
    dur = info.frames / info.samplerate

    sampler = GpuSampler()
    sampler.start()
    for _ in range(warmup):
        eng.convert(inp, spk=0, trans=0, **kw)
    times = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = eng.convert(inp, spk=0, trans=0, **kw)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    gpu = sampler.stop()
    med = statistics.median(times)

    cap = ShapeCapture()
    with cap, profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
        eng.convert(inp, spk=0, trans=0, **kw)
        torch.cuda.synchronize()

    ktab = {}
    for e in prof.key_averages():
        us = e.self_device_time_total
        if us and us > 0:
            ktab[e.key] = ktab.get(e.key, 0.0) + us
    total_us = sum(ktab.values())

    ops = [{"op": o.op, "flops_per_call": o.flops_per_call, "count": o.count}
           for o in cap.compute_ops if o.flops_per_call]
    conv_us = sum(us for n, us in ktab.items() if _is_conv_kernel(n))
    conv_gf = sum(o["flops_per_call"] * o["count"] for o in ops
                  if _is_conv_kernel(o["op"])) / 1e9
    achieved = (conv_gf * 1e9) / (conv_us * 1e-6) / 1e12 if conv_us else 0.0
    ew_us = sum(us for n, us in ktab.items()
                if any(h in n.lower() for h in ("elementwise", "reduce", "copy", "add")))
    top = sorted(ktab.items(), key=lambda kv: -kv[1])[:5]

    return {
        "backend": backend, "ckpt": Path(ckpt).name, "input": Path(inp).name,
        "input_dur_s": round(dur, 3), "sr": eng.sr, "hop": eng.hop,
        "backend_kind": getattr(eng, "backend_name", backend), "half": eng.half,
        "reps": reps, "warmup": warmup,
        "ms_total_median": round(med * 1000, 1),
        "ms_total_min": round(min(times) * 1000, 1),
        "ms_total_max": round(max(times) * 1000, 1),
        "rtf": round(med / dur, 4), "x_realtime": round(dur / med, 2),
        "vocoder": type(getattr(eng, "vocoder", None)).__name__ if getattr(eng, "vocoder", None) else None,
        "roofline": {
            "conv_gpu_us": round(conv_us, 1),
            "conv_pct_of_gpu": round(100 * conv_us / total_us, 2) if total_us else 0.0,
            "conv_total_gflops": round(conv_gf, 2),
            "conv_achieved_tflops": round(achieved, 2),
            "conv_pct_of_tf32_peak": round(100 * achieved / PEAK["tf32_tflops"], 2),
            "elementwise_us": round(ew_us, 1),
            "elementwise_pct": round(100 * ew_us / total_us, 2) if total_us else 0.0,
            "total_gpu_us": round(total_us, 1),
            "top5_kernels": [{"kernel": n[:90], "us": round(u, 1),
                              "pct": round(100 * u / total_us, 2)} for n, u in top],
        },
        "gpu": gpu,
        "trace_dump": str(_dump(prof, backend)),
    }


def _dump(prof, backend):
    try:
        p = RESULTS / f"trace_{backend}.txt"
        p.write_text(prof.key_averages().table(sort_by="self_device_time_total", row_limit=120))
        return p
    except Exception:
        return None



def sweep_point(backend: str, ds: str, batch: int, steps: int, seg_frames, precision, num_workers, warmup) -> dict:
    """Run ONE batch size in a fresh process and record the point (nvidia-smi = real occupancy)."""
    card = torch.cuda.get_device_properties(0).total_memory / 2**20
    tmp = RESULTS / f"_pt_{backend}_{batch}.json"
    tmp.unlink(missing_ok=True)
    cmd = [sys.executable, str(Path(__file__).resolve()), "train", "--ds", ds,
           "--backend", backend, "--steps", str(steps), "--batch-size", str(batch),
           "--num-workers", str(num_workers), "--warmup", str(warmup), "--out", str(tmp)]
    if seg_frames:
        cmd += ["--max-frames", str(seg_frames)]
    if precision:
        cmd += ["--precision", str(precision)]
    # start_new_session=True detaches the child: a hard CUDA OOM inside it must never
    # take the sweep driver down with it (observed: same-process-group OOM killed the parent).
    logf = RESULTS / f"_pt_{backend}_{batch}.log"
    with open(logf, "w") as lf:
        pr = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            pr.wait(timeout=1800)
        except subprocess.TimeoutExpired:
            pr.kill(); pr.wait()
    if pr.returncode != 0 or not tmp.exists():
        err = (logf.read_text().strip().splitlines() or ["?"])[-1] if logf.exists() else "?"
        logf.unlink(missing_ok=True)
        tmp.unlink(missing_ok=True)
        return {"batch_size": batch, "oom": "out of memory" in err.lower(), "err": err[:200]}
    logf.unlink(missing_ok=True)
    d = json.loads(tmp.read_text())["train"][backend]
    tmp.unlink(missing_ok=True)
    return {"batch_size": batch, "seg_frames": d["max_frames"],
            "ms_per_step": d["ms_per_step_median"],
            "steps_per_s": round(1000 / d["ms_per_step_median"], 2) if d["ms_per_step_median"] else 0,
            "samples_per_s": d["samples_per_s"],
            "vram_nvsmi_peak_mb": d.get("vram_nvsmi_peak_mb"),
            "vram_pct_of_card": d.get("vram_pct_of_card"),
            "gpu_util_mean": (d.get("gpu") or {}).get("gpu_util_mean")}


def summarise_sweep(backend: str, card_mb: float, runs: list, errors: list) -> dict:
    """Pick the VRAM-saturating baseline (>=90% of card); never the fast-small-batch."""
    ok = [r for r in runs if r.get("vram_pct_of_card")]
    sat = [r for r in ok if r["vram_pct_of_card"] >= 90]
    best_thr = max(ok, key=lambda r: r["samples_per_s"]) if ok else None
    largest = max(ok, key=lambda r: r["batch_size"]) if ok else None
    base = sat[-1] if sat else largest
    return {"backend": backend, "card_mb": round(card_mb), "runs": runs, "errors": errors,
            "saturated_ge90pct": bool(sat),
            "baseline_batch": base["batch_size"] if base else None,
            "baseline_reason": ("largest batch reaching >=90% VRAM" if sat else
                                f"could not exceed {largest['vram_pct_of_card']}% VRAM: "
                                "largest fitting batch IS the saturation ceiling" if largest else "none"),
            "best_samples_per_s_batch": (best_thr["batch_size"] if best_thr else None),
            "baseline": base}



def infer_concurrency(backend: str, ckpt: str, inp: str, config: str = None,
                      concurrency=(1, 8, 32), reps: int = 3, half: bool = False) -> dict:
    """Server-scenario throughput: N concurrent streams sharing one engine, per-stream RTF.

    One engine (one set of weights) served by N threads exactly reproduces the serving layout
    (weights resident, batch-1 per stream). The GPU serialises the work; the question is how
    badly per-stream latency degrades and whether aggregate throughput still grows.
    """
    from concurrent.futures import ThreadPoolExecutor
    from usvc.infer.engine import InferenceEngine
    import soundfile as sf

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    eng = InferenceEngine(config or str(CFG[backend]), ckpt, device="cuda", half=half)
    dur = sf.info(inp).frames / sf.info(inp).samplerate
    for _ in range(2):
        eng.convert(inp, spk=0, trans=0)

    out = {}
    for n in concurrency:
        # each stream converts the clip once; measure all N streams completing together
        sampler = GpuSampler(RESULTS / f"gpu_conc_{backend}_{n}.csv")
        sampler.start()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n) as ex:
            list(ex.map(lambda _: eng.convert(inp, spk=0, trans=0), range(n)))
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        gpu = sampler.stop()
        per_stream_s = wall            # every stream finished inside this window
        agg = n * dur / wall           # seconds of audio produced per wall second
        out[str(n)] = {
            "concurrency": n, "wall_s": round(wall, 3),
            "per_stream_latency_s": round(per_stream_s, 3),
            "per_stream_rtf": round(per_stream_s / dur, 4),
            "aggregate_x_realtime": round(agg, 2),
            "aggregate_audio_s_per_s": round(agg, 2),
            "theoretical_min_wall_s": round(dur / (n / max(1, n)), 3),
            "speedup_vs_serial": round((n * dur / wall) / (dur / (wall / n)) if wall else 0, 2),
            "vram_peak_mb": (gpu or {}).get("mem_used_mb_max"),
            "gpu_util_mean": (gpu or {}).get("gpu_util_mean"),
            "gpu_util_p95": (gpu or {}).get("gpu_util_p95"),
        }
        print(f"  concurrency {n:>3}: wall {wall:.2f}s  per-stream RTF "
              f"{out[str(n)]['per_stream_rtf']}  aggregate x{out[str(n)]['aggregate_x_realtime']} "
              f"VRAM {out[str(n)]['vram_peak_mb']}MB util {out[str(n)]['gpu_util_mean']}%", flush=True)
    out["note"] = ("batch-1 per stream, one shared engine; per_stream_rtf = wall / clip_duration "
                   "for the whole concurrent wave, so it grows with concurrency (queuing), while "
                   "aggregate_x_realtime shows the real serving throughput")
    return out


def infer_precision(backend: str, ckpt: str, inp: str, config: str = None,
                    reps: int = 5, warmup: int = 2) -> dict:
    # resolve to absolute paths: the sub-runs are launched from arbitrary cwds
    ckpt = str(Path(ckpt).resolve())
    inp = str(Path(inp).resolve())
    """Compare fp32 vs fp16 for the same ckpt (weak-GPU / no-fp16-accel scenario)."""
    out = {}
    for tag, half in (("fp32", False), ("fp16", True)):
        try:
            r = infer_backend(backend, ckpt, inp, config, reps, warmup, half)
            out[tag] = {"half": r["half"], "ms_total_median": r["ms_total_median"],
                        "rtf": r["rtf"], "x_realtime": r["x_realtime"],
                        "conv_achieved_tflops": (r.get("roofline") or {}).get("conv_achieved_tflops"),
                        "conv_pct_tf32": (r.get("roofline") or {}).get("conv_pct_of_tf32_peak"),
                        "gpu_util_mean": (r.get("gpu") or {}).get("gpu_util_mean")}
        except Exception as e:
            out[tag] = {"error": str(e)[:200]}
    if "fp32" in out and "fp16" in out and out[tag].get("ms_total_median") and out["fp32"].get("ms_total_median"):
        if out["fp16"].get("ms_total_median"):
            out["fp16_speedup_vs_fp32"] = round(
                out["fp32"]["ms_total_median"] / out["fp16"]["ms_total_median"], 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("preprocess")
    p1.add_argument("--ds", required=True); p1.add_argument("--n", type=int, default=None)
    p1.add_argument("--reuse", default=None)
    p1.add_argument("--device", default="cuda"); p1.add_argument("--dtype", default="fp32")
    p1.add_argument("--out", default="bk_preprocess.json")

    p2 = sub.add_parser("train")
    p2.add_argument("--ds", required=True); p2.add_argument("--backend", required=True, choices=BACKENDS)
    p2.add_argument("--steps", type=int, default=200); p2.add_argument("--batch-size", type=int, default=None)
    p2.add_argument("--max-frames", type=int, default=None); p2.add_argument("--precision", default=None)
    p2.add_argument("--num-workers", type=int, default=2); p2.add_argument("--warmup", type=int, default=15)
    p2.add_argument("--save-ckpt", default=None); p2.add_argument("--cuda-graph", action="store_true")
    p2.add_argument("--triton-attention", action="store_true"); p2.add_argument("--triton-dwconv", action="store_true")
    p2.add_argument("--out", default="bk_train.json")

    p3 = sub.add_parser("infer")
    p3.add_argument("--backend", required=True, choices=BACKENDS); p3.add_argument("--ckpt", required=True)
    p3.add_argument("--input", required=True); p3.add_argument("--config", default=None)
    p3.add_argument("--reps", type=int, default=5); p3.add_argument("--warmup", type=int, default=2)
    p3.add_argument("--half", action="store_true"); p3.add_argument("--steps", type=int, default=None)
    p3.add_argument("--out", default="bk_infer.json")

    p4 = sub.add_parser("sweep")
    p4.add_argument("--ds", required=True); p4.add_argument("--backend", required=True, choices=BACKENDS)
    p4.add_argument("--batches", default="16,32,48,64,96,128")
    p4.add_argument("--steps", type=int, default=60); p4.add_argument("--max-frames", type=int, default=None)
    p4.add_argument("--precision", default=None); p4.add_argument("--num-workers", type=int, default=2)
    p4.add_argument("--warmup", type=int, default=10); p4.add_argument("--out", default="bk_train.json")

    p5 = sub.add_parser("sweep_point")
    p5.add_argument("--ds", required=True); p5.add_argument("--backend", required=True, choices=BACKENDS)
    p5.add_argument("--batch-size", type=int, required=True); p5.add_argument("--steps", type=int, default=40)
    p5.add_argument("--max-frames", type=int, default=None); p5.add_argument("--precision", default=None)
    p5.add_argument("--num-workers", type=int, default=2); p5.add_argument("--warmup", type=int, default=10)
    p5.add_argument("--out", default="bk_train.json")

    p6 = sub.add_parser("concurrency")
    p6.add_argument("--backend", required=True, choices=BACKENDS); p6.add_argument("--ckpt", required=True)
    p6.add_argument("--input", required=True); p6.add_argument("--config", default=None)
    p6.add_argument("--levels", default="1,8,32,100"); p6.add_argument("--reps", type=int, default=3)
    p6.add_argument("--half", action="store_true"); p6.add_argument("--out", default="bk_infer.json")

    p7 = sub.add_parser("precision")
    p7.add_argument("--backend", required=True, choices=BACKENDS); p7.add_argument("--ckpt", required=True)
    p7.add_argument("--input", required=True); p7.add_argument("--config", default=None)
    p7.add_argument("--reps", type=int, default=5); p7.add_argument("--out", default="bk_infer.json")

    p0 = sub.add_parser("_one")
    p0.add_argument("--ds", required=True); p0.add_argument("--tag", required=True)
    p0.add_argument("--device", default="cuda"); p0.add_argument("--dtype", default="fp32")
    p0.add_argument("--out", required=True)

    a = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)

    if a.cmd == "_one":
        r = run_one_feature(REPO / a.ds, a.tag, a.device, a.dtype)
        Path(a.out).write_text(json.dumps(r, indent=1))
        return
    if a.cmd == "preprocess":
        r = stage_and_preprocess(REPO / a.ds, n=a.n, reuse_ds=a.reuse,
                                 device=a.device, dtype=a.dtype)
        _merge(a.out, {"preprocess": r})
        print(json.dumps({k: v for k, v in r.items() if k != "per_feature"}, indent=1))
        return
    if a.cmd == "train":
        r = train_backend(a.backend, a.ds, a.steps, a.batch_size, a.max_frames,
                          a.precision, a.num_workers, a.warmup, a.save_ckpt, a.cuda_graph,
                          a.triton_attention, a.triton_dwconv)
        _merge(a.out, {"train": {a.backend: r}})
        print(json.dumps(r, indent=1))
        return
    if a.cmd == "sweep_point":
        r = sweep_point(a.backend, a.ds, a.batch_size, a.steps, a.max_frames,
                        a.precision, a.num_workers, a.warmup)
        _merge(a.out, {"batch_scaling": {a.backend: {"points": {str(a.batch_size): r}}}})
        print(json.dumps(r, indent=1))
        return
    if a.cmd == "sweep":
        bs = [int(x) for x in a.batches.split(",")]
        card = torch.cuda.get_device_properties(0).total_memory / 2**20
        runs, errs = [], []
        for b in bs:
            r = sweep_point(a.backend, a.ds, b, a.steps, a.max_frames, a.precision,
                            a.num_workers, a.warmup)
            (errs if ("err" in r or r.get("oom")) else runs).append(r)
            print(f"  batch {b:>4}: " + (f"FAIL{' (OOM)' if r.get('oom') else ''}"
                  if r.get("err") or r.get("oom") else
                  f"{r['ms_per_step']}ms/step {r['steps_per_s']} step/s "
                  f"{r['samples_per_s']/1000:.1f}k samp/s VRAM {r['vram_pct_of_card']}%"), flush=True)
        rep = summarise_sweep(a.backend, card, runs, errs)
        _merge(a.out, {"batch_scaling": {a.backend: rep}})
        print(json.dumps({k: v for k, v in rep.items() if k != "runs"}, indent=1))
        return
    if a.cmd == "concurrency":
        r = infer_concurrency(a.backend, a.ckpt, a.input, a.config,
                              [int(x) for x in a.levels.split(",")], a.reps, a.half)
        _merge(a.out, {"concurrency": {a.backend: r}})
        print(json.dumps(r, indent=1))
        return
    if a.cmd == "precision":
        r = infer_precision(a.backend, a.ckpt, a.input, a.config, a.reps)
        _merge(a.out, {"precision": {a.backend: r}})
        print(json.dumps(r, indent=1))
        return
    r = infer_backend(a.backend, a.ckpt, a.input, a.config, a.reps, a.warmup, a.half, a.steps)
    _merge(a.out, {"infer": {a.backend: r}})
    print(json.dumps({k: v for k, v in r.items() if k != "trace_dump"}, indent=1)[:3000])


def _merge(name, new):
    """Nested merge into benchmarks/results/<name> so per-backend runs accumulate."""
    p = RESULTS / name
    old = json.loads(p.read_text()) if p.exists() and p.stat().st_size else {}
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(old.get(k), dict):
            old[k].update(v)
        else:
            old[k] = v
    p.write_text(json.dumps(old, indent=1))
    print(f"saved {p}")


if __name__ == "__main__":
    main()
