"""Optimized-preprocessing benchmark driver (task-2). Measures:
  - packed init (audio staging into the container)
  - packed preprocess run (time + per-feature GPU timing + disk)
  - packed-container random-read throughput (dataloader pattern) vs scattered .pt
  - optional HDD simulation: reads with COLD page cache (drop_caches) and
    direct-io-style small reads — packed single-file vs 23k scattered files

Usage:
  python benchmarks/bench_preprocess_opt.py init --dst .tmp/m4s_packed --subset 8000
  python benchmarks/bench_preprocess_opt.py preprocess --ds .tmp/m4s_packed --out preprocess_packed.json
  python benchmarks/bench_preprocess_opt.py readbench --ds .tmp/m4s_packed [--legacy data/m4s_bk] [--cold]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))  # for baseline_sovits GpuSampler


def _cmd_init(args):
    from usvc.cli.preprocess import main as cli_main
    t0 = time.perf_counter()
    cli_main(["init", args.dst, "--src", args.src, "--sr", "44100", "--hop", "512",
              "--packed", "--subset", str(args.subset)])
    dt = time.perf_counter() - t0
    size = sum(p.stat().st_size for p in Path(args.dst).glob("pack*"))
    print(json.dumps({"init_time_s": dt, "pack_bytes": size, "clips": args.subset}))
    Path("benchmarks/results").mkdir(exist_ok=True)
    Path("benchmarks/results/packed_init.json").write_text(
        json.dumps({"init_time_s": dt, "pack_bytes": size, "clips": args.subset}))


def _cmd_preprocess(args):
    import torch

    from usvc.backends.sovits import SoVitsBackend
    from usvc.data.engine import PreprocessEngine

    ds = args.ds
    spec = SoVitsBackend.feature_spec({})
    from baseline_sovits import GpuSampler  # noqa: E402
    sampler = GpuSampler(tag="preprocess_packed")
    sampler.start()
    t0 = time.perf_counter()
    engine = PreprocessEngine(ds)
    stats = engine.run([spec], device=args.device, dtype=args.dtype, packed=True)
    dt = time.perf_counter() - t0
    gpu = sampler.stop()
    size = sum(p.stat().st_size for p in Path(ds).glob("pack*"))
    feat_size = size  # includes audio staging; report both via idx counts
    import sqlite3
    conn = sqlite3.connect(str(Path(ds) / "pack.idx"))
    rows = conn.execute("SELECT feature, COUNT(*), SUM(length) FROM blocks GROUP BY feature").fetchall()
    conn.close()
    per_feat = {r[0]: {"count": r[1], "bytes": r[2]} for r in rows}
    from usvc.data.meta import load_meta
    meta = load_meta(ds)
    hours = sum(a.duration for a in meta.audios) / 3600
    out = {
        "dataset": ds, "clips": len(meta.audios), "audio_hours": hours,
        "wall_time_s": dt, "s_per_audio_hour": dt / hours,
        "x_realtime": hours * 3600 / dt,
        "pack_bytes": size, "gb_per_audio_hour": size / 1e9 / hours,
        "per_feature": per_feat,
        "engine_stats": stats.get("total") if stats else None,
        "gpu": gpu,
    }
    Path("benchmarks/results").mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "per_feature"}, indent=1, default=str)[:800])
    print(json.dumps(per_feat, indent=1))


def _cmd_readbench(args):
    """dataloader-pattern random reads: measure clips/s for packed vs legacy scattered.
    --cold drops page cache between iterations (needs root)."""
    import random

    import torch

    from usvc.data.meta import load_meta

    results = {}
    meta = load_meta(args.ds)
    keys = [(a.speaker, Path(a.file_name).stem) for a in meta.audios]
    rng = random.Random(0)
    sample = rng.sample(keys, min(args.n, len(keys)))

    def drop_cache():
        if args.cold:
            import subprocess
            subprocess.run(["sync"], check=False)
            subprocess.run(["sh", "-c", "echo 3 > /proc/sys/vm/drop_caches"], check=False)

    # packed
    from usvc.io.pack import PackReader
    feats = load_meta(args.ds).features
    units_hash = feats["units"]["contentvec"][0]["hash"] if feats.get("units", {}).get("contentvec") else None
    spec_hash = feats["spec"][0]["hash"] if feats.get("spec") else None
    f0_hash = feats["f0"][0]["hash"] if feats.get("f0") else None

    drop_cache()
    r = PackReader(args.ds, cache_entries=0)
    t0 = time.perf_counter()
    nbytes = 0
    for spk, stem in sample:
        for tag in (f"units/contentvec/{units_hash}", f"spec/{spec_hash}", f"f0/{f0_hash}", "audio44k/flac"):
            t = r.read(tag, spk, stem)
            nbytes += t.numel() * 4 if torch.is_tensor(t) else 0
    dt = time.perf_counter() - t0
    results["packed"] = {"clips_s": len(sample) / dt, "s": dt, "n": len(sample),
                         "mb_read": nbytes / 1e6, "cold": args.cold}
    r.close()

    # legacy scattered .pt (m4s_bk layout) — only if provided & overlapping
    if args.legacy:
        lmeta = load_meta(args.legacy)
        lkeys = [(a.speaker, Path(a.file_name).stem) for a in lmeta.audios]
        lsample = [k for k in sample if k in set(lkeys)][:len(sample)]
        lfeats = lmeta.features
        lu = lfeats["units"]["contentvec"][0]["hash"]
        ls = lfeats["spec"][0]["hash"]
        lf = lfeats["f0"][0]["hash"]
        drop_cache()
        t0 = time.perf_counter()
        nbytes = 0
        for spk, stem in lsample:
            for p in (Path(args.legacy) / "units/contentvec" / lu / spk / (stem + ".pt"),
                      Path(args.legacy) / "spec" / ls / spk / (stem + ".pt"),
                      Path(args.legacy) / "f0" / lf / spk / (stem + ".pt"),
                      Path(args.legacy) / "audio" / spk / (stem + ".wav")):
                if p.is_file():
                    if p.suffix == ".pt":
                        t = torch.load(p, weights_only=True, map_location="cpu")
                        nbytes += t.numel() * 4
                    else:
                        import soundfile as sf
                        nbytes += len(sf.read(str(p), dtype="float32")[0]) * 4
        dt = time.perf_counter() - t0
        results["legacy_scattered"] = {"clips_s": len(lsample) / dt, "s": dt, "n": len(lsample),
                                       "mb_read": nbytes / 1e6, "cold": args.cold}

    print(json.dumps(results, indent=1))
    Path("benchmarks/results").mkdir(exist_ok=True)
    Path("benchmarks/results/packed_readbench.json").write_text(json.dumps(results, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("init")
    pi.add_argument("--dst", required=True)
    pi.add_argument("--src", default="data/M4Singer/flac")
    pi.add_argument("--subset", type=int, default=8000)
    pi.set_defaults(func=_cmd_init)
    pp = sub.add_parser("preprocess")
    pp.add_argument("--ds", required=True)
    pp.add_argument("--device", default="cuda")
    pp.add_argument("--dtype", default="fp16")
    pp.add_argument("--out", default="benchmarks/results/preprocess_packed.json")
    pp.set_defaults(func=_cmd_preprocess)
    rb = sub.add_parser("readbench")
    rb.add_argument("--ds", required=True)
    rb.add_argument("--legacy", default=None)
    rb.add_argument("--n", type=int, default=400)
    rb.add_argument("--cold", action="store_true")
    rb.set_defaults(func=_cmd_readbench)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
