"""Phase-1 preprocessing benchmark driver: fast online-layout pipeline, both routes.

Measures wall time / x-realtime / disk GB-per-audio-hour / GPU utilization for:
  python benchmarks/bench_phase1.py preprocess --ds .tmp/phase1/p8k --out results/p1_fast_triton.json
  python benchmarks/bench_phase1.py preprocess --ds ... --notriton --out results/p1_fast_notriton.json
  python benchmarks/bench_phase1.py preprocess --ds ... --slow   (legacy fp32 per-clip units, stored sms)

--notriton simulates a triton-less machine exactly like benchmarks/eager_fallback.py
(sitecustomize shadowing) — the Pure-Torch route proof.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).parent))

NOTRITON = REPO / ".tmp" / "task17" / "nopythontriton"


def _run_inner(args):
    import torch

    from usvc.backends.sovits import SoVitsBackend
    from usvc.data.engine import PreprocessEngine
    from usvc.data.meta import load_meta
    from usvc.data.packed_engine import run_packed

    if args.slow:
        os.environ["USVC_PREPROCESS_SLOW"] = "1"
        os.environ["USVC_STORE_SMS"] = "1"

    from baseline_sovits import GpuSampler  # noqa: E402
    sampler = GpuSampler(tag="phase1_preprocess")
    sampler.start()
    t0 = time.perf_counter()
    engine = PreprocessEngine(args.ds)
    spec = SoVitsBackend.feature_spec({})
    stats = engine.run([spec], device="cuda", dtype="fp16", packed=True)
    dt = time.perf_counter() - t0
    gpu = sampler.stop()

    ds = Path(args.ds)
    size = sum(p.stat().st_size for p in ds.glob("pack*") if p.suffix in (".bin",))
    conn = sqlite3.connect(str(ds / "pack.idx"))
    rows = conn.execute("SELECT feature, COUNT(*), SUM(length) FROM blocks GROUP BY feature").fetchall()
    conn.close()
    per_feat = {r[0]: {"count": r[1], "bytes": r[2]} for r in rows}
    meta = load_meta(args.ds)
    hours = sum(a.duration for a in meta.audios) / 3600
    feat_bytes = sum(v["bytes"] for k, v in per_feat.items() if not k.startswith("audio"))
    all_bytes = sum(v["bytes"] for v in per_feat.values())
    out = {
        "dataset": args.ds, "clips": len(meta.audios), "audio_hours": hours,
        "wall_time_s": dt, "x_realtime": hours * 3600 / dt,
        "gb_per_hour_features_only": feat_bytes / 1e9 / hours,
        "gb_per_hour_all_in": all_bytes / 1e9 / hours,
        "per_feature": per_feat,
        "engine_stats": stats.get("total") if stats else None,
        "gpu": gpu,
        "route": "slow-legacy" if args.slow else ("pure-torch-notriton" if args.notriton else "triton"),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k not in ("per_feature", "engine_stats")}, indent=1, default=str))
    print(json.dumps(per_feat, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["preprocess"])
    p.add_argument("--ds", required=True)
    p.add_argument("--out", default="benchmarks/results/p1_fast.json")
    p.add_argument("--notriton", action="store_true")
    p.add_argument("--slow", action="store_true")
    args = p.parse_args()

    if args.notriton:
        if not NOTRITON.is_dir():
            raise SystemExit(f"notriton shim missing: {NOTRITON}")
        env = dict(os.environ, PYTHONPATH=str(NOTRITON) + os.pathsep + os.environ.get("PYTHONPATH", ""))
        code = (
            "import sys; "
            "sys.path.insert(0, 'benchmarks'); "
            "import bench_phase1; "
            "a = type('A', (), {'ds': sys.argv[1], 'out': sys.argv[2], 'slow': False, 'notriton': True})(); "
            "bench_phase1._run_inner(a)"
        )
        r = subprocess.run([sys.executable, "-c", code, args.ds, args.out], cwd=str(REPO), env=env)
        sys.exit(r.returncode)
    _run_inner(args)


if __name__ == "__main__":
    main()
