"""CPU preprocessing benchmark: production-path run() over the union of all backend specs.

Usage:
    CUDA_VISIBLE_DEVICES="" python benchmarks/bench_cpu_preprocess.py --ds data/cpu_sub400 [--out .tmp/pp.json]

Measures wall time of PreprocessEngine.run() with ALL backend feature configs in one call
(f0 inference dedupe + units batching active), plus per-kind attribution inside the engine.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmarks"))


def clone_subset(src: Path, dst: Path) -> None:
    """Copy audio symlinks + a featureless meta.json so each run re-extracts."""
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for sub in ("audio", "audio_16k"):
        shutil.copytree(src / sub, dst / sub, symlinks=True)
    shutil.copy(src / "meta.json", dst / "meta.json")
    from usvc.data.meta import load_meta, save_meta
    m = load_meta(str(dst))
    m.features = {"mel": [], "f0": [], "rms": [], "spec": [], "units": {}}
    save_meta(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="data/cpu_sub400")
    ap.add_argument("--work", default=".tmp/pp_work")
    ap.add_argument("--out", default=None)
    ap.add_argument("--keep", action="store_true", help="keep the work dir (features stay valid)")
    ap.add_argument("--per-tag", action="store_true", help="run each config separately for attribution")
    args = ap.parse_args()

    import torch
    from baseline_backends import required_union
    from usvc.data.engine import PreprocessEngine
    from usvc.data.feature_config import FeatureSpec
    from usvc.data.meta import load_meta

    src = Path(args.ds)
    work = Path(args.work)
    clone_subset(src, work)

    union = required_union()
    # one FeatureSpec per config so run() sees every config in a single call
    specs = [FeatureSpec(**{fc.kind: fc}) for fc in union.values()]
    meta = load_meta(str(work))
    audio_h = sum(a.duration for a in meta.audios) / 3600

    print(f"[bench] {len(meta.audios)} clips, {audio_h:.4f} audio-h, "
          f"{len(specs)} configs, torch_threads={torch.get_num_threads()}", flush=True)
    per_tag = {}
    if args.per_tag:
        total = 0.0
        for fc in union.values():
            t1 = time.perf_counter()
            PreprocessEngine(str(work)).run([FeatureSpec(**{fc.kind: fc})], device="cpu",
                                            dtype="fp32", force=False)
            el = time.perf_counter() - t1
            per_tag[fc.path_tag] = round(el, 1)
            total += el
            print(f"  {fc.path_tag:44s} {el:7.1f}s", flush=True)
    else:
        t0 = time.perf_counter()
        PreprocessEngine(str(work)).run(specs, device="cpu", dtype="fp32", force=False)
        total = time.perf_counter() - t0

    out = {"n_clips": len(meta.audios), "audio_h": round(audio_h, 4),
           "total_s": round(total, 1),
           "x_realtime": round(audio_h * 3600 / total, 2),
           "torch_threads": torch.get_num_threads()}
    if per_tag:
        out["per_tag"] = per_tag
    print(json.dumps(out, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(args.out, "w"), indent=2)
    if not args.keep:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
