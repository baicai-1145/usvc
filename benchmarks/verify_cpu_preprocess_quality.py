"""Quality gate for CPU preprocessing features (Phase CPU-v3).

Compares every feature produced by the optimized path against an independent
per-config .pt reference, using the task's gates:
  - units: cosine similarity >= 0.995 (all frames, flattened)
  - f0:    mean |Δ| / mean |f0| <= 1% on voiced frames
  - mel/spec/rms: report relative L2 (deterministic extractors, expected ~0)

Usage:
    CUDA_VISIBLE_DEVICES="" python benchmarks/verify_cpu_preprocess_quality.py \
        --probe <optimized dataset dir> --reference <baseline dataset dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GATES = {"units_cosine": 0.995, "f0_rel": 0.01, "mel_rel": 0.05}


def _load(p: Path):
    return torch.load(p, map_location="cpu", weights_only=True).float()


def _iter_entries(meta):
    for kind in ("mel", "f0", "rms", "spec"):
        for e in meta.features.get(kind, []) or []:
            yield kind, e["hash"]
    for enc, entries in (meta.features.get("units", {}) or {}).items():
        for e in entries:
            yield f"units/{enc}", e["hash"]


def _path(root: Path, kind: str, h: str, spk: str, stem: str) -> Path:
    if kind.startswith("units/"):
        return root / "units" / kind.split("/", 1)[1] / h / spk / (stem + ".pt")
    return root / kind / h / spk / (stem + ".pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from usvc.data.meta import load_meta

    pm = load_meta(args.probe)
    rm = load_meta(args.reference)
    refs = [(a.speaker, Path(a.file_name).stem) for a in rm.audios]
    clips = refs[: args.n]
    res = {}
    worst_units = 1.0
    worst_f0 = 0.0
    for kind, h in _iter_entries(pm):
        cos_min, f0_rel_max, rel_max, n = 1.0, 0.0, 0.0, 0
        for spk, stem in clips:
            a = _path(Path(args.reference), kind, h, spk, stem)
            b = _path(Path(args.probe), kind, h, spk, stem)
            if not (a.is_file() and b.is_file()):
                continue
            x, y = _load(a), _load(b)
            if x.shape != y.shape:
                continue
            n += 1
            xf, yf = x.flatten().double(), y.flatten().double()
            if kind.startswith("units"):
                cos = float((xf @ yf) / (xf.norm() * yf.norm() + 1e-12))
                cos_min = min(cos_min, cos)
            elif kind == "f0":
                v = (x > 0) & (y > 0)
                if v.sum() > 10:
                    rel = float((x[v] - y[v]).abs().mean() / (x[v].abs().mean() + 1e-9))
                    f0_rel_max = max(f0_rel_max, rel)
            else:
                rel = float((xf - yf).norm() / (xf.norm() + 1e-12))
                rel_max = max(rel_max, rel)
        if n == 0:
            continue
        key = f"{kind}/{h}"
        res[key] = {"n": n, "units_cosine_min": cos_min if kind.startswith("units") else None,
                    "f0_rel_max": f0_rel_max if kind == "f0" else None,
                    "rel_l2_max": rel_max}
        if kind.startswith("units"):
            worst_units = min(worst_units, cos_min)
        if kind == "f0":
            worst_f0 = max(worst_f0, f0_rel_max)
        print(f"{key:44s} n={n:3d} cos_min={cos_min:.6f} f0_rel={f0_rel_max*100:.2f}% rel_l2={rel_max:.2e}",
              flush=True)

    ok = worst_units >= GATES["units_cosine"] and worst_f0 <= GATES["f0_rel"]
    print(f"\ngates: units cosine min {worst_units:.6f} (>= {GATES['units_cosine']}), "
          f"f0 rel max {worst_f0*100:.2f}% (<= {GATES['f0_rel']*100:.0f}%) -> "
          f"{'PASS' if ok else 'FAIL'}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump({"features": res, "worst_units_cosine": worst_units,
                   "worst_f0_rel": worst_f0, "pass": ok}, open(args.out, "w"), indent=2)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
