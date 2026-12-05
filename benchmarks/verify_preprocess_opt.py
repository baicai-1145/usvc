"""Quality-gate verification for the packed preprocessing optimization.

Compares packed-container features (fp16 compute + quantized storage) against
the fp32 baseline .pt reference files (scattered, computed with the original
pipeline) on shared clips.

Gates (from task-2):
  - units fp16 vs fp32: cosine similarity > 0.999 on 50 random clips
  - f0 fp16 vs fp32: voiced-frame RMSE degradation < 1%
  - mel/spec/rms storage: deterministic reconstruction, report relative error
Outputs: benchmarks/results/preprocess_opt_verify.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))


def cos_sim(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return float((a @ b) / (a.norm() * b.norm() + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packed", required=True, help="packed dataset dir")
    ap.add_argument("--reference", required=True, help="dataset dir with baseline fp32 .pt features")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", default="benchmarks/results/preprocess_opt_verify.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from usvc.data.meta import load_meta
    from usvc.io.pack import PackReader

    meta_p = load_meta(args.packed)
    meta_r = load_meta(args.reference)
    reader = PackReader(args.packed, cache_entries=0)

    # shared clips by (speaker, stem)
    ref_files = {(a.speaker, Path(a.file_name).stem) for a in meta_r.audios}
    pack_files = [(a.speaker, Path(a.file_name).stem) for a in meta_p.audios
                  if (a.speaker, Path(a.file_name).stem) in ref_files]
    rng = random.Random(args.seed)
    sample = rng.sample(pack_files, min(args.n, len(pack_files)))

    out = {"n_clips": len(sample), "packed": args.packed, "reference": args.reference, "features": {}}

    def ref_path(kind, sub, fhash, spk, stem):
        if kind == "units":
            return Path(args.reference) / "units" / sub / fhash / spk / (stem + ".pt")
        return Path(args.reference) / kind / fhash / spk / (stem + ".pt")

    # discover reference hashes from reference meta
    feats = meta_r.features
    checks = []
    for e in feats.get("units", {}).get("contentvec", []):
        checks.append(("units", "contentvec", e["hash"]))
    for kind in ("mel", "spec", "f0", "rms"):
        for e in feats.get(kind, []):
            checks.append((kind, None, e["hash"]))

    for kind, sub, fhash in checks:
        # does the packed dataset have this tag?
        tag = f"units/{sub}/{fhash}" if kind == "units" else f"{kind}/{fhash}"
        probe = sample[0]
        if not reader.exists(tag, probe[0], probe[1]):
            out["features"][tag] = {"skipped": "not present in packed container"}
            continue
        rows = []
        for spk, stem in sample:
            rp = ref_path(kind, sub, fhash, spk, stem)
            if not rp.is_file():
                continue
            ref = torch.load(rp, weights_only=True, map_location="cpu").float()
            new = reader.read(tag, spk, stem).float()
            T = min(ref.shape[0], new.shape[0])
            ref, new = ref[:T], new[:T]
            row = {"clip": f"{spk}/{stem}", "frames": T,
                   "cos": cos_sim(ref, new),
                   "relerr_mean": float((new - ref).abs().mean() / (ref.abs().mean() + 1e-9))}
            if kind == "f0":
                voiced = ref > 0
                if voiced.any():
                    rmse_ref = float((ref[voiced]).pow(2).mean().sqrt())
                    rmse_diff = float((new[voiced] - ref[voiced]).pow(2).mean().sqrt())
                    row["voiced_rmse_hz"] = rmse_diff
                    row["voiced_rel"] = rmse_diff / (float(ref[voiced].mean()) + 1e-9)
                row["uv_mismatch_frac"] = float(((ref > 0) != (new > 0)).float().mean())
            rows.append(row)
        if not rows:
            out["features"][tag] = {"skipped": "no overlapping reference files"}
            continue
        agg = {
            "n": len(rows),
            "cos_min": min(r["cos"] for r in rows),
            "cos_mean": float(np.mean([r["cos"] for r in rows])),
            "relerr_mean": float(np.mean([r["relerr_mean"] for r in rows])),
            "relerr_max": max(r["relerr_mean"] for r in rows),
        }
        if kind == "f0":
            agg["voiced_rmse_hz_mean"] = float(np.mean([r.get("voiced_rmse_hz", 0) for r in rows]))
            agg["voiced_rel_mean"] = float(np.mean([r.get("voiced_rel", 0) for r in rows]))
            agg["uv_mismatch_frac_mean"] = float(np.mean([r["uv_mismatch_frac"] for r in rows]))
        agg["pass"] = (agg["cos_min"] > 0.999) if kind == "units" else None
        out["features"][tag] = agg
        out["features"][tag]["per_clip_sample"] = rows[:5]

    # gates
    gates = {}
    for tag, f in out["features"].items():
        if "cos_min" in f and tag.startswith("units"):
            gates[f"{tag}:cos>0.999"] = bool(f["cos_min"] > 0.999)
        if tag.startswith("f0") and "voiced_rel_mean" in f:
            gates[f"{tag}:voiced_rel<1%"] = bool(f["voiced_rel_mean"] < 0.01)
    out["gates"] = gates
    out["all_pass"] = all(gates.values()) if gates else False
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({"gates": gates, "all_pass": out["all_pass"]}, indent=1))
    for tag, f in out["features"].items():
        if "cos_mean" in f:
            print(f"{tag}: cos_min {f['cos_min']:.5f} relerr {f['relerr_mean']*100:.4f}% n={f['n']}")


if __name__ == "__main__":
    main()
