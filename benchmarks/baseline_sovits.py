"""Baseline measurement harness for the so-vits-svc path (preprocess / train / infer).

Measurement only: stages symlink subsets of data/m4s (no audio bytes copied), times the
real `usvc-preprocess run` engine, and records per-feature wall time + disk cost. GPU
utilisation is sampled by a detached `nvidia-smi` shell loop (an in-process sampler
deadlocks against usvc's internal ProcessPool fork - measured).

Usage:
    python benchmarks/baseline_sovits.py stage --n 8000
    python benchmarks/baseline_sovits.py preprocess --ds data/m4s_sub8k --per-feature
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from usvc.data.meta import DatasetMeta, load_meta, save_meta  # noqa: E402

SRC_DS = REPO / "data" / "m4s"
RESULTS = REPO / "benchmarks" / "results"
_SAMPLER_LOG = RESULTS / "gpu_samples.csv"
WRAP_TIMEOUT = 1800          # per-feature hard stop; a wedged teardown is reported, not hidden


def _spread_pick(audios, n):
    """Even stride over the corpus: preserves the duration distribution (no head bias)."""
    if n >= len(audios):
        return list(audios)
    step = len(audios) / n
    return [audios[int(i * step)] for i in range(n)]


def stage(dst: Path, n: int) -> dict:
    """Symlink audio/audio_16k for n spread picks + write meta.json. No audio bytes copied."""
    src_meta = load_meta(str(SRC_DS))
    picks = _spread_pick(src_meta.audios, n)
    if dst.exists():
        shutil.rmtree(dst)
    for kind in ("audio", "audio_16k"):
        for a in picks:
            s = SRC_DS / kind / a.speaker / a.file_name
            d = dst / kind / a.speaker / a.file_name
            d.parent.mkdir(parents=True, exist_ok=True)
            d.symlink_to(s)
    meta = DatasetMeta(path=dst / "meta.json", sr=src_meta.sr, hop=src_meta.hop,
                       f0_min=src_meta.f0_min, f0_max=src_meta.f0_max,
                       speakers=list(src_meta.speakers), audios=list(picks))
    save_meta(meta)
    tot = sum(a.duration for a in picks)
    info = {"dataset": str(dst), "n_clips": len(picks), "audio_h": round(tot / 3600, 3),
            "audio_s": round(tot, 1), "mean_clip_s": round(tot / len(picks), 2),
            "corpus_h": round(sum(a.duration for a in src_meta.audios) / 3600, 3),
            "coverage_pct": round(100 * tot / sum(a.duration for a in src_meta.audios), 2)}
    print(json.dumps(info, indent=2))
    return info


class GpuSampler:
    """Poll nvidia-smi from a detached shell loop; read the file at the end."""

    def __init__(self, path=_SAMPLER_LOG, interval=0.5, tag=""):
        self.path, self.interval, self.tag = Path(path), interval, tag
        self._proc = None

    def start(self):
        RESULTS.mkdir(parents=True, exist_ok=True)
        self.path.write_text("")
        cmd = (f'while true; do nvidia-smi --query-gpu=power.draw,utilization.gpu,'
               f'utilization.memory,memory.used --format=csv,noheader,nounits >> {self.path} '
               f'2>/dev/null; sleep {self.interval}; done')
        self._proc = subprocess.Popen(["bash", "-c", cmd], start_new_session=True,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def stop(self) -> dict:
        if self._proc is not None:
            try:
                import os as _os
                import signal as _sig
                _os.killpg(_os.getpgid(self._proc.pid), _sig.SIGKILL)
            except Exception:
                pass
            try:
                self._proc.wait(timeout=5)
            except Exception:
                pass
        if not self.path.exists():
            return {}
        rows = []
        for line in self.path.read_text().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 4:
                continue
            try:
                rows.append(tuple(float(p) for p in parts))
            except ValueError:
                continue
        if not rows:
            return {}
        ss = sorted(rows)

        def pct(q):
            return ss[min(len(ss) - 1, int(q * len(ss)))]

        return {
            "n_samples": len(ss),
            "gpu_util_mean": round(sum(s[1] for s in ss) / len(ss), 2),
            "gpu_util_p50": pct(0.5)[1], "gpu_util_p95": pct(0.95)[1],
            "mem_util_mean": round(sum(s[2] for s in ss) / len(ss), 2),
            "power_w_mean": round(sum(s[0] for s in ss) / len(ss), 1),
            "power_w_max": max(s[0] for s in ss),
            "mem_used_mb_max": max(s[3] for s in ss),
        }


def du_gb(p: Path) -> float:
    if not p.exists():
        return 0.0
    return float(subprocess.check_output(["du", "-sb", str(p)]).split()[0]) / 2**30


def env_info() -> dict:
    """Record the machine state that the numbers depend on."""
    import platform

    import torch
    info = {"python": platform.python_version(), "torch": torch.__version__,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "platform": platform.platform()}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update({"gpu": p.name, "cc": f"{p.major}.{p.minor}",
                     "sm_count": p.multi_processor_count,
                     "vram_gb": round(p.total_memory / 2**30, 2),
                     "driver": subprocess.check_output(
                         ["nvidia-smi", "--query-gpu=driver_version",
                          "--format=csv,noheader,nounits"]).decode().strip()})
    try:
        info["cpu"] = subprocess.check_output(
            ["bash", "-c", "lscpu | grep 'Model name' | cut -d: -f2 | xargs"]).decode().strip()
        info["cpu_count"] = int(subprocess.check_output(["nproc"]).decode().strip())
    except Exception:
        pass
    return info


def sovits_specs():
    from usvc.backends.sovits import SoVitsBackend
    return SoVitsBackend.feature_spec({})


def _tag(fc) -> str:
    return f"units/{fc.params.get('kind')}" if fc.kind == "units" else fc.kind


def run_one_feature(ds: Path, tag: str, device="cuda", dtype="fp32") -> dict:
    """Child-process entry: compute exactly one feature kind through the real engine."""
    from usvc.data.engine import PreprocessEngine
    from usvc.data.feature_config import FeatureSpec

    spec = sovits_specs()
    fc = next(c for c in spec.all_required() if _tag(c) == tag)
    meta = load_meta(str(ds))
    audio_h = sum(a.duration for a in meta.audios) / 3600
    sampler = GpuSampler(tag=tag)
    sampler.start()
    t0 = time.perf_counter()
    PreprocessEngine(str(ds)).run([FeatureSpec(**{fc.kind: fc})],
                                  device=device, dtype=dtype, force=True)
    el = time.perf_counter() - t0
    gpu = sampler.stop()
    p = ds / fc.path_tag
    return {"feature": tag, "elapsed_s": round(el, 1),
            "s_per_audio_h": round(el / audio_h, 2),
            "gb": round(du_gb(p), 2),
            "gb_per_audio_h": round(du_gb(p) / audio_h, 2),
            "n_pt": len(list(p.rglob("*.pt"))),
            "hash": fc.hash(), "gpu": gpu}


def run_preprocess(ds: Path, device="cuda", dtype="fp32", per_feature=False) -> dict:
    """per_feature: one child process per feature kind (isolates engine teardown wedges)."""
    from usvc.data.engine import PreprocessEngine

    spec = sovits_specs()
    meta = load_meta(str(ds))
    audio_h = sum(a.duration for a in meta.audios) / 3600
    result = {"dataset": str(ds), "n_clips": len(meta.audios),
              "audio_h": round(audio_h, 3), "device": device, "dtype": dtype,
              "env": env_info()}

    if per_feature:
        out = {}
        child = RESULTS / "_child.json"
        for fc in spec.all_required():
            tag = _tag(fc)
            if child.exists():
                child.unlink()
            cmd = [sys.executable, str(Path(__file__).resolve()), "_one",
                   "--ds", str(ds), "--feature", tag, "--device", device,
                   "--dtype", dtype, "--out", str(child)]
            t0 = time.perf_counter()
            try:
                subprocess.run(cmd, timeout=WRAP_TIMEOUT, check=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                out[tag] = json.loads(child.read_text())
            except subprocess.TimeoutExpired:
                out[tag] = {"timeout": True,
                            "elapsed_s": round(time.perf_counter() - t0, 1),
                            "gb": round(du_gb(ds / fc.path_tag), 2),
                            "n_pt": len(list((ds / fc.path_tag).rglob("*.pt"))),
                            "note": "engine teardown wedged; features were written, timing is an upper bound"}
            except subprocess.CalledProcessError as e:
                out[tag] = {"error": f"child rc={e.returncode}"}
            v = out[tag]
            print(f"  {tag:22s} {v.get('elapsed_s', '?'):>8}s  {v.get('gb', '?'):>6}GB  "
                  f"{v.get('gpu', {}).get('gpu_util_mean', '?')}% util", flush=True)
        result["per_feature"] = out
    else:
        sampler = GpuSampler()
        sampler.start()
        t0 = time.perf_counter()
        PreprocessEngine(str(ds)).run([spec], device=device, dtype=dtype)
        result["elapsed_s"] = round(time.perf_counter() - t0, 1)
        result["gpu"] = sampler.stop()
        result["feature_disk"] = {_tag(fc): {"gb": round(du_gb(ds / fc.path_tag), 2),
                                             "hash": fc.hash()} for fc in spec.all_required()}

    feat_total = sum(du_gb(ds / d) for d in ("mel", "spec", "f0", "rms", "units"))
    staged = du_gb(ds / "audio") + du_gb(ds / "audio_16k")
    if per_feature:
        result["elapsed_s"] = round(sum(v.get("elapsed_s", 0) for v in result["per_feature"].values()), 1)
        # combined GPU util = time-weighted mean over the sequential children
        w = {t: v for t, v in result["per_feature"].items() if v.get("gpu")}
        if w:
            tot_t = sum(v["elapsed_s"] for v in w.values())
            result["gpu"] = {
                "gpu_util_mean": round(sum(v["gpu"]["gpu_util_mean"] * v["elapsed_s"] for v in w.values()) / tot_t, 2),
                "power_w_mean": round(sum(v["gpu"]["power_w_mean"] * v["elapsed_s"] for v in w.values()) / tot_t, 1),
                "mem_used_mb_max": max(v["gpu"]["mem_used_mb_max"] for v in w.values()),
            }
        result["feature_disk"] = {t: {"gb": v.get("gb"), "hash": v.get("hash")}
                                  for t, v in result["per_feature"].items()}
    result.update({
        "clips_per_s": round(len(meta.audios) / result["elapsed_s"], 3),
        "realtime_factor": round(audio_h * 3600 / result["elapsed_s"], 2),
        "s_per_audio_h": round(result["elapsed_s"] / (audio_h * 3600), 3),
        "features_gb": round(feat_total, 2),
        "features_gb_per_audio_h": round(feat_total / audio_h, 2),
        "staged_gb": round(staged, 2),
        "total_gb_per_audio_h": round((feat_total + staged) / audio_h, 2),
    })
    print(json.dumps({k: v for k, v in result.items() if k != "per_feature"}, indent=2))
    return result


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stage")
    s.add_argument("--n", type=int, required=True)
    s.add_argument("--dst", default=None)
    p = sub.add_parser("preprocess")
    p.add_argument("--ds", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="fp32")
    p.add_argument("--per-feature", action="store_true")
    p.add_argument("--out", default="preprocess.json")
    o = sub.add_parser("_one")
    o.add_argument("--ds", required=True)
    o.add_argument("--feature", required=True)
    o.add_argument("--device", default="cuda")
    o.add_argument("--dtype", default="fp32")
    o.add_argument("--out", required=True)
    a = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)

    if a.cmd == "stage":
        stage(REPO / "data" / (a.dst or f"m4s_sub{a.n}"), a.n)
        return
    if a.cmd == "_one":
        rep = run_one_feature(REPO / a.ds, a.feature, device=a.device, dtype=a.dtype)
        Path(a.out).write_text(json.dumps(rep, indent=1))
        return
    rep = run_preprocess(REPO / a.ds, device=a.device, dtype=a.dtype, per_feature=a.per_feature)
    outp = RESULTS / a.out
    old = json.loads(outp.read_text()) if outp.exists() else {}
    old.update(rep)
    outp.write_text(json.dumps(old, indent=1))
    print(f"saved {outp}")


if __name__ == "__main__":
    main()
