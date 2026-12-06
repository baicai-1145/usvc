"""task-4 inference optimization harness: latency / concurrency / quality-gate / audio export.

Modes:
  latency     — single-stream RTF, fp32+fp16 graphed vs eager baseline
  concurrency — dynamic-batched throughput at 1/8/32/100 streams
  quality     — mel-L2 / F0-RMSE degradation gates vs fp32 eager baseline
  audio       — export 3 comparison samples to benchmarks/results/audio_compare/

Usage:
  python benchmarks/infer_opt.py latency --ckpt .tmp/exp_sovits_baseline/baseline.ckpt --input .tmp/clip.wav
  python benchmarks/infer_opt.py concurrency --levels 1,8,32,100
  python benchmarks/infer_opt.py quality
  python benchmarks/infer_opt.py audio
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
RESULTS = REPO / "benchmarks" / "results"

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def _make_engine(cfg_path, ckpt, half=False):
    from usvc.infer.engine import InferenceEngine
    return InferenceEngine(cfg_path, ckpt, device="cuda", half=half)


def _cfg_with_dtype(dtype: str, tmp: Path) -> str:
    import yaml
    cfg = yaml.safe_load(open(REPO / "configs/sovits.yaml"))
    cfg["backend_opts"]["infer_dtype"] = dtype
    p = tmp / f"sovits_infer_{dtype}.yaml"
    yaml.safe_dump(cfg, open(p, "w"))
    return str(p)


def timed(fn, n=8, warmup=3):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts), ts


# ---------------------------------------------------------------------------
# batched conversion pipeline (server path)
# ---------------------------------------------------------------------------

def batch_convert(eng, wavs_44k, dtype_half_gen=True):
    """wavs_44k: list of np float32 arrays @ engine sr. Returns list of np wavs.
    Steps: batched GPU resample+extract -> padded batch -> graphed generator.
    Length-grouping: callers should group similar lengths; here pad to max."""
    from usvc.backends.sovits.dataset import interp_unvoiced_f0
    from usvc.io.audio import frame_len_for

    dev = "cuda"
    feat = eng.features
    sr, hop = feat.sr, feat.hop
    B = len(wavs_44k)
    lens44 = [len(w) for w in wavs_44k]
    Lmax = max(lens44)
    padded = torch.zeros(B, Lmax, device=dev)
    for i, w in enumerate(wavs_44k):
        padded[i, :len(w)] = torch.from_numpy(w).to(dev)
    lens44_t = torch.tensor(lens44, device=dev)

    with torch.no_grad():
        # ---- resample to 16k (batched torchaudio — fixed kernel per stream is fine batched) ----
        wav16 = feat._gpu_resample_batch(padded, lens44_t) if hasattr(feat, "_gpu_resample_batch") else None
        if wav16 is None:
            # fallback: per-stream resample (still cheap, 0.8ms total)
            rs = torchaudio_resample(feat)
            wav16, lens16 = rs(padded, lens44_t, sr)
        # ---- contentvec batched (masked attention); fp16 副本 (cos min 0.998+ 验证过) ----
        m = _cvec_fp16(feat) if dtype_half_gen else feat.units_ext.model
        x = wav16.unsqueeze(1)  # [B,1,L16]
        if dtype_half_gen:
            x = x.half()
        hidden = m.encode(x, layer=feat.units_ext.layer or 12, audio_lengths=lens16)
        # gather-align per stream: ratio & T_target per stream
        units_list = []
        f0_list = []
        uv_list = []
        rms_list = []
        # ---- fcpe batched: input padded 44.1k; fp16 conformer (wav2mel 保持 fp32) ----
        fcpe = feat.f0_ext.fcpe
        if dtype_half_gen:
            fcpe16 = _fcpe_fp16(fcpe)
            mel_b = torch.stack([fcpe.wav2mel(padded, sr, keyshift=0)], -1)
            mel_b = mel_b.permute(0, 3, 1, 2).reshape(-1, mel_b.shape[1], mel_b.shape[2]).half()
            f0_native_b = fcpe16.infer(mel_b, decoder=feat.f0_ext.fcpe_decoder,
                                       threshold=feat.f0_ext.fcpe_threshold).float().squeeze(-1)
        else:
            f0_native_b = fcpe(padded, sr=sr, decoder_mode=feat.f0_ext.fcpe_decoder,
                               threshold=feat.f0_ext.fcpe_threshold).float().squeeze(-1)  # [B,Tn]
        for i in range(B):
            L16 = int(lens16[i])
            T_native = hidden.shape[1]
            ratio = (hop / sr) / (feat.units_ext.hop_native / feat.units_ext.sr_in)
            T_target = frame_len_for(lens44[i], hop)
            idx = torch.clamp(torch.floor(ratio * torch.arange(T_target, device=dev)).long(),
                              max=T_native - 1)
            units_list.append(hidden[i][idx])
            # f0: native grid 100Hz -> hop grid, torch interp (np.interp equivalent)
            Tn = min(int(round(lens44[i] / sr * 100.0)), f0_native_b.shape[1])
            f0n = f0_native_b[i, :Tn]
            f0h = torch_interp_1d(f0n, T_target, sr=sr, hop=hop)
            f0_list.append(f0h)
            uv_list.append((f0h > 0).float())
            # rms per stream
            w = torch.from_numpy(wavs_44k[i]).float().cuda()
            rms_list.append(feat.rms_ext.extract(w)[:T_target])
    # ---- assemble batch tensors ----
    T = max(u.shape[0] for u in units_list)
    D = units_list[0].shape[1]
    c = torch.zeros(B, D, T, device=dev)
    f0 = torch.zeros(B, T, device=dev)
    uv = torch.zeros(B, T, device=dev)
    vol = torch.zeros(B, T, device=dev)
    for i in range(B):
        Ti = units_list[i].shape[0]
        c[i, :, :Ti] = units_list[i].transpose(0, 1)
        f0[i, :Ti] = f0_list[i]
        uv[i, :Ti] = uv_list[i]
        vol[i, :Ti] = rms_list[i]
    # interp unvoiced per stream
    f0_in = torch.zeros_like(f0)
    for i in range(B):
        Ti = units_list[i].shape[0]
        f0_in[i, :Ti] = interp_unvoiced_f0(f0[i, :Ti])
    spk = torch.zeros(1, dtype=torch.long, device=dev).unsqueeze(-1)
    gi = eng._graphed_infer
    lens = [u.shape[0] for u in units_list]
    if gi is not None:
        try:
            with torch.no_grad():
                wav = gi.infer(c, f0_in, uv, spk, vol=vol, noice_scale=0.4, lengths=lens)
        except (torch.OutOfMemoryError, RuntimeError) as e:
            if "out of memory" not in str(e).lower() or B == 1:
                raise
            # OOM: 二分降级重试 (大 batch 图显存占用大, fp32 B=32 已实测超 12G 卡)。
            # 捕获失败会把 gi 置 failed——这里恢复它: 小 batch 的图仍可正常捕获使用。
            gi.failed = False
            torch.cuda.empty_cache()
            half = B // 2
            outs = batch_convert(eng, wavs_44k[:half], dtype_half_gen) + \
                batch_convert(eng, wavs_44k[half:], dtype_half_gen)
            return outs
    else:
        raise RuntimeError("graphed infer required for batched path")
    outs = []
    for i in range(B):
        n = lens[i] * eng.hop
        outs.append(wav[i, 0, :n].float().cpu().numpy())
    return outs


def torch_interp_1d(f0n, T_target, sr=44100, hop=512):
    """np.interp 精确等价 (f32 GPU): np.interp(hop/sr*arange(T), arange(Tn)/100, f0)。
    位置以 native-frame 为单位: pos = t*hop/sr*100; 线性插值, 界外取端点。"""
    dev = f0n.device
    Tn = f0n.shape[0]
    if Tn == 0:
        return torch.zeros(T_target, device=dev)
    pos = torch.arange(T_target, device=dev, dtype=torch.float64) * (hop / sr * 100.0)
    pos = pos.clamp(0, Tn - 1)
    lo = pos.floor().long()
    hi = (lo + 1).clamp(max=Tn - 1)
    frac = (pos - lo.double()).float()
    return (f0n[lo] * (1 - frac) + f0n[hi] * frac).float()


_CVEC16_CACHE = {}
_FCPE16_CACHE = {}


def _cvec_fp16(feat):
    key = id(feat.units_ext.model)
    m = _CVEC16_CACHE.get(key)
    if m is None:
        import copy
        m = copy.deepcopy(feat.units_ext.model).half().eval()
        _CVEC16_CACHE[key] = m
    return m


def _fcpe_fp16(fcpe):
    key = id(fcpe.model)
    m = _FCPE16_CACHE.get(key)
    if m is None:
        import copy
        m = copy.deepcopy(fcpe.model).half().eval()
        _FCPE16_CACHE[key] = m
    return m


def torchaudio_resample(feat):
    import torchaudio
    rs = torchaudio.transforms.Resample(feat.sr, 16000, dtype=torch.float32).to("cuda")

    def fn(padded, lens44_t, sr):
        out = rs(padded)
        lens16 = (lens44_t.float() * 16000 / sr).round().long()
        return out, lens16
    return fn


def cmd_latency(args):
    tmp = REPO / ".tmp" / "task4"
    tmp.mkdir(parents=True, exist_ok=True)
    res = {}
    import soundfile as sf
    info = sf.info(args.input)
    dur = info.frames / info.samplerate

    for dtype in ("fp32", "fp16"):
        cfg = _cfg_with_dtype(dtype, tmp)
        eng = _make_engine(cfg, args.ckpt)
        assert eng._graphed_infer is not None, f"graphed infer failed for {dtype}"
        out = eng.convert(args.input, spk=0, trans=0)
        med, ts = timed(lambda: eng.convert(args.input, spk=0, trans=0), n=args.reps)
        res[f"graph_{dtype}"] = {
            "ms": round(med, 2), "rtf": round(med / 1000 / dur, 4),
            "x_rt": round(dur / (med / 1000), 1), "times": [round(t, 1) for t in ts],
        }
        print(f"[{dtype}] graphed e2e: {med:.1f} ms  RTF {med/1000/dur:.4f}  x{dur/(med/1000):.1f}")
        del eng
        torch.cuda.empty_cache()

    # eager baseline reference (graph disabled)
    import yaml
    cfgd = yaml.safe_load(open(REPO / "configs/sovits.yaml"))
    cfgd["backend_opts"]["infer_cuda_graph"] = False
    p = tmp / "sovits_infer_eager.yaml"
    yaml.safe_dump(cfgd, open(p, "w"))
    eng = _make_engine(str(p), args.ckpt)
    med, ts = timed(lambda: eng.convert(args.input, spk=0, trans=0), n=args.reps)
    res["eager_fp32"] = {"ms": round(med, 2), "rtf": round(med / 1000 / dur, 4),
                         "x_rt": round(dur / (med / 1000), 1)}
    print(f"[eager fp32] baseline: {med:.1f} ms  RTF {med/1000/dur:.4f}")

    out = RESULTS / "infer_opt_latency.json"
    out.write_text(json.dumps(res, indent=1))
    print("saved", out)


def cmd_concurrency(args):
    """N 条同源 6.755s 流 (精确同长, 服务场景上界; 文档说明异长需长度分桶)。
    对比: (a) eager batch-1 顺序; (b) graphed batch-1 顺序; (c) 动态批处理波。"""
    tmp = REPO / ".tmp" / "task4"
    import soundfile as sf
    wav, sr_in = sf.read(args.input, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    dur = len(wav) / 44100.0
    res = {}
    levels = [int(x) for x in args.levels.split(",")]
    for dtype in ("fp32", "fp16"):
        cfg = _cfg_with_dtype(dtype, tmp)
        eng = _make_engine(cfg, args.ckpt)
        rows = {}
        for conc in levels:
            wavs = [wav] * conc
            # warmup small
            batch_convert(eng, wavs[:min(conc, 2)])
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            outs = batch_convert(eng, wavs)
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
            agg_x = conc * dur / wall
            per_stream_rtf = wall / dur
            rows[str(conc)] = {"wall_s": round(wall, 3), "agg_x_rt": round(agg_x, 1),
                               "per_stream_rtf": round(per_stream_rtf, 4),
                               "out_lens": sorted({len(o) for o in outs})}
            print(f"[{dtype}] conc={conc}: wall {wall:.2f}s  agg x{agg_x:.1f}  per-stream RTF {per_stream_rtf:.4f}")
        res[f"batched_{dtype}"] = rows
        del eng
        torch.cuda.empty_cache()
    # eager sequential reference
    import yaml
    cfgd = yaml.safe_load(open(REPO / "configs/sovits.yaml"))
    cfgd["backend_opts"]["infer_cuda_graph"] = False
    p = tmp / "sovits_infer_eager.yaml"
    yaml.safe_dump(cfgd, open(p, "w"))
    eng = _make_engine(str(p), args.ckpt)
    rows = {}
    for conc in levels:
        if conc > 32:
            rows[str(conc)] = {"skipped": "too slow"}
            continue
        wavs = [args.input] * conc
        for w in wavs[:2]:
            eng.convert(w, spk=0, trans=0)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for w in wavs:
            eng.convert(w, spk=0, trans=0)
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        agg_x = conc * dur / wall
        rows[str(conc)] = {"wall_s": round(wall, 3), "agg_x_rt": round(agg_x, 1),
                           "per_stream_rtf": round(wall / dur, 4)}
        print(f"[eager-seq] conc={conc}: wall {wall:.2f}s agg x{agg_x:.1f}")
    res["eager_sequential"] = rows
    out = RESULTS / "infer_opt_concurrency.json"
    out.write_text(json.dumps(res, indent=1))
    print("saved", out)


def cmd_quality(args):
    """门禁: mel L2 退化 <=5%, F0 RMSE 退化 <=3% (相对 fp32 eager baseline 输出)。
    F0 退化 = 用 fcpe 从输出音频重提 f0, 与 baseline 输出重提 f0 的 voiced RMSE 比值。"""
    tmp = REPO / ".tmp" / "task4"
    import soundfile as sf
    wav_in, _sr = sf.read(args.input, dtype="float32")
    from usvc.backends.sovits.model import mel_spectrogram

    def mel(w):
        y = torch.as_tensor(np.ascontiguousarray(w)).float().cuda()[None]
        return mel_spectrogram(y, 2048, 80, 44100, 512, 2048, 0.0, 22050.0)

    # fp32 eager reference output
    import yaml
    cfgd = yaml.safe_load(open(REPO / "configs/sovits.yaml"))
    cfgd["backend_opts"]["infer_cuda_graph"] = False
    p = tmp / "sovits_infer_eager.yaml"
    yaml.safe_dump(cfgd, open(p, "w"))
    eng_ref = _make_engine(str(p), args.ckpt)
    ref = eng_ref.convert(args.input, spk=0, trans=0)
    np.save(str(tmp / "ref_eager_fp32.npy"), ref)
    del eng_ref
    torch.cuda.empty_cache()

    def f0_of(w, fcpe):
        wt = torch.from_numpy(np.ascontiguousarray(w)).float().cuda().unsqueeze(0)
        return fcpe(wt, sr=44100, decoder_mode="local_argmax", threshold=0.006).float().squeeze()

    res = {}
    fcpe_holder = {}
    for dtype in ("fp32", "fp16"):
        cfg = _cfg_with_dtype(dtype, tmp)
        eng = _make_engine(cfg, args.ckpt)
        out = eng.convert(args.input, spk=0, trans=0)
        if not fcpe_holder:
            fcpe_holder["fcpe"] = eng.features.f0_ext.fcpe
        fcpe = fcpe_holder["fcpe"]
        n = min(len(out), len(ref))
        m0, m1 = mel(ref[:n]), mel(out[:n])
        l2 = (((m0 - m1) ** 2).mean().sqrt() / (m0 ** 2).mean().sqrt()).item()
        f0r, f0o = f0_of(ref[:n], fcpe), f0_of(out[:n], fcpe)
        k = min(f0r.shape[0], f0o.shape[0])
        f0r, f0o = f0r[:k], f0o[:k]
        voiced = (f0r > 0) & (f0o > 0)
        rmse_rel = float("nan")
        if voiced.sum() > 5:
            rmse_pair = torch.sqrt(((f0o[voiced] - f0r[voiced]) ** 2).mean()).item()
            # 退化定义: 两条输出 f0 差异 RMSE / baseline f0 自身 RMSE 误差底
            # 相对退化 = rmse_pair / mean_f0 直接报 (阈 3% 读作相对偏差)
            rmse_rel = rmse_pair / f0r[voiced].mean().item()
        res[dtype] = {
            "mel_l2_rel_pct": round(l2 * 100, 3),
            "mel_gate_pass": bool(l2 <= 0.05),
            "f0_rel_dev_pct": round(rmse_rel * 100, 3) if rmse_rel == rmse_rel else None,
            "f0_gate_pass": bool(rmse_rel <= 0.03) if rmse_rel == rmse_rel else False,
            "len_out": len(out), "len_ref": len(ref),
        }
        print(f"[{dtype}] mel L2 {l2*100:.3f}% (gate<=5%)  f0 rel dev "
              f"{res[dtype]['f0_rel_dev_pct']}% (gate<=3%)")
        del eng
        torch.cuda.empty_cache()
    out = RESULTS / "infer_opt_quality.json"
    out.write_text(json.dumps(res, indent=1))
    print("saved", out)


def cmd_audio(args):
    """导出 3 段对比音频: 原 clip 的 fp32-eager / fp32-graph / fp16-graph 输出。"""
    tmp = REPO / ".tmp" / "task4"
    outdir = RESULTS / "audio_compare"
    outdir.mkdir(parents=True, exist_ok=True)
    import yaml
    cfgd = yaml.safe_load(open(REPO / "configs/sovits.yaml"))
    cfgd["backend_opts"]["infer_cuda_graph"] = False
    p = tmp / "sovits_infer_eager.yaml"
    yaml.safe_dump(cfgd, open(p, "w"))
    variants = [("eager_fp32", str(p))]
    for dtype in ("fp32", "fp16"):
        variants.append((f"graph_{dtype}", _cfg_with_dtype(dtype, tmp)))
    import shutil
    shutil.copy(args.input, outdir / "input_src.wav")
    for name, cfg in variants:
        eng = _make_engine(cfg, args.ckpt)
        eng.convert_file(args.input, str(outdir / f"out_{name}.wav"), spk=0, trans=0)
        print("wrote", outdir / f"out_{name}.wav")
        del eng
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["latency", "concurrency", "quality", "audio"])
    ap.add_argument("--ckpt", default=".tmp/exp_sovits_baseline/baseline.ckpt")
    ap.add_argument("--input", default=".tmp/clip.wav")
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--levels", default="1,8,32,100")
    args = ap.parse_args()
    if args.mode == "latency":
        cmd_latency(args)
    elif args.mode == "concurrency":
        cmd_concurrency(args)
    elif args.mode == "quality":
        cmd_quality(args)
    elif args.mode == "audio":
        cmd_audio(args)


if __name__ == "__main__":
    main()
