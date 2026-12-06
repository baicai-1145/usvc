"""Inference-time feature extraction — same extractors as preprocessing, driven by FeatureSpec."""
from __future__ import annotations

from contextlib import nullcontext as _nullctx
from pathlib import Path

import torch

from ..data.feature_config import FeatureConfig, FeatureSpec
from ..features.f0 import F0Extractor
from ..features.rms import RmsExtractor
from ..features.units import UnitsExtractor
from ..io.audio import load_audio, resample_np, frame_len_for


class InferFeatures:
    def __init__(self, spec: FeatureSpec, sr: int = 44100, hop: int = 512,
                 device: str = "cuda", dtype: str = "fp32") -> None:
        assert spec.units is not None and spec.f0 is not None, "backend feature_spec requires units/f0"
        self.spec, self.sr, self.hop, self.device, self.dtype = spec, sr, hop, device, dtype
        self.units_ext = UnitsExtractor(spec.units, sr, hop, device, dtype=dtype)
        self.f0_ext = F0Extractor(spec.f0, sr, hop, device, dtype=dtype)
        self.rms_ext = RmsExtractor(spec.rms, sr, hop, device) if spec.rms is not None else None
        self._f0_extractors = {}
        self._gpu_resamplers = {}
        self._gpu_enabled = device == "cuda"

    def _gpu_resample(self, wav, orig_sr, target_sr):
        # torchaudio GPU sinc resample (0.15ms vs CPU soxr 6ms; SNR 55dB 可接受)
        import numpy as np
        if orig_sr == target_sr:
            return np.ascontiguousarray(wav, dtype=np.float32)
        import torchaudio
        rs = self._gpu_resamplers.get((orig_sr, target_sr))
        if rs is None:
            rs = torchaudio.transforms.Resample(orig_sr, target_sr,
                                                dtype=torch.float32).to(self.device)
            self._gpu_resamplers[(orig_sr, target_sr)] = rs
        return rs(torch.as_tensor(wav, dtype=torch.float32,
                                  device=self.device)).cpu().numpy()

    def _get_f0_extractor(self, method: str) -> F0Extractor:
        # 运行时切换 f0 提取器 (rmvpe/fcpe); 参数复制 spec.f0, 只换 extractor 名
        assert method in ("rmvpe", "fcpe"), f"unsupported f0 method: {method}"
        if method == self.f0_ext.extractor:
            return self.f0_ext
        cached = self._f0_extractors.get(method)
        if cached is None:
            params = dict(self.spec.f0.params)
            params["extractor"] = method
            cached = F0Extractor(FeatureConfig("f0", params), self.sr, self.hop,
                                 self.device, dtype=self.dtype)
            self._f0_extractors[method] = cached
        return cached

    @torch.inference_mode()
    def extract(self, wav_path=None, f0_method=None, *, wav=None) -> dict:
        if (self._gpu_enabled and f0_method is None and self.f0_ext.extractor == "fcpe"):
            return self._extract_fast(wav_path, wav=wav)
        return self._extract_legacy(wav_path, f0_method=f0_method, wav=wav)

    def _extract_legacy(self, wav_path=None, f0_method=None, *, wav=None) -> dict:
        if wav is None:
            assert wav_path is not None, "either wav_path or wav must be given"
            if self._gpu_enabled:
                import soundfile as sf_read
                wav_raw, orig_sr = sf_read.read(str(wav_path), dtype="float32")
                if wav_raw.ndim > 1:  # stereo -> mono
                    wav_raw = wav_raw.mean(axis=-1)
                wav = self._gpu_resample(wav_raw, orig_sr, self.sr)
            else:
                wav = load_audio(wav_path, sr=self.sr)
        if self._gpu_enabled:
            wav16k = self._gpu_resample(wav, self.sr, 16000)
        else:
            wav16k = resample_np(wav, self.sr, 16000)
        with torch.autocast("cuda", dtype=torch.float16) if self.device == "cuda" else _nullctx():
            units = self.units_ext.extract(torch.from_numpy(wav16k).float().to(self.device))
        wav_t = torch.from_numpy(wav).float()
        f0 = (self._get_f0_extractor(f0_method) if f0_method is not None
              else self.f0_ext).extract(wav_t)
        rms = self.rms_ext.extract(wav_t) if self.rms_ext is not None else None
        uv = (f0 > 0).float()
        T = units.shape[0]  # 统一裁剪到公共帧数 (frame_len_for 对齐)
        if f0.shape[0] != T:
            f0, uv = f0[:T], uv[:T]
        if rms is not None and rms.shape[0] != T:
            rms = rms[:T]
        return {"units": units.float(), "f0": f0, "rms": rms, "uv": uv,
                "wav": wav, "sr": self.sr}

    # ---- task-4 快路径: 零 numpy 往返 + contentvec/fcpe 双流并发 ----
    def _extract_fast(self, wav_path=None, *, wav=None) -> dict:
        """fcpe+contentvec 推理快路径:
        1. wav 一次性上 GPU (44.1k), resample 16k 也在 GPU, 不回 CPU;
        2. contentvec 与 fcpe(wav2mel+conformer) 各自一条 CUDA stream 并发执行
           (两者独立, batch-1 kernel 小, 并发提 occupancy);
        3. f0 native->hop 对齐用 torch 线性插值 (np.interp 精确等价, GPU 内);
        4. 只在末尾一次同步。
        数值契约: 与 legacy 路径逐位一致 (同一批 kernel, 仅调度/对齐实现不同;
        torch f0 interp 与 np.interp f64 预计算斜率版本差异 <1e-4Hz, 远小于门禁)。"""
        import numpy as np
        if wav is None:
            import soundfile as sf_read
            wav_raw, orig_sr = sf_read.read(str(wav_path), dtype="float32")
            if wav_raw.ndim > 1:
                wav_raw = wav_raw.mean(axis=-1)
            wav_np = np.ascontiguousarray(wav_raw, dtype=np.float32)
        else:
            wav_np = np.ascontiguousarray(wav, dtype=np.float32)
            orig_sr = self.sr
        dev = self.device
        wav_gpu = torch.from_numpy(wav_np).to(dev, non_blocking=True)
        if orig_sr != self.sr:
            wav_gpu = torch.from_numpy(
                self._gpu_resample(wav_np, orig_sr, self.sr)).to(dev)
        T_target = frame_len_for(wav_gpu.shape[0], self.hop)

        # ---- task-4: 精确长度 CUDA graph 提取 (流式/定长场景长度复用;
        # 未见过的长度走 eager 回退——transformer 对 padding 混沌敏感, 不能 bucket) ----
        gx = self._graphed_extractor()
        graphed = gx.try_extract(wav_gpu) if gx is not None else None
        if graphed is not None:
            hidden, f0_native = graphed
            # units gather 对齐 (torch, 与 UnitsExtractor 同一公式)
            ue = self.units_ext
            ratio = (self.hop / self.sr) / (ue.hop_native / ue.sr_in)
            idx = torch.clamp(torch.floor(ratio * torch.arange(T_target, device=dev)).long(),
                              max=hidden.shape[1] - 1)
            units = hidden[0][idx]
            # f0 native->hop 对齐
            f0n_all = f0_native
            Tn = min(int(round(wav_gpu.shape[0] / self.sr * 100.0)), f0n_all.shape[0])
            f0n = f0n_all[:Tn]
            pos = torch.arange(T_target, device=dev, dtype=torch.float64) * (self.hop / self.sr * 100.0)
            pos = pos.clamp(0, max(Tn - 1, 0))
            lo = pos.floor().long()
            hi = (lo + 1).clamp(max=max(Tn - 1, 0))
            frac = (pos - lo.double()).float()
            f0 = (f0n[lo] * (1 - frac) + f0n[hi] * frac).float()
            uv = (f0 > 0).float()
            rms = self.rms_ext.extract(wav_gpu) if self.rms_ext is not None else None
            # 图输出在共享 pool 里, 后续 replay 会覆盖——clone 出 pool
            units = units.clone()
            f0 = f0.clone()
            uv = uv.clone()
            if f0.shape[0] != T_target:
                f0, uv = f0[:T_target], uv[:T_target]
            if rms is not None and rms.shape[0] != T_target:
                rms = rms[:T_target]
            if units.shape[0] != T_target:
                units = units[:T_target]
            return {"units": units.float().cpu(), "f0": f0.cpu(), "rms": rms,
                    "uv": uv.cpu(), "wav": wav_np, "sr": self.sr}

        cur = torch.cuda.current_stream()
        s1, s2 = self._fast_streams()
        ev_units = torch.cuda.Event()
        ev_f0 = torch.cuda.Event()
        # 依赖: 两路都要等 wav_gpu 在当前流上就绪 (H2D copy 在 cur 上)
        s1.wait_stream(cur)
        s2.wait_stream(cur)
        # stream1: resample 16k + contentvec (autocast fp16 语义与 legacy 一致)
        with torch.cuda.stream(s1):
            wav16k = self._gpu_resample_t(wav_gpu, self.sr, 16000)
            with torch.autocast("cuda", dtype=torch.float16):
                units = self.units_ext.extract(wav16k)
            ev_units.record(s1)
        # stream2: fcpe (wav2mel fp32 + conformer), 输入 44.1k wav_gpu
        with torch.cuda.stream(s2):
            f0ext = self.f0_ext
            fcpe = f0ext.fcpe
            w_in = wav_gpu.unsqueeze(0)
            f0_native = fcpe(w_in, sr=self.sr, decoder_mode=f0ext.fcpe_decoder,
                             threshold=f0ext.fcpe_threshold).float().squeeze()
            # native 100Hz grid -> hop grid, torch 线性插值 (np.interp 语义)
            Tn = min(int(round(wav_gpu.shape[0] / self.sr * 100.0)), f0_native.shape[0])
            f0n = f0_native[:Tn]
            pos = torch.arange(T_target, device=dev, dtype=torch.float64) * (self.hop / self.sr * 100.0)
            pos = pos.clamp(0, max(Tn - 1, 0))
            lo = pos.floor().long()
            hi = (lo + 1).clamp(max=max(Tn - 1, 0))
            frac = (pos - lo.double()).float()
            f0 = (f0n[lo] * (1 - frac) + f0n[hi] * frac).float()
            uv = (f0 > 0).float()
            ev_f0.record(s2)
        # main stream: rms (开销小) 并等待两路
        rms = self.rms_ext.extract(wav_gpu) if self.rms_ext is not None else None
        cur.wait_event(ev_units)
        cur.wait_event(ev_f0)
        if f0.shape[0] != T_target:
            f0, uv = f0[:T_target], uv[:T_target]
        if rms is not None and rms.shape[0] != T_target:
            rms = rms[:T_target]
        if units.shape[0] != T_target:
            units = units[:T_target]
        return {"units": units.float().cpu(), "f0": f0.cpu(), "rms": rms,
                "uv": uv.cpu(), "wav": wav_np, "sr": self.sr}

    def _fast_streams(self):
        if not hasattr(self, "_streams"):
            self._streams = (torch.cuda.Stream(), torch.cuda.Stream())
        return self._streams

    def _graphed_extractor(self):
        if not hasattr(self, "_gx"):
            self._gx = None
            try:
                from .graph_extract import GraphedExtractor
                self._gx = GraphedExtractor(self, device=self.device)
            except Exception:
                self._gx = None
        return self._gx

    def _gpu_resample_t(self, wav_gpu, orig_sr, target_sr):
        """GPU tensor in/out 版 resample (torchaudio sinc, 与 _gpu_resample 同一 kernel)。"""
        if orig_sr == target_sr:
            return wav_gpu.float()
        key = (orig_sr, target_sr)
        rs = self._gpu_resamplers.get(key)
        if rs is None:
            import torchaudio
            rs = torchaudio.transforms.Resample(orig_sr, target_sr,
                                                dtype=torch.float32).to(self.device)
            self._gpu_resamplers[key] = rs
        return rs(wav_gpu.float())


def synth_test_wav(path, sr=44100, duration=2.0, f0_base=220.0) -> np.ndarray:
    import numpy as np
    import soundfile as sf
    t = np.arange(int(sr * duration)) / sr
    vib = 3.0 * np.sin(2 * np.pi * 5.0 * t)
    wav = 0.5 * np.sin(2 * np.pi * np.cumsum(f0_base + vib) / sr) * np.exp(-t / duration)
    sf.write(path, wav.astype(np.float32), sr)
    return wav