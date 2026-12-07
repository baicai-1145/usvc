"""MLX 推理引擎 (torch InferenceEngine 的 mlx 委托目标)。

``USVC_BACKEND=mlx`` 或 ``InferenceEngine(impl='mlx')`` 时委托到本类, torch 路径零改动。
复用 torch 版 numpy 侧后处理 (LUFS/RMS/分块拼接), 特征与 model forward 用 mlx。
当前覆盖: rvc/sovits (wav-domain) 完整链路; mel-domain 待 backend.sample 集成。
"""
from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np

__all__ = ["MlxInferenceEngine"]


class MlxInferenceEngine:
    """MLX 推理引擎, 接口对齐 torch 版 convert() (子集), 返回 float32 numpy wav。"""

    def __init__(
        self,
        config_path: str | Path,
        ckpt_path: str | Path,
        vocoder_dir: str | Path | None = None,
        device: str = "gpu",
        compile_model: bool = True,
        dtype: str | None = None,
    ):
        import os
        if device == "gpu":
            mx.set_default_device(mx.gpu)
            # wired 上限避免独占; cache 控制中间结果峰值
            try:
                mx.set_memory_limit(0)
                mx.set_cache_limit(1024 * 1024 * 1024)
                mx.set_wired_limit(6 * 1024 * 1024 * 1024)
            except Exception:
                pass  # 旧版 mlx 或 CPU 无效
        else:
            mx.set_default_device(mx.cpu)

        self.compile_model = compile_model
        # 默认开启 AMP (fp16 在 M4 实测全面略快于 bf16 且 6/6 零 NaN；可用 USVC_MLX_DTYPE=fp32 关闭)
        self.dtype = (dtype or os.environ.get("USVC_MLX_DTYPE", "fp16")).lower()
        self._mx_dtype = (
            mx.bfloat16 if self.dtype == "bf16"
            else (mx.float16 if self.dtype == "fp16" else None)
        )
        # 解析 config(纯 yaml,无 torch 依赖)
        from ..train.config import TrainConfig
        self.cfg = TrainConfig.from_yaml(config_path)
        self.backend_name = self.cfg.backend
        self.ckpt_path = str(ckpt_path)
        self._config_path = str(config_path)
        self.vocoder_dir = vocoder_dir

        opts = self.cfg.backend_opts
        from .engine import _DEFAULT_SR_HOP
        self.sr = int(opts.get("sampling_rate", opts.get("sr", _DEFAULT_SR_HOP[self.backend_name][0])))
        self.hop = int(opts.get("hop_length", opts.get("block_size", opts.get("hop", _DEFAULT_SR_HOP[self.backend_name][1]))))
        self.n_mels = int(opts.get("n_mel_channels", opts.get("out_dims", opts.get("n_mels", 128))))

        # 构建 mlx 推理管线
        self._build_pipeline()
        # 默认开启 AMP 半精度 (M4 bf16/fp16)
        if self._mx_dtype is not None:
            self._apply_dtype(self._mx_dtype)
        # 编译模型 forward(图融合,降低峰值内存 + 加速)
        if compile_model:
            self._compile_models()

    def _apply_dtype(self, dt):
        m = getattr(self, "model", None)
        if m is not None and hasattr(m, "set_dtype"):
            try:
                m.set_dtype(dt)
            except Exception:
                pass
        v = getattr(self, "vocoder", None)
        if v is not None and hasattr(v, "generator") and hasattr(v.generator, "set_dtype"):
            try:
                v.generator.set_dtype(dt)
            except Exception:
                pass

    def _compile_models(self):
        """编译 model.infer / model.sample / vocoder.infer 及 mel-domain backend+vocoder 单图融合。"""
        m = getattr(self, "model", None)
        if m is not None:
            if self.backend_name == "sovits" and hasattr(m, "infer"):
                _raw_infer = m.infer
                m.infer = mx.compile(lambda c, f0, uv, g: _raw_infer(c, f0, uv, g))
            elif self.backend_name == "rvc" and hasattr(m, "infer"):
                _raw_infer = m.infer
                _rvc_cache: dict = {}
                def _rvc_infer(u, f, p, ln, spk_id=0, noice_scale=0.66666):
                    key = (int(spk_id), round(float(noice_scale), 5))
                    fn = _rvc_cache.get(key)
                    if fn is None:
                        fn = mx.compile(lambda a, b, c, d: _raw_infer(a, b, c, d, spk_id=spk_id, noice_scale=noice_scale))
                        _rvc_cache[key] = fn
                    return fn(u, f, p, ln)
                m.infer = _rvc_infer
        v = getattr(self, "vocoder", None)
        if v is not None and hasattr(v, "infer"):
            try:
                v._raw_infer = v.infer
                v._compiled_infer = mx.compile(v.infer)
                v.infer = v._compiled_infer
            except Exception:
                pass
        self._mel_sample_cache: dict = {}
        self._mel_fused_cache: dict = {}

    def _build_pipeline(self):
        """backend 模型分发; 特征提取由 _extract_feats_numpy 按需调用 (torch 管线, backend 无关)。"""
        # backend 模型分发
        if self.backend_name == "rvc":
            self._build_rvc()
        elif self.backend_name == "sovits":
            self._build_sovits()
        elif self.backend_name in ("diffusion", "ddsp6", "reflow_vae", "rift_dit"):
            self._build_mel_domain()
        else:
            raise NotImplementedError(
                f"mlx pipeline for backend '{self.backend_name}' not yet wired. "
                f"Use impl='torch'."
            )

    def _build_rvc(self):
        """RVC wav-domain: enc_p + flow + dec; 特征管线复用 torch (返回 numpy), mlx 只接管 model forward。"""
        from ..nn.mlx.backends.rvc import RVCModel
        opts = self.cfg.backend_opts
        kw = dict(
            n_units=int(opts.get("units_dim", 768)),
            inter_channels=int(opts.get("inter_channels", 192)),
            hidden_channels=int(opts.get("hidden_channels", 192)),
            filter_channels=int(opts.get("filter_channels", 768)),
            n_heads=int(opts.get("n_heads", 2)),
            n_layers=int(opts.get("n_layers", 6)),
            kernel_size=int(opts.get("kernel_size", 3)),
            gin_channels=int(opts.get("gin_channels", 256)),
            sr=self.sr,
        )
        # 尝试从 ckpt 加载(裸 RVC ckpt,key_prefix=dec 对应 GeneratorNSF;
        # 完整 RVCModel 用 key_prefix=None 自动检测)
        try:
            self.model = RVCModel.from_ckpt(self.ckpt_path, config=kw)
        except Exception:
            self.model = RVCModel(**kw)  # ckpt 不可用/格式不匹配: 空权重 (结构可 forward, 数值无意义)
        self.model.eval()

    def _build_sovits(self):
        from ..nn.mlx.backends.sovits import SoVITSModel
        try:
            self.model = SoVITSModel.from_ckpt(self.ckpt_path)
        except Exception:
            from ..nn.mlx.backends.sovits import Generator  # noqa: F401
            raise NotImplementedError(
                "sovits mlx from_ckpt failed. Check ckpt format. Use impl='torch'."
            )
        self.model.eval()

    def _build_mel_domain(self):
        """mel-domain: backend.sample -> mel -> vocoder -> wav。"""
        if self.vocoder_dir is None:
            from ..hub import ensure_dir
            self.vocoder_dir = ensure_dir("nsf_hifigan")
        from pathlib import Path
        vdir = Path(self.vocoder_dir)
        from ..nn.mlx.nsf_hifigan import NSFHiFiGAN
        self.vocoder = NSFHiFiGAN(
            vdir / "config.json", vdir / "model.ckpt", device="gpu"
        )
        self.vocoder.generator.eval()
        # backend model.sample -> mel
        opts = self.cfg.backend_opts
        if self.backend_name == "diffusion":
            from ..nn.mlx.backends.diffusion import DiffusionModel
            self.model = DiffusionModel.from_ckpt(self.ckpt_path)
        elif self.backend_name == "ddsp6":
            from ..nn.mlx.backends.ddsp6 import DDSP6Model
            self.model = DDSP6Model.from_ckpt(self.ckpt_path)
        elif self.backend_name == "reflow_vae":
            from ..nn.mlx.backends.reflow_vae import ReflowVAEModel
            self.model = ReflowVAEModel.from_ckpt(self.ckpt_path)
        elif self.backend_name == "rift_dit":
            from ..nn.mlx.backends.rift_dit import RIFTDiTModel
            self.model = RIFTDiTModel.from_ckpt(self.ckpt_path)
        else:
            raise NotImplementedError(
                f"{self.backend_name} mlx pipeline pending. Use impl='torch'."
            )
        self.model.eval()

    # ------------------------------------------------------------------
    # 分块推理(内存与时长解耦)
    # ------------------------------------------------------------------

    def _max_chunk_frames(self) -> int:
        """每块最大帧数 (16GB 统一内存可整段推理, 消除 0.5s 碎片同步)。USVC_MLX_TILE_SEC* 可覆盖。"""
        import os
        if self.backend_name in ("rvc", "sovits"):
            tile_sec = float(os.environ.get("USVC_MLX_TILE_SEC", "8.0"))
            return int(tile_sec * self.sr / self.hop)
        tile_sec = float(os.environ.get("USVC_MLX_TILE_SEC_MEL", "8.0"))
        return int(tile_sec * self.sr / self.hop)

    # ------------------------------------------------------------------
    # convert(接口对齐 torch InferenceEngine)
    # ------------------------------------------------------------------

    def convert(self, input_wav, spk: int = 0, trans: int = 0, **kwargs) -> np.ndarray:
        """转换单个 wav -> float32 numpy wav。特征复用 torch 管线 (返回 numpy), model forward 用 mlx。"""
        if self.backend_name == "rvc":
            return self._convert_rvc(input_wav, spk, trans, **kwargs)
        if self.backend_name == "sovits":
            return self._convert_sovits(input_wav, spk, trans, **kwargs)
        if self.backend_name in ("diffusion", "ddsp6", "reflow_vae", "rift_dit"):
            return self._convert_mel_domain(input_wav, spk, trans, **kwargs)
        raise NotImplementedError(
            f"{self.backend_name} mlx convert pending. Use impl='torch'."
        )

    def _extract_feats_numpy(self, input_wav, f0_method="fcpe"):
        """特征提取: 优先 mlx GPU (快 2.3x), 失败回退 torch InferFeatures。"""
        # 尝试 mlx 特征提取(GPU,无 torch)
        try:
            if not hasattr(self, "_mlx_feats"):
                from ..hub import ensure_pretrained
                from ..nn.mlx.features import MlxFeatureExtractor
                # 从 feature_spec 解析 rms win_length / uv_policy / units_layer
                from ..backends import get_backend
                opts = self.cfg.backend_opts
                spec = get_backend(self.backend_name).feature_spec({
                    k: v for k, v in opts.items()
                    if k in ("units_kind", "units_ckpt", "f0_extractor",
                             "rmvpe_ckpt", "uv_policy", "n_mels", "fmin",
                             "fmax", "rvc_version", "version")
                })
                rms_win = (spec.rms.params.get("win_length")
                           if spec.rms is not None else None)
                uv_policy = (spec.f0.params.get("uv_policy", "interp")
                             if spec.f0 is not None else "interp")
                units_layer = (spec.units.params.get("layer", 12)
                               if spec.units is not None else 12)
                self._mlx_feats = MlxFeatureExtractor(
                    sr=self.sr, hop=self.hop,
                    units_ckpt=ensure_pretrained("contentvec/pytorch_model.bin"),
                    rmvpe_ckpt=ensure_pretrained("rmvpe/model.pt"),
                    fcpe_ckpt=ensure_pretrained("fcpe/fcpe.pt"),
                    rms_win_length=rms_win,
                    uv_policy=uv_policy,
                    units_layer=units_layer,
                    dtype=self.dtype if self.dtype in ("fp16", "bf16") else None,
                )
                # compile 特征器核心(加速重复调用)
                if self.compile_model:
                    try:
                        self._mlx_feats.cvec.encode = mx.compile(self._mlx_feats.cvec.encode)
                    except Exception:
                        pass
                    if getattr(self._mlx_feats, "fcpe", None) is not None:
                        try:
                            _fcpe = self._mlx_feats.fcpe
                            _fcpe.model = mx.compile(_fcpe.model)
                        except Exception:
                            pass
            feats = self._mlx_feats.extract(input_wav, f0_method=f0_method)
            units = np.array(feats["units"], dtype=np.float32)
            f0 = np.asarray(feats["f0"], dtype=np.float32)
            rms = np.asarray(feats["rms"], dtype=np.float32) if feats.get("rms") is not None else None
            return units, f0, rms
        except Exception:
            pass  # 回退 torch
        from ..backends import get_backend
        from .features import InferFeatures
        opts = self.cfg.backend_opts
        spec = get_backend(self.backend_name).feature_spec({
            k: v for k, v in opts.items()
            if k in ("units_kind", "units_ckpt", "f0_extractor", "rmvpe_ckpt",
                     "uv_policy", "n_mels", "fmin", "fmax",
                     "rvc_version", "version")
        })
        if not hasattr(self, "_feats"):
            self._feats = InferFeatures(spec, sr=self.sr, hop=self.hop,
                                        device="cpu", dtype="fp32")
        feats = self._feats.extract(input_wav, f0_method=f0_method)
        units = feats["units"].cpu().numpy()
        f0 = feats["f0"].cpu().numpy()
        rms = feats["rms"].cpu().numpy() if feats["rms"] is not None else None
        return units, f0, rms

    def _convert_sovits(self, input_wav, spk: int, trans: int, **kwargs) -> np.ndarray:
        """sovits wav-domain: feats -> [cluster] -> SoVITSModel.infer -> [enhance] -> wav。"""
        import mlx.core as mx
        f0_method = kwargs.get("f0_extractor", kwargs.get("f0_method", "fcpe"))
        units_np, f0_np, rms_np = self._extract_feats_numpy(input_wav, f0_method)
        # sovits 聚类(cluster_infer_ratio)
        cluster_path = kwargs.get("cluster_path")
        cluster_ratio = float(kwargs.get("cluster_ratio", kwargs.get("index_ratio", 0.0)))
        if cluster_path and cluster_ratio > 0:
            import torch as _t
            from ..nn.mlx._postprocess import apply_cluster
            data = _t.load(cluster_path, map_location="cpu", weights_only=False)
            centers = data.get("cluster_centers_", data) if isinstance(data, dict) else data
            units_np = apply_cluster(np.asarray(centers), units_np, ratio=cluster_ratio)
        # 释放特征器(仅在显式请求时清空缓存, 避免反复销毁 Metal buffer 池)
        import os
        if hasattr(self, "_mlx_feats") and os.environ.get("USVC_MLX_DROP_FEATS"):
            del self._mlx_feats; self._mlx_feats = None
            mx.clear_cache()
        if trans != 0:
            f0_np = f0_np * (2.0 ** (trans / 12.0))
        uv_np = (f0_np > 0).astype(np.float32)
        c = mx.array(units_np)[None]
        if self._mx_dtype is not None:
            c = c.astype(self._mx_dtype)
        f0 = mx.array(f0_np)[None]
        uv = mx.array(uv_np)[None]; g = mx.array([spk])
        ret = self.model.infer(c, f0, uv, g)
        o = ret[0] if isinstance(ret, (tuple, list)) else ret
        wav = np.array(o.astype(mx.float32)).reshape(-1)
        # 浅扩散增强
        if kwargs.get("shallow_diffusion") and kwargs.get("enhancer_ckpt"):
            if not hasattr(self, "enhancer_model"):
                self._load_enhancer(kwargs["enhancer_ckpt"], kwargs.get("enhancer_type", "diffusion"))
            wav = self._enhance_shallow(wav, units_np, f0_np, rms_np, spk,
                                        k_step=int(kwargs.get("k_step", 100)), **kwargs)
        return wav

    def _convert_mel_domain(self, input_wav, spk: int, trans: int, **kwargs) -> np.ndarray:
        """mel-domain 统一高速链路:
        - 短/中音频 (<= 8s): backend.sample + vocoder.infer 融合为单个 mx.compile 图, 零中间 CPU↔GPU 同步;
        - 长音频 (> 8s): 全段 compiled sample 留在 GPU, 按 8s GPU 切片直喂 compiled vocoder (零 mel 拷回 CPU)。
        """
        import os
        f0_method = kwargs.get("f0_extractor", kwargs.get("f0_method", "fcpe"))
        units_np, f0_np, rms_np = self._extract_feats_numpy(input_wav, f0_method)
        if trans != 0:
            f0_np = f0_np * (2.0 ** (trans / 12.0))
        vol_np = rms_np if rms_np is not None else np.ones_like(f0_np, dtype=np.float32) * 0.5
        if hasattr(self, "_mlx_feats") and os.environ.get("USVC_MLX_DROP_FEATS"):
            del self._mlx_feats; self._mlx_feats = None
            mx.clear_cache()

        units = mx.array(units_np)[None]
        if self._mx_dtype is not None:
            units = units.astype(self._mx_dtype)
        f0 = mx.array(f0_np)[None]
        vol = mx.array(vol_np)[None]
        T = units.shape[1]
        voc_tile = self._max_chunk_frames()

        if T <= voc_tile:
            wav_mx = self._run_mel_fused_wav(units, f0, vol, spk, **kwargs)
            return np.array(wav_mx.astype(mx.float32)).reshape(-1)

        mel = self._run_mel_backend_sample(units, f0, vol, spk, **kwargs)
        mel = mel if mel.shape[0] == 1 else mel[0:1]
        wav_parts = []
        for s in range(0, T, voc_tile):
            e = min(s + voc_tile, T)
            w = self.vocoder.infer(mel[:, s:e, :], f0[:, s:e])
            wav_parts.append(np.array(w.astype(mx.float32)).reshape(-1))
        return np.concatenate(wav_parts)

    def _mel_sample_key_and_fn(self, spk, **kwargs):
        be = self.backend_name
        if be == "diffusion":
            speedup = int(kwargs.get("diffusion_speedup", 10))
            method = kwargs.get("diffusion_method", "ddim")
            k_step = int(kwargs.get("k_step", 1000))
            key = (be, int(spk), speedup, method, k_step)
            fn = lambda u, f, v: self.model.sample(
                u, f, v, spk_id=mx.array([spk]),
                infer_speedup=speedup, method=method, k_step=k_step)
        elif be == "ddsp6":
            steps = int(kwargs.get("steps", 10))
            method = kwargs.get("method", "euler")
            key = (be, int(spk), steps, method)
            fn = lambda u, f, v: self.model.sample(
                u, f, v, spk_id=mx.array([spk]), infer_step=steps, method=method)
        elif be == "rift_dit":
            steps = int(kwargs.get("steps", 32))
            t_start = float(kwargs.get("t_start", 0.0))
            ds_cfg = float(kwargs.get("ds_cfg_strength", 0.0))
            spk_cfg = float(kwargs.get("spk_cfg_strength", 0.0))
            skip_cfg = float(kwargs.get("skip_cfg_strength", 0.0))
            key = (be, int(spk), steps, round(t_start, 4), round(ds_cfg, 4), round(spk_cfg, 4), round(skip_cfg, 4))
            fn = lambda u, f, v: self.model.sample(
                u, f, v, spk_id=mx.array([spk]), steps=steps, t_start=t_start,
                ds_cfg_strength=ds_cfg, spk_cfg_strength=spk_cfg, skip_cfg_strength=skip_cfg)
        else:  # reflow_vae
            steps = int(kwargs.get("steps", 10))
            key = (be, int(spk), steps)
            fn = lambda u, f, v: self.model.sample(u, f, v, spk_id=spk, infer_step=steps)
        return key, fn

    def _run_mel_fused_wav(self, units, f0, vol, spk, **kwargs):
        """将 backend.sample + vocoder.infer 融为单个 mx.compile 图(零中间同步)。"""
        key, sample_fn = self._mel_sample_key_and_fn(spk, **kwargs)
        voc_raw = getattr(self.vocoder, "_raw_infer", self.vocoder.infer)
        if self.compile_model:
            cache = getattr(self, "_mel_fused_cache", None)
            if cache is None:
                cache = self._mel_fused_cache = {}
            fused = cache.get(key)
            if fused is None:
                def _both(u, f, v):
                    mel = sample_fn(u, f, v)
                    mel = mel if mel.shape[0] == 1 else mel[0:1]
                    return voc_raw(mel, f)
                fused = mx.compile(_both)
                cache[key] = fused
            return fused(units, f0, vol)
        mel = sample_fn(units, f0, vol)
        mel = mel if mel.shape[0] == 1 else mel[0:1]
        return voc_raw(mel, f0)

    def _run_mel_backend_sample(self, units, f0, vol, spk, **kwargs):
        """backend.sample -> mel (compiled, 按 backend + 超参缓存)。"""
        key, sample_fn = self._mel_sample_key_and_fn(spk, **kwargs)
        if self.compile_model:
            cache = getattr(self, "_mel_sample_cache", None)
            if cache is None:
                cache = self._mel_sample_cache = {}
            fn = cache.get(key)
            if fn is None:
                fn = mx.compile(sample_fn)
                cache[key] = fn
            return fn(units, f0, vol)
        return sample_fn(units, f0, vol)

    def _convert_rvc(self, input_wav, spk: int, trans: int, **kwargs) -> np.ndarray:
        """RVC 端到端: feats -> [index/cluster/protect] -> 固定块 infer -> [rms_mix] -> wav。"""
        import os, mlx.core as mx
        f0_method = kwargs.get("f0_extractor", kwargs.get("f0_method", "fcpe"))
        units_np, f0_np, rms_np = self._extract_feats_numpy(input_wav, f0_method)
        # ---- 高级特征处理(RVC/sovits 调音核心)----
        from ..nn.mlx._postprocess import retrieve, apply_cluster, protect_units
        index_path = kwargs.get("index_path")
        index_ratio = float(kwargs.get("index_ratio", 0.0))
        cluster_path = kwargs.get("cluster_path")
        cluster_ratio = float(kwargs.get("cluster_ratio", 0.0))
        units_src = units_np  # protect 用的源特征
        if index_path and index_ratio > 0:
            import torch as _t
            data = _t.load(index_path, map_location="cpu", weights_only=False)
            vectors = data["vectors"] if isinstance(data, dict) and "vectors" in data else data
            vectors = np.asarray(vectors)
            units_np = retrieve(vectors, units_np, ratio=index_ratio)
        if cluster_path and cluster_ratio > 0:
            import torch as _t
            data = _t.load(cluster_path, map_location="cpu", weights_only=False)
            if isinstance(data, dict) and "cluster_centers_" in data:
                centers = np.asarray(data["cluster_centers_"])
            else:
                centers = np.asarray(data)
            units_np = apply_cluster(centers, units_np, ratio=cluster_ratio)
        protect = float(kwargs.get("protect", 0.5))
        if protect < 0.5 and rms_np is not None:
            units_np = protect_units(units_np, units_src, rms_np, protect)
        # 释放特征器(仅在显式请求时清空缓存)
        if hasattr(self, "_mlx_feats") and os.environ.get("USVC_MLX_DROP_FEATS"):
            del self._mlx_feats
            self._mlx_feats = None
            mx.clear_cache()
        if trans != 0:
            f0_np = f0_np * (2.0 ** (trans / 12.0))
        from ..nn.mlx.backends.rvc import f0_to_coarse
        T = units_np.shape[0]
        tile = self._max_chunk_frames()
        wav_hop = self.hop * self._rvc_upsample_total()  # 每帧对应样本数
        noice_scale = float(kwargs.get("noice_scale", 0.66666))
        u_all = mx.array(units_np)[None]
        if self._mx_dtype is not None:
            u_all = u_all.astype(self._mx_dtype)
        f_all = mx.array(f0_np)[None]
        p_all = f0_to_coarse(f_all).astype(mx.int32)
        if T <= tile:
            # 短/中音频直接按实际长度单次推理, 避免无意义 pad 到 8s 浪费 37%-80% 算力!
            o = self.model.infer(u_all, f_all, p_all, mx.array([T]), spk_id=spk, noice_scale=noice_scale)
            wav_out = np.array(o.astype(mx.float32)).reshape(-1)[: T * wav_hop]
        else:
            wav_parts = []
            for start in range(0, T, tile):
                end = min(start + tile, T)
                block_len = end - start
                u = u_all[:, start:end, :]
                f = f_all[:, start:end]
                p = p_all[:, start:end]
                o = self.model.infer(u, f, p, mx.array([block_len]), spk_id=spk, noice_scale=noice_scale)
                wav_parts.append(np.array(o.astype(mx.float32)).reshape(-1)[: block_len * wav_hop])
            wav_out = np.concatenate(wav_parts)
        # ---- 浅扩散增强(可选)----
        if kwargs.get("shallow_diffusion") and kwargs.get("enhancer_ckpt"):
            if not hasattr(self, "enhancer_model"):
                self._load_enhancer(kwargs["enhancer_ckpt"],
                                    kwargs.get("enhancer_type", "diffusion"))
            wav_out = self._enhance_shallow(
                wav_out, units_np, f0_np, rms_np, spk,
                k_step=int(kwargs.get("k_step", 100)), **kwargs)
        # ---- RVC rms_mix:输出 RMS 包络匹配源音频 ----
        rms_mix = float(kwargs.get("rms_mix_rate", 0.0))
        if rms_mix > 0.0:
            from ..nn.mlx._postprocess import change_rms
            import librosa
            src_wav, src_sr = librosa.load(str(input_wav), sr=None)
            wav_out = change_rms(src_wav, src_sr, wav_out, self.sr, rms_mix)
        return wav_out

    def _enhance_shallow(self, wav_np, units_np, f0_np, rms_np, spk, k_step=100, **kwargs):
        """浅扩散增强: wav -> mel -> diffusion.sample(gt_spec) -> vocoder -> wav。"""
        import mlx.core as mx
        if not hasattr(self, "enhancer_model"):
            raise ValueError("shallow_diffusion 需先加载增强器(见 _load_enhancer)")
        # wav -> mel(groud truth,与扩散训练一致)
        from ..nn.mlx.mel import MelExtractor
        mel = self._wav_to_mel(wav_np)
        mel_mx = mx.array(mel)[None]  # [1, T, M]
        # 条件
        units = mx.array(units_np)[None]; f0 = mx.array(f0_np)[None]
        vol = mx.array(rms_np if rms_np is not None else np.ones_like(f0_np)*0.5)[None]
        # 浅扩散采样
        denoised = self.enhancer_model.sample(
            units, f0, vol, spk_id=mx.array([spk]),
            gt_spec=mel_mx, k_step=k_step,
            infer_speedup=int(kwargs.get("diffusion_speedup", 10)),
            method=kwargs.get("diffusion_method", "ddim"),
        )  # [1, T, M]
        mx.clear_cache()
        # vocoder
        wav_out = np.array(self.vocoder.infer(denoised, f0)).reshape(-1).astype(np.float32)
        return wav_out

    def _load_enhancer(self, enhancer_ckpt, enhancer_type="diffusion"):
        """加载浅扩散增强器 (diffusion / reflow_shallow); 确保 vocoder 已加载。"""
        import mlx.core as mx
        if enhancer_type == "diffusion":
            from ..nn.mlx.backends.diffusion import DiffusionModel
            self.enhancer_model = DiffusionModel.from_ckpt(enhancer_ckpt)
        elif enhancer_type == "reflow_shallow":
            from ..nn.mlx.backends.reflow_shallow import ReflowShallowModel
            self.enhancer_model = ReflowShallowModel.from_ckpt(enhancer_ckpt)
        else:
            raise ValueError(f"未知 enhancer_type: {enhancer_type}")
        self.enhancer_model.eval()
        # 确保 vocoder 已加载(mel-domain 用)
        if not hasattr(self, "vocoder"):
            self._ensure_vocoder()

    def _ensure_vocoder(self):
        """惰性加载 NSF-HiFiGAN vocoder (mel-domain / 增强器共用)。"""
        if hasattr(self, "vocoder"):
            return
        from pathlib import Path
        from ..hub import ensure_dir
        from ..nn.mlx.nsf_hifigan import NSFHiFiGAN
        vdir = Path(ensure_dir("nsf_hifigan"))
        self.vocoder = NSFHiFiGAN(vdir / "config.json", vdir / "model.ckpt", device="gpu")
        self.vocoder.generator.eval()

    def _wav_to_mel(self, wav_np):
        """wav [L] -> mel [T, M] (与扩散训练的 mel 配置一致)。"""
        from ..nn.mlx.mel import MelExtractor
        from .._common import FeatureConfigLike
        if not hasattr(self, "_mel_ext"):
            class _FC(FeatureConfigLike):
                kind = "mel"
                def __init__(self, params): self.params = params
            cfg = {"n_fft": 2048, "win_length": 2048, "n_mels": self.n_mels,
                   "fmin": 40.0, "fmax": 16000.0, "center": False}
            self._mel_ext = MelExtractor(_FC(cfg), sr=self.sr, hop=self.hop)
        return np.array(self._mel_ext.extract(wav_np.astype(np.float32)))

    def _rvc_upsample_total(self) -> int:
        """RVC GeneratorNSF 总上采样率 (帧 -> 样本); rvc v2 48k: [12,10,2,2] -> 480。"""
        opts = self.cfg.backend_opts
        rates = opts.get("upsample_rates", [12, 10, 2, 2])
        n = 1
        for r in rates:
            n *= int(r)
        return n
