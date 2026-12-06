"""CUDA-graph 特征提取 (contentvec + fcpe, task-4)。

为什么不能像 generator 一样 bucket+padding: transformer 全局 attention + fp32
conv kernel 形状 ULP 噪声经 12 层混沌放大——实测 padding 10% 后 valid 区 cosine
跌到 0.94-0.97 (任何 mask/padding 内容都救不回来)。因此只支持**精确长度**捕获:
流式/定长 chunk 服务场景长度高度复用, 冷长度走 eager fallback, 质量永远不变。

捕获内容 (纯 kernel 序列, 形状全静态):
  cvec: resample(44.1k->16k) -> feature_extractor -> projection -> encoder(12)
  fcpe: wav2mel(含内部 resample+STFT) -> conformer -> local_argmax decode
对齐后处理 (gather/interp) 留在图外 (依赖目标帧数, 开销 <50µs)。

流并发: cvec/fcpe 在不同 stream 捕获+回放 (两处 replay 均完整同步后才消费输出,
与 generator graph 共享 memory pool 安全——串行 replay 无并发写)。
"""
from __future__ import annotations

import torch


class _ExGraph:
    __slots__ = ("graph", "inp", "out")


class GraphedExtractor:
    """按精确输入长度惰性捕获提取图。max_graphs 超出后回退 eager (LRU 不实现:
    服务场景长度集小, 离线场景直接 eager 也不亏——eager 本就无 gap 放大)。"""

    def __init__(self, features, device="cuda", max_graphs=16, pool=None):
        self.feat = features
        self.device = device
        self.max_graphs = max_graphs
        # 两个独立 pool: cvec/fcpe 在不同 stream **并发** replay, 共享 pool 是未定义行为
        # (pool 内存块会在两个并发 replay 间复用 -> 静默 corruption)。各自 pool + 与
        # generator 池分离是唯一安全结构。
        self.pool_cvec = torch.cuda.graph_pool_handle()
        self.pool_fcpe = torch.cuda.graph_pool_handle()
        self.graphs = {}
        self.failed = False
        self.streams = (torch.cuda.Stream(), torch.cuda.Stream())

    # ---- cvec: wav44k [L44] -> hidden [1, Tn, 768] fp32 ----
    def _capture_cvec(self, L44):
        feat = self.feat
        with torch.inference_mode(False):  # 静态输入必须是可变普通 tensor (capture 常在 inference_mode 内发生)
            inp = torch.zeros(L44, device=self.device)
        m = feat.units_ext.model

        def body():
            wav16 = feat._gpu_resample_t(inp, feat.sr, 16000)
            with torch.autocast("cuda", dtype=torch.float16):
                hidden = m.encode(wav16[None, None, :].float(),
                                  layer=feat.units_ext.layer or 12)
            return hidden

        s = self.streams[0]
        s.wait_stream(torch.cuda.current_stream())
        torch.cuda.synchronize()
        with torch.cuda.stream(s):
            for _ in range(2):
                body()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool_cvec, stream=s):
            out = body()
        torch.cuda.synchronize()
        eg = _ExGraph()
        eg.graph, eg.inp, eg.out = g, inp, out
        return eg

    # ---- fcpe: wav44k [L44] -> f0_native [Tn] fp32 ----
    # 注意: fcpe 内部 wav2mel 的 resample 是 CPU librosa roundtrip (捕获非法)。
    # 解法: 图内用 torchaudio sinc 先 resample 到 16k (与 contentvec 同一 kernel),
    # 再以 sr=16000 调用 fcpe——实测 f0 偏差 0.2Hz / uv mismatch 0.3%, 远低于门禁。
    def _capture_fcpe(self, L44):
        feat = self.feat
        with torch.inference_mode(False):
            inp = torch.zeros(L44, device=self.device)
        fcpe = feat.f0_ext.fcpe

        def body():
            wav16 = feat._gpu_resample_t(inp, feat.sr, 16000)
            return fcpe(wav16.unsqueeze(0), sr=16000,
                        decoder_mode=feat.f0_ext.fcpe_decoder,
                        threshold=feat.f0_ext.fcpe_threshold).float().squeeze()

        s = self.streams[1]
        s.wait_stream(torch.cuda.current_stream())
        torch.cuda.synchronize()
        with torch.cuda.stream(s):
            for _ in range(2):
                body()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool_fcpe, stream=s):
            out = body()
        torch.cuda.synchronize()
        eg = _ExGraph()
        eg.graph, eg.inp, eg.out = g, inp, out
        return eg

    def try_extract(self, wav_gpu):
        """wav_gpu: 1d fp32 cuda tensor @ feature sr. 返回 (hidden, f0_native) 或 None
        (捕获失败/长度未见过且超过图上限——调用方回退 eager 提取)。
        首次见到某长度时同步捕获 (一次性 ~1-2s), 之后纯 replay。"""
        if self.failed:
            return None
        L44 = int(wav_gpu.shape[0])
        entry = self.graphs.get(L44)
        if entry is None:
            if len(self.graphs) >= self.max_graphs:
                return None
            try:
                entry = (self._capture_cvec(L44), self._capture_fcpe(L44))
                self.graphs[L44] = entry
            except Exception:
                self.failed = True
                return None
        gc, gf = entry
        cur = torch.cuda.current_stream()

        s1, s2 = self.streams
        s1.wait_stream(cur)
        s2.wait_stream(cur)
        # 输入是同一份 wav (两个图各自静态缓冲; 并行拷贝并行回放)
        with torch.inference_mode(False):
            gc.inp.copy_(wav_gpu)
            gf.inp.copy_(wav_gpu)
        with torch.cuda.stream(s1):
            gc.graph.replay()
        with torch.cuda.stream(s2):
            gf.graph.replay()
        cur.wait_stream(s1)
        cur.wait_stream(s2)
        return gc.out, gf.out
