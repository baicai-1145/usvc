"""Manual CUDA-graph inference for the RVC generator.

The graph captures RVC's enc_p, reverse flow, and NSF decoder for a padded
(batch, frame bucket, dtype) shape. Inputs are copied into persistent buffers
before replay. The eager path remains the fallback for unsupported shapes or
capture failures.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .graph_infer import bucket_len


@dataclass
class _Graph:
    graph: torch.cuda.CUDAGraph | None = None
    out_wav: torch.Tensor | None = None
    T: int = 0
    B: int = 0


class GraphedRVCInfer:
    """Lazily capture RVC enc_p + reverse flow + NSF decoder."""

    def __init__(self, model, dtype=None, device="cuda", deterministic=True,
                 max_bucket=2048, batch_sizes=(1, 2, 4, 8, 16, 32)):
        self.model = model
        self.dtype = dtype
        self.device = device
        self.deterministic = deterministic
        self.max_bucket = max_bucket
        self.batch_sizes = tuple(sorted(batch_sizes))
        self.graphs: dict[tuple, _Graph] = {}
        self.failed = False
        self._pool = torch.cuda.graph_pool_handle()
        self._spk_id = None
        self._g = None
        self._seed = 52468

    def _set_speaker(self, spk_id):
        ids = torch.as_tensor(spk_id, device=self.device).flatten().long()
        val = int(ids[0])
        if self._spk_id == val and self._g is not None:
            return
        self._spk_id = val
        with torch.no_grad():
            self._g = self.model.emb_g(ids[:1]).unsqueeze(-1)
        self.graphs.clear()

    def _capture(self, B, T_b, D):
        model = self.model
        upp = model.dec.upp
        C = model.enc_p.out_channels
        g = _Graph(T=T_b, B=B)
        dtype = self.dtype or torch.float32
        with torch.inference_mode(False):
            g.in_phone = torch.zeros(B, T_b, D, device=self.device, dtype=dtype)
            g.in_pitch = torch.zeros(B, T_b, device=self.device, dtype=torch.long)
            g.in_f0 = torch.zeros(B, T_b, device=self.device, dtype=dtype)
            g.in_len = torch.full((B,), T_b, device=self.device, dtype=torch.long)
            g.in_noise = torch.zeros(B, C, T_b, device=self.device, dtype=dtype)
            g.in_sine_noise = torch.zeros(
                B, T_b * upp, model.dec.m_source.l_sin_gen.dim,
                device=self.device, dtype=torch.float32)

        g_emb = self._g.expand(B, -1, -1)

        def body():
            ac = torch.autocast("cuda", dtype=self.dtype, enabled=self.dtype is not None)
            with ac:
                m_p, logs_p, x_mask = model.enc_p(
                    g.in_phone, g.in_pitch, g.in_len)
                z_p = (m_p + torch.exp(logs_p) * g.in_noise * 0.66666) * x_mask
                z = model.flow(z_p, x_mask, g=g_emb, reverse=True)
                return model.dec(z * x_mask, g.in_f0, g=g_emb,
                                  noise_sg=g.in_sine_noise)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        torch.cuda.synchronize()
        with torch.cuda.stream(stream):
            for _ in range(2):
                body()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._pool):
            g.out_wav = body()
        torch.cuda.synchronize()
        g.graph = graph
        return g

    def _noise(self, B, C, T):
        if self.deterministic:
            torch.cuda.manual_seed_all(self._seed)
        return torch.randn(B, C, T, device=self.device,
                           dtype=self.dtype or torch.float32)

    def infer(self, phone, phone_lengths, pitch, nsff0, sid):
        """Infer [B,T,D] phone and return [B,1,T*upp] fp32 waveforms."""
        if self.failed:
            raise RuntimeError("graphed RVC inference disabled")
        B, T, D = phone.shape
        T_b = bucket_len(T)
        if T_b > self.max_bucket or B not in self.batch_sizes:
            raise ValueError(f"shape unsupported: B={B} T={T}")
        self._set_speaker(sid)
        key = (B, T_b, D, str(self.dtype))
        graph = self.graphs.get(key)
        if graph is None or graph.graph is None:
            graph = self._capture(B, T_b, D)
            self.graphs[key] = graph
        lens = torch.as_tensor(phone_lengths, device=self.device).flatten().long()
        graph.in_len.copy_(lens)
        graph.in_phone.zero_()
        graph.in_phone[:, :T].copy_(phone.to(graph.in_phone.dtype))
        graph.in_pitch.zero_()
        graph.in_pitch[:, :T].copy_(pitch.long())
        graph.in_f0.zero_()
        graph.in_f0[:, :T].copy_(nsff0.to(graph.in_f0.dtype))
        graph.in_noise.zero_()
        nz = self._noise(B, self.model.enc_p.out_channels, T)
        graph.in_noise[:, :, :T].copy_(nz)
        graph.in_sine_noise.zero_()
        # Sine excitation is an explicit input so graph replay does not retain
        # the random state from capture. Deterministic mode seeds this after z
        # noise, matching RVC eager order exactly.
        sg = torch.randn(B, T * self.model.dec.upp,
                         self.model.dec.m_source.l_sin_gen.dim,
                         device=self.device, dtype=torch.float32)
        graph.in_sine_noise[:, :T * self.model.dec.upp].copy_(sg)
        graph.graph.replay()
        out = graph.out_wav
        upp = self.model.dec.upp
        if torch.all(lens == T):
            return out[:, :, :T * upp].clone().float()
        # Each stream is independently masked by enc_p. Return a padded tensor
        # so callers can crop to lens*upp without synchronizing Python per stream.
        return out.clone().float()
