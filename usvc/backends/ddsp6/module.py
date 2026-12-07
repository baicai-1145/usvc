"""ddsp6 LightningModule: wraps DDSP6Model (DDSP loss + reflow loss) into BaseSVCModule.

backend_opts version selects DDSP-SVC release defaults (table in ../_defaults.py):
6.1 -> LYNXNet, n_aux_layers=3, n_aux_chans=256, n_chans=512, t_start=0.7, use_norm=False
6.2 -> LYNXNet, n_aux_layers=6, n_aux_chans=512, n_chans=1024, t_start=0.0, use_norm=True
6.3 -> LYNXNet2 (default), same dims as 6.2
Explicit opts always override version defaults.
"""
from __future__ import annotations

import torch

from ...train.config import TrainConfig
from ...train.dataset import SVCBatch
from ...train.module import BaseSVCModule
from .._defaults import (  # noqa: E402  (tests 仍可从本模块导入 _resolve_opts)
    DDSP6_VERSION_DEFAULTS as _VERSION_DEFAULTS,
    resolve_ddsp6_opts as _resolve_opts,
)
from .model import DDSP6Model

__all__ = ["DDSPModule"]


class DDSPModule(BaseSVCModule):
    def __init__(self, cfg: TrainConfig):
        super().__init__(cfg)
        opts = _resolve_opts(cfg.backend_opts)
        self._infer_steps = int(opts.get("infer_steps", 10))
        self._infer_solver = str(opts.get("infer_solver", "euler"))
        self._infer_cuda_graph = bool(opts.get("infer_cuda_graph", True))
        # Phase-3: complex STFT is replaced with the capture-safe real-valued matrix
        # formulation (usvc/nn/real_stft.py), so full-step CUDA graph capture is
        # unblocked. USVC_CUFFT_STFT=1 restores the cuFFT path (debug escape hatch;
        # capture then fails and the module falls back to eager automatically).
        import os as _os
        if self._use_cuda_graph and _os.environ.get("USVC_CUFFT_STFT", "") == "1":
            print("[cuda_graph] cuFFT STFT path is not graph-capture safe; using eager fallback")
            self._use_cuda_graph = False
            self.automatic_optimization = True

        self.model = DDSP6Model(
            n_units=opts.get("n_units", 768),
            n_spk=opts.get("num_speaker", 1),
            t_start=opts.get("t_start", 0.0),
            use_norm=opts.get("use_norm", True),
            n_aux_layers=opts.get("n_aux_layers", 6),
            n_aux_chans=opts.get("n_aux_chans", 512),
            n_layers=opts.get("n_layers", 6),
            n_chans=opts.get("n_chans", 1024),
            out_dims=opts.get("out_dims", 128),
            velocity_net=opts.get("velocity_net", "LYNXNet2"),
            use_triton=opts.get("velocity_triton", True),
        )

    def _fill_online(self, batch):
        # Phase-1 online layout: mel/rms recomputed on-GPU from the wav batch
        # when the pack no longer stores them (interior frames bit-match the
        # offline extractors; quality gated by the loss-curve comparison).
        if (batch.mel is None or batch.rms is None) and batch.wav is not None:
            from ...train.online_fill import fill_online
            fill_online(batch, self.cfg,
                        mel={"n_fft": 2048, "win_length": 2048, "n_mels": 128, "fmin": 40.0, "fmax": 16000.0} if batch.mel is None else None,
                        rms_win=1024, channels_first=False)

    def forward_loss(self, batch: SVCBatch):
        self._fill_online(batch)
        units, f0, volume, spk_id, gt_spec, aug_shift = self._unpack(batch)
        loss, sub = self.model(
            units, f0, volume, spk_id, gt_spec, aug_shift=aug_shift,
            frame_len=batch.frame_len,
        )
        return loss, sub

    def sample(self, batch: SVCBatch, steps: int | None = None, method: str | None = None,
               use_cuda_graph: bool | None = None):
        self._fill_online(batch)
        units, f0, volume, spk_id, _, aug_shift = self._unpack(batch)
        with torch.no_grad():
            return self.model.sample(
                units, f0, volume, spk_id, aug_shift=aug_shift,
                infer_step=steps if steps is not None else self._infer_steps,
                method=method or self._infer_solver,
                use_cuda_graph=(self._infer_cuda_graph if use_cuda_graph is None else use_cuda_graph),
            )