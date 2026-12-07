"""rift_dit LightningModule: wraps RIFTDiTModel into BaseSVCModule (v1)."""
from __future__ import annotations

import torch

from ...train.config import TrainConfig
from ...train.dataset import SVCBatch
from ...train.module import BaseSVCModule
from .model import RIFTDiTModel

__all__ = ["RIFTModule"]


class RIFTModule(BaseSVCModule):
    def __init__(self, cfg: TrainConfig):
        super().__init__(cfg)
        opts = cfg.backend_opts
        self.model = RIFTDiTModel(
            dim=opts.get("dim", 512), depth=opts.get("depth", 8),
            head_dim=opts.get("head_dim", 64), dropout=opts.get("dropout", 0.0),
            ff_mult=opts.get("ff_mult", 4), n_mel_channels=opts.get("n_mel_channels", 128),
            num_speaker=opts.get("num_speaker", 1), cvec_dim=opts.get("cvec_dim", 768),
            # RIFT-SVC dit-base defaults: depthwise-conv receptive field 31; 256 only for hubertsoft
            kernel_size=opts.get("kernel_size", 31),
            zero_null_spk=opts.get("zero_null_spk", True),
            time_schedule=opts.get("time_schedule", "lognorm"),
            loss_type=opts.get("loss_type", "l2"),
            triton_attention=opts.get("triton_attention", False),
        )
        self.drop_spk_prob = opts.get("drop_spk_prob", 0.0)
        self.eval_sample_steps = opts.get("eval_sample_steps", 50)
        self.infer_sample_steps = int(opts.get("infer_steps", self.eval_sample_steps))
        self.infer_solver = str(opts.get("infer_solver", "euler"))
        self.infer_cuda_graph = bool(opts.get("infer_cuda_graph", False))

    def _fill_online(self, batch):
        # Phase-1 online layout: mel/rms recomputed on-GPU from the wav batch
        # when the pack no longer stores them (interior frames bit-match the
        # offline extractors; quality gated by the loss-curve comparison).
        if (batch.mel is None or batch.rms is None) and batch.wav is not None:
            from ...train.online_fill import fill_online
            fill_online(batch, self.cfg,
                        mel={"n_fft": 2048, "win_length": 2048, "n_mels": 128, "fmin": 40.0, "fmax": 16000.0} if batch.mel is None else None,
                        rms_win=2048, channels_first=False)

    def forward_loss(self, batch: SVCBatch):
        self._fill_online(batch)
        spk_id = batch.spk_id
        # speaker dropout for CFG training
        drop_speaker = False
        if self.drop_spk_prob > 0 and self.training:
            B = spk_id.shape[0]
            num_drop = int(B * self.drop_spk_prob)
            drop_speaker = torch.zeros(B, dtype=torch.bool, device=spk_id.device)
            drop_speaker[:num_drop] = True
            drop_speaker = drop_speaker[torch.randperm(B)]
        loss, pred = self.model(batch.mel, spk_id, batch.f0, batch.rms, batch.units,
                                batch.frame_len, drop_speaker=drop_speaker)
        return loss, {"flow_loss": loss.detach()}  # tensor, not .item() — capture safety

    def sample(self, batch, ds_cfg_strength=0.0, spk_cfg_strength=0.0,
               skip_cfg_strength=0.0, cfg_rescale=0.7, bad_cvec=None, steps=None,
               solver=None, use_cuda_graph=None):
        self._fill_online(batch)
        # CFG params passthrough; defaults keep validation CFG-free; bad_cvec
        # required when ds_cfg_strength > 0 (RIFT-SVC semantics)
        with torch.no_grad():
            result = self.model.sample(
                batch.mel, batch.spk_id, batch.f0, batch.rms, batch.units,
                batch.frame_len,
                steps=steps if steps is not None else self.infer_sample_steps,
                solver=self.infer_solver if solver is None else solver,
                use_cuda_graph=self.infer_cuda_graph if use_cuda_graph is None else use_cuda_graph,
                bad_cvec=bad_cvec, ds_cfg_strength=ds_cfg_strength,
                spk_cfg_strength=spk_cfg_strength, skip_cfg_strength=skip_cfg_strength,
                cfg_rescale=cfg_rescale,
            )
        return result[0] if isinstance(result, tuple) else result