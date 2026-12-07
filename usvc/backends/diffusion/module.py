"""diffusion LightningModule (DDPM epsilon-prediction)."""
from __future__ import annotations

import torch

from ...train.config import TrainConfig
from ...train.dataset import SVCBatch
from ...train.module import BaseSVCModule
from .model import DiffusionModel


class DiffusionModule(BaseSVCModule):
    def __init__(self, cfg: TrainConfig):
        super().__init__(cfg)
        opts = cfg.backend_opts
        self.k_step = opts.get("k_step", 1000)
        self.infer_steps = opts.get("infer_steps", 20)
        self.model = DiffusionModel(
            n_units=opts.get("n_units", 768), n_spk=opts.get("num_speaker", 1),
            out_dims=opts.get("out_dims", 128), timesteps=opts.get("timesteps", 1000),
            n_hidden=opts.get("n_hidden", 256), use_pitch_aug=opts.get("use_pitch_aug", False),
            k_step=self.k_step, denoiser=opts.get("denoiser", "convnext"),
            wn_layers=opts.get("wn_layers", 20), wn_chans=opts.get("wn_chans", 384),
            cn_layers=opts.get("cn_layers", 20), cn_chans=opts.get("cn_chans", 384),
            mlp_factor=opts.get("mlp_factor", 4),
            gradient_checkpointing=opts.get("gradient_checkpointing", False),
            # Phase-4-R10: whole-sampling-loop CUDA graph (default on; the sampler is a
            # fixed-length loop of identical forwards, so one capture removes `steps`
            # python dispatches per utterance). Falls back to eager automatically.
            infer_cuda_graph=opts.get("infer_cuda_graph", True),
        )
        # compile denoise_fn（ConvNext/WaveNet 纯 conv 可安全编译；实测 96→69ms/step，默认关）
        if opts.get("compile_denoise", False):
            try:
                self.model.decoder.denoise_fn = torch.compile(
                    self.model.decoder.denoise_fn,
                    mode=opts.get("compile_mode", "max-autotune"), dynamic=False)
            except Exception:
                pass
        # Triton dwconv1d 替换 ConvNext 20 层 dwconv（bit 级等价，fwd ~2.3×；独立于 compile）
        if opts.get("triton_dwconv", False):
            from ..diffusion.model import ConvNeXtBlock as _CNB
            for _mod in self.model.decoder.denoise_fn.modules():
                if isinstance(_mod, _CNB):
                    _mod._use_triton_dwconv = True
        # wavenet_cl：走 channels_last 数据流（conv1d→conv2d(1,k) 等价变换，
        # 消除 cuDNN NHWC 逐层 nchw<->nhwc 转换 ~14ms）
        if opts.get("wavenet_cl", False):
            from ..diffusion.wavenet import WaveNet as _WN
            for _mod in self.model.decoder.denoise_fn.modules():
                if isinstance(_mod, _WN):
                    _mod._use_cl = True
                    _mod._use_cl_train = True   # Phase-4-R6: grad-enabled 时走现算-CL 权重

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
        units, f0, volume, spk_id, gt_spec, aug_shift = self._unpack(batch)
        return self.model(units, f0, volume, spk_id, gt_spec,
                          aug_shift=aug_shift, frame_len=batch.frame_len)

    def sample(self, batch: SVCBatch, steps: int | None = None):
        self._fill_online(batch)
        # ``steps`` uses an exact DDIM/PLMS timestep schedule.  A backend
        # default keeps regular inference at 20 evaluations instead of the
        # legacy 100-evaluation interval, while an explicit value overrides it.
        units, f0, volume, spk_id, _, aug_shift = self._unpack(batch)
        sample_steps = self.infer_steps if steps is None else steps
        with torch.no_grad():
            return self.model.sample(units, f0, volume, spk_id,
                                     aug_shift=aug_shift, steps=sample_steps)
