"""Base LightningModule for GAN-based SVC backends (sovits, rvc).

Uses manual_optimization for G/D alternating training.
"""
from __future__ import annotations

import torch
from lightning.pytorch import LightningModule

from .config import TrainConfig
from .dataset import SVCBatch

__all__ = ["BaseGANModule"]


class BaseGANModule(LightningModule):
    """Base for GAN backends (so-vits, rvc) with G/D alternating optimization.

    Subclass must implement:
      - self.generator (nn.Module)
      - self.discriminator (nn.Module)
      - forward_generator(batch) -> out dict (single generator forward per step)
      - generator_loss(batch, out) -> (loss_g, sub_dict)
      - discriminator_loss(batch, out) -> (loss_d, sub_dict)
      - sample(batch) -> generated wav/mel for validation

    IMPORTANT (autograd version-check constraint):
    `training_step` runs the order used by so-vits-svc/RVC original train.py:
        G fwd once -> D fwd#1 (on wave_gen.detach()) -> D bwd -> D opt.step()
        -> D fwd#2 (on wave_gen with grad) -> G bwd -> G opt.step()
    The generator is forwarded exactly once per step; its outputs are shared
    by both the D loss and the G loss. Do NOT restructure it into "forward
    both losses first, then backward both": AdamW's step() mutates shared
    weight_norm parameters in-place (twice per param with default
    weight_decay), and a second graph built before that step fails its
    autograd version check at backward with "modified by an inplace
    operation" RuntimeError. This is a PyTorch design constraint, not a
    weight_norm API bug (parametrizations.weight_norm fails identically).
    Keep every optimizer step between its loss's forward and the next loss's
    forward; the D step must come before the G loss's D fwd#2.
    """

    def __init__(self, cfg: TrainConfig):
        super().__init__()
        self.cfg = cfg
        self.automatic_optimization = False  # manual G/D
        # manual full-step CUDA graph capture (math-identical kernel replay, lr must be constant)
        # Phase-4-R8: opt-in full-step CUDA graph capture (see usvc/train/cuda_graph.py).
        # The old frozen-lr restriction is gone: the G/D optimizers now carry tensor
        # lr (capturable AdamW), the scheduler rewrites those tensors in place per
        # step, and the frozen graph reads the current value on each replay — so
        # schedules work exactly like they do on the flow backends (R6/R7).
        self._use_cuda_graph = bool((cfg.backend_opts or {}).get("cuda_graph_step", False))

    def training_step(self, batch: SVCBatch, batch_idx: int):
        # ---- manual full-step CUDA graph path (opt-in: backend_opts.cuda_graph_step) ----
        # same math kernel-for-kernel as the eager loop below; falls back permanently on any capture failure.
        if getattr(self, "_use_cuda_graph", False) and torch.cuda.is_available():
            grapher = getattr(self, "_grapher", None)
            if grapher is None and not getattr(self, "_graph_failed", False):
                from .cuda_graph import GANStepGrapher
                grapher = GANStepGrapher(self)
                self._defer_items = True
                if grapher.try_capture(batch):
                    self._grapher = grapher
                    loss_d, sub_d, loss_g, sub_g = grapher.loss_tensors
                    # capture pass IS a real optimizer step (weights advanced once); report its losses
                    self._mark_graph_step()
                    return self._log_step(batch, loss_d, sub_d, loss_g, sub_g)
                self._graph_failed = True
                self._defer_items = False
            elif grapher is not None and grapher.matches(batch):
                loss_d, sub_d, loss_g, sub_g = grapher.step(batch)
                self._mark_graph_step()
                import os as _os
                if _os.environ.get("USVC_GRAPH_DEBUG") and batch_idx % 5 == 0:
                    print(f"[cuda_graph] replay step {batch_idx}", flush=True)
                return self._log_step(batch, loss_d, sub_d, loss_g, sub_g)
            # shape mismatch with capture signature -> eager fallback for this batch

        opt_g, opt_d = self.optimizers()

        # Single generator forward per step, shared by D and G losses
        # (matches so-vits-svc/RVC original loops: net_g once, net_d twice).
        out = self.forward_generator(batch)

        # --- D fwd#1 on detached wave_gen ---
        loss_d, sub_d = self.discriminator_loss(batch, out)
        opt_d.zero_grad(); self.manual_backward(loss_d)
        self._clip(opt_d)  # torch-native clip: lightning AMP-unscale incompatible with fused AdamW
        opt_d.step()
        # --- G loss's D fwd#2 (wave_gen with grad, reuses `out`); MUST be after opt_d.step() ---
        loss_g, sub_g = self.generator_loss(batch, out)
        opt_g.zero_grad(); self.manual_backward(loss_g)
        self._clip(opt_g); opt_g.step()

        return self._log_step(batch, loss_d, sub_d, loss_g, sub_g)

    def _mark_graph_step(self):
        """Advance Lightning's manual-mode optimizer-step counters for an in-graph GAN step.

        The GAN path is manual optimization (automatic_optimization=False); Lightning
        increments `optim_step_progress` only through LightningOptimizer hooks that a
        raw in-graph optimizer.step() never fires. Without this the loop cannot see
        progress and `max_steps` is unreachable (measured: 7 steps ran for a 20-step
        budget). Two optimizer steps happen per GAN batch (D then G), so both counters
        advance. The tensor-backed schedulers for opt_g/opt_d are advanced here too —
        manual mode never calls the lr_scheduler_step hook.
        """
        # Lightning's manual loop reads this progress object for global_step. The
        # grapher calls LightningOptimizer.step() twice per batch (D then G) plus its
        # warmup steps during capture; each fires Lightning's before/after hooks. One
        # TRAINING BATCH must count as exactly +1, so we normalise the counter to the
        # number of batches actually consumed by this module.
        try:
            loop = self.trainer.fit_loop.epoch_loop
            prog = loop.manual_optimization.optim_step_progress
            n = getattr(self, "_graph_batches_done", 0) + 1
            self._graph_batches_done = n
            prog.total.completed = n
        except Exception:
            pass
        try:
            from .optimizer import TensorLRScheduler
            scheds = self.lr_schedulers()
            if not isinstance(scheds, (list, tuple)):
                scheds = [scheds]
            for s in scheds:
                if isinstance(s, TensorLRScheduler):
                    s.step()
                    for group, lr in zip(s.optimizer.param_groups, s.get_last_lr()):
                        if isinstance(group.get("lr"), torch.Tensor):
                            group["lr"].fill_(lr)
                        else:
                            group["lr"] = lr
        except Exception:
            pass

    def _log_step(self, batch, loss_d, sub_d, loss_g, sub_g):
        bs = self._bs(batch)
        self.log("train/loss_g", loss_g.detach() if torch.is_tensor(loss_g) else loss_g, prog_bar=True, batch_size=bs)
        self.log("train/loss_d", loss_d.detach() if torch.is_tensor(loss_d) else loss_d, prog_bar=True, batch_size=bs)
        for name, val in {**sub_g, **sub_d}.items():
            self.log(f"train/{name}", val, batch_size=bs)

    def _clip(self, opt):
        if self.cfg.grad_clip is not None:
            for group in opt.param_groups:
                torch.nn.utils.clip_grad_norm_(group["params"], self.cfg.grad_clip)

    def validation_step(self, batch, batch_idx):
        pass  # GAN backends override for wav-based validation

    def configure_optimizers(self):
        from .optimizer import build_optimizer_gan
        (opt_g, opt_d), scheds = build_optimizer_gan(
            self.generator.parameters(), self.discriminator.parameters(),
            self.cfg.optimizer, self.cfg.schedule, self.cfg.max_steps,
            capturable=bool(getattr(self, "_use_cuda_graph", False)))
        return [opt_g, opt_d] if not scheds else ([opt_g, opt_d], scheds)

    def forward_generator(self, batch): raise NotImplementedError
    def generator_loss(self, batch, out=None): raise NotImplementedError
    def discriminator_loss(self, batch, out=None): raise NotImplementedError
    def sample(self, batch): raise NotImplementedError

    @staticmethod
    def _bs(batch): return batch.units.shape[0]
