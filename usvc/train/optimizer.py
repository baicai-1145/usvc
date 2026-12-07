"""Optimizer factory: schedulefree (rift_dit), muon_adamw (ddsp6), adamw (diffusion/sovits/rvc)."""
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import ExponentialLR, LambdaLR, StepLR

from .config import OptimizerConfig, ScheduleConfig


def build_optimizer(params, opt_cfg: OptimizerConfig, sched_cfg: ScheduleConfig | None = None, max_steps=None,
                    capturable=False):
    # Lightning 2.4+ rejects the bare (opt, sched) tuple, so return the dict form when a scheduler exists
    opt = _build_single(params, opt_cfg, capturable=capturable)
    sched = _build_scheduler(opt, sched_cfg, max_steps)
    return {"optimizer": opt, "lr_scheduler": sched} if sched is not None else opt


def build_optimizer_gan(g_params, d_params, opt_cfg: OptimizerConfig, sched_cfg: ScheduleConfig | None = None,
                        max_steps=None, capturable=False):
    # ((opt_g, opt_d), [sched...]) — None schedulers omitted (lightning rejects None entries)
    # capturable=True: CUDA-graph-step capture needs AdamW(..., capturable=True) for in-graph step();
    # harmless when unused (same math; lr becomes a device tensor).
    opt_g, opt_d = _build_single(g_params, opt_cfg, capturable=capturable), _build_single(d_params, opt_cfg, capturable=capturable)
    scheds = [s for s in [_build_scheduler(opt_g, sched_cfg, max_steps),
                          _build_scheduler(opt_d, sched_cfg, max_steps)] if s is not None]
    return (opt_g, opt_d), scheds


def _build_single(params, cfg: OptimizerConfig, capturable=False):
    if cfg.type == "schedulefree":
        from schedulefree import AdamWScheduleFree
        return AdamWScheduleFree(params, lr=cfg.lr, betas=cfg.betas, weight_decay=cfg.weight_decay, eps=cfg.eps)
    if cfg.type == "muon_adamw":
        return _build_muon_adamw(params, cfg)
    if cfg.type != "adamw":
        raise ValueError(f"Unknown optimizer type: {cfg.type}")
    # fused=True collapses per-param elementwise ops into one CUDA kernel (~7% GAN step speedup, measured);
    # numerically equivalent within training noise; fall back if the param group config is unsupported
    if not torch.cuda.is_available():
        # Phase CPU-v3: `fused=True` is a no-op on CPU (torch silently falls back to the slow
        # per-param loop). `foreach=True` batches the elementwise updates into multi-tensor
        # ops — measured 0.56 -> 0.51 ms/step on a 512x512 param at threads=3 (~10%), same
        # math (identical update formula, just vectorised over the param list).
        try:
            return AdamW(params, lr=cfg.lr, betas=cfg.betas, eps=cfg.eps,
                         weight_decay=cfg.weight_decay, foreach=True)
        except (TypeError, RuntimeError, ValueError):
            return AdamW(params, lr=cfg.lr, betas=cfg.betas, eps=cfg.eps, weight_decay=cfg.weight_decay)
    try:
        # capturable mode: lr must live as a 0-dim GPU tensor so the CUDA-graph-frozen
        # step reads the CURRENT value — the LR scheduler then just writes the tensor
        # in-place each step (lr.copy_), making schedules fully compatible with
        # whole-step CUDA graph capture (Phase-4-R3: removes the graph/schedule mutex).
        lr = torch.tensor(float(cfg.lr), device="cuda") if capturable else cfg.lr
        return AdamW(params, lr=lr, betas=cfg.betas, eps=cfg.eps, weight_decay=cfg.weight_decay,
                     fused=True, capturable=capturable)
    except (TypeError, RuntimeError):
        return AdamW(params, lr=cfg.lr, betas=cfg.betas, eps=cfg.eps, weight_decay=cfg.weight_decay)


def _build_muon_adamw(params, cfg: OptimizerConfig):
    # DDSP-SVC 6.3: Muon (momentum + Newton-Schulz) on 2D+ weights, AdamW on 1D (embeddings/biases/norms)
    try:
        from muon import Muon
        muon_params, adamw_params = [], []
        for p in params:
            (muon_params if p.ndim >= 2 else adamw_params).append(p)
        return _ChainedOptimizer([
            Muon(muon_params, lr=cfg.lr, momentum=cfg.muon_momentum, nesterov=True,
                 weight_decay=cfg.muon_weight_decay),
            AdamW(adamw_params, lr=cfg.lr, betas=cfg.betas, eps=cfg.eps, weight_decay=0.0),  # decay goes via Muon
        ])
    except ImportError:
        import warnings
        warnings.warn("Muon not available; falling back to AdamW for muon_adamw config. "
                      "For exact DDSP6.3 parity, install or vendor the Muon optimizer.")
        return AdamW(params, lr=cfg.lr, betas=cfg.betas, eps=cfg.eps, weight_decay=cfg.weight_decay)


class _ChainedOptimizer:
    # two optimizers masquerading as one for lightning
    def __init__(self, optimizers):
        self.optimizers = optimizers
        self.param_groups = [g for opt in optimizers for g in opt.param_groups]
        self.defaults = {}

    def zero_grad(self, set_to_none=True):
        for opt in self.optimizers: opt.zero_grad(set_to_none=set_to_none)

    def step(self):
        for opt in self.optimizers: opt.step()

    @property
    def state(self):
        return {k: v for opt in self.optimizers for k, v in opt.state.items()}

    def state_dict(self):
        return [opt.state_dict() for opt in self.optimizers]

    def load_state_dict(self, state_dict):
        for opt, sd in zip(self.optimizers, state_dict): opt.load_state_dict(sd)


class TensorLRScheduler:
    """CUDA-graph-compatible LR scheduler: the optimizer's lr lives in a 0-dim GPU
    tensor (capturable AdamW), so torch's built-in schedulers — which overwrite
    group["lr"] with python floats — cannot be used. This wrapper implements the
    same schedules by writing the tensor in-place; the graph-frozen optimizer
    step then reads the updated value on the next replay. Mirrors the exact
    numeric schedules of StepLR/ExponentialLR/linear_warmup_decay."""

    def __init__(self, opt, cfg, max_steps):
        self.opt = opt
        self.optimizer = opt  # lightning accesses scheduler.optimizer
        self.cfg = cfg
        self.max_steps = max_steps
        self._step_count = 0
        self.base_lrs = []
        for group in opt.param_groups:
            lr = group["lr"]
            assert torch.is_tensor(lr), "TensorLRScheduler requires tensor lr (capturable mode)"
            self.base_lrs.append(float(lr.item()))

    def _factor(self, step):
        cfg = self.cfg
        if cfg.type == "step":
            return cfg.gamma ** (step // cfg.decay_step)
        if cfg.type == "exponential":
            return cfg.gamma ** step
        if cfg.type == "linear_warmup_decay":
            warmup = cfg.warmup_steps
            total = self.max_steps if self.max_steps is not None else cfg.decay_step
            if step < warmup:
                return step / max(1, warmup)
            return max(cfg.min_lr / 1e-4, 1.0 - (step - warmup) / max(1, total - warmup))
        raise ValueError(f"Unknown scheduler type: {cfg.type}")

    def step(self):
        self._step_count += 1
        factor = self._factor(self._step_count - 1)  # torch schedulers compute lr for the step just taken
        for group, base in zip(self.opt.param_groups, self.base_lrs):
            group["lr"].fill_(base * factor)
        self._last_lr = [base * factor for base in self.base_lrs]

    def get_last_lr(self):
        return getattr(self, "_last_lr", self.base_lrs)

    def state_dict(self):
        return {"step_count": self._step_count, "base_lrs": self.base_lrs}

    def load_state_dict(self, sd):
        self._step_count = sd["step_count"]
        self.base_lrs = sd["base_lrs"]


def _build_scheduler(opt, cfg: ScheduleConfig | None, max_steps):
    if cfg is None or cfg.type is None:
        return None
    if all(torch.is_tensor(g["lr"]) for g in opt.param_groups):
        return TensorLRScheduler(opt, cfg, max_steps)
    if cfg.type == "step":
        return StepLR(opt, step_size=cfg.decay_step, gamma=cfg.gamma)
    if cfg.type == "exponential":
        return ExponentialLR(opt, gamma=cfg.gamma)
    if cfg.type == "linear_warmup_decay":
        warmup, total = cfg.warmup_steps, max_steps if max_steps is not None else cfg.decay_step
        return LambdaLR(opt, lambda step: step / max(1, warmup) if step < warmup
                        else max(cfg.min_lr / 1e-4, 1.0 - (step - warmup) / max(1, total - warmup)))  # linear to min_lr
    raise ValueError(f"Unknown scheduler type: {cfg.type}")