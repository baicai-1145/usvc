"""Manual full-step CUDA graph capture for GAN training (sovits/rvc style).

Captures the ENTIRE GAN step — generator fwd once, D fwd/bwd/step, G fwd-loss/bwd/step —
into one torch.cuda.CUDAGraph and replays it per batch. This is mathematically the same
computation as the eager loop (kernel-for-kernel, same order, same RNG distributions):
the graph's frozen kernel sequence re-reads live parameter/optimizer-state memory each
replay, so training dynamics are unchanged (AdamW `fused=True` keeps `step` on-device).

Requirements for capture safety (all satisfied in this codebase):
  - shapes must be static: guaranteed by the dataset (`slice_or_pad` pads every sample
    to exactly max_frames) + `drop_last=True`.
  - no host-created temporaries may be consumed inside the captured region (CPU tensors
    would be frozen pointers to freed memory). sovits/model.py was audited for this;
    use torch.rand(..., device=...) forms everywhere.
  - no .item()/host sync inside the region: loss sub-dicts keep tensors (defer_items=True)
    and are read AFTER replay.
  - RNG: PyTorch's CUDA graph support captures the default generator's philox state and
    advances offsets per replay, so device-side randn/rand (posterior z, ids_slice,
    normalize_f0 scale, dropout, sinegen noise) stay correctly random across replays.

Eager fallback: if capture raises (unsupported op, OOM), the module permanently falls
back to the original eager loop — training correctness is never at risk.
"""
from __future__ import annotations

import torch

__all__ = ["GANStepGrapher", "FlowStepGrapher"]


class FlowStepGrapher:
    """Capture one non-GAN SVC optimization step with permanent eager fallback."""

    _FIELDS = ("units", "f0", "mel", "wav", "rms", "spk_id", "uv", "frame_len",
               "aug_shift", "pitch_token")

    def __init__(self, module, warmup_steps=3):
        self.module, self.warmup_steps = module, warmup_steps
        self.static, self.graph, self.loss_tensors, self._sig = {}, None, None, None
        self.failed = False

    def _signature(self, batch):
        return tuple((f, tuple(getattr(batch, f).shape) if getattr(batch, f, None) is not None else None)
                     for f in self._FIELDS)

    def _alloc_static(self, batch):
        dev = None
        for f in self._FIELDS:
            t = getattr(batch, f, None)
            if torch.is_tensor(t) and t.is_cuda:
                dev = t.device
                break
        for f in self._FIELDS:
            t = getattr(batch, f, None)
            if torch.is_tensor(t):
                # Phase-4-R13: allocate on the COMPUTE device, not on t.device.
                # Some fields genuinely arrive CPU-resident (rift_dit's collated
                # frame_len / diffusion's aug_shift), and using t.device put the
                # static buffer on the CPU — so every replay's _copy_inputs was a
                # pageable H2D memcpy. Profiled at 8.3-9.1% of the whole rift_dit
                # step (483ms / 196 calls). Allocating on `dev` makes the per-replay
                # copy device-to-device (and keeps capture legal).
                target = dev if (dev is not None and not t.is_cuda) else t.device
                self.static[f] = torch.empty_like(t, device=target).copy_(t.to(target) if t.device != target else t)

    def _copy_inputs(self, batch):
        for f, t in self.static.items():
            src = getattr(batch, f)
            if src.device != t.device:
                src = src.to(t.device, non_blocking=True)
            t.copy_(src, non_blocking=True)

    def _batch_view(self, batch):
        import dataclasses
        return dataclasses.replace(batch, **self.static)

    def _step_body(self, batch):
        module = self.module
        loss, sub = module.forward_loss(batch)
        module._graph_opt.zero_grad(set_to_none=False)
        loss.backward()
        module._graph_clip(module._graph_opt)
        module._graph_opt.step()
        return loss, sub

    def try_capture(self, batch):
        module = self.module
        # CUDA graph capture requires the optimizer to be capture-safe: fused
        # AdamW reads hyperparams as GPU scalars only in capturable mode
        # (otherwise step() syncs or errors). Flip it on in-place — the semantics
        # are identical outside graphs (same math, device-side scalars).
        opt = getattr(module, "_graph_opt", None)
        if opt is not None:
            for group in opt.param_groups:
                if not group.get("capturable", False):
                    group["capturable"] = True
        self._alloc_static(batch)
        bstatic = self._batch_view(batch)
        try:
            torch.cuda.synchronize()
            # Phase-4-R10: warmup AND capture must share one stream. The first
            # backward of a never-trained parameter creates its AccumulateGrad node,
            # which latches onto whatever stream was current at that moment. If warmup
            # ran on the default stream while capture used torch.cuda.graph's internal
            # side stream, capture aborts with "autograd node AccumulateGrad has a
            # stale reference to the default stream" — exactly what blocked ddsp6
            # (its lazily-created accumulation nodes had never existed before).
            # Using one explicit side stream for both makes the references consistent.
            side = getattr(self, "_capture_stream", None)
            if side is None:
                side = self._capture_stream = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(self.warmup_steps):
                    self._step_body(bstatic)
            side.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=side):
                self.loss_tensors = self._step_body(bstatic)
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            self.graph, self._sig = g, self._signature(batch)
            return True
        except Exception as e:
            self.failed, self.graph = True, None
            print(f"[cuda_graph] flow capture failed ({type(e).__name__}: {str(e)[:300]}); falling back to eager")
            import traceback, os
            if os.environ.get("CG_TB"):
                traceback.print_exc()
            if os.environ.get("CG_DEEP"):
                import gc
                for o in gc.get_referrers(e)[:0]:
                    pass
            return False

    def step(self, batch):
        self._copy_inputs(batch)
        self.graph.replay()
        return self.loss_tensors

    def matches(self, batch):
        return self._sig == self._signature(batch)


class GANStepGrapher:
    """Owns static input buffers + the captured step graph for one BaseGANModule."""

    # fields of SVCBatch that participate in the step; None fields are skipped
    _FIELDS = ("units", "f0", "mel", "wav", "rms", "spk_id", "uv", "frame_len",
               "aug_shift", "pitch_token")

    def __init__(self, module, warmup_steps: int = 3):
        self.module = module
        self.warmup_steps = warmup_steps
        self.static: dict[str, torch.Tensor] = {}
        self.graph: torch.cuda.CUDAGraph | None = None
        self.failed = False
        self.loss_tensors: tuple | None = None  # (loss_d, sub_d, loss_g, sub_g) static in-graph refs
        self._sig = None

    def _signature(self, batch) -> tuple:
        return tuple((f, tuple(getattr(batch, f).shape) if getattr(batch, f, None) is not None else None)
                     for f in self._FIELDS)

    def _alloc_static(self, batch):
        dev = None
        for f in self._FIELDS:
            t = getattr(batch, f, None)
            if torch.is_tensor(t) and t.is_cuda:
                dev = t.device
                break
        for f in self._FIELDS:
            t = getattr(batch, f, None)
            if torch.is_tensor(t):
                # Phase-4-R13: allocate on the COMPUTE device, not on t.device.
                # Some fields genuinely arrive CPU-resident (rift_dit's collated
                # frame_len / diffusion's aug_shift), and using t.device put the
                # static buffer on the CPU — so every replay's _copy_inputs was a
                # pageable H2D memcpy. Profiled at 8.3-9.1% of the whole rift_dit
                # step (483ms / 196 calls). Allocating on `dev` makes the per-replay
                # copy device-to-device (and keeps capture legal).
                target = dev if (dev is not None and not t.is_cuda) else t.device
                self.static[f] = torch.empty_like(t, device=target).copy_(t.to(target) if t.device != target else t)

    def _copy_inputs(self, batch):
        for f, t in self.static.items():
            src = getattr(batch, f)
            t.copy_(src, non_blocking=True)

    def _batch_view(self, batch):
        # shallow-copy the batch object, swapping tensor fields for the static buffers
        import dataclasses
        return dataclasses.replace(batch, **{f: t for f, t in self.static.items()})

    def _step_body(self, batch_static):
        """The exact eager step ordering from BaseGANModule.training_step, minus logging.
        Mirrors the autograd version-check constraint: D fwd/bwd/step fully before the
        G loss's D fwd#2. zero_grad(set_to_none=False) is REQUIRED for graph capture
        (set_to_none=True would null .grad host-side; backward would then reallocate and
        — worse — accumulate across replays). Numerically identical."""
        module = self.module
        out = module.forward_generator(batch_static)
        loss_d, sub_d = module.discriminator_loss(batch_static, out)
        self.opt_d.zero_grad(set_to_none=False)
        loss_d.backward()
        module._clip(self.opt_d)
        self.opt_d.step()
        loss_g, sub_g = module.generator_loss(batch_static, out)
        self.opt_g.zero_grad(set_to_none=False)
        loss_g.backward()
        module._clip(self.opt_g)
        self.opt_g.step()
        return loss_d, sub_d, loss_g, sub_g

    def try_capture(self, batch) -> bool:
        """Warm up (real optimizer steps — counted as training noise, documented) then
        capture the full step. Returns True on success."""
        module = self.module
        opts = module.optimizers()
        self.opt_g = opts[0].optimizer if hasattr(opts[0], "optimizer") else opts[0]
        self.opt_d = opts[1].optimizer if hasattr(opts[1], "optimizer") else opts[1]
        for opt in (self.opt_g, self.opt_d):
            if isinstance(opt, torch.optim.AdamW) and opt.param_groups and not opt.param_groups[0].get("capturable", False):
                print("[cuda_graph] WARNING: AdamW not capturable — capture will fail; pass capturable=True")
                break
        self._alloc_static(batch)
        bstatic = self._batch_view(batch)
        try:
            import os
            dbg = bool(os.environ.get("USVC_GRAPH_DEBUG"))
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            torch.cuda.synchronize()
            if dbg: print("[cuda_graph] warmup start", flush=True)
            with torch.cuda.stream(s):
                for _ in range(self.warmup_steps):
                    self._step_body(bstatic)  # eager warmup: cuDNN autotune + lazy inits happen here
                    self._count_opt_steps()   # warmup+capture ARE real optimizer steps — count them
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            if dbg: print("[cuda_graph] warmup done, capturing", flush=True)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self.loss_tensors = self._step_body(bstatic)
            self._count_opt_steps()
            torch.cuda.synchronize()
            if dbg: print("[cuda_graph] capture done", flush=True)
            self.graph = g
            self._sig = self._signature(batch)
            return True
        except Exception as e:  # permanent eager fallback — never risk correctness
            self.failed = True
            self.graph = None
            print(f"[cuda_graph] capture failed ({type(e).__name__}: {str(e)[:300]}); falling back to eager")
            return False

    def _count_opt_steps(self):
        """Advance lightning's manual-optimization progress trackers exactly as the eager
        loop would (one increment pair per optimizer.step(): D then G). Without this,
        trainer.global_step never advances under replay (the raw torch optimizer bypasses
        LightningOptimizer.step) and max_steps-based termination never fires."""
        try:
            loop = self.module.trainer.fit_loop.epoch_loop.manual_optimization
        except (RuntimeError, AttributeError):
            return  # no trainer attached (standalone tests) — nothing to count
        try:
            loop._on_before_step(); loop._on_after_step()   # D step
            loop._on_before_step(); loop._on_after_step()   # G step
        except Exception:
            pass

    def step(self, batch) -> tuple:
        """Copy inputs into static buffers, replay, return the static loss refs."""
        self._copy_inputs(batch)
        self.graph.replay()
        self._count_opt_steps()
        return self.loss_tensors

    def matches(self, batch) -> bool:
        return self._sig == self._signature(batch)
