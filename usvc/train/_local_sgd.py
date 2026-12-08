"""Manual Local-SGD over gloo for pure-CPU multi-process training (Phase CPU-v3).

Why this exists instead of Lightning's ``strategy="ddp"``. Measured on Xeon Gold 6248
(6 physical cores), same effective batch, synchronized every step:

    reflow_vae  1 proc/3t  9.49 xRT
                DDP 3x2t   5.53 xRT   (Lightning ddp: bucket rebuild + barrier each step)
                LSGD 3x2t 16.63 xRT   (this module)
    sovits      1 proc/3t  0.55 xRT
                DDP 2x3t   0.08 xRT   (additionally forced find_unused_parameters, which
                                       rebuilds gradients buckets EVERY step: 37 s/step)
                LSGD 3x2t  1.01 xRT   (this module)

So Lightning DDP is 1.7x (non-GAN) to 6.9x (GAN) slower than a single process on CPU,
while this callback is 1.4-1.9x faster than a single process and 3.0-12.7x faster than
DDP -- with the same per-step gradient synchronization.

Mechanism: every ``sync_every`` steps, all trainable parameters are flattened into ONE
contiguous fp32 bucket, a single ``dist.all_reduce`` averages it, and the result is
written back. Isolated gloo allreduce on this machine costs 15.6-142.9 ms for 8-40 MB
payloads (benchmarks/bench_cpu_allreduce.py), so one collective per step stays cheap.
No ``find_unused_parameters`` is needed because we never hook autograd -- the params are
averaged after the optimizer step, so GAN backends (separate D / G backwards) just work.

``sync_every=1`` is mini-batch SGD (DDP semantics). ``sync_every>1`` is Local-SGD
(cheaper communication, tolerant of slower ranks, at the cost of slight gradient
staleness -- standard federated/Local-SGD tradeoff).
"""
from __future__ import annotations

import os

__all__ = ["LocalSyncCallback", "is_rank0", "setup_gloo", "teardown_gloo"]


def setup_gloo(rank: int, world: int, port: int = 29700) -> None:
    """Initialise the gloo process group for Local-SGD ranks."""
    import torch.distributed as dist
    # NUMA-aware core pinning on many-core multi-node machines: one rank per node when
    # world == n_nodes (EPYC 8x8 class). Measured on preprocess: pinning is worth +19%;
    # harmless single-node because numa_node_cpus() returns one node there and every
    # rank simply gets a different contiguous slice. USVC_CPU_TRAIN_NO_AFFINITY=1 opts out.
    if not os.environ.get("USVC_CPU_TRAIN_NO_AFFINITY"):
        try:
            from ..data._cpu import numa_node_cpus, physical_cores
            nodes = numa_node_cpus()
            if len(nodes) >= 2 and physical_cores() >= 16:
                logical = os.cpu_count() or 1
                flat = [c for node in nodes for c in node]
                width = max(1, len(flat) // max(1, world))
                start = min(rank * width, len(flat) - width)
                os.sched_setaffinity(0, set(flat[start:start + width]))
        except (OSError, AttributeError):
            pass
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["LOCAL_RANK"] = os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    if not dist.is_initialized():
        dist.init_process_group("gloo", rank=rank, world_size=world)


def teardown_gloo() -> None:
    import torch.distributed as dist
    if dist.is_initialized():
        try:
            dist.barrier()
        finally:
            dist.destroy_process_group()


def is_rank0() -> bool:
    return os.environ.get("RANK", "0") in ("0", "")


def LocalSyncCallback(every: int = 1):
    """Build the Local-SGD Lightning callback (import kept lazy: torch/lightning optional)."""
    from lightning.pytorch.callbacks import Callback

    class _LocalSync(Callback):
        def __init__(self, every_n_steps: int = 1):
            super().__init__()
            self.every = max(1, int(every_n_steps))
            self._buf = None
            self.syncs = 0

        def on_train_batch_end(self, trainer, pl_module, *args, **kwargs):
            import torch
            import torch.distributed as dist
            if not dist.is_initialized():
                return
            if (trainer.global_step + 1) % self.every != 0:
                return
            ps = [p for p in pl_module.parameters() if p.requires_grad]
            if not ps:
                return
            n = sum(p.numel() for p in ps)
            if self._buf is None or self._buf.numel() != n or self._buf.device != ps[0].device:
                self._buf = torch.zeros(n, dtype=torch.float32, device=ps[0].device)
            with torch.no_grad():
                off = 0
                for p in ps:
                    m = p.numel()
                    self._buf[off:off + m].copy_(p.detach().reshape(-1).float())
                    off += m
                dist.all_reduce(self._buf, op=dist.ReduceOp.SUM)
                self._buf /= dist.get_world_size()
                off = 0
                for p in ps:
                    m = p.numel()
                    p.copy_(self._buf[off:off + m].view_as(p).to(p.dtype))
                    off += m
            self.syncs += 1

    return _LocalSync(every)


def spawn_ranks(target, rank_args: tuple, world: int):
    """Spawn ``world`` gloo ranks, each running ``target(rank, world, *rank_args)``."""
    import torch.multiprocessing as mp
    ctx = mp.get_context("spawn")
    procs = []
    for rank in range(world):
        p = ctx.Process(target=target, args=(rank, world) + tuple(rank_args))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
    codes = [p.exitcode for p in procs]
    return max((c or 0) for c in codes)
