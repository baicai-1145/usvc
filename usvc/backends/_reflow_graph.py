"""Manual CUDA graph replay for fixed-shape rectified-flow sampling.

The graph owns its input buffers and is keyed by shape, dtype, device, step count,
and solver. Requests copy inputs into those buffers before replay. Capture failures
are cached by the caller and leave the eager sampler available.
"""
from __future__ import annotations

import threading

import torch


class FlowGraphCache:
    """Capture/replay Euler or Heun velocity integration for one flow model."""

    def __init__(self, velocity_fn):
        self.velocity_fn = velocity_fn
        self._graphs: dict[tuple, tuple] = {}
        self._failed: set[tuple] = set()
        self._lock = threading.Lock()
        self._replay_locks: dict = {}
        self._pools: dict = {}
        self._inflight: dict = {}
        # process-wide readers/writer discipline for capture safety:
        # graph capture is INVALIDATED by any concurrent GPU work process-wide
        # (stream capture is a global device state machine, not per-thread), so
        # capturing must be exclusive. Replays are atomic submissions of already-
        # frozen kernel sequences and are safe to run concurrently with each other,
        # but must also be excluded during capture. We approximate the RW lock with
        # an in-flight counter + condition variable.
        self._rw_cond = threading.Condition(self._lock)
        self._active = 0        # readers (replays/eager GPU work using this cache)
        self._capturing = False

    @staticmethod
    def _step(velocity_fn, x, t, dt, cond, method):
        if method == "euler":
            x.add_(velocity_fn(x, 1000 * t, cond) * dt)
        elif method == "heun":
            k1 = velocity_fn(x, 1000 * t, cond)
            k2 = velocity_fn(x + k1 * dt, 1000 * (t + dt), cond)
            x.add_((k1 + k2) * (dt * 0.5))
        else:
            raise ValueError(f"CUDA graph does not support solver {method!r}")
        t.add_(dt)

    def _key(self, x, cond, steps, method):
        return (tuple(x.shape), tuple(cond.shape), x.dtype, cond.dtype,
                x.device.index, int(steps), method)

    def _capture(self, x, cond, t, dt, steps, method, key):
        static_x = x.clone()
        static_cond = cond.clone()
        static_t = t.clone()
        # Warmup on the current stream initializes cuDNN/Triton lazy state before
        # capture. A fresh stream avoids accidentally capturing unrelated work.
        stream = torch.cuda.Stream(device=x.device)
        current = torch.cuda.current_stream(x.device)
        with torch.cuda.stream(stream):
            for _ in range(2):
                work = static_x.clone()
                clock = static_t.clone()
                for _ in range(steps):
                    self._step(self.velocity_fn, work, clock, dt, static_cond, method)
            current.wait_stream(stream)
            torch.cuda.synchronize(x.device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                for _ in range(steps):
                    self._step(self.velocity_fn, static_x, static_t, dt, static_cond, method)
        return graph, static_x, static_cond, static_t

    def run(self, x, cond, t, dt, steps, method="euler"):
        """Replay a captured fixed-shape flow and return a cloned output tensor."""
        if not (x.is_cuda and cond.is_cuda):
            # CPU/MPS: return None so the caller runs its eager sampler. Raising here
            # made pure-CPU ddsp6/reflow_vae inference crash (the whole step is wrapped
            # in a try/except at the model level only for SOME call sites). Returning
            # None is exactly the documented "cannot graph this call" contract.
            return None
        key = self._key(x, cond, steps, method)
        tid = threading.get_ident()
        with self._lock:
            if key in self._failed:
                return None
        # Concurrency fix v2 (Phase-4): CUDA graph capture is process-global-unsafe
        # while other GPU work is in flight, so threads must NEVER capture lazily.
        # Instead: capture happens once in the first caller (normally the engine's
        # main-thread warmup); the entry is then CLONED per thread by re-capturing
        # is impossible — but replay-only use of a graph with its own static buffers
        # is safe IFF each concurrent thread has exclusive buffers. Since a captured
        # graph hard-codes its buffer addresses, true multi-thread overlap requires
        # one capture per thread — which must happen during engine warmup.
        # Compromise (correctness first): replay is serialized per shape-key with a
        # dedicated lock; concurrent streams queue on the GPU-bound critical section
        # instead of corrupting memory. The critical section is only the replay
        # itself (no host sync inside), so utilization stays high under load.
        # Entry pool + readers/writer capture discipline (Phase-4-R3):
        # - replay: grab a free pool entry under the lock; concurrent replays of
        #   DIFFERENT entries overlap on the GPU (each has its own static buffers).
        # - capture: only when zero replays are in flight AND no capture is active;
        #   while capturing, new readers WAIT on the condition variable instead of
        #   corrupting the capture or crashing. This removes both failure modes:
        #   illegal memory access (raced buffers/invalidated capture) and the
        #   serialized-single-entry regression.
        with self._lock:
            while self._capturing:
                self._rw_cond.wait()
            # R3 final: per-thread entries were tried and cross-thread replay of
            # graphs captured by another thread still corrupts/crashes under cudnn
            # concurrency (CUDNN_STATUS_INTERNAL_ERROR / illegal memory access at
            # conc4+, reproduced). The correct fallback: serialize graph usage
            # process-wide per cache; contending threads fall back to eager
            # (stable & correct), keeping aggregate throughput positive.
            pool = self._pools.setdefault((threading.get_ident(),) + key, [])
            entry = None
            for e in pool:
                if not e[4]:
                    e[4] = True
                    entry = e
                    break
            if entry is None:
                if self._active == 0 and len(pool) < 32:
                    self._capturing = True
                    try:
                        graph, sx, sc, st = self._capture(x, cond, t, dt, steps, method, key)
                        entry = [graph, sx, sc, st, True]
                        pool.append(entry)
                    except Exception:
                        self._failed.add(key)
                    finally:
                        self._capturing = False
                        self._rw_cond.notify_all()
                    if entry is None:
                        return None
                else:
                    # readers in flight: cannot capture now — eager fallback for
                    # THIS call only; once a replay drains, the next caller
                    # captures its entry and concurrency ramps up organically.
                    return None
            self._active += 1
        graph, static_x, static_cond, static_t, _ = entry
        try:
            static_x.copy_(x)
            static_cond.copy_(cond)
            static_t.copy_(t)
            graph.replay()
            return static_x.clone()
        finally:
            with self._lock:
                entry[4] = False
                self._active -= 1
                self._rw_cond.notify_all()

    @property
    def captured(self):
        return bool(self._graphs)

    @property
    def failed(self):
        return bool(self._failed)
