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
            raise RuntimeError("CUDA graph sampling requires CUDA tensors")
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
        with self._lock:
            entry = self._graphs.get(key)
            if entry is None:
                try:
                    entry = self._capture(x, cond, t, dt, steps, method, key)
                except Exception:
                    self._failed.add(key)
                    return None
                self._graphs[key] = entry
        graph, static_x, static_cond, static_t = entry
        rlock = self._replay_locks.setdefault(key, threading.Lock())
        with rlock:
            static_x.copy_(x)
            static_cond.copy_(cond)
            static_t.copy_(t)
            graph.replay()
            return static_x.clone()

    @property
    def captured(self):
        return bool(self._graphs)

    @property
    def failed(self):
        return bool(self._failed)
