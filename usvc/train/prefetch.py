"""CUDA prefetcher: overlap host-to-device transfer with compute (Phase-4-R2).

Measured motivation: H2D of a training batch is ~30-90ms (fp32 wav/units
payloads) and naive loops run it synchronously between dataloader wait and
compute. This wrapper moves the NEXT batch to GPU on a dedicated copy stream
while the current step computes (non_blocking copies require the DataLoader's
pin_memory=True, already standard here).
"""
from __future__ import annotations

import torch

_FIELDS = ("units", "f0", "mel", "wav", "rms", "spk_id", "uv", "frame_len",
           "frame_start", "wav_len", "aug_shift", "pitch_token")


def move_batch(batch, device, non_blocking=True):
    import dataclasses
    updates = {}
    for f in _FIELDS:
        t = getattr(batch, f, None)
        if torch.is_tensor(t) and t.device.type != device.type:
            updates[f] = t.to(device, non_blocking=non_blocking)
    return dataclasses.replace(batch, **updates) if updates else batch


class CUDAPrefetcher:
    """Wrap an iterable of CPU batches; yields GPU-resident batches with the
    next transfer already in flight on a side stream."""

    def __init__(self, iterable, device, depth=2):
        self.iterable = iterable
        self.device = torch.device(device) if isinstance(device, str) else device
        self.depth = depth
        self.copy_stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None

    def __iter__(self):
        if self.copy_stream is None:
            for b in self.iterable:
                yield b
            return
        it = iter(self.iterable)
        default_stream = torch.cuda.current_stream(self.device)
        queue = []

        def enqueue():
            try:
                cpu_batch = next(it)
            except StopIteration:
                return False
            with torch.cuda.stream(self.copy_stream):
                gpu_batch = move_batch(cpu_batch, self.device, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(self.copy_stream)
            queue.append((gpu_batch, ev))
            return True

        for _ in range(self.depth):
            if not enqueue():
                break
        while queue:
            gpu_batch, ev = queue.pop(0)
            default_stream.wait_event(ev)
            enqueue()
            yield gpu_batch
