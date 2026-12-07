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


class PrefetchingLoader:
    """Iterable wrapper that keeps `depth` batches in flight, transferring the next
    batch to the GPU on a private stream while the current one trains.

    Sound with Lightning's manual optimization + CUDA-graph steps: the graph replays
    on the default stream, so the copy stream's work (H2D + online feature fill) is
    genuinely overlapped rather than serialized behind it.
    """

    def __init__(self, loader, device, depth=2, fill_online=None):
        self.loader, self.device, self.depth = loader, device, max(1, int(depth))
        self.fill_online = fill_online
        self._stream = None
        self._consumed = 0
        self._len = None
        try:
            # Lightning uses len(train_dl) for val_check_interval resolution and
            # progress bars; the prefetcher yields exactly one batch per source
            # batch, so the source length is the right answer.
            self._len = len(loader)
        except Exception:
            self._len = None

    def __len__(self):
        return self._len if self._len is not None else 0

    def __iter__(self):
        dev = self.device
        if not (isinstance(dev, torch.device) or isinstance(dev, str)):
            dev = "cuda"
        dev = torch.device(dev) if isinstance(dev, str) else dev
        if torch.device(dev).type != "cuda" or not torch.cuda.is_available():
            for b in self.loader:
                yield b
            return
        if self._stream is None:
            self._stream = torch.cuda.Stream(device=dev)
        it = iter(self.loader)
        default_stream = torch.cuda.current_stream(dev)
        queue = []

        def enqueue():
            try:
                cpu_batch = next(it)
            except StopIteration:
                return False
            with torch.cuda.stream(self._stream):
                gpu_batch = move_batch(cpu_batch, dev, non_blocking=True)
                if self.fill_online is not None:
                    # online STFT/mel/rms on the copy stream too — it is GPU work that
                    # would otherwise sit between the dataloader wait and the step.
                    try:
                        self.fill_online(gpu_batch)
                    except Exception:
                        pass
            ev = torch.cuda.Event()
            ev.record(self._stream)
            queue.append((gpu_batch, ev))
            return True

        for _ in range(self.depth):
            if not enqueue():
                break
        while queue:
            gpu_batch, ev = queue.pop(0)
            default_stream.wait_event(ev)
            enqueue()          # refill; returns False once the loader is exhausted
            yield gpu_batch


def wrap_prefetcher(loader, device, depth=2, fill_online=None):
    """Return a prefetching iterable for `loader`, or `loader` unchanged when disabled."""
    if depth <= 0:
        return loader
    return PrefetchingLoader(loader, device, depth=depth, fill_online=fill_online)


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
