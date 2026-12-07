"""Offset-locality bucket sampler (Phase-4-R5).

The packed dataset stores every clip's audio+units in ONE append-only container
(pack.bin, ~11 GB). Random shuffling destroys spatial locality: each item's two
blocks (~700 KB) land at unrelated offsets, so a 48-item batch does 48 random
seeks — measured 7.1 ms/item cold vs 0.3 ms warm, i.e. disk I/O dominates the
dataloader (260 ms/batch).

This sampler keeps the GLOBAL shuffle (every epoch still visits all items in a
different random order, no ordering bias) but confines each *window* of items to
a contiguous-ish offset range: it draws a random window of the shuffled stream,
sorts that window by pack offset, emits it, then moves on. Shuffledness is preserved
at window granularity (standard "shuffle-then-shuffle-buffer" practice, e.g. TF
Data's shuffle buffer) while consecutive reads coalesce.
"""
from __future__ import annotations

from collections.abc import Iterator

import torch
from torch.utils.data import Sampler


class OffsetBucketSampler(Sampler[int]):
    """Shuffle globally, then sort random windows by disk offset.

    dataset: needs the pack idx; we accept a precomputed per-index offset list
    (callers derive it via `offsets_for_dataset`).
    """

    def __init__(self, offsets: list[int], window: int = 512, seed: int = 0, shuffle: bool = True):
        self.offsets = offsets
        self.window = max(1, window)
        self.seed = seed
        self.shuffle = shuffle
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.offsets)

    def __iter__(self) -> Iterator[int]:
        n = len(self.offsets)
        if not self.shuffle:
            yield from range(n)
            return
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        perm = torch.randperm(n, generator=g).tolist()
        # emit windows: shuffle picks a window of the permuted stream, sort by offset
        for w0 in range(0, n, self.window):
            win = perm[w0:w0 + self.window]
            win.sort(key=lambda i: self.offsets[i])
            yield from win


def offsets_for_dataset(ds) -> list[int]:
    """Per-index first-pack-offset for a dataset whose keys are (speaker, stem).

    Falls back to index order (no locality gain) when the dataset is not pack-backed.
    """
    keys = getattr(ds, "keys", None)
    if not keys:
        return list(range(len(ds)))
    try:
        from ..io.pack_read import get_reader, packed_available
        ddir = getattr(ds, "dataset_dir", None)
        if ddir is None or not packed_available(ddir):
            return list(range(len(keys)))
        r = get_reader(ddir)
        offs = []
        for k in keys:
            spk, fn = k if isinstance(k, (tuple, list)) else (None, k)
            stem = str(fn).rsplit(".", 1)[0]
            off = None
            for feat in ("audio44k/pcm16", "audio44k/flac"):
                try:
                    row = r.lookup(feat, spk, stem)
                except Exception:
                    row = None
                if row is not None:
                    off = int(row[0])
                    break
            offs.append(off if off is not None else 0)
        return offs
    except Exception:
        return list(range(len(keys)))
