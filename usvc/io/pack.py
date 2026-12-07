"""Packed single-container dataset storage (HDD-friendly).

Layout per dataset directory:
    pack.bin    — one big append-ordered data file: each (feature, clip) is one
                  contiguous compressed block, stored sequentially in
                  preprocessing order. Random clip access = ONE disk seek +
                  one sequential read (vs 5+ small-file opens on scattered fs).
    pack.idx    — sqlite index: block (feature, speaker, stem) -> (offset, len).
                  Written in batched transactions; readers use point lookups.
    pack.meta   — json: schema, sr/hop, codec table per feature hash.

Audio staging is packed too: feature tag "audio44k" / "audio16k" hold per-clip
FLAC frames (16-bit PCM, lossless for PCM16 input), eliminating the
23k x N small-file disaster of wav staging entirely (init no longer writes
any small files).

Readers get tensors as fp32 torch CPU tensors, bit-identical to what the
codec contract guarantees (see usvc/features/pack_codec.py).
"""
from __future__ import annotations

import json
import mmap
import os
import sqlite3
import struct
import threading
from pathlib import Path

import torch

from ..features.pack_codec import decode_block, encode_tensor

MAGIC = b"USVCPACK"
SCHEMA = 1


def _available_ram_bytes():
    """Best-effort MemAvailable from /proc/meminfo (Linux); 0 when unknown."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return 0


def _idx_connect(path: Path, *, write=False) -> sqlite3.Connection:
    # check_same_thread=False: the connection is used exclusively from the single
    # writer thread in packed_engine (no concurrent access), but it is created
    # on the caller thread — sqlite's default thread check would reject that.
    conn = sqlite3.connect(str(path), timeout=30, check_same_thread=False)
    if write:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
    return conn


class PackWriter:
    """Append-ordered block writer. compress_fn(tag, tensor) -> (codec, payload)
    is supplied by the caller (engine); index rows are batched per commit."""

    def __init__(self, dataset_dir, meta_extra=None):
        self.dir = Path(dataset_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.bin_path = self.dir / "pack.bin"
        self.bin_fd = os.open(str(self.bin_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        if os.path.getsize(self.bin_path) == 0:
            os.write(self.bin_fd, MAGIC + struct.pack("<I", SCHEMA))
        self.idx = _idx_connect(self.dir / "pack.idx", write=True)
        self.idx.execute(
            "CREATE TABLE IF NOT EXISTS blocks("
            " feature TEXT, speaker TEXT, stem TEXT, offset INTEGER, length INTEGER,"
            " codec TEXT, shape TEXT, nframes INTEGER,"
            " PRIMARY KEY(feature, speaker, stem)) WITHOUT ROWID")
        self.idx.execute("CREATE INDEX IF NOT EXISTS idx_feat ON blocks(feature)")
        self._pending = 0
        self._lock = threading.Lock()
        self._accepted = 0  # blocks submitted (written + queued) — for progress %, not correctness
        # meta
        mpath = self.dir / "pack.meta"
        base = {}
        if mpath.is_file():
            base = json.loads(mpath.read_text())
        base.update({"schema": SCHEMA})
        if meta_extra:
            base.setdefault("dataset", {}).update(meta_extra)
        mpath.write_text(json.dumps(base, indent=1))

    def write_block(self, feature, speaker, stem, codec, payload, shape, nframes) -> None:
        data = payload if isinstance(payload, (bytes, memoryview)) else bytes(payload)
        self._accepted += 1
        total = len(data)
        with self._lock:
            off = os.lseek(self.bin_fd, 0, os.SEEK_END)
            view = memoryview(data)
            written = 0
            while written < total:  # robust partial-write loop
                written += os.write(self.bin_fd, view[written:])
            self.idx.execute(
                "INSERT OR REPLACE INTO blocks VALUES(?,?,?,?,?,?,?,?)",
                (feature, speaker, stem, off, total, codec, json.dumps(list(shape)), nframes))
            self._pending += 1
            if self._pending >= 4000:
                self.idx.commit()
                self._pending = 0

    def write_raw_block(self, block) -> None:
        """Pre-encoded block (feature, speaker, stem, codec, payload, shape, nframes).
        Lets a producer thread run codecs + zstd off the writer's critical path."""
        self.write_block(*block)

    def has_block(self, feature, speaker, stem) -> bool:
        cur = self.idx.execute(
            "SELECT 1 FROM blocks WHERE feature=? AND speaker=? AND stem=? LIMIT 1",
            (feature, speaker, stem))
        return cur.fetchone() is not None

    def count(self, feature) -> int:
        cur = self.idx.execute("SELECT COUNT(*) FROM blocks WHERE feature=?", (feature,))
        return int(cur.fetchone()[0])

    def close(self) -> None:
        self.idx.commit()
        self.idx.close()
        os.close(self.bin_fd)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class PackReader:
    """Random-access reader: pread the exact block, decode in caller thread.
    A small per-process LRU tensor cache smooths DataLoader worker repeats."""

    def __init__(self, dataset_dir, cache_entries=256):
        self.dir = Path(dataset_dir)
        if not (self.dir / "pack.idx").is_file():
            raise FileNotFoundError(f"no packed dataset at {self.dir}")
        self.bin_fd = os.open(str(self.dir / "pack.bin"), os.O_RDONLY)
        # Phase-4-R12: when the pack fits comfortably in available RAM, memory-map it
        # so reads come from the page cache instead of per-access pread syscalls.
        # Measured motivation: DataLoader p50 ~24ms but p90 ~298ms / max ~356ms —
        # the tail is cold random disk reads. Packs too large for RAM keep the
        # streaming pread path unchanged (hundreds-of-hours datasets still work).
        self._mmap = None
        if os.environ.get("USVC_PACK_MMAP", "auto") != "0":
            try:
                bin_size = os.fstat(self.bin_fd).st_size
                avail = _available_ram_bytes()
                if avail and bin_size <= avail * float(os.environ.get("USVC_PACK_MMAP_FRAC", "0.60")):
                    self._mmap = mmap.mmap(self.bin_fd, bin_size, access=mmap.ACCESS_READ)
            except Exception:
                self._mmap = None
        self.idx = sqlite3.connect(str(self.dir / "pack.idx"), check_same_thread=False)
        self.idx.execute("PRAGMA query_only=ON")
        self.meta = json.loads((self.dir / "pack.meta").read_text()) if (self.dir / "pack.meta").is_file() else {}
        self._cache: dict = {}
        self._order: list = []
        self._cache_entries = cache_entries
        self._lock = threading.Lock()
        # feature -> count cache
        self._counts: dict = {}

    def lookup(self, feature, speaker, stem):
        cur = self.idx.execute(
            "SELECT offset, length, codec, shape, nframes FROM blocks WHERE feature=? AND speaker=? AND stem=?",
            (feature, speaker, stem))
        return cur.fetchone()

    def exists(self, feature, speaker, stem) -> bool:
        cur = self.idx.execute(
            "SELECT 1 FROM blocks WHERE feature=? AND speaker=? AND stem=? LIMIT 1",
            (feature, speaker, stem))
        return cur.fetchone() is not None

    def count(self, feature) -> int:
        if feature not in self._counts:
            cur = self.idx.execute("SELECT COUNT(*) FROM blocks WHERE feature=?", (feature,))
            self._counts[feature] = int(cur.fetchone()[0])
        return self._counts[feature]

    def read(self, feature, speaker, stem):
        """-> torch fp32 CPU tensor (or raw bytes for blob codecs)."""
        key = (feature, speaker, stem)
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        row = self.lookup(feature, speaker, stem)
        if row is None:
            raise KeyError(f"block not in pack: {key}")
        off, length, codec, shape_json, _nf = row
        buf = self._mmap[off:off + length] if self._mmap is not None else os.pread(self.bin_fd, length, off)
        val = decode_block(codec, buf, json.loads(shape_json))
        with self._lock:
            self._cache[key] = val
            self._order.append(key)
            if len(self._order) > self._cache_entries:
                old = self._order.pop(0)
                self._cache.pop(old, None)
        return val

    def prewarm(self, chunk_mb: int = 64, background: bool = True):
        """Fault the mapped pack into the page cache.

        Measured motivation: with the pack mmapped, DataLoader p50 is ~16ms but p90
        hits ~226ms — the tail is page-cache misses turning into disk reads. Faulting
        sequentially (instead of per-access random faults) turns those into one
        linear read, so the tail collapses. Streaming (non-mmap) packs are untouched.
        """
        if self._mmap is None:
            return 0
        size = len(self._mmap)
        chunk = max(1, chunk_mb) * 1024 * 1024

        def _fault():
            for off in range(0, size, chunk):
                self._mmap[off:off + chunk]

        if background:
            t = threading.Thread(target=_fault, name="pack-prewarm", daemon=True)
            t.start()
            self._prewarm_thread = t
        else:
            _fault()
        return size

    def read_many(self, feature, keys):
        """keys: list[(speaker, stem)] — sorted-by-offset batch pread; HDD-friendly
        even for random input order because reads within a worker batch get
        coalesced to ascending disk positions."""
        rows = []
        for speaker, stem in keys:
            row = self.lookup(feature, speaker, stem)
            rows.append((row, speaker, stem))
        rows.sort(key=lambda r: r[0][0] if r[0] else 0)
        out = {}
        for row, speaker, stem in rows:
            if row is None:
                continue
            off, length, codec, shape_json, _nf = row
            buf = self._mmap[off:off + length] if self._mmap is not None else os.pread(self.bin_fd, length, off)
            out[(speaker, stem)] = decode_block(codec, buf, json.loads(shape_json))
        return out

    def close(self):
        try:
            os.close(self.bin_fd)
        except OSError:
            pass
        self.idx.close()


def write_tensor_block(writer: PackWriter, feature, speaker, stem, tensor) -> None:
    """convenience: encode + write a torch tensor through the codec table."""
    codec, payload, shape, nframes = encode_tensor(feature, tensor)
    writer.write_block(feature, speaker, stem, codec, payload, shape, nframes)


def pack_is_complete(dataset_dir, feature, expected_count) -> bool:
    idx = Path(dataset_dir) / "pack.idx"
    if not idx.is_file():
        return False
    conn = sqlite3.connect(str(idx), timeout=30)
    try:
        cur = conn.execute("SELECT COUNT(*) FROM blocks WHERE feature=?", (feature,))
        return int(cur.fetchone()[0]) >= expected_count
    except sqlite3.Error:
        return False
    finally:
        conn.close()
