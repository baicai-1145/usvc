"""Persistent CPU inference worker pool (Phase CPU-v3 Round 2, item 2).

Problem this solves: the chunk-parallel vocoder had to spawn a process pool per call
(~5-10 s torch re-import per worker), so it only paid off for very long audio. The same
spawn tax blocks batch conversion of many files entirely.

Design: a warm, long-lived pool of N worker processes, each holding ONE engine
(features + backend + vocoder) for a single topology ``(procs, threads)``.
- ``map_files``: split the file list across ``procs`` workers; each worker converts its
  share serially with its own engine (linear scaling on multi-file batches, no cold start
  after the first call).
- ``convert_one_chunked``: for a single long file, split the whole pipeline's work
  identically — but note the backend samplers are stateful per utterance, so chunking the
  full chain stays a per-backend opt-in (the vocoder path in ``_cpu_chunk`` covers the
  dominant conv stack).

Every worker pins ``torch.set_num_threads(threads)``; the parent keeps 1 thread so it never
competes with the workers for physical cores.

spawn, never fork: forking after torch's OpenMP pool is initialised deadlocks the workers
(reproduced — all workers stuck at 0% CPU).
"""
from __future__ import annotations

import multiprocessing as mp
from pathlib import Path

_W = {}


def _init_engine_worker(cfg_path: str, ckpt: str | None, device: str, threads: int,
                        half: bool = False, opts: dict | None = None):
    import os

    # OpenVINO inside multiple worker processes corrupts the glibc heap on some
    # platforms (EPYC 7532 / openvino 2026.5: "double free or corruption (out)" in
    # every batch run, while single-process OV is stable and fast). Workers therefore
    # default to the torch encoder path; set USVC_CPU_POOL_OV=1 on platforms where
    # multi-process OV is proven stable to re-enable it.
    if os.environ.get("USVC_CPU_POOL_OV") != "1":
        os.environ.setdefault("USVC_CPU_NO_OV", "1")

    import torch
    torch.set_num_threads(max(1, int(threads)))
    # optional NUMA-aware core pinning (USVC_CPU_POOL_AFFINITY=1): each worker takes a
    # contiguous slice of the machine in NUMA-node order. For procs == n_nodes on an
    # 8x8 EPYC topology this puts exactly one worker inside each NUMA node, which keeps
    # the engine's GEMM/conv threads on-node instead of straddling the interconnect.
    if os.environ.get("USVC_CPU_POOL_AFFINITY"):
        try:
            import re
            m = re.search(r"(\d+)$", mp.current_process().name or "")
            n_workers_probe = int(os.environ.get("USVC_CPU_POOL_PROCS", "") or 1)
            idx = ((int(m.group(1)) - 1) % max(1, n_workers_probe)) if m else 0
            from ..data._cpu import numa_node_cpus
            logical = os.cpu_count() or 1
            flat = [c for node in (numa_node_cpus() or [list(range(logical))]) for c in node]
            n_workers = int(os.environ.get("USVC_CPU_POOL_PROCS", "") or 1)
            width = max(1, len(flat) // max(1, n_workers))
            start = min(idx * width, len(flat) - width)
            os.sched_setaffinity(0, set(flat[start:start + width]))
        except (OSError, AttributeError):
            pass
    from usvc.infer.engine import InferenceEngine
    eng = InferenceEngine(Path(cfg_path), Path(ckpt) if ckpt else None, device=device,
                          half=half)
    if opts:
        eng.cfg.backend_opts = {**(eng.cfg.backend_opts or {}), **opts}
    _W["engine"] = eng
    _W["cfg"] = str(cfg_path)


def _job_convert(job):
    """Worker: use convert_file (not convert) so the full CLI kwarg set (resample_sr,
    loudness restore, retrieval index, ...) passes through unchanged."""
    eng = _W["engine"]
    path, out_path, kwargs = job
    eng.convert_file(str(path), str(out_path), **kwargs)
    return str(out_path)


def _job_frames(job):
    eng = _W["engine"]
    path, kwargs = job
    return int(eng.convert(str(path), **kwargs).shape[-1])


_POOLS: dict = {}


def get_pool(procs: int, threads: int, cfg_path, ckpt_path, device="cpu", half=False,
             opts=None):
    key = (int(procs), int(threads), str(cfg_path), str(ckpt_path), device)
    pool = _POOLS.get(key)
    if pool is not None:
        return pool
    ctx = mp.get_context("spawn")
    import os as _os
    _os.environ["USVC_CPU_POOL_PROCS"] = str(int(procs))  # inherited by spawn children
    pool = ctx.Pool(int(procs), initializer=_init_engine_worker,
                    initargs=(str(cfg_path), str(ckpt_path) if ckpt_path else None,
                              device, int(threads), half, opts))
    _POOLS[key] = pool
    return pool


def warmup(procs: int, threads: int, cfg_path, ckpt_path, device="cpu", half=False,
           opts=None):
    """Create the pool now so the first real conversion has no cold start."""
    pool = get_pool(procs, threads, cfg_path, ckpt_path, device, half, opts)
    pool.map(_noop, range(int(procs)))
    return pool


def _noop(_i):
    return _W["engine"].sr


def map_files(files, out_dir, *, procs: int, threads: int, cfg_path, ckpt_path,
              device="cpu", half=False, opts=None, kwargs=None):
    """Convert many files in parallel: one engine per worker, files split evenly.

    Returns the list of written wav paths (input order preserved).
    """
    kwargs = kwargs or {}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pool = get_pool(procs, threads, cfg_path, ckpt_path, device, half, opts)
    jobs = [(Path(f), out_dir / (Path(f).stem + ".wav"), kwargs) for f in files]
    return pool.map(_job_convert, jobs)


def shutdown():
    for p in list(_POOLS.values()):
        try:
            p.terminate()
            p.join(timeout=2)
        except Exception:
            pass
    _POOLS.clear()
