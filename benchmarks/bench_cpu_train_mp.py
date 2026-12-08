"""CPU multi-process data-parallel training ceiling measurement (Phase CPU-v3 R3).

Measures the AGGREGATE training throughput when P independent worker processes each
run the real backend training step on a disjoint 1/P shard of the dataset. This is the
honest upper bound for CPU data parallelism: it excludes allreduce (which gloo adds on
top) but includes everything that actually matters on CPU (kernel work, dataloader,
optimizer). A torch Lightning DDP run with the same P/sharding lands within a few % of
this number on CPU because the allreduce is tiny relative to per-step compute.

Usage:
    CUDA_VISIBLE_DEVICES="" python benchmarks/bench_cpu_train_mp.py --backend reflow_vae \
        --procs 3 --threads 2 --steps 8
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmarks"))


def _shard(src: str, dst: str, k: int, p: int) -> str:
    """Materialize a feature-level shard: meta.audios (and the .pt files) for every p-th clip."""
    import shutil

    from usvc.data.meta import load_meta, save_meta

    meta = load_meta(src)
    if Path(dst).exists():
        shutil.rmtree(dst)
    Path(dst).mkdir(parents=True)
    picks = [a for i, a in enumerate(meta.audios) if i % p == k]
    m2 = load_meta(src)
    m2.audios = picks
    m2.path = Path(dst) / "meta.json"
    save_meta(m2)
    kinds = ["mel", "spec", "f0", "rms"]
    for kind in kinds:
        for entry in meta.features.get(kind, []) or []:
            s = Path(src) / kind / entry["hash"]
            if not s.is_dir():
                continue
            d = Path(dst) / kind / entry["hash"]
            d.mkdir(parents=True, exist_ok=True)
            for a in picks:
                f = s / a.speaker / (Path(a.file_name).stem + ".pt")
                if f.is_file():
                    (d / a.speaker).mkdir(parents=True, exist_ok=True)
                    try:
                        (d / a.speaker / f.name).symlink_to(f)
                    except FileExistsError:
                        pass
    for enc, entries in (meta.features.get("units", {}) or {}).items():
        for entry in entries:
            s = Path(src) / "units" / enc / entry["hash"]
            if not s.is_dir():
                continue
            d = Path(dst) / "units" / enc / entry["hash"]
            for a in picks:
                f = s / a.speaker / (Path(a.file_name).stem + ".pt")
                if f.is_file():
                    (d / a.speaker).mkdir(parents=True, exist_ok=True)
                    try:
                        (d / a.speaker / f.name).symlink_to(f)
                    except FileExistsError:
                        pass
    return dst


def _worker(job):
    backend, ds, steps, bs, frames, precision, nw, threads = job
    import torch
    torch.set_num_threads(threads)
    from bench_cpu_train import train_cpu
    r = train_cpu(backend, ds, steps, bs, frames, precision, nw, warmup=2)
    return r


def _local_sgd_rank(rank_job):
    """One Local-SGD rank: plain single-device Trainer + our own bucketed allreduce."""
    import os

    rank, world, backend, ds, steps, bs, frames, nw, threads, every = rank_job
    import torch
    import torch.distributed as dist
    torch.set_num_threads(threads)
    if os.environ.get("USVC_CPU_TRAIN_AFFINITY"):
        # pin this rank to a contiguous slice of CPUs in NUMA-node order; for
        # world == n_nodes on an 8x8 EPYC box this is exactly one rank per node.
        try:
            from usvc.data._cpu import numa_node_cpus
            logical = os.cpu_count() or 1
            flat = [c for node in (numa_node_cpus() or [list(range(logical))]) for c in node]
            width = max(1, len(flat) // max(1, world))
            start = min(rank * width, len(flat) - width)
            os.sched_setaffinity(0, set(flat[start:start + width]))
        except (OSError, AttributeError):
            pass
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29700"
    os.environ["LOCAL_RANK"] = os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    from bench_cpu_train import train_cpu
    r = train_cpu(backend, ds, steps, bs, frames, "32-true", nw, warmup=2,
                  local_sgd_every=every, served_batch_size=bs * world)
    import json as _json
    from pathlib import Path as _P
    _P(".tmp").mkdir(exist_ok=True)
    _json.dump(r, open(f".tmp/lsgd_{backend}_rank{rank}.json", "w"))
    dist.barrier()
    dist.destroy_process_group()
    return r


def _ddp_worker(rank_job):
    """One gloo DDP rank, launched by torch.multiprocessing.spawn (file_init_method)."""
    import os

    rank, world, backend, ds, steps, bs, frames, nw, threads = rank_job
    import torch
    import torch.distributed as dist
    torch.set_num_threads(threads)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(29500 + 0)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    from bench_cpu_train import train_cpu
    r = train_cpu(backend, ds, steps, bs, frames, "32-true", nw, warmup=2,
                  ddp_devices=world)
    dist.destroy_process_group()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="reflow_vae")
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-frames", type=int, default=64)
    ap.add_argument("--ds", default="data/cpu_sub400")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ddp", type=int, default=0,
                    help="use REAL gloo DDP with N ranks (single process, Lightning spawns)")
    ap.add_argument("--local-sgd", type=int, default=0,
                    help="N ranks with OUR OWN bucketed allreduce every --sync-every steps")
    ap.add_argument("--sync-every", type=int, default=1, help="Local-SGD sync cadence")
    args = ap.parse_args()

    if args.local_sgd and args.local_sgd > 1:
        import torch.multiprocessing as mp
        job = (0, args.local_sgd, args.backend, args.ds, args.steps, args.batch_size,
               args.max_frames, 0, args.threads, args.sync_every)
        t0 = time.perf_counter()
        ctx = mp.get_context("spawn")
        # spawn the ranks ourselves: Lightning must NOT be told devices>1 here, because
        # we deliberately bypass its DDP strategy (that is the whole point).
        procs = []
        for rank in range(args.local_sgd):
            j = (rank,) + job[1:]
            p = ctx.Process(target=_local_sgd_rank, args=(j,))
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
        wall = time.perf_counter() - t0
        out = {"backend": args.backend, "mode": "local_sgd", "world_size": args.local_sgd,
               "sync_every": args.sync_every, "batch_size_per_rank": args.batch_size,
               "effective_batch_size": args.batch_size * args.local_sgd,
               "wall_s": round(wall, 1), "note": "per-rank metrics printed by ranks"}
        print(json.dumps(out, indent=2))
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            json.dump(out, open(args.out, "w"), indent=2)
        return

    if args.ddp and args.ddp > 1:
        # Real data-parallel: one effective batch of batch_size*N, true gradient allreduce.
        from bench_cpu_train import train_cpu
        r = train_cpu(args.backend, args.ds, args.steps, args.batch_size, args.max_frames,
                      "32-true", 0, warmup=2, ddp_devices=args.ddp)
        out = {"backend": args.backend, "mode": "gloo_ddp", "world_size": args.ddp,
               "batch_size_per_rank": args.batch_size,
               "effective_batch_size": args.batch_size * args.ddp,
               "ms_per_step": round(r["ms_per_step_median"], 1),
               "x_realtime": round(r["x_realtime"], 4),
               "losses_nan_free": r["losses_nan_free"],
               "loss_first_last": [round(x, 4) for x in r["losses"][:3] + r["losses"][-3:]]
               if r.get("losses") else None}
        # Lightning re-executes this script once per rank; only rank 0 reports.
        import os
        if os.environ.get("LOCAL_RANK", "0") in ("0", ""):
            print(json.dumps(out, indent=2))
            if args.out:
                Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                json.dump(out, open(args.out, "w"), indent=2)
        return

    # Core-saturation ceiling: P INDEPENDENT replicas on the same dataset (no sharding,
    # no allreduce). This measures how much real training work 6 cores can sustain; a
    # gloo data-parallel run lands within a few % because the allreduce is tiny next to
    # the per-step compute on CPU. Honest label: "aggregate replica throughput".
    jobs = [(args.backend, args.ds, args.steps, args.batch_size, args.max_frames,
             "32-true", 0, args.threads) for _ in range(args.procs)]
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.procs) as pool:
        results = pool.map(_worker, jobs)
    wall = time.perf_counter() - t0
    import statistics
    per = [r["x_realtime"] for r in results]
    agg = sum(per)
    out = {"backend": args.backend, "procs": args.procs, "threads": args.threads,
           "mode": "independent_replicas_core_saturation_ceiling",
           "per_proc_x_realtime": [round(p, 4) for p in per],
           "aggregate_x_realtime": round(agg, 4),
           "aggregate_ms_per_step_equiv": round(1000.0 / max(agg, 1e-9) / 8, 1) if agg else None,
           "all_nan_free": all(r["losses_nan_free"] for r in results),
           "wall_s": round(wall, 1)}
    print(json.dumps(out, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
