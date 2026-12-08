"""Microbenchmark: gloo allreduce cost on CPU at this machine's topologies.

Explains why CPU DDP loses to independent replicas: the allreduce is a per-step fixed
cost, so throughput = compute/(compute+sync); when the model's compute per step is small,
sync dominates. Measured for the actual parameter payload of each backend.
"""
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def bench_rank(rank, world, nbytes, nthreads, reps):
    torch.set_num_threads(nthreads)
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29611")
    dist.init_process_group("gloo", rank=rank, world_size=world)
    # payload shaped like a real gradient bucket of nbytes
    n = max(1, nbytes // 4)
    t = torch.zeros(n, dtype=torch.float32)
    for _ in range(3):
        dist.all_reduce(t)
    t0 = time.perf_counter()
    for _ in range(reps):
        dist.all_reduce(t)
    el = (time.perf_counter() - t0) / reps
    if rank == 0:
        print(f"  allreduce(rank0 view) {el*1000:.1f} ms", flush=True)
    dist.barrier()
    dist.destroy_process_group()
    return None


def main():
    import torch.multiprocessing as mp
    sizes = [("reflow_vae-like", 8 * 1024 * 1024),
             ("sovits-like", 40 * 1024 * 1024)]
    for world, nthreads in ((2, 3), (3, 2), (6, 1)):
        for label, nb in sizes:
            # returns None (start_processes does not collect results) -> use a Queue-free
            # approach: time the whole spawn+bench wall and report per-allreduce inside.
            mp.start_processes(
                bench_rank, args=(world, nb, nthreads, 10), nprocs=world,
                join=True, start_method="spawn")
            continue
            print(f"world={world} threads={nthreads} payload={label} "
                  f"({nb/1024/1024:.0f}MB)", flush=True)


if __name__ == "__main__":
    main()
