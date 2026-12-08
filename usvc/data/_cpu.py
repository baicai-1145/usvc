"""纯 CPU 预处理线程预算与 GIL 纪律(Phase-CPU R1)。

背景(实测,400 clips / 0.56 音频小时, Xeon Gold 6248 6c12t AVX-512):

- 旧 CPU 路径把所有 feature 交给 ``ThreadPoolExecutor(max_workers=4)`` 并行加载 +
  主线程做模型 forward。soundfile 在 C 循环里释放 GIL,但 **torch 的每一层卷积/
  注意力都会先释放、再重新抢 GIL 回主线程**——于是 4 个 loader 线程和主线程对
  GIL 反复抢占,模型 forward 被拖慢;同时 torch intra-op 线程数 = 6,而
  进程里跑着 5 个活跃 python 线程,OpenMP 池被超额订阅。
  实测结果:units(contentvec) 203.6s / f0(fcpe) 132s,合起来占 690s 的 77%。

- 修复:模型 forward 全程在**一把进程级锁**里跑(torch 内部线程池满血、
  没有 GIL 抢答),文件 I/O(读 wav / torch.save)与 numpy 索引留在锁外,
  仍由 loader 线程重叠。torch intra-op 线程数按"活跃 python 线程数"降到
  物理核数,避免 OMP 超额订阅。

设计红线:只用环境变量 + torch API,零 torch.compile,Windows 纯 CPU 兼容。
"""
from __future__ import annotations

import contextlib
import os
import threading

__all__ = [
    "is_cuda_device",
    "cuda_available",
    "extractor_device",
    "cpu_inference_lock",
    "cpu_thread_budget",
    "cpu_inference_mode",
    "cl_readonly_ok",
]

# 进程级推理锁:CPU 上的模型 forward 串行(见模块 docstring)。
_CPU_LOCK = threading.RLock()


def is_cuda_device(device) -> bool:
    """device 字符串/对象是否落在 CUDA 上(``cuda`` / ``cuda:0`` / cuda device)。"""
    if device is None:
        return False
    return str(device).split(":", 1)[0] == "cuda"


def cuda_available() -> bool:
    """torch 是否真的能用 CUDA(``CUDA_VISIBLE_DEVICES=""`` 时恒为 False)。"""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


@contextlib.contextmanager
def cpu_inference_lock(device):
    """CPU 上串行化模型 forward;CUDA 上是零成本的 nullcontext(GPU 路径逐字节不变)。"""
    if is_cuda_device(device):
        yield
        return
    with _CPU_LOCK:
        yield


def cpu_thread_budget(active_python_threads: int = 1) -> int:
    """给 CPU 工作进程算一个不超额订阅的 torch intra-op 线程数。

    规则:``物理核数 // 活跃 python 线程数``(至少 1),不超过 6 个上限。
    ``OMP_NUM_THREADS`` / ``USVC_CPU_THREADS`` 显式设置时优先(用户可覆盖)。
    """
    env = os.environ.get("USVC_CPU_THREADS")
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    env = os.environ.get("OMP_NUM_THREADS")
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    phys = _physical_cores()
    return max(1, min(phys // max(1, int(active_python_threads)), 6))


def _physical_cores() -> int:
    try:
        import torch

        return int(torch.get_num_threads())  # 已由 torch 按物理核数初始化
    except Exception:
        return os.cpu_count() or 1


def extractor_device(extractor, default="cpu"):
    """取 extractor 的 device。各 extractor 字段名不统一:RMS/F0/Units 用 ``device``,
    Mel/Spec 用 ``_device``(老接口)。缺失时回退 ``default``。"""
    d = getattr(extractor, "device", None)
    if d is None:
        d = getattr(extractor, "_device", None)
    return default if d is None else d


@contextlib.contextmanager
def cpu_inference_mode(extractor):
    """extractor 跑在 CPU 上时套 ``torch.inference_mode``。

    理由:推理期把 autograd 元数据整体关掉,卷积/矩阵乘走更短的 dispatch。
    CUDA 上不切——为了**逐字节保持 GPU 路径**。

    ``inference_mode`` 产出的 tensor 是 inference tensor,不能参与 autograd;
    写盘前 ``_dump`` 会 ``.clone()``,所以安全。
    """
    import torch

    if is_cuda_device(extractor_device(extractor)):
        yield
        return
    with torch.inference_mode():
        yield


def cl_readonly_ok() -> bool:
    """channels_last 只读推理开关(``USVC_CPU_NO_CL=1`` 可关,便于 A/B)。

    纯 CPU 上 channels_last(NHWC) 让 oneDNN 走 ``conv2d`` 的 NHWC 快路径,
    实测 conv1d 19.45ms -> 13.77ms(1.41x)。仅推理(冻结权重)安全:训练时
    权重更新与 NHWC 无关,但 CL 输入布局会让 autograd 多插 transpose,故只在
    推理路径启用。
    """
    return os.environ.get("USVC_CPU_NO_CL", "") == ""


def numa_node_cpus() -> list[list[int]]:
    """Per-NUMA-node CPU id lists from sysfs (empty list when sysfs is absent).

    Linux-only (``/sys/devices/system/node/node*/cpulist``); on macOS/Windows or
    single-node machines this returns ``[]`` or one entry, both meaning "no pinning
    benefit" to callers.
    """
    import glob as _glob

    nodes = []
    for cpulist in sorted(_glob.glob("/sys/devices/system/node/node[0-9]*/cpulist"),
                          key=lambda p: int(p.split("node")[-1].split("/")[0])):
        try:
            cpus = []
            for part in open(cpulist).read().strip().split(","):
                if "-" in part:
                    a, b = part.split("-", 1)
                    cpus.extend(range(int(a), int(b) + 1))
                elif part.strip():
                    cpus.append(int(part))
            if cpus:
                nodes.append(sorted(cpus))
        except OSError:
            pass
    return nodes


def worker_threads(kind: str = "units") -> int:
    """Per-worker torch intra-op thread budget for the preprocess fan-out.

    Split by kind because the memory/parallelism tradeoff differs: units workers hold
    ~1.5-2.5 GB RSS each (contentvec activations), so few-procs x many-threads is the
    only RAM-safe way to use 64 cores; f0 workers hold ~400-600 MB and can afford more
    processes. ``USVC_CPU_PP_UNITS_THREADS`` / ``USVC_CPU_PP_F0_THREADS`` override per
    kind; ``USVC_CPU_PP_THREADS`` overrides both; default 1 reproduces the Xeon layout.
    """
    import os

    env = os.environ.get(f"USVC_CPU_PP_{kind.upper()}_THREADS") or \
        os.environ.get("USVC_CPU_PP_THREADS")
    if env:
        return max(1, int(env))
    return default_pp_threads(kind)


def _pp_worker_setup(job_index: int, total_jobs: int, kind: str = "units") -> None:
    """Per-worker thread budget + optional core affinity for the preprocess fan-out.

    Why this exists (EPYC 7532 / Zen2 evidence): contentvec+conformer are GEMM/conv
    bound and scale ~linearly inside ONE 8-core NUMA node (t8 ≈ 6.5x t1), while many
    1-thread processes are RAM-capped (a contentvec worker holds ~1.0-1.7 GB RSS) and
    can never reach core saturation on a 64-core box with 15 GiB RAM. The right shape
    there is FEW processes x MANY threads, each pinned inside its own NUMA node.

    Env knobs:
      ``USVC_CPU_PP_THREADS``  torch intra-op threads per worker (default 1 = the
                               Xeon-tuned legacy behaviour).
      ``USVC_CPU_PP_AFFINITY`` when non-empty, pin this worker to a contiguous slice
                               of the machine's CPUs (in NUMA-node order) sized
                               ``logical_cpus // total_jobs`` — for ``procs == n_nodes``
                               on an 8x8 topology this lands exactly one worker per
                               NUMA node. No-op on single-node machines.
    """
    import os

    import torch

    nt = worker_threads(kind)
    torch.set_num_threads(max(1, nt))
    affinity = os.environ.get("USVC_CPU_PP_AFFINITY")
    if affinity is None or affinity == "":
        # default ON for the many-core NUMA class: pinning is a measured +19% there
        # (EPYC 7532: 18.47 vs 15.57 x-realtime) and a no-op on single-node machines.
        phys = physical_cores()
        affinity = "1" if (len(numa_node_cpus()) >= 2 and phys >= 16) else ""
    if not affinity or affinity == "0":
        return
    try:
        logical = os.cpu_count() or 1
        nodes = numa_node_cpus() or [list(range(logical))]
        flat = [c for node in nodes for c in node]
        # width follows the worker's actual thread count when that fits the share of
        # cores it owns — 8t workers should be pinned inside ONE 8-core node even when
        # the job count only claims half a node; oversubscribed jobs keep the fair share.
        share = max(1, len(flat) // max(1, total_jobs))
        width = min(nt, share) if nt < share else share
        # node-aligned slicing: never let a worker straddle a NUMA boundary when its
        # slice would fit inside a node. Workers are dealt round-robin across nodes in
        # order, each taking `width` cores clipped to its node's remaining capacity.
        # EPYC 8x8 examples: 4 workers -> nodes 0,2,4,6 (8 cores each); 6 workers ->
        # nodes 0,1,2,3,4,5; 8 workers -> one per node.
        if len(nodes) > 1:
            per_node = len(nodes[0])
            uniform = len(set(len(n) for n in nodes)) == 1
            if uniform and width <= per_node:
                # goal: worker j of N lands on node (j * n_nodes // N), taking
                # `width` cores inside it; when a node must host several workers
                # (N > n_nodes), they pack side by side without overlap.
                n_nodes = len(nodes)
                ni = min(n_nodes - 1, round(job_index * (n_nodes - 1) / max(1, total_jobs - 1))) if total_jobs <= n_nodes else \
                     min(n_nodes - 1, job_index * n_nodes // total_jobs)
                hosts = total_jobs // n_nodes + (1 if job_index < total_jobs % n_nodes else 0)
                if hosts <= 1:
                    w = min(width, per_node)
                    os.sched_setaffinity(0, set(nodes[ni][:w]))
                    return
                per_worker = max(1, per_node // hosts)
                w = min(width, per_worker)
                # index of this worker among those sharing its node
                same_node = [j for j in range(total_jobs)
                             if min(n_nodes - 1, j * n_nodes // total_jobs) == ni]
                pos = same_node.index(job_index)
                os.sched_setaffinity(0, set(nodes[ni][pos * w:pos * w + w]))
                return
        start = min(job_index * width, len(flat) - width)
        os.sched_setaffinity(0, set(flat[start:start + width]))
    except (OSError, AttributeError):
        pass


def preprocess_pool(procs: int):
    """ProcessPoolExecutor for the preprocess fan-out that cannot deadlock on torch.

    torch's CPU wheel links **libgomp** (GNU OpenMP), which has no fork handler: a plain
    ``fork`` after the OMP pool has started leaves the child's OMP threads waiting on a
    futex owned by a thread that does not exist -> workers stuck at 0% CPU forever
    (reproduced on EPYC 7532 with torch 2.15+cpu; the older Xeon builds linked Intel's
    libiomp5, which installs a fork handler, so plain fork happened to survive there).

    The fix that keeps startup cheap: **forkserver** with torch in ``set_forkserver_preload``.
    The forkserver process fork+imports torch ONCE before serving; every worker then forks
    from that server *with torch already in memory* and **without** the OMP thread pool
    (it is only created lazily on the first parallel op in the child). Workers start in
    ~1 s instead of ~5-10 s spawn re-import, and there is no inherited lock state at all.

    Fallback chain: forkserver+preload -> spawn (never plain fork when torch is loaded).
    """
    import multiprocessing as mp
    import os
    from concurrent.futures import ProcessPoolExecutor

    if os.environ.get("USVC_CPU_PP_FORCE_FORK"):
        return ProcessPoolExecutor(max_workers=procs)
    try:
        mp.set_forkserver_preload(["torch"])
        ctx = mp.get_context("forkserver")
        return ProcessPoolExecutor(max_workers=procs, mp_context=ctx)
    except Exception:
        ctx = mp.get_context("spawn")
        return ProcessPoolExecutor(max_workers=procs, mp_context=ctx)


def mem_total_mb() -> int:
    """MemTotal in MiB (Linux), or a large fallback where unavailable."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return 1 << 30


def mem_available_mb() -> int:
    """MemAvailable in MiB (Linux), or a large fallback where unavailable."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return 1 << 30


def physical_cores() -> int:
    """Physical core count (SMT siblings collapse to one core).

    /proc/cpuinfo lists (physical id, core id) per logical CPU on Linux; the distinct
    pair count is the physical core count. Falls back to ``os.cpu_count()`` when the
    file is unavailable (macOS/Windows), where it then over-counts SMT.
    """
    try:
        cores = set()
        phys = None
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("physical id"):
                    phys = line.split(":", 1)[1].strip()
                elif line.startswith("core id") and phys is not None:
                    cores.add((phys, line.split(":", 1)[1].strip()))
        if cores:
            return len(cores)
    except OSError:
        pass
    import os
    return max(1, (os.cpu_count() or 1))


def default_pp_procs() -> int:
    """Worker count for the preprocessing process fan-out.

    Two machine classes, two optima (all measured, 400 clips):
      * SMT/desktop class (Xeon 6248, 6c/12t): 1 thread per worker, count = 1.5x physical
        (uses free HT siblings) -> 11.19x realtime.
      * many-core/low-RAM NUMA class (EPYC 7532, 64c, 8x8 NUMA, 15 GiB): the Xeon formula
        would spawn 64+ workers x ~1.5-2.2 GB RSS = instant OOM/thrash (measured: 8
        workers collapse to 1.86x realtime at 12.8 GB peak). The optimum is few workers x
        many threads, one worker per NUMA node, RAM-capped:
            procs   = min(n_numa_nodes, available_mem / ~1.8GB-per-worker, physical/threads)
            threads = physical_cores_per_numa_node (8 on the EPYC)
    "many-core NUMA" is probed as: >= 2 NUMA nodes AND physical cores >= 16. Override with
    USVC_CPU_PP_PROCS / USVC_CPU_PP_UNITS_THREADS / USVC_CPU_PP_F0_THREADS.
    """
    import os
    phys = physical_cores()
    logical = os.cpu_count() or phys
    nodes = numa_node_cpus()
    if len(nodes) >= 2 and phys >= 16:
        # RAM, not cores, caps the worker count on this class: measured on EPYC 7532
        # (15 GiB total) a contentvec worker peaks at 1.7-3.5 GB RSS and 6 workers
        # thrash the box even though 64 cores sit idle. 4 GiB of TOTAL memory per
        # worker is the conservative budget (covers the peak, leaves headroom for the
        # parent + OS), with an additional hard cap of 4 workers: beyond that the
        # interconnect/NUMA returns diminish anyway (measured 6x8t slower than 4x8t).
        mem_cap = max(1, mem_total_mb() // 3500)
        return max(2, min(len(nodes), mem_cap, 4))
    return max(2, min(logical, int(round(phys * 1.5))))


def default_pp_units_bs() -> int:
    """Joint-pass batch cap for CPU preprocess workers.

    8 (the Xeon value) is correct when workers are 1-thread copies: batching amortises
    kernel-launch overhead and one worker is cheap. On the many-core/low-RAM class the
    workers run 8 threads each, where attention kernels already saturate the node; the
    batch only multiplies the O(n^2) attention activation memory (T=300+ frames ->
    hundreds of MB per batch) and decides whether the worker count survives RAM at all.
    Measured on EPYC 7532: bs2 and bs1 within noise on speed (18.47 vs 18.21 xRT) but
    bs4+ pushes peak RSS over 7-10 GB and collapses the machine. bs2 keeps headroom for
    the rare long clip.
    """
    import os
    env = os.environ.get("USVC_CPU_PP_UNITS_BS")
    if env:
        return max(1, int(env))
    phys = physical_cores()
    if len(numa_node_cpus()) >= 2 and phys >= 16:
        return 2
    return 8


def default_pp_threads(kind: str = "units") -> int:
    """Auto per-worker thread budget (see default_pp_procs for the machine classes)."""
    import os
    env = os.environ.get(f"USVC_CPU_PP_{kind.upper()}_THREADS") or os.environ.get("USVC_CPU_PP_THREADS")
    if env:
        return max(1, int(env))
    phys = physical_cores()
    nodes = numa_node_cpus()
    if len(nodes) >= 2 and phys >= 16:
        return max(1, phys // len(nodes))  # one worker fills exactly its NUMA node
    return 1


# ---- cross-generation BF16 detection (Phase CPU-v3 R13) ----
# Cascade Lake (this box) has AVX512-VNNI but NOT avx512_bf16/amx_bf16, and bf16 measured
# 2x SLOWER there (no hardware instruction -> emulation): conv2d nhwc bf16 21.78 ms vs
# fp32 13.77 ms. Newer Xeon (Cooper Lake+/Sapphire Rapids) and EPYC (Zen4+) DO have native
# bf16 (and AMX on SPR), where it is a real 2x-4x win. So the precision must be PROBED, not
# assumed: this box keeps fp32 passthrough, newer hardware unlocks bf16 automatically.
_ISA_FLAGS = {"cache": None}


def cpu_isa_flags() -> set:
    """Lowercased /proc/cpuinfo `flags`/`Features` set (empty when unavailable)."""
    if _ISA_FLAGS["cache"] is not None:
        return _ISA_FLAGS["cache"]
    flags = set()
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                low = line.lower()
                if low.startswith("flags") or low.startswith("features"):
                    flags = {x.lower() for x in line.split(":", 1)[1].split()}
                    break
    except OSError:
        pass
    _ISA_FLAGS["cache"] = flags
    return flags


def cpu_bf16_supported() -> bool:
    """True only on hardware with NATIVE bf16 (avx512_bf16 or amx_bf16)."""
    f = cpu_isa_flags()
    return bool({"avx512_bf16", "amx_bf16", "amx_bf16_tile"} & f)


def cpu_bf16_reason() -> str:
    """Human-readable probe result, for logs/benchmark reports."""
    f = cpu_isa_flags()
    if not f:
        return "unknown (no /proc/cpuinfo flags)"
    hits = sorted({"avx512_bf16", "amx_bf16", "amx_bf16_tile"} & f)
    if hits:
        return f"native bf16 available ({', '.join(hits)})"
    return "no native bf16 (avx512_bf16/amx absent) -> fp32 passthrough is optimal"
