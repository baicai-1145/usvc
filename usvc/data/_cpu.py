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

    Measured on Xeon Gold 6248 (6 physical / 12 logical), 400 clips, otherwise identical:
        procs=6  (physical only)  214.1 s  ->  9.46x realtime
        procs=9  (6 physical + 3 HT siblings)  180.9 s  ->  11.19x realtime
    torch's intra-op parallelism contributes little at 1 thread/worker, so the HT siblings
    are worth ~1.18x here. 1.5x physical is the measured sweet spot; oversubscribing to
    all logical CPUs (2x physical) regresses because the siblings then compete for the
    same execution units. Override with USVC_CPU_PP_PROCS.
    """
    import os
    phys = physical_cores()
    logical = os.cpu_count() or phys
    return max(2, min(logical, int(round(phys * 1.5))))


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
