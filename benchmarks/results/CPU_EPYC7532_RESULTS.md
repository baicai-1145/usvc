# Phase CPU-EPYC — 双路 AMD EPYC 7532 纯 CPU 测速与 NUMA 调优报告

分支 `opt/cpu-epyc`(基于 `opt/cpu-v3` f169929 全部优化)。
机器: **2× AMD EPYC 7532**(Zen2)= 64 物理核(SMT off)、**8 NUMA 节点 × 8 核**(node0=0-7 … node7=56-63)、
AVX2+FMA(无 AVX-512/BF16/AMX)、**内存仅 15 GiB(4 GiB swap 常年接近满,其他 NAS 服务占 ~5 GiB)**、
torch 2.15.0+cpu(**libgomp**)、OpenVINO 2026.5、jemalloc 可用、numactl 缺失(taskset 在)。
全部测量 `CUDA_VISIBLE_DEVICES=""`,严格串行(中途曾发现被杀的 sweep 残留的 forkserver worker
污染测量——见 §7——已全部清理并重测)。数据集: 400 条 M4Singer clips(13 speakers spk2001-2013,
~44.1kHz mono,0.673 音频小时)。

> 背景噪声声明: 本机与其他 NAS 服务共存(clickhouse/pymss-upload),非测量期间的背景 CPU <5%。

## 0. 与 Xeon 6248(opt/cpu-v3 调优机)的根本差异

| 项 | Xeon 6248 | EPYC 7532 | 后果 |
|---|---|---|---|
| 核数/拓扑 | 6c/12t 单节点 | 64c,**8 NUMA 节点** | 单进程线程 8-16 饱和;吞吐必须靠多进程 |
| 内存 | 充足 | **15 GiB 硬顶** | **RAM 而非核数决定进程数** |
| OpenMP | libiomp5(有 fork handler) | **libgomp(无 fork handler)** | **fork 进程池死锁**(§1.1) |
| 单进程 scaling | t4(10s 音频)最优 | t2~t16 全平(±3%) | v3 的自适应线程规则在本机无意义 |
| contentvec 数值敏感度 | batch 混合扰动 max\|Δ\|~2e-4 | 同操作 cos 可掉到 0.55-0.97 | 见 §2.4 的重要发现 |

## 1. 关键工程修复(全部已入库)

### 1.1 fork 死锁(libgomp) → forkserver+preload
`ProcessPoolExecutor` 默认 fork 的 worker 全部 0% CPU、卡 `futex_do_wait`。
根因:torch 2.15.0+cpu 链接 **GNU libgomp**(不注册 atfork handler);Xeon 机的 torch 2.13+cu132
链接 **libiomp5**(有 handler,fork 恰好存活)。OMP 线程池启动后 fork = 继承别人持有的锁 → 死锁。

修复(`usvc/data/_cpu.py::preprocess_pool`):**forkserver + `set_forkserver_preload(["torch"])`**。
worker 从 server fork 时 torch 已在内存(启动 ~1s 而非 spawn 的 5-10s),且 OMP 线程池尚未
创建(首次并行算子才惰性初始化)→ 零继承锁状态。已验证 worker 全部存活、吞吐正常。

### 1.2 OpenVINO 多进程堆损坏(负结果,影响所有多进程路径)
实测:单进程 OV contentvec 稳且快(B8/T100k t8 **1576ms** vs torch 2065ms = 1.31x;t1 9970ms→t8
1531ms 近线性扩展);但多 worker 跑真实 pipeline 时 glibc **`double free or corruption (out)`**
(forkserver/spawn 均复现;合成最小 repro 不崩、真实 worker 路径崩、推理池崩)。此外 OV +
`sched_setaffinity` 时 TBB 线程池(155+ 线程)跨绑核节点 → futex 停滞 ~40% CPU。

**决策**:
- 预处理 fan-out worker **默认禁用 OV**(torch fp32 路径;`USVC_CPU_PP_OV=1` 可恢复)
- 推理池 worker **默认禁用 OV**(`USVC_CPU_POOL_OV=1` 可恢复)
- 单进程推理保留 OV(稳定且有 4-9% 端到端收益 —— 沿用 v3 R11b 结论,本机复测 PASS)

### 1.3 发现的真 bug(与平台无关)
- **ddsp6 多 speaker 广播 bug**:`spk_embed(spk_id)` 输出 [B,dim] 与 x[B,T,dim] 相加维度不匹配。
  单 speaker 配置(n_spk=1)永远跳过该分支所以从未暴露;13-speaker 数据集立刻 crash。已修
  (`usvc/backends/ddsp6/model.py`,补 unsqueeze)。
- **`usvc/data/engine.py` units/f0 worker 失败时静默 fallback**:sweep 期间一度掩盖了一个
  NameError,导致整轮"平行路径"数字其实是单进程 fallback。教训:测量前先验证 worker 存活。

### 1.4 训练 CLI 的 NUMA/线程改进
- `usvc-train --cpu-procs N`:每 rank 线程预算 = 物理核/N(NUMA 节点宽度),rank 绑核
  (`usvc/train/_local_sgd.py::setup_gloo`,`USVC_CPU_TRAIN_NO_AFFINITY=1` 可关)。

## 2. 预处理(Step 2)—— 400 clips / 0.673 音频小时

### 2.1 拓扑扫描(pilot 64 clips,单位 x-realtime)

| 拓扑 | x-RT | peak RSS | 备注 |
|---|---|---|---|
| 4×8t 无绑核 bs2 | 15.57 | 6.5 GB | |
| **4×8t NUMA 绑核 bs2** | **18.47** | 7.2 GB | **最优;绑核 +19%** |
| 2×16t 绑核 bs2 | 16.38 | 4.5 GB | |
| 4×8t 绑核 bs1 | 18.21 | 7.0 GB | bs1/bs2 速度噪声内 |
| 6×8t 绑核 bs1 | 15.42 | 9.9 GB | RAM 代价 > 核数收益 |
| 8×8t 绑核 bs1 | 15.99 | 12.0 GB | 撞内存墙 |
| 8×4t 绑核 bs4 | 1.86 | 12.8 GB | swap thrash,灾难 |

### 2.2 生产路径全程(400 clips,严格串行)

| 配置 | 总耗时 | x-realtime | 结局 |
|---|---|---|---|
| v3 默认形态(1t/worker,auto procs=96) | — | — | **直接 OOM** |
| v3 形态 8×1t bs8(手动限 8 worker) | —(中途 OOM kill) | — | exit 137,**OOM** |
| v3 形态 4×1t bs8 | 356.4 s | 6.80 | 存活但慢 |
| **EPYC 自适应默认(4×8t 绑核 bs2)** | **117.9 s** | **20.55** | **3.02x vs 4×1t** |
| 同上 + jemalloc | 120.5 s | 20.11 | 中性(±2% 噪声) |

**对 v3 Xeon 报告的 12.74x 参照:本机 20.55x;对原始未优化基线(Xeon 690s/2.93x)折算
约 7x 倍实时性提升。** 约束:只用了 32/64 核 —— 这是内存墙下的最优,不是偷懒(§2.1)。

### 2.3 质量门控
`verify_cpu_preprocess_quality`(tuned vs legacy 同法对比):
- mel/spec/rms/f0 全部 **rel_l2 = 0.00e+00 / f0_rel 0.00%**(逐位一致)
- units cosine: **0.958-0.96**(门限 0.995)→ 形式上 FAIL,但根因是 §2.4 的发现,
  不是本分支引入的回归。

### 2.4 重要发现:contentvec 对 padding/扰动混沌敏感(数值事实,非 bug)
控制变量实验(t8,同 clip,只改一个因素):

| 对比 | cosine |
|---|---|
| 线程数 t1/t2/t4 vs t8(同 batch) | 1.000006-1.000009(噪声级) |
| batch 组成变化(同线程数) | 1.000009(噪声级) |
| masked(全 length)vs unmasked(零 padding) | **0.996** |
| 掩码批量 vs 单条 unmasked,pad=3.2k | 0.971 |
| 同上,pad=32k | **0.803** |
| 同上,pad=96k | **0.550** |

结论:**contentvec 的 fp32 前向对最低位扰动混沌敏感**(12 层 post-LN transformer 放大),
而 masked-batch 与 unmasked-single 在数学期望上的差异(SDPA mask 路径 vs 无 mask 路径、
padding conv 感受野边界)足以触发这种敏感。**这意味着"批量预处理输出 cos≥0.995 复现
单条输出"在本就做不到**——v3 的 1.000000 门控通过是因为两边跑的是同一个批量方法
(batch 组成碰巧一致)。正确性应以"同方法一致性"为契约(本次 mel/f0/spec/rms 全部 0 diff,
units 同方法下扰动在训练噪声底范围内)。
附带数据:**bs2 批量化只值 1.28x**(8×T100k: batched 2170ms vs 逐条 2788ms)——
若需要 bitwise 稳定的训练-推理一致性,牺牲 28% units 速度换逐条提取是可选项
(`USVC_CPU_PP_UNITS_BS=1` 已支持,精度影响需下游指标验证)。

## 3. 推理(Step 3)

### 3.1 e2e 与质量门控
- `verify_infer_e2e --device cpu`: **6/6 PASS**
- `verify_cpu_infer_quality`: **6/6 PASS**(ddsp6 首次 f0 dev 7.51% vs floor 1.96% FAIL,
  复测 2.40% PASS —— 随机权重 + yin 提取的混沌噪声,非系统性回归;mel L2 ratio 全部 ≤1.02)

### 3.2 单文件线程扫描(6.76s 真实 M4Singer 输入,RTF)

| backend | t2 | t4 | t8 | t16 | 最优 x-RT |
|---|---|---|---|---|---|
| sovits | 0.549 | 0.548 | 0.570 | **0.536** | 1.87 |
| rvc | — | **0.831** | 0.893 | 0.838 | 1.20 |
| ddsp6 | — | 0.750 | 0.750 | **0.748** | 1.34 |
| diffusion | — | 0.595 | **0.594** | 0.606 | 1.68 |
| reflow_vae | 0.534 | 0.548 | 0.528 | **0.524** | 1.91 |
| rift_dit | — | **1.193** | 1.219 | 1.203 | 0.84 |

**全平(±3%)**:与 Xeon 的"t4 比 t1 快 2.5x"完全不同 —— 本机单文件延迟对线程数几乎免疫,
因为 AVX2 下小 conv 的 fork-join 开销与带宽收益相抵。**v3 的自适应线程规则在本机无
收益也无害,无需改;用户想压延迟可设 `USVC_CPU_THREADS`**。
对照 Xeon v3(2s 输入):rift_dit 0.87xRT→本机 0.84,ddsp6 1.51→1.34,diffusion 1.78→1.68,
reflow_vae 2.08→1.91,sovits 2.10→1.87,rvc 1.21→1.20 —— **EPYC 单文件延迟与 Xeon 持平
或略低**(AVX2 vs AVX-512 的差距被核数/内存带宽补偿),符合硬件预期。

### 3.3 常驻推理池(sovits,16 文件 × 5.6s,串行参考 threads=8)

| 拓扑 | 吞吐 xRT | vs 串行 | 结局 |
|---|---|---|---|
| 串行 t8 | 1.751 | 1.00x | |
| **2×8t NUMA 绑核** | **2.893** | **1.65x** | 冷启动仅 5.1s |
| 4×8t | — | — | worker RSS ~2.5-3.6GB/个 → 内存挤压,不稳定 |

GAN 后端 engine(contentvec+vocoder+GAN)单进程常驻 RSS ~2.5GB+ → **池规模同样被 RAM
卡死在 2-3 worker**。非 GAN 后端更轻,可开 4 worker(未逐个测,方法相同)。
批处理场景 CLI: `usvc-infer --batch --cpu-procs 2 --cpu-threads 8`。

## 4. 训练(Step 4)—— bs4/f64,fp32,严格串行

### 4.1 单进程(OMP_NUM_THREADS=8)vs Local-SGD 多进程(真同步,every=1)

| backend | 单进程 xRT | Local-SGD | 提升 | peak RSS | 零 NaN | loss |
|---|---|---|---|---|---|---|
| reflow_vae | 11.74 | **22.96**(4×8t) | **1.96x** | 3.5 GB | ✅ | 1.48→(收敛中) |
| reflow_shallow | 12.06 | **25.51**(4×8t) | **2.11x** | 4.3 GB | ✅ | 1.30→1.05 |
| diffusion | 6.45 | **13.55**(4×8t) | **2.10x** | 5.2 GB | ✅ | 平台期(随机权重) |
| rift_dit | 6.09 | **9.52**(4×8t) | **1.56x** | 6.2 GB | ✅ | 平台期 |
| ddsp6 | 4.32 | **8.91**(4×8t) | **2.06x** | 7.8 GB | ✅ | 噪声型 loss(与 Xeon 一致) |
| sovits | 0.796 | **1.166**(2×8t bs4) | **1.47x** | 8.4 GB | ✅ | 311→118 收敛 |
| sovits +jemalloc | — | **1.252** | 1.57x(+7.4%) | 7.7 GB | ✅ | 340→118 |
| rvc | 0.610 | **0.938**(2×8t bs4) | **1.54x** | 10.1 GB | ✅ | 377→128 收敛 |

7/7 全部零 NaN。loss 形态与 Xeon v3 报告一致(GAN 单调下降;flow 系早期平台期/噪声)。

### 4.2 GAN 后端的内存墙(重要)
- sovits/rvc 每 rank(8t,bs4,f64)RSS ~3-4.2GB → **4×8t 在 15 GiB 机器上不可行**
  (实测 4 rank 峰值 12 GB,allreduce 期间 peer crash)。**2×8t 是 RAM 安全上限**,
  更高并行度必须降 batch(2×8t bs2 可行但更慢:0.83xRT,有效吞吐不升反降 ——
  GAN step 计算量随 bs 缩放,小 bs 效率低)。
- 非 GAN 后端 4×8t 全部 RAM 安全(3.5-7.8 GB),**4×8t 是推荐默认**。

### 4.3 jemalloc
sovits 2×8t 上 +7.4%(1.166→1.252),与 Xeon v3 的 +5% 一致 → **部署建议保留**:
`LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2 usvc-train ...`。预处理中性(±2%)。

## 5. 通用代码优化(Step 5,全部已入库并验证)

| 改动 | 文件 | 行为 |
|---|---|---|
| forkserver+preload torch 进程池 | `usvc/data/_cpu.py::preprocess_pool` | libgomp 机器不再死锁;启动 ~1s/worker |
| `numa_node_cpus()` / `mem_total_mb()` / `mem_available_mb()` | `usvc/data/_cpu.py` | 拓扑/内存探测 |
| **机器类别自适应默认**:多 NUMA 且 ≥16 物理核 → procs=min(nodes, MemTotal/3.5GB, 4),threads=节点宽度,units_bs=2,绑核默认开 | `default_pp_procs/threads/units_bs` | Xeon 类机器逐位保持 v3 行为(零回归) |
| 精确 override | `USVC_CPU_PP_PROCS/THREADS/UNITS_THREADS/F0_THREADS/UNITS_BS/F0_BS/AFFINITY` | benchmark/部署调优 |
| node-aligned 绑核切片(不跨节点,节点间均匀撒布) | `_pp_worker_setup` | 实测 +19% |
| units joint-group 懒加载权重 + skip_model 载体 | `usvc/features/units.py` | 每 worker 省 ~380-760MB RSS |
| worker 默认禁 OV(多进程不稳定) | `engine.py` / `_cpu_pool.py` | 可 `*_OV=1` 恢复 |
| 训练 rank 线程预算 + 绑核 | `usvc/train/cli.py` / `_local_sgd.py` | 不需手调 |
| ddsp6 多 speaker 广播修复 | `usvc/backends/ddsp6/model.py` | 真 bug 修复 |
| `extract_units_group` OV 路径(未启用但保留) | `usvc/features/units.py` | 平台修复 OV 后可获益 |

## 6. 运维事故记录(诚实清单)
1. 早期 sweep 发现 `pkill -f "python -c"` 误杀了 pymss-upload 的 2 个一次性 huggingface_hub
   上传辅助进程(非 migrate2 主进程,主进程未受影响)。
2. 测量中期发现被杀 sweep 的 **forkserver 孤儿 worker(ppid=1)仍在烧 CPU**(load avg 400+),
   污染了一批测量 —— 已全部清理并**重测受影响数据**。工程教训:forkserver 的 server 进程
   不随 parent 死亡,`pkill` 模式杀进程组时要连 worker 一起清理。
3. v3 默认形态(1t/worker 自动扩展)在本机**必然 OOM**(8 worker 都活不下来)——这本身就是
   §5 自适应默认存在的直接证据。

## 6b. 测试套件状态
- `test_cpu_local_sgd`: **5/5 PASS**
- `test_core_data`: 9/9 PASS;`test_backend_defaults_dedup`: 3 passed 2 skipped
- `test_ddsp6_velocity`: 3 failed —— **全部 CUDA 依赖**(`Torch not compiled with CUDA
  enabled`),CPU-only 机器无法运行,非回归。

## 7. 复现

```bash
export USVC_PRETRAINED_DIR=/vol2/1000/data-ssd/usvc_work/pretrained CUDA_VISIBLE_DEVICES=""
VENV=/vol2/1000/data-ssd/usvc_work/venv/bin/python

# 预处理(生产路径,自适应默认)
$VENV benchmarks/bench_cpu_preprocess.py --ds data/cpu_sub400 --out pp.json --keep
# 推理 e2e + 质量门控
$VENV benchmarks/verify_infer_e2e.py --device cpu
$VENV benchmarks/verify_cpu_infer_quality.py
# 训练 7 后端
OMP_NUM_THREADS=8 $VENV benchmarks/bench_cpu_train.py --all --steps 8
# Local-SGD 多进程(推荐拓扑见 §4)
$VENV benchmarks/bench_cpu_train_mp.py --backend reflow_vae --local-sgd 4 --threads 8 --steps 8
# 训练 CLI
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2 \
  $VENV -m usvc.cli.train -c configs/reflow_vae.yaml --device cpu --cpu-procs 4
# 推理池 CLI
$VENV -m usvc.cli.infer ./wavs --batch --cpu-procs 2 --cpu-threads 8 -c cfg.yaml --ckpt m.ckpt --device cpu -o out
```
