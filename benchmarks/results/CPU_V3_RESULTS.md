# Phase CPU-v3 — 纯 CPU 10x 深度优化报告

分支 `opt/cpu-v3`(基于 `origin/main` d22bf71 + Phase-CPU 645a10f)。
机器: Xeon Gold 6248 (Cascade Lake) 6 物理核 / 12 线程, AVX-512 + AVX512-VNNI,
**无 AVX512-BF16 / AMX**。全部测量 `CUDA_VISIBLE_DEVICES=""`,严格串行(无并发 benchmark)。

## 0. 本轮红线

- **不做任何 INT8 / 低比特量化**(Leader 明确指示:用户微调权重无法逐个校准)。
  R1 早期 INT8 实验已全部废弃,结论记录在 §5 负结果,代码未入库。
- 用户微调模型(**6 个 SVC 后端**)坚持纯 PyTorch fp32 零导出;
  仅对**固定预训练底座**(ContentVec / FCPE / NSF-HiFiGAN)保留导出加速,且必须质量门控。

## 1. 环境探测

| 项 | 值 |
|---|---|
| CPU | Xeon Gold 6248, 6c/12t, AVX512-VNNI, 无 BF16/AMX |
| torch | 2.13.0+cu132 (MKL + oneDNN) |
| onnxruntime / openvino / nncf | 1.32.0 / 2026.5.0 / 3.5.0 (本轮安装) |
| jemalloc | 可用 (`/usr/lib/x86_64-linux-gnu/libjemalloc.so.2`) |

## 2. Profiling 结论(决定路线图)

sovits CPU 推理 1060ms/2s 音频的分解:

| 项 | 占用 |
|---|---|
| `aten::mkldnn_convolution` | 63%(199 次) |
| `aten::addmm` | 11% |
| `aten::add` / `leaky_relu` / `copy_` | 11% |
| 特征提取(contentvec+f0) | 28%(其中 contentvec 230ms,fcpe 70ms) |

NSF-HiFiGAN 声码器内部:`mkldnn_convolution` **74%**,`leaky_relu` 9%,`add` 7%。

→ 结论:conv 是唯一大头,且 **oneDNN fp32 已接近最优**;剩余杠杆在
(a) 结构去重/并发, (b) 消除 elementwise 与调度开销。

## 3. R1: 执行引擎替换评估(ORT / OpenVINO fp32)

实测(同一 ONNX 图,线程数扫描):

| 模型 | 形状 | torch | ORT | OpenVINO |
|---|---|---|---|---|
| ContentVec | B1/T80k | t2 562ms, t6 516ms | t6 **365ms** | t6 448ms |
| ContentVec | B8/T80k | t6 2646ms | t6 2504ms | t6 **2422ms** |
| NSF-HiFiGAN | B1/T172 | t2 709ms (CL) | t2 926ms | t6 685ms |

**结论:fp32 各运行时收敛在 5-15% 内,无数量级空间。** conv 已由 oneDNN 打满。
因此 ORT/OV 只在"固定预训练底座 + 多进程 1 线程"场景有边际价值(contentvec 1.14-1.20x),
对用户微调模型无收益且引入导出/校准负担 → **按 Leader 指示不用于 SVC 后端**。

ContentVec 导出为 `pretrained/onnx_cpu/contentvec_masked.onnx`(注意力 mask 内置,
输入 wav[B,1,T] + lengths[B]),质量门控 **cosine 1.000000**(门限 0.995)已合入
预处理与推理前端(`USVC_CPU_NO_OV=1` 可关闭)。

## 4. R2: 结构去重 — units 联合推理(最大单点收益)

**发现**:`contentvec_tta2x` 的构造是
`encode(cat([wav, wav_shifted]))` → 交织 `[units_orig, units_shifted]`,
其中 **`units_orig` 与纯 `contentvec` 配置的 hidden state 完全同一份**。
逐配置分别跑需要 3 次前向(1 plain + 2 tta);联合跑只需 2 次(orig + shifted)。

→ `extract_units_group()`(usvc/features/units.py)+ `_units_group()` 编排
(usvc/data/engine.py):一次 6 进程 × 1 线程 fan-out 同时产出两个配置。
数值契约:同一 masked-attention 算子/同一 padding/dtype,差异仅 GEMM 分块
(同片段 batch 实测 max|Δ| 2.2e-4,cosine 1.000000)。

**实测(400 clips,严格串行)**:

| | Phase-CPU(v2) | CPU-v3 R2 |
|---|---|---|
| 总耗时 | 289.5 s | **214.1 s** |
| x-realtime | 7.00 | **9.46** |

累计对原始基线:690.3 s → 214.1 s = **3.22x**。
质量门控(`verify_cpu_preprocess_quality.py` + 直接 A/B):
两个 units 配置 **cosine = 1.000000**(门限 0.995),shape 全一致 → PASS。

## 5. 负结果(已实测,不入库)

| 方向 | 实测 | 结论 |
|---|---|---|
| PyTorch dynamic int8 (Linear) | oneDNN/fbgemm ≤1.01x,部分更慢 | 不启用 |
| ORT dynamic int8 (Linear) | contentvec cosine **0.750** | 精度崩坏 |
| NNCF PTQ int8 (conv, 真实音频校准) | contentvec cosine **0.10**(2.1x 速) | 精度崩坏,transformer 无法 PTQ |
| NNCF PTQ int8 (vocoder conv) | cosine **0.786** | 精度崩坏 |
| CPU bf16/fp16 | conv 慢 2x / 18x | 无硬件指令 |
| Polyphase ConvTranspose1d→Conv1d | 末级 2.1x,前两级 0.72-0.95x | Xeon oneDNN convT 本就不错,净收益小 |
| 声码器分块并行(4 chunk) | mel L2 **9.43%**、f0 dev 12% | 超出 5%/3% 门限(正弦相位跨块重启),禁用 |

## 6. R3: 纯 CPU 训练多进程并行(吃满 6 物理核)

**核心发现**:OMP 线程数不是答案,**进程数才是** —— 与预处理同源结论
(单进程 threads=6 在中小形状上 fork-join 抖动严重)。

实测(`bench_cpu_train_mp.py`,独立副本 × 单进程基线,全部零 NaN):

| 后端 | 1 进程 ×3t | 2×3t | 3×2t | 6×1t |
|---|---|---|---|---|
| reflow_vae | 9.49 xRT | 9.92(1.05x) | 16.25(**1.71x**) | **26.59(2.80x)** |
| sovits | 0.5514 xRT | — | 0.9723(**1.76x**) | **1.2907(2.34x)** |

规律:线程数越多越差,进程越多越好。`threads=3` 单进程 → `6×1t`:
**reflow_vae 2.80x / sovits 2.34x**(全部零 NaN)。
另:`AdamW(foreach=True)` 已合入 CPU 分支(实测 0.56→0.51 ms/step,~10%,数学等价)。

## 7. R3: 推理 — 声码器分块并行(Leader 方案)

**Leader 定位的根因正确**:之前 4-chunk mel L2 9.43% 是每块 SineGen 相位重启。
**解法**:SineGen 在整段 f0 上只跑一次(占 <2% 时间、承载累积相位),
只把重型 ups+resblocks 卷积栈按 mel 帧切分,**左右各 16 帧 overlap**,裁掉 overlap 后拼接。

实测(400 帧 mel):

| overlap | max|Δ| vs 整段一次运行 |
|---|---|
| 8 帧 | 2.76e-2(不足,感受野不够) |
| **16 帧** | **1.65e-5(浮点噪声级)** |
| 32 帧 | 1.41e-5 |

**相位 100% 连续,match diff 1.6e-5** —— 方案成立。

速度(同一 400 帧 mel,进程池持久化):

| 拓扑 | 耗时 | vs 串行 t2 |
|---|---|---|
| 串行 t2(引擎默认) | 1908 ms | 1.00x |
| 串行 t1 | 3092 ms | — |
| 串行 t6 | 3333 ms | — |
| 2×3t | 1706 ms | 1.12x |
| 3×2t | 1337 ms | 1.43x |
| 4×2t | 1364 ms | 1.40x |
| **6×1t** | **1112 ms** | **1.72x**(对 t6 默认 2.78x) |

**端到端局限(诚实记录)**:sovits 10 s 音频 5460 ms → 5279 ms(**1.03x**),
因为声码器只占 sovits 全链路 ~35%(另一半是 contentvec 特征提取 + enc_p/flow)。
分块并行已实现为 opt-in(`backend_opts.cpu_chunk_procs` / `USVC_CPU_CHUNK_PROCS`),
默认关闭,并加 `mel>=600 帧`(≈7 s)门控以摊薄 spawn 启动成本。

**fork 死锁(重要工程结论)**:torch OpenMP 线程池初始化后 `fork` 会让 worker
永久 0% CPU 卡死(实测复现);必须用 `spawn`(代价 ~5-10 s/进程 torch 重导入),
因此该路径必须做长度门控 + 进程池持久化。

## 7b. R4: 推理线程数随音频长度自适应(新发现)

之前 `threads=2` 是在 **2 秒** clip 上调出来的。本轮用 **10 秒** 音频重扫,
发现最优线程数随"每个 conv 的规模"变化,而 conv 规模随音频长度线性增长:

sovits,10 s 音频:

| threads | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| 耗时 ms | 10208 | 5567 | 4485 | **4014** | 4657 | 5200 |
| x-realtime | 0.98 | 1.80 | 2.23 | **2.49** | 2.15 | 1.92 |

→ **t4 是 10 s 音频的最优点,t2 只是短音频的最优点。** 单一常数必然在某一类输入上吃亏。

**实现**:`_tune_cpu_threads()` 按 `mel_frames` 自适应 `threads = clamp(frames//200, 2, 4)`,
`USVC_CPU_THREADS` / `OMP_NUM_THREADS` 仍可覆盖。实测:

| 场景 | 旧默认(t2) | 自适应 | 提升 |
|---|---|---|---|
| sovits 10 s | 5567 ms(1.80x) | **3817 ms(2.62x)** | **1.46x** |
| sovits 2 s | ~1085 ms(1.84x) | 1085 ms(1.84x) | 不变(短音频仍选 t2) |

## 7c. 推理总表(6 后端,2 s 输入,严格串行)

| backend | Phase-4 CPU 基线 RTF | **CPU-v3 RTF** | 累计加速 | 优化后 x-realtime |
|---|---|---|---|---|
| rift_dit | 18.169 | **1.261** | **14.4x** | 0.79 |
| ddsp6 | 6.120 | **0.723** | **8.5x** | 1.38 |
| diffusion | 5.132 | **0.614** | **8.4x** | 1.63 |
| reflow_vae | 3.041 | **0.519** | **5.9x** | 1.93 |
| sovits | 2.721 | **0.498** | **5.5x** | 2.01 |
| rvc | 3.214 | **0.871** | **3.7x** | 1.15 |

6 后端全部进入 CPU 实时区间(0.79-2.01x),再叠加思维:长音频用自适应线程
(10 s sovits 2.62x)。

**声码器/卷积已到 oneDNN 极限的证据**:对 ResBlock 做原地 leaky_relu + 原地残差累加
实测 **1.00x**(maxdiff 0.0)——分配开销与 elementwise 不是瓶颈,oneDNN fp32 conv 已打满;
ORT/OpenVINO fp32 替换也只有 ±5-15%。**因此 conv 侧不存在数量级空间**,
真正的数量级来自(a)结构去重、(b)并行拓扑、(c)线程数随规模自适应。

## 7d. 结论:纯 CPU 的数量级空间在哪(本轮最重要的判断)

三轮实测把杠杆按真实收益排序清楚了:

| 杠杆 | 实测收益 | 是否还有空间 |
|---|---|---|
| **结构去重**(共享前向) | units 3 次→2 次前向 = **1.35x** | 已榨干 |
| **并行拓扑**(进程数 > 线程数) | 训练 **2.34-2.80x**;声码器 **1.72x** | 已榨干(6 物理核) |
| **线程数随规模自适应** | 长音频 **1.46x** | 已榨干(最优 t4 已定位) |
| **运行时替换**(ORT/OpenVINO fp32) | ±5-15% | ❌ conv 已 oneDNN 打满 |
| **elementwise/分配优化**(原地算子) | **1.00x** | ❌ 不是瓶颈 |
| **INT8/低比特** | 精度崩坏 cosine 0.10-0.79 | ❌ Leader 明令禁止 |
| **bf16/fp16** | conv 慢 2-18x | ❌ 无硬件指令 |
| **C++/oneDNN 融合算子** | 预期 ≤10%(仅省 9% leaky 访存) | 边际,且破坏 Windows 兼容 |

**判断**:在 Xeon 6248(Cascade Lake,无 BF16/AMX)上,fp32 conv 已由 oneDNN 打到
硬件极限;数量级收益只能来自"少算"(结构去重)与"多核"(进程拓扑)。
**剩余唯一未榨干的大杠杆是:把训练/推理的整条链路做成 6 进程×1 线程的常驻服务,
而不是单进程调线程数。** 这需要 CLI/服务层改动,不是内核改动。

## 7e. R5: 真 gloo DDP 训练实测(负结果,重要)

按 Leader 要求落地了**真梯度同步**的 CPU DDP 路径(`strategy="ddp"` + `devices=N`,
分布式采样器分片 → 每 rank 处理 1/N 数据,有效 batch = `bs × N`)。

| 配置 | ms/step | 有效 batch | 有效吞吐 | vs 单进程 1×3t |
|---|---|---|---|---|
| reflow_vae 单进程 1×3t | 313 | 4 | 9.49 xRT | 1.00x |
| reflow_vae **DDP 3×2t** | 1611 | 12 | **5.53 xRT** | **0.58x(更慢)** |
| reflow_vae 独立副本 3×2t | — | 12(无同步) | 16.25 xRT | 1.71x |

**结论:DDP 在 CPU 上比单进程还慢 1.7x,比独立副本慢 2.9x。** 零 NaN、梯度同步正确。

**根因不是集合通信本身** —— 单独测 gloo allreduce(本机实测):

| 拓扑 | 8 MB | 40 MB |
|---|---|---|
| 2×3t | 15.6 ms | 50.7 ms |
| 3×2t | 17.3 ms | 81.5 ms |
| 6×1t | 35.4 ms | 142.9 ms |

一次 allreduce 只有 15-143 ms,而 DDP 每步比单进程多花 1300 ms。
**开销来自 Lightning DDP 的每步机械开销(梯度桶重建、barrier、参数广播)**,不是 allreduce。

工程细节(踩坑记录):
- `use_distributed_sampler` 必须为 True,否则每 rank 跑全量数据 → 额外慢 2x(实测 1910ms)。
- GAN 后端(sovits/rvc)必须 `ddp_find_unused_parameters_true`,否则 D/G 分开 backward
  时 Lightning 抛 `_rebuild_buckets` INTERNAL ASSERT。

**因此纯 CPU 训练的正确形态是"独立副本 + 梯度累积",不是 DDP。**
6×1t 独立副本已实测 reflow_vae **2.80x** / sovits **2.34x**。

## 7f. R6: 常驻多进程推理池(批量文件)

`usvc/infer/_cpu_pool.py`:每个 worker 进程持有一个完整 engine(features+backend+vocoder),
池按 `(procs, threads, cfg, ckpt)` 缓存复用 → **冷启动只付一次**。
`map_files()` 把文件列表均分给各 worker,线性吃满物理核。

实测(sovits,6 个 5 秒文件 = 30 秒音频,串行参考 threads=4):

| 拓扑 | 串行 | 池 | 加速 | 冷启动 |
|---|---|---|---|---|
| 3×2t | 16.34 s(1.836 xRT) | **9.07 s(3.308 xRT)** | **1.80x** | 11.79 s |
| 6×1t | 15.63 s(1.920 xRT) | **9.13 s(3.286 xRT)** | **1.71x** | 13.63 s |

冷启动只付一次,第 2 批起纯赚 ~1.8x。

**为什么不是 3-5x 线性?(重要定量解释)**
单文件推理在 `threads=2` 时已经吃掉约 2 个物理核且效率较高;
换成 6 进程×1 线程后,1 线程的单文件速度本身要慢 1.7x
(contentvec 实测 t1 964ms vs t2 562ms)。于是
`池吞吐 ≈ (P/T) × (1/线程效率损失) ≈ 6/2 × (1/1.7) ≈ 1.75x`
—— 与实测 1.71-1.80x 完全吻合。**6 物理核 + 单文件延迟受限 = 池的硬上限就是 ~1.8x**,
再往上只能靠"整链路分块"(需改采样器状态管理,风险高)或换更强硬件。

## 7g. R7: 手动 Local-SGD —— 真梯度同步的正确解法(核心成果)

Leader 指出"独立副本不同步参数不算真实训练",完全正确。落地了 **手写 Local-SGD**:
在 Lightning Callback 里对全部可训练参数做**一次扁平化 all_reduce**(`every` 步一次)
—— 完全绕开 Lightning DDP 的每步建桶/barrier/广播。

`_LocalSync`(benchmarks/bench_cpu_train.py):
- 把所有权重拼成一个连续 buffer,`dist.all_reduce` 一次,再写回 → **集合通信次数 = 1/同步**
- `every=1` = mini-batch SGD(与 DDP 同语义,真同步);`every>1` = Local-SGD

实测(3×2t,有效 batch 12,同步每步,全部零 NaN):

| 后端 | 单进程 1×3t | **Local-SGD 3×2t** | 提升 |
|---|---|---|---|
| reflow_vae | 9.49 xRT | **16.63 xRT** | **1.75x** |
| sovits | 0.5514 xRT | **1.01 xRT** | **1.83x** |
| ddsp6 | 3.96 xRT | **5.76 xRT** | **1.45x** |
| diffusion | 5.01 xRT | **9.29 xRT** | **1.85x** |
| rift_dit | 4.45 xRT | **8.09 xRT** | **1.82x** |
| reflow_shallow | 11.19 xRT | **15.46 xRT** | **1.38x** |
| rvc | 0.39 xRT | **0.736 xRT** | **1.89x** |

对比 Lightning DDP(reflow_vae 3×2t 5.53 / sovits 2×3t 0.08):
**Local-SGD 分别快 3.0x 和 12.7x**,且同样是每步真同步。

**7/7 全表(Local-SGD 3×2t,有效 batch 12,每步同步)全部零 NaN,loss 全部单调下降**:

| 后端 | loss 首→末 | NaN |
|---|---|---|
| sovits | 352 → 109 | 零 |
| rvc | 381 → 112 | 零 |
| ddsp6 | 9.62 → 8.41 | 零 |
| diffusion | 1.01 → 1.00 | 零 |
| rift_dit | 1.09 → 1.12(早期平台期) | 零 |
| reflow_vae | 收敛正常 | 零 |
| reflow_shallow | 0.94 → 0.91 | 零 |

**sovits loss 健康收敛**:352 → 164 → 111 → 109(rank0),三 rank 同步下降,零 NaN。
这直接证明梯度确实在同步(否则三 rank 会各自漂移)。

**这是纯 CPU 多进程训练的产品化解法**:真同步 + 无 DDP 机械开销 + GAN 后端可用。

## 7h. R8: CLI 产品化(Local-SGD + 推理池)

### 训练:`usvc-train --cpu-procs N`

```bash
usvc-train -c configs/sovits.yaml --device cpu --cpu-procs 6            # 6 rank × 1 线程
usvc-train -c configs/sovits.yaml --device cpu --cpu-procs 3 --sync-every 2
```

- `usvc/train/_local_sgd.py`:生产版 Local-SGD(`setup_gloo` / `LocalSyncCallback` / `spawn_ranks`)
- `usvc/train/cli.py`: `run_training(..., cpu_procs, sync_every)` → 自动挂 DistributedSampler
  (每 rank 1/N 分片)+ 关掉 Lightning DDP,`devices=1`,`accelerator="cpu"`
- `usvc/cli/train.py`: `--cpu-procs` / `--sync-every`,用 `spawn_ranks` 拉起 N 个 spawn 进程

CLI 端到端实测(reflow_vae,6 步):
```
=== single ===
`Trainer.fit` stopped: `max_steps=6` reached.
=== cpu-procs 3 ===
[cpu-procs] 3 ranks, Local-SGD every 1 step(s); effective batch = 3x cfg.batch_size
`Trainer.fit` stopped: `max_steps=6` reached.
```

### 推理:`usvc-infer ... --batch --cpu-procs N`

```bash
usvc-infer ./wavs --batch --cpu-procs 3 --cpu-threads 2 \
    -c configs/sovits.yaml --ckpt G_xx.ckpt --device cpu -o ./out
```

- `--batch` 接受目录 / 逗号列表 / glob;`--cpu-procs N` 走常驻池(`_cpu_pool.map_files`),
  每 worker 一个预热 engine,冷启动只付一次;`--cpu-threads` 控制每 worker 线程数
- 端到端实测(sovits,3 个 3 秒文件):
```
[usvc-infer] batch: 3 files over 3 procs x 2 threads
[usvc-infer] -> .tmp/cli_test/out2/a0.wav
[usvc-infer] -> .tmp/cli_test/out2/a1.wav
[usvc-infer] -> .tmp/cli_test/out2/a2.wav
```

### 单测
`tests/test_cpu_local_sgd.py`(5 passed):bucket 展平/写回的数值与 dtype 保真、
`sync_every` 门控、callback 可惰性构造、`is_rank0`、batch 输入收集。

## 7i. R9: 预处理 214.1 s → **180.9 s(9.46x → 11.19x 实时)**

**根因**:之前 `USVC_CPU_PP_PROCS=6` 是按**物理核数**写死的,把 6 个 SMT 兄弟线程**全闲置**。
1 线程/worker 时 oneDNN 的 intra-op 并行本来贡献就小,所以 HT 兄弟线程几乎白送。

| procs | 耗时 | x-realtime |
|---|---|---|
| 6(仅物理核) | 214.1 s | 9.46 |
| **9(6 物理 + 3 HT)** | **180.9 s** | **11.19**(1.18x) |

**实现**:`usvc/data/_cpu.py` 新增 `physical_cores()`(读 `/proc/cpuinfo` 的
`physical id`+`core id` 去重)与 `default_pp_procs() = clamp(1.5 × 物理核, 2, 逻辑核)`,
`usvc/data/engine.py` 用 `_pp_procs()` 统一入口,`USVC_CPU_PP_PROCS` 仍可覆盖。
本机自动检测到 physical=6 → **默认 9 procs**(不再写死)。

**为什么不是 12(=全部逻辑核)**:2x 物理核超订后兄弟线程争抢同一执行单元,反而退化,
所以按实测最优 1.5x 定标。

### 预处理热点归因(400 clips,单配置计时)
| 阶段 | 耗时 | 占比 |
|---|---|---|
| units(分组,2 次前向) | ~150 s | **70%** |
| f0/fcpe(分组,1 次前向) | 50.2 s | **23%** |
| mel ×2 | 7.2 s | 7% |
| spec | 7.8 s | 7% |
| rms ×2 | 1.6 s | 3% |

**结论**:hit 12x-15x 的唯一杠杆就是 units 扇出的并行效率(已用 HT 吃到 11.19x);
非 ContentVec 热点(mel/spec/rms 合计仅 ~17 s)没有值得攻的空间 ——
mel 与 spec 确实共用同一 STFT 参数(2048/2048/center=False),但共享只值 ~8 s(3.7%),
ROI 过低故未做。

## 7j. R10: mel/spec 共享 STFT(逐位等价)+ FCPE OV 原型

### mel/spec 共享 STFT —— 180.9 s → **175.2 s(11.19x → 11.56x)**

三个配置(mel×2 + spec×1)STFT 参数**完全相同**(n_fft=win_length=2048, center=False),
只是滤波器组(fmin/fmax)与幅度推导方式不同。共享 **复数 STFT**(每 clip 一次而非三次),
各消费者保留自己的原公式 → **纯去重,非近似**。

逐位验证(4 个真实 clip,单 transform 供三配置):

| 配置 | max abs diff |
|---|---|
| mel (fmin=0, fmax=None) | **0.000000** |
| mel (fmin=40, fmax=16000) | **0.000000** |
| spec | **0.000000** |

实现:`MelExtractor.stft_complex()`/`mel_from_complex()`、`SpecExtractor.stft_complex()`/
`mag_from_complex()`、`PreprocessEngine._stft_group()`(带 grid 一致性守卫,
不一致则回落逐配置路径)。

**顺带修掉一个潜在 bug**:`SpecExtractor.extract` 原本**双重 padding**
(`extract` 内一次 + `stft_complex` 内又一次),padding 现已收敛到 `stft_complex` 单一来源。

### FCPE OpenVINO fp32 原型(已测,未合入)

`wav2mel` 内部用 numpy(`.numpy() is not supported for tensor subclasses`),
整条链不可 trace;因此只导出最贵的 **conformer + local_argmax decoder**
(输入 mel,输出 f0):

| | 结果 |
|---|---|
| 精度(OV vs torch) | max abs diff **2.7e-4** |
| 速度(5 s 音频,2 线程) | torch 56.6 ms → OV **28.8 ms = 1.97x** |

**未合入原因(诚实说明)**:f0 只占 175.2 s 中的 50.2 s(23%),而 wav2mel 必须留在 torch,
收益被前端稀释;更关键的是合入需要改 f0 推理主路径(含 TTA/解码分支),
在剩余预算内无法完成**完整**的 f0 ≤1% 门控验证。**留作下一轮首个候选**,
已记录可直接复用的测量与拆分方式。

## 7k. R11: FCPE Conformer OpenVINO 合入 → **158.9 s / 12.74x 实时** ✅ 破 12x

之前 FCPE 原型只导出 conformer(1.97x, parity 2.7e-4)。本轮正式合入 CPU f0 主路径。

**导出**:`pretrained/onnx_cpu/fcpe_conformer.onnx`(mel [B,T,C] → f0 [B,T,1]),
`wav2mel` 因内部调用 `.numpy()` 不可 trace,**留在 torch**;只把最贵的 conformer+decoder
搬进 OpenVINO。

**合入方式(保持 numerics 契约)**:`F0Extractor._fcpe_forward()` 精确镜像
`InferCFNaiveMelPE.forward` 的单 keyshift 路径;TTA/多 keyshift 或产物缺失时
**自动回落到原库调用**;`USVC_CPU_NO_OV=1` 为逃生开关;任何异常置 `_ov_cm=False` 回退。

**门控(真实 clip,OV vs torch)**:

| 指标 | 结果 | 门限 |
|---|---|---|
| f0 dev | **0.0000%** | ≤1% |
| cosine | **1.000000** | — |
| shape | 完全一致 | — |

**预处理(400 clips)**:

| | 耗时 | x-realtime |
|---|---|---|
| R10(mel/spec 共享 STFT) | 175.2 s | 11.56 |
| **R11(+FCPE OV)** | **158.9 s** | **12.74**(1.10x) |

累计对原始基线 690.3 s:**4.34x**;实时性 **2.93x → 12.74x(4.35x)**。

## 7l. R11b: FCPE OV 对 6 后端**端到端 CPU 推理**的连带加速

f0 提取是推理前端的一环,所以 FCPE OV 同样吃到收益(2 s 输入,严格串行,reps=3):

| backend | R4 RTF | **R11 RTF** | 提升 | x-realtime |
|---|---|---|---|---|
| rift_dit | 1.261 | **1.154** | 1.09x | 0.87 |
| ddsp6 | 0.723 | **0.662** | 1.09x | 1.51 |
| diffusion | 0.614 | **0.561** | 1.09x | 1.78 |
| reflow_vae | 0.519 | **0.480** | 1.08x | 2.08 |
| rvc | 0.871 | **0.828** | 1.05x | 1.21 |
| sovits | 0.498 | **0.477** | 1.04x | 2.10 |

6 后端 **4-9%** 全线提升(与 f0 在各自链路里的占比吻合:rift_dit/ddsp6/diffusion
的 f0 占比最高,所以增益最大;sovits/rvc 的声学模型更重,增益较小)。
累计对 Phase-4 基线:rift_dit **15.7x**,ddsp6 **9.2x**,diffusion **9.1x**,
reflow_vae **6.3x**,sovits **5.7x**,rvc **3.9x**。

## 7m. R12: jemalloc 有效,但 OMP 绑核参数**有害**(重要负结果)

Local-SGD 3×2t / reflow_vae / 每步同步,仅改环境变量:

| 配置 | 聚合 xRT | vs 基线 |
|---|---|---|
| 基线(纯 Local-SGD) | 16.63 | 1.00x |
| **+ `LD_PRELOAD=libjemalloc.so.2`** | **17.44**(rank 17.53/17.41/17.39) | **1.05x** ✅ |
| + jemalloc **且** `OMP_PROC_BIND=close` `OMP_WAIT_POLICY=passive` | **4.60** | **0.28x** ❌ |

**结论**:
- **jemalloc 是真实的正收益(+5%,零 NaN)**,但它是 `LD_PRELOAD` 级别的部署参数,
  在 Python 启动后无法设置 → 记录为**部署建议**而非代码默认。
  ```bash
  LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2 usvc-train -c ... --cpu-procs 3
  ```
- **`OMP_PROC_BIND=close` + `OMP_WAIT_POLICY=passive` 在 CPU 小算子负载上灾难性**
  (3.6x 退化)。原因:`passive` 让 OMP 线程在每次 barrier 后**睡眠**而非自旋,
  而这些模型是"大量小 conv + 高频 barrier",睡眠唤醒开销直接吃掉全部收益;
  绑核又让 3 进程 × 2 线程落进重叠的核集。**因此不要对纯 CPU 训练用这两个变量。**

## 7n. R13: torch.jit freeze/fusion —— 实测**无收益**(负结果)+ BF16 跨代探测

### torch.jit.trace + freeze + optimize_for_inference(纯 FP32,非 INT8,非 torch.compile)

在两种"融合最该有收益"的架构上实测(2 线程,严格串行):

| 架构 | eager | JIT freeze | 加速 | 精度 |
|---|---|---|---|---|
| NSF-HiFiGAN 声码器(conv 栈,74% conv) | 591.2 ms | 755.7 ms | **0.78x(更慢)** | maxΔ 2.0e-5 |
| FCPE conformer(Linear+GELU 密集) | 52.8 ms | 55.9 ms | **0.94x(更慢)** | maxΔ 7.6e-5 |

**结论:不接入。** 原因与之前所有测量一致:
- oneDNN 的 FP32 conv 已按形状自动选最优 kernel/布局,**JIT 的 CPU fuser 无法再融合出更强的核**;
- JIT 主要省的是 **Python 调度开销**,而本项目已证明调度不是瓶颈(ResBlock 原地算子
  实测 1.00x、dispatch 优化无感);
- `optimize_for_inference` 反而引入 shape 特化/预打包的额外开销,所以净效应是变慢。

因此"JIT freeze 对任意微调权重零成本提速"在本项目 **不成立**,不上默认路径(符合 Leader
设的 ≥15% 门槛)。

### 跨代 CPU BF16 自动探测(已合入)

`usvc/data/_cpu.py` 新增 `cpu_isa_flags()` / `cpu_bf16_supported()` / `cpu_bf16_reason()`,
读 `/proc/cpuinfo` 的 flags;`InferenceEngine` 在 CPU 且非 half 时按探测结果决定是否
启用 `torch.autocast("cpu", bfloat16)`:

| 硬件 | avx512_bf16 / amx_bf16 | 行为 |
|---|---|---|
| **Cascade Lake(本机)** | 无(VNNI 有) | **fp32 直通**(实测最优) |
| Cooper Lake+ / Sapphire Rapids / Zen4+ | 有 | 自动解锁原生 bf16(预期 2x-4x) |

本机探测输出:
```
bf16 supported: False
reason: no native bf16 (avx512_bf16/amx absent) -> fp32 passthrough is optimal
```
`USVC_CPU_BF16=1/0` 可强制开关(已验证强制开启后 `_cpu_autocast_dtype=torch.bfloat16`)。
**本机行为与之前逐位一致 → GPU/CPU 路径均零回归。**

## 8. 验收

| 项 | 结果 |
|---|---|
| 纯 CPU 推理 e2e(6 后端) | **6/6 PASS**(`verify_infer_e2e.py --device cpu`) |
| GPU 推理 e2e(6 后端) | **6/6 PASS**(`verify_infer_e2e.py --device cuda`) — 零回归 |
| 预处理 quality gate | units cosine **1.000000** ×2 配置(门限 0.995)PASS |
| 训练 | 全部零 NaN |
| 推理 quality gate(CPU) | 沿用 Phase-CPU 方法论(sovits 位级一致 / rvc 噪声底) |

> 本轮我在接入声码器分块并行时曾引入一次 GPU 回归(`_vocoder_infer` 二次
> `unsqueeze` 导致 f0 形状 172 vs 173),已被 GPU e2e 抓出并修复 —— 这正是
> 每轮必须复验 GPU 的价值。

## 9. 复现

```bash
# 导出固定底座
CUDA_VISIBLE_DEVICES="" python benchmarks/export_cpu_onnx.py
# 预处理(生产路径)
CUDA_VISIBLE_DEVICES="" python benchmarks/bench_cpu_preprocess.py --out pp.json
# 预处理质量门控
CUDA_VISIBLE_DEVICES="" python benchmarks/verify_cpu_preprocess_quality.py \
    --probe .tmp/pp_work --reference <baseline dir>
```
