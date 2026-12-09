# 上游 SVC 项目原生 Baseline 实测（RTX 4090 24GB）+ usvc 对比

**口径说明**：本文所有数字都是本机实测，不是引用值。测量方法与 `UPSTREAM_BASELINES_3080TI.md` 完全对齐（同一套上游 checkout/venv/命令/数据集/解析口径），3080Ti 对照数字直接引自该文档。

- GPU：NVIDIA RTX 4090 24 GB（sm_89，24564 MiB），单卡**严格串行**（同一时刻只有一个 GPU 任务）
- 环境：与 3080Ti 版完全相同——Python 3.12.11 + torch 2.13.0+cu132，各项目 venv 原样复用（零新增兼容补丁）
- 上游仓库：`/root/upstream_baselines/{ddsp6, reflow_vae, diffusion, rift_dit, sovits, rvc}`，**源码零修改**（本轮新增的资产层修复逐条见 §5）
- 数据集：**420 条真实 M4Singer wav（同一批 stem，从 sovits `filelists/train.txt`+`val.txt` 恢复名单）**，44.1 kHz mono，六个项目共用（软链接）
  - ⚠️ **数据集重建说明**：原始 `data/m4s_wav` 已丢失，本轮从当前 `flac/` 重建；当前 flac 是**未做响度归一化/裁剪的版本**，420 clips 合计 **2636.3 s**（3080Ti 版为 flac_norm 归一化后的 2560.7 s）。**相同 420 条音频内容**，预处理的 x-rt 按各自时长归一所以直接可比；训练/推理 x-rt 与音频总时长无关。推理输入使用**幸存的原始 `test_10s.wav`（6.755 s，bit-exact 同一条）**，与 3080Ti 完全一致。
- 推理输入：`data/test_10s.wav` = `2001_0` 归一化版（6.755 s 有效内容）

指标定义（与 3080Ti 版相同）：预处理/训练/推理 x-rt、RTF、稳态口径（跳 warmup）、磁盘 du。

---

## 1. 预处理 Baseline（各上游原生脚本，420 clips）

| 项目 | 原生脚本 | F0 / Encoder | wall | **x-rt** | 磁盘 | GB/音频·h | 峰值显存 | vs 3080Ti x-rt |
|---|---|---|---|---|---|---|---|---|
| DDSP-SVC 6.3 | `preprocess.py -c configs/reflow_bench.yaml -j 2` | rmvpe / contentvec768l12**tta2x** | 47.5 s | **55.5×** | 1.166 GB | 1.592 | 4.61 GB | 39.8× → **1.39×** |
| ReFlow-VAE-SVC | `preprocess.py -c configs/bench.yaml` | rmvpe / contentvec768l12 | 56.9 s | **46.3×** | 1.167 GB | 1.594 | 2.79 GB | 35.7× → **1.30×** |
| Diffusion-SVC | `preprocess.py -c configs/bench.yaml` | **crepe** / contentvec768l12 | 145.8 s | **18.1×** | 1.166 GB | 1.592 | 3.19 GB | 9.3× → **1.95×** |
| RIFT-SVC | `scripts/prepare_{data_meta,mel,rms,f0,cvec}.py` | rmvpe / content-vec-best | 87.3 s | **30.2×** | 1.161 GB | 1.586 | 4.03 GB | 27.7× → **1.09×** |
| so-vits-svc 4.1 | `resample.py` → `preprocess_flist_config.py` → `preprocess_hubert_f0.py`（4 进程） | rmvpe / contentvec768l12 | 156.5 s | **16.8×** | 1.536 GB | 2.097 | 8.83 GB | 12.8× → **1.31×** |
| RVC (40k v2) | `train.preprocess` → `extract_f0` → `extract_hubert_feature` | rmvpe / hubert_base | 65.6 s | **40.2×** | 0.967 GB | 1.321 | 2.91 GB | 28.8× → **1.40×** |

要点：

1. **预处理代际缩放只有 1.1×–2.0×**：这些管线的瓶颈是 CPU 侧音频解码/切片/STFT 与模型加载开销（420 clips 小批次摊不掉启动成本），GPU 特征提取只占一部分。最快的 Diffusion crepe（GPU 重计算）反而拿到最大的 1.95×。
2. 磁盘体积与 3080Ti 略有差异（1.166 vs 1.055 GB），因为当前 flac 源时长多 3%（归一化版本差异，见顶部说明）；GB/音频·h 口径已按时长归一，结构一致。
3. RVC hubert_base 特征提取是 GPU 单进程，1.40× 基本是 contentvec/hubert 类 transformer 编码器的真实代差。

## 2. 训练 Baseline（各上游原生训练循环，默认配置）

| 项目 | 原生命令 | batch / segment | 精度 | **ms/step** | **x-rt** | 峰值显存 | vs 3080Ti x-rt |
|---|---|---|---|---|---|---|---|
| DDSP-SVC 6.3 | `train_reflow.py -c configs/reflow_bench.yaml` | 48 / 2.0 s | fp16 AMP（上游默认） | **70.9** | **1354×** | 4.36 GB | 662× → **2.04×** |
| ReFlow-VAE-SVC | `train.py -c configs/bench.yaml` | 48 / 2.0 s | fp32（上游默认） | **66.7** | **1440×** | 4.59 GB | 639× → **2.25×** |
| Diffusion-SVC | `train.py -c configs/bench.yaml` | 48 / 2.0 s | fp32（上游默认） | **65.4** | **1468×** | 4.41 GB | 683× → **2.15×** |
| RIFT-SVC | `train.py --config-name finetune model=dit-768-12`（b16） | 16 / 2.97 s | bf16-mixed（上游硬编码） | **102.1** | **465×** | 7.17 GB | 300× → **1.55×** |
| RIFT-SVC（**b64 默认档，24G 可行加测**） | 同上但 `batch_size_per_gpu=64`（上游 README 默认值） | 64 / 2.97 s | bf16-mixed | **346.0** | **549×** | 17.62 GB | （12G OOM，无对照） |
| so-vits-svc 4.1 | `train.py -c configs/config.json -m 44k` | 6 / 0.232 s | fp32（上游 fp16_run=false） | **330.3** | **4.2×** | 9.0 GB | 3.3× → **1.27×** |
| RVC (v2 40k) | `train.train -e m4s -sr 40k -f0 1 -bs 8 -v v2` | 8 / 0.363 s | fp16-mixed（sm89 自动选型，同 sm86 判定） | **262.6** | **11.1×** | 8.42 GB | 8.0× → **1.39×** |

要点：

1. **mel 域 flow 系（ddsp6/reflow/diffusion）拿到 2.0×–2.25× 近乎满额代际缩放**——它们 GEMM 占比高、fp16/fp32 tensor-core 路径直接受益于 Ada 的峰值翻倍。上游默认 batch=48 在 4090 上依然只吃 4.4–4.6 GB（24GB 的 18%），说明上游默认值是为小卡设计的，**显存远未饱和，吞吐是算力/带宽顶点**。
2. **RIFT-SVC 上游默认 `batch_size_per_gpu=64` 在 24GB 上首次可跑**（17.6 GB）：549× rt，比 b16 的 465× 高 18%——大 batch 摊薄了 launch-bound 开销。但按同 batch 比，b16 的代际缩放只有 1.55×（DiT ConvMLP 逐帧小 kernel 占比高）。
3. **两个 GAN 项目缩放最小**：sovits 1.27×（fp32、显存带宽+小 kernel 主导）、RVC 1.39×。GAN 步含 MPD/MSD 多判别器的大量小卷积，GEMM 占比低——这与 usvc GPU-v4 在 3080Ti 上的账本结论一致（compute-class 只占一半）。

## 3. 推理 Baseline（各上游原生推理路径，同一条 test_10s.wav 6.755 s，稳态跳 warmup）

| 项目 | 默认步数 / solver | **稳态推理** | **x-rt** | RTF | 峰值显存 | 加载 | vs 3080Ti x-rt |
|---|---|---|---|---|---|---|---|
| DDSP-SVC 6.3 | 50 step / euler | **162 ms** | **41.6×** | 0.024 | 0.81 GB | 3.7 s（首次含特征） | 32.5× → **1.28×** |
| ReFlow-VAE-SVC | 50 step / euler | **400 ms** | **16.9×** | 0.059 | 0.81 GB | 3.5 s | 11.5× → **1.47×** |
| Diffusion-SVC | 1000 步 / speedup 10 / dpm-solver（=100 网络评估） | **2 586 ms** | **2.6×** | 0.383 | 2.07 GB | 7.6 s | 3.4× → **0.76×** ⚠️ |
| RIFT-SVC | 32 step，ds-cfg 0.2 / spk-cfg 0.8，fp16 | **1 265 ms** | **5.3×** | 0.187 | 1.06 GB | 2.8 s | 1.7× → **3.12×** |
| so-vits-svc 4.1 | 单次前向（无浅扩散） | **174 ms** | **38.9×** | 0.026 | 0.88 GB | 3.2 s | 26.1× → **1.49×** |
| RVC (v2 40k) | 单次前向 + rmvpe，无 index | **见下** | — | — | 0.75 GB | — | — |

**RVC 口径细分**（与 3080Ti 文档 §3.75 的坑一致，必须拆开看）：

| 口径 | 4090 | 3080Ti | 代际比 |
|---|---|---|---|
| `vc_single` 进程内稳态（hubert+rmvpe 已加载） | **53 ms（127.6× rt, RTF 0.0078）** | —（未单列） | — |
| CLI 端到端单次（含特征/f0/合成拆解） | 特征 0.17s + F0 **1.57s** + 合成 **0.43s** | 特征 0.21s + F0 **1.96s** + 合成 **0.74s** | F0 1.25× / **合成 1.72×** |
| CLI 每次完整调用（含 rmvpe 逐次加载，3080Ti 的 2.88s 口径） | **≈2.2 s（3.1× rt）** | 2.88 s（2.3× rt） | 1.31× |

要点：

1. **RIFT-SVC 推理代际收益最大（3.12×）**——fp16 DiT 是 tensor-core GEMM 主场，4090 的 fp16 峰值是 3080Ti 的 ~2.4 倍，加上 launch-bound 小 kernel 的时钟提升。
2. **Diffusion-SVC 反而变慢（0.76×）**：20 层 WaveNet 的 fp32 膨胀卷积是**纯带宽/latency-bound 小 GEMM**，batch=1 推理时每张量只有几百 KB——4090 与 3080Ti 的 DRAM 带宽几乎相同（1008 vs 912 GB/s，+10%），而小 kernel 启动/调度开销不因算力翻倍而减少。该现象与 usvc GPU-v4 的死路登记一致（推理侧 ODE solver 步循环不可缩放）。
3. RVC 的生成器合成段（0.43s）拿到 1.72×，与 usvc 侧 rvc 推理（149×→349×, 2.34×）同向但更小——上游没有 CUDA Graph，launch 开销占比更高。

---

## 4. usvc vs 上游（同机 4090 加速比对照）

usvc 侧数字引自 `benchmarks/results/RTX4090_RESULTS.md`（同一张卡、同一 torch、严格串行实测）。

### 4.1 训练

| 后端 | 上游原生 x-rt（4090） | usvc x-rt（4090, A 档） | **加速比** | 上游峰值显存 | usvc 峰值显存 |
|---|---|---|---|---|---|
| `reflow_vae` | 1 440× | **7 795×** | **5.4×** | 4.59 GB | 13.1 GB |
| `diffusion` | 1 468× | **3 497×** | **2.4×** | 4.41 GB | 12.2 GB |
| `rift_dit` | 465×（b16）/ 549×（b64 默认） | **3 326×** | **7.2× / 6.1×** | 7.17 GB | 8.9 GB |
| `ddsp6` | 1 354× | **2 180×** | **1.6×** | 4.36 GB | 9.6 GB |
| `sovits` | 4.2× | **919×** | **219×** | 9.0 GB | 11.1 GB |
| `rvc` | 11.1× | **1 093×** | **98×** | 8.42 GB | 13.3 GB |

**读法**（与 3080Ti 版相同结论，在 4090 上进一步放大）：

- 加速比的构成没变：上游默认 batch 太小（48/8/6）只吃到 4–9 GB 显存，usvc 用 bf16 + 全步 CUDA Graph + 激活压缩把 batch 推到显存饱和区（b96–b320），吞吐放大 1.6×–219×。
- **4090 上 usvc 的相对优势比 3080Ti 更大**（如 sovits 219× vs 3080Ti 的 108×）：因为上游 fp32/小 batch 路线吃不满 Ada 的 tensor core 增量，而 usvc 的 bf16+graph 路线几乎拿到满额 2.4× 代差（919/382.6=2.40）。
- ddsp6 依然只有 1.6×：它上游 batch 48 已接近吞吐甜点，且 LYNXNet 的 GEMM 效率在上游已经较高。

### 4.2 推理

| 后端 | 上游默认口径 x-rt（4090） | usvc x-rt（4090） | **加速比** | 备注 |
|---|---|---|---|---|
| `sovits` | 38.9×（单次前向） | **382×** | **9.8×** | fp16 + CUDA Graph + 融合 vocoder |
| `rvc` | 3.1×（端到端含 rmvpe 加载）/ 合成口径 15.7× | **349×** | **113× / 22×** | rmvpe 逐次加载占上游 71% 时间 |
| `reflow_vae` | 16.9×（50 步） | **307×** | **18×** | 同 50 步口径 |
| `rift_dit` | 5.3×（32 步双 CFG） | **168×** | **32×** | usvc 12 步 + skip-cfg，结构性+kernel 混合收益 |
| `diffusion` | 2.6×（100 网络评估） | **110×**（20 步） | **42×** | usvc 步数更少 + Triton dwconv；按同评估数折算 ≈8×/步 |
| `ddsp6` | 41.6×（50 步） | **73.6×**（10 步） | **1.8×**（按步折算 ≈3.5×/步） | usvc 默认步数少 5× |

### 4.3 预处理

usvc 预处理为 8000 clips/11.04h 大批次口径（**1178× rt**，RTX4090_RESULTS.md），上游为 420 clips 小批次，**不能直接比 wall/x-rt**（小批次摊不掉进程启动+模型加载）。可比的磁盘口径：

| 口径 | 上游原生（4090 实测） | usvc |
|---|---|---|
| 特征磁盘 GB/音频·h | 1.32–2.10（6 项目） | **0.246 GB/音频·h（含打包音频）/ 0.102 特征-only** |
| 小文件数 | 420 clips → 1 680–4 200 个散文件 | 单一 packed 容器（pack.bin+pack.idx） |
| 磁盘效率比 | — | **5.4×–8.5× 更小** |

## 5. 4090 代际缩放观察（上游项目吃到了多少代差）

| 环节 | 代际缩放范围 | 吃到满额（~2.4×）的 | 没吃到的原因 |
|---|---|---|---|
| 训练 | 1.27×–2.25× | reflow_vae 2.25×、diffusion 2.15×、ddsp6 2.04× | GAN 系（1.27–1.39×）：判别器小卷积+元素级操作带宽-bound；RIFT b16（1.55×）：ConvMLP 逐帧小 kernel launch-bound |
| 预处理 | 1.09×–1.95× | 无 | CPU 解码/切片/STFT + 模型加载占大头；GPU 密集的 crepe 反而最高（1.95×） |
| 推理 | 0.76×–3.12× | rift_dit 3.12×（fp16 tensor-core 超线性，含 cache/clock 红利） | diffusion 0.76× **倒退**：fp32 WaveNet batch-1 推理是 latency-bound 小 GEMM，4090 带宽只 +10%；sovits/ddsp6/reflow 1.28×–1.49×：同样的 launch/latency 墙 |

**关键结论**：
1. **代际红利高度依赖工作负载类型**：GEMM 密集+大 batch（训练、RIFT fp16 推理）吃 2.0×–3.1×；小 kernel/带宽/latency-bound（GAN 训练、ODE solver 步循环、batch-1 推理）只有 1.0×–1.5× 甚至倒退。
2. **上游默认配置在 24GB 卡上更加浪费**：训练显存占用全部 ≤9 GB（除 RIFT b64 17.6G），24GB 的 60–80% 闲置。usvc 的显存饱和策略在 4090 上的相对优势被进一步放大（sovits 训练加速比 108×→219×）。
3. RIFT b64 在 24GB 首次可跑（17.6GB）且比 b16 快 18%——但即便用上游最优 batch，usvc 仍有 6.1× 训练加速。
4. Diffusion-SVC 推理在 4090 上变慢（0.76×）警示：**纯移植不做算子级优化时，新卡不一定更快**；这也是 usvc 做 Triton dwconv/CUDA Graph 的价值锚点。

## 6. 本轮新增资产层修复记录（逐条，源码零修改不变）

| # | 问题 | 处理 |
|---|---|---|
| 1 | `assets/`、`data/` 在 3080Ti 实测后被清空 | 全部重建：420 wavs 按 sovits filelists 精确名单重转；`test_10s.wav` 复用 rvc/ 幸存的原件（bit-exact） |
| 2 | fairseq contentvec `checkpoint_best_legacy_500.pt` 缺失 | HF `innnky/contentvec` 重新下载（190MB） |
| 3 | DDSP-SVC 系 vocoder 格式：`nsf_hifigan/model` 需要**裸 generator 键**（`m_source/noise_convs`，非 PC 版 source_conv），openvpi ckpt 是 Lightning 嵌套格式且为 PC 变体 | 用 RIFT-SVC-modules 的 `nsf_hifigan_44.1k_hop512_128bin_2024.02/model.ckpt`（同架构 44.1k/512/128bin）解包重存为 `{'generator': ...}`；训练 val 崩溃（`KeyError: 'generator'`）同步修复 |
| 4 | sovits rmvpe 缺 `unet.tf.*` 键：`usvc/pretrained/rmvpe` 与 RVC 的 rmvpe.pt 都是**精简版**（741 键，无 transformer 段） | 用 RIFT-SVC-modules 的完整版 rmvpe（801 键含 tf 段，368MB） |
| 5 | RVC `logs/m4s/config.json`+`filelist.txt` 缺失（train.train 硬依赖） | 按 3080Ti 文档 §5.16 同样方式用上游 `configs/v1/40k.json` 模板+切片清单生成 |
| 6 | RIFT 推理 ckpt 缺 `spk_embed` | 同 3080Ti 文档 §5.12：null_spk_embed 复制 119 份（spk2idx 全表）另存 `rift_infer.ckpt`，仅推理用 |
| 7 | reflow_vae/diffusion 无官方对应架构 ckpt | 同 3080Ti 文档 §5.18：用上游模型类构造同结构随机权重 ckpt（只用于计时，kernel 形状/显存与真实模型一致） |
| 8 | usvc 本地 `pretrained/rift_dit/dit-768-12.ckpt` 是转换格式（264MB, keys 带 `model.` 前缀）而非上游原生 | 从 HF `Pur1zumu/RIFT-SVC-pretrained` 下载原生 `pretrain-v3_dit-768-12.ckpt`（529MB） |

## 7. 原始数据

- 每项指标 JSON：`/root/upstream_baselines/results/{pp,train,infer}_<proj>_4090.json`（含 rift_dit_b64 加测）
- 上游原始日志：`/root/upstream_baselines/results/logs/*_4090.log`
- 测量驱动（本轮新建，未污染上游）：`/root/upstream_baselines/run_pp_4090.py`、`run_train_4090.py`、`infer_meas_*.py`、`build_ckpt_one.py`

## 8. 已知测量偏差（诚实声明）

1. **数据集时长差异**：420 clips 相同但源 flac 未归一化（2636.3s vs 3080Ti 2560.7s，+3%）。预处理 x-rt 按时长归一不受影响；训练/推理与总时长无关；磁盘 GB/h 口径已归一。
2. **推理输入**：`test_10s.wav` 是 3080Ti 原件 bit-exact 复用（6.755s），此项零偏差。
3. **训练 budget 尾差**：300s budget 的稳态取 epochs 2+/batch/s 中位数，与 3080Ti 版解析逻辑逐行一致。
4. ddsp6 首轮因 vocoder 格式问题在 val 点退出（2000 步已远超稳态），重测后全 budget 数字一致（70.9ms/step 不变），已采用重测版。
5. RVC 推理的"进程内稳态 53ms"与"CLI 端到端 2.2s"差异极大：前者不含 hubert/rmvpe 加载，后者每次重新加载。对比表中两个口径都列出，与上游对比时用 CLI 口径（2.88s→2.2s）。
