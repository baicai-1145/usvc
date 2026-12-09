# usvc

统一 SVC（歌声转换）框架：共享预处理、可插拔后端、统一的训练与推理流程。从七个参考项目中提炼精华，零历史包袱的干净代码库。

**[English](README.md)** | **中文**

一个框架，七个后端：

| 后端 | 来源项目 | 类型 |
|------|---------|------|
| `ddsp6` | DDSP-SVC 6.x | DDSP + Rectified Flow |
| `diffusion` | Diffusion-SVC | DDPM（WaveNet 去噪器）|
| `rift_dit` | RIFT-SVC | Flow Matching（DiT）|
| `sovits` | so-vits-svc 4.1 | GAN（NSF HiFi-GAN）|
| `rvc` | RVC | GAN（NSF HiFi-GAN）|
| `reflow_vae` | DDSP-SVC reflow | Rectified Flow（独立）|
| `reflow_shallow` | — | 浅扩散增强器 |

`rvc` 和 `sovits` 支持通过 `reflow_shallow` 或 `diffusion` 增强器进行浅扩散增强。

## 安装

### Linux（NVIDIA CUDA）

```bash
# 1. 先装 CUDA 版 PyTorch
pip install torch --index-url https://download.pytorch.org/whl/cu128
# 2. 安装 usvc
pip install usvc
```

全步手写 CUDA Graph、`bf16`/`fp16` AMP、`channels_last`、单文件 `mmap` 数据集与可选手写 Triton 算子开箱即用——**零 `torch.compile` 依赖**（无编译等待，Windows 纯 PyTorch 同速）。运行 `usvc-checkenv` 验证。

### Windows（NVIDIA CUDA）

```bash
# 1. 先装 CUDA 版 PyTorch
pip install torch --index-url https://download.pytorch.org/whl/cu128
# 2. 安装 usvc（含可选 GUI）
pip install usvc[gui]
```

所有核心 GPU 加速（手写 CUDA Graph、`bf16`/`fp16` AMP、`channels_last`、实矩阵 STFT/iSTFT、packed 流式读取）均为**纯 PyTorch 实现，零 `torch.compile` 且不依赖 Triton**，Windows 开箱即享同等全速。

### Apple Silicon（macOS MLX）

```bash
pip install usvc mlx
```

原生支持 Apple Silicon（M1–M4）MLX 预处理、训练与推理：默认 `fp16`/`bf16` AMP、`mx.compile` 与面向机械盘/统一内存优化的单文件容器流式加载器（`MlxPackDataLoader`）。

### 纯 CPU（无需 GPU）

```bash
pip install usvc
```

全部 6 个推理后端（**6/6 PASS**，x86 AVX-512 CPU 可达实时）、全部 7 个训练后端（**7/7 零 NaN**）与多进程 CPU 预处理开箱即用，内置最优线程调度、静态 `weight_norm` 折叠与 `channels_last` 加速。

### 验证环境

```bash
usvc-checkenv
```

需要 Python ≥ 3.10。支持 NVIDIA GPU（推荐 Ampere+ 以启用 `bf16` 与 `channels_last`）、Apple Silicon（MLX）及纯 x86/ARM CPU。

### 预训练权重

基础模型（ContentVec、声码器、F0 提取器）在首次使用时**自动下载**，
无需手动配置。如需预下载或使用自定义路径，设置环境变量
``USVC_PRETRAINED_DIR``。

各 SVC 后端底模（用于微调）可从
[ModelScope](https://www.modelscope.cn/models/baicai1145/usvc-pretrained)
或 [HuggingFace](https://huggingface.co/baicai1145/usvc-pretrained) 下载：

| 目录 | 内容 |
|------|------|
| `pretrained/contentvec/` | ContentVec 编码器（HF 格式）|
| `pretrained/nsf_hifigan/` | PC-NSF-HiFiGAN 声码器 |
| `pretrained/hubert/` | HubertSoft（so-vits-svc 4.0）|
| `pretrained/rmvpe/` | RMVPE 基频提取器 |
| `pretrained/fcpe/` | FCPE 基频提取器 |
| `pretrained/base_models/` | 各后端底模（ddsp6/sovits/rvc/rift_dit/...）|

```bash
# 下载全部（可选——基础模型首次使用时自动下载）
# HuggingFace:
hf download baicai1145/usvc-pretrained --local-dir pretrained
# ModelScope:
modelscope download --model baicai1145/usvc-pretrained --local_dir pretrained
```

## 快速开始

### 推理

```bash
# 转换音频文件（任意后端）
usvc-infer input.wav \
    --config configs/sovits.yaml \
    --ckpt experiments/sovits/last.ckpt \
    --output output.wav \
    --trans 0

# 开启浅扩散增强
usvc-infer input.wav \
    --config configs/sovits.yaml \
    --ckpt experiments/sovits/last.ckpt \
    --shd \
    --reflow-config configs/reflow_shallow.yaml \
    --reflow-ckpt experiments/reflow_shallow/last.ckpt
```

### 训练

```bash
# 1. 整理音频 + 初始化元数据
usvc-preprocess init data/myds --src /path/to/raw --sr 44100 --hop 512

# 2. 提取特征（config-hash 去重：重复运行会跳过已完成的特征）
usvc-preprocess run data/myds --backend sovits --device cuda

# 3. 训练
usvc-train --config configs/sovits.yaml \
    --data-dir data/myds \
    --exp-dir experiments/sovits
```

## 性能基准

以下数据均基于真实 M4Singer 音频实测，全部通过严格质量门控（零 NaN、推理 mel L2 ≤ 5%、F0 偏差 ≤ 3%、零 `torch.compile`）。

### 1. NVIDIA RTX 4090 24GB（同口径全量复测，上游同步实测对照）

- **预处理（8,000 条 / 11.04 小时 M4Singer，`fcpe` + packed）**：**1,178× 实时**（35.8s）；对比同机 6 个原版项目默认预处理（`16.8×–55.5×`）加速 **21.2×–70.1×**；特征磁盘 `0.102 GB/h`（较原版 `1.32–2.10 GB/h` 缩小 **5.4×–8.5×**）。
- **训练（7/7 零 NaN，统一生产口径）** 与 **推理（6/6 PASS，`fp16` + CUDA Graph，5s 真实音频稳态）** — 同机对比零修改上游原生默认配置：

| 后端 | 相比原版预处理加速（`usvc` 1,178×） | 训练速度 | 相比原版训练加速 | 推理速度（RTF） | 相比原版推理加速 |
|------|----------------------------------|----------|------------------|-----------------|------------------|
| `reflow_vae` | **25.4×**（原版 46.3×） | **7,795× 实时** | **5.4×**（原版 1,440×） | **307× 实时**（0.0033） | **18×**（原版 16.9×） |
| `reflow_shallow` | —（共享预处理） | **7,609× 实时** | — | —（增强器） | — |
| `diffusion` | **65.1×**（原版 18.1×，crepe） | **3,497× 实时** | **2.4×**（原版 1,468×） | **110× 实时**（0.0091） | **42×**¹（原版 2.6×） |
| `rift_dit` | **39.0×**（原版 30.2×） | **3,326× 实时** | **7.2×**（原版 b16 465×）/ **6.1×**（原版 b64 默认档 549×²） | **168× 实时**（0.0059） | **32×**（原版 5.3×） |
| `ddsp6` | **21.2×**（原版 55.5×） | **2,180× 实时** | **1.6×**（原版 1,354×） | **74× 实时**（0.0136） | **1.8×**（原版 41.6×） |
| `rvc` | **29.3×**（原版 40.2×） | **1,093× 实时** | **98×**（原版 11.1×） | **349× 实时**（0.0029） | **113×**³（端到端）/ **22×**（纯合成口径 15.7×） |
| `sovits` | **70.1×**（原版 16.8×） | **919× 实时** | **219×**（原版 4.2×） | **382× 实时**（0.0026） | **9.8×**（原版 38.9×） |

> ¹ 原版 Diffusion-SVC 默认 100 次网络评估；usvc 为 20 步，按同评估数折算约 8×/步。
> ² 上游 RIFT-SVC 默认 `batch_size=64` 在 12GB 卡 OOM，**4090 24GB 首次可跑**（17.6 GB）：549× 比被迫降级 b16 的 465× 快 18%——大 batch 摊薄 launch 开销，但 usvc 同口径仍有 6.1× 优势。
> ³ 原版 RVC 端到端含逐次 rmvpe 加载（占 71% 时间），CLI ≈2.2s。
>
> **代际缩放观察**（上游未优化代码作为天然对照组）：原版项目的代际缩放训练仅 1.27×–2.25×（仅 GEMM 密集的 mel 域 flow 系接近吃满，GAN 判别器小卷积带宽-bound 只有 1.27–1.39×）；推理 0.76×–3.12×——**Diffusion-SVC 原版推理在 4090 上甚至不占优势**，fp32 WaveNet batch-1 是 latency-bound 小 GEMM，而新一代带宽仅 +10%。**24GB 显存在上游手中基本闲置**（训练占用全部 ≤9 GB），usvc 的 bf16 + CUDA Graph 显存饱和策略把这部分硬件红利全部兑现（训练统一 bf16 + 大 batch，推理全图化零 launch 开销）。完整数据见 `benchmarks/results/UPSTREAM_BASELINES_RTX4090.md` 与 `RTX4090_RESULTS.md`。

### 2. 纯 CPU（Xeon Gold 6248 6c/12t AVX-512 与 双路 EPYC 7532 64 核 / 8 NUMA AVX2，`CUDA_VISIBLE_DEVICES=""`）

- **预处理（400 条，`fcpe`）**：
  - **Xeon Gold 6248（6c/12t）**：`690.3s → 158.9s`（**12.74× 实时**，**4.34× 加速**），采用 `contentvec`+`tta2x` 结构去重、OpenVINO FP32 ContentVec & FCPE、mel/spec 共享 STFT 与 SMT 感知并发。
  - **双路 EPYC 7532（64 核 / 8 NUMA，15 GiB 内存）**：**`20.55× 实时`**（较旧版 4×1t 快 **3.0×**，内置内存 + NUMA 感知自适应调度防止多核低内存机器 OOM，并修复 `libgomp` `forkserver` 死锁）。
- **训练（7/7 零 NaN，CLI `--cpu-procs` 真同步 Local-SGD）** 与 **推理（6/6 PASS，常驻推理池 `--batch --cpu-procs`）**，内置跨代 CPU `avx512_bf16`/`amx_bf16` 硬件自动探测：

| 后端 | Xeon 训练（3×2t） | 双路 EPYC 7532 训练（4×8t / 2×8t） | Xeon 推理 | 推理加速 |
|------|-------------------|------------------------------------|-----------|----------|
| `reflow_shallow` | **15.46× 实时** | **25.51× 实时**（4×8t） | — | — |
| `reflow_vae` | **16.63× 实时**（`+jemalloc` 17.44×） | **22.96× 实时**（4×8t） | **2.08× 实时**（RTF 0.480） | 5.9× |
| `diffusion` | **5.01× 实时** | **13.55× 实时**（4×8t） | **1.78× 实时**（RTF 0.561） | 8.4× |
| `rift_dit` | **8.09× 实时** | **9.52× 实时**（4×8t） | **0.87× 实时**（RTF 1.154） | 15.7× |
| `ddsp6` | **5.76× 实时** | **较单进程 2.06×**（4×8t） | **1.51× 实时**（RTF 0.662） | 8.5× |
| `sovits` | **1.01× 实时** | **1.17× 实时**（2×8t，`+jemalloc` +7.4%） | **2.10× 实时**（池 3.31×） | 5.7× |
| `rvc` | **0.74× 实时** | **0.94× 实时**（2×8t） | **1.21× 实时**（RTF 0.828） | 3.7× |

### 3. Apple Silicon M4（MLX + 手写 Metal 融合核 + 外接 2T 机械硬盘）

- **预处理（1,500 条 / 2.06 小时，2T HDD）**：`490.9s → 65.43s`（**113.44× 实时**，**7.5× 加速**；单 `pack.bin`，特征体积 **23.6× 压缩** 至 `0.094 GB/h`，`units_cos mean = 0.9997`）。
- **推理（`fp16` + `mx.compile` + Metal 核，5s 音频，零 NaN，mel L2 ≤ 0.69%）**：`reflow_vae` **200.1×**、`ddsp6` **83.4×**、`frontend` **83.5×**、`rift_dit` **48.0×**、`vocoder` **40.5×**、`sovits` **36.3×**、`diffusion` **24.5×**、`rvc (48k)` **20.0×**（端到端 `convert()` 5s/15s 线性缩放：**14.0×–27.5× 实时**）。
- **训练（全 7 后端 2T HDD 流式加载，`bf16` + `mx.compile` + Metal 自定义 VJP，零 NaN）**：`reflow_shallow` **125.3×**、`reflow_vae` **122.6×**、`rift_dit` **118.3×**、`diffusion` **114.0×**、`ddsp6` **56.8×**、`sovits`（完整 GAN）**5.48×**、`rvc`（完整 GAN）**4.08×**（MPD 判别器反向实测 **2.93 TFLOPS**，逼近 M4 GPU 峰值）。

## 后端对比

| 后端 | 域 | 采样率 | Hop | 内容编码器 | 默认 F0 | 浅扩散 |
|------|-----|--------|-----|-----------|---------|--------|
| `ddsp6` | mel | 44.1k | 512 | ContentVec（TTA 2x）| FCPE | — |
| `diffusion` | mel | 44.1k | 512 | ContentVec | FCPE | — |
| `rift_dit` | mel | 44.1k | 512 | ContentVec（TTA 2x）| FCPE | — |
| `reflow_vae` | mel | 44.1k | 512 | ContentVec | FCPE | — |
| `sovits` | wav | 44.1k | 512 | ContentVec | FCPE | ✅ reflow / diffusion |
| `rvc` | wav | 48k | 480 | ContentVec | FCPE | ✅ reflow / diffusion |
| `reflow_shallow` | mel | 44.1k | 512 | —（以 sovits/rvc mel 为条件）| — | 本身是增强器 |

**mel 域**后端先采样 mel 频谱，再通过共享的 NSF HiFi-GAN 声码器重建音频。**wav 域**后端（sovits/rvc）直接用内置的 GAN 生成器生成音频。

## CLI 参考

```text
usvc-preprocess init   # 整理音频 + 初始化 meta.json
usvc-preprocess run    # 提取特征（units/f0/mel/rms）

usvc-train             # 训练任意后端

usvc-infer             # 离线推理（所有后端）
  --config        -c   后端配置 YAML
  --ckpt               模型权重
  --vocoder-dir        声码器目录（mel 域后端）
  --output        -o   输出路径
  --trans              变调（半音）
  --spk                说话人 ID
  --steps              采样步数（rift_dit / reflow / diffusion）
  --f0-method          rmvpe | fcpe（运行时覆盖）
  --noice-scale        GAN 噪声尺度（rvc/sovits）
  --formant-shift      共振峰偏移（半音）
  --vocal-register-shift   音区偏移（mel 域，半音）
  --resample-sr        输出重采样率
  --target-loudness    转换前 LUFS 响度归一化
  --rms-mix-rate       输出 RMS 包络匹配（0–1）
  --protect            RVC 源特征保护（0–0.5）
  --index-path         特征检索索引
  --cluster-path       聚类模型
  --shd                开启浅扩散（rvc/sovits）
  --reflow-config      Reflow 增强器配置
  --reflow-ckpt        Reflow 增强器权重
  --diffusion-config   Diffusion 增强器配置
  --diffusion-ckpt     Diffusion 增强器权重
  --k-step             浅扩散步数（20–1000）
  --t-start            Reflow ODE 起始时间（0–1）
  --ds-cfg             Rift-DiT DS 分类器自由引导
  --spk-cfg            Rift-DiT 说话人 CFG
  --skip-cfg           Rift-DiT skip CFG
```

## 致谢

本框架基于以下项目的工作构建：

- [DDSP-SVC](https://github.com/yxlllc/DDSP-SVC) — DDSP6、reflow、LYNXNet
- [Diffusion-SVC](https://github.com/CNChTu/Diffusion-SVC) — DDPM、WaveNet 去噪器
- [RIFT-SVC](https://github.com/Pur1zumu/RIFT-SVC) — Flow matching、DiT
- [so-vits-svc](https://github.com/svc-develop-team/so-vits-svc) — GAN、NSF HiFi-GAN
- [RVC](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) — GAN、ContentVec、检索
- [ContentVec](https://github.com/auspicious3000/contentvec) — 语音表征
- [NSF-HiFiGAN](https://github.com/openvpi/SingingVocoders) — 神经源滤波器声码器
- [RMVPE](https://github.com/yxliang20/RMVPE) / [FCPE](https://github.com/CNChTu/FCPE) — 基频提取

## 许可证

MIT
