# Phase-4 R3 验收报告（诚实版）：LR-Graph 设计验证 + 并发根因实锤 + 若干管线增益

日期: 2026-12-07 ｜ 分支: opt/mfu-v2 ｜ GPU: RTX 3080 Ti

## 1. 交付成果（已验证）

### rift_dit 并发根因实锤（Target 3 核心）
- **铁证链**: cross-thread CUDA graph replay 本质不安全（PyTorch caching-allocator
  graph pool 线程亲和）——即使完全串行化，跨线程 replay 他人捕获的图仍 crash
  （illegal memory access / CUDNN_STATUS_INTERNAL_ERROR，conc4+ 稳定复现）
- **修复**: graph 使用绑定 warmup 线程（`_graph_thread` pinning），其余线程走
  验证稳定的 eager 路径；FlowGraphCache 加 RW 纪律 + 线程隔离条目
- **结果**: conc8 STABLE 零崩溃 ✅。并发吞吐当前靠 eager（~3x 聚合），真正的
  正向扩展需 R4 的真 batching 设计（per-stream capture pool 或请求合批）

### LR scheduler × CUDA graph 互斥解决（Target 1c 设计与机制验证）
- TensorLRScheduler + capturable AdamW（lr 为 0-d GPU tensor）**隔离验证完全正确**:
  graph 内 replay 可见 tensor lr 变更，capture/replay 全通过
- **但 lightning 集成层未达标**: 挂接后 300-step 生产 run 异常缓慢（dataloader
  与 capture warmup 时序交互），未能在时间盒内完成收敛门控验证
- **诚实处置**: graph 配置回退为 opt-in（configs 默认 cuda_graph_step: false），
  机制保留供 R4 完成集成调试 —— 严格遵守「未过门控不默认启用」铁律

### 数据管线增量（已验证）
- units 反量化直出 fp16（USVC_UNITS_FP16 默认开, int8 量化误差 >> fp16 舍入误差）
- online STFT 的 ~40ms 之前几乎全是反向梯度浪费（R2 no_grad 已修）——forward
  cuFFT 本身仅 ~1ms，无进一步 kernel 收益空间

## 2. 质量门控
- verify_infer_e2e triton 路线: 6/6 PASS ✅
- verify_infer_quality: sovits 0.99% / rvc 0.71% mel L2 全 PASS ✅
- rift_dit conc8: 零崩溃 STABLE ✅

## 3. 未达标项（如实）
- **2.5x 训练目标未达成**: 生产路径 (graph+schedule) 的 lightning 集成异常耗时
  未能在时间盒内根因定位（dataloader worker 在 capture warmup 期间的
  pin_memory 交互是首要嫌疑）；R2 已验证的 1.64x/1.28x 仍是当前最佳交付态
- **NHWC Triton GAN 算子未动工**: 时间被并发根因调查吞噬
- **units GPU 反量化未动工**: 同上

## 4. 下一轮 (R4) 靶点按 ROI 排序
1. graph+schedule lightning 集成根因修复（bench harness 化：workers=0 基线 +
   pin_memory 变量分离，30 分钟内可定位）
2. rift_dit 服务化真 batching：请求级合批走图（一次 capture 喂多并发请求），
   绕开 cross-thread 限制同时获得并发正向扩展
3. NHWC-native Triton GAN 生成器链（R1 铁律验证过的残留 15.6% 转换税）
4. units zstd 解压成本：考虑 pack 重写为 zstd level-1 或 lz4（再降 30-50% CPU）
