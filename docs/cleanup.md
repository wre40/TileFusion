# TileFusion 架构清理与算子拆解计划

> 基于对 `src/`、`runtime/`、`frontend/`、`python/` 与 `CMakeLists.txt` 的全量审计，对照 [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md#L10-L18) 的六条核心哲学与 M1–M4 演进状态制定本清理计划。
>
> **执行状态（已归档主体）**：
> - **已完成**：P0.1–P0.4、P1.1–P1.4、P2.1–P2.3、Tier-2 高优先级全部拆解与中优先级 `BatchNormBackward` / `GroupNormBackward` 死 `dx` + `DequantW4` 拆解；全量 CTest（12/12）、本机 GPU 验证与 Linux/Windows CI（C++23 + Python 3.12/3.15t）已通过。
> - **暂缓/未做**：`AttentionBackwardOp` 预处理拆解（需先补充 `has_delta` / `skip_preprocess` 接口与 `[B, H_q, S_q]` 布局对齐）、低优先级 `RopeOp` / `MoeCombineOp` 拆解、以及第三节第 4 点的前端组合上移。

---

## 一、现状基线（已达标部分）

- **核心编译器依赖洁净（哲学 #1）**：`CMakeLists.txt` 中 `tilefusion`（`src/`）仅链接 `xclang::std`（C++23），零 `#include`，未链接 CUDA Driver、`ttn`、`asmjit`、LLVM 或 Python。
- **纯 POD 硬件规格（哲学 #1）**：`src/hardware.cppm` 中 `TargetHardware` 满足 `std::is_trivially_copyable_v`。
- **只读 SSA 图与别名机制（哲学 #3）**：`src/graph.cppm` 中 `Graph` 在 `GraphBuilder::finish()` 后冻结，原地变异通过 `GraphOutput::alias_input_ordinal` 表达。
- **解析式编译期调优（哲学 #5）**：`src/cost_model.cpp` 与 `src/lowering_tuner.cpp` 均无在线 autotune 或每卡 ML 拟合，每个核仅生成单个 artifact。

---

## 二、分层清理计划

### P0：多后端一致性与纯设备态/CUDAGraph 阻塞项

#### P0.1 消除训练与执行热路径的 Host-Device 同步（哲学 #4 / #6）
- **目标文件**：
  - `python/tilefusion/amp.py`（`GradScaler.get_scale`、`scale`、`unscale_`、`step`）
  - `python/tilefusion/optim/sgd.py`、`adamw.py`、`muon.py`、`lr_scheduler.py`
- **问题**：
  - `GradScaler` 在 `get_scale()` / `step()` 中调用 `.item()` 做 Host 侧分支，直接阻断 `CUDAGraph` 捕获。
  - 优化器 `__init__` 与 `LRScheduler.__init__` 对 tensor `lr` 调用 `.item()`。
- **改造方案**：
  1. `GradScaler` 的 `scale` 与 `found_inf` 保持纯设备侧张量；`step()` 改为调用设备侧条件更新（条件门控掩码/设备侧 skip 标志），仅在用户显式查询标量日志时才允许异步/延迟读取。
  2. 优化器与 `LRScheduler` 直接在设备端保存 1D `lr` 张量，移除 `__init__` 中的 `.item()`。

#### P0.2 消除前端 CUDA 默认设备与后端直连（哲学 #6）
- **目标文件**：
  - `frontend/src/tensor.cpp`（`g_tls_base_default_device`）
  - `frontend/src/tracer_internal.hpp`、`frontend/src/tracer.cpp`
  - `frontend/include/tilefusion/frontend/tensor.hpp`、`ops.hpp`、`init.hpp`、`optim.hpp`
  - `frontend/src/optim_pointwise.cpp`（`clip_grad_norm_`、`unscale_and_check_inf_`）
  - `frontend/src/sparse_host.cpp`（`SparseHostTable`）
- **改造方案**：
  1. 将默认设备从硬编码 `runtime::Device::cuda(0)` 改为统一的默认设备查询（无 CUDA 设备时回退 `Device::cpu()` 或由上下文决定）。
  2. `clip_grad_norm_`、`unscale_and_check_inf_` 从输入张量推导 `Device`，不再硬编码 `Device::cuda(0)`。
  3. `SparseHostTable` 改为通过 `runtime::backend_for(device)` 分发，移除 `runtime::cuda_backend(device_index_)` 直连。

#### P0.3 消除稳态执行路径的动态分配与全局同步（哲学 #4）
- **目标文件**：
  - `runtime/cuda/cuda_executor.cpp`（`CudaExecutable::execute_impl` 中 `needs_staging_copy`、`CudaBackend::acquire_workspace`、`copy_h2d` / `copy_d2h`）
  - `frontend/src/compiled_entry.cpp`（`run_compiled_entry` 非 CUDAGraph 路径输出分配）
  - `runtime/cuda/cuda_allocator.cpp`（`free_unused_cached`、`empty_cache`）
- **改造方案**：
  1. 将 `needs_staging_copy` 所需的临时缓冲纳入编译期 `MemoryPlan` / `ArenaPlan` 生命周期，消除 `execute_impl` 中的稳态 `backend_.allocate`。
  2. 为非 `CUDAGraph` 路径的 `run_compiled_entry` 提供可复用的输出 Arena 或预分配槽位，避免每次调用重新向分配器申请输出张量。
  3. 明确区分稳态热路径与显式维护接口：确保 `acquire_workspace` 在编译期静态确定上限，避免运行期扩容触发 `cuCtxSynchronize()`。

#### P0.4 清理 `nn/engram.py` 中的设备同步（哲学 #4）
- **目标文件**：`python/tilefusion/nn/engram.py`（`VocabCompressor.__init__`）
- **问题**：`VocabCompressor.__init__`（第 79 行）在未传 `compressed_vocab_size` 时调用 `lut_t.max().item()` 触发设备同步。
- **改造方案**：要求显式传入 `compressed_vocab_size` 或在 Host 构造 LUT 时直接记录上限，移除 `.item()` 同步。

---

### P1：消除 M1–M4 遗留双轨技术债

#### P1.1 废弃 `runtime` 旧 `HardwareSpec`，统一使用 `TargetHardware`（哲学 #1）
- **目标文件**：
  - `runtime/include/tilefusion/runtime/backend.hpp`（`struct HardwareSpec`）
  - `runtime/cuda/cuda_hardware_table.cpp`
  - `runtime/src/common.cpp`（`to_target_hardware`、`query_target_hardware`、`lookup_cuda_hardware_spec`）
  - `runtime/cpu/cpu_hardware_probe.cpp`（`probe_cpu_hardware_spec`）
  - `runtime/cpu/cpu_executor.cpp`（`CpuBackend::hardware_spec()`）
- **改造方案**：
  1. 删除 `runtime::HardwareSpec`，将 `Backend::hardware_spec()` 签名改为直接返回 `const tilefusion::TargetHardware&`（或值类型 `TargetHardware`）。
  2. `cuda_hardware_table.cpp` 直接填充 `TargetHardware`（`CudaHardwareDetail`）；`cpu_hardware_probe.cpp` 移除将 `TargetHardware` 反向降级为 `HardwareSpec` 的代码。
  3. 移除 `common.cpp` 中的 `to_target_hardware` 与 `lookup_cuda_hardware_spec` 过渡桩。

#### P1.2 清理 `CompiledKernelStep::ttir` 与 `KernelLaunchConfig` 双轨遗留（哲学 #1）
- **目标文件**：
  - `src/lowering.cppm`（`CompiledKernelStep::ttir`、`finish_ttir`、`KernelLaunchConfig::num_warps` / `num_stages`）
  - `src/lowering_score_reduce.cpp`、`src/lowering_moe.cpp`（仍在调用 `finish_ttir`）
  - `frontend/src/compiled_entry.cpp`（`build_ir_dump`）
- **改造方案**：
  1. 将 `lowering_score_reduce.cpp` 与 `lowering_moe.cpp` 中的 `finish_ttir` 迁移为 `finish_kernel`，使所有内核统一产出 `KernelArtifact`（`GpuKernelArtifact` / `CpuKernelArtifact`）。
  2. 删除 `CompiledKernelStep::ttir` 与 `finish_ttir`；删除 `KernelLaunchConfig` 顶层遗留的 `num_warps`、`num_stages`（统一走 `gpu_hints`）。
  3. 更新 `build_ir_dump`：按 `KernelArtifact` variant 分发打印 GPU TTIR 或 CPU UJIT/AsmJIT 摘要，修复 CPU 后端 IR dump 为空的问题。

#### P1.3 下沉 `src/cost_model.cpp` 硬编码硬件常数至 `TargetHardware`（哲学 #1）
- **目标文件**：
  - `src/hardware.cppm`
  - `src/cost_model.cpp`（`max_warps_per_cu`、`regs_per_cu`、`max_regs_per_thread`、`l2_latency_cycles`、`hbm_latency_cycles`、`arch_tc_ceiling` 等）
- **改造方案**：
  1. 将各后端（CPU/CUDA/ROCm/Ascend/Metal）的寄存器数、SIMD 通道/发射宽度、缓存延迟与峰值效率系数补齐到 `TargetHardware` 对应的 `*HardwareDetail` POD 结构中，由 `runtime` 探测层填充。
  2. `src/cost_model.cpp` 仅消费 `TargetHardware` 字段，彻底移除 `if (hw.is_cpu()) return 32;` 等硬编码魔数。

#### P1.4 泛化 `KernelProfileRecord`（哲学 #1 / #6）
- **目标文件**：`runtime/include/tilefusion/runtime/backend.hpp`、`runtime/cpu/cpu_executor.cpp`、`runtime/cuda/cuda_executor.cpp`
- **改造方案**：将 `KernelProfileRecord` 中的 CUDA 专属字段（`num_warps`、`num_stages`、`shared_bytes`、`gpu_time_ms`）重构为通用耗时/访存统计 + 可选后端扩展字段（如 `device_time_ms` 与 `std::variant` 后端指标）。

---

### P2：长期架构收敛

#### P2.1 解耦目标无关编译器模块中的 GPU 开关与假设（哲学 #1）
- **目标文件**：
  - `src/tile_ir.cppm`（`MemSyncScope`、`Tensor2dMakeOp::use_tma`）
  - `src/lowering.cppm`（`CompileOptions` 中的 `use_libdevice`、`enable_tma*`）
  - `src/fusion_plan.cpp`、`src/fusion_passes.cpp`、`src/lowering_tuner.cpp`（GPU warp/regs 默认回退）
- **改造方案**：
  1. 将 `CompileOptions` 中的 CUDA 专属选项收拢到 `GpuCompileOptions`（或后端策略配置）中。
  2. 将 `tile_ir` 的 `use_tma` 抽象为通用异步拷贝/预取提示，由后端降级决定是否映射为 TMA。
  3. 融合与调优辅助函数统一通过硬件无关的并行度/资源容量接口向 `TargetHardware` 查询，不写死 warp=4 / regs=255 等 GPU 默认值。

#### P2.2 消除运行时反向调用编译器规划器（哲学 #6）
- **目标文件**：`runtime/cuda/cuda_executor.cpp`（`CudaExecutable::resolve_dynamic_prepared` 中调用 `tilefusion::plan_dynamic_arena`）
- **改造方案**：将动态形状的符号化内存规划表达式在编译期由 `src/memory_plan.cpp` 完全生成为轻量闭式/分段偏移表，运行时仅做纯算术求值，不再调用 `plan_dynamic_arena`。

#### P2.3 将 `sparse_host` / `PinnedStagingRing` 泛化为通用异构 `HostExchangeChannel`（哲学 #1 / #6）
- **目标文件**：
  - `runtime/include/tilefusion/runtime/staging_ring.hpp`、`runtime/src/`（`PinnedStagingRing`）
  - `frontend/include/tilefusion/frontend/sparse_host.hpp`、`frontend/src/sparse_host.cpp`（`HostSparseTable`）
- **现状问题**：`PinnedStagingRing` 仅接收 `int device_ordinal`，`HostSparseTable` 内部直接写死 `runtime::cuda_backend(device_index_)` 与 `cuda_is_available()`，无法服务纯 CPU 后端及未来核显（iGPU）/异构加速器协同。
- **改造方案**：
  1. 将 `device_index_` / `device_ordinal_` 替换为通用 `runtime::Device`，统一经 `runtime::backend_for(target_device)` 获取流、事件与异步拷贝原语。
  2. 为纯 CPU / 统一内存设备（`target_device.is_cpu()` 等）增加零拷贝直通路径，跳过双份 DMA staging 中转。
  3. 预留通用 `HostExchangeChannel` 接口，为后续多设备异构交换（CPU / 核显 / 独显）与 `DeviceTopology`（`add_p2p_connect` / `HostBridge`）提供统一传输底座。

---

## 三、Tier-2 算子拆解与优化 Pass 融合分析

### 1. 拆解基本原则（遵循 `src/graph_opt_decompose.cpp` 不变量）
- **绝对不拆解的算子**：凡是依赖**片上 SRAM/寄存器单遍驻留**来避免 `O(N^2)` 或大中间张量 HBM 往返的融合原语，**严禁在图级强行拆解**，包括：
  - `AttentionOp` / `AttentionBackwardOp` 主体（Online Softmax 避免物化 `[S, S]` 注意力矩阵）
  - `ScoreReduceOp` / `ScoreReduceBackwardOp`（免物化分数矩阵的归约）
  - `SoftmaxOp`、`RmsNormOp`、`LayerNormOp`（单核内完成规约与归一化，避免多趟 HBM 读写）
  - `LinearCrossEntropyOp` / `LinearCrossEntropyBackwardOp`（分块避免物化 `[N, V]` logits）
  - `CrossEntropyOp(mean)`（valid mask 依赖同趟 `ignore_index` 判定）
- **应当拆解并融入优化 Pass 的算子**：
  1. **本身已跨核（Multi-Pass）或纯外层规约/逐元素**的算子，拆解后**不增加 HBM 流量与内核数**，反而能直接接入 `FusionPlanner`（点态融合、多输出归约融合）与 `lowering_pointwise` / `lowering_reduce`。
  2. **数学上等价于更通用原语（如 `MatmulOp` / `ReduceOp` / `LayerNormOp`）的特例**，拆解后可复用后端最强流水线（GEMM/UJIT 微内核）。

### 2. 可拆解算子清单与 Pass 融合方案

| 优先级 | 算子 (`src/ops.cppm`) | 触发条件 | 拆解目标（Tier-1 / 通用 Tier-2） | 融入的优化 Pass 与收益 |
| :--- | :--- | :--- | :--- | :--- |
| **高** | `AdaptiveAvgPool2dOp` / `AdaptiveAvgPool2dBackwardOp` | `out_h == 1 && out_w == 1`（Global Avg Pool） | 前向：`ReduceOp(sum, spatial_axes)` + `BinaryOp(mul, 1/HW)`；反向：`BroadcastOp` + `BinaryOp(mul, 1/HW)` | 前向接入 `multi_reduce_fusion` / `lowering_reduce`；反向直接与上游点态算子融合，省去专用 pool 内核。 |
| **高** | `AdaptiveAvgPool2dOp` | `in_h % out_h == 0 && in_w % out_w == 0` | 规范化重写为 `AvgPool2dOp` | 消除冗余语义，统一由 `AvgPool2d` 降级路径处理。 |
| **高** | `AvgPool2dOp` / `AvgPool2dBackwardOp` | `kernel == (H, W) && padding == 0` | 同 Global Avg Pool：`ReduceOp(sum)` + 点态缩放 | 复用 `lowering_reduce` 与点态 epilogue 融合。 |
| **高** | `Conv2dOp` / `Conv2dBackwardInputOp` / `Conv2dBackwardWeightOp` | `kernel == (1,1)`, `stride == (1,1)`, `padding == (0,0)`, `dilation == (1,1)`, `groups == 1`（NHWC） | `ReshapeOp` + `MatmulOp` + `ReshapeOp` | 直接接入 `Matmul + Bias/Act` epilogue 融合、CUDA TensorCore / CPU `ujit` GEMM 微内核，大幅减少 `lowering_conv.cpp` 特化分支与提升性能。 |
| **高** | `GroupNormOp` | `num_groups == 1` 或 `num_groups == C`（空间归约场景） | `num_groups == 1` 且空间展平等价时可规范化为 `LayerNormOp` | 复用 `LayerNormOp` 及其死输出拆解/融合路径（如 `LayerNorm + Residual`）。 |
| **中** | `BatchNormBackwardOp` / `GroupNormBackwardOp` | `dx` 死而 `dw`、`db` 存活（当前 `graph_opt_decompose.cpp` 仅处理了仅 `db` 存活） | 拆解为 `CastOp` + `BroadcastOp` + `BinaryOp` + `ReduceOp(sum)` | 与 `RmsNormBackwardOp`/`LayerNormBackwardOp` 保持一致，`dw`/`db` 双归约由 `FusionPlanner::run_multi_reduce_fusion` 合并为单核。 |
| **中** | `AttentionBackwardOp`（预处理部分） | 增加 `has_delta` / `skip_preprocess` 标志后 | 将 `delta = sum(dO * O, -1)` 拆出为 `BinaryOp(mul) + ReduceOp(sum)` | 解决 `graph_opt_decompose.cpp` 第 40 行注释提到的遗留缺口，使 `delta` 计算可与上游梯度点态融合。 |
| **中** | `DequantW4Op` | 下游未被 `W4A16 Matmul` 融合（独立反量化场景） | 拆为纯 Tier-1 位解包（`BinaryOp` 位移/掩码）+ `CastOp` + `BroadcastOp` + 仿射点态 | 直接并入 `lowering_pointwise` 与 CPU `ujit`，可与前后点态算子融合（若下游为 `MatmulOp` 则保留在折叠 Pass 中走量化 GEMM）。 |
| **低** | `RopeOp` | 未与 `AttentionOp` 融合，且前后存在可融合点态/QKV `SplitOp` | `SliceOp` + `BinaryOp(mul/sub/add)`（或配对索引重排） | 仅在 `FusionPlanner` 确认不引入额外 `ConcatOp` 写回时拆解，消除 `lowering_rope` 独立启动开销。 |
| **低** | `MoeCombineOp` | 当 `FusionPlanner` 支持 `Gather + Pointwise + Reduce` 融合或下游存在可融合残差/Norm 时 | `GatherOp(expert_out, inv_perm)` + `BroadcastOp` + `BinaryOp(mul)` + `ReduceOp(sum)` | 允许与下游残差 `Add` / `RmsNorm` 融合；在融合器未支持前暂保留为 Tier-2，避免多写一次中间张量。 |

### 3. Pass 执行顺序建议
在 `src/graph_opt.cpp` 的优化流水线中保持并扩展以下顺序：
1. **规范化重写 Pass（`graph_opt_fold` / `graph_opt_layout`）**：优先执行 `1x1 Conv2d -> Matmul`、`AdaptiveAvgPool -> AvgPool`、`GroupNorm(1) -> LayerNorm` 等高层次等价替换。
2. **多趟算子拆解 Pass（`graph_opt_decompose`）**：在 DCE 标记死输出后，拆解 `BatchNorm(infer)`、死 `dx` 的各 Norm 反向、`CrossEntropy(sum)`、`Global AvgPool`、`AttentionBackward` preprocess、`DequantW4`（非 GEMM 消费者）。
3. **代数化简与常量折叠 + DCE**：清理拆解产生的新死节点、冗余 `CastOp`/`BroadcastOp`/`ReshapeOp`。
4. **融合规划（`FusionPlanner`）**：将拆解出的点态与规约子图并入相邻聚类（`pointwise`、`multi_reduce`、`matmul` epilogue）。

### 4. 前端组合上移 vs 编译器 Tier-2 锚点边界
对于拆解后不再依赖专用核内 SRAM 驻留的算子，应进一步评估是否**直接上移至 `frontend/` 用 Tier-1 原语组合**，从而让 `src/` 彻底瘦身并自动获得多后端支持与前端 Autograd：
- **适合上移至前端的终态等价算子**（不参与图级高阶折叠）：
  - `1x1` 无 stride/padding 卷积（前端直接发射 `ReshapeOp + MatmulOp`）
  - `AdaptiveAvgPool2d` 在 `output_size == (1, 1)` 时的 Global Avg Pool（前端直接发射 `ReduceOp(sum) + BinaryOp(mul)`，反向由 Autograd 自动微分得到）
  - `SampleTokensOp` 的 `greedy` 路径（前端直接映射为 `TopKOp(k=1)`）
  - `MaxPool2dBackwardOp`（长期可评估用 `ScatterAddOp` 表达）
- **必须保留在 `src/` 的结构/折叠锚点**：
  - 依赖单核片上驻留防 HBM 爆炸的原语（`Attention*`、`ScoreReduce*`、`Softmax`、`RmsNorm`、`LayerNorm`、`GroupNorm`、`LinearCrossEntropy*`、`CrossEntropy`、`Moe*`、`TopK`）
  - 参与图级高阶模式折叠/量化融合的算子（如 `Conv2d + BatchNorm` 权重折叠、`DequantW4Op + MatmulOp` W4A16 融合），避免前端过早拆碎导致 `graph_opt_fold` 无法匹配。

---

## 四、验证标准

1. **核心编译器洁净度**：`rg "#include" src/` 为零结果；`tilefusion` 目标不新增任何外部链接依赖。
2. **全量单测**：每次 P0/P1 子阶段完成后，运行 C++ 核心/前端单测及 CPU/CUDA 执行测试，确认无回归。
3. **算子拆解正确性与性能验证**：对新增拆解规则（如 `1x1 Conv2d -> Matmul`、`Global AvgPool -> Reduce+Mul`、`BatchNormBackward` 死 `dx`），补充前/反向数值等价测试与 kernel launch 计数断言（确认不增加额外内核启动或 HBM 往返）。
