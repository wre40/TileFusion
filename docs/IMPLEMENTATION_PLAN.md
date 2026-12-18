# TileFusion 架构边界与演进实施计划

> **状态**：**Phase M1–M4 已完成，当前重心转向多后端（M5）与开发体验（DX），Codegen 作为远期愿景在重构时预留抽象**  
> **关联文档**：[OVERVIEW.md](OVERVIEW.md)、[BEST_PRACTICES.md](BEST_PRACTICES.md)、[API_GUIDE.md](API_GUIDE.md)、[DSL_GUIDE.md](DSL_GUIDE.md)、[GRAPH_DECOMPOSITION_PLAN.md](GRAPH_DECOMPOSITION_PLAN.md)

---

## 1. 框架哲学与硬性设计边界

全方案严格恪守 TileFusion 六条核心哲学：

1. **核心编译器绝对洁净（`src/` = `tilefusion::tilefusion`）**：纯 C++23 模块（仅 `import std;`），零外部依赖（严禁链接 CUDA Driver、`ttn`、LLVM、Python 或 cuBLAS/cuDNN）；硬件特性仅通过**纯 POD 物理规格结构 `TargetHardware`** 流入 `src/`。
2. **最小通用原语 + Pass 驱动**：严禁引入模型特化黑盒算子（如 `FusedAdaLNDiTBlockOp`、`FusedConvMishGNOp`）；坚持三层算子体系（Tier 1 正交原语 + Tier 2 通用结构锚点 + Tier 3 `CustomOp`），全部优化由通用图重写、融合与降级 Pass 驱动。
3. **只读 SSA 图 + 全图连续优先（Contiguous-First）**：`Graph` 冻结后不可变，所有分析/优化/规划 Pass 纯函数式运行；原地变异、参数更新、学习率状态同步与内存复用全部通过边界 `alias_input_ordinal` 与编译期 `MemoryPlan` 表达。
4. **静态显存确定性与 100% `CUDAGraph` 兼容**：所有融合、批处理、水平合乘、多流并发与学习率输入均保证 `ArenaPlan` 生命周期静态封闭，稳态零动态分配、零 Host-Device 同步。
5. **零在线试跑 + 零每卡离线 ML 拟合**：守住亚秒级冷编译体验——每个核只发 **1 次 TTIR**，严禁 `max-autotune` 式真机多候选试跑；不依赖卡场扫频拟合权重，仅凭公开硬件规格表 + 第一性原理微架构方程跨代泛化。
6. **编译器重分析、后端薄执行、训练步纯设备态**：图语义分析、内存生命周期与捐赠、多流同步拓扑、物理代价计算全部归口核心编译器；CUDA 后端仅做硬件探测、缓存编译与驱动发射；训练步抽象为接收显式设备输入（含 1D `lr`）、更新内部持久化状态、选择性输出指标的纯设备侧函数。

---

## 2. 目标总体架构

```mermaid
flowchart TD
    subgraph USER ["Python / C++ 前端 (tilefusion_frontend + python/tilefusion)"]
        STEP["train_step(A, B, C, ..., lr: Tensor[S]) -> optional outputs"]
        OPT["Optimizer (内部持有持久化 1D _lr_buffer[S] 与 _step_buffer[G])"]
        SCHED["无同步 LRScheduler (异步写入/返回 1D lr Tensor, 零 .item())"]
        SCHED -->|"1D lr Tensor"| STEP
        STEP -->|"opt.step(lr, zero_grad=True)"| OPT
    end

    subgraph CORE ["src/ -> tilefusion::tilefusion (纯 C++23 import std;, 零外部依赖)"]
        M_CORE["tilefusion.core (Handles, DType, DimExpr, TensorDesc)"]
        M_HW["tilefusion.hardware (纯 POD TargetHardware 物理规格 + 能力位)"]
        M_OPS["tilefusion.ops (Tier 1/2/3 + OpTraits)"]
        M_COST["tilefusion.cost (第一性原理 5-Pipe Roofline + Little's Law 统一引擎)"]
        M_GRAPH["tilefusion.graph (Graph, verify, 固定点 PassManager + O(1) CSE)"]
        M_FUSION["tilefusion.fusion (代价驱动 F1-F4 + 零拷贝水平 GEMM + Gather 融合)"]
        M_LOWER["tilefusion.lowering (TTIR 降级 + 统一 Cost Tuner + 关键路径多 Lane 调度)"]
        M_MEM["tilefusion.memory (生命周期 / 并发扩展 / 别名冒险 / 广义 Donation / ArenaPlan)"]

        M_CORE --> M_OPS --> M_GRAPH
        M_CORE --> M_HW --> M_COST
        M_OPS --> M_COST
        M_COST --> M_GRAPH
        M_GRAPH --> M_FUSION
        M_COST --> M_FUSION
        M_FUSION --> M_LOWER
        M_COST --> M_LOWER
        M_LOWER --> M_MEM
    end

    subgraph CUDA_RT ["runtime/cuda/ -> tilefusion_runtime (Driver-Only 极薄后端)"]
        C_HW["cuda_hardware_table (纯 SKU 物理表 + Driver 实测覆盖)"]
        C_CACHE["cuda_kernel_cache (ttn 并行编译 + L1/L2 缓存 + res.shared 静态保险丝)"]
        C_ALLOC["cuda_allocator + cuda_staging_ring (捕获感知池 + GraphMemPool + 异步 DMA)"]
        C_EXEC["cuda_executor (仅消费 CompiledProgram: Workspace / 模板发射 / 多流 / CUDAGraph)"]

        C_HW -->|"纯 POD TargetHardware"| M_HW
        M_MEM -->|"自包含 CompiledProgram"| C_CACHE
        M_MEM --> C_EXEC
        C_CACHE --> C_EXEC
        C_ALLOC --> C_EXEC
    end

    OPT --> M_GRAPH
    STEP --> C_EXEC
```

---

## 3. 多后端与 CPU 演进路线总览（Phase M1–M6）

严格遵循上述六条哲学，下一阶段面向 CPU 及异构 NPU/GPU（昇腾 Ascend、AMD ROCm、Apple Metal）的多后端演进与激进 Tile-IR 优化拆分为 **Phase M1–M6**：

```mermaid
flowchart LR
    M1["Phase M1 (已完成)\n多厂商硬件抽象与\n分架构代价模型"] --> M2["Phase M2 (已完成)\ntile_ir + tile_opt +\ntile_dsl + ITileEmitter"]
    M2 --> M3["Phase M3 (已完成)\nFrontend & Runtime\n设备无关抽象"]
    M3 --> M4["Phase M4 (已完成)\n轻量 CPU 后端\n(C++ 多级流水线 + asmjit 微核)"]
    M2 --> M5["Phase M5\n异构后端扩展\n(昇腾 UB/Cube 模型 / ROCm / Metal)"]
    M1 --> M5
    M2 --> M6["Phase M6\n全图物理布局传播与\n分后端异步流水/代价特化"]
    M4 --> M6
    M5 --> M6
```

| Phase | 状态 | 核心目标 | 哲学约束 |
| :--- | :--- | :--- | :--- |
| **Phase M1** | **已完成** | 多厂商纯 POD 硬件抽象与分架构第一性原理代价模型 | `src/` 仅接收纯 POD `TargetHardware`，零外部依赖与离线拟合（#1/#5） |
| **Phase M2** | **已完成** | `lowering_*.cpp` 收口（已完成），重构为 `tile_ir`（`TileGraph`）、`tile_opt`、`tile_dsl` 与 `ITileEmitter`（去 `ttir_*` 命名） | 核心编译器不引入 LLVM/MLIR；保持 CUDA TTIR 零回归（#1/#5） |
| **Phase M3** | **已完成** | `Backend`、`tracer` 与 `compiled_entry` 解除 `is_cuda()` 硬编码 | 统一纯设备态槽位与静态 `ArenaPlan` 执行路径（#3/#4/#6） |
| **Phase M4** | **已完成** | 零重依赖 CPU 后端（C++ 多级 Cache 流水线 + `asmjit` 动态微核，`f32` 全算子已通，`f16`/`bf16` 存储可用） | `src/` 保持零外部依赖；`runtime/cpu/` 零 OpenBLAS/oneDNN/LLVM 依赖，亚毫秒级冷启动（#1/#5） |
| **Phase M5** | 待实施 | 异构设备扩展（华为昇腾 Ascend / AMD ROCm / Apple Metal） | 硬件差异严格收敛至 `TargetHardware`、专属代价方程与后端 Emitter（#1/#2） |
| **Phase M6** | **部分完成（CPU/CUDA 已落地）** | 全图物理分块布局传播（CPU Offline Pre-pack）、CPU/CUDA 部分重叠代价模型与四阶段解析求解器（昇腾/ROCm/Metal 待 M5 后补齐） | 依托 `TileGraph` 与 `ttn`/多后端边界，保持编译期零在线试跑（#2/#3/#4/#5） |

---

## 4. Phase M1（已完成）：多厂商硬件抽象与可定制代价模型（`src/hardware` + `src/cost`）

- **代码定位**：`src/hardware.cppm`、`src/cost.cppm`、`src/cost_model.cpp`
- **改造内容**：
  1. **纯 POD 多厂商硬件描述**：
     - 保持 `TargetHardware` 为 `std::is_trivially_copyable_v` 值类型；
     - 引入 `ArchFamily`（`nvidia_cuda` / `amd_rocm` / `huawei_ascend` / `apple_metal` / `x86_cpu` / `arm_cpu`）；
     - 拆分为**极简公共物理层**（`compute_units`、`vector_width`、`onchip_sram_bytes`、`shared_llc_bytes`、`clock_ghz`、`matrix_tflops`、`vector_tflops`、`global_bw_gbps`、`llc_bw_gbps`、`onchip_bw_gbps`、`is_uma`、`has_global_atomic_f32/bf16`）+ **分类别 Tagged `union Detail`**（`CudaHardwareDetail` / `CpuHardwareDetail` / `RocmHardwareDetail` / `AscendHardwareDetail` / `MetalHardwareDetail`，彻底解除顶层对 CUDA 字段的绑定）。
  2. **分架构第一性原理代价方程**：
     - 保持 `KernelCostEstimate` / `KernelCostContract` 上游输出契约不变，消除 `cost_model.cpp` 中硬编码的 `128 B/clk/SM` 与 CUDA 独占假设；
     - 按 `hw.arch` 分派物理模型：
       - **SIMT（CUDA / ROCm）**：五管线 Roofline + Little's Law `eta_hide` + 寄存器 `p_spill`（ROCm 按 `wave64` 与 LDS 约束调整）；
       - **昇腾（Ascend）**：取消寄存器溢出模型，改为 **L1/L0/UB 硬容量门控**（超 UB 判 `feasible = false`）+ **MTE2/Cube/Vector/MTE3 重叠流水与核间同步惩罚**；
       - **CPU**：Working-Set 与 L1/L2/L3 容量比对（超 L2 阶跃跌落至 DRAM 带宽）+ 非连续向量化折损 + 线程池派发开销；
       - **UMA（Metal）**：零 H2D 拷贝 + Threadgroup 紧容量 + 共享内存带宽竞争。

---

## 5. Phase M2（已完成）：Tile-IR DSL 统一抽象、`tile_opt` 与 `ITileEmitter` 解耦（`src/lowering*`）

将所有面向 Tile 的 DSL 改造统一收口于本阶段，彻底去除 `ttir_*` 命名耦合，一次性完成从“TTIR 即时发射”到“可优化、多后端的轻量 SSA Tile-IR”升级：

- **新模块与文件映射**：
  - `src/tile_ir.cppm/.cpp`（`tilefusion.tile.ir`）：后端无关的 `TileType`、`TileValueId`、`TileOp`、`TileRegion`、Retained-Mode **`TileGraph`** 及抽象 **`ITileEmitter`**；
  - `src/tile_opt.cppm/.cpp`（`tilefusion.tile.opt`）：`TileDCE` / `TileCSE` / `TileLICM` / `VectorCoalescing` 轻量优化 Pass；
  - `src/tile_dsl.cppm/.cpp`（`tilefusion.tile.dsl`，原 `ttir_dsl`）：`KernelBuilder` / `Tile` / `Tensor2D` / `StatePack` 向 `TileGraph` 追加节点，`finish()` 执行 `tile_opt` → `ITileEmitter`；
  - `src/tile_emitter_ttir.cppm/.cpp`（`tilefusion.tile.emitter_ttir`，原 `ttir_emitter` + `ttir_opcode`）：实现 **`TtirTileEmitter final : public ITileEmitter`**。
- **实施步骤**：
  1. **M2-A（已完成）**：20 个 `lowering_*.cpp` 胶水收口至 `dsl::`，`lowering_ops.cpp` 收口为 `TileUnaryOp` / `TileBinaryOp` / `TileMathOp`。
  2. **M2-B1（已完成，`tile_ir` 底座）**：新增 `src/tile_ir.cppm/.cpp`，定义 `TileGraph`、`TileOp`、`TileRegion`、`ITileEmitter`、`verify()`/`dump()`，接入 `CMakeLists.txt`。
  3. **M2-B2（已完成，`tile_dsl` + `TtirTileEmitter`）**：将 `ttir_dsl` 重命名为 `tile_dsl` 并切换为构建 `TileGraph`，封装 `TtirTileEmitter : public ITileEmitter`，保证基础 CUDA TTIR 零回归。
  4. **M2-B3（已完成，`tile_opt` Pass）**：实现 `TileDCE`、`TileCSE`、`TileLICM` 与 `VectorCoalescing`（依据 `TargetHardware` 最大向量位宽），复杂融合核预期可获 **10%–30%** 单核提速，新增 `tests/cpp/tile_opt.cpp`。
  5. **M2-B4（已完成，产物泛化与测试清理）**：泛化 `CompiledKernelStep`（支持 `std::variant<TtirKernelArtifact, CpuKernelArtifact, ...>`）与 `KernelLaunchConfig`（`grid[3]` + `GpuLaunchHints`）；将 `tests/cpp/ttir_dsl.cpp` 重命名为 `tests/cpp/tile_dsl.cpp`。

---

## 6. Phase M3（已完成）：Frontend 与 Runtime 设备无关抽象（`frontend/` + `runtime/`）

- **代码定位**：`runtime/include/tilefusion/runtime/backend.hpp`、`frontend/src/tracer.cpp`、`frontend/src/compiled_entry.cpp`
- **改造内容**：
  1. **统一 `Backend` 抽象**：将 `query_target_hardware()` 与 `compile_program()` / `Executable` 提升为 `Backend` 统一接口，提供 `runtime::backend_for(Device)` 工厂入口。
  2. **解除前端 `is_cuda()` 硬编码**：
     - 修改 `frontend/src/tracer.cpp:150`，改为校验同图张量设备一致性（允许 `cpu` 或 `cuda`），从 `backend_for(exec_device)` 查询 `TargetHardware`；
     - 修改 `frontend/src/compiled_entry.cpp:301`，通过 `backend_for(e.exec_device)` 分派执行。
  3. **跨设备静态槽位复用**：将静态 `input_slots` / `output_slots` 与 `ArenaPlan` 固定绑定路径推广至非 CUDA 设备，消除稳态内存分配与 Python 调度开销。

---

## 7. Phase M4（已完成）：零重依赖 CPU 后端——C++ 多级流水线 + `asmjit` 动态微核（`runtime/cpu/`）

- **目标**：不引入 LLVM、OpenBLAS 或 oneDNN，保持 `src/` 核心编译器零外部依赖（仅通过 `CpuTileEmitter : public ITileEmitter` 输出纯 POD `CpuKernelArtifact`）；在 `runtime/cpu/` 中采用 **“C++ 框架负责多级 Cache 流水线 + `asmjit`（优先 `ujit::UniCompiler` 跨 x86/ARM64 + 必要时 `x86` 特化）只生成最内层微核函数”** 的混合 JIT 架构，兼顾亚毫秒级冷编译、低代码量与寄存器全融合性能。
- **数据类型分期策略**：首期（M4.1）支持 `f32`（及 `i32`/`i64`/`bool_` 索引与掩码）完整运算；`f16` / `bf16` 支持作为张量存储、搬运与 `load`/`store`，但其算术/矩阵运算在 M4.1 阶段明确返回未实现错误诊断（M4.2+ 补齐）。
- **分期实施**：
  1. **M4.1（已完成，基建 + `ujit` 通用微核）**：
     - `cpu_hardware_probe`：基于 OS 拓扑 API（Windows `GetLogicalProcessorInformationEx` / Linux `sysfs` / macOS `sysctl`）+ `asmjit::CpuInfo::host()` + CPU 微架构规格表探测物理核、SMT、P/E 核分级、L1D/L2/L3 与带宽并填充 `TargetHardware::cpu()`；
     - `CpuArena` + `CpuThreadPool`：消费 `ArenaPlan`（64B 对齐复用）与 `std::jthread` 线程池（默认按物理核 / P-core 优先亲和绑定、避开 SMT 争抢，无锁原子派发 `grid[3]`）；
     - `CpuBackend` 接入 `runtime::backend_for(Device::cpu())`；
     - `CpuTileEmitter` + `ujit::UniCompiler`：实现 Pointwise 与 Row-Wise `Reduce + Pointwise`（RMSNorm / LayerNorm / Softmax / LogSoftmax）全融合动态 JIT 微核（含内联 SIMD `exp`/`log`/`rsqrt`/`sin`/`cos`），`f32` 运算全通，`f16`/`bf16` 允许存储/拷贝、运算报错。
  2. **M4.2（已完成，GEMM + 融合 Epilogue）**：
     - 由 `TargetHardware::cpu()` 的真实 L1D/L2 容量驱动 `(MC, NC, KC)` 与跨 `M` 块 `Pack B` 复用 + `asmjit` `[MR×NR]` `Dot` 微核（`f32` 先行，M4.2+ 可按需补齐 `bf16`/`f16` 运算）+ 寄存器/本地缓冲融合 Epilogue。
  3. **M4.3（已完成，Conv2d + Attention + 全算子补齐）**：
     - 补齐 `Tensor2D*`、`AtomicRmw`（`std::atomic_ref` 线程安全）、多操作数 `Reduce`/`Scan` 等全部 `TileOp`，并实现 Attention Online Softmax 融合 `ujit` 与 `Tensor2DGather` 连续通道快路径，跑通 `Conv2d`、`Conv2dBwd`、`Attention`、`AttentionBwd`、`GroupedMatmul`、`CrossEntropy`、`TopK`、`ScatterAdd`。

---

## 8. Phase M5：多后端扩展与开发体验提升（当前重心）

在 M1–M4 底座完成之后，近期核心重心放在**多后端实用化**与**开发体验（DX）**，并在重构时为未来源码级 Codegen 预留干净的抽象边界（不过度提前设计）：

### 8.1 异构设备与 CPU 完善
1. **CPU 后端补完（M4.2+ 延续）**：按需补齐 `f16`/`bf16` CPU 运算支持与性能优化基准（对标 OpenBLAS/PyTorch CPU）。
2. **AMD ROCm**：复用 `TtirTileEmitter`（禁用 TMA 与 NV `libdevice`），接入 `RocmDetail`（`wave_size=64`、`LDS` 容量）与 `runtime/rocm/`（`libamdhip64.so` 动态加载）。
3. **华为昇腾（Ascend）**：接入 `AscendDetail` 与 `estimate_ascend_cost`（UB 容量硬约束 + Cube/Vector 流水），配合 `AscendTtirEmitter`（面向 Triton-Ascend / BiShengIR 的 TTIR 子集）与 `runtime/ascend/`（`libascendcl.so` 动态加载）。
4. **Apple Silicon（Metal）**：接入 `is_uma=true` 代价模型、`MslTileEmitter`（`.metal` Compute Shader）与 `runtime/metal/`。

### 8.2 开发体验（DX）与可维护性重构
1. **跨后端一致的易用性与诊断**：
   - 统一 Python / C++ 前端在 `cpu` / `cuda` / 异构设备上的无缝切换体验，保证错误诊断（`Diagnostic` / `RuntimeError`）携带精确算子名、dtype 与 `source_location`；
   - 完善 `TileGraph` / `CompiledProgram` 的可读 `dump()` 与跨后端一键数值对拍测试矩阵。
2. **面向未来 Codegen 的轻量抽象预留（重构原则）**：
   - **产物层**：逐步清理 `CompiledKernelStep::ttir` 顶层冗余字段，统一通过 `KernelArtifact`（`std::variant`）承载不同后端产物；
   - **调度层**：将 `lowering_tuner.cpp` 拆为按 `ArchFamily` 分派的策略，将 `.warps()` / `.stages()` / `use_libdevice` 收拢进可选 `BackendHints`；
   - **语义边界**：保持 `Cluster` + `KernelSchedule` 与 `TileGraph` 之间的清晰边界，确保未来需要高阶模板旁路（Track A）时无需重写现有图优化与内存规划。

---

## 9. Phase M6：全图物理布局传播、分后端异步流水与硬件特化代价模型

> **当前落地进度（CPU 与 CUDA）**：
> - **M6.1（CPU 侧已完成）**：`TensorDesc` 已扩展 `PhysicalLayout::Kind::kc_nr_packed`，打通 `GraphInput::is_frozen`、`graph_opt_layout` 冻结权重转置折叠、`PrepackInputSpec` 与 `CpuExecutable` 惰性预打包缓存（`Matmul 512^3` 1.92x、`1024^3` 1.33x 至 `288.2 GFLOP/s`），并已接入 `tracer.cpp` 前端冻结权重推理（`version` 守卫防脏读）。
> - **M6.2 & 9.1（CPU/CUDA 已完成）**：`cost_model.cpp` 已落地部分重叠管线模型、CPU 四级 Cache 阶跃/`Pack A/B`/线程池竞争建模与 L2 命中折扣；`lowering_tuner.cpp` 已落地四阶段解析求解器（本机 `sm_89` 实测跨算子 Spearman $\rho = 0.902$，几何平均误差 `1.77x`）。

依托 Phase M2–M5 的 `TileGraph` 与多后端底座，**不重复造 `ttn` 在单核内已提供的能力**（不碰 TTGIR，暂不考虑持久化 Mega-Kernel），按以下 2 个方向推进：

| 子阶段 | 优化方向 | 核心设计要求 | 典型高收益场景与预期提升 |
| :--- | :--- | :--- | :--- |
| **M6.1** | **全图物理分块布局传播**（`KCnk` / `NHWCc` / `FRACTAL_NZ` / Swizzle） | 解决 `ttn` 单核编译看不到全图布局的问题：`TensorDesc` 扩展可选 `PhysicalLayout`；`graph_opt_layout` 纳入权重 **Offline Pre-pack** 与 $\Delta T < 0$ 布局转换抵消；`ArenaPlan` 按对齐/Padding 后体积分配；`lowering_matmul/conv/pointwise` 识别 `PhysicalLayout` | **CPU：1.3x – 1.8x**；**昇腾：20% – 40%**；**CUDA 推理/Conv：5% – 15%** |
| **M6.2** | **分后端异步流水与分类别物理代价模型** | **执行侧按后端解耦**：CUDA/ROCm 保持纯 TTIR（`num_stages` + TMA + 干净 `scf.for`），将 Warp-Spec 交给 `ttn` 的 `make_ttgir`（`PartitionLoops`）；CPU / 昇腾在 `TileGraph` 保留双缓冲 / `MTE2-Cube-Vector-MTE3` 流水原语。<br>**代价模型按硬件范式特化**（保持 `KernelCostEstimate` 契约统一）：<br>1. **SIMT 独立显存（CUDA / ROCm）**：5-Pipe Roofline + `max(T_producer, T_consumer)` 异步流水掩蔽（指导 `num_stages`）+ 寄存器/SMEM/LDS 溢出惩罚；<br>2. **多级 Cache + `asmjit` 微核（CPU）**：`L1/L2/L3` 容量阶跃模型（指导 `(MC, NC, KC)` 与 `(MR, NR)`）、`Pack A/B` 拷贝开销与线程池带宽竞争；<br>3. **显式片上 Buffer（昇腾）**：`L1/L0/UB` 硬容量门控 + 四级异步流水重叠；<br>4. **UMA 统一内存（Metal）**：零 H2D 拷贝 + Threadgroup 紧容量 + 共享带宽竞争。 | `sm_90/100` 大 GEMM & Attention：**15% – 35%**；**昇腾混合算子：1.5x – 2.0x**；CPU 分块命中率显著提升 |

### 9.1 零试跑四阶段解析超参求解器（Analytical Tuner，替代硬编码枚举）

为彻底消除 `lowering_tuner.cpp` 中按硬件手写固定枚举网格的局限，在坚守哲学 #5（零在线试跑、零每卡 ML 拟合、微秒级求解）的前提下，将 Matmul / Conv2d / Attention 等规则算子的超参推导升级为以下四阶段解析求解器：

1. **Stage 1 — 连续松弛闭式解**：直接基于 `TargetHardware` 的片上容量上界 `S_cap`、寄存器预算 `A_reg_max` 与计算单元数 `compute_units`，求解最大化算术强度 $\frac{BM \cdot BN}{BM + BN}$ 的正方形连续理想点 $s_{\text{sq}}$，并在 CTA 不足时按 Wave 满载面积收缩、按问题纵横比 $\sqrt{M/N}$ 微调，定位连续最优中心 $(BM^*, BN^*)$。
2. **Stage 2 — 邻域离散化与硬件约束生成**：围绕 $(BM^*, BN^*)$，依据 Emitter 对齐粒度 `g_align` 与 `require_pow2` 约束自动采样局部邻域候选（非 2 的幂对齐后端如 CPU `ujit` 可自然覆盖 `48 / 64 / 96 / 128` 等分块），并联动推导合法 `BK`、可行 `stages` 上界及 Wave 尾效应补偿 `split_k`。
3. **Stage 3 — $O(1)$ Pareto 支配剪枝**：在进入精细微架构代价计算前，依据算术强度 $AI$、波次利用率 $U_{\text{wave}}$ 与资源占用比 $P_{\text{res}}$ 剔除所有被严格支配的候选，将评估规模收敛至少数非支配前沿点（约 5–12 个）。
4. **Stage 4 — 部分重叠管线模型（Partial-Overlap Roofline）**：将核心耗时合成从硬 `max` 升级为 $\text{core\_us} = \max(t_{\text{mem}}, t_{\text{comp}}) + \alpha(\text{occ}, \text{stages}) \cdot \min(t_{\text{mem}}, t_{\text{comp}})$（其中重叠残留因子 $\alpha$ 随并发度 `occ` 与预取深度 `stages` 衰减），选取 `total_us` 最小配置后再联合求解 L2 Swizzle `group_m`。Pointwise / Row-Reduce / Norm 等一维算子走简化的 Stage 2 → Stage 4。

---

## 10. 远期愿景：多形态源码 Codegen 与 AOT 导出

依托 M5 预留的双轨抽象边界（`IClusterCodegen` 高阶模板出口 + `ITileEmitter` 细粒度出口 + `KernelArtifact` 泛化），未来核心编译器可进一步扩展离线/在线源码生成能力（依然坚守 `src/` 仅依赖 `import std;` 的边界）：

- **纯 C / C++23 源码 Codegen（`CSourceArtifact`）**：面向嵌入式、无 JIT 权限环境或独立库打包，生成可读的纯 C Tile 循环源码。
- **华为昇腾 Ascend-C 模板 Codegen（`AscendCSourceArtifact`）**：直接从 `Cluster` + `KernelSchedule` 生成 `AscendC::Matmul` / `TPipe` / `TQue` 源码与 Host Tiling 结构体。
- **CUDA CUTLASS 模板 Codegen（`CudaSourceArtifact`）**：直接生成 `cutlass::gemm::device::GemmUniversal` + `EVT` 融合 Epilogue 的 `.cu` 源码，由 `runtime/cuda/` 经 `nvrtc`/`nvcc` 缓存编译。
- **AOT 独立工程导出**：支持将 `CompiledProgram`（含 `ArenaPlan` 静态内存调度与核函数源码）导出为自包含 `.c`/`.cu`/`.cpp` + 头文件工程。

---

## 11. 远期愿景：异构多设备 Host 交换与 P2P 拓扑通信

依托 `TargetHardware` 的多设备分型与静态 `ArenaPlan` 生命周期规划，未来进一步将单设备图编译器扩展为**同后端多设备 + 跨后端异构设备（dGPU / 核显 iGPU / CPU / NPU）**的统一通信与调度架构，继续严格恪守六条核心哲学：

1. **用户可编程通信能力拓扑（`DeviceTopology` / `LinkSpec`）**：
   - 真实多设备环境中 P2P 互联能力常受主板 PCIe ACS/IOMMU 或硬件架构限制而不对称。支持 `runtime` 自动探测默认链路能力，同时允许用户显式声明与覆写通信拓扑（例如 `topo.add_p2p_connect(dev_a, dev_b, ...)` 声明直连 P2P 链路，`topo.add_host_bridge(...)` 声明 Host 中转链路）。
   - 拓扑信息以纯 POD 结构（`LinkKind::p2p | host_bridge | shared_host`、带宽、延迟）流入 `src/`，核心编译器依然零外部依赖、不引入 NCCL/RCCL 等运行时黑盒。
2. **统一 `HostExchangeChannel`（异构共享缓冲总线）**：
   - 将现有的 `PinnedStagingRing` + `HostSparseTable` 泛化为跨设备异步数据交换通道：
     - **CPU ↔ 核显（iGPU）**：利用统一/共享系统内存通过零拷贝或映射 Host 缓冲区直接交换数据，仅需轻量 `Fence / Event` 同步。
     - **独显（dGPU） ↔ Host Buffer ↔ 核显 / CPU / 无 P2P 同后端设备**：独显通过独立 `copy_stream_` 异步 DMA 写入 `host_pinned` 共享缓冲，核显或 CPU 就地消费计算或中转至目标设备，形成计算与传输重叠。
3. **跨设备图切分与最小通信原语分解**：
   - 支持节点携带设备归属（或由第一性原理代价模型综合计算收益与 PCIe/Host 传输开销自动切分），跨设备边自动插入 `PeerTransferOp` / `HostExchangeOp` 与 `DeviceEvent` 同步，按设备独立编译子图。
   - 多卡集体通信（`AllReduce` / `AllGather` / `ReduceScatter` / `AllToAll`）在 SSA 图层面拆解为点对点 `PeerTransferOp` / `HostExchangeOp` + 标准 `ReduceOp` / `BinaryOp`，由代价模型自动选择 P2P 直连（Ring/Tree）、2-hop 接力或 Host 中转路由。
4. **静态内存确定性与 `CUDAGraph` 兼容**：
   - P2P 对等缓冲与 `HostExchangeChannel` 环形槽位均由编译期 `MemoryPlan` 静态封闭规划，稳态零动态分配，P2P 与跨流同步可直接纳入静态图捕获执行。
