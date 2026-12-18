# TileFusion 项目介绍与设计哲学

**TileFusion** 是一个基于 **C++23 模块 + Python 3.15t (Free-Threading)** 构建的高性能深度学习编译器与运行期框架，主打**零外部算子库依赖（无 cuBLAS/cuDNN/PyTorch）**、**亚秒级冷编译**、**静态显存确定性**与 **100% `CUDAGraph` 兼容**。

---

## 一、六条核心设计哲学

1. **核心编译器绝对洁净（`src/` = `tilefusion::tilefusion`）**  
   纯 C++23 模块（仅 `import std;`），零外部依赖（严禁链接 CUDA Driver、`ttn`、LLVM、Python 或 cuBLAS/cuDNN）。硬件差异仅通过纯 POD `TargetHardware` 流入核心编译器。
2. **最小通用原语 + Pass 驱动**  
   严禁添加模型特化黑盒算子（如 `FusedAdaLNDiTBlockOp`）。坚持三层算子体系，所有优化由通用图重写、代价驱动融合与降级 Pass 完成：
   - **Tier 1**：正交基础原语（逐点、归约、视图、`Matmul`、`Gather`、`ScatterAdd` 等）
   - **Tier 2**：通用结构锚点（`Attention`、`Conv2d`、`RmsNorm`/`LayerNorm`/`BatchNorm`/`GroupNorm`、`Pool2d`、`LinearCrossEntropy`、`TopK`、`GroupedMatmul` 等）
   - **Tier 3**：`CustomOp` / `DslOp`（严格隔离的扩展边界，不污染内置融合规则）
3. **只读 SSA 图 + Contiguous-First（连续优先）**  
   `Graph` 冻结后不可变，所有优化与分析 Pass 纯函数式运行。视图变换与原地更新通过前端 `PendingView`、边界 `alias_input_ordinal` 和编译期 `MemoryPlan` 表达。
4. **静态显存确定性与 100% `CUDAGraph` 兼容**  
   编译期静态规划 `ArenaPlan`（含并发跨流生命周期扩展与广义 Buffer Donation），稳态执行零动态分配、零 Host-Device 同步。
5. **零在线试跑 + 零每卡离线 ML 拟合**  
   每个 Kernel 只发 **1 次 TTIR**（配合后端 `res.shared` 静态零执行保险丝），守住亚秒级冷编译；代价模型仅依赖公开硬件规格表 + 第一性原理物理方程跨代泛化。
6. **编译器重分析、后端薄执行、训练步纯设备态**  
   图优化、融合、物理代价选型、内存规划与多流同步拓扑全部归口 `src/`；`runtime/cuda/` 保持 ~5K 行极薄 Driver-Only 执行层；一次训练步抽象为纯设备侧状态机 `train_step(inputs..., lr; state) -> optional_outputs`。

---

## 二、总体架构与四阶段 Pass 管线

```mermaid
flowchart LR
    G["Graph (Immutable SSA)"] --> S1["Stage 1: Graph Opt\n固定点重写 / O(1) CSE / 折叠 / Layout"]
    S1 --> S2["Stage 2: Fusion Plan\n代价驱动 F1-F4 / 零拷贝水平 GEMM / Gather"]
    S2 --> S3["Stage 3: Lowering\n5-Pipe Cost Tuner + TTIR/DSL 降级"]
    S3 --> S4["Stage 4: Sched & Mem\n关键路径多 Lane + 别名/Donation/ArenaPlan"]
    S4 --> P["CompiledProgram\n(100% 自包含, 脱离 Graph)"]
    P --> RT["Thin Backend Runtime\n(CUDA / ROCm / Metal / Ascend)"]
```

- **Stage 1（`tilefusion.graph`）**：死辅助输出裁剪、深度常量折叠、代数与强度折减、归约/视图化简、推理 `Conv2d+BN` 折叠、$O(1)$ 哈希 CSE、可选 `TargetHardware` 代价感知 Layout 传播。
- **Stage 2（`tilefusion.fusion`）**：统一 $\Delta T < 0$ 门控下的水平多权重指针 GEMM、锚点垂直融合（双向 Prologue/Epilogue + `GatherOp`）、行对齐 `contraction_norm`、代价驱动重计算、多归约 `multi_reduce`、异构逐点合核 `batched_pointwise`。
- **Stage 3（`tilefusion.cost` + `tilefusion.lowering`）**：五管线 Roofline（HBM / L2 / SMEM / TC / ALU+SFU）+ Little's Law 选型 + `KernelCostContract` 导出 + TTIR / C++23 DSL 代码生成。
- **Stage 4（`tilefusion.memory`）**：关键路径多 Lane 调度、边界别名冒险分析、并发活跃区间扩展、广义缩容 Buffer Donation、静态/动态 `ArenaPlan`。

---

## 三、多后端演进原则

由于 Stage 1 / 2 / 4 与代价模型骨架完全脱离 CUDA，新后端接入遵循最小侵入原则：
- **AMD ROCm**：`TargetHardware` 切换 `warp_size=64/32` 与 CU 规格，复用 TTIR 链路 + 新增 `runtime/rocm/`；
- **华为昇腾 (Ascend)**：首选 **TTIR → BiShengIR / Triton-Ascend** 复用现有 Lowering，`cost_model` 接入 UB/L1 容量与 Cube/Vector/MTE 流水线 + 动态加载 `libascendcl.so` 的 `runtime/ascend/`；
- **Apple Silicon (Mac)**：`TargetHardware` 接入 UMA 与 `32 KiB` Threadgroup 内存，新增 MSL 代码生成与 `runtime/metal/`。
