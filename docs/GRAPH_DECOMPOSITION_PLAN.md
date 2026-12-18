# TileFusion 图优化取代繁重 Lowering 演进计划（Graph Decomposition Plan）

> **状态**：已完成（G1 图分解 Pass、G2/G3 Lowering 样板精简、G4 冗余 Cast/Broadcast/Reshape 规范化均已落地并通过 CTest 9/9 与快速 Pytest 83/83）  
> **关联文档**：[IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md)、[DSL_GUIDE.md](DSL_GUIDE.md)、[OVERVIEW.md](OVERVIEW.md)

---

## 1. 背景与核心原则

截至 Phase 7 完成，`src/lowering_*.cpp`（23 个文件）总代码量已从 23,401 行降至 **22,493 行**，但其中仍有大量代码并非“片上算子核心计算”，而是**多 Pass 辅助核（`zero` / `cast` / `preprocess`）、两段式 HBM 归约（`dw` / `db` / 统计量汇总）与冗余前/后置类型分支**。

本计划的目标是通过**通用图分解与规范化 Pass（Graph Decomposition & Canonicalization）**，在进入 `FusionPlanner` 之前将“本来就跨 Kernel、需落盘 HBM”的样板步骤拆解为标准 `Reduce` / `Pointwise` 原语子图，从而直接复用 [lowering_reduce.cpp](../src/lowering_reduce.cpp) 与 [lowering_pointwise.cpp](../src/lowering_pointwise.cpp)（并享受 `multi_reduce`、`batched_pointwise` 与多 Lane 并行调度）。

### 黄金性能边界（绝不越线）
- **可以拆**：**原本就跨越 Kernel Launch 边界、必须通过 HBM 临时缓冲传递数据**的步骤。拆解后单核访存量不变，且有机会被通用融合器合并，运行时性能无损甚至有正收益。
- **绝对不拆**：**依赖片上 SRAM / 寄存器驻留、避免大张量落盘 HBM** 的融合循环与寄存器级融合，以及硬件访存映射。

---

## 2. 边界划分：拆什么 vs 不拆什么

| 类别 | 目标模块 / 算子 | 处理策略 | 原因说明 |
| :--- | :--- | :--- | :--- |
| **可拆（高收益）** | [lowering_norm_softmax.cpp](../src/lowering_norm_softmax.cpp) 中的 `RMSNormBackward` / `LayerNormBackward` 第二步（`dw` / `db` 两段式归约） | **图分解为 `Reduce` + `Cast`** | 第一步输出的 `dw_rows` 本就需要落盘 HBM；第二步本质是标准列归约，拆出后可直接复用 `lowering_reduce.cpp` 与 `multi_reduce` 融合 |
| **可拆（高收益）** | [lowering_cv_norm.cpp](../src/lowering_cv_norm.cpp) 中的 `BatchNorm` / `GroupNorm` / `InstanceNorm` 外围统计量归约与仿射应用 | **图分解为 `Reduce` + `Pointwise`** | 多 Pass 统计量本身跨核读写 HBM；拆解后复用 `multi_reduce` 与 `batched_pointwise` |
| **可拆（中收益）** | [lowering_attention_bwd.cpp](../src/lowering_attention_bwd.cpp) 中的 `emit_bwd_zero_1d`、`emit_bwd_cast_1d`、`attn_bwd_preprocess` | **图分解为 `Pointwise` / `Reduce`** | `dO * O` 行内点积与 `zero`/`cast` 均为独立前置核，完全可由通用图原语生成，无需在 Attention 反向中手写 |
| **可拆（中收益）** | [lowering_cross_entropy.cpp](../src/lowering_cross_entropy.cpp) 中的前置清零 / 辅助计数核 | **图分解为 `Pointwise` / `Reduce`** | 消除独立辅助核的 `ClusterStepBuilder` 重复发射逻辑 |
| **可拆（规范化）** | [graph_opt_fold.cpp](../src/graph_opt_fold.cpp) / [graph_opt_rewriter.cpp](../src/graph_opt_rewriter.cpp) 中的冗余 `Cast` 链、等价 `Reshape` / `Broadcast` | **前置图重写化简** | 减少 Lowering 端的 `apply_prologue_casts` 与维度/步长特判 |
| **不可拆（保留）** | FlashAttention（[lowering_attention.cpp](../src/lowering_attention.cpp)）、`attn_bwd_dkdv` / `attn_bwd_dq` | **保留在 Lowering/DSL** | 在线 Softmax 与 $QK^T$ / $PV$ 必须在片上寄存器/SRAM 完成，拆开会导致 $O(N^2)$ 矩阵落盘 HBM |
| **不可拆（保留）** | [lowering_linear_cross_entropy.cpp](../src/lowering_linear_cross_entropy.cpp) | **保留在 Lowering/DSL** | 分块计算 logsumexp 避免 `[B*S, Vocab]` 大 logits 落盘 HBM |
| **不可拆（保留）** | [lowering_matmul.cpp](../src/lowering_matmul.cpp) / [lowering_conv.cpp](../src/lowering_conv.cpp) 的 `dot` 主循环、Prologue/Epilogue、`contraction_norm`、`horizontal_matmul` | **保留在 Lowering/DSL** | 累加器寄存器级融合与零拷贝多权重合乘，拆开会多出整趟 HBM 读写 |
| **不可拆（保留）** | [lowering_tuner.cpp](../src/lowering_tuner.cpp)、TMA / Pointer 双模选择、`KernelCostContract` | **保留在 Lowering/Cost** | 强依赖 `TargetHardware` 与具体 Tile 形状 |

---

## 3. 分阶段实施路线图（G1–G4）

| 阶段 | 主题 | 精确改动范围 | 验收门禁 |
| :--- | :--- | :--- | :--- |
| **G1** | **图分解 Pass 基础设施（`graph_opt_decompose`）** | • 在 `src/graph_opt_internal.cppm` 与新增 `src/graph_opt_decompose.cpp` 中建立受 `GraphOptimizeOptions`（及可选 `TargetHardware`）控制的图分解阶段<br>• 确保分解出的子图与原节点在符号形状推导、输出数量（含可选辅助输出如 `rstd` / `mean` / `stats`）与 `MemoryPlan` 生命周期上 100% 等价<br>• 在 `tests/cpp/graph.cpp` 补充分解前后数值/拓扑等价单测 | 1. `src/` 保持 100% 纯 C++23 `.cppm` + `import std;` 零 `#include`<br>2. 原有图优化与融合测试 100% 通过 |
| **G2** | **`Norm` 反向与 `cv_norm` 多 Pass 拆解** | • 将 `RMSNormBackward` / `LayerNormBackward` 的跨行 `dw`/`db` 归约拆解为 `Reduce` 原语子图，移除 `lowering_norm_softmax.cpp` 中手写的两段式 `dw_part` / `dw_final` 与多路 `db` 归约核<br>• 将 `BatchNorm` / `GroupNorm` / `InstanceNorm` 的多 Pass 统计量聚合与仿射变换拆解为 `Reduce` + `Pointwise` 子图，瘦身 `lowering_cv_norm.cpp` | 1. 分解后 `ArenaPlan` 临时显存字节数与 Kernel Launch 次数不大于旧实现<br>2. `lowering_norm_softmax.cpp` 与 `lowering_cv_norm.cpp` 合计再减 ~1,000–1,600 行<br>3. `test_autograd.py`、`test_cv_pool_and_norm.py` 全绿 |
| **G3** | **`AttentionBackward` 前置核与 `CrossEntropy` 辅助核拆解** | • 将 `lowering_attention_bwd.cpp` 中的 `emit_bwd_zero_1d`、`emit_bwd_cast_1d`、`attn_bwd_preprocess`（`sum(dO * O, -1)`）在图层面拆解为 `Pointwise` / `Reduce` 节点<br>• 清理 `lowering_cross_entropy.cpp` 中独立的清零/辅助归约核 | 1. `attn_bwd_dkdv` / `attn_bwd_dq` 主核性能与显存零回归<br>2. `lowering_attention_bwd.cpp` 与 `lowering_cross_entropy.cpp` 合计再减 ~600–900 行<br>3. Attention 反向数值对拍与 `CUDAGraph` 测试全绿 |
| **G4** | **冗余 `Cast` / `Broadcast` / `Reshape` 前置规范化** | • 在 `src/graph_opt_fold.cpp` / `src/graph_opt_rewriter.cpp` 中进一步消化算子前后的连续 `Cast` 链与可消除的 `Broadcast` / `Reshape` 视图<br>• 精简 `lowering_*.cpp` 中不再触发的 `apply_prologue_casts` 与冗余特判分支 | 1. 端到端模型（ViT / ResNet / Diffusion Policy）在 `bench` 测试中吞吐无回退<br>2. 全量 CTest + Pytest（含 `slow` / `bench`）100% 通过 |

---

## 4. 风险与性能护栏

1. **禁止“拆得过碎导致无法融合”**：每次图分解规则必须配合 `FusionPlanner` 规则验证——若分解后的 `Reduce` / `Pointwise` 未能落入预期的 `multi_reduce` / `batched_pointwise` 且导致 Launch 次数或 HBM 读写增加，则该规则不得启用。
2. **冷编译耗时护栏**：分解 Pass 仅对可合并的多 Pass 复合算子触发，避免无谓膨胀小图节点数，确保冷编译时间维持在亚秒级。
3. **跨平台验证**：任何阶段合入前均需通过 `ctest`（无 GPU 核心测试）、默认快速 `pytest`，并在 GPU 环境下对 `slow` / `bench` 套件做数值与性能回归对拍。
