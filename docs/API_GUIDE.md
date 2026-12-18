# TileFusion API 速查指南

本文档提供 **Python 前端** 与 **C++23 核心编译器 / Runtime** 的核心公开接口速查。

---

## 一、Python 前端 API（`import tilefusion as tf`）

### 1. 张量与设备
| 接口 | 说明 |
| :--- | :--- |
| `tf.tensor(data, dtype=..., device="cuda")` | 创建张量（支持 `f16`/`bf16`/`f32`/`f64`/`f8e4m3fn`/`f8e5m2`/`i32`/`i64`/`bool`） |
| `tf.zeros / ones / full / empty / arange / randn(...)` | 构造张量；支持 `*_like(x)` |
| `t.to(dtype=..., device=...)`, `t.contiguous()`, `t.detach()`, `t.clone()` | 类型/设备迁移与视图物化 |
| `t.reshape / view / transpose / permute / slice / split / chunk / expand` | 零拷贝 `PendingView` 视图操作 |
| `tf.cuda.synchronize()`, `tf.cuda.profile()`, `tf.cuda.CUDAGraph()` | 流同步、GPU Event 剖析与图捕获 |

### 2. 编译与自动微分
| 接口 | 说明 |
| :--- | :--- |
| `@tf.compile(dynamic={arg_idx: axis_or_axes, ...})` | 追踪并编译函数为静态 `ArenaPlan` + 融合核程序；支持 `.explain()` 查看编译报告与预测代价 |
| `loss.backward()` / `tf.no_grad()` / `tf.checkpoint(fn, *args)` | Eager 与 `@tf.compile` 统一的自动微分与激活重计算 |
| `tf.autograd.Function` | 自定义前反向函数基类 |

### 3. 神经网络与算子（`tf.nn` / `tf.nn.functional as F`）
- **核心层**：`nn.Module`, `nn.Linear`, `nn.Embedding`, `nn.RMSNorm`, `nn.LayerNorm`, `nn.Conv2d`, `nn.BatchNorm2d`, `nn.GroupNorm`, `nn.RotaryEmbedding`, `nn.MoE`, `nn.Engram`
- **高频函数**：`F.scaled_dot_product_attention`, `F.rms_norm`, `F.layer_norm`, `F.conv2d`, `F.max_pool2d`, `F.avg_pool2d`, `F.cross_entropy`, `F.linear_cross_entropy`, `F.swiglu`, `F.silu`, `F.gelu`, `F.softmax`, `F.topk`, `F.grouped_matmul`, `F.causal_conv1d`, `F.sample_tokens`

### 4. 优化器、调度与 IO
- **优化器（`tilefusion.optim`）**：`AdamW`, `Adam`, `SGD`, `Muon`, `clip_optimizer_grads`（支持 `fused_bucket=True`、`Kahan`/SR 状态）
- **调度器（`tilefusion.optim.lr_scheduler`）**：`WarmupCosineScheduler`, `LinearScheduler`, `StepLR`
- **序列化（`tilefusion.io`）**：`load_safetensors`, `save_safetensors`, `load_gguf`, `save_checkpoint`, `load_checkpoint`（零 Pickle）

### 5. 自定义外部算子
```python
tf.register_external_op(name: str, fn: Callable[[ExternalOpContext], None]) -> None
tf.unregister_external_op(name: str) -> None
tf.custom_op(name: str, inputs, out_specs, attrs=None, side_effecting=True) -> tuple[Tensor, ...]
```

---

## 二、C++23 核心编译器 API（`import tilefusion;`）

核心库严格纯 C++23（零外部依赖），主要模块与入口如下：

| 模块 | 核心类型与函数 |
| :--- | :--- |
| `tilefusion.core` | `DType`, `Dim`, `DimExpr`, `SymbolSpec`, `TensorDesc`, `Diagnostic` |
| `tilefusion.hardware` | 纯 POD `TargetHardware`（含物理规格、能力位与后端 launch 延迟）、`ExecutionMode`（`direct_launch` / `captured_graph`）、`default_target_hardware()`、`target_hardware_for_sm()` |
| `tilefusion.ops` | Tier 1 / Tier 2 / Tier 3 (`CustomOp`) 全部算子结构与 `OpTraits` |
| `tilefusion.graph` | `GraphBuilder`, `Graph`, `verify(g)`, `dump(g)`, `optimize_graph(g, GraphOptimizeOptions{.target_hw = ...})` |
| `tilefusion.cost` | `KernelCostContract`, `KernelCostEstimate`, `BottleneckPipe`, `estimate_{matmul,conv2d,attention,pointwise,reduce,norm}_cost`, `estimate_fused_delta_us` |
| `tilefusion.fusion` | `FusionOptions`, `FusionPlan`, `plan_fusion(g, opts)` |
| `tilefusion.memory` | `BufferLifetime`, `ArenaPlan`, `MemoryPlan`, `OutputAliasMode`, `CompiledOutputSpec`, `SchedulePlan`, `plan_arena`, `plan_dynamic_arena` |
| `tilefusion.lowering` | `CompileOptions`, `CompiledProgram`（自包含 `steps`/`outputs`/`memory`/`schedule` 及 `eval_output_shapes`/`plan_dynamic_arena`）、`compile(g, opts)`, `dump(prog, g)` |

---

## 三、Runtime 与 C++ 前端头文件入口

### 1. 公共 POD 类型（`tilefusion/common/types.hpp`）
- 位于 `common/include/tilefusion/common/types.hpp`，作为编译器、Runtime 与前端共享的唯一 POD 类型定义来源（零模块/外部依赖）：
  - `DType`, `Device`, `DeviceType`, `MemoryKind`, `RuntimeError`
  - `ExecutionMode`, `ArchFamily`, `TargetHardware` 及各架构硬件明细结构

### 2. Runtime 桥接 API（`tilefusion_runtime`）

```cpp
#include "tilefusion/common/types.hpp"
#include "tilefusion/runtime/backend.hpp"
#include "tilefusion/runtime/compiler_bridge.hpp"

// 1. 获取 CUDA 后端与可选能力访问器（不支持时返回 nullptr）
auto be = tilefusion::runtime::cuda_backend(0);
const auto* hw_info = (*be)->hardware_info();  // HardwareInfoCapability*
// 其他能力访问器：event_capability(), graph_capability(), profiling_capability()
// 作用域辅助：tilefusion::runtime::ProfileGuard / StreamGuard
tilefusion::TargetHardware hw = tilefusion::runtime::query_target_hardware(**be);

// 2. 编译 Graph -> 自包含 CompiledProgram
tilefusion::CompileOptions opts{.target_hw = hw, .execution_mode = tilefusion::ExecutionMode::direct_launch};
auto prog = tilefusion::compile(graph, opts);

// 3. 后端仅消费 CompiledProgram（彻底脱离 Graph），执行 ttn 编译与 res.shared 静态保险丝
auto exec = tilefusion::runtime::compile_program(**be, *prog);
(*exec)->execute(input_ptrs, host_scalars, symbol_values, output_ptrs);
```

### 3. C++ 前端算子伞状头与 Host 稀疏表
- **算子伞状头**：`#include "tilefusion/frontend/ops.hpp"`（位于 `frontend/include/tilefusion/frontend/ops.hpp`），聚合 `frontend/include/tilefusion/frontend/ops/` 下的按域拆分头文件（`pointwise.hpp`、`view.hpp`、`reduce.hpp`、`linalg.hpp`、`nn.hpp`、`moe.hpp`、`cv.hpp`、`serialization.hpp`、`custom.hpp`）。
- **Host 稀疏表**：`#include "tilefusion/host/sparse_host.hpp"`（位于 `frontend/host/include/tilefusion/host/sparse_host.hpp`），提供 `HostSparseTable`、`SparseHostOptimConfig` 与 `DedupPlan`。
