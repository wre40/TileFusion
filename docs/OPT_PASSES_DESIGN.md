# TileFusion 中端优化 Pass 设计方案

> **状态**：设计文档（暂未实现）。前置架构（`SymbolicProgram` + IR 驱动代价模型）已在提交 `7f233b1` 落地。
> **遵循原则**：[AGENTS.md](../AGENTS.md) 与 [REFACTOR_V2_EXECUTION.md](./REFACTOR_V2_EXECUTION.md) 二期 5A 约定——小文件、单向保证、零后端算子特判、按 Pass 独立开关并与关闭态做数值与同形状性能消融对照。

---

## 1. 架构定位与边界

TileFusion 的核心哲学是：**L1 锁死并行/归约/访存结构，L2 保持纯函数 Tile SSA，Cost Model 直接读符号 IR 选型，后端只消费定长 `pce::Program`**。

因此，所有中端优化 Pass 全部落在 **`Graph` → `pce::SymbolicProgram` → `pce::specialize`** 之间，**不侵入前端 Autograd，也不侵入 CPU/CUDA 后端**：

```text
Graph (SSA)
  │
  ▼  1. Graph 级拓扑与布局整理（DCE / CSE / 布局抵消）
KernelDAG（每个计算节点持有一份绑定了 OpParams 标量的 pce::SymbolicProgram）
  │
  ▼  2. 交替优化循环（直至不动点或轮次上限）
  │     ┌─────────────────────────────────────────────────────────────┐
  │     │  (a) 核内 Compute Pass（SymbolicProgram -> bool）            │
  │     │        L2 常量/标量折叠、代数化简、L2 CSE/DCE、L1 Slice/Coord去重 │
  │     │  (b) 核间 Cost-Aware Fusion Pass（KernelDAG -> bool）        │
  │     │        合法性检查 → 合成候选 fused: SymbolicProgram           │
  │     │        → 对 fused 跑一轮核内 Compute Pass 清理跨边界冗余       │
  │     │        → 调 Cost Model 评估 select_schedule(fused)           │
  │     │        → 仅当可行且 total_s < cost(P) + cost(C) 时接受        │
  │     └─────────────────────────────────────────────────────────────┘
  │
  ▼  3. 终选调度 + 特化 + 内存规划
select_schedule → pce::specialize → Concrete pce::Kernel
  + MemoryPlan（在融合之后分配 Arena，被消除的中间张量占 0 字节）
  │
  ▼
CPU / CUDA / Oracle 后端（零算子特判，直接执行定长 pce::Program）
```

**为什么必须交替运行 Compute Pass 与 Fusion Pass？**
- **融合为计算折叠创造机会**：相邻两个核合并后，跨边界经常出现重复的 `X.slice(...)`、`scale(scale(x, a), b)`、`transpose(transpose(x))`、或仅被前驱消费的死状态/死输出。
- **计算折叠为下一轮融合解锁预算**：L1 Slice 去重和 L2 DCE 会立刻降低 `CostProfile` 中的 `outer_reads`/`step_reads`/`scratch_tiles` 和片上字节数，使原本因片上容量或开销被 Cost Model 拒绝的下一跳融合变为可行且更优。

---

## 2. 实测热点依据

基于当前本机 MiniGPT（`B=4, T=64, D=128, L=2`）训练步的 IR 剖析，整步共 **396 个图算子**，前六大高频算子为：

| 算子 | 次数 | 主要来源与浪费 |
| --- | ---: | --- |
| `sum_rows` | 64 | bias 梯度归约、Norm/Attention 反向行归约 |
| `transpose` | 64 | Linear 反向的 `X^T @ dY`、`dY @ W^T` 产生大量独立拷贝核 |
| `gemm` | 47 | 线性层前反向；紧邻 `add_row` / `add` / `scale` / 激活未融尾声 |
| `add` | 42 | 残差连接、梯度累加链，产生大量访存受限小核 |
| `scale` | 40 | 反向梯度缩放、标量系数连乘 |
| `mul` | 39 | 激活反向掩码、门控与逐点链 |

仅 `transpose`、`add`、`scale`、`mul` 四类纯搬运/逐点核就占 **185/396（47%）**。在保持后端简洁的前提下，中端 Pass 的首要目标就是**消灭这批独立搬运核与访存受限小核**。

---

## 3. 优化 Pass 清单

所有 Pass 均设计为无状态、可独立开关的函数（`bool run(...)` 返回是否改写 IR），且每次改写后都满足 `pce::verify_symbolic` 不变量。

### 3.1 Graph 级 Pass（跨算子拓扑，廉价前置）

| Pass | 职责与改写规则 | 预期收益 |
| --- | --- | --- |
| **G1. Graph DCE / CSE** | 清除不被图输出可达的死节点（如推理或无需梯度的辅助输出）；合并同算子、同参数、同输入的重复节点。 | 消除冗余计算与无用中间缓冲。 |
| **G2. Graph 代数与拷贝抵消** | `transpose(transpose(x)) -> x`；`scale(x, 1) -> x`；`scale(scale(x, a), b) -> scale(x, a*b)`；`permute_4d` 互逆抵消。 | 零成本砍掉反向图自动生成的冗余链路。 |
| **G3. 布局 View 吸收（View Folding）** | 将 `transpose`（需补 `ViewKind::transpose_2d`）和 `permute_4d` 作为虚拟 `View` 直接附着到消费者 `gemm` / `bmm` / `rope` / `flash_attn` 的 `Slice` 上，当原 `transpose`/`permute_4d` 无其他消费者时直接删除独立搬运核。 | **直接消灭 MiniGPT 反向中的绝大部分 64 个 `transpose` 与 MHA 重排核**，同时省去对应 Arena 显存。 |

### 3.2 核内 Compute Pass（单个 `pce::SymbolicProgram` 原地化简）

| Pass | 职责与改写规则 | 预期收益 |
| --- | --- | --- |
| **C1. 常量与标量折叠** | 当 `OpParams` 标量或 `full_axes` 已知时，将 `dim_scalar(full_axis)` 和 `Op::scalar_param` 转为 `Op::literal`；对纯字面量运算（`+ - * / exp log sqrt rsqrt`）直接编译期求值。 | 消除运行期标量重复计算，暴露更多代数化简。 |
| **C2. L2 代数化简** | `x + 0 -> x`、`x - 0 -> x`、`x * 1 -> x`、`x / 1 -> x`、`x * 0 -> 0`、`x - x -> 0`、`transpose(transpose(x)) -> x`、`cast(cast(x, T), T) -> cast(x, T)`、`select(1, a, b) -> a`、`select(0, a, b) -> b`。 | 清理融合和反向自动微分引入的恒等/零元开销。 |
| **C3. L2 SSA CSE & DCE** | 在每个 `SymPayload` 内按 `(op, args, literal, dim, dtype)` 做公共子表达式消除；自底向上标记从 `results` 可达的指令并剪除死指令与未使用的 `Payload` 返回值。 | 减少寄存器占用与 ALU/向量指令数。 |
| **C4. L1 块级 CSE & DCE** | 在 `prologue`、`reduce->step`、`body` 中合并完全相同的 `(tensor, offsets, shape, view, pad)` `SymSlice` 和相同 `SymCoord`；剪除不被 `stores` 或 `step.results` 依赖的绑定、死 `reduce` 状态与多余输入张量。 | **融合的关键放大器**：两个核合并后共享同一输入张量时，DRAM 读取量与片上缓冲直接减半，Cost Model 立即可见。 |

### 3.3 核间代价感知融合 Pass（`KernelDAG` + `CostModel`）

所有融合均在 `SymbolicProgram` 层面完成，不写死算子名（如不写 `if (gemm && relu)`），完全由 L1 结构和 `CostModel` 驱动：

| Pass | 结构合法性前提 | 合并方式 | 收益与边界 |
| --- | --- | --- | --- |
| **F1. 逐点 / 逐行链式融合（Vertical Pointwise & Row Fusion）** | 生产者与消费者无 `tile_reduce`（或仅有全宽行规约 `n_full_axis`），`grid` 轴一致，消费者对生产者输出的 `Slice` 与生产者 `Store` 的 `offsets`/形态完全一致，且合并不引入环路。 | 将生产者的 `body` 绑定内联到消费者 `body` 前，替换消费者对生产者输出 `Slice` 的 SSA 引用；若生产者输出无其他外部消费者，则移除该 `Store` 与中间缓冲。 | 合并 `add`/`mul`/`scale`/`gelu`/`silu`/`swiglu`/Norm/Softmax/梯度累加链，大幅削减 launch 与 DRAM 往返。 |
| **F2. 归约尾声融合（Reduction / Contraction Epilogue Fusion）** | 生产者含 `tile_reduce`（如 `gemm`、`bmm`、`conv2d_im2col`、`flash_attn`），消费者无 `tile_reduce`，且消费者的 `grid` 与生产者一致、读取生产者的 `offsets` 与生产者 `Store` 对齐（或为行/列广播辅助输入如 bias/residual）。 | 将消费者 `body` 内联追加到生产者的 `body` 尾声中；中间累加器留在寄存器/片上直接参与尾声计算后写出。 | 通用表达 `gemm + bias + silu/gelu/relu + residual + cast`，彻底告别手工枚举每一种融合模板。 |
| **F3. 同源水平融合（Sibling / Horizontal Fusion，后置可选）** | 两个无数据依赖的兄弟核共享相同的 `grid`、相同的输入张量读取模式（如多路逐点梯度、或共享 `X` 的 `Q/K/V`、`gate/up` 投影）。 | 合并 `body`（或同轴 `reduce`）并多输出 `stores`，交由 **C4（L1 Slice CSE）** 自动合并重复输入读。 | 减少共享输入的 DRAM 重读与 launch 次数；受片上寄存器预算严格门控。 |

#### 代价门控规则（Cost-Guided Acceptance Gate）

对每一个通过结构合法性检查的融合候选 `(P, C)`：
1. 构造候选 `fused = merge_symbolic(P, C)`；
2. 对 `fused` 运行一轮 **C1–C4 核内 Compute Pass**，再跑 `verify_symbolic(fused)`；
3. 调用现有的 IR 驱动代价模型：`cost::select_schedule(cost::analyze_pce(fused), shape, hw)`；
4. **准入条件**：
   - `select_schedule` 必须找到硬件可行方案（未超出片上/寄存器上限）；
   - `fused.estimate.total_s < P.estimate.total_s + C.estimate.total_s`（可配最小收益比例，避免微弱收益增加编译时间）；
   - 若多消费者场景下仍需保留 `P` 的原输出，额外 `Store` 的写入开销自动由 `CostProfile::writes` 计入，无需特判。

---

## 4. 明确不纳入中端 Pass 的内容

为防止架构膨胀，以下事项**不**放进中端通用优化 Pass：
- **不规则索引算子融合**：Tier 3 原语（`gather_*` / `scatter_*` / `argmax_rows` / `cumsum`）作为融合屏障，保持边界清晰。
- **跨块全局同步 / 任意循环重写**：不破坏 L1“每块独立、写互不重叠”的静态保证。
- **重型 LLVM 风格 PassManager 框架**：不建泛型 `AnalysisManager` / 注册表体系；`compiler/opt/` 用直接、可读的函数组合与固定上限循环即可。
- **设备实测自动调优（Level-2）**：中端融合始终以 Level-0/Level-1 屋顶线 `CostModel` 决策，编译期零设备探测。

---

## 5. 落地前仅需的两个最小前置件

`7f233b1` 已打通 `SymbolicProgram`、`verify_symbolic`、`analyze_pce(SymbolicProgram)` 与 `specialize`。正式开启融合 Pass 前，需补齐两处前置能力：

1. **新增 `ViewKind::transpose_2d`**：在 `pce::View`（及 CPU/CUDA/Oracle 视图读逻辑）增加 2D 转置虚拟视图，使 **G3（View Folding）** 可把 `transpose` 零拷贝吸收到 `gemm`/`bmm` 的 A/B 输入端。
2. **重构 CPU 后端为“通用 C 编译器（`ComputeFn`）+ 高性能 PE 原语”（Batch 0）**：
   - **背景**：当前 `host/backends/cpu/` 存在 4 条割裂路径（标量 `jit_compiler.cpp`、硬编码 4 枚举尾声的 `dot_microkernel.cpp` + `dot_emit.cpp`、C++ 解释器 `tile_eval.cpp`、`view_kernel.cpp`），不仅存在 3 套重复的 `pce::Op` 求值器，且在遇到融合尾声时会直接 `throw("unsupported epilogue")`。
   - **设计**：彻底取消算子分派分支，严格按 PCE 的 **C（Compute）+ PE（Partition / Execute）** 统一为唯一一条高性能 JIT 执行链路（与 CUDA 后端 TTIR/TTN 形成完全对称）：
     - **C 编译器（`compute_jit.cpp` + `simd_ops.hpp`）**：依托 AsmJit 将任意 `pce::Payload` 整体编译为原生 AVX2/SSE2 函数 `ComputeFn`，统一 ABI 为 `void(const StridedBuf* ins, const StridedBuf* outs, float* scratch)`（`StridedBuf = {float* ptr, size_t stride}`）。
       - 编译期定长 `[R, C]` 满块（循环界全常量，零越界分支），静态着色复用线程局部 L1 `scratch`（执行期零 `malloc`）；
       - 逐点/广播走 AVX2 8 宽 / SSE2 4 宽向量化与单用表达式寄存器融合；
       - 行归约（`row_sum`/`row_max`）走 SIMD 向量规约 + 水平收口；
       - 矩阵乘（`Op::dot`）在机器码内直接调用 `dot_emit.cpp` 的 `6 × NR` FMA 微核（支持可选 `acc` 累加）；
       - 视图与转换（`transpose`/`left_half`/`right_half`/`concat`/`cast`）统一内联发射。
     - **高性能 PE 原语（`pe_ops.cpp` + `pe_executor.cpp`）**：
       - `PE::tile_map`：持久 `ThreadPool` 并行调度 + L2 swizzle（`group_m`）+ 线程局部对齐 L1 `scratch`；
       - `PE::pack_shared`：基于 L1 切片轴无关性的通用面板预打包（凡被 `Op::dot` 消费且不依赖另一并行网格轴的 `Slice`，自动并行打包一次并跨块复用，保住 850 GFLOPS `f16` GEMM 峰值）；
       - `PE::slice` / `PE::store`：满块连续 `f32` 直接零拷贝传 `StridedBuf` 给 `ComputeFn`；边界尾块、`pad`、`f16↔f32`（F16C）与结构化 `view_slice` 由 PE 采集/裁剪，保证喂给 `ComputeFn` 的永远是合法定长满块；
       - `PE::coord` / `PE::tile_reduce`：坐标向量生成与 ping-pong 状态槽 + 动态 `[lower, upper)` 步进 `BK`，每步单次直调原生 `ComputeFn`。
   - **净收益**：彻底删除 `pce_to_micro_ir.cpp`、`micro_ir.hpp`、标量 `jit_compiler.cpp`、`tile_eval.{hpp,cpp}`、`dot_microkernel.cpp`、`view_kernel.cpp` 及 `enum class Epilogue`；`Backend::compile` 零算子嗅探，任意内建与未来融合 PCE IR 均以全速 SIMD 原生执行。

---

## 6. 建议的小文件布局与分批实施计划

### 目录布局（每个文件控制在 45–260 行）

**前置 CPU 通用 C 编译器 + 高性能 PE 原语（`host/backends/cpu/`）**：
```text
host/backends/cpu/
├── native.hpp           # Native<Fn>、Simd、StridedBuf、ComputeFn、DotFn (~60 行)
├── simd_ops.hpp         # 唯一一份 AVX2/SSE2 向量+标量 L2 原语发射器 (~140 行)
├── dot_emit.cpp         # 6×NR FMA 微核 emit_dot + F16C 打包/解包原语 (~100 行)
├── compute_jit.cpp      # 通用 C 编译器：任意 pce::Payload -> 原生 ComputeFn (~260 行)
├── pe_ops.cpp           # PE 原语：slice / view_gather / coord / store / pack_shared (~190 行)
├── pe_executor.cpp      # 唯一统一 PE 执行器：tile_map + prologue + tile_reduce + body (~170 行)
├── backend.cpp          # Backend::compile = 编译全部 Payload + 装配 PE 执行器 (~45 行)
├── extern_ops.cpp       # Tier 3 原语（不变）
├── hardware_probe.cpp   # 硬件探测（不变）
└── thread_pool.{hpp,cpp}# 线程池（不变）
```

**中端优化 Pass（`compiler/opt/`）**：
```text
compiler/opt/
├── opt.cppm             # CompileOptions（各 Pass 独立开关）、KernelDAG、optimize() 入口
├── graph_opt.cpp        # G1(DCE/CSE) + G2(代数/拷贝抵消) + G3(View 吸收)
├── compute_fold.cpp     # C1(常量/标量折叠) + C2(代数化简) + C3(L2 CSE/DCE) + C4(L1 Slice/Coord CSE+DCE)
└── fuse.cpp             # F1(逐点/逐行融合) + F2(归约尾声融合) + 代价门控 + 交替驱动循环
```

### 分批验收顺序（每次只开一项，与关闭态对拍）
1. **Batch 0a — 通用 C 编译器（`ComputeFn`）+ 基础 PE 执行器**：
   - 落地 `simd_ops.hpp` + `compute_jit.cpp` + `pe_ops.cpp` + `pe_executor.cpp` + `backend.cpp`，先打通非 `dot` 与通用 `tile_reduce` 路径（覆盖逐点/Norm/Softmax/RoPE/AdamW/View/FlashAttention）。
   - 验收：全量 54 项与强制 SSE2 9 项对拍通过（误差 `< 1e-5`）；记录 CPU 逐点/Norm/Softmax/RoPE/AdamW、FlashAttention 与 MiniGPT 端到端提速。
2. **Batch 0b — `PE::pack_shared` + 清理旧路径**：
   - 补齐 `PE::pack_shared` 轴无关面板预打包与 `ComputeFn` 内 `Op::dot` 衔接，删除 `pce_to_micro_ir.cpp`、`micro_ir.hpp`、`jit_compiler.cpp`、`tile_eval.{hpp,cpp}`、`dot_microkernel.cpp`、`view_kernel.cpp` 与 `Epilogue` 枚举。
   - 验收：在 `tests/host/numerics.cpp` 新增合成融合尾声（`gemm + bias + silu + residual`、`gemm + gelu`、非整除 `7×19×13` 多输出）AVX2/SSE2 双模对拍；`tilefusion_cpu_bench` `GEMM+bias+ReLU f16 512³` 保持 ≥ 800 GFLOPS。
3. **Batch 1 — 核内 Compute Pass（C1–C4）+ Graph 清理（G1–G2）**：
   - 验收：全部既有测试在开/关两态下逐元素数值一致；新增 `tests/compiler/opt.cpp` 覆盖常量折叠、代数化简、L2/L1 CSE/DCE 与 `verify_symbolic` 不变量。
4. **Batch 2 — View Folding（G3，`transpose_2d` 吸收）**：
   - 验收：MiniGPT IR 算子数显著下降（64 个独立 `transpose` 核大幅消除）；CPU/CUDA 端到端对拍与 benchmark 记录前后耗时和显存变化。
5. **Batch 3 — 代价感知融合（F1 逐点/逐行 + F2 归约尾声）+ 交替迭代环**：
   - 验收：MiniGPT（目标 396 ops → ~130–180 ops）与 Mini ResNet-D 在 CPU/CUDA 上做 **OFF vs ON** 全套数值对拍、Arena 峰值显存对比、稳态 ms/step 与冷编译时间对比，记录在 [REFACTOR_V2_EXECUTION.md](./REFACTOR_V2_EXECUTION.md)。
