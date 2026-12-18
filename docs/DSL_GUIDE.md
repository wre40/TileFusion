# TileFusion C++23 嵌入式 Triton DSL 指南（`tilefusion.ttir.dsl`）

> **状态**：核心 DSL、`DslOpRegistry`、`KernelStepBuilder`/`ClusterStepBuilder`、双模 `Tensor2D` 与 `StatePack` 等高阶原语已全部落地（`src/ttir_dsl.cppm`、`src/ttir_dsl.cpp`、`@tf.library.custom_op`）。
> **定位**：兼具**核心编译器 Lowering 生产力层**与**面向用户的零成本自定义 GPU 算子接口**，纯 C++23 `import std;`、零外部依赖、GPU 运行期严格零开销。

---

## 一、核心概念

`tilefusion.ttir.dsl` 在 `ttir::Emitter` 之上提供一层 ~500 行的薄封装：仅在编译期执行一次 C++ lambda 发射等价 TTIR，随后走框架内置 `ttn` 缓存、静态 `ArenaPlan` 与 `CUDAGraph`，并可跨后端编译至 CUDA / ROCm / 昇腾 BiShengIR。

- **`dsl::Tile`**（16 字节值对象）：包装 `{KernelBuilder*, ttir::Value}`，直接复用 `ttir::Type` 元信息；
- **`dsl::KernelBuilder`**：提供 `program_id`、`arange`、`swizzle_2d`、`tensor_2d`、`for_range`、`if_then` 与无异常 Sticky Error 诊断（带 `std::source_location`）；
- **`dsl::Tensor2D`**：统一 2D 块视图，按 `use_tma` 自动切换 `tt.descriptor_load/store/reduce` 与 `addptr + load/store + mask`。

---

## 二、类型与隐式广播规则

| 运算形态 | 规则 |
| :--- | :--- |
| `Tile op C++标量`（如 `x * 0.5f`, `offs < N`） | 自动提升为同 `ScalarType` 并 `splat`（整/浮点混算报错） |
| `Ptr + IntTile` | 自动发射 `tt.addptr`（自动 `splat` 标量指针） |
| 同类型不同形状 `Tile op Tile` | 按右对齐 NumPy/Triton 规则自动广播 |
| 不同位宽/类型 `Tile op Tile`（如 `f16 + f32`） | **禁止静默隐式转换**，必须显式 `.f32()` / `.i64()` / `.to(dt)` |
| 整除与比较 | 默认有符号；无符号显式调用 `dsl::udiv` / `dsl::ult` 等 |

---

## 三、核心原语速查

- **算术 / 位 / 比较**：`+ - * / % & | ^ < <= > >= == !=`、`dsl::ceildiv(a, b)`、`dsl::shrsi(a, b)`、`dsl::shrui(a, b)`、`dsl::where(cond, a, b)`、`dsl::join(a, b)`
- **形状与类型**：`x.col()` (`[:, None]`)、`x.row()` (`[None, :]`)、`x.unsqueeze(ax)`、`x.trans()`、`x.f32()` / `.f16()` / `.bf16()` / `.i32()` / `.i64()` / `.to(dt)` / `.bitcast(dt)`
- **数学 / 归约 / 矩阵**：`dsl::exp`, `exp2`, `log`, `sqrt`, `rsqrt`, `silu`, `gelu`, `sigmoid`, `sum(x, ax)`, `max(x, ax)`, 多输入多输出 `dsl::reduce(inputs, ax, combine_fn)`, `dot(a, b, acc, {.precision = ...})`
- **访存、原子操作与性能旋钮**（C++23 Designated Initializers）：
  ```cpp
  auto x = dsl::load(ptrs, {.mask = m, .other = 0.0, .cache = CacheModifier::cg, .evict = EvictionPolicy::evict_last});
  auto fp8 = dsl::load_typed(ptrs, ScalarType::f8e4m3fn, {.mask = m});
  dsl::store(out_ptrs, y, {.mask = m});
  dsl::store_typed(out_ptrs, fp8, ScalarType::f8e4m3fn, {.mask = m});
  auto old = dsl::atomic_add(out_ptrs, val, {.mask = m}); // 以及 atomic_rmw / atomic_max
  k.assume_divisible(M, 16);
  k.assume_contiguous(offs, 16);
  ```
- **4D/BHSD 双模视图与 TMA Gather/Reduce**：
  ```cpp
  auto Q = k.tensor_bhsd(q_ptr, {B, H, S, D}, {sB, sH, sS, sD}, batch_id, head_id, {BM, BK}, {.use_tma = use_tma});
  auto gathered = desc.descriptor_gather(indices, col_off);
  desc.descriptor_reduce(indices, col_off, val);
  ```
- **多状态循环（`std::tuple` 结构化绑定 & 动态 `dsl::StatePack`）**：
  ```cpp
  auto [m_i, l_i, acc] = k.for_range(0, seq_k, BN, std::tuple{m0, l0, o0},
    [&](dsl::Tile j, dsl::Tile m_i, dsl::Tile l_i, dsl::Tile acc) {
      ...
      return std::tuple{m_new, l_new, o_new};
    });
  // 可变数量状态 Tile：
  auto outs = k.for_range(0, n, step, dsl::StatePack{t0, t1},
    [&](dsl::Tile i, std::span<const dsl::Tile> state) { return dsl::StatePack{...}; });
  ```

---

## 四、示例：20 行编写 Fused RMSNorm 与 TMA GEMM

```cpp
// 1. Fused RMSNorm
auto row = k.program_id(0), cols = k.arange(0, BLOCK_N);
auto mask = cols < N;
auto off  = row.i64() * N + cols.i64();
auto x = dsl::load(x_ptr + off, {.mask = mask, .other = 0.0}).f32();
auto w = dsl::load(w_ptr + cols.i64(), {.mask = mask, .other = 0.0}).f32();
auto rstd = dsl::rsqrt(dsl::sum(x * x, 0) / float(N) + eps);
dsl::store(y_ptr + off, (x * rstd * w).to(x_ptr.dtype()), {.mask = mask});

// 2. 指针 / TMA 双模 GEMM（上层零 TMA 分支）
auto [pm, pn] = k.swizzle_2d(k.program_id(0), M, N, BM, BN, 8);
auto A = k.tensor_2d(a_ptr, {M, K}, {K, 1}, {BM, BK}, {.use_tma = use_tma});
auto B = k.tensor_2d(b_ptr, {K, N}, {N, 1}, {BK, BN}, {.use_tma = use_tma});
auto C = k.tensor_2d(c_ptr, {M, N}, {N, 1}, {BM, BN}, {.use_tma = use_tma});
auto acc = k.for_range(0, K, BK, k.zeros({BM, BN}, ScalarType::f32),
  [&](dsl::Tile ko, dsl::Tile a) { return dsl::dot(A.load(pm * BM, ko), B.load(ko, pn * BN), a); });
C.store(pm * BM, pn * BN, dsl::silu(acc).to(c_ptr.dtype()));
```

---

## 五、面向用户的自定义算子注册（`DslOpRegistry`）

用户通过 `tf::register_dsl_op(name, {.infer, .launch, .emit})` 注册自定义核后，编译器会直接将其降级为原生 `CompiledKernelStep`（绕过 `ExternalOp` 回调），自动纳入 `ArenaPlan`、磁盘缓存与 `CUDAGraph`：

```cpp
tf::register_dsl_op("mylib::fused_bias_silu", {
  .infer  = [](auto ins, auto) { return std::vector{ins[0]}; },
  .launch = [](auto ins, auto, auto, const auto&) {
    return tf::DslLaunchSpec{.grid = {tf::ceildiv(ins[0].numel(), 256)}, .warps = 4, .stages = 2};
  },
  .emit   = [](dsl::KernelBuilder& k, auto ins, auto outs, auto syms, auto, auto&) {
    auto idx = k.program_id(0) * 256 + k.arange(0, 256);
    auto m   = idx < syms[0];
    auto x   = dsl::load(ins[0] + idx.i64(), {.mask = m, .other = 0.0});
    auto b   = dsl::load(ins[1] + (idx % syms[1]).i64(), {.mask = m, .other = 0.0});
    dsl::store(outs[0] + idx.i64(), dsl::silu(x + b), {.mask = m});
  },
});
```

Python 侧可通过 `tf.ops.load_library(...)` 加载后配合 `@tf.library.custom_op` / `.register_autograd` 透明调用。

---

## 六、Lowering 构建器与高阶原语（`KernelStepBuilder` / `Tensor2D` / `StatePack`）

1. **`KernelStepBuilder` & `ClusterStepBuilder`**：统一封装 `KernelSignature` 绑定、`SymbolicDim`/`GridExpr` 推导（`grid_from_dim_1d` / `grid_ceildiv_1d` / `grid_ceildiv_2d`）、`lane`/`wait_step`/`record_sync`、`CompiledKernelStep` 与 `KernelCostContract` 组装。
2. **双模 `Tensor2D` 与动态状态 `for_range`**：扩展 `Tensor2D` 支持 4D/BHSD 步长视图（`tensor_bhsd` / `make_strided_bhsd`）及 `descriptor_gather`/`descriptor_reduce`，为 `for_range` 补充动态 `dsl::StatePack` 重载，消除了 `lowering_attention*.cpp` 与 `lowering_conv_bwd.cpp` 中双套 `if (use_tma)` 与 `e.for_loop` 分支。
3. **补齐高频原语**：提供 `dsl::ceildiv`、`dsl::atomic_rmw`/`atomic_add`/`atomic_max`、多输入多输出 `dsl::reduce`、`shrsi`/`shrui`/`join` 以及 `load_typed`/`store_typed`（FP8 / bool）。
4. **多 Pass 泛型骨架**：`lowering_cv_norm.cpp`（`for_each_gn_cg_tile`）、`lowering_pool.cpp`（`run_2d_dynamic_window`）提供共享骨架，核心 Lowering 均已基于 DSL 与 `ClusterStepBuilder` 实现。
