# ttn：TTIR → NVPTX（预编译）

把 Triton 3.9.0 的 TTIR 文本编成 NVPTX 汇编的 C 库，接口见 [include/ttn.h](include/ttn.h)。它是 [TTIR 迁移](../../docs/ttir-migration.md)中**库外执行器**的依赖：`tilefusion::tilefusion` 核心不包含、不链接它，仍只依赖 C++ 标准库。PTX → cubin 由执行器用 ptxas 或驱动 JIT 完成。

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| `bin/ttn.dll` | 23,803,392 | `8B999DBE585D4C72E9877C536A1389A738325F7D385596FCF25623E351291C0B` |
| `lib/ttn.lib`（导入库） | 2,522 | `A732389F73EB49BA13E3BB3BCBB80908CD9F0EC1BFB39CE21B637CBD92BD918A` |
| `include/ttn.h` | 2,591 | `05BC2427F71A9C480AFC3ECE389F1BEC1BA249EE4A6D6845DDD3C925C01504CA` |

## 来源

- 源码与构建脚本：`<triton-strip>`（见其 README）。
- Triton `v3.9.0`（`b7ddcf86`），补丁：`PartitionLoops.cpp` 歧义修复、移除未用 `ProtonIR`、AMD 专用 MLIR 依赖按后端条件化。
- LLVM/MLIR `llvm/llvm-project@b010a18d`（Triton v3.9.0 `cmake/llvm-info.json`），仅构建 142/505 个最小依赖库，开启 ThinLTO、`-Oz` 默认 + 热路径 `/O2`、无 unwind tables、无 PDL、目标过滤的 `IntrinsicImpl.inc` 与 GPU-only 裁剪。
- xclang clang-cl 23.1.3，目标 `x86_64-pc-windows-msvc`，`/MD`，微软 STL。
- 运行时依赖：系统 DLL 与 VC++ 运行库（`MSVCP140.dll`、`VCRUNTIME140.dll`、`VCRUNTIME140_1.dll`）。接口是 C ABI，与 TileFusion 使用的 libc++ 不冲突。

## 已验证（2026-11-19）

- `testdata` 中逐点与 matmul 两个 TTIR，sm_89、`ptx_version=88`、`num_warps=4`、`run_ttir_passes=0`：PTX 与 triton-windows 3.9.0.post30 逐字节一致（换行统一为 LF），入口名、warp 数、共享内存一致。
- sm_89/90/100 分别生成 `mma.sync`/`wgmma.mma_async`/`tcgen05.mma`。
- 单核热编译：`pointwise` 7.9 ms、`mm` 96.6 ms；4 线程并发编译 16 次 `mm` 总计 415.4 ms（26.0 ms/kernel），结果全量逐字节一致。

## 使用要点

- `ptx_version` 必须显式给出；`num_warps` 是 2 的幂。
- 对照 `triton.compile("x.ttir")` 时传 `run_ttir_passes = 0`；默认 1 与 Python 前端一致。
- 发射时 block 为 `32 × result.num_warps`，动态共享内存为 `result.shared`；kernel 末尾有两个隐含 scratch 指针参数（大小为 0 时传空指针）。
- 支持多线程无锁并发编译（每线程独立缓存 `MLIRContext`）；每次 `ttn_compile` 之后都要调用 `ttn_result_free`。

更新时从 `<path-to-ttn-install>` 复制 `bin`、`lib`、`include`，并更新上表哈希。
