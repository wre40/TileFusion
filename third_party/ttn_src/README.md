# triton-strip

`ttn.dll`：Triton 3.9.0 的 TTIR 文本 → NVPTX 汇编，C API（`ttn/include/ttn.h`）。复刻 `triton/backends/nvidia/compiler.py` 的 `make_ttir` → `make_ttgir` → `make_llir` → `make_ptx`；不含 Python、Proton、AMD、ptxas 调用和命令行工具。PTX → cubin 由调用方用 ptxas 或驱动 JIT 完成。

## 目录

| 路径 | 内容 |
|---|---|
| `src/llvm-project` | `llvm/llvm-project@b010a18d`（Triton v3.9.0 `cmake/llvm-info.json`，打了下面的 GPU-only 剪裁补丁） |
| `src/triton` | `triton-lang/triton@v3.9.0`，打了下面的补丁 |
| `ttn/` | 包装库源码、CMake、`tests/ttn_check.c` |
| `scripts/` | `build_llvm.ps1`、`build_ttn.ps1`、`llvm_hot_o2.cmake`、`reference_ptx.py` |
| `build/`、`install/` | 构建与安装输出 |
| `testdata/` | 对照用 TTIR 与参考 PTX |

## 构建

工具链：xclang clang-cl 23（`x86_64-pc-windows-msvc`）、lld-link、`/MD`、微软 STL（`/clang:-stdlib=platform`），默认 `/clang:-Oz` + ThinLTO（`/clang:-flto=thin`）+ 无 unwind tables（`-DLLVM_ENABLE_UNWIND_TABLES=OFF`），并对核心热路径编译库（`LLVMSelectionDAG`/`LLVMInstCombine`/`LLVMAnalysis`/`LLVMScalarOpts`/`LLVMVectorize`/`LLVMNVPTXCodeGen`/`MLIRIR` 及 Triton 热库）单独提升为 `/O2` 以兼顾体积与编译速度。LLVM/MLIR 仅构建 `ttn.dll` 所需的 142/505 个最小传递闭包库，关闭断言、PDL、工具、测试、utils 与 LLVM-C dylib。

```powershell
./scripts/build_llvm.ps1   # 最小集 LLVM/MLIR → install/llvm（可加 -Clean 全量重建）
./scripts/build_ttn.ps1    # ttn.dll + ttn_check → install/ttn（可加 -Clean 全量重建）
```

## 源码补丁

### 对 Triton 源码的补丁（`src/triton`）
- `lib/Dialect/TritonGPU/Transforms/WarpSpecialization/PartitionLoops.cpp`：`getPartition((int)0)` → `getPartition(0u)`。clang-cl 的 MS 兼容模式把 `(int)0` 当作空指针常量，与 `getPartition(Operation *)` 产生歧义。语义不变。
- `lib/Conversion/TritonToTritonGPU/CMakeLists.txt`：移除未使用的 `ProtonIR` 链接依赖。
- `lib/Conversion/TritonGPUToLLVM/CMakeLists.txt`、`lib/Target/LLVMIR/CMakeLists.txt`：将 AMD 专用的 `MLIRGPUToROCDLTransforms`/`MLIRGPUTransforms`/`MLIRROCDLToLLVMIRTranslation` 放入 `if("amd" IN_LIST TRITON_CODEGEN_BACKENDS)` 条件中。

### 对 LLVM/MLIR 源码的补丁（`src/llvm-project`，全部受开关保护）
- `-DLLVM_INTRINSIC_KEEP_TARGETS=nvvm`（`llvm/utils/TableGen/Basic/IntrinsicEmitter.cpp`、`llvm/include/llvm/IR/CMakeLists.txt`）：保留全部枚举 ID，但 `IntrinsicImpl.inc` 仅生成通用与指定目标（NVVM）的字符串表/签名表/属性表。
- `-DLLVM_STRIP_GPU_ONLY`（`AutoUpgrade.cpp`、`TargetLibraryInfo.cpp`、`MCAsmBackend.cpp`、`AsmPrinter.cpp`、`CodeGenTargetMachineImpl.cpp`、`TargetPassConfig.cpp`）：跳过非 NVPTX 架构的 bitcode 升级、宿主 libc/SVML/SLEEF 向量库表、二进制 `MCObjectWriter`、`CodeViewDebug`/非 GPU 异常处理器、`MIRPrinter`、以及 FDO/BBSections/Outliner/Windows 热补丁等 CPU-only Pass。
- `-DMLIR_STRIP_GPU_ONLY=ON`（`SCFToControlFlow`、`SCF/Transforms`、`GPUCommon`、`GPUToNVVM`）：切断 `SCFToControlFlow → MLIRSCFTransforms → Linalg/Bufferization/SparseTensor` 以及 `GPUToNVVM → GPUTransforms → SPIRV/ROCDL/AMDGPU` 的多余传递依赖。
- `-DMLIR_ENABLE_PDL_IN_PATTERNMATCH=OFF`（MLIR 内置选项）：移除未使用的 PDL 字节码模式重写器。

## 包装层优化（`ttn/src/ttn.cpp`）

- 显式构造等价的 NewPM O3 优化流水线，移除 `LLVMPasses`（`PassBuilder`/`PassRegistry.def`）和 9 个 Legacy 聚合 `initialize*` 注册（改为按需最小注册）。
- 内存中直接将优化后的 `llvm::Module` 交给 `addPassesToEmitFile`，消除 `llmod->print()` + `llvm::parseIR()` 文本往返与 `LLVMAsmParser`/`LLVMIRReader` 依赖；`libdevice` 使用内存缓存的 `MemoryBuffer` + `getLazyBitcodeModule`。
- 关闭生产期冗余的 MLIR/LLVM Verifier；用线性扫描替换 4 次 `std::regex`；按线程复用 `MLIRContext`（每 64 次轮换）；在 `initOnce()` 一次性设置 NVPTX `cl::opt` 标志，移除全局互斥锁以支持多线程并发编译。

## 验证结果（2026-11-19）

| 项 | 优化前 | 优化后 | 变化 |
|---|---:|---:|---|
| LLVM 构建量 / CPU 耗时 | 505 库 / 50,582 CPU-s（~18 min） | 142 库 / 6,405 CPU-s（~5.5 min） | **-87.3% CPU-s / -70% 墙钟** |
| `ttn.dll` 体积 | 33.92 MiB（zip 14.11 MiB） | **22.70 MiB**（zip **9.49 MiB**） | **-33.1%**（-11.22 MiB） |
| `pointwise.ttir` 耗时 | 40.8 ms（CLI） | 30.0 ms（CLI）/ **7.9 ms**（热进程） | CLI -26% / 热编译 **~5×** |
| `mm.ttir` 耗时 | 175.8 ms（CLI） | 119.7 ms（CLI）/ **96.6 ms**（热进程） | CLI -32% / 热编译 **-45%** |
| 4 线程并发 `mm.ttir`（16 次） | 单线程串行（全局锁） | **415.4 ms**（**26.0 ms/kernel**，全量逐字节一致） | 吞吐 **~6.8×** |
| 对照 `triton-windows 3.9.0.post30` | `pointwise`/`mm` `sm_89` 逐字节一致 | `pointwise`（`sm_89`/`90`/`100`）与 `mm`（`sm_89`/`90`）**逐字节一致**；`mm` `sm_100` 指令与字节数（45,820 B）完全一致 | **0 性能损失** |

## 与 Python 路径的差异

- 默认 `run_ttir_passes = 1`，与 Python 前端一致；`triton.compile("x.ttir")` 会跳过 `make_ttir`，对照时传 0。
- `ptx_version` 必须显式给出，不探测 ptxas 版本。
- 未实现：`TRITON_*` 环境变量开关、sanitizer、Proton 插桩、`sched4reg`、`min_shared_mem`、IR override。
