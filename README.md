# TileFusion

> **v2 重构分支（P4A）**：Windows 上已验证 Python 原生扩展、`@tf.compile` 和实验性纯 C++ 整步训练。两端共用原生前端，支持 CPU / CUDA、静态二维 `f32` 训练、一维学习率输入和异步结果快照。Linux、完整模型与 wheel 尚未验收。详见[执行单](docs/REFACTOR_V2_EXECUTION.md#p4a-验收记录)。

### v2 快速验证（Windows）

使用包含 nanobind 3 的 `.venv`。构建目录内的 Python 包与源码目录隔离，避免加载旧扩展。

```powershell
pixi run --frozen cmake --preset windows-xclang-python -B build/p4a
pixi run --frozen cmake --build build/p4a
pixi run --frozen ctest --test-dir build/p4a --no-tests=error --output-on-failure
$env:PYTHONPATH = "$PWD/build/p4a/python"
```

```python
import tilefusion as tf

model = tf.nn.Linear(2, 1, bias=False)
opt = tf.optim.AdamW(model.parameters(), lr=1e-3)

@tf.compile
def train_step(x, y, lr):
    opt.zero_grad()
    loss = tf.nn.functional.mse_loss(model(x), y)
    loss.backward()
    opt.step(lr)
    return loss

loss = train_step(tf.tensor([[1, 2]]), tf.tensor([[3]]), tf.tensor([5e-4]))
print(loss.item())  # 显式读回
```

学习率是一维 `f32` Tensor，每组一个值。`step(lr)` 成功后持有新值，之后 `step()` 继续沿用；同形状换值不重新编译。`@tf.compile` 只接受固定签名的位置 Tensor 参数。显式校准用 `tf.host.calibrate("cpu")` 或 `tf.init(enable_level1_calibration=True, device="cuda")`。纯 C++ 使用 `windows-xclang` 预设和 `tilefusion::cpp` 目标，见[训练示例](tests/cpp/p4a.cpp)。

> 以下旧版功能、安装与性能说明不适用于当前分支。

TileFusion 是一个轻量级、零重依赖的深度学习算子编译器与张量计算框架：以只依赖 C++23 标准库（`import std;`）的核心算子编译器为底座，向上提供 Driver-Only CUDA 运行时与 AsmJIT 原生 CPU JIT 运行时、双模态 C++ 前端（Eager + `@tilefusion.compile` Symbolic Tracing）、统一 Autograd 引擎、原生融合优化器与 Python 接口（支持 Python 3.12 `abi3` 与 Python 3.15t `abi3t` Free-Threading），彻底摆脱 `torch`、`cuBLAS`、`cuDNN` 与 CUDA Toolkit 安装依赖。

---

设备与算子配置：见[运行时探测和编译期参数](docs/REFACTOR_V2_EXECUTION.md#p3-补充设备探测与算子特化)。

## 1. 核心架构分层

1. **纯 C++23 核心编译器（`tilefusion::tilefusion`，[src/tilefusion.cppm](src/tilefusion.cppm)）**：
   - **不可变 SSA 图 IR（[core.cppm](src/core.cppm)、[ops.cppm](src/ops.cppm)、[graph.cppm](src/graph.cppm)）**：支持静动态维度代数（`Dim` / `DimExpr` / `SymbolSpec`）、`DType`（含 `bf16` / `f16` / `f8e4m3fn` / `f8e5m2`）、边界存储捐赠（`GraphOutput::alias_input_ordinal`）、`GraphBuilder`（Sticky Error）、独立 `verify()` 与确定性 `dump()`。
   - **三层算子体系**：
     - **Tier 1 基础原语**：生成/逐点/视图/切片索引（含 `SliceUpdateOp`、`ScatterAddOp`、`ScatterUpdateOp`、`DequantW4Op`）/归约/矩阵乘（`MatmulOp`，含 `W4A16`/`W8A16`/`FP8` 融合）。
     - **Tier 2 结构算子**：LLM & MoE（`Attention`/`AttentionBackward` 含 Split-KV & Paged KV、`RmsNorm`/`RmsNormBackward`、`LayerNorm`、`Softmax`、`Rope`、`CrossEntropy`/`CrossEntropyBackward`、`LinearCrossEntropy`/`LinearCrossEntropyBackward`、`TopK`/`TopKBackward`、`SampleTokens`、`MoeAlignSort`/`GroupedMatmul`/`GroupedMatmulWgrad`/`MoeCombine`/`MoeCombineBackward`）与 CV（`Conv2d`/`Conv2dBackwardInput`/`Conv2dBackwardWeight`、`BatchNorm`/`BatchNormBackward`、`GroupNorm`/`GroupNormBackward`、`MaxPool2d`/`MaxPool2dBackward`、`AvgPool2d`/`AvgPool2dBackward`、`AdaptiveAvgPool2d`/`AdaptiveAvgPool2dBackward`）。
     - **Tier 3 扩展接口**：`CustomOp` 不透明融合边界。
   - **图优化、融合与硬件感知降级（[graph_opt.cpp](src/graph_opt.cpp)、[fusion_plan.cpp](src/fusion_plan.cpp)、[lowering.cppm](src/lowering.cppm)、[lowering_tuner.cpp](src/lowering_tuner.cpp)）**：全图 CSE、Layout 自动推导（`NCHW <-> NHWC` 抵消）、水平 QKV/GateUp 融合、垂直 `ResidualAdd + RmsNorm` 与 `Matmul + Split + SwiGLU` 融合、`TileCoordFrame` 统一 Epilogue 求值器、基于纯 POD `TargetHardware`（[hardware.cppm](src/hardware.cppm)）的多架构解析代价模型（CUDA / CPU 等），输出 `KernelArtifact`（GPU Triton 3.9.0 TTIR 与 CPU `CpuKernelArtifact`）与结构化 `CompiledProgram`。

2. **多后端运行时（`tilefusion_runtime`，[backend.hpp](runtime/include/tilefusion/runtime/backend.hpp)）**：
   - **Driver-Only CUDA 运行时（[cuda_executor.cpp](runtime/cuda/cuda_executor.cpp)）**：自包含 [cuda_driver_abi.hpp](runtime/cuda/cuda_driver_abi.hpp) 动态加载 `nvcuda.dll` / `libcuda.so.1`，配合预编译 [ttn](third_party/ttn/README.md) 完成 TTIR → NVPTX 编译与驱动 JIT；支持流捕获感知 `CudaCachingAllocator`、静态/动态生命周期复用 Arena（[cuda_arena.cpp](runtime/cuda/cuda_arena.cpp)）、`CUDAGraph` + `GraphMemPool`、L1/L2 PTX 缓存与零拷贝 Buffer Aliasing。
   - **原生 CPU JIT 运行时（[cpu_executor.cpp](runtime/cpu/cpu_executor.cpp)、[cpu_jit.cpp](runtime/cpu/cpu_jit.cpp)）**：基于 AsmJIT 运行时动态代码生成与融合 `ujit` 微内核（Pointwise / Row-Reduce / Online-Softmax / GEMM / Attention / Conv2d 等）、OS 拓扑探测与 P-core 亲和线程池，以及 CPU 执行 Profiling。

3. **双模态 C++ 前端与 Autograd（`tilefusion_frontend`，[frontend/include/tilefusion/frontend/](frontend/include/tilefusion/frontend/ops.hpp)）**：
   - 统一双模态 `TensorImpl`（Eager 微图缓存执行 + Symbolic Tracing）、`PendingView` 惰性视图、动态 `host_scalar` 穿透、双模态 Autograd 引擎（[autograd.cpp](frontend/src/autograd.cpp)，支持激活重算 `checkpoint`）、Stateless Philox PRNG（[init_prng.cpp](frontend/src/init_prng.cpp)）与融合优化器原语 / `FlatParamBucket` / `BatchedMuonBucket`。

4. **Python 包（[python/tilefusion/](python/tilefusion/__init__.py)）**：
   - `nanobind` 绑定（[python/bindings/](python/bindings/module.cpp)）与闭合类型存根（[_tilefusion.pyi](python/tilefusion/_tilefusion.pyi)）；[`pyproject.toml`](pyproject.toml) 声明 `requires-python = ">=3.12"`，官方支持 Windows x64 与 Linux x64（`xclang` 工具链）下的 Python 3.12（`abi3` / `cp312`）与 Python 3.15t（`abi3t` / `cp315t` Free-Threading）。
   - 运行时 Python 依赖为 `nanobind-backend>=1.0` 与 `typing-extensions>=4.12`；底层 `third_party/asmjit`（CPU JIT）与预编译 `third_party/ttn`（CUDA TTIR → NVPTX）为条件/预编译依赖。
   - `@tilefusion.compile(dynamic=..., fullgraph=...)`（支持 `tf.compile(nn.Module)` 与 `model.compile()` 训练/推理图隔离）、`.explain()` / `.recompile_history()`、`with tf.eager_debug():` 线程局部零编译调试、`tf.guide()` 内置 Agent 速查手册、`tilefusion.autograd`、`tilefusion.amp`（`autocast`/`GradScaler`）、`tilefusion.cuda`（`CUDAGraph`/`profile`/`benchmark`）。
   - `tilefusion.nn`（`Attention`/`SwiGLU`/`PatchEmbed`/`SinusoidalPosEmb`/`CausalConv1d`/`ModuleDict`/`Linear`/`Conv1d`/`Conv2d`/`BatchNorm2d`/`GroupNorm`/`InstanceNorm2d`/`MaxPool*`/`AvgPool*`/`AdaptiveAvgPool*`/`RMSNorm`/`LayerNorm`/`Embedding`/`MoE`/`Engram` 等）、`tilefusion.optim`（`SGD`/`AdamW`/`Adam`/`Muon`/`SparseHostAdamW` + LR Schedulers）、`tilefusion.peft`（LoRA / QLoRA）、`tilefusion.io`（零依赖 `Safetensors`/`GGUF`、`WeightPlan` 与零 Pickle `save_checkpoint`/`load_checkpoint`）以及 `tf.as_tensor` DLPack/NumPy/PEP-3118 零拷贝互操作。

---

## 2. 文档导航

- [项目介绍与设计哲学](docs/OVERVIEW.md)
- [最佳实践指南](docs/BEST_PRACTICES.md)
- [API 速查指南](docs/API_GUIDE.md)
- [C++23 嵌入式 Triton DSL 指南](docs/DSL_GUIDE.md)
- [核心编译器与前端演进实施计划](docs/IMPLEMENTATION_PLAN.md)
- [架构清理与算子拆解计划](docs/cleanup.md)
- [库外 TTIR → NVPTX 编译器（ttn）](third_party/ttn/README.md)

---

## 3. 构建与测试（Windows x64 / Linux x64，`xclang`）

### 支持矩阵与依赖说明

- **平台与工具链**：Windows x64（`windows-xclang`）与 Linux x64（`linux-xclang`），通过 `pixi` 提供 `xclang`、CMake 与 Ninja。
- **Python 支持矩阵**（[`pyproject.toml`](pyproject.toml) 声明 `requires-python = ">=3.12"`，仓库根目录 [`.python-version`](.python-version) 默认固定为本地开发常用的 `3.15+freethreaded`）：
  - Python 3.12（`abi3` / `cp312`）
  - Python 3.15t（`abi3t` / `cp315t` Free-Threading）
- **运行时与构建依赖**：
  - Python 运行时依赖：`nanobind-backend>=1.0`、`typing-extensions>=4.12`。
  - 条件 / 预编译 C++ 依赖：`third_party/asmjit`（启用 `TILEFUSION_BUILD_RUNTIME` 且存在源码时编译，用于原生 CPU JIT）；预编译 [`third_party/ttn`](third_party/ttn/README.md)（存在时链接并随包分发，用于 CUDA TTIR → NVPTX 编译，也可由 `third_party/ttn_src/scripts/build_ttn_ci.py` 构建）。

### C++ 核心与 Python 扩展构建 / 测试

若在 Windows 本机未安装 Visual Studio，首次构建 MSVC 目标前请先通过 `xclang` 拉取 Windows SDK：

```powershell
pixi run xclang sdk fetch windows --accept-license
```

构建与运行 C++ 测试（与 [`.github/workflows/ci.yml`](.github/workflows/ci.yml) 一致的纯 CPU / 无 TTN 配置，或省略 `-D` 参数启用本地 GPU/TTN 测试；Linux 下将预设替换为 `linux-xclang`）：

```powershell
# 1. C++ 核心编译器与单元测试（CI CPU-only 模式）
pixi run cmake --preset windows-xclang -DTILEFUSION_ENABLE_GPU_TESTS=OFF -DTILEFUSION_ENABLE_TTN_TESTS=OFF
pixi run cmake --build --preset windows-xclang
pixi run ctest --preset windows-xclang --output-on-failure

# 2. 构建 _tilefusion Python 扩展并复制到 python/tilefusion/
pixi run cmake --preset windows-xclang-python
pixi run cmake --build --preset windows-xclang-python --target _tilefusion _tilefusion_copy_inplace_stubs
```

Linux 下构建 `_tilefusion` 原地扩展可参考 [`.github/workflows/ci.yml`](.github/workflows/ci.yml) 传入 `-DTILEFUSION_BUILD_PYTHON=ON -DTILEFUSION_COPY_PYTHON_INPLACE=ON -DTILEFUSION_BUILD_TESTS=OFF -DXCLANG_STDLIB=platform -DPython_EXECUTABLE="$PY_EXE"`。

运行 Python 测试（[`pyproject.toml`](pyproject.toml) 默认 `addopts = "-m 'not slow and not bench'"`）：

```powershell
# CI 中的 Python CPU 冒烟测试
$env:PYTHONPATH="python"; .\.venv\Scripts\python.exe -m pytest tests\python\test_cpu_backend.py tests\python\test_defaults.py -m "" -v

# 运行全部默认 Python 测试（需有可用后端/硬件）
$env:PYTHONPATH="python"; .\.venv\Scripts\python.exe -m pytest -v
```

### 使用 `uv` 管理环境与打包（Wheel / sdist）

- **同步虚拟环境**：
  ```powershell
  uv sync --no-install-project
  # 或含测试/dev 依赖（pytest 及可选 CUDA 参考对照依赖）：
  uv sync --group dev --no-install-project
  ```
- **构建 Wheel 与源码包（sdist）**（与 [`.github/workflows/wheels.yml`](.github/workflows/wheels.yml) 一致，通过 `scikit-build-core` 指定 `Ninja` 与 `xclang` 工具链；`--config-setting="wheel.py-api=..."` 在 Python 3.12 下传 `cp312`，在 Python 3.15t 下传 `cp315.cp315t`）：
  ```powershell
  # Windows x64
  $toolchain = (Join-Path (Get-Location) ".pixi/envs/default/opt/xclang/lib/cmake/xclang/toolchain.cmake") -replace '\\','/'
  $env:CMAKE_GENERATOR = "Ninja"
  $env:CMAKE_ARGS = "-DCMAKE_TOOLCHAIN_FILE=$toolchain -DXCLANG_TARGET=x86_64-pc-windows-msvc"

  # 构建 wheel（以 cp312 / abi3 为例；3.15t 请使用 cp315.cp315t）
  pixi run uv build --wheel --config-setting="wheel.py-api=cp312" --out-dir dist

  # 仅构建 sdist
  uv build --sdist --out-dir dist
  ```
  Linux x64 下构建 wheel（与 [`wheels.yml`](.github/workflows/wheels.yml) 一致）：
  ```bash
  TOOLCHAIN="$(pwd)/.pixi/envs/default/opt/xclang/lib/cmake/xclang/toolchain.cmake"
  export CMAKE_GENERATOR="Ninja"
  export CMAKE_ARGS="-DCMAKE_TOOLCHAIN_FILE=${TOOLCHAIN} -DCMAKE_CXX_FLAGS=-stdlib=platform"
  pixi run uv build --wheel --config-setting="wheel.py-api=cp312" --out-dir dist
  ```
- **Wheel 内容与安装**：
  - 根据 [`CMakeLists.txt`](CMakeLists.txt) 与 [`pyproject.toml`](pyproject.toml)，打包后的 wheel 内置 `_tilefusion` 扩展模块（`abi3` 或 `cp315t`）、`_tilefusion.pyi` / `py.typed`，以及条件/预编译的 `ttn.dll`（Windows）/ `libttn.so`（Linux）与 `libdevice.10.bc`（当 `third_party/ttn` 就位时）。
  - 运行时仅声明 `nanobind-backend>=1.0` 与 `typing-extensions>=4.12`，**零 `torch` / `cuBLAS` / `cuDNN` / CUDA Toolkit 运行时依赖**（CUDA 执行仅依赖系统 NVIDIA 显卡驱动 `nvcuda.dll` / `libcuda.so.1`）。
  - 本地安装：
    ```powershell
    uv pip install dist\tilefusion-0.1.0-*.whl
    ```
