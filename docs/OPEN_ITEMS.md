# TileFusion Open Items & Release Blockers

本文档记录按重构计划（[REFACTOR_PLAN.md](./REFACTOR_PLAN.md)）在当前阶段明确暂缓或延后的事项，作为后续收尾（WS10/R1、WS11/M6）及正式发布前的追踪清单。

---

## 一、发布前硬阻断项（D11：许可证与第三方声明）

按 **D11** 决策，当前重构阶段不新增根 `LICENSE`、不对外发布二进制/源码包；以下两项为**正式发布前必须完成**的硬阻断项：

1. **缺失根目录 `LICENSE` 文件**
   - 仓库根目录尚未放置项目自身的开源/商业许可证文件。
   - 发布前需确定项目许可证并在仓库根目录补齐 `LICENSE`。

2. **缺失 `THIRD_PARTY_NOTICES`（第三方许可声明与归属清单）**
   - 项目构建或分发包涉及以下第三方组件，发布前必须逐一核对版本、校验和及分发形态，并在 `THIRD_PARTY_NOTICES` 中提供完整许可文本与版权声明：
     - **`asmjit`**：Zlib License（CPU JIT 代码生成依赖）。
     - **Triton 补丁 / 衍生代码**：MIT License。
     - **LLVM / MLIR**：Apache-2.0 with LLVM Exception（TTN 编译栈依赖）。
     - **预编译 TTN 动态库产物**：`ttn.dll`（Windows）/ `libttn.so`（Linux）及随附符号/运行时依赖的合规打包与 SHA256 校验清单。

---

## 二、重构后待调试项（D9 / WS10 / R1）—— 已清零

- **10 个已知 `slow` 测试失败**：已于 2026-12-15 在 **WS10/R1** 全部修复并移除 `xfail` 隔离，`pytest tests/python -m "not bench"` 全量 271 passed, 0 failed（详见 [KNOWN_FAILURES.md](./KNOWN_FAILURES.md) 与 [REFACTOR_PLAN.md](./REFACTOR_PLAN.md) §14）。

---

## 三、架构与功能延后项（来自 `REFACTOR_PLAN.md`）

以下能力在当前版本中仅保留数据结构/接口扩展点，不作实现：

1. **多卡与分布式调度**
   - 多卡拓扑 DSL（`connect(...)`）、多卡 sharding、跨卡通信调度。
   - Host 中转调度与异步 offload / 延迟隐藏编排。

2. **代码生成与部署形态**
   - **C / CUDA C 源码发射（C/CUDA C emitter）**：不生成 C/CUDA C 源码路径。
   - **AOT 部署 bundle 与独立 C coordinator**：不做离线 AOT 部署包及独立 C 协调器。
   - **额外外部 Tile IR 适配器**：`cuTile` / `TileLang` 等外部前端/IR 适配器延后。

3. **Host / 计算后端拆分与硬件表（WS11 / M6）**
   - 将 `runtime` 拆分为后端无关的 Host 控制面（`ScheduleVM`、拓扑/设备探测、资源预算）与等价的 `BackendProvider` / `Backend` / `KernelProvider` 计算插件。
   - 每后端唯一硬件表 + 按架构族分派的通用性能模型（版本号写入 `CostContract`）。
   - CPU 整 kernel `ujit` 执行路径（含 AVX-512 / AMX、`f16`/`bf16` 原生 CPU 计算扩展）与参考解释器仅作测试期 semantic oracle 的彻底抽离。
