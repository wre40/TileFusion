# TileFusion v2 交接：P4A 后的可维护性整理

**位置：** `E:\project\tilefusion` · `refactor/v2-clean-architecture` · HEAD `613d81f`。P0–P4A 的成果在工作区，不在 HEAD。**未提交，不进入 P4B。**

下一位 Lead：用户希望解决“加一个算子、优化器、网络模块要改多少地方”。如获授权开始整理，先做下文 R0、R1，以现有 Linear 和 AdamW 证明拆分有效。不要先写新模型、重做后端，或引入通用插件框架。R 编号仅用于本次整理提案，不改项目阶段。

## 接手先做什么

1. 按顺序读 [AGENTS.md](AGENTS.md)、[执行单](docs/REFACTOR_V2_EXECUTION.md)、[蓝图](compiler_explore/REFACTOR_BLUEPRINT.md)、[验证记录](compiler_explore/REFACTOR_VALIDATION.md)、[README 开头](README.md)。蓝图是设计目标，执行单和实际测试才是验收范围。
2. `git status --short -uall`、`git branch --show-current`、`git rev-parse --short HEAD`。不要 reset、clean、restore、切分支、提交或推送。原有修改、删除、未跟踪文件及被忽略的 `compiler_explore/` 都要保留。不要按 Git 基线重建当前系统。
3. 中文沟通。Lead 先定接口和所有权，再拆开写入范围。若并行，分原生、绑定、测试三组；只有 Lead 负责 CMake、集成构建和验收。每步记录改动、命令、结果与遗留问题。

## 已完成与未完成

- P4A：静态签名、二维 f32、一阶 VJP、单写者训练。Python 和实验性 C++ 共用 `tilefusion.training`，向下复用 `tilefusion.frontend`、Host、编译器。Python 只负责 API 适配和一次性追踪回调。
- 本轮只清旧 Python 实现和写计划。已比对 Git 与现行导入关系，移除 52 个未接入且无本地修改的旧脚本，包括旧 `_compile`、`nn/_modules`、`nn/_functional`、优化器、实验模块、AMP、IO、PEFT 等。对应 `build/p4a/python` 中内容相同的副本也已清理。旧语义可用 `git show 613d81f:python/tilefusion/<路径>` 只读查阅，勿整套搬回。
- 现行包仅 8 个 `.py`：根入口、`compile`、`autograd`、`cuda`，`nn` 入口、`functional`、`utils`，以及 `optim` 入口；另保留 `_tilefusion.pyi`、`py.typed`。未删除旧测试和样例：它们是行为参考，不代表当前包支持其所有导入。不要用整个旧 pytest 集合作为本阶段通过条件。
- 未验收：Linux、其他实体显卡、3.12、wheel、动态训练签名和完整模型。以上不是本轮任务。

## 当前读代码的最短路径

| 想弄清什么 | 先看这里 | 现在的问题 |
| --- | --- | --- |
| 用户接口到执行 | [装饰器](python/tilefusion/compile.py) → [nanobind](python/bindings/training.cpp) → [训练接口](frontend/src/training.cppm) | 单个绑定文件同时管设备、张量、算子、优化器、编译；新增能力易扩大修改范围。 |
| 张量到反传 | [训练实现](frontend/src/training.cpp) 的 `Cell`、`Record`、`Tensor::backward` → [原生反传](frontend/src/autograd.cpp) | 同一文件管理叶子身份、槽、线程局部上下文、梯度、算子、优化器与编译计划。`Record` 与符号的强引用靠退出作用域清理。 |
| 一次优化器提交 | `Optimizer::step` → [SGD/裁剪](frontend/src/optim.cpp)、[AdamW](frontend/src/adamw.cpp) → [固定参数写回](frontend/src/trace/step_runner.cpp) | 是否有 `AdamWOptions` 决定算法；`clock[0..2]` 和交错的矩数组靠位置约定。P3 与 P4A 共用更新算子，但状态组织仍有两套。 |
| 网络模块与参数 | [Python Linear](python/tilefusion/nn/__init__.py)、[优化器入口](python/tilefusion/optim/__init__.py)、[C++ 层](cpp/include/tilefusion/nn.hpp) | Python 包入口兼做实现；缺少可复用的子模块参数遍历规则，C++ 也需明确共享参数约定。 |

## 整理计划（待实施，按顺序）

### R0　先用行为测试划定边界

- 在 [原生验证](tests/frontend/)、[C++ 用例](tests/cpp/p4a.cpp)、[Python 用例](tests/python/test_p4a.py) 上补缺，不另造运行时。优先测：追踪回调抛错后再追踪、符号逃逸、两条 Eager 分支共享叶子、跨步持有旧损失时 tape 是否持续增长、外部改权重后旧编译对象明确拒绝。
- 固化分组 lr、失败不替换、零 lr 推进矩和步数、历史 view、未消费梯度导出。先区分已支持行为与新需求。当前 `zero_grad(set_to_none=...)` 两种值走同一路径；不要在搬文件时偷偷变更语义。
- 验收：记录拆分前编译次数、重放计数、同步计数、结果帧数、损失与参数参考。新发现的问题先写最小复现，单独修复。

### R1　拆开原生训练生命周期，不改公开 API

- 保留 `tilefusion.training` 为小的导出接口。先画出 `Cell → Storage / Slot / Symbol` 的所有权和一次提交时序。将张量与快照、录制上下文与叶子绑定、梯度与检查点、编译签名与结果发布拆成同一模块内的实现单元。共享内部类型用非导出分区，不让 Python 包含私有头。
- 将 `Compiled::trace` 的临时记录与 `Compiled::run` 的持久状态区分开。用作用域对象管理进入、失败和退出；不让执行计划持有示例输入、Python 回调或整张反传 tape。写回按“验证 → 提交 → 成功后发布版本、梯度及持有状态”执行。
- 验收：R0 全过；单看类型能说明谁拥有叶子、何时可释放录制上下文、为什么旧结果不会被下一步覆盖。只挪行数、抽转发层不算完成。

### R2　按算子族整理，先迁 Linear 与 SiLU

- 将 API 的绑定输入、可选参数和结果包装与数学分发分离。按需共用输入绑定与梯度传播规则，保留显式函数签名。复用 [已有分发](frontend/src/dispatch/ops.cpp) 和 [VJP](frontend/src/autograd_rules/vjp.cpp)。
- 组合算子只用已有原语表达；新图原语才改 [Op 元数据](compiler/graph/ops.cppm)、形状推导、VJP、PCE、必需的后端支持和 Oracle。不要为每个 Python 函数造一个图原语。
- 验收：用中心差分、IR 名称及双端 Eager/Trace 数值对拍验证。迁移组合算子不修改训练调度、优化器或缓存。

### R3　将优化器算法与状态提交解耦

- 提取参数组校验、学习率持有与提交协议。SGD 和 AdamW 各自声明状态及图内更新；用有名字段表示共享步号、两项校正和每参数的一阶、二阶矩。先合并 P3/P4A 的状态递推语义，再决定是否需要抽象。
- 每组一个 f32 值，单组 `[1]`、多组向量按组序。`step(lr)` 用普通一维 Tensor 参数，成功后替换并持有，`step()` 沿用。不要在装饰器、缓存键或运行时识别学习率。当前多组通过选择列做 GEMM，后续评估通用切片/视图，不能读回标量。
- 算子语义超参数走 constexpr 特化；步数、权重、矩与偏差校正为图内状态，变化不重编译。验收：独立 double 百步参考、多参数组、零 lr、失败后旧持有值不变；新增算法不改 `Compiled::run`。

### R4　语言层只保留用户接口

- `python/bindings` 分设备、Tensor、算子族、优化器、编译入口；模块入口只注册。公开类型同改 `.pyi`。C++ 只依赖原生库，公开头能独立使用。内部 C++23 用 `import std;`。
- Python `__init__` 仅导出。将 `Linear`、优化器分别放入具名模块。先定义参数与子模块的注册、稳定遍历、共享叶子去重、重复分组报错，用嵌套 Linear 与共享权重测试，不引进完整模型。Python 不复制求导、设备调度或数值更新。
- 验收：组合网络层只改模块、导出和测试，无需改编译器、Trace 或绑定；用现有 `Linear`、`SGD`、`AdamW` 迁移证明后停止。未获用户明确要求，不启动 P4B。

## 回归命令与风险

Windows 使用冻结的 pixi，Python 预设指向 `.venv`（已测 Python 3.15t、nanobind 3）。已有目录优先增量；仅首次或换目录时配置。

```powershell
pixi run --frozen cmake --preset windows-xclang-python -B build/p4a
pixi run --frozen cmake --build build/p4a
pixi run --frozen ctest --test-dir build/p4a -R p4a --no-tests=error --output-on-failure
pixi run --frozen ctest --test-dir build/p4a --no-tests=error --output-on-failure
```

- 日常只跑受影响项，阶段末做全量。手动导入设 `$env:PYTHONPATH = "$PWD/build/p4a/python"`，核对 `tf.__file__` 和 `tf._C.__file__`，源码包有被忽略的旧二进制，不覆盖。`configure_file` 不会主动清除已删除脚本的旧构建副本。
- 清理前 Windows 全量 31/31；不启用 Python：`p3-host` 10/10、`p3-cpu` 20/20、`p3-cuda` 19/19、`p3-final` 29/29。清理后本轮只重跑 P4A，C++/Python × CPU/CUDA 共 4/4，隔离包和源码各 8 个 `.py`。
- 本轮重新生成 CMake 依赖时出现 `Disagreement of the location of the std module`（`synth_0` 与 `synth_1`）。构建返回成功，后续增量无工作，不能当作已修复。改模块布局前用新目录复查，避免混用标准库或清空原目录。
- 硬件能力运行时探测，CPU 优先 AsmJit；不得硬编码开发机规格。保持 CUDA 异步、读值才同步、输出快照独立：100 步一次编译、双图各 50 次，预留后 Host 显式等待和额外结果帧增量均为 0。主机计数不代表驱动内部零同步。
