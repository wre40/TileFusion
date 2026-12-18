# TileFusion v2 深度重构执行单

**进度：P0–P4A（Python 与实验性 C++ 训练接口）已在 Windows 验证，Linux 待验证。停在 P4A，未进入 P4B。** 依据本地 `compiler_explore/REFACTOR_BLUEPRINT.md` §1、§3、§5 和 `REFACTOR_VALIDATION.md`。原型数据只作对照，不算主仓通过。

各阶段遵循[项目代码风格](../AGENTS.md)。验收时问一句：哪些防御分支可以通过改进上游接口消除？

## 低额度执行规则

- 默认一次做一个编号；明确指定阶段时连续执行至该阶段验收，本轮为 4A，止于 P4A。只读相关小节和文件，平时只跑受影响测试，阶段结束做核心回归。缺环境标“待验证”。
- 1C 内存规划按语义重写，不照搬旧代码。静态与符号尺寸共用分配逻辑；同一步仍在读取的存储不可复用，结束后可复用，图输出必须保留至返回。
- 每次只更新顶部进度和一行记录：`编号｜变更/检查点｜测试命令与结果｜阻塞或下一项`。失败先停，回退只撤销本项变更，不覆盖已有工作。
- **预算紧时先停在 0A**；确认能投入迁移后再清理。后续推荐暂停点：1C（不依赖设备的编译计划）、2B（CPU 真执行）、3B（最小整步训练）。暂停点不替代整阶段验收。

## 一期：先跑通训练，不做图优化、融合 Pass 或 Level-2 调优

| 编号 | 只做这些 | 验收后停止 |
| --- | --- | --- |
| 0A | 只读核对基线提交、工作区、蓝图 §1 与实际目录 | 列出保留源→目标、删除候选、冲突及恢复方式。确认被 Git 忽略的原型有独立备份；不切分支、不删改 |
| 0B | 确认清单及备份后，在独立分支先迁保留项，再清旧链，重建 CMake 分层；不留兼容桥 | 对照清单检查差异；Windows/Linux 下 CPU、CUDA 开关四组合均能配置，空骨架可构建 |
| 1A | `common` 统一硬件画像；`compiler/graph` 接入 SSA、DimExpr 和 OpMeta | 合法图可构建、转储；非法形状与缺失元数据被拒绝 |
| 1B | PCE 双层 IR、解析器、Verifier、测试专用 Oracle；先做逐点、归约和 GEMM | 正例对数学参考；负例覆盖 E101–E602，含 E601 硬编码 Tile、E602 参数覆盖 |
| 1C | Graph 逐算子展开，Level-0 选型，ArenaPlan 生成设备无关的 CompiledPlan | 最小 Linear 路径可生成计划；测生命周期复用、Split-K 和 group_m；默认不跑探针 |
| 1D | 按族补齐三层目录及首批十个模板：GEMM 两种、两种 Norm、Softmax、两种 FlashAttn、SwiGLU、RoPE、AdamW | 逐族过 Oracle；编译器无硬件库依赖、零警告；同形状调度记录多次排名，不以单次极值定门槛 |
| 2A | `host` 公开门面、私有后端接口、缓存、搬运、外部算子和稀疏表 | 上层及公开头不见后端类型、库或开关宏；两后端互不引用 |
| 2B | CPU：从 GEMM 开始移植 Micro-IR、AsmJit 和线程池，再逐族扩展 | CPU-only 不链接 TTN，逐族对 Oracle，无解释器回退 |
| 2C | CUDA：Driver、TTIR→TTN、流和缓存，再逐族对拍 | CUDA-only 不链接 AsmJit；Host 内存、搬运和读值正常，CPU 计算报 BackendDisabled；首批算子三方对拍 |
| 2D | Host 管理双输入槽、双 GraphExec、共享 Arena、独立输出快照与事件；补显式 Level-1 | 连续三次返回延后读仍为 `[1,2,3]`；共享 Arena 不并发写。基准机 CPU 512³ f16 GEMM ≥420、SwiGLU ≥450 GFLOPS，GPU 1024³ f16 GEMM 命中 PTX 缓存 |
| 3A | `frontend` 切到 Graph/Host，按族接通 Eager、Trace 分发及 VJP | Attention、Conv2d、Norm 等选型可查 IR；双端 Eager/编译模式过 gradcheck |
| 3B | 接整步追踪、自动微分、SGD 与梯度裁剪；先用无偏置 Linear + MSE | 复用验证样例 M/N/K=32/16/16、学习率 4，逐步核对完整权重和损失；必须由编译图更新，不用 Oracle 代算。裁剪另测 |
| 3C | Storage 共享 ready_event，接入 StepSlotRing，读值才同步 | 第三步后跨流读历史值、仅留 view、提前释放均正确；100 步编译 1 次、双图各重放 50 次，稳态无主机等待；与 Eager 对拍，记录单/双图开销和重叠时间线 |
| 4A | 恢复 Python 公共绑定与显式校准，去除私有头；补实验性纯 C++ API | Python 基础训练和异步回归通过；纯 C++ 无 Python 依赖，CPU/CUDA 均能整步训练收敛 |
| 4B | 分批恢复 Transformer、CV、PEFT/W4、稀疏训练；最后做发布验证 | 记录收敛和性能；Python 3.12/3.15t 构建 wheel，CPU-only 与 CUDA 核心套件通过；同口径核对净减代码 ≥50% 目标 |

若旧 Python 绑定未恢复，3A–3C 先用原生接口验证；4A 必须补跑 `@tf.compile` 等同用例后才能签收对应的 Python 验收项。

## 二期：默认不启动

仅在 0–4 全部通过后另行排期：5A 图级 DCE/CSE 与融合收益评估；5B PCE L1/L2 优化；5C 按需新增后端。每次只开启一项，与关闭时做数值和同形状性能对照。

## P0 检查点

- 0A｜基线 `613d81f`，分支 `refactor/v2-clean-architecture`。仓库外 `../tilefusion-p0-613d81f-20261216.zip` 逐文件校验，含原有 27 个修改、33 个未跟踪文件及 150 个原型文件。恢复：在新目录检出该基线，把归档解压到新目录根，不覆盖当前工作区。
- 0B｜原样迁移 37 个文件：SSA/符号表达式 → `compiler/graph`，Arena → `compiler/plan`，CPU 基础设施及 CUDA/TTIR → `host/backends`，暂存环与稀疏表 → `host`，可复用测试 → `tests/host`、`tests/cpp`。移除旧链、废弃测试和 5 份旧规划，共 160 个文件。
- 迁移件暂不参与编译。1A 起逐项替换旧模块、头文件与依赖后再接入；P2 接后端、P3 重连前端、4A 恢复 Python 扩展与自动 CI（目前仅手动触发 Python 作业）。
- 验证｜`windows-xclang` 的 CPU/CUDA 开关四组合各通过配置、构建、CTest 1/1；不代表算子可执行。无本地 Linux 环境，[CI](../.github/workflows/ci.yml) 已列入 `linux-xclang` 四组合，待实跑。

```sh
pixi run cmake --preset windows-xclang -B build/p0/ON-OFF -DTILEFUSION_ENABLE_CPU_BACKEND=ON -DTILEFUSION_ENABLE_CUDA_BACKEND=OFF
pixi run cmake --build build/p0/ON-OFF
pixi run ctest --test-dir build/p0/ON-OFF --output-on-failure --no-tests=error
```

## 1A 检查点

1A｜统一 SI 硬件画像；图静态库支持不可变 SSA、符号维度、形状推导与转储，编译期检查三层算子表。`windows-xclang` 双后端 OFF，`build/p1a` 干净重建后 `pixi run --frozen ctest --test-dir build/p1a --output-on-failure` 通过 2/2。尚无算子执行；下一项 1B 从逐点、归约、GEMM 的 PCE 表达与验证开始。

## 1B 检查点

1B｜PCE 子集限二维 `f32`、单输出：一或二轴 `tile_map`、单位步幅切片、覆盖写，可带一次零初始化的单状态 `tile_reduce`；载荷支持 SSA 四则运算、行和与 `tile_dot`。Split-K 只校验约束，E602 核对 `constexpr`、TileParam 及尺寸表，不代表已接入代价模型。`windows-xclang` 双后端 OFF：`build/p1b` 执行 `pixi run --frozen ctest --test-dir build/p1b --output-on-failure --no-tests=error` 通过 4/4，覆盖普通公共头、图、26 个诊断编号及非整块数值对拍；`build/p1b-notests` 设 `TILEFUSION_BUILD_TESTS=OFF` 构建通过，零测试，编译清单与静态库均不含 Oracle。下一项 1C：图逐算子展开、Level-0 选型与设备无关的编译计划。

## 1C 检查点

1C｜图按 SSA 顺序逐算子展开为 `CompiledPlan`。`MemoryPlan` 只分析一次活跃区间；静态尺寸与符号重绑定共用分配逻辑，覆盖同一步读写、输出持有、过期复用、对齐、零长和溢出。`build/p1c` 通过 7/7。最终测试中，同一 Linear 的 GEMM（M×N×K = 7×11×17）在 CPU、CUDA 画像下分别选出 8×4×1 和 16×16×16，逻辑布局相同。默认不跑探针；Split-K 和 `group_m` 只验证选型，不执行设备代码。

## 1D 检查点

1D｜Tier 1 表驱动 3 项（`add`、`mul` 共用二元模板，`reduce_sum` 行归约）；Tier 2 内嵌 10 个模板，逐一从图编译、验证 IR，再用测试 Oracle 对照独立双精度数学参考；Tier 3 `cumsum` 只标记外派。共 12 个 `.pce` 文件，均未被 Git 忽略。

- 范围：二维 `f32`。GEMM 及加行偏置、RMSNorm、LayerNorm、Softmax、因果与非因果单头注意力、双输入 SwiGLU、NeoX RoPE、AdamW。归一化、Softmax、RoPE 按全宽特化；注意力整块覆盖 K，不做跨块在线递推。因果用例 37 行、41 个键、BM=8，末块只剩 5 行，按全局行号校验遮罩。AdamW 固定首步超参，单步产生并分别核对新参数、一阶矩和二阶矩。
- 验收：`windows-xclang`，CPU/CUDA 双 OFF，`build/p1-final` 与 `build/p1-production` 分别设 `TILEFUSION_BUILD_TESTS=ON/OFF`，两次 `--clean-first` 构建零警告。`pixi run --frozen ctest --test-dir build/p1-final --output-on-failure --no-tests=error` 通过 8/8；生产配置注册 0 项测试，编译清单和静态库规则均无 Oracle、硬件库或第三方后端。
- 同形状对照：`pixi run --frozen ctest --test-dir build/p1-final -V -R cost` 中，`f32` GEMM 768×512×256 的自动方案与 5 个候选轮换顺序比较 3 轮，预测排序一致，自动方案耗时估计不高于任一对照。仅为模型结果，不是设备计时。
- 历史参考：本地原型 `REFACTOR_VALIDATION.md` §2 首测及 `evidence/refactor_rechecks.json` 三次复测，`f16` 输入输出的 `gemm_bias_relu` 自动方案在 6 个候选中的名次：CPU 64×64×1024 为 4、4、3、4；GPU 256×256×256 为 5、6、3、3。不把旧原型或单次极值当作 P1 实测或性能门槛。

## P2 验收记录

2A｜[HostRuntime](../host/include/tilefusion/host/runtime.hpp) 管理主存、设备内存、流和事件；[Executable](../host/include/tilefusion/host/execution.hpp) 绑定计划和固定输入。双关仍可读写主存；仅启用 CUDA 时验证 H2D/D2H 和 CPU 计算抛出 `BackendDisabled`。已测稀疏表、暂存环及 CPU `f32` 外派 `cumsum`。

2B｜CPU 从 PCE 降为 Micro-IR 和 AsmJit 原生代码，使用持久线程池。与 CUDA 共用[对拍用例](../tests/host/numerics.cpp)：13 项 `f32`，以及 `f16` 存储的 GEMM 和双输入 SwiGLU。按 `abs(actual-ref)/(1+abs(ref))` 逐元素比较，阈值分别为 `1e-5`、`1e-3`。两端 `f32` 最大缩放误差分别为 2.531e-7、2.115e-7。

2C｜RTX 4060 Laptop 上由 TTIR → TTN → PTX 执行。`1024³ f16` GEMM 冷编译、内存命中、独立实例磁盘命中各 1 次，每次核对全部 1,048,576 个输出。磁盘缓存用 `TILEFUSION_CUDA_CACHE_DIR` 显式开启。

2D｜[输入槽和快照](../host/src/step_slot_ring.cpp)：两个固定地址输入槽、两个图实例、一套 Arena。计算与快照在同一流排队，输入复制跨流等待。每步输出独立，view 共享快照和就绪事件，在途读者持有存储租约。100 步双图各重放 50 次，跨流延迟读前三步仍为 `[1,2,3]`。CPU 直传输入、零捕获。两端默认 Level-0，显式校准后检查 Level-1 写回。

### Windows 复验

- `windows-xclang`：`pixi run --frozen cmake --build build/<目录>` 后运行 `pixi run --frozen ctest --test-dir build/<目录> --no-tests=error --output-on-failure`。双关 `p2-host` 10/10，仅 CPU `p2-cpu` 11/11，仅 CUDA `p2-cuda` 12/12，双开 `p2-final` 13/13。单后端构建清单不含另一后端依赖。生产配置 `p2-production`、`p2-prod-both` 各 0 个测试，不编入 Oracle。
- Core Ultra 9 185H，[CPU 基准](../tests/host/cpu/bench.cpp) 使用固定种子随机输入，先与独立 double 参考全量对拍。运行 `pixi run --frozen ./build/p2-final/host/backends/cpu/tilefusion_cpu_bench.exe` 三次，每次取五轮中位数。GEMM + Bias + ReLU（512³，2MNK）为 621.57 / 595.85 / 583.10；双投影 SwiGLU（256×512×512，含双偏置和门控，4MNK）为 601.97 / 685.75 / 705.24 GFLOPS。三次中位数 **595.85 / 685.75 GFLOPS**，达到 420 / 450 门槛。计时含每次打包，使用 CPU 私有投影入口，不是 Graph 的双输入逐点 SwiGLU，也不是整步训练吞吐。
- 范围：CPU 需 x86-64 AVX2/FMA/F16C；CUDA 使用设备 0，RoPE 全宽要求 2 的幂。Split-K 和 group_m 仍仅做模型选型。未测搬运与计算重叠时间线，不能据此认定零隐式同步。Linux、前端训练和 Python 扩展尚未验收。

## P3 原生前端验收记录

3A｜[Tape](../frontend/src/frontend.cppm) 直接在 SSA 上做反向累加。Eager 逐算子执行并缓存可执行对象，Trace 只记录形状和操作。[20 组 gradcheck](../tests/frontend/gradcheck.cpp) 用非均匀余切、中心差分和独立前向核对两种模式，并检查 `last_ir_dump().graph`。按 `abs(actual-ref)/(1+abs(ref))`，CPU / CUDA 最大误差 1.75966e-5 / 1.61404e-5，门槛 1e-3。

3B｜[整步训练](../tests/frontend/training.cpp) 复用原型 X、真值和解析解，改用二维 `f32`。无偏置 Linear，M/N/K=32/16/16；MSE、反向、SGD 和固定参数写回同图完成，不链接 Oracle。学习率 4 更新 4 次，第 5 次传 0 只复核。每次全部 256 个权重及旧快照精确吻合；两端 MSE 均为 `0.10382080078125 → 0.0259552001953125 → 0.006488800048828125 → 0.00162220001220703125 → 0.0004055500030517578125`。双参数全局 L2 裁剪另测超阈值、阈值内及零梯度。

3C｜[异步回归](../tests/frontend/async.cpp) 每步更换输入地址，保留 100 步输出或仅留 view，跨流读回。每步损失及最终参数与 Eager 精确一致。CUDA 双图只编译一次、捕获两个实例，各重放 50 次；不开计时事件也单独通过。预留 100 份结果，提交区间 `host_syncs()` 增量和额外结果帧分配均为 0。该计数只覆盖 Host 显式等待，不推断驱动内部行为；预留不足时池可扩容。

### Windows 复验与时间线

`windows-xclang` 四组合：双关 `build/p3-host` 10/10，仅 CPU `build/p3-cpu` 14/14，仅 CUDA `build/p3-cuda` 15/15，双开 `build/p3-final` 19/19。复验：

```sh
pixi run --frozen cmake --build build/p3-final
pixi run --frozen ctest --test-dir build/p3-final --no-tests=error --output-on-failure -V
```

RTX 4060 Laptop：两种模式都使用 256×64 的 X、Y 和 64×64 的权重，锁页输入，返回单个损失快照。下表为最终一次双开回归，前 10 步不计入稳态。捕获和实例化为主机计时总和，吞吐和快照区间按设备事件计时，包含记录事件等开销，非模型性能承诺。

| 模式 | 捕获 / 实例化 ms | 固定设备字节 | 步/秒 | 每步快照 μs | 搬运与前步计算重叠 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 单图 | 0.0286 / 0.0528 | 476428 | 6114.56 | 9.387 | 0/90 |
| 双图 | 0.0727 / 0.2942 | 607500 | 7867.04 | 14.074 | 77/90 |

第 10 步重放 `[1.306624, 1.359872] ms` 与下一步复制 `[1.344576, 1.376768] ms` 相交；90 个区间累计重叠 1.3461 ms。计算流按序快照后才开始下次重放。固定设备字节只含 Arena、固定输入和输入槽，双图多 131072 字节。建槽前后驱动报告的全设备可用显存差均为 0，不能由此推知图实例自身开销为零。

**范围**：原生静态二维 `f32`，一阶 VJP。注意力支持 full、causal、单查询 decode（复用 full 模板）及加性 mask 分解；不含分页、稀疏或 Split-KV。1×1 卷积直接用 GEMM；通用和 depthwise 是小图静态选取矩阵分解，不是专用卷积核。旧版前端接口未保留，未恢复动态训练签名、Checkpoint、FlatParamBucket 或完整模型。Linux 和 Python `@tf.compile` 未验收；后者须在 4A 补测。停在 P3，未进入 P4。

## P3 补充：设备探测与算子特化

- CPU：x86-64 SSE2 为基线，AsmJit UniCompiler 依据进程可用指令集生成 128/256 位代码，FMA、F16C 独立分派。`TILEFUSION_CPU_ISA=sse2` 可强制基线，默认 `auto`。拓扑、缓存及标称频率按系统可用信息探测；Level 0 吞吐与启动开销是估算，不能当成 Level 1 校准结果。
- CUDA：进程启动前可设 `TILEFUSION_CUDA_DEVICE` 选择可见序号，默认 0，Host 逻辑设备仍为 0；不在一个进程内热切换。按计算能力、驱动与 TTN 支持范围选择 PTX；块资源上限来自所选设备。部署时将 TTN 动态库和 `libdevice.10.bc` 放在一起。
- 算子：`AdamWParams`、`NormParams`、`AttentionParams` 在建图时传入，经 PCE `constexpr[f32]` 绑定为标量常量，特化参数纳入缓存。AdamW 的 `step` 从 1 起，编译时生成偏差校正系数；同一编译图重放不会自动递增。

```cpp
auto [p1, m1, v1] = tape.adamw_step(p, grad, m, v, AdamWParams{
    .lr = 3e-4, .beta1 = 0.9, .beta2 = 0.95, .eps = 1e-8, .weight_decay = 0.1, .step = 7});
```

Windows：双后端 CTest 及强制 SSE2 前端回归通过。验证同形不同参数保留旧可执行对象、切换参数再切回，检查 AdamW 三输出。独立目录运行 CUDA 特化程序两次并确认拒绝越界序号。其他架构使用模拟设备属性测试，未在第二张实体卡或 Linux 上验证。

## P3 补强：动态 AdamW 与持久学习率

`frontend::AdamW` 持有形状 `[1]` 的一维 f32 Tensor。`step(lr)` 当步使用新张量，成功提交后保留其 Storage，后续 `step()` 沿用。训练图有动态输入时使用 `step(inputs, lr)` 或 `step(inputs)`。拒绝二维 `[1,1]` 和长度不为 1 的向量；输入校验失败不替换。数值由调用方保证有限且非负，CUDA 路径不读回标量。

```cpp
auto initial = Tensor::from_1d(std::array{3e-4f}, device);
AdamW opt(std::move(tape), {{w, grad}}, initial, AdamWOptions{.weight_decay = 0.1});
opt.step();  // 示例图没有其他动态输入
opt.step(Tensor::from_1d(std::array{1e-4f}, device));
opt.step();  // 沿用 1e-4
```

权重及两个矩按参数写回；共享步号和两项偏差校正由图内递推，每次提交只推进一次。零学习率不改变权重，但仍推进矩和步号。beta、epsilon、权重衰减在编译时绑定；学习率和步号不参与特化。`Tape::adamw_step` 是静态单步接口，不用于连续训练。

Windows CPU/CUDA [百步双参数对拍](../tests/frontend/adamw.cpp)：各编译一次，CUDA 两图各重放 50 次。双开、无后端、仅 CPU、仅 CUDA、单独强制 SSE2 优化器测试分别通过 27/27、10/10、19/19、18/18、1/1。未包含 Linux 实测。

## P4A 验收记录

4A｜[共享训练门面](../frontend/src/training.cppm)、[Python 公共绑定](../python/bindings/training.cpp)、显式校准、检查点重算和[纯 C++ API](../cpp/include/tilefusion/tilefusion.hpp)。[Python 用例](../tests/python/test_p4a.py)覆盖逐步 Linear/MSE、裁剪、AdamW、分组学习率与历史快照；静态 `@tf.compile` 100 步编译 1 次，CUDA 双图各 50 次，首步后 Host 显式等待与结果帧数无增长；[纯 C++](../tests/cpp/p4a.cpp) 双端 12 步 MSE `14 → 3.33786e-6`｜Windows `pixi run --frozen cmake --build build/p4a` 后 `pixi run --frozen ctest --test-dir build/p4a --no-tests=error --output-on-failure` 31/31（Python 3.15t CPU/CUDA 各 11 项）；不启用 Python 的 `p3-host`、`p3-cpu`、`p3-cuda`、`p3-final` 分别 10/10、20/20、19/19、29/29｜仅静态签名、单写者训练；未验证 Linux、其他显卡及 wheel。停在 4A。

## P4B-1 验收记录：Transformer 与 CV 端到端闭环

- **三层分工与类型边界**：引入真实 `DType::i32` 索引张量；梯度边界统一使用 `is_floating(dtype)`（为半精度预留）。Tier 2 PCE 新增 `Op::log`、`ViewKind::permute_4d`、`SpatialAxes::{pos_ch_by_tap, pos_by_ch_k_tap_unfold}`、`padding=-inf`，并将 `spatial`/`spatial_inv`/`untile_2d`、`rope` 与 `flash_attn_*` 统一为支持任意 `batch >= 1` 的单份模板（无 batch 变种重复）；Tier 3 仅保留 PCE 无法表达的最小不规则索引原语（`argmax_rows`、`gather_rows`、`scatter_add_rows`、`gather_cols`、`scatter_cols` 及既有 `cumsum`），并移除 `host/src/extern_ops.cpp` 使 Host 保持零计算核，由 CPU/CUDA 后端通过 `Compute::compile_external` 分别编译。
- **前端、C++ 公共头与 Python `nn`**：补齐 `DType::i32` 张量、多 batch MHA + RoPE、`GroupNorm`、`Embedding`、`CrossEntropyLoss`（Tier 2 `log_softmax` + Tier 3 `gather_cols`/`scatter_cols`）、带 bias 的多 batch `Conv2d`（Winograd 3×3 / depthwise / im2col）、`AvgPool2d`、`MaxPool2d`（`spatial_unfold` + `row_max` + `argmax_rows`；反向零原子且平手守恒）、`GlobalAvgPool2d` 及对应 VJP；新增独立可包含 C++ 公共头（`nn/{norm,embedding,attention,vision}.hpp`，11/11 独立语法检查通过）与小文件拆分的 Python `nn` 层模块（`nn/{activations,norm,embedding,attention,conv}.py`）。
- **端到端闭环与回归**：
  - Transformer 闭环（[C++](../tests/cpp/transformer_e2e.cpp) / [Python](../tests/python/test_transformer_e2e.py)）：`B=2, T=8` 多 batch，`Embedding(i32) -> 2×(RMSNorm + Causal MHA with RoPE + SwiGLU FFN) -> RMSNorm -> Linear -> CrossEntropyLoss(i32)`，验证 Eager 与 `@tf.compile` 逐步对拍、AdamW + 梯度裁剪收敛、预测准确率、activation checkpoint 重算以及 CUDA 双图稳态重放（`compile_count == 1`、`captures == 2`、`replays == [15, 15]`、稳态零额外 `host_syncs`）。
  - CV 闭环（[C++](../tests/cpp/cv_e2e.cpp) / [Python](../tests/python/test_cv_e2e.py)）：`B=4, 8×8` Mini ResNet-D，覆盖 Winograd 3×3 + bias、depthwise 3×3、strided 3×3 im2col、1×1 im2col、`GroupNorm`、`ReLU`、重叠 `MaxPool2d`、`AvgPool2d`、`GlobalAvgPool2d`、`Linear + CrossEntropyLoss(i32)`，验证 Eager/Compiled 对拍、收敛、4/4 分类准确与 CUDA 双图稳态零同步重放。
  - 验证结果：Windows `build/p4a` **53/53**（含 Python 3.15t CPU/CUDA）、`build/p3-final` **43/43**、`build/p3-cpu` **28/28**、`build/p3-cuda` **27/27**、`build/p3-host` **12/12**、强制 SSE2（`TILEFUSION_CPU_ISA=sse2`）**7/7**（含数值、gradcheck 与 C++/Python 端到端用例）。

## P4B-2 验收记录：PCE 多状态归约与真分块 Online-Softmax FlashAttention

- **PCE 正交扩展**（零算子特判）：[ir.cppm](../compiler/pce/ir.cppm)、[parser.cpp](../compiler/pce/parser.cpp)、[verify.cpp](../compiler/pce/verify.cpp)、[oracle.cpp](../compiler/pce/oracle.cpp) 新增归约前 `prologue` 块、多状态自定义初值 `tile_reduce`（`tile_full` + 多返回 `Payload`）、归约轴动态 `lower`/`upper` 界、`Op::lt` 与符号维度 `dim_scalar(K)`（`Op::dim_extent`）。
- **分块 Online Softmax 前向与 `O(T)` 反向**：[model.cpp](../compiler/cost/model.cpp) 将注意力 `BK` 切为归约分块（片上预算从 `O(K·D)` 降至 `O(BK·D)` 并计入每步状态重缩放代价）；[flash_attn_causal.pce](../compiler/builtins/ops/flash_attn_causal.pce)、[flash_attn_full.pce](../compiler/builtins/ops/flash_attn_full.pce) 同核输出 `(O, LSE)`；新增 `O(T)` 分块反向模板 `flash_attn_bwd_dq_{causal,full}.pce` 与 `flash_attn_bwd_dkv_{causal,full}.pce`（因果上/下界裁剪跳过半数无效块），前端 [vjp_nn.cpp](../frontend/src/autograd_rules/vjp_nn.cpp) 与 `checkpoint` 重算同步切换至多输出 `O(T)` 路径。
- **双端通用多状态归约降级**：CUDA [pce_to_ttir.cpp](../host/backends/cuda/pce_to_ttir.cpp) 发射多 `iter_args` + 动态界 `scf.for`；CPU 拆分 [tile_eval.cpp](../host/backends/cpu/tile_eval.cpp) + [reduce_kernel.cpp](../host/backends/cpu/reduce_kernel.cpp) 实现静态零堆分配 scratch 并复用 AVX2/SSE2 `DotFn` 微核。
- **验证与实测性能**：`build/p4a` 全量 **53/53**（含 `M=19, K=23` 跨多块有限差分 gradcheck、长序列数值对拍、C++/Python Transformer & CV 端到端与 `checkpoint` 重算）及强制 SSE2 **7/7** 通过；CUDA `MHA+RoPE` `T=128` 达 **0.196 ms / 342.8 GFLOP/s**（较旧全 `K` 实现 **2.63×**），`T=2048` 达 **2.214 ms / 1939.6 GFLOP/s**（IEEE FP32 逼近纯 GEMM 峰值，`O(T)` 反向全通）；CPU `T=512` 达 **7.80 ms / 68.8 GFLOP/s**（`Fwd+Bwd` 18.7 ms）。

## P4B-3 验收记录：PCE IR 驱动代价模型

- **去算子特判**：移除 `enum class Workload`、`whole_rows`、`contraction` 及 `model.cpp` 中全部 `switch (work)` 算子分支。[model.cppm](../compiler/cost/model.cppm)（102 行）导出 `CostProfile`、`analyze_pce`、`profile_template`；新增 [profile.cpp](../compiler/cost/profile.cpp)（220 行）使用互素探针尺寸从任意 PCE IR 直接提取符号化的 `outer_reads`/`step_reads`/`writes`/`state_tiles`/`scratch_tiles`/`outer_vec`/`step_vec`/`dots` 与结构标志（`n_full_axis`、`n_singleton`、`triangular_reduce`、`allow_l2_swizzle`、`allow_split_k` 等）。
- **统一屋顶线与硬件微核补全**：[model.cpp](../compiler/cost/model.cpp)（226 行）按 `CostProfile` 统一计算片上缓冲、寄存器/状态占用、三角归约期望步数、L2 Swizzle 复用与 Split-K；[builtins.cpp](../compiler/builtins/builtins.cpp) 按需缓存 `builtin_profile(Op)` 并直接由 `profile.params` 推导 tile 参数；[hardware_probe.cpp](../host/backends/cpu/hardware_probe.cpp) 补全 CPU 真实微核粒度（`dot_min_m = DOT_MR`、`dot_min_n = 2 * simd_vl`）。
- **验证与实测**：[cost.cpp](../tests/compiler/cost.cpp) 覆盖未入表合成融合核（`gemm + bias + silu + residual`）自动定价与因果三角归约折半估时；`build/p4a` **53/53**、`build/p3-host` **12/12**、强制 SSE2 **9/9** 全通；实测 CUDA `MHA+RoPE` `T=2048` 提升至 **1.123 ms / 3823.2 GFLOP/s**（冷编译 742 ms，较 P4B-2 约 **2×**），CPU `tilefusion_cpu_bench` `GEMM+bias+ReLU / SwiGLU` 中位数达 **848.0 / 837.7 GFLOPS**。

## P4B-4 验收记录：三层 PCE 前端与符号化优化 IR 枢纽

- **前端 / 符号 IR / 定长特化三层解耦**：
  - [ir.cppm](../compiler/pce/ir.cppm)（291 行）以 `ProgramT<Extent>` 统一定义 `SymbolicProgram`（`SymExtent` + `SymEq` + `Op::scalar_param` + `Op::cast`）与定长 `Program`，零结构体重复。
  - [syntax.cppm](../compiler/pce/syntax.cppm)（273 行）、[lexer.cpp](../compiler/pce/lexer.cpp)（68 行）、[parser.cpp](../compiler/pce/parser.cpp)（266 行）、[parser_kernel.cpp](../compiler/pce/parser_kernel.cpp)（292 行）实现不依赖 `Options` 的纯语法解析器，保留精确行列/偏移 `Span` 并支持语句/顶层多错误恢复。
  - [elaborate.cpp](../compiler/pce/elaborate.cpp)（271 行）、[elaborate_kernel.cpp](../compiler/pce/elaborate_kernel.cpp)（306 行）产出 `SymbolicProgram` 与供外部 LSP 使用的 `SymbolIndex`（定义/引用 `Span`、自动推导的符号 `SymTile` 悬停类型与 `Role`），自动推导 `tile_params` 与 `BH == BN/2` 符号约束。
  - [verify.cpp](../compiler/pce/verify.cpp)（294 行）实现可被后续 Pass 复用的 `verify_symbolic`；[specialize.cpp](../compiler/pce/specialize.cpp)（179 行）实现定长特化、标量折叠、片上容量与混精度（`allow_mixed_precision` + 显式 `cast`）校验。
- **消除代价模型探针与内建重复解析**：[profile.cpp](../compiler/cost/profile.cpp) 瘦身至 150 行，直接遍历 `SymbolicProgram`，彻底移除 `scan_template` 字符串扫描与 `1009/2026/3001` 探针；[builtins.cpp](../compiler/builtins/builtins.cpp) 与 [conv_builtins.cpp](../compiler/builtins/conv_builtins.cpp) 每算子只解析一次缓存 `SymbolicProgram`，调度后直接 `specialize`。
- **验证**：新增 [pce_syntax.cpp](../tests/compiler/pce_syntax.cpp) 覆盖无 `Options` 解析、符号 `BH == BN/2` 推导与拒绝、多错误恢复与精确 `Span`、`SymbolIndex` 悬停类型、原地 Pass 改写 + `verify_symbolic` + 重调度 + `specialize` 闭环及 `f16` 混精度 `cast`；`build/p4a` **54/54**、`build/p3-host` **13/13**、强制 SSE2 **9/9** 全通。
