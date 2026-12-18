# TileFusion 最佳实践指南

本文档汇总 TileFusion 在训练、推理与性能调优中的核心推荐范式与避坑要点。

---

## 一、核心原则：像状态机一样写训练步

将一次完整训练步视为**纯设备侧状态机函数**：所有动态输入（数据与 1D 学习率 `lr`）显式传入，模型权重与优化器状态持久化常驻设备，选择性返回指标（或返回 `None`）：

```python
import tilefusion as tf
import tilefusion.nn.functional as F
from tilefusion.optim import AdamW, clip_optimizer_grads
from tilefusion.optim.lr_scheduler import WarmupCosineScheduler

opt = AdamW(model.trainable_parameters(), lr=3e-4, fused_bucket=True)
sched = WarmupCosineScheduler(opt, warmup_steps=100, total_steps=10_000, min_lr=3e-5)

@tf.compile(dynamic={0: 0, 1: 0})
def train_step(x: tf.Tensor, target: tf.Tensor, lr: tf.Tensor) -> tf.Tensor:
    logits = model(x)
    loss = F.cross_entropy(logits.float(), target)
    opt.zero_grad()
    loss.backward()
    clip_optimizer_grads(opt, max_norm=1.0)
    opt.step(lr, zero_grad=True)  # 同步 1D lr 到内部 _lr_buffer 并原地更新权重与 step_tensor
    return loss.detach()          # 亦可直接不 return（返回 None），零输出纯状态推进

# 3A. 动态编译热路径：零重编译、零 .item() 同步
for x, target in dataloader:
    lr = sched.next_lr()          # 异步 H2D 更新固定地址 1D Tensor[S]，零分配、零同步
    loss = train_step(x, target, lr)
```

> **提示**：
> - 所有优化器（`AdamW` / `Adam` / `SGD` / `Muon`）构造时即在设备上分配统一的 1D `opt.lr_tensor`（`Tensor[S]`）与 `opt.step_tensor`（`Tensor[G]`），无需再传 `capturable=True`；
> - 多参数组传 `Tensor[(G,)]` 精确控制或 `Tensor[(1,)]` 按初始比例广播缩放；`Muon` 统一通过 `_lr_slots` 将 `lr` 与可选 `adamw_lr` 映射到同一 1D `Tensor[S]`；
> - `opt.step()`（省略 `lr`）直接复用持久化 `opt.lr_tensor`，`opt.step(opt.lr_tensor)` 自拷贝在图优化中自动折叠为 No-Op。

---

## 二、编译与 `CUDAGraph` 最佳实践

1. **优先开启符号动态维度**：使用 `@tf.compile(dynamic={0: 0, ...})` 标注 Batch / Seq 等可变维，避免不同长度反复重编译。
2. **稳态全图 `CUDAGraph` 捕获**：
   - 将固定尺寸的静态输入槽（`static_x`, `static_y`, `static_lr`）通过 `copy_()` 更新后直接 `graph.replay()`；
   - 捕获期间禁止动态分配、禁止 `.item()` / `.numpy()` / `print(tensor)` 等 Host 同步。
3. **控制同步频率**：仅每 $N$ 步（如每 50 步）做一次日志 `loss.item()` 同步，或通过异步事件读取，避免打断 GPU 流水线。
4. **善用诊断工具**：
   - 用 `compiled_fn.explain()` 检查核数量、融合情况、Arena 峰值显存、预测耗时（`us`）与主导瓶颈管线（`hbm`/`l2`/`smem`/`tc`/`alu_sfu`/`launch`）；
   - 用 `tf.cuda.profile()` 对照各步真实 GPU Event 耗时与预测耗时。

---

## 三、内存、精度与算子选型

1. **混合精度与大参数优化器**：
   - 优先使用 `bf16` 前反向 + `f32` 累加；
   - 优化器开启 `fused_bucket=True`（`FlatParamBucket`），把数百个小参数更新合并为极少数大核；低精度权重训练可启用 `Kahan` 补偿或随机舍入（SR）。
2. **CV / 卷积工作负载优先 `NHWC`**：
   - 尽量保持输入与中间激活为 `NHWC`（权重 `OHWI`），减少 `NCHW ↔ NHWC` 边界转置；开启 `target_hw` 后 `graph_opt` 也会按代价自动传播 `NHWC`。
3. **推理权重加载**：
   - 优先使用内置零依赖 `Safetensors` / `GGUF` 加载器与 `WeightPlan`，直接映射到设备端，零 Pickle 开销。
4. **长序列与超大词表**：
   - 使用 `F.linear_cross_entropy` 替代 `matmul + cross_entropy`，避免物化 `[B*S, V]` 巨型 logits；
   - 显存吃紧时使用 `tf.checkpoint`（激活重计算）。

---

## 四、自定义算子与性能避坑

1. **何时用 `CustomOp` / `DslOp`**：
   - 常规计算优先组合框架内置 Tier 1/2 算子，让编译器自动融合；
   - 仅在需要跨设备异步 DMA、特殊外部库（如 NCCL/HCCL）或极特定手写内核时使用 `tf.custom_op` / C++ `DslOp`（详见 [DSL_GUIDE.md](DSL_GUIDE.md)）。
2. **常见性能反模式（避免）**：
   - 在 `@tf.compile` 内写 Python 数据依赖分支（`if tensor.sum().item() > 0:`），应改用 `tf.where`；
   - 频繁在循环中重新创建 `Tensor` 或改变非动态维度的 shape 导致重编译缓存抖动；
   - 在 `Matmul` 兄弟分支（如 `Q/K/V`）前手动 `torch.cat` 拷贝权重（保持独立权重，交由编译器做零拷贝水平合乘）。
