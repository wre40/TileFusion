# TileFusion 异步 `train_step` 与参数入口预取设计文档

> **目标**：在不限制用户 `train_step` 表达力的前提下，将预取槽位、异步拷贝与 `CUDAGraph` 重播全部收口到 `@tf.compile` 编译单元边界内。健康稳态训练时，**全程只编译 1 个图**，Host 每步仅发射数次异步拷贝指令与一次 `cuGraphLaunch` 即刻返回，仅在槽位未跑完（背压）或用户读取返回值具体数值时同步。

---

## 一、核心设计原则

1. **单图编译（Single Compiled Graph）**：
   - `train_step(x, y, lr)` 本身就是 `@tf.compile(cuda_graph=True)` 的边界，外部不引入额外的 `PrefetchLoader` 强绑定或 `ForwardContext` 手动传参。
   - 用户在 `train_step` 内可自由编写自定义 Loss、梯度累积、AMP `GradScaler`、梯度裁剪、`opt.step(lr)` 等逻辑。
2. **预取槽位绑定在 `train_step` 参数入口**：
   - 编译期为 `train_step` 的输入参数及内部自动识别的异构 Offload 锚点（如 `Engram` 稀疏查找行）分配**固定设备侧槽位（`InputSlotRing`）**。
   - `CUDAGraph` 始终绑定这批固定槽位指针，稳态每步无需重新 trace、无需重编译，也无需频繁修改图节点指针。
3. **全链路异步发射 + 两处精确同步边界**：
   - 调用 `loss = train_step(x, y, lr)` **不调用 `stream.synchronize()`**，立刻返回携带异步完成事件（`ready_event`）的设备张量。
   - **同步仅发生在以下两种时机**：
     1. **读取具体数值时（Lazy Value Sync）**：用户调用 `loss.item()`、`float(loss)`、`loss.tolist()` 或 `.cpu()` 时，等待 `loss` 关联的 `ready_event` 后再执行 D2H 拷贝。
     2. **资源背压时（Bounded In-flight Backpressure）**：当 Host 提前入队超过环形槽位数 $K$（默认 $K=2$）且最老的槽位尚未执行完毕时，在 `acquire` 该槽位前精准等待其 `exec_done_event`。

---

## 二、总体执行架构

```mermaid
flowchart LR
    U["用户调用 train_step(x, y, lr)"] -->|"1. acquire Slot[step % K]\n(仅满槽时 wait exec_done)"| R["InputSlotRing\n(固定设备槽位 + PinnedStagingRing)"]
    R -->|"2. copy_stream 异步 H2D\n(+ CPU 稀疏去重/gather)"| EV1["copy_done_event"]
    EV1 -->|"3. compute_stream.wait_event"| CG["CUDAGraph 重播 (同一张图)\n读取固定输入槽位 + 静态 Arena"]
    CG -->|"4. record_event"| EV2["ready_event -> 附着到返回值 loss"]
    CG -->|"5. 若有 Host 稀疏梯度: grad_ready_event"| BG["后台线程池\n异步执行 sparse_adamw"]
    EV2 -->|"不读数值则零阻塞继续 Step N+1\n读 loss.item() 时才 wait"| RET["异步返回 loss"]
```

### 与当前代码的衔接点
- **编译入口**：[compiled_entry.cpp](../frontend/src/compiled_entry.cpp)（已有 `run_compiled_entry` 与输出缓冲槽位复用池 `acquire_reusable_output_buffer`）。
- **异构传输**：[staging_ring.hpp](../runtime/include/tilefusion/runtime/staging_ring.hpp)（已有 `DeviceTopology`、`HostExchangeChannel`、`PinnedStagingRing`）。
- **动态形状**：[memory_plan.cpp](../src/memory_plan.cpp)（已有编译期 `SymbolicArenaPlan::eval` 闭式偏移求值，覆盖稀疏去重行数 $U$ 等变长维度）。
- **稀疏表异步**：[sparse_host.cpp](../frontend/src/sparse_host.cpp)（已有 `enqueue_dma_rt` 与 `enqueue_dma_detached` 后台 future）。

---

## 三、关键模块与接口设计

### 1. 参数入口预取槽位环（`InputSlotRing`）

在 `CompiledEntry`（[tracer_internal.hpp](../frontend/src/tracer_internal.hpp)）中为每个输入参数（及内部隐式 Offload 锚点）维护 $K$ 槽位环形结构（默认 $K=2$，兼容双缓冲流水；若开启单一 `CUDAGraph` 固定指针，可配合 $K=1$ + `copy_stream` 同步或 $K=2$ 双图实例轮转）：

```cpp
struct InputSlot {
  std::vector<runtime::StorageBuffer> device_slots;  // 对应 train_step 各入参的固定设备缓冲
  std::shared_ptr<runtime::DeviceEvent> copy_done;   // copy_stream -> compute_stream 交接
  std::shared_ptr<runtime::DeviceEvent> exec_done;   // compute_stream -> 下一轮 copy_stream 背压
};
```

**每步执行流程**：
1. 选定槽位 `slot = ring[step_idx % K]`。
2. 若该槽位仍在被更早步骤的 `compute_stream` 占用，在 `copy_stream` 上等待 `slot.exec_done`（不阻塞 Host，或仅在需要复用 Host pinned staging 时等待）。
3. **常规输入（`x`, `y`, `lr`）**：
   - 若输入已在目标设备且地址不变（如模型权重 `Parameter`），跳过拷贝；
   - 若输入在 Host 或为新分配的临时设备张量（地址变化），通过 `HostExchangeChannel::push_h2d_async` 或 `copy_d2d_async` 异步拷入 `slot.device_slots[i]`。
   - **CPU / UMA 零拷贝退化**：当 `target_device.is_cpu()` 或 `DeviceTopology::classify_link == uma_zero_copy` 时，跳过拷贝，直接传递指针。
4. **内部隐式 Offload 输入（如 `Engram` 稀疏表）**：
   - 根据 `train_step` 传入的 `x`（或附带的 `cpu_token_ids`），在内部自动触发 `HostSparseTable` 去重与 `push_h2d_async` 到 `slot` 预留的锚点缓冲，无需用户手动调用 `prepare_engram_prefetch` 或传递 `ForwardContext`。
5. `copy_stream` 记录 `slot.copy_done`，`compute_stream` 执行 `wait_event(slot.copy_done)` 后发射 `CUDAGraph`（或内核序列），并在末尾记录 `slot.exec_done` 与输出张量的 `ready_event`。

### 2. 返回值按需同步（`TensorImpl::ready_event`）

在 `TensorImpl`（[tensor.hpp](../frontend/include/tilefusion/frontend/tensor.hpp)）上增加可选异步完成事件：

```cpp
std::shared_ptr<runtime::DeviceEvent> ready_event;
```

- `run_compiled_entry` 返回输出张量（如 `loss`）时，将本次发射记录的 `exec_done` 挂到 `out.ready_event`，**直接返回**。
- 当且仅当调用 `item()`、`tolist()`、`to(Device::cpu())` 或跨流消费该张量且流不一致时：
  - 若读回 Host：先 `ready_event->synchronize()`，再执行 `copy_d2h`；
  - 若在另一条计算流上使用：发射 `other_stream->wait_event(*ready_event)`，全程仍不阻塞 Host。

### 3. 统一优化器与 Host 稀疏表异步流水

将目前分离的 `optim.AdamW` 与 `SparseHostAdamW` 统一：
- `nn.Module.parameters()` 保留密集参数与 `host_offload` 稀疏表引用（或通过 `named_offload_tables()` 自动发现）。
- `tf.optim.AdamW(model.parameters(), ...)` 内部自动为 `host_offload` 表挂载 `SparseHostAdamW` 代理：
  - **在 `train_step` 图内**：GPU 桶走 `FlatParamBucket::adamw_step`，稀疏梯度写入预留异步 D2H 槽位并记录 `grad_ready_event`。
  - **在 `train_step` 图外后台**：`enqueue_dma_detached` 等待 `grad_ready_event` 后执行 `sparse_adamw`，并保存 `host_step_future`。
  - **下一轮交接**：下一轮 `train_step` 在预取同一张稀疏表前，等待上一轮的 `host_step_future`（若上一步 GPU 计算时间长于 CPU 稀疏更新，该等待耗时接近 0）。
- 若配合梯度裁剪（`clip_optimizer_grads`）与 `fused_bucket=True`：同步修复 [param_bucket.cpp](../frontend/src/param_bucket.cpp) 的 `try_prepare_bucket_trace_step`，确保 `@tf.compile` 图内直接消费裁剪后的 `flat_grad`（解决此前发现的图内绕过裁剪问题）。

---

## 四、前端 API 表现对比

### 训练代码（极简、零样板、表达力完整）

```python
model = MyEngramLM(...).to("cuda")
opt = tf.optim.AdamW(model.parameters(), lr=1e-3, fused_bucket=True)

@tf.compile(cuda_graph=True)
def train_step(x: tf.Tensor, y: tf.Tensor, lr: tf.Tensor) -> tf.Tensor:
    opt.zero_grad(set_to_none=False)
    loss = model(x, targets=y)
    loss.backward()
    tf.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(lr)
    return loss  # 异步返回设备张量

for step, (x, y) in enumerate(dataset):
    lr = lr_schedule(step)
    loss = train_step(x, y, lr)  # 稳态：仅发几次异步拷贝 + cuGraphLaunch，不阻塞 Host
    if step % 20 == 0:
        print(f"step={step} loss={loss.item():.4f}")  # 仅此时按需同步
```

---

## 五、分阶段实施计划与验收标准

| 阶段 | 核心交付物 | 涉及模块 | 验收标准 |
| :--- | :--- | :--- | :--- |
| **Phase 1** | `TensorImpl::ready_event` 按需同步 + `CompiledEntry` `InputSlotRing`（`K=2` 双缓冲异步拷贝 + `CUDAGraph` 重播） | `frontend/include/tilefusion/frontend/tensor.hpp`、`frontend/src/tracer_internal.hpp`、`frontend/src/compiled_entry.cpp`、`runtime/cuda/cuda_executor.cpp` | 连续 100 步 `train_step` 不调用 `item()` 时 Host 零 `cuStreamSynchronize`；`compile_count() == 1`；每步变更 `x`/`y` 地址数值与 eager 100% 一致。 |
| **Phase 2** | 统一优化器托管 `host_offload` 稀疏表 + 隐式 Offload 预取槽位（移除用户侧 `ForwardContext` / `SparseHostAdamW`）+ 修复 `param_bucket` 图内裁剪 | `python/tilefusion/optim/`、`python/tilefusion/nn/engram.py`、`frontend/src/param_bucket.cpp`、`frontend/src/sparse_host.cpp` | `MyEngramLM` 使用单优化器 + 单 `@tf.compile` 完成端到端训练，CPU 稀疏更新与 GPU 计算流重叠；`clip_grad_norm_` 在 `fused_bucket=True` 编译下数值一致。 |
