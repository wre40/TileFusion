# ADR 0005: Frontend Thread Safety and Encapsulation

- **Status**: Accepted
- **Date**: 2026-12-15
- **Source**: `docs/REFACTOR_PLAN.md` (§3.7, WS6)

## Context

`frontend/include/tilefusion/frontend/tensor.hpp` currently exposes `TensorImpl`, `PendingView`, and `AutogradMeta` directly in the public header, coupling downstream callers and tests to internal representation details. Meanwhile, `ops.hpp` has grown into a monolithic header, `ops_nn.cpp` still houses two `AutogradNode` implementations (`ChunkedLinearCrossEntropyBackward` and `LinearCrossEntropyTraceBackward`) that belong in the autograd layer, and `sparse_host` sits inside the core frontend target and public include tree despite being an optional host-side sparse embedding subsystem.

In addition, `CMakeLists.txt` enables nanobind's `FREE_THREADED` mode for Python 3.15+, where `nb::gil_scoped_release` / `nb::gil_scoped_acquire` no longer serialize Python threads. An explicit thread-safety contract and locking policy are required for both C++ callers and free-threaded Python bindings.

## Decision

### 1. Frontend Thread-Safety Contract (§3.7)

1. **`Tensor` Read vs. In-Place Mutation**
   - **Concurrent read-only access is allowed**: Multiple threads may concurrently read metadata (`shape()`, `dtype()`, `device()`, `ndim()`, `numel()`, `nbytes()`, `is_contiguous()`, `data_ptr()`) and launch non-mutating operations over the same `Tensor` / `TensorImpl`, provided the underlying storage is not mutated concurrently.
   - **Concurrent in-place mutation is forbidden without external synchronization**: Mutating operations (`add_`, `mul_`, `div_`, `copy_`, `zero_`, `fill_`, `rebind_storage_`, `set_requires_grad`, `.grad()` mutation, or writing to aliased views sharing storage) on the same `Tensor` / `TensorImpl` MUST NOT occur concurrently with any other read or write on that `Tensor` or its aliases. `TensorImpl::version` is a plain `std::uint64_t` and is not atomic.

2. **Thread-Local Default Context State**
   - Default device (`g_tls_base_default_device`, `g_tls_default_device_stack`), default dtype stack (`g_tls_default_dtype_stack`), default matmul precision stack (`g_tls_default_matmul_precision_stack`), autograd enabled flag (`g_tls_grad_enabled`), autocast state (`g_autocast_enabled`, `g_autocast_dtype`), active trace context (`g_tls_trace_ctx`), and execution mode (`g_current_execution_mode`) are `thread_local`.
   - When no `DefaultDTypeGuard` / `DefaultMatmulPrecisionGuard` stack frame is active on the calling thread, `get_default_dtype()` and `get_default_matmul_precision()` fall back to process-wide `std::atomic` defaults (`memory_order_relaxed`). `DefaultDeviceGuard`, `DefaultDTypeGuard`, `DefaultMatmulPrecisionGuard`, `AutocastGuard`, and `NoGradGuard` affect only the calling thread.

3. **Stream Ownership**
   - `runtime::Backend` maintains the current active stream (`current_stream()`). Compiled execution (`CompiledEntry`) accepts an explicit `runtime::Stream*` and falls back to `backend.current_stream()` via `runtime::StreamGuard`.
   - `HostSparseTable` owns a dedicated `copy_stream_` (`std::shared_ptr<runtime::Stream>`) and serializes its internal stages with per-subsystem mutexes (`queue_mu_`, `dma_mu_`, `fwd_mu_`, `bwd_mu_`, `accum_mu_`, `optim_mu_`).
   - Sharing a `Tensor` across different streams requires explicit stream/event synchronization by the caller before the consuming stream reads or overwrites the buffer.

4. **Global Cache Locking and Free-Threaded Python (3.15t)**
   - Global/shared C++ registries and caches MUST be protected by C++ synchronization primitives:
     - `Tracer` compilation cache: `std::shared_mutex` (`tracer.cpp`).
     - `CompiledEntry` CUDA graph capture/replay: `std::mutex graph_mu` (`tracer_internal.hpp`).
     - `ReusableOutputSlot` registry: `std::mutex` (`compiled_entry.cpp`).
     - `EagerEngine` kernel/plan cache: `std::shared_mutex` (`eager_engine.cpp`).
     - `ExternalOpRegistry` and `HostSparseTableRegistry`: `std::shared_mutex`.
     - Global PRNG state (`init_prng.cpp`) and Muon optimizer state (`optim_muon.cpp`): `std::mutex`.
   - For Python 3.15t (`FREE_THREADED`) bindings, `nb::gil_scoped_release` / `nb::gil_scoped_acquire` are no-ops. Any binding-layer mutable state, callback registry, or cache that manipulates Python objects (`nb::object`, `nb::callable`, etc.) MUST use `nb::ft_mutex` (or `nb::ft_lock_guard`), while pure C++ caches that do not touch `PyObject*` use `std::mutex` / `std::shared_mutex`.

### 2. `TensorImpl` Internalization (`tensor_internal.hpp`)

- `frontend/include/tilefusion/frontend/tensor.hpp` exposes only the `Tensor` value-handle class (with forward declarations for `TensorImpl`, `AutogradNode`, and `TraceContext`) and public frontend declarations.
- `PendingView`, `AutogradMeta`, `TensorMode`, and `TensorImpl` move to `frontend/src/tensor_internal.hpp`.
- `Tensor` member functions that dereference `impl_` (e.g., `is_symbolic()`, `dtype()`, `device()`, `shape()`, `ndim()`, `numel()`, `nbytes()`, `is_contiguous()`, `is_meta()`, `is_pinned()`, `data_ptr()`, `storage()`, `version()`, `requires_grad()`, `set_requires_grad()`) move out-of-line to `frontend/src/tensor.cpp`.
- Python bindings that legitimately need `TensorImpl` (`bind_tensor_internal.hpp`, `bind_dlpack.cpp`) include `tensor_internal.hpp` as an internal dependency rather than relying on public `tensor.hpp`.

### 3. `ops.hpp` and `ops_nn.cpp` Split

- `frontend/include/tilefusion/frontend/ops.hpp` is split by operator domain into headers under `frontend/include/tilefusion/frontend/ops/` (e.g., pointwise, view, reduce, linalg, nn, custom/serialization), with `ops.hpp` retained as a backwards-compatible umbrella header.
- Forward definitions remain in `ops_*.cpp` and backward `AutogradNode` implementations live exclusively in `autograd_ops_*.cpp`. `ChunkedLinearCrossEntropyBackward` and `LinearCrossEntropyTraceBackward` move from `frontend/src/ops_nn.cpp` to `frontend/src/autograd_ops_nn.cpp`.

### 4. `sparse_host` Isolation (`frontend/host/`)

- `sparse_host.hpp` and `sparse_host.cpp` move out of the core frontend include/source directories into `frontend/host/` as a dedicated target (`tilefusion_host` / `tilefusion::host`).
- Core frontend umbrella headers MUST NOT include `sparse_host.hpp` by default. `python/bindings/bind_sparse_host.cpp` links against `tilefusion::host` explicitly.

## Consequences

- Public C++ consumers of `tensor.hpp` are insulated from `TensorImpl` layout changes and `PendingView`/`AutogradMeta` internals.
- Forward and backward operator implementations follow a uniform single-home convention (`ops_*.cpp` vs. `autograd_ops_*.cpp`).
- `sparse_host` can evolve or be disabled independently of core `tilefusion_frontend`.
- Both C++ and free-threaded Python 3.15t callers have an explicit, testable concurrency contract.
