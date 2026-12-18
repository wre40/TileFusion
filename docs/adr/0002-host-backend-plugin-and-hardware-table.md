# ADR 0002: Host/Backend Plugin Split, Hardware Table, and CPU Execution Model

- **Status**: Accepted (Amended)
- **Date**: 2026-12-15
- **Source**: `docs/REFACTOR_PLAN.md` (§3.6, §3.9, §3.10, §5 WS2/WS11, §11.1)

> **Amended by**: [ADVANCED_REFACTOR.md](../ADVANCED_REFACTOR.md) (§1.4) and [ADR 0006](0006-tileir-v1-and-cpu-exec-plan.md)
> - **Decision §4 (CPU Backend Execution Model)** is revised: CPU execution uses `CpuExecPlan` (a coarse-grained C++ execution plan) + UJIT compute atoms instead of whole-kernel UJIT codegen. Host/backend split, one hardware table, and one arch-family performance model per backend remain unchanged.

## Context

Coupling host orchestration, CPU thread pools, `asmjit` code generation, and hardware-specific conditionals into a single runtime layer prevents independent backend distribution and encourages SKU-specific branches and interpreter/microkernel hybrids. This ADR establishes the target control-plane vs. compute-backend contract (enforced at the interface/doc level in WS2, with full runtime migration scheduled in WS11/M6).

## Decision

1. **Host Control Plane vs. Compute Backend Plugins (§3.9, §11.1)**
   - **Host** is a backend-agnostic control plane responsible for topology and device probing, backend plugin registration/loading, `ScheduleVM` (executes the macro schedule/event graph, **not** a compute interpreter), stream/event abstraction, cross-backend communication and host relay coordination, memory-tier coordination, artifact/JIT caching, and CPU resource budgeting.
   - Host contains **zero compute kernels** and **MUST NOT link `asmjit`**.
   - **Compute Backends** (CPU, CUDA, etc.) are symmetric device-level plugins (`BackendProvider` / `Backend` / `KernelProvider`) owning their own device allocator, stream/event, hardware table, performance model, and kernel provider. They are independently buildable and distributable.
   - The CPU compute thread pool belongs to the CPU backend, not Host. Interfaces reserve explicit CPU core-budget ownership between Host control/relay threads and the CPU compute thread pool; neither side may spawn unbounded threads.

2. **One Hardware Table + One Arch-Family Performance Model per Backend (§3.9, §11.1)**
   - Each compute backend exposes at most **one hardware table** and **one generic performance model** dispatched by architecture family.
   - Hardware table rows specify match criteria, `TargetHardware`, capability bits (e.g., TMA, `cp.async`, SIMD), and model parameters, generated from a single source of truth where possible.
   - Adding a new SKU within an existing architecture family requires only adding a table row; new model functions or parameter groups are added only for a new architecture family.
   - Unknown devices fall back to probing + an architecture default row + an explicit warning.
   - Tables and models are versioned and recorded in `CostContract` / manifests. Core, lowering, and emitters read only capability bits and `TargetHardware`; SKU-specific special cases are forbidden.

3. **No Prebuilt Kernel Libraries (§3.9, §11.1)**
   - Distributed packages contain only generator code, IR/DSL, hardware tables, and the thin Host runtime—no `.o`, `.a`, `.so`, `.cubin`, or `.ptx` kernel/microkernel libraries.
   - CPU kernels are generated on the user's machine via `ujit`; CUDA retains `TTIR -> TTN` compilation/caching on the user's machine (TTN/LLVM are compiler dependencies, not prebuilt kernel libraries). Generators consist of small, orthogonal, parameterized source/code emitters.

4. **CPU Backend Execution Model (§3.10, §11.1)**
   - **Single JIT path**: `TileIR` lowers via whole-kernel `ujit` codegen (explicit vector load/store, tile/K loops, masking, compute, and serialized async copy) into native single-threaded functions under a Triton-style program model (`program_id` / grid / args). The "interpreter moves tiles + ujit microkernel computes" hybrid and fixed microkernel libraries are retired.
   - **Thread ownership**: Host `ScheduleVM` decides macro task ordering, streams/events, CPU core budget, and when to submit regions; `CpuExecutor` + the CPU backend thread pool is the sole compute-parallel scheduler (worker count, NUMA/affinity, work-stealing, tile/`program_id` partitioning, and partial-sum merging).
   - **Determinism, ABI, and caching**: Intra-kernel reductions use fixed-order / tree reductions so results are invariant to thread count; steady-state execution performs zero dynamic allocation (precomputed arena/workspace); kernels use a stable C ABI (raw pointers, strides, POD descriptors; no C++ exceptions/STL/virtuals across the boundary) and are cached by `TileIR` hash + `TargetSpec`/ISA + codegen version.
   - **Test-only reference interpreter**: The `TileIR` reference interpreter lives in core/test layers solely as a single-threaded semantic oracle, numerical baseline, and randomized differential testing tool. It is **never** registered as a `KernelProvider` and **never** used as a runtime fallback.

## Consequences

- Host targets can be built and verified without linking `asmjit`.
- Hardware enablement within an architecture family becomes a data-only table update, keeping core/lowering/emitters SKU-agnostic.
- CPU execution gains deterministic, whole-kernel JIT performance with a clean boundary between `ScheduleVM`, `CpuExecutor`, and `ujit`.
