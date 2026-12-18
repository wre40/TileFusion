# ADR 0003: TileIR, Schedule, and Layout Boundary

- **Status**: Accepted (Amended)
- **Date**: 2026-12-15
- **Source**: `docs/REFACTOR_PLAN.md` (§3.1, §3.8, §11.1)

> **Amended by**: [ADVANCED_REFACTOR.md](../ADVANCED_REFACTOR.md) (§1.4) and [ADR 0006](0006-tileir-v1-and-cpu-exec-plan.md)
> - **Decision §1, §3, §4** are revised for TileIR v1: there is no independent `Schedule` data object in v1; `TileIR` is the sole semantic input to backends (no `KernelPlan` passed to backends); physical layouts reside in backend legalization IR or boundary descriptors, not core `TileIR`. Layering and explicit boundary I/O principles remain unchanged.

## Context

Previously, design discussions distinguished an "Algorithm Tile IR" from "SKIR", risked hiding boundary memory traffic inside opaque fused nodes, and left the boundary between compiler scheduling and backend micro-scheduling implicit. This ADR locks down the IR, schedule, layout, and error-handling contract (DSL implementation itself is deferred; the contract governs ongoing `KernelPlan`, `codegen`, and backend interfaces).

## Decision

1. **Unified `TileIR` (= Tile DSL IR = SKIR) (§3.8.1, §11.1)**
   - The compilation pipeline is: `Graph IR` (algorithm / graph optimization) -> `Schedule` (data) -> `TileIR` (target-independent structured kernel IR) -> backend codegen.
   - There is **no separate Algorithm Tile IR vs. SKIR split**; "SKIR" is simply an emphasis name for `TileIR`.
   - `codegen` consumes `KernelPlan` and emits `TileIR` without reading `Graph`, `ClusterContext`, or `FusionPlan`; `BackendProvider` / `KernelProvider` consumes `KernelPlan` + `TileIR` only.

2. **Explicit Boundary Global I/O and Async Copy/TMA Primitives (§3.8.3–4, §11.1)**
   - Fusion eliminates only redundant cross-kernel `global store + global load` pairs. Boundary `global load/store` nodes remain explicit in `TileIR` and carry shape, stride, layout, mask, alignment, and vectorization metadata for backend vectorization and cost-model traffic accounting. Intermediate values pass through local buffers / SSA.
   - `TileIR` includes explicit asynchronous tile-movement primitives: `TensorDescriptor` / tensor views, `async_load` / `async_store` / `prefetch`, completion tokens / events / barriers, layout/swizzle, and multi-buffering / pipeline stages.
   - `TMA`, `cp.async`, and CPU vector loads are backend legalizations of these abstract primitives. Target-specific capabilities (e.g., multicast/cluster) extend via intrinsics with explicit semantics and capability requirements.

3. **Layout Ownership (§3.8.5)**
   - Logical views/strides and external tensor boundary layouts belong to the `Graph`/`Tensor` contract.
   - Physical storage layouts bind to each materialization (`value x location x stage`) in `Schedule`/`TileIR`. Layout conversions are explicit and costed, and the layout algebra must express engine requirements such as TMA swizzle/box layouts. Physical layouts and target instructions MUST NOT appear in the algorithm layer.

4. **Macro vs. Micro Scheduling Boundary (§3.8.2, §3.8.6, §11.1)**
   - `Schedule` is an independent, serializable, hashable data object (tiling/loop order, per-materialization layout, memory tier, pipeline/stage/async depth, provider selection) that drives `TileIR` construction without altering algorithm semantics.
   - **Macro scheduling** (kernel partitioning/fusion boundaries, placement, global/boundary layouts, cross-kernel pipelining/timing, provider selection) is owned and enforced by the compiler.
   - **Micro scheduling** (intra-kernel tile/warp/thread/register/fragment/instruction selection and shared-memory layout) is delegated to external tile backends or intrinsic templates; the compiler supplies constraints/preferences and accounts for backend implementation quality / degradation penalties in the cost model.

5. **Compile-Time Error Instead of Runtime Interpreter Fallback (§3.8.7, §3.8.9–10, §11.1)**
   - Operator/backend degradation follows: target intrinsic -> target tile IR (e.g., TTIR/TTN) -> generic decomposition + backend native codegen.
   - If a backend cannot support a given op/dtype/layout/movement primitive combination, it **MUST report a compile-time diagnostic error**. Runtime fallback to the `TileIR` reference interpreter is strictly forbidden.
   - Default planning uses tiered, analytical, bounded-candidate search with deterministic candidate caps and hash caching (no global ILP/exhaustive search/online trial runs on the default path). Multi-GPU sharding, host relay, offload, and C/CUDA C emitters are deferred, with extension slots preserved in `Schedule`, `KernelPlan`, `TileIR`, and provider interfaces.

## Consequences

- `TileIR` serves as the single structured kernel IR boundary between compiler lowering/codegen and all compute backends.
- Explicit boundary I/O and async movement primitives enable accurate cost modeling and clean legalization to TMA, `cp.async`, or CPU vector loads.
- Unsupported lowering/backend combinations fail fast at compile time rather than silently degrading to a slow interpreter at runtime.
