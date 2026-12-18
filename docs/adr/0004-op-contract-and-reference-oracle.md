# ADR 0004: Op Contract and Reference Oracle

- **Status**: Accepted (Amended)
- **Date**: 2026-12-15
- **Source**: `docs/REFACTOR_PLAN.md` (§3.5, §3.8, §3.10, WS3, D4, §11.1)

> **Amended by**: [ADVANCED_REFACTOR.md](../ADVANCED_REFACTOR.md) (§1.4) and [ADR 0006](0006-tileir-v1-and-cpu-exec-plan.md)
> - **Decision §2 & §3** are revised: "Generic decomposition" becomes **reference expansion** (part of the op contract, contract testing, and compile-time fallback, not a default lowering step); high-frequency fused ops are emitted directly by the frontend and treated as atomic by default passes. Centralized `OpDescriptor` metadata and test-only `TileRefInterpreter` remain unchanged.

## Context

Previously, operator metadata (names, arity, traits, shape/dtype inference, verification, dumping, and lowering dispatch) was scattered across multiple `std::visit` sites and switches, some with silent catch-all branches that masked missing cases when new operators were added. In addition, operator definitions risked mixing algorithmic semantics with backend-specific physical layouts, and fallback paths risked treating an interpreter as a runtime execution fallback. This ADR establishes the centralized operator metadata contract, the algorithmic vs. intrinsic boundary, and the strict test-only role of the `TileIR` reference interpreter.

## Decision

1. **Central `OpDescriptor` Table and Compile-Time Completeness (D4, §3.5)**
   - Operator metadata is centralized in an internal module `tilefusion.ops.meta` (or an internal private partition of `ops.cppm`), providing `op_name(op)` and a hand-written `OpDescriptor` table (name, category, arity, `OpTraits`, and optional `infer`/`verify`/`dump` function pointers).
   - A `static_assert` enforces at compile time that the `OpDescriptor` table size equals `std::variant_size_v<Op>`. Adding a new operator without registering its descriptor MUST fail compilation.
   - All pass `std::visit` call sites are unified behind `visit_op` / `visit_op_with` helpers. Critical passes MUST be exhaustive at compile time and MUST NOT use silent catch-all branches (`CustomOp` is handled explicitly).
   - Rollout is phased: Phase 1 centralizes names, arity, traits, and unified dispatch entrypoints without moving all shape/dtype rules into `OpDescriptor` at once; frontend shape validation then migrates to reuse core inference so frontend and core rules cannot drift.

2. **Operator Algorithmic Contract (§3.5, §3.8.7, §11.1)**
   - An operator's algorithmic contract consists of four parts:
     1. **Logical type and shape rules** (schema / inference / verification).
     2. **Reference interpreter semantics** (exact mathematical/numerical specification).
     3. **Generic decomposition** into a small, orthogonal core primitive set for default cross-backend coverage.
     4. **Cost characteristics** for analytical planning.
   - New operators gain cross-backend support primarily by decomposing into core primitives. Composite ops (e.g., `Tensor2D*`) normalize to base primitives, and `ExternCall`/atomic ops carry explicit semantic and side-effect traits.

3. **Intrinsic Variants and Physical Layout Separation (§3.5, §3.8.5, §3.8.7)**
   - Physical layout constraints and emission details (allowed physical layouts, target constraints, emission mechanism) live **only** on backend intrinsic variant declarations, never in algorithmic operator semantics.
   - Operator/backend lowering follows a strict degradation ladder:
     1. Target intrinsic variant
     2. Target tile IR (e.g., `TTIR`/`TTN`; additional external adapters deferred)
     3. Generic decomposition followed by backend native codegen
   - `BackendProvider` / `KernelProvider` consumes `KernelPlan` + `TileIR` only (never `Graph`, `ClusterContext`, or `FusionPlan`) and declares an explicit capability set.

4. **TileIR Reference Interpreter as Test-Only Semantic Oracle (§3.5, §3.8.1, §3.8.7, §3.10.2, §11.1)**
   - The `TileIR` reference interpreter resides in the core/test layer and serves **strictly as a semantic oracle** for unit tests, numerical baselines, random differential testing against backends (e.g., CPU `ujit` and CUDA `TTN`), and debugging.
   - The reference interpreter MUST **never** be registered as a runtime `KernelProvider` and MUST **never** be used as a runtime fallback.
   - If a backend cannot support a given op/dtype/layout/movement primitive combination, it MUST fail at compile time with a diagnostic error. (If a backend such as CPU `ujit` emits a native scalar loop, that is still backend-compiled native code, not interpreter execution.)

## Consequences

- Adding or modifying an operator has an explicit, compiler-checked checklist (`OpDescriptor`, exhaustive `visit_op` sites, schema, reference semantics, generic decomposition, cost characteristics, and optional backend intrinsic variants).
- Algorithmic IR and Graph passes remain free of physical storage layouts and target-specific instruction details.
- Unsupported operator/backend combinations fail fast at compile time rather than silently degrading to an interpreter at runtime, while all backends share a single authoritative semantic oracle for differential verification.
