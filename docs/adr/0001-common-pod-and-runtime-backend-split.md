# ADR 0001: Common POD Layer and Runtime Backend Split

- **Status**: Accepted
- **Date**: 2026-12-15
- **Source**: `docs/REFACTOR_PLAN.md` (§3.2, §3.6, §5 WS2, §11 D1/D5/D6)

## Context

Prior to this contract, public runtime and frontend headers coupled external consumers to C++23 module imports, duplicated `DType` numeric encodings across layers, exposed a monolithic `Backend` interface with default "not supported" virtual stubs, and relied on untyped `PreparedPlan` casts. Per WS2, these boundaries must be narrowed into explicit, type-safe contracts without carrying legacy compatibility shims.

## Decision

1. **No Compatibility Shims (D1, D6)**
   - Breaking changes to public C++ APIs, module names, and header layouts are permitted.
   - `Backend` and its capability interfaces are split in a single breaking pass; deprecated methods and compatibility shims are not retained.

2. **Header-Only Common POD Layer and Module Boundary (D5, §3.2, §3.6)**
   - Introduce a header-only common POD layer containing shared value types (`Device`, `DType`, `MemoryKind`, `TargetHardware`, `StorageBuffer`, `RuntimeError`, stable error codes, and stats/profile structs) with no dependency on the `core` C++23 modules.
   - Public `runtime` and `frontend` headers MUST NOT contain C++23 `import` statements, so external consumers without module support can include them directly.
   - `core` (`src/`) continues to use C++23 modules internally (`import std;`) with zero third-party dependencies. Umbrella modules (e.g., `tilefusion.cppm`) re-export only public interfaces, never `*.internal` modules.

3. **Single `DType` Definition (§3.6)**
   - `DType` numeric encoding is defined in exactly one place in the common POD layer.
   - Runtime layers map `DType` explicitly with compile-time checks (no duplicated magic numbers).

4. **Minimal `Backend` + Optional Capability Accessors (D6, §3.6)**
   - `Backend` retains only minimal required device capabilities: `device`, `allocate` / `allocate_pinned`, `copy_*`, `memset`, stream get/set, `synchronize`, and `empty_cache`.
   - Optional capabilities (`Event`, `Graph`, `Profiling`, `HardwareInfo`) are split into separate capability interfaces and exposed via accessors returning `nullptr` or `std::optional` when unsupported, replacing default virtual methods that return "not supported".

5. **Type-Safe `PreparedPlan` and Error Model (§3.6)**
   - `PreparedPlan` MUST be type-safe (abstract base class or opaque handle tagged with backend/executable identity); blind `static_cast` is forbidden.
   - Runtime errors MUST carry stable error codes, and cross-layer error translation MUST preserve `Diagnostic` codes.

## Consequences

- External C++ consumers can compile against `runtime` and `frontend` public headers without C++23 module support.
- `Backend` implementations only implement capabilities they actually support, and callers check capability accessors explicitly.
- Single-source `DType` and typed `PreparedPlan` eliminate cross-layer ABI/cast drift at compile time.
