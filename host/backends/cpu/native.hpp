#pragma once

#include <asmjit/x86.h>
#include <asmjit/ujit.h>
#include "thread_pool.hpp"

namespace tilefusion::host::detail::cpu {

inline void check(asmjit::Error error) {
  if (error != asmjit::Error::kOk) {
    throw std::runtime_error(asmjit::stringify_error(error));
  }
}

// OS-reported data only; zero means unknown.
struct Topology {
  unsigned cores = 0;
  unsigned nominal_mhz = 0;
  std::size_t l1_data = 0, l2 = 0, l3 = 0;
  unsigned line_bytes = 0;
};

const Topology& topology();
Profile base_profile();
Profile::EffectiveLimits measure(Compute& backend, ThreadPool& pool);

// The selected features are immutable for the lifetime of the kernel cache.
const asmjit::CpuFeatures& target_features();
using Simd = asmjit::ujit::UniCompiler;

// The launch closure owns the executable allocation, including after cache eviction.
template <class Fn>
struct Native {
  asmjit::JitRuntime runtime;
  Fn entry = nullptr;

  explicit Native(auto emit) {
    asmjit::CodeHolder code;
    const auto& features = target_features();
    check(code.init(runtime.environment(), features));
    asmjit::x86::Compiler cc(&code);
    Simd simd(&cc, features, {});
    using Width = asmjit::ujit::VecWidth;
    simd.init_vec_width(features.x86().has_avx2() ? Width::k256 : Width::k128);
    emit(cc, simd);
    check(cc.finalize());
    check(runtime.add(&entry, &code));
  }
};

constexpr int DOT_MR = 6;
inline int simd_lanes() { return target_features().x86().has_avx2() ? 8 : 4; }
inline int dot_nr() { return simd_lanes() * 2; }
inline std::size_t align_up(std::size_t n, std::size_t a) { return (n + a - 1) / a * a; }

// Per-tile runtime context passed in registers: 36 bytes, single cache line.
struct TileCtx {
  std::uint32_t coord[4]{};  // Global start per axis [grid..., reduce_k]
  std::uint32_t valid[4]{};  // Valid extent per axis: min(step, dim - coord)
  std::uint32_t flags = 0;   // bit0: first step of tile_reduce (zero-init in registers)
};

// Unified 3-arg register ABI on both Windows x64 and Linux SysV.
using TileFunc = void (*)(void* const* ptrs, const TileCtx* ctx, float* scratch);

// Runtime-kc 6xNR FMA microkernel with arbitrary row strides and optional accumulation.
using DotFn = void (*)(const float* a, const float* b, float* c,
                       std::size_t a_stride_bytes, std::size_t c_stride_bytes,
                       std::size_t kc, int accumulate);
using PackHalfFn = void (*)(const void* src, std::size_t count, float* dst);

enum class SlotKind : std::uint8_t {
  direct_f32,  // Global f32 tensor slice pre-offset to tile origin
  direct_f16,  // Global f16 tensor slice pre-offset to tile origin
  packed_a,    // Pre-packed DOT_MR-row-padded f32 panel [M_pad, K]
  packed_b,    // Pre-packed NR-col-interleaved f32 panel [N_blocks, K, NR]
  scratch,     // Aligned f32 tile buffer (state / prologue / materialized view)
};

struct SlotSpec {
  SlotKind kind = SlotKind::scratch;
  std::size_t rows = 1, cols = 1;      // Logical tile shape
  std::size_t row_stride_bytes = 0;    // Compile-time row stride in bytes
  std::size_t panel_stride_bytes = 0;  // For packed_b: K_total * NR * sizeof(float)
  int row_axis = -1;                   // Axis index into TileCtx::valid, or -1 if full
  int col_axis = -1;                   // Axis index into TileCtx::valid, or -1 if full
  float pad = 0.0f;
  bool pre_transposed = false;         // True iff packed panel already incorporates transpose
};

struct DotTileDesc {
  std::size_t m, n, k;
  std::size_t a_stride_floats, b_stride_floats, acc_stride_floats, out_stride_floats;
  std::size_t b_panel_stride_floats = 0;  // Non-zero iff B is pre-packed [N_blocks, K, NR]
  int m_axis = -1, n_axis = -1, k_axis = -1;
  bool a_transposed = false;
  bool b_transposed = false;
  bool zero_on_first = false;
  bool a_packed = false;
  bool collapse_k = false;
};

struct CompiledBlock {
  std::shared_ptr<Native<TileFunc>> fn;
  std::vector<std::unique_ptr<DotTileDesc>> dot_descs;  // Owned by compiled kernel
  std::shared_ptr<Native<DotFn>> dot_kernel;
  std::vector<std::uint8_t> skip_zero_init;  // Per outgoing state: true iff dot zeroes in registers
  std::size_t scratch_bytes = 0;     // Local temp scratch required by this block
  bool dot_only_step = false;        // All outputs are packed in-place dots (safe to widen K step)
};

// Shared pre-packing metadata for dot operands (pe_pack.cpp).
struct PackSpec {
  std::size_t tensor = 0;
  bool is_b = false;        // true: [B, N_blocks, K, NR]; false: [B, M_pad, K]
  bool transposed = false;  // true: source tensor is transposed during packing
  bool batched = false;
  pce::View view{};
  pce::StridedView batch_view{};
  float pad = 0.0f;
  std::size_t src_rows = 0, src_cols = 0;  // Raw tensor 2D plane
  std::size_t rows = 0, cols = 0;          // Logical post-transpose 2D plane (A:[M,K], B:[K,N])
  std::size_t batches = 1;
  std::size_t blocks = 0;
  std::size_t plane_floats = 0;
  std::size_t buf_offset_floats = 0;
};

struct PackPlan {
  std::vector<PackSpec> specs;
  std::size_t total_floats = 0;
  bool tiled = false;
  std::size_t m_band_tiles = 0, n_band_tiles = 0;
};

// Dot microkernel and coarse-grained tile dot helper (dot_emit.cpp).
std::shared_ptr<Native<DotFn>> compile_dot_microkernel();
void run_dot_tile(const float* a, const float* b, const float* acc, float* out,
                  const DotTileDesc* desc, float* pack_scratch, const TileCtx* ctx, DotFn dot_fn);

// F16C unpacker and SIMD 8x8/4x4 register transpose (pack_emit.cpp).
std::shared_ptr<Native<PackHalfFn>> compile_pack_half();
void transpose_f32(const float* src, float* dst, std::size_t rows, std::size_t cols,
                   std::size_t src_stride_floats, std::size_t dst_stride_floats);

// Block JIT compiler (compute_jit.cpp).
CompiledBlock compile_block(const pce::Program& ir, ProblemShape shape,
                            const pce::Block& block,
                            std::span<const SlotSpec> incoming,
                            std::span<const SlotSpec> slice_specs,
                            std::span<const SlotSpec> outgoing,
                            std::span<const std::size_t> out_values,
                            std::span<const std::uint8_t> zero_init_state);

// PE helpers (pe_ops.cpp), panel packer (pe_pack.cpp) & unified executor (pe_executor.cpp).
std::size_t tile_dim_extent(const pce::Program& ir, ProblemShape s, std::string_view name);
void materialize_view(const void* raw, bool half, const pce::View& v, std::size_t tensor_rows,
                      std::size_t tensor_cols, std::size_t batch, std::size_t r0, std::size_t c0,
                      std::size_t k_coord, std::size_t rows, std::size_t cols,
                      std::size_t out_stride, float pad, float* dst);

PackPlan analyze_packs(const pce::Program& ir, ProblemShape pshape,
                       std::span<const pce::Shape> tensor_shapes,
                       std::span<const std::size_t> grid_counts,
                       bool has_batch_grid, std::size_t nr);
void run_pack_shared(const PackPlan& packs, Args args, bool half, std::size_t nr,
                     PackHalfFn pack_half, float* pack_mem, ThreadPool& pool);
void run_pack_band(const PackPlan& packs, Args args, bool half, std::size_t nr,
                   PackHalfFn pack_half, float* pack_mem, ThreadPool& pool,
                   std::size_t bi, bool pack_b, std::size_t blk0, std::size_t blk1);

Kernel compile_pce_kernel(const ScheduledKernel& scheduled, DType storage,
                          std::shared_ptr<ThreadPool> pool);
Kernel compile_cpu_external(const ExternalOp& op, std::shared_ptr<ThreadPool> pool);

}  // namespace tilefusion::host::detail::cpu
