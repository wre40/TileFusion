#pragma once

#include "loop_bounds.hpp"
#include "swizzle.hpp"

#ifdef TILEFUSION_PTX_STANDALONE
#include "../cuda/ptx/ptx_standalone_shim.hpp"
#else
#include "internal/backend_iface.hpp"
#endif

#include <cstddef>
#include <cstdint>
#include <vector>

namespace tilefusion::host::detail::gpu {

// Four orthogonal physical register/memory layouts covering any valid TileFusion Program:
// 1. scalar:        [1, 1] broadcast register
// 2. linear_vec:    coalesced vector-width ownership per thread
// 3. swizzled_smem: 2D XOR-swizzled on-chip tile (persistent or S-stage ring)
// 4. mma_accum:     MMA accumulator ownership (+ companion mma_row_vec / mma_col_vec / mma_packed_a)
enum class RegLayoutKind : std::uint8_t {
  scalar,
  linear_vec,
  swizzled_smem,
  mma_accum,
  mma_row_vec,
  mma_col_vec,
  mma_packed_a,
};

struct TileReg {
  RegLayoutKind layout = RegLayoutKind::linear_vec;
  pce::Tile type{};
  std::vector<int> regs;  // %f for f32, %r for packed f16x2/bf16x2/b32
  int wm_tiles = 1;
  int wn_tiles = 1;
  SwizzleLayout smem{};
  int smem_ptr_r = -1;
  bool transposed = false;
};

struct WarpTiling {
  int warp_size = 32;
  int num_warps = 4;
  int warps_m = 2;
  int warps_n = 2;
  int warp_m = 64;
  int warp_n = 64;
  int wm_tiles = 4;
  int wn_tiles = 8;
};

struct SmemSlicePlan {
  std::size_t binding_idx = 0;
  const pce::Slice* slice = nullptr;
  SwizzleLayout layout{};
  bool in_prologue = false;
  bool keep_in_regs = false;  // True when small prologue tile (e.g. Q[D=64]) fits in registers.
};

// Output of deterministic O(N) planner: zero hardcoded hardware limits, driven by HardwareProfile.
struct LowerPlan {
  bool has_dot = false;
  bool use_split_m = false;
  bool use_cta_swizzle = false;
  bool use_chunked_epilogue = false;
  int warp_size = 32;
  int num_warps = 1;
  int stages = 1;
  int l2_group_m = 1;
  std::size_t vec_bytes = 16;
  std::size_t mma_m = 16;
  std::size_t mma_n = 8;
  std::size_t mma_k = 16;
  std::size_t bm = 1, bn = 1, bk = 1;
  std::size_t epilogue_chunk_rows = 16;
  WarpTiling wt{};
  ReduceLoopSpec reduce_spec{};
  std::vector<SmemSlicePlan> prologue_smem;
  std::vector<SmemSlicePlan> prefetch_slices;
  std::size_t persistent_smem_bytes = 0;
  std::size_t ring_smem_bytes = 0;
  std::size_t scratch_smem_offset = 0;
  std::size_t total_smem_bytes = 0;
};

LowerPlan build_plan(const ScheduledKernel& scheduled,
                     const common::HardwareProfile& hw,
                     DType storage);

}  // namespace tilefusion::host::detail::gpu
