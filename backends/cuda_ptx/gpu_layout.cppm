export module tileir.backend.cuda_ptx.layout;

import std;
export import tileir.core;

export namespace tileir::cuda {

enum class LayoutKind : uint8_t {
  Scalar = 0,
  Blocked,
  Shared,
  Mma
};

enum class MmaRole : uint8_t {
  OperandA = 0,
  OperandB,
  AccumC
};

struct ScalarLayout {
  bool uniform = false;  // true if identical across all threads in CTA/warp
  constexpr bool operator==(const ScalarLayout&) const noexcept = default;
};

struct BlockedLayout {
  uint32_t threads_m = 1;
  uint32_t threads_n = 32;
  uint32_t vec_width = 1;
  uint32_t size_per_thread_m = 1;
  uint32_t size_per_thread_n = 1;
  uint32_t warps_m = 1;
  uint32_t warps_n = 1;
  constexpr bool operator==(const BlockedLayout&) const noexcept = default;
};

// Shared memory layout with optional XOR swizzle to eliminate 32-bank conflicts.
// Byte/element column swizzle: col_swz = col ^ (((row >> swizzle_shift) & ((1u << swizzle_bits) - 1u)) * swizzle_vec)
struct SharedLayout {
  uint32_t row_stride_elems = 1;
  uint32_t swizzle_vec = 8;     // elements per swizzle chunk (e.g., 16B / sizeof(elem))
  uint32_t swizzle_bits = 0;    // 0 = unswizzled, 3 = 8-way XOR swizzle (128B row)
  uint32_t swizzle_shift = 0;   // right-shift on row before mask
  uint32_t elem_bytes = 4;
  uint32_t pad_elems = 0;       // optional bank-skew padding if swizzle_bits == 0
  constexpr bool operator==(const SharedLayout&) const noexcept = default;

  constexpr uint32_t swizzled_col(uint32_t row, uint32_t col) const noexcept {
    if (swizzle_bits == 0 || swizzle_vec == 0) return col;
    const uint32_t mask = (1u << swizzle_bits) - 1u;
    const uint32_t bank_group = (row >> swizzle_shift) & mask;
    return col ^ (bank_group * swizzle_vec);
  }

  constexpr uint64_t offset_bytes(uint32_t row, uint32_t col) const noexcept {
    return static_cast<uint64_t>(row) * row_stride_elems * elem_bytes +
           static_cast<uint64_t>(swizzled_col(row, col)) * elem_bytes;
  }
};

struct MmaLayout {
  MmaRole role = MmaRole::AccumC;
  uint32_t mma_m = 16;
  uint32_t mma_n = 8;
  uint32_t mma_k = 16;
  uint32_t warps_m = 2;
  uint32_t warps_n = 2;
  DType dtype = DType::F32;
  constexpr bool operator==(const MmaLayout&) const noexcept = default;
};

using GpuLayout = std::variant<ScalarLayout, BlockedLayout, SharedLayout, MmaLayout>;

constexpr LayoutKind layout_kind(const GpuLayout& l) noexcept {
  return static_cast<LayoutKind>(l.index());
}

constexpr bool is_shared_layout(const GpuLayout& l) noexcept {
  return std::holds_alternative<SharedLayout>(l);
}

constexpr bool is_mma_layout(const GpuLayout& l) noexcept {
  return std::holds_alternative<MmaLayout>(l);
}

constexpr bool is_blocked_layout(const GpuLayout& l) noexcept {
  return std::holds_alternative<BlockedLayout>(l);
}

constexpr bool layouts_compatible(const GpuLayout& a, const GpuLayout& b) noexcept {
  return a == b;
}

// Compute a conflict-free XOR-swizzled SharedLayout for a 2D [rows, cols] tile.
constexpr SharedLayout make_swizzled_shared_layout(uint32_t cols, DType elem_dt) noexcept {
  const uint32_t eb = static_cast<uint32_t>(dtype_bytes(elem_dt));
  const uint32_t chunk_elems = std::max(1u, 16u / eb);  // 16B cp.async / ldmatrix granularity
  const uint32_t row_bytes = cols * eb;
  SharedLayout sl;
  sl.elem_bytes = eb;
  sl.swizzle_vec = chunk_elems;
  if (row_bytes >= 128 && (row_bytes % 128 == 0)) {
    sl.row_stride_elems = cols;
    sl.swizzle_bits = 3;   // 8 chunks * 16B = 128B full bank cycle
    sl.swizzle_shift = 0;
  } else if (row_bytes >= 64 && (row_bytes % 64 == 0)) {
    sl.row_stride_elems = cols;
    sl.swizzle_bits = 2;   // 4 chunks * 16B = 64B
    sl.swizzle_shift = 0;
  } else if (row_bytes >= 32 && (row_bytes % 32 == 0)) {
    sl.row_stride_elems = cols;
    sl.swizzle_bits = 1;
    sl.swizzle_shift = 0;
  } else {
    // Small row: skew pad by 16B (or 4 elems) to avoid column bank conflicts
    sl.pad_elems = (eb == 4) ? 4u : 8u;
    sl.row_stride_elems = cols + sl.pad_elems;
    sl.swizzle_bits = 0;
  }
  return sl;
}

// Map lane id (0..31) + accumulator register index (0..3) to (row, col) within 16x8 MMA C tile.
constexpr std::pair<uint32_t, uint32_t> mma_16x8_c_coord(uint32_t lane, uint32_t reg_idx) noexcept {
  const uint32_t group_id = lane >> 2;          // 0..7
  const uint32_t tid_in_group = lane & 3u;      // 0..3
  const uint32_t row = group_id + ((reg_idx >= 2) ? 8u : 0u);
  const uint32_t col = tid_in_group * 2u + (reg_idx & 1u);
  return {row, col};
}

// Build a clean BlockedLayout for a 2D [M, N] tile over `num_warps` warps.
constexpr BlockedLayout make_blocked_layout(uint32_t M, uint32_t N,
                                            uint32_t num_warps, uint32_t vec_width) noexcept {
  BlockedLayout bl;
  const uint32_t total_threads = std::max(32u, num_warps * 32u);
  bl.vec_width = std::max(1u, vec_width);
  const uint32_t eff_cols = std::max(1u, (N + bl.vec_width - 1) / bl.vec_width);
  uint32_t tn = 1;
  while (tn * 2 <= eff_cols && tn * 2 <= total_threads) tn *= 2;
  uint32_t tm = std::max(1u, total_threads / tn);
  bl.threads_n = tn;
  bl.threads_m = std::min(tm, std::max(1u, M));
  bl.size_per_thread_n = std::max(1u, (N + tn - 1) / tn);
  bl.size_per_thread_m = std::max(1u, (M + bl.threads_m - 1) / bl.threads_m);
  bl.warps_n = std::max(1u, (tn + 31) / 32);
  bl.warps_m = std::max(1u, num_warps / bl.warps_n);
  return bl;
}

inline std::string dump_layout(const GpuLayout& l) {
  return std::visit([](const auto& x) -> std::string {
    using T = std::decay_t<decltype(x)>;
    if constexpr (std::is_same_v<T, ScalarLayout>) {
      return x.uniform ? "scalar<uniform>" : "scalar<thread>";
    } else if constexpr (std::is_same_v<T, BlockedLayout>) {
      return std::format("blocked<thr=[{},{}], vec={}, spt=[{},{}]>",
                         x.threads_m, x.threads_n, x.vec_width,
                         x.size_per_thread_m, x.size_per_thread_n);
    } else if constexpr (std::is_same_v<T, SharedLayout>) {
      return std::format("shared<stride={}, swz=({},v={},sh={}), pad={}>",
                         x.row_stride_elems, x.swizzle_bits, x.swizzle_vec,
                         x.swizzle_shift, x.pad_elems);
    } else {
      const char* r = (x.role == MmaRole::OperandA) ? "A"
                      : (x.role == MmaRole::OperandB) ? "B" : "C";
      return std::format("mma<{}:{}x{}x{}, warps=[{},{}], {}>",
                         r, x.mma_m, x.mma_n, x.mma_k,
                         x.warps_m, x.warps_n, dtype_name(x.dtype));
    }
  }, l);
}

}  // namespace tileir::cuda
