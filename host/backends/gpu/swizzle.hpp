#pragma once

#include <cstddef>
#include <cstdint>

namespace tilefusion::host::detail::gpu {

// Target-independent XOR-swizzled on-chip memory (NVIDIA SMEM / AMD LDS) tile geometry.
// Parameterized by vector chunk width (bytes) rather than hardcoded ISA constants.
struct SwizzleLayout {
  std::size_t rows = 0;
  std::size_t cols = 0;
  std::size_t elem_bytes = 2;
  std::size_t vec_bytes = 16;
  int stages = 1;
  std::size_t base_offset = 0;

  [[nodiscard]] constexpr std::size_t row_bytes() const noexcept { return cols * elem_bytes; }
  [[nodiscard]] constexpr std::size_t stage_bytes() const noexcept { return rows * row_bytes(); }
  [[nodiscard]] constexpr std::size_t total_bytes() const noexcept {
    return stage_bytes() * static_cast<std::size_t>(stages);
  }
  [[nodiscard]] constexpr std::size_t chunks_per_row() const noexcept {
    return vec_bytes ? (row_bytes() / vec_bytes) : 0;
  }

  // Bank-conflict-free XOR mask over vector chunks per row (power-of-two mask in [0..7]).
  [[nodiscard]] constexpr std::size_t swizzle_mask() const noexcept {
    const std::size_t chunks = chunks_per_row();
    if (chunks >= 8) return 7;
    if (chunks >= 4) return 3;
    if (chunks >= 2) return 1;
    return 0;
  }
};

}  // namespace tilefusion::host::detail::gpu
