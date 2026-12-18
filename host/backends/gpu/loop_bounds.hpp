#pragma once

#include <cstddef>
#include <optional>

namespace tilefusion::host::detail::gpu {

// Describes target-independent reduction loop bounds:
// - Optional split_k partitioning across CTA z-blocks.
// - Optional interior/diagonal split when a causal upper bound is present:
//   [k_start, k_diag) has all causal predicates unconditionally true (skip mask ops!),
//   [k_diag, k_end) executes the masked diagonal/boundary iterations.
struct ReduceLoopSpec {
  std::size_t k_total = 0;
  std::size_t bk = 1;
  std::size_t split_k = 1;
  bool has_lower = false;
  std::size_t lower_coord = 0;
  std::size_t lower_offset = 0;
  bool has_upper = false;
  std::size_t upper_coord = 0;
  std::size_t upper_offset = 0;
  bool can_split_interior = false;  // True when upper bound is triangular (e.g. causal attention).
};

// Pure arithmetic helper: compute per-split_k K-slice count (in units of bk).
[[nodiscard]] constexpr std::size_t split_k_chunk(std::size_t k_total, std::size_t bk,
                                                  std::size_t split_k) noexcept {
  if (split_k <= 1 || bk == 0) return k_total;
  const std::size_t k_tiles = (k_total + bk - 1) / bk;
  const std::size_t tiles_per_split = (k_tiles + split_k - 1) / split_k;
  return tiles_per_split * bk;
}

}  // namespace tilefusion::host::detail::gpu
