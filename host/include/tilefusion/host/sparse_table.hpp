#pragma once

#include <tilefusion/host/staging_ring.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace tilefusion::host {

struct DedupPlan {
  std::vector<std::int64_t> unique_ids;
  std::vector<std::int32_t> inverse_map;
  // Present only for a hot prefix. Cold IDs are relative to its end.
  std::vector<std::int32_t> hot_indices;
  std::vector<std::uint8_t> is_hot;
  std::size_t num_hot = 0;
};

[[nodiscard]] DedupPlan dedup_indices(std::span<const std::int64_t> ids,
                                      std::int64_t slots, std::int64_t hot_rows = 0);

struct NGramHead {
  std::span<const std::int64_t> multipliers;  // current token first
  std::int64_t bias, buckets, offset;
};

// Tokens and optional document IDs are [batch, length]. History contains
// the last max_order - 1 compressed tokens of each preceding sequence.
[[nodiscard]] DedupPlan host_hash_dedup(
    std::span<const std::int64_t> tokens, std::size_t length,
    std::span<const std::int64_t> lut, std::span<const NGramHead> heads,
    std::int64_t slots, std::span<const std::int64_t> documents = {},
    std::span<const std::int64_t> history = {}, std::int64_t hot_rows = 0);

enum class SparseOptimKind { adamw, adagrad };

struct SparseHostOptimConfig {
  SparseOptimKind kind = SparseOptimKind::adamw;
  DType state_dtype = DType::f32;  // f32, bf16 or per-row scaled i8
  double lr = 1e-3, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, weight_decay = 0;
  bool stochastic_rounding = false;  // bf16 weights only
  std::uint64_t seed = 0x9E3779B97F4A7C15ULL;
};

struct SparseGradients {
  std::vector<std::int64_t> ids;
  std::vector<float> values;
};

// Three views of a single transfer. Hot-prefix metadata stays with the plan.
struct SparseBatch {
  Storage unique_ids, inverse_map, rows;
};

// Pageable host storage. Callers serialize updates with reads of the table;
// gathered copies are independent of subsequent updates.
class HostSparseTable {
 public:
  HostSparseTable(std::int64_t slots, std::size_t width,
                  std::span<const float> initial = {}, DType dtype = DType::f32,
                  SparseHostOptimConfig optimizer = {});
  ~HostSparseTable();

  [[nodiscard]] std::int64_t num_slots() const noexcept;
  [[nodiscard]] std::size_t row_bytes() const noexcept;
  [[nodiscard]] DType dtype() const noexcept;
  [[nodiscard]] std::span<const std::byte> weights() const noexcept;

  // Negative IDs are padding here; nonnegative IDs wrap around the table.
  void gather_rows(std::span<const std::int64_t> ids, std::span<float> dst) const;
  void gather_rows_raw(std::span<const std::int64_t> ids, std::span<std::byte> dst) const;
  [[nodiscard]] SparseBatch prefetch(const DedupPlan& plan, PinnedStagingRing& ring,
                                     Stream stream = {}) const;

  void accumulate(std::span<const std::int64_t> ids, std::span<const float> gradients);
  [[nodiscard]] SparseGradients pop_pending_sparse_grads(std::int64_t row_offset = 0);
  std::size_t step_accumulated(std::uint64_t step);

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace tilefusion::host
