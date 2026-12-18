#pragma once

#include <algorithm>
#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace tilefusion {

using Extent = std::int64_t;

// Compact value-semantic N-D tensor shape (rank 0..8, stack-allocated, trivially copyable).
// Rank 0 represents a 0-D scalar with numel() == 1.
struct TensorShape {
  static constexpr std::size_t kMaxRank = 8;

  std::array<Extent, kMaxRank> dims_{};
  std::uint8_t rank_ = 0;

  constexpr TensorShape() noexcept = default;

  static TensorShape from(std::span<const Extent> d) {
    if (d.size() > kMaxRank)
      throw std::invalid_argument("tensor rank exceeds maximum supported rank (8)");
    TensorShape s;
    s.rank_ = static_cast<std::uint8_t>(d.size());
    std::size_t prod = 1;
    for (std::size_t i = 0; i < d.size(); ++i) {
      if (d[i] < 0) throw std::invalid_argument("tensor dimensions must be non-negative");
      s.dims_[i] = d[i];
      if (d[i] == 0) {
        prod = 0;
      } else if (prod > 0) {
        const auto dim = static_cast<std::size_t>(d[i]);
        if (prod > std::numeric_limits<std::size_t>::max() / dim)
          throw std::overflow_error("tensor element count overflow");
        prod *= dim;
      }
    }
    return s;
  }

  static TensorShape from(std::initializer_list<Extent> d) {
    return from(std::span<const Extent>(d.begin(), d.size()));
  }

  static constexpr TensorShape scalar() noexcept { return {}; }

  [[nodiscard]] constexpr std::size_t rank() const noexcept { return rank_; }
  [[nodiscard]] constexpr bool empty() const noexcept { return rank_ == 0; }
  [[nodiscard]] constexpr std::span<const Extent> dims() const noexcept {
    return {dims_.data(), rank_};
  }
  [[nodiscard]] constexpr Extent operator[](std::size_t i) const noexcept { return dims_[i]; }
  [[nodiscard]] constexpr Extent back() const noexcept { return dims_[rank_ - 1]; }

  [[nodiscard]] constexpr std::size_t numel() const noexcept {
    std::size_t n = 1;
    for (std::size_t i = 0; i < rank_; ++i) n *= static_cast<std::size_t>(dims_[i]);
    return n;
  }

  [[nodiscard]] std::vector<Extent> to_vector() const {
    return {dims_.begin(), dims_.begin() + rank_};
  }

  [[nodiscard]] std::string format() const {
    std::string out = "[";
    for (std::size_t i = 0; i < rank_; ++i) {
      if (i) out += ", ";
      out += std::to_string(dims_[i]);
    }
    out += "]";
    return out;
  }

  auto operator<=>(const TensorShape&) const = default;
};

[[nodiscard]] inline std::size_t normalize_axis(std::int64_t axis, std::size_t rank) {
  const auto r = static_cast<std::int64_t>(rank);
  const auto norm = axis < 0 ? axis + r : axis;
  if (norm < 0 || norm >= r) throw std::out_of_range("axis out of range");
  return static_cast<std::size_t>(norm);
}

[[nodiscard]] inline TensorShape broadcast_shape(const TensorShape& a, const TensorShape& b) {
  const std::size_t out_rank = std::max(a.rank(), b.rank());
  std::array<Extent, TensorShape::kMaxRank> out{};
  for (std::size_t i = 0; i < out_rank; ++i) {
    const Extent da = i < out_rank - a.rank() ? 1 : a[i - (out_rank - a.rank())];
    const Extent db = i < out_rank - b.rank() ? 1 : b[i - (out_rank - b.rank())];
    if (da != db && da != 1 && db != 1)
      throw std::invalid_argument("incompatible broadcast shapes " + a.format() + " and " + b.format());
    out[i] = std::max(da, db);
  }
  return TensorShape::from(std::span<const Extent>(out.data(), out_rank));
}

}  // namespace tilefusion
