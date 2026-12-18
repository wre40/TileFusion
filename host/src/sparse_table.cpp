#include <tilefusion/host/sparse_table.hpp>

import std;

namespace tilefusion::host {
namespace {

using Id = std::int64_t;
using Ids = std::span<const Id>;

std::size_t product(std::size_t a, std::size_t b) {
  if (b && a > std::numeric_limits<std::size_t>::max() / b)
    throw std::length_error("sparse shape overflow");
  return a * b;
}

Id wrap(Id id, Id slots) {
  const Id r = id % slots;
  return r < 0 ? r + slots : r;
}

// Both direct and n-gram lookup emit one index at a time; do not materialize
// the full [batch, length, heads] intermediate.
class Dedup {
 public:
  Dedup(std::size_t count, Id slots, Id hot) : hot_(hot) {
    if (slots <= 0 || hot < 0 || hot > slots || !std::in_range<std::int32_t>(hot))
      throw std::invalid_argument("invalid sparse slot or hot-prefix size");
    if (!std::in_range<std::int32_t>(count)) throw std::length_error("inverse map exceeds i32");
    plan.inverse_map.reserve(count);
    if (hot) {
      plan.hot_indices.reserve(count);
      plan.is_hot.reserve(count);
    }
  }

  void add(Id id) {
    if (hot_) {
      plan.is_hot.push_back(id < hot_);
      plan.hot_indices.push_back(id < hot_ ? static_cast<std::int32_t>(id) : 0);
      if (id < hot_) {
        ++plan.num_hot;
        plan.inverse_map.push_back(0);
        return;
      }
      id -= hot_;
    }
    auto [pos, inserted] = positions_.try_emplace(id, plan.unique_ids.size());
    if (inserted) plan.unique_ids.push_back(id);
    plan.inverse_map.push_back(pos->second);
  }

  DedupPlan plan;

 private:
  Id hot_;
  std::unordered_map<Id, std::int32_t> positions_;
};

// Convert through memcpy: a packed row need not be aligned for a float.
float load(const std::byte* p, DType type) {
  if (type == DType::f32) {
    float value;
    std::memcpy(&value, p, sizeof(value));
    return value;
  }
  std::uint16_t bits;
  std::memcpy(&bits, p, sizeof(bits));
  if (type == DType::f16) return std::bit_cast<_Float16>(bits);
  return std::bit_cast<float>(std::uint32_t{bits} << 16);
}

void store(std::byte* p, float value, DType type,
           std::optional<std::uint16_t> noise = std::nullopt) {
  if (type == DType::f32) {
    std::memcpy(p, &value, sizeof(value));
    return;
  }
  std::uint16_t bits;
  if (type == DType::f16) {
    bits = std::bit_cast<std::uint16_t>(static_cast<_Float16>(value));
  } else {
    auto raw = std::bit_cast<std::uint32_t>(value);
    if (std::isfinite(value)) {
      raw += noise.value_or(0x7fffu + ((raw >> 16) & 1u));  // nearest even by default
      if (noise && (raw & 0x7fffffff) >= 0x7f800000) raw = (raw & 0x80000000) | 0x7f7f0000;
    } else if (std::isnan(value)) {
      raw |= 0x00400000;
    }
    bits = static_cast<std::uint16_t>(raw >> 16);
  }
  std::memcpy(p, &bits, sizeof(bits));
}

// Independent of row order and of how a batch was split for accumulation.
std::uint16_t rounding_noise(std::uint64_t seed, std::uint64_t step, Id row, std::size_t col) {
  auto h = seed ^ (step * 0x9e3779b97f4a7c15ULL);
  h ^= row * 0xbf58476d1ce4e5b9ULL;
  h ^= col * 0x94d049bb133111ebULL;
  h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
  return static_cast<std::uint16_t>((h ^ (h >> 27)) >> 16);
}

struct Moment {
  std::vector<std::byte> data;
  float scale = 0;

  void unpack(std::span<float> dst, DType type) const {
    const auto stride = dtype_byte_width(type);
    for (std::size_t i = 0; i < dst.size(); ++i) {
      dst[i] = type == DType::i8 ? std::bit_cast<std::int8_t>(data[i]) * scale
                                 : load(data.data() + i * stride, type);
    }
  }

  void pack(std::span<const float> src, DType type) {
    if (type == DType::i8) {
      float peak = 0;
      for (float x : src) peak = std::max(peak, std::abs(x));
      scale = std::max(peak / 127, 1e-12f);
      for (std::size_t i = 0; i < src.size(); ++i) {
        const auto q = std::clamp(std::lround(src[i] / scale), -127L, 127L);
        data[i] = static_cast<std::byte>(static_cast<std::int8_t>(q));
      }
    } else {
      for (std::size_t i = 0; i < src.size(); ++i)
        store(data.data() + i * dtype_byte_width(type), src[i], type);
    }
  }
};

struct History {
  std::uint64_t last_step = 0;
  Moment m, v;
};

}  // namespace

DedupPlan dedup_indices(Ids ids, Id slots, Id hot_rows) {
  Dedup result(ids.size(), slots, hot_rows);
  for (Id id : ids) result.add(wrap(id, slots));
  return std::move(result.plan);
}

DedupPlan host_hash_dedup(Ids tokens, std::size_t length, Ids lut,
                          std::span<const NGramHead> heads, Id slots,
                          Ids documents, Ids history, Id hot_rows) {
  if (!length || tokens.size() % length || lut.empty() || heads.empty() ||
      (!documents.empty() && documents.size() != tokens.size()))
    throw std::invalid_argument("invalid n-gram input shape");
  Dedup result(product(tokens.size(), heads.size()), slots, hot_rows);
  std::size_t past = 0;
  for (const auto& h : heads) {
    if (h.multipliers.empty() || h.buckets <= 0 || h.offset < 0 || h.offset > slots - h.buckets)
      throw std::invalid_argument("invalid n-gram head");
    past = std::max(past, h.multipliers.size() - 1);
  }
  if (!history.empty() && history.size() != product(tokens.size() / length, past))
    throw std::invalid_argument("invalid n-gram history shape");

  std::vector<Id> compressed;
  compressed.reserve(tokens.size());
  for (Id token : tokens) compressed.push_back(lut[wrap(token, lut.size())]);
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    const auto t = i % length;
    const Id doc = documents.empty() ? 0 : documents[i];
    for (const auto& head : heads) {
      // Unsigned arithmetic defines two's-complement wrap on hash overflow.
      auto hash = static_cast<std::uint64_t>(head.bias);
      for (std::size_t k = 0; k < head.multipliers.size(); ++k) {
        std::uint64_t token = 0;
        if (doc >= 0) {
          if (k <= t) {
            if (documents.empty() || documents[i - k] == doc) token = compressed[i - k];
          } else if (!history.empty()) {
            token = history[(i / length + 1) * past - (k - t)];
          }
        }
        hash ^= (token + 1) * head.multipliers[k];
      }
      result.add(head.offset + wrap(std::bit_cast<Id>(hash), head.buckets));
    }
  }
  return std::move(result.plan);
}

struct HostSparseTable::State {
  Id slots;
  std::size_t width, stride;
  DType dtype;
  SparseHostOptimConfig optimizer;
  std::vector<std::byte> weights;
  std::unordered_map<Id, History> history;
  std::unordered_map<Id, std::size_t> positions;
  SparseGradients pending;
  std::uint64_t last_step = 0;

  std::byte* row(Id id) { return weights.data() + (id % slots) * width * stride; }
};

HostSparseTable::HostSparseTable(Id slots, std::size_t width, std::span<const float> initial,
                                 DType dtype, SparseHostOptimConfig cfg) {
  if (slots <= 0 || width == 0 ||
      (dtype != DType::f32 && dtype != DType::f16 && dtype != DType::bf16))
    throw std::invalid_argument("invalid sparse table shape or storage type");
  if ((cfg.kind != SparseOptimKind::adamw && cfg.kind != SparseOptimKind::adagrad) ||
      (cfg.state_dtype != DType::f32 && cfg.state_dtype != DType::bf16 &&
       cfg.state_dtype != DType::i8) ||
      !(cfg.lr >= 0 && std::isfinite(cfg.lr) && cfg.eps > 0 && std::isfinite(cfg.eps) &&
        cfg.weight_decay >= 0 && std::isfinite(cfg.weight_decay) &&
        cfg.beta1 >= 0 && cfg.beta1 < 1 && cfg.beta2 >= 0 && cfg.beta2 < 1))
    throw std::invalid_argument("invalid sparse optimizer configuration");
  const auto count = product(slots, width);
  if (!initial.empty() && initial.size() != count)
    throw std::invalid_argument("sparse initial weights shape mismatch");
  const auto stride = dtype_byte_width(dtype);
  state_ = std::make_unique<State>(slots, width, stride, dtype, cfg);
  state_->weights.resize(product(count, stride));
  std::uint64_t rng = 0x9e3779b97f4a7c15ULL;
  for (std::size_t i = 0; i < count; ++i) {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    const float x = initial.empty() ? (float(rng >> 40) / 16777216.f - 0.5f) * 0.04f : initial[i];
    store(state_->weights.data() + i * stride, x, dtype);
  }
}

HostSparseTable::~HostSparseTable() = default;
Id HostSparseTable::num_slots() const noexcept { return state_->slots; }
std::size_t HostSparseTable::row_bytes() const noexcept { return state_->width * state_->stride; }
DType HostSparseTable::dtype() const noexcept { return state_->dtype; }
std::span<const std::byte> HostSparseTable::weights() const noexcept { return state_->weights; }

void HostSparseTable::gather_rows_raw(Ids ids, std::span<std::byte> dst) const {
  const auto bytes = row_bytes();
  if (dst.size() != product(ids.size(), bytes))
    throw std::invalid_argument("sparse gather byte size mismatch");
  for (Id id : ids) {
    if (id < 0) std::memset(dst.data(), 0, bytes);
    else std::memcpy(dst.data(), state_->row(id), bytes);
    dst = dst.subspan(bytes);
  }
}

void HostSparseTable::gather_rows(Ids ids, std::span<float> dst) const {
  if (dtype() == DType::f32) return gather_rows_raw(ids, std::as_writable_bytes(dst));
  if (dst.size() != product(ids.size(), state_->width))
    throw std::invalid_argument("sparse gather shape mismatch");
  for (Id id : ids) {
    const auto* row = id < 0 ? nullptr : state_->row(id);
    for (std::size_t j = 0; j < state_->width; ++j)
      dst[j] = row ? load(row + j * state_->stride, dtype()) : 0;
    dst = dst.subspan(state_->width);
  }
}

SparseBatch HostSparseTable::prefetch(const DedupPlan& plan, PinnedStagingRing& ring,
                                      Stream stream) const {
  const auto ids = std::as_bytes(std::span(plan.unique_ids));
  const auto inverse = std::as_bytes(std::span(plan.inverse_map));
  const auto rows = product(plan.unique_ids.size(), row_bytes());
  const auto max = std::numeric_limits<std::size_t>::max();
  if (ids.size() > max - inverse.size() || ids.size() + inverse.size() > max - rows)
    throw std::length_error("sparse transfer size overflow");
  const auto metadata = ids.size() + inverse.size();
  auto pack = [&](std::span<std::byte> dst) {
    std::ranges::copy(ids, dst.begin());
    std::ranges::copy(inverse, dst.begin() + ids.size());
    gather_rows_raw(plan.unique_ids, dst.subspan(metadata));
  };
  auto packet = ring.stage(metadata + rows, pack, std::move(stream));
  return {packet.view(0, ids.size()), packet.view(ids.size(), inverse.size()),
          packet.view(metadata, rows)};
}

void HostSparseTable::accumulate(Ids ids, std::span<const float> gradients) {
  auto& s = *state_;
  if (gradients.size() != product(ids.size(), s.width))
    throw std::invalid_argument("sparse gradient shape mismatch");
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (ids[i] < 0) continue;
    const auto id = ids[i] % s.slots;
    auto [pos, inserted] = s.positions.try_emplace(id, s.pending.values.size());
    if (inserted) {
      s.pending.ids.push_back(id);
      s.pending.values.resize(product(s.pending.ids.size(), s.width));
    }
    for (std::size_t j = 0; j < s.width; ++j)
      s.pending.values[pos->second + j] += gradients[i * s.width + j];
  }
}

SparseGradients HostSparseTable::pop_pending_sparse_grads(Id row_offset) {
  if (row_offset < 0 || row_offset > std::numeric_limits<Id>::max() - (num_slots() - 1))
    throw std::invalid_argument("invalid sparse row offset");
  for (auto& id : state_->pending.ids) id += row_offset;
  state_->positions.clear();
  return std::exchange(state_->pending, {});
}

std::size_t HostSparseTable::step_accumulated(std::uint64_t step) {
  auto& s = *state_;
  const auto count = s.pending.ids.size();
  if (!count) return 0;
  if (step <= s.last_step) throw std::invalid_argument("sparse steps must increase");
  const auto& cfg = s.optimizer;
  const bool adam = cfg.kind == SparseOptimKind::adamw;
  const auto bytes = product(s.width, dtype_byte_width(cfg.state_dtype));
  std::vector<float> m(adam ? s.width : 0), v(s.width);
  // Allocate first, before updating any weights. Untouched rows need no state.
  for (Id id : s.pending.ids) {
    auto& row = s.history[id];
    if (adam) row.m.data.resize(bytes);
    row.v.data.resize(bytes);
  }
  const double bc1 = adam ? 1 - std::pow(cfg.beta1, step) : 1;
  const double bc2 = adam ? 1 - std::pow(cfg.beta2, step) : 1;
  for (std::size_t i = 0; i < count; ++i) {
    const Id id = s.pending.ids[i];
    auto& row = s.history.at(id);
    auto* dst = s.row(id);
    row.v.unpack(v, cfg.state_dtype);
    if (adam) row.m.unpack(m, cfg.state_dtype);
    // Apply skipped decay lazily. Bias correction uses the global step.
    const auto gap = step - row.last_step;
    const double decay = std::pow(1 - cfg.lr * cfg.weight_decay, gap);
    const double b1 = adam ? std::pow(cfg.beta1, gap) : 0;
    const double b2 = adam ? std::pow(cfg.beta2, gap) : 1;
    for (std::size_t j = 0; j < s.width; ++j) {
      const double g = s.pending.values[i * s.width + j];
      if (adam) m[j] = b1 * m[j] + (1 - cfg.beta1) * g;
      v[j] = b2 * v[j] + (adam ? 1 - cfg.beta2 : 1) * g * g;
      const double update = (adam ? m[j] : g) / bc1 / (std::sqrt(v[j] / bc2) + cfg.eps);
      const double weight = load(dst, s.dtype) * decay - cfg.lr * update;
      std::optional<std::uint16_t> noise;
      if (cfg.stochastic_rounding) noise = rounding_noise(cfg.seed, step, id, j);
      store(dst, weight, s.dtype, noise);
      dst += s.stride;
    }
    if (adam) row.m.pack(m, cfg.state_dtype);
    row.v.pack(v, cfg.state_dtype);
    row.last_step = step;
  }
  s.last_step = step;
  s.positions.clear();
  s.pending.ids.clear();
  s.pending.values.clear();
  return count;
}

}  // namespace tilefusion::host
