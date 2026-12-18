#pragma once

#include <tilefusion/tensor.hpp>

namespace tilefusion::nn {

// Parameters are shared training handles, including when copied into an optimizer.
// Two Tensor copies refer to the same leaf iff their id() values match.
[[nodiscard]] inline Tensor Parameter(TensorShape shape, std::span<const float> values,
                                      Device device = Device::cpu()) {
  return tensor(shape, values, device, true);
}

[[nodiscard]] inline Tensor Parameter(std::initializer_list<Extent> shape,
                                      std::span<const float> values,
                                      Device device = Device::cpu()) {
  return Parameter(TensorShape::from(shape), values, device);
}

namespace detail {

inline Tensor weight(TensorShape shape, Extent fan_in, Device device) {
  if (fan_in <= 0) throw std::invalid_argument("expected positive fan_in");
  std::vector<float> values(shape.numel());
  const float bound = 1.0f / std::sqrt(static_cast<float>(fan_in));
  std::uniform_real_distribution<float> uniform(-bound, bound);
  static thread_local std::mt19937 rng;
  for (auto& value : values) value = uniform(rng);
  return Parameter(shape, values, device);
}

inline Tensor vec(Extent width, float value, Device device) {
  const auto shape = TensorShape::from({width});
  return Parameter(shape, std::vector<float>(shape.numel(), value), device);
}

inline void append_unique(std::vector<Tensor>& dst, std::set<std::uintptr_t>& seen,
                          const Tensor& param) {
  if (seen.insert(param.id()).second) dst.push_back(param);
}

}  // namespace detail

// Deduplicate shared leaves while preserving first-seen registration order.
[[nodiscard]] inline std::vector<Tensor> deduplicate_parameters(std::span<const Tensor> params) {
  std::vector<Tensor> result;
  std::set<std::uintptr_t> seen;
  for (const auto& p : params) detail::append_unique(result, seen, p);
  return result;
}

struct Module {
  virtual ~Module() = default;
  virtual Tensor operator()(const Tensor& x) const = 0;
  [[nodiscard]] virtual std::vector<Tensor> parameters() const = 0;
};

}  // namespace tilefusion::nn
