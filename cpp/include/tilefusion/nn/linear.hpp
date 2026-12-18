#pragma once

#include <tilefusion/nn/module.hpp>

namespace tilefusion::nn {

struct Linear final : Module {
  Linear(Extent in, Extent out, Device device = Device::cpu(), bool with_bias = true)
      : weight(detail::weight(TensorShape::from({in, out}), in, device)) {
    if (with_bias) bias = detail::vec(out, 0, device);
  }

  Tensor operator()(const Tensor& x) const override { return linear(x, weight, bias); }
  std::vector<Tensor> parameters() const override {
    return bias ? std::vector{weight, *bias} : std::vector{weight};
  }

  Tensor weight;
  std::optional<Tensor> bias;
};

}  // namespace tilefusion::nn
