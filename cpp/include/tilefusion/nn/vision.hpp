#pragma once

#include <tilefusion/nn/module.hpp>

namespace tilefusion::nn {

// Standard NCHW 2D convolution: input [B, in, H, W], weight [out, in/groups, kh, kw], optional [out] bias.
struct Conv2d final : Module {
  Conv2d(Extent in, Extent out, std::pair<Extent, Extent> kernel, frontend::Conv2d spec = {},
         bool use_bias = false, Device device = Device::cpu())
      : weight(make_weight(in, out, kernel.first, kernel.second, spec, device)),
        bias(use_bias ? std::optional<Tensor>(detail::vec(out, 0, device)) : std::nullopt),
        spec_(spec) {}

  Conv2d(Extent in, Extent out, Extent kernel, frontend::Conv2d spec = {},
         bool use_bias = false, Device device = Device::cpu())
      : Conv2d(in, out, {kernel, kernel}, spec, use_bias, device) {}

  Tensor operator()(const Tensor& x) const override { return conv2d(x, weight, spec_, bias); }
  std::vector<Tensor> parameters() const override {
    return bias ? std::vector<Tensor>{weight, *bias} : std::vector<Tensor>{weight};
  }

  Tensor weight;
  std::optional<Tensor> bias;

 private:
  frontend::Conv2d spec_;

  static Tensor make_weight(Extent in, Extent out, Extent kh, Extent kw, frontend::Conv2d spec,
                            Device device) {
    if (in <= 0 || out <= 0 || kh <= 0 || kw <= 0 || spec.groups <= 0 || in % spec.groups != 0 ||
        out % spec.groups != 0) {
      throw std::invalid_argument("Conv2d requires positive dims and groups dividing channels");
    }
    const Extent cin_g = in / spec.groups;
    return detail::weight(TensorShape::from({out, cin_g, kh, kw}), cin_g * kh * kw, device);
  }
};

struct AvgPool2d final : Module {
  explicit AvgPool2d(frontend::Pool2d spec) : spec_(spec) {}
  Tensor operator()(const Tensor& x) const override { return avg_pool2d(x, spec_); }
  std::vector<Tensor> parameters() const override { return {}; }

 private:
  frontend::Pool2d spec_;
};

struct MaxPool2d final : Module {
  explicit MaxPool2d(frontend::Pool2d spec) : spec_(spec) {}
  Tensor operator()(const Tensor& x) const override { return max_pool2d(x, spec_); }
  std::vector<Tensor> parameters() const override { return {}; }

 private:
  frontend::Pool2d spec_;
};

struct GlobalAvgPool2d final : Module {
  Tensor operator()(const Tensor& x) const override { return global_avg_pool2d(x); }
  std::vector<Tensor> parameters() const override { return {}; }
};

}  // namespace tilefusion::nn
