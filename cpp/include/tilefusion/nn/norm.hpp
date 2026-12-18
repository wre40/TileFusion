#pragma once

#include <tilefusion/nn/module.hpp>

namespace tilefusion::nn {

struct RMSNorm final : Module {
  explicit RMSNorm(Extent width, Device device = Device::cpu(), double eps = 1e-5)
      : weight(detail::vec(width, 1, device)), eps_(eps) {}

  Tensor operator()(const Tensor& x) const override { return norm(x, false, weight, {}, eps_); }
  std::vector<Tensor> parameters() const override { return {weight}; }

  Tensor weight;

 private:
  double eps_;
};

struct LayerNorm final : Module {
  explicit LayerNorm(Extent width, Device device = Device::cpu(), double eps = 1e-5)
      : weight(detail::vec(width, 1, device)), bias(detail::vec(width, 0, device)), eps_(eps) {}

  Tensor operator()(const Tensor& x) const override { return norm(x, true, weight, bias, eps_); }
  std::vector<Tensor> parameters() const override { return {weight, bias}; }

  Tensor weight;
  Tensor bias;

 private:
  double eps_;
};

struct GroupNorm final : Module {
  GroupNorm(Extent groups, Extent channels, Device device = Device::cpu(), double eps = 1e-5)
      : weight(detail::vec(channels, 1, device)),
        bias(detail::vec(channels, 0, device)),
        groups_(groups),
        eps_(eps) {
    if (groups <= 0 || channels <= 0 || channels % groups)
      throw std::invalid_argument("GroupNorm requires positive groups dividing channels");
  }

  Tensor operator()(const Tensor& x) const override {
    return group_norm(x, groups_, weight, bias, eps_);
  }
  std::vector<Tensor> parameters() const override { return {weight, bias}; }

  Tensor weight;
  Tensor bias;

 private:
  Extent groups_;
  double eps_;
};

}  // namespace tilefusion::nn
