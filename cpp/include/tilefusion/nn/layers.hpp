#pragma once

#include <tilefusion/nn/module.hpp>
#include <tilefusion/nn/norm.hpp>
#include <tilefusion/nn/vision.hpp>

namespace tilefusion::nn {

class Sequential final : public Module {
 public:
  template <std::derived_from<Module>... Layers>
  explicit Sequential(Layers... layers) {
    (layers_.push_back(std::make_unique<Layers>(std::move(layers))), ...);
  }

  Tensor operator()(const Tensor& input) const override {
    auto x = input;
    for (const auto& layer : layers_) x = (*layer)(x);
    return x;
  }

  std::vector<Tensor> parameters() const override {
    std::vector<Tensor> result;
    std::set<std::uintptr_t> seen;
    for (const auto& layer : layers_) {
      for (const auto& param : layer->parameters()) detail::append_unique(result, seen, param);
    }
    return result;
  }

 private:
  std::vector<std::unique_ptr<Module>> layers_;
};

}  // namespace tilefusion::nn
