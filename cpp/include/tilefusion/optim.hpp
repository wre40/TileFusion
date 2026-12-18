#pragma once

#include <tilefusion/tensor.hpp>

namespace tilefusion::optim {

inline api::Group group(std::vector<Tensor> params, float lr) {
  if (params.empty()) throw std::invalid_argument("optimizer requires parameters");
  auto rate = frontend::Tensor::from_1d(std::array{lr}, params.front().device());
  return {std::move(params), Tensor(std::move(rate))};
}

[[nodiscard]] inline api::Optimizer SGD(std::vector<Tensor> params, float lr) {
  return api::Optimizer({group(std::move(params), lr)});
}

[[nodiscard]] inline api::Optimizer AdamW(std::vector<Tensor> params, float lr = 1e-3f,
                                          AdamWOptions options = {}) {
  return api::Optimizer({group(std::move(params), lr)}, options);
}

}  // namespace tilefusion::optim
