#pragma once

#include <tilefusion/host/execution.hpp>

import std;
import tilefusion.api;

namespace tilefusion {

using api::Tensor;
using api::add;
using api::argmax_rows;
using api::attention;
using api::avg_pool2d;
using api::checkpoint;
using api::clip_grad_norm_;
using api::conv2d;
using api::cross_entropy_loss;
using api::embedding;
using api::gelu;
using api::global_avg_pool2d;
using api::gradients;
using api::group_norm;
using api::linear;
using api::log_softmax;
using api::matmul;
using api::max_pool2d;
using api::mse_loss;
using api::mul;
using api::multi_head_attention;
using api::norm;
using api::permute;
using api::relu;
using api::rope;
using api::scale;
using api::silu;
using api::softmax;
using api::sub;
using api::sum;
using api::swiglu;
using api::transpose;

[[nodiscard]] inline Tensor tensor(TensorShape shape, std::span<const float> values,
                                   Device device = Device::cpu(), bool requires_grad = false) {
  return Tensor(frontend::Tensor::from(shape, values, device), requires_grad);
}

[[nodiscard]] inline Tensor tensor(std::initializer_list<Extent> shape, std::span<const float> values,
                                   Device device = Device::cpu(), bool requires_grad = false) {
  return tensor(TensorShape::from(shape), values, device, requires_grad);
}

[[nodiscard]] inline Tensor tensor(std::span<const float> values, Device device = Device::cpu(),
                                   bool requires_grad = false) {
  return Tensor(frontend::Tensor::from_1d(values, device), requires_grad);
}

[[nodiscard]] inline Tensor scalar(float value, Device device = Device::cpu(),
                                   bool requires_grad = false) {
  return Tensor(frontend::Tensor::scalar(value, device), requires_grad);
}

[[nodiscard]] inline Tensor tensor_i32(TensorShape shape, std::span<const std::int32_t> values,
                                       Device device = Device::cpu()) {
  return Tensor(frontend::Tensor::from_i32(shape, values, device), false);
}

[[nodiscard]] inline Tensor tensor_i32(std::initializer_list<Extent> shape,
                                       std::span<const std::int32_t> values,
                                       Device device = Device::cpu()) {
  return tensor_i32(TensorShape::from(shape), values, device);
}

[[nodiscard]] inline Tensor tensor_i32(std::span<const std::int32_t> values,
                                       Device device = Device::cpu()) {
  return Tensor(frontend::Tensor::from_i32_1d(values, device), false);
}

}  // namespace tilefusion
