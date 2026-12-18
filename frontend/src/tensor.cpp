module;
#include <tilefusion/host/execution.hpp>

module tilefusion.frontend;
import std;
import tilefusion.plan;

namespace tilefusion::frontend {
namespace {

std::size_t byte_size(const TensorShape& shape, DType dtype) {
  const auto n = shape.numel();
  const auto width = dtype_byte_width(dtype);
  if (n > std::numeric_limits<std::size_t>::max() / width)
    throw std::overflow_error("tensor byte size overflow");
  return n * width;
}

}  // namespace

Tensor::Tensor(TensorShape shape, host::Storage storage, DType dtype)
    : shape_(shape), storage_(std::move(storage)), dtype_(dtype) {
  if (dtype != DType::f32 && dtype != DType::i32)
    throw std::invalid_argument("frontend tensor supports f32 or i32");
  for (auto d : shape_.dims()) {
    if (d <= 0) throw std::invalid_argument("expected positive tensor extents");
  }
  if (byte_size(shape_, dtype_) != storage_.size())
    throw std::invalid_argument("storage does not match tensor shape");
}

Tensor Tensor::from(TensorShape shape, std::span<const float> values, Device device) {
  if (values.size() != shape.numel()) throw std::invalid_argument("wrong element count");
  auto storage = host::HostRuntime::instance().allocate(Device::cpu(), values.size_bytes());
  std::memcpy(storage.data(), values.data(), values.size_bytes());
  Tensor result(shape, std::move(storage), DType::f32);
  return device.is_cpu() ? result : result.copy(device);
}

Tensor Tensor::from_1d(std::span<const float> values, Device device) {
  if (!std::in_range<Extent>(values.size())) throw std::overflow_error("vector length");
  return from(TensorShape::from({static_cast<Extent>(values.size())}), values, device);
}

Tensor Tensor::scalar(float value, Device device) {
  return from(TensorShape::scalar(), std::span<const float>(&value, 1), device);
}

Tensor Tensor::from_i32(TensorShape shape, std::span<const std::int32_t> values, Device device) {
  if (values.size() != shape.numel()) throw std::invalid_argument("wrong element count");
  auto storage = host::HostRuntime::instance().allocate(Device::cpu(), values.size_bytes());
  std::memcpy(storage.data(), values.data(), values.size_bytes());
  Tensor result(shape, std::move(storage), DType::i32);
  return device.is_cpu() ? result : result.copy(device);
}

Tensor Tensor::from_i32_1d(std::span<const std::int32_t> values, Device device) {
  if (!std::in_range<Extent>(values.size())) throw std::overflow_error("vector length");
  return from_i32(TensorShape::from({static_cast<Extent>(values.size())}), values, device);
}

Tensor Tensor::flatten() const {
  return view(TensorShape::from({static_cast<Extent>(numel())}));
}

Tensor Tensor::view(TensorShape shape, std::size_t offset) const {
  const auto count = shape.numel();
  if (offset > numel() || count > numel() - offset) throw std::out_of_range("view out of bounds");
  const auto width = dtype_byte_width(dtype_);
  return {shape, storage_.view(offset * width, count * width), dtype_};
}

Tensor Tensor::copy(Device dst, host::Stream stream) const {
  auto result = *this;
  result.storage_ = host::HostRuntime::instance().copy_async(storage_, dst, std::move(stream));
  return result;
}

float Tensor::item() const {
  if (dtype_ != DType::f32) throw std::invalid_argument("item() requires f32 tensor");
  if (numel() != 1) throw std::invalid_argument("item() requires single-element tensor");
  return host::HostRuntime::instance().item(storage_);
}

std::vector<float> Tensor::values() const {
  if (dtype_ != DType::f32) throw std::invalid_argument("values() requires f32 tensor");
  auto storage = host::HostRuntime::instance().cpu(storage_);
  auto* p = static_cast<const float*>(storage.data());
  return {p, p + numel()};
}

std::vector<std::int32_t> Tensor::int_values() const {
  if (dtype_ != DType::i32) throw std::invalid_argument("int_values() requires i32 tensor");
  auto storage = host::HostRuntime::instance().cpu(storage_);
  auto* p = static_cast<const std::int32_t*>(storage.data());
  return {p, p + numel()};
}

}  // namespace tilefusion::frontend
