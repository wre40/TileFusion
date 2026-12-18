module;
#include <tilefusion/host/execution.hpp>

module tilefusion.api;
import std;
import :state;

namespace tilefusion::api {
namespace {

TensorShape resolve_view_shape(std::size_t numel, std::span<const Extent> dims) {
  if (dims.size() > TensorShape::kMaxRank)
    throw std::invalid_argument("view rank exceeds maximum supported rank (8)");
  std::array<Extent, TensorShape::kMaxRank> out{};
  std::optional<std::size_t> infer;
  std::size_t known = 1;
  for (std::size_t i = 0; i < dims.size(); ++i) {
    if (dims[i] == -1) {
      if (infer) throw std::invalid_argument("view allows at most one inferred (-1) dimension");
      infer = i;
    } else if (dims[i] <= 0) {
      throw std::invalid_argument("view dimensions must be positive (or -1 to infer)");
    } else {
      out[i] = dims[i];
      known *= static_cast<std::size_t>(dims[i]);
    }
  }
  if (infer) {
    if (numel % known != 0) throw std::invalid_argument("view changes element count");
    out[*infer] = static_cast<Extent>(numel / known);
  } else if (known != numel) {
    throw std::invalid_argument("view changes element count");
  }
  return TensorShape::from(std::span<const Extent>(out.data(), dims.size()));
}

}  // namespace

Tensor::Tensor(Value data, bool grad) {
  if (grad && !is_floating(data.dtype()))
    throw std::invalid_argument("only floating-point tensors can require grad");
  Spec spec{data.shape(), data.storage().device(), data.dtype(), grad};
  cell_ = std::make_shared<Cell>(spec, std::move(data));
}

Value Tensor::data() const {
  if (Record::current_trace()) throw std::logic_error("cannot read tensor data while tracing");
  return Record::snapshot(*cell_);
}

std::vector<Extent> Tensor::shape() const { return cell_->spec.shape.to_vector(); }

DType Tensor::dtype() const { return cell_->spec.dtype; }
bool Tensor::requires_grad() const { return cell_->spec.grad; }
Device Tensor::device() const { return cell_->spec.device; }
std::uintptr_t Tensor::id() const noexcept { return reinterpret_cast<std::uintptr_t>(cell_.get()); }
Tensor Tensor::detach() const { return Tensor(data()); }
Tensor Tensor::copy(Device d, host::Stream stream) const { return Tensor(data().copy(d, stream)); }

Tensor Tensor::view(std::vector<Extent> shape) const {
  const auto target = resolve_view_shape(cell_->spec.shape.numel(), shape);
  if (Record::current_trace() || requires_grad() ||
      std::holds_alternative<EagerNode>(cell_->source)) {
    auto r = Record::for_ops({cell_.get()});
    return Tensor(r->make_result(r->tape.reshape(r->bind(cell_), target), requires_grad()));
  }
  return Tensor(data().view(target));
}

Tensor Tensor::permute(std::vector<std::size_t> order) const {
  return api::permute(*this, std::move(order));
}

Tensor Tensor::transpose(std::int64_t dim0, std::int64_t dim1) const {
  return api::transpose(*this, dim0, dim1);
}

std::optional<Tensor> Tensor::grad() const {
  if (auto* t = Record::current_trace()) {
    auto it = t->grads.find(cell_.get());
    if (it == t->grads.end()) return {};
    return Tensor(t->make_result(it->second, false));
  }
  if (std::holds_alternative<TraceNode>(cell_->source))
    throw std::logic_error("symbol escaped its trace");
  if (cell_->gradient) return Tensor(*cell_->gradient);
  return {};
}

void Tensor::zero_grad() const {
  if (auto* t = Record::current_trace()) t->grads.erase(cell_.get());
  else cell_->gradient.reset();
}

}  // namespace tilefusion::api
