module;
#include <tilefusion/host/execution.hpp>

module tilefusion.api;
import std;
import :state;

namespace tilefusion::api {
namespace {

Tensor unary(const Tensor& x, auto&& emit) {
  const auto& cx = Access::cell(x);
  auto r = Record::for_ops({cx.get()});
  const auto id = emit(r->tape, r->bind(cx));
  return Access::wrap(r->make_result(id, x.requires_grad()));
}

Tensor binary(const Tensor& x, const Tensor& y, auto&& emit) {
  const auto& cx = Access::cell(x);
  const auto& cy = Access::cell(y);
  auto r = Record::for_ops({cx.get(), cy.get()});
  const auto id = emit(r->tape, r->bind(cx), r->bind(cy));
  return Access::wrap(r->make_result(id, x.requires_grad() || y.requires_grad()));
}

}  // namespace

Tensor add(const Tensor& x, const Tensor& y) {
  return binary(x, y, [](auto& t, ValueId a, ValueId b) { return t.add(a, b); });
}

Tensor sub(const Tensor& x, const Tensor& y) {
  return binary(x, y, [](auto& t, ValueId a, ValueId b) { return t.sub(a, b); });
}

Tensor mul(const Tensor& x, const Tensor& y) {
  return binary(x, y, [](auto& t, ValueId a, ValueId b) { return t.mul(a, b); });
}

Tensor matmul(const Tensor& a, const Tensor& b) {
  return binary(a, b, [](auto& t, ValueId x, ValueId y) { return t.matmul(x, y); });
}

Tensor mse_loss(const Tensor& x, const Tensor& y) {
  return binary(x, y, [](auto& t, ValueId a, ValueId b) { return t.mse(a, b); });
}

Tensor swiglu(const Tensor& x, const Tensor& y) {
  return binary(x, y, [](auto& t, ValueId a, ValueId b) { return t.swiglu(a, b); });
}

Tensor sum(const Tensor& x) {
  return unary(x, [](auto& t, ValueId a) { return t.sum(a); });
}

Tensor transpose(const Tensor& x) {
  return unary(x, [](auto& t, ValueId a) { return t.transpose(a); });
}

Tensor transpose(const Tensor& x, std::int64_t dim0, std::int64_t dim1) {
  return unary(x, [dim0, dim1](auto& t, ValueId a) { return t.transpose(a, dim0, dim1); });
}

Tensor permute(const Tensor& x, std::vector<std::size_t> order) {
  const auto spec = PermuteParams::from(order);
  return unary(x, [spec](auto& t, ValueId a) { return t.permute(a, spec); });
}

Tensor relu(const Tensor& x) {
  return unary(x, [](auto& t, ValueId a) { return t.relu(a); });
}

Tensor silu(const Tensor& x) {
  return unary(x, [](auto& t, ValueId a) { return t.silu(a); });
}

Tensor gelu(const Tensor& x) {
  return unary(x, [](auto& t, ValueId a) { return t.gelu(a); });
}

Tensor softmax(const Tensor& x) {
  return unary(x, [](auto& t, ValueId a) { return t.softmax(a); });
}

Tensor scale(const Tensor& x, float factor) {
  return unary(x, [factor](auto& t, ValueId a) { return t.scale(a, factor); });
}

}  // namespace tilefusion::api
