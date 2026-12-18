module;
#include <tilefusion/host/execution.hpp>

module tilefusion.api;
import std;
import :state;

namespace tilefusion::api {
namespace {

const Cell* raw(const std::optional<Tensor>& x) { return x ? Access::cell(*x).get() : nullptr; }
CellPtr opt(const std::optional<Tensor>& x) { return x ? Access::cell(*x) : nullptr; }
bool wants_grad(const std::optional<Tensor>& x) { return x && x->requires_grad(); }

}  // namespace

Tensor conv2d(const Tensor& x, const Tensor& w, frontend::Conv2d spec, std::optional<Tensor> bias) {
  auto r = Record::for_ops({Access::cell(x).get(), Access::cell(w).get(), raw(bias)});
  const auto id = r->tape.conv2d(r->bind(Access::cell(x)), r->bind(Access::cell(w)), spec,
                                 r->maybe(opt(bias)));
  return Access::wrap(r->make_result(id, x.requires_grad() || w.requires_grad() || wants_grad(bias)));
}

Tensor avg_pool2d(const Tensor& x, frontend::Pool2d spec) {
  auto r = Record::for_ops({Access::cell(x).get()});
  const auto id = r->tape.avg_pool2d(r->bind(Access::cell(x)), spec);
  return Access::wrap(r->make_result(id, x.requires_grad()));
}

Tensor max_pool2d(const Tensor& x, frontend::Pool2d spec) {
  auto r = Record::for_ops({Access::cell(x).get()});
  const auto id = r->tape.max_pool2d(r->bind(Access::cell(x)), spec);
  return Access::wrap(r->make_result(id, x.requires_grad()));
}

Tensor global_avg_pool2d(const Tensor& x) {
  auto r = Record::for_ops({Access::cell(x).get()});
  const auto id = r->tape.global_avg_pool2d(r->bind(Access::cell(x)));
  return Access::wrap(r->make_result(id, x.requires_grad()));
}

}  // namespace tilefusion::api
