#include "bindings.hpp"
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <tilefusion/host/execution.hpp>

import std;
import tilefusion.api;

namespace tilefusion::py {
namespace {

namespace nb = nanobind;
using namespace nb::literals;
using api::Tensor;

std::pair<Extent, Extent> parse_pair(const nb::object& obj) {
  if (nb::isinstance<nb::int_>(obj)) {
    const auto v = nb::cast<Extent>(obj);
    return {v, v};
  }
  return nb::cast<std::pair<Extent, Extent>>(obj);
}

}  // namespace

void bind_ops_vision(nb::module_& m) {
  m.def("conv2d", [](const Tensor& x, const Tensor& w, std::optional<Tensor> bias,
                     Extent stride, Extent padding, Extent groups) {
    return api::conv2d(x, w, frontend::Conv2d{stride, padding, groups}, bias);
  }, "x"_a, "w"_a, "bias"_a = nb::none(), "stride"_a = 1, "padding"_a = 0, "groups"_a = 1);

  m.def("avg_pool2d", [](const Tensor& x, nb::object kernel_size,
                         std::optional<Extent> stride, Extent padding) {
    const auto [kh, kw] = parse_pair(kernel_size);
    return api::avg_pool2d(x, frontend::Pool2d{kh, kw, stride.value_or(kh), padding});
  }, "x"_a, "kernel_size"_a, "stride"_a = nb::none(), "padding"_a = 0);

  m.def("max_pool2d", [](const Tensor& x, nb::object kernel_size,
                         std::optional<Extent> stride, Extent padding) {
    const auto [kh, kw] = parse_pair(kernel_size);
    return api::max_pool2d(x, frontend::Pool2d{kh, kw, stride.value_or(kh), padding});
  }, "x"_a, "kernel_size"_a, "stride"_a = nb::none(), "padding"_a = 0);

  m.def("global_avg_pool2d", &api::global_avg_pool2d, "x"_a);
}

}  // namespace tilefusion::py
