#include "bindings.hpp"
#include <nanobind/stl/function.h>
#include <nanobind/stl/vector.h>
#include <tilefusion/host/execution.hpp>

import std;
import tilefusion.api;

namespace tilefusion::py {

namespace nb = nanobind;
using namespace nb::literals;

void bind_ops_math(nb::module_& m) {
  m.def("matmul", &api::matmul, "a"_a, "b"_a);
  m.def("permute", &api::permute, "x"_a, "order"_a);
  m.def("transpose",
        static_cast<api::Tensor (*)(const api::Tensor&, std::int64_t, std::int64_t)>(&api::transpose),
        "x"_a, "dim0"_a, "dim1"_a);
  m.def("mse_loss", &api::mse_loss, "x"_a, "y"_a);
  m.def("relu", &api::relu, "x"_a);
  m.def("silu", &api::silu, "x"_a);
  m.def("gelu", &api::gelu, "x"_a);
  m.def("softmax", &api::softmax, "x"_a);
  m.def("swiglu", &api::swiglu, "x"_a, "y"_a);
  m.def("clip_grad_norm_", &api::clip_grad_norm_, "params"_a, "max_norm"_a);
  m.def("gradients", &api::gradients, "loss"_a, "inputs"_a);
  m.def("checkpoint", &api::checkpoint, "fn"_a, "x"_a);
}

}  // namespace tilefusion::py
