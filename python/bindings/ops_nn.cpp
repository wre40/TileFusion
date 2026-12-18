#include "bindings.hpp"
#include <nanobind/stl/optional.h>
#include <tilefusion/host/execution.hpp>

import std;
import tilefusion.api;

namespace tilefusion::py {

namespace nb = nanobind;
using namespace nb::literals;
using api::Tensor;

void bind_ops_nn(nb::module_& m) {
  m.def("linear", &api::linear, "x"_a, "w"_a, "bias"_a = nb::none());
  m.def("rms_norm", [](const Tensor& x, std::optional<Tensor> weight, double eps) {
    return api::norm(x, false, weight, {}, eps);
  }, "x"_a, "weight"_a = nb::none(), "eps"_a = 1e-5);
  m.def("layer_norm", [](const Tensor& x, std::optional<Tensor> weight,
                         std::optional<Tensor> bias, double eps) {
    return api::norm(x, true, weight, bias, eps);
  }, "x"_a, "weight"_a = nb::none(), "bias"_a = nb::none(), "eps"_a = 1e-5);
  m.def("group_norm", &api::group_norm, "x"_a, "groups"_a,
        "weight"_a = nb::none(), "bias"_a = nb::none(), "eps"_a = 1e-5);
  m.def("rope", &api::rope, "x"_a, "cos"_a, "sin"_a);
  m.def("scaled_dot_product_attention", [](const Tensor& q, const Tensor& k, const Tensor& v,
                                           std::optional<Tensor> mask, bool causal,
                                           std::optional<double> scale) {
    return api::attention(q, k, v, causal, mask, scale);
  }, "q"_a, "k"_a, "v"_a, "attn_mask"_a = nb::none(), "is_causal"_a = false,
     "scale"_a = nb::none());
  m.def("multi_head_attention", &api::multi_head_attention, "q"_a, "k"_a, "v"_a,
        "num_heads"_a, "is_causal"_a = false,
        "cos"_a = nb::none(), "sin"_a = nb::none(), "scale"_a = nb::none());
  m.def("embedding", &api::embedding, "weight"_a, "indices"_a);
  m.def("cross_entropy_loss", &api::cross_entropy_loss, "logits"_a, "targets"_a);
  m.def("log_softmax", &api::log_softmax, "x"_a);
  m.def("argmax_rows", &api::argmax_rows, "x"_a);
}

}  // namespace tilefusion::py
