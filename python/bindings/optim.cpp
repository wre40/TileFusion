#include "bindings.hpp"
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>
#include <tilefusion/host/execution.hpp>

import std;
import tilefusion.api;

namespace tilefusion::py {

namespace nb = nanobind;
using namespace nb::literals;

void bind_optim(nb::module_& m) {
  nb::class_<api::Group>(m, "Group")
      .def(nb::init<std::vector<api::Tensor>, api::Tensor>(), "params"_a, "lr"_a)
      .def_ro("params", &api::Group::params)
      .def_ro("lr", &api::Group::lr);
  nb::class_<AdamWOptions>(m, "AdamWOptions")
      .def(nb::init<double, double, double, double>(), "beta1"_a, "beta2"_a, "eps"_a,
           "weight_decay"_a);
  nb::class_<api::Optimizer>(m, "Optimizer")
      .def(nb::init<std::vector<api::Group>, std::optional<AdamWOptions>>(),
           "groups"_a, "options"_a = nb::none())
      .def("groups", &api::Optimizer::groups)
      .def_prop_ro("lr", &api::Optimizer::lr)
      .def("zero_grad", &api::Optimizer::zero_grad)
      .def("step", &api::Optimizer::step, "lr"_a = nb::none());
}

}  // namespace tilefusion::py
