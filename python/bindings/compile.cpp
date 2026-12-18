#include "bindings.hpp"
#include <nanobind/stl/array.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <tilefusion/host/execution.hpp>

import std;
import tilefusion.api;

namespace tilefusion::py {

namespace nb = nanobind;
using namespace nb::literals;

void bind_compile(nb::module_& m) {
  nb::class_<host::RunStats>(m, "RunStats")
      .def_ro("captures", &host::RunStats::captures)
      .def_ro("replays", &host::RunStats::replays)
      .def_ro("frames", &host::RunStats::frames);
  nb::class_<frontend::IRDump>(m, "IRDump").def_ro("graph", &frontend::IRDump::graph);
  nb::class_<api::Compiled>(m, "Compiled")
      .def(nb::init<bool>(), "cuda_graph"_a = true)
      .def("trace", &api::Compiled::trace, "inputs"_a, "fn"_a)
      .def("run", &api::Compiled::run, "inputs"_a)
      .def("compile_count", &api::Compiled::compile_count)
      .def("stats", &api::Compiled::stats)
      .def("last_ir_dump", &api::Compiled::last_ir_dump, nb::rv_policy::copy)
      .def("reserve_results", &api::Compiled::reserve_results, "n"_a);
}

}  // namespace tilefusion::py
