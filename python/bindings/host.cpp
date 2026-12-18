#include "bindings.hpp"
#include <nanobind/stl/string.h>
#include <tilefusion/host/execution.hpp>

import std;

namespace tilefusion::py {

namespace nb = nanobind;
using namespace nb::literals;

Device parse_device(const std::string& name) {
  if (name == "cpu") return Device::cpu();
  if (name == "cuda") return Device::cuda();
  throw nb::value_error("device must be cpu or cuda");
}

void bind_host(nb::module_& m) {
  nb::class_<Device>(m, "device")
      .def(nb::new_(&parse_device), "name"_a)
      .def("__str__", [](Device d) { return d.is_cpu() ? "cpu" : "cuda"; })
      .def("__repr__", [](Device d) { return d.is_cpu() ? "device('cpu')" : "device('cuda')"; })
      .def("__eq__", [](Device x, Device y) { return x == y; }, nb::is_operator());
  nb::implicitly_convertible<nb::str, Device>();

  nb::class_<host::Stream>(m, "Stream");

  using Profile = common::HardwareProfile;
  nb::class_<Profile>(m, "HardwareProfile")
      .def_ro("num_units", &Profile::num_units)
      .def_prop_ro("level", [](const Profile& p) { return p.level1 ? 1 : 0; })
      .def_prop_ro("launch_overhead_s", [](const Profile& p) { return p.effective_limits().launch_overhead_s; })
      .def_prop_ro("dot_flops_s", [](const Profile& p) { return p.effective_limits().dot_flops_s; })
      .def_prop_ro("mem_bw_bytes_s", [](const Profile& p) { return p.effective_limits().mem_bw_bytes_s; });

  using Runtime = host::HostRuntime;
  nb::class_<Runtime>(m, "HostRuntime")
      .def("available", &Runtime::available, "device"_a)
      .def("host_syncs", &Runtime::host_syncs)
      .def("create_stream", &Runtime::create_stream, "device"_a)
      .def("profile", &Runtime::profile, "device"_a)
      .def("calibrate", &Runtime::calibrate, "device"_a);
  m.attr("host") = nb::cast(&Runtime::instance(), nb::rv_policy::reference);
}

}  // namespace tilefusion::py
