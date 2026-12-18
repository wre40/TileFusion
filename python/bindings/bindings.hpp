#pragma once

#include <stdio.h>
#include <nanobind/nanobind.h>
#include <tilefusion/common/types.hpp>

#include <string>

namespace tilefusion::py {

Device parse_device(const std::string& name);

void bind_host(nanobind::module_& m);
void bind_tensor(nanobind::module_& m);
void bind_ops_nn(nanobind::module_& m);
void bind_ops_vision(nanobind::module_& m);
void bind_ops_math(nanobind::module_& m);
void bind_optim(nanobind::module_& m);
void bind_compile(nanobind::module_& m);

}  // namespace tilefusion::py
