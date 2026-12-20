#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#define TILEIR_STATIC
#include "tileir_c.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace tileir_py {

[[noreturn]] inline void throw_last_error(const char* ctx) {
  const char* msg = tir_last_error();
  std::string full = std::string(ctx) + ": " + (msg && *msg ? msg : "unknown error");
  throw std::runtime_error(full);
}

inline std::string take_c_str(char* p) {
  if (!p) return {};
  std::string s(p);
  tir_free_str(p);
  return s;
}

inline nb::object make_numpy_view(void* ptr, const std::vector<size_t>& shape, int32_t dtype,
                                  nb::handle owner) {
  if (!ptr) throw std::runtime_error("TileIR: null tensor buffer pointer");
  switch (dtype) {
    case 0: {
      nb::ndarray<nb::numpy, float> arr(static_cast<float*>(ptr), shape.size(), shape.data(), owner);
      return nb::cast(arr);
    }
    case 1:
    case 7: {
      nb::ndarray<nb::numpy, int32_t> arr(static_cast<int32_t*>(ptr), shape.size(), shape.data(),
                                          owner);
      return nb::cast(arr);
    }
    case 2:
    case 3:
    case 5: {
      nb::ndarray<nb::numpy, uint16_t> arr(static_cast<uint16_t*>(ptr), shape.size(), shape.data(),
                                           owner);
      return nb::cast(arr);
    }
    case 4: {
      nb::ndarray<nb::numpy, int64_t> arr(static_cast<int64_t*>(ptr), shape.size(), shape.data(),
                                          owner);
      return nb::cast(arr);
    }
    case 6: {
      nb::ndarray<nb::numpy, uint8_t> arr(static_cast<uint8_t*>(ptr), shape.size(), shape.data(),
                                          owner);
      return nb::cast(arr);
    }
    default:
      throw std::runtime_error("TileIR: unsupported dtype for numpy view");
  }
}

struct PyKernel {
  TirKernel* h = nullptr;
  explicit PyKernel(const std::string& name = "kernel") : h(tir_kernel_create(name.c_str())) {
    if (!h) throw_last_error("tir_kernel_create");
  }
  explicit PyKernel(TirKernel* ptr) : h(ptr) {}
  ~PyKernel() { if (h) tir_kernel_destroy(h); }
  PyKernel(const PyKernel&) = delete;
  PyKernel& operator=(const PyKernel&) = delete;
};

struct PyGraph {
  TirGraph* h = nullptr;
  PyGraph() : h(tir_graph_create()) {
    if (!h) throw_last_error("tir_graph_create");
  }
  ~PyGraph() { if (h) tir_graph_destroy(h); }
  PyGraph(const PyGraph&) = delete;
  PyGraph& operator=(const PyGraph&) = delete;
};

void bind_ir(nb::module_& m);
void bind_graph(nb::module_& m);
void bind_autograd(nb::module_& m);

}  // namespace tileir_py
