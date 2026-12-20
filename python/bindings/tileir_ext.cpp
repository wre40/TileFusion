#include "bind_common.h"

NB_MODULE(_core, m) {
  m.doc() = "TileIR native C++23 module compiler, ops, and autograd extension (nanobind)";
#ifdef Py_GIL_DISABLED
  m.attr("FREE_THREADED") = true;
#else
  m.attr("FREE_THREADED") = false;
#endif
#ifdef Py_LIMITED_API
  m.attr("LIMITED_API") = static_cast<uint32_t>(Py_LIMITED_API);
#else
  m.attr("LIMITED_API") = 0u;
#endif
  tileir_py::bind_ir(m);
  tileir_py::bind_graph(m);
  tileir_py::bind_autograd(m);
}
