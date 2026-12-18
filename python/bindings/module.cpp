#include "bindings.hpp"

NB_MODULE(_tilefusion, m) {
  tilefusion::py::bind_host(m);
  tilefusion::py::bind_tensor(m);
  tilefusion::py::bind_ops_nn(m);
  tilefusion::py::bind_ops_vision(m);
  tilefusion::py::bind_ops_math(m);
  tilefusion::py::bind_optim(m);
  tilefusion::py::bind_compile(m);
}
