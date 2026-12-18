#pragma once

// Experimental C++23 training API. No API or ABI stability guarantee.
#include <tilefusion/nn.hpp>
#include <tilefusion/optim.hpp>

namespace tilefusion {

// Trace once using the example shapes. Only run() performs a training step.
[[nodiscard]] inline api::Compiled compile(const std::vector<Tensor>& inputs,
                                           const api::Compiled::Function& fn, bool cuda_graph = true) {
  api::Compiled step(cuda_graph);
  step.trace(inputs, fn);
  return step;
}

}  // namespace tilefusion
