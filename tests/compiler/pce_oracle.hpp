#pragma once

import std;
import tilefusion.pce;

namespace tilefusion::pce {

// Inputs follow the kernel signature and use contiguous row-major storage.
using Input = std::span<const float>;
using Dimensions = std::map<std::string, std::size_t>;
using Outputs = std::vector<std::vector<float>>;
Outputs run_oracle(const Kernel& kernel, const Dimensions& dims, std::span<const Input> inputs);

}  // namespace tilefusion::pce
