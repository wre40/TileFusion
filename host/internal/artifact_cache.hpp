#pragma once

#include "internal/runtime.hpp"

namespace tilefusion::host::detail {

// Builtin lowering is deterministic for an op, concrete shape, storage and schedule.
using Artifact = std::shared_ptr<const Kernel>;
Artifact artifact(Device device, const CompiledPlan& plan, const PlanStep& step);

}  // namespace tilefusion::host::detail
