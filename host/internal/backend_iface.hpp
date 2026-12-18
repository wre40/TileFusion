#pragma once

#include <tilefusion/common/hardware_profile.hpp>
#include <tilefusion/common/types.hpp>

import std;
import tilefusion.plan;

namespace tilefusion::host::detail {

using Handle = std::shared_ptr<void>;
using Args = std::span<void* const>;
using Kernel = std::function<void(Args, void* stream)>;
using Profile = common::HardwareProfile;

struct ExternalOp {
  Op op;
  DType dtype;
  std::vector<std::pair<std::size_t, std::size_t>> input_shapes;
  std::pair<std::size_t, std::size_t> output_shape;
  OpParams params;
};

struct Compute {
  virtual ~Compute() = default;
  virtual Profile profile() const = 0;
  virtual Profile::EffectiveLimits calibrate() = 0;
  // Arguments are borrowed for launch: operands in SSA order, then all results.
  virtual Kernel compile(const ScheduledKernel&, DType storage) = 0;
  virtual Kernel compile_batched(const BatchedKernelStep&, DType) {
    throw std::invalid_argument("unsupported batched kernel on this backend");
  }
  virtual Kernel compile_external(const ExternalOp&) {
    throw std::invalid_argument("unsupported external op on this backend");
  }
};

struct CaptureCost {
  double capture_ms, instantiate_ms;
};

// Host memory and synchronous execution do not depend on a device driver.
struct Accelerator : Compute {
  virtual Handle allocate(std::size_t bytes) = 0;
  virtual Handle pinned(std::size_t bytes) = 0;
  virtual Handle stream() = 0;
  virtual std::size_t free_bytes() = 0;
  virtual Handle create_event(bool timed) = 0;
  virtual void mark(void* event, void* stream) = 0;
  virtual double elapsed_ms(void* from, void* until) = 0;
  Handle record(void* stream, bool timed = false) {
    auto event = create_event(timed);
    mark(event.get(), stream);
    return event;
  }
  virtual bool ready(void* event) = 0;
  virtual void wait(void* stream, void* event) = 0;
  virtual void synchronize(void* stream) = 0;
  enum class Copy { upload, download, device };
  virtual void copy(Copy, void* dst, const void* src, std::size_t bytes, void* stream) = 0;
  virtual Handle capture(void* stream, const std::function<void()>& enqueue,
                         CaptureCost* cost = nullptr) = 0;
  virtual void replay(void* graph, void* stream) = 0;
};

std::unique_ptr<Compute> make_cpu();
std::unique_ptr<Accelerator> make_cuda();

}  // namespace tilefusion::host::detail
