#include "native.hpp"

namespace tilefusion::host::detail::cpu {
namespace {

class Backend final : public Compute {
  Profile info_ = base_profile();
  std::shared_ptr<ThreadPool> pool_ = std::make_shared<ThreadPool>(info_.num_units);

 public:
  Profile profile() const override { return info_; }
  Profile::EffectiveLimits calibrate() override { return measure(*this, *pool_); }

  Kernel compile_external(const ExternalOp& op) override {
    return compile_cpu_external(op, pool_);
  }

  Kernel compile(const ScheduledKernel& scheduled, DType storage) override {
    if (storage != DType::f32 && storage != DType::f16) {
      throw std::invalid_argument("CPU: expected f32 or f16 storage");
    }
    return compile_pce_kernel(scheduled, storage, pool_);
  }

  Kernel compile_batched(const BatchedKernelStep& batch, DType storage) override {
    if (storage != DType::f32 && storage != DType::f16) {
      throw std::invalid_argument("CPU: expected f32 or f16 storage");
    }
    struct Entry {
      Kernel fn;
      std::size_t arity;
    };
    std::vector<Entry> entries;
    entries.reserve(batch.items.size());
    for (const auto& item : batch.items) {
      ScheduledKernel sk = batch.proto;
      sk.shape = item.shape;
      entries.push_back({compile_pce_kernel(sk, storage, pool_),
                         item.inputs.size() + item.outputs.size()});
    }
    return [entries = std::move(entries)](Args args, void* stream) {
      std::size_t off = 0;
      for (const auto& e : entries) {
        e.fn(args.subspan(off, e.arity), stream);
        off += e.arity;
      }
    };
  }
};

}  // namespace
}  // namespace tilefusion::host::detail::cpu

namespace tilefusion::host::detail {

std::unique_ptr<Compute> make_cpu() { return std::make_unique<cpu::Backend>(); }

}  // namespace tilefusion::host::detail
