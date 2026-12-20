module tileir.runtime.backend;

import std;

namespace tileir {
namespace {

struct ParallelDispatchCtx {
  const ICompiledKernel* kernel;
  void** bufs;
  const float* scalars;
  uint8_t* scratch_base;
  uint64_t scratch_stride;
};

void dispatch_kernel_range(void* raw_ctx, uint32_t worker_id, uint32_t begin, uint32_t end) {
  const auto* c = static_cast<const ParallelDispatchCtx*>(raw_ctx);
  void* worker_scratch = c->scratch_base
                             ? static_cast<void*>(c->scratch_base + worker_id * c->scratch_stride)
                             : nullptr;
  c->kernel->invoke_range(c->bufs, c->scalars, worker_scratch, begin, end);
}

// Default backend-owned program implementation built on IBackend's device memory & launch hooks.
class DefaultBackendProgram final : public IProgram {
 public:
  DefaultBackendProgram(IBackend& backend, const CompiledGraph& cg, uint32_t io_slots)
      : backend_(backend),
        mp_(cg.memory_plan),
        io_slots_(std::max(1u, io_slots)) {
    state_dev_ = static_cast<uint8_t*>(backend_.alloc_device(mp_.state_slab_bytes, 64));
    temp_dev_ = static_cast<uint8_t*>(backend_.alloc_device(mp_.temp_arena_bytes, 64));
    input_dev_ = static_cast<uint8_t*>(backend_.alloc_device(mp_.input_slot_bytes * io_slots_, 64));
    output_dev_ = static_cast<uint8_t*>(backend_.alloc_device(mp_.output_slot_bytes * io_slots_, 64));
  }

  ~DefaultBackendProgram() override {
    backend_.sync();
    backend_.free_device(state_dev_, 64);
    backend_.free_device(temp_dev_, 64);
    backend_.free_device(input_dev_, 64);
    backend_.free_device(output_dev_, 64);
  }

  Result<uint64_t> build(const CompiledGraph& cg) {
    uint64_t max_scratch = cg.max_local_scratch_bytes;
    launches_.reserve(cg.launches.size());
    for (const auto& l : cg.launches) {
      auto compiled = backend_.compile(l.ir);
      if (!compiled) return std::unexpected(compiled.error());

      max_scratch = std::max(max_scratch, (*compiled)->local_scratch_bytes());
      PreparedLaunch pl;
      pl.kernel = std::move(*compiled);
      pl.uniform_ids = l.uniform_ids;
      pl.slot_ptrs.resize(io_slots_);
      for (uint32_t s = 0; s < io_slots_; ++s) {
        pl.slot_ptrs[s].reserve(l.arg_refs.size());
        for (const BufferRef& ref : l.arg_refs) {
          pl.slot_ptrs[s].push_back(resolve_ref(ref, s));
        }
      }
      launches_.push_back(std::move(pl));
    }
    return max_scratch;
  }

  Result<void> write_input(uint32_t slot, uint64_t offset,
                           const void* host_src, uint64_t bytes) override {
    if (bytes == 0) return {};
    const uint32_t s = slot % io_slots_;
    return backend_.copy_h2d(input_dev_ + s * mp_.input_slot_bytes + offset, host_src, bytes);
  }

  Result<void> read_output(uint32_t slot, uint64_t offset,
                           void* host_dst, uint64_t bytes) const override {
    if (bytes == 0) return {};
    const uint32_t s = slot % io_slots_;
    return backend_.copy_d2h(host_dst, output_dev_ + s * mp_.output_slot_bytes + offset, bytes);
  }

  Result<void> write_state(uint64_t offset, const void* host_src, uint64_t bytes) override {
    if (bytes == 0) return {};
    return backend_.copy_h2d(state_dev_ + offset, host_src, bytes);
  }

  Result<void> read_state(uint64_t offset, void* host_dst, uint64_t bytes) const override {
    if (bytes == 0) return {};
    backend_.sync();
    return backend_.copy_d2h(host_dst, state_dev_ + offset, bytes);
  }

  void execute(uint32_t slot, std::span<const float> uniforms) override {
    const uint32_t s = slot % io_slots_;
    std::array<float, 64> local_scalars{};
    for (auto& pl : launches_) {
      const float* sp = nullptr;
      if (!pl.uniform_ids.empty()) {
        const size_t n = std::min(pl.uniform_ids.size(), local_scalars.size());
        for (size_t i = 0; i < n; ++i) {
          int32_t uid = pl.uniform_ids[i];
          local_scalars[i] = (uid >= 0 && static_cast<size_t>(uid) < uniforms.size())
                                 ? uniforms[uid]
                                 : 0.0f;
        }
        sp = local_scalars.data();
      }
      backend_.launch(*pl.kernel, pl.slot_ptrs[s].data(), sp);
    }
  }

  void sync() const override { backend_.sync(); }

 private:
  void* resolve_ref(const BufferRef& ref, uint32_t slot) const noexcept {
    switch (ref.kind) {
      case TensorKind::Input:
        return input_dev_ + slot * mp_.input_slot_bytes + ref.offset_bytes;
      case TensorKind::Output:
        return output_dev_ + slot * mp_.output_slot_bytes + ref.offset_bytes;
      case TensorKind::State:
        return state_dev_ + ref.offset_bytes;
      case TensorKind::Temp:
        return temp_dev_ + ref.offset_bytes;
    }
    return nullptr;
  }

  struct PreparedLaunch {
    std::unique_ptr<ICompiledKernel> kernel;
    std::vector<int32_t> uniform_ids;
    std::vector<std::vector<void*>> slot_ptrs;
  };

  IBackend& backend_;
  MemoryPlan mp_;
  uint32_t io_slots_ = 2;

  uint8_t* state_dev_ = nullptr;
  uint8_t* temp_dev_ = nullptr;
  uint8_t* input_dev_ = nullptr;
  uint8_t* output_dev_ = nullptr;
  std::vector<PreparedLaunch> launches_;
};

}  // namespace

IBackend::~IBackend() {
  if (cpu_scratch_) ::operator delete(cpu_scratch_, std::align_val_t{64});
}

void IBackend::ensure_cpu_scratch(uint64_t per_worker_bytes) {
  const uint64_t stride = align_up(per_worker_bytes, 64);
  if (stride == 0) return;
  auto& pool = default_thread_pool();
  const uint32_t threads = std::max(1u, std::min(pool.num_threads(), resolve_num_threads(profile())));
  if (stride <= cpu_scratch_stride_ && threads <= cpu_scratch_threads_ && cpu_scratch_ != nullptr) {
    return;
  }
  if (cpu_scratch_) ::operator delete(cpu_scratch_, std::align_val_t{64});
  cpu_scratch_stride_ = std::max(stride, cpu_scratch_stride_);
  cpu_scratch_threads_ = std::max(threads, cpu_scratch_threads_);
  const uint64_t total = cpu_scratch_stride_ * cpu_scratch_threads_;
  cpu_scratch_ = static_cast<uint8_t*>(::operator new(total, std::align_val_t{64}));
  std::memset(cpu_scratch_, 0, total);
}

void* IBackend::alloc_device(uint64_t bytes, uint64_t alignment) {
  if (bytes == 0) return nullptr;
  const uint64_t sz = align_up(bytes, alignment);
  void* p = ::operator new(sz, std::align_val_t{static_cast<size_t>(alignment)});
  std::memset(p, 0, sz);
  return p;
}

void IBackend::free_device(void* ptr, uint64_t alignment) noexcept {
  if (ptr) ::operator delete(ptr, std::align_val_t{static_cast<size_t>(alignment)});
}

Result<void> IBackend::copy_h2d(void* dst_dev, const void* src_host, uint64_t bytes) {
  if (bytes > 0 && dst_dev != src_host) std::memcpy(dst_dev, src_host, bytes);
  return {};
}

Result<void> IBackend::copy_d2h(void* dst_host, const void* src_dev, uint64_t bytes) const {
  if (bytes > 0 && dst_host != src_dev) std::memcpy(dst_host, src_dev, bytes);
  return {};
}

void IBackend::launch(const ICompiledKernel& kernel, void** device_bufs,
                      const float* host_scalars) {
  const uint32_t n_blocks = kernel.block_count(host_scalars);
  if (n_blocks == 0) return;

  const uint64_t need_scratch = kernel.local_scratch_bytes();
  if (need_scratch > 0) ensure_cpu_scratch(need_scratch);

  auto& pool = default_thread_pool();
  const uint32_t eff_threads =
      std::max(1u, std::min(pool.num_threads(), resolve_num_threads(profile())));
  const uint32_t grain = kernel.block_grain();
  if (n_blocks > grain && eff_threads > 1) {
    ParallelDispatchCtx ctx{&kernel, device_bufs, host_scalars, cpu_scratch_, cpu_scratch_stride_};
    pool.parallel_for(n_blocks, &dispatch_kernel_range, &ctx, grain, eff_threads);
  } else {
    kernel.invoke_range(device_bufs, host_scalars, cpu_scratch_, 0u, n_blocks);
  }
}

Result<std::unique_ptr<IProgram>> IBackend::instantiate(const CompiledGraph& cg, uint32_t io_slots) {
  (void)default_thread_pool();
  auto prog = std::make_unique<DefaultBackendProgram>(*this, cg, io_slots);
  auto max_scratch = prog->build(cg);
  if (!max_scratch) return std::unexpected(max_scratch.error());
  if (*max_scratch > 0) ensure_cpu_scratch(*max_scratch);
  return prog;
}

}  // namespace tileir
