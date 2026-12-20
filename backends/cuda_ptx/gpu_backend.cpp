module tileir.backend.cuda_ptx;

import std;

namespace tileir {

namespace {

TargetProfile make_gpu_profile(const HardwareSpec& hw) {
  TargetProfile tp;
  tp.backend = BackendKind::GpuPtx;
  tp.arch = std::format("sm_{}", hw.sm_arch);
  tp.vector_lanes_f32 = 4;
  tp.num_vec_regs = hw.max_regs_per_thread;
  tp.l1d_bytes = hw.fast_mem_bytes_per_cu;
  tp.unroll_factor = std::max(1u, hw.schedule_space.num_stages.empty()
                                      ? 1u
                                      : hw.schedule_space.num_stages.back());
  tp.num_threads = hw.num_cus;
  return tp;
}

class GpuCompiledKernel final : public ICompiledKernel {
 public:
  GpuCompiledKernel(const cuda::CudaDriver* drv, cuda::CUstream stream,
                    cuda::CUmodule mod, cuda::CUfunction fn,
                    GpuCompileOutput out, uint32_t num_global_params,
                    uint32_t num_scalars)
      : drv_(drv),
        stream_(stream),
        mod_(mod),
        fn_(fn),
        out_(std::move(out)),
        num_global_params_(num_global_params),
        num_scalars_(num_scalars) {}

  ~GpuCompiledKernel() override {
    if (drv_ && mod_) drv_->unload_module(mod_);
  }

  void invoke(void** buffers, const float* scalars, void* /*local_scratch*/) const override {
    if (!drv_ || !fn_) return;
    // Fixed stack array avoids any heap allocation during steady-state execution.
    std::array<void*, 64> params{};
    std::array<cuda::CUdeviceptr, 32> dev_ptrs{};
    std::array<float, 32> scalar_vals{};
    const uint32_t np = std::min<uint32_t>(num_global_params_, 32u);
    const uint32_t ns = std::min<uint32_t>(num_scalars_, 32u);
    uint32_t idx = 0;
    for (uint32_t i = 0; i < np; ++i) {
      dev_ptrs[i] = static_cast<cuda::CUdeviceptr>(reinterpret_cast<std::uintptr_t>(buffers[i]));
      params[idx++] = &dev_ptrs[i];
    }
    for (uint32_t i = 0; i < ns; ++i) {
      scalar_vals[i] = scalars ? scalars[i] : 0.0f;
      params[idx++] = &scalar_vals[i];
    }
    if (auto r = drv_->launch_kernel(fn_, out_.grid_x, out_.grid_y, out_.grid_z,
                                     out_.block_x, out_.block_y, out_.block_z,
                                     out_.dynamic_smem_bytes, stream_, params.data()); !r) {
      std::println("CUDA LAUNCH ERROR [{}]: {}", out_.kernel_name, r.error().message);
    }
  }

  uint32_t block_count() const noexcept override {
    return out_.grid_x * out_.grid_y * out_.grid_z;
  }

  const GpuCompileOutput& output() const noexcept { return out_; }

 private:
  const cuda::CudaDriver* drv_ = nullptr;
  cuda::CUstream stream_ = nullptr;
  cuda::CUmodule mod_ = nullptr;
  cuda::CUfunction fn_ = nullptr;
  GpuCompileOutput out_;
  uint32_t num_global_params_ = 0;
  uint32_t num_scalars_ = 0;
};

class GpuProgram final : public IProgram {
 public:
  GpuProgram(GpuPtxBackend& backend, const cuda::CudaDriver& drv, cuda::CUstream stream,
             const CompiledGraph& cg, uint32_t io_slots)
      : backend_(backend), drv_(drv), stream_(stream), mp_(cg.memory_plan),
        io_slots_(std::max(1u, io_slots)) {}

  ~GpuProgram() override {
    (void)drv_.sync_stream(stream_);
    drv_.mem_free(state_dev_);
    drv_.mem_free(temp_dev_);
    drv_.mem_free(input_dev_);
    drv_.mem_free(output_dev_);
  }

  Result<void> build(const CompiledGraph& cg) {
    auto alloc_zero = [&](uint64_t bytes, cuda::CUdeviceptr& out) -> Result<void> {
      if (bytes == 0) { out = 0; return {}; }
      auto p = drv_.mem_alloc(align_up(bytes, 256));
      if (!p) return std::unexpected(p.error());
      out = *p;
      return drv_.memset_d8_async(out, 0, align_up(bytes, 256), stream_);
    };
    if (auto r = alloc_zero(mp_.state_slab_bytes, state_dev_); !r) return r;
    if (auto r = alloc_zero(mp_.temp_arena_bytes, temp_dev_); !r) return r;
    if (auto r = alloc_zero(mp_.input_slot_bytes * io_slots_, input_dev_); !r) return r;
    if (auto r = alloc_zero(mp_.output_slot_bytes * io_slots_, output_dev_); !r) return r;

    launches_.reserve(cg.launches.size());
    for (const auto& l : cg.launches) {
      auto ck = backend_.compile(l.ir);
      if (!ck) return std::unexpected(ck.error());
      PreparedLaunch pl;
      pl.kernel = std::move(*ck);
      pl.uniform_ids = l.uniform_ids;
      pl.slot_ptrs.resize(io_slots_);
      for (uint32_t s = 0; s < io_slots_; ++s) {
        pl.slot_ptrs[s].reserve(l.arg_refs.size());
        for (const BufferRef& ref : l.arg_refs) {
          pl.slot_ptrs[s].push_back(reinterpret_cast<void*>(static_cast<std::uintptr_t>(resolve_ref(ref, s))));
        }
      }
      launches_.push_back(std::move(pl));
    }
    return drv_.sync_stream(stream_);
  }

  Result<void> write_input(uint32_t slot, uint64_t offset,
                           const void* host_src, uint64_t bytes) override {
    if (bytes == 0) return {};
    const uint32_t s = slot % io_slots_;
    return drv_.copy_h2d_async(input_dev_ + s * mp_.input_slot_bytes + offset,
                               host_src, bytes, stream_);
  }

  Result<void> read_output(uint32_t slot, uint64_t offset,
                           void* host_dst, uint64_t bytes) const override {
    if (bytes == 0) return {};
    const uint32_t s = slot % io_slots_;
    return drv_.copy_d2h_async(host_dst, output_dev_ + s * mp_.output_slot_bytes + offset,
                               bytes, stream_);
  }

  Result<void> write_state(uint64_t offset, const void* host_src, uint64_t bytes) override {
    if (bytes == 0) return {};
    return drv_.copy_h2d_async(state_dev_ + offset, host_src, bytes, stream_);
  }

  Result<void> read_state(uint64_t offset, void* host_dst, uint64_t bytes) const override {
    if (bytes == 0) return {};
    if (auto r = drv_.copy_d2h_async(host_dst, state_dev_ + offset, bytes, stream_); !r) {
      return r;
    }
    return drv_.sync_stream(stream_);
  }

  void execute(uint32_t slot, std::span<const float> uniforms) override {
    const uint32_t s = slot % io_slots_;
    std::array<float, 64> local_scalars{};
    for (auto& pl : launches_) {
      const float* sp = nullptr;
      if (!pl.uniform_ids.empty()) {
        const size_t n = std::min(pl.uniform_ids.size(), local_scalars.size());
        for (size_t i = 0; i < n; ++i) {
          const int32_t uid = pl.uniform_ids[i];
          local_scalars[i] = (uid >= 0 && static_cast<size_t>(uid) < uniforms.size())
                                 ? uniforms[uid]
                                 : 0.0f;
        }
        sp = local_scalars.data();
      }
      pl.kernel->invoke(pl.slot_ptrs[s].data(), sp, nullptr);
    }
  }

  void sync() const override {
    (void)drv_.sync_stream(stream_);
  }

 private:
  cuda::CUdeviceptr resolve_ref(const BufferRef& ref, uint32_t slot) const noexcept {
    switch (ref.kind) {
      case TensorKind::Input:  return input_dev_ + slot * mp_.input_slot_bytes + ref.offset_bytes;
      case TensorKind::Output: return output_dev_ + slot * mp_.output_slot_bytes + ref.offset_bytes;
      case TensorKind::State:  return state_dev_ + ref.offset_bytes;
      case TensorKind::Temp:   return temp_dev_ + ref.offset_bytes;
    }
    return 0;
  }

  struct PreparedLaunch {
    std::unique_ptr<ICompiledKernel> kernel;
    std::vector<int32_t> uniform_ids;
    std::vector<std::vector<void*>> slot_ptrs;
  };

  GpuPtxBackend& backend_;
  const cuda::CudaDriver& drv_;
  cuda::CUstream stream_ = nullptr;
  MemoryPlan mp_;
  uint32_t io_slots_ = 2;

  cuda::CUdeviceptr state_dev_ = 0;
  cuda::CUdeviceptr temp_dev_ = 0;
  cuda::CUdeviceptr input_dev_ = 0;
  cuda::CUdeviceptr output_dev_ = 0;
  std::vector<PreparedLaunch> launches_;
};

}  // namespace

struct GpuPtxBackend::Impl {
  std::optional<cuda::CudaDriver> driver;
  cuda::CUcontext ctx = nullptr;
  cuda::CUstream stream = nullptr;

  ~Impl() {
    if (driver) {
      if (stream) {
        (void)driver->sync_stream(stream);
        driver->destroy_stream(stream);
      }
      if (ctx) driver->destroy_context(ctx);
    }
  }
};

GpuPtxBackend::GpuPtxBackend(HardwareSpec hw, GpuBackendOptions opts, bool online,
                             std::unique_ptr<Impl> impl)
    : profile_(make_gpu_profile(hw)),
      hw_spec_(std::move(hw)),
      opts_(std::move(opts)),
      online_(online),
      impl_(std::move(impl)) {}

GpuPtxBackend::~GpuPtxBackend() = default;

Result<HardwareSpec> GpuPtxBackend::probe_gpu(int32_t ordinal) {
  auto drv = cuda::CudaDriver::load();
  if (!drv) return std::unexpected(drv.error());
  return drv->probe_hardware_spec(ordinal);
}

Result<std::unique_ptr<GpuPtxBackend>> GpuPtxBackend::create(GpuBackendOptions opts) {
  if (opts.offline) {
    return create_offline(opts.offline_hw, opts);
  }
  auto drv = cuda::CudaDriver::load();
  if (!drv) return std::unexpected(drv.error());
  auto hw = drv->probe_hardware_spec(opts.device_ordinal);
  if (!hw) return std::unexpected(hw.error());
  auto ctx = drv->create_context(opts.device_ordinal);
  if (!ctx) return std::unexpected(ctx.error());
  auto stream = drv->create_stream(true);
  if (!stream) {
    drv->destroy_context(*ctx);
    return std::unexpected(stream.error());
  }
  auto impl = std::make_unique<Impl>();
  impl->driver = std::move(*drv);
  impl->ctx = *ctx;
  impl->stream = *stream;
  return std::unique_ptr<GpuPtxBackend>(
      new GpuPtxBackend(std::move(*hw), std::move(opts), true, std::move(impl)));
}

std::unique_ptr<GpuPtxBackend> GpuPtxBackend::create_offline(HardwareSpec hw,
                                                             GpuBackendOptions opts) {
  opts.offline = true;
  opts.offline_hw = hw;
  return std::unique_ptr<GpuPtxBackend>(
      new GpuPtxBackend(std::move(hw), std::move(opts), false, std::make_unique<Impl>()));
}

Result<GpuCompileOutput> GpuPtxBackend::compile_to_ptx(const KernelIR& ir) const {
  if (auto v = verify_ir(ir); !v) return std::unexpected(v.error());

  // 1. Ensure middle-end schedule is populated for this GPU hardware spec.
  KernelIR scheduled = ir;
  if (!scheduled.passes_applied || !scheduled.schedule.has_value()) {
    auto me = PassManager::middle_end_pipeline(hw_spec_);
    if (auto r = me.run(scheduled); !r) return std::unexpected(r.error());
  }

  // 2. Lower KernelIR -> GpuIR and run GpuIR optimization pipeline.
  auto gpu_ir_res = cuda::lower_kernel_to_gpu_ir(scheduled, hw_spec_);
  if (!gpu_ir_res) return std::unexpected(gpu_ir_res.error());
  cuda::GpuIR& gir = *gpu_ir_res;
  const auto& arch = cuda::select_arch_desc(hw_spec_.sm_arch);

  cuda::GpuPassOptions popts;
  popts.verify_each = opts_.verify_each_pass;
  popts.allow_tf32 = opts_.allow_tf32;
  auto gpm = cuda::GpuPassManager::default_pipeline(popts);
  if (auto r = gpm.run(gir, hw_spec_, arch); !r) return std::unexpected(r.error());

  // 3. Thin deterministic PTX emission.
  auto emitted = cuda::emit_ptx_for_gpu_ir(gir, arch, hw_spec_, opts_.allow_tf32);
  if (!emitted) return std::unexpected(emitted.error());

  GpuCompileOutput out;
  out.kernel_name = emitted->entry_name;
  out.ptx = std::move(emitted->ptx);
  if (opts_.dump_gpu_ir) out.gpu_ir_dump = gir.dump();
  out.grid_x = emitted->grid_x;
  out.grid_y = emitted->grid_y;
  out.grid_z = emitted->grid_z;
  out.block_x = emitted->block_x;
  out.block_y = emitted->block_y;
  out.block_z = emitted->block_z;
  out.dynamic_smem_bytes = emitted->dynamic_smem_bytes;
  out.num_stages = gir.num_stages;
  out.uses_tensor_core = emitted->uses_tensor_core;

  if (opts_.run_ptxas) {
    out.ptxas = cuda::run_ptxas_check(out.ptx, arch.sm_arch);
  }
  return out;
}

Result<std::unique_ptr<ICompiledKernel>> GpuPtxBackend::compile(const KernelIR& ir) {
  auto compiled = compile_to_ptx(ir);
  if (!compiled) return std::unexpected(compiled.error());

  uint32_t num_global = 0;
  for (const auto& p : ir.params) {
    if (p.space == MemSpace::Global) ++num_global;
  }
  const uint32_t num_scalars = static_cast<uint32_t>(ir.scalar_names.size());

  if (!online_) {
    return std::make_unique<GpuCompiledKernel>(
        nullptr, nullptr, nullptr, nullptr, std::move(*compiled), num_global, num_scalars);
  }

  auto& drv = *impl_->driver;
  if (auto r = drv.set_current_context(impl_->ctx); !r) return std::unexpected(r.error());
  auto loaded = drv.load_ptx(compiled->ptx, 4);
  if (!loaded) {
    return make_error(ErrorCode::BackendError,
                      std::format("[kernel={}] {}\n--- PTX head ---\n{}",
                                  compiled->kernel_name, loaded.error().message,
                                  compiled->ptx.substr(0, std::min<size_t>(compiled->ptx.size(), 1500))));
  }
  auto fn = drv.get_function(loaded->first, compiled->kernel_name.c_str());
  if (!fn) {
    drv.unload_module(loaded->first);
    return std::unexpected(fn.error());
  }
  if (compiled->dynamic_smem_bytes > 49152u) {
    if (auto r = drv.set_max_dynamic_smem(*fn, compiled->dynamic_smem_bytes); !r) {
      drv.unload_module(loaded->first);
      return std::unexpected(r.error());
    }
  }
  return std::make_unique<GpuCompiledKernel>(
      &drv, impl_->stream, loaded->first, *fn, std::move(*compiled), num_global, num_scalars);
}

Result<std::unique_ptr<IProgram>> GpuPtxBackend::instantiate(const CompiledGraph& cg,
                                                             uint32_t io_slots) {
  if (!online_) {
    return make_error(ErrorCode::BackendError,
                      "Cannot instantiate GpuProgram on an offline GpuPtxBackend");
  }
  auto& drv = *impl_->driver;
  if (auto r = drv.set_current_context(impl_->ctx); !r) return std::unexpected(r.error());
  auto prog = std::make_unique<GpuProgram>(*this, drv, impl_->stream, cg, io_slots);
  if (auto r = prog->build(cg); !r) return std::unexpected(r.error());
  return prog;
}

void* GpuPtxBackend::alloc_device(uint64_t bytes, uint64_t /*alignment*/) {
  if (!online_ || bytes == 0) return nullptr;
  auto& drv = *impl_->driver;
  (void)drv.set_current_context(impl_->ctx);
  auto p = drv.mem_alloc(align_up(bytes, 256));
  if (!p) { last_error_ = p.error().message; return nullptr; }
  (void)drv.memset_d8_async(*p, 0, align_up(bytes, 256), impl_->stream);
  return reinterpret_cast<void*>(static_cast<std::uintptr_t>(*p));
}

void GpuPtxBackend::free_device(void* ptr, uint64_t /*alignment*/) noexcept {
  if (!online_ || !ptr) return;
  impl_->driver->mem_free(static_cast<cuda::CUdeviceptr>(reinterpret_cast<std::uintptr_t>(ptr)));
}

Result<void> GpuPtxBackend::copy_h2d(void* dst_dev, const void* src_host, uint64_t bytes) {
  if (!online_) return make_error(ErrorCode::BackendError, "Offline GPU backend cannot copy H2D");
  if (bytes == 0) return {};
  return impl_->driver->copy_h2d_async(
      static_cast<cuda::CUdeviceptr>(reinterpret_cast<std::uintptr_t>(dst_dev)),
      src_host, bytes, impl_->stream);
}

Result<void> GpuPtxBackend::copy_d2h(void* dst_host, const void* src_dev, uint64_t bytes) const {
  if (!online_) return make_error(ErrorCode::BackendError, "Offline GPU backend cannot copy D2H");
  if (bytes == 0) return {};
  auto& drv = *impl_->driver;
  if (auto r = drv.copy_d2h_async(
          dst_host, static_cast<cuda::CUdeviceptr>(reinterpret_cast<std::uintptr_t>(src_dev)),
          bytes, impl_->stream); !r) {
    return r;
  }
  return drv.sync_stream(impl_->stream);
}

void GpuPtxBackend::launch(const ICompiledKernel& kernel, void** device_bufs,
                           const float* host_scalars) {
  kernel.invoke(device_bufs, host_scalars, nullptr);
}

void GpuPtxBackend::sync() const {
  if (online_) (void)impl_->driver->sync_stream(impl_->stream);
}

}  // namespace tileir
