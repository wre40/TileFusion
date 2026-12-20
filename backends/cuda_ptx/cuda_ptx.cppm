export module tileir.backend.cuda_ptx;

import std;
export import tileir.runtime.backend;
export import tileir.backend.cuda_ptx.arch;
export import tileir.backend.cuda_ptx.driver;
export import tileir.backend.cuda_ptx.layout;
export import tileir.backend.cuda_ptx.ir;
export import tileir.backend.cuda_ptx.ptx;

export namespace tileir {

// Result of offline/online CUDA PTX compilation for diagnostics & testing.
struct GpuCompileOutput {
  std::string kernel_name;
  std::string ptx;
  std::string gpu_ir_dump;
  uint32_t grid_x = 1, grid_y = 1, grid_z = 1;
  uint32_t block_x = 1, block_y = 1, block_z = 1;
  uint32_t dynamic_smem_bytes = 0;
  uint32_t num_stages = 1;
  bool uses_tensor_core = false;
  cuda::PtxasStats ptxas;
};

struct GpuBackendOptions {
  int32_t device_ordinal = 0;
  bool offline = false;
  HardwareSpec offline_hw = HardwareSpec::rtx_4090();
  bool allow_tf32 = true;           // Default TF32 Tensor Core MMA for F32 GEMM (set false for strict IEEE FP32)
  bool verify_each_pass = true;     // Run GpuIR::verify() after every pass
  bool dump_gpu_ir = false;         // Capture GpuIR dump
  bool run_ptxas = false;           // Invoke ptxas -v if available
};

// Dynamic-driver CUDA PTX Backend implementing IBackend.
// Supports both live GPU execution (via dlopen/LoadLibrary nvcuda) and offline
// cross-compilation without any CUDA SDK or GPU present.
class GpuPtxBackend final : public IBackend {
 public:
  // Construct online backend by probing local GPU ordinal (returns error if unavailable).
  static Result<std::unique_ptr<GpuPtxBackend>> create(GpuBackendOptions opts = {});

  // Construct offline backend targeting an explicit HardwareSpec (no GPU required).
  static std::unique_ptr<GpuPtxBackend> create_offline(
      HardwareSpec hw = HardwareSpec::rtx_4090(),
      GpuBackendOptions opts = {});

  // Best-effort probe of local GPU HardwareSpec without constructing a full backend.
  static Result<HardwareSpec> probe_gpu(int32_t ordinal = 0);

  ~GpuPtxBackend() override;
  GpuPtxBackend(const GpuPtxBackend&) = delete;
  GpuPtxBackend& operator=(const GpuPtxBackend&) = delete;

  bool is_online() const noexcept { return online_; }
  const GpuBackendOptions& options() const noexcept { return opts_; }

  TargetProfile profile() const override { return profile_; }
  const HardwareSpec& hardware_spec() const override { return hw_spec_; }

  Result<std::unique_ptr<ICompiledKernel>> compile(const KernelIR& ir) override;
  Result<std::unique_ptr<IProgram>> instantiate(const CompiledGraph& cg,
                                                uint32_t io_slots) override;

  void* alloc_device(uint64_t bytes, uint64_t alignment = 256) override;
  void free_device(void* ptr, uint64_t alignment = 256) noexcept override;
  Result<void> copy_h2d(void* dst_dev, const void* src_host, uint64_t bytes) override;
  Result<void> copy_d2h(void* dst_host, const void* src_dev, uint64_t bytes) const override;
  void launch(const ICompiledKernel& kernel, void** device_bufs,
              const float* host_scalars) override;
  void sync() const override;

  // Compile KernelIR -> GpuIR -> PTX without loading onto a GPU device.
  Result<GpuCompileOutput> compile_to_ptx(const KernelIR& ir) const;

  // Check last CUDA error (if any async/void-returning hook failed).
  std::string_view last_error() const noexcept { return last_error_; }

 private:
  struct Impl;
  GpuPtxBackend(HardwareSpec hw, GpuBackendOptions opts, bool online, std::unique_ptr<Impl> impl);

  TargetProfile profile_;
  HardwareSpec hw_spec_;
  GpuBackendOptions opts_;
  bool online_ = false;
  mutable std::string last_error_;
  std::unique_ptr<Impl> impl_;
};

}  // namespace tileir
