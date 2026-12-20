export module tileir.backend.cuda_ptx.driver;

import std;
export import tileir.core;

export namespace tileir::cuda {

using CUdevice = int32_t;
using CUresult = int32_t;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using CUdeviceptr = uint64_t;

inline constexpr CUresult kCudaSuccess = 0;

struct PtxasStats {
  bool ran = false;
  bool ok = false;
  uint32_t regs = 0;
  uint32_t spill_stores = 0;
  uint32_t spill_loads = 0;
  uint32_t smem_static_bytes = 0;
  std::string raw_log;
};

struct CudaDeviceInfo {
  int32_t ordinal = 0;
  std::string name;
  uint32_t sm_arch = 0;
  uint32_t sm_count = 0;
  double clock_ghz = 0.0;
  uint32_t smem_per_sm_bytes = 0;
  uint32_t max_optin_smem_per_block = 0;
  uint32_t reg_file_per_sm_bytes = 0;
  uint64_t total_mem_bytes = 0;
  uint64_t l2_bytes = 0;
  double dram_bw_gbps = 0.0;
  uint32_t max_threads_per_sm = 1536;
  uint32_t max_blocks_per_sm = 24;
  uint32_t warp_size = 32;
};

struct CudaApi;

class CudaDriver {
 public:
  static Result<CudaDriver> load();

  CudaDriver(CudaDriver&& o) noexcept;
  CudaDriver& operator=(CudaDriver&& o) noexcept;
  CudaDriver(const CudaDriver&) = delete;
  CudaDriver& operator=(const CudaDriver&) = delete;
  ~CudaDriver();

  bool valid() const noexcept { return api_ != nullptr; }
  const CudaApi& api() const noexcept { return *api_; }
  std::string error_string(CUresult res) const;

  Result<int32_t> device_count() const;
  Result<CudaDeviceInfo> probe_device(int32_t ordinal = 0) const;
  Result<HardwareSpec> probe_hardware_spec(int32_t ordinal = 0) const;

  Result<CUcontext> create_context(int32_t ordinal = 0) const;
  void destroy_context(CUcontext ctx) const noexcept;
  Result<void> set_current_context(CUcontext ctx) const;

  Result<CUstream> create_stream(bool non_blocking = true) const;
  void destroy_stream(CUstream stream) const noexcept;
  Result<void> sync_stream(CUstream stream) const;

  Result<CUdeviceptr> mem_alloc(uint64_t bytes) const;
  void mem_free(CUdeviceptr ptr) const noexcept;
  Result<void> memset_d8_async(CUdeviceptr dst, uint8_t value, uint64_t bytes,
                               CUstream stream) const;
  Result<void> copy_h2d_async(CUdeviceptr dst, const void* src, uint64_t bytes,
                              CUstream stream) const;
  Result<void> copy_d2h_async(void* dst, CUdeviceptr src, uint64_t bytes,
                              CUstream stream) const;

  Result<std::pair<CUmodule, std::string>> load_ptx(std::string_view ptx,
                                                    uint32_t opt_level = 4) const;
  void unload_module(CUmodule mod) const noexcept;
  Result<CUfunction> get_function(CUmodule mod, const char* name) const;
  Result<void> set_max_dynamic_smem(CUfunction func, uint32_t bytes) const;
  Result<void> launch_kernel(CUfunction func,
                             uint32_t gx, uint32_t gy, uint32_t gz,
                             uint32_t bx, uint32_t by, uint32_t bz,
                             uint32_t shared_mem_bytes, CUstream stream,
                             void** kernel_params) const;

 private:
  CudaDriver() = default;
  void* lib_handle_ = nullptr;
  std::unique_ptr<CudaApi> api_;
};

// Locate ptxas binary if installed (PTXAS_PATH, .venv nvidia/cu13, CUDA_PATH, PATH).
std::string find_ptxas_path();

// Optional ptxas verification & register/spill/SMEM diagnostics.
PtxasStats run_ptxas_check(std::string_view ptx, uint32_t sm_arch,
                           std::string_view ptxas_override = {});

}  // namespace tileir::cuda
