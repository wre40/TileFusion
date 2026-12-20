module;
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <cstdio>
#elif defined(__unix__) || defined(__APPLE__)
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#endif

module tileir.backend.cuda_ptx.driver;

import std;

namespace tileir::cuda {

namespace {

// Stable CUDA Driver API attribute ordinals (ABI constants, zero cuda.h dependency).
enum CuDevAttr : int32_t {
  kAttrMaxThreadsPerBlock = 1,
  kAttrMaxRegsPerBlock = 12,
  kAttrClockRateKHz = 13,
  kAttrMultiProcessorCount = 16,
  kAttrMemClockRateKHz = 36,
  kAttrMemBusWidthBits = 37,
  kAttrL2CacheSize = 38,
  kAttrMaxThreadsPerSm = 39,
  kAttrComputeCapMajor = 75,
  kAttrComputeCapMinor = 76,
  kAttrMaxSmemPerSm = 81,
  kAttrMaxRegsPerSm = 82,
  kAttrMaxSmemPerBlockOptin = 97,
  kAttrMaxBlocksPerSm = 106,
  kAttrWarpSize = 10,
};

enum CuFuncAttr : int32_t {
  kFuncAttrMaxDynamicSmemSizeBytes = 8,
};

enum CuJitOpt : int32_t {
  kJitInfoLogBuffer = 3,
  kJitInfoLogBufferSizeBytes = 4,
  kJitErrorLogBuffer = 5,
  kJitErrorLogBufferSizeBytes = 6,
  kJitOptimizationLevel = 7,
};

inline constexpr uint32_t kStreamNonBlocking = 1u;

void* dyn_open(const char* name) {
#if defined(_WIN32)
  return reinterpret_cast<void*>(::LoadLibraryA(name));
#elif defined(__unix__) || defined(__APPLE__)
  return ::dlopen(name, RTLD_LAZY | RTLD_LOCAL);
#else
  (void)name;
  return nullptr;
#endif
}

void dyn_close(void* h) noexcept {
#if defined(_WIN32)
  if (h) ::FreeLibrary(reinterpret_cast<HMODULE>(h));
#elif defined(__unix__) || defined(__APPLE__)
  if (h) ::dlclose(h);
#else
  (void)h;
#endif
}

void* dyn_sym(void* h, const char* name) {
#if defined(_WIN32)
  return reinterpret_cast<void*>(::GetProcAddress(reinterpret_cast<HMODULE>(h), name));
#elif defined(__unix__) || defined(__APPLE__)
  return ::dlsym(h, name);
#else
  (void)h;
  (void)name;
  return nullptr;
#endif
}

template <typename Fn>
bool load_fn(void* lib, const char* name, Fn& out) {
  void* sym = dyn_sym(lib, name);
  if (!sym) return false;
  out = reinterpret_cast<Fn>(sym);
  return true;
}

std::string env_str(const char* name) {
  if (const char* v = std::getenv(name); v && *v) return v;
  return {};
}

bool file_exists(const std::string& p) {
  std::error_code ec;
  return std::filesystem::is_regular_file(p, ec);
}

uint32_t parse_after(std::string_view log, std::string_view key) {
  size_t pos = log.find(key);
  if (pos == std::string_view::npos) return 0;
  pos += key.size();
  while (pos < log.size() && (log[pos] == ' ' || log[pos] == '\t' || log[pos] == ',')) ++pos;
  uint32_t val = 0;
  while (pos < log.size() && log[pos] >= '0' && log[pos] <= '9') {
    val = val * 10u + static_cast<uint32_t>(log[pos] - '0');
    ++pos;
  }
  return val;
}

std::string run_process_capture(const std::string& cmd) {
  std::string out;
#if defined(_WIN32)
  FILE* pipe = ::_popen(cmd.c_str(), "r");
#else
  FILE* pipe = ::popen(cmd.c_str(), "r");
#endif
  if (!pipe) return out;
  std::array<char, 512> buf{};
  while (size_t n = std::fread(buf.data(), 1, buf.size(), pipe)) {
    out.append(buf.data(), n);
  }
#if defined(_WIN32)
  ::_pclose(pipe);
#else
  ::pclose(pipe);
#endif
  return out;
}

int run_process_rc(const std::string& cmd, std::string& out) {
  out.clear();
#if defined(_WIN32)
  FILE* pipe = ::_popen(cmd.c_str(), "r");
#else
  FILE* pipe = ::popen(cmd.c_str(), "r");
#endif
  if (!pipe) return -1;
  std::array<char, 512> buf{};
  while (size_t n = std::fread(buf.data(), 1, buf.size(), pipe)) {
    out.append(buf.data(), n);
  }
#if defined(_WIN32)
  return ::_pclose(pipe);
#else
  return ::pclose(pipe);
#endif
}

}  // namespace

struct CudaApi {
  CUresult (*cuInit)(uint32_t) = nullptr;
  CUresult (*cuGetErrorString)(CUresult, const char**) = nullptr;
  CUresult (*cuDeviceGetCount)(int32_t*) = nullptr;
  CUresult (*cuDeviceGet)(CUdevice*, int32_t) = nullptr;
  CUresult (*cuDeviceGetName)(char*, int32_t, CUdevice) = nullptr;
  CUresult (*cuDeviceGetAttribute)(int32_t*, int32_t, CUdevice) = nullptr;
  CUresult (*cuDeviceTotalMem_v2)(size_t*, CUdevice) = nullptr;
  CUresult (*cuCtxCreate_v2)(CUcontext*, uint32_t, CUdevice) = nullptr;
  CUresult (*cuCtxDestroy_v2)(CUcontext) = nullptr;
  CUresult (*cuCtxSetCurrent)(CUcontext) = nullptr;
  CUresult (*cuStreamCreate)(CUstream*, uint32_t) = nullptr;
  CUresult (*cuStreamDestroy_v2)(CUstream) = nullptr;
  CUresult (*cuStreamSynchronize)(CUstream) = nullptr;
  CUresult (*cuMemAlloc_v2)(CUdeviceptr*, size_t) = nullptr;
  CUresult (*cuMemFree_v2)(CUdeviceptr) = nullptr;
  CUresult (*cuMemsetD8Async)(CUdeviceptr, uint8_t, size_t, CUstream) = nullptr;
  CUresult (*cuMemcpyHtoDAsync_v2)(CUdeviceptr, const void*, size_t, CUstream) = nullptr;
  CUresult (*cuMemcpyDtoHAsync_v2)(void*, CUdeviceptr, size_t, CUstream) = nullptr;
  CUresult (*cuModuleLoadDataEx)(CUmodule*, const void*, uint32_t, int32_t*, void**) = nullptr;
  CUresult (*cuModuleUnload)(CUmodule) = nullptr;
  CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
  CUresult (*cuFuncSetAttribute)(CUfunction, int32_t, int32_t) = nullptr;
  CUresult (*cuLaunchKernel)(CUfunction,
                             uint32_t, uint32_t, uint32_t,
                             uint32_t, uint32_t, uint32_t,
                             uint32_t, CUstream, void**, void**) = nullptr;
};

CudaDriver::CudaDriver(CudaDriver&& o) noexcept
    : lib_handle_(o.lib_handle_), api_(std::move(o.api_)) {
  o.lib_handle_ = nullptr;
}

CudaDriver& CudaDriver::operator=(CudaDriver&& o) noexcept {
  if (this != &o) {
    if (lib_handle_) dyn_close(lib_handle_);
    lib_handle_ = o.lib_handle_;
    api_ = std::move(o.api_);
    o.lib_handle_ = nullptr;
  }
  return *this;
}

CudaDriver::~CudaDriver() {
  api_.reset();
  if (lib_handle_) dyn_close(lib_handle_);
}

Result<CudaDriver> CudaDriver::load() {
#if defined(_WIN32)
  const char* kLibNames[] = {"nvcuda.dll"};
#elif defined(__APPLE__)
  const char* kLibNames[] = {"libcuda.dylib"};
#else
  const char* kLibNames[] = {"libcuda.so.1", "libcuda.so"};
#endif
  void* lib = nullptr;
  for (const char* name : kLibNames) {
    if ((lib = dyn_open(name)) != nullptr) break;
  }
  if (!lib) {
    return make_error(ErrorCode::BackendError,
                      "CUDA driver library not found (nvcuda.dll / libcuda.so.1)");
  }

  auto api = std::make_unique<CudaApi>();
  bool ok = true;
  ok &= load_fn(lib, "cuInit", api->cuInit);
  ok &= load_fn(lib, "cuGetErrorString", api->cuGetErrorString);
  ok &= load_fn(lib, "cuDeviceGetCount", api->cuDeviceGetCount);
  ok &= load_fn(lib, "cuDeviceGet", api->cuDeviceGet);
  ok &= load_fn(lib, "cuDeviceGetName", api->cuDeviceGetName);
  ok &= load_fn(lib, "cuDeviceGetAttribute", api->cuDeviceGetAttribute);
  ok &= load_fn(lib, "cuDeviceTotalMem_v2", api->cuDeviceTotalMem_v2);
  ok &= load_fn(lib, "cuCtxCreate_v2", api->cuCtxCreate_v2);
  ok &= load_fn(lib, "cuCtxDestroy_v2", api->cuCtxDestroy_v2);
  ok &= load_fn(lib, "cuCtxSetCurrent", api->cuCtxSetCurrent);
  ok &= load_fn(lib, "cuStreamCreate", api->cuStreamCreate);
  ok &= load_fn(lib, "cuStreamDestroy_v2", api->cuStreamDestroy_v2);
  ok &= load_fn(lib, "cuStreamSynchronize", api->cuStreamSynchronize);
  ok &= load_fn(lib, "cuMemAlloc_v2", api->cuMemAlloc_v2);
  ok &= load_fn(lib, "cuMemFree_v2", api->cuMemFree_v2);
  ok &= load_fn(lib, "cuMemsetD8Async", api->cuMemsetD8Async);
  ok &= load_fn(lib, "cuMemcpyHtoDAsync_v2", api->cuMemcpyHtoDAsync_v2);
  ok &= load_fn(lib, "cuMemcpyDtoHAsync_v2", api->cuMemcpyDtoHAsync_v2);
  ok &= load_fn(lib, "cuModuleLoadDataEx", api->cuModuleLoadDataEx);
  ok &= load_fn(lib, "cuModuleUnload", api->cuModuleUnload);
  ok &= load_fn(lib, "cuModuleGetFunction", api->cuModuleGetFunction);
  ok &= load_fn(lib, "cuFuncSetAttribute", api->cuFuncSetAttribute);
  ok &= load_fn(lib, "cuLaunchKernel", api->cuLaunchKernel);
  if (!ok) {
    dyn_close(lib);
    return make_error(ErrorCode::BackendError, "CUDA driver missing required entry points");
  }

  CUresult r = api->cuInit(0);
  if (r != kCudaSuccess) {
    const char* s = nullptr;
    api->cuGetErrorString(r, &s);
    std::string msg = std::format("cuInit failed ({}): {}", r, s ? s : "unknown");
    dyn_close(lib);
    return make_error(ErrorCode::BackendError, std::move(msg));
  }

  CudaDriver drv;
  drv.lib_handle_ = lib;
  drv.api_ = std::move(api);
  return drv;
}

std::string CudaDriver::error_string(CUresult res) const {
  if (!api_ || !api_->cuGetErrorString) return std::format("CUDA error {}", res);
  const char* s = nullptr;
  api_->cuGetErrorString(res, &s);
  return s ? std::string(s) : std::format("CUDA error {}", res);
}

Result<int32_t> CudaDriver::device_count() const {
  int32_t n = 0;
  CUresult r = api_->cuDeviceGetCount(&n);
  if (r != kCudaSuccess) return make_error(ErrorCode::BackendError, "cuDeviceGetCount: " + error_string(r));
  return n;
}

Result<CudaDeviceInfo> CudaDriver::probe_device(int32_t ordinal) const {
  CUdevice dev = 0;
  if (CUresult r = api_->cuDeviceGet(&dev, ordinal); r != kCudaSuccess) {
    return make_error(ErrorCode::BackendError, "cuDeviceGet: " + error_string(r));
  }
  CudaDeviceInfo info;
  info.ordinal = ordinal;
  std::array<char, 256> name_buf{};
  if (CUresult r = api_->cuDeviceGetName(name_buf.data(), static_cast<int32_t>(name_buf.size()), dev);
      r != kCudaSuccess) {
    return make_error(ErrorCode::BackendError, "cuDeviceGetName: " + error_string(r));
  }
  info.name = name_buf.data();

  auto get_attr = [&](CuDevAttr attr, int32_t fallback = 0) -> int32_t {
    int32_t v = 0;
    if (api_->cuDeviceGetAttribute(&v, static_cast<int32_t>(attr), dev) == kCudaSuccess) return v;
    return fallback;
  };

  const int32_t major = get_attr(kAttrComputeCapMajor, 8);
  const int32_t minor = get_attr(kAttrComputeCapMinor, 0);
  info.sm_arch = static_cast<uint32_t>(major * 10 + minor);
  info.sm_count = static_cast<uint32_t>(std::max(1, get_attr(kAttrMultiProcessorCount, 1)));
  const int32_t clock_khz = get_attr(kAttrClockRateKHz, 2000000);
  info.clock_ghz = (clock_khz > 0) ? (static_cast<double>(clock_khz) / 1e6) : 2.0;
  info.smem_per_sm_bytes = static_cast<uint32_t>(std::max(49152, get_attr(kAttrMaxSmemPerSm, 102400)));
  info.max_optin_smem_per_block =
      static_cast<uint32_t>(std::max(49152, get_attr(kAttrMaxSmemPerBlockOptin, 49152)));
  const int32_t regs_per_sm = get_attr(kAttrMaxRegsPerSm, 65536);
  info.reg_file_per_sm_bytes = static_cast<uint32_t>(std::max(1, regs_per_sm) * 4);
  info.l2_bytes = static_cast<uint64_t>(std::max(0, get_attr(kAttrL2CacheSize, 0)));
  info.max_threads_per_sm = static_cast<uint32_t>(std::max(256, get_attr(kAttrMaxThreadsPerSm, 1536)));
  info.max_blocks_per_sm = static_cast<uint32_t>(std::max(1, get_attr(kAttrMaxBlocksPerSm, 24)));
  info.warp_size = static_cast<uint32_t>(std::max(1, get_attr(kAttrWarpSize, 32)));

  size_t total_mem = 0;
  if (api_->cuDeviceTotalMem_v2(&total_mem, dev) == kCudaSuccess) {
    info.total_mem_bytes = static_cast<uint64_t>(total_mem);
  }
  const int32_t mem_clock_khz = get_attr(kAttrMemClockRateKHz, 8000000);
  const int32_t bus_bits = get_attr(kAttrMemBusWidthBits, 128);
  // GDDR DDR peak bandwidth: 2 * mem_clock(Hz) * (bus_width / 8) / 1e9
  info.dram_bw_gbps = 2.0 * (static_cast<double>(std::max(1, mem_clock_khz)) * 1e3) *
                      (static_cast<double>(std::max(1, bus_bits)) / 8.0) / 1e9;
  return info;
}

Result<HardwareSpec> CudaDriver::probe_hardware_spec(int32_t ordinal) const {
  auto info = probe_device(ordinal);
  if (!info) return std::unexpected(info.error());
  return HardwareSpec::from_gpu_probe(
      info->name, info->sm_arch, info->sm_count, info->clock_ghz,
      info->max_optin_smem_per_block, info->reg_file_per_sm_bytes,
      info->l2_bytes, info->dram_bw_gbps, info->max_threads_per_sm, info->max_blocks_per_sm);
}

Result<CUcontext> CudaDriver::create_context(int32_t ordinal) const {
  CUdevice dev = 0;
  if (CUresult r = api_->cuDeviceGet(&dev, ordinal); r != kCudaSuccess) {
    return make_error(ErrorCode::BackendError, "cuDeviceGet: " + error_string(r));
  }
  CUcontext ctx = nullptr;
  if (CUresult r = api_->cuCtxCreate_v2(&ctx, 0, dev); r != kCudaSuccess) {
    return make_error(ErrorCode::BackendError, "cuCtxCreate_v2: " + error_string(r));
  }
  return ctx;
}

void CudaDriver::destroy_context(CUcontext ctx) const noexcept {
  if (ctx && api_ && api_->cuCtxDestroy_v2) (void)api_->cuCtxDestroy_v2(ctx);
}

Result<void> CudaDriver::set_current_context(CUcontext ctx) const {
  if (CUresult r = api_->cuCtxSetCurrent(ctx); r != kCudaSuccess) {
    return make_error(ErrorCode::BackendError, "cuCtxSetCurrent: " + error_string(r));
  }
  return {};
}

Result<CUstream> CudaDriver::create_stream(bool non_blocking) const {
  CUstream s = nullptr;
  CUresult r = api_->cuStreamCreate(&s, non_blocking ? kStreamNonBlocking : 0u);
  if (r != kCudaSuccess) return make_error(ErrorCode::BackendError, "cuStreamCreate: " + error_string(r));
  return s;
}

void CudaDriver::destroy_stream(CUstream stream) const noexcept {
  if (stream && api_ && api_->cuStreamDestroy_v2) (void)api_->cuStreamDestroy_v2(stream);
}

Result<void> CudaDriver::sync_stream(CUstream stream) const {
  if (CUresult r = api_->cuStreamSynchronize(stream); r != kCudaSuccess) {
    return make_error(ErrorCode::BackendError, "cuStreamSynchronize: " + error_string(r));
  }
  return {};
}

Result<CUdeviceptr> CudaDriver::mem_alloc(uint64_t bytes) const {
  if (bytes == 0) return CUdeviceptr{0};
  CUdeviceptr ptr = 0;
  if (CUresult r = api_->cuMemAlloc_v2(&ptr, static_cast<size_t>(bytes)); r != kCudaSuccess) {
    return make_error(ErrorCode::BackendError,
                      std::format("cuMemAlloc_v2({} B): {}", bytes, error_string(r)));
  }
  return ptr;
}

void CudaDriver::mem_free(CUdeviceptr ptr) const noexcept {
  if (ptr != 0 && api_ && api_->cuMemFree_v2) (void)api_->cuMemFree_v2(ptr);
}

Result<void> CudaDriver::memset_d8_async(CUdeviceptr dst, uint8_t value, uint64_t bytes,
                                         CUstream stream) const {
  if (bytes == 0) return {};
  if (CUresult r = api_->cuMemsetD8Async(dst, value, static_cast<size_t>(bytes), stream);
      r != kCudaSuccess) {
    return make_error(ErrorCode::BackendError, "cuMemsetD8Async: " + error_string(r));
  }
  return {};
}

Result<void> CudaDriver::copy_h2d_async(CUdeviceptr dst, const void* src, uint64_t bytes,
                                        CUstream stream) const {
  if (bytes == 0) return {};
  if (CUresult r = api_->cuMemcpyHtoDAsync_v2(dst, src, static_cast<size_t>(bytes), stream);
      r != kCudaSuccess) {
    return make_error(ErrorCode::BackendError, "cuMemcpyHtoDAsync_v2: " + error_string(r));
  }
  return {};
}

Result<void> CudaDriver::copy_d2h_async(void* dst, CUdeviceptr src, uint64_t bytes,
                                        CUstream stream) const {
  if (bytes == 0) return {};
  if (CUresult r = api_->cuMemcpyDtoHAsync_v2(dst, src, static_cast<size_t>(bytes), stream);
      r != kCudaSuccess) {
    return make_error(ErrorCode::BackendError, "cuMemcpyDtoHAsync_v2: " + error_string(r));
  }
  return {};
}

Result<std::pair<CUmodule, std::string>> CudaDriver::load_ptx(std::string_view ptx,
                                                              uint32_t opt_level) const {
  std::string ptx_z(ptx);
  std::array<char, 8192> info_log{};
  std::array<char, 8192> err_log{};
  std::uintptr_t info_sz = info_log.size() - 1;
  std::uintptr_t err_sz = err_log.size() - 1;
  std::uintptr_t opt = std::min<uint32_t>(opt_level, 4u);

  int32_t opts[5] = {
      kJitInfoLogBuffer,
      kJitInfoLogBufferSizeBytes,
      kJitErrorLogBuffer,
      kJitErrorLogBufferSizeBytes,
      kJitOptimizationLevel,
  };
  void* opt_vals[5] = {
      info_log.data(),
      reinterpret_cast<void*>(info_sz),
      err_log.data(),
      reinterpret_cast<void*>(err_sz),
      reinterpret_cast<void*>(opt),
  };

  CUmodule mod = nullptr;
  CUresult r = api_->cuModuleLoadDataEx(&mod, ptx_z.c_str(), 5, opts, opt_vals);
  std::string log = info_log.data();
  if (r != kCudaSuccess) {
    std::string emsg = err_log.data();
    return make_error(ErrorCode::BackendError,
                      std::format("cuModuleLoadDataEx failed ({}): {}\n{}",
                                  error_string(r), emsg, log));
  }
  return std::pair{mod, std::move(log)};
}

void CudaDriver::unload_module(CUmodule mod) const noexcept {
  if (mod && api_ && api_->cuModuleUnload) (void)api_->cuModuleUnload(mod);
}

Result<CUfunction> CudaDriver::get_function(CUmodule mod, const char* name) const {
  CUfunction fn = nullptr;
  if (CUresult r = api_->cuModuleGetFunction(&fn, mod, name); r != kCudaSuccess) {
    return make_error(ErrorCode::BackendError,
                      std::format("cuModuleGetFunction('{}'): {}", name, error_string(r)));
  }
  return fn;
}

Result<void> CudaDriver::set_max_dynamic_smem(CUfunction func, uint32_t bytes) const {
  CUresult r = api_->cuFuncSetAttribute(func, kFuncAttrMaxDynamicSmemSizeBytes,
                                        static_cast<int32_t>(bytes));
  if (r != kCudaSuccess) {
    return make_error(ErrorCode::BackendError,
                      std::format("cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE={}): {}",
                                  bytes, error_string(r)));
  }
  return {};
}

Result<void> CudaDriver::launch_kernel(CUfunction func,
                                       uint32_t gx, uint32_t gy, uint32_t gz,
                                       uint32_t bx, uint32_t by, uint32_t bz,
                                       uint32_t shared_mem_bytes, CUstream stream,
                                       void** kernel_params) const {
  if (gx == 0 || gy == 0 || gz == 0 || bx == 0 || by == 0 || bz == 0) return {};
  CUresult r = api_->cuLaunchKernel(func, gx, gy, gz, bx, by, bz,
                                    shared_mem_bytes, stream, kernel_params, nullptr);
  if (r != kCudaSuccess) {
    return make_error(ErrorCode::BackendError,
                      std::format("cuLaunchKernel grid=({},{},{}) block=({},{},{}) smem={}: {}",
                                  gx, gy, gz, bx, by, bz, shared_mem_bytes, error_string(r)));
  }
  return {};
}

std::string find_ptxas_path() {
  if (std::string p = env_str("PTXAS_PATH"); !p.empty() && file_exists(p)) return p;
#if defined(_WIN32)
  const char* kExe = "ptxas.exe";
#else
  const char* kExe = "ptxas";
#endif
  const std::array<std::string, 4> kRelCandidates = {
      std::string(".venv/Lib/site-packages/nvidia/cu13/bin/") + kExe,
      std::string(".venv/Lib/site-packages/nvidia/cuda_nvcc/bin/") + kExe,
      std::string(".venv/bin/") + kExe,
      std::string("../.venv/Lib/site-packages/nvidia/cu13/bin/") + kExe,
  };
  for (const auto& c : kRelCandidates) {
    if (file_exists(c)) {
      std::error_code ec;
      auto abs = std::filesystem::absolute(c, ec);
      return ec ? c : abs.make_preferred().string();
    }
  }
  for (const char* env_name : {"CUDA_PATH", "CUDA_HOME"}) {
    if (std::string root = env_str(env_name); !root.empty()) {
      std::string p = root + "/bin/" + kExe;
      if (file_exists(p)) return p;
      std::string p2 = root + "/bin/x64/" + kExe;
      if (file_exists(p2)) return p2;
    }
  }
#if defined(_WIN32)
  std::string probed = run_process_capture("where ptxas 2>NUL");
#else
  std::string probed = run_process_capture("which ptxas 2>/dev/null");
#endif
  if (!probed.empty()) {
    size_t nl = probed.find_first_of("\r\n");
    if (nl != std::string::npos) probed.resize(nl);
    if (file_exists(probed)) return probed;
  }
  return {};
}

PtxasStats run_ptxas_check(std::string_view ptx, uint32_t sm_arch,
                           std::string_view ptxas_override) {
  PtxasStats st;
  std::string ptxas = ptxas_override.empty() ? find_ptxas_path() : std::string(ptxas_override);
  if (ptxas.empty()) return st;

  static std::atomic<uint64_t> counter{0};
  const uint64_t id = counter.fetch_add(1, std::memory_order_relaxed);
  auto tmp_dir = std::filesystem::temp_directory_path();
  auto ptx_path = tmp_dir / std::format("tileir_check_{}.ptx", id);
  auto out_path = tmp_dir / std::format("tileir_check_{}.cubin", id);

  {
    std::ofstream ofs(ptx_path, std::ios::binary);
    ofs.write(ptx.data(), static_cast<std::streamsize>(ptx.size()));
  }

  auto ptxas_norm = std::filesystem::path(ptxas).make_preferred().string();
  std::string cmd = std::format("\"{}\" -arch=sm_{} -O3 -v \"{}\" -o \"{}\" 2>&1",
                                ptxas_norm, sm_arch, ptx_path.string(), out_path.string());
#if defined(_WIN32)
  // cmd.exe strips outer quotes when a command both starts and ends with quotes.
  cmd = "\"" + cmd + "\"";
#endif
  int rc = run_process_rc(cmd, st.raw_log);
  st.ran = true;
  st.ok = (rc == 0);
  if (st.ok) {
    st.regs = parse_after(st.raw_log, "Used ");
    st.smem_static_bytes = parse_after(st.raw_log, "bytes smem");
    st.spill_stores = parse_after(st.raw_log, "spill stores");
    // ptxas prints "<N> bytes spill stores, <M> bytes spill loads"
    if (size_t p = st.raw_log.find("bytes spill stores"); p != std::string::npos) {
      size_t start = st.raw_log.rfind(' ', p - 2);
      if (start != std::string::npos) {
        st.spill_stores = static_cast<uint32_t>(std::strtoul(st.raw_log.c_str() + start + 1, nullptr, 10));
      }
    }
    if (size_t p = st.raw_log.find("bytes spill loads"); p != std::string::npos) {
      size_t start = st.raw_log.rfind(' ', p - 2);
      if (start != std::string::npos) {
        st.spill_loads = static_cast<uint32_t>(std::strtoul(st.raw_log.c_str() + start + 1, nullptr, 10));
      }
    }
    if (size_t p = st.raw_log.find("bytes smem"); p != std::string::npos) {
      size_t start = st.raw_log.rfind(' ', p - 2);
      if (start != std::string::npos) {
        st.smem_static_bytes = static_cast<uint32_t>(std::strtoul(st.raw_log.c_str() + start + 1, nullptr, 10));
      }
    }
  }
  std::error_code ec;
  std::filesystem::remove(ptx_path, ec);
  std::filesystem::remove(out_path, ec);
  return st;
}

}  // namespace tileir::cuda
