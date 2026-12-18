#pragma once

#include "internal/backend_iface.hpp"
#include "cuda_driver_abi.hpp"
#include "hardware_table.hpp"
#include "ptx/ptx_emitter.hpp"

namespace tilefusion::host::detail::cuda {

using namespace cuda_abi;

struct Target {
  Profile spec{};
  const ArchSpec* arch = nullptr;
  CUuuid uuid{};
  std::array<unsigned, 3> max_grid{};
  int default_shared{};

  unsigned block_threads(int warps) const;
  bool needs_optin(int static_bytes, int dynamic_bytes) const;
};

int parse_ordinal(std::string_view value);
int select_ordinal(std::optional<int> request, int visible_count);
Target probe(int ordinal, int driver_version, CUuuid uuid, const std::function<int(int)>& attribute,
             std::string_view device_name = {}, bool allow_tf32 = true);

// Keep the driver and primary context alive until the last module or handle is released.
struct Driver : DriverDispatch {
  Driver() = default;
  Driver(const Driver&) = delete;
  Driver& operator=(const Driver&) = delete;
  void* library = nullptr;
  CUcontext context = nullptr;
  CUdevice device{};
  Target target{};

  ~Driver();
  void check(CUresult result) const;
  void bind() const { check(cuCtxSetCurrent(context)); }
  int attribute(int key) const;
};

std::optional<int> requested_device();
std::shared_ptr<Driver> open_driver(std::optional<int> request);

struct Source {
  std::string text;
  std::array<unsigned, 3> grid{};
  int warps{}, stages{};

  [[nodiscard]] bool empty() const noexcept { return !grid[0] || !grid[1] || !grid[2]; }
};

struct Artifact {
  int warps{}, shared{};
  std::string entry, ptx;
};

#ifdef TILEFUSION_CUDA_USE_TTN
Source lower(const ScheduledKernel&, DType storage, bool allow_tf32 = false);
Source lower_split_k_reduce(std::size_t split_k, std::size_t elems, DType storage);
Source lower_batched(const BatchedKernelStep&, DType storage, bool allow_tf32 = false);
Source lower_external(const ExternalOp& op);
std::string key_for(const Source&, const Target&);
Artifact compile_or_load_ptx(const Source&, const Profile::CudaInfo&, const std::string& key);
#endif

struct CacheStats { std::size_t memory{}, disk{}, compiled{}; };
void record_memory_hit() noexcept;
CacheStats cache_stats();

class Cache {
 public:
  explicit Cache(std::shared_ptr<Driver> driver) : driver_(std::move(driver)) {}
#ifdef TILEFUSION_CUDA_USE_TTN
  Kernel compile(Source source);
#endif
  Kernel load_ptx(ptx::PtxKernel kernel);

 private:
  Kernel load_module_and_wrap(const Artifact& a, std::array<unsigned, 3> grid, bool append_ttn_scratch);

  std::shared_ptr<Driver> driver_;
  std::mutex mutex_;
  std::unordered_map<std::string, Kernel> kernels_;
};

}  // namespace tilefusion::host::detail::cuda
