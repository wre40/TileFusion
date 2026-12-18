#include "cuda_driver.hpp"

#include <atomic>

namespace tilefusion::host::detail::cuda {
namespace {

#ifndef TILEFUSION_CUDA_USE_TTN
std::atomic<std::size_t> g_ptx_mem_hits{0};
#endif

std::uint64_t fnv1a_64(std::string_view s) noexcept {
  std::uint64_t h = 14695981039346656037ULL;
  for (unsigned char c : s) {
    h ^= c;
    h *= 1099511628211ULL;
  }
  return h;
}

std::string key_for_ptx(const ptx::PtxKernel& k, const Target& target) {
  return std::format("tf-ptx-v1:{}:sm{}:{},{},{}:{}:{}:{:016x}",
                     k.entry, target.spec.cuda->compute_capability,
                     k.grid[0], k.grid[1], k.grid[2], k.warps, k.shared, fnv1a_64(k.ptx));
}

}  // namespace

#ifndef TILEFUSION_CUDA_USE_TTN
void record_memory_hit() noexcept { g_ptx_mem_hits.fetch_add(1, std::memory_order_relaxed); }
CacheStats cache_stats() { return {g_ptx_mem_hits.load(std::memory_order_relaxed), 0, 0}; }
#endif

Kernel Cache::load_module_and_wrap(const Artifact& a, std::array<unsigned, 3> grid, bool append_ttn_scratch) {
  const auto& d = driver_;
  const auto& target = d->target;
  const auto threads = target.block_threads(a.warps);
  CUmodule module;
  d->check(d->cuModuleLoadDataEx(&module, a.ptx.c_str(), 0, nullptr, nullptr));
  Handle owner(module, [d](CUmodule m) {
    d->cuCtxSetCurrent(d->context);
    d->cuModuleUnload(m);
  });
  CUfunction fn;
  d->check(d->cuModuleGetFunction(&fn, module, a.entry.c_str()));
  int max_threads, static_bytes;
  d->check(d->cuFuncGetAttribute(&max_threads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn));
  if (std::cmp_greater(threads, max_threads))
    throw std::runtime_error(std::format("CUDA kernel needs {} threads but supports {}", threads, max_threads));
  d->check(d->cuFuncGetAttribute(&static_bytes, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn));
  if (target.needs_optin(static_bytes, a.shared))
    d->check(d->cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, a.shared));

  return [d, owner, fn, grid, threads, shared = a.shared, append_ttn_scratch](Args args, void* stream) {
    d->bind();
    constexpr std::size_t kStackCap = 16;
    const std::size_t extra = append_ttn_scratch ? 2 : 0;
    void* scratch = nullptr;
    auto invoke = [&](void** params) {
      for (std::size_t i = 0; i < args.size(); ++i) params[i] = const_cast<void**>(&args[i]);
      if (append_ttn_scratch) {
        params[args.size()] = &scratch;
        params[args.size() + 1] = &scratch;
      }
      d->check(d->cuLaunchKernel(fn, grid[0], grid[1], grid[2], threads, 1, 1, shared,
                                 static_cast<CUstream>(stream), params, nullptr));
    };
    if (args.size() + extra <= kStackCap) {
      std::array<void*, kStackCap> params;
      invoke(params.data());
    } else {
      std::vector<void*> params(args.size() + extra);
      invoke(params.data());
    }
  };
}

#ifdef TILEFUSION_CUDA_USE_TTN
Kernel Cache::compile(Source source) {
  if (source.empty()) return [](Args, void*) {};
  const auto& target = driver_->target;
  for (std::size_t axis = 0; axis < 3; ++axis) {
    if (source.grid[axis] > target.max_grid[axis])
      throw std::runtime_error("CUDA grid exceeds device limit");
  }
  if (!std::has_single_bit(static_cast<unsigned>(source.warps)) || source.stages <= 0)
    throw std::invalid_argument("TTN requires power-of-two warps and positive pipeline stages");
  target.block_threads(source.warps);
  const auto key = key_for(source, target);
  std::lock_guard lock(mutex_);
  if (auto hit = kernels_.find(key); hit != kernels_.end()) {
    record_memory_hit();
    return hit->second;
  }
  const auto a = compile_or_load_ptx(source, *target.spec.cuda, key);
  Kernel launch = load_module_and_wrap(a, source.grid, true);
  kernels_.emplace(key, launch);
  return launch;
}
#endif

Kernel Cache::load_ptx(ptx::PtxKernel kernel) {
  if (kernel.empty()) return [](Args, void*) {};
  const auto& target = driver_->target;
  for (std::size_t axis = 0; axis < 3; ++axis) {
    if (kernel.grid[axis] > target.max_grid[axis])
      throw std::runtime_error("CUDA grid exceeds device limit");
  }
  target.block_threads(kernel.warps);
  const auto key = key_for_ptx(kernel, target);
  std::lock_guard lock(mutex_);
  if (auto hit = kernels_.find(key); hit != kernels_.end()) {
    record_memory_hit();
    return hit->second;
  }
  Artifact a{kernel.warps, kernel.shared, std::move(kernel.entry), std::move(kernel.ptx)};
  Kernel launch = load_module_and_wrap(a, kernel.grid, false);
  kernels_.emplace(key, launch);
  return launch;
}

}  // namespace tilefusion::host::detail::cuda
