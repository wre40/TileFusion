#include "cuda_driver.hpp"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <stdlib.h>  // _dupenv_s
#else
#include <dlfcn.h>
#endif

namespace tilefusion::host::detail::cuda {

Driver::~Driver() {
  if (context) cuDevicePrimaryCtxRelease_v2(device);
  if (!library) return;
#ifdef _WIN32
  FreeLibrary(static_cast<HMODULE>(library));
#else
  dlclose(library);
#endif
}

void Driver::check(CUresult result) const {
  if (result == CUDA_SUCCESS) return;
  const char* message = nullptr;
  cuGetErrorString(result, &message);
  throw std::runtime_error(std::format("CUDA driver {}: {}", result, message ? message : "unknown error"));
}

int Driver::attribute(int key) const {
  int value;
  check(cuDeviceGetAttribute(&value, key, device));
  return value;
}

std::optional<int> requested_device() {
#ifdef _WIN32
  char* value = nullptr;
  if (_dupenv_s(&value, nullptr, "TILEFUSION_CUDA_DEVICE"))
    throw std::runtime_error("cannot read TILEFUSION_CUDA_DEVICE");
  std::unique_ptr<char, decltype(&std::free)> storage(value, std::free);
#else
  const char* value = std::getenv("TILEFUSION_CUDA_DEVICE");
#endif
  if (!value) return std::nullopt;
  return parse_ordinal(value);
}

namespace {

// TF32 is enabled by default on supported NVIDIA GPUs (sm >= 80); set TILEFUSION_ALLOW_TF32=0 to force IEEE f32.
bool allow_tf32_env() {
#ifdef _WIN32
  char* value = nullptr;
  if (_dupenv_s(&value, nullptr, "TILEFUSION_ALLOW_TF32")) return true;
  std::unique_ptr<char, decltype(&std::free)> storage(value, std::free);
#else
  const char* value = std::getenv("TILEFUSION_ALLOW_TF32");
#endif
  return !value || std::string_view(value) != "0";
}

}  // namespace

std::shared_ptr<Driver> open_driver(std::optional<int> request) {
  auto d = std::make_shared<Driver>();
#ifdef _WIN32
  d->library = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  auto symbol = [&](const char* key) { return GetProcAddress(static_cast<HMODULE>(d->library), key); };
#else
  d->library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  auto symbol = [&](const char* key) { return dlsym(d->library, key); };
#endif
  if (!d->library) return {};
  auto resolve = [&](auto& fn, const char* key) {
    fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(symbol(key));
    if (!fn) throw std::runtime_error(std::string("missing CUDA entry point: ") + key);
  };
#define TF_DRIVER(name) resolve(d->name, #name)
  TF_DRIVER(cuInit);
  TF_DRIVER(cuDriverGetVersion);
  TF_DRIVER(cuDeviceGetCount);
  TF_DRIVER(cuDeviceGet);
  TF_DRIVER(cuDeviceGetName);
  TF_DRIVER(cuDeviceGetUuid_v2);
  TF_DRIVER(cuDeviceGetAttribute);
  TF_DRIVER(cuDevicePrimaryCtxRetain);
  TF_DRIVER(cuDevicePrimaryCtxRelease_v2);
  TF_DRIVER(cuCtxSetCurrent);
  TF_DRIVER(cuMemGetInfo_v2);
  TF_DRIVER(cuMemAlloc_v2);
  TF_DRIVER(cuMemFree_v2);
  TF_DRIVER(cuMemcpyHtoDAsync_v2);
  TF_DRIVER(cuMemcpyDtoHAsync_v2);
  TF_DRIVER(cuMemcpyDtoDAsync_v2);
  TF_DRIVER(cuMemsetD8_v2);
  TF_DRIVER(cuMemsetD8Async);
  TF_DRIVER(cuStreamCreate);
  TF_DRIVER(cuStreamDestroy_v2);
  TF_DRIVER(cuStreamSynchronize);
  TF_DRIVER(cuEventCreate);
  TF_DRIVER(cuEventDestroy_v2);
  TF_DRIVER(cuEventRecord);
  TF_DRIVER(cuEventQuery);
  TF_DRIVER(cuEventElapsedTime);
  TF_DRIVER(cuModuleLoadDataEx);
  TF_DRIVER(cuModuleUnload);
  TF_DRIVER(cuModuleGetFunction);
  TF_DRIVER(cuFuncGetAttribute);
  TF_DRIVER(cuFuncSetAttribute);
  TF_DRIVER(cuLaunchKernel);
  TF_DRIVER(cuGetErrorString);
  TF_DRIVER(cuStreamBeginCapture_v2);
  TF_DRIVER(cuStreamEndCapture);
  TF_DRIVER(cuGraphInstantiateWithFlags);
  TF_DRIVER(cuGraphLaunch);
  TF_DRIVER(cuGraphExecDestroy);
  TF_DRIVER(cuGraphDestroy);
  TF_DRIVER(cuMemHostAlloc);
  TF_DRIVER(cuMemFreeHost);
  TF_DRIVER(cuStreamWaitEvent);
#undef TF_DRIVER
  const auto init = d->cuInit(0);
  if (init == CUDA_ERROR_NO_DEVICE) return {};
  d->check(init);
  int count;
  d->check(d->cuDeviceGetCount(&count));
  if (!count) return {};
  const int ordinal = select_ordinal(request, count);
  d->check(d->cuDeviceGet(&d->device, ordinal));
  int version;
  CUuuid uuid;
  char name[256]{};
  d->check(d->cuDriverGetVersion(&version));
  d->check(d->cuDeviceGetUuid_v2(&uuid, d->device));
  d->check(d->cuDeviceGetName(name, sizeof(name), d->device));
  d->target = probe(ordinal, version, uuid, [&](int key) { return d->attribute(key); },
                    name, allow_tf32_env());
  d->check(d->cuDevicePrimaryCtxRetain(&d->context, d->device));
  d->bind();
  return d;
}

}  // namespace tilefusion::host::detail::cuda
