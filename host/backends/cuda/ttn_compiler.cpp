#include "cuda_driver.hpp"
#include "sha256.hpp"
#include <ttn.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <stdlib.h>  // _wdupenv_s
#else
#include <dlfcn.h>
#endif

namespace tilefusion::host::detail::cuda {
namespace {

namespace fs = std::filesystem;
std::atomic_size_t memory_hits{}, disk_hits{}, compiled{};

fs::path ttn_directory() {
#ifdef _WIN32
  HMODULE module;
  const auto flags = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
  if (!GetModuleHandleExW(flags, reinterpret_cast<LPCWSTR>(&ttn_compile), &module))
    throw std::runtime_error("cannot locate loaded TTN library");
  std::wstring path(32768, L'\0');
  const auto length = GetModuleFileNameW(module, path.data(), static_cast<DWORD>(path.size()));
  if (!length || length >= path.size()) throw std::runtime_error("cannot resolve TTN library path");
  path.resize(length);
  return fs::path(path).parent_path();
#else
  Dl_info info{};
  if (!dladdr(reinterpret_cast<const void*>(&ttn_compile), &info))
    throw std::runtime_error("cannot locate loaded TTN library");
  return fs::absolute(info.dli_fname).parent_path();
#endif
}

struct Libdevice { std::string path, digest; };

const Libdevice& libdevice() {
  static const auto value = [] {
    const auto file = ttn_directory() / "libdevice.10.bc";
    const auto name = file.u8string();
    std::string path(reinterpret_cast<const char*>(name.data()), name.size());
    std::ifstream input(file, std::ios::binary);
    if (input.peek() == std::char_traits<char>::eof())
      throw std::runtime_error("missing or empty CUDA libdevice: " + path);
    Sha256 hash;
    std::array<char, 16384> block;
    while (input.read(block.data(), block.size()) || input.gcount())
      hash.update(block.data(), input.gcount());
    if (!input.eof() || input.bad()) throw std::runtime_error("cannot read CUDA libdevice: " + path);
    return Libdevice{std::move(path), hash.hex_digest()};
  }();
  return value;
}

Artifact compile_ttir(const Source& source, const Profile::CudaInfo& info) {
  ttn_options opts{};
  ttn_default_options(&opts);
  opts.capability = info.compute_capability;
  opts.ptx_version = info.ptx_version;
  opts.num_warps = source.warps;
  opts.num_stages = source.stages;
  opts.libdevice_path = libdevice().path.c_str();
  opts.line_info = 0;
  opts.run_ttir_passes = 1;
  ttn_result result{};
  std::unique_ptr<ttn_result, decltype(&ttn_result_free)> cleanup(&result, ttn_result_free);
  if (ttn_compile(source.text.data(), source.text.size(), &opts, &result))
    throw std::runtime_error(result.error ? result.error : "TTN compilation failed");
  if (result.global_scratch_size || result.profile_scratch_size)
    throw std::runtime_error("TTN kernel requires unsupported launch scratch");
  ++compiled;
  return {result.num_warps, result.shared, result.kernel_name, {result.ptx, result.ptx_size}};
}

std::string digest(const Artifact& a) {
  Sha256 hash;
  hash.update_pod(a.warps);
  hash.update_pod(a.shared);
  hash.update_pod(a.entry.size());
  hash.update_str(a.entry);
  hash.update_str(a.ptx);
  return hash.hex_digest();
}

}  // namespace

std::string key_for(const Source& source, const Target& target) {
  const auto& info = *target.spec.cuda;
  Sha256 hash;
  hash.update_str("tf-ttir-v3");
  hash.update_str(ttn_triton_version());
  hash.update_str(TF_TTN_SHA256);
  hash.update_str(libdevice().digest);
  hash.update_pod(target.uuid.bytes);
  hash.update_pod(info.compute_capability);
  hash.update_pod(info.driver_version);
  hash.update_pod(info.ptx_version);
  hash.update_pod(source.warps);
  hash.update_pod(source.stages);
  hash.update_pod(source.grid);
  hash.update_str(source.text);
  return hash.hex_digest();
}

// Disk persistence is opt-in. Validate the complete artifact before invoking the driver.
Artifact compile_or_load_ptx(const Source& source, const Profile::CudaInfo& info,
                             const std::string& key) {
#ifdef _WIN32
  wchar_t* dir = nullptr;
  if (_wdupenv_s(&dir, nullptr, L"TILEFUSION_CUDA_CACHE_DIR")) throw std::runtime_error("CUDA cache path");
  std::unique_ptr<wchar_t, decltype(&std::free)> storage(dir, std::free);
#else
  const char* dir = std::getenv("TILEFUSION_CUDA_CACHE_DIR");
#endif
  if (!dir || !*dir) return compile_ttir(source, info);
  fs::create_directories(dir);
  const auto path = fs::path(dir) / (key + ".ptx");
  {
    std::ifstream file(path, std::ios::binary);
    Artifact a{};
    std::string id, sum;
    if (file >> id >> sum >> a.warps >> a.shared >> a.entry && id == key && file.get() == '\n') {
      a.ptx.assign(std::istreambuf_iterator<char>(file), {});
      if (sum == digest(a) && !a.ptx.empty() && a.warps > 0 && a.shared >= 0) {
        ++disk_hits;
        return a;
      }
    }
  }
  auto a = compile_ttir(source, info);
  auto temp = path;
  temp += std::format(".{}.tmp", std::random_device{}());
  {
    std::ofstream f(temp, std::ios::binary);
    f << key << ' ' << digest(a) << ' ' << a.warps << ' ' << a.shared << ' ' << a.entry << '\n' << a.ptx;
    f.close();
    if (!f) {
      fs::remove(temp);
      throw std::runtime_error("failed to write CUDA cache entry");
    }
  }
  std::error_code error;
  fs::rename(temp, path, error);
  if (error) {
    fs::remove(temp);
    if (!fs::exists(path)) throw std::system_error(error, "publish PTX");
  }
  return a;
}

void record_memory_hit() noexcept { ++memory_hits; }
CacheStats cache_stats() { return {memory_hits.load(), disk_hits.load(), compiled.load()}; }

}  // namespace tilefusion::host::detail::cuda
