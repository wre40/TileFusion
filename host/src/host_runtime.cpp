#include "internal/runtime.hpp"

namespace tilefusion::host {
namespace {

using namespace detail;
std::atomic<std::size_t> sync_count{0};

Compute* cpu_backend() {
#if TF_HAS_CPU
  static auto backend = make_cpu();
  return backend.get();
#else
  return nullptr;
#endif
}

Accelerator* gpu_backend() {
#if TF_HAS_CUDA
  static auto backend = make_cuda();
  return backend.get();
#else
  return nullptr;
#endif
}

struct Profiles {
  std::mutex mutex;
  std::map<DeviceType, Profile::EffectiveLimits> measured;
};

Profiles& profiles() {
  static Profiles values;
  return values;
}

// Events are immutable. A later cross-stream read extends the lifetime through
// its own Flight, not by re-recording the event of the original producer.
struct Pending {
  std::mutex mutex;
  std::vector<Flight> flights;

  ~Pending() {
    for (auto& f : flights) {
      try {
        accelerator().synchronize(Access::raw(f.stream));
      } catch (...) {
        // A failed device at process shutdown cannot be recovered here.
      }
    }
  }
};

}  // namespace

namespace detail {

Compute& compute(Device device) {
  if (!HostRuntime::instance().compiled(device.type))
    throw BackendDisabled("compute backend disabled");
  auto* backend = device.is_cpu() ? cpu_backend() : gpu_backend();
  if (device.index != 0 || !backend) throw std::invalid_argument("device unavailable");
  return *backend;
}

Accelerator& accelerator() {
  return static_cast<Accelerator&>(compute(Device::cuda()));
}

void retain(Flight flight) {
  static Pending pending;
  std::scoped_lock lock(pending.mutex);
  std::erase_if(pending.flights, [](const Flight& f) { return accelerator().ready(f.done.get()); });
  pending.flights.push_back(std::move(flight));
}

Storage upload_source(const Storage& source) {
  if (!source.device().is_cpu() || Access::pinned(source)) return source;
  auto staging = HostRuntime::instance().allocate_pinned(source.size());
  std::memcpy(staging.data(), source.data(), source.size());
  return staging;
}

void transfer(const Storage& src, const Storage& dst, void* queue) {
  auto& gpu = accelerator();
  if (auto* event = Access::event(src)) gpu.wait(queue, event);
  using Copy = Accelerator::Copy;
  const auto kind = src.device().is_cpu() ? Copy::upload
                    : dst.device().is_cpu() ? Copy::download : Copy::device;
  if (src.size()) gpu.copy(kind, dst.data(), src.data(), src.size(), queue);
}

}  // namespace detail

Storage Storage::view(std::size_t offset, std::size_t bytes) const {
  if (offset > size_ || bytes > size_ - offset) throw std::out_of_range("storage view");
  auto part = *this;
  part.size_ = bytes;
  if (offset) part.allocation_ = {allocation_, static_cast<std::byte*>(data()) + offset};
  return part;
}

HostRuntime& HostRuntime::instance() {
  static HostRuntime runtime;
  return runtime;
}

bool HostRuntime::compiled(DeviceType type) const noexcept {
#if TF_HAS_CPU
  if (type == DeviceType::cpu) return true;
#endif
#if TF_HAS_CUDA
  if (type == DeviceType::cuda) return true;
#endif
  (void)type;
  return false;
}

bool HostRuntime::available(Device device) const {
  return device.index == 0 && (device.is_cpu() ? cpu_backend() != nullptr
                                               : device.is_cuda() && gpu_backend());
}

common::HardwareProfile HostRuntime::profile(Device device) const {
  auto result = detail::compute(device).profile();
  auto& cache = profiles();
  std::scoped_lock lock(cache.mutex);
  if (auto it = cache.measured.find(device.type); it != cache.measured.end())
    result.level1 = it->second;
  return result;
}

common::HardwareProfile HostRuntime::calibrate(Device device) {
  auto& backend = detail::compute(device);
  auto result = backend.profile();
  result.level1 = backend.calibrate();
  auto& cache = profiles();
  std::scoped_lock lock(cache.mutex);
  cache.measured[device.type] = *result.level1;
  return result;
}

Storage HostRuntime::allocate(Device device, std::size_t bytes) {
  if (device == Device::cpu()) {
    auto* p = ::operator new(bytes, std::align_val_t{64});
    return {device, bytes, {p, [](void* ptr) { ::operator delete(ptr, std::align_val_t{64}); }}};
  }
  if (device != Device::cuda()) throw std::invalid_argument("invalid device");
  return {device, bytes, detail::accelerator().allocate(std::max<std::size_t>(1, bytes))};
}

Storage HostRuntime::allocate_pinned(std::size_t bytes) {
  return {Device::cpu(), bytes, detail::accelerator().pinned(std::max<std::size_t>(1, bytes)), true};
}

Stream HostRuntime::create_stream(Device device) {
  if (device == Device::cpu()) return {};
  if (device != Device::cuda()) throw std::invalid_argument("invalid device");
  return Stream(detail::accelerator().stream());
}

Storage HostRuntime::copy_async(const Storage& src, Device dst, Stream stream) {
  if (src.device().is_cpu() && dst == Device::cpu()) {
    synchronize(src);
    auto result = allocate(dst, src.size());
    std::memcpy(result.data(), src.data(), src.size());
    return result;
  }
  auto result = dst == Device::cpu() ? allocate_pinned(src.size()) : allocate(dst, src.size());
  auto source = detail::upload_source(src);
  if (!stream.handle_) stream = create_stream(Device::cuda());
  try {
    detail::transfer(source, result, stream.handle_.get());
    result.event_ = detail::accelerator().record(stream.handle_.get());
    detail::retain({stream, {source, result}, {}, result.event_});
  } catch (...) {
    // If publication failed, no lease protects the submitted copy.
    synchronize(stream);
    throw;
  }
  return result;
}

Storage HostRuntime::pack_async(std::span<const Storage> parts, Device dst) {
  std::size_t bytes = 0;
  for (const auto& part : parts) {
    if (part.device() != dst && !part.device().is_cpu())
      throw std::invalid_argument("cannot pack across devices");
    if (part.size() > std::numeric_limits<std::size_t>::max() - bytes)
      throw std::overflow_error("packed size");
    bytes += part.size();
  }
  auto result = allocate(dst, bytes);
  std::size_t offset = 0;
  if (dst.is_cpu()) {
    for (auto& part : parts) {
      synchronize(part);
      std::memcpy(static_cast<std::byte*>(result.data()) + offset, part.data(), part.size());
      offset += part.size();
    }
    return result;
  }
  auto stream = create_stream(dst);
  std::vector<Storage> leases{result};
  try {
    for (auto& part : parts) {
      auto& source = leases.emplace_back(detail::upload_source(part));
      detail::transfer(source, result.view(offset, part.size()), stream.handle_.get());
      offset += part.size();
    }
    result.event_ = detail::accelerator().record(stream.handle_.get());
    detail::retain({stream, std::move(leases), {}, result.event_});
    return result;
  } catch (...) {
    synchronize(stream);
    throw;
  }
}

Storage HostRuntime::cpu(const Storage& src) {
  auto result = src.device().is_cpu() ? src : copy_async(src, Device::cpu());
  synchronize(result);
  return result;
}

float HostRuntime::item(const Storage& scalar) {
  if (scalar.size() != sizeof(float)) throw std::invalid_argument("expected one f32");
  float value;
  std::memcpy(&value, cpu(scalar).data(), sizeof(value));
  return value;
}

bool HostRuntime::ready(const Storage& storage) const {
  return !storage.event_ || detail::accelerator().ready(storage.event_.get());
}

void HostRuntime::synchronize(const Storage& storage) const {
  if (!storage.event_) return;
  auto& gpu = detail::accelerator();
  auto stream = gpu.stream();
  gpu.wait(stream.get(), storage.event_.get());
  sync_count.fetch_add(1, std::memory_order_relaxed);
  gpu.synchronize(stream.get());
}

void HostRuntime::synchronize(const Stream& stream) const {
  if (!stream.handle_) return;
  sync_count.fetch_add(1, std::memory_order_relaxed);
  detail::accelerator().synchronize(stream.handle_.get());
}

std::size_t HostRuntime::host_syncs() const noexcept {
  return sync_count.load(std::memory_order_relaxed);
}

}  // namespace tilefusion::host
