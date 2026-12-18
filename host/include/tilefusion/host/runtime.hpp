#pragma once

#include <tilefusion/common/hardware_profile.hpp>
#include <tilefusion/common/types.hpp>

#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>

namespace tilefusion::host {

struct BackendDisabled : std::runtime_error {
  using std::runtime_error::runtime_error;
};

class Stream {
 public:
  Stream() = default;  // Select the default queue for the operation.

 private:
  friend class HostRuntime;
  friend struct Access;
  explicit Stream(std::shared_ptr<void> handle) : handle_(std::move(handle)) {}
  std::shared_ptr<void> handle_;
};

// A view shares both the allocation and its completion event.
class Storage {
 public:
  [[nodiscard]] Device device() const noexcept { return device_; }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }
  [[nodiscard]] void* data() const noexcept { return allocation_.get(); }
  [[nodiscard]] Storage view(std::size_t offset, std::size_t bytes) const;

 private:
  friend class HostRuntime;
  friend struct Access;
  Storage(Device device, std::size_t bytes, std::shared_ptr<void> allocation, bool pinned = false)
      : device_(device), size_(bytes), allocation_(std::move(allocation)), pinned_(pinned) {}
  Device device_;
  std::size_t size_;
  std::shared_ptr<void> allocation_, event_;
  bool pinned_;
};

class HostRuntime {
 public:
  static HostRuntime& instance();
  HostRuntime(const HostRuntime&) = delete;
  HostRuntime& operator=(const HostRuntime&) = delete;

  [[nodiscard]] bool compiled(DeviceType type) const noexcept;
  [[nodiscard]] bool available(Device device) const;
  [[nodiscard]] common::HardwareProfile profile(Device device) const;
  common::HardwareProfile calibrate(Device device);

  [[nodiscard]] Storage allocate(Device device, std::size_t bytes);
  [[nodiscard]] Storage allocate_pinned(std::size_t bytes);
  [[nodiscard]] Stream create_stream(Device device);
  // Do not modify a source until the returned copy is ready.
  [[nodiscard]] Storage copy_async(const Storage& src, Device dst, Stream stream = {});
  [[nodiscard]] Storage pack_async(std::span<const Storage> parts, Device dst);
  [[nodiscard]] Storage cpu(const Storage& src);
  [[nodiscard]] float item(const Storage& scalar);  // One f32 value.
  [[nodiscard]] bool ready(const Storage& storage) const;
  void synchronize(const Storage& storage) const;
  void synchronize(const Stream& stream) const;
  [[nodiscard]] std::size_t host_syncs() const noexcept;  // Explicit HostRuntime waits.

 private:
  HostRuntime() = default;
};

}  // namespace tilefusion::host
