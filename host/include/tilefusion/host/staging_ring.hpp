#pragma once

#include <tilefusion/host/runtime.hpp>

#include <cstddef>
#include <functional>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace tilefusion::host {

enum class ExchangeLinkKind { same_device, uma_zero_copy, p2p_direct, host_bridge };

class DeviceTopology {
 public:
  void add_p2p_connect(Device a, Device b);
  void add_uma_domain(Device a, Device b);
  [[nodiscard]] bool has_p2p(Device a, Device b) const noexcept;
  [[nodiscard]] bool shares_uma(Device a, Device b) const noexcept;
  [[nodiscard]] ExchangeLinkKind classify_link(Device src, Device dst) const noexcept;

 private:
  std::vector<std::pair<Device, Device>> p2p_, uma_;
};

// Single producer. Fill runs synchronously and must not retain the span. The
// result owns independent storage; only the upload windows are recycled.
class PinnedStagingRing {
 public:
  explicit PinnedStagingRing(Device target = Device::cpu(), std::size_t slots = 2);
  PinnedStagingRing(const PinnedStagingRing&) = delete;
  PinnedStagingRing& operator=(const PinnedStagingRing&) = delete;

  [[nodiscard]] Storage stage(std::size_t bytes,
                              const std::function<void(std::span<std::byte>)>& fill,
                              Stream stream = {});
  void preallocate(std::size_t bytes);
  void reset() noexcept;

  [[nodiscard]] Device target_device() const noexcept { return target_; }
  [[nodiscard]] std::size_t num_slots() const noexcept { return slots_.size(); }
  [[nodiscard]] std::size_t alloc_count() const noexcept { return allocations_; }
  [[nodiscard]] std::size_t staging_realloc_count() const noexcept { return growths_; }

 private:
  struct Slot {
    std::optional<Storage> window;
    std::optional<Storage> reader;
  };
  void reserve(Slot& slot, std::size_t bytes, bool preallocating);

  Device target_;
  std::vector<Slot> slots_;
  std::size_t cursor_ = 0, allocations_ = 0, growths_ = 0;
};

}  // namespace tilefusion::host
