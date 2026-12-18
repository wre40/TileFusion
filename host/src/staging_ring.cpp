#include <tilefusion/host/staging_ring.hpp>

import std;

namespace tilefusion::host {
namespace {

bool linked(const std::vector<std::pair<Device, Device>>& links, Device a, Device b) {
  return std::ranges::any_of(links, [&](const auto& link) {
    return link == std::pair{a, b} || link == std::pair{b, a};
  });
}

}  // namespace

void DeviceTopology::add_p2p_connect(Device a, Device b) {
  if (a != b && !has_p2p(a, b)) p2p_.emplace_back(a, b);
}

void DeviceTopology::add_uma_domain(Device a, Device b) {
  if (a != b && !shares_uma(a, b)) uma_.emplace_back(a, b);
}

bool DeviceTopology::has_p2p(Device a, Device b) const noexcept { return linked(p2p_, a, b); }

bool DeviceTopology::shares_uma(Device a, Device b) const noexcept {
  return (a.is_cpu() && b.is_cpu()) || linked(uma_, a, b);
}

ExchangeLinkKind DeviceTopology::classify_link(Device src, Device dst) const noexcept {
  if (src == dst) return ExchangeLinkKind::same_device;
  if (shares_uma(src, dst)) return ExchangeLinkKind::uma_zero_copy;
  if (has_p2p(src, dst)) return ExchangeLinkKind::p2p_direct;
  return ExchangeLinkKind::host_bridge;
}

PinnedStagingRing::PinnedStagingRing(Device target, std::size_t slots)
    : target_(target), slots_(std::max<std::size_t>(2, slots)) {
  if (target.is_meta() || target.index != 0) throw std::invalid_argument("invalid staging device");
}

void PinnedStagingRing::reserve(Slot& slot, std::size_t bytes, bool preallocating) {
  const auto capacity = slot.window ? slot.window->size() : 0;
  if (bytes <= capacity) return;
  if (capacity <= std::numeric_limits<std::size_t>::max() / 2)
    bytes = std::max(bytes, capacity * 2);
  slot.window = HostRuntime::instance().allocate_pinned(bytes);
  // The runtime retains both endpoints of any copy from the old allocation.
  slot.reader.reset();
  ++allocations_;
  if (capacity && !preallocating) ++growths_;
}

void PinnedStagingRing::preallocate(std::size_t bytes) {
  if (target_.is_cpu()) return;
  for (auto& slot : slots_) reserve(slot, bytes, true);
}

Storage PinnedStagingRing::stage(std::size_t bytes,
                                 const std::function<void(std::span<std::byte>)>& fill,
                                 Stream stream) {
  auto& runtime = HostRuntime::instance();
  if (target_.is_cpu()) {
    auto out = runtime.allocate(target_, bytes);
    fill({static_cast<std::byte*>(out.data()), bytes});
    return out;
  }
  if (!bytes) return runtime.allocate(target_, 0);

  auto& slot = slots_[cursor_];
  reserve(slot, bytes, false);
  if (slot.reader && !runtime.ready(*slot.reader)) runtime.synchronize(*slot.reader);
  auto src = slot.window->view(0, bytes);
  fill({static_cast<std::byte*>(src.data()), bytes});
  slot.reader = runtime.copy_async(src, target_, std::move(stream));
  cursor_ = (cursor_ + 1) % slots_.size();
  return *slot.reader;
}

void PinnedStagingRing::reset() noexcept {
  for (auto& slot : slots_) slot = {};
  cursor_ = 0;
}

}  // namespace tilefusion::host
