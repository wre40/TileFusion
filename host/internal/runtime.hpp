#pragma once

#include <tilefusion/host/runtime.hpp>
#include "internal/backend_iface.hpp"

namespace tilefusion::host {

struct Access {
  static void* raw(const Stream& stream) { return stream.handle_.get(); }
  static void* event(const Storage& value) { return value.event_.get(); }
  static bool pinned(const Storage& value) { return value.pinned_; }
  static void publish(Storage& value, const detail::Handle& done) { value.event_ = done; }
};

namespace detail {

Compute& compute(Device device);
Accelerator& accelerator();

// Retain every asynchronous reader and writer, even if its caller drops the result.
struct Flight {
  Stream stream;
  std::vector<Storage> buffers;
  Handle program;
  Handle done;
};
void retain(Flight flight);
Storage upload_source(const Storage& source);
void transfer(const Storage& src, const Storage& dst, void* queue);

}  // namespace detail
}  // namespace tilefusion::host
