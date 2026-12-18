#pragma once

#include "internal/backend_iface.hpp"

namespace tilefusion::host::detail::cpu {

using std::size_t;

// One synchronous job at a time. The calling thread also drains the queue.
class ThreadPool {
 public:
  explicit ThreadPool(unsigned count);
  ~ThreadPool();
  void run(size_t count, const std::function<void(size_t)>& work);
  // Guided dynamic range scheduling: claims larger contiguous spans early for cache
  // locality and low contention, tapering down to 1 to prevent heterogeneous tail lag.
  void run_range(size_t count, const std::function<void(size_t, size_t)>& work,
                 size_t max_chunk = 0);
  size_t threads() const { return workers_.size() + 1; }

 private:
  void drain();
  void worker();
  void stop();

  std::mutex dispatch_, errors_;
  const std::function<void(size_t, size_t)>* range_work_ = nullptr;
  size_t count_ = 0;
  size_t max_chunk_ = 1;
  std::exception_ptr failure_;
  std::vector<std::thread> workers_;
  alignas(64) std::atomic<size_t> generation_{0};
  alignas(64) std::atomic<size_t> next_{0};
  alignas(64) std::atomic<size_t> pending_{0};
};

}  // namespace tilefusion::host::detail::cpu
