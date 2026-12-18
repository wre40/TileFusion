#include "thread_pool.hpp"

namespace tilefusion::host::detail::cpu {

ThreadPool::ThreadPool(unsigned count) {
  try {
    for (unsigned i = 1; i < count; ++i) workers_.emplace_back([this] { worker(); });
  } catch (...) {
    stop();
    throw;
  }
}

ThreadPool::~ThreadPool() { stop(); }

void ThreadPool::stop() {
  range_work_ = nullptr;
  generation_.fetch_add(1, std::memory_order_release);
  generation_.notify_all();
  for (auto& w : workers_) w.join();
}

void ThreadPool::drain() {
  const size_t denom = 2 * threads();
  try {
    size_t cur = next_.load(std::memory_order_relaxed);
    while (cur < count_) {
      size_t chunk = (count_ - cur) / denom;
      chunk = std::clamp<size_t>(chunk, 1, max_chunk_);
      const size_t end = std::min(count_, cur + chunk);
      if (next_.compare_exchange_weak(cur, end, std::memory_order_relaxed)) {
        (*range_work_)(cur, end);
        cur = next_.load(std::memory_order_relaxed);
      }
    }
  } catch (...) {
    std::lock_guard lock(errors_);
    if (!failure_) failure_ = std::current_exception();
    next_.store(count_, std::memory_order_relaxed);
  }
}

void ThreadPool::worker() {
  for (size_t seen = 0;;) {
    // Adjacent launches usually arrive within a few microseconds. Park for longer gaps.
    for (int i = 0; i < 1024 && generation_.load(std::memory_order_relaxed) == seen; ++i) {
      __builtin_ia32_pause();
    }
    generation_.wait(seen, std::memory_order_acquire);
    seen = generation_.load(std::memory_order_relaxed);
    if (!range_work_) return;
    drain();
    if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) pending_.notify_one();
  }
}

void ThreadPool::run_range(size_t count, const std::function<void(size_t, size_t)>& work,
                           size_t max_chunk) {
  if (!count) return;
  if (count <= 1 || workers_.empty()) {
    work(0, count);
    return;
  }
  std::lock_guard dispatch(dispatch_);
  range_work_ = &work;
  count_ = count;
  max_chunk_ = max_chunk ? max_chunk : std::max<size_t>(1, count / (2 * threads()));
  next_.store(0, std::memory_order_relaxed);
  pending_.store(workers_.size(), std::memory_order_relaxed);
  failure_ = nullptr;
  generation_.fetch_add(1, std::memory_order_release);
  generation_.notify_all();
  drain();
  for (auto n = pending_.load(); n != 0; n = pending_.load()) pending_.wait(n);
  if (failure_) std::rethrow_exception(failure_);
}

void ThreadPool::run(size_t count, const std::function<void(size_t)>& work) {
  run_range(count, [&](size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i) work(i);
  }, 1);
}

}  // namespace tilefusion::host::detail::cpu
