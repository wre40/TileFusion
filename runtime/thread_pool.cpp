module tileir.runtime.thread_pool;

import std;

namespace tileir {

namespace {

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#else
  std::this_thread::yield();
#endif
}

constexpr uint32_t kWorkerSpinIters = 16000;

const char* read_env_var(const char* name) {
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#elif defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
  const char* val = std::getenv(name);
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif
  return val;
}

uint32_t resolve_default_pool_threads() {
  unsigned hw = std::thread::hardware_concurrency();
  uint32_t nt = hw > 0 ? hw : 1u;
  if (const char* env = read_env_var("TILEIR_NUM_THREADS")) {
    int v = std::atoi(env);
    if (v >= 1) nt = std::max(nt, static_cast<uint32_t>(v));
  }
  return std::min(nt, 256u);
}

inline std::pair<uint32_t, uint32_t> compute_worker_range(
    uint32_t total, uint32_t grain, uint32_t active_nt, uint32_t worker_id) noexcept {
  if (worker_id >= active_nt) return {0u, 0u};
  const uint64_t g = std::max<uint32_t>(1u, grain);
  const uint64_t chunks = (static_cast<uint64_t>(total) + g - 1u) / g;
  const uint64_t q = chunks / active_nt;
  const uint64_t r = chunks % active_nt;
  const uint64_t w = worker_id;
  const uint64_t c_beg = w * q + std::min<uint64_t>(w, r);
  const uint64_t c_end = c_beg + q + (w < r ? 1u : 0u);
  const uint32_t begin = static_cast<uint32_t>(std::min<uint64_t>(total, c_beg * g));
  const uint32_t end = static_cast<uint32_t>(std::min<uint64_t>(total, c_end * g));
  return {begin, end};
}

}  // namespace

ThreadPool::ThreadPool(uint32_t num_threads)
    : num_threads_(std::max(1u, num_threads)) {
  if (num_threads_ > 1) {
    workers_.reserve(num_threads_ - 1);
    for (uint32_t w = 1; w < num_threads_; ++w) {
      workers_.emplace_back(&ThreadPool::worker_loop, this, w);
    }
  }
}

ThreadPool::~ThreadPool() {
  if (!workers_.empty()) {
    {
      std::lock_guard<std::mutex> lk(mtx_);
      stop_.store(true, std::memory_order_release);
      epoch_.fetch_add(1, std::memory_order_release);
    }
    cv_start_.notify_all();
    for (auto& t : workers_) {
      if (t.joinable()) t.join();
    }
  }
}

void ThreadPool::worker_loop(uint32_t worker_id) {
  uint64_t seen_epoch = 0;
  for (;;) {
    uint64_t cur = epoch_.load(std::memory_order_acquire);
    if (cur == seen_epoch) {
      for (uint32_t s = 0; s < kWorkerSpinIters; ++s) {
        cpu_relax();
        cur = epoch_.load(std::memory_order_acquire);
        if (cur != seen_epoch) break;
      }
    }
    if (cur == seen_epoch) {
      std::unique_lock<std::mutex> lk(mtx_);
      sleeping_workers_.fetch_add(1, std::memory_order_acq_rel);
      cv_start_.wait(lk, [&] {
        return epoch_.load(std::memory_order_acquire) != seen_epoch ||
               stop_.load(std::memory_order_acquire);
      });
      sleeping_workers_.fetch_sub(1, std::memory_order_acq_rel);
      cur = epoch_.load(std::memory_order_acquire);
    }
    if (stop_.load(std::memory_order_acquire)) return;
    seen_epoch = cur;

    TaskFn fn = cur_fn_;
    void* ctx = cur_ctx_;
    const auto [begin, end] = compute_worker_range(total_blocks_, grain_, active_threads_, worker_id);
    if (begin < end && fn) {
      fn(ctx, worker_id, begin, end);
    }

    active_workers_.fetch_sub(1, std::memory_order_release);
  }
}

void ThreadPool::parallel_for(uint32_t total_blocks, TaskFn fn, void* ctx,
                              uint32_t grain, uint32_t max_threads) {
  if (total_blocks == 0 || !fn) return;
  const uint32_t g = std::max<uint32_t>(1u, grain);
  const uint32_t nt = (max_threads > 0) ? std::min(num_threads_, max_threads) : num_threads_;
  const uint64_t chunks = (static_cast<uint64_t>(total_blocks) + g - 1u) / g;
  const uint32_t active_nt = static_cast<uint32_t>(std::min<uint64_t>(nt, chunks));

  if (active_nt <= 1 || busy_.test_and_set(std::memory_order_acquire)) {
    fn(ctx, 0, 0, total_blocks);
    return;
  }

  cur_fn_ = fn;
  cur_ctx_ = ctx;
  total_blocks_ = total_blocks;
  grain_ = g;
  active_threads_ = active_nt;
  active_workers_.store(num_threads_ - 1, std::memory_order_relaxed);
  epoch_.fetch_add(1, std::memory_order_acq_rel);

  if (sleeping_workers_.load(std::memory_order_acquire) > 0) {
    {
      std::lock_guard<std::mutex> lk(mtx_);
    }
    cv_start_.notify_all();
  }

  const auto [main_begin, main_end] = compute_worker_range(total_blocks, g, active_nt, 0);
  if (main_begin < main_end) {
    fn(ctx, 0, main_begin, main_end);
  }

  while (active_workers_.load(std::memory_order_acquire) != 0) {
    cpu_relax();
  }
  busy_.clear(std::memory_order_release);
}

ThreadPool& default_thread_pool() {
  static ThreadPool pool(resolve_default_pool_threads());
  return pool;
}

uint32_t resolve_num_threads(const TargetProfile& tp) {
  if (tp.backend == BackendKind::RefInterp) return 1;
  if (const char* env = read_env_var("TILEIR_NUM_THREADS")) {
    int v = std::atoi(env);
    if (v >= 1) return static_cast<uint32_t>(v);
  }
  return std::max(1u, tp.num_threads);
}

}  // namespace tileir
