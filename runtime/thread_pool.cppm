export module tileir.runtime.thread_pool;

import std;
import tileir.core;

export namespace tileir {

// Zero-allocation persistent thread pool for parallelizing Scope::Block Map ranges.
// Uses hybrid atomic spin-wait + condition_variable fallback for sub-microsecond dispatch
// during active compute and zero CPU usage when idle.
class ThreadPool {
 public:
  using TaskFn = void (*)(void* ctx, uint32_t worker_id, uint32_t begin, uint32_t end);

  explicit ThreadPool(uint32_t num_threads);
  ~ThreadPool();

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  uint32_t num_threads() const noexcept { return num_threads_; }

  // Dispatches [0, total_blocks) across up to max_threads (0 = pool default), aligning
  // partition boundaries to `grain`. If the pool is already busy (nested or concurrent
  // invocation), falls back synchronously on the calling thread to prevent oversubscription.
  void parallel_for(uint32_t total_blocks, TaskFn fn, void* ctx,
                    uint32_t grain = 1, uint32_t max_threads = 0);

 private:
  void worker_loop(uint32_t worker_id);

  uint32_t num_threads_ = 1;
  std::vector<std::thread> workers_;

  std::mutex mtx_;
  std::condition_variable cv_start_;

  alignas(64) std::atomic_flag busy_{};
  alignas(64) std::atomic<uint64_t> epoch_{0};
  alignas(64) std::atomic<uint32_t> active_workers_{0};
  alignas(64) std::atomic<uint32_t> sleeping_workers_{0};
  std::atomic<bool> stop_{false};

  uint32_t total_blocks_ = 0;
  uint32_t grain_ = 1;
  uint32_t active_threads_ = 1;
  TaskFn cur_fn_ = nullptr;
  void* cur_ctx_ = nullptr;
};

// Process-wide shared thread pool reused by Runtime instances and standalone CompiledKernels.
ThreadPool& default_thread_pool();

// Resolves desired thread count from TILEIR_NUM_THREADS env var or TargetProfile.
uint32_t resolve_num_threads(const TargetProfile& tp);

}  // namespace tileir
