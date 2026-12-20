export module tileir.runtime.backend;

import std;
export import tileir.core;
export import tileir.ir;
export import tileir.graph;
import tileir.runtime.thread_pool;

export namespace tileir {

// Abstract compiled kernel executable produced by any Backend.
class ICompiledKernel {
 public:
  virtual ~ICompiledKernel() = default;
  virtual void invoke(void** buffers, const float* scalars, void* local_scratch) const = 0;

  // Optional parallel block-range execution for multi-threaded CPU dispatch.
  virtual uint32_t block_count() const noexcept { return 1; }
  virtual uint32_t block_count(const float* /*scalars*/) const noexcept { return block_count(); }
  virtual uint32_t block_grain() const noexcept { return 1; }
  virtual uint64_t local_scratch_bytes() const noexcept { return 0; }
  virtual void invoke_range(void** buffers, const float* scalars, void* local_scratch,
                            uint32_t blk_begin, uint32_t blk_end) const {
    if (blk_begin == 0 && blk_end > 0) invoke(buffers, scalars, local_scratch);
  }
};

// Instantiated, memory-resident TileIR program owned entirely by a Backend.
// The Backend allocates and manages all execution memory (State, Temp, I/O slots, scratch)
// and execution resources (CPU ThreadPool, GPU streams, etc.).
// The Host (Runtime) only transfers data in/out and triggers execution.
class IProgram {
 public:
  virtual ~IProgram() = default;
  virtual Result<void> write_input(uint32_t slot, uint64_t offset,
                                   const void* host_src, uint64_t bytes) = 0;
  virtual Result<void> read_output(uint32_t slot, uint64_t offset,
                                   void* host_dst, uint64_t bytes) const = 0;
  virtual Result<void> write_state(uint64_t offset,
                                   const void* host_src, uint64_t bytes) = 0;
  virtual Result<void> read_state(uint64_t offset,
                                  void* host_dst, uint64_t bytes) const = 0;
  virtual void execute(uint32_t slot, std::span<const float> uniforms) = 0;
  virtual void sync() const = 0;
};

// Abstract compilation & execution backend (CPU UJIT, Reference Interpreter, GPU PTX, ARM).
// Every backend — including CPU — is treated uniformly as a self-contained TileIR execution
// engine that owns its own device memory, scratch, and scheduling/threading resources.
class IBackend {
 public:
  virtual ~IBackend();
  virtual TargetProfile profile() const = 0;
  virtual const HardwareSpec& hardware_spec() const = 0;
  virtual Result<std::unique_ptr<ICompiledKernel>> compile(const KernelIR& ir) = 0;

  // Instantiate a full CompiledGraph into a backend-managed IProgram.
  virtual Result<std::unique_ptr<IProgram>> instantiate(const CompiledGraph& cg, uint32_t io_slots);

  // Backend-managed device memory & execution primitives (default: CPU aligned RAM + ThreadPool).
  virtual void* alloc_device(uint64_t bytes, uint64_t alignment = 64);
  virtual void free_device(void* ptr, uint64_t alignment = 64) noexcept;
  virtual Result<void> copy_h2d(void* dst_dev, const void* src_host, uint64_t bytes);
  virtual Result<void> copy_d2h(void* dst_host, const void* src_dev, uint64_t bytes) const;
  virtual void launch(const ICompiledKernel& kernel, void** device_bufs,
                      const float* host_scalars);
  virtual void sync() const {}

 protected:
  void ensure_cpu_scratch(uint64_t per_worker_bytes);

 private:
  uint8_t* cpu_scratch_ = nullptr;
  uint64_t cpu_scratch_stride_ = 0;
  uint32_t cpu_scratch_threads_ = 0;
};

}  // namespace tileir
