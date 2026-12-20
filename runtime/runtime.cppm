export module tileir.runtime;

import std;
export import tileir.graph;
export import tileir.runtime.backend;
export import tileir.runtime.thread_pool;

export namespace tileir {

// Pure Host-side Runtime facade over an opaque Backend-owned IProgram.
// All execution memory (StateSlab, TempArena, Device I/O, Scratch) and threading/stream
// execution live strictly inside the Backend; the Host only stages data in/out and invokes run().
class Runtime {
 public:
  static Result<std::unique_ptr<Runtime>> create(CompiledGraph graph,
                                                 std::unique_ptr<IBackend> backend,
                                                 uint32_t io_slots = 2);

  ~Runtime();
  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;

  // Host-side I/O buffers for the given slot (zero-alloc across run() calls).
  void* input_data(const std::string& name, uint32_t slot = 0);
  const void* output_data(const std::string& name, uint32_t slot = 0) const;
  float* input_ptr(const std::string& name, uint32_t slot = 0) { return static_cast<float*>(input_data(name, slot)); }
  const float* output_ptr(const std::string& name, uint32_t slot = 0) const { return static_cast<const float*>(output_data(name, slot)); }

  // Direct Host-to-Backend / Backend-to-Host state transfer (with logical<->physical layout transform).
  Result<void> import_state(const std::string& name, const float* logical_src);
  Result<void> export_state(const std::string& name, float* logical_dst) const;

  // Transfers slot inputs to backend, executes the TileIR program, and reads slot outputs back.
  // Performs zero dynamic heap allocations.
  void run(uint32_t slot = 0, std::span<const float> uniforms = {});

  // Explicit backend synchronization barrier.
  void sync() const { program_->sync(); }

  const CompiledGraph& compiled_graph() const noexcept { return cg_; }
  const TargetProfile& target() const noexcept { return target_; }
  const HardwareSpec& hardware_spec() const noexcept { return backend_->hardware_spec(); }

 private:
  Runtime(CompiledGraph cg, std::unique_ptr<IBackend> backend,
          std::unique_ptr<IProgram> program, uint32_t io_slots);

  CompiledGraph cg_;
  std::unique_ptr<IBackend> backend_;
  std::unique_ptr<IProgram> program_;
  TargetProfile target_;
  uint32_t io_slots_ = 2;

  // Pure Host-side I/O buffers (zero device pointers in Runtime).
  uint8_t* host_input_slab_ = nullptr;
  uint8_t* host_output_slab_ = nullptr;
  mutable std::vector<uint8_t> state_staging_;
};

}  // namespace tileir
