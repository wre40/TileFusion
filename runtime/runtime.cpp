module tileir.runtime;

import std;

namespace tileir {
namespace {

uint8_t* alloc_host_zeroed(uint64_t bytes) {
  if (bytes == 0) return nullptr;
  const uint64_t sz = align_up(bytes, 64);
  void* p = ::operator new(sz, std::align_val_t{64});
  std::memset(p, 0, sz);
  return static_cast<uint8_t*>(p);
}

void free_host_aligned(uint8_t* p) noexcept {
  if (p) ::operator delete(p, std::align_val_t{64});
}

}  // namespace

Runtime::Runtime(CompiledGraph cg, std::unique_ptr<IBackend> backend,
                 std::unique_ptr<IProgram> program, uint32_t io_slots)
    : cg_(std::move(cg)),
      backend_(std::move(backend)),
      program_(std::move(program)),
      target_(backend_->profile()),
      io_slots_(std::max(1u, io_slots)) {
  const auto& mp = cg_.memory_plan;
  host_input_slab_ = alloc_host_zeroed(mp.input_slot_bytes * io_slots_);
  host_output_slab_ = alloc_host_zeroed(mp.output_slot_bytes * io_slots_);

  uint64_t max_state_bytes = 0;
  for (const auto& e : mp.state_manifest) {
    max_state_bytes = std::max(max_state_bytes, e.size_bytes);
  }
  state_staging_.resize(max_state_bytes, 0);
}

Runtime::~Runtime() {
  program_.reset();
  free_host_aligned(host_input_slab_);
  free_host_aligned(host_output_slab_);
}

Result<std::unique_ptr<Runtime>> Runtime::create(CompiledGraph graph,
                                                 std::unique_ptr<IBackend> backend,
                                                 uint32_t io_slots) {
  if (!backend) {
    return make_error(ErrorCode::RuntimeError, "Backend must not be null");
  }
  const uint32_t slots = std::max(1u, io_slots);
  auto prog = backend->instantiate(graph, slots);
  if (!prog) return std::unexpected(prog.error());
  return std::unique_ptr<Runtime>(
      new Runtime(std::move(graph), std::move(backend), std::move(*prog), slots));
}

void* Runtime::input_data(const std::string& name, uint32_t slot) {
  auto it = cg_.memory_plan.input_offsets.find(name);
  if (it == cg_.memory_plan.input_offsets.end()) return nullptr;
  return static_cast<void*>(host_input_slab_ + (slot % io_slots_) * cg_.memory_plan.input_slot_bytes +
                            it->second);
}

const void* Runtime::output_data(const std::string& name, uint32_t slot) const {
  auto it = cg_.memory_plan.output_offsets.find(name);
  if (it == cg_.memory_plan.output_offsets.end()) return nullptr;
  return static_cast<const void*>(
      host_output_slab_ + (slot % io_slots_) * cg_.memory_plan.output_slot_bytes + it->second);
}

Result<void> Runtime::import_state(const std::string& name, const float* logical_src) {
  for (const auto& e : cg_.memory_plan.state_manifest) {
    if (e.name == name) {
      transform_logical_to_physical(e, logical_src, state_staging_.data());
      return program_->write_state(e.offset_bytes, state_staging_.data(), e.size_bytes);
    }
  }
  return make_error(ErrorCode::RuntimeError, "Unknown state tensor: " + name);
}

Result<void> Runtime::export_state(const std::string& name, float* logical_dst) const {
  for (const auto& e : cg_.memory_plan.state_manifest) {
    if (e.name == name) {
      if (auto r = program_->read_state(e.offset_bytes, state_staging_.data(), e.size_bytes); !r) {
        return std::unexpected(r.error());
      }
      transform_physical_to_logical(e, state_staging_.data(), logical_dst);
      return {};
    }
  }
  return make_error(ErrorCode::RuntimeError, "Unknown state tensor: " + name);
}

void Runtime::run(uint32_t slot, std::span<const float> uniforms) {
  const uint32_t s = slot % io_slots_;
  const auto& mp = cg_.memory_plan;
  if (mp.input_slot_bytes > 0) {
    (void)program_->write_input(s, 0, host_input_slab_ + s * mp.input_slot_bytes,
                                mp.input_slot_bytes);
  }
  program_->execute(s, uniforms);
  if (mp.output_slot_bytes > 0) {
    (void)program_->read_output(s, 0, host_output_slab_ + s * mp.output_slot_bytes,
                                mp.output_slot_bytes);
  }
  program_->sync();
}

}  // namespace tileir
