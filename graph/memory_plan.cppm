export module tileir.graph.memory_plan;

import std;
export import tileir.graph.core;

export namespace tileir {

struct StateEntry {
  TensorId tensor_id = kInvalidTensor;
  std::string name;
  Shape logical_shape;
  Shape physical_shape;
  DType logical_dtype = DType::F32;
  DType physical_dtype = DType::F32;
  uint64_t offset_bytes = 0;
  uint64_t size_bytes = 0;
  std::vector<TransformStep> transforms;
};

struct MemoryPlan {
  uint64_t state_slab_bytes = 0;
  uint64_t temp_arena_bytes = 0;
  uint64_t naive_no_reuse_bytes = 0;
  uint64_t input_slot_bytes = 0;
  uint64_t output_slot_bytes = 0;

  std::vector<BufferRef> tensor_refs;
  std::vector<StateEntry> state_manifest;
  std::unordered_map<std::string, uint64_t> input_offsets;
  std::unordered_map<std::string, uint64_t> output_offsets;
};

MemoryPlan build_memory_plan(const Graph& g, const std::vector<NodeId>& schedule);

void transform_logical_to_physical(const StateEntry& e, const float* logical_src,
                                   uint8_t* phys_dst);
void transform_physical_to_logical(const StateEntry& e, const uint8_t* phys_src,
                                   float* logical_dst);

}  // namespace tileir
