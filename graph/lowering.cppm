export module tileir.graph.lowering;

import std;
export import tileir.graph.memory_plan;
export import tileir.pass;

export namespace tileir {

struct KernelLaunch {
  std::string name;
  KernelIR ir;
  std::vector<BufferRef> arg_refs;
  std::vector<int32_t> uniform_ids;  // Maps kernel scalar_idx -> Graph uniform_id
};

struct CompiledGraph {
  std::vector<std::string> uniform_names;
  MemoryPlan memory_plan;
  std::vector<KernelLaunch> launches;
  uint64_t max_local_scratch_bytes = 0;
};

// Schedules, memory-plans, lowers every GraphNode to TileIR, and runs PassManager.
Result<CompiledGraph> compile_graph(const Graph& g, const PassManager* pm = nullptr,
                                    const HardwareSpec& hw = HardwareSpec::default_cpu());

std::string dump_compiled_graph(const CompiledGraph& cg, bool show_kernels = false);

}  // namespace tileir
