module tileir.graph.lowering;

import std;
import tileir.graph.fusion;
import tileir.graph.scheduler;

namespace tileir {

Result<CompiledGraph> compile_graph(const Graph& raw_g, const PassManager* pm,
                                    const HardwareSpec& hw) {
  Graph g = fuse_graph(raw_g, hw);
  CompiledGraph cg;
  cg.uniform_names = g.uniform_names;
  std::vector<NodeId> order = schedule_min_peak_memory(g);
  cg.memory_plan = build_memory_plan(g, order);

  PassManager default_pm = PassManager::middle_end_pipeline(hw);
  const PassManager& active_pm = pm ? *pm : default_pm;

  cg.launches.reserve(order.size());
  for (NodeId nid : order) {
    const GraphNode& nd = g.nodes[nid];
    KernelLaunch launch;
    launch.name = nd.name;
    launch.ir = nd.ir;
    launch.uniform_ids = nd.uniform_ids;

    if (auto opt_res = active_pm.run(launch.ir); !opt_res) {
      return std::unexpected(opt_res.error());
    }
    if (!launch.ir.schedule.has_value()) {
      launch.ir.schedule = solve_schedule(launch.ir, hw).config;
    }

    for (TensorId tid : nd.inputs) launch.arg_refs.push_back(cg.memory_plan.tensor_refs[tid]);
    for (TensorId tid : nd.outputs) launch.arg_refs.push_back(cg.memory_plan.tensor_refs[tid]);
    for (TensorId tid : nd.mutates) launch.arg_refs.push_back(cg.memory_plan.tensor_refs[tid]);

    cg.max_local_scratch_bytes = std::max(cg.max_local_scratch_bytes, launch.ir.local_bytes);
    cg.launches.push_back(std::move(launch));
  }

  return cg;
}

std::string dump_compiled_graph(const CompiledGraph& cg, bool show_kernels) {
  std::string out;
  const auto& mp = cg.memory_plan;
  double saved = (mp.naive_no_reuse_bytes > 0)
                     ? 100.0 * (1.0 - static_cast<double>(mp.temp_arena_bytes) /
                                          static_cast<double>(mp.naive_no_reuse_bytes))
                     : 0.0;
  out += "=== TileIR CompiledGraph ===\n";
  out += std::format(
      "[MemoryPlan]\n"
      "  StateSlab      : {} B\n"
      "  TempArena      : {} B  (no_reuse={} B, saved={:.1f}%)\n"
      "  InputSlot      : {} B / slot\n"
      "  OutputSlot     : {} B / slot\n"
      "  MaxLocalScratch: {} B\n",
      mp.state_slab_bytes, mp.temp_arena_bytes, mp.naive_no_reuse_bytes, saved,
      mp.input_slot_bytes, mp.output_slot_bytes, cg.max_local_scratch_bytes);

  if (!cg.uniform_names.empty()) {
    out += "[Uniforms] ";
    for (size_t i = 0; i < cg.uniform_names.size(); ++i) {
      if (i) out += ", ";
      out += "@" + cg.uniform_names[i];
    }
    out += "\n";
  }

  out += "\n[Schedule & Buffer Bindings]\n";
  for (size_t i = 0; i < cg.launches.size(); ++i) {
    const auto& l = cg.launches[i];
    out += std::format("  [{:2d}] @{:<18s} args=[", i, l.name);
    for (size_t j = 0; j < l.arg_refs.size(); ++j) {
      if (j) out += ", ";
      const auto& r = l.arg_refs[j];
      const char* k = (r.kind == TensorKind::Input) ? "In"
                      : (r.kind == TensorKind::Output) ? "Out"
                      : (r.kind == TensorKind::State) ? "State" : "Temp";
      out += std::format("{}+{}", k, r.offset_bytes);
    }
    out += "]";
    if (!l.uniform_ids.empty()) {
      out += " uniforms=[";
      for (size_t j = 0; j < l.uniform_ids.size(); ++j) {
        if (j) out += ",";
        out += cg.uniform_names[l.uniform_ids[j]];
      }
      out += "]";
    }
    out += "\n";
    if (show_kernels) out += dump_ir(l.ir) + "\n";
  }
  return out;
}

}  // namespace tileir
