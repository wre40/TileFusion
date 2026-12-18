module tilefusion.opt;
import std;

namespace tilefusion {

std::vector<std::size_t> topo_order_alive(const KernelDAG& dag) {
  const std::size_t n = dag.nodes.size();
  std::map<std::size_t, std::size_t> producer_of;
  for (std::size_t i = 0; i < n; ++i) {
    if (!dag.nodes[i].alive) continue;
    for (auto out : dag.nodes[i].outputs) producer_of[out] = i;
  }

  std::vector<std::vector<std::size_t>> adj(n);
  std::vector<std::size_t> indeg(n, 0);
  for (std::size_t i = 0; i < n; ++i) {
    if (!dag.nodes[i].alive) continue;
    std::set<std::size_t> preds;
    for (auto in : dag.nodes[i].inputs) {
      if (auto it = producer_of.find(in); it != producer_of.end() && it->second != i) {
        preds.insert(it->second);
      }
    }
    indeg[i] = preds.size();
    for (auto p : preds) adj[p].push_back(i);
  }

  // Min-heap preserves original node order among independent nodes.
  std::priority_queue<std::size_t, std::vector<std::size_t>, std::greater<>> ready;
  for (std::size_t i = 0; i < n; ++i) {
    if (dag.nodes[i].alive && indeg[i] == 0) ready.push(i);
  }

  std::vector<std::size_t> order;
  while (!ready.empty()) {
    const auto u = ready.top();
    ready.pop();
    order.push_back(u);
    for (auto v : adj[u]) {
      if (--indeg[v] == 0) ready.push(v);
    }
  }
  return order;
}

bool optimize_dag(KernelDAG& dag, const common::HardwareProfile& hw, PassFlags flags,
                  OptStats* stats) {
  auto count_alive = [&] {
    std::size_t c = 0;
    for (const auto& n : dag.nodes) if (n.alive) ++c;
    return c;
  };
  if (stats) stats->steps_before += count_alive();

  bool topology_changed = false;
  if (flags.view_fold) topology_changed = fold_transposes(dag, stats) || topology_changed;

  // Alternating [TileIR Compute <-> Fusion] fixed-point loop.
  for (int iter = 0; iter < 4; ++iter) {
    bool changed = false;
    for (auto& node : dag.nodes) {
      if (!node.alive || node.is_external || node.is_multi_stage) continue;
      if (flags.payload_inline) changed = inline_payloads(node.program, stats) || changed;
      if (flags.l2_simplify) changed = simplify_l2(node.program, stats) || changed;
      if (flags.l1_simplify) changed = simplify_l1(node.program, stats) || changed;
    }
    if (flags.fusion && run_fusion(dag, hw, stats)) {
      topology_changed = true;
      changed = true;
    }
    if (!changed) break;
  }

  if (stats) stats->steps_after += count_alive();
  return topology_changed;
}

void shrink_arena(ArenaPlan& arena, const Graph& graph, const std::vector<KernelNode>& ordered_nodes,
                  const std::vector<std::size_t>& constant_buffers, std::size_t alignment) {
  const std::size_t nb = arena.buffers.size();
  const auto values = graph.values();
  std::vector<bool> skip(nb, false);
  for (std::size_t i = 0; i < nb; ++i) {
    if (arena.buffers[i].alias_of) skip[i] = true;
    else if (i < values.size() && std::holds_alternative<Input>(values[i].definition)) skip[i] = true;
  }
  for (auto cb : constant_buffers) {
    if (cb < nb) skip[cb] = true;
  }

  constexpr std::size_t none = std::numeric_limits<std::size_t>::max();
  std::vector<std::size_t> first_step(nb, none);
  std::vector<std::size_t> last_step(nb, 0);
  std::vector<bool> used(nb, false);

  for (std::size_t s = 0; s < ordered_nodes.size(); ++s) {
    for (auto b : ordered_nodes[s].outputs) {
      if (b >= nb || skip[b]) continue;
      used[b] = true;
      first_step[b] = std::min(first_step[b], s);
      last_step[b] = std::max(last_step[b], s);
    }
    for (auto b : ordered_nodes[s].inputs) {
      if (b >= nb || skip[b]) continue;
      used[b] = true;
      first_step[b] = std::min(first_step[b], s);
      last_step[b] = std::max(last_step[b], s);
    }
  }
  for (auto out : graph.outputs()) {
    std::size_t b = out.index();
    while (b < nb && arena.buffers[b].alias_of) b = *arena.buffers[b].alias_of;
    if (b >= nb || skip[b]) continue;
    used[b] = true;
    if (first_step[b] == none) first_step[b] = ordered_nodes.size();
    last_step[b] = ordered_nodes.size();
  }

  // Group allocated buffers by their defining step.
  std::vector<std::vector<std::size_t>> defs_at(ordered_nodes.size() + 1);
  for (std::size_t b = 0; b < nb; ++b) {
    arena.buffers[b].offset = std::nullopt;
    if (!skip[b] && used[b] && arena.buffers[b].bytes > 0 && first_step[b] != none) {
      defs_at[first_step[b]].push_back(b);
    }
  }

  struct Live { std::size_t end, last_use; };
  std::map<std::size_t, Live> live;
  arena.total_bytes = 0;

  for (std::size_t s = 0; s < defs_at.size(); ++s) {
    // Buffers whose last use was strictly before step `s` are free to reuse.
    std::erase_if(live, [&](const auto& entry) { return entry.second.last_use < s; });
    for (auto b : defs_at[s]) {
      const auto raw = arena.buffers[b].bytes;
      const auto rem = raw % alignment;
      const auto bytes = raw + (rem ? alignment - rem : 0);
      std::size_t cursor = 0;
      std::size_t best_gap = std::numeric_limits<std::size_t>::max();
      for (const auto& [start, blk] : live) {
        const auto gap = start - cursor;
        if (gap >= bytes && gap < best_gap) {
          arena.buffers[b].offset = cursor;
          best_gap = gap;
        }
        cursor = blk.end;
      }
      if (!arena.buffers[b].offset) arena.buffers[b].offset = cursor;
      const auto end = *arena.buffers[b].offset + bytes;
      live.emplace(*arena.buffers[b].offset, Live{end, last_step[b]});
      arena.total_bytes = std::max(arena.total_bytes, end);
    }
  }
}

}  // namespace tilefusion
