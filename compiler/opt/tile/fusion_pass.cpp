module tilefusion.opt;
import std;

namespace tilefusion {
namespace {

constexpr std::size_t kLightProducerMaxOps = 4;
constexpr std::size_t kLightMultiMaxConsumers = 3;

bool is_fusable(const KernelNode& n) {
  return n.alive && !n.is_external && !n.is_multi_stage;
}

std::size_t total_l2_ops(const pce::SymbolicProgram& prog) {
  std::size_t n = 0;
  for (const auto& p : prog.payloads) n += p.ops.size();
  return n;
}

// Build adjacency list of alive DAG edges (producer_node -> consumer_node).
std::vector<std::vector<std::size_t>> build_adj(const KernelDAG& dag) {
  std::map<std::size_t, std::size_t> producer_of;
  for (std::size_t i = 0; i < dag.nodes.size(); ++i) {
    if (!dag.nodes[i].alive) continue;
    for (auto out : dag.nodes[i].outputs) producer_of[out] = i;
  }
  std::vector<std::vector<std::size_t>> adj(dag.nodes.size());
  for (std::size_t i = 0; i < dag.nodes.size(); ++i) {
    if (!dag.nodes[i].alive) continue;
    for (auto in : dag.nodes[i].inputs) {
      if (auto it = producer_of.find(in); it != producer_of.end() && it->second != i) {
        adj[it->second].push_back(i);
      }
    }
  }
  return adj;
}

bool reaches(const std::vector<std::vector<std::size_t>>& adj, std::size_t src, std::size_t dst,
             bool skip_direct = false) {
  std::vector<bool> vis(adj.size(), false);
  std::vector<std::size_t> q;
  for (auto nxt : adj[src]) {
    if (skip_direct && nxt == dst) continue;
    if (!vis[nxt]) {
      vis[nxt] = true;
      q.push_back(nxt);
    }
  }
  while (!q.empty()) {
    const auto u = q.back();
    q.pop_back();
    if (u == dst) return true;
    for (auto v : adj[u]) {
      if (!vis[v]) {
        vis[v] = true;
        q.push_back(v);
      }
    }
  }
  return false;
}

double estimate_cost(const KernelNode& n, const common::HardwareProfile& hw) {
  const auto prof = analyze_pce(n.program);
  return select_schedule(prof, n.shape, hw, n.storage).estimate.total_s;
}

// Fast schedule-only gate; full specialization is only verified once cost improves.
std::optional<double> try_cost(const pce::SymbolicProgram& prog, const pce::Options& opts,
                               ProblemShape shape, DType storage,
                               const common::HardwareProfile& hw, double max_cost) {
  const auto dec = try_select_schedule(analyze_pce(prog), shape, hw, storage);
  if (!dec || !(dec->estimate.total_s < max_cost)) return std::nullopt;
  try {
    return schedule_and_specialize(prog, opts, shape, hw, storage).estimate.total_s;
  } catch (...) {
    return std::nullopt;
  }
}

void cleanup_candidate(pce::SymbolicProgram& prog, OptStats& local_st) {
  (void)inline_payloads(prog, &local_st);
  (void)simplify_l2(prog, &local_st);
  (void)simplify_l1(prog, &local_st);
}

void accumulate_stats(OptStats* dst, const OptStats& src) {
  if (!dst) return;
  dst->payloads_inlined += src.payloads_inlined;
  dst->l2_ops_eliminated += src.l2_ops_eliminated;
  dst->l1_hoisted += src.l1_hoisted;
  dst->l1_deduped += src.l1_deduped;
}

}  // namespace

bool run_fusion(KernelDAG& dag, const common::HardwareProfile& hw, OptStats* stats) {
  bool any_fused = false;
  const std::set<std::size_t> graph_outs(dag.graph_outputs.begin(), dag.graph_outputs.end());
  std::vector<std::optional<double>> cost_cache(dag.nodes.size());
  auto cached_cost = [&](std::size_t idx) {
    if (!cost_cache[idx]) cost_cache[idx] = estimate_cost(dag.nodes[idx], hw);
    return *cost_cache[idx];
  };
  auto adj = build_adj(dag);
  bool adj_dirty = false;
  auto get_adj = [&]() -> const std::vector<std::vector<std::size_t>>& {
    if (adj_dirty) {
      adj = build_adj(dag);
      adj_dirty = false;
    }
    return adj;
  };

  // 1. Producer -> Consumer fusion (F1 vertical, F2 epilogue, and light multi-consumer inline).
  for (std::size_t pi = 0; pi < dag.nodes.size(); ++pi) {
    if (!is_fusable(dag.nodes[pi]) || dag.nodes[pi].outputs.size() != 1) continue;
    const std::size_t prod_buf = dag.nodes[pi].outputs[0];
    if (graph_outs.contains(prod_buf)) continue;

    std::vector<std::size_t> consumers;
    for (std::size_t ci = 0; ci < dag.nodes.size(); ++ci) {
      if (!dag.nodes[ci].alive || ci == pi) continue;
      if (std::ranges::contains(dag.nodes[ci].inputs, prod_buf)) consumers.push_back(ci);
    }
    if (consumers.empty()) continue;

    if (consumers.size() == 1) {
      const std::size_t ci = consumers[0];
      if (!is_fusable(dag.nodes[ci])) continue;
      if (reaches(get_adj(), pi, ci, /*skip_direct=*/true)) continue;

      const auto& prod = dag.nodes[pi];
      const auto& cons = dag.nodes[ci];
      const bool is_epilogue = prod.program.reduce.has_value();

      std::vector<std::size_t> merged_inputs;
      pce::Options merged_opts;
      auto merged = is_epilogue
          ? try_merge_epilogue(prod, cons, prod_buf, merged_inputs, merged_opts)
          : try_merge_vertical(prod, cons, prod_buf, merged_inputs, merged_opts);
      if (!merged) continue;

      OptStats local_st{};
      cleanup_candidate(*merged, local_st);

      ProblemShape merged_shape = is_epilogue ? prod.shape : cons.shape;
      const auto a1 = prod.shape.view_inner_align, a2 = cons.shape.view_inner_align;
      merged_shape.view_inner_align = (a1 && a2) ? std::min(a1, a2) : (a1 ? a1 : a2);
      const double cost_before = cached_cost(pi) + cached_cost(ci);
      const auto cost_after = try_cost(*merged, merged_opts, merged_shape, cons.storage, hw, cost_before);
      if (!cost_after || !(*cost_after < cost_before)) continue;

      accumulate_stats(stats, local_st);
      auto& dst = dag.nodes[ci];
      dst.program = std::move(*merged);
      dst.options = std::move(merged_opts);
      dst.inputs = std::move(merged_inputs);
      dst.shape = merged_shape;
      cost_cache[ci] = *cost_after;
      dag.nodes[pi].alive = false;
      adj_dirty = true;
      any_fused = true;
      if (stats) {
        if (is_epilogue) ++stats->fusions_epilogue;
        else ++stats->fusions_vertical;
      }
      continue;
    }

    // Light multi-consumer fusion: inline cheap pointwise producer into 2..3 consumers if net faster.
    const auto& prod = dag.nodes[pi];
    if (consumers.size() > kLightMultiMaxConsumers || prod.program.reduce.has_value() ||
        total_l2_ops(prod.program) > kLightProducerMaxOps) {
      continue;
    }

    bool all_ok = true;
    struct Candidate {
      std::size_t ci;
      pce::SymbolicProgram prog;
      pce::Options opts;
      std::vector<std::size_t> inputs;
      double cost;
    };
    std::vector<Candidate> cands;
    cands.reserve(consumers.size());

    OptStats local_st{};
    double cost_before = cached_cost(pi);
    double cost_after = 0.0;

    for (auto ci : consumers) {
      if (!is_fusable(dag.nodes[ci]) || reaches(get_adj(), pi, ci, /*skip_direct=*/true)) {
        all_ok = false;
        break;
      }
      const auto& cons = dag.nodes[ci];
      std::vector<std::size_t> merged_inputs;
      pce::Options merged_opts;
      auto merged = try_merge_vertical(prod, cons, prod_buf, merged_inputs, merged_opts);
      if (!merged) {
        all_ok = false;
        break;
      }
      cleanup_candidate(*merged, local_st);
      const double c_before = cached_cost(ci);
      cost_before += c_before;
      const auto c_cost = try_cost(*merged, merged_opts, cons.shape, cons.storage, hw,
                                   std::numeric_limits<double>::infinity());
      if (!c_cost) {
        all_ok = false;
        break;
      }
      cost_after += *c_cost;
      cands.push_back({ci, std::move(*merged), std::move(merged_opts), std::move(merged_inputs), *c_cost});
    }
    if (!all_ok || !(cost_after < cost_before)) continue;

    accumulate_stats(stats, local_st);
    for (auto& cand : cands) {
      auto& dst = dag.nodes[cand.ci];
      dst.program = std::move(cand.prog);
      dst.options = std::move(cand.opts);
      dst.inputs = std::move(cand.inputs);
      cost_cache[cand.ci] = cand.cost;
    }
    dag.nodes[pi].alive = false;
    adj_dirty = true;
    any_fused = true;
    if (stats) ++stats->fusions_multi_consumer;
  }

  // 2. Sibling horizontal fusion (F3).
  for (std::size_t ai = 0; ai < dag.nodes.size(); ++ai) {
    if (!is_fusable(dag.nodes[ai])) continue;
    for (std::size_t bi = ai + 1; bi < dag.nodes.size(); ++bi) {
      if (!is_fusable(dag.nodes[bi])) continue;

      const auto& cur_adj = get_adj();
      if (reaches(cur_adj, ai, bi) || reaches(cur_adj, bi, ai)) continue;

      std::vector<std::size_t> merged_inputs, merged_outputs;
      pce::Options merged_opts;
      auto merged = try_merge_sibling(dag.nodes[ai], dag.nodes[bi],
                                      merged_inputs, merged_outputs, merged_opts);
      if (!merged) continue;

      OptStats local_st{};
      cleanup_candidate(*merged, local_st);

      const double cost_before = cached_cost(ai) + cached_cost(bi);
      const auto cost_after = try_cost(*merged, merged_opts, dag.nodes[ai].shape,
                                       dag.nodes[ai].storage, hw, cost_before);
      if (!cost_after || !(*cost_after < cost_before)) continue;

      accumulate_stats(stats, local_st);
      auto& dst = dag.nodes[ai];
      dst.program = std::move(*merged);
      dst.options = std::move(merged_opts);
      dst.inputs = std::move(merged_inputs);
      dst.outputs = std::move(merged_outputs);
      dst.output_count = dst.outputs.size();
      cost_cache[ai] = *cost_after;
      dag.nodes[bi].alive = false;
      adj_dirty = true;
      any_fused = true;
      if (stats) ++stats->fusions_sibling;
    }
  }

  return any_fused;
}

}  // namespace tilefusion
