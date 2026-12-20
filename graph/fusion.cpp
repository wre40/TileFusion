module;
#include <cstdint>
module tileir.graph.fusion;

import std;
import tileir.pass;
import tileir.graph.fusion_internal;

namespace tileir {
namespace {

// Lightweight Phase-1 local canonicalization (Simplify + DCE, no heavy verify)
// so FlowTrace + CostModel see clean post-canonicalized IR rather than dead/redundant ops.
KernelIR canonicalize_for_cost(const KernelIR& src) {
  KernelIR ir = src;
  if (ir.passes_applied) return ir;
  PassManager light_pm(PassOptions{false, false, nullptr});
  light_pm.add_pass(make_simplify_pass());
  light_pm.add_pass(make_dce_pass());
  (void)light_pm.run(ir);
  return ir;
}

bool cost_gate_accepts(const KernelIR& p_ir, const KernelIR& c_ir,
                       const KernelIR& fused_ir, const HardwareSpec& hw) {
  KernelIR p_clean = canonicalize_for_cost(p_ir);
  KernelIR c_clean = canonicalize_for_cost(c_ir);
  KernelIR f_clean = canonicalize_for_cost(fused_ir);
  return should_fuse_by_cost(p_clean, c_clean, f_clean, hw);
}

inline uint64_t pair_key(NodeId pid, NodeId cid) noexcept {
  return (static_cast<uint64_t>(pid) << 32) | static_cast<uint64_t>(cid);
}

}  // namespace

Graph fuse_graph(const Graph& src_g, const HardwareSpec& hw) {
  using namespace fusion_detail;
  Graph g = src_g;
  if (g.nodes.size() <= 1) return g;

  std::vector<uint8_t> alive(g.nodes.size(), 1);
  // Pairs rejected by CostModel; invalidated whenever either endpoint is mutated by another fusion.
  std::unordered_set<uint64_t> rejected_pairs;
  auto invalidate_node = [&](NodeId nid) {
    for (auto it = rejected_pairs.begin(); it != rejected_pairs.end();) {
      NodeId p = static_cast<NodeId>((*it) >> 32);
      NodeId c = static_cast<NodeId>((*it) & 0xFFFFFFFFull);
      if (p == nid || c == nid) {
        it = rejected_pairs.erase(it);
      } else {
        ++it;
      }
    }
  };

  auto rebuild_usage = [&](std::vector<uint32_t>& prod_cnt,
                           std::vector<NodeId>& prod_node,
                           std::vector<uint32_t>& cons_cnt,
                           std::vector<uint32_t>& mut_cnt,
                           std::vector<uint8_t>& has_bad_alias) {
    const size_t nt = g.tensors.size();
    prod_cnt.assign(nt, 0);
    prod_node.assign(nt, kNone);
    cons_cnt.assign(nt, 0);
    mut_cnt.assign(nt, 0);
    has_bad_alias.assign(nt, 0);

    for (TensorId tid = 0; tid < nt; ++tid) {
      auto [root, off] = resolve_alias_root_and_offset(g, tid);
      if (off != 0 || !g.tensors[tid].is_contiguous()) has_bad_alias[root] = 1;
      if (tid != root && g.tensors[tid].kind != TensorKind::Temp) has_bad_alias[root] = 1;
    }
    for (NodeId nid = 0; nid < g.nodes.size(); ++nid) {
      if (!alive[nid]) continue;
      for (TensorId tid : g.nodes[nid].outputs) {
        TensorId r = resolve_alias_root(g, tid);
        ++prod_cnt[r];
        prod_node[r] = nid;
      }
      for (TensorId tid : g.nodes[nid].inputs) {
        ++cons_cnt[resolve_alias_root(g, tid)];
      }
      for (TensorId tid : g.nodes[nid].mutates) {
        ++mut_cnt[resolve_alias_root(g, tid)];
      }
    }
  };

  auto find_p_out_slot = [&](const GraphNode& p, TensorId root_tid) -> size_t {
    for (size_t i = 0; i < p.outputs.size(); ++i) {
      if (resolve_alias_root(g, p.outputs[i]) == root_tid) return i;
    }
    return kNone;
  };

  bool progress = true;
  while (progress) {
    progress = false;
    std::vector<uint32_t> prod_cnt, cons_cnt, mut_cnt;
    std::vector<NodeId> prod_node;
    std::vector<uint8_t> has_bad_alias;
    rebuild_usage(prod_cnt, prod_node, cons_cnt, mut_cnt, has_bad_alias);

    // --- Phase 1a: Widening storage cast (BF16/F16 -> F32) absorbed forward into ALL consumers ---
    for (NodeId pid = 0; pid < g.nodes.size(); ++pid) {
      if (!alive[pid] || !is_pure_storage_cast(g.nodes[pid])) continue;
      const GraphNode& p = g.nodes[pid];
      const TensorId src_tid = p.inputs[0];
      const TensorId dst_tid = p.outputs[0];
      const DType src_dt = g.tensors[src_tid].dtype;
      const DType dst_dt = g.tensors[dst_tid].dtype;
      if (!((src_dt == DType::BF16 || src_dt == DType::F16) && dst_dt == DType::F32)) continue;
      if (g.tensors[dst_tid].kind != TensorKind::Temp || g.tensors[dst_tid].alias_of != kInvalidTensor) {
        continue;
      }
      if (has_bad_alias[dst_tid] || prod_cnt[dst_tid] != 1 || mut_cnt[dst_tid] != 0) continue;
      if (cons_cnt[dst_tid] == 0) {
        alive[pid] = 0;
        progress = true;
        continue;
      }
      if (mut_cnt[resolve_alias_root(g, src_tid)] != 0) continue;

      for (NodeId cid = 0; cid < g.nodes.size(); ++cid) {
        if (!alive[cid] || cid == pid) continue;
        GraphNode& c = g.nodes[cid];
        auto c_info = map_node_params(c);
        for (size_t i = 0; i < c.inputs.size(); ++i) {
          if (resolve_alias_root(g, c.inputs[i]) == dst_tid) {
            c.inputs[i] = src_tid;
            c.ir.params[c_info.in_params[i]].storage_dtype = src_dt;
            c.ir.params[c_info.in_params[i]].name = g.tensors[src_tid].name;
            c.ir.passes_applied = false;
            invalidate_node(cid);
          }
        }
      }
      alive[pid] = 0;
      invalidate_node(pid);
      progress = true;
    }
    if (progress) continue;

    // --- Phase 1b: Narrowing storage cast (F32 -> BF16/F16) absorbed backward into Producer ---
    for (NodeId cid = 0; cid < g.nodes.size(); ++cid) {
      if (!alive[cid] || !is_pure_storage_cast(g.nodes[cid])) continue;
      const GraphNode& c = g.nodes[cid];
      const TensorId mid_tid = c.inputs[0];
      const TensorId out_tid = c.outputs[0];
      const DType mid_dt = g.tensors[mid_tid].dtype;
      const DType out_dt = g.tensors[out_tid].dtype;
      if (!(mid_dt == DType::F32 && (out_dt == DType::BF16 || out_dt == DType::F16))) continue;
      if (g.tensors[mid_tid].kind != TensorKind::Temp || g.tensors[mid_tid].alias_of != kInvalidTensor) {
        continue;
      }
      if (has_bad_alias[mid_tid] || prod_cnt[mid_tid] != 1 || cons_cnt[mid_tid] != 1 ||
          mut_cnt[mid_tid] != 0) {
        continue;
      }
      const NodeId pid = prod_node[mid_tid];
      if (pid == kNone || !alive[pid] || pid == cid) continue;
      GraphNode& p = g.nodes[pid];
      size_t p_slot = find_p_out_slot(p, mid_tid);
      if (p_slot == kNone || p.outputs[p_slot] != mid_tid) continue;
      auto p_info = map_node_params(p);
      const uint32_t p_out_param = p_info.out_params[p_slot];
      if (param_has_load_or_atomic(p.ir, p_out_param)) continue;

      p.outputs[p_slot] = out_tid;
      p.ir.params[p_out_param].storage_dtype = out_dt;
      p.ir.params[p_out_param].name = g.tensors[out_tid].name;
      p.name += "+" + c.name;
      p.ir.name = p.name;
      p.ir.passes_applied = false;
      alive[cid] = 0;
      invalidate_node(pid);
      invalidate_node(cid);
      progress = true;
      break;
    }
    if (progress) continue;

    // --- Phase 2: Consumer-into-Producer Fusion (Epilogue / SameGrid / Cost-Gated Loop-Fold & Multi-Output) ---
    auto try_c_into_p_pass = [&](bool allow_multi_consumer) -> bool {
      for (NodeId cid = 0; cid < g.nodes.size(); ++cid) {
        if (!alive[cid]) continue;
        const GraphNode& c = g.nodes[cid];
        if (c.outputs.empty() || !c.mutates.empty()) continue;

        for (size_t ci = 0; ci < c.inputs.size(); ++ci) {
          const TensorId root_tid = resolve_alias_root(g, c.inputs[ci]);
          if (g.tensors[root_tid].kind != TensorKind::Temp) continue;
          if (g.tensors[root_tid].dtype != DType::F32) continue;
          if (has_bad_alias[root_tid] || prod_cnt[root_tid] != 1 || mut_cnt[root_tid] != 0) continue;
          const bool keep_p_out = (cons_cnt[root_tid] > 1);
          if (keep_p_out && !allow_multi_consumer) continue;
          if (!keep_p_out && allow_multi_consumer) continue;

          const NodeId pid = prod_node[root_tid];
          if (pid == kNone || !alive[pid] || pid == cid) continue;
          if (rejected_pairs.contains(pair_key(pid, cid))) continue;
          GraphNode& p = g.nodes[pid];
          if (!p.mutates.empty()) continue;
          const size_t p_slot = find_p_out_slot(p, root_tid);
          if (p_slot == kNone) continue;

          int root_in_c = 0;
          for (TensorId t : c.inputs) {
            if (resolve_alias_root(g, t) == root_tid) ++root_in_c;
          }
          if (root_in_c != 1) continue;
          const bool only_row_bcast_other =
              consumer_reads_other_p_output(g, p, c, root_tid) &&
              consumer_reads_other_p_output_only_row_bcast(g, p, c, root_tid);
          if (consumer_reads_other_p_output(g, p, c, root_tid) && !only_row_bcast_other) continue;
          if (creates_cycle_on_merge(g, alive, pid, cid)) continue;

          const uint32_t consumed_c_param = static_cast<uint32_t>(ci);

          if (!keep_p_out) {
            // Single-consumer grid-preserving Epilogue / SameGrid: always eliminates intermediate roundtrip.
            if (!only_row_bcast_other &&
                (try_inline_pointwise_epilogue(g, p, c, consumed_c_param, p_slot, root_tid, false) ||
                 try_merge_same_grid(g, p, c, consumed_c_param, p_slot, false) ||
                 try_merge_row_reduces(g, p, c, consumed_c_param, p_slot, false) ||
                 try_merge_same_row_map_kernels(g, p, c, consumed_c_param, p_slot, false))) {
              alive[cid] = 0;
              invalidate_node(pid);
              invalidate_node(cid);
              return true;
            }
            // Trade-off transform: Row-to-2D Loop-Fold collapses 2D parallelism -> gate via CostModel!
            GraphNode cand = p;
            if (try_merge_row_to_2d_fold(g, cand, c, consumed_c_param, p_slot, false)) {
              if (cost_gate_accepts(p.ir, c.ir, cand.ir, hw)) {
                p = std::move(cand);
                alive[cid] = 0;
                invalidate_node(pid);
                invalidate_node(cid);
                return true;
              }
              rejected_pairs.insert(pair_key(pid, cid));
            }
          } else {
            // Trade-off transform: Multi-consumer / Multi-output fusion -> gate via CostModel!
            GraphNode cand = p;
            if ((!only_row_bcast_other &&
                 (try_inline_pointwise_epilogue(g, cand, c, consumed_c_param, p_slot, root_tid, true) ||
                  try_merge_same_grid(g, cand, c, consumed_c_param, p_slot, true) ||
                  try_merge_row_reduces(g, cand, c, consumed_c_param, p_slot, true))) ||
                try_merge_row_to_2d_fold(g, cand, c, consumed_c_param, p_slot, true)) {
              if (cost_gate_accepts(p.ir, c.ir, cand.ir, hw)) {
                p = std::move(cand);
                alive[cid] = 0;
                invalidate_node(pid);
                invalidate_node(cid);
                return true;
              }
              rejected_pairs.insert(pair_key(pid, cid));
            }
          }
        }
      }
      return false;
    };

    // Pass A: Single-consumer C-into-P (Epilogue / SameGrid / Cost-Gated Loop-Fold)
    if (try_c_into_p_pass(false)) {
      progress = true;
      continue;
    }

    // Pass B: Single-consumer P-into-C Prologue (inline pointwise producer into tiled LoadOp)
    for (NodeId cid = 0; cid < g.nodes.size() && !progress; ++cid) {
      if (!alive[cid]) continue;
      GraphNode& c = g.nodes[cid];
      if (!c.mutates.empty()) continue;

      for (size_t ci = 0; ci < c.inputs.size() && !progress; ++ci) {
        const TensorId root_tid = resolve_alias_root(g, c.inputs[ci]);
        if (g.tensors[root_tid].kind != TensorKind::Temp) continue;
        if (g.tensors[root_tid].dtype != DType::F32) continue;
        if (has_bad_alias[root_tid] || prod_cnt[root_tid] != 1 || cons_cnt[root_tid] != 1 ||
            mut_cnt[root_tid] != 0) {
          continue;
        }
        const NodeId pid = prod_node[root_tid];
        if (pid == kNone || !alive[pid] || pid == cid) continue;
        const GraphNode& p = g.nodes[pid];
        if (p.outputs.size() != 1 || !p.mutates.empty()) continue;

        int root_in_c = 0;
        for (TensorId t : c.inputs) {
          if (resolve_alias_root(g, t) == root_tid) ++root_in_c;
        }
        if (root_in_c != 1) continue;
        if (creates_cycle_on_merge(g, alive, pid, cid)) continue;

        auto c_info = map_node_params(c);
        const uint32_t consumed_c_param = c_info.in_params[ci];
        if (try_inline_pointwise_prologue(g, p, c, consumed_c_param, root_tid)) {
          alive[pid] = 0;
          invalidate_node(pid);
          invalidate_node(cid);
          progress = true;
        }
      }
    }
    if (progress) continue;

    // Pass C: Multi-consumer / Multi-output C-into-P (cost-gated)
    if (try_c_into_p_pass(true)) {
      progress = true;
      continue;
    }
  }

  // Compact surviving nodes with sequential NodeIds.
  Graph out;
  out.uniform_names = std::move(g.uniform_names);
  out.tensors = std::move(g.tensors);
  out.nodes.reserve(g.nodes.size());
  for (NodeId nid = 0; nid < g.nodes.size(); ++nid) {
    if (!alive[nid]) continue;
    GraphNode nd = std::move(g.nodes[nid]);
    nd.id = static_cast<NodeId>(out.nodes.size());
    out.nodes.push_back(std::move(nd));
  }
  return out;
}

}  // namespace tileir
